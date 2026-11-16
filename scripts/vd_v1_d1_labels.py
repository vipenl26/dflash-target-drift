"""vd-v1 stage D1: single-admission branch labels for the admission judge (D2).

For each prompt of <data>/vd-v1-d1/prompts.jsonl (scripts/vd_v1_d1_prompts.py), in `order`:

1. Recording run. The pinned official decoder (admission.generate_with_admission) runs once with
   RecordingHook. The hook gives strict acceptance in each round, so the output is the strict DFlash
   output. The hook keeps the verification data of each round and the features of each candidate.
2. Sample (train only). Up to B candidates per prompt, stratified by gap tier (sample_branches).
3. Branches (train only). For each sampled candidate the same decoder runs again from the prompt start
   with BranchHook. The hook is strict in each round except the candidate's round. In that round it
   admits the first-mismatch draft token and its verified suffix (one admission). After that round it is
   strict to the end. The replay uses the same code path (no re-prefill shortcut), so the branch output
   equals the strict output up to the admitted token.

Definitions (in the terms of admission.AdmissionHook; draft index t is block token t + 1):
* exact[i]: draft token i equals the target argmax; gap[i]: the target log-probability gap of draft
  token i below the argmax.
* first mismatch t of a round: the first i with exact[i] == 0 (none if all are exact).
* omega = admission.verified_suffix(exact, t).
* candidate: the first mismatch of a round with gap[t] <= 8.0 (label_max_gap) and omega >= 1 (k_min),
  whose admitted token is inside the strict output (offset < output_tokens). A token after the stop
  token or after the cap cannot change the output, so it gives no label.
* offset = start + t + 1 - input_tokens: the output offset of the admitted token. The strict output has
  token_r (the target argmax) there; the branch has token_c (the draft token).
* round index: the number of hook calls before this one in the same generate call (0 = the first
  verification after the prefill). RecordingHook and BranchHook count rounds in the same way.
* gap tiers: 0 = [0, 1), 1 = [1, 2), 2 = [2, 4), 3 = [4, 8].

Output (<output-dir>, default results/vd-v1-d1):
* manifest.json: settings, models, vendor_revision, prompts_sha256, versions, gpu, decoder. A start
  with a different manifest stops with exit code 2.
* record/<split>/shard<K>of<N>.jsonl: one line per prompt (RECORD_KEYS; rounds: ROUND_KEYS;
  candidates: CANDIDATE_KEYS).
* features/<split>/<prompt_id, ':' and '/' replaced by '_'>.npz: h_t and h_after float16 (C, H), cid
  int32 (C,), in the order of `candidates`. The script writes the file (temporary file, then rename)
  before the record line.
* branch/shard<K>of<N>.jsonl (train only): one line per branch (BRANCH_KEYS).
* identity/<split>/shard<K>of<N>.jsonl (--require-identity only): one line per prompt (IDENTITY_KEYS).
Prompt with order index i belongs to shard i % N. --limit L takes the first L prompts of the split before
the shard rule.

Resume: all JSONL files are append-only and flushed per line. On start the script reads them and drops a
truncated last line. It skips a prompt when its record line exists and the lines of all its sampled
branches exist. The sample comes again from the record line (it is deterministic). Missing branches run
alone, without a new recording run.

--require-identity (smoke): for each prompt the plain official decoder (dflash_generate, no hook, same
arguments) also runs; its output must equal the recording output token for token. Each branch must be
admitted and prefix-identical. On a failure the script continues, writes all lines and exits with code 4.

Exit codes: 0 done, 2 manifest mismatch, 4 identity failure.
The "seconds" fields are wall time, with other processes on the same GPU; they are not speed results.
"""
import common
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import sys
import time

import vd_v1_fullset as F  # puts the vendored decoder on sys.path, sets the offline flags, imports torch
import admission as ADM
import numpy as np
import torch

log = F.log

PROMPTS = common.DATA / 'vd-v1-d1' / 'prompts.jsonl'
OUTPUT_DIR = 'results/vd-v1-d1'
BLOCK_SIZE = F.BLOCK_SIZE
MAX_NEW_TOKENS = 2048
LABEL_MAX_GAP = 8.0
K_MIN = 1
BRANCHES = {'gsm8k': 8, 'math': 8, 'mbpp': 16}
DOMAINS = tuple(BRANCHES)
SPLITS = ('train', 'dev')
TIERS = (0, 1, 2, 4, 8)
SEED = 17
GAP_TOLERANCE = 1e-3
FP16_MAX = 65504.0
PROGRESS_EVERY = 10
# Dry-run cost model: planning lengths (generated tokens per decoder call) and the throughput of the
# full-set run on praj (3 processes on one GPU, about 161 tok/s each, 477 tok/s together).
PLAN_LENGTHS = {'gsm8k': 300, 'math': 800, 'mbpp': 330}
RATE_PARALLEL, PARALLEL = 477.0, 3
RATE_ONE = 161.0
EXIT_MANIFEST, EXIT_IDENTITY = 2, 4

RECORD_KEYS = ('prompt_id', 'domain', 'split', 'input_hash', 'input_tokens', 'output_ids', 'output_tokens', 'completed',
               'acceptance_lengths', 'rounds', 'candidates', 'seconds')
ROUND_KEYS = ('start', 'strict_accepted', 'first_mismatch', 'gap_first', 'omega_first', 'exact', 'gaps')
CANDIDATE_KEYS = ('cid', 'round', 'start', 't', 'offset', 'token_c', 'token_r', 'gap', 'best_logp', 'logp_c', 'entropy',
                  'rank_log', 'position', 'omega', 'class_c', 'class_r', 'p_argmax', 'kl_eq')
BRANCH_KEYS = ('prompt_id', 'domain', 'cid', 'round', 'start', 't', 'offset', 'gap', 'omega', 'tier', 'incl_prob',
               'output_ids', 'output_tokens', 'completed', 'acceptance_lengths', 'admitted', 'prefix_identical', 'seconds')
FEATURE_KEYS = ('h_t', 'h_after', 'cid')
IDENTITY_KEYS = ('prompt_id', 'identical', 'output_tokens', 'plain_output_tokens', 'first_difference')
# A resumed run must agree with the manifest on these keys.
MANIFEST_KEYS = ('settings', 'models', 'vendor_revision', 'prompts_sha256', 'versions', 'gpu', 'decoder')


class IdentityFailure(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------

def first_mismatch(exact):
    """Index of the first draft token that is not exact, or None."""
    for i, e in enumerate(exact):
        if not e:
            return i
    return None


def round_candidate(exact, gap, max_gap=LABEL_MAX_GAP, k_min=K_MIN):
    """(t, omega) of the round's candidate, or None. Only the first mismatch of a round can be a candidate."""
    t = first_mismatch(exact)
    if t is None:
        return None
    omega = ADM.verified_suffix(exact, t)
    if float(gap[t]) > max_gap or omega < k_min:
        return None
    return t, omega


def output_offset(start, t, input_tokens):
    """Output offset of the admitted token: block token t + 1 is at sequence position start + t + 1."""
    return int(start) + int(t) + 1 - int(input_tokens)


def gap_tier(gap, tiers=TIERS):
    """Tier index: [0, 1) -> 0, [1, 2) -> 1, [2, 4) -> 2, [4, 8] -> 3."""
    g = float(gap)
    if not tiers[0] <= g <= tiers[-1]:
        raise ValueError(f'gap {g} is outside [{tiers[0]}, {tiers[-1]}]')
    for k in range(len(tiers) - 2):
        if g < tiers[k + 1]:
            return k
    return len(tiers) - 2


def prompt_seed(prompt_id, seed=SEED):
    """A seed from (seed, prompt_id) that does not depend on the Python hash seed."""
    return int.from_bytes(hashlib.sha256(f'{seed}:{prompt_id}'.encode()).digest()[:8], 'big')


def allocate(counts, budget, rng):
    """Split `budget` slots over the tiers with candidates.

    Each tier gets an equal share. A tier with fewer candidates than its share takes all of them; the
    other tiers share the slots it cannot use. The remainder of an unequal split goes to tiers that
    `rng` selects. ``counts``: {tier: number of candidates}. Returns {tier: slots}.
    """
    alloc = {}
    active = sorted(t for t, n in counts.items() if n > 0)
    remaining = int(budget)
    while active:
        share = remaining // len(active)
        full = [t for t in active if counts[t] <= share]
        if not full:
            extra = set(rng.sample(active, remaining - share * len(active)))
            for t in active:
                alloc[t] = share + (t in extra)
            break
        for t in full:
            alloc[t] = counts[t]
            remaining -= counts[t]
            active.remove(t)
    return alloc


def sample_branches(candidates, budget, prompt_id, seed=SEED):
    """The deterministic stratified sample of one prompt: [dict(cid, tier, incl_prob)] in cid order.

    With at most `budget` candidates, all of them (incl_prob 1). Else allocate() gives the slots of each
    gap tier, and a uniform sample without replacement selects them inside the tier.
    incl_prob = selected in the tier / candidates in the tier.
    """
    tiers = {}
    for c in candidates:
        tiers.setdefault(gap_tier(c['gap']), []).append(int(c['cid']))
    if len(candidates) <= budget:
        return [dict(cid=int(c['cid']), tier=gap_tier(c['gap']), incl_prob=1.0) for c in candidates]
    rng = random.Random(prompt_seed(prompt_id, seed))
    alloc = allocate({t: len(v) for t, v in tiers.items()}, budget, rng)
    picks = []
    for t in sorted(tiers):
        chosen = rng.sample(tiers[t], alloc[t])
        picks += [dict(cid=cid, tier=t, incl_prob=alloc[t] / len(tiers[t])) for cid in chosen]
    return sorted(picks, key=lambda p: p['cid'])


def verify_arrays(logits, block_ids, posterior):
    """The arrays of admission.AdmissionHook: log-probabilities, block tokens, target tokens, exact and gap."""
    logp = logits[0].float().log_softmax(-1)
    post = posterior[0]
    best = logp.gather(-1, post[:, None])[:, 0]
    cand = block_ids[0]
    draft_logp = logp[:-1].gather(-1, cand[1:, None])[:, 0]
    gap = (best[:-1] - draft_logp).clamp_min(0).tolist()
    exact = cand[1:].eq(post[:-1]).tolist()
    return logp, cand, post, exact, gap


def strict_count(block_ids, posterior):
    """The official acceptance count: leading draft tokens that equal the target argmax."""
    return int((block_ids[0, 1:] == posterior[0, :-1]).cumprod(dim=0).sum().item())


def to_fp16(x):
    """A float16 copy of a hidden state on the CPU; values outside the float16 range are clipped."""
    v = x.detach().float().cpu()
    clipped = int((v.abs() > FP16_MAX).sum())
    return v.clamp(-FP16_MAX, FP16_MAX).to(torch.float16).numpy(), clipped


class RecordingHook:
    """Strict acceptance in each round. Keeps each round's verification data and each candidate's features."""

    def __init__(self, token_class=None, max_gap=LABEL_MAX_GAP, k_min=K_MIN):
        self.token_class, self.max_gap, self.k_min = token_class, max_gap, k_min
        self.reset()

    def reset(self):
        self.rounds, self.found, self.clipped = [], [], 0

    def __call__(self, logits, block_ids, posterior, hidden_states, start=0):
        logp, cand, post, exact, gap = verify_arrays(logits, block_ids, posterior)
        t = first_mismatch(exact)
        omega = None if t is None else ADM.verified_suffix(exact, t)
        index = len(self.rounds)
        self.rounds.append(dict(start=int(start), strict_accepted=len(exact) if t is None else t, first_mismatch=t,
                                gap_first=None if t is None else float(gap[t]), omega_first=omega,
                                exact=[int(e) for e in exact], gaps=[round(float(g), 4) for g in gap]))
        if round_candidate(exact, gap, self.max_gap, self.k_min) is not None:
            f = ADM.block_features(logp, cand, hidden_states[-1][0], t, omega, self.token_class)
            p_argmax = math.exp(f['best_logp'])
            h_t, n1 = to_fp16(f['h_t'])
            h_after, n2 = to_fp16(f['h_after'])
            self.clipped += n1 + n2
            self.found.append(dict(round=index, start=int(start), t=int(t), token_c=int(cand[t + 1]),
                                   token_r=int(post[t]), gap=f['gap'], best_logp=f['best_logp'], logp_c=f['logp_c'],
                                   entropy=f['entropy'], rank_log=f['rank_log'], position=f['position'],
                                   omega=f['omega'], class_c=f['class_c'], class_r=f['class_r'], p_argmax=p_argmax,
                                   kl_eq=ADM.min_flip_kl(p_argmax, f['gap']), h_t=h_t, h_after=h_after))
        return self.rounds[-1]['strict_accepted']


def branch_config():
    """One admission in the candidate's block, no judge (theta 0), open ledger."""
    return ADM.AdmissionConfig(enabled=True, max_gap=LABEL_MAX_GAP, per_block=1, k_min=K_MIN, theta=0.0,
                               budget_rate=1.0, budget_base=10 ** 9, name='d1-branch')


class BranchHook:
    """Strict in each round except the candidate's round; there it admits the candidate once (if it checks)."""

    def __init__(self, candidate):
        self.c = candidate
        self.cfg = branch_config()
        self.reset()

    def reset(self):
        self.calls, self.admitted, self.checks, self.accepted = 0, False, None, None

    def __call__(self, logits, block_ids, posterior, hidden_states, start=0):
        index = self.calls
        self.calls += 1
        if index != self.c['round']:
            return strict_count(block_ids, posterior)
        _, cand, _, exact, gap = verify_arrays(logits, block_ids, posterior)
        t = first_mismatch(exact)
        strict = len(exact) if t is None else t
        ok = t is not None and t == self.c['t']
        self.checks = dict(start=int(start) == self.c['start'], t=ok,
                           token=ok and int(cand[t + 1]) == self.c['token_c'],
                           gap=ok and abs(float(gap[t]) - float(self.c['gap'])) <= GAP_TOLERANCE,
                           omega=ok and ADM.verified_suffix(exact, t) == self.c['omega'])
        if not all(self.checks.values()):
            return strict
        walk = ADM.walk_block(exact, gap, self.cfg)
        if [a['t'] for a in walk['admissions']] != [t] or walk['accepted'] != t + 1 + self.c['omega']:
            self.checks['walk'] = False
            return strict
        self.admitted = True
        self.accepted = walk['accepted']
        return walk['accepted']


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def record_path(output_dir, split, shard, num_shards):
    return Path(output_dir) / 'record' / split / f'shard{shard}of{num_shards}.jsonl'


def branch_path(output_dir, shard, num_shards):
    return Path(output_dir) / 'branch' / f'shard{shard}of{num_shards}.jsonl'


def identity_path(output_dir, split, shard, num_shards):
    return Path(output_dir) / 'identity' / split / f'shard{shard}of{num_shards}.jsonl'


def feature_path(output_dir, split, prompt_id):
    return Path(output_dir) / 'features' / split / (prompt_id.replace(':', '_').replace('/', '_') + '.npz')


def read_lines(path, key, log=log, repair=True):
    """The lines of an append-only JSONL file, by key(line).

    A last line without a newline is a crash in the middle of a write: the function drops it (and cuts
    it from the file when ``repair`` is true). Any other bad line, or a repeated key, stops the run.
    """
    path = Path(path)
    if not path.exists():
        return {}
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    if end < len(data):
        log(f'{path}: drop a truncated last line ({len(data) - end} bytes); this run does that work again')
        if repair:
            with open(path, 'r+b') as f:
                f.truncate(end)
    out = {}
    for number, raw in enumerate(data[:end].split(b'\n')[:-1], 1):
        try:
            rec = json.loads(raw)
        except ValueError as e:
            raise ValueError(f'{path}:{number}: bad JSON line ({e}); repair or remove the file') from None
        k = key(rec)
        if k in out:
            raise ValueError(f'{path}:{number}: key {k} occurs two times')
        out[k] = rec
    return out


def write_npz(path, **arrays):
    """Write an npz file in one step (temporary file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


class Appender:
    """Append-only JSONL files; one flushed line per write."""

    def __init__(self):
        self.files = {}

    def write(self, path, rec):
        path = Path(path)
        if path not in self.files:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.files[path] = open(path, 'a')
        self.files[path].write(json.dumps(rec, allow_nan=False, separators=(',', ':')) + '\n')
        self.files[path].flush()

    def close(self):
        for f in self.files.values():
            f.close()
        self.files = {}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def load_prompts(path):
    """Rows of prompts.jsonl and the sha256 of the file."""
    data = Path(path).read_bytes()
    rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    for split in SPLITS:
        orders = sorted(r['order'] for r in rows if r['split'] == split)
        if orders != list(range(len(orders))):
            raise ValueError(f'{path}: the order of split {split} is not 0 .. n-1')
    return rows, hashlib.sha256(data).hexdigest()


def select(rows, split, shard=0, num_shards=1, limit=None):
    """Prompts of one shard in order: the first `limit` of the split, then order index i % num_shards == shard."""
    part = sorted((r for r in rows if r['split'] == split), key=lambda r: r['order'])
    if limit:
        part = part[:limit]
    return [r for r in part if r['order'] % num_shards == shard]


def prompt_tensor(row):
    return torch.tensor([row['input_ids']], dtype=torch.long)


def budgets(override=None):
    return {d: int(override) for d in DOMAINS} if override else dict(BRANCHES)


# ---------------------------------------------------------------------------
# Decoder calls
# ---------------------------------------------------------------------------

def timed(fn, cuda):
    if cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    result = fn()
    if cuda:
        torch.cuda.synchronize()
    return result, time.perf_counter() - started


def decode(generate, target, drafter, ids, hook, *, max_new_tokens, stop_token_ids, block_size):
    """One official-decoder call (the argument conventions of the official benchmark call, plus admission=)."""
    kwargs = dict(input_ids=ids.to(target.device), max_new_tokens=max_new_tokens, stop_token_ids=list(stop_token_ids),
                  temperature=0.0, block_size=block_size, return_stats=True)
    if hook is not None:
        hook.reset()
        kwargs['admission'] = hook
    result, seconds = timed(lambda: generate(drafter, target=target, **kwargs), target.device.type == 'cuda')
    output_ids = result.output_ids[0, result.num_input_tokens:].tolist()
    if result.num_input_tokens != ids.shape[1] or result.num_output_tokens != len(output_ids):
        raise RuntimeError('decoder token counts differ from the prompt or the output')
    return output_ids, [int(x) for x in result.acceptance_lengths], seconds


def make_record(prompt, hook, output_ids, lengths, seconds, stop_token_ids, hidden_size):
    """The record line and the feature arrays of one recording run."""
    if len(hook.rounds) != len(lengths) or any(r['strict_accepted'] + 1 != n for r, n in zip(hook.rounds, lengths)):
        raise RuntimeError('recording hook rounds differ from the decoder acceptance lengths')
    n = int(len(prompt['input_ids']))
    candidates, h_t, h_after = [], [], []
    for c in hook.found:
        offset = output_offset(c['start'], c['t'], n)
        if offset >= len(output_ids):
            continue  # after the stop token or the cap: the admission cannot change the output
        if output_ids[offset] != c['token_r']:
            raise RuntimeError(f"strict output at offset {offset} is not the target token of round {c['round']}")
        rec = dict(cid=len(candidates), offset=offset, **{k: c[k] for k in CANDIDATE_KEYS if k in c})
        candidates.append({k: rec[k] for k in CANDIDATE_KEYS})
        h_t.append(c['h_t'])
        h_after.append(c['h_after'])
    stops = set(stop_token_ids)
    ids = prompt_tensor(prompt)
    record = dict(prompt_id=prompt['prompt_id'], domain=prompt['domain'], split=prompt['split'],
                  input_hash=F.input_hash(ids), input_tokens=n, output_ids=output_ids, output_tokens=len(output_ids),
                  completed=any(t in stops for t in output_ids), acceptance_lengths=lengths, rounds=hook.rounds,
                  candidates=candidates, seconds=seconds)
    empty = np.zeros((0, hidden_size), dtype=np.float16)
    features = dict(h_t=np.stack(h_t).astype(np.float16) if h_t else empty,
                    h_after=np.stack(h_after).astype(np.float16) if h_after else empty,
                    cid=np.arange(len(candidates), dtype=np.int32))
    return record, features


def make_branch(prompt, record, cand, pick, hook, output_ids, lengths, seconds, stop_token_ids):
    """The branch line of one branch run."""
    if hook.calls != len(lengths):
        raise RuntimeError('branch hook calls differ from the decoder rounds')
    if hook.admitted and lengths[cand['round']] != hook.accepted + 1:
        raise RuntimeError('branch acceptance length at the candidate round differs from the admission')
    off = cand['offset']
    strict = record['output_ids']
    prefix_identical = (output_ids[:off] == strict[:off] and len(output_ids) > off
                        and output_ids[off] == cand['token_c'])
    stops = set(stop_token_ids)
    return dict(prompt_id=prompt['prompt_id'], domain=prompt['domain'], cid=cand['cid'], round=cand['round'],
                start=cand['start'], t=cand['t'], offset=off, gap=cand['gap'], omega=cand['omega'], tier=pick['tier'],
                incl_prob=pick['incl_prob'], output_ids=output_ids, output_tokens=len(output_ids),
                completed=any(t in stops for t in output_ids), acceptance_lengths=lengths, admitted=bool(hook.admitted),
                prefix_identical=bool(prefix_identical), seconds=seconds)


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def run_labels(target, drafter, prompts, output_dir, *, split, stop_token_ids, hidden_size, shard=0, num_shards=1,
               branches=None, max_new_tokens=MAX_NEW_TOKENS, block_size=BLOCK_SIZE, token_class=None,
               require_identity=False, generate=None, plain_generate=None, log=log, progress_every=PROGRESS_EVERY):
    """Record (and for train, branch) each prompt of `prompts` (already selected for this shard, in order).

    Returns dict(records, branches, identity_checked: lines written by this call, failures: a list of
    identity or branch problems, prompts, candidates, branch_lines). A decoder exception stops the loop;
    the next start resumes.
    """
    if split not in SPLITS:
        raise ValueError(f'unknown split {split}')
    branches = branches or dict(BRANCHES)
    generate = generate or ADM.generate_with_admission
    if require_identity and plain_generate is None:
        from dflash.model import dflash_generate as plain_generate
    out = Path(output_dir)
    rpath, bpath = record_path(out, split, shard, num_shards), branch_path(out, shard, num_shards)
    ipath = identity_path(out, split, shard, num_shards)
    by_id = {p['prompt_id']: p for p in prompts}
    records = read_lines(rpath, lambda r: r['prompt_id'], log)
    for pid, rec in records.items():
        p = by_id.get(pid)
        if p is None or rec['split'] != split or rec['input_hash'] != F.input_hash(prompt_tensor(p)):
            raise ValueError(f'{rpath}: line for {pid} is not for a prompt of this shard (or its input differs)')
    done = read_lines(bpath, lambda r: (r['prompt_id'], r['cid']), log) if split == 'train' else {}
    identity = read_lines(ipath, lambda r: r['prompt_id'], log) if require_identity else {}
    hook = RecordingHook(token_class)
    cuda = target.device.type == 'cuda'
    stats = dict(records=0, branches=0, identity_checked=0, failures=[], prompts=len(prompts), candidates=0,
                 branch_lines=0)
    tokens, started = [], time.time()
    files = Appender()
    log(f'{split} shard {shard}/{num_shards}: {len(prompts)} prompts, {len(records)} record lines and '
        f'{len(done)} branch lines before this start')
    try:
        for i, p in enumerate(prompts, 1):
            pid = p['prompt_id']
            try:
                rec = records.get(pid)
                if rec is None:
                    ids = prompt_tensor(p)
                    output_ids, lengths, seconds = decode(generate, target, drafter, ids, hook,
                                                          max_new_tokens=max_new_tokens, stop_token_ids=stop_token_ids,
                                                          block_size=block_size)
                    rec, feats = make_record(p, hook, output_ids, lengths, seconds, stop_token_ids, hidden_size)
                    if hook.clipped:
                        log(f'WARNING: {pid}: {hook.clipped} hidden-state values outside the float16 range were clipped')
                    write_npz(feature_path(out, split, pid), **feats)
                    files.write(rpath, rec)
                    records[pid] = rec
                    stats['records'] += 1
                elif not feature_path(out, split, pid).is_file():
                    raise FileNotFoundError(f'{feature_path(out, split, pid)} is missing for an existing record line')
                if require_identity and pid not in identity:
                    plain_ids, _, _ = decode(plain_generate, target, drafter, prompt_tensor(p), None,
                                             max_new_tokens=max_new_tokens, stop_token_ids=stop_token_ids,
                                             block_size=block_size)
                    line = dict(prompt_id=pid, identical=plain_ids == rec['output_ids'], output_tokens=rec['output_tokens'],
                                plain_output_tokens=len(plain_ids),
                                first_difference=first_difference(plain_ids, rec['output_ids']))
                    files.write(ipath, line)
                    identity[pid] = line
                    stats['identity_checked'] += 1
                if require_identity and not identity[pid]['identical']:
                    stats['failures'].append(f"{pid}: recording output differs from the plain official decoder "
                                             f"(first difference at {identity[pid]['first_difference']})")
                if split == 'train':
                    cands = rec['candidates']
                    for pick in sample_branches(cands, branches[p['domain']], pid):
                        key = (pid, pick['cid'])
                        line = done.get(key)
                        if line is None:
                            cand = cands[pick['cid']]
                            bhook = BranchHook(cand)
                            output_ids, lengths, seconds = decode(generate, target, drafter, prompt_tensor(p), bhook,
                                                                  max_new_tokens=max_new_tokens,
                                                                  stop_token_ids=stop_token_ids, block_size=block_size)
                            line = make_branch(p, rec, cand, pick, bhook, output_ids, lengths, seconds, stop_token_ids)
                            if not line['admitted']:
                                log(f'WARNING: {pid} cid {cand["cid"]}: no admission at round {cand["round"]} '
                                    f'(checks {bhook.checks})')
                            files.write(bpath, line)
                            done[key] = line
                            stats['branches'] += 1
                        stats['branch_lines'] += 1
                        if not (line['admitted'] and line['prefix_identical']):
                            stats['failures'].append(f"{pid} cid {line['cid']}: admitted {line['admitted']}, "
                                                     f"prefix_identical {line['prefix_identical']}")
            except Exception as e:
                message = f'STOP: {type(e).__name__} on {split} {pid} ({len(p["input_ids"])} input tokens): {e}'
                if cuda and isinstance(e, torch.cuda.OutOfMemoryError):
                    message += (f' [allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, '
                                f'reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB]')
                log(message)
                raise
            stats['candidates'] += len(rec['candidates'])
            tokens.append(rec['output_tokens'])
            if i % progress_every == 0 or i == len(prompts):
                peak = f' | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB' if cuda else ''
                log(f'{split} shard {shard}/{num_shards}: {i}/{len(prompts)} prompts | written: {stats["records"]} records, '
                    f'{stats["branches"]} branches | candidates per prompt {stats["candidates"] / i:.1f} | mean output '
                    f'tokens {statistics.fmean(tokens):.1f} | problems {len(stats["failures"])} | elapsed '
                    f'{dt.timedelta(seconds=int(time.time() - started))}{peak}')
    finally:
        files.close()
    return stats


# ---------------------------------------------------------------------------
# Manifest, plan, CLI
# ---------------------------------------------------------------------------

def settings(max_new_tokens, branches):
    return dict(max_new_tokens=max_new_tokens, block_size=BLOCK_SIZE, label_max_gap=LABEL_MAX_GAP, k_min=K_MIN,
                branches=dict(branches), tiers=list(TIERS), seed=SEED)


def build_manifest(a, branches, prompts_sha256, stop_token_ids, vendor_revision, gpu):
    from importlib.metadata import version
    sources = {role: common.model_source(name) for role, name in (('target', 'Qwen3-4B'), ('drafter', 'Qwen3-4B-DFlash-b16'))}
    return dict(
        kind='vd-v1-d1-labels',
        settings=settings(a.max_new_tokens, branches),
        models={role: dict(repo_id=s['repo_id'], revision=s['revision']) for role, s in sources.items()},
        vendor_revision=vendor_revision,
        prompts_sha256=prompts_sha256,
        versions={x: version(x) for x in ('torch', 'transformers', 'tokenizers')},
        gpu=gpu,
        decoder=dict(function='admission.generate_with_admission', temperature=0.0, enable_thinking=False,
                     stop_token_ids=list(stop_token_ids), attention_implementation=F.ATTENTION, dtype='bfloat16',
                     branch_config=branch_config().to_dict(), gap_tolerance=GAP_TOLERANCE),
        prompts_file=str(a.prompts),
        model_dirs={role: s['local_dir'] for role, s in sources.items()},
        started_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        host=socket.gethostname(),
        record_keys=list(RECORD_KEYS), round_keys=list(ROUND_KEYS), candidate_keys=list(CANDIDATE_KEYS),
        branch_keys=list(BRANCH_KEYS), feature_keys=list(FEATURE_KEYS),
        note=('Candidates: first mismatch of a round with gap <= label_max_gap, omega >= k_min and the admitted '
              'token inside the strict output (offset < output_tokens). Acceptance lengths include the bonus token. '
              'The "seconds" fields are wall time with other processes on the same GPU, not speed results.'))


def ensure_manifest(path, manifest):
    """vd_v1_fullset.ensure_manifest (written once with a hard link), then the other keys of MANIFEST_KEYS."""
    existing = F.ensure_manifest(path, manifest)
    diff = [k for k in MANIFEST_KEYS if existing.get(k) != manifest.get(k)]
    if diff:
        raise F.ManifestMismatch(f'{path} exists with different {", ".join(diff)}; '
                                 'use another --output-dir or the same settings')
    return existing


def estimate(counts, branches, split):
    """Planned generated tokens per domain: L_domain x (1 + B) for train, L_domain for dev."""
    return {d: n * PLAN_LENGTHS[d] * (1 + (branches[d] if split == 'train' else 0)) for d, n in counts.items()}


def describe_plan(rows, mine, a, branches, output, log=log):
    """The dry-run plan: prompts, branches and the token and GPU-time estimate."""
    def count(part):
        return {d: sum(r['domain'] == d for r in part) for d in DOMAINS}
    split_rows = select(rows, a.split, 0, 1, a.limit)
    every, here = count(split_rows), count(mine)
    log(f'{a.split} split: {len(split_rows)} prompts ({", ".join(f"{d} {n}" for d, n in every.items())}); '
        f'shard {a.shard}/{a.num_shards}: {len(mine)} prompts ({", ".join(f"{d} {n}" for d, n in here.items())})')
    log(f'first prompts of this shard: {", ".join(r["prompt_id"] for r in mine[:5])}')
    for d in DOMAINS:
        b = branches[d] if a.split == 'train' else 0
        log(f'  {d}: {here[d]} prompts x (1 recording + up to {b} branches) = {here[d] * (1 + b)} decoder calls; '
            f'planning length {PLAN_LENGTHS[d]} tokens')
    tok_all, tok_here = estimate(every, branches, a.split), estimate(here, branches, a.split)
    if a.split == 'train':
        log(f'estimate, all shards: {sum(tok_all.values()):,} generated tokens '
            f'({", ".join(f"{d} {v:,}" for d, v in tok_all.items())}); at {RATE_PARALLEL:g} tok/s for {PARALLEL} '
            f'parallel processes: {sum(tok_all.values()) / RATE_PARALLEL / 3600:.2f} h wall time')
        rate, how = ((RATE_PARALLEL / PARALLEL, f'one of {PARALLEL} parallel processes') if a.num_shards > 1
                     else (RATE_ONE, 'one process alone'))
        log(f'estimate, this shard: {sum(tok_here.values()):,} tokens; at {rate:.0f} tok/s ({how}): '
            f'{sum(tok_here.values()) / rate / 3600:.2f} h')
        log('note: B_eff = B is an upper bound; a short output has fewer than B candidates, so it gives fewer branches')
    else:
        log(f'estimate, this shard: {sum(tok_here.values()):,} tokens; at {RATE_ONE:g} tok/s (one process): '
            f'{sum(tok_here.values()) / RATE_ONE / 60:.1f} min')
    dev = count(select(rows, 'dev'))
    tok_dev = sum(estimate(dev, branches, 'dev').values())
    log(f'dev recording estimate: {sum(dev.values())} prompts ({", ".join(f"{d} {n}" for d, n in dev.items())}), no '
        f'branches: {tok_dev:,} tokens; one process at {RATE_ONE:g} tok/s: {tok_dev / RATE_ONE / 60:.1f} min')
    recs = read_lines(record_path(output, a.split, a.shard, a.num_shards), lambda r: r['prompt_id'], log, repair=False)
    br = read_lines(branch_path(output, a.shard, a.num_shards), lambda r: (r['prompt_id'], r['cid']), log,
                    repair=False) if a.split == 'train' else {}
    ids = {r['prompt_id'] for r in mine}
    log(f'existing lines in {output}: records {len(set(recs) & ids)}/{len(mine)}, branches {len(br)}')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='vd-v1 D1: strict recording runs and single-admission branches.')
    p.add_argument('--split', choices=SPLITS, default='train', help='dev = recording only, no branches')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--limit', type=int, help='First L prompts of the split in order (before the shard rule)')
    p.add_argument('--branches', type=int, help='B for all domains (default: gsm8k 8, math 8, mbpp 16)')
    p.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    p.add_argument('--prompts', default=str(PROMPTS))
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    p.add_argument('--require-identity', action='store_true',
                   help='Also run the plain official decoder; exit 4 if an output or a branch fails the identity checks')
    p.add_argument('--dry-run', action='store_true', help='CPU only: prompts, branches, estimate; no model')
    a = p.parse_args(argv)
    if a.max_new_tokens < 1 or (a.limit is not None and a.limit < 1) or (a.branches is not None and a.branches < 1):
        p.error('--max-new-tokens, --limit and --branches must be positive')
    if a.num_shards < 1 or not 0 <= a.shard < a.num_shards:
        p.error('--shard must be in [0, --num-shards)')
    return a


def main(argv=None):
    a = parse_args(argv)
    output = common.ROOT / a.output_dir
    rows, sha = load_prompts(a.prompts)
    branches = budgets(a.branches)
    mine = select(rows, a.split, a.shard, a.num_shards, a.limit)
    vendor_revision = common.vendor_revision()
    log(f'vd-v1 D1 labels | split {a.split} | shard {a.shard}/{a.num_shards} | limit {a.limit} | branches '
        f'{", ".join(f"{d} {b}" for d, b in branches.items())} | cap {a.max_new_tokens} | block {BLOCK_SIZE} | '
        f'label max gap {LABEL_MAX_GAP:g} | k_min {K_MIN} | vendor {vendor_revision} | prompts {a.prompts} '
        f'(sha256 {sha[:16]}) | output {output}')
    if a.dry_run:
        describe_plan(rows, mine, a, branches, output)
        log('dry run: no model load, no GPU, nothing written')
        return 0
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; use --dry-run on a CPU host')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE))
    stop_token_ids = [tokenizer.eos_token_id]
    manifest = build_manifest(a, branches, sha, stop_token_ids, vendor_revision, torch.cuda.get_device_name(0))
    try:
        ensure_manifest(output / 'manifest.json', manifest)
    except F.ManifestMismatch as e:
        log(f'STOP: {e}')
        sys.exit(EXIT_MANIFEST)
    log(f'GPU {torch.cuda.get_device_name(0)}; stop ids {stop_token_ids}; loading models')
    target, drafter = F.load_models()
    log(f'models loaded; allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB')
    stats = run_labels(target, drafter, mine, output, split=a.split, stop_token_ids=stop_token_ids,
                       hidden_size=int(target.config.hidden_size), shard=a.shard, num_shards=a.num_shards,
                       branches=branches, max_new_tokens=a.max_new_tokens, token_class=ADM.token_class_fn(tokenizer),
                       require_identity=a.require_identity)
    log(f'{a.split} shard {a.shard}/{a.num_shards} complete: {stats["records"]} records, {stats["branches"]} branches, '
        f'{stats["identity_checked"]} identity checks written by this start; {stats["branch_lines"]} branch lines for '
        f'these prompts; problems {len(stats["failures"])}; peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    for message in stats['failures'][:20]:
        log(f'problem: {message}')
    code = exit_code(stats, a.require_identity)
    if code:
        log(f'STOP: identity checks failed ({len(stats["failures"])} problems)')
        sys.exit(code)
    return 0


def exit_code(stats, require_identity):
    """4 when --require-identity and any identity or branch check failed, else 0."""
    return EXIT_IDENTITY if require_identity and stats['failures'] else 0


if __name__ == '__main__':
    main()
