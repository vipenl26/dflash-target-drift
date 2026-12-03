"""drafter-rollouts-v1, step B: new rollout source runs for drafter training (plan section 5, item 1).

The script makes one source run per mode from the SAME prompts as the co-align-v1 source run (8,491 prompts:
8,443 train, 48 validation). Only the train partition gets new text. The dev rows (every partition that is not
"train": validation, monitor) are copied byte for byte from the source rollouts, in the source order. Thus
train_drafter.py's in-training evaluation (levers_train.Evaluator: the dev rows, shuffled with the config seed)
selects and scores the same rows as for drafter-auf.

Modes (text after the prompt, cap --max-new-tokens 512, stop ids 151645 and 151643 as in co-align-v1):

* sample: the original target samples with temperature 0.8 and top-p 1.0 (plain temperature sampling, no
  top-k). Decoder: scripts/ov_t_sampler.py (batched, about 7x faster than HF generate). Seed: the sampler has
  one random generator per batch, so the seed is per batch: seed x 1000003 + the first 8 hex digits of
  sha256(first prompt id of the batch) (the ov_t_data.py rule). The batch plan is fixed: the rows of the shard
  (after --limit), sorted by (domain, prompt length, id), cut into --batch-prompts rows. A resume uses the same
  plan, so a batch keeps its rows and its seed. A partly written batch runs again; only its missing rows are
  written. With --batch-prompts 1 the seed is per prompt.
* delta4: the deployed stack. admission.generate_with_admission (the pinned official decoder plus the
  admission hook) with --rule (default configs/vd-v1/delta-4-k1-m2-ledger.json), block 16, greedy, drafter
  --drafter (default: co-align-v1 drafter-auf checkpoint-006280). Each record keeps the admissions per round
  (as the full-set harness records them) and the admission summary.
* free: the drafter's blocks are all accepted without a check. The same decoder with FreeHook, an admission
  hook that accepts every draft position. The target still runs one forward per round: it gives the drafter
  features and the first token of the next block (the decoder's bonus token after a fully accepted block).
  Thus each round commits 15 drafter tokens and 1 target token. The decoder stops at a stop id (also a stop id
  that the drafter proposes) or at the cap. Each record counts the draft positions where the drafter token
  differs from the target's argmax (free.mismatches).

Layout (data root = common.DATA unless --data-root; levers_train.load_rollouts and train_drafter.py
--source-run read it unchanged):

* <run>/shards/rollouts.shard<K>of<N>.jsonl and meta.shard<K>of<N>.json: written by the collect step (one
  process per shard). Train row j (prompts.jsonl order) belongs to shard j % N. A restart drops a truncated
  last line and skips the prompt ids that exist. A meta file with other settings stops the run.
* --merge (CPU): <run>/prompts.jsonl (a byte copy of the source prompts), <run>/rollouts.jsonl (the source dev
  lines verbatim, then the new train records in prompts order) and <run>/manifest.json (mode, drafter sha256,
  rule, temperature, seed, counts, source run, file hashes).

Train record keys: prompt_id, partition, step (0), output_ids, completed, trace, source (the co-align-v1
schema), plus mode, admissions and per-mode fields (sample: seed, batch; delta4: rounds, admission; free:
rounds, free).

Other source runs: --source-run <run> reads <data root>/<run>/prompts.jsonl and rollouts.jsonl (the dev lines only
are needed), e.g. dflash10-v1 (scripts/dflash10_prompts.py, 80,000 train rows). --experiment-id sets the label in
the record "source" field and in the shard settings (default drafter-rollouts-v1); the merge takes it from there.

Smoke: --limit L takes the first L train rows of each shard (the run name gets "-smoke" unless --run is given).
--dry-run loads no model and writes nothing: it prints the plan and the counts.

DSpark drafter (2026-11-23, docs/dspark-rollouts-plan-2026-11-23.md): --drafter-kind dspark with --drafter <DSpark
directory> (official deepseek-ai/dspark_qwen3_4b_block7) runs modes delta4 and free with
dspark_speculation.dspark_generate (the official DFlash loop with DSpark proposals; same hooks). The drafter shares the
target's embedding and lm_head (dspark_model.load_dspark_shared, checked bit for bit). A round verifies the current token +
7 drafts, so the settings have block_size 8 and drafter_kind "dspark". Free mode: 7 drafter + 1 target token per round.
--drafter-kind dflash (the default) keeps every old command and its shard settings byte for byte.

Decode injection (tests): collect_rows() takes a decode function row -> record fields; collect_sample() takes
a sample function (list of prompt id lists, seed) -> [(tokens, complete)]. make_dflash_decode() builds the
delta4 and free decode functions around any `generate` with the admission= protocol of
admission.generate_with_admission.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
MODES = ('sample', 'delta4', 'free')
DRAFTER_KINDS = ('dflash', 'dspark')
DSPARK_DRAFTS = 7  # drafts per round of the released DSpark checkpoint (verify block 8)
SOURCE_RUN = 'co-align-v1'
STOP_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>: the co-align-v1 collect stop ids (generation_config eos)
MAX_NEW_TOKENS = 512
BLOCK_SIZE = 16
TEMPERATURE = 0.8
TOP_P = 1.0
SEED = 17
BATCH_PROMPTS = 64
DEFAULT_RULE = 'configs/vd-v1/delta-4-k1-m2-ledger.json'
DEFAULT_DRAFTER = common.MODELS / 'target-drift' / 'co-align-v1' / 'drafter-auf' / 'checkpoint-006280'
EXPERIMENT_ID = 'drafter-rollouts-v1'
PROGRESS_EVERY = 50
# Settings that must agree between the shards of one run (and on a resume).
META_KEYS = ('mode', 'source_run', 'max_new_tokens', 'stop_ids', 'num_shards', 'limit', 'block_size', 'temperature',
             'top_p', 'seed', 'batch_prompts', 'drafter', 'rule', 'drafter_kind')  # drafter_kind: absent for dflash


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC | {now.astimezone(IST):%H:%M:%S} IST'


def stamp_dict():
    now = dt.datetime.now(dt.timezone.utc)
    return dict(utc=now.strftime('%Y-%m-%d %H:%M:%S UTC'), ist=now.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- source run and selection

def load_source(data_root, source_run, need_rollouts=True):
    """(prompt rows in file order, raw dev rollout lines in source order, info).

    Dev lines are the source rollout lines whose partition is not "train"; they are kept as raw bytes.
    """
    folder = Path(data_root) / source_run
    prompts_path, rollouts_path = folder / 'prompts.jsonl', folder / 'rollouts.jsonl'
    if not prompts_path.is_file():
        raise FileNotFoundError(f'source prompts missing: {prompts_path}')
    rows = read_jsonl(prompts_path)
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{prompts_path}: repeated prompt ids')
    info = dict(prompts_file=str(prompts_path), prompts_sha256=file_sha256(prompts_path), rollouts_file=str(rollouts_path))
    dev_lines = None
    if rollouts_path.is_file():
        data = rollouts_path.read_bytes()
        info['rollouts_sha256'] = sha256_bytes(data)
        dev_lines = []
        for raw in data.split(b'\n'):
            if raw.strip() and json.loads(raw)['partition'] != 'train':
                dev_lines.append(raw)
    elif need_rollouts:
        raise FileNotFoundError(f'source rollouts missing: {rollouts_path}')
    manifest = folder / 'manifest.json'
    if manifest.is_file():
        info['manifest_sha256'] = file_sha256(manifest)
    return rows, dev_lines, info


def train_rows(rows):
    return [r for r in rows if r['partition'] == 'train']


def shard_rows(rows, shard, num_shards, limit=None):
    """Train rows of one shard (train row j belongs to shard j % N), at most `limit` (the first ones)."""
    mine = [r for j, r in enumerate(train_rows(rows)) if j % num_shards == shard]
    return mine[:limit] if limit else mine


def selected_rows(rows, num_shards, limit=None):
    """Every train row that the run must hold (all shards), in prompts order."""
    keep = {r['id'] for k in range(num_shards) for r in shard_rows(rows, k, num_shards, limit)}
    return [r for r in train_rows(rows) if r['id'] in keep]


def batch_seed(seed, first_id):
    return seed * 1000003 + int(hashlib.sha256(first_id.encode()).hexdigest()[:8], 16)


def batch_plan(rows, batch_prompts, seed):
    """Fixed sampling batches: [(batch index, seed, rows)] from the rows of one shard."""
    order = sorted(rows, key=lambda r: (r['domain'], len(r['input_ids']), r['id']))
    plan = []
    for b in range(0, len(order), batch_prompts):
        part = order[b:b + batch_prompts]
        plan.append((b // batch_prompts, batch_seed(seed, part[0]['id']), part))
    return plan


# ---------------------------------------------------------------- shard files

def shard_path(data_root, run, shard, num_shards):
    return Path(data_root) / run / 'shards' / f'rollouts.shard{shard}of{num_shards}.jsonl'


def meta_path(data_root, run, shard, num_shards):
    return Path(data_root) / run / 'shards' / f'meta.shard{shard}of{num_shards}.json'


def read_done(path, repair=True):
    """{prompt_id: record} of the complete lines of a shard file. A truncated last line is dropped (and cut from
    the file when `repair`). The last line of a repeated id wins."""
    path = Path(path)
    if not path.is_file():
        return {}
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    if end < len(data):
        log(f'{path}: drop a truncated last line ({len(data) - end} bytes); this run does that prompt again')
        if repair:
            with open(path, 'r+b') as f:
                f.truncate(end)
    done = {}
    for raw in data[:end].split(b'\n'):
        if raw.strip():
            rec = json.loads(raw)
            done[rec['prompt_id']] = rec
    return done


def ensure_meta(path, meta):
    """Write the shard meta once; stop if one with other settings exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        old = json.loads(path.read_text())
        diff = [k for k in META_KEYS if old.get('settings', {}).get(k) != meta['settings'].get(k)]
        if diff:
            raise SystemExit(f'{path} exists with other settings ({", ".join(diff)}); use another --run or the same '
                             'settings')
        old.setdefault('starts', []).append(meta['starts'][-1])
        meta = old
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(meta, indent=2) + '\n')
    tmp.replace(path)
    return meta


def base_record(row, mode, output_ids, stop_ids, experiment_id=EXPERIMENT_ID):
    out = list(output_ids)
    return dict(prompt_id=row['id'], partition=row['partition'], step=0, output_ids=out,
                completed=bool(out) and out[-1] in set(stop_ids), source=f'{experiment_id} {mode}', mode=mode)


# ---------------------------------------------------------------- collect loops (decode functions are injected)

def collect_rows(todo, decode, out_path, mode, stop_ids, log=log, experiment_id=EXPERIMENT_ID):
    """delta4 and free: one decode call per row; append one line per row (flushed). Returns lines written.

    decode(row) -> dict with output_ids and the mode's extra fields (trace, rounds, admissions, ...).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started, tokens = time.time(), 0
    with out_path.open('a') as f:
        for k, row in enumerate(todo, 1):
            got = dict(decode(row))
            rec = base_record(row, mode, got.pop('output_ids'), stop_ids, experiment_id)
            rec.update(got)
            rec.setdefault('admissions', [])
            f.write(json.dumps(rec, separators=(',', ':')) + '\n')
            f.flush()
            tokens += len(rec['output_ids'])
            if k % PROGRESS_EVERY == 0 or k == len(todo):
                rate = (time.time() - started) / k
                log(f'{mode}: {k}/{len(todo)} prompts | {rate:.2f} s per prompt | {tokens / k:.0f} mean output '
                    f'tokens | eta {rate * (len(todo) - k) / 60:.1f} min')
    return len(todo)


def collect_sample(plan, done, sample, out_path, stop_ids, max_new_tokens, log=log, experiment_id=EXPERIMENT_ID):
    """sample mode: one sampler call per batch of the fixed plan; batches with every row done are skipped.

    sample(list of prompt token lists, seed) -> [(tokens, complete)] (ov_t_sampler.sample convention).
    Returns lines written.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written, started, tokens = 0, time.time(), 0
    todo = [(b, s, rows) for b, s, rows in plan if any(r['id'] not in done for r in rows)]
    log(f'sample: {len(plan)} batches in the plan, {len(todo)} to run')
    with out_path.open('a') as f:
        for k, (b, seed, rows) in enumerate(todo, 1):
            got = sample([r['input_ids'] for r in rows], seed)
            if len(got) != len(rows):
                raise RuntimeError(f'sampler returned {len(got)} rows for {len(rows)} prompts')
            for row, (seq, complete) in zip(rows, got):
                if row['id'] in done:
                    continue
                seq = list(seq)[:max_new_tokens]
                rec = base_record(row, 'sample', seq, stop_ids, experiment_id)
                if bool(complete) != rec['completed']:
                    raise RuntimeError(f'{row["id"]}: sampler complete flag {complete} but completed {rec["completed"]}')
                rec.update(trace=None, admissions=[], seed=seed, batch=dict(index=b, size=len(rows)))
                f.write(json.dumps(rec, separators=(',', ':')) + '\n')
                written += 1
                tokens += len(seq)
            f.flush()
            if k % 5 == 0 or k == len(todo):
                el = time.time() - started
                log(f'sample: batch {k}/{len(todo)} | {written} rows | {tokens / max(el, 1e-9):.0f} tokens/s | '
                    f'eta {el / k * (len(todo) - k) / 60:.1f} min')
    return written


# ---------------------------------------------------------------- decoders

class FreeHook:
    """Admission hook that accepts every draft position (no check). Same protocol as admission.AdmissionHook:
    hook(logits, block_ids, posterior, hidden_states, start) -> accepted draft tokens; rounds as the full-set
    harness reads them (accepted, strict_accepted, admissions, kl_eq) plus mismatches: draft positions where
    the drafter token differs from the target argmax after the same block prefix."""

    judge = None

    def __init__(self):
        self.reset()

    def reset(self):
        self.rounds = []
        self.judge_calls = 0
        self.judge_seconds = 0.0

    def __call__(self, logits, block_ids, posterior, hidden_states, start=0):
        exact = block_ids[0, 1:].eq(posterior[0, :-1]).tolist()
        strict = next((i for i, e in enumerate(exact) if not e), len(exact))
        accepted = len(exact)
        self.rounds.append(dict(start=int(start), accepted=accepted, strict_accepted=strict, admissions=[],
                                kl_eq=0.0, mismatches=sum(1 for e in exact if not e)))
        return accepted


def make_dflash_decode(mode, target, drafter, *, cfg=None, generate=None, max_new_tokens=MAX_NEW_TOKENS,
                       stop_ids=STOP_IDS, block_size=BLOCK_SIZE):
    """decode(row) for delta4 (AdmissionHook with cfg) or free (FreeHook). `generate` defaults to
    admission.generate_with_admission. The call and its checks are vd_v1_fullset.generate_one."""
    import torch
    import admission as ADM
    import vd_v1_fullset as F
    generate = generate or ADM.generate_with_admission
    if mode == 'delta4':
        if cfg is None:
            raise ValueError('delta4 needs an admission config')
        hook = ADM.AdmissionHook(cfg)
    elif mode == 'free':
        hook = FreeHook()
    else:
        raise ValueError(f'no DFlash decoder for mode {mode}')
    device = next(target.parameters()).device

    def decode(row):
        ids = torch.tensor([row['input_ids']], dtype=torch.long)
        prompt = dict(dataset=EXPERIMENT_ID, index=0, input_ids=ids.to(device),
                      input_hash=sha256_bytes(ids.numpy().tobytes()), input_tokens=int(ids.shape[1]))
        rec = F.generate_one(generate, target, drafter, prompt, mode, hook, max_new_tokens=max_new_tokens,
                             stop_token_ids=list(stop_ids), block_size=block_size)
        out = dict(output_ids=rec['output_ids'], trace=rec['acceptance_lengths'], rounds=rec['rounds'],
                   seconds=rec['seconds'])
        if mode == 'delta4':
            out.update(admission=rec['admission'], admissions=rec['admissions'])
        else:
            drafted = sum(r['accepted'] for r in hook.rounds)
            mism = sum(r['mismatches'] for r in hook.rounds)
            out.update(admissions=[], free=dict(drafted=drafted, mismatches=mism,
                                                target_agreement=1 - mism / drafted if drafted else None,
                                                strict_tokens_per_round=sum(r['strict_accepted'] + 1 for r in hook.rounds)
                                                / max(len(hook.rounds), 1)))
        return out
    return decode


def load_target_only():
    """The pinned target as vd_v1_fullset.load_models loads it (bf16, sdpa, cuda:0), without a drafter."""
    import torch
    import vd_v1_fullset as F
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    return AutoModelForCausalLM.from_pretrained(str(common.BASE), attn_implementation=F.ATTENTION,
                                                dtype=torch.bfloat16).to('cuda:0').eval()


def make_sampler(model, pad_id, temperature, max_new_tokens, stop_ids):
    import ov_t_sampler

    def sample(prompts, seed):
        return ov_t_sampler.sample(model, prompts, temperature=temperature, max_new=max_new_tokens,
                                   stop_ids=tuple(stop_ids), pad_id=pad_id, seed=seed)
    return sample


# ---------------------------------------------------------------- settings

def settings(a, drafter_info=None, rule_info=None):
    s = dict(mode=a.mode, source_run=a.source_run, max_new_tokens=a.max_new_tokens, stop_ids=list(STOP_IDS),
             num_shards=a.num_shards, limit=a.limit, block_size=None, temperature=None, top_p=None, seed=None,
             batch_prompts=None, drafter=drafter_info, rule=rule_info, experiment_id=a.experiment_id)
    if a.mode == 'sample':
        s.update(temperature=a.temperature, top_p=a.top_p, seed=a.seed, batch_prompts=a.batch_prompts,
                 decoder='scripts/ov_t_sampler.py (plain temperature sampling; top-p 1.0 = no truncation)',
                 seed_rule='per batch: seed x 1000003 + int(sha256(first prompt id)[:8], 16); fixed batch plan')
    elif getattr(a, 'drafter_kind', 'dflash') == 'dspark':
        s.update(drafter_kind='dspark', block_size=DSPARK_DRAFTS + 1, temperature=0.0,
                 decoder='dspark_speculation.dspark_generate (official DFlash loop, DSpark proposals, + admission hook)',
                 hook='admission.AdmissionHook(rule)' if a.mode == 'delta4' else
                 f'dr_v1_collect.FreeHook (every draft position accepted; {DSPARK_DRAFTS} drafter + 1 target token per round)')
    else:
        s.update(block_size=BLOCK_SIZE, temperature=0.0,
                 decoder='admission.generate_with_admission (pinned official DFlash decoder + admission hook)',
                 hook='admission.AdmissionHook(rule)' if a.mode == 'delta4' else
                 'dr_v1_collect.FreeHook (every draft position accepted; 15 drafter + 1 target token per round)')
    return s


def rule_info(path):
    import admission as ADM
    p = Path(path) if Path(path).is_absolute() else common.ROOT / path
    cfg = ADM.AdmissionConfig.from_file(p)
    return cfg, dict(file=str(path), sha256=file_sha256(p), config=cfg.to_dict())


def drafter_info(path, with_hash=True, kind='dflash'):
    p = Path(path)
    d = dict(path=str(p.resolve()))
    if with_hash:
        d['sha256'] = file_sha256(p / 'model.safetensors')
    if kind == 'dspark':  # the official checkpoint identity (configs/model-sources.json); dflash records stay as before
        d['source'] = {k: v for k, v in common.model_source('dspark_qwen3_4b_block7').items() if k != 'local_dir'}
    return d


def load_dspark_pair(path):
    """The pinned target (load_target_only) and the DSpark drafter with the target's embedding and lm_head."""
    from dspark_model import load_dspark_shared
    target = load_target_only()
    drafter = load_dspark_shared(str(path), target)
    if drafter.block_size != DSPARK_DRAFTS:
        raise SystemExit(f'DSpark block size {drafter.block_size}, expected {DSPARK_DRAFTS}')
    return target, drafter


# ---------------------------------------------------------------- merge

def merge(data_root, run, source_run, num_shards, limit=None, log=log):
    """Shard files -> prompts.jsonl, rollouts.jsonl, manifest.json. Returns the manifest. Stops (SystemExit) when a
    shard meta is missing or differs, or a selected train row has no record."""
    data_root = Path(data_root)
    rows, dev_lines, src = load_source(data_root, source_run)
    metas = []
    for k in range(num_shards):
        mp = meta_path(data_root, run, k, num_shards)
        if not mp.is_file():
            raise SystemExit(f'shard meta missing: {mp}')
        metas.append(json.loads(mp.read_text()))
    first = metas[0]['settings']
    for k, m in enumerate(metas[1:], 1):
        diff = [x for x in META_KEYS if m['settings'].get(x) != first.get(x)]
        if diff:
            raise SystemExit(f'shard {k} settings differ from shard 0: {diff}')
    if first['source_run'] != source_run or first['num_shards'] != num_shards or first['limit'] != limit:
        raise SystemExit(f'merge arguments (source {source_run}, shards {num_shards}, limit {limit}) differ from the '
                         f'shard settings ({first["source_run"]}, {first["num_shards"]}, {first["limit"]})')
    got = {}
    for k in range(num_shards):
        got.update(read_done(shard_path(data_root, run, k, num_shards), repair=False))
    want = selected_rows(rows, num_shards, limit)
    missing = [r['id'] for r in want if r['id'] not in got]
    if missing:
        raise SystemExit(f'{len(missing)} selected train prompts have no rollout (first {missing[:3]})')
    extra = sorted(set(got) - {r['id'] for r in want})
    if extra:
        raise SystemExit(f'{len(extra)} shard records are not selected train prompts (first {extra[:3]})')
    dev_ids = [json.loads(x)['prompt_id'] for x in dev_lines]
    table = {r['id']: r for r in rows}
    unknown = [i for i in dev_ids if i not in table]
    if unknown:
        raise SystemExit(f'dev rollouts without a prompt row: {unknown[:3]}')
    dev_set = set(dev_ids)
    no_dev = [r['id'] for r in rows if r['partition'] != 'train' and r['id'] not in dev_set]
    if no_dev:
        raise SystemExit(f'{len(no_dev)} dev prompts have no source rollout (first {no_dev[:3]})')
    out = data_root / run
    prompts_bytes = (data_root / source_run / 'prompts.jsonl').read_bytes()
    train_text = b''.join(json.dumps(got[r['id']], separators=(',', ':')).encode() + b'\n' for r in want)
    rollouts_bytes = b''.join(x + b'\n' for x in dev_lines) + train_text
    for name, data in (('prompts.jsonl', prompts_bytes), ('rollouts.jsonl', rollouts_bytes)):
        tmp = out / f'.{name}.{os.getpid()}.tmp'
        tmp.write_bytes(data)
        tmp.replace(out / name)
    recs = [got[r['id']] for r in want]
    n_out = [len(r['output_ids']) for r in recs]
    stats = dict(train_rollouts=len(recs), completed=sum(bool(r['completed']) for r in recs),
                 at_cap=sum(1 for n in n_out if n >= first['max_new_tokens']),
                 output_tokens=sum(n_out), mean_output_tokens=sum(n_out) / len(n_out) if n_out else None,
                 trainable_rows_768=sum(1 for r in recs if len(table[r['prompt_id']]['input_ids']) + len(r['output_ids'])
                                        <= 768 and len(r['output_ids']) >= 8))
    if first['mode'] in ('delta4', 'free'):
        rounds = sum(r['rounds'] for r in recs)
        committed = sum(sum(r['trace']) for r in recs)
        stats.update(rounds=rounds, tokens_per_round=committed / rounds if rounds else None)
    if first['mode'] == 'delta4':
        adm = sum(r['admission']['admissions'] for r in recs)
        com = sum(r['admission']['committed_tokens'] for r in recs)
        stats.update(admissions=adm, admissions_per_100=100 * adm / com if com else None)
    if first['mode'] == 'free':
        drafted = sum(r['free']['drafted'] for r in recs)
        mism = sum(r['free']['mismatches'] for r in recs)
        stats.update(free_drafted=drafted, free_mismatches=mism, target_agreement=1 - mism / drafted if drafted else None)
    counts = {}
    for r in rows:
        if r['partition'] != 'train' or r['id'] in got:
            key = f"{r['source']}/{r['partition']}"
            counts[key] = counts.get(key, 0) + 1
    manifest = dict(
        experiment_id=first.get('experiment_id', EXPERIMENT_ID), kind='dr-v1-collect', run=run, mode=first['mode'],
        source_run=source_run,
        source=src, settings=first, drafter=first.get('drafter'), rule=first.get('rule'),
        temperature=first.get('temperature'), top_p=first.get('top_p'), seed=first.get('seed'),
        prompts=len(rows), dev_rows_copied=len(dev_lines),
        dev_rows_note='every source rollout line whose partition is not train, copied byte for byte in source order',
        counts=counts, stats=stats, prompt_ids=[r['id'] for r in rows],
        prompts_sha256=sha256_bytes(prompts_bytes), rollouts_sha256=sha256_bytes(rollouts_bytes),
        shards=[dict(shard=k, starts=m.get('starts'), host=m.get('host'), gpu=m.get('gpu'), versions=m.get('versions'))
                for k, m in enumerate(metas)],
        merged=stamp_dict())
    common.write_json(out / 'manifest.json', manifest)
    log(f'merged {run}: {len(recs)} train rollouts + {len(dev_lines)} dev rows | {json.dumps(stats)}')
    return manifest


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--run', help='output run name under the data root (default dr-v1-<mode>, "-smoke" with --limit)')
    p.add_argument('--source-run', default=SOURCE_RUN)
    p.add_argument('--data-root', help='data root (default: common.DATA)')
    p.add_argument('--drafter', default=str(DEFAULT_DRAFTER), help='drafter directory (delta4, free)')
    p.add_argument('--drafter-kind', choices=DRAFTER_KINDS, default='dflash',
                   help='dflash (default, the old commands) or dspark (--drafter = the DSpark directory; delta4, free)')
    p.add_argument('--rule', default=DEFAULT_RULE, help='admission config (delta4)')
    p.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    p.add_argument('--temperature', type=float, default=TEMPERATURE, help='sample mode')
    p.add_argument('--top-p', type=float, default=TOP_P, help='sample mode; only 1.0 (no truncation)')
    p.add_argument('--seed', type=int, default=SEED, help='sample mode: base seed of the batch seeds')
    p.add_argument('--batch-prompts', type=int, default=BATCH_PROMPTS, help='sample mode: rows per sampler call')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--limit', type=int, help='first L train rows of each shard (smoke)')
    p.add_argument('--dry-run', action='store_true', help='load no model, write nothing; print the plan and counts')
    p.add_argument('--merge', action='store_true', help='CPU: merge the shard files into the source-run layout')
    p.add_argument('--experiment-id', default=EXPERIMENT_ID,
                   help='label in the record "source" field and the shard settings (the merge takes it from there)')
    a = p.parse_args(argv)
    if a.num_shards < 1 or not 0 <= a.shard < a.num_shards:
        p.error('--shard must be in [0, --num-shards)')
    if a.max_new_tokens < 1 or (a.limit is not None and a.limit < 1) or a.batch_prompts < 1:
        p.error('--max-new-tokens, --limit and --batch-prompts must be positive')
    if a.top_p != 1.0:
        p.error('only --top-p 1.0 is supported (the sampler has no top-p)')
    if a.mode == 'sample' and not a.temperature > 0:
        p.error('sample mode needs --temperature > 0')
    if a.drafter_kind == 'dspark' and a.mode == 'sample':
        p.error('--drafter-kind dspark needs --mode delta4 or free')
    if a.run is None:
        a.run = f'dr-v1-{a.mode}' + ('-smoke' if a.limit else '')
    if not a.run or '/' in a.run or a.run in ('.', '..', a.source_run):
        p.error('--run must be a plain folder name other than the source run')
    return a


def main(argv=None):
    a = parse_args(argv)
    data_root = Path(a.data_root) if a.data_root else common.DATA
    if a.merge:
        merge(data_root, a.run, a.source_run, a.num_shards, a.limit)
        return 0
    rows, dev_lines, src = load_source(data_root, a.source_run, need_rollouts=not a.dry_run)
    mine = shard_rows(rows, a.shard, a.num_shards, a.limit)
    out = shard_path(data_root, a.run, a.shard, a.num_shards)
    done = read_done(out, repair=not a.dry_run)
    stale = sorted(set(done) - {r['id'] for r in mine})
    if stale:
        raise SystemExit(f'{out} holds {len(stale)} ids that are not in this shard (first {stale[:3]}); '
                         'other --num-shards or --limit than before?')
    todo = [r for r in mine if r['id'] not in done]
    n_train = len(train_rows(rows))
    log(f'dr-v1 collect | mode {a.mode} | run {a.run} | data root {data_root} | source {a.source_run}: {len(rows)} '
        f'prompts, {n_train} train, {len(rows) - n_train} dev rows | source dev rollout lines '
        f'{"missing" if dev_lines is None else len(dev_lines)}')
    log(f'shard {a.shard}/{a.num_shards} | limit {a.limit} | {len(mine)} train rows | {len(done)} done | '
        f'{len(todo)} to do | cap {a.max_new_tokens} | stop ids {list(STOP_IDS)}')
    if a.mode == 'sample':
        plan = batch_plan(mine, a.batch_prompts, a.seed)
        log(f'sample: temperature {a.temperature} | top-p {a.top_p} | seed {a.seed} | {len(plan)} batches of at most '
            f'{a.batch_prompts} rows | batches to run '
            f'{sum(1 for _, _, rs in plan if any(r["id"] not in done for r in rs))}')
    else:
        d = Path(a.drafter)
        log(f'{a.mode}: drafter {a.drafter_kind} {d} '
            f'(model.safetensors {"found" if (d / "model.safetensors").is_file() else "MISSING"})'
            + (f' | rule {a.rule}' if a.mode == 'delta4' else ' | rule: accept every draft position'))
    if a.dry_run:
        log('dry run: no model load, nothing written')
        return 0
    if not todo:
        log('nothing to do')
        return 0
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; use --dry-run on a CPU host')
    common.vendor_revision()
    cfg = r_info = d_info = None
    if a.mode == 'delta4':
        cfg, r_info = rule_info(a.rule)
    if a.mode in ('delta4', 'free'):
        if not (Path(a.drafter) / 'model.safetensors').is_file():
            raise SystemExit(f'drafter weights missing: {a.drafter}/model.safetensors')
        d_info = drafter_info(a.drafter, kind=a.drafter_kind)
    from importlib.metadata import version
    meta = dict(run=a.run, shard=a.shard, settings=settings(a, d_info, r_info), source=src, host=socket.gethostname(),
                gpu=torch.cuda.get_device_name(0), versions={x: version(x) for x in ('torch', 'transformers')},
                starts=[dict(time=stamp_dict(), done_before=len(done), todo=len(todo))])
    ensure_meta(meta_path(data_root, a.run, a.shard, a.num_shards), meta)
    if a.mode == 'sample':
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(common.BASE))
        pad = tok.pad_token_id if tok.pad_token_id is not None else STOP_IDS[1]
        model = load_target_only()
        log(f'target loaded; pad id {pad}')
        n = collect_sample(plan, done, make_sampler(model, pad, a.temperature, a.max_new_tokens, STOP_IDS), out,
                           STOP_IDS, a.max_new_tokens, experiment_id=a.experiment_id)
    elif a.drafter_kind == 'dspark':
        from dspark_speculation import dspark_generate
        target, drafter = load_dspark_pair(a.drafter)
        log(f'models loaded; DSpark drafter sha256 {d_info["sha256"][:12]}, {drafter.block_size} drafts per round')
        decode = make_dflash_decode(a.mode, target, drafter, cfg=cfg, generate=dspark_generate,
                                    max_new_tokens=a.max_new_tokens, block_size=DSPARK_DRAFTS + 1)
        n = collect_rows(todo, decode, out, a.mode, STOP_IDS, experiment_id=a.experiment_id)
    else:
        import vd_v1_fullset as F
        target, drafter = F.load_models(drafter_checkpoint=a.drafter)
        if drafter.block_size != BLOCK_SIZE:
            raise SystemExit(f'drafter block size {drafter.block_size}, expected {BLOCK_SIZE}')
        log(f'models loaded; drafter sha256 {d_info["sha256"][:12]}')
        decode = make_dflash_decode(a.mode, target, drafter, cfg=cfg, max_new_tokens=a.max_new_tokens)
        n = collect_rows(todo, decode, out, a.mode, STOP_IDS, experiment_id=a.experiment_id)
    log(f'shard {a.shard}/{a.num_shards} complete: {n} lines written by this start; peak allocated '
        f'{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
