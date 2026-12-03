"""guarded-rl-v1 (line 16): on-policy RL of a LoRA on the target (Qwen3-4B) with a correctness-gated draftability reward.

Why. Target SFT toward drafter tokens (line 13, adapter d5-target-sft/g8k0) gave +3.5 % tokens per round under strict
DFlash, but cost 1.3 accuracy points, and it changed 2.5-4 % of the target's own tokens. Here the reward is measured on
the model's own samples and a wrong answer always scores 0, so a change that breaks an answer gets no reward.

Method (one optimizer step per rollout batch; config configs/guarded-rl-v1.json, every key can change with --set):
1. Policy: the base Qwen3-4B (BF16) + the start adapter (default g8k0, PeftModel.from_pretrained(is_trainable=True)),
   or a fresh LoRA of preset lora_preset (--init-adapter none). Drafter: the pinned DFlash drafter, frozen.
2. Prompts: P = prompts_per_step per step from <data>/guarded-rl-v1/train.jsonl (scripts/grl_data.py). The domain of
   each slot is the domain with the largest deficit against domain_mix (math 0.40, gsm8k 0.35, mbpp 0.25), so the
   counts stay within one prompt of the mix. Each domain reads its own list in a seeded shuffle per epoch
   (random.Random('<seed>:<domain>:<epoch>')). The cursor is in the checkpoint.
3. Samples: G = samples_per_prompt per prompt with ov_t_sampler.sample on the policy (the inner Qwen3ForCausalLM with
   the LoRA layers in it), temperature T, max_new tokens, stop ids train_stop_ids, batches of sampler_batch rows.
4. Correct: grl_reward.grade_many (a sample without a stop id is 0). Draftability: tpr of prompt + sample under the
   drafter with the policy's features (ov_t_draftability.score_texts, policy as the target).
5. Reward r = correct * (1 + lam * ln(tpr)); advantage A_i = r_i - mean of the group (no division by the std).
6. Loss (one AdamW step; micro-batches of at most micro_tokens padded tokens, gradients accumulate):
     loss = ( -sum_i A_i sum_t logp_t + beta * sum_i sum_t KL_t ) / C,   C = P * G * max_new (no length bias).
   logp_t = log_softmax(logits / T) at the sampled token, made in chunks of logprob_chunk positions (with activation
   checkpointing of the chunk, so the float32 logits of a long sequence never exist at once). The reference logp
   comes from the same model inside model.disable_adapter() (the original target), without gradients.
   KL_t = exp(ref - logp) - (ref - logp) - 1 (k3). kl_ref none: no reference pass and no KL term.
   The samples come from the same weights, so the importance ratio is 1 and no clipping is necessary.
   No gradient checkpointing of the model: layers without LoRA have no trainable parameters, so autograd does not
   record them. A sequence with A = 0 is skipped when there is no KL term (it adds nothing to the loss).
7. Learning rate: linear warmup over warmup_steps, then constant. AdamW betas adam_betas, weight decay, grad clip.

Dev eval (step 0 and every dev_every steps, and at the end): greedy (T = 0) on <data>/guarded-rl-v1/dev.jsonl
(96 prompts, 32 per domain), dev_max_new tokens, stop ids dev_stop_ids (the eval stops at <|im_end|>). Accuracy per
domain with the full-set rule (a cut text is graded too) and with cut = 0, tpr of the greedy text (= strict DFlash
tokens per round), length, cut rate. At step 0 also once with the adapter disabled (the original target).
Records per prompt: <log-dir>/dev/dev-<step>-<tag>.jsonl. Adapter of each dev eval: <out>/dev-<step>/.

Checkpoints: every ckpt_every steps <out>/ckpt-latest (temporary folder, then rename): PEFT adapter (the format of
g8k0), optimizer state, step, data cursor, RNG states, wandb id. `train` continues from ckpt-latest. At the end:
the adapter in <out> and <out>/training-record.json (a complete run is never written again).

Shared GPU: `train` starts only when the free GPU memory is >= min_free_mib (else exit 3). On a CUDA out-of-memory
error it writes ckpt-latest with the state of the last finished step and stops with exit 75. The file stop_file
(results/guarded-rl-v1/STOP) or SIGTERM / SIGINT ends the run after the current step (ckpt-latest is written; the STOP
file is removed). The script never acts on other processes.

Logs: <log-dir>/training-log.jsonl (one line per step, one per dev eval) and wandb with --wandb (project target-drift,
group guarded-rl-v1; WANDB_MODE in the environment changes the mode). All times are IST.

MBPP grading (config mbpp_grader). "local" (default): MBPP is graded here in the bwrap sandbox. "bridge": for a host
without bwrap (praj). The MBPP items of a step go to <bridge>/to-grade/train-<step:05d>.jsonl (dev eval:
dev-<step:05d>-<tag>.jsonl); scripts/grl_bridge.py on friday grades them and writes <bridge>/graded/<same name>
(protocol: grl_reward.Bridge). <bridge> = bridge_dir, default <log-dir>/bridge (dev-eval: <out-dir>/bridge).
The trainer sends the file right after sampling, then grades the other domains and scores the draftability here, and
then waits for the MBPP grades (bridge_timeout_s, poll every bridge_poll_s). On a timeout each MBPP item of the file is
(0, 'bridge-timeout'); the group of a prompt then has equal rewards and A = 0, so it teaches nothing. After
BRIDGE_MAX_TIMEOUTS (3) timeouts in a row the run saves ckpt-latest (as for the STOP file) and exits with code 4.
At the start of train and of dev-eval a handshake (one MBPP reference that must pass, the same row with broken code
that must fail; wait at most bridge_handshake_timeout_s) checks the bridge; no answer or a wrong answer: exit 4.
At a clean end of train (complete, STOP file or signal) and of dev-eval the trainer writes <bridge>/DONE.
Step log keys in bridge mode: bridge_items, bridge_wait_s, bridge_timeouts (0/1: the file of the step timed out),
bridge_timeouts_in_row. The mbpp_grader and bridge_* keys are operational: a resume can change them.

Commands:
  train     --run NAME [--out DIR] [--log-dir DIR] [--init-adapter DIR|none] [--wandb] [--set k=v ...]
  dev-eval  --adapter DIR|none --out-dir DIR [--tag T]      greedy dev eval of one adapter (GPU)
  estimate  [--batches 8 16 24 32]                          expected GPU memory per sampler batch (no GPU)
  dry-run                                                   the data and the plan of step 1 (no model)
Exit codes: 0 done or stopped, 2 bad config or resume mismatch, 3 low free GPU memory, 4 MBPP bridge failure
(handshake, or BRIDGE_MAX_TIMEOUTS timeouts in a row), 75 CUDA out of memory.
"""
import argparse
import contextlib
import datetime as dt
import json
import math
import os
import random
import shutil
import signal
import socket
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import common
import grl_reward as R

sys.path.insert(0, str(common.ROOT / 'third_party/dflash'))

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CONFIG = common.ROOT / 'configs/guarded-rl-v1.json'
DOMAINS = R.DOMAINS
EXIT_BAD_CONFIG = 2
EXIT_LOW_MEMORY = 3
EXIT_BRIDGE = 4
EXIT_OOM = 75
BRIDGE_MAX_TIMEOUTS = 3
MBPP_GRADERS = ('local', 'bridge')
LOGS = common.WORKSPACE.storage / 'logs' / 'guarded-rl-v1'
OUTS = common.MODELS / 'target-drift' / 'guarded-rl-v1'
# Keys that may change between a checkpoint and a resume (they do not change the method).
OPERATIONAL = {'steps', 'dev_every', 'ckpt_every', 'min_free_mib', 'stop_file', 'wandb_project', 'wandb_group',
               'sampler_batch', 'score_max_tokens', 'score_max_texts', 'micro_tokens', 'logprob_chunk',
               'code_workers', 'about', 'dev_limit', 'dev_max_new',
               'mbpp_grader', 'bridge_dir', 'bridge_timeout_s', 'bridge_poll_s', 'bridge_handshake_timeout_s'}


def stamp():
    return f'{dt.datetime.now(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


# ---------------------------------------------------------------- config and data (CPU)

def parse_value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def load_config(path=CONFIG, overrides=()):
    cfg = json.loads(Path(path).read_text())
    for item in overrides or ():
        if '=' not in item:
            raise SystemExit(f'--set needs key=value, not {item!r}')
        k, v = item.split('=', 1)
        if k not in cfg:
            raise SystemExit(f'--set: unknown config key {k!r}')
        cfg[k] = parse_value(v)
    check_config(cfg)
    return cfg


def check_config(cfg):
    mix = cfg['domain_mix']
    if set(mix) != set(DOMAINS) or abs(sum(mix.values()) - 1) > 1e-6 or min(mix.values()) < 0:
        raise SystemExit(f'domain_mix must give {DOMAINS} weights that sum to 1: {mix}')
    if cfg['kl_ref'] not in ('base', 'none'):
        raise SystemExit(f"kl_ref must be base or none, not {cfg['kl_ref']!r}")
    if not cfg['temperature'] > 0:
        raise SystemExit('training needs temperature > 0')
    for k in ('prompts_per_step', 'samples_per_prompt', 'max_new', 'sampler_batch', 'micro_tokens', 'logprob_chunk'):
        if int(cfg[k]) < 1:
            raise SystemExit(f'{k} must be >= 1')
    if cfg.get('mbpp_grader', 'local') not in MBPP_GRADERS:
        raise SystemExit(f"mbpp_grader must be one of {MBPP_GRADERS}, not {cfg.get('mbpp_grader')!r}")
    for k in ('bridge_timeout_s', 'bridge_poll_s', 'bridge_handshake_timeout_s'):
        if k in cfg and not float(cfg[k]) > 0:
            raise SystemExit(f'{k} must be > 0')


def data_dir(cfg):
    p = Path(cfg['data_dir'])
    return p if p.is_absolute() else common.DATA / p


def resolve_adapter(value):
    """None for 'none' / null; an absolute path; a relative path is under the models root."""
    if value in (None, '', 'none'):
        return None
    p = Path(value)
    return p if p.is_absolute() else common.MODELS / p


def read_jsonl(path):
    # split('\n'), not splitlines(): a JSON line can hold U+2028 or other characters that splitlines() splits at.
    return [json.loads(l) for l in Path(path).read_text().split('\n') if l.strip()]


def dev_subset(rows, limit):
    """The first `limit` rows in domain round-robin order (all rows when limit is None)."""
    if not limit:
        return list(rows)
    by = {d: [r for r in rows if r['domain'] == d] for d in DOMAINS}
    out, k = [], 0
    while len(out) < limit and any(k < len(v) for v in by.values()):
        for d in DOMAINS:
            if k < len(by[d]) and len(out) < limit:
                out.append(by[d][k])
        k += 1
    return out


class Cursor:
    """Draws training prompts: domain by the largest deficit against the mix, rows by a seeded shuffle per epoch."""

    def __init__(self, rows, mix, seed):
        self.by = {d: sorted((r for r in rows if r['domain'] == d), key=lambda r: r['id']) for d in DOMAINS}
        self.mix, self.seed = dict(mix), seed
        self.pos = {d: [0, 0] for d in DOMAINS}   # domain -> [epoch, index]
        self.drawn = {d: 0 for d in DOMAINS}
        self._orders = {}

    def order(self, d, epoch):
        key = (d, epoch)
        if key not in self._orders:
            idx = list(range(len(self.by[d])))
            random.Random(f'{self.seed}:{d}:{epoch}').shuffle(idx)
            self._orders = {k: v for k, v in self._orders.items() if k[0] != d}
            self._orders[key] = idx
        return self._orders[key]

    def next_domain(self):
        total = sum(self.drawn.values())
        live = [d for d in DOMAINS if self.mix[d] > 0 and self.by[d]]
        return max(live, key=lambda d: (self.mix[d] * (total + 1) - self.drawn[d], -DOMAINS.index(d)))

    def draw(self, n):
        out = []
        for _ in range(n):
            d = self.next_domain()
            epoch, i = self.pos[d]
            out.append(self.by[d][self.order(d, epoch)[i]])
            i += 1
            if i >= len(self.by[d]):
                epoch, i = epoch + 1, 0
            self.pos[d] = [epoch, i]
            self.drawn[d] += 1
        return out

    def state_dict(self):
        return dict(pos={d: list(v) for d, v in self.pos.items()}, drawn=dict(self.drawn), seed=self.seed)

    def load_state_dict(self, s):
        if s['seed'] != self.seed:
            raise ValueError(f"cursor seed {s['seed']} differs from {self.seed}")
        self.pos = {d: list(v) for d, v in s['pos'].items()}
        self.drawn = dict(s['drawn'])


def lr_at(step, peak, warmup):
    """Learning rate of optimizer step `step` (1-based): linear warmup over `warmup` steps, then constant."""
    if warmup and step < warmup:
        return peak * step / warmup
    return peak


def pack_micro(lengths, budget):
    """Index lists (longest first) with max length * count <= budget; a longer sequence is alone."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, cur, longest = [], [], 0
    for i in order:
        n = lengths[i]
        if cur and max(longest, n) * (len(cur) + 1) > budget:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        out.append(cur)
    return out


def step_seed(seed, step, batch):
    return (int(seed) * 1_000_003 + int(step) * 1_009 + int(batch)) % (2 ** 62)


# ---------------------------------------------------------------- loss pieces (torch)

def k3(ref, pol):
    """Per-token k3 estimate of KL(policy || reference) at sampled tokens: exp(ref - pol) - (ref - pol) - 1."""
    import torch
    d = ref - pol
    return torch.exp(d) - d - 1


def token_logprobs(model, seqs, n_prompts, temperature=1.0, chunk=256, pad_id=0, grad=True):
    """log_softmax(logits / T) of each response token of each sequence (right padding, one forward).

    seqs: lists of ids (prompt + response); n_prompts: the prompt length of each. Returns a list of 1-D float32
    tensors (one per sequence, length = response length). With grad, each chunk of positions runs under activation
    checkpointing, so the backward recomputes the chunk logits instead of keeping them.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    import levers
    base = levers.base_of(model)
    device = next(base.parameters()).device
    S = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), S), int(pad_id), dtype=torch.long)
    rows, cols, sizes = [], [], []
    for i, (s, p) in enumerate(zip(seqs, n_prompts)):
        if not 1 <= p < len(s):
            raise ValueError(f'sequence {i}: prompt length {p}, total {len(s)}')
        ids[i, :len(s)] = torch.as_tensor(list(s), dtype=torch.long)
        rows += [i] * (len(s) - p)
        cols += range(p - 1, len(s) - 1)
        sizes.append(len(s) - p)
    ids = ids.to(device)
    rows_t, cols_t = torch.tensor(rows, device=device), torch.tensor(cols, device=device)
    labels = ids[rows_t, cols_t + 1]
    hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
    h = hidden[rows_t, cols_t]
    del hidden
    head = base.lm_head
    inv_t = 1.0 / float(temperature)

    def piece(hc, lc):
        logits = head(hc).float()
        if inv_t != 1.0:
            logits = logits * inv_t
        return logits.log_softmax(-1).gather(1, lc[:, None])[:, 0]

    out = []
    for s in range(0, h.shape[0], chunk):
        if grad and torch.is_grad_enabled() and h.requires_grad:
            out.append(checkpoint(piece, h[s:s + chunk], labels[s:s + chunk], use_reentrant=False))
        else:
            out.append(piece(h[s:s + chunk], labels[s:s + chunk]))
    return list(torch.cat(out).split(sizes))


def micro_loss(pol, ref, adv, beta, C):
    """(loss, pg sum, kl sum, tokens) for one micro-batch: (-sum_i A_i sum_t pol + beta sum_i sum_t KL) / C."""
    import torch
    device = pol[0].device
    pg = torch.zeros((), dtype=torch.float32, device=device)
    kl = torch.zeros((), dtype=torch.float32, device=device)
    for i, p in enumerate(pol):
        if adv[i] != 0.0:
            pg = pg - float(adv[i]) * p.sum()
        if ref is not None:
            kl = kl + k3(ref[i], p).sum()
    loss = (pg + float(beta) * kl) / float(C)
    return loss, float(pg.detach()), float(kl.detach()), int(sum(p.numel() for p in pol))


# ---------------------------------------------------------------- environment (models, graders)

class Env:
    """The models and helpers a run needs. Tests build it with tiny models."""

    def __init__(self, model, draft, meta, decode, pad_id, params, lora_cfg, graders=None):
        self.model, self.draft, self.meta, self.decode = model, draft, meta, decode
        self.pad_id, self.params, self.lora_cfg, self.graders = int(pad_id), params, lora_cfg, graders
        self.bridge = None   # grl_reward.Bridge in mbpp_grader "bridge" mode (set by train / dev-eval)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def inner(self):
        import levers
        return levers.base_of(self.model)


def check_lora_only(model, params, lora_cfg):
    """Every trainable tensor is a LoRA tensor of the adapted layers; no input-grad hook; no gradient checkpointing."""
    import levers
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    layers = lora_cfg.get('layers_to_transform')
    bad = [n for n in names if 'lora_' not in n or (layers and not any(f'.layers.{i}.' in n for i in layers))]
    if not names or bad:
        raise RuntimeError(f'trainable tensors that are not LoRA tensors of layers {layers}: {bad[:4]}')
    inner = levers.base_of(model)
    if getattr(inner, 'is_gradient_checkpointing', False) or getattr(inner, '_require_grads_hook', None) is not None:
        raise RuntimeError('gradient checkpointing or input-grad hook is on; autograd would record every layer')
    if sum(p.numel() for p in params) != sum(p.numel() for n, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError('optimizer parameters differ from the trainable parameters')
    return names


def lora_config_of(model):
    c = model.peft_config['default']
    return dict(r=c.r, lora_alpha=c.lora_alpha, lora_dropout=c.lora_dropout,
                target_modules=sorted(c.target_modules) if c.target_modules else None,
                layers_to_transform=list(c.layers_to_transform) if c.layers_to_transform is not None else None)


def build_env(cfg, adapter, trainable=True):
    """Real models on cuda:0: base BF16 (common.load_target) + adapter (or a fresh LoRA), the pinned drafter."""
    import torch
    from peft import PeftModel
    import levers
    import ov_t_train
    target, tok = common.load_target()
    target.requires_grad_(False)
    if adapter is None:
        if not trainable:
            model, params = target, []
            lora_cfg = {}
        else:
            model, params, _names, _cfg = ov_t_train.make_lora(target, cfg['lora_preset'])
            lora_cfg = lora_config_of(model)
    else:
        model = PeftModel.from_pretrained(target, str(adapter), is_trainable=trainable)
        params = [p for p in model.parameters() if p.requires_grad]
        lora_cfg = lora_config_of(model)
    if trainable:
        check_lora_only(model, params, lora_cfg)
    model.eval()
    draft = levers.load_draft()
    meta = levers.draft_meta(draft)
    pad = cfg.get('pad_id')
    pad = tok.pad_token_id if pad is None else pad
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=True)  # noqa: E731
    log(f'models loaded: adapter {adapter} (trainable {trainable}), drafter taps {meta["taps"]} block {meta["block"]}, '
        f'allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB')
    return Env(model, draft, meta, decode, pad, params, lora_cfg)


@contextlib.contextmanager
def adapter_off(model):
    """model.disable_adapter() for a PEFT model; nothing for a plain model."""
    if hasattr(model, 'disable_adapter'):
        with model.disable_adapter():
            yield
    else:
        yield


# ---------------------------------------------------------------- rollout, scoring, dev eval

def sample_rows(env, rows, n_per_row, temperature, max_new, stop_ids, batch, seed, step):
    """n_per_row samples per row with ov_t_sampler. Returns a list of (row index, output ids, complete)."""
    import ov_t_sampler
    inner = env.inner()
    plan = [(k, r['input_ids']) for k, r in enumerate(rows) for _ in range(n_per_row)]
    out = []
    for b in range(0, len(plan), batch):
        part = plan[b:b + batch]
        got = ov_t_sampler.sample(inner, [p for _, p in part], temperature=temperature, max_new=max_new,
                                  stop_ids=tuple(stop_ids), pad_id=env.pad_id, seed=step_seed(seed, step, b // batch))
        out += [(k, seq, complete) for (k, _), (seq, complete) in zip(part, got)]
    return out


def score(env, rows, samples, cfg, stop_ids):
    """Tokens per round of each sample (None without rounds) and the replay record."""
    import ov_t_draftability as D
    items = [dict(input_ids=rows[k]['input_ids'], output_ids=seq) for k, seq, _ in samples]
    res = D.score_texts(env.model, env.draft, items, env.meta, max_tokens=int(cfg['score_max_tokens']),
                        max_texts=int(cfg['score_max_texts']), stop_ids=tuple(stop_ids))
    return res


def pooled_tpr(results):
    rounds = sum(r['rounds'] for r in results)
    return sum(r['committed'] for r in results) / rounds if rounds else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- MBPP grading bridge (trainer side)

def bridge_root(cfg, base_dir):
    """bridge_dir; null: <base_dir>/bridge; a relative path is under base_dir."""
    p = cfg.get('bridge_dir')
    if p in (None, ''):
        return Path(base_dir) / 'bridge'
    p = Path(p)
    return p if p.is_absolute() else Path(base_dir) / p


def mbpp_in_use(cfg, dev_rows):
    return float(cfg['domain_mix'].get('mbpp', 0)) > 0 or any(r['domain'] == 'mbpp' for r in dev_rows)


def open_bridge(cfg, base_dir, rows, dev_rows):
    """Bridge mode: make the folders, remove an old DONE, run the handshake.

    Returns (bridge, handshake seconds); (None, None) in local mode; (None, exit code) on a failure.
    """
    if cfg.get('mbpp_grader', 'local') != 'bridge':
        return None, None
    if not mbpp_in_use(cfg, dev_rows):
        log(f'mbpp_grader "bridge" needs a domain_mix mbpp weight > 0 or MBPP dev rows; stop (exit {EXIT_BAD_CONFIG})')
        return None, EXIT_BAD_CONFIG
    cand = sorted((r for r in rows if r['domain'] == 'mbpp' and (r.get('grader') or {}).get('code')),
                  key=lambda r: r['id']) or \
        sorted((r for r in dev_rows if r['domain'] == 'mbpp' and (r.get('grader') or {}).get('code')),
               key=lambda r: r['id'])
    if not cand:
        log(f'MBPP bridge: no MBPP row with reference code for the handshake; stop (exit {EXIT_BAD_CONFIG})')
        return None, EXIT_BAD_CONFIG
    root = bridge_root(cfg, base_dir)
    bridge = R.Bridge(root, cfg['bridge_timeout_s'], cfg['bridge_poll_s'], cfg['bridge_handshake_timeout_s'], log=log)
    bridge.clear_done()
    log(f'MBPP bridge {root}: handshake with {cand[0]["id"]}; wait at most {bridge.handshake_timeout_s:.0f} s for '
        f'the bridge on friday (results/guarded-rl-v1/bridge-friday.sh)')
    ok, msg, secs = bridge.handshake(cand[0]['grader'], cand[0]['id'])
    if not ok:
        log(f'MBPP bridge handshake FAILED after {secs:.1f} s: {msg}. Start or check the bridge on friday; '
            f'stop (exit {EXIT_BRIDGE})')
        return None, EXIT_BRIDGE
    log(f'MBPP bridge handshake OK in {secs:.1f} s: {msg}')
    return bridge, secs


def start_grading(env, cfg, items, ids, name, grade_cut):
    """Local mode: grade all items now. Bridge mode: send the MBPP items, grade the others now. -> (grades, ticket)."""
    if getattr(env, 'bridge', None) is None:
        return R.grade_many(items, workers=cfg['code_workers'], timeout_s=cfg['grader_timeout_s'],
                            graders=env.graders, grade_cut=grade_cut), None
    return env.bridge.start(name, items, ids, workers=cfg['code_workers'], timeout_s=cfg['grader_timeout_s'],
                            graders=env.graders, grade_cut=grade_cut)


def finish_grading(env, grades, ticket):
    """Local mode: (grades, None). Bridge mode: wait for the MBPP grades -> (grades, bridge stats)."""
    if getattr(env, 'bridge', None) is None:
        return grades, None
    return env.bridge.finish(grades, ticket)


def bridge_fields(stats, prefix=''):
    return {f'{prefix}bridge_items': stats['items'], f'{prefix}bridge_wait_s': stats['wait_s'],
            f'{prefix}bridge_timeouts': stats['timeouts'], f'{prefix}bridge_timeouts_in_row': stats['timeouts_in_row']}


def bridge_down(env):
    return getattr(env, 'bridge', None) is not None and env.bridge.timeouts_in_row >= BRIDGE_MAX_TIMEOUTS


def dev_eval(env, rows, cfg, step, tag, log_dir):
    """Greedy dev eval. Returns the summary dict (flat, prefixed); writes the per-prompt records."""
    import torch
    t0 = time.time()
    env.model.eval()
    stops = tuple(cfg['dev_stop_ids'])
    samples = sample_rows(env, rows, 1, 0.0, int(cfg['dev_max_new']), stops, int(cfg['sampler_batch']),
                          cfg['seed'], -1)
    t1 = time.time()
    texts = [R.cut_text(seq, stops, env.decode) for _, seq, _ in samples]
    items = [(rows[k]['domain'], rows[k]['grader'], text, complete) for (k, _, _), (text, complete) in
             zip(samples, texts)]
    grades, ticket = start_grading(env, cfg, items, [rows[k]['id'] for k, _, _ in samples],
                                   f'dev-{int(step):05d}-{tag}', grade_cut=True)
    t2 = time.time()
    scores = score(env, rows, samples, cfg, tuple(set(stops) | set(cfg['train_stop_ids'])))
    t3 = time.time()
    grades, bstats = finish_grading(env, grades, ticket)
    recs = []
    for (k, seq, complete), (correct, status), sc in zip(samples, grades, scores):
        recs.append(dict(step=step, tag=tag, id=rows[k]['id'], domain=rows[k]['domain'], output_ids=seq,
                         output_tokens=len(seq), complete=complete, correct=correct,
                         correct_complete=correct if complete else 0, status=status, rounds=sc['rounds'],
                         committed=sc['committed'], tpr=sc['tokens_per_round']))
    pre = 'dev' if tag == 'policy' else f'dev_{tag}'
    s = {'kind': 'dev', 'tag': tag, 'step': step, f'{pre}/prompts': len(recs)}
    for d in DOMAINS + ('all',):
        rs = [r for r in recs if d == 'all' or r['domain'] == d]
        if not rs:
            continue
        s[f'{pre}/acc_{d}'] = sum(r['correct'] for r in rs) / len(rs)
        s[f'{pre}/acc_complete_{d}'] = sum(r['correct_complete'] for r in rs) / len(rs)
        s[f'{pre}/tpr_{d}'] = pooled_tpr(rs)
        s[f'{pre}/tpr_mean_{d}'] = mean(r['tpr'] for r in rs)
        s[f'{pre}/len_{d}'] = sum(r['output_tokens'] for r in rs) / len(rs)
        s[f'{pre}/cut_{d}'] = sum(not r['complete'] for r in rs) / len(rs)
    s[f'{pre}/grader_errors'] = sum(r['status'] in ('grader-error', 'grader-timeout') for r in recs)
    s[f'{pre}/seconds_sample'] = round(t1 - t0, 1)
    s[f'{pre}/seconds_grade'] = round(t2 - t1, 1)
    s[f'{pre}/seconds_score'] = round(t3 - t2, 1)
    if bstats is not None:
        s.update(bridge_fields(bstats, f'{pre}/'))
    if torch.cuda.is_available():
        s[f'{pre}/peak_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    s['time'] = stamp()
    if log_dir is not None:
        path = Path(log_dir) / 'dev' / f'dev-{step}-{tag}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r) + '\n' for r in recs))
    return s


# ---------------------------------------------------------------- one training step

def rollout_step(env, rows, cfg, step):
    """Sample, grade, score, reward. Returns (one dict per sample, seconds per phase).

    Bridge mode: the seconds dict also has 'bridge' (the bridge stats of the step); the caller removes it.
    """
    G = int(cfg['samples_per_prompt'])
    stops = tuple(cfg['train_stop_ids'])
    env.model.eval()
    t0 = time.time()
    raw = sample_rows(env, rows, G, float(cfg['temperature']), int(cfg['max_new']), stops, int(cfg['sampler_batch']),
                      cfg['seed'], step)
    t1 = time.time()
    texts = [R.cut_text(seq, stops, env.decode) for _, seq, _ in raw]
    items = [(rows[k]['domain'], rows[k]['grader'], text, complete) for (k, _, _), (text, complete) in
             zip(raw, texts)]
    grades, ticket = start_grading(env, cfg, items, [rows[k]['id'] for k, _, _ in raw], f'train-{int(step):05d}',
                                   grade_cut=False)
    t2 = time.time()
    scores = score(env, rows, raw, cfg, stops)
    t3 = time.time()
    grades, bstats = finish_grading(env, grades, ticket)
    rewards = [R.reward(c, sc['tokens_per_round'], cfg['lam']) for (c, _), sc in zip(grades, scores)]
    adv = R.advantages(rewards, G)
    samples = []
    for (k, seq, complete), (c, status), sc, r, a in zip(raw, grades, scores, rewards, adv):
        samples.append(dict(k=k, domain=rows[k]['domain'], id=rows[k]['id'], output_ids=seq, complete=complete,
                            correct=c, status=status, tpr=sc['tokens_per_round'], rounds=sc['rounds'],
                            committed=sc['committed'], reward=r, adv=a))
    secs = dict(sample=t1 - t0, grade=t2 - t1, score=t3 - t2)
    if bstats is not None:
        secs['bridge'] = bstats
    return samples, secs


def train_on(env, optimizer, rows, samples, cfg, C):
    """One optimizer step on the samples. Returns a stats dict."""
    import torch
    model = env.model
    use_ref = cfg['kl_ref'] == 'base'
    beta = float(cfg['beta']) if use_ref else 0.0
    keep = [i for i, s in enumerate(samples) if s['adv'] != 0.0 or (use_ref and beta > 0)]
    seqs = [list(rows[samples[i]['k']]['input_ids']) + list(samples[i]['output_ids']) for i in keep]
    n_prompts = [len(rows[samples[i]['k']]['input_ids']) for i in keep]
    advs = [samples[i]['adv'] for i in keep]
    T, chunk = float(cfg['temperature']), int(cfg['logprob_chunk'])
    optimizer.zero_grad(set_to_none=True)
    model.train()
    pg_sum = kl_sum = 0.0
    tokens = 0
    did_backward = False
    micro = pack_micro([len(s) for s in seqs], int(cfg['micro_tokens'])) if seqs else []
    for mb in micro:
        s = [seqs[i] for i in mb]
        p = [n_prompts[i] for i in mb]
        ref = None
        if use_ref:
            with torch.no_grad(), adapter_off(model):
                ref = token_logprobs(model, s, p, T, chunk, env.pad_id, grad=False)
        pol = token_logprobs(model, s, p, T, chunk, env.pad_id, grad=True)
        loss, pg, kl, n = micro_loss(pol, ref, [advs[i] for i in mb], beta, C)
        if loss.requires_grad:
            loss.backward()
            did_backward = True
        pg_sum += pg
        kl_sum += kl
        tokens += n
        del pol, ref, loss
    model.eval()
    norm = 0.0
    if did_backward:
        norm = float(torch.nn.utils.clip_grad_norm_(env.params, float(cfg['grad_clip'])))
        if not math.isfinite(norm):
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError(f'non-finite gradient norm {norm}')
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(trained_sequences=len(keep), trained_tokens=tokens, micro_batches=len(micro),
                pg_term=pg_sum / C, kl_term=beta * kl_sum / C, loss=(pg_sum + beta * kl_sum) / C,
                kl_mean=(kl_sum / tokens) if (use_ref and tokens) else None, grad_norm=norm,
                updated=did_backward)


def step_stats(samples, P, G):
    s = {}
    s['reward_mean'] = mean(x['reward'] for x in samples)
    s['pass_all'] = mean(x['correct'] for x in samples)
    for d in DOMAINS:
        xs = [x for x in samples if x['domain'] == d]
        s[f'pass_{d}'] = mean(x['correct'] for x in xs) if xs else None
        s[f'n_{d}'] = len(xs)
    s['tpr_mean'] = mean(x['tpr'] for x in samples)
    s['tpr_pooled'] = pooled_tpr(samples)
    cor = [x for x in samples if x['correct']]
    s['tpr_mean_correct'] = mean(x['tpr'] for x in cor)
    s['tpr_pooled_correct'] = pooled_tpr(cor)
    s['len_mean'] = mean(len(x['output_ids']) for x in samples)
    s['cut_rate'] = mean(0 if x['complete'] else 1 for x in samples)
    st = Counter(x['status'] for x in samples)
    s['grader_errors'] = st['grader-error'] + st['grader-timeout']
    groups = [samples[k:k + G] for k in range(0, len(samples), G)]
    s['groups_zero_adv'] = sum(all(x['adv'] == 0.0 for x in g) for g in groups)
    s['adv_abs_mean'] = mean(abs(x['adv']) for x in samples)
    return s


# ---------------------------------------------------------------- checkpoints

def find_checkpoint(out):
    for name in ('ckpt-latest', 'ckpt-latest.old'):
        if (Path(out) / name / 'state.pt').is_file():
            return Path(out) / name
    return None


def save_checkpoint(out, model, optimizer, state, summary):
    """Write ckpt-latest through a temporary folder and renames, so a crash leaves a complete checkpoint."""
    import torch
    out = Path(out)
    tmp, final, old = out / 'ckpt-latest.tmp', out / 'ckpt-latest', out / 'ckpt-latest.old'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp))
    torch.save(optimizer.state_dict(), tmp / 'optimizer.pt')
    torch.save(state, tmp / 'state.pt')
    common.write_json(tmp / 'state.json', summary)
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)


def keep_adapter(out, model, name):
    target, tmp = Path(out) / name, Path(out) / f'{name}.tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(str(tmp))
    if target.exists():
        shutil.rmtree(target)
    tmp.rename(target)


def trim_log(path, step):
    """After a resume: keep the log lines up to the checkpoint step."""
    path = Path(path)
    if not path.is_file():
        return
    keep = [l for l in path.read_text().splitlines() if l.strip() and json.loads(l).get('step', 0) <= step]
    path.write_text(''.join(l + '\n' for l in keep))


def rng_state():
    import numpy as np
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    import numpy as np
    import torch
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if s.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s['cuda'])


def method_keys(cfg):
    return {k: v for k, v in cfg.items() if k not in OPERATIONAL}


def is_oom(exc):
    import torch
    return isinstance(exc, torch.cuda.OutOfMemoryError) or 'out of memory' in str(exc).lower()


def free_mib():
    import torch
    if not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(0)
    return free // 2**20


# ---------------------------------------------------------------- train

def default_paths(run):
    return OUTS / run, LOGS / run


def stop_path(cfg):
    p = Path(cfg['stop_file'])
    return p if p.is_absolute() else common.ROOT / p


def train(cfg, out, log_dir, run, builder=None, use_wandb=False, max_steps=None, check_memory=True):
    """The training loop. builder(cfg, adapter) -> Env (tests pass tiny models). Returns an exit code."""
    out, log_dir = Path(out), Path(log_dir)
    if (out / 'training-record.json').is_file():
        log(f'{out} is complete (training-record.json exists); nothing to do')
        return 0
    stop_file = stop_path(cfg)
    if stop_file.exists():
        log(f'{stop_file} exists: remove it to start or continue the run; nothing to do')
        return 0
    flag = {'stop': False}

    def on_signal(signum, _frame):
        log(f'signal {signum}: stop after this step and write ckpt-latest')
        flag['stop'] = True
    old_handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        return _train(cfg, out, log_dir, run, builder, use_wandb, max_steps, check_memory, stop_file, flag)
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)


def _train(cfg, out, log_dir, run, builder, use_wandb, max_steps, check_memory, stop_file, flag):
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    if check_memory and torch.cuda.is_available():
        free = free_mib()
        if free < int(cfg['min_free_mib']):
            log(f'free GPU memory {free} MiB is less than min_free_mib {cfg["min_free_mib"]}; stop (exit {EXIT_LOW_MEMORY})')
            return EXIT_LOW_MEMORY
        log(f'free GPU memory {free} MiB (need {cfg["min_free_mib"]} MiB)')
    rows = read_jsonl(data_dir(cfg) / 'train.jsonl')
    dev_rows = dev_subset(read_jsonl(data_dir(cfg) / 'dev.jsonl'), cfg.get('dev_limit'))
    cursor = Cursor(rows, cfg['domain_mix'], cfg['seed'])
    ckpt = find_checkpoint(out)
    resume = None
    if ckpt is not None:
        resume = torch.load(ckpt / 'state.pt', weights_only=False)
        if method_keys(resume['config']) != method_keys(cfg):
            diff = sorted(k for k in set(method_keys(cfg)) | set(method_keys(resume['config']))
                          if method_keys(cfg).get(k) != method_keys(resume['config']).get(k))
            log(f'the config differs from the checkpoint in {diff}; stop (exit {EXIT_BAD_CONFIG})')
            return EXIT_BAD_CONFIG
        cursor.load_state_dict(resume['cursor'])
        log(f'resume from {ckpt}: step {resume["step"]}, drawn {cursor.drawn}')
    bridge, handshake_s = open_bridge(cfg, log_dir, rows, dev_rows)   # (None, None) in local mode
    if bridge is None and handshake_s is not None:
        return handshake_s   # the exit code (2 or 4)
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    adapter = resolve_adapter(cfg['init_adapter'])
    try:
        env = (builder or build_env)(cfg, adapter)
    except Exception as exc:  # noqa: BLE001
        if is_oom(exc):
            log(f'CUDA out of memory while the models load; stop (exit {EXIT_OOM})')
            return EXIT_OOM
        raise
    env.bridge = bridge
    model = env.model
    optimizer = torch.optim.AdamW(env.params, lr=float(cfg['lr']), betas=tuple(cfg['adam_betas']),
                                  weight_decay=float(cfg['weight_decay']))
    n_params = sum(p.numel() for p in env.params)
    step, elapsed_before, dev_steps, run_id = 0, 0.0, [], None
    if resume is not None:
        result = set_peft_model_state_dict(model, load_file(str(ckpt / 'adapter_model.safetensors')))
        bad = [k for k in getattr(result, 'unexpected_keys', []) if 'lora_' in k]
        if bad:
            raise SystemExit(f'adapter keys do not match: {bad[:3]}')
        optimizer.load_state_dict(torch.load(ckpt / 'optimizer.pt', weights_only=False))
        step, elapsed_before, dev_steps = resume['step'], resume['elapsed'], list(resume['dev_steps'])
        run_id = resume.get('wandb_id')
        set_rng_state(resume['rng'])
    id_file = out / 'wandb-run-id.txt'
    if run_id is None and id_file.is_file():
        run_id = id_file.read_text().strip()
    run_id = run_id or uuid.uuid4().hex[:12]
    out.mkdir(parents=True, exist_ok=True)
    id_file.write_text(run_id + '\n')
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'training-log.jsonl'
    if resume is not None:
        trim_log(log_path, step)
    logf = log_path.open('a' if resume is not None else 'w')
    P, G, steps = int(cfg['prompts_per_step']), int(cfg['samples_per_prompt']), int(cfg['steps'])
    if max_steps:
        steps = min(steps, int(max_steps))
    C = P * G * int(cfg['max_new'])
    config = dict(cfg, run=run, out=str(out), log_dir=str(log_dir), C=C, trainable_parameters=n_params,
                  lora=env.lora_cfg, init_adapter_path=str(adapter) if adapter else None, host=socket.gethostname(),
                  base=common.model_source('Qwen3-4B') if builder is None else None, train_rows=len(rows),
                  dev_rows=len(dev_rows), data_manifest=str(data_dir(cfg) / 'manifest.json'))
    if bridge is not None:
        config['bridge_root'] = str(bridge.root)
    wb = None
    if use_wandb:
        import wandb
        wb = wandb.init(project=cfg['wandb_project'], group=cfg['wandb_group'], name=run, id=run_id,
                        resume='allow', config=config, dir=str(log_dir))
        wandb.define_metric('step')
        wandb.define_metric('*', step_metric='step')
        log(f'wandb run {wb.name} id {run_id}: {getattr(wb, "url", None)}')
    log(f'run {run}: {len(rows)} train rows, {len(dev_rows)} dev rows, {n_params:,} trainable parameters, '
        f'steps {step + 1}..{steps}, P {P} G {G} T {cfg["temperature"]} max_new {cfg["max_new"]} C {C}')

    def write(rec):
        logf.write(json.dumps(rec) + '\n')
        logf.flush()
        if wb is not None:
            wb.log({k: v for k, v in rec.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})

    started = time.time()
    if bridge is not None:
        write(dict(kind='bridge', step=step, handshake_s=round(handshake_s, 1), bridge_root=str(bridge.root),
                   time=stamp()))

    def save(state_step, cursor_state, rng, reason=''):
        state = dict(step=state_step, cursor=cursor_state, rng=rng, dev_steps=list(dev_steps), wandb_id=run_id,
                     elapsed=elapsed_before + time.time() - started, config=cfg)
        summary = dict(step=state_step, drawn=cursor_state['drawn'], dev_steps=list(dev_steps), wandb_id=run_id,
                       saved=stamp(), reason=reason)
        save_checkpoint(out, model, optimizer, state, summary)
        log(f'saved ckpt-latest at step {state_step} {reason}')

    def run_dev(at_step):
        res = dev_eval(env, dev_rows, cfg, at_step, 'policy', log_dir)
        write(res)
        log('dev ' + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
        keep_adapter(out, model, f'dev-{at_step}')
        dev_steps.append(at_step)
        return res

    def finish(code):
        logf.close()
        if wb is not None:
            if code == 0:
                wb.finish()
            else:
                wb.mark_preempting()
                wb.finish(exit_code=code)
        return code

    last = dict(step=step, cursor=cursor.state_dict(), rng=rng_state())
    try:
        if step == 0 and 0 not in dev_steps:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with adapter_off(model):
                res = dev_eval(env, dev_rows, cfg, 0, 'base', log_dir)
            write(res)
            log('dev (adapter disabled) ' + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                        for k, v in res.items()}))
            run_dev(0)
        elif cfg['dev_every'] and step % int(cfg['dev_every']) == 0 and step not in dev_steps:
            run_dev(step)  # the run stopped between the step and its dev eval
        while step < steps and not flag['stop'] and not bridge_down(env):
            if stop_file.exists():
                break
            last = dict(step=step, cursor=cursor.state_dict(), rng=rng_state())
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t_step = time.time()
            batch = cursor.draw(P)
            lr = lr_at(step + 1, float(cfg['lr']), int(cfg['warmup_steps']))
            for g in optimizer.param_groups:
                g['lr'] = lr
            samples, secs = rollout_step(env, batch, cfg, step + 1)
            bstats = secs.pop('bridge', None)
            t0 = time.time()
            tstats = train_on(env, optimizer, batch, samples, cfg, C)
            secs['train'] = time.time() - t0
            step += 1
            last = dict(step=step, cursor=cursor.state_dict(), rng=rng_state())
            rec = dict(step=step, kind='train', lr=lr, **step_stats(samples, P, G), **tstats,
                       **{f'seconds_{k}': round(v, 1) for k, v in secs.items()},
                       seconds_step=round(time.time() - t_step, 1), drawn=dict(cursor.drawn),
                       prompt_ids=[r['id'] for r in batch], time=stamp(),
                       elapsed=round(elapsed_before + time.time() - started, 1))
            if bstats is not None:
                rec.update(bridge_fields(bstats))
            if torch.cuda.is_available():
                rec['peak_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                rec['peak_reserved_gib'] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            write(rec)
            log(json.dumps({k: (round(v, 4) if isinstance(v, float) and k != 'lr' else v) for k, v in rec.items()
                            if k not in ('prompt_ids', 'drawn')}))
            if cfg['dev_every'] and step % int(cfg['dev_every']) == 0:
                run_dev(step)
            if cfg['ckpt_every'] and step % int(cfg['ckpt_every']) == 0:
                save(step, last['cursor'], last['rng'])
            if flag['stop'] or stop_file.exists():
                break
    except Exception as exc:  # noqa: BLE001
        if not is_oom(exc):
            raise
        oom = f'{type(exc).__name__}: {str(exc)[:200]}'
    else:
        oom = None
    if oom is not None:
        # Outside the except block: the traceback (and its tensors) is free now.
        log(f'CUDA out of memory after step {step} ({oom}); save the state of step {last["step"]}')
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save(last['step'], last['cursor'], last['rng'], '(CUDA out of memory)')
        return finish(EXIT_OOM)

    if bridge_down(env):
        # The state of the last finished step; a run again continues from it (after the step-0 dev eval: step 0).
        save(step, last['cursor'], last['rng'], f'(MBPP bridge: {BRIDGE_MAX_TIMEOUTS} timeouts in a row)')
        if stop_file.exists():
            stop_file.unlink()
            log(f'removed {stop_file}')
        log(f'MBPP bridge: {BRIDGE_MAX_TIMEOUTS} files in a row got no grades in {cfg["bridge_timeout_s"]} s; stopped '
            f'at step {step} (exit {EXIT_BRIDGE}). Check the bridge on friday, then run the same command again.')
        return finish(EXIT_BRIDGE)
    if step < steps:
        reason = '(STOP file)' if stop_file.exists() else '(signal)'
        save(step, last['cursor'], last['rng'], reason)
        if stop_file.exists():
            stop_file.unlink()
            log(f'removed {stop_file}')
        log(f'stopped at step {step}; run the same command again to continue')
        if bridge is not None:
            bridge.write_done(run=run, reason='stopped', step=step, time=stamp())
        return finish(0)
    if step not in dev_steps:
        run_dev(step)
    save(step, last['cursor'], last['rng'], '(end)')
    final = [json.loads(l) for l in log_path.read_text().splitlines()
             if l.strip() and json.loads(l).get('kind') == 'dev' and json.loads(l).get('step') == step]
    record = dict(kind='guarded-rl-v1 LoRA', run=run, config=config, optimizer_steps=step,
                  trainable_parameters=n_params, lora=env.lora_cfg, drawn=dict(cursor.drawn),
                  dev_steps=list(dev_steps), final_dev=final[-1] if final else None,
                  seconds=round(elapsed_before + time.time() - started), wandb_id=run_id, finished=stamp())
    common.write_json(log_dir / 'training-record.json', record)
    model.save_pretrained(str(out))
    common.write_json(out / 'training-record.json', record)  # written last: marks the run complete
    log(f'training done: {step} steps; adapter {out}')
    if bridge is not None:
        bridge.write_done(run=run, reason='complete', step=step, time=stamp())
    return finish(0)


# ---------------------------------------------------------------- other commands

def cmd_dev_eval(a, cfg):
    import torch
    adapter = resolve_adapter(a.adapter)
    bridge = None
    if cfg.get('mbpp_grader', 'local') == 'bridge':
        # Check the bridge before the models load. The handshake row comes from train.jsonl (else from the dev rows).
        # Here only the dev rows count for the rule 'MBPP in use' (mbpp weight 0 in the copy of the config).
        dev = dev_subset(read_jsonl(data_dir(cfg) / 'dev.jsonl'), cfg.get('dev_limit'))
        bridge, code = open_bridge(dict(cfg, domain_mix=dict(cfg['domain_mix'], mbpp=0)), Path(a.out_dir),
                                   read_jsonl(data_dir(cfg) / 'train.jsonl'), dev)
        if bridge is None:
            return code
    env = build_env(cfg, adapter, trainable=False)
    env.bridge = bridge
    rows = dev_subset(read_jsonl(data_dir(cfg) / 'dev.jsonl'), cfg.get('dev_limit'))
    out_dir = Path(a.out_dir)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    res = dev_eval(env, rows, cfg, a.step, a.tag, out_dir)
    res['adapter'] = str(adapter) if adapter else None
    common.write_json(out_dir / f'dev-{a.step}-{a.tag}.json', res)
    log('dev ' + json.dumps(res))
    if bridge is not None:
        bridge.write_done(run=f'dev-eval {a.tag}', reason='complete', step=a.step, time=stamp())
        if bridge.timeouts_in_row:
            log(f'MBPP bridge: the dev eval got no MBPP grades (bridge-timeout); exit {EXIT_BRIDGE}')
            return EXIT_BRIDGE
    return 0


GIB = 2 ** 30


def memory_estimate(cfg, batches, base_dir=None, draft_dir=None, presets=None):
    """Expected GPU memory (GiB) per sampler batch. Static: weights, LoRA + AdamW; phases: sampling, scoring, train."""
    base_dir = Path(base_dir or common.BASE)
    draft_dir = Path(draft_dir or common.DRAFT)
    mc = json.loads((base_dir / 'config.json').read_text())
    dc = json.loads((draft_dir / 'config.json').read_text())
    idx = base_dir / 'model.safetensors.index.json'
    target_bytes = json.loads(idx.read_text())['metadata']['total_size'] if idx.is_file() else \
        sum(f.stat().st_size for f in base_dir.glob('*.safetensors'))
    draft_bytes = sum(f.stat().st_size for f in draft_dir.glob('*.safetensors'))
    H, I, L = mc['hidden_size'], mc['intermediate_size'], mc['num_hidden_layers']
    nh, kvh = mc['num_attention_heads'], mc['num_key_value_heads']
    hd = mc.get('head_dim') or H // nh
    V = mc['vocab_size']
    preset = (presets or json.loads((common.ROOT / 'configs/levers-v1.json').read_text()))[cfg['lora_preset']]
    dims = dict(q_proj=(H, nh * hd), k_proj=(H, kvh * hd), v_proj=(H, kvh * hd), o_proj=(nh * hd, H),
                gate_proj=(H, I), up_proj=(H, I), down_proj=(I, H))
    lora_layers = preset.get('layers_to_transform') or list(range(L))
    r = preset['r']
    lora_params = len(lora_layers) * sum(r * (i + o) for m, (i, o) in dims.items() if m in preset['target_modules'])
    lora_bytes = lora_params * 4 * 4                 # fp32 weights, grads, AdamW m and v
    kv_tok = L * 2 * kvh * hd * 2                    # bytes of K and V per token (BF16)
    max_prompt = 400
    total_len = max_prompt + int(cfg['max_new'])
    context = 0.5 * GIB                              # CUDA context and allocator slack (rough)
    static = target_bytes + draft_bytes + lora_bytes
    # Scoring: hidden states of all layers (output_hidden_states), tapped features, drafter context K/V, MLP peak.
    st = int(cfg['score_max_tokens'])
    taps = len(dc['dflash_config']['target_layer_ids'])
    dl, dkvh, dhd = dc['num_hidden_layers'], dc['num_key_value_heads'], dc.get('head_dim') or H // nh
    score_bytes = st * ((L + 1) * H * 2 + taps * H * 2 + 2 * H * 2 + dl * 2 * dkvh * dhd * 2 + 3 * I * 2)
    # Training micro-batch: saved activations of each LoRA layer per token (attention q/k/v/out, pre-norm q/k,
    # MLP gate/up/act, fp32 copies of the LoRA inputs, norms), 1.5x for the backward, plus one frozen layer's
    # transient and one logprob chunk (logits, log_softmax and grad in fp32), and the reference pass.
    attn = (nh * hd + 2 * kvh * hd) * 2 + nh * hd * 2 + (nh * hd + kvh * hd) * 2 + nh * 4
    mlp = 3 * I * 2
    lora_in = sum(dims[m][0] * 4 for m in preset['target_modules'])
    norms = 3 * H * 2
    per_tok_layer = attn + mlp + lora_in + norms
    mt = int(cfg['micro_tokens'])
    train_bytes = mt * (1.5 * per_tok_layer * len(lora_layers) + 3 * I * 2 + 4 * H * 2) \
        + int(cfg['logprob_chunk']) * V * 4 * 3
    rows = []
    for b in batches:
        kv = b * total_len * kv_tok
        prefill = b * max_prompt * (kv_tok + 3 * I * 2 + 4 * H * 2)
        sample_bytes = kv + prefill
        peak = static + max(sample_bytes, score_bytes, train_bytes) + context
        rows.append(dict(sampler_batch=b, kv_buffer_gib=kv / GIB, sampling_gib=(static + sample_bytes + context) / GIB,
                         peak_gib=peak / GIB))
    return dict(target_gib=target_bytes / GIB, drafter_gib=draft_bytes / GIB, lora_params=lora_params,
                lora_adamw_gib=lora_bytes / GIB, kv_per_token_kib=kv_tok / 1024, sequence_tokens=total_len,
                context_gib=context / GIB, static_gib=static / GIB, scoring_gib=(static + score_bytes + context) / GIB,
                score_tokens=st, training_gib=(static + train_bytes + context) / GIB, micro_tokens=mt,
                train_per_token_kib=(1.5 * per_tok_layer * len(lora_layers)) / 1024, rows=rows)


def cmd_estimate(a, cfg):
    e = memory_estimate(cfg, a.batches)
    print(f'guarded-rl-v1 GPU memory estimate (GiB; rough, +-25 % for the activation terms; {stamp()})')
    print(f'  target BF16 {e["target_gib"]:.2f} | drafter {e["drafter_gib"]:.2f} | LoRA {e["lora_params"]:,} params '
          f'+ grads + AdamW (fp32) {e["lora_adamw_gib"]:.2f} | CUDA context ~{e["context_gib"]:.1f} | static '
          f'{e["static_gib"]:.2f}')
    print(f'  KV per token {e["kv_per_token_kib"]:.0f} KiB; sequence = 400 prompt + {cfg["max_new"]} new = '
          f'{e["sequence_tokens"]} tokens')
    print(f'  scoring phase ({e["score_tokens"]} padded tokens per replay batch): {e["scoring_gib"]:.2f}')
    print(f'  training phase (micro-batch {e["micro_tokens"]} tokens, {e["train_per_token_kib"]:.0f} KiB/token saved '
          f'in the LoRA layers): {e["training_gib"]:.2f}')
    print(f'  {"sampler_batch":>13} {"KV buffer":>10} {"sampling":>9} {"peak":>7}  fits 24 GiB / min_free_mib '
          f'{cfg["min_free_mib"]}')
    for r in e['rows']:
        fits = 'yes' if r['peak_gib'] <= 24 * 0.97 else 'NO'
        fits_free = 'yes' if r['peak_gib'] * 1024 <= cfg['min_free_mib'] else 'no'
        print(f'  {r["sampler_batch"]:>13} {r["kv_buffer_gib"]:>10.2f} {r["sampling_gib"]:>9.2f} '
              f'{r["peak_gib"]:>7.2f}  {fits} / {fits_free}')
    return 0


def cmd_dry_run(a, cfg):
    rows = read_jsonl(data_dir(cfg) / 'train.jsonl')
    dev_rows = dev_subset(read_jsonl(data_dir(cfg) / 'dev.jsonl'), cfg.get('dev_limit'))
    manifest = json.loads((data_dir(cfg) / 'manifest.json').read_text())
    cursor = Cursor(rows, cfg['domain_mix'], cfg['seed'])
    P, G, steps = int(cfg['prompts_per_step']), int(cfg['samples_per_prompt']), int(cfg['steps'])
    first = cursor.draw(P)
    print(f'guarded-rl-v1 dry run ({stamp()}); data {data_dir(cfg)} (manifest {manifest["generated"]})')
    print('  train rows: ' + ', '.join(f'{d} {sum(r["domain"] == d for r in rows)}' for d in DOMAINS) +
          f' | dev rows: {len(dev_rows)} (' + ', '.join(f'{d} {sum(r["domain"] == d for r in dev_rows)}'
                                                         for d in DOMAINS) + ')')
    print(f'  step 1 prompts (P {P}):')
    for r in first:
        text = r['turn'].replace('\n', ' ')[:70]
        print(f'    {r["domain"]:<6} {r["id"]:<38} {r["prompt_tokens"]:>4} tok  {text}')
    whole = Cursor(rows, cfg['domain_mix'], cfg['seed'])
    whole.draw(P * steps)
    epochs = {d: whole.drawn[d] / max(len(whole.by[d]), 1) for d in DOMAINS}
    n = P * G
    sb = int(cfg['sampler_batch'])
    print(f'  plan: {steps} steps x P {P} x G {G} = {n} samples per step ({math.ceil(n / sb)} sampler batches of '
          f'<= {sb}), T {cfg["temperature"]}, max_new {cfg["max_new"]}, stop ids {cfg["train_stop_ids"]}')
    print(f'  reward r = correct * (1 + {cfg["lam"]} * ln(tpr)); A = r - group mean; loss / C, C = P*G*max_new = '
          f'{P * G * int(cfg["max_new"])}; beta {cfg["beta"]} (k3 KL to the {cfg["kl_ref"]} model)')
    print(f'  optimizer AdamW lr {cfg["lr"]} (warmup {cfg["warmup_steps"]} steps, then constant), betas '
          f'{cfg["adam_betas"]}, wd {cfg["weight_decay"]}, clip {cfg["grad_clip"]}; micro-batch <= '
          f'{cfg["micro_tokens"]} tokens; lr steps 1-6: ' +
          ', '.join(f'{lr_at(s, float(cfg["lr"]), int(cfg["warmup_steps"])):.1e}' for s in range(1, 7)))
    print(f'  init adapter {resolve_adapter(cfg["init_adapter"])} | lora preset {cfg["lora_preset"]}')
    de, ce = int(cfg['dev_every']), int(cfg['ckpt_every'])
    print(f'  dev eval (greedy, {len(dev_rows)} prompts, max_new {cfg["dev_max_new"]}) at steps 0 (+ adapter '
          f'disabled), ' + ', '.join(str(s) for s in range(de, steps + 1, de)) if de else '  dev eval at step 0 only')
    print(f'  checkpoints at steps ' + (', '.join(str(s) for s in range(ce, steps + 1, ce)) if ce else 'end only'))
    print('  prompts drawn over the run: ' + ', '.join(f'{d} {whole.drawn[d]} ({epochs[d]:.2f} epochs)'
                                                       for d in DOMAINS))
    print(f'  outputs: adapter {OUTS}/<run>, logs {LOGS}/<run>, STOP file {cfg["stop_file"]}')
    if cfg.get('mbpp_grader', 'local') == 'bridge':
        show = min(steps, 6)
        plan = Cursor(rows, cfg['domain_mix'], cfg['seed'])
        per_step = [[r['domain'] for r in plan.draw(P)] for _ in range(show)]
        print(f'  MBPP grading: bridge, folder {bridge_root(cfg, "<log-dir>")} (timeout {cfg["bridge_timeout_s"]} s per '
              f'file, poll {cfg["bridge_poll_s"]} s, handshake {cfg["bridge_handshake_timeout_s"]} s); MBPP dev rows: '
              f'{sum(r["domain"] == "mbpp" for r in dev_rows)}')
        print(f'  domains of steps 1-{show}: ' + ' | '.join(f'{i + 1}: ' + ' '.join(d) for i, d in enumerate(per_step)))
        n_mbpp = sum(d.count('mbpp') for d in per_step)
        print(f'  MBPP prompts in steps 1-{show}: {n_mbpp} of {P * show}' +
              ('' if n_mbpp else '  (WARNING: no MBPP prompt; the bridge grades only the dev eval)'))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)

    def common_args(q):
        q.add_argument('--config', default=str(CONFIG))
        q.add_argument('--set', nargs='+', action='extend', default=[], metavar='KEY=VALUE',
                       help='change config keys (JSON values); can be given more than once')

    q = sub.add_parser('train')
    common_args(q)
    q.add_argument('--run', required=True, help='run name (folder name of the outputs)')
    q.add_argument('--out', help='adapter directory (default <models>/target-drift/guarded-rl-v1/<run>)')
    q.add_argument('--log-dir', help='log directory (default <storage>/logs/guarded-rl-v1/<run>)')
    q.add_argument('--init-adapter', help="start adapter directory, or 'none' for a fresh LoRA (default: config)")
    q.add_argument('--wandb', action='store_true', help='log to wandb (project and group from the config)')
    q.add_argument('--max-steps', type=int, help='stop after this many optimizer steps (smoke tests)')
    q = sub.add_parser('dev-eval')
    common_args(q)
    q.add_argument('--adapter', required=True, help="adapter directory, or 'none' for the original target")
    q.add_argument('--out-dir', required=True)
    q.add_argument('--tag', default='adapter')
    q.add_argument('--step', type=int, default=0, help='step number for the record (information only)')
    q = sub.add_parser('estimate')
    common_args(q)
    q.add_argument('--batches', type=int, nargs='+', default=[8, 16, 24, 32, 48])
    q = sub.add_parser('dry-run')
    common_args(q)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.cmd == 'estimate':
        return cmd_estimate(a, cfg)
    if a.cmd == 'dry-run':
        return cmd_dry_run(a, cfg)
    if a.cmd == 'dev-eval':
        return cmd_dev_eval(a, cfg)
    if a.init_adapter is not None:
        cfg['init_adapter'] = a.init_adapter
    out, log_dir = default_paths(a.run)
    out, log_dir = Path(a.out or out), Path(a.log_dir or log_dir)
    if not out.resolve().is_relative_to(common.MODELS.resolve()):
        raise SystemExit(f'model outputs must be under {common.MODELS}: {out}')
    return train(cfg, out, log_dir, a.run, use_wandb=a.wandb, max_steps=a.max_steps)


if __name__ == '__main__':
    sys.exit(main())
