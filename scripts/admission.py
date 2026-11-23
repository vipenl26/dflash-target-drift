"""Verifier drift (vd-v1): a budgeted accept rule on the target's own verification pass.

The strict DFlash decoder accepts a draft token when it equals the target's
argmax. This module adds an admission rule at the first mismatch of a block:

* candidate: the target's log-probability gap at the mismatch is at most
  ``max_gap`` nats, fewer than ``per_block`` admissions were made in this
  block, and the per-request ledger has room;
* value: the same verification pass already verified the draft tokens after
  the mismatch against the draft prefix; ``omega`` is the number of those
  that match the target's argmax, and admission commits ``1 + omega`` tokens
  (ASD's suffix reuse). The rule asks for ``omega >= k_min``;
* judge: a callable scores the admission from target-anchored features;
  admit if the score is at least ``theta``. No judge means score 1.

With ``enabled=False`` the rule is strict verification. With no judge,
``k_min=0``, a large ``per_block`` and an open ledger it is the delta rule of
E0 (``levers.relaxed_speculative``), with ``max_gap`` as delta.

Decision drift is counted in the units of the INT8 reference: admissions per
100 committed tokens (INT8 flips 2.8 per 100) and the minimum forward KL that
would tie each admitted decision in weight space (design note, section 3).
"""
import json
import math
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

import levers

__all__ = ['AdmissionConfig', 'Ledger', 'walk_block', 'makes_repeat', 'verified_suffix', 'min_flip_kl', 'block_features',
           'admitted_speculative', 'admission_summary', 'judge_from_spec', 'token_class_fn', 'AdmissionHook',
           'TOKEN_CLASSES', 'MlpJudge', 'LinearJudge', 'mlp_scalar_inputs']

TOKEN_CLASSES = ('space', 'newline', 'punct', 'digit', 'word', 'other')


@dataclass
class AdmissionConfig:
    enabled: bool = True
    max_gap: float = 4.0        # G_max, nats
    per_block: int = 2          # M, admissions per block
    k_min: int = 1              # value gate: verified draft tokens after the admitted one
    theta: float = 0.5          # judge threshold; the rule admits when score >= theta
    budget_rate: float = 0.028  # ledger: admissions allowed per committed token (INT8 flip rate)
    budget_base: int = 2        # ledger: admissions allowed before any token is committed
    loop_guard: int = 0         # 2026-11-18: refuse an admission that makes a tandem repeat of period <= loop_guard
    name: str = 'vd'

    @classmethod
    def strict(cls):
        return cls(enabled=False, name='strict')

    @classmethod
    def delta(cls, delta, k_min=0, per_block=64, ledger=False):
        """The E0 relaxed rule (delta nats), optionally value-gated and budgeted."""
        return cls(enabled=True, max_gap=float(delta), per_block=per_block, k_min=k_min, theta=0.0,
                   budget_rate=(0.028 if ledger else 1.0), budget_base=(2 if ledger else 10 ** 9),
                   name=f'delta-{delta:g}' + (f'-k{k_min}' if k_min else '') + ('-ledger' if ledger else ''))

    @classmethod
    def from_file(cls, path):
        d = json.loads(open(path).read())
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)


class Ledger:
    """Per-request admission budget: allowed = floor(rate * committed_tokens + base)."""

    def __init__(self, cfg):
        self.rate = float(cfg.budget_rate)
        self.base = int(cfg.budget_base)
        self.committed = 0
        self.admitted = 0

    def allowed(self):
        return int(math.floor(self.rate * self.committed + self.base))

    def room(self):
        return self.allowed() - self.admitted

    def commit(self, tokens, admissions):
        self.committed += int(tokens)
        self.admitted += int(admissions)


def verified_suffix(exact, t, n=None):
    """Number of consecutive verified draft tokens after position t (within n positions)."""
    n = len(exact) if n is None else min(n, len(exact))
    k = 0
    for i in range(t + 1, n):
        if not exact[i]:
            break
        k += 1
    return k


def makes_repeat(seq, max_period):
    """True if the end of seq is a tandem repeat: the last p tokens repeat the p tokens before them, for some
    period p <= max_period. Periods 1 and 2 need 3 copies (digits and markup repeat twice in good text); longer
    periods need 2 copies."""
    for p in range(1, max_period + 1):
        copies = 3 if p <= 2 else 2
        if len(seq) < copies * p:
            continue
        tail = seq[-p:]
        if all(seq[-(c + 1) * p:len(seq) - c * p] == tail for c in range(1, copies)):
            return True
    return False


def walk_block(exact, gap, cfg, score_fn=None, ledger=None, available=None, free=None, veto=None):
    """Apply the admission rule to one verified block.

    ``exact[i]`` says whether draft token i equals the target's argmax at that
    position (the argmax is conditioned on the draft prefix, as in the
    verification pass); ``gap[i]`` is the target's log-probability gap of
    draft token i below that argmax. ``score_fn(t, omega)`` returns the judge
    score for an admission at t. Returns dict(accepted, strict_accepted,
    admissions=[dict(t, gap, omega, score)]). With a ``score_fn``, the dict also
    has scored=[dict(t, gap, omega, score, admit)]: every candidate that the
    judge scored, admitted or not (without a ``score_fn`` the key is absent).

    ``free`` (optional, overnight 2026-10-29 arm PA-delta4): one bool per draft
    position. A mismatch at a position with ``free[t]`` true is admitted for
    free: it does not need the gap, omega or judge test, it is not counted in
    ``per_block`` or in the ledger room, and the walk goes on at t + 1. Other
    mismatches go through the rule as before. With ``free``, the dict also has
    free=[dict(t, gap)] (without it the key is absent and nothing changes).
    """
    n = len(exact) if available is None else min(len(exact), available)
    strict = 0
    while strict < n and exact[strict]:
        strict += 1
    accepted, i, admissions, vetoed = 0, 0, [], 0
    scored = [] if score_fn is not None else None
    freed = [] if free is not None else None
    room = ledger.room() if ledger is not None else None
    while i < n:
        if exact[i]:
            accepted += 1
            i += 1
            continue
        t = i
        if freed is not None and free[t]:
            freed.append(dict(t=t, gap=float(gap[t])))
            accepted += 1
            i += 1
            continue
        if not cfg.enabled or float(gap[t]) > cfg.max_gap or len(admissions) >= cfg.per_block:
            break
        if room is not None and room - len(admissions) <= 0:
            break
        if veto is not None and veto(t):  # loop guard (2026-11-18): veto(t) -> True stops the walk here
            vetoed = 1
            break
        omega = verified_suffix(exact, t, n)
        if omega < cfg.k_min:
            break
        score = 1.0 if score_fn is None else float(score_fn(t, omega))
        if scored is not None:
            scored.append(dict(t=t, gap=float(gap[t]), omega=omega, score=score, admit=score >= cfg.theta))
        if score < cfg.theta:
            break
        admissions.append(dict(t=t, gap=float(gap[t]), omega=omega, score=score))
        accepted += 1 + omega
        i = t + 1 + omega
    out = dict(accepted=accepted, strict_accepted=strict, admissions=admissions)
    if scored is not None:
        out['scored'] = scored
    if freed is not None:
        out['free'] = freed
    if veto is not None:
        out['vetoed'] = vetoed
    return out


def min_flip_kl(p_a, m):
    """Minimum forward KL (nats) that ties a decision whose draft token trails the argmax (prob p_a) by m nats."""
    e = math.exp(-m)
    return p_a * (math.log(2.0 / (1.0 + e)) + e * math.log(2.0 * e / (1.0 + e))) if m > 0 else 0.0


def token_class_fn(tok):
    """Map a token id to one of TOKEN_CLASSES from its decoded text."""
    cache = {}

    def f(token_id):
        token_id = int(token_id)
        if token_id in cache:
            return cache[token_id]
        s = tok.decode([token_id])
        st = s.strip()
        if '\n' in s:
            c = 1
        elif st == '':
            c = 0
        elif st.isdigit():
            c = 3
        elif all(not ch.isalnum() for ch in st):
            c = 2
        elif any(ch.isalpha() for ch in st):
            c = 4
        else:
            c = 5
        cache[token_id] = c
        return c
    return f


def block_features(logp, cand, hidden_last, t, omega, token_class=None):
    """Target-anchored features for an admission at draft position t.

    ``logp``: (block, V) log-probabilities of the verification pass;
    ``cand``: (block,) block tokens, cand[0] known, cand[1:] drafts, so draft
    position t is token cand[t + 1] judged by logp[t]; ``hidden_last``:
    (block, H) last-layer states, hidden_last[t + 1] is the state after the
    target read the draft token.
    """
    row = logp[t]
    c = int(cand[t + 1])
    best_v, r = row.max(-1)
    lp_c = row[c]
    gap = float(best_v - lp_c)
    p = row.exp()
    entropy = float(-(p * row).sum())
    rank = int((row > lp_c).sum().item()) + 1
    feats = dict(gap=gap, best_logp=float(best_v), logp_c=float(lp_c), entropy=entropy,
                 rank_log=math.log(rank), position=int(t), omega=int(omega),
                 class_c=(token_class(c) if token_class else -1),
                 class_r=(token_class(int(r)) if token_class else -1),
                 h_t=hidden_last[t], h_after=hidden_last[t + 1] if t + 1 < hidden_last.shape[0] else hidden_last[t])
    return feats


_ROOT = Path(__file__).resolve().parents[1]
N_TOKEN_CLASSES = len(TOKEN_CLASSES)


def mlp_scalar_inputs(scalars, class_c, class_r, mean, std, onehot):
    """Parts 1 and 2 of the MlpJudge input: standardised scalars, then the class one-hots (class -1: zeros)."""
    x = (np.asarray(scalars, dtype=np.float64) - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    parts = [x.astype(np.float32)]
    if onehot:
        for cls in (class_c, class_r):
            cls = np.asarray(cls, dtype=np.int64)
            hot = np.zeros((len(cls), N_TOKEN_CLASSES), dtype=np.float32)
            ok = (cls >= 0) & (cls < N_TOKEN_CLASSES)
            hot[np.flatnonzero(ok), cls[ok]] = 1.0
            parts.append(hot)
    return np.concatenate(parts, axis=1)


class MlpJudge:
    """Judge type 'mlp': a small feed-forward network on the features of block_features.

    Spec keys: "weights" (npz path, relative to the repo root or absolute), "scalars" (feature names of
    block_features), "class_onehot" (bool), "use_hidden" (bool), "output" ("expected_delta" or "value"),
    "classes" (output order for "expected_delta", default [-1, 0, 1]).

    Input vector, in this order:
    1. the scalars, standardised: (x - scalar_mean) / scalar_std;
    2. if class_onehot: one-hot of class_c (6 values), then one-hot of class_r (6 values); class -1 gives zeros;
    3. if use_hidden: proj_t_w @ ((h_t - h_t_mean) / h_t_std) + proj_t_b, then the same for h_after with
       proj_a_*, h_a_mean, h_a_std.
    Layers w0/b0 ... wL/bL follow (w_i has shape (out, in)). A ReLU follows every layer except the last. With
    only w0/b0 the model is linear (logistic regression or ridge).

    Score: "expected_delta" = P(+1) - P(-1) from the softmax of the outputs (the predicted mean change of
    correctness); "value" = output 0.

    Device: with use_hidden, the forward pass runs in float32 on the device of feats['h_t']. Without hidden
    inputs, it runs on the CPU (a linear model on a few scalars gains nothing from the GPU). One call has one
    device-to-host sync (the result) and returns a Python float.
    """

    def __init__(self, spec, arrays=None):
        self.spec = dict(spec)
        if arrays is None:
            path = Path(spec['weights'])
            path = path if path.is_absolute() else _ROOT / path
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
        self.scalars = list(spec.get('scalars', []))
        self.onehot = bool(spec.get('class_onehot', False))
        self.use_hidden = bool(spec.get('use_hidden', False))
        self.output = spec.get('output', 'expected_delta')
        if self.output not in ('expected_delta', 'value'):
            raise ValueError(f'unknown mlp output {self.output}')
        classes = [int(c) for c in spec.get('classes', [-1, 0, 1])]
        self.pos, self.neg = (classes.index(1), classes.index(-1)) if self.output == 'expected_delta' else (0, 0)
        self.arrays = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
        self.n_layers = sum(1 for k in self.arrays if re.fullmatch(r'w\d+', k))
        if self.n_layers == 0 or any(f'w{i}' not in self.arrays or f'b{i}' not in self.arrays
                                     for i in range(self.n_layers)):
            raise ValueError('mlp weights need w0/b0 ... wL/bL')
        need = ['scalar_mean', 'scalar_std'] + (['proj_t_w', 'proj_t_b', 'proj_a_w', 'proj_a_b', 'h_t_mean',
                                                 'h_t_std', 'h_a_mean', 'h_a_std'] if self.use_hidden else [])
        missing = [k for k in need if k not in self.arrays]
        if missing:
            raise ValueError(f'mlp weights miss {missing}')
        width = len(self.scalars) + (2 * N_TOKEN_CLASSES if self.onehot else 0) + \
            (self.arrays['proj_t_w'].shape[0] + self.arrays['proj_a_w'].shape[0] if self.use_hidden else 0)
        if self.arrays['w0'].shape[1] != width:
            raise ValueError(f'w0 takes {self.arrays["w0"].shape[1]} inputs; the spec gives {width}')
        self._params = {}

    def params(self, device):
        key = str(device)
        if key not in self._params:
            self._params[key] = {k: torch.from_numpy(v).to(device) for k, v in self.arrays.items()}
        return self._params[key]

    def scalar_inputs(self, scalars, class_c=None, class_r=None):
        """(n, S) raw scalars and (n,) classes -> (n, D0) float32 numpy inputs (parts 1 and 2)."""
        return mlp_scalar_inputs(scalars, class_c, class_r, self.arrays['scalar_mean'], self.arrays['scalar_std'],
                                 self.onehot)

    def forward(self, x, h_t=None, h_after=None):
        """Raw outputs (n, out) from inputs x (n, D0) and hidden states (n, H), all float32 tensors on one device."""
        p = self.params(x.device)
        z = x
        if self.use_hidden:
            zt = ((h_t - p['h_t_mean']) / p['h_t_std']) @ p['proj_t_w'].T + p['proj_t_b']
            za = ((h_after - p['h_a_mean']) / p['h_a_std']) @ p['proj_a_w'].T + p['proj_a_b']
            z = torch.cat([z, zt, za], dim=1)
        for i in range(self.n_layers):
            z = z @ p[f'w{i}'].T + p[f'b{i}']
            if i < self.n_layers - 1:
                z = torch.relu(z)
        return z

    def score_tensor(self, out):
        if self.output == 'value':
            return out[:, 0]
        prob = torch.softmax(out, dim=1)
        return prob[:, self.pos] - prob[:, self.neg]

    @torch.inference_mode()
    def batch(self, scalars, class_c=None, class_r=None, h_t=None, h_after=None, device='cpu'):
        """Scores of n candidates (numpy inputs: scalars (n, S), classes (n,), hidden states (n, H))."""
        x = torch.from_numpy(self.scalar_inputs(scalars, class_c, class_r)).to(device)
        ht = ha = None
        if self.use_hidden:
            ht = torch.as_tensor(np.asarray(h_t), dtype=torch.float32, device=device)
            ha = torch.as_tensor(np.asarray(h_after), dtype=torch.float32, device=device)
        return self.score_tensor(self.forward(x, ht, ha)).double().cpu().numpy()

    @torch.inference_mode()
    def __call__(self, feats):
        x = self.scalar_inputs([[float(feats[k]) for k in self.scalars]],
                               [int(feats.get('class_c', -1))], [int(feats.get('class_r', -1))])
        x = torch.from_numpy(x)
        if not self.use_hidden:
            return float(self.score_tensor(self.forward(x))[0])
        h_t = feats['h_t']
        device = h_t.device
        x = x.to(device, non_blocking=True)
        ht = h_t.reshape(1, -1).to(torch.float32)
        ha = feats['h_after'].reshape(1, -1).to(torch.float32)
        return float(self.score_tensor(self.forward(x, ht, ha))[0])


class LinearJudge:
    """Judge type 'linear': score = bias + sum of weight * feature, on the scalar features of block_features.

    No squashing, so the score keeps the order of the weighted sum exactly. Every named feature must be in
    the features (a missing name is an error, not a zero). Runs on the CPU in Python float64; it reads no
    hidden state. vd-v1 D3 uses it for the post-hoc control "omega-rank" (weights omega 1.0, gap -0.01:
    rank by omega first, then by the lower gap).
    """

    def __init__(self, spec):
        self.spec = dict(spec)
        self.weights = {k: float(v) for k, v in spec.get('weights', {}).items()}
        if not self.weights:
            raise ValueError('a linear judge needs at least one weight')
        self.bias = float(spec.get('bias', 0.0))
        self.use_hidden = False

    def __call__(self, feats):
        return self.bias + sum(w * float(feats[k]) for k, w in self.weights.items())


def judge_from_spec(spec):
    """A judge callable from a JSON spec (a dict or a path to a JSON file): {"type": "constant", "score": s},
    {"type": "logistic", "bias": b, "weights": {feature: w}, "class_weights": {"c": [...], "r": [...]}},
    {"type": "linear", "bias": b, "weights": {feature: w}} (see LinearJudge) or
    {"type": "mlp", "weights": "<npz>", "scalars": [...], "class_onehot": bool, "use_hidden": bool,
    "output": "expected_delta" | "value"} (see MlpJudge)."""
    if isinstance(spec, (str, Path)):
        spec = json.loads(open(spec).read())
    kind = spec.get('type', 'constant')
    if kind == 'constant':
        s = float(spec.get('score', 1.0))
        return lambda feats: s
    if kind == 'linear':
        return LinearJudge(spec)
    if kind == 'logistic':
        w = {k: float(v) for k, v in spec.get('weights', {}).items()}
        bias = float(spec.get('bias', 0.0))
        cw = spec.get('class_weights', {})

        def judge(feats):
            z = bias + sum(wk * float(feats.get(k, 0.0)) for k, wk in w.items())
            for side in ('c', 'r'):
                cls = feats.get(f'class_{side}', -1)
                if cls is not None and cls >= 0 and side in cw:
                    z += float(cw[side][cls])
            return 1.0 / (1.0 + math.exp(-z))
        return judge
    if kind == 'mlp':
        return MlpJudge(spec)
    raise ValueError(f'unknown judge type {kind}')


def _round_record(walk, start, logp=None, cand=None):
    rec = dict(start=int(start), accepted=walk['accepted'], strict_accepted=walk['strict_accepted'],
               admissions=walk['admissions'])
    kl = 0.0
    if logp is not None:
        for a in walk['admissions']:
            p_a = float(logp[a['t']].max().exp())
            a['p_argmax'] = p_a
            a['kl_eq'] = min_flip_kl(p_a, a['gap'])
            kl += a['kl_eq']
    rec['kl_eq'] = kl
    if 'scored' in walk:  # only with a judge (see walk_block)
        rec['scored'] = walk['scored']
    return rec


@torch.inference_mode()
def admitted_speculative(target, draft, ids, max_new_tokens, eos, cfg, judge=None, meta=None, token_class=None):
    """DFlash greedy loop with the admission rule. Returns (tokens, rounds); see walk_block."""
    meta = meta or levers.draft_meta(draft)
    base = levers.base_of(target)
    block, mask = meta['block'], meta['mask']
    n = ids.shape[1]
    end = n + max_new_tokens
    device = ids.device
    tokens = torch.full((1, end + block), mask, dtype=torch.long, device=device)
    positions = torch.arange(tokens.shape[1], device=device)[None]
    from transformers import DynamicCache
    tc, dc = DynamicCache(), DynamicCache()
    out = base(ids, position_ids=positions[:, :n], past_key_values=tc, use_cache=True,
               logits_to_keep=1, output_hidden_states=True)
    tokens[:, :n] = ids
    tokens[:, n] = out.logits[:, -1].argmax(-1)
    hidden = levers.features_from_hidden(out.hidden_states, meta['taps'])
    ledger = Ledger(cfg)
    start = n
    rounds = []
    while start < end:
        cand = tokens[:, start:start + block].clone()
        proposed = base.lm_head(draft(target_hidden=hidden, noise_embedding=base.model.embed_tokens(cand),
                                      position_ids=positions[:, dc.get_seq_length():start + block],
                                      past_key_values=dc, use_cache=True, is_causal=False)[:, 1:]).argmax(-1)
        dc.crop(start)
        cand[:, 1:] = proposed
        out = base(cand, position_ids=positions[:, start:start + block], past_key_values=tc,
                   use_cache=True, output_hidden_states=True)
        logp = out.logits[0].float().log_softmax(-1)          # (block, V)
        posterior = logp.argmax(-1)                            # (block,)
        best = logp.gather(-1, posterior[:, None])[:, 0]
        draft_logp = logp[:-1].gather(-1, cand[0, 1:, None])[:, 0]
        gap = (best[:-1] - draft_logp).clamp_min(0).tolist()
        exact = cand[0, 1:].eq(posterior[:-1]).tolist()
        hidden_last = out.hidden_states[-1][0]
        score_fn = None
        if judge is not None and cfg.enabled:
            score_fn = lambda t, omega: judge(block_features(logp, cand[0], hidden_last, t, omega, token_class))
        walk = walk_block(exact, gap, cfg, score_fn=score_fn, ledger=ledger)
        accepted = walk['accepted']
        tokens[:, start:start + accepted + 1] = cand[:, :accepted + 1]
        tokens[:, start + accepted + 1] = posterior[accepted]
        committed = cand[0, :accepted + 1]
        ledger.commit(accepted + 1, len(walk['admissions']))
        rounds.append(_round_record(walk, start, logp, cand[0]))
        start += accepted + 1
        tc.crop(start)
        hidden = levers.features_from_hidden(out.hidden_states, meta['taps'])[:, :accepted + 1]
        if torch.isin(committed, eos).any() or torch.isin(tokens[0, start:start + 1], eos).any():
            break
    result = tokens[:, :min(start + 1, end)]
    stops = torch.isin(result[0, n:], eos).nonzero(as_tuple=True)[0]
    if len(stops):
        result = result[:, :n + int(stops[0].item()) + 1]
    return result, rounds


def admission_summary(rounds, n_output):
    """Rounds, tokens per round, admissions per 100 committed tokens, KL-equivalent per token."""
    n_rounds = max(len(rounds), 1)
    committed = sum(r['accepted'] + 1 for r in rounds)
    admissions = [a for r in rounds for a in r['admissions']]
    kl = sum(r.get('kl_eq', 0.0) for r in rounds)
    return dict(rounds=len(rounds), output_tokens=n_output, committed_tokens=committed,
                tokens_per_round=committed / n_rounds,
                strict_tokens_first_mismatch=sum(r['strict_accepted'] + 1 for r in rounds) / n_rounds,
                admissions=len(admissions), admissions_per_100=100.0 * len(admissions) / max(committed, 1),
                mean_omega=(sum(a['omega'] for a in admissions) / len(admissions)) if admissions else None,
                kl_eq_per_token=kl / max(committed, 1))


class AdmissionHook:
    """Drop-in acceptance for the official decoder: hook(logits, block_ids, posterior, hidden_states) -> accepted.

    With a judge, each round record also has ``scored`` (every candidate that the judge scored, see
    walk_block), and the hook counts the judge's own time: ``judge_calls`` and ``judge_seconds`` since the
    last reset(). One judge call is block_features plus the judge, between two perf_counter() reads. The
    hook reads ``exact`` and ``gap`` with .tolist() before the judge runs, so no earlier GPU work is
    waiting; the judge result is a Python float, so its GPU work is finished at the second read. Thus the
    window holds the feature and judge work and their host syncs, and nothing else.
    """

    def __init__(self, cfg, judge=None, token_class=None):
        self.cfg, self.judge, self.token_class = cfg, judge, token_class
        self.reset()

    def reset(self):
        self.ledger = Ledger(self.cfg)
        self.rounds = []
        self.judge_calls = 0
        self.judge_seconds = 0.0
        self.history = []  # committed output tokens (loop guard only), last 64

    def _veto(self, cand_list):
        P = int(getattr(self.cfg, 'loop_guard', 0) or 0)
        if self.history:
            self.history[-1] = cand_list[0]  # block slot 0 is the last committed token
        else:
            self.history = [cand_list[0]]
        hist = self.history
        return lambda t: makes_repeat(hist + cand_list[1:t + 2], P)

    def __call__(self, logits, block_ids, posterior, hidden_states, start=0):
        logp = logits[0].float().log_softmax(-1)
        post = posterior[0]
        best = logp.gather(-1, post[:, None])[:, 0]
        cand = block_ids[0]
        draft_logp = logp[:-1].gather(-1, cand[1:, None])[:, 0]
        gap = (best[:-1] - draft_logp).clamp_min(0).tolist()
        exact = cand[1:].eq(post[:-1]).tolist()
        score_fn = None
        if self.judge is not None and self.cfg.enabled:
            hidden_last = hidden_states[-1][0]

            def score_fn(t, omega):
                t0 = time.perf_counter()
                score = self.judge(block_features(logp, cand, hidden_last, t, omega, self.token_class))
                self.judge_seconds += time.perf_counter() - t0
                self.judge_calls += 1
                return score
        veto = None
        if getattr(self.cfg, 'loop_guard', 0) and self.cfg.enabled:
            cand_list = cand.tolist()
            veto = self._veto(cand_list)
        walk = walk_block(exact, gap, self.cfg, score_fn=score_fn, ledger=self.ledger, veto=veto)
        self.ledger.commit(walk['accepted'] + 1, len(walk['admissions']))
        rec = _round_record(walk, start, logp, cand)
        if veto is not None:
            rec['vetoed'] = walk['vetoed']
            acc = walk['accepted']
            self.history = (self.history + cand_list[1:acc + 1] + [int(post[acc])])[-64:]
        self.rounds.append(rec)
        return walk['accepted']


# ---------------------------------------------------------------------------
# Free acceptance after the graded code answer (overnight 2026-10-29, arm PA-delta4, plan section 7)
# ---------------------------------------------------------------------------

POST_ANSWER_SETS = ('humaneval', 'mbpp')
# The characters that str.splitlines() treats as line breaks.
LINE_BREAK_CHARS = frozenset('\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029')


def graded_answer_end(name, text, row, mbpp_fallback=True):
    """End (character index) of the graded code block in ``text``, or None while it is not known.

    The graded block is the block that code_grading grades, as vd_v1_admission_position.graded_block selects it
    (the definition of scripts/ov_cpu_post_answer.py, code_ends "variant"), found online on a prefix:

    * HumanEval: the first closed Python block that defines the entry point. (The grader's fallback, block 0 when
      no block defines the entry point, is not known before the output ends; it gives None.)
    * MBPP: the first closed Python block that defines a name the tests call (code_grading.tested_names); with
      ``mbpp_fallback`` (default), else the first closed Python block with a top-level def, the block that the
      grader binds to the tested name (code_grading.mbpp_alias). The MBPP prompts do not give the function name,
      so most outputs take this branch. Residual risk: a later block that defines a tested name would become the
      graded block; the gate G-PA checks the graded program against delta-4 for this reason.
    * The blocks are the parse of code_grading.python_blocks with character spans (fence_spans). The closing fence
      line must end with a line break in ``text`` (without it, the next token could turn the line into an opening
      fence such as "```python").

    Once a value is returned for a prefix, every longer text gives the same value. Other sets give None.
    """
    if name not in POST_ANSWER_SETS or row is None:
        return None
    import code_grading
    import vd_v1_admission_position as AP
    names = [row['entry_point']] if name == 'humaneval' else code_grading.tested_names(row)
    blocks, _ = AP.fence_spans(text)
    for b in blocks:
        if not b['closed']:
            return None  # an unclosed block is the last block
        hit = any(code_grading.top_level_defines(b['code'], n) for n in names)
        if not hit and name == 'mbpp' and mbpp_fallback:
            hit = re.search(r'^(?:async\s+)?def\s', b['code'], re.M) is not None
        if hit:
            end = b['end']
            return end if end > 0 and text[end - 1] in LINE_BREAK_CHARS else None
    return None


class PostAnswerHook(AdmissionHook):
    """AdmissionHook plus free acceptance after the graded code answer (arm PA-delta4, plan section 7).

    Call set_prompt(name, row) before each decoder call (reset() keeps the prompt). For a HumanEval or MBPP
    row the hook follows the committed output: at the start of each round it knows every output token before
    the round's drafts (the tokens committed in earlier rounds and the round's first block token). When the
    text of these tokens (``decode``, the text that the grader reads) holds the end of the graded block
    (``trigger``, default graded_answer_end), free mode starts and stays on: in this round and in every later
    round every mismatch is admitted for free (walk_block ``free``), except when the draft token or the
    target's own token at that position is in ``eos_ids``: EOS is never admitted for free, and a free admission
    never replaces the target's decision to end the output (the "EOS rejections" that
    scripts/ov_cpu_post_answer.py counts as not admissible). Such a mismatch goes through the configured rule as
    before. Free admissions are not counted in the ledger, in per_block or in admission_summary.

    Before free mode starts the hook is the AdmissionHook. Thus the output tokens before ``free_from`` (the
    output offset of the first draft of the first free round) are the tokens of the plain rule, and the
    graded block lies inside them. Sets without a row (math): the hook is the AdmissionHook for all rounds.

    The trigger runs only when the new tokens hold a line break (the closing fence line needs one).
    """

    def __init__(self, cfg, decode, eos_ids, judge=None, token_class=None, trigger=None):
        self.decode = decode
        self.eos_ids = frozenset(int(x) for x in eos_ids)
        self.trigger = trigger or graded_answer_end
        self.name, self.row = None, None
        super().__init__(cfg, judge=judge, token_class=token_class)

    def set_prompt(self, name, row):
        self.name, self.row = name, row

    @property
    def watching(self):
        return self.row is not None and self.name in POST_ANSWER_SETS

    def reset(self):
        super().reset()
        self.out_ids = []          # output tokens committed by the rounds so far
        self.checked = 0           # output tokens already scanned for a line break
        self.free_from = None      # output offset where free mode starts (None: not started)
        self.answer_end_char = None
        self.free_rounds = 0
        self.free_admissions = 0
        self.eos_blocked = 0       # free rounds that stopped at a mismatch with a draft or target EOS
        self.trigger_checks = 0

    def _check(self, known):
        piece = self.decode(known[max(0, self.checked - 2):])
        self.checked = len(known)
        if not any(ch in LINE_BREAK_CHARS for ch in piece):
            return
        self.trigger_checks += 1
        end = self.trigger(self.name, self.decode(known), self.row)
        if end is not None:
            self.free_from = len(known)
            self.answer_end_char = int(end)

    def __call__(self, logits, block_ids, posterior, hidden_states, start=0):
        cand_ids = block_ids[0].tolist()
        if self.free_from is None and self.watching:
            self._check(self.out_ids + cand_ids[:1])
        free_mode = self.free_from is not None
        logp = logits[0].float().log_softmax(-1)
        post = posterior[0]
        best = logp.gather(-1, post[:, None])[:, 0]
        cand = block_ids[0]
        draft_logp = logp[:-1].gather(-1, cand[1:, None])[:, 0]
        gap = (best[:-1] - draft_logp).clamp_min(0).tolist()
        exact = cand[1:].eq(post[:-1]).tolist()
        score_fn = None
        if self.judge is not None and self.cfg.enabled:
            hidden_last = hidden_states[-1][0]

            def score_fn(t, omega):
                t0 = time.perf_counter()
                score = self.judge(block_features(logp, cand, hidden_last, t, omega, self.token_class))
                self.judge_seconds += time.perf_counter() - t0
                self.judge_calls += 1
                return score
        free = None
        if free_mode:
            post_ids = post[:-1].tolist()
            free = [x not in self.eos_ids and y not in self.eos_ids for x, y in zip(cand_ids[1:], post_ids)]
        walk = walk_block(exact, gap, self.cfg, score_fn=score_fn, ledger=self.ledger, free=free)
        accepted = walk['accepted']
        self.ledger.commit(accepted + 1, len(walk['admissions']))
        rec = _round_record(walk, start, logp, cand)
        if free_mode:
            rec['free'] = walk['free']
            self.free_rounds += 1
            self.free_admissions += len(walk['free'])
            if accepted < len(exact) and not exact[accepted] and not free[accepted]:
                self.eos_blocked += 1
        self.rounds.append(rec)
        self.out_ids.extend(cand_ids[:accepted + 1])
        return accepted

    def post_answer_record(self):
        """Per-call summary for the output record."""
        return dict(watched=self.watching, free_from=self.free_from, answer_end_char=self.answer_end_char,
                    free_rounds=self.free_rounds, free_admissions=self.free_admissions,
                    eos_blocked=self.eos_blocked, trigger_checks=self.trigger_checks)


__all__ += ['graded_answer_end', 'PostAnswerHook', 'POST_ANSWER_SETS', 'LINE_BREAK_CHARS']


# ---------------------------------------------------------------------------
# The official decoder with the admission rule, built from the pinned upstream source
# ---------------------------------------------------------------------------

_GENERATE = None


def _upstream_generate_source(M):
    """Source text of the upstream `dflash_generate` (decorators included), read from the module file."""
    import ast
    from pathlib import Path
    text = Path(M.__file__).read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'dflash_generate')
    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
    lines = text.splitlines(keepends=True)
    return ''.join(lines[first - 1:node.end_lineno])


def _build_generate_with_admission():
    """`dflash_generate` of the pinned upstream with one change: the accept count comes from `admission`.

    The vendored source stays untouched (common.vendor_revision() hashes it); the
    variant is compiled from the file text at first use, so it cannot drift from the
    pinned decoder. The text comes from the file, not from the module attribute:
    run_dflash_baseline.py replaces `dflash.model.dflash_generate` with a capturing
    wrapper at startup. tests/test_admission.py checks the equivalences.
    """
    import textwrap
    from dflash import model as M
    src = textwrap.dedent(_upstream_generate_source(M))
    src = src.replace('def dflash_generate(', 'def generate_with_admission(', 1)
    old_sig = '    return_stats: bool = False,\n):'
    assert src.count(old_sig) == 1, 'upstream signature changed'
    src = src.replace(old_sig, '    return_stats: bool = False,\n    admission=None,\n):')
    old_acc = ('        acceptance_length = (block_output_ids[:, 1:] == posterior[:, :-1])'
               '.cumprod(dim=1).sum(dim=1)[0].item()\n')
    assert src.count(old_acc) == 1, 'upstream acceptance line changed'
    new_acc = ('        if admission is not None and block_size > 1:\n'
               '            acceptance_length = int(admission(output.logits, block_output_ids, posterior, '
               'output.hidden_states, start))\n'
               '        else:\n    ' + old_acc)
    src = src.replace(old_acc, new_acc)
    namespace = dict(vars(M))
    exec(compile(src, f'{M.__file__}:generate_with_admission', 'exec'), namespace)
    return namespace['generate_with_admission']


def generate_with_admission(*args, **kwargs):
    """Official DFlash decoder plus `admission=` (an AdmissionHook); same signature and return as upstream."""
    global _GENERATE
    if _GENERATE is None:
        _GENERATE = _build_generate_with_admission()
    return _GENERATE(*args, **kwargs)


__all__.append('generate_with_admission')
