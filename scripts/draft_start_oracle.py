"""draft-start-v1 stage 2: offline oracle and rule analysis (CPU only, numpy and stdlib).

Plan: docs/draft-start-selection-plan-2026-12-02.md (sections 6, 7, 9, 10, 11, 15).
The drafter stays frozen. This script reads saved arrays only. It loads no model.

Input (written by scripts/draft_start_collect.py):
  <data-root>/table-<set>.npz   drafter proposals at every response anchor (see load_table)
  <data-root>/prompts.jsonl     prompt rows: id, set, split, domain, source
Output:
  <out-dir>/oracle-<set>.json   all numbers, grids, chosen settings, input hashes
  <out-dir>/oracle-<set>.md     short summary in simple English

Conventions:
- Response x[0..L-1]. Terminal N = L-1 for a text that ends with a stop id, else N = L
  (the same rule as scripts/ov_t_draftability.py score_batch).
- State i (i < N): x[0..i] is known, x[i] is pending. One round = one target verify pass.
- Anchor a <= i, offset d = i - a. Table row a holds the proposals q_a for positions a+1 .. a+B-1.
  The proposals do not depend on the decoding state, so one table serves every offset.
- m(i, a) = number of consecutive matches of q_a with x at positions i+1 .. min(a+B-1, L-1).
  Overlap positions a+1 .. i do not count. j(i, a) = min(N, i + m(i, a) + 1). ell(i) = m(i, i).
- Tokens per round = (sum of N over texts) / rounds, for every method.
- Speed factor = normal rounds / method rounds (ratio of sums over prompts).
- Modeled cost: a round with k drafter calls costs 1 + r * (k - 1). Verify-width costs are ignored.

Use:
  python scripts/draft_start_oracle.py --set main
  python scripts/draft_start_oracle.py --set smoke
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path('/home/vipen/Documents/viplol/data/target-drift/draft-start-v1')
OUT_DIR = REPO / 'results' / 'draft-start-v1'
EXPERIMENT = 'draft-start-v1'

# Frozen grids and settings. Do not change them after the first calibration run.
GRIDS = {
    'small_offsets': [0, 1, 2],
    'fixed_offset_d': [1, 2, 4],
    'width_control_d': [1, 2, 4],
    'random_offsets': [0, 1, 2],
    'random_seeds': list(range(20)),
    'recent_acceptance': {'d_star': [1, 2], 'k': [0, 1, 2, 3, 5]},
    'overlap_variants': ['v1', 'v2', 'v3'],
    'confidence_h': [1, 2, 4],
    'cost_r': [0.0, 0.1, 0.2, 0.3],
    'diagnostic_d': [1, 2, 4],
}
BOOT_DRAWS = 2000
BOOT_SEED = 17
GATE_R = 0.2
SELECT_SPLIT = 'calibration'
EVAL_SPLIT = 'pilot'
DOMAINS = ('math', 'code', 'general')
LOG_FLOOR = 1e-30  # floor for log(draft_p1)

KIND_BASE = 'baseline'
KIND_ORACLE = 'oracle (not deployable)'
KIND_RULE = 'deployable rule'
KIND_CONTROL = 'deployable rule (control)'
TREE_NAME = 'tree_union_small'


def ist_now():
    return dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def log(message):
    print(f'[{ist_now()}] {message}', flush=True)


# ---------------------------------------------------------------------------
# Table and texts
# ---------------------------------------------------------------------------

def match_runs(x, props, block):
    """run[a, k] = consecutive matches of q_a with x from column k on (column k = position a+1+k).

    Positions past the text end (> L-1) never match. Column block-1 is a zero stop.
    """
    L = int(len(x))
    run = np.zeros((L, block), dtype=np.int64)
    if L == 0:
        return run
    pos = np.arange(L)[:, None] + 1 + np.arange(block - 1)[None, :]
    inside = pos <= L - 1
    truth = np.asarray(x)[np.minimum(pos, L - 1)]
    match = inside & (np.asarray(props) == truth)
    for k in range(block - 2, -1, -1):
        run[:, k] = np.where(match[:, k], run[:, k + 1] + 1, 0)
    return run


class Text:
    """One fixed target response with its proposal rows (response-relative positions)."""

    def __init__(self, tid, x, ended, props, block, p1=None, gap=None, tagree=None, meta=None, index=0):
        self.id = str(tid)
        self.index = int(index)
        self.meta = dict(meta or {})
        self.x = np.asarray(x, dtype=np.int64).reshape(-1)
        self.L = int(self.x.size)
        self.ended = bool(ended)
        if self.ended and self.L == 0:
            raise ValueError(f'text {tid}: ended but empty')
        self.N = self.L - 1 if self.ended else self.L
        self.B = int(block)
        self.props = np.asarray(props, dtype=np.int64).reshape(self.L, self.B - 1)
        self.p1 = (np.ones((self.L, self.B - 1)) if p1 is None
                   else np.asarray(p1, dtype=np.float64).reshape(self.L, self.B - 1))
        self.gap = np.zeros(self.L) if gap is None else np.asarray(gap, dtype=np.float64).reshape(self.L)
        self.tagree = (np.zeros(self.L, dtype=bool) if tagree is None
                       else np.asarray(tagree, dtype=bool).reshape(self.L))
        self.run = match_runs(self.x, self.props, self.B)

    def m(self, i, a):
        """Future matches of anchor a at state i (positions > i only)."""
        if not 0 <= a <= i < self.L:
            raise ValueError(f'bad state/anchor i={i} a={a} L={self.L}')
        d = i - a
        if d > self.B - 2:
            return 0
        return int(self.run[a, d])

    def j(self, i, a):
        """Next pending position after a round at state i with anchor a."""
        return min(self.N, i + self.m(i, a) + 1)

    def ell(self, i):
        return self.m(i, i)

    def width(self, i, horizon):
        """Verify tokens of one candidate: 1 pending + horizon proposals, clipped at position L-1."""
        return max(1, min(1 + horizon, self.L - i))


def load_table(path, block=None):
    """Load table-<set>.npz. Return a dict of arrays and the block size."""
    try:
        z = np.load(path, allow_pickle=False)
        arrays = {k: z[k] for k in z.files}
    except ValueError:
        z = np.load(path, allow_pickle=True)  # own file; text_ids may be saved as objects
        arrays = {k: z[k] for k in z.files}
    need = ('text_ids', 'resp_offsets', 'resp_tokens', 'ended', 'proposals', 'draft_p1', 'target_gap',
            'target_agree', 'block_size')
    missing = [k for k in need if k not in arrays]
    if missing:
        raise ValueError(f'{path}: missing arrays {missing}')
    B = int(block) if block else int(np.asarray(arrays['block_size']).reshape(-1)[0])
    T = len(arrays['text_ids'])
    off = np.asarray(arrays['resp_offsets'], dtype=np.int64)
    total = int(off[-1]) if off.size else 0
    checks = [
        (off.shape == (T + 1,), 'resp_offsets shape'),
        (np.all(np.diff(off) >= 0) and (off[0] == 0 if off.size else True), 'resp_offsets order'),
        (arrays['resp_tokens'].shape == (total,), 'resp_tokens shape'),
        (arrays['ended'].shape == (T,), 'ended shape'),
        (arrays['proposals'].shape == (total, B - 1), f'proposals shape (block {B})'),
        (arrays['draft_p1'].shape == (total, B - 1), 'draft_p1 shape'),
        (arrays['target_gap'].shape == (total,), 'target_gap shape'),
        (arrays['target_agree'].shape == (total,), 'target_agree shape'),
    ]
    bad = [name for ok, name in checks if not ok]
    if bad:
        raise ValueError(f'{path}: bad table ({", ".join(bad)})')
    arrays['block'] = B
    return arrays


def load_prompts(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_texts(table, prompt_rows, set_name):
    """Texts in table order, with split, domain and source from prompts.jsonl."""
    by_id = {}
    for r in prompt_rows:
        key = str(r['id'])
        if key not in by_id or r.get('set') == set_name:
            by_id[key] = r
    B = table['block']
    off = table['resp_offsets']
    texts = []
    for t, tid in enumerate(table['text_ids']):
        tid = str(tid)
        if tid not in by_id:
            raise ValueError(f'text {tid} is not in prompts.jsonl')
        r = by_id[tid]
        s, e = int(off[t]), int(off[t + 1])
        meta = dict(split=r.get('split'), domain=r.get('domain'), source=r.get('source'), set=r.get('set'))
        texts.append(Text(tid, table['resp_tokens'][s:e], table['ended'][t], table['proposals'][s:e], B,
                          p1=table['draft_p1'][s:e], gap=table['target_gap'][s:e],
                          tagree=table['target_agree'][s:e], meta=meta, index=t))
    return texts


# ---------------------------------------------------------------------------
# Online view and deployable rules
# ---------------------------------------------------------------------------

Round = namedtuple('Round', 'd accepted horizon')


def _ro(a):
    v = a.view()
    v.flags.writeable = False
    return v


class View:
    """All that a deployable rule may see at state i.

    Known tokens x[0..i], target gap and agree flags at positions < i (known after the previous verify),
    the records of earlier rounds, and the rows of the candidates drafted in this round. Nothing else:
    no tokens past i, no undrafted rows, no future acceptance.
    """

    def __init__(self, text, i, history, drafted=()):
        self.i = int(i)
        self.B = text.B
        self.known = _ro(text.x[:i + 1])
        self.gap = _ro(text.gap[:i])
        self.target_agree = _ro(text.tagree[:i])
        self.history = tuple(history)
        self.drafted = tuple(drafted)
        self._rows = {d: (_ro(text.props[i - d]), _ro(text.p1[i - d])) for d in self.drafted}

    def proposals(self, d):
        """Proposals of the drafted candidate d (row a = i-d; column k = position a+1+k)."""
        return self._rows[d][0]

    def probs(self, d):
        return self._rows[d][1]

    def overlap_agrees(self, d):
        """True if the proposals of candidate d at the known positions i-d+1 .. i equal x there."""
        q = self.proposals(d)
        return bool(np.array_equal(q[:d], self.known[self.i - d + 1:]))


def available(i, offsets):
    return tuple(d for d in offsets if d <= i)


class Policy:
    """A rule runs in two steps: plan (offsets to draft, before drafting) and choose (what to verify)."""
    name = ''

    def reset(self, text):
        pass

    def plan(self, view):
        raise NotImplementedError

    def choose(self, view):
        """Return a list of (offset, horizon) to verify. Horizon = proposals beyond i that the verifier checks."""
        raise NotImplementedError


class FixedOffset(Policy):
    """P0 (d = 0) and P1: anchor a = i - min(d, i)."""

    def __init__(self, d):
        self.d = d

    def plan(self, view):
        return (min(self.d, view.i),)

    def choose(self, view):
        d = view.drafted[0]
        return [(d, view.B - 1 - d)]


class WidthControl(Policy):
    """P2: normal start, proposals cut to the horizon of fixed offset min(d, i) (same verify width)."""

    def __init__(self, d):
        self.d = d

    def plan(self, view):
        return (0,)

    def choose(self, view):
        return [(0, view.B - 1 - min(self.d, view.i))]


class RandomOffset(Policy):
    """P3: offset uniform over the available small offsets. One generator per (seed, text)."""

    def __init__(self, seed, offsets=(0, 1, 2)):
        self.seed = seed
        self.offsets = tuple(offsets)
        self.rng = None

    def reset(self, text):
        self.rng = np.random.default_rng([self.seed, text.index])

    def plan(self, view):
        opts = available(view.i, self.offsets)
        return (opts[int(self.rng.integers(0, len(opts)))],)

    def choose(self, view):
        d = view.drafted[0]
        return [(d, view.B - 1 - d)]


class RecentAcceptance(Policy):
    """P4: before drafting. Offset d* if the previous round accepted <= k drafts, else 0. First round 0."""

    def __init__(self, d_star, k):
        self.d_star, self.k = d_star, k

    def plan(self, view):
        if not view.history:
            return (0,)
        if view.history[-1].accepted <= self.k:
            return (min(self.d_star, view.i),)
        return (0,)

    def choose(self, view):
        d = view.drafted[0]
        return [(d, view.B - 1 - d)]


class OverlapAgreement(Policy):
    """P5: draft offsets 0, 1, 2; use overlap agreement with known tokens.

    v1: largest agreeing d in {2, 1}, else 0.
    v2: as v1, but only after a round that ended with a miss; else draft offset 0 only (1 call).
    v3: smallest agreeing d in {1, 2}, else 0.
    """

    def __init__(self, variant, offsets=(0, 1, 2)):
        self.variant = variant
        self.offsets = tuple(offsets)

    def plan(self, view):
        if self.variant == 'v2':
            last = view.history[-1] if view.history else None
            if last is None or last.accepted >= last.horizon:
                return (0,)
        return available(view.i, self.offsets)

    def choose(self, view):
        agree = [d for d in view.drafted if d > 0 and view.overlap_agrees(d)]
        if not agree:
            d = 0
        elif self.variant in ('v1', 'v2'):
            d = max(agree)
        else:
            d = min(agree)
        return [(d, view.B - 1 - d)]


class DraftConfidence(Policy):
    """P6: draft offsets 0, 1, 2; choose the highest sum of log draft_p1 over the first h proposals beyond i.

    h is capped by the proposals available beyond i (B-1-d). Ties go to the smaller offset.
    """

    def __init__(self, h, offsets=(0, 1, 2)):
        self.h = h
        self.offsets = tuple(offsets)

    def plan(self, view):
        return available(view.i, self.offsets)

    def score(self, view, d):
        h = min(self.h, view.B - 1 - d)
        p = view.probs(d)[d:d + h]
        return float(np.sum(np.log(np.maximum(p, LOG_FLOOR))))

    def choose(self, view):
        best_d, best_s = None, None
        for d in sorted(view.drafted):
            s = self.score(view, d)
            if best_s is None or s > best_s:
                best_d, best_s = d, s
        return [(best_d, view.B - 1 - best_d)]


class TreeUnion(Policy):
    """P7: draft offsets 0, 1, 2 and verify all in one pass; keep the longest progress."""

    def __init__(self, offsets=(0, 1, 2)):
        self.offsets = tuple(offsets)

    def plan(self, view):
        return available(view.i, self.offsets)

    def choose(self, view):
        return [(d, view.B - 1 - d) for d in view.drafted]


def _check_plan(drafted, i, B):
    if not drafted or len(set(drafted)) != len(drafted):
        raise ValueError(f'bad plan {drafted}')
    for d in drafted:
        if not 0 <= d <= min(i, B - 2):
            raise ValueError(f'offset {d} not allowed at state {i}')


def simulate(text, policy, trace=False):
    """Run a deployable rule over one text. The table plays the verifier; the rule sees only a View."""
    B = text.B
    policy.reset(text)
    i, history = 0, []
    rounds = calls = verify = 0
    hist = Counter()
    steps = []
    while i < text.N:
        drafted = tuple(policy.plan(View(text, i, history)))
        _check_plan(drafted, i, B)
        verified = policy.choose(View(text, i, history, drafted))
        best = None
        for d, h in sorted(verified):
            if d not in drafted or not 0 <= h <= B - 1 - d:
                raise ValueError(f'bad verify choice d={d} h={h} at state {i}')
            m = min(text.m(i, i - d), h)
            j = min(text.N, i + m + 1)
            verify += text.width(i, h)
            if best is None or j > best[0]:
                best = (j, d, m, h)
        j, d, m, h = best
        rounds += 1
        calls += len(drafted)
        hist[d] += 1
        history.append(Round(d, m, h))
        if trace:
            steps.append(dict(i=i, drafted=drafted, verified=tuple(verified), d=d, accepted=m, j=j))
        i = j
    out = dict(rounds=rounds, calls=calls, verify=verify, hist=dict(hist), accepted=[r.accepted for r in history])
    if trace:
        out['steps'] = steps
    return out


# ---------------------------------------------------------------------------
# Oracles (use the future output; not deployable)
# ---------------------------------------------------------------------------

def dp_retained(text, offsets):
    """Plan 9.2, round count: V(N) = 0, V(i) = min over d in offsets (d <= i) of 1 + V(j(i, i-d)).

    Ties go to the smaller offset. Returns (V, choice).
    """
    N = text.N
    offsets = sorted(offsets)
    V = np.zeros(N + 1, dtype=np.int64)
    choice = np.zeros(N + 1, dtype=np.int64)
    for i in range(N - 1, -1, -1):
        best, best_d = None, None
        for d in offsets:
            if d > i:
                break
            v = 1 + V[text.j(i, i - d)]
            if best is None or v < best:
                best, best_d = v, d
        V[i], choice[i] = best, best_d
    return V, choice


def restart_choices(A, mode):
    """Allowed advances u, largest first. mode: normal = {A}; restricted = {A, A-1, A-2} (min 1); full = 1..A."""
    if mode == 'normal':
        return [A]
    if mode == 'restricted':
        return sorted({A, max(1, A - 1), max(1, A - 2)}, reverse=True)
    if mode == 'full':
        return list(range(A, 0, -1))
    raise ValueError(mode)


def dp_restart(text, mode):
    """Plan 9.1: A(i) = min(N-i, 1+ell(i)); R(N) = 0; R(i) = 1 + min over u of R(i+u). Ties go to the larger u."""
    N = text.N
    R = np.zeros(N + 1, dtype=np.int64)
    choice = np.zeros(N + 1, dtype=np.int64)
    for i in range(N - 1, -1, -1):
        A = min(N - i, 1 + text.ell(i))
        best, best_u = None, None
        for u in restart_choices(A, mode):
            v = 1 + R[i + u]
            if best is None or v < best:
                best, best_u = v, u
        R[i], choice[i] = best, best_u
    return R, choice


def oracle_retained(text, offsets):
    V, choice = dp_retained(text, offsets)
    i = rounds = verify = 0
    hist = Counter()
    while i < text.N:
        d = int(choice[i])
        verify += text.width(i, text.B - 1 - d)
        hist[d] += 1
        rounds += 1
        i = text.j(i, i - d)
    assert rounds == (int(V[0]) if text.N > 0 else 0)
    return dict(rounds=rounds, calls=rounds, verify=verify, hist=dict(hist))


def oracle_restart(text, mode):
    R, choice = dp_restart(text, mode)
    i = rounds = verify = 0
    hist = Counter()
    while i < text.N:
        A = min(text.N - i, 1 + text.ell(i))
        u = int(choice[i])
        verify += text.width(i, text.B - 1)  # the full block is verified before the restart choice
        hist[A - u] += 1  # back-off from the longest legal advance
        rounds += 1
        i += u
    assert rounds == (int(R[0]) if text.N > 0 else 0)
    return dict(rounds=rounds, calls=rounds, verify=verify, hist=dict(hist))


def oracle_myopic(text, offsets):
    """Per round, the offset with the longest progress (ties: smaller d). One drafter call charged."""
    i = rounds = verify = 0
    hist = Counter()
    while i < text.N:
        best = None
        for d in available(i, sorted(offsets)):
            j = text.j(i, i - d)
            if best is None or j > best[0]:
                best = (j, d)
        j, d = best
        verify += text.width(i, text.B - 1 - d)
        hist[d] += 1
        rounds += 1
        i = j
    return dict(rounds=rounds, calls=rounds, verify=verify, hist=dict(hist))


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

Method = namedtuple('Method', 'name family kind description choice_kind run grid')


def _policy_run(make):
    return lambda text: simulate(text, make())


def build_methods(B):
    """All methods for block size B. Offsets above B-2 are skipped (no future proposal is left)."""
    small = [d for d in GRIDS['small_offsets'] if d <= B - 2]
    full = list(range(0, B - 1))
    ms = [Method('normal', 'P0 normal', KIND_BASE, 'Normal DFlash: anchor a = i.', 'offset',
                 _policy_run(lambda: FixedOffset(0)), None)]
    ms += [
        Method('oracle_retained_small', 'oracle retained output', KIND_ORACLE,
               f'Retained-output DP, offsets {small} (plan 9.2).', 'offset',
               lambda t, s=small: oracle_retained(t, s), None),
        Method('oracle_retained_d01', 'oracle retained output', KIND_ORACLE,
               'Retained-output DP, offsets [0, 1] (plan 9.2).', 'offset',
               lambda t: oracle_retained(t, [0, 1]), None),
        Method('oracle_retained_full', 'oracle retained output', KIND_ORACLE,
               f'Retained-output DP, offsets 0..{B - 2} (plan 9.2).', 'offset',
               lambda t, f=full: oracle_retained(t, f), None),
        Method('oracle_restart_full', 'oracle early restart', KIND_ORACLE,
               'Early-restart DP, any advance 1..A(i) (plan 9.1).', 'back-off A-u',
               lambda t: oracle_restart(t, 'full'), None),
        Method('oracle_restart_restricted', 'oracle early restart', KIND_ORACLE,
               'Early-restart DP, advance in {A, A-1, A-2} (plan 9.1).', 'back-off A-u',
               lambda t: oracle_restart(t, 'restricted'), None),
        Method('oracle_myopic_small', 'oracle myopic', KIND_ORACLE,
               f'Per round, the best offset in {small} with future knowledge; 1 call charged.', 'offset',
               lambda t, s=small: oracle_myopic(t, s), None),
    ]
    for d in GRIDS['fixed_offset_d']:
        if d <= B - 2:
            ms.append(Method(f'fixed_d{d}', 'P1 fixed offset', KIND_CONTROL,
                             f'Fixed offset: a = i - min({d}, i).', 'offset',
                             _policy_run(lambda d=d: FixedOffset(d)), None))
    for d in GRIDS['width_control_d']:
        if d <= B - 2:
            ms.append(Method(f'width_d{d}', 'P2 width control', KIND_CONTROL,
                             f'Normal start, horizon cut to B-1-min({d}, i) (same width as fixed_d{d}).', 'offset',
                             _policy_run(lambda d=d: WidthControl(d)), None))
    ms.append(Method(TREE_NAME, 'P7 tree union', KIND_CONTROL,
                     f'Draft offsets {small}, verify all in one pass, keep the longest.', 'offset',
                     _policy_run(lambda s=small: TreeUnion(s)), None))
    g = GRIDS['recent_acceptance']
    for ds in g['d_star']:
        if ds > B - 2:
            continue
        for k in g['k']:
            ms.append(Method(f'recent_acc_d{ds}_k{k}', 'P4 recent acceptance', KIND_RULE,
                             f'Before drafting: offset {ds} if the previous round accepted <= {k} drafts, else 0.',
                             'offset', _policy_run(lambda ds=ds, k=k: RecentAcceptance(ds, k)), 'P4'))
    for v in GRIDS['overlap_variants']:
        ms.append(Method(f'overlap_{v}', 'P5 overlap agreement', KIND_RULE,
                         {'v1': 'Draft 0,1,2; largest agreeing offset, else 0.',
                          'v2': 'As v1, only after a round with a miss (else 1 call).',
                          'v3': 'Draft 0,1,2; smallest agreeing offset, else 0.'}[v],
                         'offset', _policy_run(lambda v=v, s=small: OverlapAgreement(v, s)), 'P5'))
    for h in GRIDS['confidence_h']:
        ms.append(Method(f'confidence_h{h}', 'P6 draft confidence', KIND_RULE,
                         f'Draft 0,1,2; highest sum of log draft_p1 over the first {h} proposals beyond i.',
                         'offset', _policy_run(lambda h=h, s=small: DraftConfidence(h, s)), 'P6'))
    return ms


RANDOM_NAME = 'random_small'


def run_random(texts, B):
    """P3 over all seeds. Returns per-text mean stats and per-seed rounds."""
    small = [d for d in GRIDS['random_offsets'] if d <= B - 2]
    seeds = GRIDS['random_seeds']
    per_seed = {s: [simulate(t, RandomOffset(s, small)) for t in texts] for s in seeds}
    mean = []
    for ti in range(len(texts)):
        hist = Counter()
        for s in seeds:
            hist.update(per_seed[s][ti]['hist'])
        mean.append(dict(rounds=float(np.mean([per_seed[s][ti]['rounds'] for s in seeds])),
                         calls=float(np.mean([per_seed[s][ti]['calls'] for s in seeds])),
                         verify=float(np.mean([per_seed[s][ti]['verify'] for s in seeds])),
                         hist={k: v / len(seeds) for k, v in hist.items()}))
    return mean, {s: [r['rounds'] for r in per_seed[s]] for s in seeds}


def random_method(B):
    small = [d for d in GRIDS['random_offsets'] if d <= B - 2]
    return Method(RANDOM_NAME, 'P3 random offset', KIND_CONTROL,
                  f'Offset uniform over available {small}; mean over {len(GRIDS["random_seeds"])} seeds.',
                  'offset', None, None)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def boot_indices(n, draws=BOOT_DRAWS, seed=BOOT_SEED):
    """Paired resample indices over prompts (same matrix for every method in a group)."""
    return np.random.default_rng(seed).integers(0, n, size=(draws, n)) if n else np.zeros((draws, 0), int)


def ratio_ci(num, den, idx):
    """95 % interval of sum(num[idx]) / sum(den[idx]) over the resample rows of idx."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    if idx.shape[1] == 0:
        return None
    a, b = num[idx].sum(1), den[idx].sum(1)
    ok = b > 0
    if not ok.any():
        return None
    r = a[ok] / b[ok]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def modeled_cost(rounds, calls, r):
    """Sum of 1 + r * (k - 1) over rounds = rounds + r * (calls - rounds)."""
    return np.asarray(rounds, dtype=np.float64) + r * (np.asarray(calls, dtype=np.float64)
                                                       - np.asarray(rounds, dtype=np.float64))


def quantiles(v):
    if len(v) == 0:
        return None
    q = np.percentile(v, [0, 25, 50, 75, 100])
    return dict(min=float(q[0]), q25=float(q[1]), median=float(q[2]), q75=float(q[3]), max=float(q[4]))


def gate_label(reduction, modeled_r):
    """Plan section 11 oracle gate, applied on the pilot split."""
    if reduction is None:
        return 'n/a'
    if reduction < 0.05:
        return 'stop'
    if reduction < 0.10:
        return 'small selector test only'
    if modeled_r is not None and modeled_r > 1.0:
        return 'online pilot'
    return 'small selector test only (modeled cost gain not positive at r = 0.2)'


def group_metrics(stats, texts, sel, names, draws=BOOT_DRAWS):
    """Metrics of every method on the texts in sel (list of indices)."""
    sel = list(sel)
    idx = boot_indices(len(sel), draws)
    sum_N = int(sum(texts[t].N for t in sel))
    base = np.array([stats['normal'][t]['rounds'] for t in sel], dtype=np.float64)
    base_rounds = float(base.sum())
    out = dict(texts=len(sel), ended=int(sum(texts[t].ended for t in sel)),
               capped=int(sum(not texts[t].ended for t in sel)), sum_N=sum_N,
               sum_L=int(sum(texts[t].L for t in sel)), methods={})
    acc = [a for t in sel for a in stats['normal'][t].get('accepted', [])]
    out['normal_ov_t_tokens_per_round'] = (sum(a + 1 for a in acc) / len(acc)) if acc else None
    for name in names:
        rows = [stats[name][t] for t in sel]
        rounds = np.array([r['rounds'] for r in rows], dtype=np.float64)
        calls = np.array([r['calls'] for r in rows], dtype=np.float64)
        verify = np.array([r['verify'] for r in rows], dtype=np.float64)
        R = float(rounds.sum())
        hist = Counter()
        for r in rows:
            hist.update({str(k): v for k, v in r['hist'].items()})
        speed = (base_rounds / R) if R > 0 else None
        ok = (base > 0) & (rounds > 0)
        per = base[ok] / rounds[ok]
        modeled = {}
        for r in GRIDS['cost_r']:
            cost = modeled_cost(rounds, calls, r)
            c = float(cost.sum())
            modeled[str(r)] = dict(cost=c, factor=(base_rounds / c) if c > 0 else None,
                                   ci95=ratio_ci(base, cost, idx))
        out['methods'][name] = dict(
            rounds=R, tokens_per_round=(sum_N / R) if R > 0 else None, speed_factor=speed,
            speed_ci95=ratio_ci(base, rounds, idx),
            round_reduction=(1 - R / base_rounds) if base_rounds > 0 else None,
            drafter_calls=float(calls.sum()), calls_per_round=(float(calls.sum()) / R) if R > 0 else None,
            verify_tokens=float(verify.sum()), verify_per_round=(float(verify.sum()) / R) if R > 0 else None,
            choice_hist=dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
            modeled=modeled,
            per_prompt_speed=dict(n=int(ok.sum()), **(quantiles(per) or {}),
                                  worse=int((per < 1 - 1e-12).sum()), equal=int((np.abs(per - 1) <= 1e-12).sum()),
                                  better=int((per > 1 + 1e-12).sum())))
    return out


def select_setting(names, per_text_rounds, splits, select_split=SELECT_SPLIT):
    """Pick the grid setting with the fewest pooled rounds on the select split. Ties: first in grid order.

    per_text_rounds: name -> list of rounds per text. splits: split label per text.
    Only rows with splits[t] == select_split are read.
    """
    rows = [t for t, s in enumerate(splits) if s == select_split]
    if not rows:
        raise ValueError(f'no {select_split} rows for grid selection')
    totals = {n: float(sum(per_text_rounds[n][t] for t in rows)) for n in names}
    chosen = names[0]
    for n in names:
        if totals[n] < totals[chosen]:
            chosen = n
    return chosen, totals


# ---------------------------------------------------------------------------
# Diagnostics (plan section 15, question 1)
# ---------------------------------------------------------------------------

def normal_states(text):
    """States the normal decoder visits, with the outcome of the previous normal round."""
    states, cats = [], []
    i, prev = 0, None
    while i < text.N:
        states.append(i)
        cats.append('first' if prev is None else ('after_full' if prev >= text.B - 1 else 'after_miss'))
        prev = text.ell(i)
        i = min(text.N, i + prev + 1)
    return np.array(states, dtype=np.int64), cats


SCOPES = ('all_states', 'normal_states', 'normal_after_miss', 'normal_after_full', 'normal_first')


def diagnostics(texts, sel, offsets, B):
    """For offset d: m(i, i-d) against min(ell(i), B-1-d), and overlap agreement, per state scope."""
    offsets = [d for d in offsets if d <= B - 2]
    parts = {s: {d: dict(diff=[], agree=[], m=[], base=[]) for d in offsets} for s in SCOPES}
    totals = Counter()
    for t in sel:
        text = texts[t]
        if text.N == 0:
            continue
        st_all = np.arange(text.N)
        st_norm, cats = normal_states(text)
        cats = np.array(cats)
        scope_states = {
            'all_states': st_all,
            'normal_states': st_norm,
            'normal_after_miss': st_norm[cats == 'after_miss'],
            'normal_after_full': st_norm[cats == 'after_full'],
            'normal_first': st_norm[cats == 'first'],
        }
        for s, st in scope_states.items():
            totals[s] += len(st)
            for d in offsets:
                i = st[st >= d]
                if i.size == 0:
                    continue
                md = text.run[i - d, d]
                base = np.minimum(text.run[i, 0], B - 1 - d)
                p = parts[s][d]
                p['diff'].append(md - base)
                p['m'].append(md)
                p['base'].append(base)
                p['agree'].append(text.run[i - d, 0] >= d)
    out = {}
    for s in SCOPES:
        out[s] = dict(states=int(totals[s]), by_offset={})
        for d in offsets:
            p = parts[s][d]
            if not p['diff']:
                out[s]['by_offset'][str(d)] = dict(n=0, unavailable=int(totals[s]))
                continue
            diff = np.concatenate(p['diff'])
            m = np.concatenate(p['m'])
            base = np.concatenate(p['base'])
            agree = np.concatenate(p['agree'])
            n = int(diff.size)

            def mean(v):
                return float(v.mean()) if v.size else None
            out[s]['by_offset'][str(d)] = dict(
                n=n, unavailable=int(totals[s]) - n,
                better=float((diff > 0).mean()), equal=float((diff == 0).mean()), worse=float((diff < 0).mean()),
                mean_diff=float(diff.mean()), mean_m=float(m.mean()), mean_base=float(base.mean()),
                agree_rate=float(agree.mean()), n_agree=int(agree.sum()), n_disagree=int((~agree).sum()),
                mean_m_agree=mean(m[agree]), mean_m_disagree=mean(m[~agree]),
                mean_base_agree=mean(base[agree]), mean_base_disagree=mean(base[~agree]))
    return out


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def analyze(texts, B, set_name, draws=BOOT_DRAWS):
    """Run every method and build the result dict (without file metadata)."""
    methods = build_methods(B)
    stats = {}
    for m in methods:
        stats[m.name] = [m.run(t) for t in texts]
    rmean, rseeds = run_random(texts, B)
    stats[RANDOM_NAME] = rmean
    rmeth = random_method(B)
    all_methods = methods + [rmeth]
    names = [m.name for m in all_methods]
    info = {m.name: dict(family=m.family, kind=m.kind, description=m.description, choice_kind=m.choice_kind,
                         grid=m.grid) for m in all_methods}

    splits = [t.meta.get('split') for t in texts]
    domains = [t.meta.get('domain') for t in texts]
    groups = {'all': list(range(len(texts)))}
    if set_name != 'smoke':
        for sp in (SELECT_SPLIT, EVAL_SPLIT):
            groups[sp] = [t for t in range(len(texts)) if splits[t] == sp]
        for g in ('all', SELECT_SPLIT, EVAL_SPLIT):
            for dom in DOMAINS:
                rows = [t for t in groups[g] if domains[t] == dom]
                if rows:
                    groups[f'{g}/{dom}'] = rows
    results = {g: group_metrics(stats, texts, sel, names, draws) for g, sel in groups.items()}

    # Random offset: per-seed spread of the speed factor.
    for g, sel in groups.items():
        base = sum(stats['normal'][t]['rounds'] for t in sel)
        fac = []
        for s, rr in rseeds.items():
            tot = sum(rr[t] for t in sel)
            fac.append(base / tot if tot else None)
        vals = [f for f in fac if f is not None]
        results[g]['methods'][RANDOM_NAME]['seed_speed'] = dict(
            seeds=len(fac), mean=float(np.mean(vals)) if vals else None,
            min=min(vals) if vals else None, max=max(vals) if vals else None)

    # Grid selection on the calibration split only.
    grid_sel = {}
    families = {}
    for m in all_methods:
        if m.grid:
            families.setdefault(m.grid, []).append(m.name)
    for fam, fam_names in families.items():
        entry = dict(settings=fam_names, rule='fewest pooled rounds on the calibration split; ties -> first in grid')
        if set_name == 'smoke':
            entry.update(chosen=None, note='smoke set: no grid selection')
        else:
            per_text = {n: [r['rounds'] for r in stats[n]] for n in fam_names}
            chosen, totals = select_setting(fam_names, per_text, splits)
            ev = [t for t, s in enumerate(splits) if s == EVAL_SPLIT]
            entry.update(chosen=chosen, calibration_rounds=totals,
                         pilot_rounds_not_used_for_selection={n: float(sum(per_text[n][t] for t in ev))
                                                              for n in fam_names})
        grid_sel[fam] = entry

    # Gates on the pilot split.
    gates = {}
    if set_name != 'smoke' and groups.get(EVAL_SPLIT):
        for n in names:
            if n == 'normal':
                continue
            mm = results[EVAL_SPLIT]['methods'][n]
            gates[n] = gate_label(mm['round_reduction'], mm['modeled'][str(GATE_R)]['factor'])

    diag_groups = ['all'] + ([SELECT_SPLIT, EVAL_SPLIT] if set_name != 'smoke' else [])
    diags = {g: diagnostics(texts, groups[g], GRIDS['diagnostic_d'], B) for g in diag_groups if g in groups}

    per_prompt = []
    for ti, t in enumerate(texts):
        per_prompt.append(dict(id=t.id, split=t.meta.get('split'), domain=t.meta.get('domain'),
                               source=t.meta.get('source'), L=t.L, N=t.N, ended=t.ended,
                               rounds={n: stats[n][ti]['rounds'] for n in names},
                               calls={n: stats[n][ti]['calls'] for n in names},
                               random_seed_rounds=[rseeds[s][ti] for s in sorted(rseeds)]))
    return dict(methods=info, method_order=names, groups={g: len(s) for g, s in groups.items()},
                results=results, grid_selection=grid_sel, gates=gates, diagnostics=diags, per_prompt=per_prompt)


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------

def _f(x, nd=3):
    return '-' if x is None else f'{x:.{nd}f}'


def _pct(x, nd=1):
    return '-' if x is None else f'{100 * x:.{nd}f} %'


def _ci(ci):
    return '-' if not ci else f'[{ci[0]:.3f}, {ci[1]:.3f}]'


def table_names(res, set_name):
    """Rows for the main table: every non-grid method, plus the chosen grid setting (all settings for smoke)."""
    chosen = {e['chosen'] for e in res['grid_selection'].values() if e.get('chosen')}
    out = []
    for n in res['method_order']:
        g = res['methods'][n]['grid']
        if g is None or set_name == 'smoke' or n in chosen:
            out.append(n)
    order = {KIND_BASE: 0, KIND_ORACLE: 1, KIND_CONTROL: 2, KIND_RULE: 3}
    return sorted(out, key=lambda n: order[res['methods'][n]['kind']])


def build_md(doc):
    res, set_name = doc, doc['set']
    smoke = set_name == 'smoke'
    g = 'all' if smoke else EVAL_SPLIT
    G = res['results'][g]
    meth = G['methods']
    lines = []
    w = lines.append
    w(f'# {EXPERIMENT}: offline oracle and rule analysis ({set_name} set)')
    w('')
    w(f'Created: {doc["created_ist"]}. Script: `scripts/draft_start_oracle.py`.')
    w(f'Input table sha256: `{doc["inputs"]["table_sha256"][:16]}`. Prompts sha256: '
      f'`{doc["inputs"]["prompts_sha256"][:16]}`. Block size: {doc["block_size"]}.')
    w('')
    w('This analysis is offline. It uses the saved proposals of the frozen DFlash drafter. It measures rounds, '
      'not time. Oracle rows use the future target output. They show an upper reference, not an achieved speed.')
    if smoke:
        w('')
        w('Smoke set: the numbers check the pipeline. They are not a decision. There is no grid selection and no gate.')
    w('')
    w('## Counting rules')
    w('')
    w('- One round is one target verify pass.')
    w('- N is the terminal position: L-1 for a text that ends with a stop token, L for a text at the cap.')
    w('- Tokens per round = sum of N over texts / rounds. All methods use this count.')
    w('- Speed factor = normal rounds / method rounds (ratio of sums). It assumes a constant cost per round.')
    w('- Modeled factor: a round with k drafter calls costs 1 + r(k-1). The model ignores verify-width costs. '
      'Real costs need a timing run in an exclusive GPU window.')
    w(f'- 95 % interval: paired bootstrap over prompts, {BOOT_DRAWS} resamples, seed {BOOT_SEED}.')
    w('')
    title = 'All smoke prompts' if smoke else 'Pilot split (held out; used once)'
    w(f'## {title}: {G["texts"]} prompts, {G["ended"]} with a stop token, {G["capped"]} at the cap')
    w('')
    w(f'Normal DFlash: {_f(meth["normal"]["tokens_per_round"])} tokens per round '
      f'({_f(G["normal_ov_t_tokens_per_round"])} with the ov_t count of accepted + 1).')
    w('')
    head = ('| Method | Type | Rounds | Tokens/round | Speed factor | 95 % interval | Calls/round | Verify/round | '
            'Modeled r=0.2 |')
    sep = '|---|---|---:|---:|---:|---|---:|---:|---:|'
    if not smoke:
        head += ' Gate |'
        sep += '---|'
    w(head)
    w(sep)
    for n in table_names(res, set_name):
        mm = meth[n]
        row = (f'| `{n}` | {res["methods"][n]["kind"]} | {mm["rounds"]:.0f} | {_f(mm["tokens_per_round"])} | '
               f'{_f(mm["speed_factor"])} | {_ci(mm["speed_ci95"])} | {_f(mm["calls_per_round"], 2)} | '
               f'{_f(mm["verify_per_round"], 1)} | {_f(mm["modeled"][str(GATE_R)]["factor"])} |')
        if not smoke:
            row += f' {res["gates"].get(n, "-")} |'
        w(row)
    w('')
    w('Gate (plan section 11, pilot split): round reduction below 5 % = stop; 5 to 10 % = small selector test only; '
      '10 % or more with a modeled factor above 1 at r = 0.2 = online pilot. Verify/round is the number of target '
      'tokens per verify pass. The modeled factor does not use it.')
    w('')
    if not smoke:
        w('### Speed factor by domain (pilot split)')
        w('')
        w('| Method | ' + ' | '.join(d for d in DOMAINS if f'{EVAL_SPLIT}/{d}' in res['results']) + ' |')
        doms = [d for d in DOMAINS if f'{EVAL_SPLIT}/{d}' in res['results']]
        w('|---|' + '---:|' * len(doms))
        w('| normal tokens/round | ' + ' | '.join(
            _f(res['results'][f'{EVAL_SPLIT}/{d}']['methods']['normal']['tokens_per_round']) for d in doms) + ' |')
        for n in table_names(res, set_name):
            if n == 'normal':
                continue
            w(f'| `{n}` | ' + ' | '.join(
                _f(res['results'][f'{EVAL_SPLIT}/{d}']['methods'][n]['speed_factor']) for d in doms) + ' |')
        w('')
    w(f'### Per-prompt speed factor ({"all" if smoke else "pilot"})')
    w('')
    w('| Method | Prompts | Min | Q25 | Median | Q75 | Max | Worse than normal |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|')
    for n in table_names(res, set_name):
        if n == 'normal':
            continue
        p = meth[n]['per_prompt_speed']
        w(f'| `{n}` | {p["n"]} | {_f(p.get("min"))} | {_f(p.get("q25"))} | {_f(p.get("median"))} | '
          f'{_f(p.get("q75"))} | {_f(p.get("max"))} | {p["worse"]} |')
    w('')
    rs = meth[RANDOM_NAME]['seed_speed']
    w(f'Random offset over {rs["seeds"]} seeds: speed factor mean {_f(rs["mean"])}, '
      f'min {_f(rs["min"])}, max {_f(rs["max"])}.')
    w('')
    if not smoke:
        w('## Grid choices (calibration split only)')
        w('')
        for fam, e in res['grid_selection'].items():
            cal = ', '.join(f'`{n}` {v:.0f}' for n, v in e['calibration_rounds'].items())
            w(f'- {fam}: chosen `{e["chosen"]}`. Calibration rounds: {cal}.')
        w('')
    w('## Answers to the three plan questions')
    w('')
    w(_answers(doc, g))
    w('')
    w('## Diagnostics: earlier start against the normal start at the same horizon')
    w('')
    dg = res['diagnostics']['all']
    w('All prompts. "Better" means m(i, i-d) > min(ell(i), B-1-d). "Agree" means the overlap proposals equal the '
      'known tokens.')
    w('')
    w('| States | d | n | Better | Equal | Worse | Mean change | Agree rate | Mean m (agree) | Mean m (disagree) |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for s in SCOPES:
        for d, v in dg[s]['by_offset'].items():
            if v['n'] == 0:
                w(f'| {s} | {d} | 0 | - | - | - | - | - | - | - |')
                continue
            w(f'| {s} | {d} | {v["n"]} | {_pct(v["better"])} | {_pct(v["equal"])} | {_pct(v["worse"])} | '
              f'{v["mean_diff"]:+.3f} | {_pct(v["agree_rate"])} | {_f(v["mean_m_agree"], 2)} | '
              f'{_f(v["mean_m_disagree"], 2)} |')
    w('')
    w('At i = 0 no earlier start exists. The row `normal_first` shows this.')
    w('')
    w('Full numbers: the JSON file next to this file.')
    return '\n'.join(lines) + '\n'


def _answers(doc, g):
    res = doc['results'][g]['methods']
    diag = doc['diagnostics']['all']['normal_states']['by_offset']
    out = []
    # Question 1
    parts, helps = [], False
    for d, v in diag.items():
        if v['n'] == 0:
            continue
        parts.append(f'd = {d}: better in {_pct(v["better"])}, worse in {_pct(v["worse"])}, '
                     f'mean change {v["mean_diff"]:+.3f} tokens ({v["n"]} states)')
        helps = helps or v['mean_diff'] > 0
    any_better = max((v['better'] for v in diag.values() if v['n']), default=0.0)
    if helps:
        verdict = 'Yes, on average, for at least one offset.'
    elif any_better > 0.05:
        verdict = 'Not on average. Earlier starts help in some states only.'
    else:
        verdict = 'No.'
    fx = []
    for d in GRIDS['fixed_offset_d']:
        a, b = res.get(f'fixed_d{d}'), res.get(f'width_d{d}')
        if a and b and a['rounds'] and b['rounds']:
            fx.append(f'd = {d}: fixed offset {a["rounds"]:.0f} rounds, width control {b["rounds"]:.0f} rounds '
                      f'(ratio {b["rounds"] / a["rounds"]:.3f})')
    out.append('**1. Do earlier starts improve useful predictions of this frozen drafter?** ' + verdict)
    out.append('')
    out.append('At the states of the normal decoder (all prompts), compared with the normal start cut to the same '
               'horizon: ' + '; '.join(parts) + '.')
    if fx:
        out.append(f'Same verify width, {g} split: ' + '; '.join(fx) + '. A ratio above 1 means the earlier start '
                   'needs fewer rounds than the normal start with the same width.')
    out.append('')
    # Question 2
    o = res['oracle_retained_small']
    of = res['oracle_retained_full']
    rf = res['oracle_restart_full']
    rr = res['oracle_restart_restricted']
    red = o['round_reduction'] or 0.0
    if red >= 0.05:
        v2 = f'Yes, as an oracle bound: {_pct(red)} fewer rounds.'
    elif red > 0:
        v2 = f'Only a small amount: {_pct(red)} fewer rounds, even with future knowledge.'
    else:
        v2 = 'No.'
    fixed = ', '.join(f'd = {d}: {_f(res[f"fixed_d{d}"]["speed_factor"])}' for d in GRIDS['fixed_offset_d']
                      if f'fixed_d{d}' in res)
    out.append('**2. Does the benefit survive when all verified output is kept and the horizon is shorter?** ' + v2)
    out.append('')
    out.append(f'Retained-output oracle, offsets 0-2: speed factor {_f(o["speed_factor"])} '
               f'{_ci(o["speed_ci95"])}. All offsets: {_f(of["speed_factor"])}. '
               f'Offsets 0-1: {_f(res["oracle_retained_d01"]["speed_factor"])}. '
               f'Early-restart oracle: full {_f(rf["speed_factor"])}, restricted {_f(rr["speed_factor"])}. '
               f'Fixed offsets (no selection): {fixed}.')
    out.append('')
    # Question 3. The tree union is a control: its verify width is about 3 blocks, and the cost model ignores width.
    gates = doc['gates']
    chosen = {e['chosen'] for e in doc['grid_selection'].values() if e.get('chosen')}
    shown = [n for n in res if doc['methods'][n]['kind'] in (KIND_RULE, KIND_CONTROL)
             and n != TREE_NAME and (doc['methods'][n]['grid'] is None or n in chosen or doc['set'] == 'smoke')]
    selectors = [n for n in shown if doc['methods'][n]['kind'] == KIND_RULE]
    best = max(selectors, key=lambda n: res[n]['modeled'][str(GATE_R)]['factor'] or 0.0) if selectors else None
    if doc['set'] == 'smoke':
        v3 = 'Not decided on the smoke set.'
    else:
        og = gates.get('oracle_retained_small', 'n/a')
        red_txt = _pct(o['round_reduction'])
        rule_pass = [n for n in shown if gates.get(n) == 'online pilot']
        if rule_pass:
            v3 = (f'Yes. Selector rules that pass the gate: {", ".join(f"`{n}`" for n in rule_pass)}. '
                  'Confirm the cost with a timing run.')
        elif og == 'online pilot':
            v3 = (f'Not yet. The oracle passes the gate ({red_txt} fewer rounds), but no selector rule here passes '
                  'it. A better selector is necessary before an online pilot.')
        elif og.startswith('small selector'):
            v3 = f'Only a small selector test is justified. The oracle gives {red_txt} fewer rounds.'
        else:
            v3 = f'No. The oracle gives only {red_txt} fewer rounds. Stop this method for this workload.'
    out.append('**3. Is the remaining cost reduction large enough for an online selector?** ' + v3)
    out.append('')
    if best:
        b = res[best]
        out.append(f'Best selector rule (P4, P5, P6) by modeled factor at r = 0.2: `{best}`, '
                   f'speed factor {_f(b["speed_factor"])} {_ci(b["speed_ci95"])}, {_f(b["calls_per_round"], 2)} '
                   'calls per round, modeled factor ' + ', '.join(
                       f'r = {r}: {_f(b["modeled"][str(r)]["factor"])}' for r in GRIDS['cost_r']) + '.')
        out.append('This row is picked after the fact. Treat it as exploratory.')
    tree, base = res.get(TREE_NAME), res['normal']
    if tree and tree['verify_per_round'] and base['verify_per_round']:
        out.append('')
        out.append(f'Tree union control (`{TREE_NAME}`): speed factor {_f(tree["speed_factor"])}, '
                   f'{_f(tree["calls_per_round"], 2)} drafter calls per round, '
                   f'{_f(tree["verify_per_round"], 1)} verify tokens per round against '
                   f'{_f(base["verify_per_round"], 1)} for normal. The modeled factor ignores this extra verify '
                   'width. Do not read its gate label as a selector result.')
    return '\n'.join(out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    try:
        commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                timeout=10).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--',
                                'scripts/draft_start_oracle.py'], capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return dict(commit=commit or None, script_uncommitted=bool(dirty))
    except Exception:  # noqa: BLE001 - git is optional here
        return dict(commit=None, script_uncommitted=None)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--set', choices=('main', 'smoke'), default='main')
    p.add_argument('--data-root', type=Path, default=DATA_ROOT)
    p.add_argument('--out-dir', type=Path, default=OUT_DIR)
    p.add_argument('--block', type=int, default=None, help='override the block size of the table (tests)')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    table_path = args.data_root / f'table-{args.set}.npz'
    prompts_path = args.data_root / 'prompts.jsonl'
    log(f'{EXPERIMENT} oracle: set {args.set}, table {table_path}')
    table = load_table(table_path, args.block)
    B = table['block']
    texts = build_texts(table, load_prompts(prompts_path), args.set)
    if args.set == 'smoke':
        bad = sorted({t.meta['split'] for t in texts} - {'smoke'})
        if bad:
            log(f'warning: smoke table has splits {bad}; all texts are pooled')
    else:
        have = {t.meta['split'] for t in texts}
        if SELECT_SPLIT not in have or EVAL_SPLIT not in have:
            raise ValueError(f'main set needs {SELECT_SPLIT} and {EVAL_SPLIT} splits; found {sorted(have)}')
    log(f'{len(texts)} texts, block {B}, sum N {sum(t.N for t in texts)}')
    started = ist_now()
    res = analyze(texts, B, args.set)
    doc = dict(
        experiment=EXPERIMENT, stage='stage 2: offline oracle and offline selector analysis', set=args.set,
        created_ist=ist_now(), started_ist=started, block_size=B,
        mask_id=int(np.asarray(table['mask_id']).reshape(-1)[0]) if 'mask_id' in table else None,
        inputs=dict(table=str(table_path), table_sha256=sha256(table_path), prompts=str(prompts_path),
                    prompts_sha256=sha256(prompts_path)),
        code=dict(script='scripts/draft_start_oracle.py', sha256=sha256(Path(__file__)), **git_info()),
        conventions=dict(
            terminal='N = L-1 if the text ends with a stop id, else N = L (ov_t_draftability rule)',
            state='state i < N: x[0..i] known, x[i] pending; one round = one target verify pass',
            match='m(i,a) counts consecutive matches of q_a at positions i+1..min(a+B-1, L-1) only; '
                  'j(i,a) = min(N, i+m+1)',
            tokens_per_round='(sum of N over texts) / rounds, the same for every method; '
                             'normal_ov_t_tokens_per_round = sum(accepted+1)/rounds for reference',
            speed_factor='rounds_normal / rounds_method (ratio of sums over prompts)',
            verify_width='per candidate: 1 pending + horizon proposals, clipped at position L-1; tree union = '
                         'sum of candidate widths; early restart = full block',
            drafter_calls='candidates drafted per round (oracles charge 1)',
            modeled_cost='round with k drafter calls costs 1 + r*(k-1); verify-width cost differences are ignored; '
                         'real costs need an exclusive-window timing run',
            bootstrap=f'paired over prompts, {BOOT_DRAWS} resamples, seed {BOOT_SEED}, 2.5/97.5 percentiles',
            gate='pilot split: reduction < 5 % stop; 5-10 % small selector test only; >= 10 % and modeled factor '
                 '> 1 at r = 0.2 online pilot (else small selector test only)',
            ties='DP retained: smaller offset; DP restart: larger advance; selectors: smaller offset',
            online_information='rules see x[0..i], target gap/agree at positions < i, earlier rounds, and the '
                               'rows of the candidates they drafted in this round'),
        grids=GRIDS, gate_r=GATE_R, select_split=None if args.set == 'smoke' else SELECT_SPLIT,
        eval_split=None if args.set == 'smoke' else EVAL_SPLIT,
        **res)
    doc = jsonable(doc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jpath = args.out_dir / f'oracle-{args.set}.json'
    mpath = args.out_dir / f'oracle-{args.set}.md'
    jpath.write_text(json.dumps(doc, indent=1) + '\n')
    mpath.write_text(build_md(doc))
    g = 'all' if args.set == 'smoke' else EVAL_SPLIT
    for n in ('oracle_retained_small', 'oracle_restart_full', 'fixed_d1'):
        mm = doc['results'][g]['methods'].get(n)
        if mm:
            log(f'{g}: {n} speed factor {_f(mm["speed_factor"])} {_ci(mm["speed_ci95"])}')
    log(f'wrote {jpath} and {mpath}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
