"""Shared helpers for the overnight 2026-10-29 CPU analyses (question Q4).

Inputs are existing local files only:
- full-set outputs: results/vd-v1-fullset (praj) and results/vd-v1-3090-fullset (3090), arms strict and
  delta-4-k1-m2-ledger, 2240 prompts each;
- grades: results/vd-v1/fullset-correctness and results/vd-v1/3090-fullset-correctness;
- D1: results/vd-v1-d1 (records, branches), results/vd-v1/d1-labels.jsonl;
- optional target statistics from scripts/ov_cpu_target_stats.py (results/overnight-1029/cpu/target-stats).

Round layout (official DFlash decoder, block size 16). Output offset 0 is the token of the prefill. Round j
verifies a block whose known token sits at absolute position start_j = input_tokens + sum(acc[:j]); its draft
position t (0..14) is output offset o_j + t with o_j = 1 + sum(acc[:j]). acc_j = accepted draft tokens + 1 bonus
token. A round with acc_j < 16 ends with a rejection at offset o_j + acc_j - 1 (the bonus token replaces the draft
token there). The last round can run past the stop token; its tokens after the stop are cut from output_ids.
"""
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

import common

ROOT = common.WORKSPACE.code if hasattr(common, 'WORKSPACE') else Path(__file__).resolve().parents[1]
OUT_DIR = Path(ROOT) / 'results/overnight-1029/cpu'
STATS_DIR = OUT_DIR / 'target-stats'
STRICT = 'strict'
DELTA4 = 'delta-4-k1-m2-ledger'
ARMS = (STRICT, DELTA4)
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
CODE_SETS = ('humaneval', 'mbpp')
GPUS = ('praj', '3090')
RUN_DIRS = {'praj': 'results/vd-v1-fullset', '3090': 'results/vd-v1-3090-fullset'}
GRADE_DIRS = {'praj': 'results/vd-v1/fullset-correctness', '3090': 'results/vd-v1/3090-fullset-correctness'}
D1_DIR = 'results/vd-v1-d1'
D1_LABELS = 'results/vd-v1/d1-labels.jsonl'
BLOCK = 16
STOP_ID = 151645
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else Path(ROOT) / p


def stamp(now=None):
    """'YYYY-MM-DD HH:MM UTC / YYYY-MM-DD HH:MM IST'."""
    now = now or dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M} UTC / {now.astimezone(IST):%Y-%m-%d %H:%M} IST'


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_default) + '\n')


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, tuple):
        return list(x)
    raise TypeError(type(x))


# ---------------------------------------------------------------- loading

def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_fullset(gpu, arms=ARMS, datasets=DATASETS):
    """{arm: {(set, index): record}} for one GPU run. Stops on duplicates that differ."""
    base = resolve(RUN_DIRS[gpu])
    out = {}
    for arm in arms:
        recs = {}
        for name in datasets:
            files = sorted((base / arm).glob(f'{name}.shard*of*.jsonl'))
            if not files:
                raise FileNotFoundError(f'{base / arm}/{name}.shard*of*.jsonl')
            for f in files:
                for r in read_jsonl(f):
                    key = (r['dataset'], int(r['index']))
                    if key in recs and recs[key]['output_ids'] != r['output_ids']:
                        raise ValueError(f'{f}: {key} occurs twice with different outputs')
                    recs[key] = r
        out[arm] = recs
    return out


def load_grades(gpu, arms=ARMS):
    """{arm: {(set, index): passed (bool)}}."""
    out = {}
    for arm in arms:
        data = json.loads((resolve(GRADE_DIRS[gpu]) / f'grades-{arm}.json').read_text())
        out[arm] = {(r['dataset'], int(r['index'])): bool(r['passed']) for r in data['records']}
    return out


# ---------------------------------------------------------------- rounds

def round_offsets(acc):
    """o_j = output offset of draft position 0 of round j (offset 0 is the prefill token)."""
    o = np.empty(len(acc), dtype=np.int64)
    s = 1
    for j, a in enumerate(acc):
        o[j] = s
        s += int(a)
    return o


def round_starts(acc, input_tokens):
    """Absolute start position of each round (prompt included), plus the position after the last round."""
    starts = [int(input_tokens)]
    for a in acc:
        starts.append(starts[-1] + int(a))
    return starts


def rejection_offset(o, a, block=BLOCK):
    """Output offset of the rejected (replaced) draft position of a round, or None for a full block."""
    return None if int(a) >= block else int(o) + int(a) - 1


def known_after(acc, k):
    """Number of output tokens known after the prefill and the first k rounds (offsets 0..n-1)."""
    return 1 + int(sum(int(a) for a in acc[:k]))


def first_admission(rec):
    """(round index j, admission dict, output offset) of the first admission of a rule record, or None.

    The round index is found by matching the admission's block start with the record's own round starts.
    """
    adm = rec.get('admissions') or []
    if not adm or not adm[0].get('admissions'):
        return None
    start = int(adm[0]['start'])
    starts = round_starts(rec['acceptance_lengths'], rec['input_tokens'])
    if start not in starts[:-1]:
        raise ValueError(f'admission start {start} is not a round start')
    j = starts.index(start)
    a = adm[0]['admissions'][0]
    return j, a, start + int(a['t']) + 1 - int(rec['input_tokens'])


# ---------------------------------------------------------------- statistics

def auc(y, s, w=None):
    """ROC AUC with ties counted 1/2 (Mann-Whitney). Optional weights. NaN if one class is empty."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    if y.sum() == 0 or (~y).sum() == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    s_sorted, y_sorted, w_sorted = s[order], y[order], w[order]
    # group ties
    uniq, idx = np.unique(s_sorted, return_index=True)
    bounds = list(idx) + [len(s_sorted)]
    neg_below = 0.0
    total = 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        wy = w_sorted[a:b][y_sorted[a:b]].sum()
        wn = w_sorted[a:b][~y_sorted[a:b]].sum()
        total += wy * (neg_below + 0.5 * wn)
        neg_below += wn
    return float(total / (w[y].sum() * w[~y].sum()))


def within_group_auc(y, s, groups):
    """AUC over (positive, negative) pairs inside the same group; ties 1/2. NaN if no such pair."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
    num = den = 0.0
    for g in np.unique(groups[y]):
        m = groups == g
        pos, neg = s[m & y], s[m & ~y]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        den += diff.size
    return float(num / den) if den else float('nan')


def cluster_resamples(groups, strata=None, resamples=2000, seed=0, copies=False):
    """Yield index arrays of a cluster bootstrap: groups resampled with replacement within each stratum.

    With copies=True, yield (index array, copy id array): each drawn cluster copy gets its own id, so a prompt
    drawn twice gives two separate clusters (for within-cluster statistics).
    """
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [[] for _ in uniq]
    for i, g in enumerate(inv):
        members[g].append(i)
    members = [np.asarray(m) for m in members]
    if strata is None:
        g_strata = {0: np.arange(len(uniq))}
    else:
        strata = np.asarray(strata)
        first = np.array([strata[m[0]] for m in members])
        g_strata = {s: np.flatnonzero(first == s) for s in np.unique(first)}
    for _ in range(resamples):
        pick = np.concatenate([rng.choice(gs, size=len(gs), replace=True) for gs in g_strata.values()])
        idx = np.concatenate([members[g] for g in pick])
        if copies:
            yield idx, np.repeat(np.arange(len(pick)), [len(members[g]) for g in pick])
        else:
            yield idx


def ci(values, alpha=0.05):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return [None, None]
    return [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'n/a'
    return f'{x:.{nd}f}'


def fmt_ci(point, interval, nd=3):
    lo, hi = interval if interval else (None, None)
    return f'{fmt(point, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]'
