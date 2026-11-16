"""vd-v1 admission position: do pass/fail flips against strict depend on where the first admission occurs?

Inputs (CPU only, no model, no code execution):
- Full-set outputs ``<run-dir>/<arm>/<set>.shard<K>of<N>.jsonl`` (merged with ``vd_v1_fullset_grade.load_arms``).
- Grades ``<grades-dir>/grades-<arm>.json`` (key ``records``; written by ``vd_v1_fullset_grade.py``). The script
  does not grade again.
- The Qwen3-4B tokenizer (offline) and, for the code sets, the pinned HF rows (offline), to find the graded code.

Offset mapping. The admission hook gets ``start`` = the absolute sequence position of the known token of the
verify block (prompt included). Draft position ``t`` of ``walk_block`` is block token ``t + 1``, so an admission
commits the token at absolute position ``start + t + 1``. Output offset = ``start + t + 1 - input_tokens``.
p1 = the output offset of the first admission of an output. The validity check compares p1 with the first token
index where the rule output differs from the strict output.

Per rule arm and prompt: p1, L = strict output length (tokens, stop token included), r1 = p1 / L, flip = gain
(strict fail, rule pass), loss (strict pass, rule fail) or none.

Analyses (pre-set):
- Q1: flip rate per p1 bin among outputs with at least one admission (Wilson 95% CIs per rule; pooled cells:
  cluster bootstrap over prompts). Trend test: the set-stratified linear trend statistic
  T = sum over sets of sum_i (x_i - mean_set x)(y_i - mean_set y), x = log2(p1 + 1), y = flip (0/1). T is the
  numerator of the stratified Cochran-Armitage (Mantel) trend statistic with scores log2(p1 + 1). The script
  reports it as a slope (flip-rate change per doubling of p1 + 1) and as a correlation. p-value: two-sided
  permutation test that permutes the flip labels within set. Pooled over the three rules: the permutation moves
  the flip triple of a prompt as one block (within set), and the 95% CI comes from a cluster bootstrap over
  prompts (stratified by set). The pooled trend uses the prompts that have an admission under all three rules.
- Q2: region of p1 in the strict output text. Code sets: preamble (before the first code fence), graded code (the
  fenced block that ``code_grading`` selects, fence lines included), other (between the first fence and the graded
  block), after graded code, no fenced block. Math sets: before the final ``\\boxed{`` (``\\fbox``) or from it
  onward (split into inside the box and after the box), or no box (the grader finds no answer).
- Q3: gains, losses and net per p1 bin and per region, per set.
- Q4: (a) Q1 with r1 in quartile bins (cut points from all rule outputs with admissions) and r1 as the trend
  score. (b) Within-prompt pairs of rules with different p1: does the rule with the earlier p1 flip more often?
  Exact sign test over discordant pairs, and a prompt-level sign test.
- Q5: share of prompts, admissions and admitted value (sum of omega + 1, a proxy) at output offset < N.
- Sensitivity: the four known MATH-500 grader artifacts set to pass; the script repeats the tests.

Outputs (default ``results/vd-v1``): ``admission-position.md`` and ``admission-position.json``.
"""
import os

os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

import common
import answer_grading
import code_grading
import vd_v1_correctness as C
import vd_v1_fullset_grade as G

STRICT = G.STRICT
RULES = G.RULES
DATASETS = C.DATASETS
CODE_SETS = C.CODE_SETS
MATH_SETS = tuple(n for n in DATASETS if n not in CODE_SETS)
RUN_DIR = G.RUN_DIR
GRADES_DIR = 'results/vd-v1/fullset-correctness'
OUTPUT_DIR = 'results/vd-v1'
OUTPUT_NAME = 'admission-position'
P1_EDGES = (0, 8, 16, 32, 64, 128, 256)  # lower bin edges; the last bin is open
NO_ADMISSION_N = (16, 32, 64)
PERMUTATIONS = 10_000
RESAMPLES = 10_000
SEED = 0
ALPHA = 0.05
Z95 = 1.959963984540054
CHUNK = 500  # permutations or resamples per block (limits memory)
# Known MATH-500 grader artifacts: correct answers graded wrong. Sensitivity only.
CORRECTIONS = (('math500', 74, 'delta-2-k1-m2-ledger'), ('math500', 74, 'delta-4-k1-m2-ledger'),
               ('math500', 255, 'strict'), ('math500', 296, 'strict'), ('math500', 296, 'delta-1-k0'),
               ('math500', 380, 'strict'))
HUMANEVAL_NOTED = (70, 75, 83, 89, 126, 159)  # tasks named before this analysis (lost under all three rules)
CODE_REGIONS = ('preamble', 'graded code', 'other', 'after graded code', 'no fenced block')
MATH_REGIONS = ('before final box', 'final box onward', 'no box')
MATH_SUBREGIONS = ('inside final box', 'after final box')
AFTER_GRADED = ('after graded code', 'after final box')
MISMATCH_LIST = 5
CONTEXT_CHARS = 60


def resolve(path):
    return G.resolve(path)


# ---------------------------------------------------------------- offsets and checks

def output_offset(start, t, input_tokens):
    """Output offset of the token that an admission at draft position t commits (block known token at start)."""
    return int(start) + int(t) + 1 - int(input_tokens)


def admission_events(rec):
    """[(output offset, omega)] of all admissions of one record, in commit order."""
    events = []
    for rnd in rec.get('admissions') or []:
        for a in rnd.get('admissions') or []:
            events.append((output_offset(rnd['start'], a['t'], rec['input_tokens']), int(a['omega'])))
    return events


def first_admission(rec):
    """p1 = output offset of the first admission, or None."""
    events = admission_events(rec)
    return events[0][0] if events else None


def first_difference(a, b):
    """First index where a and b differ; the shorter length if one is a prefix of the other."""
    return G.first_difference(a, b)


def flip_type(strict_passed, rule_passed):
    if strict_passed == rule_passed:
        return 'none'
    return 'gain' if rule_passed else 'loss'


def wilson(k, n, z=Z95):
    """Wilson score 95% interval for k successes in n trials. (None, None) if n == 0."""
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def p1_bin(p, edges=P1_EDGES):
    """Index of the bin [edges[k], edges[k+1]) that holds p (last bin open)."""
    if p is None or p < edges[0]:
        return None
    k = 0
    while k + 1 < len(edges) and p >= edges[k + 1]:
        k += 1
    return k


def bin_labels(edges=P1_EDGES):
    return [f'[{lo},{hi})' for lo, hi in zip(edges, edges[1:])] + [f'[{edges[-1]},inf)']


def quartile_cuts(values):
    return [float(q) for q in np.quantile(np.asarray(values, dtype=float), [0.25, 0.5, 0.75])]


def quartile_bin(r, cuts):
    return None if r is None else int(np.searchsorted(cuts, r, side='right'))


def quartile_labels(cuts):
    edges = [0.0] + list(cuts) + [1.0]
    return [f'Q{k + 1} [{edges[k]:.3f},{edges[k + 1]:.3f}' + (']' if k == 3 else ')') for k in range(4)]


# ---------------------------------------------------------------- text regions

def char_offset(decode, ids, p):
    """Character offset in decode(ids) of the first character of token p (len of the text if p >= len(ids)).

    Returns (offset, ok). ok is False when the decoded prefix is not a prefix of the full text.
    """
    text = decode(ids)
    if p >= len(ids):
        return len(text), True
    prefix = decode(ids[:p]).rstrip('�')  # a cut multi-byte character decodes to U+FFFD
    return len(prefix), text.startswith(prefix)


def fence_spans(text):
    """``code_grading.python_blocks`` with character spans.

    Returns (blocks, first_fence): blocks = [dict(code, closed, open, end)] for Python blocks in text order
    (open = start of the opening fence line, end = end of the closing fence line, or len(text) if unclosed);
    first_fence = start of the first opening fence line of any tag, or None.
    """
    blocks, current, tag, opened, first, pos = [], None, None, None, None, 0
    for line in text.splitlines(keepends=True):
        content = (line.splitlines() or [''])[0]
        match = code_grading.FENCE.match(content)
        if current is None:
            if match:
                current, tag, opened = [], match.group(1).lower(), pos
                first = pos if first is None else first
        elif match and not match.group(1):
            if tag in code_grading.PYTHON_TAGS:
                blocks.append(dict(code='\n'.join(current) + '\n', closed=True, open=opened, end=pos + len(line)))
            current = None
        else:
            current.append(content)
        pos += len(line)
    if current is not None and tag in code_grading.PYTHON_TAGS:
        blocks.append(dict(code='\n'.join(current) + '\n', closed=False, open=opened, end=len(text)))
    return blocks, first


def graded_block(name, blocks, row):
    """Index of the fenced block that code_grading grades, or None (no fenced block or no usable block)."""
    if not blocks:
        return None
    if name == 'humaneval':
        entry = row['entry_point']
        full = [k for k, b in enumerate(blocks) if code_grading.top_level_defines(b['code'], entry)]
        return full[0] if full else 0
    called = code_grading.tested_names(row)
    for k, b in enumerate(blocks):
        if any(code_grading.top_level_defines(b['code'], n) for n in called):
            return k
    for k, b in enumerate(blocks):
        if re.search(r'^(?:async\s+)?def\s', b['code'], re.M):
            return k
    return None


def code_layout(name, text, row):
    """Spans of the strict code output: first fence and the graded block (None when there is none)."""
    blocks, first = fence_spans(text)
    k = graded_block(name, blocks, row)
    return dict(first_fence=first, graded=None if k is None else dict(open=blocks[k]['open'], end=blocks[k]['end']),
                blocks=len(blocks), graded_index=k,
                same_as_grader=[(b['code'], b['closed']) for b in blocks] == code_grading.python_blocks(text))


def code_region(c, layout):
    graded = layout['graded']
    if graded is None:
        return 'no fenced block'
    if layout['first_fence'] is not None and c < layout['first_fence']:
        return 'preamble'
    if graded['open'] <= c < graded['end']:
        return 'graded code'
    if c >= graded['end']:
        return 'after graded code'
    return 'other'


def math_layout(text):
    """Start and end of the final box that answer_grading reads, or None when the grader finds no answer."""
    if answer_grading.last_boxed(text) is None:
        return dict(box=None)
    idx, cmd = max((text.rfind(c), c) for c in answer_grading.BOX_COMMANDS)
    i = idx + len(cmd)
    while i < len(text) and text[i] in ' \t':
        i += 1
    if i < len(text) and text[i] == '{':
        end = answer_grading._group_end(text, i)
    else:
        m = re.match(r'[^\s$]+', text[i:])
        end = i + (len(m.group(0)) if m else 0)
    return dict(box=dict(open=idx, end=end))


def math_region(c, layout):
    """(region, subregion). Subregion splits 'final box onward' into inside and after the box."""
    box = layout['box']
    if box is None:
        return 'no box', None
    if c < box['open']:
        return 'before final box', None
    return 'final box onward', ('inside final box' if c < box['end'] else 'after final box')


# ---------------------------------------------------------------- inputs

def load_grades(grades_dir, arms):
    """{arm: {(set, index): grade record}} from grades-<arm>.json."""
    out = {}
    for arm in arms:
        path = Path(grades_dir) / f'grades-{arm}.json'
        if not path.is_file():
            raise G.MissingInput(f'{path} does not exist')
        data = json.loads(path.read_text())
        recs = {}
        for r in data['records']:
            key = (r['dataset'], r['index'])
            if key in recs:
                raise ValueError(f'{path}: {key} occurs twice')
            recs[key] = r
        out[arm] = recs
    return out


def corrected(passed, corrections=CORRECTIONS):
    """A copy of {arm: {(set, index): passed}} with the listed outputs set to pass."""
    out = {arm: dict(v) for arm, v in passed.items()}
    for name, index, arm in corrections:
        if arm in out and (name, index) in out[arm]:
            out[arm][(name, index)] = True
    return out


# ---------------------------------------------------------------- validity

def validity(outputs, grades, strict, rules, datasets, set_sizes, limit=MISMATCH_LIST):
    """Presence, grade alignment, p1 against the first difference, zero-admission identity, offset order."""
    presence = {}
    for arm in [strict] + list(rules):
        presence[arm] = {}
        for name in datasets:
            have = set(outputs[arm][name])
            presence[arm][name] = dict(outputs=len(have), set_size=set_sizes[name],
                                       missing=sorted(set(range(set_sizes[name])) - have)[:limit],
                                       graded=sum((name, i) in grades[arm] for i in have))
    align = {}
    for arm in [strict] + list(rules):
        keys_out = {(n, i) for n in datasets for i in outputs[arm][n]}
        keys_grade = {k for k in grades[arm] if k[0] in datasets}
        bad = [k for k in sorted(keys_out & keys_grade)
               if grades[arm][k]['output_tokens'] != outputs[arm][k[0]][k[1]]['output_tokens']
               or grades[arm][k].get('input_hash', outputs[arm][k[0]][k[1]]['input_hash'])
               != outputs[arm][k[0]][k[1]]['input_hash']]
        align[arm] = dict(outputs=len(keys_out), grades=len(keys_grade), only_outputs=len(keys_out - keys_grade),
                          only_grades=len(keys_grade - keys_out), field_mismatch=len(bad),
                          field_mismatch_examples=[f'{n}[{i}]' for n, i in bad[:limit]])
    checks = {}
    for arm in rules:
        c = dict(with_admission=0, p1_matches=0, p1_mismatch=0, mismatch_examples=[], zero_admission=0,
                 zero_identical=0, zero_differ=0, zero_differ_examples=[], offsets_not_increasing=0,
                 first_admission_in_first_round=0, p1_beyond_strict=0)
        for name in datasets:
            for index, rec in outputs[arm][name].items():
                s = outputs[strict][name].get(index)
                if s is None:
                    continue
                events = admission_events(rec)
                if not events:
                    c['zero_admission'] += 1
                    if rec['output_ids'] == s['output_ids']:
                        c['zero_identical'] += 1
                    else:
                        c['zero_differ'] += 1
                        if len(c['zero_differ_examples']) < limit:
                            c['zero_differ_examples'].append(f'{name}[{index}]')
                    continue
                c['with_admission'] += 1
                offsets = [e[0] for e in events]
                c['offsets_not_increasing'] += any(b <= a for a, b in zip(offsets, offsets[1:]))
                c['first_admission_in_first_round'] += min(offsets) == offsets[0]
                p1 = offsets[0]
                fd = first_difference(rec['output_ids'], s['output_ids'])
                c['p1_beyond_strict'] += p1 >= len(s['output_ids'])
                if p1 == fd:
                    c['p1_matches'] += 1
                else:
                    c['p1_mismatch'] += 1
                    if len(c['mismatch_examples']) < limit:
                        c['mismatch_examples'].append(dict(set=name, index=index, p1=p1, first_difference=fd))
        checks[arm] = c
    return dict(presence=presence, grade_alignment=align, p1=checks)


# ---------------------------------------------------------------- per-prompt table

def build_table(outputs, passed, strict, rules, datasets, decode, rows):
    """One row per (rule, prompt) plus per-prompt arrays. Prompts are ordered by set, then index."""
    keys = [(n, i) for n in datasets for i in sorted(outputs[strict][n]) if all(i in outputs[r][n] for r in rules)]
    layouts, text_checks = {}, dict(decoded=0, prefix_not_prefix=0, block_parse_differs=0, grade_text_differs=0)
    for name, index in keys:
        ids, _ = C.cut_at_stop(outputs[strict][name][index]['output_ids'])
        text = decode(ids)
        text_checks['decoded'] += 1
        if name in CODE_SETS:
            lay = code_layout(name, text, rows[name][index])
            text_checks['block_parse_differs'] += not lay['same_as_grader']
        else:
            lay = math_layout(text)
        layouts[(name, index)] = dict(ids=ids, text=text, layout=lay)
    out = []
    for r in rules:
        for name, index in keys:
            rec, srec = outputs[r][name][index], outputs[strict][name][index]
            p1 = first_admission(rec)
            L = len(srec['output_ids'])
            sp, rp = bool(passed[strict][(name, index)]), bool(passed[r][(name, index)])
            row = dict(rule=r, dataset=name, index=index, p1=p1, L=L, r1=(p1 / L if p1 is not None and L else None),
                       strict_passed=sp, rule_passed=rp, flip=flip_type(sp, rp), region=None, subregion=None,
                       char=None, admissions=len(admission_events(rec)))
            if p1 is not None:
                info = layouts[(name, index)]
                c, ok = char_offset(decode, info['ids'], p1)
                text_checks['prefix_not_prefix'] += not ok
                row['char'] = c
                if name in CODE_SETS:
                    row['region'] = code_region(c, info['layout'])
                else:
                    row['region'], row['subregion'] = math_region(c, info['layout'])
            out.append(row)
    return keys, out, layouts, text_checks


def reflip(table_rows, passed, strict):
    """The same rows with flips from other grades (sensitivity)."""
    out = []
    for row in table_rows:
        sp, rp = bool(passed[strict][(row['dataset'], row['index'])]), bool(passed[row['rule']][(row['dataset'], row['index'])])
        out.append(dict(row, strict_passed=sp, rule_passed=rp, flip=flip_type(sp, rp)))
    return out


# ---------------------------------------------------------------- statistics

def bootstrap_weights(keys, datasets, resamples=RESAMPLES, seed=SEED):
    """{set: (resamples, n_set) uint16 counts}: prompts resampled with replacement within each set."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in datasets:
        n = sum(k[0] == name for k in keys)
        if not n:
            continue
        w = np.empty((resamples, n), dtype=np.uint16)
        for lo in range(0, resamples, CHUNK):
            hi = min(lo + CHUNK, resamples)
            w[lo:hi] = rng.multinomial(n, np.full(n, 1.0 / n), size=hi - lo)
        out[name] = w
    return out


def set_slices(keys):
    """{set: slice of the prompt rows}. keys are ordered by set, so each set is one contiguous run."""
    spans = {}
    for k, (name, _) in enumerate(keys):
        spans.setdefault(name, [k, k])[1] = k + 1
    for name, (lo, hi) in spans.items():
        if any(keys[k][0] != name for k in range(lo, hi)):
            raise ValueError(f'prompts of {name} are not contiguous')
    return {name: slice(lo, hi) for name, (lo, hi) in spans.items()}


def trend_point(X, Y, M, slices):
    """Set- and column-stratified sums. X, Y, M: (prompts, columns); M marks the rows that exist."""
    sxy = sxx = syy = 0.0
    n = 0
    for sl in slices.values():
        for r in range(X.shape[1]):
            m = M[sl, r]
            x, y = X[sl, r][m], Y[sl, r][m]
            n += len(x)
            if len(x) < 2:
                continue
            xc, yc = x - x.mean(), y - y.mean()
            sxy += float(xc @ yc)
            sxx += float(xc @ xc)
            syy += float(yc @ yc)
    return dict(n=n, sxy=sxy, sxx=sxx, syy=syy, slope=sxy / sxx if sxx > 0 else None,
                corr=sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None)


def permutation_p(X, Y, slices, permutations=PERMUTATIONS, seed=SEED):
    """Two-sided p of the stratified trend sum. All rows exist (no mask). Within each set the rows of Y are
    permuted as blocks (all columns of a prompt move together); X stays fixed."""
    rng = np.random.default_rng(seed)
    full = np.ones(X.shape, dtype=bool)
    obs = trend_point(X, Y, full, slices)['sxy']
    T = np.zeros(permutations)
    for sl in slices.values():
        Xs, Ys = X[sl], Y[sl]
        if len(Xs) < 2:
            continue
        Xc = Xs - Xs.mean(axis=0)
        base = np.arange(len(Xs))
        for lo in range(0, permutations, CHUNK):
            hi = min(lo + CHUNK, permutations)
            idx = rng.permuted(np.tile(base, (hi - lo, 1)), axis=1)
            T[lo:hi] += np.einsum('kir,ir->k', Ys[idx], Xc)
    tol = 1e-9 * max(1.0, abs(obs))
    extreme = int(np.sum(np.abs(T) >= abs(obs) - tol))
    return dict(p=(1 + extreme) / (permutations + 1), observed=obs, permutations=permutations, seed=seed,
                null_sd=float(T.std()))


def _stratum_sums(W, m, x, y):
    """Bootstrap sums of one stratum: returns centred sums (cxy, cxx, cyy) per resample."""
    V = np.stack([m, x * m, x * x * m, y * m, y * y * m, x * y * m], axis=1)
    S = W @ V
    n = S[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        cxy = np.where(n > 0, S[:, 5] - S[:, 1] * S[:, 3] / n, 0.0)
        cxx = np.where(n > 0, S[:, 2] - S[:, 1] ** 2 / n, 0.0)
        cyy = np.where(n > 0, S[:, 4] - S[:, 3] ** 2 / n, 0.0)
    return cxy, cxx, cyy


def bootstrap_trend(X, Y, M, slices, weights):
    """Percentile 95% CIs of the stratified slope and correlation (cluster bootstrap over prompts)."""
    B = next(iter(weights.values())).shape[0]
    sxy, sxx, syy = np.zeros(B), np.zeros(B), np.zeros(B)
    for name, sl in slices.items():
        for lo in range(0, B, CHUNK):
            hi = min(lo + CHUNK, B)
            W = weights[name][lo:hi].astype(float)
            for r in range(X.shape[1]):
                m = M[sl, r].astype(float)
                x = np.where(M[sl, r], X[sl, r], 0.0)
                y = np.where(M[sl, r], Y[sl, r], 0.0)
                a, b, c = _stratum_sums(W, m, x, y)
                sxy[lo:hi] += a
                sxx[lo:hi] += b
                syy[lo:hi] += c
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = sxy / sxx
        corr = sxy / np.sqrt(sxx * syy)
    return dict(slope_ci=_percentile(slope), corr_ci=_percentile(corr))


def _percentile(values):
    values = values[np.isfinite(values)]
    if not len(values):
        return (None, None)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def trend_test(X, Y, M, slices, weights, permutations=PERMUTATIONS, seed=SEED):
    """Point estimate (rows in M), permutation p (rows in M; columns move as blocks) and bootstrap CI."""
    keep = M.all(axis=1)
    point = trend_point(X, Y, M, slices)
    sub = {}
    start = 0
    idx = np.flatnonzero(keep)
    for name, sl in slices.items():
        k = int(keep[sl].sum())
        sub[name] = slice(start, start + k)
        start += k
    perm = permutation_p(X[idx], Y[idx], sub, permutations, seed)
    boot = bootstrap_trend(X, Y, M, slices, weights)
    return dict(point, p=perm['p'], permutations=permutations, seed=seed, null_sd=perm['null_sd'],
                prompts=int(keep.sum()), **boot)


def rate_cells(rows, label_fn, labels):
    """Per label: n, flips, gains, losses, rate and Wilson 95% CI. rows have 'flip'."""
    out = {}
    for lab in labels:
        sel = [r for r in rows if label_fn(r) == lab]
        n = len(sel)
        g = sum(r['flip'] == 'gain' for r in sel)
        l_ = sum(r['flip'] == 'loss' for r in sel)
        lo, hi = wilson(g + l_, n)
        out[lab] = dict(n=n, flips=g + l_, gains=g, losses=l_, net=g - l_, rate=(g + l_) / n if n else None,
                        ci=(lo, hi))
    return out


def pooled_rate_cells(rows, label_fn, labels, keys, slices, weights):
    """rate_cells over all rules, with a cluster-bootstrap 95% CI (prompts resampled within set)."""
    cells = rate_cells(rows, label_fn, labels)
    pos = {k: i for i, k in enumerate(keys)}
    P, K = len(keys), len(labels)
    cnt, flp = np.zeros((P, K)), np.zeros((P, K))
    li = {lab: k for k, lab in enumerate(labels)}
    for r in rows:
        lab = label_fn(r)
        if lab in li:
            i = pos[(r['dataset'], r['index'])]
            cnt[i, li[lab]] += 1
            flp[i, li[lab]] += r['flip'] != 'none'
    B = next(iter(weights.values())).shape[0]
    n_tot, f_tot = np.zeros((B, K)), np.zeros((B, K))
    for name, sl in slices.items():
        for lo in range(0, B, CHUNK):
            hi = min(lo + CHUNK, B)
            W = weights[name][lo:hi].astype(float)
            n_tot[lo:hi] += W @ cnt[sl]
            f_tot[lo:hi] += W @ flp[sl]
    with np.errstate(divide='ignore', invalid='ignore'):
        rates = f_tot / n_tot
    for k, lab in enumerate(labels):
        c = cells[lab]
        if 0 < c['flips'] < c['n']:
            c['ci'], c['ci_kind'] = _percentile(rates[:, k]), 'cluster bootstrap'
        else:  # the percentile bootstrap collapses to one point here; keep the Wilson interval
            c['ci_kind'] = 'wilson'
    return cells


def matrices(rows, keys, rules, score_fn):
    """(prompts, rules) arrays X (score), Y (flip 0/1), M (row exists: an admission and a score)."""
    pos = {k: i for i, k in enumerate(keys)}
    P, R = len(keys), len(rules)
    X, Y, M = np.zeros((P, R)), np.zeros((P, R)), np.zeros((P, R), dtype=bool)
    col = {r: j for j, r in enumerate(rules)}
    for row in rows:
        s = score_fn(row)
        if s is None:
            continue
        i, j = pos[(row['dataset'], row['index'])], col[row['rule']]
        X[i, j], Y[i, j], M[i, j] = s, float(row['flip'] != 'none'), True
    return X, Y, M


def trend_family(rows, keys, rules, score_fn, slices, weights, permutations=PERMUTATIONS, seed=SEED):
    """The trend test per rule and pooled over the rules (prompts with a row under every rule)."""
    X, Y, M = matrices(rows, keys, rules, score_fn)
    out = {}
    for j, r in enumerate(rules):
        out[r] = trend_test(X[:, [j]], Y[:, [j]], M[:, [j]], slices, weights, permutations, seed)
    keep = M.all(axis=1)
    Mp = np.repeat(keep[:, None], len(rules), axis=1)
    out['pooled'] = trend_test(X, Y, Mp, slices, weights, permutations, seed)
    out['pooled']['excluded_prompts'] = int((~keep).sum())
    return out


def earlier_later(rows, rules):
    """Q4b: within-prompt pairs of rules with different p1. Counts of discordant pairs by which one flips."""
    by_prompt = {}
    for row in rows:
        by_prompt.setdefault((row['dataset'], row['index']), {})[row['rule']] = row
    pairs = [(a, b) for k, a in enumerate(rules) for b in rules[k + 1:]]
    per_pair = {f'{a} vs {b}': dict(compared=0, ties=0, discordant=0, earlier_only=0, later_only=0,
                                    a_earlier=0, b_earlier=0, a_earlier_a_only=0, a_earlier_b_only=0,
                                    b_earlier_b_only=0, b_earlier_a_only=0)
                for a, b in pairs}
    total = dict(compared=0, ties=0, discordant=0, earlier_only=0, later_only=0)
    prompt_scores = []
    for key, rr in by_prompt.items():
        score = 0
        for a, b in pairs:
            ra, rb = rr.get(a), rr.get(b)
            if ra is None or rb is None or ra['p1'] is None or rb['p1'] is None:
                continue
            c = per_pair[f'{a} vs {b}']
            if ra['p1'] == rb['p1']:
                c['ties'] += 1
                total['ties'] += 1
                continue
            c['compared'] += 1
            total['compared'] += 1
            c['a_earlier' if ra['p1'] < rb['p1'] else 'b_earlier'] += 1
            fa, fb = ra['flip'] != 'none', rb['flip'] != 'none'
            if fa == fb:
                continue
            a_earlier = ra['p1'] < rb['p1']
            earlier_flips = fa if a_earlier else fb
            c['discordant'] += 1
            total['discordant'] += 1
            c['earlier_only' if earlier_flips else 'later_only'] += 1
            total['earlier_only' if earlier_flips else 'later_only'] += 1
            c[('a' if a_earlier else 'b') + '_earlier_' + ('a' if fa else 'b') + '_only'] += 1
            score += 1 if earlier_flips else -1
        if score:
            prompt_scores.append(score)
    for c in list(per_pair.values()) + [total]:
        c['p'] = C.mcnemar_exact(c['earlier_only'], c['later_only'])
    pos_, neg_ = sum(s > 0 for s in prompt_scores), sum(s < 0 for s in prompt_scores)
    return dict(pairs=per_pair, total=total,
                prompt_level=dict(prompts=len(prompt_scores), earlier_more=pos_, later_more=neg_,
                                  p=C.mcnemar_exact(pos_, neg_)))


def cost_side(outputs, strict, rules, datasets, ns=NO_ADMISSION_N):
    """Q5: per rule and set, shares at output offset < N (prompts by p1, admissions, value = sum of omega + 1)."""
    out = {}
    for r in rules:
        out[r] = {}
        totals = dict(prompts=0, with_admission=0, admissions=0, value=0)
        hits_total = {n: dict(prompts=0, admissions=0, value=0) for n in ns}
        for name in datasets:
            recs = [rec for i, rec in outputs[r][name].items() if i in outputs[strict][name]]
            cell = dict(prompts=len(recs), with_admission=0, admissions=0, value=0, by_n={})
            hits = {n: dict(prompts=0, admissions=0, value=0) for n in ns}
            for rec in recs:
                ev = admission_events(rec)
                cell['with_admission'] += bool(ev)
                cell['admissions'] += len(ev)
                cell['value'] += sum(o + 1 for _, o in ev)
                for n in ns:
                    hits[n]['prompts'] += bool(ev) and ev[0][0] < n
                    hits[n]['admissions'] += sum(off < n for off, _ in ev)
                    hits[n]['value'] += sum(o + 1 for off, o in ev if off < n)
            for n in ns:
                h = hits[n]
                cell['by_n'][n] = dict(h, prompt_share=_share(h['prompts'], cell['prompts']),
                                       admission_share=_share(h['admissions'], cell['admissions']),
                                       value_share=_share(h['value'], cell['value']))
                for k in h:
                    hits_total[n][k] += h[k]
            for k in totals:
                totals[k] += cell[k]
            out[r][name] = cell
        pooled = dict(totals, by_n={})
        for n in ns:
            h = hits_total[n]
            pooled['by_n'][n] = dict(h, prompt_share=_share(h['prompts'], totals['prompts']),
                                     admission_share=_share(h['admissions'], totals['admissions']),
                                     value_share=_share(h['value'], totals['value']))
        out[r]['pooled'] = pooled
    return out


def _share(k, n):
    return k / n if n else None


# ---------------------------------------------------------------- analysis

def region_of(row):
    return row['region']


def analyse(rows, keys, rules, datasets, slices, weights, r1_cuts, permutations=PERMUTATIONS, seed=SEED):
    """Q1-Q4 on one set of flips. Returns the tables and tests."""
    adm = [r for r in rows if r['p1'] is not None]
    labels = bin_labels()
    qlabels = quartile_labels(r1_cuts)

    def p1_label(r):
        k = p1_bin(r['p1'])
        return None if k is None else labels[k]

    def r1_label(r):
        k = quartile_bin(r['r1'], r1_cuts)
        return None if k is None else qlabels[k]

    q1 = dict(labels=labels,
              per_rule={r: rate_cells([x for x in adm if x['rule'] == r], p1_label, labels) for r in rules},
              pooled=pooled_rate_cells(adm, p1_label, labels, keys, slices, weights),
              trend=trend_family(rows, keys, rules, lambda x: None if x['p1'] is None else math.log2(x['p1'] + 1),
                                 slices, weights, permutations, seed))
    code_rows = [x for x in adm if x['dataset'] in CODE_SETS]
    math_rows = [x for x in adm if x['dataset'] in MATH_SETS]
    q2 = dict(code=dict(regions=list(CODE_REGIONS),
                        per_set={n: rate_cells([x for x in code_rows if x['dataset'] == n], region_of, CODE_REGIONS)
                                 for n in datasets if n in CODE_SETS},
                        per_rule={r: rate_cells([x for x in code_rows if x['rule'] == r], region_of, CODE_REGIONS)
                                  for r in rules},
                        pooled=pooled_rate_cells(code_rows, region_of, CODE_REGIONS, keys, slices, weights)),
              math=dict(regions=list(MATH_REGIONS), subregions=list(MATH_SUBREGIONS),
                        per_set={n: rate_cells([x for x in math_rows if x['dataset'] == n], region_of, MATH_REGIONS)
                                 for n in datasets if n in MATH_SETS},
                        per_rule={r: rate_cells([x for x in math_rows if x['rule'] == r], region_of, MATH_REGIONS)
                                  for r in rules},
                        pooled=pooled_rate_cells(math_rows, region_of, MATH_REGIONS, keys, slices, weights),
                        sub=rate_cells(math_rows, lambda x: x['subregion'], MATH_SUBREGIONS)))
    after = [x for x in adm if x['region'] in AFTER_GRADED or x['subregion'] in AFTER_GRADED]
    q2['after_graded'] = dict(n=len(after), flips=[dict(rule=x['rule'], dataset=x['dataset'], index=x['index'],
                                                        p1=x['p1'], flip=x['flip'],
                                                        region=x['subregion'] or x['region'])
                                                   for x in after if x['flip'] != 'none'])
    q3 = {}
    for n in datasets:
        set_rows = [x for x in adm if x['dataset'] == n]
        regions = CODE_REGIONS if n in CODE_SETS else MATH_REGIONS
        q3[n] = dict(bins=dict(pooled=rate_cells(set_rows, p1_label, labels),
                               per_rule={r: rate_cells([x for x in set_rows if x['rule'] == r], p1_label, labels)
                                         for r in rules}),
                     regions=dict(pooled=rate_cells(set_rows, region_of, regions),
                                  per_rule={r: rate_cells([x for x in set_rows if x['rule'] == r], region_of, regions)
                                            for r in rules}),
                     totals=rate_cells(set_rows, lambda x: 'all', ['all'])['all'])
    q4 = dict(r1_cuts=r1_cuts, labels=qlabels,
              per_rule={r: rate_cells([x for x in adm if x['rule'] == r], r1_label, qlabels) for r in rules},
              pooled=pooled_rate_cells(adm, r1_label, qlabels, keys, slices, weights),
              trend=trend_family(rows, keys, rules, lambda x: x['r1'], slices, weights, permutations, seed),
              within_prompt=earlier_later(rows, rules))
    overall = {r: rate_cells([x for x in adm if x['rule'] == r], lambda x: 'all', ['all'])['all'] for r in rules}
    overall['pooled'] = rate_cells(adm, lambda x: 'all', ['all'])['all']
    return dict(overall=overall, q1=q1, q2=q2, q3=q3, q4=q4)


def test_summary(analysis):
    """The pre-set tests as {name: (estimate, p)}."""
    out = {}
    for fam, key in (('Q1 log2(p1+1)', 'q1'), ('Q4a r1', 'q4')):
        for r, t in analysis[key]['trend'].items():
            out[f'{fam} trend, {r}'] = (t['slope'], t['p'])
    w = analysis['q4']['within_prompt']
    out['Q4b earlier vs later, pairs'] = (w['total']['earlier_only'] - w['total']['later_only'], w['total']['p'])
    out['Q4b earlier vs later, prompts'] = (w['prompt_level']['earlier_more'] - w['prompt_level']['later_more'],
                                           w['prompt_level']['p'])
    return out


def sensitivity(primary, alt):
    """Compare the tests of the primary and the corrected grades: a p-value crossing ALPHA or a sign change."""
    a, b = test_summary(primary), test_summary(alt)
    changes = []
    rows = []
    for name in a:
        (ea, pa), (eb, pb) = a[name], b[name]
        crossed = (pa < ALPHA) != (pb < ALPHA)
        sign = (ea is not None and eb is not None and ea != 0 and eb != 0 and (ea > 0) != (eb > 0))
        rows.append(dict(test=name, estimate=ea, p=pa, estimate_corrected=eb, p_corrected=pb,
                         crosses_alpha=crossed, sign_change=sign))
        if crossed or sign:
            changes.append(name)
    return dict(tests=rows, changes=changes)


def humaneval_picture(rows, outputs, strict, rules, decode, layouts, noted=HUMANEVAL_NOTED):
    """HumanEval prompts with a flip under any rule: p1, region and the tokens at p1 (strict vs rule)."""
    by_prompt = {}
    for row in rows:
        if row['dataset'] == 'humaneval':
            by_prompt.setdefault(row['index'], {})[row['rule']] = row
    items = []
    for index in sorted(by_prompt):
        rr = by_prompt[index]
        if all(rr[r]['flip'] == 'none' for r in rules if r in rr) and index not in noted:
            continue
        s_ids = outputs[strict]['humaneval'][index]['output_ids']
        text = layouts[('humaneval', index)]['text']
        per_rule = {}
        for r in rules:
            row = rr.get(r)
            if row is None:
                continue
            p1 = row['p1']
            r_ids = outputs[r]['humaneval'][index]['output_ids']
            per_rule[r] = dict(flip=row['flip'], p1=p1, region=row['region'],
                               strict_token=decode([s_ids[p1]]) if p1 is not None and p1 < len(s_ids) else None,
                               rule_token=decode([r_ids[p1]]) if p1 is not None and p1 < len(r_ids) else None,
                               context=text[max(0, row['char'] - CONTEXT_CHARS):row['char']] if row['char'] is not None else None,
                               rule_passed=row['rule_passed'], L=row['L'])
        items.append(dict(index=index, strict_passed=rr[rules[0]]['strict_passed'], noted=index in noted,
                          rules=per_rule))
    flips = [x for x in rows if x['dataset'] == 'humaneval' and x['p1'] is not None]
    summary = rate_cells(flips, lambda x: x['rule'], list(rules))
    for item in items:
        rr = [item['rules'][r] for r in rules if r in item['rules']]
        item['same_first'] = len(rr) == len(rules) and len({(x['p1'], x['rule_token']) for x in rr}) == 1 \
            and rr[0]['p1'] is not None
        item['same_flip'] = len({x['flip'] for x in rr}) == 1
    flipped = [i for i in items if any(x['flip'] != 'none' for x in i['rules'].values())]
    same = [i for i in flipped if i['same_first']]
    return dict(items=items, per_rule=summary, flipped_prompts=len(flipped), same_first=len(same),
                same_first_same_flip=sum(i['same_flip'] for i in same),
                all_rules_lose=[i['index'] for i in flipped if all(x['flip'] == 'loss' for x in i['rules'].values())],
                all_rules_gain=[i['index'] for i in flipped if all(x['flip'] == 'gain' for x in i['rules'].values())],
                regions=_count(x['region'] for i in flipped for x in i['rules'].values() if x['flip'] != 'none'))


def evaluate(outputs, grades, strict, rules, datasets, decode, rows, set_sizes, permutations=PERMUTATIONS,
             resamples=RESAMPLES, seed=SEED, now=None, run_dir=None, grades_dir=None, corrections=CORRECTIONS):
    """outputs: {arm: {set: {index: record}}}; grades: {arm: {(set, index): grade record}};
    rows[set][i]: HF row of the code sets (entry_point, test_list, code)."""
    rules = list(rules)
    checks = validity(outputs, grades, strict, rules, datasets, set_sizes)
    passed = {arm: {k: bool(v['passed']) for k, v in grades[arm].items()} for arm in [strict] + rules}
    keys, table, layouts, text_checks = build_table(outputs, passed, strict, rules, datasets, decode, rows)
    text_checks['grade_text_differs'] = sum(grades[strict][k].get('text', layouts[k]['text']) != layouts[k]['text']
                                            for k in keys)
    slices = set_slices(keys)
    weights = bootstrap_weights(keys, [n for n in datasets if n in slices], resamples, seed)
    r1_all = [x['r1'] for x in table if x['r1'] is not None]
    r1_cuts = quartile_cuts(r1_all) if r1_all else [0.25, 0.5, 0.75]
    primary = analyse(table, keys, rules, datasets, slices, weights, r1_cuts, permutations, seed)
    alt_passed = corrected(passed, corrections)
    applied = [dict(set=n, index=i, arm=a, was=passed.get(a, {}).get((n, i))) for n, i, a in corrections]
    alt_table = reflip(table, alt_passed, strict)
    alt = analyse(alt_table, keys, rules, datasets, slices, weights, r1_cuts, permutations, seed)
    first_diff = {r: dict(median=_median([x['p1'] for x in table if x['rule'] == r and x['p1'] is not None]),
                          changed=sum(x['p1'] is not None for x in table if x['rule'] == r),
                          prompts=sum(x['rule'] == r for x in table))
                  for r in rules}
    report = dict(generated=C.generated_stamp(now), run_dir=str(run_dir) if run_dir else None,
                  grades_dir=str(grades_dir) if grades_dir else None, strict=strict, rules=rules,
                  datasets=list(datasets), set_sizes=set_sizes, prompts=len(keys), permutations=permutations,
                  resamples=resamples, seed=seed, p1_edges=list(P1_EDGES), alpha=ALPHA,
                  validity=dict(checks, text=text_checks), first_admission=first_diff,
                  primary=primary,
                  cost=cost_side(outputs, strict, rules, datasets),
                  humaneval=humaneval_picture(table, outputs, strict, rules, decode, layouts),
                  sensitivity=dict(corrections=applied, **sensitivity(primary, alt),
                                   overall=alt['overall'], q1_trend=alt['q1']['trend']),
                  rows=[{k: v for k, v in x.items()} for x in table])
    report['n_tests'] = len(test_summary(primary))
    return report


def _count(items):
    return C._count(items)


def _median(values):
    return float(np.median(values)) if values else None


# ---------------------------------------------------------------- report

def pct(x):
    return C.pct(x)


def pval(p):
    return '-' if p is None else C.pval(p)


def rate_ci(c):
    if not c['n']:
        return '-'
    lo, hi = c['ci']
    ci = '' if lo is None else f' [{100 * lo:.1f}, {100 * hi:.1f}]'
    mark = ' W' if c.get('ci_kind') == 'wilson' else ''
    return f'{c["flips"]}/{c["n"]} = {pct(c["rate"])}%{ci}{mark}'


def perm_p(t, inline=False):
    """Permutation p; at the floor 1 / (permutations + 1) no permutation was as extreme, so show '<='."""
    if t.get('p') is None:
        return '-'
    floor = 1.0 / (t['permutations'] + 1)
    if t['p'] <= floor * (1 + 1e-9):
        return '<= ' + pval(t['p'])
    return ('= ' if inline else '') + pval(t['p'])


def after_graded(row):
    return row['region'] in AFTER_GRADED or row.get('subregion') in AFTER_GRADED


def pp(x, digits=2):
    return '-' if x is None else f'{100 * x:+.{digits}f}'


def ci_pp(ci, digits=2):
    return '-' if ci is None or ci[0] is None else f'[{100 * ci[0]:+.{digits}f}, {100 * ci[1]:+.{digits}f}]'


def num(x, digits=3):
    return '-' if x is None else f'{x:.{digits}f}'


def gl(c):
    return f'{c["gains"]}/{c["losses"]}' if c['n'] else '-'


def md_text(s):
    if s is None:
        return '-'
    return '`' + repr(s)[1:-1].replace('`', '\\x60').replace('|', '\\|') + '`'


def short(rule):
    return {'delta-2-k1-m2-ledger': 'd2', 'delta-4-k1-m2-ledger': 'd4', 'delta-1-k0': 'd1k0'}.get(rule, rule)


def trend_table(trend, rules, unit):
    out = [f'| rule | outputs (prompts) | slope, pts {unit} | 95% CI (bootstrap) | correlation | 95% CI | '
           'permutation p (two-sided) |', '|---|---:|---:|---|---:|---|---:|']
    for r in list(rules) + ['pooled']:
        t = trend[r]
        label = '**pooled**' if r == 'pooled' else r
        lo, hi = t['corr_ci']
        corr_ci = '-' if lo is None else f'[{lo:+.4f}, {hi:+.4f}]'
        out.append(f'| {label} | {t["n"]} ({t["prompts"]}) | {pp(t["slope"])} | {ci_pp(t["slope_ci"])} | '
                   f'{num(t["corr"], 4)} | {corr_ci} | {perm_p(t)} |')
    return out


def rate_table(per_rule, pooled, labels, rules, first_col):
    out = [f'| {first_col} | ' + ' | '.join(short(r) for r in rules) + ' | pooled (cluster-bootstrap CI) |',
           '|---|' + '---:|' * (len(rules) + 1)]
    for lab in labels:
        out.append(f'| {lab} | ' + ' | '.join(rate_ci(per_rule[r][lab]) for r in rules) + f' | {rate_ci(pooled[lab])} |')
    return out


def render(report):
    rules, datasets = report['rules'], report['datasets']
    P = report['primary']
    v = report['validity']
    out = ['# vd-v1 admission position: do flips depend on where the first admission occurs?', '',
           f'Generated {report["generated"]} by `scripts/vd_v1_admission_position.py`.', '',
           f'- Outputs: `{report["run_dir"]}`. Grades: `{report["grades_dir"]}` (used as they are; no new grading).',
           f'- Strict arm: `{report["strict"]}`. Rule arms: ' + ', '.join(f'`{r}` ({short(r)})' for r in rules) + '.',
           '- Sets: ' + ', '.join(f'{n} ({report["set_sizes"][n]})' for n in datasets) + f'. Prompts in all arms: '
           f'{report["prompts"]}.',
           f'- Permutation tests: {report["permutations"]:,} permutations, seed {report["seed"]}. Bootstrap: '
           f'{report["resamples"]:,} resamples, seed {report["seed"]}, prompts resampled within set.',
           '- CPU only. The script runs no model and no model-generated code.', '']
    out += ['## How to read', '', how_to_read(report), '']
    out += ['## Answer', ''] + answer(report) + ['']

    # Validity
    out += ['## 1. Validity checks', '',
            'Offset mapping: the hook gets `start` = the absolute position of the known token of the verify block '
            '(prompt included). Draft position `t` is block token `t + 1`. Thus the admitted token has output offset '
            '`start + t + 1 - input_tokens`. Example: HumanEval 0 under d4 has start 166, t 3 and 150 input tokens, '
            'so p1 = 20.', '',
            '| rule | with admission | p1 = first difference | p1 mismatch | zero admissions | zero adm. identical to '
            'strict | zero adm. differ | offsets not increasing | p1 >= strict length |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rules:
        c = v['p1'][r]
        out.append(f'| {r} | {c["with_admission"]} | {c["p1_matches"]} | {c["p1_mismatch"]} | {c["zero_admission"]} | '
                   f'{c["zero_identical"]} | {c["zero_differ"]} | {c["offsets_not_increasing"]} | {c["p1_beyond_strict"]} |')
    bad = [(r, e) for r in rules for e in v['p1'][r]['mismatch_examples']]
    if bad:
        out += ['', '**Warning**: p1 differs from the first difference for: ' + '; '.join(
            f'{r} {e["set"]}[{e["index"]}] p1 {e["p1"]} vs {e["first_difference"]}' for r, e in bad) + '.']
    out += ['', '| arm | ' + ' | '.join(datasets) + ' | outputs / grades | only outputs | only grades | '
            'output_tokens or input_hash differ |', '|---|' + '---:|' * (len(datasets) + 4)]
    for arm, cells in v['presence'].items():
        a = v['grade_alignment'][arm]
        out.append(f'| {arm} | ' + ' | '.join(f'{cells[n]["outputs"]}/{cells[n]["set_size"]}' for n in datasets)
                   + f' | {a["outputs"]} / {a["grades"]} | {a["only_outputs"]} | {a["only_grades"]} | '
                   f'{a["field_mismatch"]} |')
    t = v['text']
    out += ['', f'Text checks (strict outputs): {t["decoded"]} outputs decoded; decoded token prefix not a prefix of '
            f'the text: {t["prefix_not_prefix"]}; fenced blocks with spans differ from `code_grading.python_blocks`: '
            f'{t["block_parse_differs"]}; decoded text differs from the text in the strict grades file: '
            f'{t["grade_text_differs"]}.', '']
    out += ['First admission (p1) per rule: outputs with an admission / prompts, and the median p1.', '']
    for r in rules:
        f = report['first_admission'][r]
        out.append(f'- {r}: {f["changed"]}/{f["prompts"]} ({pct(f["changed"] / f["prompts"])}%), median p1 '
                   f'{num(f["median"], 1)}.')
    out += ['']
    ov = P['overall']
    out += ['Flips among outputs with an admission (gains/losses):', '']
    for r in rules + ['pooled']:
        c = ov[r]
        out.append(f'- {r}: {c["flips"]}/{c["n"]} = {pct(c["rate"])}% ({c["gains"]} gains, {c["losses"]} losses, '
                   f'net {c["net"]:+d}).')
    out += ['']

    # Q1
    q1 = P['q1']
    out += ['## 2. Q1 (primary): flip rate by the position of the first admission', '',
            'Cells: flips/n = rate, Wilson 95% CI per rule. Pooled cells add the three rules (the same prompt counts '
            'up to three times); their CI comes from the cluster bootstrap over prompts. W = Wilson CI (a cell with '
            'no flips, where the percentile bootstrap gives one point; it ignores the clustering).', '']
    out += rate_table(q1['per_rule'], q1['pooled'], q1['labels'], rules, 'p1 bin')
    out += ['', 'Trend test. Score x = log2(p1 + 1); y = flip (0/1). Statistic: the set-stratified trend sum '
            'T = sum over sets of sum (x - set mean)(y - set mean), the numerator of the stratified Cochran-Armitage '
            'test with scores log2(p1 + 1). Slope = T / sum (x - set mean)^2, in points of flip rate per doubling of '
            'p1 + 1. A negative slope means: earlier first admission, more flips. p: two-sided permutation test, flip '
            'labels permuted within set (pooled: the flip triple of a prompt moves as one block).', '']
    out += trend_table(q1['trend'], rules, 'per doubling')
    pe = q1['trend']['pooled']
    out += ['', f'The pooled row uses the {pe["prompts"]} prompts with an admission under all three rules '
            f'({pe["excluded_prompts"]} prompts excluded).', '']

    # Q2
    q2 = P['q2']
    out += ['## 3. Q2: region of the first admission in the strict output', '',
            'The script decodes the strict output (cut at the stop token) with the Qwen3-4B tokenizer and finds the '
            'character where token p1 starts. Code: the graded block is the fenced block that `code_grading` selects '
            '(HumanEval: first block with a top-level `def <entry_point>`, else the first block; MBPP: first block '
            'that defines a tested name, else the first block with a `def`). Fence lines belong to the block. '
            '"other" = between the first fence and the graded block. "no fenced block" = the grader uses the '
            'unfenced fallback or finds no code. Math: the final box is the last `\\boxed` or `\\fbox` that '
            '`answer_grading` reads. "no box" = the grader finds no answer.', '',
            '### Code sets (humaneval + mbpp)', '']
    out += rate_table(q2['code']['per_rule'], q2['code']['pooled'], q2['code']['regions'], rules, 'region')
    out += ['', '| set | region | n | flips | gains | losses | net |', '|---|---|---:|---:|---:|---:|---:|']
    for n, cells in q2['code']['per_set'].items():
        for lab, c in cells.items():
            out.append(f'| {n} | {lab} | {c["n"]} | {c["flips"]} | {c["gains"]} | {c["losses"]} | {c["net"]:+d} |')
    out += ['', '### Math sets (gsm8k + math500)', '']
    out += rate_table(q2['math']['per_rule'], q2['math']['pooled'], q2['math']['regions'], rules, 'region')
    out += ['', '| set | region | n | flips | gains | losses | net |', '|---|---|---:|---:|---:|---:|---:|']
    for n, cells in q2['math']['per_set'].items():
        for lab, c in cells.items():
            out.append(f'| {n} | {lab} | {c["n"]} | {c["flips"]} | {c["gains"]} | {c["losses"]} | {c["net"]:+d} |')
    out += ['', '"final box onward" split (all rules, both math sets): '
            + '; '.join(f'{lab}: {rate_ci(c)}' for lab, c in q2['math']['sub'].items()) + '.', '']
    ag = q2['after_graded']
    out += [f'Sanity check: {ag["n"]} rule outputs have their first admission after the graded content '
            '(after the graded code block, or after the close of the final box). '
            f'{len(ag["flips"])} of them flip'
            + (': ' + '; '.join(f'{short(x["rule"])} {x["dataset"]}[{x["index"]}] p1 {x["p1"]} {x["flip"]} ({x["region"]})'
                                for x in ag['flips']) if ag['flips'] else '') + '.', '']

    # Q3
    out += ['## 4. Q3: direction (gains, losses, net) per set', '',
            'Cells: gains/losses per rule; the last columns add the three rules. net = gains - losses. '
            'HumanEval has its own table.', '']
    for n in datasets:
        q = P['q3'][n]
        tot = q['totals']
        out += [f'### {n} (all rules: {tot["gains"]} gains, {tot["losses"]} losses, net {tot["net"]:+d}, '
                f'n {tot["n"]})', '',
                '| p1 bin / region | ' + ' | '.join(f'{short(r)} g/l' for r in rules) + ' | n | gains | losses | net |',
                '|---|' + '---:|' * (len(rules) + 4)]
        for part in ('bins', 'regions'):
            for lab, c in q[part]['pooled'].items():
                out.append(f'| {lab} | ' + ' | '.join(gl(q[part]['per_rule'][r][lab]) for r in rules)
                           + f' | {c["n"]} | {c["gains"]} | {c["losses"]} | {c["net"]:+d} |')
        out += ['']

    # Q4
    q4 = P['q4']
    out += ['## 5. Q4: confounds', '', '### (a) Relative position r1 = p1 / L', '',
            f'Quartile cut points of r1 over all rule outputs with an admission: '
            + ', '.join(f'{c:.4f}' for c in q4['r1_cuts']) + '. L = strict output length in tokens.', '']
    out += rate_table(q4['per_rule'], q4['pooled'], q4['labels'], rules, 'r1 quartile')
    out += ['', 'Trend test with score x = r1 (same method as Q1). Slope in points of flip rate from r1 = 0 to '
            'r1 = 1.', '']
    out += trend_table(q4['trend'], rules, 'per unit r1')
    w = q4['within_prompt']
    tot = w['total']
    out += ['', '### (b) Within-prompt comparison of the rules', '',
            'For each prompt and each pair of rules with different p1: a pair is discordant when exactly one of the '
            'two rule outputs flips. "earlier only" = only the rule with the earlier p1 flips. Sign test: exact '
            'two-sided binomial test at one half. Pairs of the same prompt are not independent; the prompt-level '
            'test counts each prompt once (sign of earlier-only minus later-only over its pairs). The rules also '
            'differ in policy (gap limit, value gate, budget), so this is not a clean control for position.', '',
            'The last two columns split each pair (A vs B) by which rule is earlier: the number of compared pairs, '
            'then the discordant pairs where only A flips and where only B flips.', '',
            '| pair (A vs B) | compared | ties (same p1) | discordant | earlier only | later only | sign test p | '
            'A earlier: n; A only / B only | B earlier: n; A only / B only |', '|---|---:|---:|---:|---:|---:|---:|---|---|']
    for name, c in w['pairs'].items():
        a, b = name.split(' vs ')
        out.append(f'| {short(a)} vs {short(b)} | {c["compared"]} | {c["ties"]} | {c["discordant"]} | '
                   f'{c["earlier_only"]} | {c["later_only"]} | {pval(c["p"])} | {c["a_earlier"]}; '
                   f'{c["a_earlier_a_only"]} / {c["a_earlier_b_only"]} | {c["b_earlier"]}; '
                   f'{c["b_earlier_a_only"]} / {c["b_earlier_b_only"]} |')
    out.append(f'| **all pairs** | {tot["compared"]} | {tot["ties"]} | {tot["discordant"]} | {tot["earlier_only"]} | '
               f'{tot["later_only"]} | {pval(tot["p"])} | | |')
    if orientation_text(w):
        out += ['', orientation_text(w).strip()]
    pl = w['prompt_level']
    out += ['', f'Prompt level: {pl["prompts"]} prompts with a non-zero score; the earlier rule flips more on '
            f'{pl["earlier_more"]}, the later rule on {pl["later_more"]}; sign test p = {pval(pl["p"])}.', '']

    # Q5
    out += ['## 6. Q5: cost side of a "no admission in the first N output tokens" rule', '',
            'Cells: share of prompts whose first admission is at offset < N (all prompts of the set in the '
            'denominator) / share of all admissions at offset < N / share of admitted value at offset < N. '
            'Value = sum of (omega + 1) = tokens committed by the admissions; it is a proxy for the speed-up '
            'that the admissions give. Offsets of later admissions are offsets in the rule output.', '',
            '**Not measured here**: the effect of such a rule on flips. With the rule, the output path changes after '
            'the first skipped admission. The CPU cannot simulate the new outputs; a GPU run is necessary.', '',
            '| rule | set | prompts | admissions | ' + ' | '.join(f'N = {n}' for n in NO_ADMISSION_N) + ' |',
            '|---|---|---:|---:|' + '---|' * len(NO_ADMISSION_N)]
    for r in rules:
        for n in datasets + ['pooled']:
            c = report['cost'][r][n]
            label = f'**{n}**' if n == 'pooled' else n
            out.append(f'| {short(r)} | {label} | {c["prompts"]} | {c["admissions"]} | ' + ' | '.join(
                f'{pct(c["by_n"][k]["prompt_share"])}% / {pct(c["by_n"][k]["admission_share"])}% / '
                f'{pct(c["by_n"][k]["value_share"])}%' for k in NO_ADMISSION_N) + ' |')
    out += ['']

    # HumanEval
    he = report['humaneval']
    out += ['## 7. HumanEval', '',
            'Per rule: flips/n among outputs with an admission (gains/losses): '
            + '; '.join(f'{short(r)} {c["flips"]}/{c["n"]} ({c["gains"]}/{c["losses"]})'
                        for r, c in he['per_rule'].items()) + '.', '',
            f'{he["flipped_prompts"]} HumanEval prompts flip under at least one rule. In {he["same_first"]} of them, all '
            'three rules make the same first admission (same p1 and same admitted token); the three outcomes agree in '
            f'{he["same_first_same_flip"]} of these. All three rules lose: '
            + (', '.join(str(i) for i in he['all_rules_lose']) or 'none') + '. All three rules gain: '
            + (', '.join(str(i) for i in he['all_rules_gain']) or 'none') + '. Regions of the flipped outputs: '
            + ', '.join(f'{k} {v}' for k, v in he['regions'].items()) + '.', '',
            'Every HumanEval prompt with a flip under at least one rule, and the tasks named before this analysis '
            '(marked *). Token cells: strict token -> rule token at p1. Context: the last '
            f'{CONTEXT_CHARS} characters of the strict output before p1.', '',
            '| task | strict | rule | flip | p1 | region | strict -> rule token | context before p1 |',
            '|---|---|---|---|---:|---|---|---|']
    for item in he['items']:
        mark = '*' if item['noted'] else ''
        for r, x in item['rules'].items():
            out.append(f'| {item["index"]}{mark} | {"pass" if item["strict_passed"] else "fail"} | {short(r)} | '
                       f'{x["flip"]} | {x["p1"] if x["p1"] is not None else "-"} | {x["region"] or "-"} | '
                       f'{md_text(x["strict_token"])} -> {md_text(x["rule_token"])} | {md_text(x["context"])} |')
    out += ['']

    # Sensitivity
    s = report['sensitivity']
    out += ['## 8. Sensitivity: four MATH-500 grader artifacts', '',
            'Corrections (set to pass): ' + ', '.join(f'{c["set"]} {c["index"]} ({short(c["arm"])}, was '
                                                      f'{"pass" if c["was"] else "fail"})' for c in s['corrections'])
            + '.', '',
            sensitivity_line(report), '',
            '| test | estimate | p | estimate (corrected) | p (corrected) |', '|---|---:|---:|---:|---:|']
    for t in s['tests']:
        is_trend = 'trend' in t['test']
        e1 = pp(t['estimate']) if is_trend else f'{t["estimate"]:+d}'
        e2 = pp(t['estimate_corrected']) if is_trend else f'{t["estimate_corrected"]:+d}'
        out.append(f'| {t["test"]} | {e1} | {pval(t["p"])} | {e2} | {pval(t["p_corrected"])} |')
    out += ['', '(Trend estimates are slopes in points; Q4b estimates are earlier-only minus later-only counts.)', '']

    # Limits
    out += ['## 9. Limits', ''] + limits(report) + ['']
    return '\n'.join(out)


def orientation_text(w):
    """Q4b per orientation: in which (pair, earlier rule) cells the later rule flips alone more often."""
    one_way, reverse = [], []
    for name, c in w['pairs'].items():
        a, b = name.split(' vs ')
        if c['compared'] and (c['a_earlier'] == 0 or c['b_earlier'] == 0):
            first = a if c['a_earlier'] else b
            one_way.append(f'{short(first)} is earlier than {short(b if first == a else a)} in all {c["compared"]} '
                           'compared prompts')
        for x, y, earlier_only, later_only in ((a, b, c['a_earlier_a_only'], c['a_earlier_b_only']),
                                               (b, a, c['b_earlier_b_only'], c['b_earlier_a_only'])):
            if later_only > earlier_only:
                reverse.append(f'{short(x)} earlier than {short(y)} ({short(x)} alone {earlier_only}, '
                               f'{short(y)} alone {later_only})')
    text = ''
    for item in one_way:
        text += f' Rule {item}. That pair measures policy only.'
    if reverse:
        text += ' The later rule flips alone more often in: ' + '; '.join(reverse) + '.'
    return text


def sensitivity_line(report):
    s = report['sensitivity']
    if not s['changes']:
        return (f'With the corrections, no pre-set test crosses alpha = {ALPHA} and no estimate changes sign. '
                'No conclusion changes.')
    return ('With the corrections, these tests change (alpha crossing or sign change): ' + ', '.join(s['changes'])
            + '. Read the conclusions of these tests with care.')


def how_to_read(report):
    return ('The script compares each rule arm with the strict arm on the same prompt. A flip is a pass/fail change. '
            'A gain: strict fails and the rule passes. A loss: strict passes and the rule fails. p1 is the output '
            'offset of the first admitted token. Before p1, the rule output and the strict output are the same. Thus '
            'p1 is the first token where the two outputs differ. Q1 asks if the flip rate falls when p1 is later. The '
            'trend slope is the change of the flip rate (in points) per doubling of p1 + 1. A negative slope means: '
            'early first admissions flip more often. The permutation test keeps the set of each prompt fixed. Thus '
            'differences between sets (for example, long math outputs and short code outputs) do not make the trend. '
            'The pooled result adds the three rules. The same prompt then occurs three times. For this reason the CI '
            'comes from a bootstrap over prompts. A flip has two directions. A high flip rate with a net near zero '
            'means: the rule changes outcomes, but not accuracy. The per-set tables are small. Use them for '
            'direction, not for tests. A p-value shown as "<= 1.0e-04" means: no permutation was as extreme as the '
            'data.')


def answer(report):
    """Plain-words answer, built from the numbers of the report."""
    P = report['primary']
    rules = report['rules']
    trend = P['q1']['trend']
    pooled = trend['pooled']
    n_tests = report['n_tests']
    out = []
    checks = report['validity']['p1']
    n_adm = sum(checks[r]['with_admission'] for r in rules)
    n_ok = sum(checks[r]['p1_matches'] for r in rules)
    out.append(f'- Validity: p1 equals the first token where the rule output differs from strict in {n_ok} of {n_adm} '
               'rule outputs with an admission.')
    lo, hi = pooled['slope_ci']
    out.append(f'- Q1 (primary), pooled over the three rules: the flip rate changes by {pp(pooled["slope"])} points '
               f'per doubling of p1 + 1 (95% CI {ci_pp(pooled["slope_ci"])}; permutation p {perm_p(pooled, True)}).')
    per = ', '.join(f'{short(r)} {pp(trend[r]["slope"])} (p {perm_p(trend[r], True)})' for r in rules)
    k_sig = sum(trend[r]['p'] < ALPHA for r in rules)
    out.append(f'- Per rule: {per}. {k_sig} of {len(rules)} rules reach p < {ALPHA} alone.')
    sig = pooled['p'] < ALPHA
    ci_neg = lo is not None and hi < 0
    ci_pos = lo is not None and lo > 0
    bonf = pooled['p'] < ALPHA / n_tests
    mean_rate = P['overall']['pooled']['rate']
    size = (f'The fitted line changes by {pp(6 * pooled["slope"], 1)} points over six doublings (p1 from 1 to 127); '
            f'the mean flip rate is {pct(mean_rate)}%.') if pooled['slope'] is not None else ''
    if sig and ci_neg:
        strength = (f'The pooled p ({pval(pooled["p"])}) is also below the Bonferroni limit for all {n_tests} tests '
                    f'({ALPHA / n_tests:.4f}).' if bonf else
                    f'The pooled p ({pval(pooled["p"])}) is not below the Bonferroni limit for all {n_tests} tests '
                    f'({ALPHA / n_tests:.4f}), so the evidence is moderate, not strong.')
        out.append('- Answer: yes, at the pooled level. Outputs whose first admission is earlier flip more often. '
                   + size + ' ' + strength)
    elif sig and ci_pos:
        out.append('- Answer: the trend goes the other way. Outputs whose first admission is later flip more often.')
    elif sig or ci_neg or ci_pos:
        out.append('- Answer: the evidence for a trend is weak. The permutation test and the bootstrap CI do not agree.')
    else:
        out.append('- Answer: no. The data do not show that the flip rate depends on the position of the first '
                   'admission. The test does not reject "no trend", and the CI includes 0.')
    bins = P['q1']['pooled']
    labels = P['q1']['labels']
    low_bins = [bins[lab] for lab, lo_edge in zip(labels, P1_EDGES) if lo_edge < 64 and bins[lab]['n']]
    high_bins = [bins[lab] for lab, lo_edge in zip(labels, P1_EDGES) if lo_edge >= 64 and bins[lab]['n']]
    if low_bins and high_bins:
        text = ('- Shape (pooled bins; a description, not a test): '
                + ', '.join(f'{lab} {pct(bins[lab]["rate"])}%' for lab in labels if bins[lab]['n'])
                + f'. Below offset 64 the rate is {pct(min(c["rate"] for c in low_bins))}%-'
                f'{pct(max(c["rate"] for c in low_bins))}%. From offset 64 it is '
                f'{pct(min(c["rate"] for c in high_bins))}%-{pct(max(c["rate"] for c in high_bins))}%.')
        if max(c['rate'] for c in high_bins) < min(c['rate'] for c in low_bins):
            text += ' Thus the trend comes mostly from late first admissions, which flip less.'
        late = [x for x in report['rows'] if x['p1'] is not None and x['p1'] >= 64]
        late_after = [x for x in late if after_graded(x)]
        if late:
            text += (f' Of the {len(late)} outputs with p1 >= 64, {len(late_after)} have their first admission after '
                     f'the graded content, where {sum(x["flip"] != "none" for x in late_after)} flip (section 3).')
        first = [bins[lab] for lab, lo_edge in zip(labels, P1_EDGES) if lo_edge < 32]
        mid = [bins[lab] for lab, lo_edge in zip(labels, P1_EDGES) if 32 <= lo_edge < 64]
        f_n, f_k = sum(c['n'] for c in first), sum(c['flips'] for c in first)
        m_n, m_k = sum(c['n'] for c in mid), sum(c['flips'] for c in mid)
        if f_n and m_n:
            text += (f' Offsets 0-31 together: {f_k}/{f_n} = {pct(f_k / f_n)}%; offsets 32-63: {m_k}/{m_n} = '
                     f'{pct(m_k / m_n)}%.')
        out.append(text)
    q2 = P['q2']
    code, math_ = q2['code']['pooled'], q2['math']['pooled']
    out.append(f'- Q2 regions: code preamble {rate_ci(code["preamble"])}, graded code {rate_ci(code["graded code"])}, '
               f'after graded code {rate_ci(code["after graded code"])}. Math: before the final box '
               f'{rate_ci(math_["before final box"])}, from the final box onward {rate_ci(math_["final box onward"])}, '
               f'no box in the strict output {rate_ci(math_["no box"])} (strict fails there, so these flips are gains).')
    ag = q2['after_graded']
    out.append(f'- Sanity check: {len(ag["flips"])} of {ag["n"]} outputs with the first admission after the graded '
               'content flip.')
    q3 = P['q3']
    out.append('- Q3 direction (all rules, gains/losses, net): '
               + '; '.join(f'{n} {q3[n]["totals"]["gains"]}/{q3[n]["totals"]["losses"]} '
                           f'({q3[n]["totals"]["net"]:+d})' for n in report['datasets']) + '.')
    q4 = P['q4']
    t4 = q4['trend']['pooled']
    out.append(f'- Q4a, relative position r1: pooled slope {pp(t4["slope"])} points from r1 = 0 to 1 '
               f'(95% CI {ci_pp(t4["slope_ci"])}; p {perm_p(t4, True)}; correlation {num(t4["corr"], 4)}, against '
               f'{num(pooled["corr"], 4)} for log2(p1 + 1)). r1 also contains the strict length, so it mixes position '
               'and difficulty.')
    w = q4['within_prompt']
    out.append(f'- Q4b, within prompts: the rule with the earlier p1 flips alone in {w["total"]["earlier_only"]} '
               f'discordant pairs, the later rule in {w["total"]["later_only"]} (sign test p = {pval(w["total"]["p"])}; '
               f'prompt level p = {pval(w["prompt_level"]["p"])}). The rules also differ in policy, so this is not a '
               'clean control (section 5b).' + orientation_text(w))
    cost = report['cost']
    out.append('- Q5, at N = 32: a "no admission in the first 32 tokens" rule would skip the first admission of '
               + ', '.join(f'{pct(cost[r]["pooled"]["by_n"][32]["prompt_share"])}%' for r in rules)
               + ' of prompts and ' + ', '.join(f'{pct(cost[r]["pooled"]["by_n"][32]["value_share"])}%' for r in rules)
               + f' of the admitted value ({", ".join(short(r) for r in rules)}). Its effect on flips is not measured.')
    out.append('- ' + sensitivity_line(report))
    return out


def limits(report):
    n_tests = report['n_tests']
    after = [x for x in report['rows'] if x['p1'] is not None and after_graded(x)]
    n_after, flips_after = len(after), sum(x['flip'] != 'none' for x in after)
    late_after = sum(x['p1'] >= 64 for x in after)
    return [
        '- The 32-token cut came from a look at the same data before this analysis. Q5 uses N = 32 for that reason. '
        'It is not a pre-set threshold. The p1 bins were set before this analysis, and 32 is one of their edges.',
        '- Per-set and per-region cells are small (HumanEval has 164 prompts). A few flips change their rates a lot.',
        f'- The report gives {n_tests} p-values (Q1 and Q4a: per rule and pooled; Q4b: pairs and prompts). '
        f'They are not adjusted for multiple tests. The pre-set primary test is the pooled Q1 trend. '
        f'A Bonferroni limit for all of them is {ALPHA / n_tests:.4f}.',
        '- The three rules use the same prompts, and their outputs share the strict prefix. They are not independent '
        'replications.',
        '- Position is not assigned at random. Prompts with an early first admission can differ from other prompts '
        '(for example, in how easy the first sentence is to predict). The tests keep the set fixed but no other '
        'prompt property.',
        '- A flip is a change of the grade. Grades have errors (section 8 gives one known group). A flip does not '
        'show that the rule output is worse or better as text.',
        '- Q5 counts what a "no admission in the first N tokens" rule would give up. It does not measure the effect '
        'of that rule on flips: the outputs change after the first skipped admission, and only a GPU run can '
        'produce them.',
        '- r1 depends on the strict output length L. Long outputs often belong to hard prompts, so r1 mixes position '
        'and difficulty.',
        f'- Some late first admissions come after the graded content ({n_after} outputs, {flips_after} flips; '
        f'{late_after} of them have p1 >= 64). There a flip is almost impossible by construction. Part of the Q1 '
        'trend can come from this mechanism. The report has no pre-set test without these outputs.',
    ]


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run-dir', default=RUN_DIR, help='full-set run directory (<arm>/<set>.shard<K>of<N>.jsonl)')
    p.add_argument('--grades-dir', default=GRADES_DIR, help='directory with grades-<arm>.json')
    p.add_argument('--strict', default=STRICT, help='the strict arm (reference)')
    p.add_argument('--rules', nargs='+', default=list(RULES), help='the admission-rule arms')
    p.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=DATASETS)
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    p.add_argument('--permutations', type=int, default=PERMUTATIONS)
    p.add_argument('--resamples', type=int, default=RESAMPLES)
    p.add_argument('--seed', type=int, default=SEED)
    a = p.parse_args(argv)
    if a.strict in a.rules or len(set(a.rules)) != len(a.rules):
        p.error('--rules must be distinct and must not contain the --strict arm')
    run_dir, grades_dir, output = resolve(a.run_dir), resolve(a.grades_dir), resolve(a.output_dir)
    arms = [a.strict] + a.rules
    set_sizes = {}
    for name in a.datasets:
        cache = common.DATA / 'dflash-cache' / f'{name}.jsonl'
        set_sizes[name] = sum(1 for line in cache.read_text().splitlines() if line.strip())
    try:
        loaded, _ = G.load_arms(run_dir, arms, a.datasets, False, set_sizes)
        G.check_hashes_across_arms(loaded, a.datasets)
        grades = load_grades(grades_dir, arms)
    except (G.MissingInput, ValueError) as exc:
        raise SystemExit(f'error: {exc}') from exc
    outputs = {arm: {name: loaded[arm][name]['records'] for name in a.datasets} for arm in arms}
    rows = {}
    for name in a.datasets:
        if name in CODE_SETS:
            rows[name], _ = C.load_rows(name)
            if len(rows[name]) != set_sizes[name]:
                raise SystemExit(f'error: {name}: {len(rows[name])} HF rows, {set_sizes[name]} cache lines')

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    report = evaluate(outputs, grades, a.strict, a.rules, a.datasets, decode, rows, set_sizes,
                      permutations=a.permutations, resamples=a.resamples, seed=a.seed, run_dir=run_dir,
                      grades_dir=grades_dir)
    output.mkdir(parents=True, exist_ok=True)
    common.write_json(output / f'{OUTPUT_NAME}.json', report)
    (output / f'{OUTPUT_NAME}.md').write_text(render(report))
    print(f'Wrote {output / (OUTPUT_NAME + ".md")}', flush=True)


if __name__ == '__main__':
    main()
