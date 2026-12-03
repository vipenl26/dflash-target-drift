"""Paired comparison of two full-set arms from their grade files (CPU only). Written 2026-12-01 IST for line 16.

Input: two grade files of scripts/vd_v1_fullset_grade.py (grades-<arm>.json, key 'records': one record per prompt
with dataset, index, input_hash, passed, rounds, committed_tokens). Arm A is compared against arm B on the prompts
that both have, keyed by (dataset, index). The input_hash of each pair must be equal (else exit 1).

Output (stdout table, optional --json and --md):
- accuracy A - B in points per set and pooled; discordant counts; exact McNemar p (two-sided binomial);
- tokens per round ratio A / B = (sum committed / sum rounds of A) / (the same of B), per set and pooled;
- 95 % intervals: paired bootstrap over prompts, stratified by set, --draws resamples (default 10,000), seed --seed.
Same method as target_eval_3090_report.py (ratio of sums, stratified paired bootstrap).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

SETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')


def load(path):
    recs = json.loads(Path(path).read_text())['records']
    return {(r['dataset'], int(r['index'])): r for r in recs}


def mcnemar_p(b, c):
    """Exact two-sided McNemar p for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cell(a, b, keys):
    pa = [int(bool(a[k]['passed'])) for k in keys]
    pb = [int(bool(b[k]['passed'])) for k in keys]
    only_a = sum(x and not y for x, y in zip(pa, pb))
    only_b = sum(y and not x for x, y in zip(pa, pb))
    tpr_a = sum(a[k]['committed_tokens'] for k in keys) / sum(a[k]['rounds'] for k in keys)
    tpr_b = sum(b[k]['committed_tokens'] for k in keys) / sum(b[k]['rounds'] for k in keys)
    return dict(prompts=len(keys), acc_a=100 * sum(pa) / len(keys), acc_b=100 * sum(pb) / len(keys),
                diff_pt=100 * (only_a - only_b) / len(keys), only_a=only_a, only_b=only_b,
                mcnemar_p=mcnemar_p(only_a, only_b), tpr_a=tpr_a, tpr_b=tpr_b, tpr_ratio=tpr_a / tpr_b)


def bootstrap(a, b, by_set, draws, seed):
    rng = random.Random(seed)
    diffs, ratios = [], []
    for _ in range(draws):
        keys = []
        for ks in by_set.values():
            keys += [ks[rng.randrange(len(ks))] for _ in ks]
        c = cell(a, b, keys)
        diffs.append(c['diff_pt'])
        ratios.append(c['tpr_ratio'])
    diffs.sort()
    ratios.sort()
    lo, hi = int(0.025 * draws), int(0.975 * draws) - 1
    return (diffs[lo], diffs[hi]), (ratios[lo], ratios[hi])


def compare(path_a, path_b, draws=10000, seed=0):
    a, b = load(path_a), load(path_b)
    keys = sorted(set(a) & set(b))
    bad = [k for k in keys if a[k].get('input_hash') != b[k].get('input_hash')]
    if bad:
        raise SystemExit(f'input_hash differs on {len(bad)} prompts, first {bad[:3]}')
    out = {'a': str(path_a), 'b': str(path_b), 'paired_prompts': len(keys), 'only_in_a': len(set(a) - set(b)),
           'only_in_b': len(set(b) - set(a)), 'sets': {}}
    by_set = {}
    for k in keys:
        by_set.setdefault(k[0], []).append(k)
    for s, ks in sorted(by_set.items(), key=lambda kv: SETS.index(kv[0]) if kv[0] in SETS else 99):
        c = cell(a, b, ks)
        (c['diff_lo'], c['diff_hi']), (c['ratio_lo'], c['ratio_hi']) = bootstrap(a, b, {s: ks}, draws, seed)
        out['sets'][s] = c
    c = cell(a, b, keys)
    (c['diff_lo'], c['diff_hi']), (c['ratio_lo'], c['ratio_hi']) = bootstrap(a, b, by_set, draws, seed)
    out['pooled'] = c
    out['method'] = f'paired bootstrap over prompts, stratified by set, {draws} resamples, seed {seed}; exact McNemar'
    return out


def table(res, name_a, name_b):
    lines = [f'| Set | Prompts | Accuracy {name_a} | Accuracy {name_b} | Change, points [95 % CI] | Only {name_a} | '
             f'Only {name_b} | McNemar p | Tokens/round ratio [95 % CI] |', '|---|---:|---:|---:|---|---:|---:|---:|---|']
    rows = list(res['sets'].items()) + [('pooled', res['pooled'])]
    for s, c in rows:
        lines.append(f"| {s} | {c['prompts']} | {c['acc_a']:.2f} % | {c['acc_b']:.2f} % | {c['diff_pt']:+.2f} "
                     f"[{c['diff_lo']:+.2f}, {c['diff_hi']:+.2f}] | {c['only_a']} | {c['only_b']} | "
                     f"{c['mcnemar_p']:.3g} | x{c['tpr_ratio']:.3f} [{c['ratio_lo']:.3f}, {c['ratio_hi']:.3f}] |")
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--a', required=True, help='grade file of arm A (the arm under test)')
    p.add_argument('--b', required=True, help='grade file of arm B (the reference)')
    p.add_argument('--name-a', default='A')
    p.add_argument('--name-b', default='B')
    p.add_argument('--draws', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--json')
    p.add_argument('--md')
    a = p.parse_args(argv)
    res = compare(a.a, a.b, a.draws, a.seed)
    res['name_a'], res['name_b'] = a.name_a, a.name_b
    t = table(res, a.name_a, a.name_b)
    print(f"{a.name_a} vs {a.name_b}: {res['paired_prompts']} paired prompts ({res['method']})")
    print(t)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + '\n')
    if a.md:
        Path(a.md).write_text(f"# {a.name_a} against {a.name_b} (paired full sets)\n\n"
                              f"A: `{a.a}`\n\nB: `{a.b}`\n\n{res['paired_prompts']} paired prompts; "
                              f"{res['method']}.\n\n{t}\n")
    return 0


if __name__ == '__main__':
    sys.exit(main())
