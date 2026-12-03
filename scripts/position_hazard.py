"""Per-position miss rate (hazard) of the DFlash drafter, from saved 3090 full-set runs.

acceptance_lengths[i] = committed tokens of round i = accepted drafts + 1 (block 16, 15 drafts).
A round with length L < 16 means drafts 1..L-1 were accepted and draft L was rejected.
The last round of each output is dropped (EOS or cap can cut it).
Use: python scripts/position_hazard.py [--per-set] > results/position-hazard/summary.txt (CPU, about 10 s).
"""
import json, glob, sys
from collections import defaultdict

RUNS = {
    'original': 'results/vd-v1-3090-fullset/strict',
    'auf': 'results/stack-3090-fullset/auf-strict',
    'auf-delta4': 'results/stack-3090-fullset/auf-delta4',
}
B = 16


def load(run):
    per_set = defaultdict(list)
    for f in sorted(glob.glob(f'{run}/*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            L = r['acceptance_lengths']
            per_set[r['dataset']].append(L)
    return per_set


def hazard(rounds):
    # rounds: list of lengths (1..16)
    reach = [0] * (B + 1)   # reach[k] = rounds that got to draft position k (k=1..15)
    miss = [0] * (B + 1)
    for L in rounds:
        for k in range(1, min(L, B - 1) + 1):
            reach[k] += 1
        if L < B:
            miss[L] += 1
    h = [None] + [miss[k] / reach[k] if reach[k] else 0.0 for k in range(1, B)]
    return h, reach, miss


def tau_from(h):
    s, tau = 1.0, 1.0
    for k in range(1, B):
        s *= (1 - h[k])
        tau += s
    return tau


def gain_cut(h, positions, frac):
    h2 = list(h)
    for k in positions:
        h2[k] = h[k] * (1 - frac)
    return tau_from(h2)


def uniform_cut_for(h, target):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if gain_cut(h, range(1, B), mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def report(name, rounds):
    h, reach, miss = hazard(rounds)
    n = len(rounds)
    t_meas = sum(rounds) / n
    t_mod = tau_from(h)
    print(f'\n== {name}: {n} rounds, measured tau {t_meas:.3f}, hazard-model tau {t_mod:.3f}')
    full = sum(1 for L in rounds if L == B) / n
    print(f'   rounds with all 15 drafts kept: {full:.1%}')
    print('   pos  reach%  miss-rate  share-of-all-misses  tau-gain-if-misses-here-cut-50%')
    tot_miss = sum(miss[1:B])
    for k in range(1, B):
        g = gain_cut(h, [k], 0.5) - t_mod
        print(f'   {k:3d}  {reach[k]/n:6.1%}  {h[k]:8.3f}   {miss[k]/tot_miss:8.1%}            +{g:.3f}')
    for pos in ([5, 6, 7], [1, 2, 3], [4, 5, 6, 7, 8]):
        share = sum(miss[k] for k in pos) / tot_miss
        print(f'   positions {pos}: {share:.1%} of misses; cut 30% -> +{gain_cut(h,pos,.3)-t_mod:.3f}, '
              f'cut 50% -> +{gain_cut(h,pos,.5)-t_mod:.3f}, perfect -> +{gain_cut(h,pos,1.)-t_mod:.3f}')
    f = uniform_cut_for(h, t_mod + 1)
    print(f'   +1 tau with an equal cut at every position needs {f:.1%} of all misses removed')
    return h


if __name__ == '__main__':
    for rname, path in RUNS.items():
        ps = load(path)
        pooled = []
        for s, outs in sorted(ps.items()):
            rs = [L for out in outs for L in out[:-1]]
            pooled += rs
            if '--per-set' in sys.argv:
                report(f'{rname} / {s}', rs)
        report(f'{rname} / pooled 4 sets', pooled)
