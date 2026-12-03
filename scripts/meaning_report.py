"""Meaning check of the D1 branches: join the judge scores with the graded outcomes (CPU only).

Inputs: results/meaning-check/pairs.jsonl (scripts/meaning_pairs.py), results/meaning-check/judge.jsonl
(scripts/meaning_judge.py, Qwen3-4B as judge), results/meaning-check/hand-labels-d1.json (100 rows labelled by hand).

Questions:
1. Does the judge agree with the hand labels? (AUC, accuracy at score 0)
2. Per gap tier: which share of the admissions keeps the meaning of the line?
3. Is a same-meaning admission safer or more valuable than a different-meaning one? Main comparison: tier 3
   (gap 4-8 nats, refused by delta-4) judged same, against tiers 0-2 (the delta-4 range), on the harm rate
   (strict correct -> branch wrong), the net change in correctness and value_k8 (tokens committed in the 8 rounds
   from the branch point, branch minus strict).
Weights: 1 / incl_prob (D1 sampled the branches per gap tier). Intervals: bootstrap over prompts, 1,000 resamples.

Output: results/meaning-check/report.json and report.md. Run: python scripts/meaning_report.py [--threshold 0]
"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

DIR = Path('results/meaning-check')


def auc(pos, neg):
    if not pos or not neg:
        return float('nan')
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def stats(rows):
    """Weighted outcome means of a list of rows."""
    w = [1 / r['incl_prob'] for r in rows]
    W = sum(w) or float('nan')
    sp = [(wi, r) for wi, r in zip(w, rows) if r['strict_pass'] == 1]
    sf = [(wi, r) for wi, r in zip(w, rows) if r['strict_pass'] == 0]
    harm = sum(wi for wi, r in sp if r['d_correct'] == -1) / (sum(wi for wi, _ in sp) or float('nan'))
    help_ = sum(wi for wi, r in sf if r['d_correct'] == 1) / (sum(wi for wi, _ in sf) or float('nan'))
    return dict(
        n=len(rows), harm_events=sum(r['d_correct'] == -1 for r in rows),
        help_events=sum(r['d_correct'] == 1 for r in rows),
        harm_rate=harm, help_rate=help_,
        net_d_correct_pts=100 * sum(wi * r['d_correct'] for wi, r in zip(w, rows)) / W,
        value_k8=sum(wi * r['value_k8'] for wi, r in zip(w, rows)) / W,
        d_rounds_total=sum(wi * r['d_rounds_total'] for wi, r in zip(w, rows)) / W,
        rejoin_16=sum(wi * r['rejoin_16'] for wi, r in zip(w, rows)) / W)


def boot_diff(a_rows, b_rows, keys, n=1000, seed=0):
    """Bootstrap over prompts of stats(a)[k] - stats(b)[k] for each key; 95 % intervals."""
    by = defaultdict(lambda: ([], []))
    for r in a_rows:
        by[r['prompt_id']][0].append(r)
    for r in b_rows:
        by[r['prompt_id']][1].append(r)
    pids = list(by)
    rng = random.Random(seed)
    out = defaultdict(list)
    for _ in range(n):
        a, b = [], []
        for p in (rng.choice(pids) for _ in pids):
            a += by[p][0]
            b += by[p][1]
        if a and b:
            sa, sb = stats(a), stats(b)
            for k in keys:
                out[k].append(sa[k] - sb[k])
    res = {}
    for k in keys:
        v = sorted(x for x in out[k] if x == x)
        res[k] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    return res


def compare(a, b, keys=('harm_rate', 'net_d_correct_pts', 'value_k8')):
    ci = boot_diff(a, b, keys)
    sa, sb = stats(a), stats(b)
    return {k: dict(value=sa[k] - sb[k], ci95=ci[k]) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threshold', type=float, default=0.0, help='judged same when score > threshold')
    ap.add_argument('--judge', default=str(DIR / 'judge.jsonl'))
    args = ap.parse_args()
    pairs = {(r['prompt_id'], r['cid']): r for r in map(json.loads, open(DIR / 'pairs.jsonl'))}
    score = {(r['prompt_id'], r['cid']): r['score'] for r in map(json.loads, open(args.judge))}
    rows = [dict(p, score=score[k], same=score[k] > args.threshold) for k, p in pairs.items() if k in score]
    rep = dict(threshold=args.threshold, rows=len(rows), rows_without_score=len(pairs) - len(rows))

    hand = json.loads((DIR / 'hand-labels-d1.json').read_text())['rows']
    hs = [(score[(h['prompt_id'], h['cid'])], h) for h in hand if (h['prompt_id'], h['cid']) in score]
    pos = [s for s, h in hs if h['label'] == 'same']
    neg = [s for s, h in hs if h['label'] == 'different']
    acc = sum((s > args.threshold) == (h['label'] == 'same') for s, h in hs) / max(1, len(hs))
    rep['judge_vs_hand'] = dict(n=len(hs), auc=auc(pos, neg), accuracy=acc,
                                hand_same=len(pos), judge_same=sum(s > args.threshold for s, _ in hs),
                                both_same=sum(s > args.threshold and h['label'] == 'same' for s, h in hs))

    rep['tiers'] = {}
    for t in range(4):
        R = [r for r in rows if r['tier'] == t]
        w = [1 / r['incl_prob'] for r in R]
        rep['tiers'][t] = dict(
            share_same=sum(wi for wi, r in zip(w, R) if r['same']) / sum(w),
            all=stats(R), same=stats([r for r in R if r['same']]), different=stats([r for r in R if not r['same']]))

    low = [r for r in rows if r['tier'] < 3]
    t3s = [r for r in rows if r['tier'] == 3 and r['same']]
    t3d = [r for r in rows if r['tier'] == 3 and not r['same']]
    rep['main'] = dict(
        tier3_same=stats(t3s), tier3_different=stats(t3d), delta4_range=stats(low),
        tier3_same_minus_delta4=compare(t3s, low),
        tier3_same_minus_tier3_different=compare(t3s, t3d),
        # safety signal: is a judged-different admission more harmful than a judged-same one (all tiers)?
        all_different_minus_same=compare([r for r in rows if not r['same']], [r for r in rows if r['same']]),
        delta4_range_different_minus_same=compare([r for r in low if not r['same']], [r for r in low if r['same']]))
    (DIR / 'report.json').write_text(json.dumps(rep, indent=1))

    L = ['# Meaning check of the D1 branches', '',
         f"Judge Qwen3-4B, judged same when score > {args.threshold}. Rows {len(rows)}.", '',
         f"Judge against 100 hand labels: AUC {rep['judge_vs_hand']['auc']:.3f}, accuracy "
         f"{rep['judge_vs_hand']['accuracy']:.2f} (hand same {len(pos)}, judge same "
         f"{rep['judge_vs_hand']['judge_same']}, both {rep['judge_vs_hand']['both_same']}).", '',
         '| Tier (gap nats) | Branches | Judged same | Harm rate same / different | Net d_correct pts same / different | value_k8 same / different |',
         '|---|---:|---:|---:|---:|---:|']
    names = ['0 (0-1)', '1 (1-2)', '2 (2-4)', '3 (4-8)']
    for t in range(4):
        T = rep['tiers'][t]
        L.append(f"| {names[t]} | {T['all']['n']} | {T['share_same']:.0%} | {T['same']['harm_rate']:.3f} / "
                 f"{T['different']['harm_rate']:.3f} | {T['same']['net_d_correct_pts']:+.2f} / "
                 f"{T['different']['net_d_correct_pts']:+.2f} | {T['same']['value_k8']:.2f} / "
                 f"{T['different']['value_k8']:.2f} |")
    L += ['', 'Main comparison (difference, 95 % bootstrap interval over prompts):', '']
    for name in ('tier3_same_minus_delta4', 'tier3_same_minus_tier3_different', 'all_different_minus_same',
                 'delta4_range_different_minus_same'):
        for k, v in rep['main'][name].items():
            L.append(f"- {name} {k}: {v['value']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    (DIR / 'report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
