"""Paired-evaluation ratios with bootstrap intervals over prompts.

For each paired-eval JSON (scripts/eval_levers.py --adapter ...), report per
domain: tokens per round ratio, replay ratio, speculative throughput ratio,
the autoregressive control ratio (adapted/reference AR tokens per second, which
is 1.0 when the two passes saw the same GPU conditions), correctness and
output agreement. Intervals are percentile bootstraps over prompts (paired:
each resample draws prompts and recomputes both sides).
"""
import argparse
import json
import random
import statistics

import common


def ratio_of_means(rs, key, ref_key):
    return statistics.fmean(r[key] for r in rs) / statistics.fmean(r[ref_key] for r in rs)


def throughput_ratio(rs, tok, sec, ref_tok, ref_sec):
    return (sum(r[tok] for r in rs) / sum(r[sec] for r in rs)) / (sum(r[ref_tok] for r in rs) / sum(r[ref_sec] for r in rs))


def boot(rs, fn, n=2000, seed=17):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [rs[rng.randrange(len(rs))] for _ in rs]
        try:
            vals.append(fn(sample))
        except ZeroDivisionError:
            continue
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def fmt(x, lo, hi):
    return f'{x:.3f} ({lo:.2f}-{hi:.2f})'


def analyze(path):
    ev = json.loads((common.ROOT / path).read_text())
    records = [r for r in ev['records'] if 'ref_tokens_per_round' in r]
    domains = sorted({r['domain'] for r in records}) + ['all']
    lines = [f'### {path}', '', f"Adapter: `{ev.get('adapter')}`; timing repeats: {ev['settings'].get('timing_repeats')}; GPU tenants at end: {ev.get('gpu_tenants_at_end')}", '',
             '| Domain | n | Tok/round ratio (95%) | Replay ratio (95%) | Spec speed ratio (95%) | AR control ratio (95%) | Spec tok/s ref -> adapted | Correct ref -> adapted | Regressions | Identical outputs |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    out = {}
    for d in domains:
        rs = [r for r in records if d == 'all' or r['domain'] == d]
        if not rs:
            continue
        tpr = ratio_of_means(rs, 'tokens_per_round', 'ref_tokens_per_round')
        tpr_ci = boot(rs, lambda s: ratio_of_means(s, 'tokens_per_round', 'ref_tokens_per_round'))
        rep = ratio_of_means(rs, 'replay_tokens_per_round', 'ref_replay_tokens_per_round')
        rep_ci = boot(rs, lambda s: ratio_of_means(s, 'replay_tokens_per_round', 'ref_replay_tokens_per_round'))
        spd = throughput_ratio(rs, 'spec_tokens', 'spec_seconds', 'ref_spec_tokens', 'ref_spec_seconds')
        spd_ci = boot(rs, lambda s: throughput_ratio(s, 'spec_tokens', 'spec_seconds', 'ref_spec_tokens', 'ref_spec_seconds'))
        ar = throughput_ratio(rs, 'ar_tokens', 'ar_seconds', 'ref_ar_tokens', 'ref_ar_seconds')
        ar_ci = boot(rs, lambda s: throughput_ratio(s, 'ar_tokens', 'ar_seconds', 'ref_ar_tokens', 'ref_ar_seconds'))
        ref_tps = sum(r['ref_spec_tokens'] for r in rs) / sum(r['ref_spec_seconds'] for r in rs)
        tps = sum(r['spec_tokens'] for r in rs) / sum(r['spec_seconds'] for r in rs)
        checked = [r for r in rs if r['correct'] is not None]
        correct = sum(1 for r in checked if r['correct']); ref_correct = sum(1 for r in checked if r['ref_correct'])
        regress = sum(1 for r in checked if r['ref_correct'] and not r['correct'])
        ident = sum(1 for r in rs if r['output_identical'])
        lines.append(f"| {d} | {len(rs)} | {fmt(tpr, *tpr_ci)} | {fmt(rep, *rep_ci)} | {fmt(spd, *spd_ci)} | {fmt(ar, *ar_ci)} | {ref_tps:.1f} -> {tps:.1f} | {ref_correct} -> {correct} /{len(checked)} | {regress} | {ident}/{len(rs)} |")
        out[d] = dict(prompts=len(rs), tokens_per_round_ratio=tpr, tokens_per_round_ci=tpr_ci, replay_ratio=rep, replay_ci=rep_ci,
                      spec_speed_ratio=spd, spec_speed_ci=spd_ci, ar_control_ratio=ar, ar_control_ci=ar_ci,
                      ref_spec_tokens_per_second=ref_tps, spec_tokens_per_second=tps, correct=correct, ref_correct=ref_correct,
                      checked=len(checked), regressions=regress, outputs_identical=ident)
    if ev.get('drift'):
        a = ev['drift']['all']
        lines += ['', f"Drift (all contexts): mean KL {a['mean_kl']:.4f}, top-10% KL {a['tail_kl']:.4f}, argmax flips {a['argmax_flip_rate']:.2%}"]
    return '\n'.join(lines) + '\n', out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('paths', nargs='+')
    p.add_argument('--json', help='Write the computed ratios here')
    a = p.parse_args()
    text, results = '', {}
    for path in a.paths:
        t, r = analyze(path)
        text += t + '\n'
        results[path] = r
    print(text)
    if a.json:
        common.write_json(common.ROOT / a.json, results)


if __name__ == '__main__':
    main()
