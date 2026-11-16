"""vd-v1 stage D0: the value of an admission, by gap tier, from the block caches (CPU only).

Each cached block (``block_replay.py`` pass 1) stores the draft tokens, the
original target's argmax at every block position (conditioned on the draft
prefix, as the verification pass computes it) and the log-probability gap of
every draft token. So for the first mismatch of a block we know its gap tier
and ``omega``: how many draft tokens after it the target already verified.
Admitting the mismatch commits ``1 + omega`` tokens in that round.

This is a one-step measurement on the original target's path, like block
replay: the real decoder diverges after the first admission. It answers two
design questions before any GPU time: which gap tiers and which ``k_min``
give tokens per admission, and what each fixed rule would cost in admissions
per 100 committed tokens.
"""
import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import common
import admission as A
from block_replay import TIER_NAMES, tier_of

OMEGA_BINS = (('0', 0, 0), ('1', 1, 1), ('2', 2, 2), ('3-5', 3, 5), ('6+', 6, 10 ** 9))


def omega_bin(k):
    for name, lo, hi in OMEGA_BINS:
        if lo <= k <= hi:
            return name
    return OMEGA_BINS[-1][0]


def rule_set():
    rules = [A.AdmissionConfig.strict()]
    for delta in (0.5, 1.0, 2.0, 4.0):
        for k_min in (0, 1, 2, 3):
            for per_block in (1, 2):
                c = A.AdmissionConfig.delta(delta, k_min=k_min, per_block=per_block)
                c.name = f'delta-{delta:g}-k{k_min}-m{per_block}'
                rules.append(c)
    for delta in (1.0, 2.0, 4.0):
        c = A.AdmissionConfig.delta(delta, k_min=1, per_block=2, ledger=True)
        c.name = f'delta-{delta:g}-k1-m2-ledger'
        rules.append(c)
    return rules


def block_arrays(b):
    m = b['available']
    exact = [d == a for d, a in zip(b['drafts'][:m], b['orig_argmax'][:m])]
    return exact, list(b['orig_gap'][:m]), m


def first_mismatch_stats(cache):
    """Per group: for every block's first mismatch, the gap tier and omega."""
    rows = []
    for pr in cache['prompts']:
        for b in pr['blocks']:
            exact, gap, m = block_arrays(b)
            if m == 0:
                continue
            t = 0
            while t < m and exact[t]:
                t += 1
            if t >= m:
                rows.append(dict(group=pr['group'], tier=None, omega=None, t=None, gap=None))
                continue
            rows.append(dict(group=pr['group'], tier=tier_of(gap[t]), omega=A.verified_suffix(exact, t, m), t=t,
                             gap=float(gap[t])))
    return rows


def omega_table(rows):
    groups = sorted({r['group'] for r in rows}) + ['all']
    out = {}
    for g in groups:
        rs = [r for r in rows if (g == 'all' or r['group'] == g)]
        blocks = len(rs)
        full = sum(1 for r in rs if r['tier'] is None)
        mism = [r for r in rs if r['tier'] is not None]
        per_tier = {}
        for tier in TIER_NAMES:
            xs = [r['omega'] for r in mism if r['tier'] == tier]
            if not xs:
                per_tier[tier] = dict(count=0)
                continue
            per_tier[tier] = dict(
                count=len(xs), share_of_mismatches=len(xs) / len(mism),
                mean_omega=statistics.fmean(xs), median_omega=statistics.median(xs),
                mean_unlocked=1 + statistics.fmean(xs),
                omega_ge={k: sum(1 for x in xs if x >= k) / len(xs) for k in (1, 2, 3)},
                omega_hist={name: sum(1 for x in xs if omega_bin(x) == name) for name, _, _ in OMEGA_BINS})
        out[g] = dict(blocks=blocks, fully_accepted_blocks=full, first_mismatches=len(mism), by_tier=per_tier)
    return out


def apply_rules(cache, rules, p_argmax):
    """Per rule and group: one-step tokens per round, admissions per 100 committed tokens, nominal KL-equivalent."""
    groups = sorted({pr['group'] for pr in cache['prompts']}) + ['all']
    acc = {r.name: defaultdict(lambda: dict(blocks=0, accepted=0, strict=0, admissions=0, blocks_with=0, kl=0.0,
                                               omega_sum=0, by_tier=defaultdict(int))) for r in rules}
    for pr in cache['prompts']:
        ledgers = {r.name: A.Ledger(r) for r in rules}
        for b in pr['blocks']:
            exact, gap, m = block_arrays(b)
            if m == 0:
                continue
            for r in rules:
                w = A.walk_block(exact, gap, r, ledger=ledgers[r.name])
                ledgers[r.name].commit(w['accepted'] + 1, len(w['admissions']))
                for g in (pr['group'], 'all'):
                    s = acc[r.name][g]
                    s['blocks'] += 1
                    s['accepted'] += w['accepted']
                    s['strict'] += w['strict_accepted']
                    s['admissions'] += len(w['admissions'])
                    s['blocks_with'] += int(bool(w['admissions']))
                    for a in w['admissions']:
                        s['kl'] += A.min_flip_kl(p_argmax, a['gap'])
                        s['omega_sum'] += a['omega']
                        s['by_tier'][tier_of(a['gap'])] += 1
    out = {}
    for r in rules:
        out[r.name] = dict(config=r.to_dict(), groups={})
        for g in groups:
            s = acc[r.name][g]
            n = max(s['blocks'], 1)
            committed = s['accepted'] + s['blocks']
            strict_committed = s['strict'] + s['blocks']
            out[r.name]['groups'][g] = dict(
                blocks=s['blocks'], tokens_per_round=committed / n, tokens_per_round_strict=strict_committed / n,
                ratio=committed / max(strict_committed, 1),
                admissions=s['admissions'], admissions_per_100=100.0 * s['admissions'] / max(committed, 1),
                blocks_with_admission=s['blocks_with'] / n,
                mean_omega=(s['omega_sum'] / s['admissions']) if s['admissions'] else None,
                kl_eq_per_token_nominal=s['kl'] / max(committed, 1),
                admissions_by_tier=dict(s['by_tier']))
    return out


def markdown(name, omega, rules_out):
    lines = [f'### Cache `{name}`', '',
             'First mismatch per block: share by gap tier, mean omega (verified draft tokens after it), '
             'share with omega >= 1 / 2 / 3, tokens unlocked by one admission (1 + omega).', '',
             '| Group | Tier | First mismatches | Share | Mean omega | omega>=1 | omega>=2 | omega>=3 | Unlocked |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g, s in omega.items():
        for tier in TIER_NAMES:
            t = s['by_tier'][tier]
            if not t['count']:
                continue
            lines.append(f"| {g} | {tier} | {t['count']} | {100 * t['share_of_mismatches']:.1f}% | {t['mean_omega']:.2f} | "
                         f"{100 * t['omega_ge'][1]:.0f}% | {100 * t['omega_ge'][2]:.0f}% | {100 * t['omega_ge'][3]:.0f}% | "
                         f"{t['mean_unlocked']:.2f} |")
    lines += ['', 'One-step rules on the cached blocks (the decoder diverges after the first admission, so this is the '
              'first-round effect, as in block replay). Nominal KL uses p(argmax) = 0.6; the online run measures it exactly.', '',
              '| Rule | Group | Tok/round strict -> rule | Ratio | Admissions per 100 | Blocks with admission | Mean omega | Nominal KL-eq |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for rn, r in rules_out.items():
        if rn == 'strict':
            continue
        for g, s in r['groups'].items():
            if g != 'all' and not rn.endswith('-k1-m2') and not rn.endswith('-k0-m1'):
                continue
            mo = f"{s['mean_omega']:.2f}" if s['mean_omega'] is not None else '-'
            lines.append(f"| {rn} | {g} | {s['tokens_per_round_strict']:.3f} -> {s['tokens_per_round']:.3f} | {s['ratio']:.3f} | "
                         f"{s['admissions_per_100']:.2f} | {100 * s['blocks_with_admission']:.1f}% | {mo} | {s['kl_eq_per_token_nominal']:.4f} |")
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--caches', nargs='+', default=['results/levers-v1/block-replay/cache-dflash-32.json',
                                                   'results/levers-v1/block-replay/cache-dev-x.json'])
    p.add_argument('--output-dir', default='results/vd-v1')
    p.add_argument('--p-argmax', type=float, default=0.6, help='nominal p(argmax) for the KL-equivalent')
    a = p.parse_args()
    out_dir = common.ROOT / a.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rules = rule_set()
    result = dict(settings=vars(a), rules=[r.to_dict() for r in rules], caches={})
    md = ['# vd-v1 stage D0: omega by gap tier and one-step rules on the block caches', '',
          f'Generated {time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())} by `scripts/d0_omega.py` (CPU only).', '']
    for c in a.caches:
        cache = json.loads((common.ROOT / c).read_text())
        name = Path(c).stem
        rows = first_mismatch_stats(cache)
        omega = omega_table(rows)
        rules_out = apply_rules(cache, rules, a.p_argmax)
        result['caches'][name] = dict(path=str(c), blocks=cache.get('blocks'), prompts=len(cache['prompts']),
                                      omega=omega, rules=rules_out)
        md.append(markdown(name, omega, rules_out))
        md.append('')
        print(f'{name}: {len(cache["prompts"])} prompts, {sum(len(pr["blocks"]) for pr in cache["prompts"])} blocks', flush=True)
    result['elapsed_seconds'] = time.time() - started
    common.write_json(out_dir / 'd0-omega.json', result)
    (out_dir / 'd0-omega.md').write_text('\n'.join(md))
    print(f'wrote {out_dir / "d0-omega.json"} and d0-omega.md in {result["elapsed_seconds"]:.1f}s')


if __name__ == '__main__':
    main()
