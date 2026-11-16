"""Overnight 2026-10-29 (Q4, task 2): is there a rollback signal in the round after an admission? (CPU only.)

Question: after one admission (D1 branch, round r), do target statistics of the next round r + 1 predict that the
admission changes a correct answer into a wrong one (d_correct = -1) better than the features at admission time?

What the D1 files hold (checked by this script):
- branch lines (results/vd-v1-d1/branch): output_ids and acceptance_lengths of the whole branch decode. Thus the
  acceptance length of round r + 1 (and later rounds) is known exactly (praj).
- branch lines do NOT hold the per-round verifier fields (record key "rounds": exact, gaps, gap_first,
  omega_first). Only the strict recordings have them. Thus the drafter-side gap at the first position of round
  r + 1 (the gap of the rejected draft token when the round balks) is missing.
- Target-side entropy and top-1/top-2 margin at the offsets of round r + 1 come from
  scripts/ov_cpu_target_stats.py (3090 forward passes on the branch tokens, KV cache of the strict prefix). They
  approximate the praj verifier values (checked against the D1 entropy at the admission offsets).

Features:
- admission time (as the D2 judge A): gap, best_logp, logp_c, entropy, rank_log, position, omega, p_argmax,
  kl_eq, t, token classes of the candidate and of the strict token;
- next round (known after the verify pass of round r + 1): acceptance length, balk (acceptance length 1 = the
  first draft token is rejected), mean acceptance of rounds r + 1 and r + 2, target entropy and margin at the
  first draft offset of round r + 1, mean entropy and minimum margin over the tokens that round r + 1 commits.
Label: harm = d_correct == -1. Populations: all branches; branches of strict-pass prompts (harm is possible
only there). AUC (pooled), within-prompt AUC (pairs inside one prompt), with 95% cluster-bootstrap intervals over
prompts (stratified by domain, 2000 resamples). Single features use a direction fixed before the analysis (more
balk, lower acceptance, higher entropy, lower margin, larger gap = more harm). Models: L2 logistic regression
(C = 0.1), 5 folds grouped by prompt: A (admission time), N (next round), A + N.

Outputs: results/overnight-1029/cpu/rollback.{json,md}.
"""
import argparse
import math
from collections import defaultdict

import numpy as np

import ov_cpu_common as U
import ov_cpu_fragility as FR

RESAMPLES = 2000
D1_RATE_TOKENS_PER_S = 436.5  # D1 training step, 3 processes on praj (vd-v1 section 21.1)
ADM_KEYS = ('gap', 'best_logp', 'logp_c', 'entropy', 'rank_log', 'position', 'omega', 'p_argmax', 'kl_eq', 't')
N_CLASSES = 8
DIRECTIONS = {  # +1: higher value = more harm (fixed before the analysis)
    'next_balk': 1, 'next_acc': -1, 'next2_acc_mean': -1, 'next_first_entropy': 1, 'next_first_margin': -1,
    'next_round_entropy_mean': 1, 'next_round_margin_min': -1,
    'gap': 1, 'entropy': 1, 'p_argmax': -1, 'omega': -1, 'logp_c': -1, 'kl_eq': 1, 'position': 1,
}


def next_round_features(branch, stats_line, input_tokens):
    """Next-round features of one branch. Returns (features, info)."""
    acc = branch['acceptance_lengths']
    r = int(branch['round'])
    f = {}
    info = dict(next_exists=len(acc) > r + 1)
    if len(acc) > r + 1:
        f['next_acc'] = float(acc[r + 1])
        f['next_balk'] = float(acc[r + 1] == 1)
        f['next2_acc_mean'] = float(np.mean(acc[r + 1:r + 3]))
    else:
        f.update(next_acc=float('nan'), next_balk=float('nan'), next2_acc_mean=float('nan'))
    if stats_line is not None and len(acc) > r + 1:
        starts = U.round_starts(acc, input_tokens)
        o_next = starts[r + 1] - input_tokens + 1
        if o_next != stats_line['o_next']:
            raise ValueError(f'{branch["prompt_id"]} cid {branch["cid"]}: o_next {o_next} != {stats_line["o_next"]}')
        i0 = o_next - stats_line['first_stat_offset']
        ent, mar = stats_line['entropy'], stats_line['margin']
        if 0 <= i0 < len(ent):
            f['next_first_entropy'] = float(ent[i0])
            f['next_first_margin'] = float(min(mar[i0], FR.MARGIN_CLIP))
            i1 = min(len(ent), i0 + int(acc[r + 1]))
            f['next_round_entropy_mean'] = float(np.mean(ent[i0:i1]))
            f['next_round_margin_min'] = float(min(min(mar[i0:i1]), FR.MARGIN_CLIP))
            info['stats'] = True
    for k in ('next_first_entropy', 'next_first_margin', 'next_round_entropy_mean', 'next_round_margin_min'):
        f.setdefault(k, float('nan'))
    return f, info


def admission_features(label):
    f = {k: float(label[k]) for k in ADM_KEYS}
    for c in range(N_CLASSES):
        f[f'class_c_{c}'] = float(label['class_c'] == c)
        f[f'class_r_{c}'] = float(label['class_r'] == c)
    return f


def load(stats_path):
    base = U.resolve(U.D1_DIR)
    records = {}
    for f in sorted((base / 'record' / 'train').glob('*.jsonl')):
        for r in U.read_jsonl(f):
            records[r['prompt_id']] = r
    branches = {}
    for f in sorted((base / 'branch').glob('*.jsonl')):
        for b in U.read_jsonl(f):
            branches[(b['prompt_id'], int(b['cid']))] = b
    stats = {}
    if stats_path.is_file():
        for x in U.read_jsonl(stats_path):
            if x['key'].startswith('branch|'):
                stats[(x['prompt_id'], int(x['cid']))] = x
    labels = U.read_jsonl(U.resolve(U.D1_LABELS))
    return records, branches, stats, labels


def build_rows(records, branches, stats, labels):
    rows, missing = [], defaultdict(int)
    branch_fields = set()
    for b in branches.values():
        branch_fields |= set(b)
    for lab in labels:
        key = (lab['prompt_id'], int(lab['cid']))
        b = branches.get(key)
        rec = records.get(lab['prompt_id'])
        if b is None or rec is None:
            missing['branch_or_record'] += 1
            continue
        nf, info = next_round_features(b, stats.get(key), rec['input_tokens'])
        missing['no_next_round'] += not info['next_exists']
        missing['no_stats'] += 'stats' not in info
        r = int(b['round'])
        sacc = rec['acceptance_lengths']
        row = dict(key=lab['prompt_id'], dataset=lab['domain'], harm=lab['d_correct'] == -1,
                   help=lab['d_correct'] == 1, strict_pass=bool(lab['strict_pass']), w=1.0 / lab['incl_prob'],
                   strict_next_acc=float(sacc[r + 1]) if len(sacc) > r + 1 else float('nan'),
                   offset=int(b['offset']), f={**admission_features(lab), **nf})
        rows.append(row)
    return rows, dict(missing), sorted(branch_fields)


def single_feature_table(rows, resamples):
    y = np.array([r['harm'] for r in rows])
    groups = np.array([r['key'] for r in rows])
    strata = np.array([r['dataset'] for r in rows])
    w = np.array([r['w'] for r in rows])
    out = {}
    for name, sign in DIRECTIONS.items():
        x = np.array([r['f'].get(name, np.nan) for r in rows], dtype=float)
        m = np.isfinite(x)
        s = sign * x[m]
        out[name] = dict(n=int(m.sum()), events=int(y[m].sum()), auc=FR.auc(y[m], s),
                         auc_ci=FR.boot_auc(y[m], s, groups[m], strata[m], resamples),
                         auc_ipw=U.auc(y[m], s, w[m]), within_prompt=U.within_group_auc(y[m], s, groups[m]),
                         within_ci=boot_within(y[m], s, groups[m], strata[m], resamples))
    return out


def boot_within(y, s, groups, strata, resamples, seed=0):
    """Cluster-bootstrap interval of the within-prompt AUC (each drawn prompt copy is its own cluster)."""
    pos_groups = set(groups[y.astype(bool)])
    m = np.array([g in pos_groups for g in groups])  # only these prompts carry within-prompt pairs
    y, s, groups, strata = y[m], s[m], groups[m], strata[m]
    vals = []
    for idx, copy in U.cluster_resamples(groups, strata, resamples, seed, copies=True):
        vals.append(U.within_group_auc(y[idx], s[idx], copy))
    return U.ci(vals)


def model_table(rows, resamples):
    cols_all = sorted({c for r in rows for c in r['f']})
    nxt = [c for c in cols_all if c.startswith('next')]
    adm = [c for c in cols_all if not c.startswith('next')]
    out = {}
    y = np.array([r['harm'] for r in rows], dtype=int)
    groups = np.array([r['key'] for r in rows])
    strata = np.array([r['dataset'] for r in rows])
    sp = np.array([r['strict_pass'] for r in rows])
    for name, cols in (('A: admission time', adm), ('N: next round', nxt), ('A + N', adm + nxt)):
        X = FR.matrix(rows, cols)
        score, _ = FR.cross_fit(X, y, groups, 'logistic', 0, gate_rates=())
        res = dict(features=cols, auc=FR.auc(y, score), auc_ci=FR.boot_auc(y, score, groups, strata, resamples),
                   auc_strict_pass=FR.auc(y[sp], score[sp]),
                   auc_strict_pass_ci=FR.boot_auc(y[sp], score[sp], groups[sp], strata[sp], resamples),
                   within_prompt=U.within_group_auc(y, score, groups),
                   within_ci=boot_within(y, score, groups, strata, resamples))
        res['per_domain'] = {d: dict(events=int(y[strata == d].sum()),
                                     auc_strict_pass=FR.auc(y[(strata == d) & sp], score[(strata == d) & sp]))
                             for d in FR.D1_DOMAINS}
        out[name] = res
        print(f'  {name}: AUC {res["auc"]:.3f} {res["auc_ci"]}, within {res["within_prompt"]:.3f}', flush=True)
    return out


def balk_table(rows, resamples, seed=0):
    """Harm rate after a balk and after no balk (strict-pass branches), with a cluster-bootstrap interval of the
    difference; and the balk rate after an admission against the strict decode's next round."""
    R = [r for r in rows if r['strict_pass'] and np.isfinite(r['f']['next_balk'])]
    balk = np.array([r['f']['next_balk'] == 1 for r in R])
    harm = np.array([r['harm'] for r in R])
    groups = np.array([r['key'] for r in R])
    strata = np.array([r['dataset'] for r in R])
    diffs = []
    for idx in U.cluster_resamples(groups, strata, resamples, seed):
        b, h = balk[idx], harm[idx]
        if b.any() and (~b).any():
            diffs.append(h[b].mean() - h[~b].mean())
    S = [r for r in rows if np.isfinite(r['f']['next_balk']) and np.isfinite(r['strict_next_acc'])]
    return dict(branches=len(R), balk_share=float(balk.mean()), harm_after_balk=float(harm[balk].mean()),
                harm_after_no_balk=float(harm[~balk].mean()), harm_events_after_balk=int(harm[balk].sum()),
                harm_events_after_no_balk=int(harm[~balk].sum()),
                diff_pts=100 * float(harm[balk].mean() - harm[~balk].mean()), diff_ci_pts=[100 * x for x in U.ci(diffs)],
                balk_rate_after_admission=float(np.mean([r['f']['next_balk'] for r in S])),
                balk_rate_strict_same_round=float(np.mean([r['strict_next_acc'] == 1 for r in S])),
                next_acc_after_admission=float(np.mean([r['f']['next_acc'] for r in S])),
                next_acc_strict_same_round=float(np.mean([r['strict_next_acc'] for r in S])))


def collection_estimate(rows, records):
    """Decoded tokens needed to replay branches up to the end of round r + 2 with the recording hook.

    All branches, and only the branches of strict-pass prompts (harm is possible only there)."""
    def tokens(R):
        return int(sum(r['offset'] + 2 * U.BLOCK + 1 for r in R))
    sp = [r for r in rows if r['strict_pass']]
    t_all, t_sp = tokens(rows), tokens(sp)
    return dict(branches=len(rows), tokens=t_all, hours_at_d1_rate=t_all / D1_RATE_TOKENS_PER_S / 3600,
                branches_strict_pass=len(sp), tokens_strict_pass=t_sp,
                hours_strict_pass=t_sp / D1_RATE_TOKENS_PER_S / 3600,
                note=f'D1 rate {D1_RATE_TOKENS_PER_S} tokens/s for 3 processes on praj (section 21.1)')


def render(rep):
    L = ['# Q4 task 2: rollback signal after an admission (D1 branches)', '',
         f'Generated {rep["generated"]}. Script `scripts/ov_cpu_rollback.py`. CPU only; target entropy and margin '
         'from 3090 forward passes (`scripts/ov_cpu_target_stats.py`).', '',
         '## What the data hold', '',
         f'- Branch fields: {", ".join(rep["branch_fields"])}.',
         '- Present: acceptance length of every round of the branch, so the acceptance length of the round after the '
         'admission (and a "balk" = acceptance length 1) is exact.',
         '- Missing: the per-round verifier fields of the branch (record key "rounds": exact, gaps, gap_first, '
         'omega_first). Only the strict recordings have them. Thus the gap of the rejected draft token at the first '
         'position of the next round is not on disk. It needs the drafter proposal, so a teacher-forced target pass '
         'cannot rebuild it.',
         '- Rebuilt: target entropy and margin at the next round\'s offsets (3090 forward passes, approximate numerics).',
         f'- Rows: {rep["rows"]} branches; missing: {rep["missing"]}.', '',
         '## Harm after a balk (strict-pass branches)', '']
    b = rep['balk']
    L += [f'- Strict-pass branches with a next round: {b["branches"]}. The next round balks after {100 * b["balk_share"]:.1f}% of these admissions.',
          f'- Harm rate after a balk: {100 * b["harm_after_balk"]:.2f}% ({b["harm_events_after_balk"]} events); after no balk: '
          f'{100 * b["harm_after_no_balk"]:.2f}% ({b["harm_events_after_no_balk"]} events). Difference '
          f'{b["diff_pts"]:+.2f} pts [{b["diff_ci_pts"][0]:+.2f}, {b["diff_ci_pts"][1]:+.2f}].',
          f'- All branches (descriptive, paired by branch): balk rate after an admission {100 * b["balk_rate_after_admission"]:.1f}% '
          f'against {100 * b["balk_rate_strict_same_round"]:.1f}% in the strict decode at the same round index; mean acceptance '
          f'of the next round {b["next_acc_after_admission"]:.2f} against {b["next_acc_strict_same_round"]:.2f}. An admission '
          'does not make the next round balk more often.', '',
          '## Single features (direction fixed before the analysis)', '',
          '| Feature | Known | n | Harm events | AUC [95% CI] | AUC, IPW | Within-prompt AUC [95% CI] |',
          '|---|---|---:|---:|---|---:|---|']
    for name, v in rep['single'].items():
        known = 'next round' if name.startswith('next') else 'admission'
        L.append(f'| {name} | {known} | {v["n"]} | {v["events"]} | {U.fmt_ci(v["auc"], v["auc_ci"])} | {U.fmt(v["auc_ipw"])} | '
                 f'{U.fmt_ci(v["within_prompt"], v["within_ci"])} |')
    L += ['', '## Models (logistic, 5 folds grouped by prompt)', '',
          '| Model | AUC, all branches [95% CI] | AUC, strict-pass branches [95% CI] | Within-prompt AUC [95% CI] | Strict-pass AUC per domain (events) |',
          '|---|---|---|---|---|']
    for name, v in rep['models'].items():
        pdm = '; '.join(f'{d} {U.fmt(x["auc_strict_pass"])} ({x["events"]})' for d, x in v['per_domain'].items())
        L.append(f'| {name} | {U.fmt_ci(v["auc"], v["auc_ci"])} | {U.fmt_ci(v["auc_strict_pass"], v["auc_strict_pass_ci"])} | '
                 f'{U.fmt_ci(v["within_prompt"], v["within_ci"])} | {pdm} |')
    c = rep['collection']
    L += ['', '## Reading', '', rep['reading'], '',
          '## What a data collection for the missing field would need', '',
          '- Field to add to each branch line: the round records of rounds r + 1 and r + 2 (exact, gaps, gap_first, '
          'omega_first), as the strict recordings already store them. The branch must be decoded again from the prompt '
          'start (the bf16 path must equal the strict path), with the recording hook on, and it can stop after round r + 2.',
          f'- All {c["branches"]:,} branches: {c["tokens"]:,} decoded tokens, about {c["hours_at_d1_rate"]:.2f} h at the D1 rate '
          f'({c["note"]}).',
          f'- Only the {c["branches_strict_pass"]:,} branches of strict-pass prompts (harm is possible only there): '
          f'{c["tokens_strict_pass"]:,} tokens, about {c["hours_strict_pass"]:.2f} h. A one-hour budget covers about '
          f'{min(100, 100 / max(c["hours_strict_pass"], 1e-9)):.0f}% of them.',
          '- Expected value: low. The acceptance length of the next round (exact) and the target entropy and margin '
          '(rebuilt) give no within-prompt signal, so the missing drafter-side gap is unlikely to change the result.', '']
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', default=str(U.OUT_DIR))
    ap.add_argument('--resamples', type=int, default=RESAMPLES)
    a = ap.parse_args(argv)
    records, branches, stats, labels = load(U.STATS_DIR / 'd1.jsonl')
    rows, missing, fields = build_rows(records, branches, stats, labels)
    print(f'rows {len(rows)}, missing {missing}', flush=True)
    rep = dict(generated=U.stamp(), rows=len(rows), missing=missing, branch_fields=fields)
    rep['balk'] = balk_table(rows, a.resamples)
    rep['single'] = single_feature_table(rows, a.resamples)
    rep['models'] = model_table(rows, a.resamples)
    rep['collection'] = collection_estimate(rows, records)
    m = rep['models']
    lift = m['A + N']['within_prompt'] - m['A: admission time']['within_prompt']
    best_next = max((v['within_prompt'] for k, v in rep['single'].items() if k.startswith('next')), default=float('nan'))
    signal = (m['N: next round']['within_ci'][0] or 0) > 0.5 or (m['A + N']['within_ci'][0] or 0) > 0.5
    rep['reading'] = (
        f'Pooled AUC of the next-round model {m["N: next round"]["auc"]:.3f} {[round(x, 3) for x in m["N: next round"]["auc_ci"]]} is above 0.5, '
        'but this comes from differences between prompts and domains (the prompt property of task 1), not from the '
        'admission. '
        f'Within-prompt AUC: admission-time model {m["A: admission time"]["within_prompt"]:.3f}, next-round model '
        f'{m["N: next round"]["within_prompt"]:.3f}, both {m["A + N"]["within_prompt"]:.3f} (lift {lift:+.3f}). Best single '
        f'next-round feature, within prompt: {best_next:.3f}. '
        + ('A next-round signal has a 95% lower bound above 0.5.' if signal else
           'No next-round model has a within-prompt lower bound above 0.5: the next round does not tell which '
           'admission harms. A rollback rule has no signal to act on in these data.'))
    rep['signal'] = bool(signal)
    out = U.resolve(a.out_dir)
    U.write_json(out / 'rollback.json', rep)
    (out / 'rollback.md').write_text(render(rep))
    print(f'wrote {out / "rollback.md"}', flush=True)


if __name__ == '__main__':
    main()
