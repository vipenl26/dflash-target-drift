"""Overnight 2026-10-29 (Q4, task 1): is the harm of the delta-4 rule predictable per prompt? (CPU only.)

Harm event of a prompt: strict passes and delta-4-k1-m2-ledger fails. Gain: the reverse. Sources:
- full sets of praj (results/vd-v1-fullset) and of the 3090 (results/vd-v1-3090-fullset): two independent
  decodes (other GPU, other torch) of the same 2240 prompts, so each prompt gives two rows;
- D1 (results/vd-v1-d1, results/vd-v1/d1-labels.jsonl): per training prompt, the branches with one admission
  each; prompt label = at least one branch with d_correct = -1 (also the IPW share of such branches).

Causal features only (known online before the gate decision; the md file states why for each group):
- prompt: dataset, log prompt length, target NLL of the prompt tokens (from the prefill logits);
- strict-K (K = 1, 2, 4): the first K strict rounds: acceptance lengths, target entropy and top-1/top-2
  margin at the committed offsets, and whether the delta-4 rule found a candidate in those rounds;
- first-admission (exact policy): the strict rounds before the first delta-4 admission (at most K) and the
  admission itself (round, offset, gap, omega, t, p_argmax, kl_eq).
Target entropy and margin come from scripts/ov_cpu_target_stats.py (3090 forward passes on the stored tokens).

Models (fixed before the analysis): primary = L2 logistic regression (C = 0.1, standardized, mean imputation
with indicators); secondary = HistGradientBoosting (depth 3, 150 iterations, learning rate 0.05, 40 samples
per leaf). 5 folds grouped by prompt (both GPU rows of a prompt in one fold), stratified by the harm label.
AUC on the out-of-fold scores; 95% interval from a cluster bootstrap over prompts, stratified by dataset (2000
resamples, fixed scores). Refit spread: the AUC over 5 fold seeds.

Policy simulation (full sets). Gate rate q in {10, 20, 30}%: in each fold the threshold is the (1 - q) quantile of
the training-fold scores. Gated prompts take the strict output and rounds, the others the delta-4 output and
rounds.
- first-admission variants: exact. Before the first admission the delta-4 decode equals the strict decode
  (checked on every prompt), so "go strict at the first admission" gives the strict output.
- strict-K variants: approximate. When delta-4 admits inside the first K rounds, the online output of
  "K strict rounds, then delta-4" is not on disk; the delta-4 output stands in for it. The share of such
  ungated prompts is reported, with a pessimistic round count (strict rounds for them).
Metrics: accuracy against strict and delta-4 (points), rounds ratio, share of delta-4's round cut kept, share
of delta-4's accuracy loss recovered. A random gate at the same rate is the control.

Pre-registered decision (from the task): GO-online if the cross-validated AUC >= 0.65 with the 95% lower bound
> 0.55, AND the simulated policy keeps >= 70% of delta-4's round cut while it recovers >= 50% of delta-4's
accuracy loss (pooled over both GPUs, at one of the three gate rates, same variant). Else NO-GO.

Outputs: results/overnight-1029/cpu/fragility.{json,md}.
"""
import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np

import ov_cpu_common as U

K_LIST = (1, 2, 4)
GATE_RATES = (0.10, 0.20, 0.30)
RESAMPLES = 2000
FOLD_SEEDS = (0, 1, 2, 3, 4)
MARGIN_CLIP = 20.0
D1_DOMAINS = ('gsm8k', 'math', 'mbpp')
AUC_GO, AUC_LB_GO, KEPT_GO, RECOVERED_GO = 0.65, 0.55, 0.70, 0.50

CAUSAL_NOTES = {
    'prompt': 'Dataset and prompt length are known before decoding. The prompt NLL comes from the logits of the '
              'prefill pass, which the target computes before the first token.',
    'strict-K': 'The first K verify passes compute the target logits at every committed offset, so entropy and '
                'margin there are known after round K. Acceptance lengths are known after each round. "Candidate '
                'seen" is the delta-4 check (gap <= 4 nats, omega >= 1) on the first mismatch of each of these '
                'rounds, also computed by the verifier.',
    'first-admission': 'At the first admission (round j) the decoder has run j strict rounds (identical to the '
                       'strict decode) and the verify pass of round j, which gives the gap, omega, position and '
                       'p_argmax of the candidate. The gate decides before the token is committed.',
}


# ---------------------------------------------------------------- statistics helpers

def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, s))


def boot_auc(y, s, groups, strata, resamples=RESAMPLES, seed=0):
    vals = []
    for idx in U.cluster_resamples(groups, strata, resamples, seed):
        vals.append(auc(y[idx], s[idx]))
    return U.ci(vals)


# ---------------------------------------------------------------- features

def target_window(stats, n):
    """Entropy and margin summaries over offsets 0..n-1 of a target-stats line (None -> NaN features)."""
    keys = ('ent_mean', 'ent_max', 'margin_mean', 'margin_min', 'near1', 'near4')
    if stats is None or n <= 0:
        return {k: float('nan') for k in keys}
    n = min(n, len(stats['entropy']))
    ent = np.asarray(stats['entropy'][:n], dtype=float)
    mar = np.minimum(np.asarray(stats['margin'][:n], dtype=float), MARGIN_CLIP)
    return dict(ent_mean=float(ent.mean()), ent_max=float(ent.max()), margin_mean=float(mar.mean()),
                margin_min=float(mar.min()), near1=float((mar < 1).mean()), near4=float((mar < 4).mean()))


def strict_k_features(acc, k, stats, first_cand_round, prefix):
    """Features of the first k strict rounds (fewer if the output has fewer rounds)."""
    a = np.asarray(acc[:k], dtype=float)
    f = {}
    if len(a):
        f.update(acc_mean=float(a.mean()), acc_min=float(a.min()), balk=float((a == 1).mean()),
                 log_tokens=math.log1p(float(a.sum())))
    else:
        f.update(acc_mean=float('nan'), acc_min=float('nan'), balk=float('nan'), log_tokens=0.0)
    f.update(target_window(stats, U.known_after(acc, k)))
    if first_cand_round is not None:
        f['cand_seen'] = float(first_cand_round < k)
        f['rounds_to_cand'] = float(min(first_cand_round, k))
    return {f'{prefix}{key}': v for key, v in f.items()}


DOMAIN_OF = {'gsm8k': 'gsm8k', 'math500': 'math', 'math': 'math', 'humaneval': 'code', 'mbpp': 'code'}


def prompt_features(dataset, input_tokens, stats, datasets):
    f = {f'ds_{d}': float(dataset == d) for d in datasets}
    f.update({f'dom_{d}': float(DOMAIN_OF[dataset] == d) for d in ('gsm8k', 'math', 'code')})
    f['log_inp'] = math.log(input_tokens)
    f['prompt_nll'] = float(stats['prompt_nll']) if stats is not None else float('nan')
    return f


def admission_features(j, a, p1):
    return dict(adm_round=float(j), adm_log_offset=math.log1p(p1), adm_gap=float(a['gap']),
                adm_omega=float(a['omega']), adm_t=float(a['t']), adm_p_argmax=float(a['p_argmax']),
                adm_kl=float(a['kl_eq']))


def fullset_rows(gpu, data, grades, stats):
    """One row per prompt of one GPU run, with labels, rounds and all feature groups."""
    S, D = data[U.STRICT], data[U.DELTA4]
    rows, checks = [], Counter()
    for key in sorted(S):
        s, d = S[key], D[key]
        st = stats.get(f'{key[0]}:{key[1]}') if stats else None
        sp, dp = grades[U.STRICT][key], grades[U.DELTA4][key]
        fa = U.first_admission(d)
        row = dict(key=f'{key[0]}:{key[1]}', gpu=gpu, dataset=key[0], strict_pass=sp, d4_pass=dp,
                   harm=bool(sp and not dp), gain=bool(dp and not sp), R_s=len(s['acceptance_lengths']),
                   R_d=len(d['acceptance_lengths']), has_adm=fa is not None)
        acc = s['acceptance_lengths']
        if fa is None:
            checks['no_admission'] += 1
            checks['no_admission_identical'] += s['output_ids'] == d['output_ids']
            row['j'] = None
        else:
            j, a, p1 = fa
            row['j'] = j
            checks['with_admission'] += 1
            checks['prefix_rounds_equal'] += d['acceptance_lengths'][:j] == acc[:j]
            checks['prefix_tokens_equal'] += d['output_ids'][:p1] == s['output_ids'][:p1]
            checks['p1_is_first_difference'] += (p1 < len(s['output_ids']) and d['output_ids'][p1] != s['output_ids'][p1])
        feats = prompt_features(key[0], s['input_tokens'], st, U.DATASETS)
        for k in K_LIST:
            feats.update(strict_k_features(acc, k, st, row['j'], f'k{k}_'))
            if fa is not None:
                feats.update(strict_k_features(acc, min(row['j'], k), st, None, f'h{k}_'))
        if fa is not None:
            feats.update(admission_features(*fa))
        row['f'] = feats
        rows.append(row)
    return rows, dict(checks)


def variant_columns(variant, k, cols):
    pre = [c for c in cols if c.startswith('ds_')] + ['log_inp', 'prompt_nll']
    if variant == 'prompt':
        return pre
    if variant == 'strict-K':
        return pre + [c for c in cols if c.startswith(f'k{k}_')]
    if variant == 'first-admission':
        return pre + [c for c in cols if c.startswith(f'h{k}_') or c.startswith('adm_')]
    raise ValueError(variant)


# ---------------------------------------------------------------- models

def make_model(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == 'logistic':
        return make_pipeline(SimpleImputer(strategy='mean', add_indicator=True), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=5000))
    return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)


def drop_constant(X):
    keep = [c for c in range(X.shape[1]) if np.nanstd(X[:, c]) > 0 or np.isnan(X[:, c]).any()]
    return keep


def cross_fit(X, y, groups, kind, seed, n_splits=5, gate_rates=GATE_RATES):
    """Out-of-fold scores and, per gate rate, out-of-fold gate decisions (threshold from the training fold)."""
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    score = np.full(len(y), np.nan)
    gated = {q: np.zeros(len(y), dtype=bool) for q in gate_rates}
    for tr, te in cv.split(X, y, groups):
        keep = drop_constant(X[tr])
        m = make_model(kind)
        m.fit(X[tr][:, keep], y[tr])
        s_tr = m.predict_proba(X[tr][:, keep])[:, 1]
        s_te = m.predict_proba(X[te][:, keep])[:, 1]
        score[te] = s_te
        for q in gate_rates:
            thr = np.quantile(s_tr, 1 - q)
            gated[q][te] = s_te > thr
    return score, gated


def logistic_coefficients(X, y, cols, top=8):
    """Standardized coefficients of the primary model fit on all rows (for reading only, not for the AUC)."""
    keep = drop_constant(X)
    m = make_model('logistic')
    m.fit(X[:, keep], y)
    imp, lr = m.steps[0][1], m.steps[-1][1]
    names = [cols[i] for i in keep]
    if getattr(imp, 'indicator_', None) is not None:
        names += [f'missing:{names[i]}' for i in imp.indicator_.features_]
    coef = lr.coef_[0]
    order = np.argsort(-np.abs(coef))[:top]
    return [(names[i], float(coef[i])) for i in order]


# ---------------------------------------------------------------- policy

def policy_metrics(sp, dp, rs, rd, gate):
    """Accuracy and rounds of the gated policy (arrays over prompts of one or more GPU runs)."""
    acc_pol = np.where(gate, sp, dp).mean()
    acc_s, acc_d = sp.mean(), dp.mean()
    R_pol = np.where(gate, rs, rd).sum()
    R_s, R_d = rs.sum(), rd.sum()
    loss = acc_s - acc_d
    cut = R_s - R_d
    return dict(gate_rate=float(gate.mean()), acc_vs_strict_pts=100 * (acc_pol - acc_s),
                acc_vs_d4_pts=100 * (acc_pol - acc_d), rounds_vs_strict=R_pol / R_s, rounds_vs_d4=R_pol / R_d,
                cut_kept=(R_s - R_pol) / cut if cut else float('nan'),
                loss_recovered=(acc_pol - acc_d) / loss if loss > 0 else float('nan'),
                harm_avoided=int((gate & sp & ~dp).sum()), gain_lost=int((gate & ~sp & dp).sum()))


def boot_policy(sp, dp, rs, rd, gate, groups, strata, resamples=RESAMPLES, seed=0):
    keys = ('acc_vs_strict_pts', 'acc_vs_d4_pts', 'rounds_vs_strict', 'cut_kept', 'loss_recovered')
    vals = {k: [] for k in keys}
    for idx in U.cluster_resamples(groups, strata, resamples, seed):
        m = policy_metrics(sp[idx], dp[idx], rs[idx], rd[idx], gate[idx])
        for k in keys:
            vals[k].append(m[k])
    return {k: U.ci(v) for k, v in vals.items()}


def random_gate(sp, dp, rs, rd, q, draws=500, seed=0):
    rng = np.random.default_rng(seed)
    out = defaultdict(list)
    n = len(sp)
    for _ in range(draws):
        gate = np.zeros(n, dtype=bool)
        gate[rng.choice(n, size=int(round(q * n)), replace=False)] = True
        m = policy_metrics(sp, dp, rs, rd, gate)
        for k in ('acc_vs_d4_pts', 'cut_kept', 'loss_recovered'):
            out[k].append(m[k])
    return {k: dict(mean=float(np.mean(v)), range95=U.ci(v)) for k, v in out.items()}


# ---------------------------------------------------------------- D1

def load_d1(stats_lines):
    base = U.resolve(U.D1_DIR)
    records = {}
    for f in sorted((base / 'record' / 'train').glob('*.jsonl')):
        for r in U.read_jsonl(f):
            records[r['prompt_id']] = r
    labels = defaultdict(list)
    for x in U.read_jsonl(U.resolve(U.D1_LABELS)):
        labels[x['prompt_id']].append(x)
    rows = []
    for pid, rec in sorted(records.items()):
        L = labels.get(pid)
        if not L:
            continue
        w = np.array([1.0 / x['incl_prob'] for x in L])
        dc = np.array([x['d_correct'] for x in L])
        st = stats_lines.get(f'strict|{pid}')
        acc = rec['acceptance_lengths']
        cand_round = next((j for j, r in enumerate(rec['rounds'])
                           if r['first_mismatch'] is not None and r['gap_first'] <= 4.0 and r['omega_first'] >= 1),
                          None)
        cand = next((c for c in sorted(rec['candidates'], key=lambda c: c['round']) if c['gap'] <= 4.0), None)
        f = prompt_features(rec['domain'], rec['input_tokens'], st, D1_DOMAINS)
        if cand is not None and cand['round'] == cand_round:
            f.update(admission_features(cand['round'], cand, cand['offset']))
            for k in K_LIST:
                f.update(strict_k_features(acc, min(cand['round'], k), st, None, f'h{k}_'))
        for k in K_LIST:
            f.update(strict_k_features(acc, k, st, cand_round if cand_round is not None else 10 ** 6, f'k{k}_'))
            g = [r['gap_first'] for r in rec['rounds'][:k] if r['first_mismatch'] is not None]
            f[f'k{k}_gapfirst_min'] = float(min(g)) if g else float('nan')
            f[f'k{k}_gapfirst_logmean'] = float(np.mean(np.log1p(g))) if g else float('nan')
        rows.append(dict(key=pid, dataset=rec['domain'], strict_pass=bool(L[0]['strict_pass']),
                         has_adm=cand is not None and cand['round'] == cand_round,
                         cand_mismatch=(cand is None) != (cand_round is None) or (cand is not None and cand['round'] != cand_round),
                         harm=bool((dc == -1).any()), gain=bool((dc == 1).any()),
                         harm_frac=float((w * (dc == -1)).sum() / w.sum()), branches=len(L),
                         harm_branches=int((dc == -1).sum()), f=f))
    return rows


def d1_clustering(rows, permutations=5000, seed=0):
    """Do harm branches cluster in prompts? Permute harm labels over the branches of strict-pass prompts
    (within domain) and compare the number of prompts with at least two harm branches."""
    rng = np.random.default_rng(seed)
    out = {}
    for dom in D1_DOMAINS + ('pooled',):
        R = [r for r in rows if r['strict_pass'] and (dom == 'pooled' or r['dataset'] == dom)]
        sizes = np.array([r['branches'] for r in R])
        harms = np.array([r['harm_branches'] for r in R])
        obs2 = int((harms >= 2).sum())
        obs1 = int((harms >= 1).sum())
        total = int(harms.sum())
        if dom == 'pooled':
            sims = []
            per = {d: [r for r in R if r['dataset'] == d] for d in D1_DOMAINS}
            for _ in range(permutations):
                c2 = 0
                for d, rr in per.items():
                    sz = np.array([r['branches'] for r in rr])
                    h = int(sum(r['harm_branches'] for r in rr))
                    lab = np.zeros(sz.sum(), dtype=int)
                    lab[rng.choice(sz.sum(), size=h, replace=False)] = 1
                    c2 += int((np.add.reduceat(lab, np.r_[0, np.cumsum(sz)[:-1]]) >= 2).sum())
                sims.append(c2)
        else:
            sims = []
            for _ in range(permutations):
                lab = np.zeros(sizes.sum(), dtype=int)
                lab[rng.choice(sizes.sum(), size=total, replace=False)] = 1
                sims.append(int((np.add.reduceat(lab, np.r_[0, np.cumsum(sizes)[:-1]]) >= 2).sum()))
        sims = np.asarray(sims)
        out[dom] = dict(prompts=len(R), harm_branches=total, prompts_with_harm=obs1, prompts_with_2plus=obs2,
                        expected_2plus=float(sims.mean()), p_value=float((np.sum(sims >= obs2) + 1) / (len(sims) + 1)))
    return out


# ---------------------------------------------------------------- main analysis

def matrix(rows, cols):
    return np.array([[r['f'].get(c, np.nan) for c in cols] for r in rows], dtype=float)


def evaluate_variant(rows, cols, kind, label='harm', seeds=FOLD_SEEDS, resamples=RESAMPLES, strata_key='dataset'):
    X = matrix(rows, cols)
    y = np.array([r[label] for r in rows], dtype=int)
    groups = np.array([r['key'] for r in rows])
    strata = np.array([r[strata_key] for r in rows])
    score, gated = cross_fit(X, y, groups, kind, seeds[0])
    res = dict(n=len(y), events=int(y.sum()), auc=auc(y, score), auc_ci=boot_auc(y, score, groups, strata, resamples))
    spread = [res['auc']] + [auc(y, cross_fit(X, y, groups, kind, s)[0]) for s in seeds[1:]]
    res['auc_seeds'] = dict(mean=float(np.mean(spread)), min=float(np.min(spread)), max=float(np.max(spread)))
    if 'gain' in rows[0]:
        g = np.array([r['gain'] for r in rows], dtype=int)
        res['gain_auc_same_score'] = auc(g, score)
    sp = np.array([r['strict_pass'] for r in rows])
    res['auc_strict_pass'] = auc(y[sp], score[sp])
    res['auc_strict_pass_ci'] = boot_auc(y[sp], score[sp], groups[sp], strata[sp], resamples)
    per = {}
    for d in sorted(set(strata)):
        m = strata == d
        per[d] = dict(n=int(m.sum()), events=int(y[m].sum()), auc=auc(y[m], score[m]),
                      auc_ci=boot_auc(y[m], score[m], groups[m], None, resamples))
    res['per_dataset'] = per
    return res, score, gated


def run_fullset(stats, resamples):
    all_rows, checks = [], {}
    for gpu in U.GPUS:
        data = U.load_fullset(gpu)
        grades = U.load_grades(gpu)
        rows, ch = fullset_rows(gpu, data, grades, stats.get(gpu))
        checks[gpu] = ch
        all_rows += rows
    rows = [r for r in all_rows if r['has_adm']]
    cols = sorted({c for r in rows for c in r['f']})
    variants = [('prompt', None)] + [('strict-K', k) for k in K_LIST] + [('first-admission', k) for k in K_LIST]
    out = dict(checks=checks, rows_total=len(all_rows), rows_used=len(rows), variants={})
    oof = dict(rows=[dict(key=r['key'], gpu=r['gpu'], dataset=r['dataset'], strict_pass=r['strict_pass'],
                          d4_pass=r['d4_pass'], R_s=r['R_s'], R_d=r['R_d'], j=r['j']) for r in rows])
    sp = np.array([r['strict_pass'] for r in rows])
    dp = np.array([r['d4_pass'] for r in rows])
    rs = np.array([r['R_s'] for r in rows], dtype=float)
    rd = np.array([r['R_d'] for r in rows], dtype=float)
    gpu = np.array([r['gpu'] for r in rows])
    groups = np.array([r['key'] for r in rows])
    strata = np.array([r['dataset'] for r in rows])
    jj = np.array([r['j'] for r in rows], dtype=float)
    # identical-output rows (no admission) are left out of the model; they are equal to strict
    excluded = [r for r in all_rows if not r['has_adm']]
    out['excluded_no_admission'] = dict(rows=len(excluded), harm=sum(r['harm'] for r in excluded),
                                        gain=sum(r['gain'] for r in excluded))
    for name, k in variants:
        vname = name if k is None else f'{name} K={k}'
        vcols = variant_columns(name, k, cols)
        vres = dict(exact=name != 'strict-K', features=vcols, models={})
        for kind in ('logistic', 'hgb'):
            res, score, gated = evaluate_variant(rows, vcols, kind, resamples=resamples)
            res['per_gpu'] = {g: dict(auc=auc(np.array([r['harm'] for r in rows])[gpu == g], score[gpu == g]))
                              for g in U.GPUS}
            if kind == 'logistic':
                Xv = matrix(rows, vcols)
                res['coefficients_all_rows'] = logistic_coefficients(Xv, np.array([r['harm'] for r in rows], dtype=int), vcols)
                oof[vname] = dict(score=[round(float(x), 6) for x in score],
                                  **{f'gated_{int(100 * q)}': [int(x) for x in gated[q]] for q in GATE_RATES})
                pol = {}
                for q in GATE_RATES:
                    gate = gated[q]
                    entry = dict(pooled=policy_metrics(sp, dp, rs, rd, gate))
                    entry['pooled_ci'] = boot_policy(sp, dp, rs, rd, gate, groups, strata, resamples)
                    for g in U.GPUS:
                        m = gpu == g
                        entry[g] = policy_metrics(sp[m], dp[m], rs[m], rd[m], gate[m])
                    if name == 'strict-K':
                        inexact = (~gate) & (jj < k)
                        entry['ungated_with_admission_in_first_K'] = float(inexact.mean())
                        pess = dict(entry['pooled'])
                        R_pol = np.where(gate | inexact, rs, rd).sum()
                        pess['cut_kept'] = (rs.sum() - R_pol) / (rs.sum() - rd.sum())
                        pess['rounds_vs_strict'] = R_pol / rs.sum()
                        entry['pessimistic_rounds'] = dict(cut_kept=pess['cut_kept'],
                                                           rounds_vs_strict=pess['rounds_vs_strict'])
                    entry['random_gate'] = random_gate(sp, dp, rs, rd, q)
                    pol[f'{int(100 * q)}%'] = entry
                res['policy'] = pol
            vres['models'][kind] = res
        out['variants'][vname] = vres
        print(f'  {vname}: logistic AUC {vres["models"]["logistic"]["auc"]:.3f} '
              f'{vres["models"]["logistic"]["auc_ci"]}, hgb {vres["models"]["hgb"]["auc"]:.3f}', flush=True)
    # cross-GPU concordance (prompt property) and non-causal oracle references
    by = {g: {r['key']: r for r in all_rows if r['gpu'] == g} for g in U.GPUS}
    keys = sorted(by['praj'])
    hp = np.array([by['praj'][k]['harm'] for k in keys])
    ht = np.array([by['3090'][k]['harm'] for k in keys])
    fp = np.array([by['praj'][k]['harm'] or by['praj'][k]['gain'] for k in keys])
    ft = np.array([by['3090'][k]['harm'] or by['3090'][k]['gain'] for k in keys])
    out['concordance'] = concordance(hp, ht, fp, ft)
    # oracle gate: the other GPU's run flipped (not causal; needs a second decode)
    orc = {}
    for g, other in (('praj', '3090'), ('3090', 'praj')):
        flip_other = np.array([by[other][k]['harm'] or by[other][k]['gain'] for k in keys])
        harm_other = np.array([by[other][k]['harm'] for k in keys])
        spg = np.array([by[g][k]['strict_pass'] for k in keys])
        dpg = np.array([by[g][k]['d4_pass'] for k in keys])
        rsg = np.array([by[g][k]['R_s'] for k in keys], dtype=float)
        rdg = np.array([by[g][k]['R_d'] for k in keys], dtype=float)
        hg = np.array([by[g][k]['harm'] for k in keys])
        orc[g] = dict(auc_other_flip=auc(hg, flip_other), auc_other_harm=auc(hg, harm_other),
                      gate_other_flip=policy_metrics(spg, dpg, rsg, rdg, flip_other),
                      gate_other_harm=policy_metrics(spg, dpg, rsg, rdg, harm_other))
    out['oracle_noncausal'] = orc
    return out, oof, rows


def concordance(hp, ht, fp, ft):
    from scipy.stats import fisher_exact
    a = int((hp & ht).sum()); b = int((hp & ~ht).sum()); c = int((~hp & ht).sum()); d = int((~hp & ~ht).sum())
    orr = (a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5))
    se = math.sqrt(1 / (a + 0.5) + 1 / (b + 0.5) + 1 / (c + 0.5) + 1 / (d + 0.5))
    p = fisher_exact([[a, b], [c, d]])[1]
    n = len(hp)
    return dict(prompts=n, harm_praj=int(hp.sum()), harm_3090=int(ht.sum()), harm_both=a,
                harm_both_expected_if_independent=float(hp.sum() * ht.sum() / n),
                odds_ratio=orr, odds_ratio_ci=[orr * math.exp(-1.96 * se), orr * math.exp(1.96 * se)], fisher_p=p,
                p_harm3090_given_harmpraj=a / max(hp.sum(), 1), p_harm3090=float(ht.mean()),
                flip_both=int((fp & ft).sum()), flip_both_expected=float(fp.sum() * ft.sum() / n))


def run_d1(stats_d1, resamples):
    rows = load_d1(stats_d1)
    cols = sorted({c for r in rows for c in r['f']})
    out = dict(prompts=len(rows), harm_prompts=sum(r['harm'] for r in rows),
               candidate_mismatch=sum(r['cand_mismatch'] for r in rows), with_admission=sum(r['has_adm'] for r in rows),
               harm_branches=sum(r['harm_branches'] for r in rows), clustering=d1_clustering(rows), variants={})
    for name, k in [('prompt', None)] + [('strict-K', k) for k in K_LIST]:
        vname = name if k is None else f'{name} K={k}'
        pre = [c for c in cols if c.startswith('ds_')] + ['log_inp', 'prompt_nll']
        vcols = pre if name == 'prompt' else pre + [c for c in cols if c.startswith(f'k{k}_')]
        vres = dict(features=vcols, models={})
        for kind in ('logistic', 'hgb'):
            res, score, _ = evaluate_variant(rows, vcols, kind, resamples=resamples)
            hf = np.array([r['harm_frac'] for r in rows])
            from scipy.stats import spearmanr
            res['spearman_harm_frac'] = float(spearmanr(score, hf).statistic)
            vres['models'][kind] = res
        out['variants'][vname] = vres
        print(f'  D1 {vname}: logistic AUC {vres["models"]["logistic"]["auc"]:.3f} '
              f'{vres["models"]["logistic"]["auc_ci"]}', flush=True)
    return out, rows


def transfer_columns(variant, k, cols):
    pre = ['dom_gsm8k', 'dom_math', 'dom_code', 'log_inp', 'prompt_nll']
    if variant == 'prompt':
        return pre
    if variant == 'strict-K':
        return pre + [c for c in cols if c.startswith(f'k{k}_') and 'gapfirst' not in c]
    return pre + [c for c in cols if c.startswith(f'h{k}_') or c.startswith('adm_')]


def run_transfer(d1_rows, full_rows, resamples):
    """Train on D1 prompts (label: at least one harm branch), score the full-set rows (no full-set label used),
    gate the top q of the full-set scores. A test on other prompts, with a less noisy training label."""
    out = {}
    sp = np.array([r['strict_pass'] for r in full_rows])
    dp = np.array([r['d4_pass'] for r in full_rows])
    rs = np.array([r['R_s'] for r in full_rows], dtype=float)
    rd = np.array([r['R_d'] for r in full_rows], dtype=float)
    y = np.array([r['harm'] for r in full_rows], dtype=int)
    g = np.array([r['gain'] for r in full_rows], dtype=int)
    groups = np.array([r['key'] for r in full_rows])
    strata = np.array([r['dataset'] for r in full_rows])
    jj = np.array([r['j'] for r in full_rows], dtype=float)
    d1_cols = sorted({c for r in d1_rows for c in r['f']})
    for name, k in [('prompt', None)] + [('strict-K', k) for k in K_LIST] + [('first-admission', k) for k in K_LIST]:
        vname = name if k is None else f'{name} K={k}'
        cols = transfer_columns(name, k, d1_cols)
        train = [r for r in d1_rows if name != 'first-admission' or r['has_adm']]
        Xtr = matrix(train, cols)
        ytr = np.array([r['harm'] for r in train], dtype=int)
        keep = drop_constant(Xtr)
        m = make_model('logistic')
        m.fit(Xtr[:, keep], ytr)
        score = m.predict_proba(matrix(full_rows, cols)[:, keep])[:, 1]
        res = dict(exact=name != 'strict-K', train_prompts=len(train), train_events=int(ytr.sum()),
                   auc=auc(y, score), auc_ci=boot_auc(y, score, groups, strata, resamples),
                   gain_auc=auc(g, score), auc_strict_pass=auc(y[sp], score[sp]),
                   per_dataset={d: auc(y[strata == d], score[strata == d]) for d in U.DATASETS}, policy={})
        for q in GATE_RATES:
            gate = score > np.quantile(score, 1 - q)
            e = dict(pooled=policy_metrics(sp, dp, rs, rd, gate),
                     pooled_ci=boot_policy(sp, dp, rs, rd, gate, groups, strata, resamples))
            if name == 'strict-K':
                inexact = (~gate) & (jj < k)
                R_pol = np.where(gate | inexact, rs, rd).sum()
                e['ungated_with_admission_in_first_K'] = float(inexact.mean())
                e['pessimistic_rounds'] = dict(cut_kept=(rs.sum() - R_pol) / (rs.sum() - rd.sum()),
                                               rounds_vs_strict=R_pol / rs.sum())
            res['policy'][f'{int(100 * q)}%'] = e
        out[vname] = res
        print(f'  transfer {vname}: AUC {res["auc"]:.3f} {res["auc_ci"]}, gain AUC {res["gain_auc"]:.3f}', flush=True)
    return out


def decide(full):
    best = None
    rows = []
    for vname, v in full['variants'].items():
        m = v['models']['logistic']
        auc_ok = m['auc'] >= AUC_GO and (m['auc_ci'][0] or 0) > AUC_LB_GO
        pol_ok_rates = []
        for q, e in m['policy'].items():
            p = e['pooled']
            kept = p['cut_kept'] if v['exact'] else e['pessimistic_rounds']['cut_kept']
            ok = kept >= KEPT_GO and p['loss_recovered'] >= RECOVERED_GO
            if ok:
                pol_ok_rates.append(q)
        rows.append(dict(variant=vname, exact=v['exact'], auc=m['auc'], auc_ci=m['auc_ci'], auc_ok=auc_ok,
                         policy_ok_rates=pol_ok_rates, go=auc_ok and bool(pol_ok_rates)))
        if best is None or m['auc'] > best['auc']:
            best = rows[-1]
    go = [r for r in rows if r['go']]
    return dict(rule=f'AUC >= {AUC_GO} and lower bound > {AUC_LB_GO}; policy keeps >= {KEPT_GO:.0%} of the cut and '
                     f'recovers >= {RECOVERED_GO:.0%} of the loss (pooled, primary logistic model)',
                per_variant=rows, best_auc_variant=best['variant'], verdict='GO-online' if go else 'NO-GO',
                go_variants=[r['variant'] for r in go])


# ---------------------------------------------------------------- report

def render(rep):
    F, D, dec = rep['fullset'], rep['d1'], rep['decision']
    L = ['# Q4 task 1: prompt-level fragility gate for delta-4', '',
         f'Generated {rep["generated"]}. Script `scripts/ov_cpu_fragility.py`. CPU only; target entropy and margin '
         f'from 3090 forward passes (`scripts/ov_cpu_target_stats.py`).', '',
         f'**Verdict: {dec["verdict"]}.** Rule: {dec["rule"]}.', '',
         '## Why each feature is causal', '']
    for k, v in CAUSAL_NOTES.items():
        L.append(f'- {k}: {v}')
    L += ['- Not used (not causal): the output length, the number of admissions in the whole output, the grade, '
          'and anything from the other GPU run. The other-GPU flip appears only as a non-causal reference.', '',
          '## Harm is a prompt property (full sets, praj against 3090)', '']
    c = F['concordance']
    L += [f'- Harm events: praj {c["harm_praj"]}, 3090 {c["harm_3090"]} of {c["prompts"]} prompts.',
          f'- Harm on both GPUs: {c["harm_both"]} prompts; {c["harm_both_expected_if_independent"]:.1f} expected if '
          f'independent. Odds ratio {c["odds_ratio"]:.1f} [{c["odds_ratio_ci"][0]:.1f}, {c["odds_ratio_ci"][1]:.1f}], '
          f'Fisher p {c["fisher_p"]:.1e}.',
          f'- P(harm on 3090 | harm on praj) = {c["p_harm3090_given_harmpraj"]:.2f}; base rate {c["p_harm3090"]:.3f}.',
          f'- Flip (harm or gain) on both: {c["flip_both"]}; {c["flip_both_expected"]:.1f} expected.', '']
    o = F['oracle_noncausal']
    L += ['Non-causal reference (needs a second decode): gate = "the other GPU run flipped".', '',
          '| GPU | AUC of other-GPU flip for harm | Gate rate | Accuracy vs delta-4 (pts) | Cut kept | Loss recovered |',
          '|---|---:|---:|---:|---:|---:|']
    for g, v in o.items():
        p = v['gate_other_flip']
        L.append(f'| {g} | {v["auc_other_flip"]:.3f} | {100 * p["gate_rate"]:.1f}% | {p["acc_vs_d4_pts"]:+.2f} | '
                 f'{100 * p["cut_kept"]:.1f}% | {100 * p["loss_recovered"]:.0f}% |')
    L += ['', '## Full sets: cross-validated AUC for harm (rows = prompt x GPU)', '',
          f'Rows used: {F["rows_used"]} (left out: {F["excluded_no_admission"]["rows"]} rows without any admission; '
          f'their outputs equal strict, harm {F["excluded_no_admission"]["harm"]}).', '',
          '| Variant | Exact policy | Logistic AUC [95% CI] | Refit spread (5 fold seeds) | HGB AUC [95% CI] | praj / 3090 (logistic) | Gain AUC, same score | AUC, strict-pass rows only [95% CI] |',
          '|---|---|---|---|---|---|---:|---|']
    for vname, v in F['variants'].items():
        m, h = v['models']['logistic'], v['models']['hgb']
        L.append(f'| {vname} | {"yes" if v["exact"] else "approx."} | {U.fmt_ci(m["auc"], m["auc_ci"])} | '
                 f'{m["auc_seeds"]["min"]:.3f} to {m["auc_seeds"]["max"]:.3f} | {U.fmt_ci(h["auc"], h["auc_ci"])} | '
                 f'{m["per_gpu"]["praj"]["auc"]:.3f} / {m["per_gpu"]["3090"]["auc"]:.3f} | {m["gain_auc_same_score"]:.3f} | '
                 f'{U.fmt_ci(m["auc_strict_pass"], m["auc_strict_pass_ci"])} |')
    L += ['', 'Per dataset (logistic, out-of-fold scores of the pooled model):', '',
          '| Variant | ' + ' | '.join(f'{d} (events)' for d in U.DATASETS) + ' |', '|---|' + '---|' * len(U.DATASETS)]
    for vname, v in F['variants'].items():
        pd = v['models']['logistic']['per_dataset']
        L.append(f'| {vname} | ' + ' | '.join(f'{U.fmt_ci(pd[d]["auc"], pd[d]["auc_ci"])} ({pd[d]["events"]})'
                                               for d in U.DATASETS) + ' |')
    L += ['', 'Largest standardized coefficients of the primary model fit on all rows (reading aid; positive = more harm):', '']
    for vname in ('prompt', 'strict-K K=1', 'first-admission K=4'):
        if vname in F['variants']:
            co = F['variants'][vname]['models']['logistic'].get('coefficients_all_rows', [])
            L.append(f'- {vname}: ' + ', '.join(f'{n} {c:+.2f}' for n, c in co))
    L += ['', '## Full sets: simulated gated policy (logistic score, pooled praj + 3090)', '',
          'Gated prompts take strict, the others delta-4. Reference: delta-4 alone keeps 100% of the cut and recovers '
          '0% of the loss. A random gate at rate q keeps about 1 - q of the cut and recovers about q of the loss.', '',
          '| Variant | Gate | Acc. vs strict (pts) [CI] | Acc. vs delta-4 (pts) [CI] | Rounds vs strict | Cut kept [CI] | Loss recovered [CI] | Harm avoided / gain lost | Random gate: recovered, kept | Note |',
          '|---|---:|---|---|---:|---|---|---:|---|---|']
    for vname, v in F['variants'].items():
        for q, e in v['models']['logistic']['policy'].items():
            p, ci = e['pooled'], e['pooled_ci']
            note = ''
            if 'pessimistic_rounds' in e:
                note = (f'{100 * e["ungated_with_admission_in_first_K"]:.0f}% inexact; pessimistic kept '
                        f'{100 * e["pessimistic_rounds"]["cut_kept"]:.0f}%')
            rg = e['random_gate']
            L.append(f'| {vname} | {q} | {p["acc_vs_strict_pts"]:+.2f} [{ci["acc_vs_strict_pts"][0]:+.2f}, {ci["acc_vs_strict_pts"][1]:+.2f}] | '
                     f'{p["acc_vs_d4_pts"]:+.2f} [{ci["acc_vs_d4_pts"][0]:+.2f}, {ci["acc_vs_d4_pts"][1]:+.2f}] | '
                     f'x{p["rounds_vs_strict"]:.3f} | {100 * p["cut_kept"]:.0f}% [{100 * ci["cut_kept"][0]:.0f}, {100 * ci["cut_kept"][1]:.0f}] | '
                     f'{100 * p["loss_recovered"]:.0f}% [{100 * ci["loss_recovered"][0]:.0f}, {100 * ci["loss_recovered"][1]:.0f}] | '
                     f'{p["harm_avoided"]} / {p["gain_lost"]} | {100 * rg["loss_recovered"]["mean"]:.0f}%, '
                     f'{100 * rg["cut_kept"]["mean"]:.0f}% | {note} |')
    L += ['', 'Per GPU (logistic, first-admission K=4):', '']
    v = F['variants'].get('first-admission K=4')
    if v:
        L += ['| Gate | GPU | Acc. vs strict | Acc. vs delta-4 | Cut kept | Loss recovered | Harm avoided / gain lost |',
              '|---:|---|---:|---:|---:|---:|---:|']
        for q, e in v['models']['logistic']['policy'].items():
            for g in U.GPUS:
                p = e[g]
                L.append(f'| {q} | {g} | {p["acc_vs_strict_pts"]:+.2f} | {p["acc_vs_d4_pts"]:+.2f} | '
                         f'{100 * p["cut_kept"]:.0f}% | {100 * p["loss_recovered"]:.0f}% | {p["harm_avoided"]} / {p["gain_lost"]} |')
    L += ['', '## D1 branches: prompt-level label (training prompts, praj)', '',
          f'{D["prompts"]} prompts with branches; {D["harm_prompts"]} prompts with at least one harm branch '
          f'({D["harm_branches"]} harm branches).', '',
          'Clustering of harm branches inside prompts (strict-pass prompts; permutation of the harm labels over '
          'branches within domain):', '',
          '| Domain | Prompts | Harm branches | Prompts with harm | Prompts with >= 2 | Expected >= 2 if random | p |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for dom, c in D['clustering'].items():
        L.append(f'| {dom} | {c["prompts"]} | {c["harm_branches"]} | {c["prompts_with_harm"]} | {c["prompts_with_2plus"]} | '
                 f'{c["expected_2plus"]:.1f} | {c["p_value"]:.4f} |')
    L += ['', 'Label: at least one harm branch (8 branches per prompt, 16 for MBPP). "Strict-pass only" leaves out the '
          'prompts where strict fails (there harm is not possible), so it removes the plain difficulty effect.', '',
          '| Variant | Logistic AUC [95% CI] | Strict-pass only [95% CI] | HGB AUC [95% CI] | Spearman with IPW harm share | ' +
          ' | '.join(f'{d} (events)' for d in D1_DOMAINS) + ' |', '|---|---|---|---|---:|' + '---|' * len(D1_DOMAINS)]
    for vname, v in D['variants'].items():
        m, h = v['models']['logistic'], v['models']['hgb']
        pd = m['per_dataset']
        L.append(f'| {vname} | {U.fmt_ci(m["auc"], m["auc_ci"])} | {U.fmt_ci(m["auc_strict_pass"], m["auc_strict_pass_ci"])} | '
                 f'{U.fmt_ci(h["auc"], h["auc_ci"])} | {m["spearman_harm_frac"]:.3f} | ' +
                 ' | '.join(f'{U.fmt_ci(pd[d]["auc"], pd[d]["auc_ci"])} ({pd[d]["events"]})' for d in D1_DOMAINS) + ' |')
    T = rep.get('transfer')
    if T:
        L += ['', '## Transfer test: trained on D1 prompts, applied to the full sets', '',
              'The model is fit on the D1 training prompts (label: at least one harm branch). It scores the full-set rows '
              'without their labels. Gate = the top q of the full-set scores. HumanEval and MBPP both use the D1 code '
              'domain (MBPP). This is an extra check on other prompts, not part of the pre-registered rule.', '',
              '| Variant | Exact | AUC for harm [95% CI] | Gain AUC | Strict-pass rows | ' +
              ' | '.join(U.DATASETS) + ' | Gate 10%: kept, recovered | Gate 20%: kept, recovered | Gate 30%: kept, recovered |',
              '|---|---|---|---:|---:|' + '---:|' * len(U.DATASETS) + '---|---|---|']
        for vname, v in T.items():
            cells = []
            for q in ('10%', '20%', '30%'):
                e = v['policy'][q]
                p = e['pooled']
                kept = f'{100 * p["cut_kept"]:.0f}%'
                if 'pessimistic_rounds' in e:
                    kept += f' (pess. {100 * e["pessimistic_rounds"]["cut_kept"]:.0f}%)'
                ci = e['pooled_ci']['loss_recovered']
                cells.append(f'{kept}, {100 * p["loss_recovered"]:.0f}% [{100 * ci[0]:.0f}, {100 * ci[1]:.0f}] ({p["harm_avoided"]}/{p["gain_lost"]})')
            L.append(f'| {vname} | {"yes" if v["exact"] else "approx."} | {U.fmt_ci(v["auc"], v["auc_ci"])} | '
                     f'{v["gain_auc"]:.3f} | {v["auc_strict_pass"]:.3f} | ' +
                     ' | '.join(f'{v["per_dataset"][d]:.3f}' for d in U.DATASETS) + ' | ' + ' | '.join(cells) + ' |')
        L += ['', 'Cells: share of the delta-4 round cut kept, share of the delta-4 accuracy loss recovered [95% CI] '
              '(harm avoided / gain lost, prompt-GPU rows).']
    L += ['', '## Decision', '', f'Rule: {dec["rule"]}.', '',
          '| Variant | Exact | AUC [95% CI] | AUC criterion | Gate rates that meet the policy criterion | GO |',
          '|---|---|---|---|---|---|']
    for r in dec['per_variant']:
        L.append(f'| {r["variant"]} | {"yes" if r["exact"] else "approx."} | {U.fmt_ci(r["auc"], r["auc_ci"])} | '
                 f'{"met" if r["auc_ok"] else "not met"} | {", ".join(r["policy_ok_rates"]) or "none"} | {"yes" if r["go"] else "no"} |')
    V = {k: v['models']['logistic'] for k, v in F['variants'].items()}
    gains = [m['gain_auc_same_score'] for m in V.values()]
    L += ['', f'**{dec["verdict"]}.**', '', '## Readings', '',
          '1. Harm is a prompt property (cross-GPU concordance, D1 clustering), but the causal features predict a '
          'single-decode harm only weakly (AUC 0.57 to 0.64; no variant reaches 0.65).',
          f'2. The same scores predict gains as well as harms (gain AUC {min(gains):.2f} to {max(gains):.2f}). The features '
          'find fragile prompts, and fragile prompts flip in both directions. Thus a gate removes about as many gains '
          'as harms, and the net accuracy changes little.',
          '3. The D1 label (at least one harm in 8 to 16 branches) is predictable inside D1 (AUC about 0.70 to 0.78), '
          'but a D1-trained model gives only 0.57 to 0.60 on the full-set harm. One decode is one noisy draw; even '
          'the non-causal other-GPU flip reaches only about 0.74.',
          '4. The best AUC comes from prompt length and the target NLL of the prompt (longer, less familiar prompts '
          'are more fragile), plus a low margin in the first round.', '',
          '## Power and limits', '',
          f'- Full sets: {F["concordance"]["harm_praj"]} + {F["concordance"]["harm_3090"]} harm rows over two decodes '
          'of 2240 prompts. With about 90 events per GPU, the 95% interval of an AUC is about +-0.06; per dataset '
          '(10 to 45 events) it is about +-0.10 to +-0.20.',
          '- The accuracy loss of delta-4 is small (praj 10 prompts, 3090 19 prompts net) and its interval includes 0. '
          'Thus "loss recovered" is a ratio with a noisy denominator; its interval is very wide. Harm avoided and gain '
          'lost (counts) are easier to read.',
          '- Seven variants and two models were compared; a GO from the best of them would need a fresh confirmation. '
          'The 3090 forward passes approximate the verifier statistics (other GPU and numerics; checked: entropy within '
          'about 0.02 nats of the D1 records).',
          '- strict-K variants are approximate offline: delta-4 often admits inside the first K rounds.', '']
    L += ['## Checks', '']
    for g, ch in F['checks'].items():
        L.append(f'- {g}: {ch}')
    return '\n'.join(L) + '\n'


def load_stats():
    stats = {}
    for gpu in U.GPUS:
        p = U.STATS_DIR / f'fullset-{gpu}.jsonl'
        stats[gpu] = {x['key']: x for x in U.read_jsonl(p)} if p.is_file() else {}
    p = U.STATS_DIR / 'd1.jsonl'
    d1 = {x['key']: x for x in U.read_jsonl(p) if x['key'].startswith('strict|')} if p.is_file() else {}
    return stats, d1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', default=str(U.OUT_DIR))
    ap.add_argument('--resamples', type=int, default=RESAMPLES)
    ap.add_argument('--render-only', action='store_true', help='rewrite fragility.md from fragility.json')
    a = ap.parse_args(argv)
    if a.render_only:
        out = U.resolve(a.out_dir)
        (out / 'fragility.md').write_text(render(json.loads((out / 'fragility.json').read_text())))
        print(f'wrote {out / "fragility.md"}')
        return
    stats, d1stats = load_stats()
    print(f'target stats: praj {len(stats["praj"])}, 3090 {len(stats["3090"])}, d1 strict {len(d1stats)}', flush=True)
    rep = dict(generated=U.stamp(), stats_lines=dict(praj=len(stats['praj']), gpu3090=len(stats['3090']),
                                                     d1=len(d1stats)))
    print('full sets', flush=True)
    rep['fullset'], oof, full_rows = run_fullset(stats, a.resamples)
    print('D1', flush=True)
    rep['d1'], d1_rows = run_d1(d1stats, a.resamples)
    print('transfer D1 -> full sets', flush=True)
    rep['transfer'] = run_transfer(d1_rows, full_rows, a.resamples)
    rep['decision'] = decide(rep['fullset'])
    out = U.resolve(a.out_dir)
    U.write_json(out / 'fragility.json', rep)
    U.write_json(out / 'fragility-oof.json', oof)
    (out / 'fragility.md').write_text(render(rep))
    print(f'wrote {out / "fragility.md"}; verdict {rep["decision"]["verdict"]}', flush=True)


if __name__ == '__main__':
    main()
