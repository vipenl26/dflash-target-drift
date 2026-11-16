"""Overnight 2026-10-29 (Q4): 15-line summary of the three CPU analyses, from their JSON outputs.

Reads results/overnight-1029/cpu/{fragility,rollback,post-answer}.json and target-stats/summary.json.
Writes results/overnight-1029/cpu/summary.md (short ASD-STE100 sentences, numbers with intervals, UTC and IST).
"""
import json

import ov_cpu_common as U


def pct(x, nd=1):
    return f'{100 * x:.{nd}f}%'


def main():
    d = U.OUT_DIR
    F = json.loads((d / 'fragility.json').read_text())
    R = json.loads((d / 'rollback.json').read_text())
    P = json.loads((d / 'post-answer.json').read_text())
    G = json.loads((d / 'target-stats' / 'summary.json').read_text())[-1]
    full, d1, tr, dec = F['fullset'], F['d1'], F['transfer'], F['decision']
    c = full['concordance']
    cl = d1['clustering']['pooled']
    V = {k: v['models']['logistic'] for k, v in full['variants'].items()}
    exact = {k: v for k, v in V.items() if full['variants'][k]['exact']}
    best = max(V.items(), key=lambda kv: kv[1]['auc'])
    best_x = max(exact.items(), key=lambda kv: kv[1]['auc'])
    gains = [m['gain_auc_same_score'] for m in V.values()]
    h10 = [m['policy']['10%']['pooled']['harm_avoided'] for m in V.values()]
    g10 = [m['policy']['10%']['pooled']['gain_lost'] for m in V.values()]
    # cells that meet the policy rule on point estimates with the optimistic round count
    cells = []
    for k, m in V.items():
        for q, e in m['policy'].items():
            p = e['pooled']
            if p['cut_kept'] >= 0.70 and p['loss_recovered'] >= 0.50:
                pess = e.get('pessimistic_rounds', {}).get('cut_kept')
                cells.append(f'{k} at {q} (kept {pct(p["cut_kept"], 0)}'
                             + (f', {pct(pess, 0)} pessimistic' if pess is not None else '')
                             + f'; recovered {pct(p["loss_recovered"], 0)} '
                             f'[{pct(e["pooled_ci"]["loss_recovered"][0], 0)}, {pct(e["pooled_ci"]["loss_recovered"][1], 0)}])')
    d1auc = [v['models']['logistic']['auc'] for v in d1['variants'].values()]
    tra = [v['auc'] for v in tr.values()]
    orc = [o['auc_other_flip'] for o in full['oracle_noncausal'].values()]
    Rm = R['models']
    b = R['balk']
    res = P['results']

    def cut(gpu, arm, which, name):
        return res[gpu][arm][which][name]['cut_upper']

    D4 = U.DELTA4
    hp, ht = cut('praj', D4, 'primary', 'humaneval'), cut('3090', D4, 'primary', 'humaneval')
    mp, mt = cut('praj', D4, 'primary', 'mbpp'), cut('3090', D4, 'primary', 'mbpp')
    gs = [cut(g, D4, 'primary', 'gsm8k')['point'] for g in U.GPUS]
    ma = [cut(g, D4, 'primary', 'math500')['point'] for g in U.GPUS]
    var = [cut(g, D4, 'variant', n)['point'] for g in U.GPUS for n in U.CODE_SETS]
    parts = G['parts']
    lines = [
        f'# Q4 CPU summary (agent A), {U.stamp()}', '',
        f'1. Inputs: the existing praj and 3090 full sets (2240 prompts each) and the D1 branches (10,212). No praj job. '
        f'The 3090 did forward passes only: {G["started"]} to {G["finished"]}, {G["gpu_minutes"]:.0f} min '
        f'(plus a 0.5 min smoke test just before).',
        f'2. Harm is a prompt property. {c["harm_both"]} prompts lose on both GPUs; {c["harm_both_expected_if_independent"]:.1f} '
        f'are expected by chance (odds ratio {c["odds_ratio"]:.0f} [{c["odds_ratio_ci"][0]:.0f}, {c["odds_ratio_ci"][1]:.0f}]).',
        f'3. D1 agrees: {cl["prompts_with_2plus"]} prompts have 2 or more harm branches; {cl["expected_2plus"]:.1f} are '
        f'expected by chance (p {cl["p_value"]:.4f}).',
        f'4. Task 1 verdict: {dec["verdict"]}. The best full-set AUC for harm is {best[1]["auc"]:.3f} '
        f'[{best[1]["auc_ci"][0]:.3f}, {best[1]["auc_ci"][1]:.3f}] ({best[0]}'
        f'{", approximate" if not full["variants"][best[0]]["exact"] else ""}). The best exact gate gets {best_x[1]["auc"]:.3f} '
        f'[{best_x[1]["auc_ci"][0]:.3f}, {best_x[1]["auc_ci"][1]:.3f}] ({best_x[0]}). The rule needs 0.65.',
        f'5. The same scores also predict gains (gain AUC {min(gains):.2f} to {max(gains):.2f}). Thus a gate removes about '
        f'as many gains as losses: at 10% gated, {min(h10)} to {max(h10)} harms avoided and {min(g10)} to {max(g10)} gains lost.',
        '6. No exact gate keeps 70% of the round cut and recovers 50% of the loss. '
        + (('Cells that meet it on point values: ' + '; '.join(cells) + '. These are approximate or noisy.')
           if cells else 'No cell meets it.'),
        f'7. On D1 the multi-branch label is predictable (AUC {min(d1auc):.2f} to {max(d1auc):.2f}). A D1-trained gate gets '
        f'only {min(tra):.2f} to {max(tra):.2f} on the full sets. One decode is a noisy sample of fragility: even the '
        f'other-GPU flip (not causal) gets only {min(orc):.2f} to {max(orc):.2f}.',
        f'8. Power: about 90 harm events per GPU, and a net loss of only 10 (praj) and 19 (3090) prompts. The '
        f'"loss recovered" ratio has an interval wider than +-100 points.',
        '9. Task 2 is partly possible. The branches hold the next-round acceptance length (exact). The target entropy '
        'and margin were rebuilt on the 3090. The drafter-side gap of a balked next round is missing: branch lines '
        'have no per-round "rounds" field.',
        f'10. Rollback: no signal. Within-prompt AUC is {Rm["N: next round"]["within_prompt"]:.3f} '
        f'[{Rm["N: next round"]["within_ci"][0]:.3f}, {Rm["N: next round"]["within_ci"][1]:.3f}] for the next-round features '
        f'and {Rm["A: admission time"]["within_prompt"]:.3f} [{Rm["A: admission time"]["within_ci"][0]:.3f}, '
        f'{Rm["A: admission time"]["within_ci"][1]:.3f}] at admission time. Harm after a balk is {pct(b["harm_after_balk"], 2)}, '
        f'after no balk {pct(b["harm_after_no_balk"], 2)} (difference {b["diff_pts"]:+.2f} pts [{b["diff_ci_pts"][0]:+.2f}, '
        f'{b["diff_ci_pts"][1]:+.2f}]).',
        f'11. The missing gap needs about {R["collection"]["hours_strict_pass"]:.2f} h of praj decoding (strict-pass '
        'branches, stop after round r + 2). Its expected value is low.',
        f'12. Task 3: after the last box, math has few rounds left. On delta-4 outputs the extra round cut is at most '
        f'{pct(min(gs))} to {pct(max(gs))} (GSM8K) and {pct(min(ma))} to {pct(max(ma))} (MATH-500).',
        f'13. Code has a long tail after the answer. Extra cut on delta-4 outputs (upper bound, same length): HumanEval '
        f'{pct(hp["point"])} [{pct(hp["ci"][0])}, {pct(hp["ci"][1])}] (praj) and {pct(ht["point"])} (3090); MBPP '
        f'{pct(mp["point"])} [{pct(mp["ci"][0])}, {pct(mp["ci"][1])}] and {pct(mt["point"])}. Measured from the graded '
        f'block it is {pct(min(var), 0)} to {pct(max(var), 0)}.',
        f'14. Task 3 verdict: {P["decision"]["verdict"].lower()}, on code only. Use the end of the graded block (known '
        'online, safe for the grade). Report the quality of the text after the answer, because it becomes unverified '
        'drafter text.',
        '15. Files: fragility.{json,md}, fragility-oof.json, rollback.{json,md}, post-answer.{json,md}, target-stats/, '
        'this file. Scripts: scripts/ov_cpu_*.py. Tests: tests/test_ov_cpu.py.',
    ]
    (d / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f'wrote {d / "summary.md"}')


if __name__ == '__main__':
    main()
