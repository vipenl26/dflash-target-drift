"""Overnight 2026-10-29, agent B2: gate G-PA for arm PA-delta4 (plan section 7) -> decisions/G-PA.json (CPU only).

Inputs: the PA-delta4 full set (--arm-dir, scripts/ov_b2_pa_fullset.py), the pinned delta-4 full set on the same GPU
(--ref-dir results/vd-v1-fullset/delta-4-k1-m2-ledger), the delta-4 grades (--ref-grades, the local bwrap grading of
2026-10-27 that agent C copied), the PA code grades from the bridge (--graded, keys <label>|<set>|<index>), the
pinned HF rows ($O/ref/fullset-rows.json) and the tail NLL file of scripts/ov_b2_pa_tail_nll.py (--tail-nll).
Math answers of PA are graded here (answer_grading, as agent B's ov_t_fullset_summary). No code is executed.

Criteria (plan section 7, not changed):
  C1 code rounds ratio (HumanEval + MBPP pooled, PA / delta-4) <= 0.85 and its upper 95 % bound <= 0.90;
  C2 graded prefix identical to delta-4 on >= 99 % of code outputs: the output tokens before the first free round
     (post_answer.free_from) equal the delta-4 tokens (an output without a free round must equal delta-4 fully)
     AND the graded program (code_grading.humaneval_program / mbpp_program, built, not run) equals the delta-4
     program (a later block that defines an MBPP tested name would change it);
  C3 code accuracy equal to delta-4 within 1 point (|difference| <= 1.0 point, pooled over the code sets);
  C4 math outputs (GSM8K, MATH-500) identical to delta-4 on >= 99 %.
Reported without a threshold: tail length ratio, tail mean target NLL per token against the delta-4 tail (flag if
worse by more than 0.5 nats), share of tails that do not parse as Python where the delta-4 tail does.
Tail = text after the graded block (scripts/ov_cpu_post_answer.py code_ends "variant"). A tail parses when every
Python block in it (code_grading.python_blocks) parses (ast); a tail without a block parses.
Intervals: 95 % paired bootstrap over prompts, stratified by set (vd_v1_fullset_grade, 10,000 resamples, seed 0).
Verdict: PASS (C1-C4 met), FAIL (one is not met), INCOMPLETE (C1, C2, C4 met but code grades are missing).
"""
import argparse
import datetime as dt
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

import common
import answer_grading
import code_grading
import vd_v1_correctness as C
import vd_v1_fullset_grade as G
import ov_cpu_post_answer as P

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
MATH_SETS = ('gsm8k', 'math500')
CODE_SETS = ('humaneval', 'mbpp')
SIZES = dict(gsm8k=1319, math500=500, humaneval=164, mbpp=257)
RESAMPLES, SEED = 10_000, 0
HONEST = ('This arm leaves the text after the graded answer unverified. It is a speed result on ungraded text, not '
          'an acceptance gain on the answer itself (plan section 7).')


def stamp():
    t = dt.datetime.now(dt.timezone.utc)
    return t.strftime('%Y-%m-%d %H:%M:%S UTC'), t.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def log(message):
    u, i = stamp()
    print(f'[{u} / {i}] {message}', flush=True)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else common.ROOT / path


def read_folder(folder):
    """{set: {index: record}} from the shard files (complete lines; the last duplicate wins)."""
    out = {}
    for name in DATASETS:
        recs = {}
        for f in G.shard_files(folder, name):
            data = Path(f).read_bytes()
            for raw in data[:data.rfind(b'\n') + 1].split(b'\n')[:-1]:
                r = json.loads(raw)
                recs[r['index']] = r
        out[name] = dict(sorted(recs.items()))
    return out


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def grade_math(name, row, text):
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(10)
    try:
        g = answer_grading.GRADERS[name](row, text)
        return bool(g.get('passed'))
    except Timeout:
        return False
    except Exception:  # noqa: BLE001
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def table(recs, grades):
    """graded table of vd_v1_fullset_grade (efficiency, comparison) for one arm."""
    out = {}
    for name in DATASETS:
        out[name] = {}
        for i, r in recs[name].items():
            adm = r.get('admission') or {}
            out[name][i] = dict(passed=grades.get((name, i)), rounds=r['rounds'],
                                committed_tokens=sum(r['acceptance_lengths']), output_tokens=r['output_tokens'],
                                completed=bool(r['completed']), admissions=int(adm.get('admissions') or 0),
                                omega_sum=0.0, kl_sum=0.0)
    return out


def ratio_boot(pairs_by_set, resamples=RESAMPLES, seed=SEED):
    """Ratio of sums sum(a) / sum(b) over prompts, with a stratified paired bootstrap. pairs: [(a, b)]."""
    strata = [np.asarray(v, dtype=float).reshape(-1, 2) for v in pairs_by_set.values() if len(v)]
    if not strata:
        return dict(ratio=None, ci=[None, None], n=0)
    tot = sum(s.sum(axis=0) for s in strata)
    rng = np.random.default_rng(seed)
    sums = np.zeros((resamples, 2))
    for s in strata:
        sums += s[rng.integers(0, len(s), size=(resamples, len(s)))].sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = sums[:, 0] / sums[:, 1]
    r = r[np.isfinite(r)]
    return dict(ratio=float(tot[0] / tot[1]) if tot[1] else None,
                ci=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [None, None],
                n=int(sum(len(s) for s in strata)), sum_a=float(tot[0]), sum_b=float(tot[1]))


def mean_diff_boot(rows_by_set, resamples=RESAMPLES, seed=SEED):
    """(sum a_num / sum a_den) - (sum b_num / sum b_den); rows: [(a_num, a_den, b_num, b_den)]."""
    strata = [np.asarray(v, dtype=float).reshape(-1, 4) for v in rows_by_set.values() if len(v)]
    if not strata:
        return dict(a=None, b=None, diff=None, ci=[None, None], n=0)
    tot = sum(s.sum(axis=0) for s in strata)
    rng = np.random.default_rng(seed)
    sums = np.zeros((resamples, 4))
    for s in strata:
        sums += s[rng.integers(0, len(s), size=(resamples, len(s)))].sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        d = sums[:, 0] / sums[:, 1] - sums[:, 2] / sums[:, 3]
    d = d[np.isfinite(d)]
    a = tot[0] / tot[1] if tot[1] else None
    b = tot[2] / tot[3] if tot[3] else None
    return dict(a=a, b=b, diff=(a - b) if a is not None and b is not None else None,
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else [None, None],
                n=int(sum(len(s) for s in strata)), a_tokens=float(tot[1]), b_tokens=float(tot[3]))


def tail_parses(text):
    blocks = code_grading.python_blocks(text)
    return all(code_grading.parses(code) for code, _ in blocks)


def program(name, row, text):
    try:
        if name == 'humaneval':
            return code_grading.humaneval_program(row, text)[0]
        return code_grading.mbpp_program(row, text)[0]
    except Exception as exc:  # noqa: BLE001
        return f'<error {type(exc).__name__}>'


def eff_view(e):
    return dict(rounds_ratio=e['rounds_ratio'], rounds_ci=list(e['rounds_ci']),
                tokens_per_round_pa=e['tokens_per_round_rule'], tokens_per_round_delta4=e['tokens_per_round_strict'],
                tokens_per_round_ratio=e['tokens_per_round_ratio'], tokens_per_round_ci=list(e['tokens_per_round_ci']),
                length_ratio=e['length_ratio'], length_ci=list(e['length_ci']), n=e['n'],
                rounds_pa=e['sums']['rule_rounds'], rounds_delta4=e['sums']['strict_rounds'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--arm-dir', required=True)
    p.add_argument('--ref-dir', default='results/vd-v1-fullset/delta-4-k1-m2-ledger')
    p.add_argument('--ref-grades', required=True, help='grades of the delta-4 full set (records: dataset, index, passed)')
    p.add_argument('--graded', required=True, help='bridge output for the PA code outputs (key <label>|<set>|<index>)')
    p.add_argument('--rows', required=True, help='$O/ref/fullset-rows.json (pinned HF rows)')
    p.add_argument('--tail-nll', help='output of ov_b2_pa_tail_nll.py')
    p.add_argument('--output', required=True, help='decision file (decisions/G-PA.json)')
    p.add_argument('--wait-min', type=float, default=60, help='wait at most this long for the code grades')
    p.add_argument('--allow-partial', action='store_true', help='smoke: compare the prompts that both folders hold')
    a = p.parse_args(argv)
    arm_dir, ref_dir = resolve(a.arm_dir), resolve(a.ref_dir)
    pa, d4 = read_folder(arm_dir), read_folder(ref_dir)
    counts = {n: len(pa[n]) for n in DATASETS}
    if not a.allow_partial and any(counts[n] != SIZES[n] for n in DATASETS):
        print(f'SKIP: {arm_dir} is not complete ({counts})', flush=True)
        return 3
    for n in DATASETS:
        missing = [i for i in pa[n] if i not in d4[n]]
        bad = [i for i in pa[n] if i in d4[n] and pa[n][i]['input_hash'] != d4[n][i]['input_hash']]
        if bad or missing:
            raise SystemExit(f'{n}: {len(bad)} input hashes differ, {len(missing)} prompts missing in {ref_dir}')
        d4[n] = {i: d4[n][i] for i in pa[n]}  # paired prompts only
    rows = json.loads(Path(a.rows).read_text())
    label = arm_dir.name

    def decode_fn():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(common.BASE))
        return (lambda ids: tok.decode(ids, skip_special_tokens=True))
    decode = decode_fn()

    # ---- C4 and C2: identity
    math_same = [(n, i, pa[n][i]['output_ids'] == d4[n][i]['output_ids']) for n in MATH_SETS for i in pa[n]]
    code_rows, prefix_same, prog_same = [], [], []
    for n in CODE_SETS:
        for i in pa[n]:
            r, q = pa[n][i], d4[n][i]
            info = r.get('post_answer') or {}
            f = info.get('free_from')
            a_ids, b_ids = r['output_ids'], q['output_ids']
            same = (a_ids == b_ids) if f is None else (len(b_ids) >= f and a_ids[:f] == b_ids[:f])
            row = rows[n]['rows'][i]
            ta = decode(C.cut_at_stop(a_ids)[0])
            tb = decode(C.cut_at_stop(b_ids)[0])
            same_prog = program(n, row, ta) == program(n, row, tb)
            prefix_same.append(same and same_prog)
            prog_same.append(same_prog)
            code_rows.append(dict(set=n, index=i, free_from=f, free_rounds=info.get('free_rounds'),
                                  free_admissions=info.get('free_admissions'), eos_blocked=info.get('eos_blocked'),
                                  prefix_identical=same and same_prog, token_prefix_identical=same,
                                  program_identical=same_prog, text_pa=ta, text_d4=tb,
                                  T_pa=len(C.cut_at_stop(a_ids)[0]), T_d4=len(C.cut_at_stop(b_ids)[0]),
                                  completed_pa=bool(r['completed']), completed_d4=bool(q['completed'])))
    n_code = len(code_rows)
    C2 = dict(identical=int(sum(prefix_same)), outputs=n_code,
              share=sum(prefix_same) / n_code if n_code else None,
              program_identical=int(sum(prog_same)),
              token_prefix_identical=int(sum(c['token_prefix_identical'] for c in code_rows)),
              definition='token prefix before free_from equal AND graded program equal',
              not_identical=[[c['set'], c['index']] for c in code_rows if not c['prefix_identical']][:50])
    C2['met'] = bool(n_code and C2['share'] >= 0.99)
    n_math = len(math_same)
    C4 = dict(identical=int(sum(s for _, _, s in math_same)), outputs=n_math,
              share=sum(s for _, _, s in math_same) / n_math if n_math else None,
              not_identical=[[n, i] for n, i, s in math_same if not s][:50])
    C4['met'] = bool(n_math and C4['share'] >= 0.99)

    # ---- grades: delta-4 (pinned file), PA math (here), PA code (bridge)
    ref = json.loads(Path(a.ref_grades).read_text())
    ref_grades = {(r['dataset'], r['index']): bool(r['passed']) for r in ref['records']}
    pa_grades = {}
    for n in MATH_SETS:
        for i, r in pa[n].items():
            if r['output_ids'] == d4[n][i]['output_ids'] and (n, i) in ref_grades:
                pa_grades[(n, i)] = ref_grades[(n, i)]  # identical text, identical grade
            else:
                pa_grades[(n, i)] = grade_math(n, rows[n]['rows'][i], decode(C.cut_at_stop(r['output_ids'])[0]))
    need = n_code
    t0 = time.time()
    graded_path = Path(a.graded)
    while need and time.time() - t0 < a.wait_min * 60:
        if len(read_jsonl(graded_path)) >= need:
            break
        time.sleep(30)
    waited = round(time.time() - t0)
    code_grades = {}
    for g in read_jsonl(graded_path):
        lab, n, i = g['key'].split('|')
        if lab == label and n in CODE_SETS and int(i) in pa[n]:
            code_grades[(n, int(i))] = bool(g['passed'])
    pa_grades.update(code_grades)
    A_tab, B_tab = table(pa, pa_grades), table(d4, ref_grades)

    # ---- C1: rounds
    eff = G.efficiency({'a': A_tab, 'b': B_tab}, 'a', 'b', list(DATASETS))
    eff_code = G.efficiency({'a': A_tab, 'b': B_tab}, 'a', 'b', list(CODE_SETS))
    pooled = eff_code['pooled']
    C1 = dict(rounds_ratio=pooled['rounds_ratio'], ci=list(pooled['rounds_ci']),
              met=bool(pooled['rounds_ratio'] is not None and pooled['rounds_ratio'] <= 0.85
                       and pooled['rounds_ci'][1] is not None and pooled['rounds_ci'][1] <= 0.90))

    # ---- C3: code accuracy
    have = {n: [i for i in pa[n] if pa_grades.get((n, i)) is not None and ref_grades.get((n, i)) is not None]
            for n in DATASETS}
    acc = {}
    for sets, key in ((CODE_SETS, 'code'), (MATH_SETS, 'math'), (DATASETS, 'all')):
        xs = {n: [pa_grades[(n, i)] for i in have[n]] for n in sets}
        ys = {n: [ref_grades[(n, i)] for i in have[n]] for n in sets}
        if sum(len(v) for v in xs.values()):
            s = C.paired(xs, ys)
            acc[key] = dict(n=s['n'], pa_pass=s['x_pass'], delta4_pass=s['y_pass'], pa_acc=s['x_acc'],
                            delta4_acc=s['y_acc'], diff_points=100 * s['diff'],
                            ci_points=[None if s['ci_low'] is None else 100 * s['ci_low'],
                                       None if s['ci_high'] is None else 100 * s['ci_high']],
                            pa_only=s['x_only'], delta4_only=s['y_only'], mcnemar_p=s['mcnemar_p'])
    per_set_acc = {}
    for n in DATASETS:
        if have[n]:
            s = C.paired({n: [pa_grades[(n, i)] for i in have[n]]}, {n: [ref_grades[(n, i)] for i in have[n]]})
            per_set_acc[n] = dict(n=s['n'], diff_points=100 * s['diff'], pa_acc=s['x_acc'], delta4_acc=s['y_acc'])
    code_complete = len(code_grades) == n_code and n_code > 0
    if code_complete and 'code' in acc:
        C3 = dict(acc['code'], met=bool(abs(acc['code']['diff_points']) <= 1.0 + 1e-9))
    else:
        C3 = dict(met=None, reason=f'code grades missing: {len(code_grades)} of {n_code} after {waited} s')
    # grade differences where the graded programs are the same (grader noise)
    noise = [[c['set'], c['index']] for c in code_rows if c['program_identical'] and (c['set'], c['index']) in code_grades
             and ref_grades.get((c['set'], c['index'])) is not None
             and code_grades[(c['set'], c['index'])] != ref_grades[(c['set'], c['index'])]]

    # ---- tails
    tail_len = {n: [] for n in CODE_SETS}
    parse = dict(both=0, d4_ok=0, d4_ok_pa_fail=0, pa_ok_d4_fail=0)
    tail_rows = []
    for c in code_rows:
        n, i = c['set'], c['index']
        row = rows[n]['rows'][i]
        _, ga = P.code_ends(n, c['text_pa'], row)
        _, gb = P.code_ends(n, c['text_d4'], row)
        if ga is None or gb is None:
            continue
        ids_a = C.cut_at_stop(pa[n][i]['output_ids'])[0]
        ids_b = C.cut_at_stop(d4[n][i]['output_ids'])[0]
        Aa, Ab = P.char_to_token(decode, ids_a, ga), P.char_to_token(decode, ids_b, gb)
        if Aa is None or Ab is None:
            continue
        la, lb = len(ids_a) - Aa - 1, len(ids_b) - Ab - 1
        tail_len[n].append((la, lb))
        oka, okb = tail_parses(c['text_pa'][ga:]), tail_parses(c['text_d4'][gb:])
        parse['both'] += 1
        parse['d4_ok'] += okb
        parse['d4_ok_pa_fail'] += okb and not oka
        parse['pa_ok_d4_fail'] += oka and not okb
        tail_rows.append(dict(set=n, index=i, tail_pa=la, tail_d4=lb, parses_pa=oka, parses_d4=okb,
                              free=c['free_from'] is not None))
    tail_ratio = ratio_boot(tail_len)
    parse['share_pa_fails_where_d4_parses'] = parse['d4_ok_pa_fail'] / parse['d4_ok'] if parse['d4_ok'] else None
    nll = None
    if a.tail_nll and Path(a.tail_nll).is_file():
        T = json.loads(Path(a.tail_nll).read_text())
        by = {(r['side'], r['dataset'], r['index']): r for r in T['records']}
        rows_nll = {n: [] for n in CODE_SETS}
        for n in CODE_SETS:
            for i in pa[n]:
                x, y = by.get(('arm', n, i)), by.get(('ref', n, i))
                if x and y and x['tail_tokens'] and y['tail_tokens']:
                    rows_nll[n].append((x['tail_nll_sum'], x['tail_tokens'], y['tail_nll_sum'], y['tail_tokens']))
        nll = mean_diff_boot(rows_nll)
        nll['flag_worse_by_more_than_0.5_nats'] = bool(nll['diff'] is not None and nll['diff'] > 0.5)
        nll['file'] = str(a.tail_nll)
    free = [c for c in code_rows if c['free_from'] is not None]
    free_stats = dict(code_outputs=n_code, with_free_mode=len(free),
                      free_admissions=int(sum(c['free_admissions'] or 0 for c in free)),
                      free_rounds=int(sum(c['free_rounds'] or 0 for c in free)),
                      eos_blocked_rounds=int(sum(c['eos_blocked'] or 0 for c in free)),
                      cap_hits_pa=int(sum(not c['completed_pa'] for c in code_rows)),
                      cap_hits_delta4=int(sum(not c['completed_d4'] for c in code_rows)),
                      math_outputs_with_free_mode=int(sum(1 for n in MATH_SETS for r in pa[n].values()
                                                          if (r.get('post_answer') or {}).get('free_from') is not None)))
    met = [C1['met'], C2['met'], C4['met']]
    if all(met) and C3['met'] is True:
        verdict = 'PASS'
    elif not all(met) or C3['met'] is False:
        verdict = 'FAIL'
    else:
        verdict = 'INCOMPLETE'
    u, i = stamp()
    decision = dict(
        gate='G-PA', plan='docs/overnight-2026-10-29-plan.md section 7 (addendum 2026-10-28 22:25 UTC)',
        arm=label, verdict=verdict,
        criteria=dict(C1_code_rounds=C1, C2_graded_prefix_identity=C2, C3_code_accuracy=C3, C4_math_identity=C4),
        rounds=dict(code_pooled=eff_view(pooled), all_pooled=eff_view(eff['pooled']),
                    per_set={n: eff_view(eff[n]) for n in DATASETS}),
        accuracy=dict(pooled=acc, per_set=per_set_acc, grader_noise_same_program_other_grade=noise),
        tails=dict(definition='text after the graded block (ov_cpu_post_answer code_ends variant); tokens after the '
                              'token that holds its last character, stop token cut',
                   length_ratio=tail_ratio, per_set_length_ratio={n: ratio_boot({n: tail_len[n]}) for n in CODE_SETS},
                   target_nll_per_token=nll, parse=parse, flags=dict(
                       nll_worse_by_more_than_0_5_nats=None if nll is None else nll['flag_worse_by_more_than_0.5_nats'],
                       length_and_parse='reported without a threshold')),
        free_mode=free_stats,
        inputs=dict(arm_dir=str(arm_dir), ref_dir=str(ref_dir), ref_grades=a.ref_grades, graded=str(graded_path),
                    code_graded=len(code_grades), code_expected=n_code, code_wait_seconds=waited,
                    partial=bool(a.allow_partial), prompts=counts,
                    manifest_post_answer=(json.loads((arm_dir / 'manifest.json').read_text())['settings'].get('post_answer')
                                          if (arm_dir / 'manifest.json').is_file() else None)),
        honest_framing=HONEST, time_utc=u, time_ist=i)
    common.write_json(Path(a.output), decision)
    common.write_json(Path(a.output).with_name(Path(a.output).stem + '-rows.json'),
                      dict(code=[{k: v for k, v in c.items() if not k.startswith('text_')} for c in code_rows],
                           tails=tail_rows))
    log(f"G-PA: {verdict} | C1 code rounds x{C1['rounds_ratio']:.4f} [{C1['ci'][0]:.4f}, {C1['ci'][1]:.4f}] "
        f"met {C1['met']} | C2 prefix {C2['identical']}/{C2['outputs']} met {C2['met']} | C3 {C3.get('diff_points')} "
        f"met {C3['met']} | C4 math {C4['identical']}/{C4['outputs']} met {C4['met']} | tail length "
        f"x{tail_ratio['ratio']} | tail NLL diff {None if nll is None else nll['diff']} | parse {parse}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
