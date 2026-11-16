"""Overnight 2026-10-29, target line: grade a target arm's full set and write gate G-T (plan section 4).

Phases:
  submit   Math grading on praj (answer_grading; GSM8K and MATH-500 rows from $O/ref/fullset-rows.json, a copy
           of the pinned HF test rows). Code outputs (HumanEval, MBPP) go to $O/to-grade/fullset-<arm>.jsonl for
           the local bwrap bridge. The reference arm is graded the same way when --ref-grades is not given.
  collect  Wait at most --wait-min minutes for $O/graded/fullset-<arm>.jsonl, then compute S1-S4 and write
           $O/decisions/G-T-<arm>.json.

Inputs: --arm-dir $O/fullset/<arm> (the full-set harness with --arm-labels <arm>), --ref-dir (the strict
reference: results/vd-v1-fullset/strict, or $O/fullset/orig-strict when the identity smoke failed),
--ref-grades (per-record grades of the reference: $O/ref/strict-grades.json, the local bwrap grading of
2026-10-27). The math grades of the reference are also recomputed here and compared with --ref-grades.

Gate G-T (strict decoding, pinned drafter, against strict original on the same GPU):
  S1 rounds ratio (sum of rounds, arm / reference) <= 0.95 and its upper 95 % bound <= 0.98;
  S2 accuracy difference >= -1.0 point and its lower 95 % bound > -2.0 points;
  S3 length ratio (sum of output tokens) within [0.95, 1.05];
  S4 (attribution, T1 only): T1 rounds <= 0.97 x T2 rounds (else the gain is self-distillation).
Tokens per round ratio (sum of acceptance lengths / rounds) is reported beside S1. Admissions: n/a (strict).
Intervals: paired bootstrap over prompts, stratified by set (vd_v1_fullset_grade.efficiency and
vd_v1_correctness.paired; 10,000 resamples, seed 0).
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
import vd_v1_correctness as C
import vd_v1_fullset_grade as G

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
MATH_SETS = ('gsm8k', 'math500')
CODE_SETS = ('humaneval', 'mbpp')
SIZES = dict(gsm8k=1319, math500=500, humaneval=164, mbpp=257)


def stamp(t=None):
    t = t or dt.datetime.now(dt.timezone.utc)
    return t.strftime('%Y-%m-%d %H:%M:%S UTC'), t.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def log(message):
    u, i = stamp()
    print(f'[{u} / {i}] {message}', flush=True)


def load_arm(arm_dir):
    """{set: {index: record}} of one arm folder (all shards). The folder name is the arm name in the records."""
    arm_dir = Path(arm_dir)
    out = {}
    for name in DATASETS:
        files = G.shard_files(arm_dir, name)
        info = G.read_shards(files, arm_dir.name, name, SIZES[name])
        out[name] = info['records']
    return out


def complete(recs):
    return all(len(recs[n]) == SIZES[n] for n in DATASETS)


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def grade_math(name, row, text):
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(10)
    try:
        g = answer_grading.GRADERS[name](row, text)
        return dict(passed=bool(g.get('passed')), status=g.get('status'))
    except Timeout:
        return dict(passed=False, status='grader-timeout')
    except Exception as exc:  # noqa: BLE001
        return dict(passed=False, status='grader-error', error=f'{type(exc).__name__}: {exc}'[:200])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def decoder():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))

    def decode(ids):
        cut, _ = C.cut_at_stop(ids)
        return tok.decode(cut, skip_special_tokens=True)
    return decode


def submit(arm, recs, rows, o, decode, tag):
    """Math grades (returned) and the code to-grade file $O/to-grade/fullset-<tag>.jsonl."""
    math, items = {}, []
    for name in DATASETS:
        for index, rec in recs[name].items():
            text = decode(rec['output_ids'])
            row = rows[name]['rows'][index]
            if name in MATH_SETS:
                math[f'{name}|{index}'] = grade_math(name, row, text)
            else:
                items.append(dict(key=f'{name}|{index}', grader=name, row=row, text=text))
    path = Path(o) / 'to-grade' / f'fullset-{tag}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items))
    tmp.replace(path)
    return math, len(items)


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def wait_graded(o, tag, expected, wait_min):
    path = Path(o) / 'graded' / f'fullset-{tag}.jsonl'
    t0 = time.time()
    while expected > 0 and time.time() - t0 < wait_min * 60:
        if path.is_file() and len(read_jsonl(path)) >= expected:
            break
        time.sleep(30)
    got = {r['key']: r for r in read_jsonl(path)}
    return got, round(time.time() - t0)


def graded_table(recs, grades):
    """{set: {index: dict(passed or None, committed_tokens, rounds, output_tokens, completed)}}"""
    out = {}
    for name in DATASETS:
        out[name] = {}
        for index, rec in recs[name].items():
            g = grades.get(f'{name}|{index}')
            out[name][index] = dict(passed=None if g is None else bool(g['passed']), rounds=rec['rounds'],
                                    committed_tokens=sum(rec['acceptance_lengths']), output_tokens=rec['output_tokens'],
                                    completed=bool(rec['completed']), admissions=0, omega_sum=0.0, kl_sum=0.0)
    return out


def ratio_pair(a, b, datasets):
    """Rounds ratio a/b with the bootstrap of vd_v1_fullset_grade (a and b are graded tables)."""
    graded = {'a': a, 'b': b}
    return G.efficiency(graded, 'a', 'b', list(datasets))


def accuracy_pair(a, b, datasets):
    sets = [n for n in datasets if all(a[n][i]['passed'] is not None and b[n][i]['passed'] is not None for i in a[n])]
    graded = {'a': a, 'b': b}
    if not sets:
        return None, []
    return G.comparison(graded, 'a', 'b', sets), sets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('phase', choices=['submit', 'collect'])
    p.add_argument('--arm', required=True)
    p.add_argument('--arm-dir', required=True)
    p.add_argument('--ref-dir', default='results/vd-v1-fullset/strict')
    p.add_argument('--ref-name', default='orig-strict-pinned')
    p.add_argument('--ref-grades', help='per-record grades of the reference (else the reference is graded here)')
    p.add_argument('--o', default=str(common.ROOT / 'results/overnight-1029'))
    p.add_argument('--compare-arm', help='S4: the control arm (T2-rand-lora) for T1')
    p.add_argument('--compare-dir')
    p.add_argument('--wait-min', type=float, default=60)
    a = p.parse_args(argv)
    o = Path(a.o)
    arm_dir = Path(a.arm_dir) if Path(a.arm_dir).is_absolute() else common.ROOT / a.arm_dir
    ref_dir = Path(a.ref_dir) if Path(a.ref_dir).is_absolute() else common.ROOT / a.ref_dir
    recs = load_arm(arm_dir)
    if not complete(recs):
        print(f'SKIP: {arm_dir} is not complete ({ {n: len(recs[n]) for n in DATASETS} })', flush=True)
        return 3
    ref = load_arm(ref_dir)
    if not complete(ref):
        print(f'SKIP: reference {ref_dir} is not complete', flush=True)
        return 3
    for n in DATASETS:
        bad = [i for i in recs[n] if recs[n][i]['input_hash'] != ref[n][i]['input_hash']]
        if bad:
            raise SystemExit(f'{n}: {len(bad)} input hashes differ between {arm_dir} and {ref_dir}')
    rows = json.loads((o / 'ref' / 'fullset-rows.json').read_text())
    gdir = o / 'fullset-grades'
    gdir.mkdir(parents=True, exist_ok=True)
    if a.phase == 'submit':
        decode = decoder()
        math, n_code = submit(a.arm, recs, rows, o, decode, a.arm)
        (gdir / f'{a.arm}-math.json').write_text(json.dumps(math))
        ref_math, n_ref_code = submit(a.ref_name, ref, rows, o, decode, a.ref_name) if not a.ref_grades else \
            ({}, 0)
        if a.ref_grades:  # recompute the reference math grades on praj only to compare with the local grades
            ref_math = {}
            for name in MATH_SETS:
                for index, rec in ref[name].items():
                    ref_math[f'{name}|{index}'] = grade_math(name, rows[name]['rows'][index], decode(rec['output_ids']))
        (gdir / f'{a.ref_name}-math.json').write_text(json.dumps(ref_math))
        log(f'submit {a.arm}: {len(math)} math graded ({sum(g["passed"] for g in math.values())} pass), '
            f'{n_code} code outputs to-grade; reference math {sum(g["passed"] for g in ref_math.values())}/{len(ref_math)} pass')
        return 0
    # collect
    math = json.loads((gdir / f'{a.arm}-math.json').read_text())
    ref_math = json.loads((gdir / f'{a.ref_name}-math.json').read_text())
    n_code = sum(SIZES[n] for n in CODE_SETS)
    code, waited = wait_graded(o, a.arm, n_code, a.wait_min)
    grades = dict(math, **code)
    check = None
    if a.ref_grades:
        local = {f"{r['dataset']}|{r['index']}": r for r in json.loads(Path(a.ref_grades).read_text())['records']}
        ref_grades = {k: dict(passed=bool(v['passed'])) for k, v in local.items()}
        agree = sum(bool(local[k]['passed']) == bool(v['passed']) for k, v in ref_math.items())
        check = dict(reference_math_regraded=len(ref_math), agree_with_local_grades=agree)
        ref_code_waited = 0
    else:
        ref_code, ref_code_waited = wait_graded(o, a.ref_name, n_code, a.wait_min)
        ref_grades = dict(ref_math, **ref_code)
    A = graded_table(recs, grades)
    B = graded_table(ref, ref_grades)
    eff = ratio_pair(A, B, DATASETS)
    acc, acc_sets = accuracy_pair(A, B, DATASETS)
    pooled = eff['pooled']
    S1 = dict(rounds_ratio=pooled['rounds_ratio'], ci=list(pooled['rounds_ci']),
              passed=bool(pooled['rounds_ratio'] <= 0.95 and pooled['rounds_ci'][1] is not None
                          and pooled['rounds_ci'][1] <= 0.98))
    if acc is not None:
        ap = acc['pooled']
        S2 = dict(diff_points=100 * ap['diff'], ci_points=[100 * ap['ci_low'], 100 * ap['ci_high']],
                  arm_pass=ap['x_pass'], ref_pass=ap['y_pass'], n=ap['n'], mcnemar_p=ap['mcnemar_p'], sets=acc_sets,
                  passed=bool(ap['diff'] >= -0.01 - 1e-12 and ap['ci_low'] > -0.02))
    else:
        S2 = dict(passed=False, reason='no graded set')
    S3 = dict(length_ratio=pooled['length_ratio'], ci=list(pooled['length_ci']),
              passed=bool(0.95 <= pooled['length_ratio'] <= 1.05))
    S4 = None
    if a.compare_arm and a.compare_dir:
        cdir = Path(a.compare_dir)
        crecs = load_arm(cdir) if cdir.is_dir() else None
        if crecs and complete(crecs):
            C2 = graded_table(crecs, {})
            e2 = ratio_pair(A, C2, DATASETS)['pooled']
            S4 = dict(control=a.compare_arm, rounds_ratio_vs_control=e2['rounds_ratio'], ci=list(e2['rounds_ci']),
                      passed=bool(e2['rounds_ratio'] <= 0.97))
        else:
            S4 = dict(control=a.compare_arm, passed=None, reason=f'{cdir} missing or not complete')
    per_set = {n: dict(rounds_ratio=eff[n]['rounds_ratio'], rounds_ci=list(eff[n]['rounds_ci']),
                       tokens_per_round_ratio=eff[n]['tokens_per_round_ratio'],
                       length_ratio=eff[n]['length_ratio'],
                       accuracy_diff_points=(100 * acc[n]['diff']) if acc and n in acc else None)
               for n in DATASETS}
    verdict = 'PASS' if (S1['passed'] and S2['passed'] and S3['passed']) else 'FAIL'
    u, i = stamp()
    decision = dict(gate=f'G-T-{a.arm}', plan='docs/overnight-2026-10-29-plan.md section 4',
                    inputs=dict(arm_dir=str(arm_dir), ref_dir=str(ref_dir), ref_grades=a.ref_grades,
                                manifest=json.loads((arm_dir / 'manifest.json').read_text()).get('target_override')
                                if (arm_dir / 'manifest.json').is_file() else None,
                                code_graded=len(code), code_expected=n_code, code_wait_seconds=waited,
                                code_left_out=len(code) < n_code, reference_check=check,
                                reference_code_wait_seconds=ref_code_waited),
                    S1=S1, S2=S2, S3=S3, S4=S4,
                    tokens_per_round=dict(arm=pooled['tokens_per_round_rule'], ref=pooled['tokens_per_round_strict'],
                                          ratio=pooled['tokens_per_round_ratio'], ci=list(pooled['tokens_per_round_ci'])),
                    admissions='n/a (strict decoding)', per_set=per_set, verdict=verdict,
                    note='S4 is attribution only; the gate verdict uses S1-S3.', time_utc=u, time_ist=i)
    out = o / 'decisions' / f'G-T-{a.arm}.json'
    common.write_json(out, decision)
    log(f"G-T-{a.arm}: {verdict} | S1 rounds x{S1['rounds_ratio']:.4f} [{S1['ci'][0]:.4f}, {S1['ci'][1]:.4f}] | "
        f"S2 {S2.get('diff_points', float('nan')):+.2f} pts | S3 length x{S3['length_ratio']:.4f} | "
        f"tokens/round x{pooled['tokens_per_round_ratio']:.4f} | S4 {S4}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
