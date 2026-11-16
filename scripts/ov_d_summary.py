"""Overnight 2026-10-29, Q3 (agent C): the G-R gate of the drafter relaxed line.

Plan (docs/overnight-2026-10-29-plan.md, section 4), G-R, per drafter arm R1-relaxcut and R2-relaxset, under
delta-4-k1-m2-ledger, against drafter-auf under the same rule:

* rounds ratio (arm-delta4 / auf-delta4, pooled over the paired prompts of the four sets) <= 0.97 with the
  upper bound of the 95 % paired bootstrap interval < 1.00;
* accuracy within 1 point of the pinned delta-4 full set (results/vd-v1-fullset, pinned drafter). Read here
  as: pooled difference (arm - pinned) >= -1.0 point. An improvement does not fail. The record also gives
  the two-sided reading |difference| <= 1.0 point;
* strict tokens per round (arm-strict / auf-strict) >= 0.98.

Beside the gate the record has tokens per round, length, admissions per 100 committed tokens and the
KL-equivalent drift per token as the admission hook reports them, for every arm.

Intervals: 95 % percentile bootstrap over prompts, stratified by set, paired (10,000 resamples, seed 0;
the vd-v1 full-set functions). Accuracy: math (gsm8k, math500) graded here with answer_grading; code
(humaneval, mbpp) from the bridge files graded/<name>.jsonl (graded in bwrap on the local machine). Without
code grades the accuracy criterion is math-only and the verdict says that code is pending.

Verdicts: PASS (every criterion met, code graded), PASS-MATH-ONLY (rounds and strict met, math accuracy met,
code pending), FAIL (a computed criterion failed), INCOMPLETE (an arm folder is not complete).
"""
import argparse
import datetime as dt
import json
import re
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
SET_SIZES = dict(gsm8k=1319, math500=500, humaneval=164, mbpp=257)
SHARD_RE = re.compile(r'^(?P<dataset>.+)\.shard(?P<k>\d+)of(?P<n>\d+)\.jsonl$')
GATE_ROUNDS, GATE_ROUNDS_HIGH, GATE_ACC, GATE_STRICT = 0.97, 1.00, -0.01, 0.98


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return dict(utc=now.strftime('%Y-%m-%d %H:%M:%S UTC'), ist=now.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))


def read_folder(folder):
    """{set: {index: record}} from <folder>/<set>.shard<K>of<N>.jsonl (complete lines; the last duplicate wins)."""
    out = {name: {} for name in DATASETS}
    folder = Path(folder)
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob('*.jsonl')):
        m = SHARD_RE.match(path.name)
        if not m or m['dataset'] not in out:
            continue
        data = path.read_bytes()
        for raw in data[:data.rfind(b'\n') + 1].split(b'\n'):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get('dataset') == m['dataset'] and isinstance(rec.get('index'), int):
                out[m['dataset']][rec['index']] = rec
    return out


def complete(recs):
    return all(len(recs[n]) == SET_SIZES[n] for n in DATASETS)


def counts(recs):
    return {n: len(recs[n]) for n in DATASETS}


def metric_records(recs):
    """{set: {index: efficiency fields}} (G.record_metrics plus output_tokens)."""
    return {n: {i: dict(output_tokens=r['output_tokens'], input_hash=r['input_hash'], **G.record_metrics(r))
                for i, r in recs[n].items()} for n in DATASETS}


def check_hashes(named):
    """The same (set, index) must carry the same input hash in every folder."""
    bad = []
    for n in DATASETS:
        seen = {}
        for name, recs in named.items():
            for i, r in recs[n].items():
                h = seen.setdefault(i, (name, r['input_hash']))
                if h[1] != r['input_hash']:
                    bad.append(f'{n}[{i}] {name} vs {h[0]}')
    return bad


def ci(pair):
    return None if pair is None or pair[0] is None else [round(pair[0], 4), round(pair[1], 4)]


def eff(metrics, x, y):
    """x over y: G.efficiency (paired, stratified), pooled and per set, rounded."""
    out = G.efficiency({x: metrics[x], y: metrics[y]}, x, y, list(DATASETS))

    def cell(c):
        return dict(n=c['n'], rounds_ratio=c['rounds_ratio'], rounds_ci=ci(c['rounds_ci']),
                    tokens_per_round_ratio=c['tokens_per_round_ratio'], tokens_per_round_ci=ci(c['tokens_per_round_ci']),
                    length_ratio=c['length_ratio'], length_ci=ci(c['length_ci']),
                    tokens_per_round_x=c['tokens_per_round_rule'], tokens_per_round_y=c['tokens_per_round_strict'],
                    x_admissions_per_100=c['rule']['admissions_per_100'], y_admissions_per_100=c['strict']['admissions_per_100'],
                    x_kl_eq_per_token=c['rule']['kl_eq_per_token'], y_kl_eq_per_token=c['strict']['kl_eq_per_token'],
                    x_mean_omega=c['rule']['mean_omega'], y_mean_omega=c['strict']['mean_omega'])
    return dict(x=x, y=y, pooled=cell(out['pooled']), sets={n: cell(out[n]) for n in DATASETS})


def identical_outputs(a, b):
    same = total = 0
    for n in DATASETS:
        for i in set(a[n]) & set(b[n]):
            total += 1
            same += a[n][i]['output_ids'] == b[n][i]['output_ids']
    return dict(compared=total, identical=same)


class MathGrader:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
        self.rows = {n: C.load_rows(n)[0] for n in MATH_SETS}
        self.cache = {}

    def grade(self, recs):
        """{set: {index: passed}} for the math sets."""
        out = {}
        for n in MATH_SETS:
            out[n] = {}
            for i, r in recs[n].items():
                ids, _ = C.cut_at_stop(r['output_ids'])
                text = self.tok.decode(ids, skip_special_tokens=True)
                key = (n, i, text)
                if key not in self.cache:
                    try:
                        self.cache[key] = bool(answer_grading.GRADERS[n](self.rows[n][i], text).get('passed'))
                    except Exception:  # noqa: BLE001 - a grader error counts as a fail, as in vd_v1_fullset_grade
                        self.cache[key] = False
                out[n][i] = self.cache[key]
        return out


def read_graded(path, recs):
    """{set: {index: passed}} for the code sets from a bridge file; None if the file is missing.

    A line has key "<arm>|<set>|<index>" (ov_d_tools.py to-grade) and passed; dataset and index fields, when
    present, win over the key. A line with an input_hash that differs from the record is an error.
    """
    path = Path(path)
    if not path.is_file():
        return None
    out = {n: {} for n in CODE_SETS}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        n, i = g.get('dataset'), g.get('index')
        if (n is None or i is None) and isinstance(g.get('key'), str) and g['key'].count('|') >= 2:
            _, n, i = g['key'].rsplit('|', 2)
            i = int(i)
        if n not in CODE_SETS:
            continue
        r = recs[n].get(i)
        if r is None:
            continue
        if g.get('input_hash') not in (None, r['input_hash']):
            raise ValueError(f'{path}: {n}[{i}] input hash differs from the full-set record')
        out[n][i] = bool(g.get('passed'))
    return out


def pinned_grades(path):
    """{set: {index: passed}} from the local grades file of the pinned delta-4 run (vd_v1_fullset_grade output)."""
    data = json.loads(Path(path).read_text())
    out = {n: {} for n in DATASETS}
    for r in data['records']:
        out[r['dataset']][r['index']] = bool(r['passed'])
    return out


def acc_compare(xg, yg, sets):
    """Paired accuracy x - y over `sets` (prompts both hold), per set and pooled (C.paired)."""
    xs, ys = {}, {}
    for n in sets:
        idx = sorted(set(xg.get(n, {})) & set(yg.get(n, {})))
        xs[n] = [xg[n][i] for i in idx]
        ys[n] = [yg[n][i] for i in idx]
    res = {n: C.paired({n: xs[n]}, {n: ys[n]}) for n in sets}
    res['pooled'] = C.paired(xs, ys)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fullset-dir', required=True, help='$O/fullset (arm folders)')
    p.add_argument('--arms', nargs='+', default=['R1-relaxcut', 'R2-relaxset'])
    p.add_argument('--reference', default='auf', help='drafter-auf arm prefix: <ref>-delta4 and <ref>-strict')
    p.add_argument('--pinned-dir', default='results/vd-v1-fullset/delta-4-k1-m2-ledger')
    p.add_argument('--pinned-strict-dir', default='results/vd-v1-fullset/strict')
    p.add_argument('--pinned-grades', help='grades-delta-4-k1-m2-ledger.json of the pinned run (all four sets)')
    p.add_argument('--graded-dir', required=True, help='$O/graded (bridge output: <arm folder>.jsonl)')
    p.add_argument('--wait-min', type=float, default=60.0, help='wait at most this long for the code grades')
    p.add_argument('--decisions-dir', required=True)
    p.add_argument('--output', required=True, help='summary JSON (all numbers)')
    a = p.parse_args()
    root = Path(a.fullset_dir)
    started = time.time()
    names = {}
    for arm in a.arms + [a.reference]:
        for rule in ('delta4', 'strict'):
            names[f'{arm}-{rule}'] = root / f'{arm}-{rule}'
    recs = {k: read_folder(v) for k, v in names.items()}
    recs['pinned-delta4'] = read_folder(common.ROOT / a.pinned_dir)
    recs['pinned-strict'] = read_folder(common.ROOT / a.pinned_strict_dir)
    status = {k: dict(folder=str(names.get(k, '')), counts=counts(v), complete=complete(v)) for k, v in recs.items()}
    for k, v in status.items():
        print(f'{k}: {v["counts"]} complete {v["complete"]}', flush=True)
    bad = check_hashes({k: v for k, v in recs.items() if any(len(v[n]) for n in DATASETS)})
    if bad:
        raise SystemExit(f'input hashes differ across folders: {bad[:5]}')
    metrics = {k: metric_records(v) for k, v in recs.items()}

    # Code grades: wait for the bridge files of the delta-4 arms (at most --wait-min minutes).
    want = [f'{arm}-delta4' for arm in a.arms + [a.reference]]
    graded_dir = Path(a.graded_dir)
    deadline = started + 60 * a.wait_min
    while True:
        have = [w for w in want if (graded_dir / f'{w}.jsonl').is_file()]
        if len(have) == len(want) or time.time() >= deadline:
            break
        print(f'waiting for code grades: have {have} of {want}', flush=True)
        time.sleep(60)
    waited_min = (time.time() - started) / 60
    math = MathGrader()
    grades = {}
    for k in want + ['pinned-delta4']:
        g = math.grade(recs[k])
        code = read_graded(graded_dir / f'{k}.jsonl', recs[k]) if k != 'pinned-delta4' else None
        g.update(code or {})
        grades[k] = dict(g=g, code=code is not None)
    pinned_file = None
    if a.pinned_grades and Path(a.pinned_grades).is_file():
        pg = pinned_grades(a.pinned_grades)
        agree = sum(pg[n].get(i) == v for n in MATH_SETS for i, v in grades['pinned-delta4']['g'][n].items())
        total = sum(len(grades['pinned-delta4']['g'][n]) for n in MATH_SETS)
        pinned_file = dict(path=str(a.pinned_grades), math_regrade_agreement=f'{agree}/{total}')
        for n in CODE_SETS:
            grades['pinned-delta4']['g'][n] = pg[n]
        grades['pinned-delta4']['code'] = True
        print(f'pinned grades file: math regrade agreement {agree}/{total}', flush=True)

    summary = dict(kind='ov_d-summary', time=stamp(), status=status, pinned_grades=pinned_file,
                   waited_for_code_min=round(waited_min, 1), arms={})
    for arm in a.arms:
        d4, st = f'{arm}-delta4', f'{arm}-strict'
        ref_d4, ref_st = f'{a.reference}-delta4', f'{a.reference}-strict'
        inputs = {k: status[k] for k in (d4, st, ref_d4, ref_st, 'pinned-delta4')}
        incomplete = [k for k, v in inputs.items() if not v['complete']]
        res = dict(arm=arm, inputs=inputs)
        if any(len(recs[k][n]) == 0 for k in (d4, ref_d4) for n in DATASETS):
            res['verdict'] = 'INCOMPLETE'
            res['reason'] = f'missing outputs: {incomplete}'
        else:
            res['rounds_vs_auf_delta4'] = eff(metrics, d4, ref_d4)
            res['vs_pinned_delta4'] = eff(metrics, d4, 'pinned-delta4')
            res['auf_delta4_vs_pinned_delta4'] = eff(metrics, ref_d4, 'pinned-delta4')
            if all(len(recs[k][n]) for k in (st, ref_st) for n in DATASETS):
                res['strict_vs_auf_strict'] = eff(metrics, st, ref_st)
                res['strict_identical_outputs'] = identical_outputs(recs[st], recs[ref_st])
                res['strict_identical_to_pinned_strict'] = identical_outputs(recs[st], recs['pinned-strict'])
            code = grades[d4]['code'] and grades['pinned-delta4']['code']
            sets = DATASETS if code else MATH_SETS
            res['accuracy_sets'] = list(sets)
            res['code_grades'] = dict(arm=grades[d4]['code'], pinned=grades['pinned-delta4']['code'])
            res['accuracy_vs_pinned_delta4'] = acc_compare(grades[d4]['g'], grades['pinned-delta4']['g'], sets)
            ref_sets = DATASETS if grades[d4]['code'] and grades[ref_d4]['code'] else MATH_SETS
            res['accuracy_vs_auf_delta4'] = acc_compare(grades[d4]['g'], grades[ref_d4]['g'], ref_sets)
            r = res['rounds_vs_auf_delta4']['pooled']
            accp = res['accuracy_vs_pinned_delta4']['pooled']
            s = res.get('strict_vs_auf_strict', {}).get('pooled')
            crit = dict(
                rounds=dict(value=r['rounds_ratio'], ci=r['rounds_ci'],
                            rule=f'<= {GATE_ROUNDS} and upper bound < {GATE_ROUNDS_HIGH}',
                            met=bool(r['rounds_ratio'] <= GATE_ROUNDS and r['rounds_ci'] and r['rounds_ci'][1] < GATE_ROUNDS_HIGH)),
                accuracy=dict(value_points=None if accp['diff'] is None else 100 * accp['diff'],
                              ci_points=None if accp['ci_low'] is None else [100 * accp['ci_low'], 100 * accp['ci_high']],
                              sets=list(sets), rule='pooled difference vs pinned delta-4 >= -1.0 point',
                              met=bool(accp['diff'] is not None and accp['diff'] >= GATE_ACC - 1e-12),
                              two_sided_within_1pt=bool(accp['diff'] is not None and abs(accp['diff']) <= 0.01 + 1e-12),
                              code_pending=not code),
                strict_tokens_per_round=dict(value=None if s is None else s['tokens_per_round_ratio'],
                                             ci=None if s is None else s['tokens_per_round_ci'],
                                             rule=f'>= {GATE_STRICT} x auf-strict',
                                             met=None if s is None else bool(s['tokens_per_round_ratio'] >= GATE_STRICT)))
            res['criteria'] = crit
            met = [crit['rounds']['met'], crit['accuracy']['met'], crit['strict_tokens_per_round']['met']]
            if incomplete:
                res['verdict'] = 'INCOMPLETE'
                res['reason'] = f'incomplete folders: {incomplete} (numbers use the prompts both arms hold)'
            elif False in met:
                res['verdict'] = 'FAIL'
            elif None in met:
                res['verdict'] = 'INCOMPLETE'
            elif not code:
                res['verdict'] = 'PASS-MATH-ONLY'
                res['reason'] = 'rounds and strict criteria met; accuracy met on the math sets; code grades pending'
            else:
                res['verdict'] = 'PASS'
        res['time'] = stamp()
        summary['arms'][arm] = res
        decision = dict(gate='G-R', plan='docs/overnight-2026-10-29-plan.md section 4', **res)
        common.write_json(Path(a.decisions_dir) / f'G-R-{arm}.json', decision)
        print(f'G-R {arm}: {res["verdict"]}', flush=True)
    common.write_json(a.output, summary)


if __name__ == '__main__':
    main()
