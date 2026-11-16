"""drafter-rollouts-v1, step B: limits G1-G3 for each new drafter against drafter-auf under delta-4 (plan 3.4).

Subcommands (CPU only; no model):

summary   Reads full-set arm folders (scripts/vd_v1_fullset.py layout: <dir>/<set>.shard<K>of<N>.jsonl) and the
          grades that scripts/vd_v1_fullset_grade.py writes (<grades-dir>/grades-<arm folder name>.json). For each
          new drafter arm (--arm LABEL=DIR, delta-4 rule) against the control (--control, drafter-auf under
          delta-4) and the strict reference (--strict, pinned drafter, strict rule):

          G1 rounds    pooled rounds ratio (arm / control) <= 0.97 and the upper end of its 95 % interval < 1.00
          G2 accuracy  pooled accuracy change vs strict >= -1.0 point (point estimate) and the lower end of its
                       95 % interval >= -2.0 points
          G3 per set   no set loses more than 3 points vs the control (point estimate per set)
          G4 lossless  not part of this summary (strict full sets of the winning drafter come later)

          Rounds: vd_v1_fullset_grade.efficiency (sums over the paired prompts; 95 % percentile bootstrap over
          prompts, stratified by set, paired; 10,000 resamples, seed 0). Accuracy: vd_v1_correctness.paired (the
          same bootstrap for the change in points). A prompt counts when both arms hold it with the same input
          hash and both have a grade. Verdict per arm: PASS (G1-G3 met, inputs complete), FAIL (a limit is not
          met), INCOMPLETE (an input is not complete; the numbers use the paired prompts that exist). Ranking: the
          arm with the lowest rounds ratio among the PASS arms wins; if no arm meets G1, the result is null.
          Optional --mtbench-dir: tokens per round on MT-Bench (scripts/run_dflash_baseline.py output
          <mtbench-dir>/<arm folder name>/mt-bench.json), arm vs control, with the same bootstrap over
          conversations. Writes --md and --json.

control   Checks if an existing drafter-auf delta-4 full set can serve as the control: complete (2,240 prompts),
          rule delta-4-k1-m2-ledger, cap 2048, stop ids [151645], drafter sha256 as given. Exit 0 = usable,
          3 = not usable (the reason is printed).

identity  Compares the outputs of two arm folders on the prompts that both hold (same set, index and input
          hash). Exit 0 when every compared output is equal and at least --min-compared prompts were compared,
          else exit 4.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import common
import vd_v1_correctness as C
import vd_v1_fullset_grade as G

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
SET_SIZES = dict(gsm8k=1319, math500=500, humaneval=164, mbpp=257)
G1_RATIO, G1_HIGH = 0.97, 1.00
G2_POINT, G2_LOW = -0.010, -0.020
G3_SET = -0.030
EPS = 1e-12
DELTA4 = 'delta-4-k1-m2-ledger'
EXIT_NOT_USABLE, EXIT_DIFFER = 3, 4


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return dict(utc=now.strftime('%Y-%m-%d %H:%M:%S UTC'), ist=now.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else common.ROOT / path


# ---------------------------------------------------------------- inputs

def read_arm(folder, sizes=None):
    """{set: {index: record}} of one arm folder (all shards; complete lines; the last duplicate wins)."""
    sizes = SET_SIZES if sizes is None else sizes
    folder = resolve(folder)
    arm = folder.name
    out = {}
    for name in DATASETS:
        files = G.shard_files(folder, name) if folder.is_dir() else []
        out[name] = G.read_shards(files, arm, name, sizes.get(name))['records'] if files else {}
    return out


def complete(recs, sizes=None):
    sizes = SET_SIZES if sizes is None else sizes
    return all(len(recs[n]) == sizes[n] for n in DATASETS)


def counts(recs):
    return {n: len(recs[n]) for n in DATASETS}


def find_grades(arm, dirs):
    for d in dirs:
        p = resolve(d) / f'grades-{arm}.json'
        if p.is_file():
            return p
    return None


def read_grades(path, recs):
    """{set: {index: passed}} from a vd_v1_fullset_grade grades file; the input hash must match the record."""
    out = {n: {} for n in DATASETS}
    if path is None:
        return out
    for g in json.loads(Path(path).read_text())['records']:
        n, i = g['dataset'], g['index']
        if n not in out:
            continue
        r = recs[n].get(i)
        if r is None:
            continue
        if g.get('input_hash') not in (None, r['input_hash']):
            raise ValueError(f'{path}: {n}[{i}] input hash differs from the full-set record')
        out[n][i] = bool(g['passed'])
    return out


def check_hashes(named):
    bad = []
    for n in DATASETS:
        seen = {}
        for name, recs in named.items():
            for i, r in recs[n].items():
                first = seen.setdefault(i, (name, r['input_hash']))
                if first[1] != r['input_hash']:
                    bad.append(f'{n}[{i}] {name} vs {first[0]}')
    return bad


def metrics(recs):
    return {n: {i: dict(output_tokens=r['output_tokens'], **G.record_metrics(r)) for i, r in recs[n].items()}
            for n in DATASETS}


# ---------------------------------------------------------------- statistics

def rounded(pair, digits=4):
    return None if pair is None or pair[0] is None else [round(pair[0], digits), round(pair[1], digits)]


def eff(mx, my):
    """x over y (G.efficiency): pooled and per set."""
    out = G.efficiency({'x': mx, 'y': my}, 'x', 'y', list(DATASETS))

    def cell(c):
        return dict(n=c['n'], rounds_ratio=c['rounds_ratio'], rounds_ci=rounded(c['rounds_ci']),
                    tokens_per_round_x=c['tokens_per_round_rule'], tokens_per_round_y=c['tokens_per_round_strict'],
                    tokens_per_round_ratio=c['tokens_per_round_ratio'], tokens_per_round_ci=rounded(c['tokens_per_round_ci']),
                    length_ratio=c['length_ratio'], length_ci=rounded(c['length_ci']),
                    rounds_x=c['sums']['rule_rounds'], rounds_y=c['sums']['strict_rounds'],
                    admissions_per_100_x=c['rule']['admissions_per_100'], admissions_per_100_y=c['strict']['admissions_per_100'])
    return dict(pooled=cell(out['pooled']), sets={n: cell(out[n]) for n in DATASETS})


def acc(gx, gy):
    """Paired accuracy x - y (C.paired), per set and pooled, over prompts that both hold with a grade."""
    xs, ys = {}, {}
    for n in DATASETS:
        idx = sorted(set(gx[n]) & set(gy[n]))
        xs[n], ys[n] = [gx[n][i] for i in idx], [gy[n][i] for i in idx]

    def cell(s):
        return dict(n=s['n'], x_pass=s['x_pass'], y_pass=s['y_pass'],
                    x_acc_pct=None if s['x_acc'] is None else 100 * s['x_acc'],
                    y_acc_pct=None if s['y_acc'] is None else 100 * s['y_acc'],
                    diff_points=None if s['diff'] is None else 100 * s['diff'],
                    ci_points=None if s['ci_low'] is None else [100 * s['ci_low'], 100 * s['ci_high']],
                    x_only=s['x_only'], y_only=s['y_only'], mcnemar_p=s['mcnemar_p'])
    out = {n: cell(C.paired({n: xs[n]}, {n: ys[n]})) for n in DATASETS}
    out['pooled'] = cell(C.paired(xs, ys))
    return out


def limits(rounds, acc_strict, acc_control):
    """The G1-G3 records of one arm (point and interval rules of plan section 3.4)."""
    p = rounds['pooled']
    ci = p['rounds_ci']
    g1 = None if p['rounds_ratio'] is None or ci is None else \
        bool(p['rounds_ratio'] <= G1_RATIO + EPS and ci[1] < G1_HIGH)
    s = acc_strict['pooled']
    g2 = None if s['diff_points'] is None or s['ci_points'] is None else \
        bool(s['diff_points'] >= 100 * G2_POINT - EPS and s['ci_points'][0] >= 100 * G2_LOW - EPS)
    per = {n: acc_control[n]['diff_points'] for n in DATASETS}
    g3 = None if any(v is None for v in per.values()) else all(v >= 100 * G3_SET - EPS for v in per.values())
    return dict(
        G1=dict(rule=f'pooled rounds ratio vs control <= {G1_RATIO} and 95 % upper end < {G1_HIGH}',
                ratio=p['rounds_ratio'], ci=ci, met=g1),
        G2=dict(rule=f'pooled accuracy change vs strict >= {100 * G2_POINT:+.1f} pt and 95 % lower end >= '
                     f'{100 * G2_LOW:+.1f} pt', diff_points=s['diff_points'], ci_points=s['ci_points'], met=g2),
        G3=dict(rule=f'no set loses more than {-100 * G3_SET:.1f} pt vs the control (point estimate)',
                per_set_points=per, worst_set=min(per, key=lambda n: per[n]) if g3 is not None else None, met=g3),
        G4=dict(rule='the winning drafter under strict gives the strict outputs', met=None,
                note='not part of step B: run the strict full set of the winner, then compare'))


def mtbench_rows(folder):
    """Per conversation [committed, rounds, output tokens] of a run_dflash_baseline MT-Bench run, and its prompts."""
    folder = resolve(folder)
    data = json.loads((folder / 'mt-bench.json').read_text())
    prompts = json.loads((folder / 'mt-bench-prompts.json').read_text())
    recs = [r for r in data['records'] if r['mode'] == 'dflash']
    rows, k = [], 0
    for p in prompts:
        part = recs[k:k + len(p['turns'])]
        k += len(p['turns'])
        rows.append([sum(sum(r['acceptance_lengths']) for r in part), sum(len(r['acceptance_lengths']) for r in part),
                     sum(r['output_tokens'] for r in part)])
    if k != len(recs):
        raise ValueError(f'{folder}: {len(recs)} dflash turns, prompts give {k}')
    return rows, prompts, data.get('metadata', {})


def mtbench_compare(x_dir, y_dir):
    import numpy as np
    rx, px, mx = mtbench_rows(x_dir)
    ry, py, my = mtbench_rows(y_dir)
    if px != py:
        raise ValueError(f'MT-Bench prompts differ: {x_dir} vs {y_dir}')
    m = np.asarray([[a[0], a[1], b[0], b[1], a[2], b[2]] for a, b in zip(rx, ry)], dtype=float)
    c = G.efficiency_cell([m], [], [])
    return dict(conversations=c['n'], tokens_per_round_x=c['tokens_per_round_rule'],
                tokens_per_round_y=c['tokens_per_round_strict'], tokens_per_round_ratio=c['tokens_per_round_ratio'],
                tokens_per_round_ci=rounded(c['tokens_per_round_ci']), rounds_ratio=c['rounds_ratio'],
                rounds_ci=rounded(c['rounds_ci']), length_ratio=c['length_ratio'], length_ci=rounded(c['length_ci']),
                cap=(mx.get('settings') or {}).get('max_new_tokens'),
                drafter_x=(mx.get('trained_drafter') or {}).get('sha256'),
                drafter_y=(my.get('trained_drafter') or {}).get('sha256'))


# ---------------------------------------------------------------- summary

def summarize(arms, control, strict, grades_dirs, mtbench_dir=None):
    """arms: {label: dir}; control, strict: (label, dir). Returns the summary dict."""
    names = dict(arms)
    names[control[0]] = control[1]
    names[strict[0]] = strict[1]
    recs = {k: read_arm(v) for k, v in names.items()}
    bad = check_hashes({k: v for k, v in recs.items() if any(v[n] for n in DATASETS)})
    if bad:
        raise SystemExit(f'input hashes differ across folders: {bad[:5]}')
    gfiles = {k: find_grades(resolve(v).name, grades_dirs) for k, v in names.items()}
    grades = {k: read_grades(gfiles[k], recs[k]) for k in names}
    mets = {k: metrics(v) for k, v in recs.items()}
    status = {k: dict(folder=str(names[k]), counts=counts(recs[k]), complete=complete(recs[k]),
                      grades_file=None if gfiles[k] is None else str(gfiles[k]),
                      graded={n: len(grades[k][n]) for n in DATASETS},
                      grades_complete=all(len(grades[k][n]) == len(recs[k][n]) for n in DATASETS))
              for k in names}
    c_label, s_label = control[0], strict[0]
    out = dict(kind='dr-v1-summary', plan='docs/drafter-rollouts-v1-plan-2026-11-11.md section 3.4', time=stamp(),
               control=c_label, strict=s_label, inputs=status, arms={})
    out['control_vs_strict'] = dict(rounds=eff(mets[c_label], mets[s_label]),
                                    accuracy=acc(grades[c_label], grades[s_label]))
    for label in arms:
        res = dict(label=label)
        if not any(recs[label][n] for n in DATASETS):
            res.update(verdict='INCOMPLETE', reason='no outputs')
            out['arms'][label] = res
            continue
        res['rounds_vs_control'] = eff(mets[label], mets[c_label])
        res['accuracy_vs_strict'] = acc(grades[label], grades[s_label])
        res['accuracy_vs_control'] = acc(grades[label], grades[c_label])
        res['limits'] = limits(res['rounds_vs_control'], res['accuracy_vs_strict'], res['accuracy_vs_control'])
        if mtbench_dir:
            xd, yd = resolve(mtbench_dir) / resolve(arms[label]).name, resolve(mtbench_dir) / resolve(control[1]).name
            if (xd / 'mt-bench.json').is_file() and (yd / 'mt-bench.json').is_file():
                res['mtbench_vs_control'] = mtbench_compare(xd, yd)
            else:
                res['mtbench_vs_control'] = None
        met = [res['limits'][g]['met'] for g in ('G1', 'G2', 'G3')]
        inputs_ok = all(status[k]['complete'] and status[k]['grades_complete'] for k in (label, c_label, s_label))
        if False in met:
            res['verdict'] = 'FAIL'
        elif None in met or not inputs_ok:
            res['verdict'] = 'INCOMPLETE'
            res['reason'] = 'an input folder or its grades are not complete; numbers use the paired prompts that exist'
        else:
            res['verdict'] = 'PASS'
        out['arms'][label] = res
    passing = sorted((r['rounds_vs_control']['pooled']['rounds_ratio'], k) for k, r in out['arms'].items()
                     if r['verdict'] == 'PASS')
    any_g1 = any(r.get('limits', {}).get('G1', {}).get('met') for r in out['arms'].values())
    out['ranking'] = [k for _, k in passing]
    out['winner'] = out['ranking'][0] if passing else None
    out['decision'] = (f"winner {out['winner']}: step C may start (after the strict check G4)" if passing else
                       'null result: no arm meets G1; step C does not start' if not any_g1 else
                       'no PASS arm: an arm meets G1 but fails G2/G3 or is incomplete; step C does not start')
    return out


def fmt(x, d=3):
    return '-' if x is None else f'{x:.{d}f}'


def fci(ci, d=3):
    return '-' if not ci or ci[0] is None else f'[{ci[0]:.{d}f}, {ci[1]:.{d}f}]'


def yes(x):
    return '-' if x is None else ('yes' if x else 'NO')


def render(s):
    lines = ['# drafter-rollouts-v1: limits G1-G3 against drafter-auf under delta-4', '',
             f"Generated {s['time']['utc']} ({s['time']['ist']}) by `scripts/dr_v1_summary.py`.", '',
             f"Control: `{s['control']}` (drafter-auf, delta-4). Strict reference: `{s['strict']}`. "
             'Rule of every arm: delta-4-k1-m2-ledger. Intervals: 95 %, paired bootstrap over prompts, '
             'stratified by set (10,000 resamples, seed 0).', '',
             f"**Decision: {s['decision']}.**", '', '## Limits', '',
             '| arm | rounds ratio vs control [95 %] | G1 | acc. change vs strict, pt [95 %] | G2 | worst set vs control, pt | G3 | verdict |',
             '|---|---|---|---|---|---|---|---|']
    for k, r in s['arms'].items():
        if 'limits' not in r:
            lines.append(f"| {k} | - | - | - | - | - | - | {r['verdict']} |")
            continue
        L = r['limits']
        worst = L['G3']['worst_set']
        worst_text = '-' if worst is None else f"{worst} {L['G3']['per_set_points'][worst]:+.2f}"
        lines.append(f"| {k} | {fmt(L['G1']['ratio'], 4)} {fci(L['G1']['ci'], 4)} | {yes(L['G1']['met'])} | "
                     f"{fmt(L['G2']['diff_points'], 2)} {fci(L['G2']['ci_points'], 2)} | {yes(L['G2']['met'])} | "
                     f"{worst_text} | {yes(L['G3']['met'])} | "
                     f"{r['verdict']} |")
    lines += ['', 'G4 (lossless under strict) is not part of this summary.', '',
              '## Efficiency and accuracy per arm', '',
              '| arm | tokens/round (arm / control) | tokens/round ratio [95 %] | length ratio [95 %] | admissions per 100 (arm / control) | acc. vs control, pt [95 %] |',
              '|---|---|---|---|---|---|']
    for k, r in s['arms'].items():
        if 'limits' not in r:
            continue
        p = r['rounds_vs_control']['pooled']
        a = r['accuracy_vs_control']['pooled']
        lines.append(f"| {k} | {fmt(p['tokens_per_round_x'])} / {fmt(p['tokens_per_round_y'])} | "
                     f"{fmt(p['tokens_per_round_ratio'], 4)} {fci(p['tokens_per_round_ci'], 4)} | "
                     f"{fmt(p['length_ratio'], 4)} {fci(p['length_ci'], 4)} | "
                     f"{fmt(p['admissions_per_100_x'], 2)} / {fmt(p['admissions_per_100_y'], 2)} | "
                     f"{fmt(a['diff_points'], 2)} {fci(a['ci_points'], 2)} |")
    lines += ['', '## Per set', '', '| arm | set | rounds ratio vs control [95 %] | acc. vs control, pt | acc. vs strict, pt |',
              '|---|---|---|---|---|']
    for k, r in s['arms'].items():
        if 'limits' not in r:
            continue
        for n in DATASETS:
            c = r['rounds_vs_control']['sets'][n]
            lines.append(f"| {k} | {n} | {fmt(c['rounds_ratio'], 4)} {fci(c['rounds_ci'], 4)} | "
                         f"{fmt(r['accuracy_vs_control'][n]['diff_points'], 2)} | {fmt(r['accuracy_vs_strict'][n]['diff_points'], 2)} |")
    if any(r.get('mtbench_vs_control') for r in s['arms'].values()):
        lines += ['', '## MT-Bench under delta-4 (tokens per round; correctness of rounds only, not speed)', '',
                  '| arm | conversations | tokens/round (arm / control) | ratio [95 %] | rounds ratio [95 %] |', '|---|---|---|---|---|']
        for k, r in s['arms'].items():
            m = r.get('mtbench_vs_control')
            if m:
                lines.append(f"| {k} | {m['conversations']} | {fmt(m['tokens_per_round_x'])} / {fmt(m['tokens_per_round_y'])} | "
                             f"{fmt(m['tokens_per_round_ratio'], 4)} {fci(m['tokens_per_round_ci'], 4)} | "
                             f"{fmt(m['rounds_ratio'], 4)} {fci(m['rounds_ci'], 4)} |")
    c = s['control_vs_strict']
    lines += ['', '## Control against strict (context)', '',
              f"Rounds ratio {fmt(c['rounds']['pooled']['rounds_ratio'], 4)} {fci(c['rounds']['pooled']['rounds_ci'], 4)}; "
              f"accuracy change {fmt(c['accuracy']['pooled']['diff_points'], 2)} pt {fci(c['accuracy']['pooled']['ci_points'], 2)}.",
              '', '## Inputs', '', '| folder | outputs per set | complete | grades file | graded per set |', '|---|---|---|---|---|']
    for k, v in s['inputs'].items():
        lines.append(f"| {k} (`{v['folder']}`) | {v['counts']} | {yes(v['complete'])} | "
                     f"{'-' if not v['grades_file'] else '`' + v['grades_file'] + '`'} | {v['graded']} |")
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- control and identity

def control_check(folder, drafter_sha, max_new_tokens=2048, rule=DELTA4, stop_ids=(151645,)):
    """(usable, reasons) for an existing drafter-auf delta-4 full set."""
    folder = resolve(folder)
    reasons = []
    mpath = folder / 'manifest.json'
    if not mpath.is_file():
        return False, [f'no manifest {mpath}']
    m = json.loads(mpath.read_text())
    s = m.get('settings') or {}
    labels = m.get('arm_labels') or {}
    if labels.get(folder.name) != rule:
        reasons.append(f'rule of {folder.name} is {labels.get(folder.name)!r}, not {rule}')
    if s.get('max_new_tokens') != max_new_tokens:
        reasons.append(f"cap {s.get('max_new_tokens')} != {max_new_tokens}")
    if list(s.get('stop_token_ids') or []) != list(stop_ids):
        reasons.append(f"stop ids {s.get('stop_token_ids')} != {list(stop_ids)}")
    if s.get('limit') is not None:
        reasons.append(f"limit {s.get('limit')}")
    sha = ((m.get('drafter_override') or {}).get('sha256') or {}).get('model.safetensors')
    if sha != drafter_sha:
        reasons.append(f'drafter sha256 {sha} != {drafter_sha}')
    if m.get('target_override'):
        reasons.append('target override present')
    recs = read_arm(folder)
    if not complete(recs):
        reasons.append(f'incomplete: {counts(recs)}')
    return not reasons, reasons


def identity(a_dir, b_dir):
    a, b = read_arm(a_dir), read_arm(b_dir)
    out = dict(compared=0, equal=0, mismatches=[])
    for n in DATASETS:
        for i in sorted(set(a[n]) & set(b[n])):
            if a[n][i]['input_hash'] != b[n][i]['input_hash']:
                out['mismatches'].append([n, i, 'input hash'])
                continue
            out['compared'] += 1
            if a[n][i]['output_ids'] == b[n][i]['output_ids']:
                out['equal'] += 1
            else:
                out['mismatches'].append([n, i, G.first_difference(a[n][i]['output_ids'], b[n][i]['output_ids'])])
    return out


def parse_pair(text):
    if '=' not in text:
        raise argparse.ArgumentTypeError(f'expected LABEL=DIR, got {text!r}')
    k, v = text.split('=', 1)
    return k, v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('summary')
    s.add_argument('--arm', type=parse_pair, action='append', required=True, help='LABEL=DIR of a new drafter arm')
    s.add_argument('--control', type=parse_pair, required=True, help='LABEL=DIR of drafter-auf under delta-4')
    s.add_argument('--strict', type=parse_pair, default=('strict', 'results/vd-v1-fullset/strict'))
    s.add_argument('--grades-dir', nargs='+', required=True, help='folders with grades-<arm folder>.json')
    s.add_argument('--mtbench-dir', help='run_dflash_baseline outputs, one folder per arm folder name')
    s.add_argument('--md', required=True)
    s.add_argument('--json', required=True)
    c = sub.add_parser('control')
    c.add_argument('--dir', required=True)
    c.add_argument('--drafter-sha256', required=True)
    c.add_argument('--max-new-tokens', type=int, default=2048)
    c.add_argument('--output', help='write the decision JSON here')
    i = sub.add_parser('identity')
    i.add_argument('--a', required=True)
    i.add_argument('--b', required=True)
    i.add_argument('--min-compared', type=int, default=1)
    a = p.parse_args(argv)
    if a.cmd == 'summary':
        res = summarize(dict(a.arm), a.control, a.strict, a.grades_dir, a.mtbench_dir)
        common.write_json(resolve(a.json), res)
        resolve(a.md).write_text(render(res))
        for k, r in res['arms'].items():
            print(f"{k}: {r['verdict']}", flush=True)
        print(res['decision'], flush=True)
        return 0
    if a.cmd == 'control':
        ok, reasons = control_check(a.dir, a.drafter_sha256, a.max_new_tokens)
        rec = dict(dir=str(resolve(a.dir)), usable=ok, reasons=reasons, time=stamp())
        if a.output:
            common.write_json(resolve(a.output), rec)
        print(json.dumps(rec), flush=True)
        return 0 if ok else EXIT_NOT_USABLE
    res = identity(a.a, a.b)
    print(json.dumps(dict(res, mismatches=res['mismatches'][:10])), flush=True)
    return 0 if not res['mismatches'] and res['compared'] >= a.min_compared else EXIT_DIFFER


if __name__ == '__main__':
    sys.exit(main())
