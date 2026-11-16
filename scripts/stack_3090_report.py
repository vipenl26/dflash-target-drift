"""Stack-3090 final report: the AUF drafter + delta-4 rule on the shared RTX 3090 (CPU only; no model, no GPU).

Subcommands:

check   Before grading. The four full-set arms must exist: strict and delta-4-k1-m2-ledger in --base-fullset-dir
        (results/vd-v1-3090-fullset, 28 Oct), auf-strict and auf-delta4 in --fullset-dir (results/stack-3090-fullset).
        Each auf label folder must have a manifest.json that agrees with the base manifest on the decoding settings,
        the models, the vendored decoder and the dataset revisions (vd_v1_fullset_grade.compare_manifests), that maps
        the label to the expected rule, and that records the AUF drafter sha256. Each arm must hold all 2240 prompts
        (gsm8k 1319, math500 500, humaneval 164, mbpp 257), unless --allow-incomplete. Exit 0 = good, 1 = not good
        (the reasons are printed). Reason: the grader needs --allow-partial for label folders (the run directory
        has no top-level manifest.json), and --allow-partial also accepts missing arms and sets without an error.

report  Writes --md and --json (default results/stack-3090/final-report.md and .json) from:
        - the grader output (scripts/vd_v1_fullset_grade.py JSON, --grades-json): accuracy per arm and set,
          paired change against strict (vd_v1_correctness.paired: paired bootstrap, stratified by set, 10,000
          resamples, seed 0; exact McNemar), rounds ratio against strict (vd_v1_fullset_grade.efficiency);
        - the raw full-set records: tokens per round and rounds per arm, and the lossless check (G4): auf-strict
          output ids against strict output ids on the same prompts;
        - the raw speed run (--speed-dir, scripts/ov_b2_speed.py output): throughput and wall-time ratios with the
          functions of scripts/vd_v1_speed_report.py (median over passes per prompt, ratio of sums, paired
          bootstrap over prompts stratified by set, 95 % percentile interval). Only prompts with no contaminated
          call count (the watcher windows of events.jsonl and the flag of each record);
        - the speed summary (--speed-report-json, the vd_v1_speed_report.run output that
          `scripts/ov_b2_speed_plan.py summary --report-json` writes): run status and the agreement of the speed
          outputs with the full-set outputs;
        - the earlier stack results (praj overnight STACK.json and speed.json; the 3090 quick check summary.json).
        Give '-' for --grades-json or --speed-report-json to leave that part out (for example a speed-only check).
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import common
import vd_v1_correctness as C
import vd_v1_fullset_grade as G
import vd_v1_speed_report as RP

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
SET_SIZES = dict(gsm8k=1319, math500=500, humaneval=164, mbpp=257)
SPEED_SETS = ('gsm8k', 'math500', 'humaneval', 'mbpp', 'mt-bench')
STRICT, DELTA4 = 'strict', 'delta-4-k1-m2-ledger'
BASE_ARMS = (STRICT, DELTA4)
LABEL_RULES = {'auf-strict': 'strict', 'auf-delta4': DELTA4}
FULLSET_ARMS = BASE_ARMS + tuple(LABEL_RULES)
SHORT = {STRICT: 'strict', DELTA4: 'delta-4', 'auf-strict': 'auf-strict', 'auf-delta4': 'auf-delta4'}
AUF_SHA256 = 'ff7ca83407ff3a7d16ba12b22cbe7456125da27ddd2d95f117bd1be059001495'
# Speed comparisons (numerator, denominator); the first is the headline.
SPEED_PAIRS = (('auf-delta4', 'strict'), ('auf-delta4', 'ar'), ('auf-delta4', 'delta-4'), ('auf-strict', 'strict'),
               ('delta-4', 'strict'), ('hook-strict', 'strict'))
DIFF_LIST = 10  # differing auf-strict prompts listed in the lossless check

DEFAULTS = dict(
    fullset_dir='results/stack-3090-fullset', base_fullset_dir='results/vd-v1-3090-fullset',
    grades_json='results/stack-3090/stack-3090-fullset-correctness.json', speed_dir='results/stack-3090-speed',
    speed_report_json='results/stack-3090/speed-report.json', md='results/stack-3090/final-report.md',
    json='results/stack-3090/final-report.json',
    praj_stack='results/overnight-1029/pulled/decisions/STACK.json',
    praj_speed='results/overnight-1029/pulled/decisions/speed.json',
    quick_summary='results/vd-v1-3090-stack-quick/summary.json')


class InputError(Exception):
    """An input is missing or not good."""


def stamp(now=None):
    t = now or dt.datetime.now(dt.timezone.utc)
    return dict(utc=t.strftime('%Y-%m-%d %H:%M:%S UTC'), ist=t.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else common.ROOT / path


def read_json(path):
    path = resolve(path)
    if not path.is_file():
        raise InputError(f'{path} does not exist')
    return json.loads(path.read_text())


def optional(path):
    """None for '-' or an empty value, else the resolved path."""
    return None if path in (None, '', '-') else resolve(path)


# ---------------------------------------------------------------- full-set inputs

def load_fullsets(fullset_dir, base_dir, sizes=None):
    """{arm: {set: {index: record}}} of the four arms (allow_partial: a missing arm or set is left out or empty)."""
    sizes = SET_SIZES if sizes is None else sizes
    loaded, missing = G.load_two_dirs(resolve(fullset_dir), resolve(base_dir), list(FULLSET_ARMS), list(BASE_ARMS),
                                      list(DATASETS), allow_partial=True, set_sizes=sizes)
    return {arm: {n: sets[n]['records'] for n in DATASETS} for arm, sets in loaded.items()}, missing


def check_inputs(fullset_dir, base_dir, allow_incomplete=False, sizes=None, drafter_sha=AUF_SHA256):
    """Problems that must stop the post step (an empty list = good)."""
    sizes = SET_SIZES if sizes is None else sizes
    problems = []
    for d in (fullset_dir, base_dir):
        if not resolve(d).is_dir():
            problems.append(f'{resolve(d)} does not exist')
    if problems:
        return problems
    base_manifest_path = resolve(base_dir) / 'manifest.json'
    base_manifest = json.loads(base_manifest_path.read_text()) if base_manifest_path.is_file() else None
    if base_manifest is None:
        problems.append(f'{base_manifest_path} does not exist')
    for label, rule in LABEL_RULES.items():
        path = resolve(fullset_dir) / label / 'manifest.json'
        if not path.is_file():
            problems.append(f'{path} does not exist')
            continue
        m = json.loads(path.read_text())
        if (m.get('arm_labels') or {}).get(label) != rule:
            problems.append(f'{path}: arm_labels[{label}] is {(m.get("arm_labels") or {}).get(label)!r}, not {rule!r}')
        sha = ((m.get('drafter_override') or {}).get('sha256') or {}).get('model.safetensors')
        if drafter_sha and sha != drafter_sha:
            problems.append(f'{path}: drafter sha256 is {sha!r}, not the AUF drafter {drafter_sha[:12]}...')
        if base_manifest is not None:
            diff = G.compare_manifests(m, base_manifest)
            problems += [f'{label} manifest differs from {base_manifest_path} in {x}' for x in diff['fatal']]
    try:
        loaded, missing = load_fullsets(fullset_dir, base_dir, sizes)
    except ValueError as exc:  # a record with a wrong arm or set name, or an index outside the set
        return problems + [str(exc)]
    problems += [f'missing: {m}' for m in missing]
    if not allow_incomplete:
        for arm, sets in loaded.items():
            for n in DATASETS:
                if len(sets[n]) != sizes[n]:
                    problems.append(f'{arm}/{n}: {len(sets[n])} of {sizes[n]} prompts')
    return problems


def arm_rounds(recs):
    """Pooled rounds, committed tokens and output tokens of one arm (per set and pooled)."""
    out = {}
    for n in list(DATASETS) + ['pooled']:
        rs = [r for s in (DATASETS if n == 'pooled' else (n,)) for r in recs[s].values()]
        m = [G.record_metrics(r) for r in rs]
        rounds = sum(x['rounds'] for x in m)
        committed = sum(x['committed_tokens'] for x in m)
        out[n] = dict(prompts=len(rs), rounds=rounds, committed_tokens=committed,
                      output_tokens=sum(r['output_tokens'] for r in rs),
                      tokens_per_round=committed / rounds if rounds else None,
                      rounds_per_prompt=rounds / len(rs) if rs else None)
    return out


def lossless(strict, auf_strict, limit=DIFF_LIST):
    """G4: auf-strict output ids against strict output ids on the prompts that both hold (same input hash)."""
    out, diffs = {}, []
    for n in DATASETS:
        both = sorted(set(strict[n]) & set(auf_strict[n]))
        same_hash = [i for i in both if strict[n][i]['input_hash'] == auf_strict[n][i]['input_hash']]
        equal = 0
        for i in same_hash:
            a, b = strict[n][i]['output_ids'], auf_strict[n][i]['output_ids']
            if a == b:
                equal += 1
            else:
                diffs.append(dict(dataset=n, index=i, first_difference=G.first_difference(a, b),
                                  strict_tokens=len(a), auf_strict_tokens=len(b)))
        out[n] = dict(paired=len(same_hash), identical=equal, differ=len(same_hash) - equal,
                      hash_differs=len(both) - len(same_hash))
    out['pooled'] = {k: sum(out[n][k] for n in DATASETS) for k in ('paired', 'identical', 'differ', 'hash_differs')}
    for c in out.values():
        c['identical_fraction'] = c['identical'] / c['paired'] if c['paired'] else None
    out['differing'] = diffs[:limit]
    return out


# ---------------------------------------------------------------- accuracy (grader output)

def paired_cell(s):
    return dict(n=s['n'], diff_points=None if s['diff'] is None else 100 * s['diff'],
                ci_points=[None if s['ci_low'] is None else 100 * s['ci_low'],
                           None if s['ci_high'] is None else 100 * s['ci_high']],
                arm_only=s['x_only'], reference_only=s['y_only'], mcnemar_p=s['mcnemar_p'])


def accuracy_part(grades):
    """Accuracy, changes and rounds ratios from the vd_v1_fullset_grade report."""
    if grades.get('strict') != STRICT:
        raise InputError(f'the grader report uses strict arm {grades.get("strict")!r}, not {STRICT!r}')
    absent = [a for a in FULLSET_ARMS if a not in grades.get('accuracy', {})]
    if absent:
        raise InputError(f'the grader report has no accuracy for {absent}')
    sets = list(DATASETS) + ['pooled']
    acc = {SHORT[a]: {n: dict(passed=grades['accuracy'][a][n]['passed'], n=grades['accuracy'][a][n]['n'],
                              accuracy=grades['accuracy'][a][n]['accuracy']) for n in sets} for a in FULLSET_ARMS}
    vs_strict = {SHORT[a]: {n: paired_cell(grades['main'][a]['all'][n]) for n in sets}
                 for a in FULLSET_ARMS if a != STRICT and a in grades.get('main', {})}
    vs_delta4 = {}
    if grades.get('reference') == DELTA4:
        vs_delta4 = {SHORT[a]: {n: paired_cell(v['all'][n]) for n in sets}
                     for a, v in grades.get('vs_reference', {}).items()}
    eff = {}
    for a in FULLSET_ARMS:
        if a == STRICT or a not in grades.get('efficiency', {}):
            continue
        eff[SHORT[a]] = {n: dict(n=e['n'], rounds_ratio=e['rounds_ratio'], rounds_ci=e['rounds_ci'],
                                 tokens_per_round_ratio=e['tokens_per_round_ratio'],
                                 tokens_per_round_ci=e['tokens_per_round_ci'], length_ratio=e['length_ratio'],
                                 length_ci=e['length_ci'], admissions_per_100=e['rule']['admissions_per_100'])
                         for n, e in grades['efficiency'][a].items()}
    cov = {SHORT[a]: grades['coverage'][a]['pooled']['prompts'] for a in FULLSET_ARMS if a in grades.get('coverage', {})}
    return dict(accuracy=acc, vs_strict=vs_strict, vs_delta4=vs_delta4, efficiency_vs_strict=eff, coverage=cov,
                missing=grades.get('missing', []), grader_errors=grades.get('grader_errors'),
                noninferiority_auf_delta4=(grades.get('noninferiority') or {}).get('auf-delta4', {}).get('all'),
                generated=grades.get('generated'))


# ---------------------------------------------------------------- speed

def speed_part(speed_dir, speed_report=None, resamples=10000, seed=0):
    """Speed ratios on the uncontaminated prompts, with the vd_v1_speed_report functions."""
    d = resolve(speed_dir)
    for f in ('manifest.json', 'schedule.json', 'records.jsonl'):
        if not (d / f).is_file():
            raise InputError(f'{d / f} does not exist')
    manifest = json.loads((d / 'manifest.json').read_text())
    schedule = json.loads((d / 'schedule.json').read_text())['calls']
    records = RP.read_jsonl(d / 'records.jsonl')
    events = RP.read_jsonl(d / 'events.jsonl')
    if not records:
        raise InputError(f'no records in {d}')
    units = RP.build_units(records)
    expected = RP.expected_counts(schedule)
    arms = RP.manifest_arms(manifest)
    keys = RP.complete_keys(units, expected, arms)
    if not keys:
        raise InputError(f'{d}: no prompt has all DFlash arms in all passes')
    ar_keys = set(RP.complete_keys(units, expected, ('ar',)))
    samples = sorted((e for e in events if e['kind'] == 'sample'), key=lambda e: e['t'])
    flags = RP.contamination(records, samples, manifest.get('watcher', {}).get('seconds', 12.0))
    bad_calls = {k: v for k, v in flags.items() if v}
    bad_prompts = {(k[2], k[3]) for k in bad_calls}
    clean = [k for k in keys if k not in bad_prompts]
    have = set(arms) | ({'ar'} if ar_keys else set())
    pairs = {}
    for num, den in SPEED_PAIRS:
        name = f'{num} / {den}'
        if num not in have or den not in have:
            pairs[name] = dict(num=num, den=den, available=False, reason='arm not in this run')
            continue
        ks = [k for k in clean if k in ar_keys] if 'ar' in (num, den) else clean
        if not ks:
            pairs[name] = dict(num=num, den=den, available=False, reason='no uncontaminated complete prompt')
            continue
        row = dict(num=num, den=den, available=True, prompts=len(ks),
                   throughput=RP.ratio_with_ci(units, ks, num, den, 'throughput', resamples, seed),
                   wall_time=RP.ratio_with_ci(units, ks, num, den, 'time', resamples, seed),
                   length=RP.ratio_with_ci(units, ks, num, den, 'tokens', resamples, seed))
        if bad_calls:  # the value with the contaminated prompts, for information only
            all_ks = [k for k in keys if k in ar_keys] if 'ar' in (num, den) else keys
            row['throughput_all_prompts'] = RP.ratio_with_ci(units, all_ks, num, den, 'throughput', resamples, seed)
        pairs[name] = row
    tables = {a: RP.arm_table(units, clean, a, records) for a in arms} if clean else {}
    ar_clean = [k for k in clean if k in ar_keys]
    if ar_clean:
        tables['ar'] = RP.arm_table(units, ar_clean, 'ar', records)
    identity = RP.identity_check(records) if {'strict', 'hook-strict'} <= set(arms) else None
    reasons = []
    if bad_calls:
        reasons.append(f'{len(bad_calls)} contaminated timed calls ({len(bad_prompts)} prompts left out)')
    if len(records) < len(schedule):
        reasons.append(f'incomplete run ({len(records)}/{len(schedule)} calls)')
    if identity is not None and identity['equal'] != identity['compared']:
        reasons.append(f'hook-strict differs from strict in {identity["compared"] - identity["equal"]} calls')
    status = 'PROVISIONAL' if reasons else 'FINAL'
    fullset_check = None
    if speed_report is not None:
        status = speed_report.get('status', status) if status == 'FINAL' else status
        reasons += [r for r in speed_report.get('status_reasons', []) if r not in reasons]
        if reasons:
            status = 'PROVISIONAL'
        fullset_check = {k: v for k, v in (speed_report.get('checks') or {}).get('fullset', {}).items()
                         if k.split('/')[0] in LABEL_RULES or k.split('/')[0] in ('strict', 'delta-4')}
    settings = manifest.get('settings') or {}
    t0, t1 = min(r['t_start_unix'] for r in records), max(r['t_end_unix'] for r in records)
    return dict(input_dir=str(d), status=status, status_reasons=reasons, gpu=manifest.get('gpu'),
                host=manifest.get('host'), passes=settings.get('passes'), ar_passes=settings.get('ar_passes'),
                arms=list(arms), calls=len(records), scheduled=len(schedule), complete_prompts=len(keys),
                clean_prompts=len(clean), contaminated_calls=len(bad_calls), contaminated_prompts=len(bad_prompts),
                start=RP.utc_ist(t0), end=RP.utc_ist(t1), hours=(t1 - t0) / 3600,
                hook_strict_identity=identity, pairs=pairs, arm_tables=tables, fullset_agreement=fullset_check,
                bootstrap=dict(resamples=resamples, seed=seed))


# ---------------------------------------------------------------- earlier results

def earlier_part(praj_stack, praj_speed, quick_summary):
    """The earlier stack numbers, read from their files. A missing file gives available False."""
    out = {}
    try:
        s = read_json(praj_stack)['fullset_vs_pinned_strict']['auf-delta4']
        out['praj_accuracy'] = dict(available=True, file=str(praj_stack), diff_points=s['diff_points'],
                                    ci_points=s['diff_ci_points'], n=s['n'], rounds_ratio=s.get('rounds_ratio'))
    except (InputError, KeyError) as exc:
        out['praj_accuracy'] = dict(available=False, file=str(praj_stack), reason=str(exc))
    try:
        rows = read_json(praj_speed)['post_hoc']['rows']
        row = next(r for r in rows if r['candidate'] == 'auf-delta4' and r['reference'] == 'strict')
        t = row['throughput_vs_reference']
        out['praj_speed'] = dict(available=True, file=str(praj_speed), throughput_ratio=t['ratio'], ci=t['ci'],
                                 prompts=t['prompts'])
    except (InputError, KeyError, StopIteration) as exc:
        out['praj_speed'] = dict(available=False, file=str(praj_speed), reason=repr(exc))
    try:
        q = read_json(quick_summary)['arms']
        out['quick_3090'] = dict(available=True, file=str(quick_summary), passes=1,
                                 throughput_ratio=q['auf-delta4']['tokens_per_second'] / q['strict']['tokens_per_second'],
                                 note='pooled tokens / seconds of all calls, 1 pass, no interval in summary.json')
    except (InputError, KeyError) as exc:
        out['quick_3090'] = dict(available=False, file=str(quick_summary), reason=repr(exc))
    return out


# ---------------------------------------------------------------- report

def build(a):
    report = dict(generated=stamp(), title='Stack on the RTX 3090: AUF drafter + delta-4 rule',
                  inputs=dict(fullset_dir=str(resolve(a.fullset_dir)), base_fullset_dir=str(resolve(a.base_fullset_dir)),
                              grades_json=str(optional(a.grades_json)), speed_dir=str(resolve(a.speed_dir)),
                              speed_report_json=str(optional(a.speed_report_json))))
    report['speed'] = speed_part(a.speed_dir, read_json(a.speed_report_json) if optional(a.speed_report_json) else None,
                                 a.resamples)
    if optional(a.grades_json):
        report['accuracy'] = accuracy_part(read_json(a.grades_json))
        loaded, missing = load_fullsets(a.fullset_dir, a.base_fullset_dir)
        report['fullset_missing'] = missing
        report['rounds'] = {SHORT[arm]: arm_rounds(recs) for arm, recs in loaded.items()}
        if STRICT in loaded and 'auf-strict' in loaded:
            report['lossless'] = lossless(loaded[STRICT], loaded['auf-strict'])
            report['lossless']['accuracy_vs_strict'] = report['accuracy']['vs_strict'].get('auf-strict', {}).get('pooled')
        complete = all(report['accuracy']['coverage'].get(SHORT[x]) == sum(SET_SIZES.values()) for x in FULLSET_ARMS)
        report['fullset_complete'] = complete and not missing
    report['earlier'] = earlier_part(a.praj_stack, a.praj_speed, a.quick_summary)
    return report


def x(v, d=3):
    return '-' if v is None else f'x{v:.{d}f}'


def ci_text(ci, d=3):
    return '-' if not ci or ci[0] is None else f'[{ci[0]:.{d}f}, {ci[1]:.{d}f}]'


def pts(v):
    return '-' if v is None else f'{v:+.2f}'


def pts_ci(ci):
    return '-' if not ci or ci[0] is None else f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'


def pct(v):
    return '-' if v is None else f'{100 * v:.2f} %'


def headline(report):
    out = []
    sp = report['speed']
    h = sp['pairs']['auf-delta4 / strict']
    if h['available']:
        t, w = h['throughput'], h['wall_time']
        out.append(f'- **{x(t["ratio"])} throughput** {ci_text(t["ci"])}: auf-delta4 against strict DFlash on the '
                   f'{sp["gpu"] or "GPU"} (passes: {sp["passes"]}; {h["prompts"]} uncontaminated prompts; status '
                   f'{sp["status"]}). Wall time {x(w["ratio"])} {ci_text(w["ci"])} (below 1 = faster).')
    else:
        out.append(f'- Speed auf-delta4 / strict: not measured ({h["reason"]}).')
    acc = report.get('accuracy')
    if acc and 'auf-delta4' in acc['vs_strict']:
        p = acc['vs_strict']['auf-delta4']['pooled']
        out.append(f'- **{pts(p["diff_points"])} points accuracy** {pts_ci(p["ci_points"])}: auf-delta4 against strict, '
                   f'{p["n"]} paired prompts (auf-delta4 {pct(acc["accuracy"]["auf-delta4"]["pooled"]["accuracy"])}, '
                   f'strict {pct(acc["accuracy"]["strict"]["pooled"]["accuracy"])}).')
    ll = report.get('lossless')
    if ll:
        p = ll['pooled']
        a = ll.get('accuracy_vs_strict') or {}
        out.append(f'- **{p["identical"]} of {p["paired"]}** auf-strict outputs are identical to strict outputs '
                   f'(lossless check G4; {p["differ"]} differ). Accuracy change auf-strict - strict: '
                   f'{pts(a.get("diff_points"))} points.')
    return out


def render(report):
    sp = report['speed']
    out = [f'# {report["title"]}', '',
           f'Written {report["generated"]["utc"]} ({report["generated"]["ist"]}) by `scripts/stack_3090_report.py`.', '',
           '## Headline', ''] + headline(report) + ['']
    if report.get('fullset_complete') is False:
        out += ['**The full sets are not complete.** The accuracy numbers use only the prompts that exist.', '']
    if sp['status'] != 'FINAL':
        out += [f'**Speed status {sp["status"]}:** ' + '; '.join(sp['status_reasons']) + '.', '']

    # Speed
    out += ['## 1. Speed', '',
            f'- Run: {sp["start"]} to {sp["end"]} ({sp["hours"]:.2f} h), {sp["gpu"]}, host {sp["host"]}. '
            f'DFlash arms: {", ".join(sp["arms"])}. Passes: {sp["passes"]} (ar: {sp["ar_passes"]}).',
            f'- Calls: {sp["calls"]} of {sp["scheduled"]} scheduled. Contaminated calls: {sp["contaminated_calls"]} '
            f'({sp["contaminated_prompts"]} prompts). Prompts used: {sp["clean_prompts"]} of {sp["complete_prompts"]} '
            '(only prompts with no contaminated call in any arm or pass).']
    ident = sp['hook_strict_identity']
    out.append('- hook-strict identity: ' + (f'{ident["equal"]} of {ident["compared"]} calls equal strict.' if ident
                                             else 'not measured (no hook-strict arm).'))
    out += ['- Method: per prompt, the median over passes; ratio = (sum tokens / sum seconds) of one arm over the '
            'other; 95 % interval = paired bootstrap over prompts, stratified by set '
            f'({sp["bootstrap"]["resamples"]:,} resamples, seed {sp["bootstrap"]["seed"]}); functions of '
            '`scripts/vd_v1_speed_report.py`. Against ar: only the prompts where ar ran (pass 0).', '',
            '| Comparison | Throughput ratio [95 % CI] | Wall-time ratio [95 % CI] | Length ratio | Prompts |',
            '|---|---|---|---:|---:|']
    for name, p in sp['pairs'].items():
        if not p['available']:
            out.append(f'| {name} | - ({p["reason"]}) | - | - | - |')
            continue
        out.append(f'| {name} | {x(p["throughput"]["ratio"])} {ci_text(p["throughput"]["ci"])} | '
                   f'{x(p["wall_time"]["ratio"])} {ci_text(p["wall_time"]["ci"])} | {x(p["length"]["ratio"])} | '
                   f'{p["prompts"]} |')
    avail = [(n, p) for n, p in sp['pairs'].items() if p['available']]
    if avail:
        sets = [s for s in SPEED_SETS if any(s in p['throughput']['per_set'] for _, p in avail)]
        out += ['', 'Throughput ratio per set:', '', '| Comparison | ' + ' | '.join(sets) + ' |',
                '|---|' + '---|' * len(sets)]
        for n, p in avail:
            cells = [p['throughput']['per_set'].get(s) for s in sets]
            out.append(f'| {n} | ' + ' | '.join('-' if c is None else f'{x(c["ratio"])} {ci_text(c["ci"])}'
                                                for c in cells) + ' |')
    if any('throughput_all_prompts' in p for _, p in avail):
        out += ['', 'With the contaminated prompts (for information only; not a speed result): '
                + '; '.join(f'{n} {x(p["throughput_all_prompts"]["ratio"])}' for n, p in avail
                            if 'throughput_all_prompts' in p) + '.']
    if sp['arm_tables']:
        out += ['', '| Arm | tok/s | tokens/round | ms/round | tokens | seconds |', '|---|---:|---:|---:|---:|---:|']
        for arm, t in sp['arm_tables'].items():
            out.append(f'| {arm} | {t["tokens_per_second"]:.1f} | {t["tokens_per_round"]:.3f} | {t["ms_per_round"]:.1f} | '
                       f'{t["tokens"]:,.0f} | {t["seconds"]:.1f} |')
    if sp.get('fullset_agreement'):
        out += ['', 'Speed outputs against the full-set outputs of the same prompts (first turn; first min(len) tokens): '
                + '; '.join(f'{k} {v["prefix_agree"]}/{v["found"]}' for k, v in sp['fullset_agreement'].items()) + '.']
    out += ['']

    acc = report.get('accuracy')
    if acc:
        sets = list(DATASETS) + ['pooled']
        out += ['## 2. Accuracy (full sets, cap 2048)', '',
                f'Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\\boxed{{}}`; code: bwrap sandbox), '
                f'report written {acc["generated"]}. Grader errors: {acc["grader_errors"]}. Prompts per arm: '
                + ', '.join(f'{k} {v}' for k, v in acc['coverage'].items()) + '.', '',
                '| Arm | ' + ' | '.join(sets) + ' |', '|---|' + '---:|' * len(sets)]
        for arm, cells in acc['accuracy'].items():
            out.append(f'| {arm} | ' + ' | '.join(f'{pct(cells[n]["accuracy"])} ({cells[n]["passed"]}/{cells[n]["n"]})'
                                                  for n in sets) + ' |')
        out += ['', 'Change against strict, in points (paired; 95 % CI = paired bootstrap, stratified by set for the '
                'pooled row, 10,000 resamples, seed 0; p = exact McNemar):', '',
                '| Arm | ' + ' | '.join(sets) + ' |', '|---|' + '---|' * len(sets)]
        for arm, cells in acc['vs_strict'].items():
            out.append(f'| {arm} | ' + ' | '.join(f'{pts(cells[n]["diff_points"])} {pts_ci(cells[n]["ci_points"])}'
                                                  for n in sets) + ' |')
        p = acc['vs_strict'].get('auf-delta4', {}).get('pooled')
        if p:
            out += ['', f'auf-delta4 against strict, pooled: {p["arm_only"]} prompts pass only with auf-delta4, '
                    f'{p["reference_only"]} only with strict, McNemar p = {p["mcnemar_p"]:.3g}.']
        ni = acc.get('noninferiority_auf_delta4')
        if ni:
            out.append('Lower 95 % bound above -1 / -2 / -3 points: ' + ' / '.join(G.yes_no(ni[k]) for k in ('-1', '-2', '-3'))
                       + '.')
        if acc['vs_delta4']:
            out += ['', 'Change against delta-4 (pinned drafter), in points:', '',
                    '| Arm | ' + ' | '.join(sets) + ' |', '|---|' + '---|' * len(sets)]
            for arm, cells in acc['vs_delta4'].items():
                out.append(f'| {arm} | ' + ' | '.join(f'{pts(cells[n]["diff_points"])} {pts_ci(cells[n]["ci_points"])}'
                                                      for n in sets) + ' |')
        out += ['']

    ll = report.get('lossless')
    if ll:
        out += ['## 3. Lossless check (G4): auf-strict against strict', '',
                'The AUF drafter under the strict rule must give the same output as the pinned drafter (the strict rule '
                'keeps only the target tokens). BF16 numerics can change a few outputs; this table counts them.', '',
                '| Set | Paired | Identical | Differ | Identical fraction |', '|---|---:|---:|---:|---:|']
        for n in list(DATASETS) + ['pooled']:
            c = ll[n]
            out.append(f'| {n} | {c["paired"]} | {c["identical"]} | {c["differ"]} | {pct(c["identical_fraction"])} |')
        if ll['differing']:
            out += ['', 'First differing prompts (set, index, first differing token, tokens strict -> auf-strict): '
                    + '; '.join(f'{d["dataset"]}[{d["index"]}] at {d["first_difference"]}, {d["strict_tokens"]} -> '
                                f'{d["auf_strict_tokens"]}' for d in ll['differing']) + '.']
        a = ll.get('accuracy_vs_strict')
        if a:
            out.append(f'Accuracy auf-strict - strict: {pts(a["diff_points"])} points {pts_ci(a["ci_points"])} '
                       f'({a["arm_only"]} pass only with auf-strict, {a["reference_only"]} only with strict).')
        out += ['']

    rounds = report.get('rounds')
    if rounds:
        sets = list(DATASETS) + ['pooled']
        out += ['## 4. Rounds and tokens per round (full sets)', '',
                'tokens/round = committed tokens / verifier rounds, pooled by sums. Rounds ratio against strict: '
                '`vd_v1_fullset_grade.efficiency` (paired prompts, 95 % paired bootstrap).', '',
                '| Arm | ' + ' | '.join(f'{n} tok/round' for n in sets) + ' | rounds / prompt | rounds vs strict [95 % CI] |',
                '|---|' + '---:|' * (len(sets) + 1) + '---|']
        eff = (acc or {}).get('efficiency_vs_strict', {})
        for arm, cells in rounds.items():
            e = eff.get(arm, {}).get('pooled')
            out.append(f'| {arm} | ' + ' | '.join('-' if cells[n]['tokens_per_round'] is None
                                                  else f'{cells[n]["tokens_per_round"]:.3f}' for n in sets)
                       + f' | {cells["pooled"]["rounds_per_prompt"]:.1f} | '
                       + ('-' if e is None else f'{x(e["rounds_ratio"])} {ci_text(e["rounds_ci"])}') + ' |')
        out += ['']

    e = report['earlier']
    out += ['## 5. Compare with earlier results', '']
    parts = []
    if e['praj_speed']['available']:
        parts.append(f'praj overnight stack: throughput {x(e["praj_speed"]["throughput_ratio"])} '
                     f'{ci_text(e["praj_speed"]["ci"])} vs strict (`{e["praj_speed"]["file"]}`)')
    if e['praj_accuracy']['available']:
        parts.append(f'accuracy {pts(e["praj_accuracy"]["diff_points"])} points {pts_ci(e["praj_accuracy"]["ci_points"])} '
                     f'(`{e["praj_accuracy"]["file"]}`)')
    if e['quick_3090']['available']:
        parts.append(f'3090 quick check 1 pass: {x(e["quick_3090"]["throughput_ratio"])} vs strict, no accuracy '
                     f'(`{e["quick_3090"]["file"]}`)')
    out.append('- ' + ('; '.join(parts) + '.' if parts else 'no earlier file found.'))
    if h_ok(report):
        h = report['speed']['pairs']['auf-delta4 / strict']['throughput']
        out.append(f'- This run: {x(h["ratio"])} {ci_text(h["ci"])}'
                   + (f', {pts(acc["vs_strict"]["auf-delta4"]["pooled"]["diff_points"])} points.'
                      if acc and 'auf-delta4' in acc['vs_strict'] else '.'))
    out += ['', '## Inputs', ''] + [f'- {k}: `{v}`' for k, v in report['inputs'].items()]
    return '\n'.join(out) + '\n'


def h_ok(report):
    return report['speed']['pairs']['auf-delta4 / strict']['available']


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='check the full-set inputs before grading')
    c.add_argument('--fullset-dir', default=DEFAULTS['fullset_dir'])
    c.add_argument('--base-fullset-dir', default=DEFAULTS['base_fullset_dir'])
    c.add_argument('--allow-incomplete', action='store_true', help='accept arms with fewer than 2240 prompts')
    c.add_argument('--drafter-sha256', default=AUF_SHA256, help="expected drafter sha256 of the auf labels ('' = no check)")
    r = sub.add_parser('report', help='write the final report')
    for k in ('fullset_dir', 'base_fullset_dir', 'grades_json', 'speed_dir', 'speed_report_json', 'md', 'json',
              'praj_stack', 'praj_speed', 'quick_summary'):
        r.add_argument('--' + k.replace('_', '-'), default=DEFAULTS[k])
    r.add_argument('--resamples', type=int, default=10000)
    a = p.parse_args(argv)
    if a.cmd == 'check':
        problems = check_inputs(a.fullset_dir, a.base_fullset_dir, a.allow_incomplete, drafter_sha=a.drafter_sha256)
        for x_ in problems:
            print(f'NOT GOOD: {x_}', flush=True)
        if problems:
            return 1
        print('inputs good: 4 arms' + (' (incomplete arms accepted)' if a.allow_incomplete else ', 2240 prompts each'))
        return 0
    try:
        report = build(a)
    except InputError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    common.write_json(resolve(a.json), report)
    resolve(a.md).write_text(render(report))
    print('\n'.join(headline(report)))
    print(f'Wrote {resolve(a.md)} and {resolve(a.json)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
