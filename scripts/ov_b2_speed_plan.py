"""Overnight 2026-10-29, agent B2, steps 90-99: which arms go to the exclusive speed run, and the speed decision.

  plan     read $O/decisions; list every arm whose decision says it passed ALL its gates; write the spec file of
           scripts/ov_b2_speed.py and print the --arms line. Exit 3 (SKIP) when no arm passed and STACK.json
           does not say REPORT.
  gpu      print one nvidia-smi sample (compute processes, utilization, memory) as JSON (run it inside the
           allocation, before and after the speed run).
  summary  vd_v1_speed_report.run on the speed output, plus each passing arm against its reference (throughput and
           wall-time ratios, paired bootstrap over prompts stratified by set) -> decisions/speed.json.

Eligible arms (plan section 4 "Speed: only for arms that pass every gate"):
  G-T-<arm>.json verdict PASS (S1-S3): T1-sel-lora, T2-rand-lora, T3-sel-full, F1-oldfull; strict rule, pinned
      drafter; reference = strict (pinned pair).
  G-F-<arm>.json verdict PASS: refit-<arm> (new target + refit drafter, strict); reference = auf-strict (pinned
      target + drafter-auf, strict).
  G-R-<arm>.json verdict PASS: <arm>-delta4 (trained drafter, delta-4-k1-m2-ledger); reference = auf-delta4
      (drafter-auf, delta-4).
  G-PA.json verdict PASS: PA-delta4 (pinned pair, delta-4 + post-answer hook); reference = delta-4 (pinned pair).
Any other verdict (FAIL, INCOMPLETE, PASS-MATH-ONLY, missing) is not a pass.

Post-hoc arm STACK (plan section 8, added 2026-10-29 after the G-R full sets; no gate): when decisions/STACK.json has
verdict REPORT, auf-strict (pinned target + drafter-auf, strict) and auf-delta4 (pinned target + drafter-auf,
delta-4-k1-m2-ledger) are timed too, also when no pre-registered arm passed. They are the same spec entries as the
references above (one entry each, no duplicate arm). Each gets post_hoc true and compare_with [strict, delta-4]
(auf-strict also hook-strict: the same decoder path, so that row has no hook overhead). The summary writes them to
decisions/speed.json "post_hoc" (gate none), apart from the pre-registered "candidates". Without STACK.json (or with
another verdict) the plan, the spec and the arms are as before.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
D4_ARMS = ['strict', 'hook-strict', 'delta-4']
DELTA4 = 'delta-4-k1-m2-ledger'
TARGETS = {'T1-sel-lora': ('target_adapter', 'T1-sel-lora'), 'T2-rand-lora': ('target_adapter', 'T2-rand-lora'),
           'T3-sel-full': ('target_checkpoint', 'T3-sel-full'), 'F1-oldfull': ('target_checkpoint', 'F1-oldfull')}
RELAXED = ('R1-relaxcut', 'R2-relaxset')
CK = 'checkpoint-006280'
STACK_PLAN = 'docs/overnight-2026-10-29-plan.md section 8 (post-hoc addendum, no gate)'
STACK_ARMS = {'auf-strict': 'strict', 'auf-delta4': DELTA4}  # same names and rules as the reference entries
STACK_REFERENCES = ('strict', 'delta-4')
STACK_SAME_PATH = {'auf-strict': 'hook-strict'}  # extra row: the same decoder path (admission hook, strict rule)


def stamp():
    t = dt.datetime.now(dt.timezone.utc)
    return t.strftime('%Y-%m-%d %H:%M:%S UTC'), t.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def verdict(path):
    try:
        return json.loads(Path(path).read_text()).get('verdict')
    except (OSError, ValueError):
        return None


def arm_spec(**kw):
    """A spec entry: the defaults, then the given fields."""
    d = dict(name=None, rule=None, reference=None, post_answer=False, target_adapter=None, target_checkpoint=None,
             drafter=None, gate=None)
    d.update(kw)
    return d


def plan(o, models, auf):
    """(spec list, arms list, notes)."""
    dec = Path(o) / 'decisions'
    spec, notes = [], []
    refs = {}

    def add_ref(name, **kw):
        if name not in refs:
            refs[name] = arm_spec(name=name, **kw)

    for arm, (kind, folder) in TARGETS.items():
        v = verdict(dec / f'G-T-{arm}.json')
        notes.append(f'G-T-{arm}: {v}')
        if v == 'PASS':
            spec.append(arm_spec(name=arm, rule='strict', reference='strict', gate=f'G-T-{arm}',
                                 **{kind: str(Path(models) / folder)}))
    for arm, (kind, folder) in TARGETS.items():
        v = verdict(dec / f'G-F-{arm}.json')
        if v is None:
            continue
        notes.append(f'G-F-{arm}: {v}')
        if v == 'PASS':
            add_ref('auf-strict', rule='strict', drafter=str(auf))
            spec.append(arm_spec(name=f'refit-{arm}', rule='strict', reference='auf-strict', gate=f'G-F-{arm}',
                                 drafter=str(Path(models) / f'refit-{arm}' / CK), **{kind: str(Path(models) / folder)}))
    for arm in RELAXED:
        v = verdict(dec / f'G-R-{arm}.json')
        notes.append(f'G-R-{arm}: {v}')
        if v == 'PASS':
            add_ref('auf-delta4', rule=DELTA4, drafter=str(auf))
            spec.append(arm_spec(name=f'{arm}-delta4', rule=DELTA4, reference='auf-delta4', gate=f'G-R-{arm}',
                                 drafter=str(Path(models) / arm / CK)))
    v = verdict(dec / 'G-PA.json')
    notes.append(f'G-PA: {v}')
    if v == 'PASS':
        spec.append(arm_spec(name='PA-delta4', rule=DELTA4, reference='delta-4', post_answer=True, gate='G-PA'))
    stack = verdict(dec / 'STACK.json')
    notes.append(f'STACK: {stack}')
    if stack == 'REPORT':  # plan section 8: after the pre-registered arms, so their entries and order do not change
        for name, rule in STACK_ARMS.items():
            add_ref(name, rule=rule, drafter=str(auf))
            refs[name].update(post_hoc=True, stack=STACK_PLAN,
                              compare_with=list(STACK_REFERENCES) + ([STACK_SAME_PATH[name]] if name in STACK_SAME_PATH
                                                                     else []))
    elif not spec:
        return [], [], notes
    full = list(refs.values()) + spec
    return full, D4_ARMS + [s['name'] for s in full], notes


def cmd_plan(a):
    spec, arms, notes = plan(a.o, a.models, a.auf)
    for n in notes:
        print(n)
    if not spec:
        print('SKIP: no arm passed all its gates (' + '; '.join(notes) + ')')
        return 3
    missing = [s[k] for s in spec for k in ('target_adapter', 'target_checkpoint', 'drafter') if s.get(k)
               and not Path(s[k]).is_dir()]
    if missing:
        print(f'FAIL: model directories missing: {missing}')
        return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(spec, indent=2) + '\n')
    Path(a.arms_out).write_text(' '.join(arms) + '\n')
    stack = [s['name'] for s in spec if s.get('post_hoc')]
    if stack:
        print(f'STACK (post-hoc, no gate): {" ".join(stack)} against {" and ".join(STACK_REFERENCES)}')
    print(f'arms: {" ".join(arms)}')
    return 0


def nvidia_smi():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
                       capture_output=True, text=True, timeout=60)
    g = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total',
                        '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
    u, i = stamp()
    procs = [l.strip() for l in q.stdout.splitlines() if l.strip()]
    return dict(time_utc=u, time_ist=i, compute_processes=procs, gpu=g.stdout.strip(), returncode=q.returncode)


def cmd_gpu(a):
    s = nvidia_smi()
    print(json.dumps(s))
    if a.output:
        p = Path(a.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('a') as f:
            f.write(json.dumps(dict(s, label=a.label)) + '\n')
    return 0


def post_hoc_rows(RP, units, keys, clean, spec, resamples):
    """Plan section 8 (STACK): each post-hoc arm against each arm of its compare_with (throughput, wall time,
    length; paired bootstrap over prompts stratified by set, as the candidates). Gate none."""
    rows = []
    for s in spec:
        for ref in s.get('compare_with') or []:
            row = dict(candidate=s['name'], reference=ref, post_hoc=True, gate=None, rule=s['rule'],
                       drafter=s.get('drafter'),
                       throughput_vs_reference=RP.ratio_with_ci(units, keys, s['name'], ref, 'throughput', resamples, 0),
                       wall_time_vs_reference=RP.ratio_with_ci(units, keys, s['name'], ref, 'time', resamples, 0),
                       length_vs_reference=RP.ratio_with_ci(units, keys, s['name'], ref, 'tokens', resamples, 0))
            if ref == STACK_SAME_PATH.get(s['name']):
                row['note'] = 'same decoder path as the candidate (admission hook, strict rule): no hook overhead'
            if clean is not None:
                row['clean_prompts_throughput_vs_reference'] = RP.ratio_with_ci(units, clean, s['name'], ref,
                                                                                'throughput', resamples, 0)
            rows.append(row)
    return rows


def cmd_summary(a):
    import common
    import vd_v1_speed_report as RP
    spec = json.loads(Path(a.spec).read_text())
    input_dir = Path(a.input_dir)
    reference_dir = Path(getattr(a, 'reference_dir', None) or 'results/dflash-baseline-praj')
    reference_dir = reference_dir if reference_dir.is_absolute() else common.ROOT / reference_dir
    r = RP.run(input_dir, [Path(d) for d in a.fullset_dir], reference_dir, a.resamples, 0)
    records = RP.read_jsonl(input_dir / 'records.jsonl')
    schedule = json.loads((input_dir / 'schedule.json').read_text())['calls']
    manifest = json.loads((input_dir / 'manifest.json').read_text())
    units = RP.build_units(records)
    arms = RP.manifest_arms(manifest)
    keys = RP.complete_keys(units, RP.expected_counts(schedule), arms)
    events = RP.read_jsonl(input_dir / 'events.jsonl')
    samples = sorted((e for e in events if e['kind'] == 'sample'), key=lambda e: e['t'])
    flags = RP.contamination(records, samples, manifest.get('watcher', {}).get('seconds', 12.0))
    bad = {(k[2], k[3]) for k, v in flags.items() if v}
    clean = [k for k in keys if k not in bad]
    out = {}
    for s in spec:
        if s.get('reference') is None:
            continue
        res = dict(gate=s.get('gate'), reference=s['reference'],
                   throughput_vs_reference=RP.ratio_with_ci(units, keys, s['name'], s['reference'], 'throughput',
                                                            a.resamples, 0),
                   wall_time_vs_reference=RP.ratio_with_ci(units, keys, s['name'], s['reference'], 'time',
                                                           a.resamples, 0),
                   length_vs_reference=RP.ratio_with_ci(units, keys, s['name'], s['reference'], 'tokens',
                                                        a.resamples, 0),
                   throughput_vs_strict=RP.ratio_with_ci(units, keys, s['name'], 'strict', 'throughput', a.resamples, 0))
        if bad and clean:
            res['clean_prompts_throughput_vs_reference'] = RP.ratio_with_ci(units, clean, s['name'], s['reference'],
                                                                            'throughput', a.resamples, 0)
        out[s['name']] = res
    stack_rows = post_hoc_rows(RP, units, keys, clean if bad and clean else None, spec, a.resamples)
    gpu = [json.loads(l) for l in Path(a.gpu_log).read_text().splitlines()] if a.gpu_log and Path(a.gpu_log).is_file() else []
    u, i = stamp()
    decision = dict(gate='speed', plan='docs/overnight-2026-10-29-plan.md section 4 (Speed) and vd-v1 D4 protocol',
                    status=r['status'], status_reasons=r['status_reasons'], run=r['run'], arms=r['arms'],
                    candidates=out, spec=spec, primary_delta4_vs_strict=r['all_prompts']['primary'],
                    hook_overhead=r['all_prompts']['hook_overhead'],
                    vs_strict=r['all_prompts'].get('vs_strict'), contamination=r['contamination'],
                    checks=dict(identity=r['checks']['identity'], fullset=r['checks']['fullset']),
                    gpu_before_after=gpu, report_json=str(a.report_json) if a.report_json else None,
                    note='Throughput = sum tokens / sum time over prompts (MT-Bench: both turns), median over passes. '
                         'Only an uncontaminated (FINAL) run counts as a speed result.',
                    time_utc=u, time_ist=i)
    if stack_rows:
        decision['post_hoc'] = dict(arm='STACK', plan=STACK_PLAN, post_hoc=True, gate=None, rows=stack_rows,
                                    note='Post-hoc measurement (written after the G-R full sets). Not a gate. Status '
                                         'and contamination are those of the whole run (above).')
    if a.report_json:
        common.write_json(Path(a.report_json), r)
    common.write_json(Path(a.output), decision)
    for name, res in out.items():
        t = res['throughput_vs_reference']
        print(f"{name} / {res['reference']}: throughput x{t['ratio']:.4f} [{t['ci'][0]:.4f}, {t['ci'][1]:.4f}] over "
              f"{t['prompts']} prompts | status {r['status']}")
    for row in stack_rows:
        t, w = row['throughput_vs_reference'], row['wall_time_vs_reference']
        print(f"post-hoc STACK {row['candidate']} / {row['reference']}: throughput x{t['ratio']:.4f} "
              f"[{t['ci'][0]:.4f}, {t['ci'][1]:.4f}] | wall time x{w['ratio']:.4f} [{w['ci'][0]:.4f}, {w['ci'][1]:.4f}] "
              f"over {t['prompts']} prompts | status {r['status']}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('plan')
    q.add_argument('--o', required=True)
    q.add_argument('--models', required=True)
    q.add_argument('--auf', required=True)
    q.add_argument('--out', required=True)
    q.add_argument('--arms-out', required=True)
    g = sub.add_parser('gpu')
    g.add_argument('--output')
    g.add_argument('--label', default='')
    s = sub.add_parser('summary')
    s.add_argument('--input-dir', required=True)
    s.add_argument('--spec', required=True)
    s.add_argument('--fullset-dir', nargs='+', required=True)
    s.add_argument('--output', required=True)
    s.add_argument('--report-json')
    s.add_argument('--gpu-log')
    s.add_argument('--resamples', type=int, default=10000)
    s.add_argument('--reference-dir', default='results/dflash-baseline-praj',
                   help='cap-512 baseline run for the MT-Bench turn-2 check (3090: results/dflash-baseline-vipen-3090)')
    a = p.parse_args(argv)
    return dict(plan=cmd_plan, gpu=cmd_gpu, summary=cmd_summary)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
