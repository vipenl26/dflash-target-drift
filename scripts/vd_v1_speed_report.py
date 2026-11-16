"""vd-v1 D4 speed report: delta-4-k1-m2-ledger against strict DFlash, from one exclusive praj run.

Input (pull it with results/vd-v1/pull-speed-from-praj.sh): <input-dir>/records.jsonl, events.jsonl,
manifest.json and schedule.json of scripts/vd_v1_speed.py. Output: results/vd-v1/speed.md and speed.json.

Unit: one prompt (MT-Bench: both turns summed). For each prompt and arm, time is the median over passes
of the per-pass time, and tokens is the median over passes of the per-pass tokens. Tokens are the same in
every pass when decoding is deterministic; the report counts each difference.

Primary: throughput ratio delta-4 / strict = (sum tokens / sum time) of delta-4 over the same for strict,
pooled over the prompts, with a paired bootstrap CI over prompts, stratified by set (10,000 resamples,
seed 0, 95 % percentile interval). Also per set.

Secondary: hook-strict / strict (hook overhead), delta-4 / hook-strict (admission gain with the same
implementation), wall-time ratio delta-4 / strict (includes the length change), speedup against ar
(official decode TPOT and full wall time), and the gain that tokens per round predict (if the time per
round did not change) against the measured gain.

Checks: hook-strict outputs equal strict outputs; strict and delta-4 outputs agree with the cap-2048
full-set outputs of the same prompts (4 sets, first min(len) tokens); pass-to-pass stability; output
differences between passes; contamination. The report computes contamination again from the watcher
samples in events.jsonl. If any timed call is contaminated, the header says PROVISIONAL and the report also
gives the numbers without the contaminated prompts.

More arms (vd-v1 D3, vd_v1_speed.py --arms): the arms come from the manifest (settings.arms). With arms beyond
the D4 default, the report adds: the throughput ratio of each arm over strict, the throughput and wall-time
ratios of each judge arm (an arm whose manifest entry has a judge) over delta-4, all with the same paired
bootstrap; and the judge's own time per arm from the records ("judge": calls, seconds; admission.AdmissionHook):
judge seconds / timed decoder seconds (gate 5 of proposal section 5: at most 2 %), judge ms per round, ms per
call, and the extra ms per round of the arm over delta-4 (a second, independent estimate of the judge cost).
The full-set agreement check then also covers the judge arms (--fullset-dir lists the run directories to
search, D4 and D3).
"""
import common
import argparse
import datetime as dt
import json
from pathlib import Path
import statistics

import numpy as np

import vd_v1_speed as S

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NUM, DEN = 'delta-4', 'strict'
DEFAULT_INPUT = 'results/vd-v1-speed'
GATE5_SHARE = 0.02  # gate 5: judge time at most 2 % of the round time


def manifest_arms(manifest):
    """The DFlash arms of a run (settings.arms without ar); the D4 default when the manifest has none."""
    arms = [a for a in ((manifest or {}).get('settings') or {}).get('arms') or [] if a != 'ar']
    return tuple(arms) if arms else S.DFLASH_ARMS


def manifest_judge_arms(manifest):
    """The arms whose manifest entry has a judge (vd_v1_speed.build_manifest), in run order."""
    entries = (manifest or {}).get('arms') or {}
    return tuple(a for a in manifest_arms(manifest) if isinstance(entries.get(a), dict) and entries[a].get('judge'))


def utc_ist(t):
    now = dt.datetime.fromtimestamp(t, dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC ({now.astimezone(IST):%Y-%m-%d %H:%M:%S} IST)'


def read_jsonl(path):
    """Complete lines of a JSONL file (a truncated last line is dropped)."""
    path = Path(path)
    if not path.is_file():
        return []
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    return [json.loads(x) for x in data[:end].split(b'\n')[:-1] if x.strip()]


# ---------------------------------------------------------------------------
# Contamination
# ---------------------------------------------------------------------------

def contamination(records, samples, period):
    """Reasons per call key: the watcher windows from events.jsonl plus the flag written with the record."""
    windows = S.taint_windows(samples, period)
    out = {}
    for r in records:
        reasons = set(r.get('contamination') or []) | set(S.overlap_reasons(r['t_start_unix'], r['t_end_unix'], windows))
        if r.get('contaminated') and not reasons:
            reasons.add('flagged-at-write')
        out[S.call_key(r)] = sorted(reasons)
    return out


# ---------------------------------------------------------------------------
# Units and ratios
# ---------------------------------------------------------------------------

def median(values):
    return float(statistics.median(values))


def build_units(records):
    """{(set, index): {arm: unit}}. unit: per-pass sums, medians over passes, per-turn TPOT/TTFT medians."""
    raw = {}
    for r in records:
        per_pass = raw.setdefault((r['set'], r['index']), {}).setdefault(r['arm'], {}).setdefault(r['pass'], {})
        per_pass[r['turn']] = r
    units = {}
    for key, arms in raw.items():
        for arm, passes in arms.items():
            sums = {}
            for k, turns in passes.items():
                rs = [turns[t] for t in sorted(turns)]
                sums[k] = dict(tokens=sum(x['output_tokens'] for x in rs), time=sum(x['wall_seconds'] for x in rs),
                               rounds=sum(x['rounds'] for x in rs),
                               committed=sum(sum(x['acceptance_lengths']) for x in rs), turns=len(rs))
            turn_ids = sorted({t for turns in passes.values() for t in turns})
            u = dict(passes=len(passes), turns=max(v['turns'] for v in sums.values()),
                     per_pass={k: dict(v) for k, v in sums.items()},
                     tokens_vary=len({v['tokens'] for v in sums.values()}) > 1,
                     tpot={t: median([passes[k][t]['tpot_seconds'] for k in passes if t in passes[k]]) for t in turn_ids},
                     ttft={t: median([passes[k][t]['ttft_seconds'] for k in passes if t in passes[k]]) for t in turn_ids},
                     turn_tokens={t: median([passes[k][t]['output_tokens'] for k in passes if t in passes[k]])
                                  for t in turn_ids})
            for field in ('tokens', 'time', 'rounds', 'committed'):
                u[field] = median([v[field] for v in sums.values()])
            units.setdefault(key, {})[arm] = u
    return units


def expected_counts(schedule):
    """{(set, index): {arm: (passes, turns)}} that the schedule asks for."""
    out = {}
    for c in schedule:
        d = out.setdefault((c['set'], c['index']), {}).setdefault(c['arm'], [set(), set()])
        d[0].add(c['pass'])
        d[1].add(c['turn'])
    return {k: {a: (len(v[0]), len(v[1])) for a, v in arms.items()} for k, arms in out.items()}


def complete_keys(units, expected, arms):
    """Prompts where every listed arm that the schedule has for the prompt has all scheduled passes and turns."""
    keys = []
    for key, want in expected.items():
        have = units.get(key, {})
        ok = any(a in want for a in arms)
        for a in arms:
            if a not in want:
                continue
            passes, turns = want[a]
            u = have.get(a)
            if u is None or u['passes'] != passes or any(v['turns'] != turns for v in u['per_pass'].values()):
                ok = False
                break
        if ok:
            keys.append(key)
    return sorted(keys, key=lambda k: (S.SETS.index(k[0]) if k[0] in S.SETS else 99, k[1]))


def by_set(keys):
    groups = {}
    for k in keys:
        groups.setdefault(k[0], []).append(k)
    return {s: groups[s] for s in S.SETS if s in groups}


def sums(units, keys, arm, field):
    return float(sum(units[k][arm][field] for k in keys))


def throughput(units, keys, arm):
    return sums(units, keys, arm, 'tokens') / sums(units, keys, arm, 'time')


def throughput_ratio(units, keys, num, den):
    return throughput(units, keys, num) / throughput(units, keys, den)


def time_ratio(units, keys, num, den):
    return sums(units, keys, num, 'time') / sums(units, keys, den, 'time')


def columns(units, keys, spec):
    return np.array([[units[k][arm][field] for arm, field in spec] for k in keys], dtype=float).reshape(len(keys), len(spec))


def bootstrap(groups, stat, n=10000, seed=0):
    """Percentile 95 % interval of stat(column sums) over resamples of rows within each group (stratum)."""
    rng = np.random.default_rng(seed)
    total = None
    for g in groups:
        if len(g) == 0:
            continue
        idx = rng.integers(0, len(g), size=(n, len(g)))
        part = g[idx].sum(axis=1)
        total = part if total is None else total + part
    values = stat(total)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def throughput_stat(s):
    return (s[:, 0] / s[:, 1]) / (s[:, 2] / s[:, 3])


def time_stat(s):
    return s[:, 0] / s[:, 1]


def ratio_with_ci(units, keys, num, den, kind='throughput', n=10000, seed=0):
    """Pooled ratio and its stratified paired bootstrap CI, overall and per set."""
    if kind == 'throughput':
        spec, stat, point = [(num, 'tokens'), (num, 'time'), (den, 'tokens'), (den, 'time')], throughput_stat, throughput_ratio
    elif kind == 'time':
        spec, stat, point = [(num, 'time'), (den, 'time')], time_stat, time_ratio
    else:  # tokens
        spec, stat = [(num, 'tokens'), (den, 'tokens')], time_stat
        point = lambda u, ks, a, b: sums(u, ks, a, 'tokens') / sums(u, ks, b, 'tokens')
    groups = by_set(keys)
    out = dict(num=num, den=den, kind=kind, prompts=len(keys), ratio=point(units, keys, num, den),
               ci=bootstrap([columns(units, ks, spec) for ks in groups.values()], stat, n, seed))
    out['per_set'] = {s: dict(prompts=len(ks), ratio=point(units, ks, num, den),
                              ci=bootstrap([columns(units, ks, spec)], stat, n, seed)) for s, ks in groups.items()}
    return out


def arm_table(units, keys, arm, records):
    tokens, time_, rounds, committed = (sums(units, keys, arm, f) for f in ('tokens', 'time', 'rounds', 'committed'))
    ttft = [v for k in keys for v in units[k][arm]['ttft'].values()]
    tpot = [v for k in keys for v in units[k][arm]['tpot'].values()]
    out = dict(prompts=len(keys), turns=len(tpot), tokens=tokens, seconds=time_, tokens_per_second=tokens / time_,
               rounds=rounds, tokens_per_round=tokens / rounds, committed_per_round=committed / rounds,
               ms_per_round=1000 * time_ / rounds, mean_ttft_ms=1000 * float(np.mean(ttft)),
               official_decode_tokens_per_second=1 / float(np.mean(tpot)))
    if any(r['arm'] == arm and r.get('admission') for r in records):
        mine = {(k[0], k[1]) for k in keys}
        adm = [r['admission'] for r in records if r['arm'] == arm and r['pass'] == 0 and (r['set'], r['index']) in mine
               and r.get('admission')]
        c = sum(x['committed_tokens'] for x in adm)
        out['admissions_per_100'] = 100 * sum(x['admissions'] for x in adm) / c if c else None
    return out


def judge_time(records, keys, arm, ms_per_round_ref=None):
    """The judge's own time in the timed calls of one arm (all passes, the prompts in `keys`).

    share = judge seconds / timed decoder seconds; gate 5 asks share <= 2 %. Also judge ms per round, per call,
    calls per round, and (with ms_per_round_ref, the delta-4 ms per round from the medians) the extra ms per round.
    """
    mine = {(k[0], k[1]) for k in keys}
    recs = [r for r in records if r['arm'] == arm and (r['set'], r['index']) in mine]
    judged = [r for r in recs if r.get('judge')]
    if not judged:
        return None
    seconds = sum(r['judge']['seconds'] for r in judged)
    calls = sum(r['judge']['calls'] for r in judged)
    wall = sum(r['wall_seconds'] for r in recs)
    rounds = sum(r['rounds'] for r in recs)
    out = dict(calls=calls, judge_seconds=seconds, wall_seconds=wall, rounds=rounds,
               share=seconds / wall if wall else None, judge_ms_per_round=1000 * seconds / rounds if rounds else None,
               ms_per_call=1000 * seconds / calls if calls else None, calls_per_round=calls / rounds if rounds else None,
               ms_per_round=1000 * wall / rounds if rounds else None)
    out['gate5'] = None if out['share'] is None else bool(out['share'] <= GATE5_SHARE)
    if ms_per_round_ref is not None and out['ms_per_round'] is not None:
        out['extra_ms_per_round_vs_delta4'] = out['ms_per_round'] - ms_per_round_ref
    return out


def speedup_vs_ar(units, keys, arm):
    """Official decode speedup (mean ar TPOT / mean arm TPOT over turns) and full wall-time speedups against ar."""
    if not keys:
        return None
    pairs = [(units[k]['ar']['tpot'][t], units[k][arm]['tpot'][t]) for k in keys for t in units[k][arm]['tpot']
             if t in units[k]['ar']['tpot']]
    out = dict(prompts=len(keys), turns=len(pairs),
               official_decode_speedup=float(np.mean([a for a, _ in pairs]) / np.mean([b for _, b in pairs])),
               wall_time_speedup=time_ratio(units, keys, 'ar', arm),
               throughput_speedup=throughput_ratio(units, keys, arm, 'ar'))
    out['per_set'] = {}
    for s, ks in by_set(keys).items():
        p = [(units[k]['ar']['tpot'][t], units[k][arm]['tpot'][t]) for k in ks for t in units[k][arm]['tpot']
             if t in units[k]['ar']['tpot']]
        out['per_set'][s] = dict(official_decode_speedup=float(np.mean([a for a, _ in p]) / np.mean([b for _, b in p])),
                                 wall_time_speedup=time_ratio(units, ks, 'ar', arm),
                                 throughput_speedup=throughput_ratio(units, ks, arm, 'ar'))
    return out


def analysis(units, keys, records, ar_keys=(), n=10000, seed=0, arms=S.DFLASH_ARMS, judge_arms=()):
    """All ratios on `keys` (prompts complete for the DFlash arms); ar numbers on the subset `ar_keys`.

    With arms beyond the D4 default: vs_strict (each arm / strict), vs_delta4 and vs_delta4_time (each judge
    arm / delta-4) and judge_time (each arm with judge records)."""
    out = dict(prompts=len(keys))
    out['primary'] = ratio_with_ci(units, keys, NUM, DEN, 'throughput', n, seed)
    out['hook_overhead'] = ratio_with_ci(units, keys, 'hook-strict', 'strict', 'throughput', n, seed)
    out['admission_gain_same_impl'] = ratio_with_ci(units, keys, NUM, 'hook-strict', 'throughput', n, seed)
    out['wall_time_ratio'] = ratio_with_ci(units, keys, NUM, DEN, 'time', n, seed)
    out['length_ratio'] = ratio_with_ci(units, keys, NUM, DEN, 'tokens', n, seed)
    out['arms'] = {arm: arm_table(units, keys, arm, records) for arm in arms}
    if tuple(arms) != S.DFLASH_ARMS:
        out['vs_strict'] = {arm: ratio_with_ci(units, keys, arm, DEN, 'throughput', n, seed) for arm in arms if arm != DEN}
        out['vs_delta4'] = {arm: ratio_with_ci(units, keys, arm, NUM, 'throughput', n, seed) for arm in judge_arms}
        out['vs_delta4_time'] = {arm: ratio_with_ci(units, keys, arm, NUM, 'time', n, seed) for arm in judge_arms}
        ref = out['arms'][NUM]['ms_per_round']
        out['judge_time'] = {arm: judge_time(records, keys, arm, ref) for arm in arms}
        out['judge_time'] = {k: v for k, v in out['judge_time'].items() if v}
    ar_keys = [k for k in keys if k in set(ar_keys)]
    if ar_keys:
        out['arms']['ar'] = arm_table(units, ar_keys, 'ar', records)
    out['speedup_vs_ar'] = {arm: speedup_vs_ar(units, ar_keys, arm) for arm in (DEN, NUM)}
    a, b = out['arms'][NUM], out['arms'][DEN]
    predicted = a['tokens_per_round'] / b['tokens_per_round']
    out['prediction'] = dict(
        predicted_throughput_ratio=predicted,
        committed_per_round_ratio=a['committed_per_round'] / b['committed_per_round'],
        rounds_ratio=a['rounds'] / b['rounds'],
        measured_throughput_ratio=out['primary']['ratio'],
        measured_over_predicted=out['primary']['ratio'] / predicted,
        ms_per_round_ratio=a['ms_per_round'] / b['ms_per_round'],
        hook_ms_per_round_ratio=out['arms']['hook-strict']['ms_per_round'] / b['ms_per_round'])
    return out


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def identity_check(records):
    """hook-strict == strict for every (pass, set, index, turn) where both ran."""
    outputs = {S.call_key(r): r['output_ids'] for r in records if r['arm'] in S.IDENTITY_PAIR}
    bad, compared = S.identity_mismatches(outputs)
    return dict(compared=compared, equal=compared - len(bad), mismatches=[list(x) for x in bad[:20]])


def determinism_check(records):
    """(arm, set, index, turn) whose outputs differ between passes."""
    seen = {}
    for r in records:
        seen.setdefault((r['arm'], r['set'], r['index'], r['turn']), set()).add(tuple(r['output_ids']))
    multi = [k for k, v in seen.items() if len(v) > 1]
    checked = sum(1 for k, v in seen.items())
    return dict(checked=checked, differing=len(multi), examples=[list(k) for k in sorted(multi)[:20]])


def fullset_outputs(fullset_dir, arm_dir, name):
    out = {}
    for path in sorted((Path(fullset_dir) / arm_dir).glob(f'{name}.shard*.jsonl')):
        for rec in read_jsonl(path):
            out[rec['input_hash']] = rec['output_ids']
    return out


def fullset_dirs_for(arms, fullset_dir):
    """{arm: (run directory, arm directory)} of the arms with full-set outputs. ``fullset_dir`` is one directory
    or a list searched in order; the arm directory is strict or the config name (vd_v1_speed.arm_config_name)."""
    dirs = [Path(d) for d in (fullset_dir if isinstance(fullset_dir, (list, tuple)) else [fullset_dir])]
    out = {}
    for arm in arms:
        if arm == 'hook-strict':
            continue
        name = 'strict' if arm == 'strict' else S.arm_config_name(arm)
        found = next((d for d in dirs if (d / name).is_dir()), None)
        if found is not None or arm in S.FULLSET_ARMS:
            out[arm] = (found if found is not None else dirs[0], name)
    return out


def fullset_check(records, fullset_dir, arms=tuple(S.FULLSET_ARMS)):
    """First-turn outputs against the cap-2048 full-set outputs of the same input (4 sets): strict and delta-4,
    and (with more arms) every arm that has a full-set run in one of the directories."""
    out = {}
    for arm, (directory, arm_dir) in fullset_dirs_for(arms, fullset_dir).items():
        for name in S.SETS:
            if name == 'mt-bench':
                continue
            ref = fullset_outputs(directory, arm_dir, name)
            mine = [r for r in records if r['arm'] == arm and r['set'] == name and r['turn'] == 1]
            if not mine:
                continue
            found = [r for r in mine if r['input_hash'] in ref]
            prefix = exact = 0
            first_diff = []
            for r in found:
                theirs = ref[r['input_hash']]
                m = min(len(theirs), len(r['output_ids']))
                if r['output_ids'][:m] == theirs[:m]:
                    prefix += 1
                else:
                    first_diff.append(next(i for i in range(m) if r['output_ids'][i] != theirs[i]))
                exact += r['output_ids'] == theirs
            out[f'{arm}/{name}'] = dict(calls=len(mine), found=len(found), prefix_agree=prefix, exact=exact,
                                        first_difference_positions=sorted(first_diff)[:10])
    return out


def mtbench_turn2_check(records, reference_dir):
    """Strict turn-2 input hash against the cap-512 reference where the reference turn 1 stopped before its cap."""
    ref = S.reference_turn_records(reference_dir, 'mt-bench')
    if ref is None:
        return None
    eligible = match = 0
    for r in records:
        if r['arm'] != 'strict' or r['set'] != 'mt-bench' or r['turn'] != 2 or r['pass'] != 0:
            continue
        turns = ref['prompts'][r['index']]
        if len(turns) < 2 or turns[0]['output_tokens'] >= (ref['cap'] or 0):
            continue
        eligible += 1
        match += turns[1]['input_hash'] == r['input_hash']
    return dict(eligible=eligible, match=match, reference_cap=ref['cap'])


def stability(units, keys, arms=S.DFLASH_ARMS):
    """Pooled throughput per pass for each DFlash arm, and the delta-4 / strict ratio per pass."""
    out = {}
    passes = sorted({k for key in keys for k in units[key][DEN]['per_pass']})
    for arm in arms:
        per = []
        for p in passes:
            tok = sum(units[k][arm]['per_pass'][p]['tokens'] for k in keys if p in units[k][arm]['per_pass'])
            sec = sum(units[k][arm]['per_pass'][p]['time'] for k in keys if p in units[k][arm]['per_pass'])
            per.append(tok / sec if sec else None)
        vals = [v for v in per if v]
        out[arm] = dict(per_pass=per, spread=(max(vals) / min(vals) - 1) if vals else None)
    out['ratio_per_pass'] = [a / b if a and b else None for a, b in zip(out[NUM]['per_pass'], out[DEN]['per_pass'])]
    cv = []
    for k in keys:
        times = [v['time'] for v in units[k][DEN]['per_pass'].values()]
        if len(times) > 1:
            cv.append(statistics.pstdev(times) / statistics.fmean(times))
    out['strict_prompt_time_cv_median'] = float(statistics.median(cv)) if cv else None
    return out


def gpu_state(samples, t0, t1):
    inside = [s for s in samples if s.get('ok') and t0 <= s['t'] <= t1]

    def stat(key):
        v = [s[key] for s in inside if s.get(key) is not None]
        return dict(min=min(v), median=float(statistics.median(v)), max=max(v)) if v else None
    return dict(samples=len(inside), sm_clock_mhz=stat('sm_clock_mhz'), temp_c=stat('temp_c'), power_w=stat('power_w'),
                load1=stat('load1'))


def watcher_check(samples, events, t0, t1, period):
    ok = [s for s in samples if s.get('ok')]
    during = sorted(s['t'] for s in samples if t0 - period <= s['t'] <= t1 + period)
    gaps = [b - a for a, b in zip(during, during[1:])]
    loaded = [e['t'] for e in events if e['kind'] == 'models-loaded']
    after = [s for s in ok if loaded and s['t'] >= min(loaded)]
    starts = [e for e in events if e['kind'] == 'start']
    return dict(samples=len(samples), failed=len(samples) - len(ok), max_gap_seconds=max(gaps) if gaps else None,
                own_seen_after_load=(sum(bool(s.get('own_seen')) for s in after), len(after)),
                starts=len(starts), starts_exclusive=sum(bool(e.get('exclusive')) for e in starts),
                gate_open=sum(e['kind'] == 'gate-open' for e in events),
                identity_events=sum(e['kind'] == 'identity-mismatch' for e in events))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def run(input_dir, fullset_dir, reference_dir, n=10000, seed=0):
    input_dir = Path(input_dir)
    manifest = json.loads((input_dir / 'manifest.json').read_text())
    schedule = json.loads((input_dir / 'schedule.json').read_text())['calls']
    records = read_jsonl(input_dir / 'records.jsonl')
    events = read_jsonl(input_dir / 'events.jsonl')
    if not records:
        raise SystemExit(f'no records in {input_dir}')
    period = manifest.get('watcher', {}).get('seconds', 12.0)
    samples = sorted((e for e in events if e['kind'] == 'sample'), key=lambda e: e['t'])
    flags = contamination(records, samples, period)
    t0 = min(r['t_start_unix'] for r in records)
    t1 = max(r['t_end_unix'] for r in records)
    units = build_units(records)
    expected = expected_counts(schedule)
    arms, judges = manifest_arms(manifest), manifest_judge_arms(manifest)
    keys = complete_keys(units, expected, arms)
    ar_keys = complete_keys(units, expected, ('ar',))
    if not keys:
        raise SystemExit('no prompt has all DFlash arms in all passes yet')
    bad_calls = {k: v for k, v in flags.items() if v}
    bad_prompts = sorted({(k[2], k[3]) for k in bad_calls})
    reasons = {}
    for v in bad_calls.values():
        for x in v:
            reasons[x] = reasons.get(x, 0) + 1
    watch = watcher_check(samples, events, t0, t1, period)
    status_reasons = []
    if bad_calls:
        status_reasons.append(f'{len(bad_calls)} contaminated timed calls')
    if len(records) < len(schedule):
        status_reasons.append(f'incomplete run ({len(records)}/{len(schedule)} calls)')
    if watch['starts'] and watch['starts_exclusive'] < watch['starts']:
        status_reasons.append('a start without the exclusive gate')
    seen, total = watch['own_seen_after_load']
    if total and not seen:
        status_reasons.append('nvidia-smi never listed this process (tenant detection not verified)')
    out = dict(
        generated=utc_ist(dt.datetime.now(dt.timezone.utc).timestamp()), input_dir=str(input_dir),
        status='PROVISIONAL' if status_reasons else 'FINAL', status_reasons=status_reasons,
        run=dict(start=utc_ist(t0), end=utc_ist(t1), hours=(t1 - t0) / 3600, gpu=manifest.get('gpu'),
                 host=manifest.get('host'), settings=manifest.get('settings'), calls=len(records),
                 scheduled=len(schedule), complete_prompts=len(keys), prompts=len(expected)),
        arms=list(arms), judge_arms=list(judges),
        all_prompts=analysis(units, keys, records, ar_keys, n, seed, arms, judges),
        checks=dict(identity=identity_check(records), determinism=determinism_check(records),
                    fullset=fullset_check(records, fullset_dir, arms if arms != S.DFLASH_ARMS else tuple(S.FULLSET_ARMS)),
                    mtbench_turn2=mtbench_turn2_check(records, reference_dir),
                    stability=stability(units, keys, arms)),
        contamination=dict(calls=len(bad_calls), prompts=len(bad_prompts), reasons=reasons,
                           examples=[list(k) + [v] for k, v in sorted(bad_calls.items())[:20]]),
        watcher=watch, gpu_state=gpu_state(samples, t0, t1), bootstrap=dict(resamples=n, seed=seed),
        tokens_vary_prompts=sorted({f'{k[0]}#{k[1]}/{a}' for k in keys for a, u in units[k].items() if u['tokens_vary']}))
    if bad_calls:
        clean = [k for k in keys if k not in set(bad_prompts)]
        out['clean_prompts'] = analysis(units, clean, records, ar_keys, n, seed, arms, judges) if clean else None
    return out


def fmt_ci(x):
    return f"x{x['ratio']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"


def ratio_rows(block):
    rows = ['| Comparison | All sets | ' + ' | '.join(block['primary']['per_set']) + ' |',
            '|---|---|' + '---|' * len(block['primary']['per_set'])]
    for label, key in (('Throughput delta-4 / strict (primary)', 'primary'),
                       ('Throughput hook-strict / strict (hook overhead)', 'hook_overhead'),
                       ('Throughput delta-4 / hook-strict (same implementation)', 'admission_gain_same_impl'),
                       ('Wall time delta-4 / strict (includes length change)', 'wall_time_ratio'),
                       ('Output tokens delta-4 / strict', 'length_ratio')):
        x = block[key]
        rows.append(f'| {label} | {fmt_ci(x)} | ' + ' | '.join(fmt_ci(v) for v in x['per_set'].values()) + ' |')
    return rows


def arm_rows(block, arms=S.DFLASH_ARMS):
    rows = ['| Arm | Prompts | Turns | Tokens | Seconds | Tokens/s | Rounds | Tokens/round | Committed/round | '
            'ms/round | Mean TTFT ms | Official decode tok/s | Admissions/100 |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm in ('ar',) + tuple(arms):
        a = block['arms'].get(arm)
        if not a:
            continue
        adm = a.get('admissions_per_100')
        rows.append(f"| {arm} | {a['prompts']} | {a['turns']} | {a['tokens']:.0f} | {a['seconds']:.1f} | "
                    f"{a['tokens_per_second']:.1f} | {a['rounds']:.0f} | {a['tokens_per_round']:.3f} | "
                    f"{a['committed_per_round']:.3f} | {a['ms_per_round']:.2f} | {a['mean_ttft_ms']:.1f} | "
                    f"{a['official_decode_tokens_per_second']:.1f} | {'' if adm is None else f'{adm:.2f}'} |")
    return rows


def speedup_rows(block):
    rows = ['| Arm | Set | Official decode speedup (mean TPOT) | Full wall-time speedup | Throughput speedup |',
            '|---|---|---|---|---|']
    for arm, x in block['speedup_vs_ar'].items():
        if not x:
            continue
        rows.append(f"| {arm} | all | x{x['official_decode_speedup']:.3f} | x{x['wall_time_speedup']:.3f} | "
                    f"x{x['throughput_speedup']:.3f} |")
        for s, v in x['per_set'].items():
            rows.append(f"| {arm} | {s} | x{v['official_decode_speedup']:.3f} | x{v['wall_time_speedup']:.3f} | "
                        f"x{v['throughput_speedup']:.3f} |")
    return rows


def extra_rows(block, judge_arms):
    """D3 tables: each arm / strict, each judge arm / delta-4 (throughput and wall time), and the judge time."""
    sets = list(block['primary']['per_set'])
    head = ['| Comparison | All sets | ' + ' | '.join(sets) + ' |', '|---|---|' + '---|' * len(sets)]
    rows = ['## Each arm against strict', '',
            'Throughput ratio arm / strict, with the paired bootstrap of the primary result.', ''] + head
    for arm, x in block['vs_strict'].items():
        rows.append(f'| Throughput {arm} / strict | {fmt_ci(x)} | ' + ' | '.join(fmt_ci(v) for v in x['per_set'].values()) + ' |')
    if judge_arms:
        rows += ['', '## Judge arms against delta-4', '',
                 'Throughput ratio and wall-time ratio judge arm / delta-4 (the best fixed rule), same bootstrap. A '
                 'throughput ratio above 1 means that the judge arm makes tokens faster than delta-4; the wall-time '
                 'ratio also contains the change in output length.', ''] + head
        for arm in judge_arms:
            x, t = block['vs_delta4'][arm], block['vs_delta4_time'][arm]
            rows.append(f'| Throughput {arm} / delta-4 | {fmt_ci(x)} | ' + ' | '.join(fmt_ci(v) for v in x['per_set'].values()) + ' |')
            rows.append(f'| Wall time {arm} / delta-4 | {fmt_ci(t)} | ' + ' | '.join(fmt_ci(v) for v in t['per_set'].values()) + ' |')
    jt = block.get('judge_time') or {}
    if jt:
        rows += ['', '## Judge time (gate 5)', '',
                 'The judge\'s own time inside the timed calls: block_features and the judge, between two perf_counter '
                 'reads in the hook (admission.AdmissionHook), summed over all passes. Share = judge seconds / timed '
                 f'decoder seconds of the arm; gate 5 asks at most {100 * GATE5_SHARE:.0f} %. Extra ms/round = the arm\'s '
                 'ms per round minus the delta-4 ms per round (medians over passes): a second estimate that also holds '
                 'other differences between the arms (path, length).', '',
                 '| Arm | Judge calls | Calls/round | ms/call | Judge ms/round | Arm ms/round | Share of time | Gate 5 | '
                 'Extra ms/round vs delta-4 |', '|---|---|---|---|---|---|---|---|---|']
        for arm, v in jt.items():
            extra = v.get('extra_ms_per_round_vs_delta4')
            rows.append(f"| {arm} | {v['calls']} | {v['calls_per_round']:.3f} | {v['ms_per_call']:.3f} | "
                        f"{v['judge_ms_per_round']:.3f} | {v['ms_per_round']:.2f} | {100 * v['share']:.2f} % | "
                        f"{'yes' if v['gate5'] else 'no'} | {'' if extra is None else f'{extra:+.3f}'} |")
    return rows + ['']


def render(r):
    a = r['all_prompts']
    p = a['primary']
    pr = a['prediction']
    c = r['checks']
    st = c['stability']
    w = r['watcher']
    g = r['gpu_state']
    arms = tuple(r.get('arms') or S.DFLASH_ARMS)
    title = ('vd-v1 D4 speed: delta-4-k1-m2-ledger against strict DFlash' if arms == S.DFLASH_ARMS else
             'vd-v1 D3 speed: ' + ', '.join(x for x in arms if x != DEN) + ' against strict DFlash')
    lines = [f"# {title} ({r['status']})", '',
             f"Generated: {r['generated']}.", '',
             f"Status: **{r['status']}**." + (' Reasons: ' + '; '.join(r['status_reasons']) + '.' if r['status_reasons'] else
                                             ' The run is complete. No timed call is contaminated.'), '',
             '## How to read', '',
             '- One unit is one prompt. For MT-Bench, one unit is both turns together.',
             '- For each prompt and arm, the time is the median over the passes.',
             '- Throughput ratio = (sum of tokens / sum of time) of one arm, divided by the same for the other arm. '
             'A value above 1 means that the first arm makes tokens faster.',
             f"- The interval is a 95 % paired bootstrap interval over prompts, stratified by set "
             f"({r['bootstrap']['resamples']:,} resamples, seed {r['bootstrap']['seed']}).",
             '- `strict` is the official DFlash decoder. `hook-strict` is the hook decoder with admission off; '
             'it must give the same tokens as `strict`. `delta-4` is the hook decoder with delta-4-k1-m2-ledger. '
             '`ar` is the target alone (block size 1).'
             + ('' if arms == S.DFLASH_ARMS else ' Judge arms (' + ', '.join(f'`{x}`' for x in r.get('judge_arms', []))
                + ') are the hook decoder with a judge from configs/vd-v1 and the D1 token classes; `omega-rank` is a '
                'post-hoc control.'),
             '- All times come from this run only. '
             + ('Every start of the run passed the exclusive gate.' if w['starts'] and w['starts_exclusive'] == w['starts']
                else 'Not every start of the run used the exclusive gate.'), '',
             '## Run', '',
             f"- GPU: {r['run']['gpu']}. Host: {r['run']['host']}.",
             f"- Timed calls: {r['run']['start']} to {r['run']['end']} ({r['run']['hours']:.2f} h).",
             f"- Calls: {r['run']['calls']} of {r['run']['scheduled']} scheduled. Complete prompts: "
             f"{r['run']['complete_prompts']} of {r['run']['prompts']}.",
             f"- Settings: {r['run']['settings']['passes']} passes, ar in {r['run']['settings']['ar_passes']} pass(es), "
             f"cap {r['run']['settings']['max_new_tokens']} new tokens, warm-up {r['run']['settings']['warmup_tokens']} "
             'tokens on 3 prompts outside the timed set.',
             f"- GPU state during the timed calls ({g['samples']} watcher samples): SM clock "
             + (f"{g['sm_clock_mhz']['min']:.0f} / {g['sm_clock_mhz']['median']:.0f} / {g['sm_clock_mhz']['max']:.0f} MHz "
                f"(min / median / max), temperature max {g['temp_c']['max']:.0f} C" if g['sm_clock_mhz'] else 'no samples')
             + (f", host load max {g['load1']['max']:.2f}." if g['load1'] else '.'), '',
             '## Primary result', '',
             f"delta-4 / strict throughput ratio: **{fmt_ci(p)}** over {p['prompts']} prompts.", '']
    lines += ratio_rows(a) + ['']
    if 'vs_strict' in a:
        lines += extra_rows(a, r.get('judge_arms', []))
    lines += ['## Arms', ''] + arm_rows(a, arms) + ['',
              'Tokens/round = output tokens / verifier rounds. Committed/round = mean acceptance length '
              '(the last round can go past the cap or the stop token).', '']
    lines += ['## Gain from tokens per round: prediction and measurement', '',
              f"- Tokens per round predict x{pr['predicted_throughput_ratio']:.3f} (time per round the same). "
              f"Committed tokens per round: x{pr['committed_per_round_ratio']:.3f}. Rounds: x{pr['rounds_ratio']:.3f}.",
              f"- The run measures x{pr['measured_throughput_ratio']:.3f}. Measured / predicted = "
              f"{pr['measured_over_predicted']:.3f}.",
              f"- Time per round, delta-4 / strict: x{pr['ms_per_round_ratio']:.3f}. hook-strict / strict: "
              f"x{pr['hook_ms_per_round_ratio']:.3f}.", '']
    if any(a['speedup_vs_ar'].values()):
        lines += ['## Speedup against ar', '',
                  'Official decode speedup = mean ar TPOT / mean arm TPOT over turns (the official formula; TPOT has no '
                  'prefill). Full wall-time speedup = sum of ar time / sum of arm time. MT-Bench turn 2 of ar reads the '
                  'strict answer of turn 1 (as in the official loop).', ''] + speedup_rows(a) + ['']
    else:
        lines += ['## Speedup against ar', '', 'No ar arm in this run (--ar-passes 0).', '']
    lines += ['## Checks', '',
              f"- hook-strict equals strict on {c['identity']['equal']} of {c['identity']['compared']} calls."
              + (f" Differences: {c['identity']['mismatches']}." if c['identity']['mismatches'] else ''),
              f"- Outputs that differ between passes: {c['determinism']['differing']} of {c['determinism']['checked']} "
              '(arm, prompt, turn).' + (f" Examples: {c['determinism']['examples'][:5]}." if c['determinism']['differing'] else ''),
              '- Agreement with the cap-2048 full-set outputs (first min(len) tokens; exact = same length too):']
    for k, v in c['fullset'].items():
        lines.append(f"  - {k}: {v['prefix_agree']} of {v['found']} agree, {v['exact']} exact "
                     f"({v['calls'] - v['found']} calls without a full-set line)"
                     + (f"; first differences at {v['first_difference_positions']}" if v['first_difference_positions'] else ''))
    if c['mtbench_turn2']:
        m = c['mtbench_turn2']
        lines.append(f"- MT-Bench turn 2 (strict, pass 0): the input equals the cap-{m['reference_cap']} reference on "
                     f"{m['match']} of {m['eligible']} prompts whose reference turn 1 stopped before its cap.")
    lines.append(f"- Pass-to-pass throughput (tok/s per pass): " + '; '.join(
        f"{arm} {[round(x, 1) if x else None for x in st[arm]['per_pass']]} (spread {st[arm]['spread'] * 100:.2f} %)"
        for arm in arms if st[arm]['spread'] is not None)
        + f". delta-4 / strict per pass: {[round(x, 4) if x else None for x in st['ratio_per_pass']]}."
        + (f" Median per-prompt CV of strict time: {st['strict_prompt_time_cv_median'] * 100:.2f} %."
           if st['strict_prompt_time_cv_median'] is not None else ''))
    cont = r['contamination']
    lines.append(f"- Contamination: {cont['calls']} calls in {cont['prompts']} prompts"
                 + (f" (reasons: {cont['reasons']})." if cont['calls'] else '.')
                 + f" Watcher: {w['samples']} samples, {w['failed']} failed readings, largest gap "
                 + (f"{w['max_gap_seconds']:.1f} s" if w['max_gap_seconds'] is not None else 'n/a')
                 + f"; nvidia-smi listed this process in {w['own_seen_after_load'][0]} of {w['own_seen_after_load'][1]} "
                 f"samples after the model load. Starts: {w['starts']} ({w['starts_exclusive']} with the exclusive gate).")
    if r.get('clean_prompts'):
        cl = r['clean_prompts']
        lines += ['', '## Without the contaminated prompts', '',
                  f"delta-4 / strict throughput ratio: **{fmt_ci(cl['primary'])}** over {cl['prompts']} prompts.", '']
        lines += ratio_rows(cl)
        if 'vs_strict' in cl:
            lines += [''] + extra_rows(cl, r.get('judge_arms', []))
    lines += ['', '## Limits', '',
              '- The hook runs as admission.py implements it (a full-vocabulary log_softmax on 16 positions, two '
              'host syncs and per-admission records in each round). A faster hook can change the result.',
              '- The run uses batch size 1, greedy decoding, the Transformers backend with sdpa attention, one GPU '
              'type and one host. Other backends (SGLang, vLLM) and batch sizes can give other ratios.',
              '- The watcher calls nvidia-smi every few seconds. This adds a small load in all arms. The arm order '
              'rotation spreads it and any slow drift equally over the arms.',
              '- Other users share the host CPUs. The gate and the watcher check the load average, but a short '
              'load peak between two samples can go unseen.',
              '- 32 prompts per set give wide per-set intervals. The pooled interval is the main result.',
              '- delta-4 changes the output (admissions). Its throughput uses its own output tokens; the wall-time '
              'ratio shows the effect of the length change.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description='vd-v1 D4 speed report (local, on pulled results).')
    p.add_argument('--input-dir', default=DEFAULT_INPUT)
    p.add_argument('--fullset-dir', nargs='+', default=[S.FULLSET_DIR, S.D3_FULLSET_DIR],
                   help='Full-set run directories to search for the agreement check (first match per arm)')
    p.add_argument('--reference-dir', default=S.REFERENCE_DIR)
    p.add_argument('--md', default='results/vd-v1/speed.md')
    p.add_argument('--json', default='results/vd-v1/speed.json')
    p.add_argument('--resamples', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    r = run(common.ROOT / a.input_dir, [common.ROOT / d for d in a.fullset_dir], common.ROOT / a.reference_dir,
            a.resamples, a.seed)
    common.write_json(common.ROOT / a.json, r)
    (common.ROOT / a.md).write_text(render(r))
    x = r['all_prompts']['primary']
    print(f"{r['status']}: delta-4 / strict throughput {fmt_ci(x)} over {x['prompts']} prompts | "
          f"hook-strict / strict {fmt_ci(r['all_prompts']['hook_overhead'])} | wrote {a.md} and {a.json}")
    for arm, v in (r['all_prompts'].get('vs_delta4') or {}).items():
        jt = (r['all_prompts'].get('judge_time') or {}).get(arm)
        print(f"{arm}: / strict {fmt_ci(r['all_prompts']['vs_strict'][arm])} | / delta-4 {fmt_ci(v)}"
              + (f" | judge time {100 * jt['share']:.2f} % of the decoder time (gate 5: <= 2 %)" if jt else ''))


if __name__ == '__main__':
    main()
