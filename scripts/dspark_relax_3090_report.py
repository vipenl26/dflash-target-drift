"""DSpark drafter with a RELAXED accept rule on the RTX 3090, against the best stack (AUF drafter + delta-4 rule).
CPU only; no model, no GPU.

Written 2026-11-29 (IST) for results/dspark-relax-3090. The question: the official DSpark drafter
(dspark_qwen3_4b_block7, verify block 8) with a relaxed accept rule at decode time, on the base target Qwen3-4B (no
adapter). Is it faster than "AUF drafter + delta-4 rule" (x1.163 speed against DFlash strict, -0.22 points;
results/stack-3090/final-report.md), with accuracy not more than 1.0 point below DFlash strict?

Arms (full-set label: run folder, drafter, rule):
  strict                results/vd-v1-3090-fullset       DFlash  strict                (28 Oct, reused)
  delta-4-k1-m2-ledger  results/vd-v1-3090-fullset       DFlash  delta-4-k1-m2-ledger  (28 Oct, reused)
  auf-delta4            results/stack-3090-fullset       AUF     delta-4-k1-m2-ledger  (13 Nov, reused)
  dspark-base-strict    results/dspark-g4-3090-fullset   DSpark  strict                (28 Nov, reused)
  dspark-g4             results/dspark-relax-3090-fullset DSpark sweep-g4-p30          (new)
  dspark-d4             results/dspark-relax-3090-fullset DSpark delta-4-k1-m2-ledger  (new)
Speed: ONE process (results/dspark-relax-3090-speed) with the arms strict, delta-4, auf-delta4, dspark-base, dspark-g4,
dspark-d4. The speed name of an arm is its full-set label, except delta-4 (= delta-4-k1-m2-ledger) and dspark-base
(= dspark-base-strict); --speed-alias SPEED=FULLSET changes this map.

This script imports the functions of scripts/dspark_eval_3090_report.py (R) and scripts/target_eval_3090_report.py (T)
and does not change them: R.comparison (tokens per round, rounds and length ratios on the subsets, bootstrap p,
identical outputs), R.arm_stats, R.accuracy_part (paired accuracy: bootstrap interval stratified by set, exact McNemar
p), R.comparison_lines, R.label_problems, R.dflash_problems, R.speed_units, R.boot_values, T.speed_part (throughput,
wall time and tokens-per-round ratios; median over passes per prompt; only prompts without a contaminated call; speed
outputs against the full-set outputs), T.admission_share. New here: the arms come from four run folders, the rule
check of each label (loop_guard included), the loop count (dflash_free_budget.is_loop), the smoke admission check and
the verdict of the pre-registered decision rule (DECISION_RULE; also in results/dspark-relax-3090/README.md).

Subcommands:

smoke   On the smoke full sets (2 prompts per set): the admission share of each arm and the ledger check of each record
        (admissions <= floor(budget_rate x committed tokens + budget_base), the limit of admission.Ledger). Prints one
        line per arm ('smoke admissions ...'). Exit 4 when an arm in --require-admissions has no admission, when a
        record has more admissions than its ledger allows, or when an arm has no record. Else exit 0.

check   Before grading. Each arm folder holds all 2240 prompts (unless --allow-incomplete), with the same input hash
        per prompt in all arms. Each manifest maps the label to its rule and holds that rule config
        (configs/vd-v1/<rule>.json; a key that an older manifest does not have counts as the AdmissionConfig default,
        for example loop_guard 0 before 18 Nov). The DFlash arms record the pinned DFlash drafter and no override; the
        AUF arm records the sha256 of --auf-dir/model.safetensors; the DSpark arms record drafter_kind dspark, block 8,
        the DSpark source and the sha256 of --dspark-dir/model.safetensors, and no target or drafter override. The new
        labels agree with dspark-base-strict (vd_v1_fullset_grade.compare_manifests) and, block size excepted, with the
        28 Oct DFlash manifest. No label is a smoke run (settings.limit null) unless --allow-incomplete.
        Exit 0 = good, 1 = not good.

report  Writes --md, --json (all numbers) and --summary (the key numbers and the verdict) from the full-set records,
        the grader output (--grades-json and its per-record grade files), the speed run (--speed-dir) and the smoke
        folder. Give '-' for --grades-json, --speed-dir or --smoke-dir to leave that part out.

All times in the outputs are IST.
"""
import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

import common
import admission as ADM
import dspark_eval_3090_report as R
import target_eval_3090_report as T
import vd_v1_fullset as F
import vd_v1_fullset_grade as G
import vd_v1_speed_report as RP
from dflash_free_budget import is_loop

DATASETS = T.DATASETS
SET_SIZES = T.SET_SIZES
STRICT = T.STRICT
D4 = 'delta-4-k1-m2-ledger'
G4 = 'sweep-g4-p30'
OUT = 'results/dspark-relax-3090'
AUF_DIR = '/home/vipen/Documents/viplol/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280'
NEW = ('dspark-g4', 'dspark-d4')
BAR = 'auf-delta4'
DSPARK_BASE = 'dspark-base-strict'
# label: (drafter, rule)
LABEL_INFO = {STRICT: ('DFlash', STRICT), D4: ('DFlash', D4), BAR: ('AUF', D4), DSPARK_BASE: ('DSpark', STRICT),
              'dspark-g4': ('DSpark', G4), 'dspark-d4': ('DSpark', D4)}
LABELS = tuple(LABEL_INFO)
DEFAULT_ARMS = (f'{STRICT}=results/vd-v1-3090-fullset', f'{D4}=results/vd-v1-3090-fullset',
                f'{BAR}=results/stack-3090-fullset', f'{DSPARK_BASE}=results/dspark-g4-3090-fullset',
                'dspark-g4=results/dspark-relax-3090-fullset', 'dspark-d4=results/dspark-relax-3090-fullset')
DEFAULT_ALIASES = (f'{STRICT}={STRICT}', f'delta-4={D4}', f'{BAR}={BAR}', f'dspark-base={DSPARK_BASE}',
                   'dspark-g4=dspark-g4', 'dspark-d4=dspark-d4')
NEW_RULES = ('dspark-g4=' + G4, 'dspark-d4=' + D4)
# The headline pairs (x over y), in this order, with what each pair shows.
PAIRS = (('dspark-g4', BAR, 'the main question: DSpark + gap-4 rule against the best stack'),
         ('dspark-d4', BAR, 'the main question: DSpark + delta-4 rule against the best stack'),
         ('dspark-g4', STRICT, 'against the lossless DFlash baseline'),
         ('dspark-d4', STRICT, 'against the lossless DFlash baseline'),
         (BAR, STRICT, 'the bar: must give about x1.163 speed and -0.22 points again'),
         ('dspark-g4', DSPARK_BASE, 'rule effect: same DSpark drafter, other rule'),
         ('dspark-d4', DSPARK_BASE, 'rule effect: same DSpark drafter, other rule'),
         ('dspark-d4', D4, 'drafter effect: same delta-4 rule, DSpark against DFlash'),
         ('dspark-g4', 'dspark-d4', 'gap-4 rule against delta-4 rule, same DSpark drafter'))
# More comparisons for the notes (not in the headline).
EXTRA_PAIRS = ((DSPARK_BASE, STRICT, 'DSpark strict against DFlash strict, both lossless'),
               (D4, STRICT, 'DFlash delta-4 against DFlash strict, the 28 Oct result'))
DEFAULTS = dict(grades_json=f'{OUT}/dspark-relax-fullset-correctness.json', speed_dir='results/dspark-relax-3090-speed',
                smoke_dir='results/dspark-relax-3090-fullset-smoke', md=f'{OUT}/report.md', json=f'{OUT}/report.json',
                summary=f'{OUT}/summary.json')

# ---------------------------------------------------------------- the pre-registered decision rule
SPEED_CI_LOW = 1.00  # (a) lower end of the throughput interval against auf-delta4 must be ABOVE this
WALL_MAX = 1.00      # (a) wall-time ratio against auf-delta4 must be BELOW this
ACC_MIN = -1.0       # (b) accuracy change against DFlash strict (points) must be >= this
ACC_CI_LOW = -2.0    # (b) lower end of its 95 % interval (points) must be >= this
SET_MIN = -3.0       # (c) no set below this (points, against DFlash strict)
DECISION_RULE = (
    'PASS for an arm when all three hold: (a) speed against auf-delta4 (same process): the lower end of the 95 % '
    'throughput interval is above x1.00 AND the wall-time ratio is below x1.00; (b) accuracy against DFlash strict '
    '(paired, full sets): the change is -1.0 points or more AND the lower end of its 95 % interval is -2.0 points or '
    'more; (c) no set is below -3.0 points against DFlash strict. Else FAIL, with the reason. NO VERDICT when a '
    'number is missing and no part has failed.')

InputError = T.InputError
resolve, optional, read_json, ist = T.resolve, T.optional, T.read_json, T.ist
x_, ci_, pts, pts_ci, pct, pval = T.x, T.ci_text, T.pts, T.pts_ci, T.pct, T.pval
num, pv, pq = R.num, R.pv, R.pq


# ---------------------------------------------------------------- options

def arm_dirs_of(items):
    """{label: run folder} of the six labels: DEFAULT_ARMS, changed by the LABEL=DIR items."""
    dirs = dict(T.parse_pairs(DEFAULT_ARMS, '='))
    for label, d in T.parse_pairs(items or (), '='):
        if label not in LABEL_INFO:
            raise ValueError(f'unknown label {label!r}; the labels are {", ".join(LABELS)}')
        dirs[label] = d
    return dirs


def aliases_of(items):
    """{speed arm: full-set label}."""
    out = dict(T.parse_pairs(items or DEFAULT_ALIASES, '='))
    bad = [f for f in out.values() if f not in LABEL_INFO]
    if bad:
        raise ValueError(f'--speed-alias names unknown full-set labels: {bad}')
    if len(set(out.values())) != len(out):
        raise ValueError('--speed-alias maps two speed arms to one full-set label')
    return out


def rule_config(rule):
    return ADM.AdmissionConfig.from_file(common.ROOT / F.ARM_DIR / f'{rule}.json')


# ---------------------------------------------------------------- loading

def load_all(arm_dirs, sizes=None):
    """({label: {set: {index: record}}}, missing parts). One G.load_arms call per run folder; the same input hash per
    (set, index) in all arms (G.check_hashes_across_arms, ValueError)."""
    sizes = SET_SIZES if sizes is None else sizes
    by_dir = {}
    for label, d in arm_dirs.items():
        by_dir.setdefault(str(resolve(d)), []).append(label)
    raw, missing = {}, []
    for d, labels in by_dir.items():
        if not Path(d).is_dir():
            missing += [f'{label}: {d} (no run directory)' for label in labels]
            continue
        more, miss = G.load_arms(Path(d), labels, list(DATASETS), allow_partial=True, set_sizes=sizes)
        raw.update(more)
        missing += [f'{Path(d).name}: {x}' for x in miss]
    G.check_hashes_across_arms(raw, list(DATASETS))
    order = [label for label in arm_dirs if label in raw]
    return {label: {n: raw[label][n]['records'] for n in DATASETS} for label in order}, missing


def manifest_path(run_dir, label):
    """The manifest of a label: <run>/<label>/manifest.json (label folders), else <run>/manifest.json."""
    p = resolve(run_dir) / label / 'manifest.json'
    return p if p.is_file() else resolve(run_dir) / 'manifest.json'


def manifest_of(run_dir, label):
    p = manifest_path(run_dir, label)
    return (p, json.loads(p.read_text())) if p.is_file() else (p, None)


def arm_config(m, label):
    """The rule config of a label in a manifest: arms[label] (label folders and the 28 Oct run, where the arm name
    is the rule name)."""
    return (m.get('arms') or {}).get(label)


def started_ist(m):
    """The start of a run (manifest started_utc) in IST, or None."""
    s = (m or {}).get('started_utc')
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if t.tzinfo is None:  # started_utc is UTC
        t = t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(T.IST).strftime('%Y-%m-%d %H:%M IST')


# ---------------------------------------------------------------- smoke

def ledger_limit(cfg, committed):
    """The highest admission count that admission.Ledger allows after `committed` tokens."""
    return int(math.floor(float(cfg.budget_rate) * committed + int(cfg.budget_base)))


def smoke_admissions(run_dir, rules, sizes=None):
    """{label: counts} on the smoke records: prompts, output tokens, admissions, share, records above the ledger and the
    largest use of the ledger. A disabled (strict) rule allows no admission."""
    out = {}
    labels = list(rules)
    loaded, missing = G.load_arms(resolve(run_dir), labels, list(DATASETS), allow_partial=True,
                                  set_sizes=sizes) if resolve(run_dir).is_dir() else ({}, [f'{run_dir} (no directory)'])
    for label, rule in rules.items():
        cfg = rule_config(rule)
        recs = [r for n in DATASETS for r in (loaded.get(label, {}).get(n, {}).get('records') or {}).values()]
        adm = over = 0
        tokens = committed = 0
        use = 0.0
        for r in recs:
            m = G.record_metrics(r)
            allowed = ledger_limit(cfg, m['committed_tokens']) if cfg.enabled else 0
            adm += m['admissions']
            tokens += r['output_tokens']
            committed += m['committed_tokens']
            over += m['admissions'] > allowed
            if allowed:
                use = max(use, m['admissions'] / allowed)
        out[label] = dict(rule=rule, prompts=len(recs), output_tokens=tokens, admissions=adm,
                          share=adm / tokens if tokens else None,
                          per_100_committed=100 * adm / committed if committed else None,
                          above_ledger=over, largest_ledger_use=use, enabled=cfg.enabled)
    return out, missing


def smoke_lines(counts):
    out = []
    for label, c in counts.items():
        share = '-' if c['share'] is None else f'{100 * c["share"]:.2f} %'
        out.append(f'smoke admissions {label} ({c["rule"]}): {c["prompts"]} prompts, {c["output_tokens"]} output tokens, '
                   f'{c["admissions"]} admissions = {share} of the output tokens; ledger: {c["above_ledger"]} records '
                   f'above the limit (largest use {c["largest_ledger_use"]:.2f} of the allowed count)')
    return out


def smoke_problems(counts, require=()):
    problems = []
    for label, c in counts.items():
        if not c['prompts']:
            problems.append(f'{label}: no smoke record')
        if c['above_ledger']:
            problems.append(f'{label}: {c["above_ledger"]} records have more admissions than the ledger of {c["rule"]} '
                            'allows')
    for label in require:
        if label in counts and counts[label]['prompts'] and not counts[label]['admissions']:
            problems.append(f'{label}: no admission in {counts[label]["prompts"]} smoke prompts (the relaxed rule did '
                            'not act)')
        if label not in counts:
            problems.append(f'{label}: not in the smoke arms')
    return problems


# ---------------------------------------------------------------- check

def rule_problems(path, cfg, label, rule):
    """The rule config of one arm in a manifest against configs/vd-v1/<rule>.json."""
    if not isinstance(cfg, dict):
        return [f'{path}: no rule config for {label}']
    want = rule_config(rule).to_dict()
    default = ADM.AdmissionConfig().to_dict()
    keys = ('enabled', 'name') if not want['enabled'] else tuple(want)
    return [f'{path}: arms[{label}].{k} is {cfg.get(k, default[k])!r}, not {want[k]!r} ({F.ARM_DIR}/{rule}.json)'
            for k in keys if cfg.get(k, default[k]) != want[k]]


def dflash_drafter():
    s = common.model_source('Qwen3-4B-DFlash-b16')
    return dict(repo_id=s['repo_id'], revision=s['revision'])


def dspark_problems(path, m, dspark_sha=None):
    """DSpark manifest settings: drafter_kind, block 8, DSpark source and sha256, no override."""
    problems = []
    st = m.get('settings') or {}
    if st.get('drafter_kind') != 'dspark':
        problems.append(f'{path}: settings.drafter_kind is {st.get("drafter_kind")!r}, not \'dspark\'')
    if st.get('block_size') != F.DSPARK_BLOCK_SIZE:
        problems.append(f'{path}: settings.block_size is {st.get("block_size")!r}, not {F.DSPARK_BLOCK_SIZE}')
    if (m.get('models') or {}).get('drafter') != R.dspark_source():
        problems.append(f'{path}: models.drafter is not the official DSpark checkpoint {R.dspark_source()}')
    sha = ((m.get('dspark_drafter') or {}).get('sha256') or {}).get('model.safetensors')
    if not sha:
        problems.append(f'{path}: no dspark_drafter sha256')
    elif dspark_sha and sha != dspark_sha:
        problems.append(f'{path}: DSpark sha256 is {sha[:12]}..., not {dspark_sha[:12]}...')
    for k in ('drafter_override', 'target_override'):
        if m.get(k):
            problems.append(f'{path}: has a {k}')
    return problems


def dflash_label_problems(path, m, auf_sha=None, auf=False):
    """DFlash manifest settings: block 16, no drafter_kind, the pinned DFlash source, no target override; the AUF arm
    has a drafter override with the AUF sha256, the other DFlash arms have none."""
    problems = []
    st = m.get('settings') or {}
    if st.get('drafter_kind') not in (None, 'dflash'):
        problems.append(f'{path}: settings.drafter_kind is {st.get("drafter_kind")!r}')
    if st.get('block_size') != F.BLOCK_SIZE:
        problems.append(f'{path}: settings.block_size is {st.get("block_size")!r}, not {F.BLOCK_SIZE}')
    if (m.get('models') or {}).get('drafter') != dflash_drafter():
        problems.append(f'{path}: models.drafter is not the pinned DFlash drafter {dflash_drafter()}')
    if m.get('target_override'):
        problems.append(f'{path}: has a target override')
    over = m.get('drafter_override') or {}
    if auf:
        sha = (over.get('sha256') or {}).get('model.safetensors')
        if over.get('kind') != 'drafter-checkpoint' or not sha:
            problems.append(f'{path}: no AUF drafter override with a sha256')
        elif auf_sha and sha != auf_sha:
            problems.append(f'{path}: AUF drafter sha256 is {sha[:12]}..., not {auf_sha[:12]}...')
    elif over:
        problems.append(f'{path}: has a drafter override')
    return problems


def check_inputs(arm_dirs, new_rules=None, dspark_sha=None, auf_sha=None, allow_incomplete=False, sizes=None):
    """Problems that must stop the post step (an empty list = good)."""
    sizes = SET_SIZES if sizes is None else sizes
    new_rules = dict(new_rules or T.parse_pairs(NEW_RULES, '='))
    problems, manifests = [], {}
    for label, d in arm_dirs.items():
        if not resolve(d).is_dir():
            problems.append(f'{resolve(d)} does not exist ({label})')
            continue
        path, m = manifest_of(d, label)
        if m is None:
            problems.append(f'{path} does not exist ({label})')
            continue
        manifests[label] = (path, m)
        drafter, rule = LABEL_INFO[label]
        rule = new_rules.get(label, rule)
        labelled = m.get('arm_labels')
        if labelled is not None and labelled.get(label) != rule:
            problems.append(f'{path}: arm_labels[{label}] is {labelled.get(label)!r}, not {rule!r}')
        if labelled is None and label != rule:
            problems.append(f'{path}: no arm_labels, and the label {label!r} is not the rule name {rule!r}')
        problems += rule_problems(path, arm_config(m, label), label, rule)
        if drafter == 'DSpark':
            problems += dspark_problems(path, m, dspark_sha)
        else:
            problems += dflash_label_problems(path, m, auf_sha, auf=drafter == 'AUF')
        if not allow_incomplete and (m.get('settings') or {}).get('limit') is not None:
            problems.append(f'{path}: settings.limit is {m["settings"]["limit"]} (a smoke run, not a full set)')
    # the new labels against dspark-base-strict and the DFlash manifest; auf-delta4 against the DFlash manifest
    dflash = manifests.get(STRICT)
    base = manifests.get(DSPARK_BASE)
    for label in NEW:
        if label in manifests and base is not None:
            diff = G.compare_manifests(manifests[label][1], base[1])
            problems += [f'{manifests[label][0]} differs from {base[0]} in {x}' for x in diff['fatal']]
        if label in manifests and dflash is not None:
            problems += R.dflash_problems(manifests[label][1], dflash[1], manifests[label][0], dflash[0])
    if BAR in manifests and dflash is not None:
        diff = G.compare_manifests(manifests[BAR][1], dflash[1])
        problems += [f'{manifests[BAR][0]} differs from {dflash[0]} in {x}' for x in diff['fatal']]
    try:
        loaded, missing = load_all(arm_dirs, sizes)
    except ValueError as exc:
        return problems + [str(exc)]
    problems += [f'missing: {x}' for x in missing if not (allow_incomplete and x.endswith('.jsonl'))]
    if not allow_incomplete:
        for label, sets in loaded.items():
            for n in DATASETS:
                if len(sets[n]) != sizes[n]:
                    problems.append(f'{label}/{n}: {len(sets[n])} of {sizes[n]} prompts')
    return problems


# ---------------------------------------------------------------- full-set parts

def arm_part(recs):
    """R.arm_stats plus loops (dflash_free_budget.is_loop: last 512 tokens, distinct 32-gram ratio < 0.5) and the
    drafter-only (admitted) token share (T.admission_share), per set and pooled."""
    stats = R.arm_stats(recs)
    share = T.admission_share(recs)
    for n in list(DATASETS) + ['pooled']:
        rs = [r for s in (DATASETS if n == 'pooled' else (n,)) for r in recs[s].values()]
        stats[n].update(loops=sum(is_loop(r['output_ids']) for r in rs), admissions=share[n]['admissions'],
                        drafter_only_share=share[n]['share'], admissions_per_100=share[n]['per_100_committed'])
    return stats


def pair_name(x, y):
    return f'{x} / {y}'


# ---------------------------------------------------------------- speed

def speed_part(speed_dir, aliases, arm_dirs, resamples=10000, seed=0):
    """T.speed_part of the one speed process with the pairs of this evaluation (mapped to speed names), plus the
    bootstrap p of each throughput ratio (as R.speed_run_part)."""
    d = resolve(speed_dir)
    if not (d / 'manifest.json').is_file():
        raise InputError(f'{d / "manifest.json"} does not exist')
    arms = list(RP.manifest_arms(json.loads((d / 'manifest.json').read_text())))
    to_speed = {f: s for s, f in aliases.items()}
    pairs = []
    for x, y, _ in PAIRS + EXTRA_PAIRS:
        if x in to_speed and y in to_speed:
            pairs.append((to_speed[x], to_speed[y]))
    base = STRICT if STRICT in arms else arms[0]
    fullset_dirs = {s: (resolve(arm_dirs[f]), f) for s, f in aliases.items() if f in arm_dirs}
    part = T.speed_part(d, base, fullset_dirs, resamples, seed, pairs=list(dict.fromkeys(pairs)))
    units, clean, ar_clean = R.speed_units(d)
    for row in part['pairs'].values():
        if not row.get('available'):
            continue
        ks = ar_clean if 'ar' in (row['num'], row['den']) else clean
        groups = [RP.columns(units, g, R.THROUGHPUT_SPEC(row['num'], row['den'])) for g in RP.by_set(ks).values()]
        row['throughput']['p'] = R.p_two_sided(R.boot_values(groups, RP.throughput_stat, resamples, seed))
    part['aliases'] = dict(aliases)
    return part


def speed_row(report, x, y):
    """The speed pair row of full-set labels x / y (through the aliases), or (None, reason)."""
    sp = report.get('speed')
    if not sp:
        return None, 'no speed run'
    to_speed = {f: s for s, f in sp['aliases'].items()}
    if x not in to_speed or y not in to_speed:
        return None, f'no speed arm for {x if x not in to_speed else y}'
    row = sp['pairs'].get(pair_name(to_speed[x], to_speed[y]))
    if not row or not row.get('available'):
        return None, (row or {}).get('reason', 'pair not in the speed run')
    return row, None


# ---------------------------------------------------------------- verdict

def verdict(report, arm):
    """The pre-registered decision rule for one arm: dict(status, reasons, missing, checks, final)."""
    reasons, missing, checks = [], [], {}
    row, why = speed_row(report, arm, BAR)
    if row is None:
        missing.append(f'(a) speed {arm} / {BAR}: {why}')
    else:
        t, w = row['throughput'], row['wall_time']
        lo = (t.get('ci') or [None])[0]
        if lo is None or w.get('ratio') is None:
            missing.append(f'(a) speed {arm} / {BAR}: no interval')
        else:
            ok = lo > SPEED_CI_LOW and w['ratio'] < WALL_MAX
            checks['a'] = dict(ok=ok, throughput=t['ratio'], throughput_ci=t['ci'], wall_time=w['ratio'],
                               wall_time_ci=w.get('ci'), prompts=row['prompts'])
            if not ok:
                reasons.append(f'(a) speed against {BAR}: throughput {x_(t["ratio"])} {ci_(t["ci"])} (lower end must be '
                               f'above x{SPEED_CI_LOW:.2f}), wall time {x_(w["ratio"])} (must be below x{WALL_MAX:.2f})')
    acc = ((report.get('accuracy') or {}).get('comparisons') or {}).get(pair_name(arm, STRICT)) or {}
    if not acc.get('available'):
        missing.append(f'(b), (c) accuracy {arm} / {STRICT}: {acc.get("reason", "no grades")}')
    else:
        q = acc['all']['pooled']
        lo = q['ci_points'][0]
        if q['diff_points'] is None or lo is None:
            missing.append(f'(b) accuracy {arm} / {STRICT}: no estimate')
        else:
            ok = q['diff_points'] >= ACC_MIN and lo >= ACC_CI_LOW
            checks['b'] = dict(ok=ok, diff_points=q['diff_points'], ci_points=q['ci_points'], n=q['n'],
                               mcnemar_p=q['mcnemar_p'])
            if not ok:
                reasons.append(f'(b) accuracy against {STRICT}: {pts(q["diff_points"])} points {pts_ci(q["ci_points"])} '
                               f'(must be {ACC_MIN:+.1f} or more, lower end {ACC_CI_LOW:+.1f} or more)')
        sets = {n: acc['all'][n]['diff_points'] for n in DATASETS}
        if any(v is None for v in sets.values()):
            missing.append(f'(c) per-set accuracy {arm} / {STRICT}: a set has no estimate')
        else:
            low = {n: v for n, v in sets.items() if v < SET_MIN}
            checks['c'] = dict(ok=not low, per_set_points=sets)
            if low:
                reasons.append('(c) sets below -3.0 points against strict: ' +
                               ', '.join(f'{n} {pts(v)}' for n, v in low.items()))
    status = 'FAIL' if reasons else ('NO VERDICT' if missing else 'PASS')
    sp = report.get('speed') or {}
    final = bool(report.get('fullset_complete')) and sp.get('status') == 'FINAL' and bool(report.get('accuracy'))
    return dict(arm=arm, status=status, reasons=reasons, missing=missing, checks=checks, final=final)


# ---------------------------------------------------------------- build

def build(a):
    arm_dirs = arm_dirs_of(a.arm)
    aliases = aliases_of(a.speed_alias)
    report = dict(generated=ist(), title='DSpark drafter with a relaxed rule on the RTX 3090, against AUF + delta-4',
                  question=a.question, decision_rule=DECISION_RULE, base=DSPARK_BASE, dflash_arm=STRICT,
                  arms_info={}, pairs=[dict(name=pair_name(x, y), note=n) for x, y, n in PAIRS],
                  inputs=dict(arm_dirs={k: str(resolve(v)) for k, v in arm_dirs.items()},
                              grades_json=str(optional(a.grades_json)), speed_dir=str(optional(a.speed_dir)),
                              smoke_dir=str(optional(a.smoke_dir)), speed_aliases=aliases))
    for label, d in arm_dirs.items():
        path, m = manifest_of(d, label)
        report['arms_info'][label] = dict(drafter=LABEL_INFO[label][0], rule=LABEL_INFO[label][1],
                                          run_dir=str(resolve(d)), manifest=str(path), started=started_ist(m))
    try:
        loaded, missing = load_all(arm_dirs)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    report['fullset_missing'] = missing
    report['fullset_complete'] = not missing and all(
        len(loaded.get(label, {}).get(n, {})) == SET_SIZES[n] for label in arm_dirs for n in DATASETS)
    report['arms'] = {label: arm_part(recs) for label, recs in loaded.items()}
    all_pairs = [(x, y) for x, y, _ in PAIRS + EXTRA_PAIRS]
    report['comparisons'] = {pair_name(x, y): R.comparison(loaded, x, y) for x, y in all_pairs}
    for (x, y), c in zip(all_pairs, report['comparisons'].values()):
        if c.get('available'):
            c['admission_share'] = T.admission_compare(loaded[x], loaded[y], a.resamples)
    if optional(a.grades_json):
        grades = read_json(a.grades_json)
        report['accuracy'] = R.accuracy_part(grades, T.grades_dir(a.grades_json), all_pairs, list(arm_dirs))
    report['speed'] = speed_part(a.speed_dir, aliases, arm_dirs, a.resamples) if optional(a.speed_dir) else None
    if optional(a.smoke_dir) and resolve(a.smoke_dir).is_dir():
        counts, miss = smoke_admissions(a.smoke_dir, dict(T.parse_pairs(NEW_RULES, '=')))
        report['smoke'] = dict(available=True, dir=str(resolve(a.smoke_dir)), counts=counts, missing=miss)
    else:
        report['smoke'] = dict(available=False, dir=str(optional(a.smoke_dir)))
    report['verdict'] = {arm: verdict(report, arm) for arm in NEW}
    return report


# ---------------------------------------------------------------- text

def speed_text(report, x, y, bold=True):
    row, why = speed_row(report, x, y)
    if row is None:
        return f'- Speed {x} / {y}: not available ({why}).'
    sp = report['speed']
    t, w, tp = row['throughput'], row['wall_time'], row.get('tokens_per_round') or {}
    b = '**' if bold else ''
    return (f'- {b}Speed: throughput {x_(t["ratio"])}{b} {ci_(t["ci"])}, {pq(t.get("p"))}; {b}wall time '
            f'{x_(w["ratio"])}{b} {ci_(w.get("ci"))}; tokens per round {x_(tp.get("ratio"))} {ci_(tp.get("ci"))} (same '
            f'process `{Path(sp["input_dir"]).name}`, {row["prompts"]} clean prompts, {sp["passes"]} passes, status '
            f'{sp["status"]}).')


def arm_cell(report, label, key, n='pooled'):
    return ((report['arms'].get(label) or {}).get(n) or {}).get(key)


def share_text(v):
    return '-' if v is None else f'{100 * v:.2f} %'


def pair_lines(report, x, y):
    name = pair_name(x, y)
    out = [speed_text(report, x, y)]
    out += R.comparison_lines(report, name)
    if report['comparisons'].get(name, {}).get('available'):
        out.append(f'- Loops (32-gram rule) and cap hits: {x} {arm_cell(report, x, "loops")} loops, '
                   f'{arm_cell(report, x, "cap_hits")} cap hits; {y} {arm_cell(report, y, "loops")} loops, '
                   f'{arm_cell(report, y, "cap_hits")} cap hits (of {arm_cell(report, x, "prompts")} and '
                   f'{arm_cell(report, y, "prompts")} prompts).')
        out.append(f'- Drafter-only tokens (admitted mismatches) per output token: {x} '
                   f'{share_text(arm_cell(report, x, "drafter_only_share"))}, {y} '
                   f'{share_text(arm_cell(report, y, "drafter_only_share"))}.')
    return out


def verdict_lines(report):
    L = [f'Rule (written in the README before the run): {DECISION_RULE}', '']
    for arm, v in report['verdict'].items():
        tag = '' if v['final'] else ' (NOT final: an input is incomplete or the speed run is PROVISIONAL)'
        L.append(f'- **{arm}: {v["status"]}**{tag}.')
        c = v['checks']
        if 'a' in c:
            L.append(f'  - (a) speed against {BAR}: throughput {x_(c["a"]["throughput"])} {ci_(c["a"]["throughput_ci"])}, '
                     f'wall time {x_(c["a"]["wall_time"])} -> {"met" if c["a"]["ok"] else "NOT met"}.')
        if 'b' in c:
            L.append(f'  - (b) accuracy against {STRICT}: {pts(c["b"]["diff_points"])} points '
                     f'{pts_ci(c["b"]["ci_points"])} ({c["b"]["n"]} prompts) -> {"met" if c["b"]["ok"] else "NOT met"}.')
        if 'c' in c:
            L.append('  - (c) per set against strict: ' + ', '.join(f'{n} {pts(p)}' for n, p in
                                                                  c['c']['per_set_points'].items()) +
                     f' -> {"met" if c["c"]["ok"] else "NOT met"}.')
        for r in v['reasons']:
            L.append(f'  - Reason: {r}.')
        for m in v['missing']:
            L.append(f'  - Missing: {m}.')
    L += bar_reference_lines(report)
    return L


def bar_reference_lines(report):
    """Added 2026-11-29 (IST): accuracy of the bar itself against strict, as a reference for (b) and (c). Not a verdict.
    The 13 Nov stack run has humaneval -4.88 points (132/164 against 140/164), thus the bar does not meet (c)."""
    acc = ((report.get('accuracy') or {}).get('comparisons') or {}).get(pair_name(BAR, STRICT)) or {}
    if not acc.get('available'):
        return []
    q = acc['all']['pooled']
    sets = {n: acc['all'][n]['diff_points'] for n in DATASETS}
    low = {n: v for n, v in sets.items() if v is not None and v < SET_MIN}
    line = (f'- Reference (not a verdict): the bar {BAR} against {STRICT}: {pts(q["diff_points"])} points '
            f'{pts_ci(q["ci_points"])}; per set ' + ', '.join(f'{n} {pts(v)}' for n, v in sets.items()))
    line += ('; the bar itself does NOT meet (c): ' + ', '.join(f'{n} {pts(v)}' for n, v in low.items()) + '.'
             if low else '; the bar meets (c).')
    return ['', line]


def per_set_table(report, name):
    c = report['comparisons'].get(name)
    if not c or not c.get('available'):
        return []
    a = R.acc_cell(report, name)
    L = ['', f'### {name}', '', '| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round '
         '[95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |', '|---|---|---|---|---|---|---|---|---|']
    for n in list(DATASETS) + ['pooled']:
        e, p = c['efficiency']['all'][n], c['p_values'][n]
        q = (a.get('all') or {}).get(n) if a.get('available') else None
        io = c['identical_outputs'][n]
        L.append(f'| {n} | {e["n"]} | ' + (f'{pts(q["diff_points"])} {pts_ci(q["ci_points"])} | {pval(q["mcnemar_p"])}'
                                          if q else '- | -') +
                 f' | {x_(e["tokens_per_round_ratio"])} {ci_(e["tokens_per_round_ci"])} | {pv(p["tokens_per_round"])}'
                 f' | {x_(e["rounds_ratio"])} {ci_(e["rounds_ci"])} | {x_(e["length_ratio"])} {ci_(e["length_ci"])}'
                 f' | {io["identical"]}/{io["paired"]} |')
    sub = c['efficiency']
    L += ['', 'Subsets (pooled): ' + '; '.join(
        f'{s} {sub[s]["pooled"]["n"]} prompts, tokens per round {x_(sub[s]["pooled"]["tokens_per_round_ratio"])} '
        f'{ci_(sub[s]["pooled"]["tokens_per_round_ci"])}, rounds {x_(sub[s]["pooled"]["rounds_ratio"])}'
        for s in R.SUBSETS if sub[s]['pooled']['n']) + '.']
    return L


def speed_section(report):
    sp = report.get('speed')
    L = ['', '## Speed (official 5 sets x 32 prompts, one process, exclusive GPU window, median over passes per prompt)',
         '']
    if not sp:
        return L + ['- No speed run.']
    L.append(f'- `{Path(sp["input_dir"]).name}`: status {sp["status"]}; {sp["start"]} to {sp["end"]} '
             f'({sp["hours"]:.2f} h); {sp["calls"]}/{sp["scheduled"]} calls; passes {sp["passes"]}; clean prompts '
             f'{sp["clean_prompts"]}/{sp["complete_prompts"]}; contaminated calls {sp["contaminated_calls"]}; GPU {sp["gpu"]}.')
    if sp['status_reasons']:
        L.append('- Why PROVISIONAL: ' + '; '.join(sp['status_reasons']) + '.')
    L.append('- Speed arms and their full-set labels: ' + ', '.join(f'{s} = {f}' for s, f in sp['aliases'].items()) + '.')
    L += ['', '| Pair (speed names) | Prompts | Throughput [95 % CI] | p | Wall time [95 % CI] | Length | Tokens per round '
          '[95 % CI] |', '|---|---|---|---|---|---|---|']
    for name, row in sp['pairs'].items():
        if not row.get('available'):
            L.append(f'| {name} | - | not available ({row.get("reason")}) | | | | |')
            continue
        tp = row.get('tokens_per_round') or {}
        L.append(f'| {name} | {row["prompts"]} | {x_(row["throughput"]["ratio"])} {ci_(row["throughput"]["ci"])} | '
                 f'{pv(row["throughput"].get("p"))} | {x_(row["wall_time"]["ratio"])} {ci_(row["wall_time"].get("ci"))} | '
                 f'{x_(row["length"]["ratio"])} | {x_(tp.get("ratio"))} {ci_(tp.get("ci"))} |')
    sets = list(T.SPEED_SETS)
    L += ['', 'Throughput per set:', '', '| Pair | ' + ' | '.join(sets) + ' |', '|---|' + '---|' * len(sets)]
    for name, row in sp['pairs'].items():
        if row.get('available'):
            per = row['throughput'].get('per_set') or {}
            L.append(f'| {name} | ' + ' | '.join(f'{x_(per[s]["ratio"])} {ci_(per[s]["ci"])}' if s in per else '-'
                                                 for s in sets) + ' |')
    L += ['', '| Arm | Tokens per second | Tokens per round (committed / rounds) | ms per round | Admissions per 100 '
          'tokens (pass 0) |', '|---|---|---|---|---|']
    for arm, t in sp['arm_tables'].items():
        L.append(f'| {arm} | {num(t.get("tokens_per_second"), 1)} | {num(t.get("committed_per_round"), 3)} | '
                 f'{num(t.get("ms_per_round"), 1)} | {num(t.get("admissions_per_100"), 2)} |')
    agree = sp.get('fullset_agreement') or {}
    L += ['', 'Determinism: speed outputs (first turns, cap 2048) against the full-set outputs of the same prompt '
          '(exact / found):']
    per_arm = {}
    for key, v in agree.items():
        arm = key.split('/')[0]
        s = per_arm.setdefault(arm, dict(exact=0, found=0, calls=0))
        for k in s:
            s[k] += v[k]
    if per_arm:
        L.append('- ' + '; '.join(f'{arm} {v["exact"]}/{v["found"]}' for arm, v in per_arm.items()) + '.')
        L.append('- Per set: ' + '; '.join(f'{k} {v["exact"]}/{v["found"]}' for k, v in agree.items() if v['found']) + '.')
    else:
        L.append('- No speed prompt found in the full sets.')
    return L


def render(report):
    L = [f'# {report["title"]}', '', f'Generated {report["generated"]}.']
    if report.get('question'):
        L += ['', report['question']]
    status = 'complete' if report['fullset_complete'] else 'NOT complete (' + (
        '; '.join(report['fullset_missing'][:6]) or 'fewer than 2240 prompts in an arm') + ')'
    sp = report.get('speed')
    L += ['', f'Full sets: {status}. Speed run: ' + (f'`{Path(sp["input_dir"]).name}` {sp["status"]}' if sp else 'none')
          + '. Accuracy: ' + ('graded' if report.get('accuracy') else 'not graded') + '.']
    L += ['', '## Verdict (pre-registered decision rule)', ''] + verdict_lines(report)
    L += ['', '## Headline pairs (number first)']
    for p in report['pairs']:
        x, y = p['name'].split(' / ')
        L += ['', f'### {p["name"]} ({p["note"]})', ''] + pair_lines(report, x, y)
    # arms
    acc = (report.get('accuracy') or {}).get('accuracy') or {}
    L += ['', '## Per arm (full sets, cap 2048)', '',
          '| Arm | Drafter | Rule | Run started | Set | Prompts | Accuracy | Tokens per round | Mean rounds | Mean output '
          'tokens | Cap hits | Loops | Drafter-only share |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm, cells in report['arms'].items():
        info = report['arms_info'][arm]
        for n in list(DATASETS) + ['pooled']:
            c, ac = cells[n], (acc.get(arm) or {}).get(n)
            ac_text = f'{pct(ac["accuracy"])} ({ac["passed"]}/{ac["n"]})' if ac else '-'
            L.append(f'| {arm} | {info["drafter"]} | {info["rule"]} | {info["started"] or "-"} | {n} | {c["prompts"]} | '
                     f'{ac_text} | {num(c["tokens_per_round"], 3)} | {num(c["mean_rounds"], 1)} | '
                     f'{num(c["mean_output_tokens"], 1)} | {c["cap_hits"]} | {c["loops"]} | '
                     f'{share_text(c["drafter_only_share"])} |')
    L += ['', '## Per set (full sets)']
    for x, y in [tuple(p['name'].split(' / ')) for p in report['pairs']] + [(a, b) for a, b, _ in EXTRA_PAIRS]:
        L += per_set_table(report, pair_name(x, y))
    L += speed_section(report)
    # notes
    ref = report['comparisons'].get(pair_name(DSPARK_BASE, STRICT)) or {}
    io = (ref.get('identical_outputs') or {}).get('pooled') if ref.get('available') else None
    L += ['', '## Notes', '',
          '- BF16 near-ties: DSpark and DFlash verify different block widths (8 against 16), thus the BF16 rounding '
          'differs and greedy outputs can go another way at a near-tie of the two best target tokens. '
          + (f'Here dspark-base-strict and DFlash strict give identical outputs on {io["identical"]} of {io["paired"]} '
             'prompts, although both are the greedy output of the same target. ' if io else '') +
          'Thus accuracy pairs across drafters are paired by prompt, not by token; a small accuracy difference between '
          'drafters can come from these near-ties alone (dspark-base-strict against strict shows the size).']
    for x, y, note in EXTRA_PAIRS:
        L += ['', f'### {pair_name(x, y)} ({note})', ''] + pair_lines(report, x, y)
    # checks
    L += ['', '## Checks', '']
    sm = report.get('smoke') or {}
    if sm.get('available'):
        L += ['- Smoke (2 prompts per set): ' + '; '.join(line.replace('smoke admissions ', '')
                                                         for line in smoke_lines(sm['counts'])) + '.']
    else:
        L.append(f'- Smoke admissions: not available (`{sm.get("dir")}`).')
    acc_r = report.get('accuracy') or {}
    if acc_r:
        L.append(f'- Grader: {acc_r.get("generated")}; grader errors {acc_r.get("grader_errors")}; missing '
                 f'{len(acc_r.get("missing") or [])}.')
    L += ['', '## How to read', '',
          '- Throughput = output tokens per second, ratio of sums over the clean prompts (median over passes per '
          'prompt). Wall time = summed decode seconds (below x1 = less time). A shorter answer lowers the wall time '
          'without a higher throughput; the rule needs both.',
          '- Tokens per round = committed tokens / verifier rounds (the current token + accepted drafts; at most 8 with '
          'DSpark, 16 with DFlash and AUF). Rounds ratio = answer length x acceptance (1 / tokens-per-round ratio).',
          '- Intervals: 95 % paired bootstrap (10,000 resamples, seed 0), stratified by set. p (ratios): two-sided '
          'bootstrap p from the same resamples. Accuracy p: exact McNemar.',
          '- Drafter-only share = admitted draft tokens that are not the target argmax, per output token.',
          '- Loops: last 512 output tokens with a distinct 32-gram ratio below 0.5 (dflash_free_budget.is_loop). '
          'Cap hits: outputs without a stop token at 2048 tokens.',
          '- The DSpark strict speed arm uses the plain DSpark loop (no hook); the full sets use the hook for all arms '
          '(the strict hook gives the same outputs).']
    L += ['', '## Inputs', ''] + [f'- {k}: `{v}`' for k, v in report['inputs'].items()
                                  if k not in ('arm_dirs', 'speed_aliases')]
    L += [f'- {label}: {info["drafter"]}, {info["rule"]}, `{info["run_dir"]}` (started {info["started"] or "-"})'
          for label, info in report['arms_info'].items()]
    return '\n'.join(L) + '\n'


def summary(report):
    s = dict(generated=report['generated'], decision_rule=report['decision_rule'], verdict=report['verdict'],
             fullset_complete=report['fullset_complete'], fullset_missing=report['fullset_missing'])
    s['arms'] = {arm: {k: v['pooled'][k] for k in ('prompts', 'tokens_per_round', 'mean_rounds', 'mean_output_tokens',
                                                   'cap_hits', 'loops', 'drafter_only_share')}
                 for arm, v in report['arms'].items()}
    acc = report.get('accuracy') or {}
    if acc:
        s['accuracy'] = {arm: {n: c['accuracy'] for n, c in cells.items()} for arm, cells in acc['accuracy'].items()}
    comps = {}
    for name, c in report['comparisons'].items():
        if not c.get('available'):
            comps[name] = None
            continue
        e, p = c['efficiency']['all']['pooled'], c['p_values']['pooled']
        sl = c['efficiency']['similar_length']['pooled']
        a = R.acc_cell(report, name)
        row, _ = speed_row(report, *name.split(' / '))
        comps[name] = dict(
            n=e['n'], tokens_per_round=e['tokens_per_round_ratio'], tokens_per_round_ci=e['tokens_per_round_ci'],
            tokens_per_round_p=p['tokens_per_round'], rounds=e['rounds_ratio'], rounds_ci=e['rounds_ci'],
            length=e['length_ratio'], length_ci=e['length_ci'],
            length_matched=dict(n=sl['n'], tokens_per_round=sl['tokens_per_round_ratio'],
                                tokens_per_round_ci=sl['tokens_per_round_ci']),
            identical_outputs=c['identical_outputs']['pooled'],
            accuracy={n: dict(diff=v['diff_points'], ci=v['ci_points'], mcnemar_p=v['mcnemar_p'], n=v['n'])
                      for n, v in a['all'].items()} if a.get('available') else None,
            speed=dict(throughput=row['throughput']['ratio'], throughput_ci=row['throughput']['ci'],
                       throughput_p=row['throughput'].get('p'), wall_time=row['wall_time']['ratio'],
                       wall_time_ci=row['wall_time'].get('ci'),
                       tokens_per_round=(row.get('tokens_per_round') or {}).get('ratio'),
                       prompts=row['prompts']) if row else None)
    s['comparisons'] = comps
    sp = report.get('speed')
    if sp:
        s['speed'] = dict(run=Path(sp['input_dir']).name, status=sp['status'], status_reasons=sp['status_reasons'],
                          passes=sp['passes'], clean_prompts=sp['clean_prompts'],
                          contaminated_calls=sp['contaminated_calls'], start=sp['start'], end=sp['end'],
                          tokens_per_second={a: t['tokens_per_second'] for a, t in sp['arm_tables'].items()},
                          aliases=sp['aliases'])
    else:
        s['speed'] = None
    s['smoke'] = report.get('smoke')
    return s


def headline(report):
    """The short text that the post step prints: the verdict and the two main pairs."""
    out = [f'{arm}: {v["status"]}' + ('' if v['final'] else ' (NOT final)') + (f' | {"; ".join(v["reasons"])}'
                                                                              if v['reasons'] else '')
           for arm, v in report['verdict'].items()]
    for x, y, _ in PAIRS[:5]:
        out += ['', f'{pair_name(x, y)}:'] + pair_lines(report, x, y)[:3]
    return out


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('smoke', help='admission share and ledger check on the smoke full sets')
    c = sub.add_parser('check', help='check the full-set inputs before grading')
    r = sub.add_parser('report', help='write report.md, report.json and summary.json')
    s.add_argument('--run-dir', default=DEFAULTS['smoke_dir'])
    s.add_argument('--rule', action='append', default=None, metavar='LABEL=RULE',
                   help=f'a smoke label and its rule (default: {" ".join(NEW_RULES)})')
    s.add_argument('--require-admissions', nargs='*', default=['dspark-g4'],
                   help='labels that must have at least one admission (default: dspark-g4)')
    for q in (c, r):
        q.add_argument('--arm', action='append', default=None, metavar='LABEL=RUN_DIR',
                       help=f'the run folder of a label (default: {" ".join(DEFAULT_ARMS)})')
    c.add_argument('--dspark-dir', default='', help='DSpark directory whose sha256 the DSpark manifests must record '
                                                    '(default: the official checkpoint; - = no check)')
    c.add_argument('--auf-dir', default=AUF_DIR, help='AUF drafter directory whose sha256 the auf-delta4 manifest '
                                                      'must record (- = no check)')
    c.add_argument('--allow-incomplete', action='store_true', help='accept arms with fewer than 2240 prompts')
    r.add_argument('--grades-json', default=DEFAULTS['grades_json'])
    r.add_argument('--speed-dir', default=DEFAULTS['speed_dir'], help="the speed run ('-' = none)")
    r.add_argument('--speed-alias', action='append', default=None, metavar='SPEED=FULLSET',
                   help=f'speed arm and its full-set label (default: {" ".join(DEFAULT_ALIASES)})')
    for k in ('smoke_dir', 'md', 'json', 'summary'):
        r.add_argument('--' + k.replace('_', '-'), default=DEFAULTS[k])
    r.add_argument('--resamples', type=int, default=10000)
    r.add_argument('--question', default='')
    a = p.parse_args(argv)
    if a.cmd == 'smoke':
        rules = dict(T.parse_pairs(a.rule or NEW_RULES, '='))
        counts, missing = smoke_admissions(a.run_dir, rules)
        for line in smoke_lines(counts):
            print(line, flush=True)
        problems = smoke_problems(counts, a.require_admissions)
        for item in problems:
            print(f'smoke admissions NOT GOOD: {item}', flush=True)
        return 4 if problems else 0
    try:
        arm_dirs = arm_dirs_of(a.arm)
        if a.cmd == 'report':
            aliases_of(a.speed_alias)
    except ValueError as exc:
        p.error(str(exc))
    if a.cmd == 'check':
        ddir = None if a.dspark_dir == '-' else (a.dspark_dir or F.dspark_default_dir())
        dsha = T.sha256(Path(ddir) / 'model.safetensors') if ddir else None
        asha = T.sha256(Path(a.auf_dir) / 'model.safetensors') if a.auf_dir != '-' else None
        problems = check_inputs(arm_dirs, dspark_sha=dsha, auf_sha=asha, allow_incomplete=a.allow_incomplete)
        for item in problems:
            print(f'NOT GOOD: {item}', flush=True)
        if problems:
            return 1
        print(f'inputs good: {" ".join(arm_dirs)}' + (' (incomplete arms accepted)' if a.allow_incomplete
                                                       else ', 2240 prompts each'))
        return 0
    try:
        report = build(a)
    except InputError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    common.write_json(resolve(a.json), report)
    common.write_json(resolve(a.summary), summary(report))
    resolve(a.md).write_text(render(report))
    print('\n'.join(headline(report)))
    print(f'Wrote {resolve(a.md)}, {resolve(a.json)} and {resolve(a.summary)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
