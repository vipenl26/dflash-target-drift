"""DSpark-drafter report on the RTX 3090: finetuned targets (LoRA adapters) against the base target, all with the
official DSpark drafter and the strict (lossless) rule. CPU only; no model, no GPU.

Written 2026-11-28 for results/dspark-g4-3090 (adapters models/target-drift/dspark-g4-sft/w3 and w1). The question:
with strict verification and the DSpark drafter, does each adapter accept more drafts per verifier round (tokens per
round, rounds), how fast is it, and does accuracy drop? Each adapter is compared with the base target (the same
DSpark drafter), and W3 with W1.

This script reuses the functions of scripts/target_eval_3090_report.py (T) and of the grader and speed report:
T.efficiency (ratio of sums, paired bootstrap stratified by set, and the exact split rounds = length x acceptance),
T.identical, T.lengths, T.compare_grades (paired accuracy: bootstrap interval stratified by set, exact McNemar p),
T.speed_part (throughput, wall time, length and tokens-per-round ratios; median over passes per prompt; only prompts
without a contaminated call) and T.smoke_identity. The new parts:
  - bootstrap p values (two-sided, percentile method: 2 x the share of the resamples on the far side of x1; the
    resamples are the same as those of the interval, same seed), for the ratios of the full sets and of the speed runs;
  - the identity rate of the base target with DSpark against the 28 Oct DFlash strict records (both are the greedy
    output of the target; the verify width differs, 8 against 16, so rare BF16 differences are possible);
  - the speed run is two processes (three targets do not fit in 24 GiB): each adapter is timed against the base
    target in its own process. W3 against W1 has no same-process pair; the report gives the indirect ratio
    (W3 / base in process A) / (W1 / base in process B) on the prompts that are clean in both runs, with a paired
    bootstrap over the prompts (the same 160 prompts in both runs). It is labelled indirect.

Subcommands:

check   Before grading. Each DSpark label folder (--base-label and the --adapter-arm labels in --fullset-dir) must have
        a manifest that maps the label to the strict rule, records drafter_kind 'dspark', block size 8, the DSpark
        source and the sha256 of --dspark-dir/model.safetensors, and no DFlash drafter override. The base label has no
        target override; each adapter label records a LoRA override with the sha256 of its adapter. The adapter
        manifests agree with the base manifest (vd_v1_fullset_grade.compare_manifests). The base manifest agrees with
        the DFlash manifest of --dflash-dir on the decoding settings (block size excepted), the target model, the
        vendored decoder and the dataset revisions. Each arm holds all 2240 prompts unless --allow-incomplete.
        Exit 0 = good, 1 = not good.

report  Writes --md, --json (all numbers) and --summary (the key numbers) from the grader output (--grades-json and its
        per-record grade files), the full-set records, the speed runs (--speed-dir, more than one), the adapter merge
        checks (--adapter-check NAME=FILE) and the smoke folder. Give '-' for --grades-json or --speed-dir to leave that
        part out.

All times in the outputs are IST.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import common
import target_eval_3090_report as T
import vd_v1_correctness as C
import vd_v1_fullset as F
import vd_v1_fullset_grade as G
import vd_v1_speed_report as RP

DATASETS = T.DATASETS
SET_SIZES = T.SET_SIZES
STRICT = T.STRICT
SG = 'results/dspark-g4-3090'
MODELS = '/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft'
DEFAULT_ADAPTERS = (f'dspark-w3-strict={MODELS}/w3', f'dspark-w1-strict={MODELS}/w1')
DEFAULT_ALIASES = ('dspark-base=dspark-base-strict', 'dspark-w3=dspark-w3-strict', 'dspark-w1=dspark-w1-strict')
DEFAULT_CHECKS = (f'dspark-w3-strict={SG}/adapter-check-w3.json', f'dspark-w1-strict={SG}/adapter-check-w1.json')
DEFAULTS = dict(fullset_dir='results/dspark-g4-3090-fullset', dflash_dir='results/vd-v1-3090-fullset',
                grades_json=f'{SG}/dspark-g4-fullset-correctness.json',
                speed_dir=['results/dspark-g4-3090-speed-a', 'results/dspark-g4-3090-speed-b'],
                smoke_dir='results/dspark-g4-3090-fullset-smoke', md=f'{SG}/report.md', json=f'{SG}/report.json',
                summary=f'{SG}/summary.json')
BASE_LABEL = 'dspark-base-strict'
SPEED_BASE = 'dspark-base'
SUBSETS = ('all', 'both_completed', 'similar_length', 'identical_outputs')
InputError = T.InputError
resolve, optional, read_json, ist = T.resolve, T.optional, T.read_json, T.ist


# ---------------------------------------------------------------- options

def options(a):
    """Arms, comparisons and speed settings of an argparse namespace (with the defaults of this chain)."""
    adapters = dict(T.parse_pairs(getattr(a, 'adapter_arm', None) or DEFAULT_ADAPTERS, '='))
    base = getattr(a, 'base_label', BASE_LABEL)
    labels = [base] + list(adapters)
    if len(set(labels)) != len(labels) or getattr(a, 'dflash_arm', STRICT) in labels:
        raise ValueError(f'arm names must be distinct: {labels} and the DFlash arm')
    compare = T.parse_pairs(getattr(a, 'compare', None) or (), '/')
    if not compare:  # each adapter against the base target, then the adapters against each other
        names = list(adapters)
        compare = [(x, base) for x in names] + [(names[i], names[j]) for i in range(len(names))
                                                for j in range(i + 1, len(names))]
    aliases = dict(T.parse_pairs(getattr(a, 'speed_alias', None) or DEFAULT_ALIASES, '='))
    return dict(base=base, adapters=adapters, labels=labels, compare=list(dict.fromkeys(compare)), aliases=aliases,
                speed_base=getattr(a, 'speed_base', SPEED_BASE),
                checks=dict(T.parse_pairs(getattr(a, 'adapter_check', None) or DEFAULT_CHECKS, '=')))


def dspark_source():
    s = common.model_source(F.DSPARK_SOURCE)
    return dict(repo_id=s['repo_id'], revision=s['revision'])


# ---------------------------------------------------------------- check

def label_problems(path, m, label, adapter_sha=None, dspark_sha=None, base=False):
    """Problems of one DSpark label manifest (an empty list = good)."""
    problems = []
    if (m.get('arm_labels') or {}).get(label) != STRICT:
        problems.append(f'{path}: arm_labels[{label}] is {(m.get("arm_labels") or {}).get(label)!r}, not {STRICT!r}')
    st = m.get('settings') or {}
    if st.get('drafter_kind') != 'dspark':
        problems.append(f'{path}: settings.drafter_kind is {st.get("drafter_kind")!r}, not \'dspark\'')
    if st.get('block_size') != F.DSPARK_BLOCK_SIZE:
        problems.append(f'{path}: settings.block_size is {st.get("block_size")!r}, not {F.DSPARK_BLOCK_SIZE}')
    if (m.get('models') or {}).get('drafter') != dspark_source():
        problems.append(f'{path}: models.drafter is {(m.get("models") or {}).get("drafter")!r}, not the official '
                        f'DSpark checkpoint {dspark_source()}')
    d = m.get('dspark_drafter') or {}
    sha = (d.get('sha256') or {}).get('model.safetensors')
    if not sha:
        problems.append(f'{path}: no dspark_drafter sha256')
    elif dspark_sha and sha != dspark_sha:
        problems.append(f'{path}: DSpark sha256 is {sha[:12]}..., not {dspark_sha[:12]}...')
    if m.get('drafter_override'):
        problems.append(f'{path}: has a DFlash drafter override')
    if base:
        if m.get('target_override'):
            problems.append(f'{path}: the base label has a target override ({(m["target_override"]).get("kind")})')
    else:
        problems += T.target_problems(path, m, adapter_sha)
    return problems


def dflash_problems(m, dm, mpath, dpath):
    """The base DSpark manifest against the DFlash manifest: same decoding settings (block size excepted), target
    model, vendored decoder and dataset revisions."""
    problems = []
    ms, ds = m.get('settings') or {}, dm.get('settings') or {}
    for k in G.SAME_SETTINGS:
        if k != 'block_size' and ms.get(k) != ds.get(k):
            problems.append(f'{mpath} and {dpath} differ in settings.{k}: {ms.get(k)!r} vs {ds.get(k)!r}')
    if (m.get('models') or {}).get('target') != (dm.get('models') or {}).get('target'):
        problems.append(f'{mpath} and {dpath} differ in models.target')
    for k in ('vendor_revision', 'dataset_revisions'):
        if m.get(k) != dm.get(k):
            problems.append(f'{mpath} and {dpath} differ in {k}')
    return problems


def load_all(fullset_dir, dflash_dir, dflash_arm, labels, sizes=None):
    """{arm: {set: {index: record}}} of the DFlash arm and the DSpark labels (order: DFlash arm, labels), and the
    missing parts."""
    sizes = SET_SIZES if sizes is None else sizes
    loaded, missing = {}, []
    if resolve(dflash_dir).is_dir():
        more, miss = G.load_arms(resolve(dflash_dir), [dflash_arm], list(DATASETS), allow_partial=True, set_sizes=sizes)
        loaded.update(more)
        missing += [f'{resolve(dflash_dir).name}: {x}' for x in miss]
    else:
        missing.append(f'{resolve(dflash_dir)} (no run directory)')
    if resolve(fullset_dir).is_dir():
        more, miss = G.load_arms(resolve(fullset_dir), labels, list(DATASETS), allow_partial=True, set_sizes=sizes)
        loaded.update(more)
        missing += [f'{resolve(fullset_dir).name}: {x}' for x in miss]
    else:
        missing.append(f'{resolve(fullset_dir)} (no run directory)')
    order = [dflash_arm] + list(labels)
    return {arm: {n: loaded[arm][n]['records'] for n in DATASETS} for arm in order if arm in loaded}, missing


def check_inputs(fullset_dir, dflash_dir, base, adapter_shas, dflash_arm=STRICT, dspark_sha=None,
                 allow_incomplete=False, sizes=None):
    """Problems that must stop the post step (an empty list = good). adapter_shas: {label: adapter sha256 or None}."""
    sizes = SET_SIZES if sizes is None else sizes
    problems = [f'{resolve(d)} does not exist' for d in (fullset_dir, dflash_dir) if not resolve(d).is_dir()]
    if problems:
        return problems
    labels = [base] + list(adapter_shas)
    manifests = {}
    for label in labels:
        path = resolve(fullset_dir) / label / 'manifest.json'
        if not path.is_file():
            problems.append(f'{path} does not exist')
            continue
        manifests[label] = json.loads(path.read_text())
        problems += label_problems(path, manifests[label], label, adapter_shas.get(label), dspark_sha, label == base)
    if base in manifests:
        bpath = resolve(fullset_dir) / base / 'manifest.json'
        for label in adapter_shas:
            if label in manifests:
                diff = G.compare_manifests(manifests[label], manifests[base])
                problems += [f'{label} manifest differs from {bpath} in {x}' for x in diff['fatal']]
        dpath = resolve(dflash_dir) / 'manifest.json'
        if dpath.is_file():
            problems += dflash_problems(manifests[base], json.loads(dpath.read_text()), bpath, dpath)
        else:
            problems.append(f'{dpath} does not exist')
    try:
        loaded, missing = load_all(fullset_dir, dflash_dir, dflash_arm, labels, sizes)
    except ValueError as exc:
        return problems + [str(exc)]
    problems += [f'missing: {x}' for x in missing if not (allow_incomplete and x.endswith('.jsonl'))]
    if not allow_incomplete:
        for arm, sets in loaded.items():
            for n in DATASETS:
                if len(sets[n]) != sizes[n]:
                    problems.append(f'{arm}/{n}: {len(sets[n])} of {sizes[n]} prompts')
    return problems


# ---------------------------------------------------------------- bootstrap p values

def p_two_sided(values, null=1.0):
    """Two-sided bootstrap p of a ratio against x1 (percentile method); None without finite values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return float(min(1.0, 2 * min(np.mean(v <= null), np.mean(v >= null))))


def boot_values(groups, stat, n=10000, seed=0):
    """The resampled values of RP.bootstrap (same random draws, same seed); RP.bootstrap gives their percentiles."""
    rng = np.random.default_rng(seed)
    total = None
    for g in groups:
        if len(g) == 0:
            continue
        idx = rng.integers(0, len(g), size=(n, len(g)))
        part = g[idx].sum(axis=1)
        total = part if total is None else total + part
    return None if total is None else stat(total)


def eff_values(strata, resamples=C.BOOTSTRAP_RESAMPLES, seed=C.BOOTSTRAP_SEED, chunk=G.RESAMPLE_CHUNK):
    """The resampled ratios of G.ratio_bootstrap (same random draws, same seed): tokens_per_round, rounds, length."""
    strata = [np.asarray(s, dtype=float) for s in strata if len(s)]
    if not strata:
        return None
    rng = np.random.default_rng(seed)
    sums = np.zeros((resamples, len(G.EFF_COLUMNS)))
    for s in strata:
        for lo in range(0, resamples, chunk):
            hi = min(lo + chunk, resamples)
            idx = rng.integers(0, len(s), size=(hi - lo, len(s)))
            sums[lo:hi] += s[idx].sum(axis=1)
    return G._ratios(sums)


def eff_matrices(y_recs, x_recs):
    """{set: rows} of x against y on the paired prompts, as T.efficiency builds them (columns G.EFF_COLUMNS)."""
    mats = {}
    for n in DATASETS:
        idx = sorted(i for i in set(y_recs[n]) & set(x_recs[n]) if y_recs[n][i]['input_hash'] == x_recs[n][i]['input_hash'])
        rows = []
        for i in idx:
            a, b = G.record_metrics(x_recs[n][i]), G.record_metrics(y_recs[n][i])
            rows.append([a['committed_tokens'], a['rounds'], b['committed_tokens'], b['rounds'],
                         x_recs[n][i]['output_tokens'], y_recs[n][i]['output_tokens']])
        mats[n] = np.asarray(rows, dtype=float).reshape(-1, len(G.EFF_COLUMNS))
    return mats


def eff_p_values(y_recs, x_recs):
    """Bootstrap p of the tokens-per-round, rounds and length ratios (x over y), pooled and per set."""
    mats = eff_matrices(y_recs, x_recs)
    out = {}
    for name, strata in [('pooled', [mats[n] for n in DATASETS])] + [(n, [mats[n]]) for n in DATASETS]:
        v = eff_values(strata)
        out[name] = ({k: None for k in ('tokens_per_round', 'rounds', 'length')} if v is None else
                     {k: p_two_sided(v[k]) for k in ('tokens_per_round', 'rounds', 'length')})
    return out


# ---------------------------------------------------------------- full-set parts

def arm_stats(recs):
    """Per set and pooled: prompts, tokens per round (committed / rounds, ratio of sums), mean rounds per prompt,
    mean output tokens, cap hits."""
    out = {}
    for n in list(DATASETS) + ['pooled']:
        rs = [r for s in (DATASETS if n == 'pooled' else (n,)) for r in recs[s].values()]
        ms = [G.record_metrics(r) for r in rs]
        committed, rounds = sum(m['committed_tokens'] for m in ms), sum(m['rounds'] for m in ms)
        out[n] = dict(prompts=len(rs), tokens_per_round=committed / rounds if rounds else None,
                      mean_rounds=rounds / len(rs) if rs else None,
                      mean_output_tokens=sum(r['output_tokens'] for r in rs) / len(rs) if rs else None,
                      cap_hits=sum(not r['completed'] for r in rs))
    return out


def identity_part(ref, mine):
    """Outputs of `mine` against `ref` per set and pooled (T.identical), with the first differing token position of
    each differing output (median and minimum)."""
    out = T.identical(ref, mine)
    firsts = []
    for n in DATASETS:
        for i in set(ref[n]) & set(mine[n]):
            a, b = ref[n][i], mine[n][i]
            if a['input_hash'] == b['input_hash'] and a['output_ids'] != b['output_ids']:
                firsts.append(G.first_difference(a['output_ids'], b['output_ids']))
    p = out['pooled']
    p['rate'] = p['identical'] / p['paired'] if p['paired'] else None
    p['differ'] = p['paired'] - p['identical']
    p['first_difference_median'] = float(np.median(firsts)) if firsts else None
    p['first_difference_min'] = int(min(firsts)) if firsts else None
    return out


def comparison(loaded, x, y):
    """x over y on the full sets: efficiency on the subsets (T.efficiency), bootstrap p values, identical outputs."""
    if x not in loaded or y not in loaded:
        return dict(num=x, den=y, available=False, reason='full-set arm not loaded')
    return dict(num=x, den=y, available=True, efficiency=T.efficiency(loaded[y], loaded[x], SUBSETS),
                p_values=eff_p_values(loaded[y], loaded[x]), identical_outputs=T.identical(loaded[y], loaded[x]))


def accuracy_part(grades, graded_dir, pairs, arms):
    """Accuracy per arm (grader report) and the paired comparisons (T.compare_grades)."""
    sets = list(DATASETS) + ['pooled']
    acc = {a: {n: {k: grades['accuracy'][a][n][k] for k in ('passed', 'n', 'accuracy')} for n in sets}
           for a in arms if a in grades.get('accuracy', {})}
    comps = {}
    for x, y in pairs:
        try:
            c = T.compare_grades(grades, x, y, graded_dir)
            comps[f'{x} / {y}'] = dict(available=True, all=c['all'], both_completed=c.get('both_completed'))
        except InputError as exc:
            comps[f'{x} / {y}'] = dict(available=False, reason=str(exc))
    return dict(accuracy=acc, comparisons=comps, grader_errors=grades.get('grader_errors'),
                generated=T.ist_only(grades.get('generated')), missing=grades.get('missing', []))


# ---------------------------------------------------------------- speed

def speed_units(speed_dir):
    """(units, clean prompt keys, clean prompt keys with ar) of a speed run, as T.speed_part selects them."""
    d = resolve(speed_dir)
    manifest = json.loads((d / 'manifest.json').read_text())
    schedule = json.loads((d / 'schedule.json').read_text())['calls']
    records = RP.read_jsonl(d / 'records.jsonl')
    events = RP.read_jsonl(d / 'events.jsonl') if (d / 'events.jsonl').is_file() else []
    arms = RP.manifest_arms(manifest)
    units = RP.build_units(records)
    expected = RP.expected_counts(schedule)
    keys = RP.complete_keys(units, expected, arms)
    ar_keys = set(RP.complete_keys(units, expected, ('ar',)))
    samples = sorted((e for e in events if e['kind'] == 'sample'), key=lambda e: e['t'])
    flags = RP.contamination(records, samples, manifest.get('watcher', {}).get('seconds', 12.0))
    bad = {(k[2], k[3]) for k, v in flags.items() if v}
    clean = [k for k in keys if k not in bad]
    return units, clean, [k for k in clean if k in ar_keys]


THROUGHPUT_SPEC = lambda num, den: [(num, 'tokens'), (num, 'time'), (den, 'tokens'), (den, 'time')]


def speed_run_part(speed_dir, o, fullset_dirs, resamples=10000, seed=0):
    """T.speed_part of one speed process with the pairs of this evaluation, plus bootstrap p of each throughput
    ratio. Pairs: each adapter arm against the base arm, the base arm against strict (DFlash), each adapter arm
    against strict, and (when ar ran) strict, the base arm and the adapter arms against ar."""
    d = resolve(speed_dir)
    if not (d / 'manifest.json').is_file():
        raise InputError(f'{d / "manifest.json"} does not exist')
    arms = list(RP.manifest_arms(json.loads((d / 'manifest.json').read_text())))
    base = o['speed_base']
    adapters = [a for a in arms if a in o['aliases'] and a != base]
    pairs = [(x, base) for x in adapters] + [(base, STRICT)] + [(x, STRICT) for x in adapters]
    pairs += [(STRICT, 'ar'), (base, 'ar')] + [(x, 'ar') for x in adapters]
    part = T.speed_part(d, base, fullset_dirs, resamples, seed, pairs=pairs)
    units, clean, ar_clean = speed_units(d)
    for name, row in part['pairs'].items():
        if not row.get('available'):
            continue
        ks = ar_clean if 'ar' in (row['num'], row['den']) else clean
        groups = [RP.columns(units, g, THROUGHPUT_SPEC(row['num'], row['den'])) for g in RP.by_set(ks).values()]
        row['throughput']['p'] = p_two_sided(boot_values(groups, RP.throughput_stat, resamples, seed))
    part['adapter_arms'] = adapters
    return part


def indirect_stat(s):
    return ((s[:, 0] / s[:, 1]) / (s[:, 2] / s[:, 3])) / ((s[:, 4] / s[:, 5]) / (s[:, 6] / s[:, 7]))


def indirect_ratio(dir_x, x, dir_y, y, base, resamples=10000, seed=0):
    """(x / base in run dir_x) over (y / base in run dir_y): throughput, on the prompts clean in both runs; paired
    bootstrap over the prompts, stratified by set."""
    ux, cx, _ = speed_units(dir_x)
    uy, cy, _ = speed_units(dir_y)
    keys = sorted(set(cx) & set(cy))
    keys = [k for k in keys if x in ux[k] and base in ux[k] and y in uy[k] and base in uy[k]]
    if not keys:
        return dict(num=x, den=y, available=False, reason='no prompt clean in both runs')

    def cols(ks):
        return np.array([[ux[k][x]['tokens'], ux[k][x]['time'], ux[k][base]['tokens'], ux[k][base]['time'],
                          uy[k][y]['tokens'], uy[k][y]['time'], uy[k][base]['tokens'], uy[k][base]['time']]
                         for k in ks], dtype=float).reshape(len(ks), 8)
    groups = [cols(ks) for ks in RP.by_set(keys).values()]
    total = np.sum([g.sum(axis=0) for g in groups], axis=0)[None]
    values = boot_values(groups, indirect_stat, resamples, seed)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return dict(num=x, den=y, available=True, prompts=len(keys), ratio=float(indirect_stat(total)[0]),
                ci=[float(lo), float(hi)], p=p_two_sided(values), runs=[str(resolve(dir_x)), str(resolve(dir_y))],
                note=f'indirect: ({x} / {base}) in the first run over ({y} / {base}) in the second run')


# ---------------------------------------------------------------- build

def adapter_check_part(path):
    p = optional(path)
    if p is None or not p.is_file():
        return dict(available=False, file=str(p))
    d = read_json(p)
    keep = ('time', 'adapter', 'adapter_sha256', 'ok', 'problems', 'lora_parameters', 'trainable_parameters_in_record',
            'layers_changed', 'weights_changed', 'min_cosine', 'mean_relative_change', 'lora_layers_left')
    return dict(available=True, file=str(p), **{k: d.get(k) for k in keep})


def build(a):
    o = options(a)
    base, labels = o['base'], o['labels']
    report = dict(generated=ist(), title='DSpark drafter on the RTX 3090: finetuned targets against the base target '
                                         '(strict rule)', question=a.question, base=base, adapters=o['adapters'],
                  dflash_arm=a.dflash_arm, compare=[f'{x} / {y}' for x, y in o['compare']],
                  speed_aliases=o['aliases'], speed_base=o['speed_base'],
                  inputs=dict(fullset_dir=str(resolve(a.fullset_dir)), dflash_dir=str(resolve(a.dflash_dir)),
                              grades_json=str(optional(a.grades_json)),
                              speed_dirs=[str(optional(d)) for d in a.speed_dir if optional(d)],
                              smoke_dir=str(optional(a.smoke_dir)), adapter_checks=o['checks']))
    try:
        loaded, missing = load_all(a.fullset_dir, a.dflash_dir, a.dflash_arm, labels)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    report['fullset_missing'] = missing
    report['fullset_complete'] = not missing and all(len(loaded.get(arm, {}).get(n, {})) == SET_SIZES[n]
                                                     for arm in [a.dflash_arm] + labels for n in DATASETS)
    report['arms'] = {arm: arm_stats(recs) for arm, recs in loaded.items()}
    report['comparisons'] = {f'{x} / {y}': comparison(loaded, x, y) for x, y in o['compare']}
    ref = comparison(loaded, base, a.dflash_arm)
    report['dspark_vs_dflash'] = dict(ref, identity=identity_part(loaded[a.dflash_arm], loaded[base])
                                      if ref['available'] else None)
    if optional(a.grades_json):
        grades = read_json(a.grades_json)
        report['accuracy'] = accuracy_part(grades, T.grades_dir(a.grades_json), o['compare'] + [(base, a.dflash_arm)],
                                           [a.dflash_arm] + labels)
    dirs = {STRICT: (resolve(a.dflash_dir), a.dflash_arm)}
    dirs.update({s: (resolve(a.fullset_dir), f) for s, f in o['aliases'].items()})
    runs = [d for d in a.speed_dir if optional(d)]
    report['speed'] = {}
    for d in runs:
        report['speed'][str(resolve(d))] = speed_run_part(d, o, dirs, a.resamples)
    # W3 against W1 (and any other adapter pair) when the two arms are in different runs
    where = {x: d for d in runs for x in report['speed'][str(resolve(d))]['adapter_arms']}
    full_to_speed = {f: s for s, f in o['aliases'].items()}
    report['speed_indirect'] = {}
    for x, y in o['compare']:
        sx, sy = full_to_speed.get(x), full_to_speed.get(y)
        if sx in where and sy in where and where[sx] != where[sy]:
            report['speed_indirect'][f'{sx} / {sy}'] = indirect_ratio(where[sx], sx, where[sy], sy, o['speed_base'],
                                                                      a.resamples)
    report['adapter_checks'] = {label: adapter_check_part(path) for label, path in o['checks'].items()}
    nt = optional(a.near_tie)
    report['near_tie'] = (dict(available=True, file=str(nt), **{k: v for k, v in read_json(nt).items() if k != 'cases'})
                          if nt and nt.is_file() else dict(available=False, file=str(nt)))
    report['smoke_identity'] = (T.smoke_identity(a.smoke_dir, a.dflash_dir, smoke_arm=base, base_arm=a.dflash_arm)
                                if optional(a.smoke_dir) else dict(available=False, reason='no smoke dir'))
    return report


# ---------------------------------------------------------------- text

x_, ci_, pts, pts_ci, pct, pval = T.x, T.ci_text, T.pts, T.pts_ci, T.pct, T.pval


def num(v, d=3):
    return '-' if v is None else f'{v:.{d}f}'


def pv(v):
    """A bootstrap p for a table cell (resolution 2 / resamples)."""
    return '-' if v is None else ('< 0.0002' if v == 0 else f'{v:.3g}')


def pq(v):
    """A bootstrap p in a sentence: 'p = 0.03' or 'p < 0.0002'."""
    return 'p -' if v is None else ('p < 0.0002' if v == 0 else f'p = {v:.3g}')


def acc_cell(report, name):
    return (((report.get('accuracy') or {}).get('comparisons') or {}).get(name)) or {}


def comparison_lines(report, name):
    c = report['comparisons'].get(name)
    if c is None and name == f'{report["base"]} / {report["dflash_arm"]}':
        c = report.get('dspark_vs_dflash')
    if not c or not c.get('available'):
        return [f'- {name}: not available ({(c or {}).get("reason", "not loaded")}).']
    xa, ya = c['num'], c['den']
    e, p = c['efficiency']['all']['pooled'], c['p_values']['pooled']
    out = []
    a = acc_cell(report, name)
    if a.get('available'):
        q = a['all']['pooled']
        out.append(f'- **Accuracy {pts(q["diff_points"])} points** {pts_ci(q["ci_points"])}: {pct(q["arm_accuracy"])} '
                   f'against {pct(q["reference_accuracy"])}, {q["n"]} paired prompts; {q["arm_only"]} pass only with '
                   f'{xa}, {q["reference_only"]} only with {ya}; McNemar p = {pval(q["mcnemar_p"])}.')
    elif a:
        out.append(f'- Accuracy: not available ({a.get("reason")}).')
    if e['n']:
        out.append(f'- **Tokens per round {x_(e["tokens_per_round_ratio"])}** {ci_(e["tokens_per_round_ci"])}, '
                   f'{pq(p["tokens_per_round"])}: {e["tokens_per_round"]:.3f} against '
                   f'{e["tokens_per_round_strict"]:.3f} accepted tokens per verifier round ({e["n"]} paired prompts). '
                   f'{T.direction(e["tokens_per_round_ci"], what="acceptance").capitalize()}.')
        out.append(f'- **Verifier rounds {x_(e["rounds_ratio"])}** {ci_(e["rounds_ci"])}, {pq(p["rounds"])} = '
                   f'answer length {x_(e["committed_ratio"])} x acceptance {x_(e["acceptance_factor"])}. Output length '
                   f'{x_(e["length_ratio"])} {ci_(e["length_ci"])}, {pq(p["length"])}.')
    sl = c['efficiency']['similar_length']['pooled']
    if sl['n']:
        out.append(f'- Length-matched prompts (both completed, length within {100 * T.SIMILAR_LENGTH:.0f} %, '
                   f'{sl["n"]} prompts): tokens per round {x_(sl["tokens_per_round_ratio"])} '
                   f'{ci_(sl["tokens_per_round_ci"])}, rounds {x_(sl["rounds_ratio"])} {ci_(sl["rounds_ci"])}.')
    io = c['identical_outputs']['pooled']
    out.append(f'- Identical outputs: {io["identical"]} of {io["paired"]} prompts.')
    return out


def speed_lookup(report, num, den):
    """(run, pair row) of the first speed run that has the pair num / den."""
    for run, sp in (report.get('speed') or {}).items():
        row = sp['pairs'].get(f'{num} / {den}')
        if row and row.get('available'):
            return run, sp, row
    return None, None, None


def speed_line(report, sx, sy):
    base = report.get('speed_base', SPEED_BASE)
    run, sp, row = speed_lookup(report, sx, sy)
    if row:
        t, tp = row['throughput'], row.get('tokens_per_round') or {}
        return (f'- **Throughput {x_(t["ratio"])}** {ci_(t["ci"])}, {pq(t.get("p"))} ({sx} / {sy}, same process '
                f'`{Path(run).name}`, {row["prompts"]} clean prompts, passes {sp["passes"]}, status {sp["status"]}); '
                f'wall time {x_(row["wall_time"]["ratio"])}, tokens per round {x_(tp.get("ratio"))} '
                f'{ci_(tp.get("ci"))}.')
    ind = (report.get('speed_indirect') or {}).get(f'{sx} / {sy}')
    if ind and ind.get('available'):
        return (f'- **Throughput {x_(ind["ratio"])}** {ci_(ind["ci"])}, {pq(ind["p"])} (INDIRECT: ({sx} / '
                f'{base}) over ({sy} / {base}), two processes, {ind["prompts"]} prompts clean in both).')
    return f'- Throughput {sx} / {sy}: not available (no speed run with both arms).'


def headline(report):
    aliases = {f: s for s, f in (report.get('speed_aliases') or {}).items()}
    out = []
    for name in report['compare']:
        c = report['comparisons'][name]
        out += ['', f'### {name}', ''] if out else [f'### {name}', '']
        out += comparison_lines(report, name)
        sx, sy = aliases.get(c['num'], c['num']), aliases.get(c['den'], c['den'])
        out.append(speed_line(report, sx, sy))
    return out



def render(report):
    L = [f'# {report["title"]}', '', f'Generated {report["generated"]}.']
    if report.get('question'):
        L += ['', report['question']]
    status = 'complete' if report['fullset_complete'] else 'NOT complete (' + (
        '; '.join(report['fullset_missing'][:6]) or 'fewer than 2240 prompts in an arm') + ')'
    L += ['', f'Full sets: {status}. Speed runs: ' + (', '.join(
        f'`{Path(r).name}` {sp["status"]}' for r, sp in report['speed'].items()) or 'none') + '.']
    L += ['', '## Headline (number first)', ''] + headline(report)
    # identity and DSpark against DFlash
    ref = report.get('dspark_vs_dflash') or {}
    L += ['', f'## Base target with DSpark against the 28 Oct DFlash strict records ({report["base"]} / '
               f'{report["dflash_arm"]})', '']
    if ref.get('available'):
        i = ref['identity']['pooled']
        L.append(f'- **Identical outputs {i["identical"]} of {i["paired"]} ({pct(i["rate"])})**. Both are the greedy '
                 f'output of the same target, but the verify width differs (8 against 16), thus the BF16 rounding '
                 f'differs: a long output can change at a near-tie of the two best target tokens (smoke: all '
                 f'differences were near-ties). Differing outputs: {i["differ"]}; first differing token at median '
                 f'position {i["first_difference_median"]} (minimum {i["first_difference_min"]}).')
        L.append('- Per set: ' + '; '.join(f'{n} {ref["identity"][n]["identical"]}/{ref["identity"][n]["paired"]}'
                                          for n in DATASETS) + '.')
        L += comparison_lines(report, f'{report["base"]} / {report["dflash_arm"]}')[0:3]
        L.append(speed_line(report, report.get('speed_base', SPEED_BASE), STRICT))
    else:
        L.append(f'- Not available ({ref.get("reason")}).')
    # per-arm table
    L += ['', '## Per arm (full sets, cap 2048)', '',
          '| Arm | Set | Prompts | Accuracy | Tokens per round | Mean rounds | Mean output tokens | Cap hits |',
          '|---|---|---|---|---|---|---|---|']
    acc = (report.get('accuracy') or {}).get('accuracy') or {}
    for arm, cells in report['arms'].items():
        for n in list(DATASETS) + ['pooled']:
            c, ac = cells[n], (acc.get(arm) or {}).get(n)
            ac_text = f'{pct(ac["accuracy"])} ({ac["passed"]}/{ac["n"]})' if ac else '-'
            L.append(f'| {arm} | {n} | {c["prompts"]} | {ac_text} | {num(c["tokens_per_round"], 3)} | '
                     f'{num(c["mean_rounds"], 1)} | {num(c["mean_output_tokens"], 1)} | {c["cap_hits"]} |')
    # per-set comparison tables
    for name in report['compare'] + [f'{report["base"]} / {report["dflash_arm"]}']:
        c = report['comparisons'].get(name) or (ref if name == f'{report["base"]} / {report["dflash_arm"]}' else None)
        if not c or not c.get('available'):
            continue
        a = acc_cell(report, name)
        L += ['', f'## Per set: {name}', '', '| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | '
              'Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |',
              '|---|---|---|---|---|---|---|---|---|']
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
        L.append('')
        L.append('Subsets (pooled): ' + '; '.join(
            f'{s} {sub[s]["pooled"]["n"]} prompts, tokens per round {x_(sub[s]["pooled"]["tokens_per_round_ratio"])} '
            f'{ci_(sub[s]["pooled"]["tokens_per_round_ci"])}, rounds {x_(sub[s]["pooled"]["rounds_ratio"])}'
            for s in SUBSETS if sub[s]['pooled']['n']) + '.')
    # speed
    L += ['', '## Speed (official 5 sets x 32 prompts, exclusive GPU window, median over passes per prompt)', '']
    if not report['speed']:
        L.append('- No speed run.')
    for run, sp in report['speed'].items():
        L += [f'### `{Path(run).name}`: {sp["status"]}', '',
              f'- {sp["start"]} to {sp["end"]} ({sp["hours"]:.2f} h), {sp["calls"]}/{sp["scheduled"]} calls, passes '
              f'{sp["passes"]}, ar passes {sp["ar_passes"]}, clean prompts {sp["clean_prompts"]}/{sp["complete_prompts"]}, '
              f'contaminated calls {sp["contaminated_calls"]}, GPU {sp["gpu"]}.']
        if sp['status_reasons']:
            L.append('- Why PROVISIONAL: ' + '; '.join(sp['status_reasons']) + '.')
        L += ['', '| Pair | Prompts | Throughput [95 % CI] | p | Wall time | Length | Tokens per round [95 % CI] |',
              '|---|---|---|---|---|---|---|']
        for pname, row in sp['pairs'].items():
            if not row.get('available'):
                L.append(f'| {pname} | - | not available ({row.get("reason")}) | | | | |')
                continue
            tp = row.get('tokens_per_round') or {}
            L.append(f'| {pname} | {row["prompts"]} | {x_(row["throughput"]["ratio"])} {ci_(row["throughput"]["ci"])} | '
                     f'{pv(row["throughput"].get("p"))} | {x_(row["wall_time"]["ratio"])} | {x_(row["length"]["ratio"])} | '
                     f'{x_(tp.get("ratio"))} {ci_(tp.get("ci"))} |')
        L += ['', '| Arm | Tokens per second | Tokens per round (committed / rounds) |', '|---|---|---|']
        for arm, t in sp['arm_tables'].items():
            L.append(f'| {arm} | {num(t.get("tokens_per_second"), 1)} | {num(t.get("committed_per_round"), 3)} |')
        agree = sp.get('fullset_agreement') or {}
        if agree:
            L.append('')
            found = {k: v for k, v in agree.items() if v['found']}
            L.append('Speed outputs against the full-set outputs (first turns, cap 2048; exact / found): ' + ('; '.join(
                f'{k} {v["exact"]}/{v["found"]}' for k, v in found.items()) or 'no speed prompt in the full sets') + '.')
        L.append('')
    for name, ind in (report.get('speed_indirect') or {}).items():
        if ind.get('available'):
            L.append(f'- Indirect throughput {name}: {x_(ind["ratio"])} {ci_(ind["ci"])}, {pq(ind["p"])}, '
                     f'{ind["prompts"]} prompts ({ind["note"]}).')
        else:
            L.append(f'- Indirect throughput {name}: not available ({ind.get("reason")}).')
    # checks
    L += ['', '## Checks', '']
    for label, c in report['adapter_checks'].items():
        if c.get('available'):
            L.append(f'- Adapter merge check {label}: ok {c["ok"]}, {c["lora_parameters"]} LoRA parameters (record '
                     f'{c["trainable_parameters_in_record"]}), layers changed {c["layers_changed"]}, min cosine '
                     f'{c["min_cosine"]:.4f}, problems {c["problems"]} ({c["time"]}).')
        else:
            L.append(f'- Adapter merge check {label}: not available (`{c.get("file")}`).')
    s = report['smoke_identity']
    if s.get('available'):
        L.append(f'- Smoke: {report["base"]} on 2 prompts per set, {s["equal"]} of {s["compared"]} outputs identical to '
                 f'the 28 Oct DFlash strict records (chain count rule: SMOKE_IDENTITY_MAX).')
    else:
        L.append(f'- Smoke identity: not available ({s.get("reason")}).')
    nt = report.get('near_tie') or {}
    if nt.get('available'):
        L.append(f'- Near-tie check of the smoke ({nt["time"]}, float32 target on the CPU): {nt["identical"]}/'
                 f'{nt["compared"]} identical, {nt["near_tie"]} near-ties, {nt["problems"]} problems; largest margin '
                 f'{num(nt["max_margin_seen"], 3)} logit (limit {nt["max_margin"]}). A near-tie: the two outputs first '
                 'differ at a token where the two tokens are the two best tokens of the target.')
    else:
        L.append(f'- Near-tie check: not available (`{nt.get("file")}`).')
    acc_r = report.get('accuracy') or {}
    if acc_r:
        L.append(f'- Grader: {acc_r.get("generated")}; grader errors {acc_r.get("grader_errors")}; missing '
                 f'{len(acc_r.get("missing") or [])}.')
    L += ['', '## How to read', '',
          '- Tokens per round = committed tokens / verifier rounds (the current token + accepted drafts; at most 8 '
          'with DSpark). Above x1 = more drafts accepted per round.',
          '- Rounds ratio = answer length (committed-token ratio) x acceptance (1 / tokens-per-round ratio). Shorter '
          'answers also cut rounds; the length-matched subset removes most of that effect.',
          '- Intervals: 95 % paired bootstrap (10,000 resamples, seed 0), stratified by set. p (ratios): two-sided '
          'bootstrap p from the same resamples (resolution 0.0002). Accuracy p: exact McNemar.',
          '- Speed: ratio of summed tokens per second over the clean prompts (median over passes per prompt). The '
          'adapters run in two processes (three targets do not fit in 24 GiB); W3 against W1 speed is indirect.',
          '- The DSpark arms of the speed run use the plain DSpark loop (strict rule, no hook); the strict arm is the '
          'plain official DFlash decoder. The full sets use the strict hook for all arms (same outputs).']
    L += ['', '## Inputs', ''] + [f'- {k}: `{v}`' for k, v in report['inputs'].items()]
    return '\n'.join(L) + '\n'


def summary(report):
    s = dict(generated=report['generated'], base=report['base'], adapters=report['adapters'],
             fullset_complete=report['fullset_complete'], fullset_missing=report['fullset_missing'])
    s['arms'] = {arm: {k: v['pooled'][k] for k in ('prompts', 'tokens_per_round', 'mean_rounds', 'mean_output_tokens',
                                                   'cap_hits')} for arm, v in report['arms'].items()}
    acc = report.get('accuracy') or {}
    if acc:
        s['accuracy'] = {arm: {n: c['accuracy'] for n, c in cells.items()} for arm, cells in acc['accuracy'].items()}
    comps = {}
    for name, c in list(report['comparisons'].items()) + [(f'{report["base"]} / {report["dflash_arm"]}',
                                                          report.get('dspark_vs_dflash') or {})]:
        if not c.get('available'):
            comps[name] = None
            continue
        e, p = c['efficiency']['all']['pooled'], c['p_values']['pooled']
        sl = c['efficiency']['similar_length']['pooled']
        a = acc_cell(report, name)
        comps[name] = dict(
            n=e['n'], tokens_per_round=e['tokens_per_round_ratio'], tokens_per_round_ci=e['tokens_per_round_ci'],
            tokens_per_round_p=p['tokens_per_round'], rounds=e['rounds_ratio'], rounds_ci=e['rounds_ci'],
            rounds_p=p['rounds'], length=e['length_ratio'], length_ci=e['length_ci'], length_p=p['length'],
            committed=e['committed_ratio'], acceptance_factor=e['acceptance_factor'],
            length_matched=dict(n=sl['n'], tokens_per_round=sl['tokens_per_round_ratio'],
                                tokens_per_round_ci=sl['tokens_per_round_ci']),
            identical_outputs=c['identical_outputs']['pooled'],
            accuracy={n: dict(diff=v['diff_points'], ci=v['ci_points'], mcnemar_p=v['mcnemar_p'], n=v['n'])
                      for n, v in a['all'].items()} if a.get('available') else None)
    s['comparisons'] = comps
    ref = report.get('dspark_vs_dflash') or {}
    s['identity_vs_dflash'] = (ref.get('identity') or {}).get('pooled')
    s['speed'] = {}
    for run, sp in report['speed'].items():
        s['speed'][Path(run).name] = dict(
            status=sp['status'], status_reasons=sp['status_reasons'], passes=sp['passes'],
            clean_prompts=sp['clean_prompts'], contaminated_calls=sp['contaminated_calls'], start=sp['start'],
            end=sp['end'], tokens_per_second={a: t['tokens_per_second'] for a, t in sp['arm_tables'].items()},
            pairs={n: (dict(throughput=r['throughput']['ratio'], throughput_ci=r['throughput']['ci'],
                            throughput_p=r['throughput'].get('p'), wall_time=r['wall_time']['ratio'],
                            length=r['length']['ratio'], tokens_per_round=(r.get('tokens_per_round') or {}).get('ratio'),
                            prompts=r['prompts']) if r.get('available') else None)
                   for n, r in sp['pairs'].items()})
    s['speed_indirect'] = {n: ({k: v.get(k) for k in ('ratio', 'ci', 'p', 'prompts', 'note')} if v.get('available')
                               else None) for n, v in (report.get('speed_indirect') or {}).items()}
    s['adapter_checks_ok'] = {k: v.get('ok') for k, v in report['adapter_checks'].items()}
    s['smoke_identity'] = report['smoke_identity']
    s['near_tie'] = {k: report['near_tie'].get(k) for k in ('available', 'compared', 'identical', 'near_tie', 'problems',
                                                            'max_margin_seen', 'max_margin')}
    return s


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='check the full-set inputs before grading')
    r = sub.add_parser('report', help='write report.md, report.json and summary.json')
    for q in (c, r):
        q.add_argument('--fullset-dir', default=DEFAULTS['fullset_dir'])
        q.add_argument('--dflash-dir', default=DEFAULTS['dflash_dir'], help='the 28 Oct DFlash full sets')
        q.add_argument('--dflash-arm', default=STRICT)
        q.add_argument('--base-label', default=BASE_LABEL, help='the base-target label (DSpark, no adapter)')
        q.add_argument('--adapter-arm', action='append', default=None, metavar='LABEL=ADAPTER_DIR',
                       help=f'an adapter label and its adapter (default: {" ".join(DEFAULT_ADAPTERS)})')
    c.add_argument('--dspark-dir', default='', help='DSpark directory whose sha256 the manifests must record '
                                                    '(default: the official checkpoint; - = no check)')
    c.add_argument('--allow-incomplete', action='store_true', help='accept arms with fewer than 2240 prompts')
    r.add_argument('--grades-json', default=DEFAULTS['grades_json'])
    r.add_argument('--speed-dir', action='append', default=None, help="a speed run (more than one; '-' = none)")
    r.add_argument('--speed-base', default=SPEED_BASE, help='the speed-run name of the base arm')
    r.add_argument('--speed-alias', action='append', default=None, metavar='SPEED=FULLSET',
                   help=f'speed arm and its full-set label (default: {" ".join(DEFAULT_ALIASES)})')
    r.add_argument('--compare', action='append', default=None, metavar='X/Y',
                   help='a full-set comparison X over Y (default: each adapter / base, then the adapter pairs)')
    r.add_argument('--adapter-check', action='append', default=None, metavar='LABEL=FILE',
                   help=f'adapter merge check output (default: {" ".join(DEFAULT_CHECKS)})')
    for k in ('smoke_dir', 'md', 'json', 'summary'):
        r.add_argument('--' + k.replace('_', '-'), default=DEFAULTS[k])
    r.add_argument('--near-tie', default=f'{SG}/smoke-near-tie.json', help='scripts/dspark_near_tie_check.py output')
    r.add_argument('--resamples', type=int, default=10000)
    r.add_argument('--question', default='')
    a = p.parse_args(argv)
    try:
        o = options(a)
    except ValueError as exc:
        p.error(str(exc))
    if a.cmd == 'check':
        shas = {}
        for label, adapter in o['adapters'].items():
            f = Path(adapter) / 'adapter_model.safetensors'
            if not f.is_file():
                print(f'NOT GOOD: {f} does not exist', flush=True)
                return 1
            shas[label] = T.sha256(f)
        ddir = None if a.dspark_dir == '-' else (a.dspark_dir or F.dspark_default_dir())
        dsha = T.sha256(Path(ddir) / 'model.safetensors') if ddir else None
        problems = check_inputs(a.fullset_dir, a.dflash_dir, o['base'], shas, a.dflash_arm, dsha, a.allow_incomplete)
        for item in problems:
            print(f'NOT GOOD: {item}', flush=True)
        if problems:
            return 1
        print(f'inputs good: {a.dflash_arm} (DFlash, {a.dflash_dir}) and {" ".join(o["labels"])} (DSpark)'
              + (' (incomplete arms accepted)' if a.allow_incomplete else ', 2240 prompts each'))
        return 0
    if a.speed_dir is None:
        a.speed_dir = list(DEFAULTS['speed_dir'])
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
