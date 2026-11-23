"""Finetuned-target report on the shared RTX 3090: a target with a LoRA adapter against the pinned target, both
with the pinned DFlash drafter and the strict (lossless) rule. CPU only; no model, no GPU.

Written 2026-11-20 for results/d5g8k0-3090 (adapter models/target-drift/d5-target-sft/g8k0). The question: does
the finetuned target accept more drafter tokens per verifier round, is it faster, and does accuracy drop?

Subcommands:

check   Before grading. The baseline strict arm (--base-fullset-dir, default results/vd-v1-3090-fullset, 28 Oct,
        the strict arm that the 13 Nov stack-3090 report also used) and the adapter arm (--fullset-dir/--label)
        must exist. The label manifest must map the label to the strict rule, record a LoRA target override with
        the sha256 of --adapter, have no drafter override (pinned drafter), and agree with the base manifest on the
        decoding settings, the models, the vendored decoder and the dataset revisions
        (vd_v1_fullset_grade.compare_manifests). Each arm must hold all 2240 prompts unless --allow-incomplete.
        Exit 0 = good, 1 = not good.

report  Writes --md (report.md), --json (all numbers) and --summary (summary.json, the key numbers) from:
        - the grader output (scripts/vd_v1_fullset_grade.py JSON): accuracy per set and pooled; paired change
          against strict (paired bootstrap stratified by set, 10,000 resamples, seed 0; exact McNemar);
        - the raw full-set records: rounds, tokens per round and length ratios against strict (the functions of
          vd_v1_fullset_grade: ratio of sums, paired bootstrap stratified by set) on all prompts and on three
          subsets that separate "more accepted tokens per round" from "shorter answers": prompts where both
          outputs completed, prompts with output length within 10 %, and prompts with identical outputs. The
          rounds ratio splits exactly: rounds ratio = committed-token ratio (answer length) x (1 / tokens-per-round
          ratio) (acceptance);
        - the raw speed run (scripts/ov_b2_speed.py output): throughput, wall-time, length and tokens-per-round
          ratios with the functions of scripts/vd_v1_speed_report.py (median over passes per prompt, ratio of
          sums, paired bootstrap over prompts stratified by set). Only prompts with no contaminated call count;
        - the adapter merge check (scripts/adapter_merge_check.py JSON), the full-set smoke identity check
          (base-strict smoke outputs against the 28 Oct strict outputs) and the 13 Nov lossless check.
        Give '-' for --grades-json or --speed-dir to leave that part out.

Other rules and base arms (added 2026-11-20 for results/d5g8k0-relax-3090; the defaults give the strict report):
  --rule R          the rule that the label manifest must map the label to (check), e.g. delta-4-k1-m2-ledger.
  --base-arm B      the arm in --base-fullset-dir that the label is compared with (default strict). The strict arm of
                    the base directory is always loaded too.
  --extra-arm N=D   (report and check; more than one) one more full-set arm: folder D/N, e.g.
                    d5g8k0-strict=results/d5g8k0-3090-fullset.
  --compare X/Y[:TEXT]  (report; more than one) one more full-set comparison of loaded arms: accuracy (paired,
                    McNemar), tokens per round, rounds and length (X over Y); TEXT = its meaning in plain words for the
                    headline. The accuracy comes from the grader report when Y is its strict arm, else from the
                    per-record grade files (<grades-json without .json>/grades-<arm>.json).
  --question TEXT   (report) one plain-language line under the title.
  --speed-pairs X/Y ...  the speed comparisons (default: the strict set, with ar). The first three go in the headline.
  --speed-alias S=F (more than one) speed arm S has the full-set outputs of full-set arm F (e.g.
                    delta-4=delta-4-k1-m2-ledger), for the agreement check of speed and full-set outputs.
  --smoke-arm A     the smoke arm that is compared with the base arm (default base-strict).
  A speed run without an ar arm (ar-passes 0) is accepted: the pairs with ar are 'not in this run'.
  With one of these options set, the report also has: other comparisons, the admission share (drafter-only tokens =
  admitted tokens that differ from the target argmax, per output token), per-set wall time and length of the speed
  pairs, and the earlier relaxed-rule numbers of results/stack-3090/final-report.json.

Full finetune checkpoint target (added 2026-11-20 for results/f1-3090; without these options nothing changes):
  --target-checkpoint DIR  (check and report) the target is a full finetune checkpoint (all weights; no adapter), not a
                    LoRA adapter. check: the label manifest and the manifest of each --extra-arm must record
                    target_override kind 'full-checkpoint' with the path and the sha256 of each DIR/*.safetensors file
                    (the identity that vd_v1_fullset.dir_identity records; check computes the sha256 again). --adapter
                    is not used. report: no adapter check part; the checks part compares the target identity of the
                    full-set manifests and of the speed run (target_checkpoint_identity of the speed spec).
  --extra-rule N=R  (check; more than one) the manifest of extra arm N must map N to rule R.
  --main-compare X/Y[:TEXT]  (report; more than one) a second main comparison: it is a --compare that the headline
                    shows in full (accuracy per set, tokens per round, rounds split, length, length-matched subset).
                    With it, the headline has sub-headings.
  --main-text TEXT  (report) plain words for the main comparison (label / base arm) in its headline sub-heading.
  --reference PATH|X/Y[|TEXT[|SX/SY]]  (report; more than one) a reference line from an earlier summary.json of this
                    script: pair X / Y is its main pair (label / base arm) or one of its comparisons; the speed numbers
                    come from its speed pair X / Y (or SX / SY when given), when it exists.
  --reference-text TEXT  (report; more than one) a reference line in plain words (for example a result on another
                    GPU that has no summary.json).

All times in the outputs are IST.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

import common
import vd_v1_fullset_grade as G
import vd_v1_speed_report as RP

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
SET_SIZES = dict(gsm8k=1319, math500=500, humaneval=164, mbpp=257)
SPEED_SETS = ('gsm8k', 'math500', 'humaneval', 'mbpp', 'mt-bench')
STRICT = 'strict'
LABEL = 'd5g8k0-strict'
ADAPTER = '/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0'
SIMILAR_LENGTH = 0.10  # subset: |output length ratio - 1| <= this, both outputs completed
DEFAULTS = dict(
    fullset_dir='results/d5g8k0-3090-fullset', base_fullset_dir='results/vd-v1-3090-fullset',
    grades_json='results/d5g8k0-3090/d5g8k0-fullset-correctness.json', speed_dir='results/d5g8k0-3090-speed',
    adapter_check='results/d5g8k0-3090/adapter-check.json', smoke_dir='results/d5g8k0-3090-fullset-smoke',
    earlier='results/stack-3090/final-report.json', md='results/d5g8k0-3090/report.md',
    json='results/d5g8k0-3090/report.json', summary='results/d5g8k0-3090/summary.json')


class InputError(Exception):
    """An input is missing or not good."""


def ist(t=None):
    """'YYYY-MM-DD HH:MM:SS IST' of a unix time (None = now)."""
    when = dt.datetime.now(IST) if t is None else dt.datetime.fromtimestamp(t, IST)
    return when.strftime('%Y-%m-%d %H:%M:%S IST')


def ist_only(text):
    """The IST part of a 'UTC / IST' stamp of the grader ('... UTC / 2026-11-20 02:03 IST' -> '2026-11-20 02:03 IST')."""
    text = str(text)
    return text.split(' / ')[-1] if ' / ' in text and text.endswith('IST') else text


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else common.ROOT / path


def optional(path):
    """None for '-' or an empty value, else the resolved path."""
    return None if path in (None, '', '-') else resolve(path)


def read_json(path):
    path = resolve(path)
    if not path.is_file():
        raise InputError(f'{path} does not exist')
    return json.loads(path.read_text())


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


FULL_CHECKPOINT = 'full-checkpoint'
CHECKPOINT_WEIGHTS = '*.safetensors'


def checkpoint_identity(path):
    """Path and sha256 of the weight files of a full checkpoint, as vd_v1_fullset.dir_identity records them."""
    path = Path(path).resolve()
    files = {f.name: sha256(f) for f in sorted(path.glob(CHECKPOINT_WEIGHTS))}
    if not files:
        raise InputError(f'no weight file ({CHECKPOINT_WEIGHTS}) in {path}')
    return dict(path=str(path), sha256=files)


def short_sha(files):
    """'name sha[:12]...' of each weight file."""
    return ', '.join(f'{k} `{str(v)[:12]}...`' for k, v in sorted((files or {}).items())) or '-'


def target_problems(path, m, adapter_sha=None, target=None):
    """Problems of the target override of one label manifest: a LoRA adapter (default) or, with target (the
    checkpoint_identity of the expected checkpoint), a full finetune checkpoint."""
    t = m.get('target_override') or {}
    problems = []
    if target is None:
        if t.get('kind') != 'lora-adapter':
            problems.append(f'{path}: target_override kind is {t.get("kind")!r}, not a LoRA adapter')
        sha = (t.get('sha256') or {}).get('adapter_model.safetensors')
        if adapter_sha and sha != adapter_sha:
            problems.append(f'{path}: adapter sha256 is {sha!r}, not {adapter_sha[:12]}...')
        return problems
    if t.get('kind') != FULL_CHECKPOINT:
        problems.append(f'{path}: target_override kind is {t.get("kind")!r}, not a full finetune checkpoint '
                        f'({FULL_CHECKPOINT!r})')
    if t.get('path') != target['path']:
        problems.append(f'{path}: target checkpoint path is {t.get("path")!r}, not {target["path"]!r}')
    have = t.get('sha256') or {}
    if have != target['sha256']:
        bad = sorted(k for k in set(have) | set(target['sha256']) if have.get(k) != target['sha256'].get(k))
        problems.append(f'{path}: target checkpoint sha256 differs in {", ".join(bad)} (manifest {short_sha(have)}; '
                        f'checkpoint {short_sha(target["sha256"])})')
    return problems


# ---------------------------------------------------------------- full-set inputs

def parse_pairs(items, sep):
    """['a=b', ...] or ['x/y', ...] -> [(a, b), ...]. A bad item raises ValueError."""
    out = []
    for item in items or ():
        left, mid, right = str(item).partition(sep)
        if not mid or not left or not right:
            raise ValueError(f'{item!r} is not of the form A{sep}B')
        out.append((left, right))
    return out


def base_arms_of(base_arm=STRICT):
    """The arms read from the base directory: strict, then the base arm."""
    return [STRICT] if base_arm == STRICT else [STRICT, base_arm]


def load_fullsets(fullset_dir, base_dir, label=LABEL, sizes=None, base_arm=STRICT, extra=None):
    """{arm: {set: {index: record}}} of strict and the base arm (base dir), the extra arms ({name: dir}) and the
    label (run dir); missing parts are listed. The order is strict, base arm, extra arms, label."""
    sizes = SET_SIZES if sizes is None else sizes
    bases = base_arms_of(base_arm)
    if label in bases or any(n in bases + [label] for n in (extra or {})):
        raise ValueError(f'arm names must be distinct: base {bases}, label {label}, extra {list(extra or {})}')
    loaded, missing = G.load_two_dirs(resolve(fullset_dir), resolve(base_dir), bases + [label], bases,
                                      list(DATASETS), allow_partial=True, set_sizes=sizes)
    for name, directory in (extra or {}).items():
        if not resolve(directory).is_dir():
            missing.append(f'{resolve(directory).name}: {name}/ (no run directory)')
            continue
        more, miss = G.load_arms(resolve(directory), [name], list(DATASETS), allow_partial=True, set_sizes=sizes)
        loaded.update(more)
        missing += [f'{resolve(directory).name}: {m}' for m in miss]
    order = bases + list(extra or {}) + [label]
    return {arm: {n: loaded[arm][n]['records'] for n in DATASETS} for arm in order if arm in loaded}, missing


def check_inputs(fullset_dir, base_dir, label=LABEL, adapter_sha=None, allow_incomplete=False, sizes=None,
                 rule=STRICT, base_arm=STRICT, extra=None, target=None, extra_rules=None):
    """Problems that must stop the post step (an empty list = good). target: the checkpoint_identity of a full finetune
    checkpoint; then the label and every extra arm must record it (adapter_sha is not used). extra_rules: {extra arm:
    rule that its manifest must map it to}."""
    sizes = SET_SIZES if sizes is None else sizes
    problems = [f'{resolve(d)} does not exist' for d in [fullset_dir, base_dir] + list((extra or {}).values())
                if not resolve(d).is_dir()]
    if problems:
        return problems
    base_path = resolve(base_dir) / 'manifest.json'
    base_manifest = json.loads(base_path.read_text()) if base_path.is_file() else None
    if base_manifest is None:
        problems.append(f'{base_path} does not exist')
    elif base_arm != STRICT and base_arm not in ((base_manifest.get('settings') or {}).get('arms') or []):
        problems.append(f'{base_path}: the base arm {base_arm!r} is not in settings.arms')
    for name, directory in (extra or {}).items():
        p = resolve(directory) / name / 'manifest.json'
        if not p.is_file():
            problems.append(f'{p} does not exist')
            continue
        em = json.loads(p.read_text())
        if base_manifest is not None:
            diff = G.compare_manifests(em, base_manifest)
            problems += [f'{name} manifest differs from {base_path} in {x}' for x in diff['fatal']]
        if name in (extra_rules or {}) and (em.get('arm_labels') or {}).get(name) != extra_rules[name]:
            problems.append(f'{p}: arm_labels[{name}] is {(em.get("arm_labels") or {}).get(name)!r}, '
                            f'not {extra_rules[name]!r}')
        if target is not None:
            problems += target_problems(p, em, target=target)
            if em.get('drafter_override'):
                problems.append(f'{p}: has a drafter override; this evaluation uses the pinned drafter')
    problems += [f'--extra-rule {name}: {name} is not an extra arm' for name in (extra_rules or {})
                 if name not in (extra or {})]
    path = resolve(fullset_dir) / label / 'manifest.json'
    if not path.is_file():
        problems.append(f'{path} does not exist')
    else:
        m = json.loads(path.read_text())
        if (m.get('arm_labels') or {}).get(label) != rule:
            problems.append(f'{path}: arm_labels[{label}] is {(m.get("arm_labels") or {}).get(label)!r}, not {rule!r}')
        problems += target_problems(path, m, adapter_sha, target)
        if m.get('drafter_override'):
            problems.append(f'{path}: has a drafter override; this evaluation uses the pinned drafter')
        if base_manifest is not None:
            diff = G.compare_manifests(m, base_manifest)
            problems += [f'{label} manifest differs from {base_path} in {x}' for x in diff['fatal']]
    try:
        loaded, missing = load_fullsets(fullset_dir, base_dir, label, sizes, base_arm, extra)
    except ValueError as exc:  # a record with a wrong arm or set name, or an index outside the set
        return problems + [str(exc)]
    # With allow_incomplete, a set that has no file yet (a run in progress) is not a problem; a missing arm is.
    problems += [f'missing: {x}' for x in missing if not (allow_incomplete and x.endswith('.jsonl'))]
    if not allow_incomplete:
        for arm, sets in loaded.items():
            for n in DATASETS:
                if len(sets[n]) != sizes[n]:
                    problems.append(f'{arm}/{n}: {len(sets[n])} of {sizes[n]} prompts')
    return problems


# ---------------------------------------------------------------- rounds, tokens per round, length

def _cell(rows_by_set, rule, strict):
    """vd_v1_fullset_grade.efficiency_cell plus the exact split of the rounds ratio."""
    c = G.efficiency_cell(rows_by_set, rule, strict)
    s = c['sums']
    out = dict(n=c['n'], tokens_per_round=c['tokens_per_round_rule'], tokens_per_round_strict=c['tokens_per_round_strict'],
               tokens_per_round_ratio=c['tokens_per_round_ratio'], tokens_per_round_ci=list(c['tokens_per_round_ci']),
               rounds_ratio=c['rounds_ratio'], rounds_ci=list(c['rounds_ci']),
               length_ratio=c['length_ratio'], length_ci=list(c['length_ci']))
    if c['n'] and s['strict_committed'] and c['tokens_per_round_ratio']:
        out['committed_ratio'] = s['rule_committed'] / s['strict_committed']
        out['acceptance_factor'] = 1 / c['tokens_per_round_ratio']
    else:
        out['committed_ratio'] = out['acceptance_factor'] = None
    return out


def subset_rule(name):
    """Keep-function (strict record, label record) of a named subset."""
    if name == 'all':
        return lambda a, b: True
    if name == 'both_completed':
        return lambda a, b: a['completed'] and b['completed']
    if name == 'similar_length':
        return lambda a, b: (a['completed'] and b['completed'] and a['output_tokens'] > 0
                             and abs(b['output_tokens'] / a['output_tokens'] - 1) <= SIMILAR_LENGTH)
    if name == 'identical_outputs':
        return lambda a, b: a['output_ids'] == b['output_ids']
    raise KeyError(name)


SUBSETS = ('all', 'both_completed', 'similar_length', 'identical_outputs')


def efficiency(strict, label_recs, subsets=SUBSETS):
    """{subset: {set and 'pooled': cell}} of the label against strict on the paired prompts (same input hash)."""
    out = {}
    for sub in subsets:
        keep = subset_rule(sub)
        mats, rule_m, strict_m, cells = {}, {}, {}, {}
        for n in DATASETS:
            idx = sorted(i for i in set(strict[n]) & set(label_recs[n])
                         if strict[n][i]['input_hash'] == label_recs[n][i]['input_hash']
                         and keep(strict[n][i], label_recs[n][i]))
            r = [dict(G.record_metrics(label_recs[n][i]), output_tokens=label_recs[n][i]['output_tokens']) for i in idx]
            s = [dict(G.record_metrics(strict[n][i]), output_tokens=strict[n][i]['output_tokens']) for i in idx]
            mats[n] = np.asarray([[a['committed_tokens'], a['rounds'], b['committed_tokens'], b['rounds'],
                                   a['output_tokens'], b['output_tokens']] for a, b in zip(r, s)],
                                 dtype=float).reshape(-1, len(G.EFF_COLUMNS))
            rule_m[n], strict_m[n] = r, s
            cells[n] = _cell([mats[n]], r, s)
        cells['pooled'] = _cell([mats[n] for n in DATASETS], [x for n in DATASETS for x in rule_m[n]],
                                [x for n in DATASETS for x in strict_m[n]])
        out[sub] = cells
    return out


def lengths(recs):
    """Per set and pooled: prompts, mean output tokens, outputs that hit the cap (no stop token)."""
    out = {}
    for n in list(DATASETS) + ['pooled']:
        rs = [r for s in (DATASETS if n == 'pooled' else (n,)) for r in recs[s].values()]
        out[n] = dict(prompts=len(rs), mean_output_tokens=sum(r['output_tokens'] for r in rs) / len(rs) if rs else None,
                      cap_hits=sum(not r['completed'] for r in rs))
    return out


def identical(strict, label_recs):
    out = {}
    for n in DATASETS:
        both = [i for i in set(strict[n]) & set(label_recs[n]) if strict[n][i]['input_hash'] == label_recs[n][i]['input_hash']]
        out[n] = dict(paired=len(both), identical=sum(strict[n][i]['output_ids'] == label_recs[n][i]['output_ids']
                                                      for i in both))
    out['pooled'] = {k: sum(out[n][k] for n in DATASETS) for k in ('paired', 'identical')}
    return out


# ---------------------------------------------------------------- admission share (relaxed rules)

def admission_share(recs):
    """Per set and pooled: admitted non-argmax (drafter-only) tokens per output token, ratio of sums.

    One admission commits one draft token that is not the target argmax (scripts/admission.py), so the count of
    admissions is the count of drafter-only tokens. per_100_committed is the grader's admissions per 100 tokens."""
    out = {}
    for n in list(DATASETS) + ['pooled']:
        rs = [r for s in (DATASETS if n == 'pooled' else (n,)) for r in recs[s].values()]
        ms = [G.record_metrics(r) for r in rs]
        adm, out_tok = sum(m['admissions'] for m in ms), sum(r['output_tokens'] for r in rs)
        committed = sum(m['committed_tokens'] for m in ms)
        out[n] = dict(prompts=len(rs), admissions=adm, output_tokens=out_tok,
                      share=adm / out_tok if out_tok else None,
                      per_100_committed=100 * adm / committed if committed else None)
    return out


def admission_compare(x_recs, y_recs, resamples=10000, seed=0):
    """Drafter-only share of x over y on the paired prompts (same input hash): ratio of sums, paired bootstrap over
    prompts stratified by set. None for the ratio when y has no admission."""
    groups = []
    for n in DATASETS:
        idx = sorted(i for i in set(x_recs[n]) & set(y_recs[n]) if x_recs[n][i]['input_hash'] == y_recs[n][i]['input_hash'])
        groups.append(np.asarray([[G.record_metrics(x_recs[n][i])['admissions'], x_recs[n][i]['output_tokens'],
                                   G.record_metrics(y_recs[n][i])['admissions'], y_recs[n][i]['output_tokens']]
                                  for i in idx], dtype=float).reshape(-1, 4))
    s = np.sum([g.sum(axis=0) for g in groups], axis=0) if groups else np.zeros(4)
    n = int(sum(len(g) for g in groups))
    out = dict(n=n, share_x=s[0] / s[1] if s[1] else None, share_y=s[2] / s[3] if s[3] else None, ratio=None,
               ci=[None, None])
    if n and s[1] and s[2] and s[3]:
        out['ratio'] = float((s[0] / s[1]) / (s[2] / s[3]))
        with np.errstate(divide='ignore', invalid='ignore'):
            out['ci'] = list(RP.bootstrap([g for g in groups if len(g)], RP.throughput_stat, resamples, seed))
    return out


# ---------------------------------------------------------------- accuracy (grader output)

def paired_cell(s):
    return dict(n=s['n'], diff_points=None if s['diff'] is None else 100 * s['diff'],
                ci_points=[None if s['ci_low'] is None else 100 * s['ci_low'],
                           None if s['ci_high'] is None else 100 * s['ci_high']],
                arm_only=s['x_only'], reference_only=s['y_only'], mcnemar_p=s['mcnemar_p'],
                arm_accuracy=s.get('x_acc'), reference_accuracy=s.get('y_acc'))


def main_key(base=STRICT):
    """Key of the main accuracy comparison in report['accuracy']: vs_strict (the strict report) or vs_base."""
    return 'vs_strict' if base == STRICT else 'vs_base'


def grades_dir(grades_json):
    """The folder of the per-record grade files of a grader report (<stem>/grades-<arm>.json)."""
    p = resolve(grades_json)
    return p.with_suffix('')


def load_graded(directory, arms):
    """{arm: {set: {index: graded record}}} from the per-record grade files of the grader."""
    out = {}
    for arm in arms:
        path = Path(directory) / f'grades-{arm}.json'
        if not path.is_file():
            raise InputError(f'{path} does not exist (per-record grades of {arm})')
        g = {n: {} for n in DATASETS}
        for r in json.loads(path.read_text())['records']:
            if r['dataset'] in g:
                g[r['dataset']][r['index']] = r
        out[arm] = g
    return out


def compare_grades(grades, x, y, graded_dir=None):
    """{'all': {set: cell}, 'both_completed': ...} of x against y. From the grader report when y is its strict arm,
    else from the per-record grade files (pairs by index; the grader checked the input hashes of all its arms)."""
    sets = list(DATASETS) + ['pooled']
    main = grades.get('main', {})
    if y == grades.get('strict') and x in main:
        return {kind: {n: paired_cell(main[x][kind][n]) for n in sets} for kind in ('all', 'both_completed')
                if kind in main[x]}
    if graded_dir is None:
        raise InputError(f'no per-record grades for the comparison {x} / {y}')
    graded = load_graded(graded_dir, [x, y])
    return {kind: {n: paired_cell(s) for n, s in G.comparison(graded, x, y, list(DATASETS), kind == 'both_completed').items()}
            for kind in ('all', 'both_completed')}


def accuracy_part(grades, label=LABEL, base=STRICT, compare=(), graded_dir=None):
    if grades.get('strict') != STRICT:
        raise InputError(f'the grader report uses strict arm {grades.get("strict")!r}, not {STRICT!r}')
    need = list(dict.fromkeys([STRICT, base, label]))
    absent = [a for a in need if a not in grades.get('accuracy', {})]
    if absent or (base == STRICT and label not in grades.get('main', {})):
        raise InputError(f'the grader report has no accuracy or comparison for {absent or [label]}')
    sets = list(DATASETS) + ['pooled']
    arms = list(dict.fromkeys([STRICT, base] + [a for a in grades['accuracy'] if a != label] + [label]))
    acc = {a: {n: {k: grades['accuracy'][a][n][k] for k in ('passed', 'n', 'accuracy')} for n in sets}
           for a in arms}
    vs = compare_grades(grades, label, base, graded_dir)
    cov = {a: grades['coverage'][a]['pooled']['prompts'] for a in arms if a in grades.get('coverage', {})}
    key = main_key(base)
    out = dict(accuracy=acc)
    out[key], out[key + '_both_completed'] = vs['all'], vs.get('both_completed')
    out.update(coverage=cov, missing=grades.get('missing', []), grader_errors=grades.get('grader_errors'),
               generated=grades.get('generated'))
    if compare:
        out['comparisons'] = {}
        for x, y in compare:
            try:
                c = compare_grades(grades, x, y, graded_dir)
                out['comparisons'][f'{x} / {y}'] = dict(available=True, all=c['all'],
                                                        both_completed=c.get('both_completed'))
            except InputError as exc:
                out['comparisons'][f'{x} / {y}'] = dict(available=False, reason=str(exc))
    return out


# ---------------------------------------------------------------- speed

def speed_pairs(label):
    """(numerator, denominator) of the speed comparisons; the first two are the headline."""
    return ((label, 'hook-strict'), (label, STRICT), (label, 'ar'), (STRICT, 'ar'), ('hook-strict', STRICT))


def tpr_ratio(units, keys, num, den, resamples, seed):
    """Tokens per round (committed / rounds) of num over den, ratio of sums, stratified paired bootstrap."""
    spec = [(num, 'committed'), (num, 'rounds'), (den, 'committed'), (den, 'rounds')]
    s = np.array([[RP.sums(units, keys, a, f) for a, f in spec]])
    ci = RP.bootstrap([RP.columns(units, ks, spec) for ks in RP.by_set(keys).values()], RP.throughput_stat,
                      resamples, seed)
    return dict(ratio=float(RP.throughput_stat(s)[0]), ci=list(ci), prompts=len(keys))


def speed_agreement(records, arms, fullset_dirs):
    """First-turn speed outputs against the full-set outputs of the same input (cap 2048): prefix agreement."""
    out = {}
    for arm in arms:
        if arm not in fullset_dirs:
            continue
        directory, arm_dir = fullset_dirs[arm]
        for name in DATASETS:
            ref = RP.fullset_outputs(directory, arm_dir, name)
            mine = [r for r in records if r['arm'] == arm and r['set'] == name and r['turn'] == 1]
            if not mine or not ref:
                continue
            found = [r for r in mine if r['input_hash'] in ref]
            prefix = sum(r['output_ids'][:min(len(r['output_ids']), len(ref[r['input_hash']]))] ==
                         ref[r['input_hash']][:min(len(r['output_ids']), len(ref[r['input_hash']]))] for r in found)
            out[f'{arm}/{name}'] = dict(calls=len(mine), found=len(found), prefix_agree=prefix,
                                        exact=sum(r['output_ids'] == ref[r['input_hash']] for r in found))
    return out


def speed_part(speed_dir, label=LABEL, fullset_dirs=None, resamples=10000, seed=0, pairs=None):
    """Speed ratios of the pairs (default speed_pairs(label)); a run without ar (ar-passes 0) is accepted."""
    d = resolve(speed_dir)
    for f in ('manifest.json', 'schedule.json', 'records.jsonl'):
        if not (d / f).is_file():
            raise InputError(f'{d / f} does not exist')
    manifest = json.loads((d / 'manifest.json').read_text())
    schedule = json.loads((d / 'schedule.json').read_text())['calls']
    records = RP.read_jsonl(d / 'records.jsonl')
    events = RP.read_jsonl(d / 'events.jsonl') if (d / 'events.jsonl').is_file() else []
    if not records:
        raise InputError(f'no records in {d}')
    arms = RP.manifest_arms(manifest)
    if label not in arms:
        raise InputError(f'{d}: arm {label} is not in the run (arms {list(arms)})')
    units = RP.build_units(records)
    expected = RP.expected_counts(schedule)
    keys = RP.complete_keys(units, expected, arms)
    if not keys:
        raise InputError(f'{d}: no prompt has all DFlash arms in all passes')
    ar_keys = set(RP.complete_keys(units, expected, ('ar',)))
    period = manifest.get('watcher', {}).get('seconds', 12.0)
    samples = sorted((e for e in events if e['kind'] == 'sample'), key=lambda e: e['t'])
    flags = RP.contamination(records, samples, period)
    bad_calls = {k: v for k, v in flags.items() if v}
    bad_prompts = {(k[2], k[3]) for k in bad_calls}
    clean = [k for k in keys if k not in bad_prompts]
    have = set(arms) | ({'ar'} if ar_keys else set())
    wanted, pairs = (pairs or speed_pairs(label)), {}
    for num, den in wanted:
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
        if 'ar' not in (num, den):
            row['tokens_per_round'] = tpr_ratio(units, ks, num, den, resamples, seed)
        if bad_calls:
            all_ks = [k for k in keys if k in ar_keys] if 'ar' in (num, den) else keys
            row['throughput_all_prompts'] = RP.ratio_with_ci(units, all_ks, num, den, 'throughput', resamples, seed)
        pairs[name] = row
    tables = {a: RP.arm_table(units, clean, a, records) for a in arms} if clean else {}
    ar_clean = [k for k in clean if k in ar_keys]
    if ar_clean:
        tables['ar'] = RP.arm_table(units, ar_clean, 'ar', records)
    identity = RP.identity_check(records) if {STRICT, 'hook-strict'} <= set(arms) else None
    t0, t1 = min(r['t_start_unix'] for r in records), max(r['t_end_unix'] for r in records)
    watch = RP.watcher_check(samples, events, t0, t1, period)
    reasons = []
    if bad_calls:
        reasons.append(f'{len(bad_calls)} contaminated timed calls ({len(bad_prompts)} prompts left out)')
    if len(records) < len(schedule):
        reasons.append(f'incomplete run ({len(records)}/{len(schedule)} calls)')
    if identity is not None and identity['equal'] != identity['compared']:
        reasons.append(f'hook-strict differs from strict in {identity["compared"] - identity["equal"]} calls')
    if watch['starts'] and watch['starts_exclusive'] < watch['starts']:
        reasons.append('a start without the exclusive gate')
    seen, total = watch['own_seen_after_load']
    if total and not seen:
        reasons.append('nvidia-smi never listed this process (tenant detection not verified)')
    settings = manifest.get('settings') or {}
    spec = (settings.get('b2_spec') or [])
    out = dict(input_dir=str(d), status='PROVISIONAL' if reasons else 'FINAL', status_reasons=reasons,
                gpu=manifest.get('gpu'), host=manifest.get('host'), passes=settings.get('passes'),
                ar_passes=settings.get('ar_passes'), limit=settings.get('limit'), arms=list(arms), calls=len(records),
                scheduled=len(schedule), complete_prompts=len(keys), clean_prompts=len(clean),
                contaminated_calls=len(bad_calls), contaminated_prompts=len(bad_prompts), start=ist(t0), end=ist(t1),
                hours=(t1 - t0) / 3600, hook_strict_identity=identity, pairs=pairs, arm_tables=tables,
                fullset_agreement=speed_agreement(records, arms, fullset_dirs or {}),
                adapter_identity=[s.get('target_adapter_identity') for s in spec if s.get('name') == label],
                bootstrap=dict(resamples=resamples, seed=seed))
    checkpoints = {s['name']: s['target_checkpoint_identity'] for s in spec if s.get('target_checkpoint_identity')}
    if checkpoints:  # only for a full finetune checkpoint target, so a LoRA report stays as before
        out['checkpoint_identity'] = checkpoints
    return out


# ---------------------------------------------------------------- other parts

def smoke_identity(smoke_dir, base_dir, sizes=None, smoke_arm='base-strict', base_arm=STRICT):
    """Smoke outputs of the pinned target (this chain, smoke_arm) against the 28 Oct outputs of base_arm (same index
    and hash)."""
    d = resolve(smoke_dir) / smoke_arm
    if not d.is_dir():
        return dict(available=False, reason=f'{d} does not exist')
    mine, _ = G.load_arms(resolve(smoke_dir), [smoke_arm], list(DATASETS), allow_partial=True, set_sizes=sizes)
    ref, _ = G.load_arms(resolve(base_dir), [base_arm], list(DATASETS), allow_partial=True, set_sizes=sizes)
    compared = equal = 0
    for n in DATASETS:
        a, b = mine[smoke_arm][n]['records'], ref[base_arm][n]['records']
        for i, r in a.items():
            if i in b and b[i]['input_hash'] == r['input_hash']:
                compared += 1
                equal += r['output_ids'] == b[i]['output_ids']
    return dict(available=True, compared=compared, equal=equal)


def earlier_part(path):
    try:
        e = read_json(path)
        return dict(available=True, file=str(resolve(path)), lossless=e['lossless']['pooled'],
                    strict_accuracy=e['accuracy']['accuracy']['strict']['pooled'])
    except (InputError, KeyError, TypeError) as exc:
        return dict(available=False, file=str(resolve(path)), reason=repr(exc))


def earlier_relaxed(path):
    """The 13 Nov 3090 numbers of the base target with the delta-4 rule and of the drafter-side stack (AUF drafter +
    delta-4), both against strict: throughput (3 passes) and accuracy (full sets)."""
    try:
        e = read_json(path)
        out = dict(available=True, file=str(resolve(path)))
        for arm in ('delta-4', 'auf-delta4'):
            sp = e['speed']['pairs'][f'{arm} / {STRICT}']
            acc = e['accuracy']['vs_strict'][arm]['pooled']
            out[arm] = dict(throughput=sp['throughput']['ratio'], throughput_ci=sp['throughput']['ci'],
                            accuracy_points=acc['diff_points'], accuracy_ci=acc['ci_points'], mcnemar_p=acc['mcnemar_p'])
        return out
    except (InputError, KeyError, TypeError) as exc:
        return dict(available=False, file=str(resolve(path)), reason=repr(exc))


def target_part(target_checkpoint, arm_dirs, speed=None):
    """Identity of a full finetune checkpoint target: what the full-set manifests ({arm: run dir}) and the speed run
    (speed_part output) record. No sha256 is computed here (the check step does that); consistent = every manifest
    records kind full-checkpoint, the given path and the same sha256 as the others."""
    want = str(Path(target_checkpoint).resolve())
    fullset = {}
    for arm, directory in arm_dirs.items():
        p = resolve(directory) / arm / 'manifest.json'
        t = (json.loads(p.read_text()).get('target_override') or {}) if p.is_file() else None
        fullset[arm] = None if t is None else dict(kind=t.get('kind'), path=t.get('path'), sha256=t.get('sha256'))
    speed_ids = dict((speed or {}).get('checkpoint_identity') or {})
    shas = [t['sha256'] for t in fullset.values() if t] + [s.get('sha256') for s in speed_ids.values()]
    problems = [f'{arm}: no manifest' for arm, t in fullset.items() if t is None]
    problems += [f'{arm}: kind {t["kind"]!r}' for arm, t in fullset.items() if t and t['kind'] != FULL_CHECKPOINT]
    problems += [f'{arm}: path {t["path"]!r}' for arm, t in fullset.items() if t and t['path'] != want]
    problems += [f'speed {arm}: path {s.get("path")!r}' for arm, s in speed_ids.items() if s.get('path') != want]
    if shas and any(s != shas[0] for s in shas):
        problems.append('the sha256 values differ')
    if not shas or not shas[0]:
        problems.append('no sha256 recorded')
    return dict(kind=FULL_CHECKPOINT, path=want, fullset=fullset, speed=speed_ids, sha256=shas[0] if shas else None,
                consistent=not problems, problems=problems)


def reference_part(item):
    """One reference line from an earlier summary.json of this script: 'PATH|X/Y[|TEXT[|SX/SY]]'. SX/SY = the name
    of the speed pair when it is not X/Y (the speed run can use other arm names, e.g. delta-4)."""
    parts = str(item).split('|')
    if len(parts) not in (2, 3, 4):
        raise ValueError(f'{item!r} is not of the form PATH|X/Y[|TEXT[|SX/SY]]')
    path, pair, text = parts[0], parts[1], (parts[2] if len(parts) > 2 else '')
    (x_arm, y_arm), = parse_pairs([pair], '/')
    name = f'{x_arm} / {y_arm}'
    speed_name = name
    if len(parts) == 4:
        (sx, sy), = parse_pairs([parts[3]], '/')
        speed_name = f'{sx} / {sy}'
    out = dict(file=str(resolve(path)), pair=name, text=text, speed_pair=speed_name)
    try:
        s = read_json(path)
        if x_arm == s.get('label') and y_arm == s.get('base_arm', STRICT):
            e, acc = s['fullset_efficiency']['all'], s['accuracy_change_points']['pooled']
            eff = dict(tokens_per_round=e['tokens_per_round_ratio'], tokens_per_round_ci=e['tokens_per_round_ci'],
                       rounds=e['rounds_ratio'], rounds_ci=e['rounds_ci'], length=e['length_ratio'],
                       length_ci=e['length_ci'], n=e['n'])
        elif name in (s.get('comparisons') or {}):
            c = s['comparisons'][name]
            eff = {k: c.get(k) for k in ('tokens_per_round', 'tokens_per_round_ci', 'rounds', 'rounds_ci', 'length',
                                         'length_ci', 'n')}
            acc = (c.get('accuracy') or {}).get('pooled')
        else:
            return dict(out, available=False, reason=f'{name} is not the main pair or a comparison of the file')
        sp = ((s.get('speed') or {}).get('pairs') or {}).get(speed_name)
        speed = None if not sp else {k: sp.get(k) for k in ('throughput', 'throughput_ci', 'wall_time', 'wall_time_ci',
                                                             'length')}
        return dict(out, available=True, generated=s.get('generated'), efficiency=eff, accuracy=acc, speed=speed)
    except (InputError, KeyError, TypeError) as exc:
        return dict(out, available=False, reason=repr(exc))


def options_of(a):
    """The new options of an argparse namespace, with their defaults when absent (old callers)."""
    main_items = [c.split(':', 1)[0] for c in getattr(a, 'main_compare', None) or ()]
    main_pairs = list(dict.fromkeys(q for q in parse_pairs(main_items, '/') if q[0] != q[1]))
    compare_args = list(getattr(a, 'main_compare', None) or ()) + list(getattr(a, 'compare', None) or ())
    for item in getattr(a, 'reference', None) or ():
        parts = str(item).split('|')
        if len(parts) not in (2, 3, 4):
            raise ValueError(f'{item!r} is not of the form PATH|X/Y[|TEXT[|SX/SY]]')
        parse_pairs([parts[1]] + parts[3:], '/')
    return dict(rule=getattr(a, 'rule', STRICT), base_arm=getattr(a, 'base_arm', STRICT),
                target_checkpoint=getattr(a, 'target_checkpoint', None) or None,
                extra_rules=dict(parse_pairs(getattr(a, 'extra_rule', None), '=')),
                main_compare=[f'{p} / {q}' for p, q in main_pairs], main_text=getattr(a, 'main_text', '') or '',
                references=list(getattr(a, 'reference', None) or ()),
                reference_text=list(getattr(a, 'reference_text', None) or ()),
                extra=dict(parse_pairs(getattr(a, 'extra_arm', None), '=')),
                compare=list(dict.fromkeys(q for q in parse_pairs([c.split(':', 1)[0] for c in compare_args], '/')
                                           if q[0] != q[1])),
                compare_text={c.split(':', 1)[0].replace('/', ' / ', 1): c.split(':', 1)[1].strip()
                              for c in list(getattr(a, 'compare', None) or ()) + list(getattr(a, 'main_compare', None)
                                                                                      or ()) if ':' in c},
                question=getattr(a, 'question', '') or '',
                speed_pairs=list(dict.fromkeys(q for q in parse_pairs(getattr(a, 'speed_pairs', None), '/')
                                               if q[0] != q[1])) or None,
                speed_alias=dict(parse_pairs(getattr(a, 'speed_alias', None), '=')),
                smoke_arm=getattr(a, 'smoke_arm', 'base-strict'))


def is_extended(o):
    """True when one of the new options is not at its default (then the report has the extra parts)."""
    return bool(o['rule'] != STRICT or o['base_arm'] != STRICT or o['extra'] or o['compare'] or o['speed_pairs']
                or o['speed_alias'] or o['smoke_arm'] != 'base-strict' or o['question'] or o.get('main_compare')
                or o.get('references') or o.get('reference_text'))


def build(a):
    label, o = a.label, options_of(a)
    ext, base, rule = is_extended(o), o['base_arm'], o['rule']
    title = (f'Finetuned target on the RTX 3090: {label} against the pinned target (strict DFlash)' if not ext else
             f'Finetuned target on the RTX 3090: {label} against {base} (rule {rule})')
    ckpt = o['target_checkpoint']
    report = dict(generated=ist(), title=title, label=label, adapter=None if ckpt else a.adapter,
                  inputs=dict(fullset_dir=str(resolve(a.fullset_dir)), base_fullset_dir=str(resolve(a.base_fullset_dir)),
                              grades_json=str(optional(a.grades_json)), speed_dir=str(optional(a.speed_dir)),
                              adapter_check=str(optional(a.adapter_check)), smoke_dir=str(optional(a.smoke_dir))))
    if ckpt:  # a full finetune checkpoint: no adapter and no adapter check
        report['target_checkpoint'] = str(Path(ckpt).resolve())
        del report['inputs']['adapter_check']
        report['inputs']['target_checkpoint'] = report['target_checkpoint']
    if ext:
        report.update(extended=True, rule=rule, base_arm=base, question=o['question'],
                      extra_arms={k: str(resolve(v)) for k, v in o['extra'].items()})
        report['inputs'].update({f'extra arm {k}': str(resolve(v) / k) for k, v in o['extra'].items()})
        report['inputs']['earlier'] = str(resolve(a.earlier))
        if o['main_compare']:
            report.update(main_comparisons=o['main_compare'], main_text=o['main_text'])
        if o['references'] or o['reference_text']:
            report['references'] = [reference_part(r) for r in o['references']]
            report['reference_text'] = o['reference_text']
            report['inputs'].update({f'reference {i + 1}': r['file'] for i, r in enumerate(report['references'])})
    try:
        loaded, missing = load_fullsets(a.fullset_dir, a.base_fullset_dir, label, base_arm=base, extra=o['extra'])
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    report['fullset_missing'] = missing
    if base in loaded and label in loaded:
        report['efficiency'] = efficiency(loaded[base], loaded[label])
        report['identical_outputs'] = identical(loaded[base], loaded[label])
    report['lengths'] = {arm: lengths(recs) for arm, recs in loaded.items()}
    need = list(dict.fromkeys(base_arms_of(base) + list(o['extra']) + [label]))
    report['fullset_complete'] = (not missing and all(len(loaded.get(arm, {}).get(n, {})) == SET_SIZES[n]
                                                      for arm in need for n in DATASETS))
    if ext:
        comps = {}
        for x_arm, y_arm in o['compare']:
            name = f'{x_arm} / {y_arm}'
            if x_arm in loaded and y_arm in loaded:
                comps[name] = dict(num=x_arm, den=y_arm, available=True, text=o['compare_text'].get(name, ''),
                                   efficiency=efficiency(loaded[y_arm], loaded[x_arm], ('all', 'similar_length')),
                                   identical_outputs=identical(loaded[y_arm], loaded[x_arm])['pooled'])
            else:
                comps[name] = dict(num=x_arm, den=y_arm, available=False, reason='full-set arm not loaded',
                                   text=o['compare_text'].get(name, ''))
        report['comparisons'] = comps
        adm = dict(share={arm: admission_share(recs) for arm, recs in loaded.items()}, pairs={})
        for x_arm, y_arm in [(label, base)] + list(o['compare']):
            if x_arm in loaded and y_arm in loaded and adm['share'][x_arm]['pooled']['admissions']:
                adm['pairs'][f'{x_arm} / {y_arm}'] = admission_compare(loaded[x_arm], loaded[y_arm], a.resamples)
        report['admission'] = adm
        report['earlier_relaxed'] = earlier_relaxed(a.earlier)
    if optional(a.grades_json):
        if ext:
            report['accuracy'] = accuracy_part(read_json(a.grades_json), label, base, o['compare'],
                                               grades_dir(a.grades_json))
        else:
            report['accuracy'] = accuracy_part(read_json(a.grades_json), label)
    if optional(a.speed_dir):
        dirs = {STRICT: (resolve(a.base_fullset_dir), STRICT), 'hook-strict': (resolve(a.base_fullset_dir), STRICT),
                label: (resolve(a.fullset_dir), label)}
        if ext:
            where = {arm: (resolve(a.base_fullset_dir), arm) for arm in base_arms_of(base)}
            where.update({k: (resolve(v), k) for k, v in o['extra'].items()})
            where[label] = (resolve(a.fullset_dir), label)
            for arm, loc in where.items():
                dirs.setdefault(arm, loc)
            for speed_arm, full_arm in o['speed_alias'].items():
                if full_arm in where:
                    dirs[speed_arm] = where[full_arm]
        report['speed'] = speed_part(a.speed_dir, label, dirs, a.resamples, pairs=o['speed_pairs'])
    if ckpt:
        report['adapter_check'] = dict(available=False, reason='full finetune checkpoint: no adapter')
        report['target_identity'] = target_part(ckpt, {label: a.fullset_dir, **o['extra']}, report.get('speed'))
    else:
        check = optional(a.adapter_check)
        report['adapter_check'] = ({k: v for k, v in read_json(check).items() if k != 'modules'}
                                   if check and check.is_file() else dict(available=False, file=str(check)))
    report['smoke_identity'] = (smoke_identity(a.smoke_dir, a.base_fullset_dir, smoke_arm=o['smoke_arm'],
                                               base_arm=base) if optional(a.smoke_dir)
                                else dict(available=False, reason='no smoke dir'))
    report['earlier'] = earlier_part(a.earlier)
    return report


# ---------------------------------------------------------------- text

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


def direction(ci, better_above=True, what='change'):
    """Plain words for a ratio interval: above 1, below 1, or no clear change."""
    if not ci or ci[0] is None:
        return 'no interval'
    if ci[0] > 1:
        return f'clear {what} up' if better_above else f'clear {what} up (worse)'
    if ci[1] < 1:
        return f'clear {what} down' if not better_above else f'clear {what} down (worse)'
    return 'no clear change (the interval includes x1.000)'


def pval(v):
    return '-' if v is None else f'{v:.3g}'


def base_of(report):
    """The arm that the label is compared with (strict in the strict report)."""
    return report.get('base_arm', STRICT)


def acc_main(acc, report):
    return acc[main_key(base_of(report))]


def acc_main_both(acc, report):
    return acc.get(main_key(base_of(report)) + '_both_completed')


def speed_headline_keys(report):
    sp = report.get('speed') or {}
    if report.get('extended'):
        return list(sp.get('pairs', {}))[:3]
    label = report['label']
    return [f'{label} / hook-strict', f'{label} / {STRICT}']


def per_set_accuracy(cells):
    """'  - Per set: gsm8k -1.00 [..] (p ..); ...' of paired accuracy cells."""
    return ('  - Accuracy per set: ' + '; '.join(
        f'{n} {pts(cells[n]["diff_points"])} {pts_ci(cells[n]["ci_points"])} (p {pval(cells[n]["mcnemar_p"])}, '
        f'{cells[n]["n"]} prompts)' for n in DATASETS if n in cells and cells[n]['n']) + '.')


def sub_heading(out, title):
    """A sub-heading in the headline (only in a report with --main-compare)."""
    out += ([''] if out else []) + [f'### {title}', '']


def drafter_only_line(report, x_arm, y_arm):
    adm = (report.get('admission') or {}).get('pairs', {}).get(f'{x_arm} / {y_arm}')
    if adm and adm['n'] and adm['share_x'] is not None:
        return [f'- **Drafter-only tokens {pct(adm["share_x"])} of output tokens** for {x_arm} against '
                f'{pct(adm["share_y"])} for {y_arm} (ratio {x(adm["ratio"])} {ci_text(adm["ci"])}, '
                f'{adm["n"]} paired prompts). A drafter-only token is a draft token that the rule accepts '
                'although it is not the first choice of the target.']
    return []


def main_compare_lines(report, name):
    """The full headline block of a --main-compare comparison: accuracy (pooled and per set), tokens per round,
    rounds split, length, length-matched subset."""
    c = (report.get('comparisons') or {}).get(name)
    if not c or not c['available']:
        return [f'- {name}: not available ({(c or {}).get("reason", "not loaded")}).']
    x_arm, y_arm = c['num'], c['den']
    a = (((report.get('accuracy') or {}).get('comparisons') or {}).get(name)) or {}
    out = []
    if a.get('available'):
        p = a['all']['pooled']
        out += [f'- **Accuracy {pts(p["diff_points"])} points** {pts_ci(p["ci_points"])} for {x_arm} against {y_arm}: '
                f'{pct(p["arm_accuracy"])} against {pct(p["reference_accuracy"])} on the same {p["n"]} paired '
                f'prompts; {p["arm_only"]} pass only with {x_arm}, {p["reference_only"]} only with {y_arm}, McNemar '
                f'p = {pval(p["mcnemar_p"])}.', per_set_accuracy(a['all'])]
    else:
        out.append(f'- Accuracy {x_arm} against {y_arm}: not available ({a.get("reason", "no grades")}).')
    e = c['efficiency']['all']['pooled']
    if e['n']:
        out += [f'- **Tokens per round {x(e["tokens_per_round_ratio"])}** {ci_text(e["tokens_per_round_ci"])}: '
                f'{x_arm} {e["tokens_per_round"]:.3f} against {y_arm} {e["tokens_per_round_strict"]:.3f} accepted '
                f'tokens per verifier round, {e["n"]} paired prompts. '
                f'{direction(e["tokens_per_round_ci"], what="acceptance").capitalize()}.',
                f'- **Verifier rounds {x(e["rounds_ratio"])}** {ci_text(e["rounds_ci"])} = answer length '
                f'{x(e["committed_ratio"])} (committed tokens) x acceptance {x(e["acceptance_factor"])} '
                f'(1 / tokens-per-round ratio). Output length ratio {x(e["length_ratio"])} {ci_text(e["length_ci"])}.']
    else:
        out.append('- No paired prompts for tokens per round.')
    sl = c['efficiency'].get('similar_length', {}).get('pooled')
    if sl and sl['n']:
        out.append(f'- Length-matched prompts (both completed, length within {100 * SIMILAR_LENGTH:.0f} %, '
                   f'{sl["n"]} prompts): tokens per round {x(sl["tokens_per_round_ratio"])} '
                   f'{ci_text(sl["tokens_per_round_ci"])}, rounds {x(sl["rounds_ratio"])} {ci_text(sl["rounds_ci"])}.')
    io = c.get('identical_outputs')
    if io:
        out.append(f'- Identical outputs: {io["identical"]} of {io["paired"]} prompts.')
    return out + drafter_only_line(report, x_arm, y_arm)


def reference_lines(report):
    out = [f'- {t}' for t in report.get('reference_text') or []]
    for r in report.get('references') or []:
        head = f'- {r["text"] or r["pair"]}'
        if not r.get('available'):
            out.append(f'{head}: not available (`{r["file"]}`: {r.get("reason")}).')
            continue
        acc, e, sp = r.get('accuracy'), r['efficiency'], r.get('speed')
        parts = []
        if sp and sp.get('throughput') is not None:
            parts.append(f'throughput **{x(sp["throughput"])}** {ci_text(sp.get("throughput_ci"))}, wall time '
                         f'{x(sp.get("wall_time"))}'
                         + (f' (speed pair {r["speed_pair"]})' if r.get('speed_pair', r['pair']) != r['pair'] else ''))
        if acc:
            parts.append(f'accuracy **{pts(acc["diff"])} points** {pts_ci(acc["ci"])} (McNemar p = '
                         f'{pval(acc["mcnemar_p"])})')
        parts.append(f'tokens per round {x(e["tokens_per_round"])} {ci_text(e["tokens_per_round_ci"])}, rounds '
                     f'{x(e["rounds"])}, length {x(e["length"])}')
        out.append(f'{head}: ' + '; '.join(parts) + f' (pair {r["pair"]}; `{Path(r["file"]).parent.name}/'
                   f'{Path(r["file"]).name}`, written {r.get("generated")}).')
    return out


def headline(report):
    label, out = report['label'], []
    base, ext = base_of(report), report.get('extended')
    mains = report.get('main_comparisons') or []
    acc = report.get('accuracy')
    if mains:
        sub_heading(out, f'{label} / {base}' + (f': {report["main_text"]}' if report.get('main_text') else ''))
    if ext and acc:
        # Number first: the accuracy change against the base arm opens the extended headline.
        p = acc_main(acc, report)['pooled']
        out.append(f'- **Accuracy {pts(p["diff_points"])} points** {pts_ci(p["ci_points"])} for {label} against '
                   f'{base}: {pct(p["arm_accuracy"])} against {pct(p["reference_accuracy"])} on the same {p["n"]} '
                   f'paired prompts; {p["arm_only"]} pass only with {label}, {p["reference_only"]} only with {base}, '
                   f'McNemar p = {pval(p["mcnemar_p"])}.')
        if mains:
            out.append(per_set_accuracy(acc_main(acc, report)))
    eff = (report.get('efficiency') or {}).get('all', {}).get('pooled')
    if eff and eff['n']:
        out.append(f'- **Tokens per round {x(eff["tokens_per_round_ratio"])}** {ci_text(eff["tokens_per_round_ci"])}: '
                   f'{label} {eff["tokens_per_round"]:.3f} against {base} {eff["tokens_per_round_strict"]:.3f} accepted '
                   f'tokens per verifier round, full sets, {eff["n"]} paired prompts. '
                   f'{direction(eff["tokens_per_round_ci"], what="acceptance").capitalize()}.')
        out.append(f'- **Verifier rounds {x(eff["rounds_ratio"])}** {ci_text(eff["rounds_ci"])} = answer length '
                   f'{x(eff["committed_ratio"])} (committed tokens) x acceptance {x(eff["acceptance_factor"])} '
                   f'(1 / tokens-per-round ratio). Output length ratio {x(eff["length_ratio"])} '
                   f'{ci_text(eff["length_ci"])}.')
        if ext:
            sl = (report.get('efficiency') or {}).get('similar_length', {}).get('pooled')
            if sl and sl['n']:
                out.append(f'- Length-matched prompts (both completed, length within {100 * SIMILAR_LENGTH:.0f} %, '
                           f'{sl["n"]} prompts): tokens per round {x(sl["tokens_per_round_ratio"])} '
                           f'{ci_text(sl["tokens_per_round_ci"])}, rounds {x(sl["rounds_ratio"])} '
                           f'{ci_text(sl["rounds_ci"])}.')
        ident = (report.get('efficiency') or {}).get('identical_outputs', {}).get('pooled')
        io = report.get('identical_outputs', {}).get('pooled')
        if ident and io and not ident['n']:
            out.append(f'- Identical outputs: 0 of {io["paired"]} prompts (no tokens-per-round value on this subset).')
        elif ident and io:
            out.append(f'- Identical outputs: {io["identical"]} of {io["paired"]} prompts. On these prompts (same text, '
                       f'so length cannot change) tokens per round {x(ident["tokens_per_round_ratio"])} '
                       f'{ci_text(ident["tokens_per_round_ci"])}.')
    if mains:
        out += drafter_only_line(report, label, base)
        for name in mains:
            c = (report.get('comparisons') or {}).get(name) or {}
            sub_heading(out, name + (f': {c["text"]}' if c.get('text') else ''))
            out += main_compare_lines(report, name)
        if any(n not in mains for n in report.get('comparisons') or {}):
            sub_heading(out, 'Other comparisons')
    if ext:
        for name, c in (report.get('comparisons') or {}).items():
            if name in mains:
                continue
            if not c['available']:
                out.append(f'- {name}' + (f' ({c["text"]})' if c.get('text') else '') + f': not available ({c["reason"]}).')
                continue
            e = c['efficiency']['all']['pooled']
            a = ((acc or {}).get('comparisons') or {}).get(name) or {}
            text = f'- **{name}**' + (f' ({c["text"]})' if c.get('text') else '') + ': '
            if a.get('available'):
                p = a['all']['pooled']
                text += (f'accuracy **{pts(p["diff_points"])} points** {pts_ci(p["ci_points"])} (McNemar p = '
                         f'{pval(p["mcnemar_p"])}, {p["n"]} prompts); ')
            if e['n']:
                text += (f'tokens per round {x(e["tokens_per_round_ratio"])} {ci_text(e["tokens_per_round_ci"])}; rounds '
                         f'{x(e["rounds_ratio"])} {ci_text(e["rounds_ci"])}; length {x(e["length_ratio"])} '
                         f'{ci_text(e["length_ci"])}.')
            else:
                text += 'no paired prompts.'
            out.append(text)
        if not mains:
            out += drafter_only_line(report, label, base)
    sp = report.get('speed')
    if mains:
        sub_heading(out, 'Speed (exclusive window, 3090)')
        if not sp:
            out.append('- Not in this report (no speed run yet).')
    if sp:
        for key in speed_headline_keys(report):
            p = sp['pairs'].get(key)
            if p and p['available'] and ext:
                t, w, ln = p['throughput'], p['wall_time'], p['length']
                out.append(f'- **Throughput {x(t["ratio"])}** {ci_text(t["ci"])} for {key}; wall time {x(w["ratio"])} '
                           f'{ci_text(w["ci"])} (below 1 = less time); output length {x(ln["ratio"])} '
                           f'{ci_text(ln["ci"])}; {p["prompts"]} uncontaminated prompts, passes: {sp["passes"]}, '
                           f'status {sp["status"]}.')
            elif p and p['available']:
                t, w = p['throughput'], p['wall_time']
                out.append(f'- **Throughput {x(t["ratio"])}** {ci_text(t["ci"])} for {key} (wall time {x(w["ratio"])} '
                           f'{ci_text(w["ci"])}, length {x(p["length"]["ratio"])}; {p["prompts"]} uncontaminated '
                           f'prompts, passes: {sp["passes"]}, status {sp["status"]}).')
            elif p:
                out.append(f'- Throughput {key}: not measured ({p["reason"]}).')
    if acc and not ext:
        p = acc_main(acc, report)['pooled']
        out.append(f'- **Accuracy {pts(p["diff_points"])} points** {pts_ci(p["ci_points"])}: {label} '
                   f'{pct(p["arm_accuracy"])} against {base} {pct(p["reference_accuracy"])} on the same '
                   f'{p["n"]} paired prompts; '
                   f'{p["arm_only"]} pass only with {label}, {p["reference_only"]} only with {base}, McNemar p = '
                   f'{pval(p["mcnemar_p"])}.')
    er = report.get('earlier_relaxed')
    if mains and (report.get('references') or report.get('reference_text') or (er and er.get('available'))):
        sub_heading(out, 'Reference results (earlier runs)')
    if ext and er and er.get('available'):
        d, s = er['delta-4'], er['auf-delta4']
        out.append(f'- Earlier on this GPU (13 Nov, pinned target, `{Path(er["file"]).name}`): delta-4 / strict '
                   f'throughput {x(d["throughput"])} {ci_text(d["throughput_ci"])}, accuracy '
                   f'{pts(d["accuracy_points"])} points {pts_ci(d["accuracy_ci"])} (the 28 Oct 3-pass run gave x1.098); '
                   f'AUF drafter + delta-4 / strict throughput {x(s["throughput"])} {ci_text(s["throughput_ci"])}, '
                   f'accuracy {pts(s["accuracy_points"])} points {pts_ci(s["accuracy_ci"])}.')
    if ext:
        out += reference_lines(report)
    return out


def eff_row(name, c):
    return (f'| {name} | {c["n"]} | {x(c["tokens_per_round_ratio"])} {ci_text(c["tokens_per_round_ci"])} | '
            f'{x(c["rounds_ratio"])} {ci_text(c["rounds_ci"])} | {x(c["length_ratio"])} {ci_text(c["length_ci"])} | '
            f'{x(c["committed_ratio"])} | {x(c["acceptance_factor"])} |')


RULE_TEXT = {STRICT: 'strict (lossless: the output is the greedy output of the target that is used)',
             'delta-4-k1-m2-ledger': 'delta-4-k1-m2-ledger (relaxed, not lossless: at the first mismatch of a block, '
                                     'the draft token is accepted although it is not the target argmax when the '
                                     'target log-probability gap is at most 4 nats, at least 1 later draft token '
                                     'matches the target, fewer than 2 such tokens are in the block, and the '
                                     'per-request budget (2 + 2.8 per 100 tokens) has room)'}


def comparison_section(report):
    """Extended report: the other full-set comparisons (accuracy, tokens per round, rounds, length)."""
    comps = report.get('comparisons') or {}
    if not comps:
        return []
    acc = (report.get('accuracy') or {}).get('comparisons') or {}
    sets = list(DATASETS) + ['pooled']
    out = ['## 1b. Other comparisons (full sets, cap 2048)', '',
           'X / Y: accuracy change in points (X - Y; paired; 95 % CI = paired bootstrap; p = exact McNemar); '
           'tokens per round, rounds and length are ratios of sums (X over Y) with the paired bootstrap of section 1.',
           '', '| Comparison | Prompts | Accuracy change [95 % CI] | McNemar p | Tokens/round [95 % CI] | '
           'Rounds [95 % CI] | Length [95 % CI] | Identical outputs |', '|---|---:|---|---:|---|---|---|---:|']
    for name, c in comps.items():
        if not c['available']:
            out.append(f'| {name} | - | - ({c["reason"]}) | - | - | - | - | - |')
            continue
        e, a = c['efficiency']['all']['pooled'], acc.get(name) or {}
        p = a['all']['pooled'] if a.get('available') else None
        out.append(f'| {name} | {e["n"]} | ' + (f'{pts(p["diff_points"])} {pts_ci(p["ci_points"])} | '
                                                f'{pval(p["mcnemar_p"])}' if p else '- | -')
                   + f' | {x(e["tokens_per_round_ratio"])} {ci_text(e["tokens_per_round_ci"])} | '
                   f'{x(e["rounds_ratio"])} {ci_text(e["rounds_ci"])} | {x(e["length_ratio"])} {ci_text(e["length_ci"])} | '
                   f'{c["identical_outputs"]["identical"]}/{c["identical_outputs"]["paired"]} |')
    out += ['', 'Accuracy change per set (points [95 % CI], McNemar p):', '',
            '| Comparison | ' + ' | '.join(sets) + ' |', '|---|' + '---|' * len(sets)]
    for name, a in acc.items():
        if not a.get('available'):
            out.append(f'| {name} | ' + ' | '.join('-' for _ in sets) + ' |')
            continue
        out.append(f'| {name} | ' + ' | '.join('-' if not a['all'][n]['n'] else
                                               f'{pts(a["all"][n]["diff_points"])} {pts_ci(a["all"][n]["ci_points"])}, '
                                               f'p {pval(a["all"][n]["mcnemar_p"])}' for n in sets) + ' |')
    out += ['', 'Tokens per round per set (ratio [95 % CI]); length-matched = both completed, length within '
            f'{100 * SIMILAR_LENGTH:.0f} %:', '', '| Comparison | ' + ' | '.join(sets) + ' | length-matched pooled |',
            '|---|' + '---|' * (len(sets) + 1)]
    for name, c in comps.items():
        if c['available']:
            e = c['efficiency']
            sl = e['similar_length']['pooled']
            out.append(f'| {name} | ' + ' | '.join(f'{x(e["all"][n]["tokens_per_round_ratio"])} '
                                                   f'{ci_text(e["all"][n]["tokens_per_round_ci"])}' for n in sets)
                       + f' | {x(sl["tokens_per_round_ratio"])} {ci_text(sl["tokens_per_round_ci"])} ({sl["n"]}) |')
    return out + ['']


def admission_section(report):
    adm = report.get('admission')
    if not adm:
        return []
    sets = list(DATASETS) + ['pooled']
    out = ['## 1c. Drafter-only tokens (admission share, full sets)', '',
           'A drafter-only token is a draft token that the relaxed rule accepts although it is not the target argmax '
           '(one admission = one such token; `admission.admissions` of each record). Share = drafter-only tokens / '
           'output tokens, ratio of sums over all prompts of the arm. The strict rule has no admissions.', '',
           '| Arm | ' + ' | '.join(sets) + ' | per 100 committed tokens (pooled) |', '|---|' + '---:|' * (len(sets) + 1)]
    for arm, cells in adm['share'].items():
        p100 = cells['pooled']['per_100_committed']
        out.append(f'| {arm} | ' + ' | '.join(pct(cells[n]['share']) for n in sets)
                   + ' | ' + ('-' if p100 is None else f'{p100:.2f}') + ' |')
    if adm['pairs']:
        out += ['', 'Paired prompts (same input), share of X over share of Y; 95 % CI = paired bootstrap over prompts, '
                'stratified by set:', '', '| X / Y | Prompts | Share X | Share Y | Ratio [95 % CI] |',
                '|---|---:|---:|---:|---|']
        for name, c in adm['pairs'].items():
            out.append(f'| {name} | {c["n"]} | {pct(c["share_x"])} | {pct(c["share_y"])} | '
                       + ('- (Y has no admission)' if c['ratio'] is None else f'{x(c["ratio"])} {ci_text(c["ci"])}') + ' |')
    return out + ['']


def render(report):
    label, base, ext = report['label'], base_of(report), report.get('extended')
    rule_text = RULE_TEXT.get(report.get('rule', STRICT), report.get('rule', STRICT))
    out = [f'# {report["title"]}', '', f'Written {report["generated"]} by `scripts/target_eval_3090_report.py`.', '']
    ckpt = report.get('target_checkpoint')
    target_text = (f'Target: full finetune checkpoint `{ckpt}` (all weights of the checkpoint; no adapter)' if ckpt
                   else f'Adapter: `{report["adapter"]}`')
    if ext:
        out += [f'{target_text}. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule of '
                f'{label}: {rule_text}. Base arm: {base} (pinned target, 28 Oct 3090 full sets).', '']
    else:
        out += [f'{target_text}. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule: strict '
                '(lossless: the output is the greedy output of the target that is used).', '']
    if ext and report.get('question'):
        out += [f'Question: {report["question"]}', '']
    out += ['## Headline', ''] + headline(report) + ['']
    if not report.get('fullset_complete'):
        out += ['**The full sets are not complete.** The numbers use only the prompts that exist: '
                + (', '.join(report['fullset_missing']) or 'some sets are short') + '.', '']
    sp = report.get('speed')
    if sp and sp['status'] != 'FINAL':
        out += [f'**Speed status {sp["status"]}:** ' + '; '.join(sp['status_reasons']) + '.', '']

    eff = report.get('efficiency')
    if eff:
        names = dict(all='all paired prompts', both_completed='both outputs completed (no cap hit)',
                     similar_length=f'both completed, length within {100 * SIMILAR_LENGTH:.0f} %',
                     identical_outputs='identical outputs')
        out += ['## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)', '',
                f'Ratios are {label} over {base}, ratio of sums over paired prompts; 95 % interval = paired bootstrap '
                'over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). '
                'The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor '
                '(1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per '
                'round. The subsets remove the length effect step by step; on identical outputs the text is the same, '
                'so only the agreement of target and drafter changes.', '',
                '| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio '
                '[95 % CI] | Committed ratio | Acceptance factor |', '|---|---:|---|---|---|---:|---:|']
        for sub, cells in eff.items():
            out.append(eff_row(names.get(sub, sub), cells['pooled']))
        out += ['', 'All paired prompts, per set:', '',
                '| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | '
                'Committed ratio | Acceptance factor |', '|---|---:|---|---|---|---:|---:|']
        for n in list(DATASETS) + ['pooled']:
            out.append(eff_row(n, eff['all'][n]))
        out += ['', ('Output length per arm (all prompts of each arm; the strict arm always has 2240):' if not ext else
                     'Output length per arm (all prompts of each arm):'), '',
                '| Arm | ' + ' | '.join(f'{n} mean tokens (cap hits)' for n in list(DATASETS) + ['pooled']) + ' |',
                '|---|' + '---:|' * (len(DATASETS) + 1)]
        for arm, cells in report['lengths'].items():
            out.append(f'| {arm} | ' + ' | '.join('-' if cells[n]['mean_output_tokens'] is None else
                                                  f'{cells[n]["mean_output_tokens"]:.1f} ({cells[n]["cap_hits"]})'
                                                  for n in list(DATASETS) + ['pooled']) + ' |')
        io = report.get('identical_outputs')
        if io:
            out += ['', 'Identical outputs per set: ' + ', '.join(f'{n} {io[n]["identical"]}/{io[n]["paired"]}'
                                                                 for n in list(DATASETS) + ['pooled']) + '.']
        out += ['']
    if ext:
        out += comparison_section(report) + admission_section(report)

    acc = report.get('accuracy')
    if acc:
        sets = list(DATASETS) + ['pooled']
        out += ['## 2. Accuracy (full sets, 2240 prompts, cap 2048)', '',
                f'Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\\boxed{{}}`; code: bwrap sandbox), written '
                f'{ist_only(acc["generated"])}. Grader errors: {acc["grader_errors"]}. Prompts: '
                + ', '.join(f'{k} {v}' for k, v in acc['coverage'].items()) + '.', '',
                '| Arm | ' + ' | '.join(sets) + ' |', '|---|' + '---:|' * len(sets)]
        for arm, cells in acc['accuracy'].items():
            out.append(f'| {arm} | ' + ' | '.join(f'{pct(cells[n]["accuracy"])} ({cells[n]["passed"]}/{cells[n]["n"]})'
                                                  for n in sets) + ' |')
        only = ('| Pass only finetuned | Pass only strict |' if not ext else f'| Pass only {label} | Pass only {base} |')
        out += ['', f'{label} - {base} in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled '
                'row, 10,000 resamples, seed 0; p = exact McNemar):', '',
                '| Set | Prompts | Change [95 % CI] ' + only + ' McNemar p |',
                '|---|---:|---|---:|---:|---:|']
        for n in sets:
            c = acc_main(acc, report)[n]
            out.append(f'| {n} | {c["n"]} | {pts(c["diff_points"])} {pts_ci(c["ci_points"])} | {c["arm_only"]} | '
                       f'{c["reference_only"]} | {pval(c["mcnemar_p"])} |')
        bc = (acc_main_both(acc, report) or {}).get('pooled')
        if bc:
            out.append(f'\nOnly prompts where both outputs completed: {pts(bc["diff_points"])} points '
                       f'{pts_ci(bc["ci_points"])} ({bc["n"]} prompts).')
        out += ['']

    if sp:
        has_ar = bool(sp.get('ar_passes')) or 'ar' in (sp.get('arm_tables') or {})
        out += ['## 3. Speed (exclusive window)', '',
                f'- Run: {sp["start"]} to {sp["end"]} ({sp["hours"]:.2f} h), {sp["gpu"]}, host {sp["host"]}. DFlash '
                f'arms: {", ".join(sp["arms"])}. Passes: {sp["passes"]} (ar: {sp["ar_passes"]}). Limit: {sp["limit"]}.',
                f'- Calls: {sp["calls"]} of {sp["scheduled"]}. Contaminated calls: {sp["contaminated_calls"]} '
                f'({sp["contaminated_prompts"]} prompts). Prompts used: {sp["clean_prompts"]} of {sp["complete_prompts"]}.',
                '- hook-strict identity: ' + (f'{sp["hook_strict_identity"]["equal"]} of '
                                              f'{sp["hook_strict_identity"]["compared"]} calls equal strict.'
                                              if sp['hook_strict_identity'] else 'not measured.')]
        if not ext:
            out += [f'- {label} runs through the admission hook with the strict config (the hook-strict path), so '
                    f'{label} / hook-strict has no hook overhead; {label} / strict is the ratio against the official decoder.',
                    '- ar is the pinned target (block size 1). The '
                    + ('full finetune checkpoint' if ckpt else 'merged LoRA') + ' has the same shapes and the same work '
                    'per token, so its AR speed per token is the same; this run does not time an AR pass of the '
                    'finetuned target.']
        else:
            out += [f'- {label} and the other rule arms run through the admission hook (hook-strict = the hook with the '
                    'strict config). A ratio against strict includes the hook overhead; hook-strict / strict measures it.',
                    '- Throughput = output tokens / wall time. When the answers get longer, the throughput can go up '
                    'while each prompt takes more time; read the wall-time and length ratios next to it.']
            if not has_ar:
                out.append('- This run has no ar arm (ar passes 0): all ratios are between DFlash arms.')
        out += ['- Method: per prompt, the median over passes; ratio of sums; 95 % interval = paired bootstrap over '
                f'prompts, stratified by set ({sp["bootstrap"]["resamples"]:,} resamples, seed {sp["bootstrap"]["seed"]}).',
                '', '| Comparison | Throughput [95 % CI] | Wall time [95 % CI] | Length | Tokens/round [95 % CI] | Prompts |',
                '|---|---|---|---:|---|---:|']
        for name, p in sp['pairs'].items():
            if not p['available']:
                out.append(f'| {name} | - ({p["reason"]}) | - | - | - | - |')
                continue
            tpr = p.get('tokens_per_round')
            length = (x(p['length']['ratio']) if not ext else f'{x(p["length"]["ratio"])} {ci_text(p["length"]["ci"])}')
            out.append(f'| {name} | {x(p["throughput"]["ratio"])} {ci_text(p["throughput"]["ci"])} | '
                       f'{x(p["wall_time"]["ratio"])} {ci_text(p["wall_time"]["ci"])} | {length} | '
                       + ('-' if tpr is None else f'{x(tpr["ratio"])} {ci_text(tpr["ci"])}') + f' | {p["prompts"]} |')
        avail = [(n, p) for n, p in sp['pairs'].items() if p['available']]
        if avail:
            sets = [s for s in SPEED_SETS if any(s in p['throughput']['per_set'] for _, p in avail)]
            kinds = [('throughput', 'Throughput')] + ([('wall_time', 'Wall time'), ('length', 'Output length')]
                                                      if ext else [])
            for kind, title in kinds:
                out += ['', f'{title} ratio per set:', '', '| Comparison | ' + ' | '.join(sets) + ' |',
                        '|---|' + '---|' * len(sets)]
                for n, p in avail:
                    cells = [p[kind]['per_set'].get(s) for s in sets]
                    out.append(f'| {n} | ' + ' | '.join('-' if c is None else f'{x(c["ratio"])} {ci_text(c["ci"])}'
                                                        for c in cells) + ' |')
        if sp['arm_tables']:
            if ext:
                out += ['', '| Arm | tok/s | tokens/round | ms/round | tokens | seconds | admissions / 100 tokens |',
                        '|---|---:|---:|---:|---:|---:|---:|']
            else:
                out += ['', '| Arm | tok/s | tokens/round | ms/round | tokens | seconds |', '|---|---:|---:|---:|---:|---:|']
            for arm, t in sp['arm_tables'].items():
                row = (f'| {arm} | {t["tokens_per_second"]:.1f} | {t["tokens_per_round"]:.3f} | '
                       f'{t["ms_per_round"]:.1f} | {t["tokens"]:,.0f} | {t["seconds"]:.1f} |')
                if ext:
                    a100 = t.get('admissions_per_100')
                    row += f' {"-" if a100 is None else f"{a100:.2f}"} |'
                out.append(row)
        if sp.get('fullset_agreement'):
            out += ['', 'Speed outputs against the full-set outputs of the same prompts (first turn, first min(len) '
                    'tokens): ' + '; '.join(f'{k} {v["prefix_agree"]}/{v["found"]}'
                                            for k, v in sp['fullset_agreement'].items()) + '.']
        out += ['']

    out += ['## 4. Checks', '']
    ac = report['adapter_check']
    ti = report.get('target_identity')
    if ckpt:
        if ti:
            arms = [a for a, t in ti['fullset'].items() if t]
            out.append(f'- Full finetune checkpoint identity: {"GOOD" if ti["consistent"] else "NOT GOOD"}. The '
                       f'manifests of {", ".join(arms) or "no arm"} record kind {FULL_CHECKPOINT}, path `{ti["path"]}` '
                       f'and sha256 {short_sha(ti["sha256"])}'
                       + (f'; the speed run records the same for {", ".join(ti["speed"])}' if ti['speed'] and
                          ti['consistent'] else '')
                       + ('' if ti['consistent'] else '; problems: ' + '; '.join(ti['problems']))
                       + '. The `check --target-checkpoint` step computes the sha256 of the checkpoint files again and '
                       'compares them with the manifests. No adapter, so no adapter merge check.')
    elif ac.get('available') is False:
        out.append(f'- Adapter merge check: not found (`{ac.get("file")}`).')
    else:
        out.append(f'- Adapter merge check ({ac.get("time")}): {"GOOD" if ac.get("ok") else "NOT GOOD"}. '
                   f'{ac.get("lora_modules")} LoRA modules, {ac.get("lora_parameters"):,} LoRA parameters, layers '
                   f'{ac.get("layers_changed")}, {ac.get("weights_changed")} of {ac.get("weights_compared")} weights '
                   f'changed, min cosine to B @ A x scale {ac.get("min_cosine"):.4f}, mean relative change '
                   f'{ac.get("mean_relative_change"):.3e}, sha256 `{str(ac.get("adapter_sha256"))[:12]}...`.')
    si = report['smoke_identity']
    if si.get('available'):
        out.append(f'- Baseline reuse: the {base} arm is the 28 Oct 3090 run (`{report["inputs"]["base_fullset_dir"]}`). '
                   f'The chain smoke ran the pinned target again on {si["compared"]} prompts: {si["equal"]} outputs are '
                   'identical to the 28 Oct outputs.')
    else:
        out.append(f'- Baseline smoke identity: not available ({si.get("reason")}).')
    if ext and report.get('extra_arms'):
        own = report['inputs']['fullset_dir']
        reused = {k: v for k, v in report['extra_arms'].items() if v != own}
        if reused:
            out.append('- Extra full-set arms (reused, not run again): '
                       + ', '.join(f'{k} (`{v}`)' for k, v in reused.items()) + '.')
        if len(reused) < len(report['extra_arms']):
            out.append(f'- Other full-set arms of this run (same folder as {label}): '
                       + ', '.join(k for k in report['extra_arms'] if k not in reused) + '.')
    e = report['earlier']
    if e.get('available'):
        out.append(f'- 13 Nov lossless check (`{e["file"]}`): {e["lossless"]["identical"]} of {e["lossless"]["paired"]} '
                   f'outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; '
                   f'strict accuracy then {pct(e["strict_accuracy"]["accuracy"])}.')
    out += ['', '## Inputs', ''] + [f'- {k}: `{v}`' for k, v in report['inputs'].items()]
    return '\n'.join(out) + '\n'


def summary(report):
    """The key numbers (summary.json)."""
    label, ext = report['label'], report.get('extended')
    s = dict(generated=report['generated'], label=label)
    if report.get('target_checkpoint'):
        s.update(target_checkpoint=report['target_checkpoint'], target_kind=FULL_CHECKPOINT)
    else:
        s['adapter'] = report['adapter']
    s['fullset_complete'] = report.get('fullset_complete')
    if ext:
        s.update(rule=report.get('rule'), base_arm=base_of(report), fullset_missing=report.get('fullset_missing'))
    eff = report.get('efficiency')
    if eff:
        s['fullset_efficiency'] = {sub: {k: cells['pooled'][k] for k in (
            'n', 'tokens_per_round', 'tokens_per_round_strict', 'tokens_per_round_ratio', 'tokens_per_round_ci',
            'rounds_ratio', 'rounds_ci', 'length_ratio', 'length_ci', 'committed_ratio', 'acceptance_factor')}
            for sub, cells in eff.items()}
        s['identical_outputs'] = report['identical_outputs']['pooled']
        s['cap_hits'] = {arm: v['pooled']['cap_hits'] for arm, v in report['lengths'].items()}
    acc = report.get('accuracy')
    if acc:
        s['accuracy'] = {arm: {n: c['accuracy'] for n, c in cells.items()} for arm, cells in acc['accuracy'].items()}
        s['accuracy_change_points'] = {n: dict(diff=c['diff_points'], ci=c['ci_points'], mcnemar_p=c['mcnemar_p'],
                                               n=c['n']) for n, c in acc_main(acc, report).items()}
        if ext:
            s['accuracy_change_points_vs'] = base_of(report)
    if ext:
        comps = {}
        for name, c in (report.get('comparisons') or {}).items():
            a = ((acc or {}).get('comparisons') or {}).get(name) or {}
            e = c['efficiency']['all']['pooled'] if c['available'] else None
            comps[name] = dict(
                accuracy={n: dict(diff=v['diff_points'], ci=v['ci_points'], mcnemar_p=v['mcnemar_p'], n=v['n'])
                          for n, v in a['all'].items()} if a.get('available') else None,
                tokens_per_round=e and e['tokens_per_round_ratio'], tokens_per_round_ci=e and e['tokens_per_round_ci'],
                rounds=e and e['rounds_ratio'], rounds_ci=e and e['rounds_ci'], length=e and e['length_ratio'],
                length_ci=e and e['length_ci'], n=e and e['n'])
            if name in (report.get('main_comparisons') or []) and c['available']:
                sl = c['efficiency']['similar_length']['pooled']
                comps[name].update(committed=e['committed_ratio'], acceptance_factor=e['acceptance_factor'],
                                   length_matched=dict(n=sl['n'], tokens_per_round=sl['tokens_per_round_ratio'],
                                                       tokens_per_round_ci=sl['tokens_per_round_ci'],
                                                       rounds=sl['rounds_ratio'], rounds_ci=sl['rounds_ci']),
                                   identical_outputs=c['identical_outputs'])
        s['comparisons'] = comps
        if report.get('main_comparisons'):
            s['main_comparisons'] = [f'{label} / {base_of(report)}'] + report['main_comparisons']
            sl = ((report.get('efficiency') or {}).get('similar_length') or {}).get('pooled')
            if sl:
                s['main_length_matched'] = dict(n=sl['n'], tokens_per_round=sl['tokens_per_round_ratio'],
                                                tokens_per_round_ci=sl['tokens_per_round_ci'],
                                                rounds=sl['rounds_ratio'], rounds_ci=sl['rounds_ci'])
        adm = report.get('admission') or {}
        s['drafter_only_share'] = {arm: v['pooled']['share'] for arm, v in (adm.get('share') or {}).items()}
        s['drafter_only_share_ratio'] = {n: dict(ratio=v['ratio'], ci=v['ci'], n=v['n'])
                                         for n, v in (adm.get('pairs') or {}).items()}
    sp = report.get('speed')
    if sp:
        s['speed'] = dict(status=sp['status'], status_reasons=sp['status_reasons'], passes=sp['passes'],
                          clean_prompts=sp['clean_prompts'], contaminated_calls=sp['contaminated_calls'],
                          start=sp['start'], end=sp['end'],
                          pairs={n: (dict(throughput=p['throughput']['ratio'], throughput_ci=p['throughput']['ci'],
                                          wall_time=p['wall_time']['ratio'], wall_time_ci=p['wall_time']['ci'],
                                          length=p['length']['ratio'],
                                          tokens_per_round=(p.get('tokens_per_round') or {}).get('ratio'),
                                          tokens_per_round_ci=(p.get('tokens_per_round') or {}).get('ci'))
                                     if p['available'] else None) for n, p in sp['pairs'].items()},
                          tokens_per_second={a: t['tokens_per_second'] for a, t in sp['arm_tables'].items()})
        if ext:
            for n, p in sp['pairs'].items():
                if p['available']:
                    s['speed']['pairs'][n]['length_ci'] = p['length']['ci']
                    s['speed']['pairs'][n]['per_set'] = {
                        st: dict(throughput=p['throughput']['per_set'][st]['ratio'],
                                 wall_time=p['wall_time']['per_set'].get(st, {}).get('ratio'),
                                 length=p['length']['per_set'].get(st, {}).get('ratio'))
                        for st in p['throughput']['per_set']}
    if report.get('target_checkpoint'):
        ti = report.get('target_identity') or {}
        s.update(target_identity_ok=ti.get('consistent'), target_sha256=ti.get('sha256'))
    else:
        s['adapter_check_ok'] = report['adapter_check'].get('ok')
    s['smoke_identity'] = report['smoke_identity']
    if ext:
        s['earlier_relaxed'] = report.get('earlier_relaxed')
        if report.get('references') or report.get('reference_text'):
            s['references'] = report.get('references')
            s['reference_text'] = report.get('reference_text')
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='check the full-set inputs before grading')
    c.add_argument('--fullset-dir', default=DEFAULTS['fullset_dir'])
    c.add_argument('--base-fullset-dir', default=DEFAULTS['base_fullset_dir'])
    c.add_argument('--label', default=LABEL)
    c.add_argument('--adapter', default=ADAPTER, help="adapter directory whose sha256 the label manifest must record ('' = no check)")
    c.add_argument('--allow-incomplete', action='store_true', help='accept arms with fewer than 2240 prompts')
    r = sub.add_parser('report', help='write report.md, report.json and summary.json')
    for k in ('fullset_dir', 'base_fullset_dir', 'grades_json', 'speed_dir', 'adapter_check', 'smoke_dir', 'earlier',
              'md', 'json', 'summary'):
        r.add_argument('--' + k.replace('_', '-'), default=DEFAULTS[k])
    r.add_argument('--label', default=LABEL)
    r.add_argument('--adapter', default=ADAPTER)
    r.add_argument('--resamples', type=int, default=10000)
    for q in (c, r):
        q.add_argument('--rule', default=STRICT, help='the rule that the label manifest maps the label to')
        q.add_argument('--base-arm', default=STRICT, help='the arm of --base-fullset-dir that the label is compared with')
        q.add_argument('--extra-arm', action='append', default=[], metavar='NAME=DIR',
                       help='one more full-set arm, folder DIR/NAME (more than one is possible)')
        q.add_argument('--target-checkpoint', default='', metavar='DIR',
                       help='the target is this full finetune checkpoint (no adapter): the label and extra-arm manifests '
                            'must record it (kind full-checkpoint); --adapter and the adapter check are not used')
    c.add_argument('--extra-rule', action='append', default=[], metavar='NAME=RULE',
                   help='the manifest of extra arm NAME must map NAME to RULE (more than one is possible)')
    r.add_argument('--main-compare', action='append', default=[], metavar='X/Y[:TEXT]',
                   help='a second main comparison: a --compare that the headline shows in full (more than one is possible)')
    r.add_argument('--main-text', default='', help='plain words for the main comparison (label / base arm)')
    r.add_argument('--reference', action='append', default=[], metavar='PATH|X/Y[|TEXT[|SX/SY]]',
                   help='a reference line from an earlier summary.json of this script (more than one is possible)')
    r.add_argument('--reference-text', action='append', default=[], metavar='TEXT',
                   help='a reference line in plain words (more than one is possible)')
    r.add_argument('--compare', action='append', default=[], metavar='X/Y[:TEXT]',
                   help='one more full-set comparison of loaded arms, X over Y, with an optional plain-language TEXT '
                        '(more than one is possible)')
    r.add_argument('--speed-pairs', nargs='+', default=None, metavar='X/Y',
                   help='the speed comparisons (default: the strict set); the first three go in the headline')
    r.add_argument('--speed-alias', action='append', default=[], metavar='SPEED=FULLSET',
                   help='speed arm SPEED has the full-set outputs of full-set arm FULLSET')
    r.add_argument('--smoke-arm', default='base-strict', help='smoke arm compared with the base arm outputs')
    r.add_argument('--question', default='', help='one plain-language line under the title (the question of the run)')
    a = p.parse_args(argv)
    try:
        options_of(a)
    except ValueError as exc:
        p.error(str(exc))
    if a.cmd == 'check':
        target = sha = None
        if a.target_checkpoint:  # a full finetune checkpoint: no adapter
            try:
                target = checkpoint_identity(a.target_checkpoint)
            except InputError as exc:
                print(f'NOT GOOD: {exc}', flush=True)
                return 1
        elif a.adapter:
            sha = sha256(Path(a.adapter) / 'adapter_model.safetensors')
        extra = dict(parse_pairs(a.extra_arm, '='))
        problems = check_inputs(a.fullset_dir, a.base_fullset_dir, a.label, sha, a.allow_incomplete,
                                rule=a.rule, base_arm=a.base_arm, extra=extra, target=target,
                                extra_rules=dict(parse_pairs(a.extra_rule, '=')))
        for item in problems:
            print(f'NOT GOOD: {item}', flush=True)
        if problems:
            return 1
        arms = list(dict.fromkeys(base_arms_of(a.base_arm) + list(extra)))
        print(f'inputs good: {" and ".join(arms + [a.label])}'
              + (f' (rule of {a.label}: {a.rule})' if a.rule != STRICT else '')
              + (f' (full finetune checkpoint {target["path"]}, {len(target["sha256"])} weight files, sha256 matches)'
                 if target else '')
              + (' (incomplete arms accepted)' if a.allow_incomplete else ', 2240 prompts each'))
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
