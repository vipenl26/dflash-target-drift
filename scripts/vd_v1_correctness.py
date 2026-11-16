"""vd-v1 correctness: do the relaxed admission rules keep the answers correct?

The script reads the saved runs of ``run_dflash_baseline.py`` (one strict run
and the admission-rule runs), decodes every ``ar`` and ``dflash`` output, finds
the HF reference row of each prompt and grades the output:

- gsm8k, math500: ``answer_grading`` (last \\boxed{} answer).
- humaneval, mbpp: ``code_grading`` (bwrap sandbox). The script imports it only
  when a code set is graded.

Record order. ``run_dflash_baseline.py`` hooks the official decoder. For each
selected prompt the official loop calls the decoder with block size 1 (``ar``)
and then with block size 16 (``dflash``), so records 2i and 2i+1 belong to
prompt i of ``<set>-prompts.json``. The script checks the mode order, the shared
input hash of each pair, the same prompts and hashes in every run and, with the
real tokenizer, the hash of the rebuilt chat prompt.

Alignment. The script rebuilds every benchmark turn from the HF rows with the
official prompt templates (copied from ``third_party/dflash/dflash/benchmark.py``),
checks that the rebuilt turns equal the DFlash cache line by line, and maps each
selected prompt to exactly one row.

Outputs (default ``results/vd-v1``): ``correctness/grades-<run>.json`` (one
record per output, with the decoded text), ``correctness.json`` and
``correctness.md`` (accuracy, determinism, paired comparisons).
"""
import os

os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import datetime as dt
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import common
import answer_grading

DEFAULT_RUNS = ('dflash-baseline-praj', 'dflash-vd-v1-delta-2-k1-m2-ledger',
                'dflash-vd-v1-delta-4-k1-m2-ledger', 'dflash-vd-v1-delta-1-k0')
STRICT = 'dflash-baseline-praj'
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
CODE_SETS = ('humaneval', 'mbpp')
STOP_IDS = (151643, 151645)  # <|endoftext|>, <|im_end|>
MAX_WORKERS = 8
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
HF_SOURCES = {'gsm8k': ('openai/gsm8k', 'main'), 'math500': ('HuggingFaceH4/MATH-500', None),
              'humaneval': ('openai/openai_humaneval', None), 'mbpp': ('google-research-datasets/mbpp', 'sanitized')}
SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
# The official prompt templates (DATASETS[...]['format'] in third_party/dflash/dflash/benchmark.py).
FORMATS = {
    'gsm8k': lambda row: row['question'] + SUFFIX,
    'math500': lambda row: row['problem'] + SUFFIX,
    'humaneval': lambda row: ('Write a solution to the following problem and make sure that it passes the tests:\n'
                              '```python\n' + row['prompt'] + '\n```'),
    'mbpp': lambda row: row['prompt'],
}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


# ---------------------------------------------------------------- inputs

def generated_stamp(now=None):
    utc = now or dt.datetime.now(dt.timezone.utc)
    return f'{utc:%Y-%m-%d %H:%M} UTC / {utc.astimezone(IST):%Y-%m-%d %H:%M} IST'


def load_run(run_dir, name):
    """Load one set of one run. Check the record order: ar then dflash for each prompt."""
    run_dir = Path(run_dir)
    data = json.loads((run_dir / f'{name}.json').read_text())
    prompts = json.loads((run_dir / f'{name}-prompts.json').read_text())
    records = data['records']
    if len(records) != 2 * len(prompts):
        raise ValueError(f'{run_dir.name}/{name}: {len(records)} records for {len(prompts)} prompts (expected 2 per prompt)')
    for i, p in enumerate(prompts):
        ar, df = records[2 * i], records[2 * i + 1]
        if len(p['turns']) != 1:
            raise ValueError(f'{run_dir.name}/{name}: prompt {i} has {len(p["turns"])} turns (expected 1)')
        if (ar['mode'], df['mode']) != ('ar', 'dflash'):
            raise ValueError(f'{run_dir.name}/{name}: records {2 * i},{2 * i + 1} are {ar["mode"]},{df["mode"]}')
        if ar.get('input_hash') != df.get('input_hash'):
            raise ValueError(f'{run_dir.name}/{name}: prompt {i} has different ar and dflash input hashes')
    return dict(prompts=prompts, records=records, metadata=data.get('metadata', {}))


def check_same_prompts(loaded, name):
    """All runs must hold the same prompts and the same input hashes in the same order."""
    runs = list(loaded)
    first = loaded[runs[0]][name]
    for run in runs[1:]:
        other = loaded[run][name]
        if other['prompts'] != first['prompts']:
            raise ValueError(f'{name}: selected prompts of {run} differ from {runs[0]}')
        if [r.get('input_hash') for r in other['records']] != [r.get('input_hash') for r in first['records']]:
            raise ValueError(f'{name}: input hashes of {run} differ from {runs[0]}')


def input_hash(tokenizer, turn):
    """The hash that run_dflash_baseline.py stores: sha256 of the int64 prompt ids (official chat template)."""
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': turn}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return hashlib.sha256(np.asarray([tokenizer.encode(text)], dtype=np.int64).tobytes()).hexdigest()


def load_rows(name):
    """Load the pinned HF test split from the local cache (offline)."""
    from datasets import load_dataset
    spec = json.loads((common.DATA / 'dataset-manifest.json').read_text())[name]
    repo, config = HF_SOURCES[name]
    if spec['repo'] != repo or spec.get('config') != config:
        raise ValueError(f'{name}: manifest source {spec["repo"]}/{spec.get("config")} is not {repo}/{config}')
    args = (repo, config) if config else (repo,)
    rows = load_dataset(*args, split='test', revision=spec['revision'], cache_dir=str(common.DATA / 'hf/datasets'))
    return [dict(r) for r in rows], spec['revision']


def build_index(name, rows, cache_lines=None):
    """Map each rebuilt benchmark turn to its row indices. Check the rebuilt turns against the DFlash cache."""
    turns = [FORMATS[name](row) for row in rows]
    if cache_lines is not None:
        if len(cache_lines) != len(turns):
            raise ValueError(f'{name}: cache has {len(cache_lines)} lines, HF split has {len(turns)} rows')
        bad = [i for i, (line, turn) in enumerate(zip(cache_lines, turns)) if line != {'turns': [turn]}]
        if bad:
            raise ValueError(f'{name}: {len(bad)} cache lines differ from the rebuilt turns (first: {bad[0]})')
    index = {}
    for i, turn in enumerate(turns):
        index.setdefault(turn, []).append(i)
    return index


def align(name, prompts, index):
    """Return the HF row index of each selected prompt. Every prompt must match exactly one row."""
    out = []
    for k, p in enumerate(prompts):
        hits = index.get(p['turns'][0], [])
        if len(hits) != 1:
            raise ValueError(f'{name}: prompt {k} matches {len(hits)} reference rows')
        out.append(hits[0])
    return out


def cut_at_stop(ids, stop_ids=STOP_IDS):
    """Return (ids before the first stop id, completed)."""
    for k, t in enumerate(ids):
        if t in stop_ids:
            return list(ids[:k]), True
    return list(ids), False


def code_graders():
    try:
        import code_grading
    except ImportError as exc:
        raise SystemExit(f'Code sets need scripts/code_grading.py ({exc}). '
                         'Run with --datasets gsm8k math500 to grade only the math sets.') from exc
    return {'humaneval': code_grading.grade_humaneval, 'mbpp': code_grading.grade_mbpp}


# ---------------------------------------------------------------- grading

def grade_runs(loaded, rows, row_ids, decode, graders, workers=MAX_WORKERS):
    """Grade every output of every run. Return {run: [record dicts]}.

    Identical outputs for the same prompt are graded once (the ar outputs repeat across runs).
    A grader exception gives status 'grader-error' and passed=False; the report counts these.
    """
    jobs, plan = {}, []
    for run, sets in loaded.items():
        for name, data in sets.items():
            for k, prompt in enumerate(data['prompts']):
                row_index = row_ids[name][k]
                for rec in data['records'][2 * k:2 * k + 2]:
                    ids, completed = cut_at_stop(rec['output_ids'])
                    text = decode(ids)
                    key = (name, row_index, text)
                    jobs.setdefault(key, None)
                    plan.append((run, name, k, row_index, rec, completed, text, key))

    def run_job(key):
        name, row_index, text = key
        try:
            return dict(graders[name](rows[name][row_index], text))
        except Exception as exc:  # noqa: BLE001 - keep the run going; the report counts the errors
            return dict(passed=False, status='grader-error', error=f'{type(exc).__name__}: {exc}')

    # Math grading (sympy) runs in this thread. Only the sandboxed code tests run in parallel.
    code_keys = [key for key in jobs if key[0] in CODE_SETS]
    for key in jobs:
        if key[0] not in CODE_SETS:
            jobs[key] = run_job(key)
    if code_keys:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as pool:
            for key, result in zip(code_keys, pool.map(run_job, code_keys)):
                jobs[key] = result

    graded = {run: [] for run in loaded}
    for run, name, k, row_index, rec, completed, text, key in plan:
        grade = jobs[key]
        row = rows[name][row_index]
        adm = rec.get('admission')
        graded[run].append(dict(
            dataset=name, prompt_index=k, row_index=row_index, task_id=row.get('task_id', row.get('unique_id')),
            mode=rec['mode'],
            output_tokens=rec['output_tokens'], completed=completed, passed=bool(grade.get('passed')),
            status=grade.get('status'), predicted=grade.get('predicted'), expected=grade.get('expected'),
            admissions=adm.get('admissions') if adm else None, matches_ar=rec.get('matches_ar'),
            grade={k2: v for k2, v in grade.items() if k2 not in ('passed', 'status', 'predicted', 'expected')},
            text=text))
    return graded, len(jobs)


# ---------------------------------------------------------------- statistics

def mcnemar_exact(b, c):
    """Two-sided exact McNemar p: binomial test of b against b + c at one half."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def bootstrap_ci(strata, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Percentile 95% CI of the pooled mean paired difference. Resample prompts within each stratum."""
    strata = [np.asarray(d, dtype=float) for d in strata if len(d)]
    total = sum(len(d) for d in strata)
    if not total:
        return None, None
    rng = np.random.default_rng(seed)
    sums = np.zeros(resamples)
    for d in strata:
        sums += d[rng.integers(0, len(d), size=(resamples, len(d)))].sum(axis=1)
    low, high = np.percentile(sums / total, [2.5, 97.5])
    return float(low), float(high)


def paired(xs_by_set, ys_by_set, keep_by_set=None):
    """Paired comparison of x and y (lists of booleans per set). Pooled over sets with a stratified bootstrap."""
    strata, x_all, y_all = [], [], []
    for name in xs_by_set:
        xs, ys = xs_by_set[name], ys_by_set[name]
        keep = keep_by_set[name] if keep_by_set else [True] * len(xs)
        xk = [x for x, k in zip(xs, keep) if k]
        yk = [y for y, k in zip(ys, keep) if k]
        strata.append([int(x) - int(y) for x, y in zip(xk, yk)])
        x_all += xk
        y_all += yk
    n = len(x_all)
    both = sum(x and y for x, y in zip(x_all, y_all))
    x_only = sum(x and not y for x, y in zip(x_all, y_all))
    y_only = sum(y and not x for x, y in zip(x_all, y_all))
    low, high = bootstrap_ci(strata)
    return dict(n=n, x_pass=sum(x_all), y_pass=sum(y_all), x_acc=sum(x_all) / n if n else None,
                y_acc=sum(y_all) / n if n else None, diff=(sum(x_all) - sum(y_all)) / n if n else None,
                ci_low=low, ci_high=high, both=both, x_only=x_only, y_only=y_only,
                neither=n - both - x_only - y_only, mcnemar_p=mcnemar_exact(x_only, y_only),
                discordant_rate=(x_only + y_only) / n if n else None,
                mde80=2.8 * math.sqrt((x_only + y_only) / n / n) if n else None)


def by_set(graded, run, mode, field, datasets):
    out = {name: [] for name in datasets}
    for rec in graded[run]:
        if rec['mode'] == mode and rec['dataset'] in out:
            out[rec['dataset']].append(rec[field])
    return out


def comparison(graded, x, y, datasets, completed_only=False):
    """x and y are (run, mode). Return per-set and pooled paired statistics."""
    xs = by_set(graded, *x, 'passed', datasets)
    ys = by_set(graded, *y, 'passed', datasets)
    keep = None
    if completed_only:
        xc, yc = by_set(graded, *x, 'completed', datasets), by_set(graded, *y, 'completed', datasets)
        keep = {n: [a and b for a, b in zip(xc[n], yc[n])] for n in datasets}
    out = {name: paired({name: xs[name]}, {name: ys[name]}, {name: keep[name]} if keep else None) for name in datasets}
    out['pooled'] = paired(xs, ys, keep)
    return out


def accuracy(graded, datasets):
    table = {}
    for run, recs in graded.items():
        for mode in ('ar', 'dflash'):
            cells = {}
            for name in datasets:
                sel = [r for r in recs if r['mode'] == mode and r['dataset'] == name]
                cells[name] = dict(n=len(sel), passed=sum(r['passed'] for r in sel),
                                   completed=sum(r['completed'] for r in sel),
                                   statuses=_count(r['status'] for r in sel))
            cells['pooled'] = dict(n=sum(c['n'] for c in cells.values()), passed=sum(c['passed'] for c in cells.values()),
                                   completed=sum(c['completed'] for c in cells.values()))
            table[f'{run}|{mode}'] = cells
    return table


def _count(items):
    out = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: str(kv[0])))


def determinism(loaded, graded, strict, datasets):
    """Count ar outputs that differ (token ids) from the strict run's ar outputs, per set."""
    out = {}
    for run in loaded:
        if run == strict:
            continue
        cell = {}
        for name in datasets:
            a = [r['output_ids'] for r in loaded[strict][name]['records'] if r['mode'] == 'ar']
            b = [r['output_ids'] for r in loaded[run][name]['records'] if r['mode'] == 'ar']
            ga = by_set(graded, strict, 'ar', 'passed', [name])[name]
            gb = by_set(graded, run, 'ar', 'passed', [name])[name]
            cell[name] = dict(n=len(a), differ=sum(x != y for x, y in zip(a, b)),
                              grade_differs=sum(x != y for x, y in zip(ga, gb)))
        out[run] = cell
    return out


def identical_to_ar(loaded, datasets):
    """Count dflash outputs whose token ids equal the ar output of the same run and prompt."""
    out = {}
    for run, sets in loaded.items():
        out[run] = {}
        for name in datasets:
            recs = sets[name]['records']
            out[run][name] = dict(n=len(recs) // 2, identical=sum(recs[2 * k]['output_ids'] == recs[2 * k + 1]['output_ids']
                                                                  for k in range(len(recs) // 2)))
    return out


def discordant(graded, x, y, datasets):
    """List the prompts where x and y differ in pass/fail."""
    index = {(r['dataset'], r['prompt_index'], r['mode']): r for r in graded[y[0]]}
    out = []
    for r in graded[x[0]]:
        if r['mode'] != x[1] or r['dataset'] not in datasets:
            continue
        o = index[(r['dataset'], r['prompt_index'], y[1])]
        if r['passed'] != o['passed']:
            out.append(dict(dataset=r['dataset'], prompt_index=r['prompt_index'], row_index=r['row_index'],
                            task_id=r['task_id'], x_status=r['status'], y_status=o['status'],
                            x_completed=r['completed'], y_completed=o['completed'],
                            x_tokens=r['output_tokens'], y_tokens=o['output_tokens'], x_admissions=r['admissions']))
    return out


# ---------------------------------------------------------------- report

def short(run):
    return run.replace('dflash-vd-v1-', '').replace('dflash-', '')


def pct(x):
    return '-' if x is None else f'{100 * x:.1f}'


def signed(x):
    return '-' if x is None else f'{100 * x:+.1f}'


def pval(p):
    return f'{p:.3f}' if p >= 0.001 else f'{p:.1e}'


def paired_table(stats, datasets, x_label, y_label):
    lines = [f'| set | n | {x_label} | {y_label} | diff (pts) | 95% CI (pts) | both | {x_label} only | {y_label} only | neither | McNemar p |',
             '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for name in list(datasets) + ['pooled']:
        s = stats[name]
        ci = '-' if s['ci_low'] is None else f'[{100 * s["ci_low"]:+.1f}, {100 * s["ci_high"]:+.1f}]'
        label = f'**{name}**' if name == 'pooled' else name
        lines.append(f'| {label} | {s["n"]} | {s["x_pass"]} ({pct(s["x_acc"])}%) | {s["y_pass"]} ({pct(s["y_acc"])}%) | '
                     f'{signed(s["diff"])} | {ci} | {s["both"]} | {s["x_only"]} | {s["y_only"]} | {s["neither"]} | '
                     f'{pval(s["mcnemar_p"])} |')
    return lines


def render(report):
    datasets, strict, rules = report['datasets'], report['strict'], report['rules']
    out = ['# vd-v1 correctness: do the admission rules keep answers correct?', '',
           f'Generated {report["generated"]} by `scripts/vd_v1_correctness.py`.', '',
           f'- Runs (under `results/`): {", ".join(f"`{r}`" for r in report["runs"])}. Strict run: `{strict}`.',
           f'- Sets: {", ".join(datasets)}; {report["prompts_per_set"]} prompts per set (the same prompts in every run). '
           'MT-Bench is not graded.',
           '- Decoding: greedy, max_new_tokens 512, thinking off. `ar` is the plain target; `dflash` is the decoder under test.',
           f'- Graded outputs: {report["graded_outputs"]} ({report["unique_gradings"]} unique gradings; identical outputs '
           'for the same prompt are graded once).',
           '- Math: last `\\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. '
           'Code: `scripts/code_grading.py` in the bwrap sandbox.' if any(d in CODE_SETS for d in datasets) else
           '- Math: last `\\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code sets are not graded in this report.',
           f'- Grader errors: {report["grader_errors"]}.', '']
    out += ['## How to read', '', report['how_to_read'], '']

    out += ['## 1. Accuracy per run, set and mode', '',
            'Cells: passed/n, then completed outputs (a stop token within 512 tokens) in brackets.', '',
            '| run | mode | ' + ' | '.join(datasets) + ' | pooled |', '|---|---|' + '---:|' * (len(datasets) + 1)]
    for key, cells in report['accuracy'].items():
        run, mode = key.split('|')
        row = [f'{c["passed"]}/{c["n"]} [{c["completed"]}]' for c in (cells[n] for n in list(datasets) + ['pooled'])]
        out.append(f'| {short(run)} | {mode} | ' + ' | '.join(row) + ' |')
    out += ['', 'Grade status counts (dflash and ar):', '', '| run | mode | set | statuses |', '|---|---|---|---|']
    for key, cells in report['accuracy'].items():
        run, mode = key.split('|')
        for name in datasets:
            out.append(f'| {short(run)} | {mode} | {name} | ' +
                       ', '.join(f'{k}: {v}' for k, v in cells[name]['statuses'].items()) + ' |')
    out += ['', '## 2. Determinism of the ar outputs', '',
            f'Each run decodes the same prompts with plain target decoding (`ar`) before its dflash pass. '
            f'Differ = ar outputs whose token ids differ from the `{short(strict)}` ar outputs; '
            'grade differs = ar outputs whose pass/fail differs.', '',
            '| run | ' + ' | '.join(datasets) + ' |', '|---|' + '---:|' * len(datasets)]
    for run, cells in report['determinism'].items():
        out.append(f'| {short(run)} | ' + ' | '.join(
            f'{cells[n]["differ"]}/{cells[n]["n"]} differ, {cells[n]["grade_differs"]} grade' for n in datasets) + ' |')
    out += ['', 'ar accuracy per run (pooled): ' + '; '.join(
        f'{short(k.split("|")[0])} {c["pooled"]["passed"]}/{c["pooled"]["n"]}'
        for k, c in report['accuracy'].items() if k.endswith('|ar')) + '.', '',
            'dflash outputs whose token ids equal the ar output of the same run and prompt:', '',
            '| run | ' + ' | '.join(datasets) + ' |', '|---|' + '---:|' * len(datasets)]
    for run, cells in report['identical_to_ar'].items():
        out.append(f'| {short(run)} | ' + ' | '.join(f'{cells[n]["identical"]}/{cells[n]["n"]}' for n in datasets) + ' |')
    out += ['']

    out += ['## 3. Noise floor: strict dflash vs strict ar', '',
            'Both outputs come from the strict run. Strict verification keeps the target output in exact arithmetic; '
            'in BF16 the two paths can still drift apart. Paired over prompts: diff = dflash - ar; the bootstrap '
            f'resamples prompts ({BOOTSTRAP_RESAMPLES:,} resamples, seed {BOOTSTRAP_SEED}; pooled: stratified by set).', '']
    out += paired_table(report['noise_floor'], datasets, 'dflash', 'ar')
    out += ['', '## 4. Main comparison: rule dflash vs strict dflash', '',
            'Same prompts. diff = rule - strict. Pooled concatenates the prompts of all sets; the bootstrap is stratified by set.', '']
    for rule in rules:
        out += [f'### {short(rule)}: all prompts', '']
        out += paired_table(report['main'][rule]['all'], datasets, 'rule', 'strict')
        out += ['', f'### {short(rule)}: prompts where both outputs completed', '']
        out += paired_table(report['main'][rule]['both_completed'], datasets, 'rule', 'strict')
        out += ['']
    out += ['## 5. Rule dflash vs strict ar (the target output)', '', 'diff = rule dflash - strict ar.', '']
    for rule in rules:
        out += [f'### {short(rule)}', '']
        out += paired_table(report['vs_target'][rule], datasets, 'rule', 'target')
        out += ['']
    out += ['## 6. Discordant prompts (rule dflash vs strict dflash)', '',
            'set:prompt (row or task id): strict status -> rule status; tokens strict -> rule; admissions in the rule output.', '']
    for rule in rules:
        items = report['discordant'][rule]
        out.append(f'- **{short(rule)}** ({len(items)}): ' + ('; '.join(
            f'{d["dataset"]}:{d["prompt_index"]} ({d["task_id"] or d["row_index"]}): {d["y_status"]} -> {d["x_status"]}, '
            f'{d["y_tokens"]} -> {d["x_tokens"]} tok, {d["x_admissions"]} adm' for d in items) or 'none'))
    out.append('')
    return '\n'.join(out)


def how_to_read(report):
    datasets = report['datasets']
    noise = report['noise_floor']['pooled']
    n_set = report['prompts_per_set']
    mains = [report['main'][r]['all']['pooled'] for r in report['rules']]
    q = max([noise['discordant_rate']] + [m['discordant_rate'] for m in mains] or [0])
    n_pool = noise['n']
    mde_pool = 2.8 * math.sqrt(q / n_pool) if n_pool else None
    text = (f'Each set has only {n_set} prompts, so power is low. With {n_set} paired prompts the exact McNemar test '
            'reaches p < 0.05 only if at least 6 discordant prompts all go the same way (6 vs 0 gives p = 0.031; '
            f'5 vs 0 gives p = 0.0625), so one set cannot show a difference smaller than about 6/{n_set} = '
            f'{100 * 6 / n_set:.0f} points. Pooled over {n_pool} prompts, with the largest discordance rate seen here '
            f'({100 * q:.1f}% of prompts change pass/fail between the two outputs), the approximate minimum difference '
            f'detectable with 80% power at alpha 0.05 is 2.8 x sqrt({q:.3f}/{n_pool}) = {pct(mde_pool)} points. '
            'A confidence interval that includes 0 does not show that the rules are safe; it shows that a loss '
            'smaller than the interval width is not excluded. With few discordant prompts the percentile bootstrap '
            'interval is coarse and one-sided (one discordant prompt out of 32 gives [+0.0, +9.4] or [-9.4, +0.0]); '
            'read the paired counts and the McNemar p with it. Compare every rule difference with the noise floor '
            '(section 3): strict dflash and ar already differ on some prompts because BF16 verification is not exact.')
    if 'math500' in datasets:
        m = [c['math500'] for k, c in report['accuracy'].items()]
        done = [c['completed'] for c in m]
        text += (f' MATH-500 outputs reach a stop token within 512 tokens in only {min(done)}-{max(done)} of {n_set} '
                 'cases per run and mode. A cut output passes only if a correct \\boxed{} answer appears before the cut, '
                 'so the MATH-500 grade mainly measures whether the answer appears early, not whether the reasoning is '
                 'correct. The "both completed" tables remove this effect but keep only a few MATH-500 prompts.')
    return text


# ---------------------------------------------------------------- main

def evaluate(results_dir, runs, strict, datasets, decode, graders, rows, row_ids, loaded=None, workers=MAX_WORKERS,
             now=None):
    """Grade and compare. `rows[name]` is the HF split, `row_ids[name][k]` the row of prompt k."""
    if strict not in runs:
        raise ValueError(f'The strict run {strict} must be one of --runs')
    if loaded is None:
        loaded = {run: {name: load_run(Path(results_dir) / run, name) for name in datasets} for run in runs}
    for name in datasets:
        check_same_prompts(loaded, name)
    graded, unique = grade_runs(loaded, rows, row_ids, decode, graders, workers)
    rules = [r for r in runs if r != strict]
    report = dict(generated=generated_stamp(now), runs=list(runs), strict=strict, rules=rules, datasets=list(datasets),
                  prompts_per_set=len(loaded[strict][datasets[0]]['prompts']),
                  graded_outputs=sum(len(v) for v in graded.values()), unique_gradings=unique,
                  grader_errors=sum(r['status'] == 'grader-error' for v in graded.values() for r in v),
                  accuracy=accuracy(graded, datasets), determinism=determinism(loaded, graded, strict, datasets),
                  identical_to_ar=identical_to_ar(loaded, datasets),
                  noise_floor=comparison(graded, (strict, 'dflash'), (strict, 'ar'), datasets),
                  main={r: dict(all=comparison(graded, (r, 'dflash'), (strict, 'dflash'), datasets),
                                both_completed=comparison(graded, (r, 'dflash'), (strict, 'dflash'), datasets, True))
                        for r in rules},
                  vs_target={r: comparison(graded, (r, 'dflash'), (strict, 'ar'), datasets) for r in rules},
                  discordant={r: discordant(graded, (r, 'dflash'), (strict, 'dflash'), datasets) for r in rules},
                  alignment={name: dict(row_index=row_ids[name],
                                        task_id=[rows[name][i].get('task_id', rows[name][i].get('unique_id'))
                                                 for i in row_ids[name]]) for name in datasets})
    report['how_to_read'] = how_to_read(report)
    return report, graded


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--runs', nargs='+', default=list(DEFAULT_RUNS), help='run directories under --results-dir')
    p.add_argument('--strict', default=STRICT, help='the strict-verification run (one of --runs)')
    p.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=DATASETS)
    p.add_argument('--results-dir', default=str(common.ROOT / 'results'))
    p.add_argument('--output-dir', default='results/vd-v1')
    p.add_argument('--workers', type=int, default=MAX_WORKERS, help=f'code sandbox concurrency (1-{MAX_WORKERS})')
    a = p.parse_args(argv)
    if not 1 <= a.workers <= MAX_WORKERS:
        p.error(f'--workers must be 1-{MAX_WORKERS}: the machine is shared')
    if a.strict not in a.runs:
        p.error('--strict must be one of --runs')
    results_dir = Path(a.results_dir)
    output = Path(a.output_dir)
    output = output if output.is_absolute() else common.ROOT / output

    graders = dict(answer_grading.GRADERS)
    if any(name in CODE_SETS for name in a.datasets):
        graders.update(code_graders())

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
    loaded = {run: {name: load_run(results_dir / run, name) for name in a.datasets} for run in a.runs}
    rows, row_ids, revisions = {}, {}, {}
    for name in a.datasets:
        rows[name], revisions[name] = load_rows(name)
        cache = common.DATA / 'dflash-cache' / f'{name}.jsonl'
        lines = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
        index = build_index(name, rows[name], lines)
        data = loaded[a.strict][name]
        row_ids[name] = align(name, data['prompts'], index)
        hashes = [input_hash(tokenizer, p['turns'][0]) for p in data['prompts']]
        if hashes != [r['input_hash'] for r in data['records'][::2]]:
            raise SystemExit(f'{name}: rebuilt prompt hashes differ from the saved input hashes')
        for run in a.runs:
            got = loaded[run][name]['metadata'].get('dataset_revisions', {}).get(name)
            if got is not None and got != revisions[name]:
                raise SystemExit(f'{name}: {run} used revision {got}, not {revisions[name]}')
        print(f'{name}: {len(data["prompts"])} prompts aligned to rows {row_ids[name]}', flush=True)

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    report, graded = evaluate(results_dir, a.runs, a.strict, a.datasets, decode, graders, rows, row_ids,
                              loaded=loaded, workers=a.workers)
    report['dataset_revisions'] = revisions
    for run, recs in graded.items():
        common.write_json(output / 'correctness' / f'grades-{run}.json',
                          dict(run=run, strict=a.strict, generated=report['generated'], datasets=a.datasets, records=recs))
    common.write_json(output / 'correctness.json', report)
    (output / 'correctness.md').write_text(render(report))
    print(f'Wrote {output / "correctness.md"}', flush=True)


if __name__ == '__main__':
    main()
