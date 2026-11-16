"""vd-v1 full-set correctness: grade and compare the strict arm and the admission-rule arms on the full sets.

Input (written by the full-set generator): ``<run-dir>/<arm>/<set>.shard<K>of<N>.jsonl``, one JSON
record per line, and ``<run-dir>/manifest.json``. The ``index`` field of a record is the line index of
the prompt in ``<data>/dflash-cache/<set>.jsonl``.

Merging. The script reads all shards of an arm and a set in shard order. It drops lines that are not
complete JSON records (a run can stop in the middle of a line) and counts them. If an (arm, set, index)
occurs more than once, the last line wins and the script counts the duplicates. A record with a wrong
arm or set name, an index outside the set, or an input hash that differs between arms stops the script.

Alignment. The script rebuilds every benchmark turn from the pinned HF rows with the official templates
(``vd_v1_correctness.FORMATS``) and checks that every cache line equals its rebuilt turn. Thus cache line
i is HF row i. With the real tokenizer it also checks the input hash of every record.

Grading. ``answer_grading`` (gsm8k, math500) and ``code_grading`` (humaneval, mbpp; bwrap sandbox, at most
8 workers). The script cuts each output at the first stop id, decodes it and grades each distinct
(set, index, text) once.

Comparisons pair each rule arm with the strict arm on the prompts that both arms hold. The statistics
(exact McNemar, paired bootstrap, minimum detectable difference) come from ``vd_v1_correctness``.

Outputs (default ``results/vd-v1``): ``fullset-correctness.md``, ``fullset-correctness.json`` and
``fullset-correctness/grades-<arm>.json`` (one record per output, with the decoded text). ``--output-name``
changes the stem ``fullset-correctness``.

Second input directory (vd-v1 D3). ``--base-run-dir DIR --base-arms A ...`` reads the arms A from DIR and the
other arms from ``--run-dir``. The two manifests must agree on the decoding settings, the models, the vendored
decoder and the dataset revisions (else the script stops); other differences (versions, GPU, host) are
listed in the report. ``--reference ARM`` (one of the rules, for D3 the best fixed rule
``delta-4-k1-m2-ledger``) adds a paired comparison of every other rule with the reference: accuracy (McNemar,
bootstrap), and tokens per round, rounds and length ratios with the same bootstrap as against strict. The
report then also has the admission rates side by side and a table of the gates and the O1 rounds criteria of
proposal section 5. D3 command (after results/vd-v1/pull-d3-from-praj.sh):

    python scripts/vd_v1_fullset_grade.py --run-dir results/vd-v1-d3-fullset \
        --base-run-dir results/vd-v1-fullset --base-arms strict delta-4-k1-m2-ledger \
        --rules delta-4-k1-m2-ledger judge-A_v judge-B_v omega-rank-k1-m2-ledger \
        --reference delta-4-k1-m2-ledger --output-name d3-fullset-correctness
"""
import os

os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import common
import answer_grading
import vd_v1_correctness as C

STRICT = 'strict'
RULES = ('delta-2-k1-m2-ledger', 'delta-4-k1-m2-ledger', 'delta-1-k0')
DATASETS = C.DATASETS
CODE_SETS = C.CODE_SETS
MAX_WORKERS = C.MAX_WORKERS
RUN_DIR = 'results/vd-v1-fullset'
OUTPUT_DIR = 'results/vd-v1'
EARLIER_STRICT = 'results/dflash-baseline-praj'
EARLIER_RULE = 'results/dflash-vd-v1-{arm}'
EARLIER_CAP = 512  # max_new_tokens of the earlier 32-prompt runs (the script reads it from their metadata)
NI_MARGINS = (0.01, 0.02, 0.03)  # non-inferiority margins (fractions; 0.01 = 1 point)
SHARD_RE = re.compile(r'^(?P<dataset>.+)\.shard(?P<k>\d+)of(?P<n>\d+)\.jsonl$')
REQUIRED = ('dataset', 'index', 'arm', 'input_hash', 'output_ids', 'output_tokens', 'completed',
            'acceptance_lengths', 'rounds')
RESAMPLE_CHUNK = 250  # resamples per block in the ratio bootstrap (limits memory)
MISMATCH_LIST = 5  # mismatches listed per arm and set in the consistency check
OUTPUT_NAME = 'fullset-correctness'
# Gates and O1 criteria of proposal section 5 that the full sets measure.
GATE_ACC = -0.01      # gate 2: accuracy within 1 point of strict on each set (point estimate)
GATE_LENGTH = 1.05    # gate 4: completion length at most +5 % on each set
GATE_ADM = 2.8        # gate 1: admissions per 100 committed tokens (gate 1 is on the dev prompts; here full sets)
O1_ROUNDS = 0.90      # O1: rounds ratio against strict at most 0.90 ...
O1_ROUNDS_CI = 0.95   # ... with the upper 95 % bound below 0.95
O1_VS_REFERENCE = 0.97  # O1: at least 3 % fewer rounds than the best fixed rule at the same admission rate
# Manifest keys that must agree between --run-dir and --base-run-dir (settings: the decoding part only).
SAME_SETTINGS = ('max_new_tokens', 'block_size', 'temperature', 'enable_thinking', 'stop_token_ids',
                 'attention_implementation', 'dtype', 'prompts')
SAME_KEYS = ('models', 'vendor_revision', 'dataset_revisions')


class MissingInput(FileNotFoundError):
    """A run directory, an arm or a set has no files."""


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else common.ROOT / path


# ---------------------------------------------------------------- inputs

def shard_files(arm_dir, name):
    """Return the shard files of one set in shard order (N, then K)."""
    found = []
    for path in Path(arm_dir).glob(f'{name}.shard*of*.jsonl'):
        m = SHARD_RE.match(path.name)
        if m and m['dataset'] == name:
            found.append((int(m['n']), int(m['k']), path.name, path))
    return [f[-1] for f in sorted(found)]


def parse_line(line):
    """Return the record of one line, or None if the line is not a complete record."""
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(rec, dict) or any(k not in rec for k in REQUIRED):
        return None
    if not isinstance(rec['index'], int) or isinstance(rec['index'], bool) or not isinstance(rec['output_ids'], list):
        return None
    return rec


def read_shards(files, arm, name, set_size=None):
    """Merge the shard files of one arm and set. The last line of a duplicate (arm, set, index) wins."""
    records, lines, broken, duplicates, duplicates_differ = {}, 0, 0, 0, 0
    for path in files:
        text = Path(path).read_bytes().decode('utf-8', errors='replace')
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            lines += 1
            rec = parse_line(line)
            if rec is None:
                broken += 1
                continue
            if rec['arm'] != arm or rec['dataset'] != name:
                raise ValueError(f'{path}:{number}: record is for arm {rec["arm"]!r}, set {rec["dataset"]!r}; '
                                 f'expected {arm!r}, {name!r}')
            index = rec['index']
            if index < 0 or (set_size is not None and index >= set_size):
                raise ValueError(f'{path}:{number}: index {index} is outside {name} (0-{set_size - 1 if set_size else "?"})')
            if index in records:
                duplicates += 1
                duplicates_differ += records[index]['output_ids'] != rec['output_ids']
            records[index] = rec
    return dict(records=dict(sorted(records.items())), files=[Path(f).name for f in files], lines=lines,
                broken=broken, duplicates=duplicates, duplicates_differ=duplicates_differ)


def load_arms(run_dir, arms, datasets, allow_partial=False, set_sizes=None):
    """Return {arm: {set: merged shards}}. Missing arms or sets stop the script unless allow_partial is set.

    With allow_partial, a missing arm is left out and a set without files is empty.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise MissingInput(f'run directory {run_dir} does not exist')
    loaded, missing = {}, []
    for arm in arms:
        arm_dir = run_dir / arm
        if not arm_dir.is_dir():
            missing.append(f'{arm}/ (no directory)')
            continue
        loaded[arm] = {}
        for name in datasets:
            files = shard_files(arm_dir, name)
            if not files:
                missing.append(f'{arm}/{name}.shard*of*.jsonl')
            loaded[arm][name] = read_shards(files, arm, name, (set_sizes or {}).get(name))
    if missing and not allow_partial:
        raise MissingInput(f'missing in {run_dir}: {", ".join(missing)}. Use --allow-partial to grade what exists.')
    return loaded, missing


def load_two_dirs(run_dir, base_dir, arms, base_arms, datasets, allow_partial=False, set_sizes=None):
    """load_arms for the arms of run_dir and the base_arms of base_dir; the result keeps the order of `arms`."""
    main_arms = [a for a in arms if a not in base_arms]
    loaded, missing = load_arms(run_dir, main_arms, datasets, allow_partial, set_sizes) if main_arms else ({}, [])
    if base_arms:
        extra, missing_b = load_arms(base_dir, list(base_arms), datasets, allow_partial, set_sizes)
        loaded.update(extra)
        missing += [f'{Path(base_dir).name}: {m}' for m in missing_b]
    return {a: loaded[a] for a in arms if a in loaded}, missing


def compare_manifests(main, base):
    """Differences between two run manifests: fatal (decoding settings, models, decoder, data) and other."""
    fatal, other = [], []
    ms, bs = main.get('settings') or {}, base.get('settings') or {}
    for k in SAME_SETTINGS:
        if ms.get(k) != bs.get(k):
            fatal.append(f'settings.{k}: {ms.get(k)!r} vs {bs.get(k)!r}')
    for k in SAME_KEYS:
        if main.get(k) != base.get(k):
            fatal.append(f'{k}: {main.get(k)!r} vs {base.get(k)!r}')
    for k in ('versions', 'gpu', 'host'):
        if main.get(k) != base.get(k):
            other.append(f'{k}: {main.get(k)!r} vs {base.get(k)!r}')
    return dict(fatal=fatal, other=other)


def load_manifest(run_dir, allow_partial=False):
    path = Path(run_dir) / 'manifest.json'
    if not path.is_file():
        if allow_partial:
            return {}
        raise MissingInput(f'{path} does not exist. Use --allow-partial to grade without it.')
    return json.loads(path.read_text())


def manifest_value(manifest, key):
    """Find a setting at the top level of the manifest or under 'settings'."""
    if key in manifest:
        return manifest[key]
    return (manifest.get('settings') or {}).get(key)


def check_hashes_across_arms(loaded, datasets):
    """The same (set, index) must carry the same input hash in every arm."""
    for name in datasets:
        seen = {}
        for arm, sets in loaded.items():
            for index, rec in sets[name]['records'].items():
                first = seen.setdefault(index, (arm, rec['input_hash']))
                if first[1] != rec['input_hash']:
                    raise ValueError(f'{name}[{index}]: input hash of {arm} differs from {first[0]}')


def check_input_hashes(loaded, turns, hash_fn):
    """Compare each saved input hash with the hash of the rebuilt turn. Return the number checked."""
    cache, bad, checked = {}, [], 0
    for arm, sets in loaded.items():
        for name, info in sets.items():
            for index, rec in info['records'].items():
                key = (name, index)
                if key not in cache:
                    cache[key] = hash_fn(turns[name][index])
                checked += 1
                if cache[key] != rec['input_hash']:
                    bad.append(f'{arm}/{name}[{index}]')
    if bad:
        raise ValueError(f'{len(bad)} saved input hashes differ from the rebuilt prompts (first: {", ".join(bad[:5])})')
    return checked


def check_alignment(name, rows, cache_lines):
    """Check that cache line i equals the rebuilt turn of HF row i for every i. Return the turns."""
    C.build_index(name, rows, cache_lines)
    return [line['turns'][0] for line in cache_lines]


def load_earlier(path, name):
    """Return the dflash outputs of an earlier run by input hash, or None if the file is missing."""
    f = Path(path) / f'{name}.json'
    if not f.is_file():
        return None
    data = json.loads(f.read_text())
    cap = ((data.get('metadata') or {}).get('settings') or {}).get('max_new_tokens', EARLIER_CAP)
    outputs = {r['input_hash']: r['output_ids'] for r in data['records'] if r.get('mode') == 'dflash'}
    return dict(path=str(f), cap=cap, outputs=outputs)


# ---------------------------------------------------------------- grading

def record_metrics(rec):
    """Efficiency fields of one record. Sums later pool these over prompts.

    rounds = the record's verifier rounds. committed = the admission summary's committed tokens, else the
    sum of the acceptance lengths. omega_sum and kl_sum turn the per-record means back into sums.
    """
    acc = rec.get('acceptance_lengths') or []
    adm = rec.get('admission') or {}
    rounds = rec.get('rounds')
    if rounds is None:
        rounds = adm.get('rounds', len(acc))
    committed = adm.get('committed_tokens')
    if committed is None:
        committed = sum(acc)
    n_adm = adm.get('admissions')
    if n_adm is None:
        events = rec.get('admissions') or []
        n_adm = sum(len(e['admissions']) if isinstance(e, dict) and 'admissions' in e else 1 for e in events)
    omega, kl = adm.get('mean_omega'), adm.get('kl_eq_per_token')
    mismatch = (adm.get('rounds') is not None and adm['rounds'] != rounds) or \
               (bool(acc) and (committed != sum(acc) or rounds != len(acc)))
    return dict(rounds=rounds, committed_tokens=committed, admissions=n_adm,
                omega_sum=float(omega) * n_adm if omega is not None and n_adm else 0.0,
                kl_sum=float(kl) * committed if kl is not None else 0.0, metrics_mismatch=bool(mismatch))


def run_gradings(keys, rows, graders, workers=MAX_WORKERS):
    """Grade (set, row, text) keys. Math runs in this thread; code runs in at most `workers` sandboxes."""
    def run_job(key):
        name, row_index, text = key
        try:
            return dict(graders[name](rows[name][row_index], text))
        except Exception as exc:  # noqa: BLE001 - keep the run going; the report counts the errors
            return dict(passed=False, status='grader-error', error=f'{type(exc).__name__}: {exc}')

    results = {}
    code_keys = [key for key in keys if key[0] in CODE_SETS]
    for key in keys:
        if key[0] not in CODE_SETS:
            results[key] = run_job(key)
    if code_keys:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as pool:
            for key, result in zip(code_keys, pool.map(run_job, code_keys)):
                results[key] = result
    return results


def task_id(row):
    return row.get('task_id', row.get('unique_id'))


def grade_records(loaded, rows, decode, graders, workers=MAX_WORKERS):
    """Grade every record. Return ({arm: {set: {index: graded record}}}, number of distinct gradings)."""
    plan, keys = [], {}
    for arm, sets in loaded.items():
        for name, info in sets.items():
            for index, rec in info['records'].items():
                ids, completed = C.cut_at_stop(rec['output_ids'])
                text = decode(ids)
                key = (name, index, text)
                keys.setdefault(key, None)
                plan.append((arm, name, index, rec, completed, text, key))
    grades = run_gradings(list(keys), rows, graders, workers)
    graded = {arm: {name: {} for name in sets} for arm, sets in loaded.items()}
    for arm, name, index, rec, completed, text, key in plan:
        grade = grades[key]
        graded[arm][name][index] = dict(
            dataset=name, index=index, task_id=task_id(rows[name][index]), input_hash=rec['input_hash'],
            output_tokens=rec['output_tokens'], completed=completed, completed_flag=bool(rec['completed']),
            passed=bool(grade.get('passed')), status=grade.get('status'), predicted=grade.get('predicted'),
            expected=grade.get('expected'), **record_metrics(rec),
            grade={k: v for k, v in grade.items() if k not in ('passed', 'status', 'predicted', 'expected')},
            text=text)
    return graded, len(keys)


# ---------------------------------------------------------------- statistics

def pair_indices(graded, x, y, name, completed_only=False):
    """Sorted indices that both arms hold (and, if asked, where both outputs completed)."""
    gx, gy = graded[x][name], graded[y][name]
    both = sorted(set(gx) & set(gy))
    if completed_only:
        both = [i for i in both if gx[i]['completed'] and gy[i]['completed']]
    return both


def comparison(graded, x, y, datasets, completed_only=False):
    """Paired pass/fail statistics of arm x against arm y, per set and pooled (stratified bootstrap)."""
    xs, ys = {}, {}
    for name in datasets:
        idx = pair_indices(graded, x, y, name, completed_only)
        xs[name] = [graded[x][name][i]['passed'] for i in idx]
        ys[name] = [graded[y][name][i]['passed'] for i in idx]
    out = {name: C.paired({name: xs[name]}, {name: ys[name]}) for name in datasets}
    out['pooled'] = C.paired(xs, ys)
    return out


def pairing(graded, x, y, datasets):
    """Per set: prompts in both arms, prompts dropped because one arm lacks them, and both-completed prompts."""
    out = {}
    for name in datasets:
        gx, gy = set(graded[x][name]), set(graded[y][name])
        out[name] = dict(paired=len(gx & gy), x_only=len(gx - gy), y_only=len(gy - gx),
                         both_completed=len(pair_indices(graded, x, y, name, True)))
    out['pooled'] = {k: sum(out[n][k] for n in datasets) for k in out[datasets[0]]} if datasets else {}
    return out


def noninferiority(stats, margins=NI_MARGINS):
    """For each margin m: is the lower 95% bound of the difference strictly above -m? None if there is no bound."""
    low = stats.get('ci_low')
    return {f'-{round(100 * m)}': None if low is None else bool(low > -m + 1e-12) for m in margins}


# Columns of the efficiency matrix (one row per paired prompt).
EFF_COLUMNS = ('rule_committed', 'rule_rounds', 'strict_committed', 'strict_rounds', 'rule_tokens', 'strict_tokens')


def _ratios(sums):
    """sums[..., column] -> the three ratios (rule over strict). Division by zero gives nan or inf."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return dict(tokens_per_round=(sums[..., 0] / sums[..., 1]) / (sums[..., 2] / sums[..., 3]),
                    rounds=sums[..., 1] / sums[..., 3], length=sums[..., 4] / sums[..., 5])


def ratio_bootstrap(strata, resamples=C.BOOTSTRAP_RESAMPLES, seed=C.BOOTSTRAP_SEED, chunk=RESAMPLE_CHUNK):
    """Percentile 95% CIs of the ratios of sums. Resample prompts within each stratum (paired: whole rows)."""
    strata = [np.asarray(s, dtype=float) for s in strata if len(s)]
    if not strata:
        return {k: (None, None) for k in ('tokens_per_round', 'rounds', 'length')}
    rng = np.random.default_rng(seed)
    sums = np.zeros((resamples, len(EFF_COLUMNS)))
    for s in strata:
        for lo in range(0, resamples, chunk):
            hi = min(lo + chunk, resamples)
            idx = rng.integers(0, len(s), size=(hi - lo, len(s)))
            sums[lo:hi] += s[idx].sum(axis=1)
    out = {}
    for key, values in _ratios(sums).items():
        values = values[np.isfinite(values)]
        out[key] = (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if len(values) else (None, None)
    return out


def _value(x):
    return float(x) if np.isfinite(x) else None


def efficiency_cell(rows_by_set, rule_recs, strict_recs):
    """Efficiency of the paired prompts of one or more sets. Pool by sums over prompts."""
    matrix = [m for m in rows_by_set if len(m)]
    total = np.sum([m.sum(axis=0) for m in matrix], axis=0) if matrix else np.zeros(len(EFF_COLUMNS))
    point = {k: _value(v) for k, v in _ratios(total).items()}
    ci = ratio_bootstrap(rows_by_set)

    def adm_stats(recs):
        committed = sum(r['committed_tokens'] for r in recs)
        n_adm = sum(r['admissions'] for r in recs)
        return dict(admissions=n_adm, committed_tokens=committed,
                    admissions_per_100=100.0 * n_adm / committed if committed else None,
                    mean_omega=sum(r['omega_sum'] for r in recs) / n_adm if n_adm else None,
                    kl_eq_per_token=sum(r['kl_sum'] for r in recs) / committed if committed else None)

    n = int(sum(len(m) for m in rows_by_set))
    sums = dict(zip(EFF_COLUMNS, (float(v) for v in total)))
    return dict(n=n, sums=sums,
                tokens_per_round_rule=sums['rule_committed'] / sums['rule_rounds'] if sums['rule_rounds'] else None,
                tokens_per_round_strict=sums['strict_committed'] / sums['strict_rounds'] if sums['strict_rounds'] else None,
                tokens_per_round_ratio=point['tokens_per_round'], tokens_per_round_ci=ci['tokens_per_round'],
                rounds_ratio=point['rounds'], rounds_ci=ci['rounds'],
                length_ratio=point['length'], length_ci=ci['length'],
                rule=adm_stats(rule_recs), strict=adm_stats(strict_recs))


def efficiency(graded, rule, strict, datasets):
    """Rule over strict on the paired prompts: tokens per round, rounds and length ratios; admission rates."""
    mats, rule_recs, strict_recs, out = {}, {}, {}, {}
    for name in datasets:
        idx = pair_indices(graded, rule, strict, name)
        r = [graded[rule][name][i] for i in idx]
        s = [graded[strict][name][i] for i in idx]
        mats[name] = np.asarray([[a['committed_tokens'], a['rounds'], b['committed_tokens'], b['rounds'],
                                  a['output_tokens'], b['output_tokens']] for a, b in zip(r, s)],
                                dtype=float).reshape(-1, len(EFF_COLUMNS))
        rule_recs[name], strict_recs[name] = r, s
        out[name] = efficiency_cell([mats[name]], r, s)
    out['pooled'] = efficiency_cell([mats[n] for n in datasets], [x for n in datasets for x in rule_recs[n]],
                                    [x for n in datasets for x in strict_recs[n]])
    return out


def first_difference(a, b):
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k
    return min(len(a), len(b))


def consistency(loaded, earlier, datasets, limit=MISMATCH_LIST):
    """Compare full-set outputs with the earlier outputs of the same prompts (matched by input hash).

    A prompt matches if the first min(cap, len(earlier)) tokens of both outputs are equal (cap = the earlier
    max_new_tokens). earlier[arm][set] is the result of load_earlier (None if the file is missing).
    """
    out = {}
    for arm, sets in earlier.items():
        if arm not in loaded:
            continue
        out[arm] = {}
        for name in datasets:
            e = sets.get(name)
            if e is None:
                out[arm][name] = dict(available=False)
                continue
            by_hash = {rec['input_hash']: (index, rec) for index, rec in loaded[arm][name]['records'].items()}
            compared, matches, mismatches = 0, 0, []
            for h, old in e['outputs'].items():
                if h not in by_hash:
                    continue
                index, rec = by_hash[h]
                n = min(e['cap'], len(old))
                new = list(rec['output_ids'][:n])
                compared += 1
                if new == list(old[:n]):
                    matches += 1
                else:
                    mismatches.append(dict(index=index, input_hash=h[:12], first_difference=first_difference(new, old[:n]),
                                           earlier_tokens=len(old), fullset_tokens=len(rec['output_ids'])))
            out[arm][name] = dict(available=True, earlier_run=e['path'], cap=e['cap'], earlier_prompts=len(e['outputs']),
                                  compared=compared, matches=matches, mismatch_count=len(mismatches),
                                  mismatches=mismatches[:limit])
    return out


def discordant(graded, rule, strict, datasets):
    """The paired prompts where the rule and strict outputs differ in pass/fail."""
    out = []
    for name in datasets:
        for i in pair_indices(graded, rule, strict, name):
            r, s = graded[rule][name][i], graded[strict][name][i]
            if r['passed'] != s['passed']:
                out.append(dict(dataset=name, index=i, task_id=r['task_id'], strict_status=s['status'],
                                rule_status=r['status'], strict_passed=s['passed'], rule_passed=r['passed'],
                                strict_tokens=s['output_tokens'], rule_tokens=r['output_tokens'],
                                strict_completed=s['completed'], rule_completed=r['completed'],
                                rule_admissions=r['admissions']))
    return out


def coverage(loaded, graded, datasets, set_sizes):
    out = {}
    for arm, sets in loaded.items():
        out[arm] = {}
        for name in datasets:
            info, recs = sets[name], graded[arm][name].values()
            out[arm][name] = dict(prompts=len(info['records']), set_size=set_sizes.get(name),
                                  completed=sum(r['completed'] for r in recs), files=info['files'], lines=info['lines'],
                                  broken=info['broken'], duplicates=info['duplicates'],
                                  duplicates_differ=info['duplicates_differ'],
                                  completed_flag_differs=sum(r['completed'] != r['completed_flag'] for r in recs),
                                  metrics_mismatch=sum(r['metrics_mismatch'] for r in recs))
        out[arm]['pooled'] = {k: sum(out[arm][n][k] or 0 for n in datasets)
                              for k in ('prompts', 'set_size', 'completed', 'lines', 'broken', 'duplicates',
                                        'duplicates_differ', 'completed_flag_differs', 'metrics_mismatch')}
    return out


def accuracy(graded, datasets):
    table = {}
    for arm, sets in graded.items():
        cells = {}
        for name in datasets:
            recs = list(sets[name].values())
            n = len(recs)
            cells[name] = dict(n=n, passed=sum(r['passed'] for r in recs), completed=sum(r['completed'] for r in recs),
                               statuses=C._count(r['status'] for r in recs))
        pooled = {k: sum(cells[n][k] for n in datasets) for k in ('n', 'passed', 'completed')}
        cells['pooled'] = pooled
        for c in cells.values():
            c['accuracy'] = c['passed'] / c['n'] if c['n'] else None
        table[arm] = cells
    return table


# ---------------------------------------------------------------- report

def reference_comparison(graded, rule, reference, datasets):
    """A rule against the reference rule on their paired prompts: accuracy and efficiency (rule over reference)."""
    return dict(pairing=pairing(graded, rule, reference, datasets),
                all=comparison(graded, rule, reference, datasets),
                efficiency=efficiency(graded, rule, reference, datasets))


def _le(x, limit):
    return None if x is None else bool(x <= limit + 1e-12)


def gates(report, rule, datasets):
    """The gates and O1 rounds criteria of proposal section 5 that the full sets measure, for one rule.

    gate 2: diff >= -1 point on each set; gate 4: length ratio <= 1.05 on each set; gate 1 (full-set
    proxy): pooled admissions per 100 committed tokens <= 2.8; O1: rounds against strict <= 0.90 with
    the upper 95 % bound < 0.95, and (with a reference) rounds against the reference <= 0.97.
    """
    main, eff = report['main'][rule]['all'], report['efficiency'][rule]
    diffs = {n: main[n]['diff'] for n in datasets}
    lengths = {n: eff[n]['length_ratio'] for n in datasets}
    pooled = eff['pooled']
    adm = pooled['rule']['admissions_per_100']
    out = dict(gate2=dict(per_set=diffs, ok=all(d is not None and d >= GATE_ACC - 1e-12 for d in diffs.values())),
               gate4=dict(per_set=lengths, ok=all(x is not None and x <= GATE_LENGTH + 1e-12 for x in lengths.values())),
               gate1_fullset=dict(admissions_per_100=adm, ok=_le(adm, GATE_ADM)),
               rounds_vs_strict=dict(ratio=pooled['rounds_ratio'], ci=pooled['rounds_ci'],
                                     ok=bool(_le(pooled['rounds_ratio'], O1_ROUNDS) and pooled['rounds_ci'][1] is not None
                                             and pooled['rounds_ci'][1] < O1_ROUNDS_CI)))
    ref = report.get('reference')
    if ref and rule != ref and rule in report.get('vs_reference', {}):
        r = report['vs_reference'][rule]['efficiency']['pooled']
        ref_adm = r['strict']['admissions_per_100']
        out['rounds_vs_reference'] = dict(ratio=r['rounds_ratio'], ci=r['rounds_ci'],
                                          ok_point=_le(r['rounds_ratio'], O1_VS_REFERENCE),
                                          ci_below_1=None if r['rounds_ci'][1] is None else bool(r['rounds_ci'][1] < 1.0),
                                          ci_below_o1=None if r['rounds_ci'][1] is None
                                          else bool(r['rounds_ci'][1] < O1_VS_REFERENCE),
                                          admissions_per_100=r['rule']['admissions_per_100'],
                                          reference_admissions_per_100=ref_adm,
                                          admission_rate_ratio=(r['rule']['admissions_per_100'] / ref_adm
                                                                if ref_adm and r['rule']['admissions_per_100'] is not None
                                                                else None),
                                          accuracy_diff=report['vs_reference'][rule]['all']['pooled']['diff'],
                                          accuracy_ci=[report['vs_reference'][rule]['all']['pooled']['ci_low'],
                                                       report['vs_reference'][rule]['all']['pooled']['ci_high']])
    return out


def evaluate(loaded, strict, rules, datasets, decode, graders, rows, manifest=None, earlier=None, missing=(),
             workers=MAX_WORKERS, now=None, run_dir=None, reference=None, base=None):
    """Grade and compare. loaded comes from load_arms; rows[set][i] is the HF row of cache line i.

    ``reference``: a rule that every other rule is also compared with (D3: the best fixed rule).
    ``base``: dict(run_dir, arms, manifest_differences) when some arms come from a second directory."""
    set_sizes = {name: len(rows[name]) for name in datasets}
    for arm, sets in loaded.items():
        for name in datasets:
            bad = [i for i in sets[name]['records'] if not 0 <= i < set_sizes[name]]
            if bad:
                raise ValueError(f'{arm}/{name}: index {bad[0]} is outside the set (size {set_sizes[name]})')
    check_hashes_across_arms(loaded, datasets)
    graded, unique = grade_records(loaded, rows, decode, graders, workers)
    manifest = manifest or {}
    compared = [r for r in rules if r in loaded] if strict in loaded else []
    report = dict(generated=C.generated_stamp(now), run_dir=str(run_dir) if run_dir else None, strict=strict,
                  rules=list(rules), compared_rules=compared, arms_present=list(loaded), missing=list(missing),
                  datasets=list(datasets), set_sizes=set_sizes,
                  max_new_tokens=manifest_value(manifest, 'max_new_tokens'),
                  manifest_arms=manifest_value(manifest, 'arms'),
                  graded_outputs=sum(len(v) for sets in graded.values() for v in sets.values()), unique_gradings=unique,
                  grader_errors=sum(r['status'] == 'grader-error' for sets in graded.values()
                                    for v in sets.values() for r in v.values()),
                  coverage=coverage(loaded, graded, datasets, set_sizes),
                  accuracy=accuracy(graded, datasets),
                  pairing={r: pairing(graded, r, strict, datasets) for r in compared},
                  main={r: dict(all=comparison(graded, r, strict, datasets),
                                both_completed=comparison(graded, r, strict, datasets, True)) for r in compared},
                  efficiency={r: efficiency(graded, r, strict, datasets) for r in compared},
                  consistency=consistency(loaded, earlier or {}, datasets),
                  discordant={r: discordant(graded, r, strict, datasets) for r in compared})
    report['noninferiority'] = {r: dict(all=noninferiority(report['main'][r]['all']['pooled']),
                                        both_completed=noninferiority(report['main'][r]['both_completed']['pooled']))
                                for r in compared}
    if base:
        report['base'] = dict(base)
    if reference is not None:
        if reference not in rules:
            raise ValueError(f'the reference {reference} must be one of the rules')
        report['reference'] = reference
        others = [r for r in compared if r != reference] if reference in compared else []
        report['vs_reference'] = {r: reference_comparison(graded, r, reference, datasets) for r in others}
        report['gates'] = {r: gates(report, r, datasets) for r in compared}
    report['how_to_read'] = how_to_read(report)
    return report, graded


def pct(x):
    return C.pct(x)


def cell_acc(c):
    return f'{c["passed"]}/{c["n"]} ({pct(c["accuracy"])}%)' if c['n'] else '-'


def ratio(x, ci=None):
    if x is None:
        return '-'
    text = f'x{x:.3f}'
    if ci and ci[0] is not None:
        text += f' [{ci[0]:.3f}, {ci[1]:.3f}]'
    return text


def num(x, digits=3):
    return '-' if x is None else f'{x:.{digits}f}'


def yes_no(x):
    return '-' if x is None else ('yes' if x else 'no')


def fmt_arms(arms):
    """Show the manifest arms as names (a list of names, a list of dicts with 'name', or a dict)."""
    if arms is None:
        return '-'
    if isinstance(arms, dict):
        arms = list(arms)
    if isinstance(arms, list):
        return ', '.join(str(a.get('name', a) if isinstance(a, dict) else a) for a in arms)
    return str(arms)


def render(report):
    datasets, strict, rules = report['datasets'], report['strict'], report['compared_rules']
    cap = report['max_new_tokens']
    cap_text = cap if cap is not None else 'unknown (no manifest value)'
    title = ('# vd-v1 full-set correctness: do the admission rules keep answers correct?' if not report.get('reference')
             else f'# vd-v1 D3 full-set correctness: the judge arms against strict DFlash and `{report["reference"]}`')
    out = [title, '',
           f'Generated {report["generated"]} by `scripts/vd_v1_fullset_grade.py`.', '',
           f'- Run directory: `{report["run_dir"]}`. Strict arm: `{strict}`. Rule arms: '
           + ', '.join(f'`{r}`' for r in report['rules']) + '.',
           f'- Arms in the manifest: {fmt_arms(report["manifest_arms"])}. '
           f'max_new_tokens (cap): {cap_text}.']
    if report.get('base'):
        b = report['base']
        out += [f'- Arms from a second run directory, `{b["run_dir"]}`: ' + ', '.join(f'`{x}`' for x in b['arms'])
                + '. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset '
                'revisions' + ('; other differences: ' + '; '.join(b['manifest_differences']['other']) + '.'
                               if b['manifest_differences']['other'] else '; no other difference in versions, GPU or host.')]
    out += ['- Sets: ' + ', '.join(f'{n} ({report["set_sizes"][n]})' for n in datasets) + '.',
           '- Sets: ' + ', '.join(f'{n} ({report["set_sizes"][n]})' for n in datasets) + '.',
           f'- Graded outputs: {report["graded_outputs"]} ({report["unique_gradings"]} unique gradings; identical outputs '
           'for the same prompt are graded once). Grader errors: ' + str(report['grader_errors']) + '.',
           '- Math: last `\\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. '
           'Code: `scripts/code_grading.py` in the bwrap sandbox.',
           '- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.']
    if report['missing']:
        out.append('- **Partial input** (`--allow-partial`): missing ' + ', '.join(f'`{m}`' for m in report['missing']) + '.')
    out += ['', '## How to read', '', report['how_to_read'], '']

    # 1. Coverage
    out += ['## 1. Coverage', '',
            f'Cells: prompts present / set size, then completed outputs (a stop token within the cap of {cap_text} tokens) '
            'in brackets.', '', '| arm | ' + ' | '.join(datasets) + ' | pooled |', '|---|' + '---:|' * (len(datasets) + 1)]
    for arm, cells in report['coverage'].items():
        out.append(f'| {arm} | ' + ' | '.join(f'{cells[n]["prompts"]}/{cells[n]["set_size"]} [{cells[n]["completed"]}]'
                                              for n in datasets + ['pooled']) + ' |')
    out += ['', 'Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; '
            '"differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token '
            'check, records whose efficiency fields disagree with their acceptance lengths.', '',
            '| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm, cells in report['coverage'].items():
        for n in datasets:
            c = cells[n]
            out.append(f'| {arm} | {n} | {len(c["files"])} | {c["lines"]} | {c["broken"]} | {c["duplicates"]} '
                       f'({c["duplicates_differ"]}) | {c["completed_flag_differs"]} | {c["metrics_mismatch"]} |')
    if rules:
        out += ['', f'Pairing with `{strict}`: paired = prompts in both arms (all comparisons use only these); '
                'rule only / strict only = prompts dropped because the other arm lacks them.', '',
                '| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |',
                '|---|---|---:|---:|---:|---:|']
        for r in rules:
            for n in datasets + ['pooled']:
                c = report['pairing'][r][n]
                label = f'**{n}**' if n == 'pooled' else n
                out.append(f'| {r} | {label} | {c["paired"]} | {c["x_only"]} | {c["y_only"]} | {c["both_completed"]} |')
    out += ['']

    # 2. Accuracy
    out += ['## 2. Accuracy per arm and set', '',
            'Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different '
            'prompts; section 3 compares paired prompts only.', '',
            '| arm | ' + ' | '.join(datasets) + ' | pooled |', '|---|' + '---:|' * (len(datasets) + 1)]
    for arm, cells in report['accuracy'].items():
        out.append(f'| {arm} | ' + ' | '.join(cell_acc(cells[n]) for n in datasets + ['pooled']) + ' |')
    out += ['', 'Grade status counts:', '', '| arm | set | statuses |', '|---|---|---|']
    for arm, cells in report['accuracy'].items():
        for n in datasets:
            out.append(f'| {arm} | {n} | ' + (', '.join(f'{k}: {v}' for k, v in cells[n]['statuses'].items()) or '-') + ' |')
    out += ['']

    # 3. Main comparison
    out += ['## 3. Main comparison: each rule vs strict (paired)', '',
            'diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts '
            f'({C.BOOTSTRAP_RESAMPLES:,} resamples, seed {C.BOOTSTRAP_SEED}; pooled: stratified by set). '
            'McNemar: exact two-sided test on the discordant counts.', '']
    for r in rules:
        out += [f'### {r}: all paired prompts', '']
        out += C.paired_table(report['main'][r]['all'], datasets, 'rule', 'strict')
        out += ['', f'### {r}: paired prompts where both outputs completed', '']
        out += C.paired_table(report['main'][r]['both_completed'], datasets, 'rule', 'strict')
        out += ['']
    if rules:
        out += ['Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, '
                'approximation 2.8 x sqrt(q/n) with q = observed discordance rate):', '']
        for r in rules:
            s = report['main'][r]['all']['pooled']
            if s['n']:
                out.append(f'- {r}: q = {100 * s["discordant_rate"]:.1f}% ({s["x_only"] + s["y_only"]} of {s["n"]}), '
                           f'MDE = {pct(s["mde80"])} points.')
        out += ['']

    # 4. Non-inferiority
    out += ['## 4. Non-inferiority reading', '',
            'Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? '
            '"yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). '
            'The report gives all three margins and does not select one.', '',
            '| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |',
            '|---|---|---:|---:|---|---|---|---|']
    for r in rules:
        for part, label in (('all', 'all paired'), ('both_completed', 'both completed')):
            s = report['main'][r][part]['pooled']
            ni = report['noninferiority'][r][part]
            ci = '-' if s['ci_low'] is None else f'[{100 * s["ci_low"]:+.1f}, {100 * s["ci_high"]:+.1f}]'
            out.append(f'| {r} | {label} | {s["n"]} | {C.signed(s["diff"])} | {ci} | {yes_no(ni["-1"])} | '
                       f'{yes_no(ni["-2"])} | {yes_no(ni["-3"])} |')
    out += ['']

    # 5. Efficiency
    out += ['## 5. Efficiency on the paired prompts', '',
            'Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / '
            'sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule '
            'output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts '
            f'({C.BOOTSTRAP_RESAMPLES:,} resamples, seed {C.BOOTSTRAP_SEED}; pooled: stratified by set). '
            'adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; '
            'KL-eq/token is weighted by committed tokens.', '']
    for r in rules:
        out += [f'### {r}', '',
                '| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | '
                'length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |',
                '|---|---:|---:|---:|---|---|---|---:|---:|---:|']
        for n in datasets + ['pooled']:
            e = report['efficiency'][r][n]
            label = f'**{n}**' if n == 'pooled' else n
            out.append(f'| {label} | {e["n"]} | {num(e["tokens_per_round_strict"])} | {num(e["tokens_per_round_rule"])} | '
                       f'{ratio(e["tokens_per_round_ratio"], e["tokens_per_round_ci"])} | '
                       f'{ratio(e["rounds_ratio"], e["rounds_ci"])} | {ratio(e["length_ratio"], e["length_ci"])} | '
                       f'{num(e["rule"]["admissions_per_100"], 2)} | {num(e["rule"]["mean_omega"], 2)} | '
                       f'{num(e["rule"]["kl_eq_per_token"], 5)} |')
        strict_adm = report['efficiency'][r]['pooled']['strict']['admissions']
        out += ['', f'Strict admissions on these prompts: {strict_adm} (expected 0).', '']

    # 6. Consistency
    out += ['## 6. Consistency with the earlier 32-prompt runs', '',
            'For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of '
            'the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / '
            'compared (earlier prompts). A mismatch does not stop the script.', '']
    if report['consistency']:
        out += ['| arm | earlier run | ' + ' | '.join(datasets) + ' |', '|---|---|' + '---:|' * len(datasets)]
        for arm, cells in report['consistency'].items():
            runs = sorted({str(Path(c['earlier_run']).parent.name) for c in cells.values() if c.get('available')})
            row = []
            for n in datasets:
                c = cells[n]
                row.append(f'{c["matches"]}/{c["compared"]} ({c["earlier_prompts"]})' if c.get('available') else 'no file')
            out.append(f'| {arm} | {", ".join(runs) or "-"} | ' + ' | '.join(row) + ' |')
        firsts = [(arm, n, m) for arm, cells in report['consistency'].items() for n in datasets
                  for m in cells[n].get('mismatches', [])]
        out += ['', 'First mismatches (arm, set, index, hash prefix, first differing token, tokens earlier -> full set): '
                + ('; '.join(f'{a} {n}[{m["index"]}] {m["input_hash"]} at {m["first_difference"]}, '
                             f'{m["earlier_tokens"]} -> {m["fullset_tokens"]}' for a, n, m in firsts) or 'none') + '.']
    else:
        out.append('No earlier run was compared.')
    out += ['']

    # 7. Discordant prompts
    out += ['## 7. Discordant prompts (rule vs strict)', '',
            'Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.', '']
    for r in rules:
        items = report['discordant'][r]
        gained = sum(d['rule_passed'] for d in items)
        out += [f'### {r} ({len(items)}: {gained} rule only, {len(items) - gained} strict only)', '']
        if items:
            out += ['| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |',
                    '|---|---:|---|---|---|---|---:|']
            for d in items:
                done = f'{"yes" if d["strict_completed"] else "no"} / {"yes" if d["rule_completed"] else "no"}'
                out.append(f'| {d["dataset"]} | {d["index"]} | {d["task_id"] if d["task_id"] is not None else "-"} | '
                           f'{d["strict_status"]} -> {d["rule_status"]} | {d["strict_tokens"]} -> {d["rule_tokens"]} | '
                           f'{done} | {d["rule_admissions"]} |')
        else:
            out.append('None.')
        out += ['']
    if report.get('reference'):
        out += render_reference(report)
    return '\n'.join(out)


def yes_no_dash(x):
    return '-' if x is None else ('yes' if x else 'no')


def render_reference(report):
    """Sections 8-10 (with --reference): each rule against the reference rule, admission rates, gates and O1."""
    datasets, ref = report['datasets'], report['reference']
    if ref not in report['efficiency']:
        return [f'## 8. Reference rule `{ref}`', '', 'The reference arm or the strict arm is missing; no comparison.', '']
    others = list(report['vs_reference'])
    out = [f'## 8. Each arm against the reference rule `{ref}` (paired)', '',
           f'diff = arm - `{ref}`, in points; ratios are arm over `{ref}`. The statistics are the ones of sections 3 '
           'and 5 (paired percentile bootstrap over prompts, stratified by set for the pooled row; exact McNemar). The '
           f'O1 rounds criterion of proposal section 5 is a rounds ratio of at most x{O1_VS_REFERENCE:.2f} against the '
           'best fixed rule at the same admission rate (section 9 shows the rates).', '']
    for r in others:
        v = report['vs_reference'][r]
        out += [f'### {r} against {ref}: accuracy', '']
        out += C.paired_table(v['all'], datasets, 'arm', 'ref')
        out += ['', f'### {r} against {ref}: efficiency', '',
                '| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | '
                'length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |',
                '|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|']
        for n in datasets + ['pooled']:
            e = v['efficiency'][n]
            label = f'**{n}**' if n == 'pooled' else n
            out.append(f'| {label} | {e["n"]} | {num(e["tokens_per_round_strict"])} | {num(e["tokens_per_round_rule"])} | '
                       f'{ratio(e["tokens_per_round_ratio"], e["tokens_per_round_ci"])} | '
                       f'{ratio(e["rounds_ratio"], e["rounds_ci"])} | {ratio(e["length_ratio"], e["length_ci"])} | '
                       f'{num(e["strict"]["admissions_per_100"], 2)} | {num(e["rule"]["admissions_per_100"], 2)} | '
                       f'{num(e["strict"]["kl_eq_per_token"], 5)} | {num(e["rule"]["kl_eq_per_token"], 5)} |')
        out += ['']
    # 9. Admission rates
    arms = [ref] + others
    out += ['## 9. Admission rate per arm: is the online rate matched to the reference?', '',
            'Admissions per 100 committed tokens on all prompts of each arm (paired with strict). The judge thresholds '
            f'match the D1 dev count of the gate at 4 nats; this table shows the online rate on the full sets, under the '
            'ledger and with up to 2 admissions per block. Last column: pooled rate / the rate of the reference.', '',
            '| arm | ' + ' | '.join(datasets) + ' | pooled | mean omega | KL-eq/token | rate / reference |',
            '|---|' + '---:|' * (len(datasets) + 4)]
    ref_rate = report['efficiency'][ref]['pooled']['rule']['admissions_per_100']
    for r in arms:
        e = report['efficiency'][r]
        rate = e['pooled']['rule']['admissions_per_100']
        rel = '-' if not ref_rate or rate is None else f'x{rate / ref_rate:.3f}'
        out.append(f'| {r} | ' + ' | '.join(num(e[n]['rule']['admissions_per_100'], 2) for n in datasets)
                   + f' | {num(rate, 2)} | {num(e["pooled"]["rule"]["mean_omega"], 2)} | '
                   f'{num(e["pooled"]["rule"]["kl_eq_per_token"], 5)} | {rel} |')
    out += ['']
    # 10. Gates and O1
    out += ['## 10. Gates and the O1 rounds criteria (computed; the decision is not made here)', '',
            f'- Gate 2: accuracy diff against strict >= {100 * GATE_ACC:+.0f} point on each set (point estimate).',
            f'- Gate 4: length ratio against strict <= x{GATE_LENGTH:.2f} on each set.',
            f'- Gate 1 (proxy): pooled admissions per 100 committed tokens <= {GATE_ADM:g} on the full sets (gate 1 is '
            'defined on the dev prompts).',
            f'- O1 against strict: rounds ratio <= x{O1_ROUNDS:.2f} with the upper 95% bound < {O1_ROUNDS_CI:.2f}.',
            f'- O1 against `{ref}`: rounds ratio <= x{O1_VS_REFERENCE:.2f} (point), and the upper 95% bound below 1 and '
            f'below {O1_VS_REFERENCE:.2f}.',
            '- Gate 3 (paired dev correctness) is not measured by this script. Gate 5 (judge time <= 2% of the round '
            'time) comes from the speed report.', '',
            '| arm | gate 2 (worst set diff) | gate 4 (worst set length) | gate 1 proxy (adm/100) | rounds vs strict [95% CI] '
            f'| O1 vs strict | rounds vs {ref} [95% CI] | <= x{O1_VS_REFERENCE:.2f} | CI < 1 | CI < {O1_VS_REFERENCE:.2f} | '
            f'acc diff vs {ref} [95% CI] (pts) |',
            '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in arms:
        g = report['gates'][r]
        diffs = [d for d in g['gate2']['per_set'].values() if d is not None]
        lengths = [x for x in g['gate4']['per_set'].values() if x is not None]
        worst_d = f'{100 * min(diffs):+.1f}' if diffs else '-'
        worst_l = f'x{max(lengths):.3f}' if lengths else '-'
        row = (f'| {r} | {yes_no_dash(g["gate2"]["ok"])} ({worst_d}) | {yes_no_dash(g["gate4"]["ok"])} ({worst_l}) | '
               f'{yes_no_dash(g["gate1_fullset"]["ok"])} ({num(g["gate1_fullset"]["admissions_per_100"], 2)}) | '
               f'{ratio(g["rounds_vs_strict"]["ratio"], g["rounds_vs_strict"]["ci"])} | '
               f'{yes_no_dash(g["rounds_vs_strict"]["ok"])} | ')
        v = g.get('rounds_vs_reference')
        if v:
            ci = v['accuracy_ci']
            acc = (f'{C.signed(v["accuracy_diff"])} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]' if ci[0] is not None
                   else C.signed(v['accuracy_diff']))
            row += (f'{ratio(v["ratio"], v["ci"])} | {yes_no_dash(v["ok_point"])} | {yes_no_dash(v["ci_below_1"])} | '
                    f'{yes_no_dash(v["ci_below_o1"])} | {acc} |')
        else:
            row += 'reference | - | - | - | - |'
        out.append(row)
    out += ['', 'O1 also needs gate 3 and gate 5 and the paired dev check; O2 holds when a fixed or value-gated rule passes '
            'the gates at rounds <= x0.92 and the judge adds less than 3%. The omega-rank arm is a post-hoc control '
            '(not pre-registered): it shows how much of a judge gain a plain rank by omega gives at the same rate.', '']
    return out


def how_to_read(report):
    rules = report['compared_rules']
    cap = report['max_new_tokens']
    cap_text = f'{cap} tokens' if cap is not None else 'the cap'
    text = ('Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in '
            'points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. ')
    mains = [(r, report['main'][r]['all']['pooled']) for r in rules]
    mains = [(r, s) for r, s in mains if s['n']]
    if mains:
        q = max(s['discordant_rate'] for _, s in mains)
        n = max(s['n'] for _, s in mains)
        text += (f'Pooled over up to {n} paired prompts, with the largest discordance rate seen here ({100 * q:.1f}%), '
                 f'the approximate minimum difference detectable with 80% power at alpha 0.05 is '
                 f'2.8 x sqrt({q:.3f}/{n}) = {pct(2.8 * math.sqrt(q / n))} points (section 3 gives it per rule). '
                 'A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits '
                 'the possible loss; section 4 compares it with margins of 1, 2 and 3 points. ')
    text += (f'An output that reaches no stop token within {cap_text} is cut. A cut output passes only if a correct '
             'answer (or working code) appears before the cut, so long outputs can fail for length alone. The '
             '"both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. '
             'Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio '
             'shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the '
             'full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed '
             'setup, not to a grading error.')
    return text


# ---------------------------------------------------------------- main

def earlier_runs(strict, rules, strict_dir, rule_pattern, datasets):
    """Load the earlier outputs for the consistency check: {arm: {set: load_earlier(...)}}."""
    dirs = {strict: resolve(strict_dir)}
    dirs.update({r: resolve(rule_pattern.format(arm=r)) for r in rules})
    return {arm: {name: load_earlier(d, name) for name in datasets} for arm, d in dirs.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run-dir', default=RUN_DIR, help='full-set run directory (<arm>/<set>.shard<K>of<N>.jsonl)')
    p.add_argument('--strict', default=STRICT, help='the strict arm (reference)')
    p.add_argument('--rules', nargs='+', default=list(RULES), help='the admission-rule arms')
    p.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=DATASETS)
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    p.add_argument('--workers', type=int, default=MAX_WORKERS, help=f'code sandbox concurrency (1-{MAX_WORKERS})')
    p.add_argument('--allow-partial', action='store_true', help='grade what exists if an arm, a set or the manifest is missing')
    p.add_argument('--earlier-strict', default=EARLIER_STRICT, help='earlier 32-prompt run of the strict arm')
    p.add_argument('--earlier-rule-pattern', default=EARLIER_RULE, help='earlier run of a rule arm ({arm} = the arm name)')
    p.add_argument('--skip-consistency', action='store_true', help='do not compare with the earlier 32-prompt runs')
    p.add_argument('--base-run-dir', help='second run directory for the --base-arms (D3: results/vd-v1-fullset)')
    p.add_argument('--base-arms', nargs='+', default=[], help='arms read from --base-run-dir (D3: strict and delta-4)')
    p.add_argument('--reference', help='a rule that every other rule is also compared with (D3: delta-4-k1-m2-ledger)')
    p.add_argument('--output-name', default=OUTPUT_NAME, help='stem of the report files (D3: d3-fullset-correctness)')
    a = p.parse_args(argv)
    if not 1 <= a.workers <= MAX_WORKERS:
        p.error(f'--workers must be 1-{MAX_WORKERS}: the machine is shared')
    if a.strict in a.rules or len(set(a.rules)) != len(a.rules):
        p.error('--rules must be distinct and must not contain the --strict arm')
    if bool(a.base_run_dir) != bool(a.base_arms):
        p.error('--base-run-dir and --base-arms go together')
    if any(x not in [a.strict] + a.rules for x in a.base_arms):
        p.error('--base-arms must be the --strict arm or --rules')
    if a.reference is not None and a.reference not in a.rules:
        p.error('--reference must be one of --rules')
    if not re.fullmatch(r'[A-Za-z0-9._-]+', a.output_name):
        p.error('--output-name must be a plain file stem')
    run_dir, output = resolve(a.run_dir), resolve(a.output_dir)
    base_dir = resolve(a.base_run_dir) if a.base_run_dir else None
    if not run_dir.is_dir():
        raise SystemExit(f'error: run directory {run_dir} does not exist')
    if base_dir is not None and not base_dir.is_dir():
        raise SystemExit(f'error: base run directory {base_dir} does not exist')

    cache_lines = {}
    for name in a.datasets:
        cache = common.DATA / 'dflash-cache' / f'{name}.jsonl'
        cache_lines[name] = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    base = None
    try:
        manifest = load_manifest(run_dir, a.allow_partial)
        loaded, missing = load_two_dirs(run_dir, base_dir, [a.strict] + a.rules, a.base_arms, a.datasets,
                                        a.allow_partial, {n: len(lines) for n, lines in cache_lines.items()})
        check_hashes_across_arms(loaded, a.datasets)
        if base_dir is not None:
            base_manifest = load_manifest(base_dir, a.allow_partial)
            diff = compare_manifests(manifest, base_manifest) if manifest and base_manifest else \
                dict(fatal=[], other=['a manifest is missing (--allow-partial)'])
            if diff['fatal']:
                raise ValueError(f'{run_dir} and {base_dir} differ in ' + '; '.join(diff['fatal']))
            base = dict(run_dir=str(base_dir), arms=list(a.base_arms), manifest_differences=diff)
            for d in diff['other']:
                print(f'note: the run directories differ in {d}', flush=True)
    except (MissingInput, ValueError) as exc:
        raise SystemExit(f'error: {exc}') from exc
    for m in missing:
        print(f'warning: missing {m}', flush=True)

    graders = dict(answer_grading.GRADERS)
    if any(name in CODE_SETS for name in a.datasets):
        graders.update(C.code_graders())

    rows, turns, revisions = {}, {}, {}
    for name in a.datasets:
        rows[name], revisions[name] = C.load_rows(name)
        turns[name] = check_alignment(name, rows[name], cache_lines[name])
        print(f'{name}: {len(rows[name])} cache lines equal the rebuilt HF turns', flush=True)
    saved = manifest_value(manifest, 'dataset_revisions') or {}
    for name in a.datasets:
        if saved.get(name) is not None and saved[name] != revisions[name]:
            raise SystemExit(f'error: {name}: the run used revision {saved[name]}, not {revisions[name]}')

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
    try:
        checked = check_input_hashes(loaded, turns, lambda turn: C.input_hash(tokenizer, turn))
    except ValueError as exc:
        raise SystemExit(f'error: {exc}') from exc
    print(f'{checked} input hashes equal the rebuilt prompts', flush=True)

    earlier = {} if a.skip_consistency else earlier_runs(a.strict, a.rules, a.earlier_strict, a.earlier_rule_pattern,
                                                         a.datasets)

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    report, graded = evaluate(loaded, a.strict, a.rules, a.datasets, decode, graders, rows, manifest=manifest,
                              earlier=earlier, missing=missing, workers=a.workers, run_dir=run_dir,
                              reference=a.reference, base=base)
    report['dataset_revisions'] = revisions
    name = a.output_name
    for arm, sets in graded.items():
        recs = [r for n in a.datasets for r in sets[n].values()]
        common.write_json(output / name / f'grades-{arm}.json',
                          dict(arm=arm, strict=a.strict, run_dir=str(base_dir if arm in a.base_arms else run_dir),
                               generated=report['generated'], datasets=a.datasets, records=recs))
    common.write_json(output / f'{name}.json', report)
    (output / f'{name}.md').write_text(render(report))
    print(f'Wrote {output / (name + ".md")}', flush=True)


if __name__ == '__main__':
    main()
