"""vd-v1 stage D1, CPU side: grade the strict records and the single-admission branches, and write the labels.

Inputs (written by the D1 generator on praj; schema in docs/verifier-drift-vd-v1-proposal-2026-10-27.md):
- ``<data>/vd-v1-d1/prompts.jsonl``: one prompt per line (prompt_id, domain, split, answer, test_list,
  test_setup_code, alias_function, ...).
- ``<d1-dir>/manifest.json``: settings (tiers, branches, label_max_gap, ...). Optional.
- ``<d1-dir>/record/<split>/shard<K>of<N>.jsonl``: the strict record of each prompt (output_ids,
  acceptance_lengths, rounds, candidates).
- ``<d1-dir>/branch/shard<K>of<N>.jsonl``: one branch per line (train prompts only). A branch is the official
  decoder, strict except one admission (candidate ``cid``) in round ``round``.

Merging. The script reads the shards in shard order. It drops lines that are not complete JSON records (a run
can stop in the middle of a line) and counts them. For a duplicate key (record: prompt_id; branch: prompt_id
and cid), the last line wins, and the script counts the duplicates.

Grading. The script cuts each output at the first stop id and decodes it with the target tokenizer
(``skip_special_tokens``). gsm8k: ``answer_grading.grade_gsm8k`` with dict(answer=answer) (the full reference
text that ends in '#### N'; an answer with no '####' gets the prefix '#### '). math:
``answer_grading.grade_math500`` with dict(answer=answer) (the last box content of the reference; an answer that
holds a box gives its last box). mbpp: ``code_grading.grade_mbpp`` in the bwrap sandbox, with the row of
``vd_v1_fullset_grade`` (reference code, test_list, test_imports = [test_setup_code], so the program starts with
the setup string as it is, as in mdpd_checks.check_answer) and its function-name alias handling
(``mdpd_checks.alias_preamble`` with the extensions of ``code_grading``). Model code runs only in the sandbox,
in at most 8 parallel workers. Math grading runs in this thread. The cache ``d1-grades.jsonl`` keeps one row
per (prompt_id, 'strict' or cid) with the sha256 of the decoded text. A rerun grades only the keys that are
not in the cache or whose text changed. Identical texts of one prompt are graded once.

Exclusions (counted, first reason only): no prompt row, no strict record, admitted False, prefix_identical
False, no candidate with that cid in the strict record, incl_prob missing or not above 0.

Labels (one row per branch; j = the branch round; L = output length in tokens, stop token included):
- strict_pass, branch_pass; d_correct = branch_pass - strict_pass (-1, 0 or +1). This is the primary target.
- d_rounds_total = rounds_strict - rounds_branch (positive: the branch needs fewer rounds; rounds 0..j-1 are
  the same in both). d_len = L_branch - L_strict.
- value_k8 = tokens the branch commits in rounds j..j+7 minus tokens strict commits in rounds j..j+7. Each
  side counts committed tokens (acceptance lengths, bonus token included) cut at its own output end.
  downstream_k8 = value_k8 - (omega + 1): the part that comes after the admission round.
- y_prereg = branch_pass and d_rounds_total >= 0 (the label of proposal section 4.4; reported, not trained).
- Diagnostics (counted, not excluded): the first j acceptance lengths or the first committed tokens of the
  branch differ from strict; the admission round does not commit omega + 1 more tokens than strict.

Report: counts by domain and gap tier; strict accuracy; harm rate P(d = -1 | strict pass) and help rate
P(d = +1 | strict fail); mean d_correct (points per admission), d_rounds_total, value_k8, downstream_k8 and
d_len by domain and by tier. Each value is given with IPW weights 1/incl_prob (the natural candidate
distribution) and unweighted, with 95% cluster-bootstrap CIs over prompts (prompts drawn with replacement
inside each domain; 2000 resamples, seed 0).

Outputs (default ``results/vd-v1``): ``d1-grades.jsonl`` (cache), ``d1-labels.jsonl``, ``d1-labels.md`` and
``d1-labels.json``.
"""
import os

os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import common
import answer_grading
import vd_v1_correctness as C

D1_DIR = 'results/vd-v1-d1'
OUTPUT_DIR = 'results/vd-v1'
GRADES_NAME = 'd1-grades.jsonl'
LABELS_NAME = 'd1-labels'
DOMAINS = ('gsm8k', 'math', 'mbpp')
CODE_DOMAINS = ('mbpp',)
STOP_IDS = C.STOP_IDS
MAX_WORKERS = C.MAX_WORKERS
TIERS = (0, 1, 2, 4, 8)  # gap tier edges (nats); tier k = [TIERS[k], TIERS[k + 1]), the last tier is closed
VALUE_K = 8
RESAMPLES = 2000
SEED = 0
SHARD_RE = re.compile(r'^shard(?P<k>\d+)of(?P<n>\d+)\.jsonl$')
RECORD_REQUIRED = ('prompt_id', 'domain', 'output_ids', 'acceptance_lengths', 'candidates')
BRANCH_REQUIRED = ('prompt_id', 'cid', 'round', 'output_ids', 'acceptance_lengths')
# Candidate fields copied into each label row. The first nine are the scalars of admission.block_features.
CANDIDATE_FIELDS = ('gap', 'best_logp', 'logp_c', 'entropy', 'rank_log', 'position', 'omega', 'class_c', 'class_r',
                    'p_argmax', 'kl_eq', 't', 'token_c', 'token_r')
METRICS = ('d_correct', 'd_rounds_total', 'value_k8', 'downstream_k8', 'd_len')
EXCLUSIONS = ('no_prompt', 'no_record', 'not_admitted', 'prefix_not_identical', 'no_candidate', 'bad_incl_prob')


class MissingInput(FileNotFoundError):
    """A D1 directory or a required input file does not exist."""


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else common.ROOT / path


def show(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(common.ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------- inputs

def shard_files(directory):
    """Return the shard files of a directory in shard order (N, then K)."""
    found = []
    for path in Path(directory).glob('shard*of*.jsonl'):
        m = SHARD_RE.match(path.name)
        if m:
            found.append((int(m['n']), int(m['k']), path.name, path))
    return [f[-1] for f in sorted(found)]


def read_shards(files, key_fn, required):
    """Merge JSONL shards. Return dict(records={key: rec}, files, lines, broken, duplicates)."""
    records, lines, broken, duplicates = {}, 0, 0, 0
    for path in files:
        text = Path(path).read_bytes().decode('utf-8', errors='replace')
        for line in text.splitlines():
            if not line.strip():
                continue
            lines += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                broken += 1
                continue
            if not isinstance(rec, dict) or any(k not in rec for k in required):
                broken += 1
                continue
            key = key_fn(rec)
            duplicates += key in records
            records[key] = rec
    return dict(records=records, files=[Path(f).name for f in files], lines=lines, broken=broken,
                duplicates=duplicates)


def load_prompts(path):
    path = Path(path)
    if not path.is_file():
        raise MissingInput(f'{path} does not exist')
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row['prompt_id']] = row
    return out


def load_manifest(d1_dir):
    path = Path(d1_dir) / 'manifest.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def manifest_tiers(manifest):
    tiers = (manifest.get('settings') or {}).get('tiers') or manifest.get('tiers') or TIERS
    return tuple(float(t) for t in tiers)


def tier_labels(tiers):
    def f(x):
        return f'{x:g}'
    return [f'[{f(lo)},{f(hi)})' if k < len(tiers) - 2 else f'[{f(lo)},{f(hi)}]'
            for k, (lo, hi) in enumerate(zip(tiers[:-1], tiers[1:]))]


def load_records(d1_dir, split):
    files = shard_files(Path(d1_dir) / 'record' / split)
    return read_shards(files, lambda r: r['prompt_id'], RECORD_REQUIRED)


def load_branches(d1_dir):
    files = shard_files(Path(d1_dir) / 'branch')
    return read_shards(files, lambda r: (r['prompt_id'], int(r['cid'])), BRANCH_REQUIRED)


def sanitize_id(prompt_id):
    """File stem of a prompt id: ':' and '/' become '_' (the D1 feature files use it)."""
    return prompt_id.replace(':', '_').replace('/', '_')


# ---------------------------------------------------------------- grading

def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def decoded_text(ids, decode):
    """Return (text before the first stop id, stop id found)."""
    cut, completed = C.cut_at_stop(ids, STOP_IDS)
    return decode(cut), completed


def grader_row(prompt):
    """The reference row in the form the graders take."""
    domain = prompt['domain']
    answer = prompt.get('answer')
    if domain == 'gsm8k':
        answer = str(answer)
        return dict(answer=answer if '####' in answer else '#### ' + answer)
    if domain == 'math':
        answer = str(answer)
        boxed = answer_grading.last_boxed(answer) if ('\\boxed' in answer or '\\fbox' in answer) else None
        return dict(answer=boxed if boxed is not None else answer)
    if domain == 'mbpp':
        setup = prompt.get('test_setup_code') or ''
        # code_grading joins test_imports with newlines: one item keeps the setup string as it is (as in mdpd).
        return dict(task_id=prompt['prompt_id'], code=answer or '', test_list=list(prompt.get('test_list') or []),
                    test_imports=[setup] if setup.strip() else [])
    raise ValueError(f'{prompt["prompt_id"]}: unknown domain {domain!r}')


def default_graders():
    import code_grading
    return {'gsm8k': answer_grading.grade_gsm8k, 'math': answer_grading.grade_math500,
            'mbpp': code_grading.grade_mbpp}


def short_value(v, limit=200):
    if v is None or isinstance(v, (bool, int, float)):
        return v
    s = str(v)
    return s if len(s) <= limit else s[:limit] + '...'


def grade_one(grader, row, text):
    try:
        g = dict(grader(row, text))
    except Exception as exc:  # noqa: BLE001 - keep the run going; the report counts the errors
        g = dict(passed=False, status='grader-error', error=f'{type(exc).__name__}: {exc}')
    out = dict(passed=bool(g.get('passed')), status=g.get('status'))
    for k in ('predicted', 'expected', 'aliased', 'error'):
        if k in g:
            out[k] = short_value(g[k])
    return out


def load_grade_cache(path):
    """{(prompt_id, 'strict' or str(cid)): row}. The last row of a key wins. Broken lines are skipped."""
    cache = {}
    path = Path(path)
    if not path.is_file():
        return cache
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and 'prompt_id' in row and 'which' in row:
            cache[(row['prompt_id'], str(row['which']))] = row
    return cache


def grade_outputs(jobs, prompts, graders, cache_path, workers=MAX_WORKERS):
    """Grade jobs [(prompt_id, which, text)]. Return ({(prompt_id, str(which)): grade row}, counts).

    A job whose key is in the cache with the same text hash is not graded again. New rows are appended to the
    cache file as they finish.
    """
    cache = load_grade_cache(cache_path)
    out, todo = {}, {}
    for pid, which, text in jobs:
        key, sha = (pid, str(which)), text_sha(text)
        hit = cache.get(key)
        if hit is not None and hit.get('text_sha256') == sha:
            out[key] = hit
            continue
        todo.setdefault((pid, sha), dict(text=text, keys=[]))['keys'].append((key, which))
    counts = dict(jobs=len(jobs), cached=len(out), graded_keys=sum(len(v['keys']) for v in todo.values()),
                  distinct_texts=len(todo))
    if not todo:
        return out, counts
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open('a') as f:
        def store(item, grade):
            (pid, sha), info = item
            for key, which in info['keys']:
                row = dict(prompt_id=pid, which=which, domain=prompts[pid]['domain'], text_sha256=sha, **grade)
                f.write(json.dumps(row) + '\n')
                out[key] = row
            f.flush()

        items = list(todo.items())
        code = [it for it in items if prompts[it[0][0]]['domain'] in CODE_DOMAINS]
        for item in items:
            if prompts[item[0][0]]['domain'] not in CODE_DOMAINS:
                prompt = prompts[item[0][0]]
                store(item, grade_one(graders[prompt['domain']], grader_row(prompt), item[1]['text']))
        if code:
            with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as pool:
                futures = {}
                for item in code:
                    prompt = prompts[item[0][0]]
                    futures[pool.submit(grade_one, graders[prompt['domain']], grader_row(prompt),
                                        item[1]['text'])] = item
                for fut in as_completed(futures):
                    store(futures[fut], fut.result())
    return out, counts


# ---------------------------------------------------------------- labels

def committed_in(acc, length, lo, hi):
    """Tokens committed in rounds lo..hi-1 (acceptance lengths acc), cut at the output end (length tokens)."""
    cum = np.concatenate([[0], np.cumsum(np.asarray(acc, dtype=np.int64))])
    last = len(acc)
    a = min(int(cum[min(max(lo, 0), last)]), length)
    b = min(int(cum[min(max(hi, 0), last)]), length)
    return max(b - a, 0)


def value_k(strict_acc, strict_len, branch_acc, branch_len, j, k=VALUE_K):
    """Tokens the branch commits in rounds j..j+k-1 minus the tokens strict commits in the same rounds."""
    return committed_in(branch_acc, branch_len, j, j + k) - committed_in(strict_acc, strict_len, j, j + k)


def prefix_ok(rec, br, j):
    """True when the first j rounds of the branch equal strict: acceptance lengths and committed tokens."""
    a, b = list(rec['acceptance_lengths']), list(br['acceptance_lengths'])
    if len(a) < j or len(b) < j or a[:j] != b[:j]:
        return False
    n = sum(a[:j])
    return list(rec['output_ids'][:n]) == list(br['output_ids'][:n])


def admission_round_ok(rec, br, j, omega):
    """True when the branch commits omega + 1 more tokens than strict in the admission round."""
    a, b = rec['acceptance_lengths'], br['acceptance_lengths']
    return j < len(a) and j < len(b) and int(b[j]) - int(a[j]) == int(omega) + 1


def tier_of(gap, tiers):
    for k in range(len(tiers) - 1):
        if gap < tiers[k + 1] or (k == len(tiers) - 2 and gap <= tiers[k + 1]):
            return k
    return len(tiers) - 2


def build_labels(prompts, records, branches, grades, tiers=TIERS):
    """Return (label rows, exclusion counts, diagnostics). grades: {(prompt_id, 'strict' or str(cid)): row}.

    A branch with no tier field gets the tier of its gap (tiers = the tier edges).
    """
    rows = []
    excluded = {k: 0 for k in EXCLUSIONS}
    diag = dict(prefix_mismatch=0, admission_round_mismatch=0, candidate_mismatch=0, examples=[])
    for (pid, cid), br in sorted(branches.items()):
        prompt, rec = prompts.get(pid), records.get(pid)
        reason = None
        if prompt is None:
            reason = 'no_prompt'
        elif rec is None:
            reason = 'no_record'
        elif not br.get('admitted', False):
            reason = 'not_admitted'
        elif not br.get('prefix_identical', False):
            reason = 'prefix_not_identical'
        cand = None
        if reason is None:
            cand = next((c for c in rec['candidates'] if int(c['cid']) == cid), None)
            if cand is None:
                reason = 'no_candidate'
        if reason is None:
            p = br.get('incl_prob')
            if p is None or not float(p) > 0:
                reason = 'bad_incl_prob'
        if reason is not None:
            excluded[reason] += 1
            continue
        if prompt['domain'] != rec['domain'] or br.get('domain', rec['domain']) != rec['domain']:
            raise ValueError(f'{pid}: domain differs between prompt, record and branch {cid}')
        j = int(br['round'])
        omega = int(br.get('omega', cand['omega']))
        if not prefix_ok(rec, br, j):
            diag['prefix_mismatch'] += 1
            if len(diag['examples']) < 5:
                diag['examples'].append(f'{pid} cid {cid}: prefix')
        if not admission_round_ok(rec, br, j, omega):
            diag['admission_round_mismatch'] += 1
        if any(k in br and k in cand and br[k] != cand[k] for k in ('round', 'omega', 'offset')):
            diag['candidate_mismatch'] += 1
        sg, bg = grades[(pid, 'strict')], grades[(pid, str(cid))]
        sp, bp = int(bool(sg['passed'])), int(bool(bg['passed']))
        rs, rb = len(rec['acceptance_lengths']), len(br['acceptance_lengths'])
        ls, lb = len(rec['output_ids']), len(br['output_ids'])
        value = value_k(rec['acceptance_lengths'], ls, br['acceptance_lengths'], lb, j)
        gap = float(br.get('gap', cand['gap']))
        row = dict(prompt_id=pid, domain=rec['domain'], cid=cid, round=j, offset=br.get('offset', cand.get('offset')),
                   tier=int(br['tier']) if br.get('tier') is not None else tier_of(gap, tiers),
                   incl_prob=float(br['incl_prob']))
        row.update({k: cand.get(k) for k in CANDIDATE_FIELDS})
        row['gap'] = gap
        row['omega'] = omega
        row.update(strict_pass=sp, branch_pass=bp, d_correct=bp - sp, rounds_strict=rs, rounds_branch=rb,
                   d_rounds_total=rs - rb, len_strict=ls, len_branch=lb, d_len=lb - ls, value_k8=value,
                   downstream_k8=value - (omega + 1), y_prereg=int(bool(bp) and rs - rb >= 0),
                   strict_completed=bool(rec.get('completed')), branch_completed=bool(br.get('completed')),
                   strict_status=sg.get('status'), branch_status=bg.get('status'))
        rows.append(row)
    return rows, excluded, diag


# ---------------------------------------------------------------- statistics

def cluster_counts(strata, resamples=RESAMPLES, seed=SEED):
    """(resamples, P) int32 counts: the P prompts drawn with replacement inside each stratum."""
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    out = np.zeros((resamples, len(strata)), dtype=np.int32)
    for s in sorted(set(strata.tolist())):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=resamples)
    return out


def ci(values, level=0.95):
    """Percentile interval of the finite values, or (None, None)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None, None
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(v, [tail, 100 - tail])
    return float(lo), float(hi)


def finite(x):
    x = float(x)
    return x if np.isfinite(x) else None


def ratio_of_sums(num, den, row_prompt, counts):
    """Point value and bootstrap values of sum(num) / sum(den); rows carry their prompt index."""
    P = counts.shape[1]
    n_p = np.bincount(row_prompt, weights=num, minlength=P)
    d_p = np.bincount(row_prompt, weights=den, minlength=P)
    with np.errstate(divide='ignore', invalid='ignore'):
        point = n_p.sum() / d_p.sum() if d_p.sum() else np.nan
        boot = (counts @ n_p) / (counts @ d_p)
    return point, boot


def mean_cell(y, w, mask, row_prompt, counts, scale=1.0):
    """Weighted mean of y over the rows in mask, with a cluster-bootstrap 95% CI."""
    m = mask.astype(float)
    point, boot = ratio_of_sums(w * m * y, w * m, row_prompt, counts)
    lo, hi = ci(boot)
    return dict(n=int(mask.sum()), mean=None if not np.isfinite(point) else float(point) * scale,
                ci=[None if lo is None else lo * scale, None if hi is None else hi * scale])


def prompt_index(rows):
    """(prompt keys in order, domain per prompt, row -> prompt index)."""
    keys = sorted({(r['domain'], r['prompt_id']) for r in rows})
    pos = {k[1]: i for i, k in enumerate(keys)}
    return keys, [k[0] for k in keys], np.asarray([pos[r['prompt_id']] for r in rows], dtype=np.int64)


def summarize(rows, tiers, resamples=RESAMPLES, seed=SEED):
    """Rates and means by domain and tier, IPW and unweighted, with cluster-bootstrap CIs."""
    if not rows:
        return dict(n=0)
    keys, strata, rp = prompt_index(rows)
    counts = cluster_counts(strata, resamples, seed)
    domain = np.asarray([r['domain'] for r in rows])
    tier = np.asarray([-1 if r['tier'] is None else r['tier'] for r in rows])
    d = np.asarray([r['d_correct'] for r in rows], dtype=float)
    sp = np.asarray([r['strict_pass'] for r in rows], dtype=bool)
    ipw = 1.0 / np.asarray([r['incl_prob'] for r in rows], dtype=float)
    weights = dict(ipw=ipw, unweighted=np.ones(len(rows)))
    groups = [('pooled', np.ones(len(rows), dtype=bool))]
    groups += [(f'domain {n}', domain == n) for n in DOMAINS if (domain == n).any()]
    groups += [(f'tier {lab}', tier == k) for k, lab in enumerate(tier_labels(tiers)) if (tier == k).any()]
    out = dict(n=len(rows), prompts=len(keys), groups=[g for g, _ in groups], weights={})
    values = {m: np.asarray([r[m] for r in rows], dtype=float) for m in METRICS}
    values['y_prereg'] = np.asarray([r['y_prereg'] for r in rows], dtype=float)
    for wname, w in weights.items():
        cells = {}
        for gname, mask in groups:
            c = dict(n=int(mask.sum()), prompts=int(len(set(rp[mask].tolist()))))
            c['harm_rate'] = mean_cell((d == -1).astype(float), w, mask & sp, rp, counts, 100.0)
            c['help_rate'] = mean_cell((d == 1).astype(float), w, mask & ~sp, rp, counts, 100.0)
            for m in METRICS:
                c[m] = mean_cell(values[m], w, mask, rp, counts, 100.0 if m == 'd_correct' else 1.0)
            c['y_prereg'] = mean_cell(values['y_prereg'], w, mask, rp, counts, 100.0)
            cells[gname] = c
        out['weights'][wname] = cells
    return out


def count_table(rows, tiers):
    labels = tier_labels(tiers)
    table = {n: {lab: 0 for lab in labels} for n in DOMAINS}
    prompts = {n: set() for n in DOMAINS}
    for r in rows:
        if r['tier'] is not None and 0 <= r['tier'] < len(labels):
            table.setdefault(r['domain'], {lab: 0 for lab in labels})[labels[r['tier']]] += 1
        prompts.setdefault(r['domain'], set()).add(r['prompt_id'])
    return dict(branches=table, prompts={n: len(v) for n, v in prompts.items()})


def strict_accuracy(records, grades, labelled):
    out = {}
    for n in DOMAINS:
        ids = [pid for pid, rec in records.items() if rec['domain'] == n]
        passed = [bool(grades[(pid, 'strict')]['passed']) for pid in ids]
        lab = [bool(grades[(pid, 'strict')]['passed']) for pid in ids if pid in labelled]
        out[n] = dict(n=len(ids), passed=sum(passed), acc=sum(passed) / len(ids) if ids else None,
                      n_labelled=len(lab), passed_labelled=sum(lab), acc_labelled=sum(lab) / len(lab) if lab else None,
                      incomplete=sum(not rec.get('completed') for pid, rec in records.items() if rec['domain'] == n))
    return out


def status_counts(grades, domains_of):
    out = {}
    for (pid, which), g in grades.items():
        d = domains_of.get(pid, '?')
        kind = 'strict' if which == 'strict' else 'branch'
        cell = out.setdefault(d, {}).setdefault(kind, {})
        cell[g.get('status')] = cell.get(g.get('status'), 0) + 1
    return out


# ---------------------------------------------------------------- report

def fmt(x, digits=2, signed=True):
    if x is None:
        return '-'
    return f'{x:+.{digits}f}' if signed else f'{x:.{digits}f}'


def cell_text(c, digits=2, signed=True):
    if c is None or c.get('mean') is None:
        return '-'
    lo, hi = c['ci']
    ci_text = '' if lo is None else f' [{fmt(lo, digits, signed)}, {fmt(hi, digits, signed)}]'
    return f'{fmt(c["mean"], digits, signed)}{ci_text}'


def render(report):
    s = report['summary']
    tiers = report['tiers']
    out = ['# vd-v1 D1 labels: single-admission branches against strict', '',
           f'Generated: {report["generated"]}. Script: `scripts/vd_v1_d1_grade.py`. Inputs: `{report["d1_dir"]}`, '
           f'`{report["prompts"]}`. Labels: `{report["labels_path"]}` ({s.get("n", 0)} rows).', '',
           '## 1. What the labels measure', '',
           '- d_correct = branch pass - strict pass (-1, 0, +1): the paired change of correctness. This is the '
           'primary target of the judge. Its mean, given the features, is the effect of the admission on accuracy.',
           '- d_rounds_total = strict rounds - branch rounds (positive: the branch is faster). value_k8 = tokens the '
           'branch commits in rounds j..j+7 minus tokens strict commits in the same rounds (j = the admission round; '
           'each side cut at its own output end). downstream_k8 = value_k8 - (omega + 1). d_len = branch length - '
           'strict length (tokens).',
           '- y_prereg = branch pass and d_rounds_total >= 0 (the label of proposal section 4.4). It is reported, '
           'not trained: it mostly measures how difficult the prompt is.',
           '- IPW: weight 1/incl_prob per branch, so the means refer to all candidates of the train prompts (the '
           'natural candidate distribution). Unweighted: the sampled branches as they are.',
           f'- 95% CI: cluster bootstrap over prompts, prompts drawn inside each domain ({report["resamples"]} '
           f'resamples, seed {report["seed"]}).', '']
    m = report['merge']
    out += ['## 2. Inputs and exclusions', '',
            f'- Strict records ({report["split"]}): {m["records"]["n"]} prompts from {len(m["records"]["files"])} '
            f'shard file(s); {m["records"]["broken"]} broken line(s), {m["records"]["duplicates"]} duplicate(s).',
            f'- Branches: {m["branches"]["n"]} from {len(m["branches"]["files"])} shard file(s); '
            f'{m["branches"]["broken"]} broken line(s), {m["branches"]["duplicates"]} duplicate(s).',
            '- Excluded branches: ' + ', '.join(f'{k} {v}' for k, v in report['excluded'].items()) +
            f'. Labelled: {s.get("n", 0)}.',
            f'- Grading: {report["grading"]["jobs"]} outputs, {report["grading"]["cached"]} from the cache, '
            f'{report["grading"]["graded_keys"]} graded now ({report["grading"]["distinct_texts"]} distinct texts). '
            f'Grader errors: {report["grader_errors"]}.']
    dg = report['diagnostics']
    out.append(f'- Checks (counted, not excluded): first rounds differ from strict in {dg["prefix_mismatch"]} '
               f'branch(es); the admission round does not commit omega + 1 more tokens in '
               f'{dg["admission_round_mismatch"]}; branch and candidate fields differ in {dg["candidate_mismatch"]}.')
    if dg['prefix_mismatch']:
        out.append('  WARNING: a branch whose first rounds differ from strict breaks the label arithmetic. '
                   'Examples: ' + '; '.join(dg['examples']) + '.')
    if report.get('aliased_without_flag'):
        out.append(f'- MBPP: {report["aliased_without_flag"]} graded output(s) used the function-name alias while the '
                   'prompt has alias_function false. The grader aliases as in vd_v1_fullset_grade for every row.')
    out += ['']
    ct = report['counts']
    labels = tier_labels(tiers)
    out += ['## 3. Branches by domain and gap tier', '',
            '| domain | prompts | ' + ' | '.join(labels) + ' | all |', '|---|---:|' + '---:|' * (len(labels) + 1)]
    for n in DOMAINS:
        row = ct['branches'].get(n, {})
        out.append(f'| {n} | {ct["prompts"].get(n, 0)} | ' + ' | '.join(str(row.get(lab, 0)) for lab in labels) +
                   f' | {sum(row.values())} |')
    out += ['', '## 4. Strict accuracy (train records)', '',
            '| domain | prompts | strict pass | prompts with labels | strict pass there | incomplete |',
            '|---|---:|---:|---:|---:|---:|']
    for n, a in report['strict_accuracy'].items():
        acc = '-' if a['acc'] is None else f'{a["passed"]} ({100 * a["acc"]:.1f}%)'
        accl = '-' if a['acc_labelled'] is None else f'{a["passed_labelled"]} ({100 * a["acc_labelled"]:.1f}%)'
        out.append(f'| {n} | {a["n"]} | {acc} | {a["n_labelled"]} | {accl} | {a["incomplete"]} |')
    out += ['']
    if not s.get('n'):
        out += ['No labelled branches.', '']
        return '\n'.join(out) + '\n'
    for k, (wname, title) in enumerate((('ipw', 'IPW weights 1/incl_prob (natural candidate distribution)'),
                                        ('unweighted', 'unweighted (sampled branches)'))):
        cells = s['weights'][wname]
        out += [f'## {5 + k}. Rates and means, {title}', '',
                'harm = P(d = -1 | strict pass), help = P(d = +1 | strict fail), in %. d_correct in points per '
                'admission (x100). y_prereg in %. Cells: value [95% CI].', '',
                '| group | branches | prompts | harm % | help % | d_correct (pts) | d_rounds_total | value_k8 | '
                'downstream_k8 | d_len | y_prereg % |', '|---|---:|---:|---|---|---|---|---|---|---|---|']
        for g in s['groups']:
            c = cells[g]
            out.append(f'| {g} | {c["n"]} | {c["prompts"]} | {cell_text(c["harm_rate"], 1, False)} | '
                       f'{cell_text(c["help_rate"], 1, False)} | {cell_text(c["d_correct"], 2)} | '
                       f'{cell_text(c["d_rounds_total"], 2)} | {cell_text(c["value_k8"], 2)} | '
                       f'{cell_text(c["downstream_k8"], 2)} | {cell_text(c["d_len"], 1)} | '
                       f'{cell_text(c["y_prereg"], 1, False)} |')
        out += ['']
    out += ['## 7. Grade status counts', '', '| domain | output | statuses |', '|---|---|---|']
    for n, kinds in report['statuses'].items():
        for kind, st in kinds.items():
            out.append(f'| {n} | {kind} | ' + ', '.join(f'{k}: {v}' for k, v in sorted(st.items(), key=str)) + ' |')
    out += ['', '## 8. Limits', '',
            '- A label is one greedy path. Section 16 of the proposal shows that most outcome flips look like a new '
            'sample of a fragile prompt. A single d_correct is noisy; only means over many branches carry signal.',
            '- Branches are sampled per gap tier (incl_prob). The IPW means refer to the candidates of the train '
            'prompts, not to the admissions of an online rule (the ledger and the second admission per block are '
            'not in a single-admission branch).',
            '- Grades have errors (proposal section 16.3 lists MATH artifacts). One grader grades strict and branch. '
            'A grader error changes d_correct only when it affects one of the two answers and not the other.']
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------- main

def run(d1_dir, prompts_path, output_dir, grades_path=None, decode=None, graders=None, workers=MAX_WORKERS,
        split='train', resamples=RESAMPLES, seed=SEED, now=None):
    """Grade, label and report. Return the report dict."""
    d1_dir, output_dir = Path(d1_dir), Path(output_dir)
    if not d1_dir.is_dir():
        raise MissingInput(f'D1 directory {d1_dir} does not exist')
    grades_path = Path(grades_path) if grades_path else output_dir / GRADES_NAME
    prompts = load_prompts(prompts_path)
    manifest = load_manifest(d1_dir)
    tiers = manifest_tiers(manifest)
    rec_info, br_info = load_records(d1_dir, split), load_branches(d1_dir)
    if not rec_info['files']:
        raise MissingInput(f'no record shards in {d1_dir / "record" / split}')
    records = {pid: r for pid, r in rec_info['records'].items() if pid in prompts}
    branches = br_info['records']
    graders = graders or default_graders()
    if decode is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)

        def decode(ids):
            return tokenizer.decode(ids, skip_special_tokens=True)
    jobs = []
    for pid, rec in sorted(records.items()):
        jobs.append((pid, 'strict', decoded_text(rec['output_ids'], decode)[0]))
    for (pid, cid), br in sorted(branches.items()):
        if pid in records and pid in prompts and br.get('admitted', False) and br.get('prefix_identical', False):
            jobs.append((pid, cid, decoded_text(br['output_ids'], decode)[0]))
    grades, grading = grade_outputs(jobs, prompts, graders, grades_path, workers)
    rows, excluded, diag = build_labels(prompts, records, branches, grades, tiers)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / f'{LABELS_NAME}.jsonl'
    with labels_path.open('w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    labelled = {r['prompt_id'] for r in rows}
    domains_of = {pid: p['domain'] for pid, p in prompts.items()}
    aliased_without_flag = sum(1 for (pid, _), g in grades.items()
                               if g.get('aliased') and not prompts[pid].get('alias_function', False))
    report = dict(generated=C.generated_stamp(now), d1_dir=show(d1_dir), prompts=show(prompts_path),
                  labels_path=show(labels_path), grades_path=show(grades_path), split=split, tiers=list(tiers),
                  settings=manifest.get('settings'), resamples=resamples, seed=seed,
                  merge=dict(records=dict(n=len(records), files=rec_info['files'], broken=rec_info['broken'],
                                          duplicates=rec_info['duplicates'],
                                          without_prompt=len(rec_info['records']) - len(records)),
                             branches=dict(n=len(branches), files=br_info['files'], broken=br_info['broken'],
                                           duplicates=br_info['duplicates'])),
                  excluded=excluded, diagnostics=diag, grading=grading,
                  grader_errors=sum(g.get('status') == 'grader-error' for g in grades.values()),
                  aliased_without_flag=aliased_without_flag,
                  counts=count_table(rows, tiers), strict_accuracy=strict_accuracy(records, grades, labelled),
                  statuses=status_counts(grades, domains_of), summary=summarize(rows, tiers, resamples, seed))
    common.write_json(output_dir / f'{LABELS_NAME}.json', report)
    (output_dir / f'{LABELS_NAME}.md').write_text(render(report))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--d1-dir', default=D1_DIR, help='D1 output directory (record/, branch/, manifest.json)')
    p.add_argument('--prompts', default=str(common.DATA / 'vd-v1-d1' / 'prompts.jsonl'))
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    p.add_argument('--grades', default=None, help=f'grade cache (default <output-dir>/{GRADES_NAME})')
    p.add_argument('--split', default='train')
    p.add_argument('--workers', type=int, default=MAX_WORKERS, help=f'code sandbox concurrency (1-{MAX_WORKERS})')
    p.add_argument('--resamples', type=int, default=RESAMPLES)
    p.add_argument('--seed', type=int, default=SEED)
    a = p.parse_args(argv)
    if not 1 <= a.workers <= MAX_WORKERS:
        p.error(f'--workers must be 1-{MAX_WORKERS}: the machine is shared')
    try:
        report = run(resolve(a.d1_dir), resolve(a.prompts), resolve(a.output_dir),
                     resolve(a.grades) if a.grades else None, workers=a.workers, split=a.split,
                     resamples=a.resamples, seed=a.seed)
    except MissingInput as exc:
        raise SystemExit(f'error: {exc}') from exc
    print(f'Wrote {report["labels_path"]} ({report["summary"].get("n", 0)} rows) and '
          f'{show(resolve(a.output_dir) / (LABELS_NAME + ".md"))}', flush=True)


if __name__ == '__main__':
    main()
