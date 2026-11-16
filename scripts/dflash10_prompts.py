"""dflash10-v1: build a prompt source run of 80,000 new prompts (10% of the DFlash data mix) for drafter-led rollouts.

The script runs on the CPU. It loads no model, only the Qwen3-4B tokenizer.

What it makes (<data root>/<run>, default run dflash10-v1):

* prompts.jsonl: first the dev rows of the co-align-v1 source run (every row whose partition is not "train"),
  copied byte for byte in source order. Then the new train rows, in a shuffled order (seed), so that every collector
  shard (train row j goes to shard j % N) gets the same mix. Train row keys: id, domain, prompt, answer (null: the
  target writes new answers), input_ids, source_split ("train"), partition ("train"), source ("dflash10-v1"),
  origin (dataset, subset, file, row, uuid).
* rollouts.jsonl: only the co-align-v1 dev rollout lines, byte for byte in source order (dr_v1_collect.load_source
  needs them, and train_drafter.py's in-training evaluator then sees the same dev rows as for drafter-auf).
* manifest.json: sources and revisions, sha256 of every input and output, seed, mix, counts per source (requested,
  available, dropped by each filter), decontamination hits, tokenizer, settings, time in UTC and IST.

Sources (raw downloads, see <data root>/hf/raw/manifest-2026-11-14.json):

* Nemotron Post-Training V2 subsets chat, code, math, stem (the multilingual file is ignored). Prompt = the FIRST
  user message, stripped of white space at the two ends. System messages and later turns are dropped. A row with
  no user message or an empty one is dropped. Id: nemotron-<subset>:<uuid>. Domain: the subset name.
* CodeAlpaca-20k. Prompt = instruction.strip(), plus "\\n\\n" + input.strip() when the input is not empty (the
  co-align-v1 rule of scripts/collect_rollouts.py). Id: codealpaca:<row index>. Domain: code.

Filters (before the sampling; each dropped row is counted at the FIRST filter that drops it, in this order):

1. empty: no user message, or an empty prompt.
2. duplicate: the same prompt text (exact string) as an earlier row. Order: chat, code, math, stem, codealpaca, then
   file order. The first row is kept.
3. co-align-v1: the prompt is identical to a co-align-v1 prompt (after the normalization below).
4. too long: the chat-template prompt has more than --max-prompt-tokens tokens (default 1024).
5. decontamination against every benchmark that we evaluate on: GSM8K test, MATH-500, HumanEval, MBPP (the DFlash
   cache files of the full-set harness scripts/vd_v1_fullset.py) and MT-Bench (all 80 questions, all turns; the
   cache file of run_dflash_baseline.py). The harness wrappers are removed from the benchmark turns first (the
   "Please reason step by step ..." suffix, the HumanEval "Write a solution ..." frame), so the wrapper text alone
   cannot make a match. Normalization: lower case, words = regex \\w+. A prompt is dropped when
   (a) its normalized text equals a normalized benchmark turn (exact), or
   (b) it shares a 13-word sequence with a benchmark turn (13-gram), or
   (c) a benchmark turn with --short-min-words (8) to 12 words occurs complete as a word sequence in it (short).
   Benchmark turns with fewer words than --short-min-words are only checked with rule (a).

Mix: --total rows (default 80,000) split over the sources with weights (default: proportional to the RAW source
sizes, that is, a uniform random draw from the pooled sources; DFlash publishes no per-subset ratio). The counts
are rounded with the largest-remainder rule (ties: source order), so they sum to --total exactly. --mix
"chat=w,code=w,..." gives other weights (counts that sum to --total give exactly those counts).

Sampling (seed --seed, default 17): for each source, random.Random(f"{seed}:{source}").sample of the filtered rows
(in file order). Then all chosen rows are shuffled with random.Random(seed).

input_ids: tokenizer.apply_chat_template([user message], add_generation_prompt=True, enable_thinking=False), the
co-align-v1 rule. The script proves the rule: it re-tokenizes every co-align-v1 prompt and stops when one
input_ids list differs. The length filter uses a fast path (the template text, then one batch tokenizer call); the
script stops when a chosen row has other ids on the fast path than from apply_chat_template.

Example (local, CPU, about 15 min):
  conda run -n viplol python scripts/dflash10_prompts.py \\
      --dev-rollouts <a copy of praj:$R/data/target-drift/co-align-v1/rollouts.jsonl>
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
RUN = 'dflash10-v1'
DEV_SOURCE_RUN = 'co-align-v1'
TOTAL = 80000
SEED = 17
MAX_PROMPT_TOKENS = 1024
NGRAM = 13
SHORT_MIN_WORDS = 8
RAW_MANIFEST = 'manifest-2026-11-14.json'
SOURCES = ('chat', 'code', 'math', 'stem', 'codealpaca')   # canonical order (duplicates: the first row is kept)
NEMOTRON_DIR = 'nemotron-post-training-v2/data'
NEMOTRON_REPO = 'nvidia/Nemotron-Post-Training-Dataset-v2'
CODEALPACA_FILE = 'code-alpaca-20k/code_alpaca_20k.json'
CODEALPACA_REPO = 'sahil2801/CodeAlpaca-20k'
DOMAIN = dict(chat='chat', code='code', math='math', stem='stem', codealpaca='code')
TEMPLATE = '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
# The harness wrappers (third_party/dflash/dflash/benchmark.py DATASETS[...]['format']); removed before the check.
MATH_SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
HUMANEVAL_PREFIX = 'Write a solution to the following problem and make sure that it passes the tests:\n```python\n'
HUMANEVAL_SUFFIX = '\n```'
BENCHMARKS = (  # name, cache file, prefix to remove, suffix to remove
    ('gsm8k', 'gsm8k.jsonl', '', MATH_SUFFIX),
    ('math500', 'math500.jsonl', '', MATH_SUFFIX),
    ('humaneval', 'humaneval.jsonl', HUMANEVAL_PREFIX, HUMANEVAL_SUFFIX),
    ('mbpp', 'mbpp.jsonl', '', ''),
    ('mt-bench', 'mt-bench.jsonl', '', ''),
)
FILTERS = ('empty', 'duplicate', 'co-align-v1', 'too_long', 'decontamination')
WORD = re.compile(r'\w+')


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC | {now.astimezone(IST):%H:%M:%S} IST'


def stamp_dict():
    now = dt.datetime.now(dt.timezone.utc)
    return dict(utc=now.strftime('%Y-%m-%d %H:%M:%S UTC'), ist=now.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def words(text):
    return WORD.findall(text.lower())


def norm(text):
    return ' '.join(words(text))


# ---------------------------------------------------------------- mix

def parse_mix(text, names=SOURCES):
    """None for "proportional", else {source: weight} from "name=w,name=w" (every source named, weights >= 0)."""
    if text in (None, '', 'proportional'):
        return None
    out = {}
    for part in text.split(','):
        name, _, value = part.partition('=')
        name = name.strip()
        if name not in names or name in out:
            raise ValueError(f'--mix: unknown or repeated source {name!r} (sources: {", ".join(names)})')
        out[name] = float(value)
        if out[name] < 0:
            raise ValueError(f'--mix: negative weight for {name}')
    missing = [n for n in names if n not in out]
    if missing:
        raise ValueError(f'--mix: no weight for {", ".join(missing)}')
    if not sum(out.values()) > 0:
        raise ValueError('--mix: the weights sum to 0')
    return out


def mix_counts(weights, total):
    """Largest-remainder rounding of total * w / sum(w). Ties go to the earlier source. Sums to total."""
    names = list(weights)
    s = sum(weights.values())
    quota = {n: total * weights[n] / s for n in names}
    counts = {n: int(quota[n]) for n in names}
    left = total - sum(counts.values())
    order = sorted(names, key=lambda n: (-(quota[n] - counts[n]), names.index(n)))
    for n in order[:left]:
        counts[n] += 1
    return counts


# ---------------------------------------------------------------- sources

def nemotron_files(raw_root, subset):
    return sorted((Path(raw_root) / NEMOTRON_DIR).glob(f'{subset}-*-of-*.parquet'))


def read_nemotron(path):
    """[(uuid, first user message or None)] in file order, and the count of rows with a non-empty system message.

    Vectorized: the messages column is a list of {role, content}; the first element with role "user" per row."""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=['uuid', 'messages'])
    msgs = table.column('messages').combine_chunks()
    uuids = table.column('uuid').to_pylist()
    off = msgs.offsets.to_numpy()
    role, content = msgs.values.field('role'), msgs.values.field('content')
    user = np.flatnonzero(pc.equal(role, 'user').to_numpy(zero_copy_only=False))
    if len(user):
        j = np.searchsorted(user, off[:-1])
        jj = np.minimum(j, len(user) - 1)
        has = (j < len(user)) & (user[jj] < off[1:])
        texts = pc.take(content, user[jj]).to_pylist()
    else:
        has, texts = np.zeros(len(uuids), dtype=bool), [None] * len(uuids)
    system = pc.and_(pc.equal(role, 'system'), pc.greater(pc.utf8_length(pc.utf8_trim_whitespace(content)), 0))
    n_system = int(pc.sum(pc.cast(system, 'int64')).as_py() or 0)
    return [(u, t if h else None) for u, t, h in zip(uuids, texts, has.tolist())], n_system


def codealpaca_prompt(row):
    prompt = row['instruction'].strip()
    if row.get('input', '').strip():
        prompt += '\n\n' + row['input'].strip()
    return prompt


def load_pool(raw_root, log=log):
    """{source: [record]} in canonical order. record: dict(id, source, text or None, origin). Also per-source info."""
    raw_root = Path(raw_root)
    pool, info = {}, {}
    for subset in SOURCES[:4]:
        files = nemotron_files(raw_root, subset)
        if not files:
            raise FileNotFoundError(f'no Nemotron {subset} files in {raw_root / NEMOTRON_DIR}')
        recs, n_system = [], 0
        for f in files:
            started = time.time()
            rows, ns = read_nemotron(f)
            n_system += ns
            rel = str(f.relative_to(raw_root))
            for k, (uuid, text) in enumerate(rows):
                recs.append(dict(id=f'nemotron-{subset}:{uuid}', source=subset,
                                 text=text.strip() if text is not None else None,
                                 origin=dict(dataset=NEMOTRON_REPO, subset=subset, file=rel, row=k, uuid=uuid)))
            log(f'read {rel}: {len(rows)} rows ({time.time() - started:.0f} s)')
        pool[subset] = recs
        info[subset] = dict(files=[str(f.relative_to(raw_root)) for f in files], rows=len(recs),
                            rows_with_nonempty_system_message=n_system)
    path = raw_root / CODEALPACA_FILE
    data = json.loads(path.read_text())
    pool['codealpaca'] = [dict(id=f'codealpaca:{k}', source='codealpaca', text=codealpaca_prompt(r),
                               origin=dict(dataset=CODEALPACA_REPO, file=CODEALPACA_FILE, row=k))
                          for k, r in enumerate(data)]
    info['codealpaca'] = dict(files=[CODEALPACA_FILE], rows=len(data), rows_with_input=sum(1 for r in data
                                                                                            if r.get('input', '').strip()))
    log(f'read {CODEALPACA_FILE}: {len(data)} rows')
    return pool, info


# ---------------------------------------------------------------- decontamination

def strip_wrapper(turn, prefix, suffix):
    if prefix and turn.startswith(prefix):
        turn = turn[len(prefix):]
    if suffix and turn.endswith(suffix):
        turn = turn[:-len(suffix)]
    return turn


def load_benchmarks(bench_dir, specs=BENCHMARKS):
    """{name: [turn text without the harness wrapper]} and per-file info (sha256, lines, turns, wrapper removals)."""
    items, info = {}, {}
    for name, fname, prefix, suffix in specs:
        path = Path(bench_dir) / fname
        if not path.is_file():
            raise FileNotFoundError(f'benchmark file missing: {path}')
        turns, stripped = [], 0
        lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        for row in lines:
            for t in row['turns']:
                s = strip_wrapper(t, prefix, suffix)
                stripped += s != t
                turns.append(s)
        items[name] = turns
        info[name] = dict(file=str(path), sha256=file_sha256(path), lines=len(lines), turns=len(turns),
                          wrapper_removed=stripped, prefix=prefix, suffix=suffix)
    return items, info


class Decontaminator:
    """Exact, 13-gram and short-turn rules (see the module doc)."""

    def __init__(self, items, n=NGRAM, short_min=SHORT_MIN_WORDS):
        self.n, self.short_min = n, short_min
        self.exact = defaultdict(set)
        self.grams = defaultdict(set)
        self.short = defaultdict(list)   # first two words -> [(word tuple, benchmark)]
        self.counts = {}
        for name, turns in items.items():
            c = Counter()
            for t in turns:
                w = words(t)
                if not w:
                    continue
                self.exact[' '.join(w)].add(name)
                if len(w) >= n:
                    for i in range(len(w) - n + 1):
                        self.grams[tuple(w[i:i + n])].add(name)
                    c['ngram_turns'] += 1
                elif len(w) >= short_min:
                    self.short[(w[0], w[1])].append((tuple(w), name))
                    c['short_turns'] += 1
                else:
                    c['exact_only_turns'] += 1
            self.counts[name] = dict(c)

    def hits(self, text):
        """Set of (benchmark, rule) for one prompt text."""
        w = words(text)
        out = set()
        for b in self.exact.get(' '.join(w), ()):
            out.add((b, 'exact'))
        n, grams = self.n, self.grams
        for i in range(len(w) - n + 1):
            g = grams.get(tuple(w[i:i + n]))
            if g:
                out.update((b, 'ngram') for b in g)
        if self.short:
            short = self.short
            for i in range(len(w) - 1):
                cand = short.get((w[i], w[i + 1]))
                if cand:
                    for tup, b in cand:
                        if tuple(w[i:i + len(tup)]) == tup:
                            out.add((b, 'short'))
        return out


_WORK = {}


def _init_worker(dec):
    _WORK['dec'] = dec


def _hits_chunk(task):
    lo, texts = task
    dec = _WORK['dec']
    return [(lo + k, sorted(h)) for k, t in enumerate(texts) for h in (dec.hits(t),) if h]


def decontam_all(dec, texts, workers=None, chunk=2000):
    """{index: [(benchmark, rule)]} for the texts with a hit. Uses spawn workers (no fork after the tokenizer threads
    started) when there are many texts."""
    tasks = [(i, texts[i:i + chunk]) for i in range(0, len(texts), chunk)]
    workers = workers if workers is not None else max(1, min(12, (os.cpu_count() or 2) - 2))
    out = {}
    if workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(workers, initializer=_init_worker, initargs=(dec,)) as pool:
            for part in pool.imap_unordered(_hits_chunk, tasks, chunksize=4):
                out.update(part)
    else:
        _init_worker(dec)
        try:
            for t in tasks:
                out.update(_hits_chunk(t))
        finally:
            _WORK.clear()
    return out


# ---------------------------------------------------------------- tokenizer

def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def chat_ids(tok, prompt):
    """The co-align-v1 rule (scripts/collect_rollouts.py)."""
    ids = tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False)
    if isinstance(ids, dict) or hasattr(ids, 'keys'):   # newer transformers return a BatchEncoding
        ids = ids['input_ids']
    return list(ids)


def fast_ids(tok, prompts, batch=8192):
    """Token ids of the template text, one batch call per `batch` prompts (the fast path for the length filter)."""
    out = []
    for i in range(0, len(prompts), batch):
        out.extend(tok([TEMPLATE.format(p) for p in prompts[i:i + batch]], add_special_tokens=False)['input_ids'])
    return out


def fast_lengths(tok, prompts, batch=8192):
    """Token counts of the template text (the ids are not kept, to save memory)."""
    out = []
    for i in range(0, len(prompts), batch):
        out.extend(len(x) for x in tok([TEMPLATE.format(p) for p in prompts[i:i + batch]],
                                       add_special_tokens=False)['input_ids'])
    return out


def check_template_rule(tok, rows):
    """Re-tokenize co-align-v1 prompt rows; returns the ids whose input_ids differ (both paths)."""
    bad = []
    fast = fast_ids(tok, [r['prompt'] for r in rows])
    for r, f in zip(rows, fast):
        if chat_ids(tok, r['prompt']) != r['input_ids'] or list(f) != r['input_ids']:
            bad.append(r['id'])
    return bad


# ---------------------------------------------------------------- build

def percentile(values, q):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def dev_parts(dev_prompts_path, dev_rollouts_path):
    """Raw dev prompt lines and raw dev rollout lines (partition not train), each in source order. Checks that the
    two sets of ids are the same and that each dev prompt has exactly one dev rollout line."""
    p_lines = [x for x in Path(dev_prompts_path).read_bytes().split(b'\n') if x.strip()]
    rows = [json.loads(x) for x in p_lines]
    dev_p = [(x, r) for x, r in zip(p_lines, rows) if r['partition'] != 'train']
    r_lines = [x for x in Path(dev_rollouts_path).read_bytes().split(b'\n') if x.strip()]
    dev_r = [x for x in r_lines if json.loads(x)['partition'] != 'train']
    ids_p = [r['id'] for _, r in dev_p]
    ids_r = [json.loads(x)['prompt_id'] for x in dev_r]
    if sorted(ids_p) != sorted(ids_r) or len(set(ids_r)) != len(ids_r):
        raise SystemExit(f'dev rows do not match: {len(ids_p)} dev prompts, {len(ids_r)} dev rollout lines '
                         f'({len(set(ids_p) ^ set(ids_r))} ids differ)')
    return [x for x, _ in dev_p], dev_r, rows


def build(*, data_root, raw_root, bench_dir, tokenizer_path, dev_rollouts, run=RUN, dev_source_run=DEV_SOURCE_RUN,
          total=TOTAL, mix=None, seed=SEED, max_prompt_tokens=MAX_PROMPT_TOKENS, short_min=SHORT_MIN_WORDS,
          raw_manifest=None, force=False, workers=None, examples=3, log=log):
    """Build <data_root>/<run>. Returns the manifest dict."""
    started = time.time()
    data_root, raw_root = Path(data_root), Path(raw_root)
    out = data_root / run
    if out.exists() and not force:
        raise SystemExit(f'{out} exists; use --force to build it again')
    tok = load_tokenizer(tokenizer_path)
    # 0. dev rows and the template rule.
    dev_prompts_path = data_root / dev_source_run / 'prompts.jsonl'
    dev_prompt_lines, dev_rollout_lines, coalign_rows = dev_parts(dev_prompts_path, dev_rollouts)
    bad = check_template_rule(tok, coalign_rows)
    if bad:
        raise SystemExit(f'template rule differs from {dev_source_run} for {len(bad)} rows (first {bad[:3]})')
    log(f'template rule: all {len(coalign_rows)} {dev_source_run} prompts give the same input_ids; '
        f'{len(dev_prompt_lines)} dev rows, {len(dev_rollout_lines)} dev rollout lines')
    coalign_norm = {norm(r['prompt']) for r in coalign_rows}
    # 1. sources
    pool, src_info = load_pool(raw_root, log=log)
    sizes = {s: len(pool[s]) for s in SOURCES}
    weights = parse_mix(mix) or dict(sizes)
    requested = mix_counts(weights, total)
    log(f'raw sizes {sizes} (sum {sum(sizes.values())}) | requested {requested} (sum {sum(requested.values())})')
    bench_items, bench_info = load_benchmarks(bench_dir)
    dec = Decontaminator(bench_items, short_min=short_min)
    for b in bench_info:
        bench_info[b].update(dec.counts.get(b, {}))
    dropped = {s: dict.fromkeys(FILTERS, 0) for s in SOURCES}
    # 2. empty, duplicate, co-align-v1 (cheap, in canonical order)
    seen_text, seen_id = set(), set()
    alive = []
    dup_ids = 0
    for s in SOURCES:
        for r in pool[s]:
            if not r['text']:
                dropped[s]['empty'] += 1
                continue
            if r['text'] in seen_text:
                dropped[s]['duplicate'] += 1
                continue
            seen_text.add(r['text'])
            if r['id'] in seen_id:
                dup_ids += 1
                dropped[s]['duplicate'] += 1
                continue
            seen_id.add(r['id'])
            if norm(r['text']) in coalign_norm:
                dropped[s]['co-align-v1'] += 1
                continue
            alive.append(r)
    del seen_text, pool
    log(f'after empty/duplicate/co-align-v1: {len(alive)} rows | dropped {dropped}')
    # 3. length (fast path)
    t0 = time.time()
    lengths = fast_lengths(tok, [r['text'] for r in alive])
    kept = []
    for r, n in zip(alive, lengths):
        if n > max_prompt_tokens:
            dropped[r['source']]['too_long'] += 1
        else:
            r['n_tokens'] = n
            kept.append(r)
    alive = kept
    log(f'length filter ({time.time() - t0:.0f} s): {len(alive)} rows with <= {max_prompt_tokens} tokens')
    # 4. decontamination
    t0 = time.time()
    hits = decontam_all(dec, [r['text'] for r in alive], workers=workers)
    bench_hits = {b: Counter() for b in bench_items}
    bench_examples = defaultdict(list)
    kept = []
    for k, r in enumerate(alive):
        h = hits.get(k)
        if h:
            dropped[r['source']]['decontamination'] += 1
            for b in {b for b, _ in h}:
                bench_hits[b]['rows'] += 1
                bench_hits[b][f'source:{r["source"]}'] += 1
            for b, rule in h:
                bench_hits[b][f'rule:{rule}'] += 1
            for b in sorted({b for b, _ in h}):
                if len(bench_examples[b]) < 5:
                    bench_examples[b].append(dict(id=r['id'], rules=sorted({x for bb, x in h if bb == b}),
                                                  text=r['text'][:200]))
        else:
            kept.append(r)
    alive = kept
    log(f'decontamination ({time.time() - t0:.0f} s): {len(hits)} rows dropped | '
        + ' | '.join(f'{b} {dict(c)}' for b, c in bench_hits.items()))
    # 5. sample
    by = defaultdict(list)
    for r in alive:
        by[r['source']].append(r)
    available = {s: len(by[s]) for s in SOURCES}
    short = {s: (requested[s], available[s]) for s in SOURCES if requested[s] > available[s]}
    if short:
        raise SystemExit(f'not sufficient rows after the filters (requested, available): {short}')
    chosen = []
    for s in SOURCES:
        rng = random.Random(f'{seed}:{s}')
        idx = sorted(rng.sample(range(len(by[s])), requested[s]))
        chosen.extend(by[s][i] for i in idx)
    random.Random(seed).shuffle(chosen)
    # 6. input_ids by the co-align-v1 rule; must equal the fast path.
    t0 = time.time()
    fast = fast_ids(tok, [r['text'] for r in chosen])
    rows = []
    for r, f in zip(chosen, fast):
        ids = chat_ids(tok, r['text'])
        if ids != list(f) or len(ids) != r['n_tokens']:
            raise SystemExit(f'{r["id"]}: apply_chat_template ids differ from the fast path')
        rows.append(dict(id=r['id'], domain=DOMAIN[r['source']], prompt=r['text'], answer=None, input_ids=ids,
                         source_split='train', partition='train', source=run, origin=r['origin']))
    log(f'input_ids of {len(rows)} chosen rows by apply_chat_template ({time.time() - t0:.0f} s); equal to the fast path')
    ids = [r['id'] for r in rows]
    dev_ids = {json.loads(x)['id'] for x in dev_prompt_lines}
    if len(set(ids)) != len(ids) or dev_ids & set(ids):
        raise SystemExit('repeated prompt ids')
    # 7. write (tmp folder, then rename)
    prompts_bytes = b''.join(x + b'\n' for x in dev_prompt_lines) + \
        b''.join(json.dumps(r).encode() + b'\n' for r in rows)
    rollouts_bytes = b''.join(x + b'\n' for x in dev_rollout_lines)
    stats = {}
    rng = random.Random(seed)
    for s in SOURCES:
        n = [r['n_tokens'] for r in chosen if r['source'] == s]
        pick = [r for r in chosen if r['source'] == s]
        stats[s] = dict(rows=len(n), mean_prompt_tokens=sum(n) / len(n) if n else None,
                        p50_prompt_tokens=percentile(n, 50), p95_prompt_tokens=percentile(n, 95),
                        max_prompt_tokens=max(n) if n else None,
                        prompt_over_256=sum(1 for x in n if x > 256),
                        examples=[dict(id=r['id'], text=r['text'][:200]) for r in rng.sample(pick, min(examples, len(pick)))])
    alln = [r['n_tokens'] for r in chosen]
    stats['all'] = dict(rows=len(alln), mean_prompt_tokens=sum(alln) / len(alln), p50_prompt_tokens=percentile(alln, 50),
                        p95_prompt_tokens=percentile(alln, 95), max_prompt_tokens=max(alln),
                        prompt_over_256=sum(1 for x in alln if x > 256))
    raw_manifest = Path(raw_manifest) if raw_manifest else raw_root / RAW_MANIFEST
    raw = json.loads(raw_manifest.read_text()) if raw_manifest.is_file() else None
    input_files = []
    for s in SOURCES:
        for rel in src_info[s]['files']:
            input_files.append(dict(path=rel, sha256=file_sha256(raw_root / rel)))
    if raw:
        want = {f['path']: f['sha256'] for f in raw.get('files', [])}
        diff = [f['path'] for f in input_files if f['path'] in want and want[f['path']] != f['sha256']]
        if diff:
            raise SystemExit(f'raw files differ from {raw_manifest}: {diff}')
    tmp = data_root / f'.{run}.{os.getpid()}.tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / 'prompts.jsonl').write_bytes(prompts_bytes)
    (tmp / 'rollouts.jsonl').write_bytes(rollouts_bytes)
    manifest = dict(
        experiment_id='dflash10-rollouts', kind='dflash10-prompts', run=run,
        purpose='80,000 new prompts (10% of the DFlash ~800K mix: Nemotron Post-Training V2 + CodeAlpaca) for '
                'drafter-led delta-4 rollouts (scripts/dr_v1_collect.py --mode delta4 --source-run ' + run + ')',
        created=stamp_dict(), host=os.uname().nodename, script='scripts/dflash10_prompts.py',
        sources=dict(
            nemotron=dict(repo=NEMOTRON_REPO, revision=_revision(raw, NEMOTRON_REPO), subsets=list(SOURCES[:4]),
                          ignored='multilingual-*.parquet (not English)',
                          prompt_rule='first user message, strip(); system messages and later turns dropped'),
            codealpaca=dict(repo=CODEALPACA_REPO, revision=_revision(raw, CODEALPACA_REPO),
                            prompt_rule='instruction.strip() + ("\\n\\n" + input.strip() if input.strip() else "")'),
            raw_manifest=dict(file=str(raw_manifest), sha256=file_sha256(raw_manifest) if raw else None),
            per_source=src_info),
        settings=dict(total=total, mix='proportional to raw source sizes' if mix in (None, '', 'proportional') else mix,
                      weights=weights, seed=seed, max_prompt_tokens=max_prompt_tokens, ngram=NGRAM,
                      short_min_words=short_min, word_rule=r'lower case, regex \w+',
                      filter_order=list(FILTERS), duplicate_rule='exact prompt string; first row kept in order '
                      + ', '.join(SOURCES), co_align_rule='normalized text equal to a co-align-v1 prompt',
                      sampling='per source random.Random(f"{seed}:{source}").sample(filtered rows in file order); '
                               'then random.Random(seed).shuffle(all chosen rows)',
                      template='apply_chat_template(add_generation_prompt=True, enable_thinking=False)',
                      answer='null (the target writes new answers)', domains=DOMAIN),
        tokenizer=dict(path=str(tokenizer_path), sha256=file_sha256(Path(tokenizer_path) / 'tokenizer.json')
                       if (Path(tokenizer_path) / 'tokenizer.json').is_file() else None,
                       template_check=f'all {len(coalign_rows)} {dev_source_run} prompts re-tokenized: equal'),
        counts=dict(raw=sizes, requested=requested, available=available,
                    dropped=dropped, chosen={s: stats[s]['rows'] for s in SOURCES},
                    repeated_ids_dropped=dup_ids),
        decontamination=dict(benchmarks=bench_info, hits={b: dict(c) for b, c in bench_hits.items()},
                             rows_dropped=sum(d['decontamination'] for d in dropped.values()),
                             examples=dict(bench_examples)),
        stats=stats,
        dev=dict(source_run=dev_source_run, prompts_file=str(dev_prompts_path), prompts_sha256=file_sha256(dev_prompts_path),
                 rollouts_file=str(dev_rollouts), rollouts_sha256=file_sha256(dev_rollouts),
                 rows=len(dev_prompt_lines), note='dev prompt lines and dev rollout lines copied byte for byte, '
                 'source order; the dev prompt lines come first in prompts.jsonl'),
        inputs=input_files,
        outputs=dict(prompts_sha256=hashlib.sha256(prompts_bytes).hexdigest(),
                     rollouts_sha256=hashlib.sha256(rollouts_bytes).hexdigest(),
                     prompts_rows=len(rows) + len(dev_prompt_lines), train_rows=len(rows),
                     dev_rows=len(dev_prompt_lines)),
        seconds=round(time.time() - started, 1))
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    log(f'wrote {out}: {len(rows)} train rows + {len(dev_prompt_lines)} dev rows ({time.time() - started:.0f} s)')
    return manifest


def _revision(raw, repo):
    for s in (raw or {}).get('sources', []):
        if s.get('repo') == repo:
            return s.get('revision')
    return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data-root', help='data root (default common.DATA)')
    p.add_argument('--raw-root', help='raw downloads (default <data root>/hf/raw)')
    p.add_argument('--bench-dir', help='benchmark cache files (default <data root>/dflash-cache)')
    p.add_argument('--tokenizer', default=str(common.BASE), help='Qwen3-4B folder (default common.BASE)')
    p.add_argument('--dev-rollouts', help='a file with the co-align-v1 rollout lines (the full rollouts.jsonl or only '
                                          'the dev lines); default <data root>/co-align-v1/rollouts.jsonl')
    p.add_argument('--run', default=RUN)
    p.add_argument('--dev-source-run', default=DEV_SOURCE_RUN)
    p.add_argument('--total', type=int, default=TOTAL)
    p.add_argument('--mix', default='proportional', help='"proportional" (raw source sizes) or "chat=w,code=w,math=w,'
                                                         'stem=w,codealpaca=w"')
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--max-prompt-tokens', type=int, default=MAX_PROMPT_TOKENS)
    p.add_argument('--short-min-words', type=int, default=SHORT_MIN_WORDS)
    p.add_argument('--raw-manifest', help=f'default <raw root>/{RAW_MANIFEST}')
    p.add_argument('--workers', type=int, help='decontamination processes (default min(12, CPUs - 2))')
    p.add_argument('--force', action='store_true', help='build again when the run exists')
    a = p.parse_args(argv)
    if a.total < 1 or a.max_prompt_tokens < 1:
        p.error('--total and --max-prompt-tokens must be positive')
    parse_mix(a.mix)
    return a


def main(argv=None):
    a = parse_args(argv)
    data_root = Path(a.data_root) if a.data_root else common.DATA
    m = build(data_root=data_root, raw_root=Path(a.raw_root) if a.raw_root else data_root / 'hf' / 'raw',
              bench_dir=Path(a.bench_dir) if a.bench_dir else data_root / 'dflash-cache', tokenizer_path=a.tokenizer,
              dev_rollouts=Path(a.dev_rollouts) if a.dev_rollouts else data_root / a.dev_source_run / 'rollouts.jsonl',
              run=a.run, dev_source_run=a.dev_source_run, total=a.total, mix=a.mix, seed=a.seed,
              max_prompt_tokens=a.max_prompt_tokens, short_min=a.short_min_words, raw_manifest=a.raw_manifest,
              force=a.force, workers=a.workers)
    print(json.dumps(dict(counts=m['counts'], decontamination_hits=m['decontamination']['hits'],
                          stats={s: {k: v for k, v in d.items() if k != 'examples'} for s, d in m['stats'].items()}),
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
