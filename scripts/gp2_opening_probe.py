"""gp2-opening-probe: does a different OPENING make the target's own greedy answer easier to draft?

Background. Pilot G-P (2026-10-28) sampled full answers, replayed the fixed text with the drafter and found no
headroom (x1.013). It had two gaps: no chat or STEM prompts, and the scored text held random non-top-1 tokens that
the drafter cannot predict. This probe closes the two gaps. Only the first K tokens of the answer are sampled. The
original target then continues GREEDY, and the score is the real strict DFlash acceptance on that continuation.
Thus each scored token is the top-1 token of the original target.

Arms (9 per prompt). Arm 0: the opening is the first K = 32 tokens of the target's greedy answer (control). Arms
1 to 8: the opening is K tokens that the original target samples (temperature 0.8, top-p 0.95, top-k off). Seed per
prompt: base seed x 1000003 + the first 8 hex digits of sha256(prompt id) (the rule of ov_t_data.py and
dr_v1_collect.batch_seed with one prompt per batch). Then the pinned official DFlash decoder
(admission.generate_with_admission through vd_v1_fullset.generate_one) decodes input_ids = prompt + opening with
the STRICT rule (configs/vd-v1/strict.json, built as vd_v1_fullset builds the strict arm), the co-align-v1
drafter-auf checkpoint-006280, greedy, block 16, stop ids 151645 and 151643, at most 512 - K new tokens. An
opening with a stop id (the answer is shorter than K tokens) is recorded as `short` and is not decoded.

Steps (one per call):

  --build      (CPU) 600 prompts -> <data root>/gp2-opening-probe/prompts.jsonl and manifest.json.
               500 from the dflash10-v1 TRAIN rows with train index >= 40,000 (train index = position among the
               rows with partition "train"; rows 0 to 39,999 are the dflash5-v1 rows): chat 200, stem 120, math 90,
               code 90 (Nemotron code only, CodeAlpaca is ignored). 100 from the pinned GSM8K training split
               (official gsm8k format, thinking off), not equal to a GSM8K test prompt of the benchmark harness.
               Selection: random.Random(f"{seed}:{domain}").sample of the candidates in file order. Order: each
               domain is spread over the file (key (i + u) / n, u from random.Random(seed)), so the first rows and
               each shard hold a mix.
  --openings   (GPU, one process) greedy opening + 8 sampled openings per prompt with HF generate on the target
               only -> <data root>/<run>/openings.jsonl (one line per prompt, flushed). A restart drops a truncated
               last line and skips the prompts that exist. openings.meta.json holds the settings; other settings
               stop the run.
  --decode     (GPU, --shard K --num-shards N) strict DFlash decode of every arm -> <data root>/<run>/shards/
               decode.shard<K>of<N>.jsonl (one line per (prompt, arm), flushed) and decode.meta.shard<K>of<N>.json.
               Prompt j of the selection belongs to shard j % N. A restart drops a truncated last line and skips
               the (prompt_id, arm) lines that exist. A meta file with other settings stops the run.
  --summarize  (CPU) -> results/gp2-opening-probe/summary.json and summary.md (another run than the default one:
               results/gp2-opening-probe/runs/<run>/).

--limit L (smoke): the first L x N prompts of the file (L per shard). The run name gets "-smoke" unless --run is
given. --dry-run loads no model and writes nothing; it prints the plan and the counts.

Decode record: prompt_id, domain, arm, short, opening_ids, output_ids (the continuation only), completed, trace,
rounds, seconds.

Trace convention (third_party/dflash dflash_generate): trace[i] = accepted draft tokens of round i + 1 (the block's
first token, which the target gave in the step before). Round i starts at continuation offset sum(trace[:i]). The
last round can go past the stop id or the cap, so sum(trace) can be larger than the continuation. The score counts
only the tokens inside the continuation: tokens of round i = min(trace[i], continuation length - start of round i).

Summary. Score of an arm = tokens / rounds. All ratios are pooled over prompts (sum of tokens / sum of rounds of
the selected arms, divided by the same value of arm 0 on the same prompts). Intervals: bootstrap over prompts
(2,000 resamples, seed 0, 2.5 and 97.5 percentiles). Half A of an arm = its rounds that start in the first half of
its continuation tokens; half B = the other rounds. See summarize_set() for each statistic and decide() for the
fixed decision limits.

The model-dependent functions are injected (tests and stub runs use fakes): run_openings() takes
sample(input_ids, seed) -> (greedy tokens, [sampled token lists]); run_decode() takes
decode(input_ids, max_new_tokens) -> dict(output_ids, completed, trace, rounds, seconds). main() gets them from
load_sampler() and load_decoder().
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
EXPERIMENT = 'gp2-opening-probe'
SOURCE_RUN = 'dflash10-v1'
EXCLUDED_RUN = 'dflash5-v1'          # the first 40,000 train rows of dflash10-v1; must stay out
MIN_TRAIN_INDEX = 40000
COUNTS = dict(chat=200, stem=120, math=90, code=90, gsm8k=100)
ID_PREFIX = dict(chat='nemotron-chat:', stem='nemotron-stem:', math='nemotron-math:', code='nemotron-code:')
DOMAINS = ('chat', 'stem', 'math', 'code', 'gsm8k')
SEED = 17
K = 32
SAMPLES = 8
TEMPERATURE = 0.8
TOP_P = 0.95
MAX_TOTAL = 512                      # opening + continuation
STOP_IDS = (151645, 151643)          # <|im_end|>, <|endoftext|>
BLOCK_SIZE = 16
RULE = 'configs/vd-v1/strict.json'
DEFAULT_DRAFTER = common.MODELS / 'target-drift' / 'co-align-v1' / 'drafter-auf' / 'checkpoint-006280'
GSM8K_SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
EVAL_CACHE = 'dflash-cache/gsm8k.jsonl'
PROGRESS_EVERY = 10
OPENING_META_KEYS = ('k', 'samples', 'temperature', 'top_p', 'top_k', 'seed', 'stop_ids', 'prompts_sha256')
DECODE_META_KEYS = ('k', 'max_total', 'stop_ids', 'block_size', 'num_shards', 'limit', 'drafter', 'rule',
                    'prompts_sha256', 'openings')
# Summary limits (fixed before the run).
MIN_ARM0_TOKENS = 64
LENGTH_LO, LENGTH_HI = 0.8, 1.25
BOOT, BOOT_SEED = 2000, 0
PRIMARY = 'chat+stem'
SETS = (('chat', ('chat',)), ('stem', ('stem',)), ('math', ('math',)), ('code', ('code',)), ('gsm8k', ('gsm8k',)),
        (PRIMARY, ('chat', 'stem')), ('all', DOMAINS))
GO_HELDOUT, GO_HELDOUT_LO, GO_ORACLE = 1.05, 1.00, 1.10
NOGO_ORACLE, NOGO_HELDOUT_HI = 1.05, 1.03


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC | {now.astimezone(IST):%H:%M:%S} IST'


def stamp_dict():
    now = dt.datetime.now(dt.timezone.utc)
    return dict(utc=now.strftime('%Y-%m-%d %H:%M:%S UTC'), ist=now.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path, repair=False, log=log):
    """JSON objects of the complete lines of a JSONL file. A truncated last line is dropped (and cut from the file
    when `repair`)."""
    path = Path(path)
    if not path.is_file():
        return []
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    if end < len(data):
        log(f'{path}: drop a truncated last line ({len(data) - end} bytes); this run does that work again')
        if repair:
            with open(path, 'r+b') as f:
                f.truncate(end)
    return [json.loads(raw) for raw in data[:end].split(b'\n') if raw.strip()]


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def check_meta(path, settings, keys):
    """The meta file at `path` (None when there is none). Stop if it has other settings."""
    path = Path(path)
    if not path.is_file():
        return None
    old = json.loads(path.read_text())
    diff = [k for k in keys if old.get('settings', {}).get(k) != settings.get(k)]
    if diff:
        raise SystemExit(f'{path} exists with other settings ({", ".join(diff)}); use another --run or the same '
                         'settings')
    return old


def ensure_meta(path, meta, keys):
    """Write the meta file once; stop if one with other settings exists. A restart adds its start record."""
    path = Path(path)
    old = check_meta(path, meta['settings'], keys)
    if old is not None:
        old.setdefault('starts', []).append(meta['starts'][-1])
        meta = old
    write_atomic(path, json.dumps(meta, indent=2) + '\n')
    return meta


def prompt_seed(seed, prompt_id):
    """Seed of one prompt: the ov_t_data.py / dr_v1_collect.batch_seed rule with one prompt per batch."""
    return seed * 1000003 + int(hashlib.sha256(prompt_id.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- build (CPU)

def norm(text):
    return re.sub(r'\s+', ' ', text.strip().lower())


def iter_train_rows(path):
    """(train index, row) of each row with partition "train", in file order."""
    index = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('partition') == 'train':
                yield index, row
                index += 1


def dflash_candidates(rows, min_index=MIN_TRAIN_INDEX):
    """{domain: [row]} of the Nemotron train rows with train index >= min_index. `rows`: (train index, row).
    Rows with another id prefix (CodeAlpaca) are counted in `ignored` and left out."""
    cands = {d: [] for d in ID_PREFIX}
    info = Counter()
    for index, row in rows:
        info['train_rows'] += 1
        if index < min_index:
            info['below_min_index'] += 1
            continue
        domain = row['domain']
        if domain not in ID_PREFIX or not row['id'].startswith(ID_PREFIX[domain]):
            info['ignored'] += 1
            continue
        cands[domain].append(dict(id=row['id'], domain=domain, prompt=row['prompt'], answer=None,
                                  input_ids=[int(x) for x in row['input_ids']], source=SOURCE_RUN, train_index=index,
                                  origin=row.get('origin')))
    return cands, dict(info)


def spread_order(groups, seed):
    """One list from {domain: rows}: each domain is spread over the list (row i of n gets key (i + u) / n with u from
    random.Random(seed)); ties keep the domain order."""
    rng = random.Random(seed)
    keyed = []
    for d, name in enumerate(groups):
        rows = groups[name]
        for i, row in enumerate(rows):
            keyed.append(((i + rng.random()) / len(rows), d, i, row))
    keyed.sort(key=lambda x: x[:3])
    return [x[3] for x in keyed]


def select_prompts(cands, counts=COUNTS, seed=SEED):
    """Seeded selection: counts[domain] rows of each domain's candidates (in file order), then spread_order."""
    groups = {}
    for domain in DOMAINS:
        n = counts.get(domain, 0)
        if not n:
            continue
        pool = cands.get(domain, [])
        if len(pool) < n:
            raise SystemExit(f'{domain}: {len(pool)} candidates, {n} needed')
        groups[domain] = random.Random(f'{seed}:{domain}').sample(pool, n)
    rows = spread_order(groups, seed)
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit('repeated prompt ids in the selection')
    return rows


def gsm8k_eval_texts(path):
    """Normalized user turns and question texts of the GSM8K test prompts of the benchmark harness."""
    texts = set()
    for line in Path(path).read_text().splitlines():
        if line.strip():
            turn = json.loads(line)['turns'][0]
            texts.add(norm(turn))
            if turn.endswith(GSM8K_SUFFIX):
                texts.add(norm(turn[:-len(GSM8K_SUFFIX)]))
    return texts


def gsm8k_candidates(hf_rows, eval_texts, format_prompt):
    """GSM8K training rows with a numeric gold answer that are not a benchmark test prompt. hf_rows: dicts with
    question and answer, in file order. format_prompt(row) -> the official user text."""
    import answer_grading
    cands, info = [], Counter()
    for i, hf in enumerate(hf_rows):
        info['pool'] += 1
        prompt = format_prompt(hf)
        if norm(prompt) in eval_texts or norm(hf['question']) in eval_texts:
            info['eval_overlap'] += 1
            continue
        if '####' not in hf['answer'] or answer_grading.gsm8k_expected(hf) is None:
            info['no_gold'] += 1
            continue
        cands.append(dict(id=f'gsm8k:train:{i}', domain='gsm8k', prompt=prompt, answer=hf['answer'], input_ids=None,
                          source='gsm8k-train', train_index=i, origin=None))
    return cands, dict(info)


def token_stats(rows):
    out = {}
    for domain in list(DOMAINS) + ['all']:
        n = sorted(len(r['input_ids']) for r in rows if domain == 'all' or r['domain'] == domain)
        if n:
            out[domain] = dict(prompts=len(n), mean=round(sum(n) / len(n), 1), p50=n[len(n) // 2],
                               p95=n[min(len(n) - 1, int(0.95 * len(n)))], max=n[-1])
    return out


def build(data_root, a):
    """--build: read the sources, select, write prompts.jsonl and manifest.json (nothing is written in a dry run)."""
    from transformers import AutoTokenizer
    from datasets import Dataset
    import vd_v1_d1_prompts as D1
    data_root = Path(data_root)
    src = data_root / SOURCE_RUN / 'prompts.jsonl'
    log(f'build: read {src}')
    cands, info = dflash_candidates(iter_train_rows(src), a.min_train_index)
    eval_path = data_root / EVAL_CACHE
    arrow, revision = D1.gsm8k_train_file()
    g_cands, g_info = gsm8k_candidates([dict(r) for r in Dataset.from_file(str(arrow))], gsm8k_eval_texts(eval_path),
                                       lambda r: D1.official_prompt('gsm8k', r))
    cands['gsm8k'] = g_cands
    rows = select_prompts(cands, COUNTS, a.seed)
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    for r in rows:
        if r['domain'] != 'gsm8k':
            continue
        r['input_ids'] = [int(x) for x in D1.official_ids(tok, r['prompt'])]
        # The same template as the dflash10-v1 rows (apply_chat_template, generation prompt, thinking off).
        same = tok.apply_chat_template([{'role': 'user', 'content': r['prompt']}], add_generation_prompt=True,
                                       enable_thinking=False)
        if [int(x) for x in same] != r['input_ids']:
            raise SystemExit(f'{r["id"]}: the official template ids differ from the dflash10-v1 template ids')
    excluded = data_root / EXCLUDED_RUN / 'prompts.jsonl'
    overlap = None
    if excluded.is_file():
        chosen = {r['id'] for r in rows}
        overlap = sum(1 for _, row in iter_train_rows(excluded) if row['id'] in chosen)
        if overlap:
            raise SystemExit(f'{overlap} selected prompts are in {excluded}')
    low = [r['id'] for r in rows if r['source'] == SOURCE_RUN and r['train_index'] < a.min_train_index]
    if low:
        raise SystemExit(f'selected rows below train index {a.min_train_index}: {low[:3]}')
    text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    by_domain = Counter(r['domain'] for r in rows)
    counts = {d: by_domain[d] for d in DOMAINS if by_domain[d]}
    manifest = dict(
        experiment_id=EXPERIMENT, kind='gp2-prompts', created=stamp_dict(), host=socket.gethostname(),
        script='scripts/gp2_opening_probe.py --build', seed=a.seed, counts=counts, total=len(rows),
        available={d: len(c) for d, c in cands.items()},
        selection='random.Random(f"{seed}:{domain}").sample of the candidates in file order; order: spread_order',
        template='tokenizer.apply_chat_template(user message, add_generation_prompt=True, enable_thinking=False)',
        sources=dict(
            dflash10=dict(file=str(src), sha256=file_sha256(src),
                          manifest_sha256=file_sha256(src.with_name('manifest.json')),
                          rule=f'train rows (partition "train") with train index >= {a.min_train_index}; id prefixes '
                               f'{ID_PREFIX}; CodeAlpaca ignored', min_train_index=a.min_train_index, scan=info,
                          excluded_run=dict(file=str(excluded), found=excluded.is_file(), selected_rows_in_it=overlap)),
            gsm8k=dict(file=str(arrow), sha256=file_sha256(arrow), revision=revision, split='train',
                       format='official gsm8k format (question + "Please reason step by step ..." suffix)',
                       eval_file=str(eval_path), eval_sha256=file_sha256(eval_path), scan=g_info,
                       grader='answer_grading.grade_gsm8k(dict(answer=answer), text)')),
        tokenizer=str(common.BASE), prompt_tokens=token_stats(rows),
        first_rows_domains=[r['domain'] for r in rows[:8]], prompt_ids=[r['id'] for r in rows],
        prompts_sha256=sha256_bytes(text.encode()))
    log(f'build: {len(rows)} prompts {counts} | available {manifest["available"]} | prompt tokens '
        f'{json.dumps(manifest["prompt_tokens"])} | first 8 domains {manifest["first_rows_domains"]} | prompts sha256 '
        f'{manifest["prompts_sha256"]}')
    if a.dry_run:
        log('dry run: nothing written')
        return manifest
    out = data_root / EXPERIMENT
    write_atomic(out / 'prompts.jsonl', text)
    write_atomic(out / 'manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    log(f'build: wrote {out}/prompts.jsonl and manifest.json (manifest sha256 {file_sha256(out / "manifest.json")})')
    return manifest


# ---------------------------------------------------------------- prompts and selection

def load_prompts(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'prompts missing: {path} (run --build)')
    data = path.read_bytes()
    rows = [json.loads(x) for x in data.split(b'\n') if x.strip()]
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f'{path}: repeated prompt ids')
    return rows, sha256_bytes(data)


def selected(rows, num_shards=1, limit=None):
    """The prompts of a run: all rows, or the first limit x num_shards rows (limit per shard)."""
    return rows[:limit * num_shards] if limit else rows


def shard_rows(rows, shard, num_shards, limit=None):
    """Prompts of one shard: prompt j of the selection belongs to shard j % num_shards."""
    return [r for j, r in enumerate(selected(rows, num_shards, limit)) if j % num_shards == shard]


# ---------------------------------------------------------------- openings

def cut_opening(ids, k=K, stop_ids=STOP_IDS):
    """(opening ids, short). The first k tokens; with a stop id among them: the tokens to that stop id, short."""
    ids = [int(x) for x in ids[:k]]
    for j, t in enumerate(ids):
        if t in stop_ids:
            return ids[:j + 1], True
    if len(ids) != k:
        raise ValueError(f'opening has {len(ids)} tokens and no stop id; expected {k}')
    return ids, False


def opening_record(row, seed, greedy, samples, k=K, stop_ids=STOP_IDS):
    arms = []
    for arm, ids in enumerate([greedy] + list(samples)):
        cut, short = cut_opening(ids, k, stop_ids)
        arms.append(dict(arm=arm, ids=cut, short=short))
    return dict(prompt_id=row['id'], domain=row['domain'], seed=seed, arms=arms)


def openings_path(data_root, run):
    return Path(data_root) / run / 'openings.jsonl'


def read_openings(path, repair=False, log=log):
    """{prompt_id: opening record} of the complete lines (the last line of a repeated id wins)."""
    return {r['prompt_id']: r for r in read_lines(path, repair, log)}


def run_openings(todo, sample, out_path, seed=SEED, k=K, samples=SAMPLES, stop_ids=STOP_IDS, log=log):
    """One sampler call per prompt; one line per prompt (flushed). sample(input_ids, seed) -> (greedy tokens,
    [sampled token lists]). Returns the lines written."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with out_path.open('a') as f:
        for n, row in enumerate(todo, 1):
            s = prompt_seed(seed, row['id'])
            greedy, sampled = sample(row['input_ids'], s)
            if len(sampled) != samples:
                raise RuntimeError(f'{row["id"]}: the sampler returned {len(sampled)} openings, expected {samples}')
            f.write(json.dumps(opening_record(row, s, greedy, sampled, k, stop_ids), separators=(',', ':')) + '\n')
            f.flush()
            if n % (5 * PROGRESS_EVERY) == 0 or n == len(todo):
                rate = (time.time() - started) / n
                log(f'openings: {n}/{len(todo)} prompts | {rate:.2f} s per prompt | eta '
                    f'{rate * (len(todo) - n) / 60:.1f} min')
    return len(todo)


def make_opening_sampler(model, pad_id, k=K, samples=SAMPLES, temperature=TEMPERATURE, top_p=TOP_P,
                         stop_ids=STOP_IDS):
    """sample(input_ids, seed) with HF generate on the target only: one greedy call (k new tokens), then one sampling
    call (samples sequences, temperature, top-p, top-k off) after torch.manual_seed(seed)."""
    import torch
    from transformers import GenerationConfig
    shared = dict(max_new_tokens=k, eos_token_id=list(stop_ids), pad_token_id=pad_id, repetition_penalty=1.0)
    greedy_cfg = GenerationConfig(do_sample=False, num_beams=1, **shared)
    sample_cfg = GenerationConfig(do_sample=True, temperature=temperature, top_p=top_p, top_k=0, min_p=None,
                                  num_return_sequences=samples, **shared)

    def sample(input_ids, seed):
        ids = torch.tensor([input_ids], dtype=torch.long, device=model.device)
        att = torch.ones_like(ids)
        with torch.inference_mode():
            greedy = model.generate(input_ids=ids, attention_mask=att, generation_config=greedy_cfg,
                                    use_model_defaults=False)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            sampled = model.generate(input_ids=ids, attention_mask=att, generation_config=sample_cfg,
                                     use_model_defaults=False)
        n = ids.shape[1]
        return greedy[0, n:].tolist(), [row[n:].tolist() for row in sampled]
    return sample


def load_sampler(a):
    """GPU: the pinned target (dr_v1_collect.load_target_only: bf16, sdpa, cuda:0) and the HF opening sampler."""
    import dr_v1_collect as D
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    pad = tok.pad_token_id if tok.pad_token_id is not None else STOP_IDS[1]
    model = D.load_target_only()
    log(f'target loaded; pad id {pad}')
    return make_opening_sampler(model, pad, a.k, SAMPLES, a.temperature, a.top_p, STOP_IDS)


def opening_settings(a, prompts_sha):
    return dict(k=a.k, samples=SAMPLES, temperature=a.temperature, top_p=a.top_p, top_k=0, seed=a.seed,
                stop_ids=list(STOP_IDS), prompts_sha256=prompts_sha,
                seed_rule='per prompt: seed x 1000003 + int(sha256(prompt id)[:8], 16); torch.manual_seed before the '
                          'sampling call',
                decoder='transformers generate on the target only (greedy call, then one sampling call with '
                        'num_return_sequences = samples); use_model_defaults False')


# ---------------------------------------------------------------- decode

def decode_path(data_root, run, shard, num_shards):
    return Path(data_root) / run / 'shards' / f'decode.shard{shard}of{num_shards}.jsonl'


def decode_meta_path(data_root, run, shard, num_shards):
    return Path(data_root) / run / 'shards' / f'decode.meta.shard{shard}of{num_shards}.json'


def read_decoded(path, repair=False, log=log):
    """{(prompt_id, arm): record} of the complete lines of a decode shard file."""
    return {(r['prompt_id'], r['arm']): r for r in read_lines(path, repair, log)}


def decode_plan(rows, openings, done):
    """[(row, arm entry)] still to do, prompt-major. Stops when a prompt has no opening, or a line that exists is
    not for these prompts or has another opening (other openings.jsonl than before)."""
    missing = [r['id'] for r in rows if r['id'] not in openings]
    if missing:
        raise SystemExit(f'{len(missing)} prompts have no opening (first {missing[:3]}); run --openings first')
    want = {(r['id'], e['arm']): e for r in rows for e in openings[r['id']]['arms']}
    stale = sorted(k for k in done if k not in want)
    if stale:
        raise SystemExit(f'the shard file holds {len(stale)} lines that are not in this shard (first {stale[:3]}); '
                         'other --num-shards or --limit than before?')
    changed = sorted(k for k, rec in done.items() if rec['opening_ids'] != want[k]['ids'])
    if changed:
        raise SystemExit(f'{len(changed)} decoded lines have another opening than openings.jsonl (first '
                         f'{changed[:3]}); use another --run')
    return [(r, e) for r in rows for e in openings[r['id']]['arms'] if (r['id'], e['arm']) not in done]


def run_decode(plan, decode, out_path, max_total=MAX_TOTAL, log=log):
    """One line per (prompt, arm), flushed. A short opening gets a line without a decode call.
    decode(input_ids, max_new_tokens) -> dict(output_ids, completed, trace, rounds, seconds). Returns lines written."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started, calls, tokens, rounds, prompts = time.time(), 0, 0, 0, 0
    n_prompts = len({row['id'] for row, _ in plan})
    with out_path.open('a') as f:
        for n, (row, entry) in enumerate(plan, 1):
            rec = dict(prompt_id=row['id'], domain=row['domain'], arm=entry['arm'], short=bool(entry['short']),
                       opening_ids=list(entry['ids']))
            if entry['short']:
                rec.update(output_ids=[], completed=True, trace=[], rounds=0, seconds=0.0)
            else:
                got = decode(list(row['input_ids']) + list(entry['ids']), max_total - len(entry['ids']))
                rec.update(output_ids=list(got['output_ids']), completed=bool(got['completed']),
                           trace=[int(x) for x in got['trace']], rounds=int(got['rounds']),
                           seconds=float(got['seconds']))
                if rec['rounds'] != len(rec['trace']) or len(rec['output_ids']) > max_total - len(entry['ids']):
                    raise RuntimeError(f'{row["id"]} arm {entry["arm"]}: bad decode result (rounds or length)')
                calls += 1
                tokens += len(rec['output_ids'])
                rounds += rec['rounds']
            f.write(json.dumps(rec, separators=(',', ':')) + '\n')
            f.flush()
            last = n == len(plan) or plan[n][0]['id'] != row['id']
            prompts += last
            if last and (prompts % PROGRESS_EVERY == 0 or n == len(plan)):
                el = time.time() - started
                log(f'decode: {prompts}/{n_prompts} prompts | {calls} decode calls | {el / max(prompts, 1):.2f} s per '
                    f'prompt | {el / max(calls, 1):.2f} s per call | {tokens / max(calls, 1):.0f} mean continuation '
                    f'tokens | {tokens / max(rounds, 1):.2f} tokens per round | eta '
                    f'{el / max(prompts, 1) * (n_prompts - prompts) / 60:.1f} min')
    return len(plan)


def make_decode(target, drafter, cfg, generate=None, stop_ids=STOP_IDS, block_size=BLOCK_SIZE):
    """decode(input_ids, max_new_tokens): the pinned official decoder with the admission hook of `cfg` (the strict
    arm as vd_v1_fullset.make_hooks builds it: AdmissionHook(cfg), no judge). The call and its checks are
    vd_v1_fullset.generate_one. `generate` defaults to admission.generate_with_admission."""
    import torch
    import admission as ADM
    import vd_v1_fullset as F
    generate = generate or ADM.generate_with_admission
    if cfg.enabled:
        raise ValueError('the probe needs the strict rule (admission disabled)')
    hook = ADM.AdmissionHook(cfg)
    device = next(target.parameters()).device

    def decode(input_ids, max_new_tokens):
        ids = torch.tensor([input_ids], dtype=torch.long)
        prompt = dict(dataset=EXPERIMENT, index=0, input_ids=ids.to(device), input_hash=F.input_hash(ids),
                      input_tokens=int(ids.shape[1]))
        rec = F.generate_one(generate, target, drafter, prompt, 'strict', hook, max_new_tokens=max_new_tokens,
                             stop_token_ids=list(stop_ids), block_size=block_size)
        if rec['admission']['admissions']:
            raise RuntimeError('the strict rule admitted a token')
        return dict(output_ids=rec['output_ids'], completed=rec['completed'], trace=rec['acceptance_lengths'],
                    rounds=rec['rounds'], seconds=rec['seconds'])
    return decode


def rule_info(path):
    import admission as ADM
    p = Path(path) if Path(path).is_absolute() else common.ROOT / path
    cfg = ADM.AdmissionConfig.from_file(p)
    return cfg, dict(file=str(path), sha256=file_sha256(p), config=cfg.to_dict())


def load_decoder(a, cfg):
    """GPU: target and drafter as vd_v1_fullset.load_models loads them, and the strict decode function."""
    import vd_v1_fullset as F
    common.vendor_revision()
    target, drafter = F.load_models(drafter_checkpoint=a.drafter)
    if drafter.block_size != BLOCK_SIZE:
        raise SystemExit(f'drafter block size {drafter.block_size}, expected {BLOCK_SIZE}')
    log('models loaded')
    return make_decode(target, drafter, cfg)


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; use --dry-run on a CPU host')
    return torch.cuda.get_device_name(0)


# ---------------------------------------------------------------- summary math (CPU)

def arm_stats(rec):
    """Tokens and rounds of one decoded arm: the full continuation and the halves A and B (module doc: trace
    convention). raw_tokens = sum(trace), without the cut at the continuation end."""
    n = len(rec['output_ids'])
    tokens, rounds, start = [0, 0], [0, 0], 0
    for t in rec['trace']:
        half = 0 if 2 * start < n else 1
        tokens[half] += max(0, min(t, n - start))
        rounds[half] += 1
        start += t
    return dict(n=n, tokens=tokens[0] + tokens[1], rounds=rounds[0] + rounds[1], raw_tokens=start,
                a_tokens=tokens[0], a_rounds=rounds[0], b_tokens=tokens[1], b_rounds=rounds[1])


def score(tokens, rounds):
    return tokens / rounds if rounds else float('-inf')


def prompt_table(prompts, openings, decoded, grade=None, allow_partial=False):
    """One entry per prompt with a decode line for each arm: dict(prompt_id, domain, duplicates, arms=[arm 0, ...]).
    Each arm: arm, short, completed, opening_ids, the arm_stats fields, usable (a round in each half), correct (gsm8k
    only, else None). grade(row, opening_ids + output_ids) -> bool. A prompt without all its lines stops the run
    (or is left out with allow_partial). Returns (entries, prompts left out)."""
    entries, partial = [], []
    for row in prompts:
        o = openings.get(row['id'])
        recs = [decoded.get((row['id'], e['arm'])) for e in o['arms']] if o else [None]
        if any(r is None for r in recs):
            partial.append(row['id'])
            continue
        arms, seen, duplicates = [], [], 0
        for e, rec in zip(o['arms'], recs):
            if rec['opening_ids'] != e['ids']:
                raise SystemExit(f'{row["id"]} arm {e["arm"]}: the decoded opening differs from openings.jsonl')
            arm = dict(arm=e['arm'], short=bool(rec['short']), completed=bool(rec['completed']),
                       opening_ids=list(e['ids']), correct=None)
            arm.update(arm_stats(rec))
            arm['usable'] = not arm['short'] and arm['a_rounds'] > 0 and arm['b_rounds'] > 0
            if row['domain'] == 'gsm8k' and not arm['short'] and grade is not None:
                arm['correct'] = bool(grade(row, list(e['ids']) + list(rec['output_ids'])))
            if e['arm'] > 0 and e['ids'] in seen:
                duplicates += 1
            seen.append(e['ids'])
            arms.append(arm)
        entries.append(dict(prompt_id=row['id'], domain=row['domain'], duplicates=duplicates, arms=arms))
    if partial and not allow_partial:
        raise SystemExit(f'{len(partial)} prompts have no complete decode (first {partial[:3]}); run the missing '
                         'shards or use --allow-partial')
    return entries, partial


def ratio4(s):
    """(T / R) / (T0 / R0) from sums [..., (T, R, T0, R0)]."""
    return (s[..., 0] / s[..., 1]) / (s[..., 2] / s[..., 3])


def ratio2(s):
    return s[..., 0] / s[..., 1]


def corr3(s):
    """Correlation from sums [..., (sum ab, sum aa, sum bb)] of centered values."""
    return s[..., 0] / (s[..., 1] * s[..., 2]) ** 0.5


def estimate(cols, fn, boot=BOOT, seed=BOOT_SEED):
    """fn of the column sums over prompts, with a bootstrap over prompts (rows of cols)."""
    import numpy as np
    cols = np.asarray(cols, dtype=float)
    if cols.ndim != 2 or len(cols) == 0:
        return dict(value=None, lo=None, hi=None, prompts=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        value = float(fn(cols.sum(0)))
        idx = np.random.default_rng(seed).integers(0, len(cols), size=(boot, len(cols)))
        vals = fn(cols[idx].sum(1))
    vals = vals[np.isfinite(vals)]
    if not np.isfinite(value) or len(vals) == 0:
        return dict(value=None, lo=None, hi=None, prompts=len(cols))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(value=value, lo=float(lo), hi=float(hi), prompts=len(cols))


def best(arms, key):
    """The arm with the largest key; ties: the lowest arm number."""
    return max(arms, key=lambda a: (key(a), -a['arm']))


def summarize_set(entries, guarded, boot=BOOT, seed=BOOT_SEED):
    """All statistics of one prompt set, with or without the guards.

    Prompt rules (always): arm 0 is not short and its continuation has at least MIN_ARM0_TOKENS tokens. Guarded,
    gsm8k: arm 0 is correct. Candidate = a sampled arm that is not short and has a round in each half. Guards (only
    when `guarded`): (a) completed flag equal to arm 0's, (b) continuation length LENGTH_LO to LENGTH_HI times arm
    0's, (c) gsm8k: the full answer is correct. A prompt without a candidate is not used.

    mean: per prompt the mean tokens and the mean rounds of its candidates. oracle: the candidate with the best full
    score. held-out (cross-fit): the candidate with the best half-A score, measured on its half B, plus the candidate
    with the best half-B score, measured on its half A; arm 0 gives its half B plus its half A (= all its rounds).
    held-out with arm 0: the same, with arm 0 among the candidates. persistence: correlation of the half-A and
    half-B scores over arm 0 and the candidates, centered per prompt.
    """
    c = Counter(prompts=len(entries))
    used = []
    for p in entries:
        a0, sampled = p['arms'][0], p['arms'][1:]
        c['sampled_arms'] += len(sampled)
        c['arms_short'] += sum(a['short'] for a in sampled)
        c['duplicate_openings'] += p['duplicates']
        c['prompts_with_duplicate_openings'] += bool(p['duplicates'])
        if a0['short']:
            c['drop_arm0_short'] += 1
            continue
        if a0['n'] < MIN_ARM0_TOKENS:
            c['drop_arm0_under_min_tokens'] += 1
            continue
        if guarded and p['domain'] == 'gsm8k' and not a0['correct']:
            c['drop_arm0_wrong'] += 1
            continue
        cands = []
        for a in sampled:
            if a['short']:
                continue
            if not a['usable']:
                c['arms_without_two_halves'] += 1
            elif guarded and a['completed'] != a0['completed']:
                c['reject_completed'] += 1
            elif guarded and not LENGTH_LO <= a['n'] / a0['n'] <= LENGTH_HI:
                c['reject_length'] += 1
            elif guarded and p['domain'] == 'gsm8k' and not a['correct']:
                c['reject_wrong'] += 1
            else:
                cands.append(a)
        if not cands:
            c['drop_no_candidate'] += 1
            continue
        c['prompts_used'] += 1
        c['candidates'] += len(cands)
        used.append((a0, cands))
    full = lambda a: score(a['tokens'], a['rounds'])
    half_a = lambda a: score(a['a_tokens'], a['a_rounds'])
    half_b = lambda a: score(a['b_tokens'], a['b_rounds'])
    cols = {k: [] for k in ('mean', 'mean_raw', 'oracle', 'oracle_rounds', 'oracle_length', 'heldout', 'heldout_rounds',
                            'heldout_length', 'heldout0', 'persist')}
    arm0_best = pairs = 0
    for a0, cands in used:
        base = (a0['tokens'], a0['rounds'])
        m = len(cands)
        cols['mean'].append((sum(a['tokens'] for a in cands) / m, sum(a['rounds'] for a in cands) / m) + base)
        cols['mean_raw'].append((sum(a['raw_tokens'] for a in cands) / m, sum(a['rounds'] for a in cands) / m,
                                 a0['raw_tokens'], a0['rounds']))
        top = best(cands, full)
        cols['oracle'].append((top['tokens'], top['rounds']) + base)
        cols['oracle_rounds'].append((top['rounds'], a0['rounds']))
        cols['oracle_length'].append((top['n'], a0['n']))
        arm0_best += full(a0) >= full(top)
        for name, pool in (('heldout', cands), ('heldout0', [a0] + cands)):
            by_a, by_b = best(pool, half_a), best(pool, half_b)
            cols[name].append((by_a['b_tokens'] + by_b['a_tokens'], by_a['b_rounds'] + by_b['a_rounds']) + base)
            if name == 'heldout':
                cols['heldout_rounds'].append((by_a['rounds'] + by_b['rounds'], 2 * a0['rounds']))
                cols['heldout_length'].append((by_a['n'] + by_b['n'], 2 * a0['n']))
        group = [a0] + cands
        xa, xb = [half_a(a) for a in group], [half_b(a) for a in group]
        ma, mb = sum(xa) / len(group), sum(xb) / len(group)
        cols['persist'].append((sum((x - ma) * (y - mb) for x, y in zip(xa, xb)), sum((x - ma) ** 2 for x in xa),
                                sum((y - mb) ** 2 for y in xb)))
        pairs += len(group)
    est = lambda name, fn: estimate(cols[name], fn, boot, seed)
    out = dict(
        guarded=guarded, counts=dict(c), prompts_used=len(used),
        arm0_tokens_per_round=ratio_or_none(sum(a0['tokens'] for a0, _ in used), sum(a0['rounds'] for a0, _ in used)),
        mean_vs_arm0=est('mean', ratio4), oracle_vs_arm0=est('oracle', ratio4),
        heldout_vs_arm0=est('heldout', ratio4), heldout_with_arm0_vs_arm0=est('heldout0', ratio4),
        oracle_rounds_ratio=est('oracle_rounds', ratio2), oracle_length_ratio=est('oracle_length', ratio2),
        heldout_rounds_ratio=est('heldout_rounds', ratio2), heldout_length_ratio=est('heldout_length', ratio2),
        persistence=dict(est('persist', corr3), pairs=pairs),
        mean_vs_arm0_uncut_trace=est('mean_raw', ratio4)['value'],
        share_arm0_at_least_best=arm0_best / len(used) if used else None,
        duplicate_openings_per_prompt=c['duplicate_openings'] / len(entries) if entries else None)
    return out


def ratio_or_none(x, y):
    return x / y if y else None


def decide(primary):
    """The fixed decision on the guarded primary set (chat+stem)."""
    held, oracle = primary['heldout_vs_arm0'], primary['oracle_vs_arm0']
    rule = (f'GO: held-out >= {GO_HELDOUT} with interval lower end > {GO_HELDOUT_LO} AND oracle >= {GO_ORACLE}. '
            f'NO-GO: oracle < {NOGO_ORACLE} OR held-out interval upper end < {NOGO_HELDOUT_HI}. Else UNCLEAR.')
    detail = dict(rule=rule, set=PRIMARY, guarded=True, heldout=held, oracle=oracle,
                  prompts_used=primary['prompts_used'])
    if held['value'] is None or oracle['value'] is None:
        return 'NO-DATA', dict(detail, reason='the primary set has no usable prompt')
    if held['value'] >= GO_HELDOUT and held['lo'] > GO_HELDOUT_LO and oracle['value'] >= GO_ORACLE:
        return 'GO', detail
    if oracle['value'] < NOGO_ORACLE or held['hi'] < NOGO_HELDOUT_HI:
        return 'NO-GO', detail
    return 'UNCLEAR', detail


def summarize(entries, boot=BOOT, seed=BOOT_SEED):
    sets = {}
    for name, domains in SETS:
        part = [p for p in entries if p['domain'] in domains]
        sets[name] = dict(domains=list(domains), guarded=summarize_set(part, True, boot, seed),
                          unguarded=summarize_set(part, False, boot, seed))
    decision, detail = decide(sets[PRIMARY]['guarded'])
    return dict(sets=sets, decision=decision, decision_detail=detail)


NOTES = (
    'Score of an arm = continuation tokens / rounds. The last round is cut at the end of the continuation.',
    'All ratios are pooled over prompts: sum of tokens / sum of rounds of the selected arms, divided by the same '
    'value of arm 0 on the same prompts.',
    'Intervals: bootstrap over prompts, 2,000 resamples, seed 0, 2.5 and 97.5 percentiles.',
    'The oracle selects the best of the sampled arms with the same data that it scores. Selection noise inflates '
    'it. It is an upper bound, not an estimate of a gain.',
    'The held-out (cross-fit) ratio selects an arm with one half of its rounds and scores the other half. Selection '
    'noise does not inflate it.',
    'Fewer rounds from a shorter text are not a gain. Read the rounds ratio together with the length ratio.',
    'Guards: the completed flag equals that of arm 0; the continuation length is 0.8 to 1.25 times that of arm 0; '
    'gsm8k: the full answer is correct and arm 0 is correct. Prompts where the arm 0 continuation has fewer than '
    '64 tokens are not used.',
)


def fmt(e, digits=3):
    if e is None or (isinstance(e, dict) and e.get('value') is None):
        return 'n/a'
    if isinstance(e, dict):
        return f'{e["value"]:.{digits}f} [{e["lo"]:.{digits}f}, {e["hi"]:.{digits}f}]'
    return f'{e:.{digits}f}'


def markdown(summary):
    lines = [f'# gp2-opening-probe summary ({summary["run"]})', '',
             f'Written {summary["created"]["utc"]} ({summary["created"]["ist"]}).', '',
             f'**Decision: {summary["decision"]}** (set {PRIMARY}, guarded).', '',
             f'Rule: {summary["decision_detail"]["rule"]}', '']
    if summary.get('partial_prompts'):
        lines += [f'WARNING: {summary["partial_prompts"]} prompts have no complete decode. They are not in the '
                  'tables.', '']
    lines += ['Notes:', ''] + [f'- {n}' for n in NOTES] + ['']
    for mode, title in (('guarded', 'Guarded'), ('unguarded', 'Unguarded (all sampled arms that are not short)')):
        lines += [f'## {title}', '',
                  '| set | prompts used | arm 0 tokens per round | mean sampled vs arm 0 | oracle vs arm 0 | held-out vs '
                  'arm 0 | held-out, arm 0 a candidate | persistence r |', '|---|---|---|---|---|---|---|---|']
        for name, _ in SETS:
            s = summary['sets'][name][mode]
            lines.append(f'| {name} | {s["prompts_used"]} | {fmt(s["arm0_tokens_per_round"], 2)} | '
                         f'{fmt(s["mean_vs_arm0"])} | {fmt(s["oracle_vs_arm0"])} | {fmt(s["heldout_vs_arm0"])} | '
                         f'{fmt(s["heldout_with_arm0_vs_arm0"])} | {fmt(s["persistence"])} |')
        lines += ['', '| set | oracle: rounds ratio | oracle: length ratio | held-out: rounds ratio | held-out: length '
                  'ratio | arm 0 at least as good as the best sampled arm |', '|---|---|---|---|---|---|']
        for name, _ in SETS:
            s = summary['sets'][name][mode]
            share = s['share_arm0_at_least_best']
            lines.append(f'| {name} | {fmt(s["oracle_rounds_ratio"])} | {fmt(s["oracle_length_ratio"])} | '
                         f'{fmt(s["heldout_rounds_ratio"])} | {fmt(s["heldout_length_ratio"])} | '
                         f'{"n/a" if share is None else f"{100 * share:.1f} %"} |')
        lines += ['', '| set | prompts | used | arm 0 short | arm 0 under 64 tokens | arm 0 wrong | no candidate | '
                  'sampled arms | short | rejected: completed | rejected: length | rejected: wrong | candidates | '
                  'duplicate openings per prompt |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for name, _ in SETS:
            s = summary['sets'][name][mode]
            c = s['counts']
            g = lambda k: c.get(k, 0)
            dup = s['duplicate_openings_per_prompt']
            lines.append(f'| {name} | {g("prompts")} | {g("prompts_used")} | {g("drop_arm0_short")} | '
                         f'{g("drop_arm0_under_min_tokens")} | {g("drop_arm0_wrong")} | {g("drop_no_candidate")} | '
                         f'{g("sampled_arms")} | {g("arms_short")} | {g("reject_completed")} | {g("reject_length")} | '
                         f'{g("reject_wrong")} | {g("candidates")} | {"n/a" if dup is None else f"{dup:.2f}"} |')
        lines.append('')
    return '\n'.join(lines)


def make_grader():
    """grade(row, ids) for gsm8k: the project grader on the decoded full answer (special tokens removed)."""
    import answer_grading
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))

    def grade(row, ids):
        text = tok.decode(ids, skip_special_tokens=True)
        return answer_grading.grade_gsm8k(dict(answer=row['answer']), text)['passed']
    return grade


def load_decoded(data_root, run):
    """All decode lines of a run and the meta settings of its shards (one shard count only)."""
    folder = Path(data_root) / run / 'shards'
    files = sorted(folder.glob('decode.shard*of*.jsonl'))
    counts = {f.name.split('of')[-1].split('.')[0] for f in files}
    if len(counts) > 1:
        raise SystemExit(f'{folder} holds decode files of more than one shard count: {sorted(counts)}')
    decoded = {}
    for f in files:
        decoded.update(read_decoded(f))
    metas = [json.loads(p.read_text()) for p in sorted(folder.glob('decode.meta.shard*of*.json'))]
    return decoded, [f.name for f in files], metas


def run_summarize(data_root, a, grade=None):
    rows, prompts_sha = load_prompts(a.prompts)
    openings = read_openings(openings_path(data_root, a.run))
    decoded, files, metas = load_decoded(data_root, a.run)
    in_file = len(rows)
    rows = [r for r in rows if r['id'] in openings]
    if not rows:
        raise SystemExit(f'no openings for the prompts of {a.prompts} in run {a.run}')
    if grade is None and any(r['domain'] == 'gsm8k' for r in rows):
        grade = make_grader()
    entries, partial = prompt_table(rows, openings, decoded, grade, a.allow_partial)
    summary = dict(experiment_id=EXPERIMENT, kind='gp2-summary', run=a.run, created=stamp_dict(),
                   host=socket.gethostname(), prompts_file=str(a.prompts), prompts_sha256=prompts_sha,
                   prompts_in_file=in_file, prompts_with_openings=len(rows), prompts_in_tables=len(entries), partial_prompts=len(partial),
                   decode_files=files, decode_settings=metas[0]['settings'] if metas else None,
                   limits=dict(min_arm0_tokens=MIN_ARM0_TOKENS, length_ratio=[LENGTH_LO, LENGTH_HI], bootstrap=BOOT,
                               bootstrap_seed=BOOT_SEED, primary_set=PRIMARY, go_heldout=GO_HELDOUT,
                               go_heldout_lower_end=GO_HELDOUT_LO, go_oracle=GO_ORACLE, nogo_oracle=NOGO_ORACLE,
                               nogo_heldout_upper_end=NOGO_HELDOUT_HI),
                   notes=list(NOTES))
    summary.update(summarize(entries))
    out = Path(a.out_dir) if a.out_dir else (common.ROOT / 'results' / EXPERIMENT if a.run == EXPERIMENT else
                                             common.ROOT / 'results' / EXPERIMENT / 'runs' / a.run)
    write_atomic(out / 'summary.json', json.dumps(summary, indent=2) + '\n')
    write_atomic(out / 'summary.md', markdown(summary) + '\n')
    p = summary['sets'][PRIMARY]['guarded']
    log(f'summary: {len(entries)} prompts | {PRIMARY} guarded: {p["prompts_used"]} used, mean {fmt(p["mean_vs_arm0"])}, '
        f'oracle {fmt(p["oracle_vs_arm0"])}, held-out {fmt(p["heldout_vs_arm0"])} | decision {summary["decision"]} | '
        f'wrote {out}/summary.json and summary.md')
    return summary


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--build', action='store_true', help='CPU: build the 600 prompts')
    p.add_argument('--openings', action='store_true', help='GPU: greedy and sampled openings (one process)')
    p.add_argument('--decode', action='store_true', help='GPU: strict DFlash decode of one shard')
    p.add_argument('--summarize', action='store_true', help='CPU: summary.json and summary.md')
    p.add_argument('--dry-run', action='store_true', help='load no model, write nothing; print the plan and counts')
    p.add_argument('--run', help=f'output run folder under the data root (default {EXPERIMENT}, "-smoke" with --limit)')
    p.add_argument('--data-root', help='data root (default: common.DATA)')
    p.add_argument('--prompts', help=f'prompts file (default <data root>/{EXPERIMENT}/prompts.jsonl)')
    p.add_argument('--drafter', default=str(DEFAULT_DRAFTER), help='drafter directory')
    p.add_argument('--rule', default=RULE, help='admission config; must be the strict rule')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--limit', type=int, help='smoke: the first L prompts of each shard (L x --num-shards prompts)')
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--k', type=int, default=K, help='opening length in tokens')
    p.add_argument('--temperature', type=float, default=TEMPERATURE)
    p.add_argument('--top-p', type=float, default=TOP_P)
    p.add_argument('--max-total', type=int, default=MAX_TOTAL, help='cap of opening + continuation tokens')
    p.add_argument('--min-train-index', type=int, default=MIN_TRAIN_INDEX, help='--build: lowest dflash10-v1 train index')
    p.add_argument('--allow-partial', action='store_true', help='--summarize: leave out prompts without all arms')
    p.add_argument('--out-dir', help='--summarize: output folder')
    a = p.parse_args(argv)
    steps = [s for s in ('build', 'openings', 'decode', 'summarize') if getattr(a, s)]
    if len(steps) > 1 or (not steps and not a.dry_run):
        p.error('give one of --build, --openings, --decode, --summarize (or --dry-run alone for the full plan)')
    a.step = steps[0] if steps else None
    if a.num_shards < 1 or not 0 <= a.shard < a.num_shards:
        p.error('--shard must be in [0, --num-shards)')
    if (a.limit is not None and a.limit < 1) or a.k < 1 or a.max_total <= a.k:
        p.error('--limit and --k must be positive and --max-total larger than --k')
    if not a.temperature > 0 or not 0 < a.top_p <= 1:
        p.error('--temperature must be > 0 and --top-p in (0, 1]')
    if a.run is None:
        a.run = EXPERIMENT + ('-smoke' if a.limit else '')
    if not a.run or '/' in a.run or a.run in ('.', '..'):
        p.error('--run must be a plain folder name')
    return a


def plan_report(data_root, a, rows, prompts_sha):
    """Log lines of the plan (no model, no write): selection, openings and decode state of each shard."""
    sel = selected(rows, a.num_shards, a.limit)
    counts = dict(Counter(r['domain'] for r in sel))
    openings = read_openings(openings_path(data_root, a.run))
    have = sum(1 for r in sel if r['id'] in openings)
    short = sum(e['short'] for r in sel if r['id'] in openings for e in openings[r['id']]['arms'])
    d = Path(a.drafter)
    log(f'plan | run {a.run} | data root {data_root} | prompts {a.prompts} (sha256 {prompts_sha[:12]}) | {len(rows)} '
        f'prompts in the file, {len(sel)} selected {counts} | limit {a.limit} | shards {a.num_shards}')
    log(f'openings: K {a.k} | 1 greedy + {SAMPLES} sampled (temperature {a.temperature}, top-p {a.top_p}, seed {a.seed}) '
        f'| {have}/{len(sel)} prompts done | {short} short openings so far | {len(sel) - have} to do')
    log(f'decode: strict rule {a.rule} | drafter {d} (model.safetensors '
        f'{"found" if (d / "model.safetensors").is_file() else "MISSING"}) | block {BLOCK_SIZE} | cap {a.max_total} - K = '
        f'{a.max_total - a.k} new tokens | stop ids {list(STOP_IDS)} | {len(sel) * (1 + SAMPLES)} arms in all')
    for k in range(a.num_shards):
        mine = shard_rows(rows, k, a.num_shards, a.limit)
        done = read_decoded(decode_path(data_root, a.run, k, a.num_shards))
        log(f'decode shard {k}/{a.num_shards}: {len(mine)} prompts, {len(mine) * (1 + SAMPLES)} arms | {len(done)} '
            'lines done')


def main(argv=None):
    a = parse_args(argv)
    data_root = Path(a.data_root) if a.data_root else common.DATA
    if a.prompts is None:
        a.prompts = str(data_root / EXPERIMENT / 'prompts.jsonl')
    if a.step == 'build':
        build(data_root, a)
        return 0
    if a.step == 'summarize':
        if a.dry_run:
            rows, sha = load_prompts(a.prompts)
            plan_report(data_root, a, rows, sha)
            log('dry run: nothing written')
            return 0
        run_summarize(data_root, a)
        return 0
    rows, prompts_sha = load_prompts(a.prompts)
    if a.dry_run:
        plan_report(data_root, a, rows, prompts_sha)
        cfg, _ = rule_info(a.rule)
        log(f'rule {a.rule}: {json.dumps(cfg.to_dict())}')
        log('dry run: no model load, nothing written')
        return 0
    o_path = openings_path(data_root, a.run)
    o_settings = opening_settings(a, prompts_sha)
    if a.step == 'openings':
        done = read_openings(o_path, repair=True)
        todo = [r for r in selected(rows, a.num_shards, a.limit) if r['id'] not in done]
        log(f'openings | run {a.run} | {len(done)} done | {len(todo)} to do | K {a.k} | temperature {a.temperature} | '
            f'top-p {a.top_p} | seed {a.seed}')
        check_meta(o_path.with_name('openings.meta.json'), o_settings, OPENING_META_KEYS)
        if not todo:
            log('nothing to do')
            return 0
        gpu = require_cuda()
        ensure_meta(o_path.with_name('openings.meta.json'),
                    dict(run=a.run, settings=o_settings, host=socket.gethostname(), gpu=gpu,
                         starts=[dict(time=stamp_dict(), done_before=len(done), todo=len(todo))]), OPENING_META_KEYS)
        n = run_openings(todo, load_sampler(a), o_path, a.seed, a.k, SAMPLES, STOP_IDS, log=log)
        log(f'openings complete: {n} lines written by this start')
        return 0
    # decode
    openings = read_openings(o_path)
    o_meta = o_path.with_name('openings.meta.json')
    if not o_meta.is_file():
        raise SystemExit(f'{o_meta} missing; run --openings first')
    old = json.loads(o_meta.read_text())['settings']
    diff = [k for k in OPENING_META_KEYS if old.get(k) != o_settings[k]]
    if diff:
        raise SystemExit(f'the openings of run {a.run} have other settings ({", ".join(diff)})')
    mine = shard_rows(rows, a.shard, a.num_shards, a.limit)
    out = decode_path(data_root, a.run, a.shard, a.num_shards)
    done = read_decoded(out, repair=True)
    plan = decode_plan(mine, openings, done)
    log(f'decode | run {a.run} | shard {a.shard}/{a.num_shards} | limit {a.limit} | {len(mine)} prompts | {len(done)} '
        f'lines done | {len(plan)} to do | cap {a.max_total - a.k} new tokens | stop ids {list(STOP_IDS)}')
    cfg, r_info = rule_info(a.rule)
    if cfg.enabled:
        raise SystemExit(f'{a.rule} is not the strict rule (admission is enabled)')
    if not (Path(a.drafter) / 'model.safetensors').is_file():
        raise SystemExit(f'drafter weights missing: {a.drafter}/model.safetensors')
    d_info = dict(path=str(Path(a.drafter).resolve()), sha256=file_sha256(Path(a.drafter) / 'model.safetensors'))
    settings = dict(k=a.k, max_total=a.max_total, stop_ids=list(STOP_IDS), block_size=BLOCK_SIZE,
                    num_shards=a.num_shards, limit=a.limit, drafter=d_info, rule=r_info, prompts_sha256=prompts_sha,
                    openings={k: o_settings[k] for k in OPENING_META_KEYS}, temperature=0.0,
                    decoder='admission.generate_with_admission (pinned official DFlash decoder) + AdmissionHook(strict)')
    check_meta(decode_meta_path(data_root, a.run, a.shard, a.num_shards), settings, DECODE_META_KEYS)
    if not plan:
        log('nothing to do')
        return 0
    gpu = require_cuda()
    ensure_meta(decode_meta_path(data_root, a.run, a.shard, a.num_shards),
                dict(run=a.run, shard=a.shard, settings=settings, host=socket.gethostname(), gpu=gpu,
                     starts=[dict(time=stamp_dict(), done_before=len(done), todo=len(plan))]), DECODE_META_KEYS)
    n = run_decode(plan, load_decoder(a, cfg), out, a.max_total, log=log)
    log(f'shard {a.shard}/{a.num_shards} complete: {n} lines written by this start')
    return 0


if __name__ == '__main__':
    sys.exit(main())
