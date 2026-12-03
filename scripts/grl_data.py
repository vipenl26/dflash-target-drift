"""guarded-rl-v1 data: training and dev prompts for the correctness-gated RL of the target (line 16).

Command `prepare` (CPU only) writes <data>/guarded-rl-v1/{train,dev}.jsonl and manifest.json.

Sources (all local, offline):
  math   <data>/fresh-pools/math-train.jsonl: 4,825 MATH train problems with a numeric answer. The prompt field is
         the problem + the official \\boxed{} suffix (the MATH-500 format of the official DFlash benchmark).
  gsm8k  GSM8K main train split (7,473 rows) from the HF cache, pinned revision of dataset-manifest.json.
         Turn = question + the official \\boxed{} suffix (the GSM8K format of the official DFlash benchmark).
  mbpp   <data>/fresh-pools/mbpp-full-train-official.jsonl: 254 MBPP full-config train tasks (ids 601-974) in the
         official MBPP format (the bare task text). The eval set (MBPP sanitized test) also uses the bare text.

Prompt ids. The script builds the ids with vd_v1_fullset.build_prompts, the prompt builder of the 3090 full-set
eval: official chat template, one user turn, enable_thinking False, then tokenizer.encode. So a training prompt has
the same form as an eval prompt of the same domain.

Removals (each counted per domain and reason in the manifest):
  eval-id       MBPP task id in the MBPP test split (sanitized or full config). GSM8K and MATH come from train
                splits, so their ids can not be eval ids; the manifest records this check too.
  eval-text     normalized question text equal to an eval question: GSM8K test, MATH-500, MBPP test (sanitized
                prompt and full-config text), HumanEval prompt, MT-Bench turns. Normalized = lower case, every run
                of characters that are not a-z or 0-9 becomes one space, stripped.
  dev-official  one of the 48 rows of fresh-pools/dev-official.jsonl (by id, source_id or normalized text).
  duplicate     the same normalized text as an earlier kept row (order: math, gsm8k, mbpp; ids sorted).
  too-long      more than 400 prompt tokens.
  bad-answer    no usable reference answer (math without \\boxed{}, gsm8k without '####', mbpp without tests).

Dev hold-out: 32 prompts per domain (96), random.Random(17).sample over the sorted ids of each domain. The dev rows
never train.

Row fields: id, domain (math, gsm8k, mbpp), turn (the user message), input_ids, prompt_tokens, grader (the row in the
form the grader takes: math {answer}, gsm8k {question, answer}, mbpp {task_id, code, test_list, test_imports}),
source.

Use:  python scripts/grl_data.py prepare [--out DIR]
"""
import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import os

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DOMAINS = ('math', 'gsm8k', 'mbpp')
SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
MAX_PROMPT_TOKENS = 400
DEV_PER_DOMAIN = 32
SEED = 17
OUT_NAME = 'guarded-rl-v1'
EVAL_SETS = ('gsm8k', 'math500', 'mbpp', 'humaneval', 'mt-bench')


def stamp():
    return f'{dt.datetime.now(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def norm_text(text):
    """Lower case; each run of characters that are not a-z or 0-9 becomes one space."""
    return re.sub(r'[^a-z0-9]+', ' ', str(text).lower()).strip()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    # split('\n'), not splitlines(): a JSON line can hold U+2028 or other characters that splitlines() splits at.
    return [json.loads(l) for l in Path(path).read_text().split('\n') if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    tmp.replace(path)


# ---------------------------------------------------------------- formats and grader rows (pure)

def math_turn(problem):
    """The official MATH-500 turn: problem + suffix."""
    return problem + SUFFIX


def gsm8k_turn(question):
    """The official GSM8K turn: question + suffix."""
    return question + SUFFIX


def mbpp_turn(text):
    """The official MBPP turn: the bare task text."""
    return text


def math_grader(answer):
    """{answer: expected} for answer_grading.grade_math500; None without a \\boxed{} answer."""
    import answer_grading
    boxed = answer_grading.last_boxed(answer) if ('\\boxed' in answer or '\\fbox' in answer) else None
    return dict(answer=boxed) if boxed else None


def gsm8k_grader(question, answer):
    """{question, answer} for answer_grading.grade_gsm8k; None without a numeric '####' answer."""
    import answer_grading
    if '####' not in answer or answer_grading.gsm8k_number(answer.rsplit('####', 1)[1]) is None:
        return None
    return dict(question=question, answer=answer)


def mbpp_grader(row):
    """{task_id, code, test_list, test_imports} for code_grading.grade_mbpp (as ov_t_data.grader_row)."""
    tests = list(row.get('test_list') or [])
    if not tests:
        return None
    setup = row.get('test_setup_code') or ''
    return dict(task_id=int(row['task_id']), code=row.get('answer') or '', test_list=tests,
                test_imports=[setup] if setup.strip() else [])


# ---------------------------------------------------------------- sources

def hf_split(name, config, split, revision):
    from datasets import load_dataset
    args = (name, config) if config else (name,)
    return [dict(r) for r in load_dataset(*args, split=split, revision=revision,
                                          cache_dir=str(common.DATA / 'hf/datasets'))]


def load_sources(pools):
    """Candidate rows per domain: dicts with id, raw (question text), turn, grader, source."""
    manifest = json.loads((common.DATA / 'dataset-manifest.json').read_text())
    out = {d: [] for d in DOMAINS}
    bad = Counter()
    for r in read_jsonl(pools / 'math-train.jsonl'):
        if not r['prompt'].endswith(SUFFIX):
            raise ValueError(f"{r['id']}: math prompt does not end with the official suffix")
        g = math_grader(r['answer'])
        if g is None:
            bad['math'] += 1
            continue
        raw = r['prompt'][:-len(SUFFIX)]
        out['math'].append(dict(id=r['id'], raw=raw, turn=math_turn(raw), grader=g,
                                source=dict(file='fresh-pools/math-train.jsonl', subject=r.get('subject'),
                                            level=r.get('level'))))
    gsm = manifest['gsm8k']
    for i, r in enumerate(hf_split(gsm['repo'], gsm['config'], 'train', gsm['revision'])):
        g = gsm8k_grader(r['question'], r['answer'])
        if g is None:
            bad['gsm8k'] += 1
            continue
        out['gsm8k'].append(dict(id=f'gsm8k:train:{i}', raw=r['question'], turn=gsm8k_turn(r['question']),
                                 grader=g, source=dict(repo=gsm['repo'], split='train', index=i,
                                                       revision=gsm['revision'])))
    for r in read_jsonl(pools / 'mbpp-full-train-official.jsonl'):
        if r.get('prompt_format') != 'official-mbpp':
            raise ValueError(f"{r['id']}: not in the official MBPP format")
        g = mbpp_grader(r)
        if g is None:
            bad['mbpp'] += 1
            continue
        out['mbpp'].append(dict(id=r['id'], raw=r['prompt'], turn=mbpp_turn(r['prompt']), grader=g,
                                source=dict(file='fresh-pools/mbpp-full-train-official.jsonl',
                                            task_id=int(r['task_id']))))
    return out, bad


def eval_references():
    """Normalized eval question texts (all eval sets) and the MBPP eval task ids."""
    import vd_v1_correctness as C
    manifest = json.loads((common.DATA / 'dataset-manifest.json').read_text())
    texts = {}
    info = {}
    rows, rev = C.load_rows('gsm8k')
    texts['gsm8k'] = {norm_text(r['question']) for r in rows}
    info['gsm8k'] = dict(split='test', rows=len(rows), revision=rev)
    rows, rev = C.load_rows('math500')
    texts['math500'] = {norm_text(r['problem']) for r in rows}
    info['math500'] = dict(split='test', rows=len(rows), revision=rev)
    rows, rev = C.load_rows('humaneval')
    texts['humaneval'] = {norm_text(r['prompt']) for r in rows}
    info['humaneval'] = dict(split='test', rows=len(rows), revision=rev)
    rows, rev = C.load_rows('mbpp')
    mb = manifest['mbpp']
    full_test = hf_split(mb['repo'], 'full', 'test', mb['revision'])
    texts['mbpp'] = {norm_text(r['prompt']) for r in rows} | {norm_text(r['text']) for r in full_test}
    mbpp_ids = {int(r['task_id']) for r in rows} | {int(r['task_id']) for r in full_test}
    info['mbpp'] = dict(split='test (sanitized) + test (full)', rows=len(rows), full_rows=len(full_test),
                        revision=rev, task_ids=[min(mbpp_ids), max(mbpp_ids)])
    cache = common.DATA / 'dflash-cache' / 'mt-bench.jsonl'
    mt = read_jsonl(cache)
    texts['mt-bench'] = {norm_text(t) for r in mt for t in r['turns']}
    info['mt-bench'] = dict(file=str(cache), lines=len(mt), sha256=sha256_file(cache))
    return texts, mbpp_ids, info


def dev_official(pools):
    rows = read_jsonl(pools / 'dev-official.jsonl')
    ids = {r['id'] for r in rows} | {r['source_id'] for r in rows if r.get('source_id')}
    texts = set()
    for r in rows:
        p = r['prompt']
        texts.add(norm_text(p[:-len(SUFFIX)] if p.endswith(SUFFIX) else p))
    return ids, texts, len(rows)


# ---------------------------------------------------------------- selection (pure)

def select(candidates, eval_texts, mbpp_eval_ids, dev_ids, dev_texts, removed_ids=None):
    """Apply the eval, dev-official and duplicate filters. Returns (kept per domain, removed Counter per domain).

    removed_ids (optional dict): gets {domain: {reason: [ids]}} of the removed rows.
    """
    all_eval = set().union(*eval_texts.values()) if eval_texts else set()
    kept = {d: [] for d in DOMAINS}
    removed = {d: Counter() for d in DOMAINS}
    seen = set()
    for d in DOMAINS:
        for c in sorted(candidates.get(d, []), key=lambda c: c['id']):
            n = norm_text(c['raw'])
            if d == 'mbpp' and int(c['grader']['task_id']) in mbpp_eval_ids:
                reason = 'eval-id'
            elif n in all_eval:
                reason = 'eval-text'
            elif c['id'] in dev_ids or n in dev_texts:
                reason = 'dev-official'
            elif n in seen:
                reason = 'duplicate'
            else:
                seen.add(n)
                kept[d].append(c)
                continue
            removed[d][reason] += 1
            if removed_ids is not None:
                removed_ids.setdefault(d, {}).setdefault(reason, []).append(c['id'])
    return kept, removed


def split_dev(rows_by_domain, per_domain=DEV_PER_DOMAIN, seed=SEED):
    """Per domain (in DOMAINS order) random.Random(seed).sample of `per_domain` ids from the sorted ids."""
    rng = random.Random(seed)
    train, dev = [], []
    for d in DOMAINS:
        rows = sorted(rows_by_domain.get(d, []), key=lambda r: r['id'])
        if len(rows) < per_domain:
            raise ValueError(f'{d}: {len(rows)} rows, fewer than the {per_domain} dev rows')
        pick = set(rng.sample([r['id'] for r in rows], per_domain))
        dev += [r for r in rows if r['id'] in pick]
        train += [r for r in rows if r['id'] not in pick]
    return train, dev


def encoder(tokenizer):
    """Prompt ids exactly as the 3090 full-set eval builds them (vd_v1_fullset.build_prompts)."""
    import vd_v1_fullset as F

    def encode(domain, turn):
        return F.build_prompts(tokenizer, domain, [turn])[0]['input_ids'][0].tolist()
    return encode


def finish_rows(kept, encode, max_tokens=MAX_PROMPT_TOKENS):
    """Add input_ids; drop rows with more than max_tokens prompt tokens. Returns (rows per domain, too-long counts)."""
    out = {d: [] for d in DOMAINS}
    too_long = Counter()
    for d in DOMAINS:
        for c in kept[d]:
            ids = encode(d, c['turn'])
            if len(ids) > max_tokens:
                too_long[d] += 1
                continue
            out[d].append(dict(id=c['id'], domain=d, turn=c['turn'], input_ids=ids, prompt_tokens=len(ids),
                               grader=c['grader'], source=c['source']))
    return out, too_long


# ---------------------------------------------------------------- command

def prepare(a):
    from transformers import AutoTokenizer
    pools = common.DATA / 'fresh-pools'
    out = Path(a.out) if a.out else common.DATA / OUT_NAME
    tok = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
    log('reading sources')
    candidates, bad = load_sources(pools)
    log('candidates: ' + json.dumps({d: len(v) for d, v in candidates.items()}))
    eval_texts, mbpp_ids, eval_info = eval_references()
    dev_ids, dev_texts, dev_rows = dev_official(pools)
    removed_ids = {}
    kept, removed = select(candidates, eval_texts, mbpp_ids, dev_ids, dev_texts, removed_ids)
    log('encoding prompts with vd_v1_fullset.build_prompts (the eval prompt builder)')
    rows, too_long = finish_rows(kept, encoder(tok), a.max_prompt_tokens)
    for d in DOMAINS:
        removed[d]['too-long'] += too_long[d]
        removed[d]['bad-answer'] += bad[d]
    train, dev = split_dev(rows, a.dev_per_domain, a.seed)
    write_jsonl(out / 'train.jsonl', train)
    write_jsonl(out / 'dev.jsonl', dev)
    # Checks after writing: no eval text, train and dev disjoint.
    all_eval = set().union(*eval_texts.values())
    leaks = [r['id'] for r in train + dev if norm_text(r['turn'][:-len(SUFFIX)] if r['domain'] != 'mbpp'
                                                       else r['turn']) in all_eval]
    if leaks:
        raise SystemExit(f'eval text in the output: {leaks[:3]}')
    if {r['id'] for r in train} & {r['id'] for r in dev}:
        raise SystemExit('train and dev share ids')
    counts = {d: dict(candidates=len(candidates[d]) + bad[d], train=sum(r['domain'] == d for r in train),
                      dev=sum(r['domain'] == d for r in dev), removed=dict(sorted(removed[d].items())),
                      max_prompt_tokens=max((r['prompt_tokens'] for r in rows[d]), default=0),
                      mean_prompt_tokens=round(sum(r['prompt_tokens'] for r in rows[d]) / max(len(rows[d]), 1), 1))
              for d in DOMAINS}
    manifest = dict(
        kind='guarded-rl-v1 prompts (line 16)', generated=stamp(), seed=a.seed, dev_per_domain=a.dev_per_domain,
        max_prompt_tokens=a.max_prompt_tokens, counts=counts,
        totals=dict(train=len(train), dev=len(dev)), removed_ids=removed_ids,
        removal_reasons={
            'eval-id': 'MBPP task id in the MBPP test split (sanitized or full config)',
            'eval-text': 'normalized text equal to a question of GSM8K test, MATH-500, MBPP test, HumanEval or MT-Bench',
            'dev-official': 'one of the 48 rows of fresh-pools/dev-official.jsonl (id, source_id or text)',
            'duplicate': 'normalized text equal to an earlier kept row',
            'too-long': f'more than {a.max_prompt_tokens} prompt tokens',
            'bad-answer': 'no usable reference answer'},
        id_checks=dict(gsm8k='train split only; the eval is the test split', math='MATH train split only; MATH-500 '
                       'is from the test split', mbpp=f'task ids {min(mbpp_ids)}-{max(mbpp_ids)} of the test split '
                       'removed by id'),
        prompt_format=dict(builder='vd_v1_fullset.build_prompts (official chat template, enable_thinking False, '
                                   'tokenizer.encode)', math='problem + suffix', gsm8k='question + suffix',
                           mbpp='bare task text', suffix=SUFFIX),
        sources=dict(math=dict(file=str(pools / 'math-train.jsonl'), sha256=sha256_file(pools / 'math-train.jsonl')),
                     mbpp=dict(file=str(pools / 'mbpp-full-train-official.jsonl'),
                               sha256=sha256_file(pools / 'mbpp-full-train-official.jsonl')),
                     gsm8k=json.loads((common.DATA / 'dataset-manifest.json').read_text())['gsm8k'] | dict(split='train'),
                     dev_official=dict(file=str(pools / 'dev-official.jsonl'), rows=dev_rows,
                                       sha256=sha256_file(pools / 'dev-official.jsonl'))),
        eval_sets=eval_info, tokenizer=str(common.BASE),
        outputs={name: dict(rows=n, sha256=sha256_file(out / name)) for name, n in
                 (('train.jsonl', len(train)), ('dev.jsonl', len(dev)))})
    common.write_json(out / 'manifest.json', manifest)
    log('wrote ' + str(out) + ': ' + json.dumps(dict(totals=manifest['totals'], counts=counts)))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('prepare', help='write train.jsonl, dev.jsonl and manifest.json (CPU)')
    q.add_argument('--out', help=f'output directory (default <data>/{OUT_NAME})')
    q.add_argument('--seed', type=int, default=SEED)
    q.add_argument('--dev-per-domain', type=int, default=DEV_PER_DOMAIN)
    q.add_argument('--max-prompt-tokens', type=int, default=MAX_PROMPT_TOKENS)
    a = p.parse_args(argv)
    return prepare(a)


if __name__ == '__main__':
    sys.exit(main())
