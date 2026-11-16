"""Overnight 2026-10-29, target line: the pilot and main prompt sets (CPU; needs the local HF cache).

Sources (training partitions only):
- gsm8k: the pinned GSM8K training split (vd_v1_d1_prompts.gsm8k_train_file). The 600 D1 training rows
  (data/target-drift/vd-v1-d1/prompts.jsonl) come first, then the other rows in a seeded order.
- math: fresh-pools/math-train.jsonl (MATH training problems with a numeric answer). The 400 D1 rows come
  first. The prompt is rebuilt from the pinned HF row, as D1 does.
- mbpp: the 254 D1 rows (fresh-pools/mbpp-full-train-official.jsonl), then the other MBPP tasks of the full
  configuration outside its test split (train 601-974, validation 511-600, prompt 1-10). Bare official format;
  tests run with function-name aliasing (alias_function True), as in D1.

Format: identical to the full-set harness (official DATASETS format of gsm8k, math500 and mbpp; official
_apply_chat_template with enable_thinking False; tokenizer.encode).

Overlap check against the evaluation sets (GSM8K test, MATH-500, HumanEval, MBPP sanitized test): a prompt is
dropped if its normalized user text or its normalized problem text equals one of an evaluation prompt, or if
its MBPP task id is in the evaluation set. The counts go to the manifest.

Sets: pilot = 200 prompts (75 gsm8k, 75 math, 50 mbpp). main = 2,500 prompts that contain the pilot prompts
(gsm8k and math share the rows that mbpp cannot fill: mbpp has at most 474 tasks). The order interleaves the
domains (vd_v1_d1_prompts.interleave).

Output: <out>/pilot/prompts.jsonl, <out>/main/prompts.jsonl, <out>/prompts-manifest.json.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import common
import vd_v1_fullset as F
import vd_v1_d1_prompts as D1

SEED = 17
PILOT = dict(gsm8k=75, math=75, mbpp=50)
MAIN_TOTAL = 2500
EVAL_SETS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'


def norm(text):
    return re.sub(r'\s+', ' ', text.strip().lower())


def eval_texts():
    """Normalized user turns and problem texts of the evaluation sets, and the MBPP sanitized test task ids."""
    texts = set()
    for name in EVAL_SETS:
        path = common.DATA / 'dflash-cache' / f'{name}.jsonl'
        for line in path.read_text().splitlines():
            if line.strip():
                turn = json.loads(line)['turns'][0]
                texts.add(norm(turn))
                if turn.endswith(SUFFIX):
                    texts.add(norm(turn[:-len(SUFFIX)]))
    from datasets import load_dataset
    info = json.loads((common.DATA / 'dataset-manifest.json').read_text())['mbpp']
    test = load_dataset(info['repo'], 'sanitized', split='test', revision=info['revision'],
                        cache_dir=str(common.DATA / 'hf/datasets'))
    return texts, {int(r['task_id']) for r in test}


def gsm8k_rows(tok, d1_ids):
    from datasets import Dataset
    path, revision = D1.gsm8k_train_file()
    ds = Dataset.from_file(str(path))
    rows = []
    for i, hf in enumerate(ds):
        pid = f'gsm8k:train:{i}'
        prompt = D1.official_prompt('gsm8k', dict(hf))
        rows.append(D1.make_row(pid, 'gsm8k', 'train', pid, f'hf:openai/gsm8k@{revision}:train', prompt,
                                D1.official_ids(tok, prompt), hf['answer']))
        rows[-1]['problem'] = hf['question']
    return rows


def math_rows(tok):
    hf_rows = D1.math_rows_hf()
    rows = []
    for r in D1.read_pool(D1.MATH_POOL):
        hf = hf_rows[D1.math_key(r['id'])]
        prompt = D1.official_prompt('math', dict(problem=hf['problem']))
        rows.append(D1.make_row(r['id'], 'math', 'train', r['id'], 'fresh-pools/math-train.jsonl', prompt,
                                D1.official_ids(tok, prompt), D1.math_answer(hf['solution'])))
        rows[-1]['problem'] = hf['problem']
    return rows


def mbpp_rows(tok, eval_ids):
    from datasets import load_dataset
    info = json.loads((common.DATA / 'dataset-manifest.json').read_text())['mbpp']
    cache = str(common.DATA / 'hf/datasets')
    rows, seen = [], set()
    for r in D1.read_pool(D1.MBPP_POOL):
        prompt = D1.official_prompt('mbpp', dict(prompt=r['prompt']))
        rows.append(D1.make_row(r['id'], 'mbpp', 'train', r['id'], 'fresh-pools/mbpp-full-train-official.jsonl',
                                prompt, D1.official_ids(tok, prompt), r['answer'], list(r['test_list']),
                                r['test_setup_code'], bool(r['alias_function'])))
        rows[-1]['problem'] = r['prompt']
        seen.add(int(r['task_id']))
    for split in ('train', 'validation', 'prompt'):
        ds = load_dataset(info['repo'], 'full', split=split, revision=info['revision'], cache_dir=cache)
        for hf in ds:
            task = int(hf['task_id'])
            if task in seen or task in eval_ids or not hf['test_list']:
                continue
            seen.add(task)
            pid = f'mbpp-official:{split}:{task}'
            prompt = D1.official_prompt('mbpp', dict(prompt=hf['text']))
            rows.append(D1.make_row(pid, 'mbpp', 'train', pid, f'hf:{info["repo"]}@{info["revision"]}:full:{split}',
                                    prompt, D1.official_ids(tok, prompt), hf['code'], list(hf['test_list']),
                                    hf['test_setup_code'] or '', True))
            rows[-1]['problem'] = hf['text']
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', default='results/overnight-1029/data')
    a = p.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    texts, eval_ids = eval_texts()
    d1 = [json.loads(l) for l in (common.DATA / 'vd-v1-d1' / 'prompts.jsonl').read_text().splitlines() if l.strip()]
    d1_train = {r['prompt_id'] for r in d1 if r['split'] == 'train'}
    d1_dev = {r['source'] for r in d1 if r['split'] == 'dev'}
    pools = dict(gsm8k=gsm8k_rows(tok, d1_train), math=math_rows(tok), mbpp=mbpp_rows(tok, eval_ids))
    stats = {}
    rng = random.Random(SEED)
    for domain, rows in pools.items():
        kept, dropped = [], dict(eval_overlap=0, dev=0, duplicate=0)
        seen = set()
        for r in rows:
            if norm(r['prompt']) in texts or norm(r['problem']) in texts:
                dropped['eval_overlap'] += 1
                continue
            if r['source'] in d1_dev:
                dropped['dev'] += 1
                continue
            key = norm(r['prompt'])
            if key in seen:
                dropped['duplicate'] += 1
                continue
            seen.add(key)
            kept.append(r)
        # D1 training rows first (seeded order inside), then the rest (seeded order).
        first = [r for r in kept if r['prompt_id'] in d1_train]
        rest = [r for r in kept if r['prompt_id'] not in d1_train]
        rng.shuffle(first)
        rng.shuffle(rest)
        pools[domain] = first + rest
        stats[domain] = dict(pool=len(rows), kept=len(kept), d1_train=len(first), dropped=dropped)
    pilot_counts = dict(PILOT)
    mbpp_main = min(len(pools['mbpp']), round(MAIN_TOTAL * PILOT['mbpp'] / sum(PILOT.values())))
    rest = MAIN_TOTAL - mbpp_main
    main_counts = dict(gsm8k=rest - rest // 2, math=rest // 2, mbpp=mbpp_main)
    out = common.ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    sets = {}
    for name, counts in (('pilot', pilot_counts), ('main', main_counts)):
        rows = []
        for domain, n in counts.items():
            if len(pools[domain]) < n:
                raise SystemExit(f'{domain}: {len(pools[domain])} rows, {n} needed')
            rows += [dict(r) for r in pools[domain][:n]]
        D1.interleave(rows, SEED)
        rows.sort(key=lambda r: r['order'])
        sets[name] = rows
        path = out / name / 'prompts.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
        path.write_text(text)
        stats[f'{name}_counts'] = counts
        stats[f'{name}_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    pilot_ids = {r['prompt_id'] for r in sets['pilot']}
    assert pilot_ids <= {r['prompt_id'] for r in sets['main']}, 'main must contain the pilot'
    stats.update(seed=SEED, eval_sets=list(EVAL_SETS), eval_texts=len(texts), mbpp_eval_task_ids=len(eval_ids),
                 format='official gsm8k / math500 / mbpp format, official _apply_chat_template (enable_thinking False)',
                 note='main contains the pilot prompts; gsm8k and math fill what mbpp cannot (474 MBPP tasks at most)')
    common.write_json(out / 'prompts-manifest.json', stats)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
