"""Download and prepare fresh training-prompt pools for sequence-level drift.

Pools (training splits only; benchmark test and validation examples are never used):
* math-train: MATH training problems (EleutherAI/hendrycks_math, seven subjects)
  whose reference answer is a plain number, so the existing numeric checker applies.
* mbpp-full-train: MBPP full-configuration training tasks (task ids 601-974) that
  are not already used through the sanitized split by any earlier run.

Each row has the fields the collector and the checker need: id, domain, prompt,
answer, input_ids, source_split, partition, and for code test_list and
test_setup_code. Revisions are pinned and recorded in the shared dataset manifest.
"""
import argparse
import json
import random

import common
from mdpd_checks import code_prompt, math_answer

MATH_REPO, MATH_REV = 'EleutherAI/hendrycks_math', '21a5633873b6a120296cce3e2df9d5550074f4a3'
MATH_SUBJECTS = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra',
                 'number_theory', 'prealgebra', 'precalculus']
MATH_SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'


def used_prompt_ids():
    used = set()
    for path in common.DATA.glob('*/prompts.jsonl'):
        used.update(json.loads(l)['id'] for l in path.read_text().splitlines() if l.strip())
    for path in common.DATA.glob('*/manifest.json'):
        old = json.loads(path.read_text())
        for key, value in old.items():
            if key.endswith('prompt_ids') and isinstance(value, list):
                used.update(value)
    for path in (common.ROOT / 'results').glob('*/*/extra-prompts.jsonl'):
        used.update(json.loads(l)['id'] for l in path.read_text().splitlines() if l.strip())
    return used


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-prompt-tokens', type=int, default=400)
    p.add_argument('--seed', type=int, default=17)
    a = p.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.BASE, local_files_only=True)
    cache = str(common.DATA / 'hf/datasets')
    manifest_path = common.DATA / 'dataset-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    used = used_prompt_ids()
    out = common.DATA / 'fresh-pools'
    out.mkdir(parents=True, exist_ok=True)

    def encode(prompt):
        return tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=False)

    # MATH training problems with plain numeric answers.
    math_rows, math_total, math_nonnumeric, math_long = [], 0, 0, 0
    for subject in MATH_SUBJECTS:
        ds = load_dataset(MATH_REPO, subject, split='train', revision=MATH_REV, cache_dir=cache)
        for index, row in enumerate(ds):
            math_total += 1
            if math_answer(row['solution'], reference=True) is None:
                math_nonnumeric += 1
                continue
            prompt = row['problem'] + MATH_SUFFIX
            ids = encode(prompt)
            if len(ids) > a.max_prompt_tokens:
                math_long += 1
                continue
            math_rows.append(dict(id=f'math:train:{subject}:{index}', domain='math', prompt=prompt, answer=row['solution'],
                                  input_ids=ids, source_split='train', partition='train-extra',
                                  level=row['level'], subject=subject))
    manifest['math_train'] = dict(repo=MATH_REPO, config='all seven subjects', split='train', revision=MATH_REV,
                                  rows=math_total, numeric_rows=len(math_rows))

    # MBPP full-configuration training tasks not reachable through any used sanitized row.
    info = manifest['mbpp']
    used_task_ids = set()
    for split in ('train', 'validation', 'prompt', 'test'):
        san = load_dataset(info['repo'], 'sanitized', split=split, revision=info['revision'], cache_dir=cache)
        for index, row in enumerate(san):
            if split == 'test' or f'mbpp:{split}:{index}' in used:
                used_task_ids.add(int(row['task_id']))
    full = load_dataset(info['repo'], 'full', split='train', revision=info['revision'], cache_dir=cache)
    code_rows, code_skipped = [], dict(used=0, unparsable=0, long=0, no_tests=0)
    for row in full:
        task_id = int(row['task_id'])
        if task_id in used_task_ids:
            code_skipped['used'] += 1
            continue
        if not row['test_list']:
            code_skipped['no_tests'] += 1
            continue
        try:
            prompt = code_prompt(dict(prompt=row['text'], code=row['code']))
        except Exception:
            code_skipped['unparsable'] += 1
            continue
        ids = encode(prompt)
        if len(ids) > a.max_prompt_tokens:
            code_skipped['long'] += 1
            continue
        code_rows.append(dict(id=f'mbpp-full:train:{task_id}', domain='code', prompt=prompt, answer=row['code'],
                              input_ids=ids, source_split='train', partition='train-extra', task_id=task_id,
                              test_list=list(row['test_list']), test_setup_code=row['test_setup_code'] or ''))
    manifest['mbpp_full'] = dict(repo=info['repo'], config='full', split='train', revision=info['revision'],
                                 rows=len(full), fresh_rows=len(code_rows))
    rng = random.Random(a.seed)
    for name, rows in (('math-train', math_rows), ('mbpp-full-train', code_rows)):
        rng.shuffle(rows)
        with (out / f'{name}.jsonl').open('w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    summary = dict(math=dict(total=math_total, non_numeric=math_nonnumeric, too_long=math_long, kept=len(math_rows)),
                   code=dict(full_train=len(full), skipped=code_skipped, kept=len(code_rows), used_task_ids=len(used_task_ids)),
                   used_prompt_ids=len(used), seed=a.seed, max_prompt_tokens=a.max_prompt_tokens)
    common.write_json(out / 'manifest.json', summary)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
