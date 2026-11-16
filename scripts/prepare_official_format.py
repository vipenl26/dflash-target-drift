"""Official-format prompts for sequence-level drift: a training pool and a development group.

The official DFlash evaluator formats MBPP as the bare task text (sanitized
`prompt` field) and GSM8K/MATH as the problem plus the `\\boxed{}` instruction.
This script writes:

* fresh-pools/mbpp-full-train-official.jsonl: the same 254 unused MBPP full-config
  training tasks as mbpp-full-train.jsonl, in the bare official format. Tests
  run with function-name aliasing (mdpd_checks.alias_preamble).
* fresh-pools/dev-official.jsonl: a development group never used for training:
  32 MBPP sanitized validation tasks (task ids 511-600, unused by any run) in the
  bare format, group `code-official`, and 16 numeric MATH training problems that
  the fresh collection did not draw, group `math-extra`.
"""
import argparse
import json
import random

import common


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--dev-code', type=int, default=32)
    p.add_argument('--dev-math', type=int, default=16)
    p.add_argument('--collection-extras', default='results/levers-v1/sld-v1-collect-fresh/extra-prompts.jsonl')
    a = p.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.BASE, local_files_only=True)
    pools = common.DATA / 'fresh-pools'
    manifest = json.loads((common.DATA / 'dataset-manifest.json').read_text())
    info = manifest['mbpp']
    cache = str(common.DATA / 'hf/datasets')

    def encode(prompt):
        return tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=False)

    # Training pool in the official format: same tasks as the interface-format pool.
    full = {int(r['task_id']): r for r in load_dataset(info['repo'], 'full', split='train', revision=info['revision'], cache_dir=cache)}
    train_rows = []
    for line in (pools / 'mbpp-full-train.jsonl').read_text().splitlines():
        r = json.loads(line)
        src = full[r['task_id']]
        prompt = src['text']
        train_rows.append(dict(id=f"mbpp-official:train:{r['task_id']}", domain='code', prompt=prompt, answer=src['code'],
                               input_ids=encode(prompt), source_split='train', partition='train-extra', task_id=r['task_id'],
                               test_list=list(src['test_list']), test_setup_code=src['test_setup_code'] or '', alias_function=True,
                               prompt_format='official-mbpp'))
    with (pools / 'mbpp-full-train-official.jsonl').open('w') as f:
        for r in train_rows:
            f.write(json.dumps(r) + '\n')

    # Development group: unused sanitized validation tasks, bare format.
    val = load_dataset(info['repo'], 'sanitized', split='validation', revision=info['revision'], cache_dir=cache)
    rng = random.Random(a.seed)
    order = list(range(len(val)))
    rng.shuffle(order)
    dev_rows = []
    for index in order[:a.dev_code]:
        r = val[index]
        prompt = r['prompt']
        dev_rows.append(dict(id=f"mbpp-official:validation:{int(r['task_id'])}", domain='code', group='code-official', prompt=prompt,
                             answer=r['code'], input_ids=encode(prompt), source_split='validation', partition='dev-official',
                             task_id=int(r['task_id']), test_list=list(r['test_list']), test_setup_code='\n'.join(r['test_imports']),
                             alias_function=True, prompt_format='official-mbpp'))
    drawn = {json.loads(l)['id'] for l in (common.ROOT / a.collection_extras).read_text().splitlines() if l.strip()}
    math_rows = [json.loads(l) for l in (pools / 'math-train.jsonl').read_text().splitlines() if l.strip()]
    math_rows = [r for r in math_rows if r['id'] not in drawn]
    rng.shuffle(math_rows)
    for r in math_rows[:a.dev_math]:
        dev_rows.append(dict(r, source_id=r['id'], id='dev-' + r['id'], group='math-extra', partition='dev-official', prompt_format='official-math'))
    with (pools / 'dev-official.jsonl').open('w') as f:
        for r in dev_rows:
            f.write(json.dumps(r) + '\n')
    summary = dict(train_official=len(train_rows), dev_code=sum(1 for r in dev_rows if r['group'] == 'code-official'),
                   dev_math=sum(1 for r in dev_rows if r['group'] == 'math-extra'), excluded_math_drawn=len(drawn),
                   mean_prompt_tokens=sum(len(r['input_ids']) for r in dev_rows) / len(dev_rows))
    common.write_json(pools / 'official-format-manifest.json', summary)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
