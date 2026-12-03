"""Prompts of the DSpark gap sweep (2026-11-26, user: "pause the rollout and run the sweep"). CPU, friday.

Output: <data root>/dspark-gapsweep-v1/prompts.jsonl + manifest.json.
  1. Every line of dflash5-free-pilot-v1/prompts.jsonl, byte for byte (256 train + 48 validation rows). Thus
     dspark_ladder.select_prompts gives the same first 128 train rows and the same 48 validation rows as the ladder.
  2. 150 new reference rows with answers, partition 'reference':
       50 GSM8K train (pinned openai/gsm8k main train cache), id gsm8k:train:<index>
       50 MATH train with a numeric boxed answer (fresh-pools/math-train.jsonl), id math:train:<subject>:<index>
       50 MBPP with test_list (pinned google-research-datasets/mbpp caches, sanitized train / validation / prompt,
          then full validation / prompt; never a test split), id mbpp:<config split>:<index or task id>
     The prompt text and the input_ids are made exactly as for the dev rows of the same kind (the test rebuilds the
     32 pilot dev rows byte for byte): GSM8K and MATH = question + SUFFIX, MBPP = mdpd_checks.code_prompt; Qwen3 chat
     template, enable_thinking False.
  A new row is not in any prompts.jsonl of the data root, nor in fresh-pools/dev-*.jsonl (ids and source ids). For
  MBPP the task id is compared, so a task used under another id form is also excluded. Rows with more than 400 prompt
  tokens are skipped (the limit of the fresh pools). Order: shuffled with SEED, the first rows that pass.
Test splits, MATH-500 and HumanEval (the final eval sets) are never read.
"""
import argparse
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SRC = 'dflash5-free-pilot-v1'
RUN = 'dspark-gapsweep-v1'
SEED = 20261126
COUNTS = dict(gsm8k=50, math=50, mbpp=50)
SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
MAX_PROMPT_TOKENS = 400
# MBPP pools in order of use. Sanitized rows: id mbpp:<split>:<index> (as the dev rows). Full rows: mbpp:full-<split>:<task id>.
MBPP_POOLS = (('sanitized', 'train'), ('sanitized', 'validation'), ('sanitized', 'prompt'),
              ('full', 'validation'), ('full', 'prompt'))


def encode(tok, prompt):
    ids = tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False)
    if hasattr(ids, 'keys'):
        ids = ids['input_ids']
    return [int(t) for t in ids]


def pinned_arrow(name, config, split):
    """The pinned HF cache file of a dataset split (revision from dataset-manifest.json)."""
    if 'test' in split:
        raise ValueError('test splits are final eval sets; not used here')
    rev = json.loads((common.DATA / 'dataset-manifest.json').read_text())[name]['revision']
    repo = {'gsm8k': 'openai___gsm8k', 'mbpp': 'google-research-datasets___mbpp'}[name]
    files = [f for f in (common.DATA / 'hf' / 'datasets' / repo / config).rglob(f'{name}-{split}.arrow')
             if rev in f.parts]
    if len(files) != 1:
        raise RuntimeError(f'expected one pinned cache for {name} {config} {split}, found {files}')
    return files[0]


def load_arrow(path):
    from datasets import Dataset
    return Dataset.from_file(str(path))


# ---------------------------------------------------------------- row makers (same form as the dev rows)

def gsm8k_row(index, row, tok, partition='reference'):
    prompt = row['question'] + SUFFIX
    return dict(id=f'gsm8k:train:{index}', domain='math', prompt=prompt, answer=row['answer'],
                input_ids=encode(tok, prompt), source_split='train', partition=partition, source='gsm8k')


def math_row(pool_row, tok, partition='reference'):
    """pool_row: a line of fresh-pools/math-train.jsonl (prompt = problem + SUFFIX)."""
    prompt = pool_row['prompt']
    return dict(id=pool_row['id'], domain='math', prompt=prompt, answer=pool_row['answer'],
                input_ids=encode(tok, prompt), source_split='train', partition=partition,
                level=pool_row.get('level'), subject=pool_row.get('subject'), source='math-train')


def mbpp_row(config, split, index, row, tok, partition='reference'):
    """A sanitized row keeps the form of the dev rows (id mbpp:<split>:<index>, test_setup_code ''); a full row gets
    id mbpp:full-<split>:<task id>. test_imports is kept so that the grader adds the imports of the tests."""
    from mdpd_checks import code_prompt
    if config == 'sanitized':
        prompt, ident, setup = code_prompt(row), f'mbpp:{split}:{index}', ''
        imports = list(row.get('test_imports') or [])
    else:
        prompt = code_prompt(dict(prompt=row['text'], code=row['code']))
        ident, setup = f"mbpp:full-{split}:{int(row['task_id'])}", row.get('test_setup_code') or ''
        imports = [setup] if setup else []
    return dict(id=ident, domain='code', prompt=prompt, answer=row['code'], input_ids=encode(tok, prompt),
                source_split=split, partition=partition, test_list=list(row['test_list']), test_setup_code=setup,
                test_imports=imports, task_id=int(row['task_id']), source=f'mbpp-{config}-{split}')


# ---------------------------------------------------------------- used ids

def used_ids(data_root):
    """Every id in any prompts.jsonl of the data root and in fresh-pools/dev-*.jsonl (ids and source ids)."""
    used = set()
    for path in Path(data_root).glob('*/prompts.jsonl'):
        with open(path) as f:
            for line in f:
                if line.strip():
                    used.add(json.loads(line)['id'])
    for path in (Path(data_root) / 'fresh-pools').glob('dev-*.jsonl'):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                used.add(r['id'])
                if r.get('source_id'):
                    used.add(r['source_id'])
    return used


def mbpp_task_index():
    """{(config, split, index): task id} for the non-test MBPP splits (sanitized and full)."""
    out = {}
    for config, split in (('sanitized', 'train'), ('sanitized', 'validation'), ('sanitized', 'prompt'),
                          ('full', 'train'), ('full', 'validation'), ('full', 'prompt')):
        for i, row in enumerate(load_arrow(pinned_arrow('mbpp', config, split))):
            out[(config, split, i)] = int(row['task_id'])
    return out


def used_mbpp_tasks(used, task_index):
    """Task ids reachable from a used id: mbpp:<split>:<index> (sanitized index), mbpp-full:train:<task>,
    mbpp-official:<split>:<task>, mbpp:full-<split>:<task>."""
    tasks = set()
    for i in used:
        parts = i.split(':')
        if len(parts) != 3 or not parts[0].startswith('mbpp') or not parts[2].isdigit():
            continue
        head, split, n = parts[0], parts[1], int(parts[2])
        if head == 'mbpp' and not split.startswith('full-'):
            t = task_index.get(('sanitized', split, n))
            if t is not None:
                tasks.add(t)
        else:
            tasks.add(n)
    return tasks


# ---------------------------------------------------------------- selection

def pick(candidates, count, seed, salt, ok):
    order = list(candidates)
    random.Random(f'{seed}|{salt}').shuffle(order)
    out = []
    for c in order:
        r = ok(c)
        if r is not None:
            out.append(r)
            if len(out) == count:
                break
    if len(out) < count:
        raise SystemExit(f'{salt}: only {len(out)} of {count} rows')
    return out


def build(data_root, tok, seed=SEED, counts=COUNTS):
    data_root = Path(data_root)
    used = used_ids(data_root)
    rows = []
    # GSM8K
    gsm = load_arrow(pinned_arrow('gsm8k', 'main', 'train'))

    def ok_gsm(i):
        if f'gsm8k:train:{i}' in used:
            return None
        r = gsm8k_row(i, gsm[i], tok)
        return r if len(r['input_ids']) <= MAX_PROMPT_TOKENS else None
    rows += pick(range(len(gsm)), counts['gsm8k'], seed, 'gsm8k', ok_gsm)
    # MATH
    pool = [json.loads(l) for l in (data_root / 'fresh-pools' / 'math-train.jsonl').read_text().splitlines() if l.strip()]

    def ok_math(r):
        if r['id'] in used or (r.get('source_id') and r['source_id'] in used):
            return None
        x = math_row(r, tok)
        return x if len(x['input_ids']) <= MAX_PROMPT_TOKENS else None
    rows += pick(pool, counts['math'], seed, 'math', ok_math)
    # MBPP: pools in order; each pool shuffled with the seed
    task_index = mbpp_task_index()
    used_tasks = used_mbpp_tasks(used, task_index)
    mb, seen = [], set()
    for config, split in MBPP_POOLS:
        ds = load_arrow(pinned_arrow('mbpp', config, split))
        order = list(range(len(ds)))
        random.Random(f'{seed}|mbpp|{config}|{split}').shuffle(order)
        for i in order:
            if len(mb) == counts['mbpp']:
                break
            row = ds[i]
            t = int(row['task_id'])
            if t in used_tasks or t in seen or not row['test_list']:
                continue
            try:
                x = mbpp_row(config, split, i, row, tok)
            except Exception:  # no function interface in the reference code
                continue
            if x['id'] in used or len(x['input_ids']) > MAX_PROMPT_TOKENS:
                continue
            mb.append(x)
            seen.add(t)
    if len(mb) < counts['mbpp']:
        raise SystemExit(f"mbpp: only {len(mb)} of {counts['mbpp']} rows")
    rows += mb
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data-root', default=str(common.DATA))
    p.add_argument('--source-run', default=SRC)
    p.add_argument('--run', default=RUN)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--force', action='store_true', help='write also when the run folder has a prompts.jsonl')
    a = p.parse_args(argv)
    root = Path(a.data_root)
    out = root / a.run
    if (out / 'prompts.jsonl').exists() and not a.force:
        raise SystemExit(f'{out}/prompts.jsonl exists; use --force')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    src_bytes = (root / a.source_run / 'prompts.jsonl').read_bytes()
    new = build(root, tok, a.seed)
    d5 = {json.loads(l)['id'] for l in (root / 'dflash5-v1' / 'prompts.jsonl').read_text().splitlines() if l.strip()}
    overlap = sorted(r['id'] for r in new if r['id'] in d5)
    body = src_bytes if src_bytes.endswith(b'\n') else src_bytes + b'\n'
    body += ''.join(json.dumps(r) + '\n' for r in new).encode()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'prompts.jsonl').write_bytes(body)
    kinds = {}
    for r in new:
        k = r['id'].split(':')[0]
        kinds[k] = kinds.get(k, 0) + 1
    mbpp_src = {}
    for r in new:
        if r['domain'] == 'code':
            mbpp_src[r['source']] = mbpp_src.get(r['source'], 0) + 1
    now = dt.datetime.now(IST)
    manifest = dict(kind='dspark-gapsweep-prompts', run=a.run, source_run=a.source_run,
                    source_prompts_sha256=hashlib.sha256(src_bytes).hexdigest(), seed=a.seed,
                    rule=__doc__.split('Output:')[1].split('Test splits')[0].strip(),
                    request='user 2026-11-26: "pause the rollout and run the sweep"',
                    counts=dict(source_rows=src_bytes.count(b'\n'), reference=kinds, mbpp_sources=mbpp_src,
                                overlap_dflash5_v1=len(overlap)),
                    overlap_dflash5_v1=overlap, reference_ids=[r['id'] for r in new],
                    outputs=dict(prompts_sha256=hashlib.sha256(body).hexdigest(), rows=body.count(b'\n')),
                    created=dict(ist=now.strftime('%Y-%m-%d %H:%M:%S IST')))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest['counts']), manifest['outputs']['rows'], 'rows')
    return 0


if __name__ == '__main__':
    sys.exit(main())
