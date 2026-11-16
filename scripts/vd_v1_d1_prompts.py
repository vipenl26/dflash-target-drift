"""vd-v1 stage D1 prompts: the training and development prompts of the branch labeller.

Output: <data>/vd-v1-d1/prompts.jsonl and <data>/vd-v1-d1/manifest.json. The script needs the tokenizer
only (CPU). It writes each file in one step (temporary file, then rename).

Prompts:
* train, gsm8k: 600 GSM8K training questions (pinned HF cache file gsm8k-train.arrow, the file that
  sld_collect.fresh_gsm8k_prompts reads). An earlier stage used some ids; the script excludes them
  (used_prompt_ids). A seeded shuffle selects the rows.
* train, math: 400 rows of fresh-pools/math-train.jsonl. The script excludes used ids and the source ids
  of the development rows. The prompt comes from the pinned HF row (EleutherAI/hendrycks_math).
* train, mbpp: all 254 rows of fresh-pools/mbpp-full-train-official.jsonl. Earlier stages used these
  tasks; the D1 design takes them all.
* dev: all 48 rows of fresh-pools/dev-official.jsonl (group math-extra -> math, code-official -> mbpp).
The script stops if train and dev share a source id or an input_ids sequence.

Format: the official DFlash benchmark format (third_party/dflash/dflash/benchmark.py). gsm8k uses the
official gsm8k format, math the math500 format and mbpp the bare official mbpp format. The input_ids come
from the official _apply_chat_template (enable_thinking False) and tokenizer.encode, as in
vd_v1_fullset.build_prompts.

Fields: prompt_id, id (the same value; earlier stages scan data/*/prompts.jsonl for 'id'), domain, split,
source (id of the source example; the same form in train and dev), pool, prompt, input_ids, answer,
test_list, test_setup_code, alias_function, order.
* answer: gsm8k = the HF answer text (it ends with '#### N'); math = the last \\boxed{} of the reference
  solution; mbpp = the reference code. For gsm8k and math, answer_grading.GRADERS[name](dict(answer=answer),
  text) grades an output (name 'gsm8k' or 'math500').
* test_list, test_setup_code, alias_function: mbpp only, null otherwise.
* order: per split, a seeded shuffle inside each domain, then the domains interleave at even spacing. Thus
  each prefix of the order has about the domain shares of the full split (a stopped run is a balanced
  subsample).
The manifest keeps train_prompt_ids and dev_prompt_ids, so later stages exclude these prompts.
"""
import common
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import statistics

import vd_v1_fullset as F  # puts the vendored decoder on sys.path and sets the offline flags

OUT_DIR = common.DATA / 'vd-v1-d1'
POOLS = common.DATA / 'fresh-pools'
SEED = 17
COUNTS = dict(gsm8k=600, math=400)  # mbpp: all rows of its pool
OFFICIAL_SET = dict(gsm8k='gsm8k', math='math500', mbpp='mbpp')  # official benchmark format of each domain
DOMAINS = ('gsm8k', 'math', 'mbpp')
FIELDS = ('prompt_id', 'id', 'domain', 'split', 'source', 'pool', 'prompt', 'input_ids', 'answer', 'test_list',
          'test_setup_code', 'alias_function', 'order')
MATH_REPO, MATH_REV = 'EleutherAI/hendrycks_math', '21a5633873b6a120296cce3e2df9d5550074f4a3'
MATH_POOL = 'math-train.jsonl'
MBPP_POOL = 'mbpp-full-train-official.jsonl'
DEV_POOL = 'dev-official.jsonl'
DEV_GROUPS = {'math-extra': 'math', 'code-official': 'mbpp'}
GRADERS = {'gsm8k': 'answer_grading.grade_gsm8k(dict(answer=answer), text)',
           'math': 'answer_grading.grade_math500(dict(answer=answer), text)',
           'mbpp': 'code_grading.grade_mbpp with test_list, test_setup_code (as test_imports) and alias_function'}


def canonical(ident):
    """An id without the ':official' suffix that some earlier runs add."""
    return ident[:-len(':official')] if ident.endswith(':official') else ident


def used_prompt_ids(data=None, root=None, skip=('vd-v1-d1',)):
    """Every prompt id that an earlier stage trained on, selected with or held out.

    The scan is the union of prepare_fresh_pools.used_prompt_ids and sld_collect.used_prompt_ids, plus the
    training/ rollout prompts. It skips the directories in ``skip``, so a second start of this script
    does not exclude its own prompts.
    """
    data = Path(data or common.DATA)
    root = Path(root or common.ROOT)
    used = set()

    def add(row):
        used.add(canonical(row['id']))
        if row.get('source_id'):
            used.add(canonical(row['source_id']))

    def rows(path):
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    for path in sorted(data.glob('*/prompts.jsonl')):
        if path.parent.name not in skip:
            for row in rows(path):
                add(row)
    for path in sorted(data.glob('*/manifest.json')):
        if path.parent.name in skip:
            continue
        for key, value in json.loads(path.read_text()).items():
            if key.endswith('prompt_ids') and isinstance(value, list):
                used.update(canonical(v) for v in value if isinstance(v, str))
    for path in sorted(root.glob('results/*/*/extra-prompts.jsonl')):
        for row in rows(path):
            add(row)
    training = data / 'training' / 'rollout-prompts.jsonl'
    if training.is_file():
        for row in rows(training):
            add(row)
    for path in sorted((data / 'fresh-pools').glob('dev-*.jsonl')):
        for row in rows(path):
            add(row)
    return used


def official_prompt(domain, row):
    """The official benchmark text of one source row (dict with the official field names)."""
    return F.official().DATASETS[OFFICIAL_SET[domain]]['format'](row)


def official_ids(tokenizer, prompt):
    """input_ids as the official _run_transformers loop builds them (first turn, enable_thinking False)."""
    text = F.official()._apply_chat_template(tokenizer, [{'role': 'user', 'content': prompt}], False)
    return tokenizer.encode(text)


def gsm8k_train_file():
    """The pinned GSM8K training split in the HF cache (the file of sld_collect.fresh_gsm8k_prompts)."""
    revision = json.loads((common.DATA / 'dataset-manifest.json').read_text())['gsm8k']['revision']
    files = [f for f in (common.DATA / 'hf/datasets').rglob('gsm8k-train.arrow') if revision in f.parts]
    if len(files) != 1:
        raise RuntimeError(f'Expected one pinned GSM8K training cache, found {files}')
    return files[0], revision


def math_rows_hf():
    """{(subject, index): HF row} of the pinned MATH training split (seven subjects, offline cache)."""
    from datasets import load_dataset
    import prepare_fresh_pools as P
    out = {}
    for subject in P.MATH_SUBJECTS:
        ds = load_dataset(MATH_REPO, subject, split='train', revision=MATH_REV, cache_dir=str(common.DATA / 'hf/datasets'))
        for index, row in enumerate(ds):
            out[(subject, index)] = row
    return out


def read_pool(name):
    path = POOLS / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def math_key(ident):
    """(subject, index) of an id of the form math:train:<subject>:<index>."""
    kind, split, subject, index = ident.split(':')
    if (kind, split) != ('math', 'train'):
        raise ValueError(f'not a MATH training id: {ident}')
    return subject, int(index)


def math_answer(solution):
    import answer_grading
    answer = answer_grading.last_boxed(solution)
    if answer is None:
        raise ValueError('MATH reference solution has no closed \\boxed{}')
    return answer


def make_row(prompt_id, domain, split, source, pool, prompt, input_ids, answer, test_list=None, test_setup_code=None,
             alias_function=None):
    return dict(prompt_id=prompt_id, id=prompt_id, domain=domain, split=split, source=source, pool=pool, prompt=prompt,
                input_ids=[int(x) for x in input_ids], answer=answer, test_list=test_list,
                test_setup_code=test_setup_code, alias_function=alias_function, order=None)


def interleave(rows, seed):
    """Set `order` (0 .. n-1) on rows of one split.

    A seeded shuffle orders the rows inside each domain. Row k of a domain with n rows gets the key
    (k + 0.5) / n; a seeded random number breaks ties. The sort by key interleaves the domains at even
    spacing, so each prefix holds about the domain shares of all rows (at most one row off per domain).
    """
    rng = random.Random(seed)
    keyed = []
    for domain in sorted({r['domain'] for r in rows}):
        part = sorted((r for r in rows if r['domain'] == domain), key=lambda r: r['prompt_id'])
        rng.shuffle(part)
        keyed += [((k + 0.5) / len(part), rng.random(), r) for k, r in enumerate(part)]
    keyed.sort(key=lambda x: (x[0], x[1]))
    for i, (_, _, r) in enumerate(keyed):
        r['order'] = i
    return [r for _, _, r in keyed]


def check_disjoint(train, dev):
    """Stop if train and dev share a source id or an input_ids sequence; also check unique prompt ids."""
    ids = [r['prompt_id'] for r in train + dev]
    if len(set(ids)) != len(ids):
        raise ValueError('prompt ids are not unique')
    shared = {r['source'] for r in train} & {r['source'] for r in dev}
    if shared:
        raise ValueError(f'train and dev share {len(shared)} source ids, e.g. {sorted(shared)[:3]}')
    shared_ids = {tuple(r['input_ids']) for r in train} & {tuple(r['input_ids']) for r in dev}
    if shared_ids:
        raise ValueError(f'train and dev share {len(shared_ids)} input_ids sequences')
    return dict(source_ids=0, input_ids=0)


def build(tokenizer, used, seed=SEED, counts=COUNTS):
    """All prompt rows (train then dev, each in order) and the build statistics."""
    stats = dict(pool_input_ids_differ=0, pool_prompt_differ=0)
    hf_math = math_rows_hf()
    dev = []
    for r in read_pool(DEV_POOL):
        domain = DEV_GROUPS[r['group']]
        if domain == 'math':
            hf = hf_math[math_key(r['source_id'])]
            prompt = official_prompt('math', dict(problem=hf['problem']))
            if hf['solution'] != r['answer']:
                raise ValueError(f"{r['id']}: pool row differs from the pinned HF row")
            row = make_row(r['id'], 'math', 'dev', r['source_id'], f'fresh-pools/{DEV_POOL}', prompt,
                           official_ids(tokenizer, prompt), math_answer(hf['solution']))
        else:
            prompt = official_prompt('mbpp', dict(prompt=r['prompt']))
            row = make_row(r['id'], 'mbpp', 'dev', f"mbpp:task:{int(r['task_id'])}", f'fresh-pools/{DEV_POOL}', prompt,
                           official_ids(tokenizer, prompt), r['answer'], list(r['test_list']), r['test_setup_code'],
                           bool(r['alias_function']))
        stats['pool_prompt_differ'] += row['prompt'] != r['prompt']
        stats['pool_input_ids_differ'] += row['input_ids'] != r['input_ids']
        dev.append(row)
    dev_sources = {r['source'] for r in dev}

    from datasets import Dataset
    path, revision = gsm8k_train_file()
    gsm = Dataset.from_file(str(path))
    rng = random.Random(seed + 1000)
    order = list(range(len(gsm)))
    rng.shuffle(order)
    train, skipped = [], dict(gsm8k=0, math=0)
    for index in order:
        ident = f'gsm8k:train:{index}'
        if ident in used:
            skipped['gsm8k'] += 1
            continue
        hf = gsm[index]
        prompt = official_prompt('gsm8k', dict(hf))
        train.append(make_row(ident, 'gsm8k', 'train', ident, f'hf:openai/gsm8k@{revision}:train', prompt,
                              official_ids(tokenizer, prompt), hf['answer']))
        if sum(r['domain'] == 'gsm8k' for r in train) == counts['gsm8k']:
            break

    pool = read_pool(MATH_POOL)
    rng = random.Random(seed + 2000)
    rng.shuffle(pool)
    taken = 0
    for r in pool:
        if taken == counts['math']:
            break
        if r['id'] in used or r['id'] in dev_sources:
            skipped['math'] += 1
            continue
        hf = hf_math[math_key(r['id'])]
        prompt = official_prompt('math', dict(problem=hf['problem']))
        if prompt != r['prompt'] or hf['solution'] != r['answer']:
            raise ValueError(f"{r['id']}: pool row differs from the pinned HF row")
        row = make_row(r['id'], 'math', 'train', r['id'], f'fresh-pools/{MATH_POOL}', prompt,
                       official_ids(tokenizer, prompt), math_answer(hf['solution']))
        stats['pool_input_ids_differ'] += row['input_ids'] != r['input_ids']
        train.append(row)
        taken += 1

    mbpp_used = 0
    for r in read_pool(MBPP_POOL):
        prompt = official_prompt('mbpp', dict(prompt=r['prompt']))
        row = make_row(r['id'], 'mbpp', 'train', f"mbpp:task:{int(r['task_id'])}", f'fresh-pools/{MBPP_POOL}', prompt,
                       official_ids(tokenizer, prompt), r['answer'], list(r['test_list']), r['test_setup_code'],
                       bool(r['alias_function']))
        stats['pool_prompt_differ'] += row['prompt'] != r['prompt']
        stats['pool_input_ids_differ'] += row['input_ids'] != r['input_ids']
        mbpp_used += canonical(r['id']) in used or f"mbpp-full:train:{int(r['task_id'])}" in used
        train.append(row)

    for domain, n in counts.items():
        got = sum(r['domain'] == domain for r in train)
        if got != n:
            raise ValueError(f'{domain}: {got} unused rows, {n} wanted')
    check_disjoint(train, dev)
    train = interleave(train, seed)
    dev = interleave(dev, seed + 1)
    stats.update(skipped_used=skipped, mbpp_used_by_earlier_stages=mbpp_used, gsm8k_revision=revision)
    return train + dev, stats


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description='Write the vd-v1 D1 prompts (tokenizer only, CPU).')
    p.add_argument('--output-dir', default=str(OUT_DIR))
    p.add_argument('--seed', type=int, default=SEED)
    a = p.parse_args(argv)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
    used = used_prompt_ids()
    F.log(f'used prompt ids found in earlier stages: {len(used)}')
    rows, stats = build(tokenizer, used, a.seed)
    text = ''.join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + '\n' for r in rows)
    out = Path(a.output_dir)
    write_atomic(out / 'prompts.jsonl', text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    counts = {split: {d: sum(r['split'] == split and r['domain'] == d for r in rows) for d in DOMAINS}
              for split in ('train', 'dev')}
    tokens = {f'{split}/{d}': statistics.fmean(len(r['input_ids']) for r in rows if (r['split'], r['domain']) == (split, d))
              for split in counts for d in DOMAINS if counts[split][d]}
    now = dt.datetime.now(dt.timezone.utc)
    manifest = dict(
        kind='vd-v1-d1-prompts', created=f'{now:%Y-%m-%d %H:%M:%S} UTC / {now.astimezone(F.IST):%H:%M:%S} IST',
        prompts_file='prompts.jsonl', prompts_sha256=sha, seed=a.seed, counts=counts,
        mean_input_tokens={k: round(v, 1) for k, v in tokens.items()},
        sources={'gsm8k': f'gsm8k-train.arrow (openai/gsm8k main, revision {stats["gsm8k_revision"]}), seeded shuffle '
                          f'(seed + 1000), used ids excluded',
                 'math': f'fresh-pools/{MATH_POOL}, seeded shuffle (seed + 2000), used ids and dev source ids excluded; '
                         f'prompt from {MATH_REPO}@{MATH_REV}',
                 'mbpp': f'all rows of fresh-pools/{MBPP_POOL}',
                 'dev': f'all rows of fresh-pools/{DEV_POOL}'},
        format={d: f'official {OFFICIAL_SET[d]} (dflash benchmark.py DATASETS format, _apply_chat_template, '
                   'enable_thinking False, tokenizer.encode)' for d in DOMAINS},
        graders=GRADERS, used_prompt_ids_found=len(used), excluded_used=stats['skipped_used'],
        mbpp_rows_used_by_earlier_stages=stats['mbpp_used_by_earlier_stages'],
        pool_rows_with_other_input_ids=stats['pool_input_ids_differ'],
        pool_rows_with_other_prompt=stats['pool_prompt_differ'],
        disjoint=dict(by_source=True, by_input_ids=True),
        tokenizer={k: common.model_source('Qwen3-4B')[k] for k in ('repo_id', 'revision')},
        fields=list(FIELDS),
        train_prompt_ids=[r['prompt_id'] for r in rows if r['split'] == 'train'],
        dev_prompt_ids=[r['prompt_id'] for r in rows if r['split'] == 'dev'])
    write_atomic(out / 'manifest.json', json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    F.log(f'wrote {out / "prompts.jsonl"} (sha256 {sha[:16]}): ' +
          ' | '.join(f'{split} ' + ', '.join(f'{d} {n}' for d, n in c.items()) for split, c in counts.items()))
    F.log(f"excluded used ids: {stats['skipped_used']} | mbpp rows used by earlier stages (kept): "
          f"{stats['mbpp_used_by_earlier_stages']} | pool rows whose input_ids differ from the official encoding: "
          f"{stats['pool_input_ids_differ']} | pool rows whose prompt differs: {stats['pool_prompt_differ']}")


if __name__ == '__main__':
    main()
