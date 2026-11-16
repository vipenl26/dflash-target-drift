"""Stage 0 of co-align-v1: original-target rollouts for drafter training.

Writes one source run in the MDPD layout, so `levers_train.load_rollouts`
and `Evaluator` read it unchanged:

* data/<run>/prompts.jsonl  : id, domain, prompt, answer/tests, input_ids, partition, source
* data/<run>/rollouts.jsonl : prompt_id, partition, step 0, output_ids, completed, trace, source
* data/<run>/manifest.json  : counts, dataset revisions, prompt_ids (so later runs exclude them)

Prompts come from unused training splits only (GSM8K train, numeric MATH train,
CodeAlpaca, Alpaca). Existing original-target greedy rollouts of earlier runs
are imported, not regenerated. New rollouts use the strict DFlash decoder; it
is lossless, so the text equals greedy autoregressive output.

Stages: prompts -> import -> rollout. Each stage is idempotent; rollout resumes
by prompt id.
"""
import argparse
import json
import random
import time

import torch

import common
import levers
import sld_collect
from speculation import speculative

MDPD_RUN = 'mdpd-v1-full-s17-r03'
MATH_SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'


def pinned_revision(repo):
    from huggingface_hub import HfApi
    return HfApi().dataset_info(repo).sha


def instruction_rows(spec, key, domain, count, seed, tok, max_prompt_tokens, manifest):
    """Alpaca-style rows (instruction, input, output) as chat prompts, pinned to one dataset revision."""
    from datasets import load_dataset
    entry = manifest.get(key) or {}
    revision = entry.get('revision') or pinned_revision(spec['repo'])
    ds = load_dataset(spec['repo'], split=spec['split'], revision=revision, cache_dir=str(common.DATA / 'hf/datasets'))
    manifest[key] = dict(repo=spec['repo'], split=spec['split'], revision=revision, rows=len(ds))
    rng = random.Random(seed + sum(map(ord, key)))
    order = list(range(len(ds)))
    rng.shuffle(order)
    rows = []
    for index in order:
        row = ds[index]
        prompt = row['instruction'].strip()
        if row.get('input', '').strip():
            prompt += '\n\n' + row['input'].strip()
        if not prompt:
            continue
        ids = tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False)
        if len(ids) > max_prompt_tokens:
            continue
        rows.append(dict(id=f'{key}:train:{index}', domain=domain, prompt=prompt, answer=None, input_ids=ids,
                         source_split='train', partition='train', source=key))
        if len(rows) == count:
            break
    return rows


def build_prompts(cfg, tok, seed, out):
    """New prompts from unused pools. Validation rows: the first N per domain with a checkable answer."""
    manifest_path = common.DATA / 'dataset-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    used = sld_collect.used_prompt_ids(MDPD_RUN)
    take = cfg['take']
    rows = []
    for r in sld_collect.fresh_gsm8k_prompts(MDPD_RUN, take['gsm8k'], seed, tok, cfg['max_prompt_tokens']):
        rows.append(dict(r, partition='train', source='gsm8k'))
    for r in sld_collect.pool_prompts('math-train', take['math-train'], seed, used):
        rows.append(dict(r, partition='train', source='math-train'))
    rows += instruction_rows(cfg['code_alpaca'], 'code-alpaca', 'code', take['code-alpaca'], seed, tok,
                             cfg['max_prompt_tokens'], manifest)
    rows += instruction_rows(cfg['alpaca'], 'alpaca', 'general', take['alpaca'], seed, tok,
                             cfg['max_prompt_tokens'], manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    # Validation: math from GSM8K and MATH (numeric check), general from Alpaca (unchecked).
    per = cfg['validation_per_domain']
    counts = {}
    for r in rows:
        key = r['source'] if r['domain'] == 'math' else r['domain']
        if key in ('gsm8k', 'math-train', 'general') and counts.get(key, 0) < (per // 2 if r['domain'] == 'math' else per):
            r['partition'] = 'validation'
            counts[key] = counts.get(key, 0) + 1
    return rows


def imported(cfg, per_domain_validation):
    """Original-target greedy rollouts recorded by earlier runs, with their prompt rows."""
    prompts, rollouts = {}, []
    for run in cfg['imports']:
        if run == MDPD_RUN:
            table = {r['id']: r for r in map(json.loads, (common.DATA / run / 'prompts.jsonl').read_text().splitlines())}
            for line in (common.DATA / run / 'rollouts.jsonl').read_text().splitlines():
                r = json.loads(line)
                if r['partition'] != 'train' or r['step'] != 0:
                    continue  # validation/monitor of MDPD are the 48 paired-eval prompts: never trained on
                row = table[r['prompt_id']]
                prompts[row['id']] = dict(row, partition='train', source=f'import:{run}')
                rollouts.append(dict(prompt_id=row['id'], partition='train', step=0, output_ids=r['output_ids'],
                                     completed=r['completed'], source=f'import:{run}'))
            continue
        folder = common.ROOT / 'results' / 'levers-v1' / run
        table = {r['id']: r for r in map(json.loads, (folder / 'extra-prompts.jsonl').read_text().splitlines())}
        for line in (folder / 'candidates.jsonl').read_text().splitlines():
            c = json.loads(line)
            if c['generator'] != 'greedy' or c['prompt_id'] not in table:
                continue
            row = table[c['prompt_id']]
            ident = row['id'] if run != 'sld-v1-collect-official' else row['id'] + ':official'
            prompts[ident] = dict(row, id=ident, partition='train', source=f'import:{run}')
            rollouts.append(dict(prompt_id=ident, partition='train', step=0, output_ids=c['output_ids'],
                                 completed=c['completed'], source=f'import:{run}'))
    # Code validation: MBPP rows with tests, held out of training here.
    held = 0
    for ident, row in prompts.items():
        if row['domain'] == 'code' and row.get('test_list') and held < per_domain_validation:
            row['partition'] = 'validation'
            held += 1
    for r in rollouts:
        r['partition'] = prompts[r['prompt_id']]['partition']
    return list(prompts.values()), rollouts


def status(path, **fields):
    common.write_json(path, dict(updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **fields))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/co-align-v1.json')
    p.add_argument('--stage', choices=['all', 'prompts', 'import', 'rollout'], default='all')
    p.add_argument('--limit', type=int, help='Rollout at most this many prompts (smoke)')
    a = p.parse_args()
    full = json.loads((common.ROOT / a.config).read_text())
    cfg = full['collect']
    run = full['source_run']
    out = common.DATA / run
    out.mkdir(parents=True, exist_ok=True)
    status_path = common.ROOT / 'artifacts' / f'{run}-collect-status.json'
    prompts_path, rollouts_path, manifest_path = out / 'prompts.jsonl', out / 'rollouts.jsonl', out / 'manifest.json'

    if a.stage in ('all', 'prompts', 'import') and not prompts_path.exists():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(common.BASE, local_files_only=True)
        new_rows = build_prompts(cfg, tok, full['seed'], out)
        old_rows, old_rollouts = imported(cfg, cfg['validation_per_domain'])
        rows = old_rows + [r for r in new_rows if r['id'] not in {o['id'] for o in old_rows}]
        with prompts_path.open('w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        with rollouts_path.open('w') as f:
            for r in old_rollouts:
                f.write(json.dumps(r) + '\n')
        counts = {}
        for r in rows:
            counts[(r['source'], r['partition'])] = counts.get((r['source'], r['partition']), 0) + 1
        common.write_json(manifest_path, dict(
            experiment_id=full['experiment_id'], seed=full['seed'], prompts=len(rows), imported_rollouts=len(old_rollouts),
            counts={f'{s}/{p}': n for (s, p), n in sorted(counts.items())},
            prompt_ids=[r['id'] for r in rows], max_prompt_tokens=cfg['max_prompt_tokens'],
            max_new_tokens=cfg['max_new_tokens'], decoder='strict DFlash (lossless greedy)'))
        status(status_path, stage='prompts-written', prompts=len(rows), imported=len(old_rollouts))
        print(json.dumps(dict(prompts=len(rows), imported=len(old_rollouts), counts={f'{s}/{p}': n for (s, p), n in sorted(counts.items())}), indent=1))
    if a.stage in ('prompts', 'import'):
        return

    rows = [json.loads(l) for l in prompts_path.read_text().splitlines()]
    done = {json.loads(l)['prompt_id'] for l in rollouts_path.read_text().splitlines()} if rollouts_path.exists() else set()
    todo = [r for r in rows if r['id'] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(done)} rollouts present, {len(todo)} to generate', flush=True)
    if not todo:
        status(status_path, stage='complete', rollouts=len(done))
        return
    levers.apply_memory_cap()
    target, tok = common.load_target()
    target.requires_grad_(False)
    draft = levers.load_draft()
    eos = target.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    eos_t = torch.tensor(eos_ids, device='cuda')
    started = time.time()
    with rollouts_path.open('a') as f:
        for i, row in enumerate(todo, 1):
            ids = torch.tensor([row['input_ids']], device='cuda')
            result, blocks = speculative(target, draft, ids, cfg['max_new_tokens'], eos_t)
            output = result[0, ids.shape[1]:].tolist()
            f.write(json.dumps(dict(prompt_id=row['id'], partition=row['partition'], step=0, output_ids=output,
                                    completed=bool(output) and output[-1] in eos_ids, trace=blocks, source='dflash')) + '\n')
            f.flush()
            if i % 20 == 0 or i == len(todo):
                rate = (time.time() - started) / i
                status(status_path, stage='rolling-out', done=len(done) + i, remaining=len(todo) - i,
                       seconds_per_prompt=rate, eta_hours=rate * (len(todo) - i) / 3600)
                print(json.dumps(dict(done=len(done) + i, remaining=len(todo) - i, seconds_per_prompt=round(rate, 2))), flush=True)
    status(status_path, stage='complete' if not a.limit else 'partial', rollouts=len(done) + len(todo))


if __name__ == '__main__':
    main()
