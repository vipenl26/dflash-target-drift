"""Matched, disjoint math accuracy and isolated code pass@1 diagnostics."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import time

import common
import torch
from datasets import load_from_disk
from mdpd_checks import check_answer, code_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter')
    parser.add_argument('--limit', type=int, default=64)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--domains', nargs='+', choices=['math', 'code'], default=['math', 'code'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume-from', help='Reuse completed examples from a matching partial evaluation')
    args = parser.parse_args()
    inference = 'merged_bf16' if args.adapter else 'original_bf16'
    records = []
    provenance = []
    if args.resume_from:
        previous = json.loads(Path(args.resume_from).read_text())
        for key, expected in dict(adapter=args.adapter, limit=args.limit,
                                  max_new_tokens=args.max_new_tokens, seed=17,
                                  domains=args.domains, inference=inference).items():
            if previous.get(key) != expected:
                parser.error(f'Resume settings differ: {key}')
        records = previous['records']
        if len({r['id'] for r in records}) != len(records):
            parser.error('Duplicate example IDs in resume file')
        provenance = previous.get('resume_sources', []) + [dict(
            path=str(Path(args.resume_from).resolve()),
            sha256=hashlib.sha256(Path(args.resume_from).read_bytes()).hexdigest(),
            evaluator_sha256=previous['evaluator_sha256'], examples=len(records))]
    completed = {r['id']: r for r in records}
    torch.set_num_threads(4)
    model, tok = common.load_target(args.adapter)
    if args.adapter:
        model = model.merge_and_unload(safe_merge=True).eval()
    expected_ids = set()

    def save(complete=False):
        summary = {d: dict(examples=sum(r['domain'] == d for r in records),
                           correct=sum(r['domain'] == d and r['check']['passed'] for r in records))
                   for d in ['math', 'code']}
        common.write_json(args.output, dict(adapter=args.adapter, limit=args.limit,
            max_new_tokens=args.max_new_tokens, seed=17, summary=summary, records=records,
            domains=args.domains, inference=inference, complete=complete,
            evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            resume_sources=provenance, quality_budget_certified=False))
        return summary

    for task, domain in [('gsm8k', 'math'), ('mbpp', 'code')]:
        if domain not in args.domains:
            continue
        dataset = load_from_disk(str(common.DATA/task))
        order = list(range(len(dataset))); random.Random(17).shuffle(order)
        for index in order[:args.limit]:
            row = dataset[index]
            if domain == 'math':
                prompt = row['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
                record = dict(id=f'{task}:test:{index}', domain=domain, answer=row['answer'])
            else:
                prompt = code_prompt(row)
                record = dict(id=f'{task}:test:{index}', domain=domain,
                    test_list=row['test_list'], test_setup_code=row.get('test_setup_code', ''))
            expected_ids.add(record['id'])
            if record['id'] in completed:
                if completed[record['id']]['prompt'] != prompt:
                    raise ValueError(f'Resume prompt differs: {record["id"]}')
                continue
            ids = tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                output = model.generate(ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
            tokens = output[0, ids.shape[1]:].tolist()
            eos = model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else eos
            text = tok.decode(tokens, skip_special_tokens=True)
            result = dict(id=record['id'], domain=domain, prompt=prompt, output_ids=tokens,
                output_text=text, check=check_answer(record, text, bool(tokens and tokens[-1] in eos)))
            records.append(result)
            summary = save()
            print(json.dumps(dict(id=result['id'], check=result['check'], summary=summary)), flush=True)
    if {r['id'] for r in records} != expected_ids:
        raise ValueError('Resume file contains examples outside the requested evaluation')
    save(complete=True)


if __name__ == '__main__':
    main()
