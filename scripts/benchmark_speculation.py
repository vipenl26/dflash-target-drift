"""Instrumented greedy DFlash evaluation, following the checkpoint's verifier.

Uses SDPA for portability. This is a reference throughput benchmark, not the
optimized SGLang/vLLM production backend. Each speculative output is checked
against ordinary greedy decoding from the very same target (base or merged LoRA).
"""
import common
import argparse
import json
import time
import torch
from transformers import AutoModel, DynamicCache

from speculation import speculative

p=argparse.ArgumentParser()
p.add_argument('--adapter')
p.add_argument('--limit',type=int,default=8)
p.add_argument('--repeats',type=int,default=3)
p.add_argument('--max-new-tokens',type=int,default=128)
p.add_argument('--output',required=True)
p.add_argument('--prompts-file',help='Optional fixed JSONL workload; defaults to held-out drift prompts')
p.add_argument('--require-exact-match',action='store_true',
    help='Fail on token differences; BF16 block and single-token forwards can resolve near ties differently')
a=p.parse_args()
if min(a.limit,a.repeats,a.max_new_tokens)<1: p.error('counts must be positive')
target,tokenizer=common.load_target(a.adapter)
if a.adapter:
    target=target.merge_and_unload(safe_merge=True).eval()
draft=AutoModel.from_pretrained(common.DRAFT,local_files_only=True,trust_remote_code=True,
    torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
draft.requires_grad_(False)
eot=target.generation_config.eos_token_id
if isinstance(eot,int): eot=[eot]
eos=torch.tensor(eot,device='cuda')
from pathlib import Path
prompt_path=Path(a.prompts_file) if a.prompts_file else common.DATA/'drift-prompts.jsonl'
rows=[json.loads(l) for l in prompt_path.read_text().splitlines() if l.strip()][:a.limit]
records=[]
for row in rows:
    ids=tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=True,
        add_generation_prompt=True,enable_thinking=False,return_tensors='pt').to('cuda')
    def ar():
        return target.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=a.max_new_tokens,do_sample=False,
            pad_token_id=tokenizer.eos_token_id,eos_token_id=eot)
    def spec(): return speculative(target,draft,ids,a.max_new_tokens,eos)
    # Warm both paths, then check equality on each timed repetition.
    with torch.inference_mode():
        ar(); spec()
        for repeat in range(a.repeats):
            outputs,times,trace={},{},None
            # Alternate order to reduce systematic order bias.
            for mode in (('ar','spec') if repeat%2==0 else ('spec','ar')):
                torch.cuda.synchronize()
                t=time.perf_counter()
                if mode=='ar': outputs[mode]=ar()
                else: outputs[mode],trace=spec()
                torch.cuda.synchronize()
                times[mode]=time.perf_counter()-t
            identical=torch.equal(outputs['ar'],outputs['spec'])
            if a.require_exact_match and not identical:
                raise RuntimeError(f"Greedy equivalence failed for {row['id']}")
            count=outputs['ar'].shape[1]-ids.shape[1]
            spec_count=outputs['spec'].shape[1]-ids.shape[1]
            records.append(dict(id=row['id'],repeat=repeat,tokens=count,spec_tokens=spec_count,
                identical=identical,ar_output_ids=outputs['ar'][0,ids.shape[1]:].tolist(),
                spec_output_ids=outputs['spec'][0,ids.shape[1]:].tolist(),ar_seconds=times['ar'],
                spec_seconds=times['spec'],ar_tokens_per_second=count/times['ar'],
                spec_tokens_per_second=spec_count/times['spec'],blocks=trace))
all_blocks=[b for r in records for b in r['blocks']]
n=len(all_blocks)
accepted=sum(b['accepted_draft_tokens'] for b in all_blocks)
count=sum(r['tokens'] for r in records)
spec_count=sum(r['spec_tokens'] for r in records)
ar_seconds=sum(r['ar_seconds'] for r in records)
spec_seconds=sum(r['spec_seconds'] for r in records)
summary=dict(ar_tokens_per_second=count/ar_seconds,spec_tokens_per_second=spec_count/spec_seconds,
    speedup=(spec_count/spec_seconds)/(count/ar_seconds),wall_time_ratio=ar_seconds/spec_seconds,
    exact_matching_runs=sum(r['identical'] for r in records),evaluated_runs=len(records),
    mean_accepted_draft_tokens=accepted/n,
    prefix_acceptance_rate=accepted/sum(b['proposed_draft_tokens'] for b in all_blocks),
    mean_committed_tokens_per_verification=sum(b['committed_tokens'] for b in all_blocks)/n,
    full_block_acceptance_rate=sum(b['accepted_draft_tokens']==b['proposed_draft_tokens'] for b in all_blocks)/n,
    note='End-of-output blocks include proposals beyond the output cap; raw block statistics are retained. Timings include prefill and host overhead. SDPA reference implementation.')
common.write_json(a.output,dict(adapter=a.adapter,settings=vars(a),summary=summary,records=records))
print(json.dumps(summary,indent=2))
