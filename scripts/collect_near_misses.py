"""Collect original-target rejection examples from training-only rollouts."""
import common
import json
import math
import random
from collections import Counter
import torch
from transformers import AutoModel
from speculation import speculative
from losses import token_rank

cfg=json.loads((common.ROOT/'configs/pilot.json').read_text())
root=common.DATA/'training'
rows=[json.loads(l) for l in (root/'rollout-prompts.jsonl').read_text().splitlines()]
target,tok=common.load_target()
draft=AutoModel.from_pretrained(common.DRAFT,local_files_only=True,trust_remote_code=True,
    torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
draft.requires_grad_(False)
eot=target.generation_config.eos_token_id
if isinstance(eot,int):eot=[eot]
eos=torch.tensor(eot,device='cuda')
selected=[];stats=[];counts=Counter()
for row in rows:
    pending=[]
    ids=tok.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=True,
        add_generation_prompt=True,enable_thinking=False,return_tensors='pt').to('cuda')
    if ids.shape[1]>cfg['max_prefix_tokens']-cfg['rollout_max_new_tokens']:
        counts['long_prompt_skipped']+=1;continue
    def observe(prefix,token,logits,position):
        d=int(token.item());z=logits.float()
        rank=token_rank(z,d)
        gap=float((z.max()-z[d]).item())
        stats.append(dict(prompt_id=row['id'],domain=row['domain'],rank=rank,gap=gap,
                          rejection_position=position,prefix_tokens=prefix.shape[1]))
        counts['first_rejections']+=1
        if rank<=cfg['near_miss_top_k'] and gap<=cfg['near_miss_max_logit_gap']:
            if prefix.shape[1]<=cfg['max_prefix_tokens']:
                pending.append(dict(prompt_id=row['id'],domain=row['domain'],input_ids=prefix[0].cpu().tolist(),
                    draft_token_id=d,rejection_position=position,verification_rank=rank,verification_gap=gap))
            else:counts['long_prefix_skipped']+=1
    speculative(target,draft,ids,cfg['rollout_max_new_tokens'],eos,observer=observe)
    # Verify the filter at the exact saved prefix, with the reference forward
    # used during training. This also excludes numerical-only rejection cases
    # where this reference already chooses the draft token.
    with torch.inference_mode():
        for example in pending:
            prefix=torch.tensor([example['input_ids']],device='cuda')
            z=target(prefix,logits_to_keep=1,use_cache=False).logits[0,-1].float()
            d=example['draft_token_id']
            rank=token_rank(z,d)
            gap=float((z.max()-z[d]).item())
            if int(z.argmax().item())==d:
                counts['reference_already_accepts']+=1;continue
            if rank<=cfg['near_miss_top_k'] and gap<=cfg['near_miss_max_logit_gap']:
                example.update(reference_rank=rank,reference_gap=gap)
                selected.append(example)
            else:counts['reference_filter_failed']+=1
    counts['completed_prompts']+=1
    print(json.dumps(dict(prompt=row['id'],completed=counts['completed_prompts'],near_misses=len(selected),rejections=counts['first_rejections'])),flush=True)
    common.write_json(common.ROOT/'artifacts/collection-status.json',dict(stage='collecting',counts=dict(counts),near_misses=len(selected)))
    (root/'rejections-all.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
if not selected:raise RuntimeError('No eligible near misses; inspect rejection statistics before training.')
# Hold out whole training prompt groups; never split nearby prefixes from one
# prompt across train and validation.
prompt_ids=sorted({r['prompt_id'] for r in selected})
random.Random(cfg['seed']).shuffle(prompt_ids)
validation_ids=set(prompt_ids[:max(1,len(prompt_ids)//5)]) if len(prompt_ids)>1 else set()
for split in ['train','validation']:
    subset=[r for r in selected if (r['prompt_id'] in validation_ids)==(split=='validation')]
    (root/f'rejections-{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in subset))
(root/'rejection-statistics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in stats))
common.write_json(root/'collection-summary.json',dict(config=cfg,counts=dict(counts),near_misses=len(selected),
    near_miss_fraction=len(selected)/counts['first_rejections'],validation_prompt_ids=sorted(validation_ids),
    training_prompt_ids=[x for x in prompt_ids if x not in validation_ids]))
common.write_json(common.ROOT/'artifacts/collection-status.json',dict(stage='complete',counts=dict(counts),near_misses=len(selected)))
print('Collection complete.',flush=True)
