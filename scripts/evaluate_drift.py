"""Exact full-vocabulary distribution drift on shared, teacher-forced prefixes.

By default, disable LoRA for the reference pass in one resident model.
The optional merged check uses a second immutable original target, because
disabling a merged adapter would unmerge it. Generation is checked separately.
"""
import common
import argparse
import contextlib
import json
import hashlib
import math
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser()
p.add_argument('--adapter')
p.add_argument('--merge-adapter',action='store_true',
    help='Compare the merged BF16 model with a separate immutable original target (uses more VRAM)')
p.add_argument('--limit',type=int,default=128)
p.add_argument('--max-tokens',type=int,default=256)
p.add_argument('--generation-limit',type=int,default=8)
p.add_argument('--max-new-tokens',type=int,default=64)
p.add_argument('--output',required=True)
a=p.parse_args()
if a.limit < 1 or a.max_tokens < 2:
    p.error('limit must be positive and max-tokens must be at least 2')
if a.merge_adapter and not a.adapter:
    p.error('--merge-adapter requires --adapter')
model, tokenizer=common.load_target(a.adapter)
if a.merge_adapter:
    model=model.merge_and_unload(safe_merge=True).eval()
    reference_model,_=common.load_target()
    reference=lambda: contextlib.nullcontext()
else:
    reference_model=model
    reference=lambda: model.disable_adapter() if a.adapter else contextlib.nullcontext()
all_contexts=[json.loads(l) for l in (common.DATA/'drift-contexts.jsonl').read_text().splitlines()]
context_groups={domain:[r for r in all_contexts if r['domain']==domain]
                for domain in sorted({r['domain'] for r in all_contexts})}
ordered_contexts=[]
for i in range(max(len(group) for group in context_groups.values())):
    ordered_contexts.extend(group[i] for group in context_groups.values() if i<len(group))
rows=ordered_contexts[:a.limit]
acc=defaultdict(lambda:defaultdict(float))
token_kl=defaultdict(list)
records=[]
with torch.inference_mode():
    for row in rows:
        ids=tokenizer(row['text'],return_tensors='pt',truncation=True,max_length=a.max_tokens).input_ids.to('cuda')
        with reference():
            base=reference_model(ids,use_cache=False).logits[:, :-1].float().log_softmax(-1)
        adapted=model(ids,use_cache=False).logits[:, :-1].float().log_softmax(-1)
        labels=ids[:,1:]
        # Mean over tokens, not vocabulary elements; full-vocabulary KL in nats.
        kl=(base.exp()*(base-adapted)).sum(-1).clamp_min(0)
        reverse=(adapted.exp()*(adapted-base)).sum(-1).clamp_min(0)
        flips=base.argmax(-1).ne(adapted.argmax(-1))
        base_nll=-base.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
        adapted_nll=-adapted.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
        n=labels.numel()
        record=dict(id=row['id'],domain=row['domain'],tokens=n,
            forward_kl_nats=kl.mean().item(),reverse_kl_nats=reverse.mean().item(),
            argmax_flip_rate=flips.float().mean().item(),base_nll=base_nll.mean().item(),
            adapted_nll=adapted_nll.mean().item())
        records.append(record)
        for domain in ('all',row['domain']):
            token_kl[domain].extend(kl.flatten().cpu().tolist())
            acc[domain]['tokens']+=n
            for key in ('forward_kl_nats','reverse_kl_nats','argmax_flip_rate','base_nll','adapted_nll'):
                acc[domain][key]+=record[key]*n
        del base,adapted
    generations=[]
    all_prompts=[json.loads(l) for l in (common.DATA/'drift-prompts.jsonl').read_text().splitlines()]
    grouped={domain:[r for r in all_prompts if r['domain']==domain] for domain in sorted({r['domain'] for r in all_prompts})}
    ordered=[]
    for i in range(max(len(group) for group in grouped.values())):
        ordered.extend(group[i] for group in grouped.values() if i<len(group))
    prompts=ordered[:a.generation_limit]
    for row in prompts:
        ids=tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],
            tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors='pt').to('cuda')
        kw=dict(max_new_tokens=a.max_new_tokens,do_sample=False,pad_token_id=tokenizer.eos_token_id)
        with reference():
            original=reference_model.generate(ids,attention_mask=torch.ones_like(ids),**kw)[0,ids.shape[1]:].tolist()
        changed=model.generate(ids,attention_mask=torch.ones_like(ids),**kw)[0,ids.shape[1]:].tolist()
        prefix=0
        for x,y in zip(original,changed):
            if x!=y: break
            prefix+=1
        generations.append(dict(id=row['id'],common_prefix_tokens=prefix,identical=original==changed,
            base_text=tokenizer.decode(original,skip_special_tokens=True),
            adapted_text=tokenizer.decode(changed,skip_special_tokens=True)))
summary={}
for domain,metrics in acc.items():
    n=metrics['tokens']
    summary[domain]={k:v/n for k,v in metrics.items() if k!='tokens'}
    summary[domain].update(tokens=int(n),base_perplexity=math.exp(summary[domain]['base_nll']),
                           adapted_perplexity=math.exp(summary[domain]['adapted_nll']),
                           tail_kl_nats=sum(sorted(token_kl[domain],reverse=True)[:max(1,math.ceil(.1*n))])/max(1,math.ceil(.1*n)))
common.write_json(a.output,dict(adapter=a.adapter,settings=vars(a),summary=summary,
                               inference='merged_bf16' if a.merge_adapter else 'unmerged_peft' if a.adapter else 'original_bf16',
                               evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               context_sampling='round_robin_by_domain',tail_fraction=.1,
                               contexts=records,generations=generations))
print(json.dumps(summary,indent=2))
