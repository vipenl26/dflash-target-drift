"""Create training-only rollout prompts and preservation anchors."""
import common
import json
import random
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer

cfg=json.loads((common.ROOT/'configs/pilot.json').read_text())
manifest=json.loads((common.DATA/'dataset-manifest.json').read_text())
api=HfApi()
if 'alpaca' not in manifest:
    manifest['alpaca']=dict(repo='tatsu-lab/alpaca',config=None,split='train',revision=api.dataset_info('tatsu-lab/alpaca').sha)
common.write_json(common.DATA/'dataset-manifest.json',manifest)
tok=AutoTokenizer.from_pretrained(common.BASE,local_files_only=True)
rng=random.Random(cfg['seed'])
rollouts=[]
anchors=[]
for name,domain in [('gsm8k','math'),('mbpp','code'),('alpaca','general')]:
    info=manifest[name]
    ds=load_dataset(info['repo'],info['config'],revision=info['revision'],split='train',cache_dir=str(common.DATA/'hf/datasets'))
    order=list(range(len(ds)));rng.shuffle(order)
    for idx in order[:cfg['train_prompts_per_domain']]:
        row=ds[idx]
        if name=='gsm8k':
            prompt=row['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
            answer=row['answer']
        elif name=='mbpp': prompt=row['prompt'];answer=row['code']
        else:
            prompt=row['instruction']+ ('\n\nInput:\n'+row['input'] if row['input'] else '')
            answer=row['output']
        ident=f'{name}:train:{idx}'
        rollouts.append(dict(id=ident,domain=domain,prompt=prompt,source_split='train'))
        text=tok.apply_chat_template([dict(role='user',content=prompt),dict(role='assistant',content=answer)],
            tokenize=False,enable_thinking=False)
        ids=tok.encode(text,add_special_tokens=False)[:512]
        anchors.append(dict(id=ident,domain=domain,input_ids=ids,source_split='train'))
root=common.DATA/'training';root.mkdir(exist_ok=True)
for name,rows in [('rollout-prompts',rollouts),('anchors',anchors)]:
    (root/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
common.write_json(root/'manifest.json',dict(seed=cfg['seed'],prompts=len(rollouts),
    source_revisions={n:manifest[n]['revision'] for n in ['gsm8k','mbpp','alpaca']},
    source_split='train',note='Separate from benchmark test/validation examples.'))
print(f'Prepared {len(rollouts)} training-only prompts and anchors.',flush=True)
