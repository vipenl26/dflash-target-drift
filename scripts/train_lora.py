"""Margin+KL LoRA training with optional adapter initialization and checkpoints."""
import common
import argparse
import json
import random
import time
from pathlib import Path
import torch
from peft import LoraConfig,get_peft_model,PeftModel
from losses import ranking_loss,forward_kl

p=argparse.ArgumentParser()
p.add_argument('--output',default='checkpoints/margin-kl-pilot')
p.add_argument('--config',default='configs/pilot.json')
p.add_argument('--init-adapter',help='Initialize weights from an adapter; starts a fresh optimizer')
p.add_argument('--status-file',default='artifacts/training-status.json')
a=p.parse_args()
cfg=json.loads((common.ROOT/a.config).read_text())
output=(common.ROOT/a.output).resolve()
if not output.is_relative_to(common.MODELS.resolve()):
    raise ValueError(f'Model outputs must be under {common.MODELS}: {output}')
if output.exists() and any(output.iterdir()):
    raise RuntimeError(f'Refusing to overwrite an existing training run: {output}')
if min(cfg['optimizer_steps'],cfg['gradient_accumulation'])<1:
    raise ValueError('Training step counts must be positive')
if cfg.get('checkpoint_interval',0)<0:
    raise ValueError('Checkpoint interval must be nonnegative')
root=common.DATA/'training'
read=lambda name:[json.loads(l) for l in (root/name).read_text().splitlines() if l]
examples=read('rejections-train.jsonl');validation=read('rejections-validation.jsonl')
collection=json.loads((root/'collection-summary.json').read_text())
heldout=set(collection['validation_prompt_ids'])
anchors=[r for r in read('anchors.jsonl') if r['id'] not in heldout]
if not examples or not anchors:raise RuntimeError('Training requires rejection examples and ordinary anchors.')
random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
model,tok=common.load_target()
if a.init_adapter:
    model=PeftModel.from_pretrained(model,(common.ROOT/a.init_adapter).resolve(),is_trainable=True)
    expected=json.loads((common.ROOT/'configs/lora.json').read_text())
    actual=model.peft_config['default'].to_dict()
    for key in ('r','lora_alpha','lora_dropout','bias','layers_to_transform'):
        assert actual[key]==expected[key],f'Unexpected adapter setting: {key}'
    assert set(actual['target_modules'])==set(expected['target_modules'])
else:
    model=get_peft_model(model,LoraConfig(**json.loads((common.ROOT/'configs/lora.json').read_text())))
model.eval() # gradients stay enabled; eliminate dropout in both reference and adapted forwards.
names=[n for n,p in model.named_parameters() if p.requires_grad]
assert len(names)==8 and all('.lora_' in n and any(f'.layers.{i}.' in n for i in [34,35]) and any(f'.{m}.' in n for m in ['o_proj','down_proj']) for n in names)
params=[p for p in model.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=0.)
output.mkdir(parents=True,exist_ok=True)
common.write_json(output/'training-config.json',dict(pilot=cfg,initial_adapter=str((common.ROOT/a.init_adapter).resolve()) if a.init_adapter else None,
    optimizer_initialization='fresh',trainable_parameters=sum(p.numel() for p in params),trainable_names=names,
    training_examples=len(examples),validation_examples=len(validation),anchors=len(anchors)))

def context(ids):
    tokens=torch.tensor([ids],device='cuda')
    length=tokens.shape[1]
    count=min(cfg['anchor_positions_per_context'],length)
    positions=torch.linspace(0,length-1,count,device='cuda').round().long().unique(sorted=True)
    with torch.no_grad(),model.disable_adapter():
        reference=model(tokens,logits_to_keep=positions,use_cache=False).logits.float().log_softmax(-1)
    adapted=model(tokens,logits_to_keep=positions,use_cache=False).logits
    return adapted,reference

@torch.no_grad()
def rejection_metrics(rows):
    measures=[]
    for row in rows:
        ids=torch.tensor([row['input_ids']],device='cuda')
        z=model(ids,logits_to_keep=1,use_cache=False).logits[0,-1].float()
        d=row['draft_token_id']
        competitor=z.clone();competitor[d]=-torch.inf
        lead=float((z[d]-competitor.max()).item())
        measures.append(dict(accepted=int(z.argmax().item())==d,margin_satisfied=lead>=cfg['margin'],lead=lead))
    if not measures:return None
    return dict(examples=len(measures),acceptance_rate=sum(x['accepted'] for x in measures)/len(measures),
        margin_satisfied_rate=sum(x['margin_satisfied'] for x in measures)/len(measures),
        mean_lead=sum(x['lead'] for x in measures)/len(measures))

validation_rng=random.Random(cfg['seed'])
groups={domain:[r for r in validation if r['domain']==domain] for domain in sorted({r['domain'] for r in validation})}
for group in groups.values():validation_rng.shuffle(group)
val_subset=[]
for i in range(max((len(group) for group in groups.values()),default=0)):
    val_subset.extend(group[i] for group in groups.values() if i<len(group))
val_subset=val_subset[:cfg.get('validation_limit',32)]
common.write_json(output/'validation-examples.json',[dict(prompt_id=r['prompt_id'],domain=r['domain'],prefix_tokens=len(r['input_ids']),draft_token_id=r['draft_token_id']) for r in val_subset])
initial=rejection_metrics(val_subset)
common.write_json(output/'validation-before.json',initial)
def save_checkpoint(path,step):
    model.save_pretrained(path)
    torch.save(dict(step=step,optimizer=opt.state_dict(),python_rng=random.getstate(),
                    torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                    config=cfg),path/'optimizer-state.pt')
    common.write_json(path/'validation.json',rejection_metrics(val_subset))

log=(output/'training-log.jsonl').open('w')
started=time.monotonic()
for step in range(cfg['optimizer_steps']):
    opt.zero_grad(set_to_none=True)
    metrics=dict(rank=0.,rejection_kl=0.,ordinary_kl=0.)
    for micro in range(cfg['gradient_accumulation']):
        example=random.choice(examples)
        adapted,reference=context(example['input_ids'])
        rank=ranking_loss(adapted[0,-1],example['draft_token_id'],cfg['margin'])
        preserve=forward_kl(adapted,reference)
        loss=(rank+0.5*cfg['kl_weight']*preserve)/cfg['gradient_accumulation']
        loss.backward()
        metrics['rank']+=float(rank.detach())/cfg['gradient_accumulation']
        metrics['rejection_kl']+=float(preserve.detach())/cfg['gradient_accumulation']
        del adapted,reference,rank,preserve,loss
        anchor=random.choice(anchors)
        adapted,reference=context(anchor['input_ids'])
        preserve=forward_kl(adapted,reference)
        (0.5*cfg['kl_weight']*preserve/cfg['gradient_accumulation']).backward()
        metrics['ordinary_kl']+=float(preserve.detach())/cfg['gradient_accumulation']
        del adapted,reference,preserve
    grad_norm=torch.nn.utils.clip_grad_norm_(params,cfg['max_grad_norm'])
    if not torch.isfinite(grad_norm):raise RuntimeError('Non-finite gradient; stopping pilot.')
    opt.step()
    record=dict(step=step+1,**metrics,grad_norm=float(grad_norm),elapsed_seconds=time.monotonic()-started,
                max_memory_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
    log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
    common.write_json(common.ROOT/a.status_file,dict(stage='training',output=str(output),total_steps=cfg['optimizer_steps'],**record))
    interval=cfg.get('checkpoint_interval',0)
    if interval and (step+1)%interval==0:
        path=output/f'checkpoint-{step+1}'
        save_checkpoint(path,step+1)
        print('Checkpoint saved:',path,flush=True)
log.close()
save_checkpoint(output,cfg['optimizer_steps'])
final=json.loads((output/'validation.json').read_text())
common.write_json(output/'validation-after.json',final)
common.write_json(common.ROOT/a.status_file,dict(stage='complete',output=str(output),optimizer_steps=cfg['optimizer_steps'],
    training_examples=len(examples),validation_before=initial,validation_after=final,
    note='Pilot completed; full held-out quality budget has not yet been established.'))
print('Training run saved:',output,flush=True)
