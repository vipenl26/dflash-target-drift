"""Full-block target-only training for the experimental constrained prefix loss."""
import argparse
from collections import OrderedDict, defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import common
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModel

from prefix_loss import DriftBudget, prefix_acceptance_loss, preservation_costs
from speculation import speculative


def block_inputs(row, device='cuda'):
    """Each selected logit predicts the proposal immediately after its input row."""
    prefix, proposals = row['prefix_ids'], row['proposal_ids']
    if not prefix or not proposals:
        raise ValueError('Full block requires a nonempty prefix and proposal list')
    tokens = torch.tensor([prefix + proposals[:-1]], dtype=torch.long, device=device)
    positions = torch.arange(len(prefix)-1, len(prefix)+len(proposals)-1, device=device)
    ids = torch.tensor([proposals], dtype=torch.long, device=device)
    return tokens, positions, ids


def pooled_costs(values, tail_fraction):
    if not values:
        raise ValueError('Empty drift monitoring window')
    costs = torch.tensor(values, dtype=torch.float64)
    if not torch.isfinite(costs).all() or (costs < 0).any():
        raise ValueError('Invalid drift monitoring costs')
    count = max(1, math.ceil(costs.numel()*tail_fraction))
    return dict(mean_kl=costs.mean().item(), tail_kl=costs.topk(count).values.mean().item(),
                positions=costs.numel())


class PrefixTrainer:
    domains = ['math', 'code', 'general']

    def __init__(self, config, smoke=False, deadline_unix=None):
        self.cfg = config.copy()
        if smoke:
            self.cfg.update(run_name=config['run_name']+'-smoke', train_prompts_per_domain=2,
                train_prompts_overrides={},
                validation_prompts_per_domain=1, initial_train_prompts_per_domain=1,
                rollout_max_new_tokens=32, max_prefix_tokens=512, anchor_positions=8,
                max_blocks_per_prompt=4, validation_blocks_per_domain=3,
                training_probe_blocks_per_domain=1, optimizer_steps=2,
                gradient_accumulation=3, checkpoint_interval=1, monitor_interval=1,
                refresh_interval=0, maximum_total_hours=.1, final_evaluation_reserve_minutes=0)
        self.loss_cfg = json.loads((common.ROOT/self.cfg['loss_config']).read_text())
        self.name = self.cfg['run_name']
        self.output = common.MODELS/'target-drift'/self.name
        self.data = common.DATA/self.name
        self.status_path = common.ROOT/'artifacts'/f'{self.name}-training-status.json'
        if self.output.exists() or self.data.exists():
            raise RuntimeError('Refusing to overwrite existing overnight models or data')
        self.output.mkdir(parents=True)
        self.data.mkdir(parents=True)
        common.checkpoint_link(self.name, self.output)
        self.started = time.monotonic()
        self.deadline = (deadline_unix or time.time()+self.cfg['maximum_total_hours']*3600) - \
                        self.cfg['final_evaluation_reserve_minutes']*60
        self.rng = random.Random(self.cfg['seed'])
        torch.manual_seed(self.cfg['seed'])
        self.replay = defaultdict(list)
        self.validation = defaultdict(list)
        self.windows = defaultdict(list)
        self.cache = OrderedDict()
        self.cursor = defaultdict(int)
        self.best_score = -math.inf
        self.best_path = None
        self.bad_windows = 0
        self.step = 0
        self.status('preparing-data')
        self.prepare()
        self.status('loading-models')
        target, self.tok = common.load_target()
        self.model = get_peft_model(target, LoraConfig(**json.loads((common.ROOT/'configs/lora.json').read_text())))
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        names = [n for n,p in self.model.named_parameters() if p.requires_grad]
        assert len(names)==8 and all('.lora_' in n and
            any(f'.layers.{i}.' in n for i in [34,35]) and
            any(f'.{m}.' in n for m in ['o_proj','down_proj']) for n in names)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.cfg['learning_rate'], weight_decay=0)
        self.draft = AutoModel.from_pretrained(common.DRAFT, local_files_only=True,
            trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map={'':'cuda:0'}).eval()
        self.draft.requires_grad_(False)
        eos = target.generation_config.eos_token_id
        self.eos = torch.tensor([eos] if isinstance(eos,int) else eos, device='cuda')
        self.controllers = {}
        for domain in self.domains:
            for source in ['block','ordinary']:
                for metric in ['mean_kl','tail_kl']:
                    self.controllers[f'{domain}/{source}/{metric}'] = DriftBudget(
                        budget=self.loss_cfg[metric+'_budget'],
                        multiplier=self.loss_cfg['initial_mean_multiplier' if metric=='mean_kl' else 'initial_tail_multiplier'],
                        dual_lr=self.loss_cfg['dual_lr'], maximum=self.loss_cfg['maximum_multiplier'],
                        ema_decay=self.loss_cfg['dual_ema_decay'])
        common.write_json(self.output/'run-config.json',dict(training=self.cfg, loss=self.loss_cfg,
            trainable_names=names, trainable_parameters=sum(p.numel() for p in self.params),
            target_source=common.model_source('Qwen3-4B'),
            draft_source=common.model_source('Qwen3-4B-DFlash-b16'),
            deadline_unix=self.deadline, source_split='train', initialization='fresh_original_target'))
        self.log = (self.output/'training-log.jsonl').open('w')

    def status(self, stage, **fields):
        record = dict(stage=stage, run_name=self.name, pid=os.getpid(), step=self.step,
            elapsed_seconds=time.monotonic()-self.started, output=str(self.output),
            data=str(self.data), best_checkpoint=self.best_path, **fields)
        temp = self.status_path.with_suffix('.tmp')
        common.write_json(temp, record); temp.replace(self.status_path)
        print(json.dumps(record), flush=True)

    def prepare(self):
        tokenizer = __import__('transformers').AutoTokenizer.from_pretrained(common.BASE, local_files_only=True)
        manifest = json.loads((common.DATA/'dataset-manifest.json').read_text())
        old_rows = [json.loads(s) for s in (common.DATA/'training/rollout-prompts.jsonl').read_text().splitlines() if s]
        excluded = {r['id'] for r in old_rows}
        self.train_prompts, self.val_prompts, self.anchors = {}, {}, {}
        all_rows = []
        for name, domain in [('gsm8k','math'),('mbpp','code'),('alpaca','general')]:
            info = manifest[name]
            ds = load_dataset(info['repo'], info['config'], revision=info['revision'],
                split='train', cache_dir=str(common.DATA/'hf/datasets'))
            indices = list(range(len(ds))); self.rng.shuffle(indices)
            chosen = []
            needed = self.cfg.get('train_prompts_overrides',{}).get(domain,
                self.cfg['train_prompts_per_domain'])+self.cfg['validation_prompts_per_domain']
            for index in indices:
                ident = f'{name}:train:{index}'
                if ident in excluded: continue
                row = ds[index]
                if name=='gsm8k':
                    prompt = row['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
                    answer = row['answer']
                elif name=='mbpp': prompt,answer = row['prompt'],row['code']
                else:
                    prompt = row['instruction']+ ('\n\nInput:\n'+row['input'] if row['input'] else '')
                    answer = row['output']
                ids = tokenizer.apply_chat_template([dict(role='user',content=prompt)], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)
                if len(ids)+self.cfg['rollout_max_new_tokens'] > self.cfg['max_prefix_tokens']: continue
                anchor_ids = tokenizer.apply_chat_template([dict(role='user',content=prompt),
                    dict(role='assistant',content=answer)], tokenize=True, enable_thinking=False)
                chosen.append(dict(id=ident,domain=domain,prompt=prompt,input_ids=ids,
                    anchor_ids=anchor_ids[:self.cfg['max_anchor_tokens']],source_split='train'))
                if len(chosen)==needed: break
            if len(chosen)<needed: raise RuntimeError(f'Insufficient disjoint {domain} prompts: {len(chosen)}/{needed}')
            nv = self.cfg['validation_prompts_per_domain']
            self.val_prompts[domain], self.train_prompts[domain] = chosen[:nv], chosen[nv:]
            self.anchors[domain] = self.train_prompts[domain]
            for row in chosen:
                row['partition'] = 'validation' if row in chosen[:nv] else 'train'
            all_rows.extend(chosen)
        train_ids = {r['id'] for rows in self.train_prompts.values() for r in rows}
        val_ids = {r['id'] for rows in self.val_prompts.values() for r in rows}
        assert not train_ids & val_ids and not (train_ids|val_ids)&excluded
        (self.data/'prompts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in all_rows))
        common.write_json(self.data/'manifest.json',dict(seed=self.cfg['seed'],
            training_prompt_ids=sorted(train_ids),validation_prompt_ids=sorted(val_ids),
            excluded_prior_prompt_ids=sorted(excluded),dataset_sources={k:manifest[k] for k in ['gsm8k','mbpp','alpaca']},
            note='Only training splits. Whole prompt groups held out; no prior pilot prompt reused.'))

    def collect(self, row, destination, initial=False):
        ids = torch.tensor([row['input_ids']],device='cuda')
        pending = []
        def observe(prefix, proposals, logits, accepted):
            if prefix.shape[1]+proposals.shape[1]-1>self.cfg['max_prefix_tokens']: return
            record = dict(prompt_id=row['id'],domain=row['domain'],prefix_ids=prefix[0].cpu().tolist(),
                proposal_ids=proposals[0].cpu().tolist(),collection_step=self.step,
                collected_accepted=min(accepted,proposals.shape[1]),source_split='train')
            if self.step==0:
                alignment,_=prefix_acceptance_loss(logits,logits,proposals,**self.loss_kwargs())
                record['active_alignment']=float(alignment)>1e-10
            else:
                # Fresh blocks are explored until their original-reference loss
                # is measured by a training forward pass.
                record['active_alignment']=True
            pending.append(record)
        result, blocks = speculative(self.model.get_base_model(),self.draft,ids,
            self.cfg['rollout_max_new_tokens'],self.eos,block_observer=observe)
        if len(pending)>self.cfg['max_blocks_per_prompt']:
            pending = self.rng.sample(pending,self.cfg['max_blocks_per_prompt'])
        destination[row['domain']].extend(pending)
        with (self.data/('validation-blocks.jsonl' if destination is self.validation else 'training-blocks.jsonl')).open('a') as file:
            for record in pending: file.write(json.dumps(record)+'\n')
        if destination is self.replay:
            destination[row['domain']] = destination[row['domain']][-self.cfg['max_replay_blocks_per_domain']:]
        # Original-target completions from the initial rollout are additional
        # protection anchors, stored only for training prompt groups.
        if initial and destination is self.replay:
            row['original_generation_ids'] = result[0].cpu().tolist()[:self.cfg['max_anchor_tokens']]
            with (self.data/'original-completion-anchors.jsonl').open('a') as file:
                file.write(json.dumps(dict(id=row['id'],domain=row['domain'],input_ids=row['original_generation_ids']))+'\n')
        return dict(blocks=len(pending),actual_committed=sum(b['visible_committed_tokens'] for b in blocks),
                    actual_rounds=len(blocks))

    def initialize_blocks(self):
        self.status('collecting-full-blocks')
        completed = 0
        for domain in self.domains:
            for row in self.val_prompts[domain]:
                self.collect(row,self.validation)
                completed += 1; self.status('collecting-full-blocks',completed_prompts=completed)
            for row in self.train_prompts[domain][:self.cfg['initial_train_prompts_per_domain']]:
                self.collect(row,self.replay,initial=True)
                completed += 1; self.status('collecting-full-blocks',completed_prompts=completed)
            self.cursor[domain] = self.cfg['initial_train_prompts_per_domain']
            if not self.validation[domain] or not self.replay[domain]:
                raise RuntimeError(f'No full blocks for {domain}')
            self.validation[domain] = self.rng.sample(self.validation[domain],
                min(len(self.validation[domain]),self.cfg['validation_blocks_per_domain']))
        self.probe = {d:self.rng.sample(self.replay[d],min(len(self.replay[d]),
            self.cfg['training_probe_blocks_per_domain'])) for d in self.domains}
        common.write_json(self.data/'fixed-validation-blocks.json',self.validation)
        common.write_json(self.data/'fixed-training-probe.json',self.probe)

    def reference(self, tokens, positions):
        key = hashlib.sha256(tokens.cpu().numpy().tobytes()+positions.cpu().numpy().tobytes()).hexdigest()
        if key in self.cache:
            value=self.cache.pop(key); self.cache[key]=value
            return value.to('cuda')
        with torch.no_grad(), self.model.disable_adapter():
            z = self.model(tokens,logits_to_keep=positions,use_cache=False).logits.detach()
        self.cache[key] = z.cpu()
        if len(self.cache)>64: self.cache.popitem(last=False)
        return z

    def loss_kwargs(self):
        keys=['margin','temperature','max_reference_gap','top_k','max_reference_cost']
        kwargs={k:self.loss_cfg[k] for k in keys}
        kwargs['first_rejection_weight'] = self.loss_cfg[
            'first_rejection_weight_warmup' if self.step<self.cfg['first_rejection_warmup_steps']
            else 'first_rejection_weight']
        return kwargs

    def ordinary_inputs(self, row):
        # Alternate provided training answers and original target completions
        # when available, plus anchors on fresh adapted rollout prefixes below.
        ids = row.get('original_generation_ids') if self.rng.random()<.5 else None
        ids = ids or row['anchor_ids']
        tokens=torch.tensor([ids],device='cuda')
        positions=torch.linspace(0,len(ids)-1,min(len(ids),self.cfg['anchor_positions']),
            device='cuda').round().long().unique(sorted=True)
        return tokens, positions

    def costs(self, z, reference, domain, source, record=True):
        metrics=preservation_costs(z,reference.float().log_softmax(-1),
            tail_fraction=self.loss_cfg['tail_fraction'],return_per_token=True)
        if record:
            self.windows[f'{domain}/{source}'].extend(metrics['per_token_kl'].detach().cpu().tolist())
        penalty=sum(self.controllers[f'{domain}/{source}/{m}'].penalty(metrics[m])
                    for m in ['mean_kl','tail_kl'])
        return penalty, metrics

    @torch.no_grad()
    def validate(self, blocks, include_anchors=False):
        result = {}; all_scores=[]; feasible=True
        for domain in self.domains:
            hard=[]; soft=[]; collected=[]; values=[]
            for row in blocks[domain]:
                tokens,positions,ids=block_inputs(row)
                ref=self.reference(tokens,positions)
                z=self.model(tokens,logits_to_keep=positions,use_cache=False).logits
                _,diagnostics=prefix_acceptance_loss(z,ref,ids,**self.loss_kwargs())
                hard.append(float(diagnostics['hard_prefix_length']))
                soft.append(float(diagnostics['soft_prefix_length']))
                collected.append(row['collected_accepted'])
                _,cost=self.costs(z,ref,domain,'block',record=False)
                values.extend(cost['per_token_kl'].cpu().tolist())
            block_cost=pooled_costs(values,self.loss_cfg['tail_fraction'])
            entry=dict(blocks=len(hard),mean_accepted_draft_tokens=sum(hard)/len(hard),
                soft_prefix_length=sum(soft)/len(soft),collection_mean_accepted=sum(collected)/len(collected),
                block_drift=block_cost)
            costs=[block_cost]
            if include_anchors:
                anchor_values=[]
                for row in self.val_prompts[domain]:
                    ids=row['anchor_ids'];tokens=torch.tensor([ids],device='cuda')
                    positions=torch.linspace(0,len(ids)-1,min(len(ids),self.cfg['anchor_positions']),
                        device='cuda').round().long().unique(sorted=True)
                    ref=self.reference(tokens,positions)
                    z=self.model(tokens,logits_to_keep=positions,use_cache=False).logits
                    _,cost=self.costs(z,ref,domain,'ordinary',record=False)
                    anchor_values.extend(cost['per_token_kl'].cpu().tolist())
                entry['ordinary_drift']=pooled_costs(anchor_values,self.loss_cfg['tail_fraction'])
                costs.append(entry['ordinary_drift'])
            for cost in costs:
                feasible &= cost['mean_kl']<=self.loss_cfg['mean_kl_budget'] and cost['tail_kl']<=self.loss_cfg['tail_kl_budget']
            result[domain]=entry; all_scores.append(entry['mean_accepted_draft_tokens'])
        return dict(domains=result,mean_accepted_draft_tokens=sum(all_scores)/len(all_scores),
            meets_measured_drift_budgets=bool(feasible),
            note='Fixed-block heldout diagnostics, not generated-task quality certification.')

    def checkpoint(self):
        self.status('validating-checkpoint')
        validation=self.validate(self.validation,include_anchors=True)
        training_probe=self.validate(self.probe)
        path=self.output/f'checkpoint-{self.step:06d}'
        temporary=self.output/f'.checkpoint-{self.step:06d}.tmp'
        temporary.mkdir()
        self.model.save_pretrained(temporary)
        torch.save(dict(step=self.step,optimizer=self.optimizer.state_dict(),
            controllers={k:asdict(v) for k,v in self.controllers.items()},python_rng=self.rng.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            prompt_cursors=dict(self.cursor),config=self.cfg),temporary/'optimizer-state.pt')
        common.write_json(temporary/'validation.json',validation)
        common.write_json(temporary/'training-probe.json',training_probe)
        temporary.rename(path)
        score=validation['mean_accepted_draft_tokens']
        if validation['meets_measured_drift_budgets'] and score>self.best_score:
            self.best_score=score; self.best_path=str(path)
            common.write_json(self.output/'best-checkpoint.json',dict(path=str(path),step=self.step,
                validation=validation,selection='Highest fixed-block heldout acceptance within measured drift budgets; task quality pending.'))
        common.write_json(self.output/'latest-checkpoint.json',dict(path=str(path),step=self.step,validation=validation))
        self.status('checkpoint-saved',checkpoint=str(path),validation=validation,training_probe=training_probe)
        return validation

    def monitor(self):
        report={}; excessive=False
        for key,values in self.windows.items():
            measured=pooled_costs(values,self.loss_cfg['tail_fraction']); report[key]=measured
            for metric in ['mean_kl','tail_kl']:
                controller=self.controllers[key+'/'+metric]
                controller.update(measured[metric])
                excessive |= measured[metric]>self.cfg['drift_stop_factor']*controller.budget
                excessive |= controller.multiplier>=controller.maximum and measured[metric]>controller.budget
        self.bad_windows=self.bad_windows+1 if excessive else 0
        self.windows.clear()
        common.write_json(self.output/'drift-monitor.json',dict(step=self.step,costs=report,
            consecutive_excessive_windows=self.bad_windows,
            controllers={k:asdict(v) for k,v in self.controllers.items()}))
        return self.bad_windows>=self.cfg['drift_stop_patience_windows']

    def refresh(self):
        self.status('refreshing-rollouts')
        for domain in self.domains:
            rows=self.train_prompts[domain]
            for _ in range(self.cfg['refresh_prompts_per_domain']):
                if time.time()>=self.deadline: return
                row=rows[self.cursor[domain]%len(rows)];self.cursor[domain]+=1
                self.collect(row,self.replay)
        self.status('rollouts-refreshed',replay_blocks={d:len(self.replay[d]) for d in self.domains})

    def run(self):
        self.initialize_blocks()
        initial=self.checkpoint()
        common.write_json(self.output/'validation-before.json',initial)
        stop_reason='optimizer-step-limit'
        for index in range(self.cfg['optimizer_steps']):
            if time.time()>=self.deadline:
                stop_reason='overnight-time-limit';break
            self.step=index+1
            self.optimizer.zero_grad(set_to_none=True)
            # Short warmup, then cosine decay to 10% of peak at the step cap.
            scale=min(1,self.step/32)*(.1+.9*.5*(1+math.cos(math.pi*index/self.cfg['optimizer_steps'])))
            for group in self.optimizer.param_groups: group['lr']=self.cfg['learning_rate']*scale
            sums=defaultdict(float)
            for micro in range(self.cfg['gradient_accumulation']):
                domain=self.domains[(index*self.cfg['gradient_accumulation']+micro)%len(self.domains)]
                pool=self.replay[domain]
                active=[r for r in pool if r.get('active_alignment',True)]
                row=self.rng.choice(active if active and self.rng.random()<.8 else pool)
                tokens,positions,ids=block_inputs(row)
                ref=self.reference(tokens,positions)
                z=self.model(tokens,logits_to_keep=positions,use_cache=False).logits
                alignment,diag=prefix_acceptance_loss(z,ref,ids,**self.loss_kwargs())
                row['active_alignment']=float(alignment.detach())>1e-10
                penalty,cost=self.costs(z,ref,domain,'block')
                loss=(alignment+.5*penalty)/self.cfg['gradient_accumulation']
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite block training loss')
                loss.backward()
                sums['alignment']+=float(alignment.detach())/self.cfg['gradient_accumulation']
                sums['active_block_fraction']+=float(row['active_alignment'])/self.cfg['gradient_accumulation']
                sums['hard_prefix_length']+=float(diag['hard_prefix_length'])/self.cfg['gradient_accumulation']
                sums['soft_prefix_length']+=float(diag['soft_prefix_length'])/self.cfg['gradient_accumulation']
                sums['block_mean_kl']+=float(cost['mean_kl'].detach())/self.cfg['gradient_accumulation']
                del z,ref,alignment,diag,penalty,cost,loss,tokens,positions,ids
                anchor=self.rng.choice(self.anchors[domain]);tokens,positions=self.ordinary_inputs(anchor)
                ref=self.reference(tokens,positions)
                z=self.model(tokens,logits_to_keep=positions,use_cache=False).logits
                penalty,cost=self.costs(z,ref,domain,'ordinary')
                loss=.5*penalty/self.cfg['gradient_accumulation']
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite ordinary-anchor loss')
                loss.backward()
                sums['ordinary_mean_kl']+=float(cost['mean_kl'].detach())/self.cfg['gradient_accumulation']
                del z,ref,penalty,cost,loss,tokens,positions
            grad=torch.nn.utils.clip_grad_norm_(self.params,self.cfg['max_grad_norm'])
            if not torch.isfinite(grad): raise RuntimeError('Nonfinite gradient; stopping')
            self.optimizer.step()
            record=dict(step=self.step,**sums,grad_norm=float(grad),
                learning_rate=self.optimizer.param_groups[0]['lr'],elapsed_seconds=time.monotonic()-self.started,
                max_memory_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
            self.log.write(json.dumps(record)+'\n');self.log.flush()
            if self.step%8==0 or self.step==1: self.status('training',metrics=record)
            if self.step%self.cfg['monitor_interval']==0 and self.monitor():
                stop_reason='persistent-drift-budget-violation';break
            if self.step%self.cfg['checkpoint_interval']==0: self.checkpoint()
            interval=self.cfg['refresh_interval']
            if interval and self.step%interval==0: self.refresh()
        latest=self.output/f'checkpoint-{self.step:06d}'
        if not latest.exists(): self.checkpoint()
        self.log.close()
        self.status('training-complete',stop_reason=stop_reason,
            last_checkpoint=str(latest),best_score=self.best_score,
            note='Best checkpoint is drift-qualified only; generated-task quality and speed remain pending.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/prefix-overnight.json')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--deadline-unix',type=float)
    args=parser.parse_args()
    trainer=None
    try:
        trainer=PrefixTrainer(json.loads((common.ROOT/args.config).read_text()),args.smoke,args.deadline_unix)
        trainer.run()
    except BaseException as error:
        if trainer is not None:
            trainer.status('failed',error=repr(error))
        raise


if __name__=='__main__': main()
