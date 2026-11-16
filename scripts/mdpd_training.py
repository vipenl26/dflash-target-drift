"""Bounded MDPD pilot: real rollouts, checked teachers, controls, and refresh."""
import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import zipfile

import common
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import AutoModel, AutoTokenizer

from mdpd import project_teacher, forward_kl, accepted_count, select_prefix, teacher_table
from mdpd_checks import check_answer, code_prompt
from speculation import speculative


class Deadline(Exception):
    pass


def atomic_json(path, record):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    common.write_json(temporary, record)
    temporary.replace(path)


def pooled(values, fraction):
    if not values:
        raise ValueError('Empty monitoring set')
    values = torch.tensor(values, dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite drift')
    return dict(mean_kl=float(values.mean()),
                tail_kl=float(values.topk(max(1, math.ceil(len(values)*fraction))).values.mean()),
                positions=len(values))


class MDPD:
    domains = ['math', 'code', 'general']

    def __init__(self, cfg, deadline):
        self.cfg, self.deadline = cfg, deadline
        self.name = cfg['run_name']
        self.data = common.DATA/self.name
        self.output = common.MODELS/'target-drift'/self.name
        self.results = common.ROOT/'results'/self.name
        for directory in [self.data, self.output]:
            if directory.exists():
                raise RuntimeError(f'Refusing to overwrite {directory}')
            directory.mkdir(parents=True)
        common.checkpoint_link(self.name, self.output)
        self.results.mkdir(parents=True, exist_ok=True)
        self.status_path = common.ROOT/'artifacts'/f'{self.name}-training-status.json'
        self.started = time.time()
        self.rng = random.Random(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        torch.set_num_threads(4)
        self.step, self.cycle = 0, 0
        self.counters = defaultdict(int)
        self.table = {}
        self.anchors = {}
        self.rows = {}
        self.bootstrap_parent = None
        self.best = None
        self.status('preparing-data')
        self.tok = AutoTokenizer.from_pretrained(common.BASE, local_files_only=True)
        self.prepare()
        self.status('loading-models')
        target, _ = common.load_target()
        self.model = get_peft_model(target, LoraConfig(**json.loads((common.ROOT/'configs/lora.json').read_text())))
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        assert len(names) == 8 and all('.lora_' in n and
            any(f'.layers.{i}.' in n for i in [34, 35]) and
            any(f'.{m}.' in n for m in ['o_proj', 'down_proj']) for n in names)
        self.initial = self.weights()
        self.draft = AutoModel.from_pretrained(common.DRAFT, local_files_only=True,
            trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map={'': 'cuda:0'}).eval()
        self.draft.requires_grad_(False)
        taps = list(self.draft.target_layer_ids)
        if max(taps) >= 34 or self.draft.block_size != 16:
            raise RuntimeError(f'Unexpected drafter feature taps or block size: {taps}')
        eos = target.generation_config.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos)
        self.eos = torch.tensor(self.eos_ids, device='cuda')
        versions = {m: __import__('importlib.metadata', fromlist=['version']).version(m)
                    for m in ['torch', 'transformers', 'peft', 'datasets']}
        sources = list((common.ROOT/'scripts').glob('mdpd*.py')) + [
            common.ROOT/'scripts/run_mdpd_overnight.py', common.ROOT/'scripts/speculation.py',
            common.ROOT/'scripts/common.py', common.ROOT/'scripts/workspace_paths.py',
            common.ROOT/'configs/model-sources.json', common.ROOT/'configs/dflash-source.json',
            common.ROOT/'configs/lora.json', common.ROOT/'AGENTS.md']
        sources.extend((common.ROOT/'configs').glob('mdpd*.json'))
        source_hashes = {str(p.relative_to(common.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        with zipfile.ZipFile(self.output/'source.zip', 'w') as archive:
            for source in sources:
                archive.write(source, str(source.relative_to(common.ROOT)))
        common.write_json(self.output/'run-config.json', dict(config=cfg, versions=versions,
            trainable_names=names, trainable_parameters=sum(p.numel() for p in self.params),
            feature_taps=taps, models=str(common.MODELS), data=str(common.DATA),
            target_source=common.model_source('Qwen3-4B'),
            draft_source=common.model_source('Qwen3-4B-DFlash-b16'),
            source_hashes=source_hashes, beta=0, training_deadline_unix=deadline,
            general_language_policy='original-target preservation only; no unchecked edits'))
        integrity = common.ROOT/'artifacts/mdpd-weight-integrity.json'
        if integrity.exists():
            common.write_json(self.output/'weight-integrity.json', json.loads(integrity.read_text()))

    def status(self, stage, **fields):
        record = dict(stage=stage, run_name=self.name, pid=os.getpid(), step=self.step,
                      cycle=self.cycle, updated_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.time()-self.started, counters=dict(self.counters),
                      bootstrap_from_run=self.cfg.get('bootstrap_from_run'),
                      output=str(self.output), data=str(self.data), best_checkpoint=self.best, **fields)
        atomic_json(self.status_path, record)
        self.append('events', record, directory=self.results)
        print(json.dumps(record), flush=True)

    def append(self, name, record, directory=None):
        with ((directory or self.data)/f'{name}.jsonl').open('a') as file:
            file.write(json.dumps(record)+'\n')

    def check_time(self):
        if time.time() >= self.deadline:
            raise Deadline('Training time budget reached')

    def weights(self):
        return [p.detach().cpu().clone() for p in self.params]

    def restore(self, weights):
        with torch.no_grad():
            for parameter, saved in zip(self.params, weights):
                parameter.copy_(saved.to(parameter.device))

    def prepare(self):
        parent_name = self.cfg.get('bootstrap_from_run')
        if parent_name:
            parent_status = json.loads((common.ROOT/'artifacts'/f'{parent_name}-training-status.json').read_text())
            if parent_status.get('step') != 0 or parent_status.get('stop_reason') != 'insufficient-checked-blocks':
                raise RuntimeError('Diagnostic bootstrap requires a parent stopped before fitting for insufficient checked blocks')
            parent_cfg = json.loads((common.MODELS/'target-drift'/parent_name/'run-config.json').read_text())['config']
            for key, value in parent_cfg.items():
                if key != 'run_name' and self.cfg.get(key) != value:
                    raise RuntimeError(f'Bootstrap protocol differs from parent: {key}')
            parent = common.DATA/parent_name
            self.bootstrap_parent = parent
            self.groups = {p:defaultdict(list) for p in ['train', 'validation', 'monitor']}
            for line in (parent/'prompts.jsonl').read_text().splitlines():
                row = json.loads(line)
                if row['source_split'] != 'train':
                    raise RuntimeError('Bootstrap contains a non-training source split')
                self.rows[row['id']] = row
                self.groups[row['partition']][row['domain']].append(row)
                self.append('prompts', row)
            for line in (parent/'anchors.jsonl').read_text().splitlines():
                row = json.loads(line)
                self.anchors[row['prompt_id']] = row['input_ids']
                self.append('anchors', row)
            for filename in ['fixed-validation-blocks.json', 'fixed-monitor-blocks.json',
                             'selected-blocks.jsonl', 'continuation-checks.jsonl',
                             'opportunities.jsonl', 'blocks.jsonl', 'rollouts.jsonl']:
                source = parent/filename
                if source.exists():
                    shutil.copyfile(source, self.data/filename)
            manifest = json.loads((parent/'manifest.json').read_text())
            manifest.update(bootstrap_from_run=parent_name,
                inherited_counters=parent_status['counters'],
                bootstrap_note='Reuse original-target data only. No fitted weights are inherited. Counts include the parent collection.')
            self.counters.update(parent_status['counters'])
            common.write_json(self.data/'manifest.json', manifest)
            return
        manifest = json.loads((common.DATA/'dataset-manifest.json').read_text())
        # Previously used validation prompt groups stay protected across runs.
        excluded = set()
        for path in common.DATA.glob('*/manifest.json'):
            old = json.loads(path.read_text())
            excluded.update(old.get('validation_prompt_ids', []))
            excluded.update(old.get('monitor_prompt_ids', []))
        summary = {}
        self.groups = {p: defaultdict(list) for p in ['train', 'validation', 'monitor']}
        seen_prompts = set()
        for name, domain in [('gsm8k', 'math'), ('mbpp', 'code'), ('alpaca', 'general')]:
            info = manifest[name]
            files = [p for p in (common.DATA/'hf/datasets').rglob(f'{name}-train.arrow')
                     if info['revision'] in p.parts]
            if len(files) != 1:
                raise RuntimeError(f'Expected one pinned training cache for {name}, found {files}')
            dataset = Dataset.from_file(str(files[0]))
            order = list(range(len(dataset))); self.rng.shuffle(order)
            nv, nm = self.cfg['validation_prompts_per_domain'], self.cfg['monitor_prompts_per_domain']
            needed = self.cfg['pilot_prompts'][domain] + nv + nm
            selected = []
            for index in order:
                ident = f'{name}:train:{index}'
                if ident in excluded:
                    continue
                row = dataset[index]
                if name == 'gsm8k':
                    prompt = row['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
                    answer = row['answer']
                elif name == 'mbpp':
                    prompt = code_prompt(row)
                    answer = row['code']
                else:
                    prompt = row['instruction'] + ('\n\nInput:\n'+row['input'] if row['input'] else '')
                    answer = row['output']
                if prompt in seen_prompts:
                    continue
                ids = self.tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)
                if len(ids) + self.cfg['rollout_max_new_tokens'] + 16 > self.cfg['max_context_tokens']:
                    continue
                partition = 'validation' if len(selected) < nv else 'monitor' if len(selected) < nv+nm else 'train'
                record = dict(id=ident, domain=domain, prompt=prompt, answer=answer,
                              input_ids=ids, source_split='train', partition=partition)
                if domain == 'code':
                    record.update(test_list=row['test_list'], test_setup_code=row.get('test_setup_code', ''))
                self.groups[partition][domain].append(record)
                self.rows[ident] = record
                selected.append(record); seen_prompts.add(prompt)
                if len(selected) == needed:
                    break
            if len(selected) < needed:
                raise RuntimeError(f'Insufficient {domain} training examples: {len(selected)}/{needed}')
            summary[name] = dict(source=info, cache=str(files[0]), rows=len(dataset), selected=len(selected))
        for row in self.rows.values():
            self.append('prompts', row)
        common.write_json(self.data/'manifest.json', dict(seed=self.cfg['seed'], sources=summary,
            training_prompt_ids=sorted(r['id'] for r in self.rows.values() if r['partition'] == 'train'),
            validation_prompt_ids=sorted(r['id'] for r in self.rows.values() if r['partition'] == 'validation'),
            monitor_prompt_ids=sorted(r['id'] for r in self.rows.values() if r['partition'] == 'monitor'),
            excluded_prior_heldout_prompt_ids=sorted(excluded),
            note='Training splits only. Prior training examples may be reused; prior held-out groups are excluded.'))

    def block_inputs(self, block):
        prefix, proposals = block['prefix_ids'], block['proposal_ids']
        tokens = torch.tensor([prefix+proposals[:-1]], device='cuda')
        positions = torch.arange(len(prefix)-1, len(prefix)+len(proposals)-1, device='cuda')
        return tokens, positions

    @torch.no_grad()
    def reference(self, tokens, positions):
        with self.model.disable_adapter():
            return self.model(tokens, logits_to_keep=positions, use_cache=False).logits[0].float()

    def current(self, tokens, positions):
        return self.model(tokens, logits_to_keep=positions, use_cache=False).logits[0].float()

    @torch.no_grad()
    def collect(self, row, checked=False):
        self.check_time()
        ids = torch.tensor([row['input_ids']], device='cuda')
        pending = []
        def observe(prefix, proposals, logits, accepted):
            if proposals.shape[1] != 15:
                self.counters['censored_blocks_excluded'] += 1
                return
            if prefix.shape[1]+14 <= self.cfg['max_context_tokens']:
                pending.append(dict(prompt_id=row['id'], domain=row['domain'],
                    prefix_ids=prefix[0].cpu().tolist(), proposal_ids=proposals[0].cpu().tolist(),
                    collection_step=self.step, collected_accepted=accepted))
        result, trace = speculative(self.model.get_base_model(), self.draft, ids,
            self.cfg['rollout_max_new_tokens'], self.eos, block_observer=observe)
        generated = result[0, ids.shape[1]:].cpu().tolist()
        self.counters['rollout_output_tokens'] += len(generated)
        self.counters['rollout_draft_proposals'] += sum(b['proposed_draft_tokens'] for b in trace)
        self.counters['rollout_prompts'] += 1
        self.append('rollouts', dict(prompt_id=row['id'], partition=row['partition'], step=self.step,
                    output_ids=generated, trace=trace, completed=bool(generated and generated[-1] in self.eos_ids)))
        # Initial collection always uses the original target. Fresh cycles retain these anchors.
        if row['id'] not in self.anchors:
            if self.step:
                with self.model.disable_adapter():
                    anchor_ids, _ = self.complete(row['input_ids'], category='anchor_output_tokens',
                                                 cap=self.cfg['rollout_max_new_tokens'])
            else:
                anchor_ids = row['input_ids']+generated
            self.anchors[row['id']] = anchor_ids
            self.append('anchors', dict(prompt_id=row['id'], input_ids=anchor_ids))
        if len(pending) > self.cfg['max_blocks_per_prompt']:
            pending = self.rng.sample(pending, self.cfg['max_blocks_per_prompt'])
        for block in pending:
            self.append('blocks', dict(partition=row['partition'], **block))
        candidates = []
        if checked and row['domain'] != 'general':
            for block in pending:
                tokens, positions = self.block_inputs(block)
                reference = self.reference(tokens, positions)
                current = self.current(tokens, positions)
                plan = select_prefix(reference, current, torch.tensor(block['proposal_ids'], device='cuda'),
                    margin=self.cfg['margin'], cost_cap=self.cfg['local_cost_cap'],
                    cost_weight=self.cfg['selection_cost_weight'], min_gain=self.cfg['minimum_prefix_gain'])
                self.counters['candidate_blocks_scored'] += 1
                if plan:
                    block['plan'] = plan
                    candidates.append(block)
                    self.append('opportunities', dict(prompt_id=row['id'], domain=row['domain'], step=self.step, **plan))
        selected = []
        for block in sorted(candidates, key=lambda b: b['plan']['score'], reverse=True)[:self.cfg['max_checks_per_prompt']]:
            if self.check_candidate(row, block):
                selected.append(block)
                self.append('selected-blocks', block)
        self.status('collecting', prompt_id=row['id'], partition=row['partition'],
                    full_blocks=len(pending), checked_selected=len(selected))
        return pending, selected

    @torch.no_grad()
    def complete(self, prefix, category='continuation_output_tokens', cap=None):
        self.check_time()
        limit = min(cap or self.cfg['continuation_max_new_tokens'], self.cfg['max_context_tokens']-len(prefix))
        if limit <= 0:
            return prefix, False
        ids = torch.tensor([prefix], device='cuda')
        with self.model.disable_adapter():
            result = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=limit,
                do_sample=False, pad_token_id=self.tok.eos_token_id, eos_token_id=self.eos_ids)
        output = result[0].cpu().tolist()
        self.counters[category] += len(output)-len(prefix)
        return output, len(output)>len(prefix) and output[-1] in self.eos_ids

    def check_candidate(self, row, block):
        prefix = block['prefix_ids']; endpoint = block['plan']['endpoint']
        forced = prefix + block['proposal_ids'][:endpoint]
        # EOS inside the forced prefix would invalidate a complete-block plan.
        if any(t in self.eos_ids for t in forced[len(row['input_ids']):]):
            return False
        normal, normal_done = self.complete(prefix)
        edited, edited_done = self.complete(forced)
        checks = []
        for ids, done in [(normal, normal_done), (edited, edited_done)]:
            text = self.tok.decode(ids[len(row['input_ids']):], skip_special_tokens=True)
            checks.append(check_answer(row, text, done))
        passed = all(c['passed'] for c in checks)
        self.counters['continuation_pairs_checked'] += 1
        self.counters['continuation_pairs_passed'] += int(passed)
        self.append('continuation-checks', dict(prompt_id=row['id'], step=self.step,
            prefix_ids=prefix, forced_ids=forced, endpoint=endpoint, passed=passed,
            normal_output_ids=normal[len(prefix):], edited_output_ids=edited[len(forced):], checks=checks))
        return passed

    def teacher(self, reference, tokens, positions):
        logq = reference.detach().log_softmax(-1).clone()
        edited = torch.zeros(len(positions), dtype=torch.bool, device='cuda')
        sequence = tokens[0].tolist()
        for i, pos in enumerate(positions.tolist()):
            token = self.table.get(tuple(sequence[:pos+1]))
            if token is not None:
                projected, cost = project_teacher(reference[i], torch.tensor(token, device='cuda'), self.cfg['margin'])
                logq[i] = projected
                edited[i] = cost > 1e-12
        return logq, edited

    def anchor_inputs(self, row):
        ids = self.anchors[row['id']]
        start = max(0, len(row['input_ids'])-1)
        positions = torch.linspace(start, len(ids)-1,
            min(self.cfg['anchor_positions'], len(ids)-start), device='cuda').round().long().unique()
        return torch.tensor([ids], device='cuda'), positions

    @torch.no_grad()
    def measure(self, blocks, anchor_rows):
        report, scores = {}, []
        for domain in self.domains:
            costs, ordinary, hard, by_prompt = [], [], [], defaultdict(list)
            flips = 0; total_positions = 0
            for block in blocks.get(domain, []):
                self.check_time()
                tokens, positions = self.block_inputs(block)
                ref = self.reference(tokens, positions); current = self.current(tokens, positions)
                values = forward_kl(ref.log_softmax(-1), current).clamp_min(0)
                costs.extend(values.cpu().tolist())
                accepted = accepted_count(current, torch.tensor(block['proposal_ids'], device='cuda'))
                hard.append(accepted); by_prompt[block['prompt_id']].append(accepted)
                flips += int(current.argmax(-1).ne(ref.argmax(-1)).sum())
                total_positions += len(positions)
            for row in anchor_rows.get(domain, []):
                if row['id'] not in self.anchors:
                    continue
                self.check_time()
                tokens, positions = self.anchor_inputs(row)
                ref = self.reference(tokens, positions); current = self.current(tokens, positions)
                ordinary.extend(forward_kl(ref.log_softmax(-1), current).clamp_min(0).cpu().tolist())
            if not hard or not ordinary:
                raise RuntimeError(f'Incomplete {domain} monitoring coverage')
            entry = dict(blocks=len(hard), mean_accepted_draft_tokens=sum(hard)/len(hard),
                block_drift=pooled(costs, self.cfg['tail_fraction']),
                ordinary_drift=pooled(ordinary, self.cfg['tail_fraction']),
                argmax_flips=flips, positions=total_positions,
                accepted_by_prompt=dict(by_prompt))
            report[domain] = entry; scores.extend(hard)
        feasible = all(entry[source][metric] <= self.cfg[metric+'_budget']
                       for entry in report.values() for source in ['block_drift', 'ordinary_drift']
                       for metric in ['mean_kl', 'tail_kl'])
        return dict(domains=report, mean_accepted_draft_tokens=sum(scores)/len(scores),
                    meets_measured_drift_budgets=feasible, quality_budget_certified=False)

    def norm(self):
        return float(torch.stack([p.grad.detach().float().square().sum() for p in self.params
                                  if p.grad is not None]).sum().sqrt())

    def component_norm(self, loss):
        if not loss.requires_grad:
            return 0.0
        gradients = torch.autograd.grad(loss, self.params, retain_graph=True, allow_unused=True)
        return float(torch.stack([g.detach().float().square().sum()
                                 for g in gradients if g is not None]).sum().sqrt())

    def update(self, selected, ordinary_rows, variant, steps, optimizer, label):
        self.table, selected, conflicts = teacher_table(selected)
        if not selected:
            raise RuntimeError('No consistent selected teachers')
        self.counters['teacher_conflicts_excluded'] += conflicts
        by_domain = defaultdict(list)
        for row in ordinary_rows:
            if row['id'] in self.anchors:
                by_domain[row['domain']].append(row)
        if any(not by_domain[d] for d in self.domains):
            raise RuntimeError('Missing protected domain anchors')
        for index in range(steps):
            self.check_time()
            optimizer.zero_grad(set_to_none=True)
            metrics = defaultdict(float)
            for micro in range(self.cfg['gradient_accumulation']):
                block = self.rng.choice(selected)
                tokens, positions = self.block_inputs(block)
                reference = self.reference(tokens, positions)
                logq, mask = self.teacher(reference, tokens, positions)
                logits = self.current(tokens, positions)
                if not mask.any():
                    raise RuntimeError('Selected block has no edited teacher rows')
                if variant == 'project':
                    edit_loss = forward_kl(logq[mask], logits[mask]).mean()
                else:
                    ids = torch.tensor([self.table[tuple(tokens[0, :int(p)+1].tolist())]
                                        for p in positions[mask]], device='cuda')
                    if variant == 'ce':
                        edit_loss = torch.nn.functional.cross_entropy(logits[mask], ids)
                    else:
                        candidate = logits[mask].gather(-1, ids[:, None]).squeeze(-1)
                        other = logits[mask].scatter(-1, ids[:, None], -torch.inf).max(-1).values
                        edit_loss = torch.relu(self.cfg['margin']+other-candidate).mean()
                protect = forward_kl(logq[~mask], logits[~mask]).mean() if (~mask).any() else logits.sum()*0
                loss = (.5*edit_loss + .25*protect)/self.cfg['gradient_accumulation']
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite edit loss')
                if micro == 0 and index % 4 == 0:
                    metrics['sample_edit_gradient_norm'] = self.component_norm(edit_loss)
                    metrics['sample_block_preservation_gradient_norm'] = self.component_norm(protect)
                loss.backward()
                metrics['edit_loss'] += float(edit_loss.detach())/self.cfg['gradient_accumulation']
                metrics['block_preservation_loss'] += float(protect.detach())/self.cfg['gradient_accumulation']
                del logits, reference, logq, loss, edit_loss, protect
                domain = self.domains[(index*self.cfg['gradient_accumulation']+micro) % 3]
                row = self.rng.choice(by_domain[domain])
                tokens, positions = self.anchor_inputs(row)
                reference = self.reference(tokens, positions)
                # All contexts, including anchors, use the same teacher table.
                logq, _ = self.teacher(reference, tokens, positions)
                logits = self.current(tokens, positions)
                preserve = forward_kl(logq, logits).mean()
                if not torch.isfinite(preserve):
                    raise RuntimeError('Nonfinite preservation loss')
                if micro == 0 and index % 4 == 0:
                    metrics['sample_anchor_gradient_norm'] = self.component_norm(preserve)
                (.25*preserve/self.cfg['gradient_accumulation']).backward()
                metrics['anchor_loss'] += float(preserve.detach())/self.cfg['gradient_accumulation']
                del logits, reference, logq, preserve
            norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg['max_grad_norm'])
            if not torch.isfinite(norm):
                raise RuntimeError('Nonfinite gradients')
            optimizer.step(); self.step += 1
            record = dict(label=label, variant=variant, step=self.step, cycle=self.cycle,
                **metrics, grad_norm=float(norm), learning_rate=optimizer.param_groups[0]['lr'],
                selected_blocks=len(selected), elapsed_seconds=time.time()-self.started,
                max_memory_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
            self.append('training-log', record, directory=self.results)
            if index % 4 == 0:
                self.status('training', metrics=record)

    def save(self, label, validation, optimizer=None):
        path = self.output/label
        if path.exists():
            raise RuntimeError(f'Checkpoint already exists: {path}')
        self.model.save_pretrained(path)
        torch.save(dict(step=self.step, cycle=self.cycle,
            optimizer=optimizer.state_dict() if optimizer else None,
            python_rng=self.rng.getstate(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), teacher_table=self.table), path/'training-state.pt')
        common.write_json(path/'validation.json', validation)
        return str(path)

    def sample_blocks(self, blocks, limit):
        return {domain: self.rng.sample(blocks[domain], min(limit, len(blocks[domain]))) for domain in self.domains}

    def fitting(self, selected, monitor, training_rows):
        # Whole checked examples, preservation data, random seed, and exposure match.
        checked = sorted(selected, key=lambda b: b['plan']['score'], reverse=True)[:self.cfg['diagnostic_blocks']]
        if len(checked) < self.cfg['diagnostic_blocks']:
            return None, 'insufficient-checked-blocks'
        probes = defaultdict(list)
        for block in checked:
            probes[block['domain']].append(block)
        # Include unselected blocks from all domains to avoid empty general coverage.
        for domain in self.domains:
            if not probes[domain]:
                probes[domain] = monitor[domain]
        before = self.measure(probes, self.groups['monitor'])
        results = []
        start_rng = self.rng.getstate()
        for lr in self.cfg['learning_rates']:
            for variant in ['hinge', 'ce', 'project']:
                self.restore(self.initial); self.rng.setstate(start_rng)
                optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=0)
                self.status('fitting-control', variant=variant, learning_rate=lr)
                self.update(checked, training_rows, variant, self.cfg['fit_steps'], optimizer, f'fit-{variant}-{lr}')
                fitted = self.measure(probes, self.groups['monitor'])
                measured = self.measure(monitor, self.groups['monitor'])
                # Evaluate merged BF16 decisions without mutating the original base.
                merged = self.merged_decisions(probes)
                # BF16 merge/unmerge is not lossless; reload the immutable base below.
                record = dict(variant=variant, learning_rate=lr, before=before, fitted=fitted,
                              merged=merged, monitor=measured,
                              gain=fitted['mean_accepted_draft_tokens']-before['mean_accepted_draft_tokens'])
                results.append(record)
                self.save(f'fit-{variant}-lr{lr:g}', record, optimizer)
                self.append('fitting-comparison', record, directory=self.results)
                self.reload_base()
        self.restore(self.initial)
        candidates = [r for r in results if r['variant'] == 'project' and r['gain'] > 0 and
                      r['monitor']['meets_measured_drift_budgets'] and
                      r['merged']['mean_accepted_draft_tokens'] > before['mean_accepted_draft_tokens']]
        common.write_json(self.results/'fitting-comparison.json', dict(results=results,
            passed=bool(candidates), selection='Projected teacher improves fitted acceptance, survives BF16 merge, and meets training-monitor drift limits.'))
        return (max(candidates, key=lambda r: r['gain'])['learning_rate'], None) if candidates else (None, 'fitting-gate-failed')

    @torch.no_grad()
    def merged_decisions(self, blocks):
        # Calling disable_adapter on a merged model unmerges it. Cache references first.
        pending = []
        for rows in blocks.values():
            for block in rows:
                self.check_time()
                tokens, positions = self.block_inputs(block)
                ref = self.reference(tokens, positions).cpu()
                before = self.current(tokens, positions).argmax(-1).cpu()
                pending.append((block, ref, before))
        hard, costs = [], []
        matching, positions_count = 0, 0
        self.model.merge_adapter(safe_merge=True)
        try:
            for block, reference, before in pending:
                self.check_time()
                tokens, positions = self.block_inputs(block)
                logits = self.current(tokens, positions)
                hard.append(accepted_count(logits, torch.tensor(block['proposal_ids'], device='cuda')))
                costs.extend(forward_kl(reference.to('cuda').log_softmax(-1), logits).clamp_min(0).cpu().tolist())
                matching += int(logits.argmax(-1).cpu().eq(before).sum())
                positions_count += len(positions)
        finally:
            self.model.unmerge_adapter()
        return dict(mean_accepted_draft_tokens=sum(hard)/len(hard),
                    drift=pooled(costs, self.cfg['tail_fraction']),
                    unmerged_matching_positions=matching, positions=positions_count)

    @torch.no_grad()
    def development_quality(self):
        result = {}
        for domain in ['math', 'code']:
            for row in self.groups['validation'][domain]:
                self.check_time()
                ids = torch.tensor([row['input_ids']], device='cuda')
                cap = min(self.cfg['continuation_max_new_tokens'], self.cfg['max_context_tokens']-ids.shape[1])
                output = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=cap,
                    do_sample=False, pad_token_id=self.tok.eos_token_id, eos_token_id=self.eos_ids)[0].tolist()
                generated = output[len(row['input_ids']):]
                self.counters['development_output_tokens'] += len(generated)
                text = self.tok.decode(generated, skip_special_tokens=True)
                checked = check_answer(row, text, bool(generated and generated[-1] in self.eos_ids))
                result[row['id']] = checked
                self.append('development-quality', dict(step=self.step, cycle=self.cycle,
                    prompt_id=row['id'], output_ids=generated, check=checked))
        return result

    def reload_base(self):
        # Restore original base tensors after testing a merge. The adapter itself is kept.
        from safetensors import safe_open
        base = self.model.get_base_model()
        destination = dict(base.named_parameters())
        with torch.no_grad():
            for path in common.BASE.glob('*.safetensors'):
                with safe_open(str(path), framework='pt', device='cpu') as weights:
                    for name in weights.keys():
                        target = destination.get(name)
                        if target is None:
                            # LoRA-wrapped projections expose their original weights under base_layer.
                            head, _, tail = name.rpartition('.')
                            target = destination.get(head+'.base_layer.'+tail)
                        if target is not None:
                            target.copy_(weights.get_tensor(name).to(device=target.device, dtype=target.dtype))

    def run(self):
        fixed, monitor = defaultdict(list), defaultdict(list)
        selected, training_rows = [], []
        if self.bootstrap_parent:
            fixed = json.loads((self.data/'fixed-validation-blocks.json').read_text())
            monitor = json.loads((self.data/'fixed-monitor-blocks.json').read_text())
            selected = [json.loads(line) for line in (self.data/'selected-blocks.jsonl').read_text().splitlines()]
            training_rows = [row for row in self.rows.values()
                             if row['partition'] == 'train' and row['id'] in self.anchors]
        else:
            for partition, destination in [('validation', fixed), ('monitor', monitor)]:
                for domain in self.domains:
                    for row in self.groups[partition][domain]:
                        blocks, _ = self.collect(row)
                        destination[domain].extend(blocks)
            fixed = self.sample_blocks(fixed, self.cfg['validation_blocks_per_domain'])
            monitor = self.sample_blocks(monitor, self.cfg['monitor_blocks_per_domain'])
            common.write_json(self.data/'fixed-validation-blocks.json', fixed)
            common.write_json(self.data/'fixed-monitor-blocks.json', monitor)
        baseline = self.measure(fixed, self.groups['validation'])
        if self.bootstrap_parent:
            base_quality = json.loads((common.ROOT/'results'/self.cfg['bootstrap_from_run']/
                                       'development-quality-before.json').read_text())
        else:
            base_quality = self.development_quality()
        common.write_json(self.results/'development-quality-before.json', base_quality)
        self.best = self.save('base-zero-adapter', baseline)
        best_score = baseline['mean_accepted_draft_tokens']
        atomic_json(self.output/'best-checkpoint.json', dict(path=self.best, validation=baseline,
            step=0, reason='Original-target fallback; no trained improvement yet.'))
        for domain in self.domains:
            for row in self.groups['train'][domain][:self.cfg['initial_prompts_per_domain']]:
                if row['id'] in self.anchors:
                    continue
                _, edits = self.collect(row, checked=True)
                selected.extend(edits); training_rows.append(row)
        # Candidate yield, rather than an arbitrary first-pass size, sets diagnostic coverage.
        if len(selected) < self.cfg['diagnostic_blocks'] and self.cfg.get('maximum_diagnostic_training_prompts'):
            extra = []
            for index in range(max(len(self.groups['train'][d]) for d in ['math', 'code'])):
                for domain in ['math', 'code']:
                    rows = self.groups['train'][domain]
                    if index < len(rows) and rows[index]['id'] not in self.anchors:
                        extra.append(rows[index])
            self.status('expanding-diagnostic-collection', checked_blocks=len(selected),
                        required_blocks=self.cfg['diagnostic_blocks'])
            for row in extra:
                if len(selected) >= self.cfg['diagnostic_blocks'] or \
                        len(training_rows) >= self.cfg['maximum_diagnostic_training_prompts']:
                    break
                _, edits = self.collect(row, checked=True)
                selected.extend(edits); training_rows.append(row)
        common.write_json(self.results/'initial-collection-summary.json', dict(counters=dict(self.counters),
            selected_blocks=len(selected), required=self.cfg['diagnostic_blocks']))
        lr, reason = self.fitting(selected, monitor, training_rows)
        if lr is None:
            self.status('stopped-diagnostic', stop_reason=reason,
                        note='Larger collection and training skipped because the diagnostic did not pass.')
            return
        # Begin full pilot from the original target; controls choose only the LR.
        self.restore(self.initial); self.step = 0; self.table = {}
        self.status('collecting-pilot', selected_learning_rate=lr)
        for domain in self.domains:
            for row in self.groups['train'][domain][self.cfg['initial_prompts_per_domain']:]:
                if row['id'] in self.anchors:
                    continue
                _, edits = self.collect(row, checked=True)
                selected.extend(edits); training_rows.append(row)
        optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=0)
        replay = selected
        stale = 0
        for self.cycle in range(1, self.cfg['maximum_cycles']+1):
            self.check_time()
            selected = sorted(replay, key=lambda b: b['plan']['score'], reverse=True)[:self.cfg['maximum_selected_blocks']]
            self.table, selected, _ = teacher_table(selected)
            saved = self.weights(); optimizer_saved = copy.deepcopy(optimizer.state_dict())
            rng_saved = self.rng.getstate(); step_saved = self.step
            accepted = False
            for attempt in range(self.cfg['rollback_retries']+1):
                self.restore(saved); optimizer.load_state_dict(optimizer_saved)
                self.rng.setstate(rng_saved); self.step = step_saved
                for group in optimizer.param_groups:
                    group['lr'] = lr/(2**attempt)
                self.update(selected, training_rows, 'project', self.cfg['cycle_steps'], optimizer,
                            f'cycle-{self.cycle}-attempt-{attempt}')
                measured = self.measure(monitor, self.groups['monitor'])
                self.append('monitor', dict(cycle=self.cycle, attempt=attempt, metrics=measured), directory=self.results)
                if measured['meets_measured_drift_budgets']:
                    lr = optimizer.param_groups[0]['lr']; accepted = True
                    break
            if not accepted:
                self.restore(saved); optimizer.load_state_dict(optimizer_saved)
                self.rng.setstate(rng_saved); self.step = step_saved
                self.status('stopped-constraints', stop_reason='drift-budget-failed-after-rollbacks')
                return
            validation = self.measure(fixed, self.groups['validation'])
            quality = self.development_quality()
            regressions = [ident for ident, check in quality.items()
                           if base_quality[ident]['passed'] and not check['passed']]
            validation['development_quality'] = quality
            validation['correct_to_incorrect_regressions'] = regressions
            path = self.save(f'cycle-{self.cycle:02d}', validation, optimizer)
            improved = not regressions and validation['meets_measured_drift_budgets'] and validation['mean_accepted_draft_tokens'] > best_score
            if improved:
                self.best, best_score = path, validation['mean_accepted_draft_tokens']
                atomic_json(self.output/'best-checkpoint.json', dict(path=path, validation=validation, step=self.step,
                    reason='Higher fixed-block development acceptance within measured drift limits. Task quality pending.'))
            stale = 0 if improved else stale+1
            self.status('cycle-complete', validation=validation, stale_cycles=stale)
            if regressions:
                self.restore(saved); optimizer.load_state_dict(optimizer_saved)
                self.step = step_saved; self.rng.setstate(rng_saved)
                self.status('stopped-quality-regression', stop_reason='development-correct-to-incorrect-regression',
                            regressed_prompt_ids=regressions)
                return
            if stale >= self.cfg['stop_patience_cycles']:
                self.status('stopped-no-improvement', stop_reason='two-cycles-without-development-improvement')
                return
            fresh = []
            for domain in self.domains:
                rows = self.groups['train'][domain]
                for row in self.rng.sample(rows, min(len(rows), self.cfg['refresh_prompts_per_domain'])):
                    _, edits = self.collect(row, checked=True)
                    fresh.extend(edits)
            # Recheck old blocks at the exact stored prefixes under the current target.
            replay_kept = []
            for block in self.rng.sample(replay, min(len(replay), self.cfg['maximum_selected_blocks'])):
                tokens, positions = self.block_inputs(block)
                with torch.no_grad():
                    ref, current = self.reference(tokens, positions), self.current(tokens, positions)
                plan = select_prefix(ref, current, torch.tensor(block['proposal_ids'], device='cuda'),
                    margin=self.cfg['margin'], cost_cap=self.cfg['local_cost_cap'],
                    cost_weight=self.cfg['selection_cost_weight'], min_gain=self.cfg['minimum_prefix_gain'])
                if plan:
                    refreshed = dict(block, plan=plan)
                    if self.check_candidate(self.rows[block['prompt_id']], refreshed):
                        replay_kept.append(refreshed)
            half = self.cfg['maximum_selected_blocks']//2
            replay = sorted(fresh, key=lambda b: b['plan']['score'], reverse=True)[:half] + \
                     sorted(replay_kept, key=lambda b: b['plan']['score'], reverse=True)[:half]
            self.append('refresh-summary', dict(cycle=self.cycle, fresh_blocks=len(fresh),
                replay_blocks=len(replay_kept), selected_mix_blocks=len(replay)), directory=self.results)
            if len(replay) < self.cfg['diagnostic_blocks']:
                self.status('stopped-no-candidates', stop_reason='insufficient-fresh-and-rechecked-replay-blocks')
                return
        self.status('training-complete', stop_reason='cycle-limit')

    def smoke(self):
        """One disposable model update; synthetic label is never promoted to training."""
        blocks = defaultdict(list)
        for domain in self.domains:
            collected, _ = self.collect(self.groups['train'][domain][0])
            blocks[domain].extend(collected)
        selected = []
        for rows in blocks.values():
            for block in rows:
                tokens, positions = self.block_inputs(block)
                with torch.no_grad():
                    reference = self.reference(tokens, positions)
                    ids = torch.tensor(block['proposal_ids'], device='cuda')
                    plan = select_prefix(reference, reference, ids, margin=self.cfg['margin'],
                        cost_cap=100, cost_weight=0, min_gain=1, one_edit=False)
                if plan:
                    block['plan'] = plan; selected.append(block)
                    break
        if not selected:
            raise RuntimeError('GPU smoke collected no rejection block; no update was tested')
        optimizer = torch.optim.AdamW(self.params, lr=1e-5, weight_decay=0)
        self.update(selected[:1], [self.groups['train'][d][0] for d in self.domains],
                    'project', 1, optimizer, 'smoke-synthetic-unchecked-disposable')
        if not all(torch.isfinite(p).all() for p in self.params):
            raise RuntimeError('GPU smoke produced nonfinite adapter parameters')
        self.status('smoke-passed', note='Disposable unchecked labels verify GPU plumbing only; no model result.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--deadline-unix', required=True, type=float)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    trainer = None
    try:
        cfg = json.loads(Path(args.config).read_text())
        if args.smoke:
            cfg.pop('bootstrap_from_run', None)
            cfg.update(run_name=cfg['run_name']+'-smoke', pilot_prompts={d:1 for d in MDPD.domains},
                       validation_prompts_per_domain=1, monitor_prompts_per_domain=1,
                       rollout_max_new_tokens=32, max_blocks_per_prompt=4, gradient_accumulation=1)
        trainer = MDPD(cfg, args.deadline_unix)
        trainer.smoke() if args.smoke else trainer.run()
    except Deadline:
        if trainer:
            trainer.status('stopped-deadline', stop_reason='training-time-budget')
    except BaseException as error:
        if trainer:
            trainer.status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
