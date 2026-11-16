"""Feature-side drift (FSD): teach the target to talk to the frozen drafter.

Loss per sequence = position-decayed cross-entropy of the frozen drafter's block
proposals against the target's own greedy tokens, with gradients flowing through
the drafter into the target's tapped hidden states, plus a dual-controlled
forward KL that keeps the target's own next-token distribution near the
original. LoRA sits in layers 0-33 only, so the drafter input can change while
layers 34/35 and the head stay frozen.
"""
import argparse
import json
import random
import time
from collections import defaultdict

import torch

import common
import levers
import levers_train as T


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--run-name')
    p.add_argument('--steps', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--kl-budget', type=float)
    p.add_argument('--kl-multiplier', type=float, help='Initial multiplier; with --fixed-kl it stays constant')
    p.add_argument('--fixed-kl', action='store_true', help='Disable the dual controller and keep the multiplier fixed')
    p.add_argument('--smoke', action='store_true', help='Two steps, tiny evaluation, disposable output')
    p.add_argument('--draft', help='Trained drafter directory (co-align stages); default: the pinned drafter')
    p.add_argument('--init-adapter', help='Continue from this target adapter (co-align stage 4)')
    a = p.parse_args()
    full = json.loads((common.ROOT / a.config).read_text())
    cfg = dict(full['fsd'])
    if a.lr:
        cfg['learning_rate'] = a.lr
    if a.kl_budget:
        cfg['kl_budget'] = a.kl_budget
    if a.kl_multiplier:
        cfg['kl_initial_multiplier'] = a.kl_multiplier
    if a.fixed_kl:
        cfg['kl_dual_lr'] = 0.0
    name = a.run_name or cfg['run_name']
    if a.smoke:
        name += '-smoke'
        cfg.update(optimizer_steps=2, eval_interval=2, eval_replay_prompts_per_domain=1,
                   eval_decode_prompts_per_domain=1, eval_max_new_tokens=48, gradient_accumulation=1)
    if a.steps:
        cfg['optimizer_steps'] = a.steps
    exp = full.get('experiment_id', 'levers-v1')
    out_models = common.MODELS / 'target-drift' / exp / name
    out_results = common.ROOT / 'results' / exp / name
    if out_models.exists() and not a.smoke:
        raise SystemExit(f'Refusing to overwrite {out_models}')
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)
    status_path = common.ROOT / 'artifacts' / f'{exp}-{name}-status.json'
    rng = random.Random(full['seed'])
    torch.manual_seed(full['seed'])

    levers.apply_memory_cap()
    target, tok = common.load_target()
    model, params, names = T.make_trainable(target, cfg['lora'], init_adapter=a.init_adapter)
    base = levers.base_of(model)
    draft = levers.load_draft(a.draft)
    meta = levers.draft_meta(draft)
    assert max(cfg['lora']['layers_to_transform']) <= max(meta['taps']), 'FSD adapters must feed a drafter tap'
    eos = target.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    data = [r for r in T.load_rollouts(full['source_run'], ('train',), 0)
            if len(r['input_ids']) + len(r['output_ids']) <= cfg['max_context_tokens'] and len(r['output_ids']) >= 8]
    if a.smoke:
        # Exercise peak memory: the longest admissible sequences first.
        data = sorted(data, key=lambda r: -(len(r['input_ids']) + len(r['output_ids'])))[:cfg['optimizer_steps']]
    evaluator = T.Evaluator(full['source_run'], draft, tok, meta, eos_ids, cfg['eval_replay_prompts_per_domain'],
                            cfg['eval_decode_prompts_per_domain'], cfg['eval_max_new_tokens'], full['seed'])
    common.write_json(out_models / 'run-config.json', dict(config=cfg, seed=full['seed'], trainable_names=names,
        trainable_parameters=sum(p.numel() for p in params), feature_taps=meta['taps'], training_sequences=len(data),
        draft=str(a.draft) if a.draft else None, init_adapter=a.init_adapter,
        target_source=common.model_source('Qwen3-4B'), draft_source=common.model_source('Qwen3-4B-DFlash-b16')))
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=0.0, betas=(0.9, 0.99))
    dual = T.DualKL(cfg['kl_budget'], cfg['kl_initial_multiplier'], cfg['kl_dual_lr'], cfg['kl_multiplier_max'])
    log = (out_results / 'training-log.jsonl').open('a')
    evals = []
    started = time.time()

    def status(stage, **fields):
        rec = dict(stage=stage, run_name=name, step=step, elapsed_seconds=time.time() - started,
                   updated_utc=T.now(), multiplier=dual.value, **fields)
        common.write_json(status_path, rec)
        print(json.dumps(rec), flush=True)

    step = 0
    baseline = evaluator.run(model, 'step-0')
    evals.append(dict(step=0, **baseline))
    common.write_json(out_results / 'eval-step-0.json', baseline)
    status('baseline-evaluated', eval={k: v for k, v in baseline.items() if k != 'details'})
    model.train()
    order = []
    best = dict(step=0, score=baseline['all']['decode_tokens_per_round'], path=None, kl=0.0)
    for step in range(1, cfg['optimizer_steps'] + 1):
        for g in optimizer.param_groups:
            g['lr'] = T.lr_at(step - 1, cfg['optimizer_steps'], cfg['learning_rate'], cfg['warmup_steps'])
        optimizer.zero_grad(set_to_none=True)
        metrics = defaultdict(float)
        for micro in range(cfg['gradient_accumulation']):
            if not order:
                order = list(range(len(data)))
                rng.shuffle(order)
            ex = data[order.pop()]
            ids = torch.tensor([ex['input_ids'] + ex['output_ids']], device='cuda')
            n, L = len(ex['input_ids']), ids.shape[1]
            starts = levers.block_starts(n, L, meta['block'], rng.randrange(meta['block']))
            if not starts:
                continue
            if len(starts) > cfg['blocks_per_sequence']:
                starts = sorted(rng.sample(starts, cfg['blocks_per_sequence']))
            keep = T.kl_positions(n, L, cfg['kl_positions'], rng)
            ref = T.reference_logits(model, ids, keep)
            out = model(ids, output_hidden_states=True, logits_to_keep=keep, use_cache=False)
            feats = levers.features_from_hidden(out.hidden_states, meta['taps'])
            logits = levers.draft_blocks(draft, base.lm_head, base.model.embed_tokens, feats, ids, starts, meta['block'], meta['mask'])
            labels = levers.block_labels(ids, starts, meta['block'])
            acc_loss, ce, valid = levers.decayed_block_loss(logits, labels, cfg['decay'])
            kl = levers.kl_rows(ref, out.logits[0]).mean()
            loss = (acc_loss + dual.value * kl) / cfg['gradient_accumulation']
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            with torch.no_grad():
                match = logits.argmax(-1).eq(labels) & valid.bool()
                proxy = match.long().cumprod(1).sum(1).float().mean()
            metrics['acc_loss'] += float(acc_loss) / cfg['gradient_accumulation']
            metrics['kl'] += float(kl) / cfg['gradient_accumulation']
            metrics['accepted_proxy'] += float(proxy) / cfg['gradient_accumulation']
            metrics['first_position_match'] += float(match[:, 0].float().mean()) / cfg['gradient_accumulation']
            del out, feats, logits, ref, loss, acc_loss, kl
        norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm']))
        optimizer.step()
        dual.step(metrics['kl'])
        rec = dict(step=step, lr=optimizer.param_groups[0]['lr'], grad_norm=norm, multiplier=dual.value,
                   peak_gib=torch.cuda.max_memory_allocated() / 1024 ** 3, **metrics)
        log.write(json.dumps(rec) + '\n'); log.flush()
        if step % 10 == 0 or step == 1:
            print(json.dumps(rec), flush=True)
        if step % cfg['eval_interval'] == 0 or step == cfg['optimizer_steps']:
            result = evaluator.run(model, f'step-{step}')
            result['train_kl_recent'] = metrics['kl']
            evals.append(dict(step=step, **result))
            common.write_json(out_results / f'eval-step-{step}.json', result)
            ckpt = out_models / f'checkpoint-{step:06d}'
            T.save_adapter(model, ckpt, dict(step=step, metrics=rec, eval={k: v for k, v in result.items() if k != 'details'}))
            score = result['all']['decode_tokens_per_round']
            if score > best['score'] and metrics['kl'] <= 2 * cfg['kl_budget']:
                best = dict(step=step, score=score, path=str(ckpt), kl=metrics['kl'])
            common.write_json(out_models / 'best-checkpoint.json', dict(best=best, baseline=baseline['all'],
                                                                     evals=[{k: v for k, v in e.items() if k != 'details'} for e in evals]))
            status('evaluated', eval={k: v for k, v in result.items() if k != 'details'}, best=best)
    status('complete', best=best)
    common.write_json(out_results / 'summary.json', dict(best=best, baseline=baseline['all'],
                                                         evals=[{k: v for k, v in e.items() if k != 'details'} for e in evals],
                                                         config=cfg, elapsed_seconds=time.time() - started))


if __name__ == '__main__':
    main()
