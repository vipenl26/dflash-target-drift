"""Sequence-level drift (SLD): distill checked drafter-led trajectories into the target.

Each selected trajectory came from relaxed verification or sampling, passed a
completed-answer check, and has more tokens per decoder round than the greedy
trajectory under the current target. Two objectives are available.

* sft: supervised cross-entropy on every response token of the selected
  trajectories, plus a dual-controlled forward KL on general-language anchors
  from the original target. With --no-anchor the loss is the cross-entropy
  alone; --general-ce N adds N original-target general rollouts as plain
  cross-entropy examples instead (simple drift, 24 October 2026).
* pref: a token-level preference objective on the deviating decisions only.
  A deviating decision is a response position where the original target's
  argmax (the rejected token) differs from the trajectory token (the chosen
  token). The loss is -log sigmoid(beta * [(log p(c) - log p_ref(c)) -
  (log p(r) - log p_ref(r))]). Every other response position carries a
  full-vocabulary forward KL anchor to the original target, so the trajectory
  holds the model in place where no change is wanted. The general-language
  anchors stay as in sft.
* flip: flip and protect (25 October 2026). Cross-entropy on the trajectory
  token at the deviating positions whose original gap is at most
  --flip-max-gap nats, plus --traj-anchor-weight times the full-vocabulary
  forward KL from the original target on every non-deviating position.
  Deviating positions with a larger gap get no loss. With --general-ce the
  general rollouts have no deviating positions, so they carry only the KL.
  Use it with --no-anchor: no general KL anchor and no dual controller.

LoRA scopes: narrow (layers 34/35, feature-invariant), mid (layers 26-35),
attn (attention projections in all layers), wide (all linear layers).
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import common
import levers
import levers_train as T

PRESETS = dict(wide='sld_wide_lora', mid='sld_mid_lora', attn='sld_attn_lora', narrow64='sld_narrow64_lora')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--run-name', required=True)
    p.add_argument('--selected', nargs='+', required=True, help='selected.jsonl files from sld_collect')
    p.add_argument('--init-adapter')
    p.add_argument('--lora-preset', choices=['narrow', 'narrow64', 'mid', 'attn', 'wide'], default='narrow',
                   help='narrow: layers 34/35 (feature-invariant); mid: layers 26-35; attn: q/k/v/o in all layers; wide: all linear layers')
    p.add_argument('--objective', choices=['sft', 'pref', 'flip'], default='sft')
    p.add_argument('--pref-beta', type=float)
    p.add_argument('--traj-anchor-weight', type=float, help='Weight of the KL anchor on non-deviating trajectory positions')
    p.add_argument('--dev-ce-weight', type=float, help='Extra cross-entropy weight on the chosen token at deviating positions')
    p.add_argument('--flip-max-gap', type=float, help='flip: learn only deviating positions with an original gap at most this many nats')
    p.add_argument('--epochs', type=int, help='Override epochs_per_round')
    p.add_argument('--lr', type=float, help='Override learning_rate')
    p.add_argument('--skip-baseline-eval', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--no-anchor', action='store_true',
                   help='Plain cross-entropy only: no general-language KL anchor and no dual controller')
    p.add_argument('--general-ce', type=int, default=0,
                   help='Add this many original-target general rollouts as plain cross-entropy examples (subject coverage without a KL term)')
    p.add_argument('--dry-run', action='store_true', help='Print the data mix and the step count, then exit before loading the model')
    p.add_argument('--full-layers', type=int, nargs='+',
                   help='Train every weight of these decoder layers instead of a LoRA (FP32 master copies, AdamW); needs an exclusive GPU')
    a = p.parse_args()
    full = json.loads((common.ROOT / a.config).read_text())
    cfg = dict(full['sld'])
    if a.lora_preset in PRESETS:
        cfg['lora'] = dict(full[PRESETS[a.lora_preset]])
    if a.epochs:
        cfg['epochs_per_round'] = a.epochs
    if a.lr:
        cfg['learning_rate'] = a.lr
    pref = dict(full.get('sld_pref', {}))
    pref_beta = a.pref_beta if a.pref_beta is not None else pref.get('beta', 1.0)
    anchor_w = a.traj_anchor_weight if a.traj_anchor_weight is not None else pref.get('trajectory_anchor_weight', 1.0)
    dev_ce_w = a.dev_ce_weight if a.dev_ce_weight is not None else pref.get('deviating_ce_weight', 0.0)
    flip = dict(full.get('sld_flip', {}))
    flip_gap = a.flip_max_gap if a.flip_max_gap is not None else flip.get('max_gap')
    if a.objective == 'flip':
        anchor_w = a.traj_anchor_weight if a.traj_anchor_weight is not None else flip.get('trajectory_anchor_weight', 1.0)
        if not a.no_anchor:
            p.error('--objective flip needs --no-anchor (its protection is the trajectory KL, not the general anchor)')
    name = a.run_name
    if a.smoke:
        cfg.update(epochs_per_round=1, gradient_accumulation=1, eval_decode_prompts_per_domain=1, eval_max_new_tokens=48)
    out_models = common.MODELS / 'target-drift' / 'levers-v1' / name
    out_results = common.ROOT / 'results' / 'levers-v1' / name
    # A finished run (best-checkpoint.json written) is never overwritten. An unfinished run, for example one
    # the shared-GPU watchdog killed, may restart: its partial training log is kept under a new name.
    restart = False
    if out_models.exists() and not a.smoke:
        if (out_models / 'best-checkpoint.json').exists() or (out_models / 'adapter').exists():
            raise SystemExit(f'Refusing to overwrite {out_models}')
        restart = True
    status_path = common.ROOT / 'artifacts' / f'levers-v1-{name}-status.json'
    rng = random.Random(full['seed'])
    torch.manual_seed(full['seed'])
    table = T.load_prompt_table(full['source_run'])
    for path in a.selected:
        extra = (common.ROOT / path).parent / 'extra-prompts.jsonl'
        if extra.exists():
            for line in extra.read_text().splitlines():
                r = json.loads(line)
                table.setdefault(r['id'], r)
    selected = []
    for path in a.selected:
        for line in (common.ROOT / path).read_text().splitlines():
            s = json.loads(line)
            if s['domain'] == 'general' or (not s.get('chosen_correct') and not a.smoke):
                continue
            row = table[s['prompt_id']]
            if len(row['input_ids']) + len(s['output_ids']) > cfg['max_context_tokens']:
                continue
            selected.append(dict(prompt_id=s['prompt_id'], domain=s['domain'], input_ids=row['input_ids'],
                                 output_ids=s['output_ids'], reason=s['reason']))
    if a.smoke:
        selected = selected[:4]
    if not selected:
        raise SystemExit('No selected trajectories')
    anchors = [r for r in T.load_rollouts(full['source_run'], ('train',), 0, ('general',))
               if len(r['input_ids']) + len(r['output_ids']) <= cfg['max_context_tokens']]
    if a.general_ce:
        extra_general = rng.sample(anchors, min(a.general_ce, len(anchors)))
        selected.extend(dict(prompt_id=r['prompt_id'], domain='general', input_ids=r['input_ids'],
                             output_ids=r['output_ids'], reason='general-greedy') for r in extra_general)
    counts = defaultdict(int)
    for s in selected:
        counts[(s['domain'], s['reason'])] += 1
    if a.dry_run:
        steps = max(1, cfg['epochs_per_round'] * len(selected) // cfg['gradient_accumulation'])
        print(json.dumps(dict(selected=len(selected), counts={f'{d}:{r}': c for (d, r), c in counts.items()},
                              tokens=sum(len(s['output_ids']) for s in selected), anchors=len(anchors),
                              optimizer_steps=steps, no_anchor=a.no_anchor, lora_preset=a.lora_preset, lora=cfg['lora'],
                              objective=a.objective, full_layers=a.full_layers, flip=dict(max_gap=flip_gap, trajectory_anchor_weight=anchor_w) if a.objective == 'flip' else None)))
        return
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)
    levers.apply_memory_cap()
    target, tok = common.load_target()
    if a.full_layers:
        if a.init_adapter:
            p.error('--full-layers cannot start from an adapter')
        cfg['lora'] = None
        model, params, names = T.make_full_layers(target, a.full_layers)
        # The model stays BF16; AdamW updates FP32 master copies (BF16 rounds small updates away).
        masters = [q.detach().float().clone() for q in params]
    else:
        model, params, names = T.make_trainable(target, cfg['lora'], a.init_adapter)
        masters = None
    draft = levers.load_draft()
    meta = levers.draft_meta(draft)
    eos = target.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    evaluator = T.Evaluator(full['source_run'], draft, tok, meta, eos_ids, 0,
                            cfg['eval_decode_prompts_per_domain'], cfg['eval_max_new_tokens'], full['seed'])
    steps = max(1, cfg['epochs_per_round'] * len(selected) // cfg['gradient_accumulation'])
    common.write_json(out_models / 'run-config.json', dict(config=cfg, lora_preset=None if a.full_layers else a.lora_preset,
        full_layers=a.full_layers, objective=a.objective,
        pref=dict(beta=pref_beta, trajectory_anchor_weight=anchor_w, deviating_ce_weight=dev_ce_w) if a.objective == 'pref' else None,
        flip=dict(max_gap=flip_gap, trajectory_anchor_weight=anchor_w) if a.objective == 'flip' else None,
        seed=full['seed'], trainable_names=names, no_anchor=a.no_anchor, general_ce=a.general_ce,
        trainable_parameters=sum(p.numel() for p in params), init_adapter=a.init_adapter, selected_files=a.selected,
        selected=len(selected), selected_counts={f'{d}:{r}': c for (d, r), c in counts.items()}, anchors=len(anchors),
        optimizer_steps=steps, target_source=common.model_source('Qwen3-4B'), draft_source=common.model_source('Qwen3-4B-DFlash-b16')))
    optimizer = torch.optim.AdamW(masters or params, lr=cfg['learning_rate'], weight_decay=0.0, betas=(0.9, 0.99))
    dual = T.DualKL(cfg['kl_budget'], cfg['kl_initial_multiplier'], cfg['kl_dual_lr'], cfg['kl_multiplier_max'])
    log_path = out_results / 'training-log.jsonl'
    if restart and log_path.exists():
        log_path.rename(out_results / f"training-log.incomplete-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.jsonl")
    log = log_path.open('w')
    started = time.time()
    step = 0

    def status(stage, **fields):
        rec = dict(stage=stage, run_name=name, step=step, steps=steps, elapsed_seconds=time.time() - started,
                   updated_utc=T.now(), multiplier=dual.value, **fields)
        common.write_json(status_path, rec)
        print(json.dumps(rec), flush=True)

    if a.skip_baseline_eval and a.init_adapter is None:
        shared = common.ROOT / 'results' / 'levers-v1' / 'sld-v1-r1' / 'eval-step-0.json'
        baseline = json.loads(shared.read_text()) if shared.exists() else evaluator.run(model, 'step-0')
    else:
        baseline = evaluator.run(model, 'step-0')
    common.write_json(out_results / 'eval-step-0.json', baseline)
    status('baseline-evaluated', eval={k: v for k, v in baseline.items() if k != 'details'})
    model.train()
    order, anchor_order = [], []
    acc = cfg['gradient_accumulation']
    for step in range(1, steps + 1):
        for g in optimizer.param_groups:
            g['lr'] = T.lr_at(step - 1, steps, cfg['learning_rate'], cfg['warmup_steps'])
        optimizer.zero_grad(set_to_none=True)
        if masters:
            for q in params:
                q.grad = None
        metrics = defaultdict(float)
        for micro in range(acc):
            if not order:
                order = list(range(len(selected))); rng.shuffle(order)
            if not anchor_order:
                anchor_order = list(range(len(anchors))); rng.shuffle(anchor_order)
            ex = selected[order.pop()]
            ids = torch.tensor([ex['input_ids'] + ex['output_ids']], device='cuda')
            n = len(ex['input_ids'])
            if a.objective in ('pref', 'flip'):
                pref_l, ce_dev, traj_kl, st = T.pref_loss_chunked(model, ids, n, beta=pref_beta,
                                                                  max_gap=flip_gap if a.objective == 'flip' else None)
                if a.objective == 'flip':
                    main = ce_dev + anchor_w * traj_kl
                else:
                    main = pref_l + dev_ce_w * ce_dev + anchor_w * traj_kl
                metrics['learn_frac'] += st['learned'] / max(st['positions'], 1) / acc
                metrics['pref'] += float(pref_l) / acc
                metrics['ce_dev'] += float(ce_dev) / acc
                metrics['traj_kl'] += float(traj_kl) / acc
                metrics['flip_rate'] += st['flip_rate'] / acc
                metrics['dev_frac'] += st['deviating'] / max(st['positions'], 1) / acc
                metrics['mean_margin'] += st['mean_margin'] / acc
            else:
                main, match_rate = T.sft_loss_chunked(model, ids, n)
                metrics['sft'] += float(main) / acc
                metrics['token_match'] += match_rate / acc
            if a.no_anchor:
                loss = main / acc
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                loss.backward()
                del loss, main
                continue
            an = anchors[anchor_order.pop()]
            aids = torch.tensor([an['input_ids'] + an['output_ids']], device='cuda')
            keep = T.kl_positions(len(an['input_ids']), aids.shape[1], cfg['anchor_kl_positions'], rng)
            ref = T.reference_logits(model, aids, keep)
            cur = model(aids, use_cache=False, logits_to_keep=keep).logits[0]
            kl = levers.kl_rows(ref, cur).mean()
            loss = (main + dual.value * kl) / acc
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            metrics['kl'] += float(kl) / acc
            del cur, ref, loss, main, kl
        norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm']))
        if masters:
            for m, q in zip(masters, params):
                m.grad = q.grad.float()
        optimizer.step()
        if masters:
            with torch.no_grad():
                for m, q in zip(masters, params):
                    q.copy_(m)
        if not a.no_anchor:
            dual.step(metrics['kl'])
        rec = dict(step=step, lr=optimizer.param_groups[0]['lr'], grad_norm=norm, multiplier=dual.value,
                   peak_gib=torch.cuda.max_memory_allocated() / 1024 ** 3, **metrics)
        log.write(json.dumps(rec) + '\n'); log.flush()
        if step % 10 == 0 or step == 1:
            print(json.dumps(rec), flush=True)
    result = evaluator.run(model, f'step-{steps}')
    common.write_json(out_results / f'eval-step-{steps}.json', result)
    ckpt = out_models / 'adapter'
    record = dict(step=steps, metrics=rec, eval={k: v for k, v in result.items() if k != 'details'})
    if a.full_layers:
        common.save_full_layers(model, ckpt, record)
    else:
        T.save_adapter(model, ckpt, record)
    common.write_json(out_models / 'best-checkpoint.json', dict(best=dict(step=steps, path=str(ckpt),
        score=result['all']['decode_tokens_per_round'], kl=metrics['kl']), baseline=baseline['all'],
        final={k: v for k, v in result.items() if k != 'details'}))
    status('complete', final={k: v for k, v in result.items() if k != 'details'}, adapter=str(ckpt))


if __name__ == '__main__':
    main()
