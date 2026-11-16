"""Stages 1 and 3 of co-align-v1: train the DFlash drafter against a fixed target.

Loss per sequence = cross-entropy of the drafter's block proposals against the
target's own greedy tokens (`levers.decayed_block_loss`, or the AUF support that
keeps only positions up to the drafter's first argmax error). Target features
come from a no-grad forward of the frozen target each step; with --adapter the
target carries a LoRA (stage 3), so the features are the adapted ones.

Trainable: LoRA on the five drafter layers plus the full `fc` projection
(default), or every drafter parameter with --full. Checkpoints are merged full
drafters in the pinned remote-code layout, loadable by `levers.load_draft(path)`
and by the official evaluator.

Relaxed-rule options (overnight 2026-10-29, Q3; all off by default):

* --auf-cut relaxed (needs --support auf): the AUF support stops at the first
  mismatch that the vd-v1 delta rule cannot admit, not at the first mismatch.
  The walk is admission.walk_block without judge and without ledger, applied to
  teacher-forced block positions: a mismatch (drafter argmax != label) is
  admissible when the target's log-probability gap of the drafter's argmax
  (target top-1 minus that token, nats) is at most --relax-gap, fewer than
  --relax-max-admit admissions came before it in the block, and at least
  --relax-k-min matching positions follow it. Labels stay the --labels labels.
  The target log-probabilities come from the same no-grad target forward that
  gives the drafter features (target lm_head on the last hidden state).
  Simplifications against the decoder: the target is conditioned on the label
  prefix (in decoding, on the admitted draft token); the per-request ledger is
  not modelled.
* --relax-set-loss-weight W: add W x (-log of the drafter's total probability
  over the tokens within --relax-gap nats of the target top-1) at each admitted
  mismatch, over the same denominator as the CE (the support size).
* --experiment-id: output folder name instead of the config experiment_id.
* --eval-interval: override the config evaluation (and checkpoint) interval.

Label source (drafter-rollouts-v1, 2026-11-12):

* --labels text (default): the label of block row (b, j) is the text token
  ids[starts[b] + j + 1]. Old runs used this mode. It is correct only when the
  text is target greedy text.
* --labels target-argmax: the label of a valid row is the target's top-1 token
  after the real text prefix, at the same position as target_block_logp
  (position starts[b] + j). Use this mode for text that is not target greedy
  (target sampled, drafter-led, drafter free-run). The drafter inputs (anchor
  token, context features) stay the text tokens. Rows that are padding in
  text mode stay ignore_index. The target lm_head runs only on the block rows,
  from the same no-grad target forward. With --auf-cut relaxed, the label is
  the top-1 of the same log-probabilities that give the gap, so the gap of the
  label is 0. Each training-log step has label_mismatch: the fraction of valid
  rows where the text token is not the target top-1 (about 0 for greedy text).
  The label mode is in the config, run-config.json, the checkpoint training
  records, the status file and summary.json. The dev replay check
  (levers_train.Evaluator) still compares against the text.
"""
import argparse
import copy
import json
import random
import shutil
import time
from collections import defaultdict

import torch
from peft import LoraConfig, get_peft_model

import common
import levers
import levers_train as T

DRAFTER_FILES = ('dflash.py', 'modeling_dflash.py', 'utils.py', 'README.md')


def auf_block_loss(logits, labels, ignore_index=-100):
    """Uniform CE over the support up to and including the drafter's first argmax error (Spec-AUF)."""
    n_blocks, width, vocab = logits.shape
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab).float(), labels.reshape(-1), reduction='none',
                                           ignore_index=ignore_index).view(n_blocks, width)
    valid = labels.ne(ignore_index).float()
    with torch.no_grad():
        match = logits.argmax(-1).eq(labels).float() * valid
        before = torch.cat([torch.ones(n_blocks, 1, device=logits.device), match[:, :-1]], dim=1).cumprod(1)
    weight = before * valid
    return (ce * weight).sum() / weight.sum().clamp_min(1.0), ce.detach(), valid


def relaxed_walk(match, gap, valid, max_gap=4.0, max_admit=2, k_min=1):
    """The vd-v1 admission walk (admission.walk_block, no judge, no ledger) on teacher-forced block positions.

    ``match`` (B, W) bool: the drafter's argmax equals the label. ``gap`` (B, W) float: target top-1
    log-probability minus the target log-probability of the drafter's argmax, in nats. ``valid`` (B, W) bool:
    a prefix of each row. A mismatch at i is admissible when gap <= max_gap, fewer than ``max_admit``
    admissions came before it in its block, and at least ``k_min`` matching valid positions follow it
    (omega). The walk stops at the first mismatch that is not admissible.

    Returns (keep, admitted), both (B, W) bool: ``keep`` is the support, the positions up to and including
    the stop position (every valid position when the walk does not stop); ``admitted`` marks the admitted
    mismatches. ``max_admit=0`` gives the plain AUF support (up to and including the first mismatch).
    """
    n_blocks, width = match.shape
    device = match.device
    m = match & valid
    run = torch.zeros(n_blocks, width + 1, dtype=torch.long, device=device)  # run[:, i]: matches from i on
    for i in range(width - 1, -1, -1):
        run[:, i] = m[:, i].long() * (run[:, i + 1] + 1)
    alive = torch.ones(n_blocks, dtype=torch.bool, device=device)
    count = torch.zeros(n_blocks, dtype=torch.long, device=device)
    keep = torch.zeros(n_blocks, width, dtype=torch.bool, device=device)
    admitted = torch.zeros(n_blocks, width, dtype=torch.bool, device=device)
    for i in range(width):
        v = valid[:, i]
        keep[:, i] = alive & v
        can = v & ~m[:, i] & (gap[:, i] <= max_gap) & (count < max_admit) & (run[:, i + 1] >= k_min)
        admitted[:, i] = alive & can
        count += admitted[:, i].long()
        alive = alive & v & (m[:, i] | can)
    return keep, admitted


LABEL_MODES = ('text', 'target-argmax')


def block_rows_hidden(last_hidden, starts, width):
    """Target last hidden states (B, width, H) at the block rows: row (b, j) is position starts[b] + j.
    Rows past the sequence end repeat the last position; their labels are padding."""
    length = last_hidden.shape[1]
    pos = torch.as_tensor(starts, device=last_hidden.device, dtype=torch.long)[:, None] + \
        torch.arange(width, device=last_hidden.device)[None]
    return last_hidden[0, pos.clamp_max(length - 1)]


def target_block_logp(last_hidden, lm_head, starts, width):
    """Target log-probabilities (float32) for the block labels: row (b, j) is the target's next-token
    distribution after position starts[b] + j, the prediction of label ids[starts[b] + j + 1]
    (levers.block_labels). Rows past the sequence end repeat the last position; their labels are padding."""
    return lm_head(block_rows_hidden(last_hidden, starts, width)).float().log_softmax(-1)


def target_block_argmax(last_hidden, lm_head, starts, width):
    """Target top-1 token ids (B, width) at the block rows, same rows as target_block_logp.

    The lm_head runs only on the block rows. The argmax runs on the lm_head output dtype (no float32 copy)."""
    return lm_head(block_rows_hidden(last_hidden, starts, width)).argmax(-1)


def select_labels(text_labels, target_ids, mode, ignore_index=-100):
    """Block labels for --labels ``mode``.

    ``text``: the text labels, unchanged (``target_ids`` is not used). ``target-argmax``: each valid text
    label (not ``ignore_index``) becomes the target top-1 id of the same row; ``ignore_index`` stays."""
    if mode == 'text':
        return text_labels
    if mode != 'target-argmax':
        raise ValueError(f'unknown label mode {mode!r}')
    if target_ids.shape != text_labels.shape:
        raise ValueError(f'shape mismatch: labels {tuple(text_labels.shape)}, target ids {tuple(target_ids.shape)}')
    valid = text_labels.ne(ignore_index)
    return torch.where(valid, target_ids.to(text_labels.dtype), text_labels)


def label_mismatch(text_labels, target_ids, ignore_index=-100):
    """(mismatch count, valid count) over the valid rows: the text token is not the target top-1."""
    valid = text_labels.ne(ignore_index)
    return int((text_labels.ne(target_ids) & valid).sum()), int(valid.sum())


def set_nll(draft_logits, target_logp, max_gap):
    """Per row: -log of the drafter's total probability over the tokens whose target log-probability is
    within ``max_gap`` nats of the target top-1."""
    d = draft_logits.float()
    allowed = target_logp >= target_logp.max(-1, keepdim=True).values - max_gap
    return torch.logsumexp(d, -1) - torch.logsumexp(d.masked_fill(~allowed, float('-inf')), -1)


def relaxed_auf_block_loss(logits, labels, target_logp, max_gap=4.0, max_admit=2, k_min=1, set_weight=0.0,
                           ignore_index=-100):
    """AUF loss with the relaxed cut (relaxed_walk), plus an optional set loss at the admitted mismatches.

    Loss = (sum of label CE over the support + set_weight x sum of set_nll over admitted positions) / support
    size. Returns (loss, ce, valid, info); info holds the support and admission masks of this cut and of the
    plain AUF cut on the same batch (for the training log).
    """
    n_blocks, width, vocab = logits.shape
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab).float(), labels.reshape(-1), reduction='none',
                                           ignore_index=ignore_index).view(n_blocks, width)
    valid_b = labels.ne(ignore_index)
    valid = valid_b.float()
    with torch.no_grad():
        argmax = logits.argmax(-1)
        match = argmax.eq(labels) & valid_b
        gap = (target_logp.max(-1).values - target_logp.gather(-1, argmax[..., None])[..., 0]).clamp_min(0)
        keep, admitted = relaxed_walk(match, gap, valid_b, max_gap, max_admit, k_min)
        keep_auf, _ = relaxed_walk(match, gap, valid_b, max_gap, 0, k_min)
    weight = keep.float()
    total = (ce * weight).sum()
    set_values = None
    if set_weight and bool(admitted.any()):
        rows = admitted.nonzero(as_tuple=True)
        set_values = set_nll(logits[rows], target_logp[rows], max_gap)
        total = total + set_weight * set_values.sum()
    loss = total / weight.sum().clamp_min(1.0)
    info = dict(keep=keep, admitted=admitted, keep_auf=keep_auf,
                set_nll=None if set_values is None else set_values.detach())
    return loss, ce.detach(), valid, info


def make_trainable_draft(draft, cfg, full):
    if full:
        draft.requires_grad_(True)
        params = [p for p in draft.parameters()]
        return draft, draft, params, ['<all>']
    lora = dict(cfg['lora'])
    peft_draft = get_peft_model(draft, LoraConfig(**lora, modules_to_save=['fc'] if cfg.get('train_fc') else None))
    params = [p for p in peft_draft.parameters() if p.requires_grad]
    names = [n for n, p in peft_draft.named_parameters() if p.requires_grad]
    assert names and all('lora_' in n or 'modules_to_save' in n for n in names), names
    # The injected module keeps the DFlash attributes (layers, fc, hidden_norm, block_size); use it everywhere.
    return peft_draft, peft_draft.base_model.model, params, names


def save_drafter(trainable, full, directory, extra):
    """Write a merged full drafter next to copies of the pinned remote-code files."""
    directory.mkdir(parents=True, exist_ok=True)
    if full:
        model = trainable
    else:
        model = copy.deepcopy(trainable).to('cpu').merge_and_unload()
    model.save_pretrained(str(directory), safe_serialization=True)
    for name in DRAFTER_FILES:
        if (common.DRAFT / name).exists():
            shutil.copy(common.DRAFT / name, directory / name)
    common.write_json(directory / 'training-record.json', extra)
    if not full:
        del model


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/co-align-v1.json')
    p.add_argument('--run-name')
    p.add_argument('--init', help='Drafter directory to start from (default: the pinned drafter)')
    p.add_argument('--adapter', help='Target LoRA adapter: features come from the adapted target (stage 3)')
    p.add_argument('--source-run', help='Rollout source run (default: config source_run)')
    p.add_argument('--steps', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--support', choices=['decay', 'auf'])
    p.add_argument('--full', action='store_true', help='Train every drafter parameter (needs an exclusive GPU)')
    p.add_argument('--seed', type=int, help='Training seed (data order, LoRA init); the dev evaluation keeps the config seed')
    p.add_argument('--smoke', action='store_true', help='Two steps on the longest sequences, tiny evaluation, disposable output')
    p.add_argument('--experiment-id', help='Output folder name (default: the config experiment_id)')
    p.add_argument('--eval-interval', type=int, help='Evaluation and checkpoint interval (default: config)')
    p.add_argument('--auf-cut', choices=['first-error', 'relaxed'], default='first-error',
                   help='AUF support end: first mismatch (Spec-AUF), or first mismatch the delta rule cannot admit')
    p.add_argument('--relax-gap', type=float, default=4.0, help='Relaxed cut: admissible target gap, nats')
    p.add_argument('--relax-max-admit', type=int, default=2, help='Relaxed cut: admissions per block')
    p.add_argument('--relax-k-min', type=int, default=1, help='Relaxed cut: matching positions after an admission')
    p.add_argument('--relax-set-loss-weight', type=float, default=0.0,
                   help='Relaxed cut: weight of the set loss at admitted mismatches (0 = off)')
    p.add_argument('--labels', choices=LABEL_MODES, default='text',
                   help='Block labels: the text tokens (default), or the target top-1 token after the text prefix')
    return p


def main():
    p = build_parser()
    a = p.parse_args()
    full = json.loads((common.ROOT / a.config).read_text())
    cfg = dict(full['drafter'])
    if a.lr:
        cfg['learning_rate'] = a.lr
    if a.support:
        cfg['support'] = a.support
    if a.eval_interval:
        cfg['eval_interval'] = a.eval_interval
    label_mode = a.labels
    cfg['labels'] = label_mode
    relaxed = a.auf_cut == 'relaxed'
    if relaxed:
        if cfg['support'] != 'auf':
            p.error('--auf-cut relaxed needs --support auf')
        if a.relax_gap < 0 or a.relax_max_admit < 0 or a.relax_k_min < 0 or a.relax_set_loss_weight < 0:
            p.error('relax values must be non-negative')
        cfg['auf_cut'] = 'relaxed'
        cfg['relax'] = dict(gap=a.relax_gap, max_admit=a.relax_max_admit, k_min=a.relax_k_min,
                            set_loss_weight=a.relax_set_loss_weight, ledger='not modelled',
                            target_conditioning='label prefix (teacher forcing)' if label_mode == 'text'
                            else 'text prefix (teacher forcing); labels are the target top-1')
    elif a.relax_set_loss_weight:
        p.error('--relax-set-loss-weight needs --auf-cut relaxed')
    source_run = a.source_run or full['source_run']
    name = a.run_name or cfg['run_name']
    if a.smoke:
        name += '-smoke'
        cfg.update(optimizer_steps=2, eval_interval=a.eval_interval or 2, eval_replay_prompts_per_domain=1,
                   eval_decode_prompts_per_domain=1, eval_max_new_tokens=48, gradient_accumulation=1)
    exp = a.experiment_id or full['experiment_id']
    out_models = common.MODELS / 'target-drift' / exp / name
    out_results = common.ROOT / 'results' / exp / name
    if out_models.exists() and not a.smoke:
        raise SystemExit(f'Refusing to overwrite {out_models}')
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)
    status_path = common.ROOT / 'artifacts' / f'{exp}-{name}-status.json'
    seed = full['seed'] if a.seed is None else a.seed
    rng = random.Random(seed)
    torch.manual_seed(seed)

    levers.apply_memory_cap()
    target, tok = common.load_target(a.adapter)
    target.requires_grad_(False)
    base = levers.base_of(target)
    draft = levers.load_draft(a.init)
    meta = levers.draft_meta(draft)
    trainable, draft, params, names = make_trainable_draft(draft, cfg, a.full)
    eos = target.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    data = [r for r in T.load_rollouts(source_run, ('train',), 0)
            if len(r['input_ids']) + len(r['output_ids']) <= cfg['max_context_tokens'] and len(r['output_ids']) >= 8]
    if not data:
        raise SystemExit(f'No training rollouts in {source_run}')
    steps = a.steps or cfg.get('optimizer_steps') or max(1, cfg['epochs'] * len(data) // cfg['gradient_accumulation'])
    if a.smoke:
        data = sorted(data, key=lambda r: -(len(r['input_ids']) + len(r['output_ids'])))[:steps]
    evaluator = T.Evaluator(source_run, draft, tok, meta, eos_ids, cfg['eval_replay_prompts_per_domain'],
                            cfg['eval_decode_prompts_per_domain'], cfg['eval_max_new_tokens'], full['seed'])
    record = dict(config=cfg, seed=seed, steps=steps, trainable_names=names[:50], trainable_count=len(names),
                  trainable_parameters=sum(p.numel() for p in params), full_finetune=a.full, feature_taps=meta['taps'],
                  training_sequences=len(data), labels=label_mode, source_run=source_run, init=str(a.init or common.DRAFT),
                  target_adapter=a.adapter, target_source=common.model_source('Qwen3-4B'),
                  draft_source=common.model_source('Qwen3-4B-DFlash-b16'))
    if a.experiment_id:
        record['experiment_id'] = exp
    common.write_json(out_models / 'run-config.json', record)
    # Full fine-tune: the model stays BF16, AdamW updates FP32 master copies (BF16 rounds small updates away).
    masters = [q.detach().float().clone() for q in params] if a.full else None
    optimizer = torch.optim.AdamW(masters or params, lr=cfg['learning_rate'], weight_decay=0.0, betas=(0.9, 0.99))
    loss_fn = auf_block_loss if cfg['support'] == 'auf' else (lambda lg, lb: levers.decayed_block_loss(lg, lb, cfg['decay']))
    relax = cfg.get('relax') if relaxed else None
    log = (out_results / 'training-log.jsonl').open('a')
    evals = []
    started = time.time()

    def status(stage, **fields):
        rec = dict(stage=stage, run_name=name, labels=label_mode, step=step, elapsed_seconds=time.time() - started, updated_utc=T.now(), **fields)
        common.write_json(status_path, rec)
        print(json.dumps(rec), flush=True)

    def evaluate(label):
        draft.eval()
        result = evaluator.run(target, label)
        draft.train()
        return result

    step = 0
    baseline = evaluate('step-0')
    evals.append(dict(step=0, **baseline))
    common.write_json(out_results / 'eval-step-0.json', baseline)
    status('baseline-evaluated', eval={k: v for k, v in baseline.items() if k != 'details'})
    draft.train()
    order = []
    best = dict(step=0, score=baseline['all']['decode_tokens_per_round'], path=None)
    for step in range(1, steps + 1):
        for g in optimizer.param_groups:
            g['lr'] = T.lr_at(step - 1, steps, cfg['learning_rate'], cfg['warmup_steps'])
        optimizer.zero_grad(set_to_none=True)
        for q in params:
            q.grad = None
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
            with torch.no_grad():
                out = base.model(ids, use_cache=False, output_hidden_states=True)
                feats = levers.features_from_hidden(out.hidden_states, meta['taps'])
                tlogp = target_block_logp(out.last_hidden_state, base.lm_head, starts, meta['block'] - 1) if relax else None
                top1 = None
                if label_mode == 'target-argmax':
                    # With the relaxed cut, take the top-1 of the same log-probabilities that give the gap.
                    top1 = tlogp.argmax(-1) if tlogp is not None else \
                        target_block_argmax(out.last_hidden_state, base.lm_head, starts, meta['block'] - 1)
                del out
            logits = levers.draft_blocks(draft, base.lm_head, base.model.embed_tokens, feats, ids, starts, meta['block'], meta['mask'])
            labels = levers.block_labels(ids, starts, meta['block'])
            if top1 is not None:
                miss, count = label_mismatch(labels, top1)
                metrics['label_mismatch_count'] += miss
                metrics['label_valid_count'] += count
                labels = select_labels(labels, top1, label_mode)
                del top1
            if relax:
                loss, ce, valid, info = relaxed_auf_block_loss(
                    logits, labels, tlogp, relax['gap'], relax['max_admit'], relax['k_min'], relax['set_loss_weight'])
                g = cfg['gradient_accumulation']
                metrics['support_auf'] += float(info['keep_auf'].sum(1).float().mean()) / g
                metrics['support_relaxed'] += float(info['keep'].sum(1).float().mean()) / g
                metrics['admitted_per_block'] += float(info['admitted'].sum(1).float().mean()) / g
                if info['set_nll'] is not None:
                    metrics['set_nll_sum'] += float(info['set_nll'].sum())
                    metrics['set_nll_count'] += float(info['set_nll'].numel())
                del tlogp, info
            else:
                loss, ce, valid = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            (loss / cfg['gradient_accumulation']).backward()
            with torch.no_grad():
                match = logits.argmax(-1).eq(labels) & valid.bool()
                proxy = match.long().cumprod(1).sum(1).float().mean()
            metrics['block_loss'] += float(loss) / cfg['gradient_accumulation']
            metrics['accepted_proxy'] += float(proxy) / cfg['gradient_accumulation']
            metrics['first_position_match'] += float(match[:, 0].float().mean()) / cfg['gradient_accumulation']
            del feats, logits, loss, ce
        if metrics.get('set_nll_count'):
            metrics['set_nll_mean'] = metrics['set_nll_sum'] / metrics['set_nll_count']
        if label_mode == 'target-argmax':
            metrics['label_mismatch'] = metrics['label_mismatch_count'] / max(metrics['label_valid_count'], 1.0)
        norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm']))
        if masters:
            for m, q in zip(masters, params):
                m.grad = q.grad.float()
        optimizer.step()
        if masters:
            with torch.no_grad():
                for m, q in zip(masters, params):
                    q.copy_(m)
        rec = dict(step=step, lr=optimizer.param_groups[0]['lr'], grad_norm=norm,
                   peak_gib=torch.cuda.max_memory_allocated() / 1024 ** 3, seconds=time.time() - started, **metrics)
        log.write(json.dumps(rec) + '\n'); log.flush()
        if step % 10 == 0 or step == 1:
            print(json.dumps(rec), flush=True)
        if step % cfg['eval_interval'] == 0 or step == steps:
            result = evaluate(f'step-{step}')
            evals.append(dict(step=step, **result))
            common.write_json(out_results / f'eval-step-{step}.json', result)
            ckpt = out_models / f'checkpoint-{step:06d}'
            save_drafter(trainable, a.full, ckpt, dict(step=step, labels=label_mode, metrics=rec, eval={k: v for k, v in result.items() if k != 'details'}))
            score = result['all']['decode_tokens_per_round']
            if score > best['score']:
                best = dict(step=step, score=score, path=str(ckpt))
            common.write_json(out_models / 'best-checkpoint.json', dict(best=best, baseline=baseline['all'],
                                                                     evals=[{k: v for k, v in e.items() if k != 'details'} for e in evals]))
            status('evaluated', eval={k: v for k, v in result.items() if k != 'details'}, best=best)
    status('complete', best=best)
    common.write_json(out_results / 'summary.json', dict(best=best, baseline=baseline['all'], steps=steps, labels=label_mode,
                                                         elapsed_seconds=time.time() - started,
                                                         evals=[{k: v for k, v in e.items() if k != 'details'} for e in evals]))
    print(json.dumps(dict(best=best, elapsed_seconds=time.time() - started)), flush=True)


if __name__ == '__main__':
    main()
