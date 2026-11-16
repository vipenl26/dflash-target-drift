"""Overnight 2026-10-29, target line: fine-tune the target with plain cross-entropy on response tokens.

Data: a JSONL file with input_ids (the prompt, chat template applied) and output_ids (the response, stop token
included), for example $O/data/main/train-T1.jsonl. Loss: cross-entropy on the response tokens only, averaged
over the response tokens of each optimizer step (token mean). No KL term, no anchor.

Modes:
- lora: the narrow64 preset of configs/levers-v1.json (sld_narrow64_lora: layers 34 and 35, all linear modules,
  rank 64, alpha 128). The drafter reads layers 1, 9, 17, 25 and 33, so its input features do not change.
  No gradient checkpointing is needed: autograd keeps activations only for layers 34 and 35.
- full: every weight of the 36 decoder layers trains. Embeddings, the final norm and lm_head stay frozen
  (Qwen3-4B ties lm_head to the embeddings). FP32 master weights with fused AdamW; the model computes in BF16;
  gradient checkpointing. Needs the GPU alone (about 75-80 GB).

Schedule: --epochs passes over the data in a seeded order (seed 17), --accum sequences per optimizer step,
linear warmup then cosine decay to 10 % of the peak (levers_train.lr_at), gradient clipping at 1.0.

Output: lora -> <out>/adapter_model.safetensors and adapter_config.json; full -> <out>/ a full HF checkpoint
(BF16 safetensors and config). Both also get training-record.json. The log is <log-dir>/training-log.jsonl.
A finished run (training-record.json present) is never overwritten: the script exits 0 and says so.
"""
import argparse
import datetime as dt
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

import common
import levers
import levers_train as T

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SEED = 17


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC / {now.astimezone(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def read_rows(path, max_context):
    rows, dropped = [], 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r['output_ids'] or len(r['input_ids']) + len(r['output_ids']) > max_context:
            dropped += 1
            continue
        rows.append(dict(prompt_id=r.get('prompt_id'), input_ids=list(r['input_ids']), output_ids=list(r['output_ids'])))
    return rows, dropped


def make_lora(target, preset):
    from peft import LoraConfig, get_peft_model
    cfg = json.loads((common.ROOT / 'configs/levers-v1.json').read_text())[preset]
    cfg = {k: v for k, v in cfg.items() if not k.startswith('sld_')}
    target.requires_grad_(False)
    model = get_peft_model(target, LoraConfig(task_type='CAUSAL_LM', **cfg))
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    layers = cfg['layers_to_transform']
    assert names and all('lora_' in n and any(f'.layers.{i}.' in n for i in layers) for n in names), names[:4]
    return model, params, names, cfg


def make_full(target):
    target.requires_grad_(False)
    for layer in target.model.layers:
        layer.requires_grad_(True)
    target.config.use_cache = False
    target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    params = [p for p in target.parameters() if p.requires_grad]
    names = [n for n, p in target.named_parameters() if p.requires_grad]
    assert names and all(n.startswith('model.layers.') for n in names)
    assert not target.model.embed_tokens.weight.requires_grad and not target.lm_head.weight.requires_grad
    return target, params, names


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', required=True)
    p.add_argument('--mode', choices=['lora', 'full'], required=True)
    p.add_argument('--out', required=True, help='model output directory (under the models root)')
    p.add_argument('--log-dir', required=True)
    p.add_argument('--preset', default='sld_narrow64_lora')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--lr', type=float, required=True)
    p.add_argument('--accum', type=int, default=8, help='sequences per optimizer step')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--max-context', type=int, default=1536)
    p.add_argument('--max-steps', type=int, help='stop after this many optimizer steps (smoke tests)')
    p.add_argument('--no-save', action='store_true', help='smoke tests: do not write the model')
    a = p.parse_args(argv)
    out, log_dir = Path(a.out), Path(a.log_dir)
    if (out / 'training-record.json').is_file():
        log(f'{out} is complete (training-record.json exists); nothing to do')
        return 0
    if not out.resolve().is_relative_to(common.MODELS.resolve()) and not a.no_save:
        raise SystemExit(f'model outputs must be under {common.MODELS}: {out}')
    rows, dropped = read_rows(a.data, a.max_context)
    if not rows:
        raise SystemExit(f'no training rows in {a.data}')
    steps_per_epoch = math.ceil(len(rows) / a.accum)
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    log(f'{a.mode}: {len(rows)} rows ({dropped} dropped over {a.max_context} tokens), '
        f'{sum(len(r["output_ids"]) for r in rows)} response tokens, {a.epochs} epochs, accum {a.accum}, '
        f'{total} optimizer steps, lr {a.lr}')
    random.seed(SEED)
    torch.manual_seed(SEED)
    target, tok = common.load_target()
    masters = None
    if a.mode == 'lora':
        model, params, names, lora_cfg = make_lora(target, a.preset)
        optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    else:
        model, params, names = make_full(target)
        lora_cfg = None
        masters = [q.detach().float().clone() for q in params]
        optimizer = torch.optim.AdamW(masters, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99), fused=True)
    n_params = sum(q.numel() for q in params)
    log(f'trainable parameters {n_params:,} in {len(names)} tensors | allocated '
        f'{torch.cuda.memory_allocated() / 2**30:.1f} GiB')
    model.train()
    log_dir.mkdir(parents=True, exist_ok=True)
    logf = (log_dir / 'training-log.jsonl').open('w')
    rng = random.Random(SEED)
    order = []
    started = time.time()
    epoch = 0
    first_losses, last_losses = [], []
    step = 0
    for step in range(1, total + 1):
        lr = T.lr_at(step - 1, total, a.lr, a.warmup)
        for g in optimizer.param_groups:
            g['lr'] = lr
        group = []
        while len(group) < a.accum:
            if not order:
                order = list(range(len(rows)))
                rng.shuffle(order)
                epoch += 1
            group.append(rows[order.pop()])
        n_tokens = sum(len(r['output_ids']) for r in group)
        loss_sum = 0.0
        match = 0.0
        for r in group:
            ids = torch.tensor([r['input_ids'] + r['output_ids']], device='cuda')
            mean, rate = T.sft_loss_chunked(model, ids, len(r['input_ids']))
            n = len(r['output_ids'])
            (mean * (n / n_tokens)).backward()
            loss_sum += float(mean.detach()) * n
            match += rate * n
            del mean, ids
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(norm):
            raise RuntimeError(f'non-finite gradient norm at step {step}')
        if masters is not None:
            for m, q in zip(masters, params):
                m.grad = q.grad.float()
                q.grad = None
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for m, q in zip(masters, params):
                    q.copy_(m)
        else:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        loss = loss_sum / n_tokens
        rec = dict(step=step, epoch=epoch, lr=lr, loss=loss, token_match=match / n_tokens, grad_norm=norm,
                   tokens=n_tokens, elapsed=round(time.time() - started, 1),
                   peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        logf.write(json.dumps(rec) + '\n')
        logf.flush()
        (first_losses if step <= 20 else last_losses).append(loss)
        last_losses = last_losses[-20:]
        if step == 1 or step % 20 == 0 or step == total:
            log(json.dumps(rec))
    logf.close()
    record = dict(mode=a.mode, data=str(a.data), rows=len(rows), dropped=dropped, epochs=a.epochs, accum=a.accum,
                  lr=a.lr, warmup=a.warmup, schedule='linear warmup, cosine to 10 % (levers_train.lr_at)',
                  optimizer_steps=step, trainable_parameters=n_params, lora=lora_cfg,
                  frozen='embeddings, final norm, lm_head' if a.mode == 'full' else 'all but LoRA',
                  master_weights='fp32' if masters is not None else None, seed=SEED,
                  loss_first_20=sum(first_losses) / max(len(first_losses), 1),
                  loss_last_20=sum(last_losses) / max(len(last_losses), 1) if last_losses else None,
                  seconds=round(time.time() - started), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  base=common.model_source('Qwen3-4B'), finished=stamp())
    log(f'training done: {json.dumps({k: record[k] for k in ("optimizer_steps", "loss_first_20", "loss_last_20", "seconds", "peak_gib")})}')
    if a.no_save:
        log('--no-save: model not written')
        return 0
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    if a.mode == 'lora':
        model.save_pretrained(str(out))
    else:
        if masters is not None:
            del optimizer, masters
            torch.cuda.empty_cache()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.save_pretrained(str(out), safe_serialization=True)
        tok.save_pretrained(str(out))
    common.write_json(log_dir / 'training-record.json', record)
    common.write_json(out / 'training-record.json', record)  # written last: marks the run complete
    log(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
