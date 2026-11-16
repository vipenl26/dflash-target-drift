"""Calibrate the drift budget against weight quantization, with one resident model.

Weight-only INT8 quantization is deployed as lossless in practice. Its
teacher-forced KL against the BF16 model is a concrete reference for how much
distribution movement ordinary deployments already accept. The project's
0.0005 nats/token budget is compared with that reference on the same 64
held-out drift contexts used by evaluate_drift.py.

Only one 4B model stays on the GPU. Contexts are processed in small groups:
reference logits for the group are computed with the original weights, the
decoder linear layers are quantized in place, the group is scored, and the
original weights are restored from a CPU copy.
"""
import argparse
import json
import math
from collections import defaultdict

import torch

import common
import levers


def quantized_weight(w, scheme):
    w = w.float()
    if scheme == 'int8_channel':
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        return ((w / scale).round().clamp(-127, 127) * scale)
    if scheme == 'int4_g128':
        rows, cols = w.shape
        g = 128
        pad = (-cols) % g
        wp = torch.nn.functional.pad(w, (0, pad)).view(rows, -1, g)
        scale = wp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        return ((wp / scale).round().clamp(-8, 7) * scale).view(rows, -1)[:, :cols]
    raise ValueError(scheme)


def decoder_linears(model):
    return [m for _, m in model.model.layers.named_modules() if isinstance(m, torch.nn.Linear)]


@torch.no_grad()
def swap(linears, originals, scheme):
    for module, original in zip(linears, originals):
        if scheme is None:
            module.weight.data.copy_(original.to(module.weight.device, non_blocking=True))
        else:
            module.weight.data.copy_(quantized_weight(module.weight.data, scheme).to(module.weight.dtype))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--output', default='results/levers-v1/e0/calibration.json')
    p.add_argument('--group', type=int, default=4)
    a = p.parse_args()
    cfg = json.loads((common.ROOT / a.config).read_text())['calibration']
    levers.apply_memory_cap()
    model, tokenizer = common.load_target()
    model.requires_grad_(False)
    linears = decoder_linears(model)
    originals = [m.weight.data.detach().to('cpu', copy=True).pin_memory() for m in linears]
    all_contexts = [json.loads(l) for l in (common.DATA / 'drift-contexts.jsonl').read_text().splitlines()]
    groups = {d: [r for r in all_contexts if r['domain'] == d] for d in sorted({r['domain'] for r in all_contexts})}
    ordered = []
    for i in range(max(len(g) for g in groups.values())):
        ordered.extend(g[i] for g in groups.values() if i < len(g))
    rows = ordered[:cfg['limit']]
    schemes = ['bf16_identity'] + list(cfg['schemes'])
    acc = {s: defaultdict(lambda: defaultdict(float)) for s in schemes}
    tails = {s: defaultdict(list) for s in schemes}
    for start in range(0, len(rows), a.group):
        batch = rows[start:start + a.group]
        encoded = [tokenizer(r['text'], return_tensors='pt', truncation=True, max_length=cfg['max_tokens']).input_ids.to('cuda') for r in batch]
        refs = [model(ids, use_cache=False).logits[0, :-1].float() for ids in encoded]
        for scheme in schemes:
            if scheme != 'bf16_identity':
                swap(linears, originals, scheme)
            for r, ids, ref in zip(batch, encoded, refs):
                cur = model(ids, use_cache=False).logits[0, :-1]
                kl = levers.kl_rows(ref, cur)
                flips = ref.argmax(-1).ne(cur.argmax(-1)).float()
                for d in ('all', r['domain']):
                    acc[scheme][d]['tokens'] += kl.numel()
                    acc[scheme][d]['kl'] += float(kl.sum())
                    acc[scheme][d]['flips'] += float(flips.sum())
                    tails[scheme][d].extend(kl.cpu().tolist())
            if scheme != 'bf16_identity':
                swap(linears, originals, None)
        del refs
        print(json.dumps(dict(done=start + len(batch), total=len(rows))), flush=True)
    results = {}
    for scheme in schemes:
        results[scheme] = {}
        for d, m in acc[scheme].items():
            n = int(m['tokens'])
            top = sorted(tails[scheme][d], reverse=True)[:max(1, math.ceil(0.1 * n))]
            results[scheme][d] = dict(tokens=n, mean_kl=m['kl'] / n, tail_kl=sum(top) / len(top), argmax_flip_rate=m['flips'] / n)
    results['project_budget'] = dict(all=dict(mean_kl=0.0005, tail_kl=0.005, argmax_flip_rate=None), note='Budget used by the prefix-loss and MDPD runs.')
    results['mdpd_selected_adapter'] = dict(all=dict(mean_kl=0.00021849, tail_kl=0.00155652, argmax_flip_rate=0.004112),
                                            note='Merged cycle-01 adapter, results/mdpd-v1-full-s17-r03/final-report.md')
    common.write_json(common.ROOT / a.output, dict(config=cfg, results=results, quantized_linear_layers=len(linears),
        note='Fake quantization: round-to-nearest, per-output-channel INT8 or group-128 INT4 on all decoder linear layers; embeddings and LM head stay BF16. Teacher-forced forward KL in nats per token against the BF16 model on the shared drift contexts. One resident model; weights swapped per group of contexts.'))
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
