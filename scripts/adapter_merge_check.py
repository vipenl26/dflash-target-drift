"""Check that a PEFT LoRA adapter merges into the pinned target (Qwen3-4B) and changes it as the adapter says.

Written 2026-11-20 for the d5g8k0 3090 evaluation (results/d5g8k0-3090). The script loads the models with
vd_v1_fullset.load_models(target_adapter=DIR), the same load path as the full-set run (vd_v1_fullset.py
--target-adapter) and the speed run (ov_b2_speed.py spec "target_adapter"). Then it compares each target weight
with the pinned weight in the safetensors files of common.BASE.

Checks (all must be true, else exit 1):
  1. The adapter file has LoRA tensors: pairs lora_A / lora_B for each adapted module.
  2. The LoRA parameter count equals training-record.json "trainable_parameters" (when the file exists).
  3. The merged target changes exactly the weights of the adapted modules (no other weight changes; no adapted
     weight stays the same).
  4. For each adapted weight, the change (merged - pinned) points in the direction of the expected change
     (lora_B @ lora_A * lora_alpha / r): cosine >= --min-cosine. BF16 rounding of the merged weight makes the
     two values differ a little, thus the check uses the cosine and not equality.
  5. No LoRA layer stays in the model after the merge (vd_v1_fullset.load_models also checks this).

Output: --output JSON (counts, per-module statistics, adapter sha256, time in IST). Uses the GPU (about 9.1 GiB,
the target and the drafter, as the run loads them) for about 1 minute.

Use:
  python scripts/adapter_merge_check.py --adapter /home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0 \
      --output results/d5g8k0-3090/adapter-check.json
"""
import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
LORA_KEY = re.compile(r'^(?:base_model\.model\.)?(?P<module>.+)\.lora_(?P<part>[AB])(?:\.[^.]+)?\.weight$')


def ist_now():
    return dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def lora_pairs(names):
    """{module: {'A': key, 'B': key}} from the adapter tensor names. The module name is the name of the target
    module in the base model (for example model.layers.34.self_attn.q_proj)."""
    out = {}
    for key in names:
        m = LORA_KEY.match(key)
        if m:
            out.setdefault(m['module'], {})[m['part']] = key
    return out


def scale_of(config):
    """LoRA scale of a PEFT LoRA config: alpha / r, or alpha / sqrt(r) with use_rslora."""
    r, alpha = float(config['r']), float(config.get('lora_alpha', config['r']))
    return alpha / (r ** 0.5) if config.get('use_rslora') else alpha / r


def cosine(a, b):
    import torch
    a, b = a.flatten().double(), b.flatten().double()
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(torch.dot(a, b) / (na * nb))


def judge(report, expected_params=None, min_cosine=0.9):
    """The list of problems (empty = good) from the counts in `report`."""
    problems = []
    if report['lora_modules'] == 0:
        problems.append('the adapter has no lora_A / lora_B pairs')
    if report['unpaired']:
        problems.append(f'LoRA tensors without a pair: {report["unpaired"][:5]}')
    if expected_params is not None and report['lora_parameters'] != expected_params:
        problems.append(f'LoRA parameters {report["lora_parameters"]} != trainable_parameters {expected_params}')
    if report['unexpected_changes']:
        problems.append(f'{len(report["unexpected_changes"])} weights changed that the adapter does not adapt: '
                        f'{report["unexpected_changes"][:5]}')
    if report['unchanged_adapted']:
        problems.append(f'{len(report["unchanged_adapted"])} adapted weights did not change: '
                        f'{report["unchanged_adapted"][:5]}')
    if report['missing_in_model']:
        problems.append(f'adapted modules not found in the merged model: {report["missing_in_model"][:5]}')
    low = [m for m, s in report['modules'].items() if s.get('cosine') is not None and s['cosine'] < min_cosine]
    if low:
        problems.append(f'{len(low)} modules with cosine < {min_cosine}: {low[:5]}')
    if report['lora_layers_left']:
        problems.append(f'LoRA layers remain after the merge: {report["lora_layers_left"][:5]}')
    return problems


def run(adapter, min_cosine):
    import torch
    from safetensors import safe_open
    import vd_v1_fullset as F

    adapter = Path(adapter)
    config = json.loads((adapter / 'adapter_config.json').read_text())
    scale = scale_of(config)
    record_path = adapter / 'training-record.json'
    expected_params = json.loads(record_path.read_text()).get('trainable_parameters') if record_path.is_file() else None
    with safe_open(str(adapter / 'adapter_model.safetensors'), framework='pt') as f:
        lora = {k: f.get_tensor(k) for k in f.keys()}
    pairs = lora_pairs(lora)
    unpaired = sorted(m for m, p in pairs.items() if set(p) != {'A', 'B'})
    t0 = time.time()
    target, drafter = F.load_models(target_adapter=str(adapter))
    load_seconds = time.time() - t0
    del drafter
    device = next(target.parameters()).device
    lora_left = [n for n, _ in target.named_parameters() if '.lora_' in n]
    params = dict(target.named_parameters())
    index = json.loads((Path(common.BASE) / 'model.safetensors.index.json').read_text())['weight_map']
    adapted = {f'{m}.weight': m for m, p in pairs.items() if set(p) == {'A', 'B'}}
    changed, compared, modules = [], 0, {}
    handles = {}
    try:
        for name, file in sorted(index.items()):
            if name not in params:
                continue
            if file not in handles:
                handles[file] = safe_open(str(Path(common.BASE) / file), framework='pt', device='cpu')
            base = handles[file].get_tensor(name).to(device=device, dtype=params[name].dtype)
            merged = params[name].detach()
            compared += 1
            same = torch.equal(base, merged)
            if not same:
                changed.append(name)
            if name in adapted:
                m = adapted[name]
                a = lora[pairs[m]['A']].to(device=device, dtype=torch.float32)
                b = lora[pairs[m]['B']].to(device=device, dtype=torch.float32)
                expected = (b @ a) * scale
                actual = merged.float() - base.float()
                modules[m] = dict(shape=list(merged.shape), changed=not same,
                                  changed_fraction=float((actual != 0).float().mean()),
                                  cosine=cosine(actual, expected),
                                  change_norm=float(torch.linalg.vector_norm(actual)),
                                  expected_norm=float(torch.linalg.vector_norm(expected)),
                                  relative_change=float(torch.linalg.vector_norm(actual) /
                                                        torch.linalg.vector_norm(base.float())))
            del base
    finally:
        handles.clear()
    report = dict(
        time=ist_now(), adapter=str(adapter.resolve()),
        adapter_sha256=F.file_sha256(adapter / 'adapter_model.safetensors'),
        load_path='vd_v1_fullset.load_models(target_adapter=...): PeftModel.from_pretrained, merge_and_unload(safe_merge=True)',
        r=config.get('r'), lora_alpha=config.get('lora_alpha'), scale=scale,
        layers_to_transform=config.get('layers_to_transform'), target_modules=sorted(config.get('target_modules') or []),
        lora_tensors=len(lora), lora_modules=len(adapted), lora_parameters=int(sum(t.numel() for t in lora.values())),
        trainable_parameters_in_record=expected_params, unpaired=unpaired,
        weights_compared=compared, weights_changed=len(changed),
        unexpected_changes=sorted(set(changed) - set(adapted)),
        unchanged_adapted=sorted(m for m, s in modules.items() if not s['changed']),
        missing_in_model=sorted(m for w, m in adapted.items() if w not in params),
        layers_changed=sorted({int(x) for x in re.findall(r'\.layers\.(\d+)\.', ' '.join(changed))}),
        min_cosine=min((s['cosine'] for s in modules.values()), default=None),
        mean_relative_change=(sum(s['relative_change'] for s in modules.values()) / len(modules)) if modules else None,
        lora_layers_left=lora_left, load_seconds=load_seconds,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None,
        modules=modules)
    report['problems'] = judge(report, expected_params, min_cosine)
    report['ok'] = not report['problems']
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--adapter', required=True, help='PEFT LoRA directory (adapter_config.json, adapter_model.safetensors)')
    p.add_argument('--output', required=True, help='JSON report')
    p.add_argument('--min-cosine', type=float, default=0.9)
    a = p.parse_args(argv)
    report = run(a.adapter, a.min_cosine)
    out = Path(a.output)
    out = out if out.is_absolute() else common.ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    common.write_json(out, report)
    print(f"[{report['time']}] adapter {report['adapter']} (sha256 {report['adapter_sha256'][:12]}): "
          f"{report['lora_modules']} LoRA modules, {report['lora_parameters']:,} LoRA parameters "
          f"(training record: {report['trainable_parameters_in_record']}), layers changed {report['layers_changed']}, "
          f"{report['weights_changed']} of {report['weights_compared']} weights changed, min cosine "
          f"{report['min_cosine']:.4f}, mean relative change {report['mean_relative_change']:.3e}, "
          f"LoRA layers left {len(report['lora_layers_left'])} | load {report['load_seconds']:.1f} s | "
          f"peak {report['peak_allocated_gib']:.2f} GiB")
    for x in report['problems']:
        print(f'NOT GOOD: {x}')
    print('adapter merge check: ' + ('GOOD' if report['ok'] else 'NOT GOOD') + f' -> {out}')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
