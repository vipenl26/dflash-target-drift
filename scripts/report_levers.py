"""Assemble the levers-v1 report from saved JSON records."""
import argparse
import json
from pathlib import Path

import common

RESULTS = common.ROOT / 'results' / 'levers-v1'


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def fmt(x, nd=3):
    if x is None:
        return '-'
    if isinstance(x, float):
        return f'{x:.{nd}f}'
    return str(x)


def paired_table(ev, title):
    lines = [f'### {title}', '', f"Adapter: `{ev.get('adapter')}`", '',
             '| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d, s in ev['summary'].items():
        lines.append(f"| {d} | {s['prompts']} | {fmt(s.get('ref_tokens_per_round'))} | {fmt(s['tokens_per_round'])} | {fmt(s.get('tokens_per_round_ratio'))} | {fmt(s.get('ref_replay_tokens_per_round'))} | {fmt(s['replay_tokens_per_round'])} | {fmt(s.get('spec_speed_ratio'))} | {s.get('outputs_identical','-')} | {fmt(s.get('mean_common_prefix'))} | {s.get('ref_correct','-')}/{s['checked']} | {s['correct']}/{s['checked']} | {s.get('regressions','-')} | {s['lossless']}/{s['prompts']} |")
    if ev.get('drift'):
        lines += ['', f"Drift ({ev.get('drift_inference')}):", '', '| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |', '|---|---:|---:|---:|---:|']
        for d, s in ev['drift'].items():
            lines.append(f"| {d} | {s['tokens']} | {s['mean_kl']:.6f} | {s['tail_kl']:.6f} | {s['argmax_flip_rate']:.4%} |")
    if ev.get('gpu_tenants_at_end'):
        lines += ['', f"GPU tenants at the end of this evaluation: {ev['gpu_tenants_at_end']}"]
    return lines + ['']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    a = p.parse_args()
    cfg = json.loads((common.ROOT / a.config).read_text())
    lines = ['# levers-v1 report', '', 'Built from saved records; see each JSON for settings and per-prompt details.', '']
    head = load(RESULTS / 'e0' / 'headroom.json')
    if head:
        lines += ['## E0 headroom', '', (RESULTS / 'e0' / 'headroom.md').read_text().split('\n', 2)[2]]
    cal = load(RESULTS / 'e0' / 'calibration.json')
    if cal:
        lines += ['## KL calibration against weight quantization', '',
                  '| Reference | Mean KL (all) | Top-10% KL (all) | Argmax flips (all) |', '|---|---:|---:|---:|']
        for k, v in cal['results'].items():
            s = v.get('all', v)
            lines.append(f"| {k} | {fmt(s.get('mean_kl'),6)} | {fmt(s.get('tail_kl'),6)} | {fmt(s.get('argmax_flip_rate'),5)} |")
        lines.append('')
    ref = load(RESULTS / 'reference-dev.json')
    if ref:
        lines += ['## Reference pass (original target, development prompts)', '', '| Domain | Prompts | tok/round | Spec tok/s | AR tok/s | Correct | Lossless |', '|---|---:|---:|---:|---:|---:|---:|']
        for d, s in ref['summary'].items():
            lines.append(f"| {d} | {s['prompts']} | {fmt(s['tokens_per_round'])} | {fmt(s['spec_tokens_per_second'],1)} | {fmt(s['ar_tokens_per_second'],1)} | {s['correct']}/{s['checked']} | {s['lossless']}/{s['prompts']} |")
        lines.append('')
    fsd = cfg['fsd']['run_name']
    s = load(RESULTS / fsd / 'summary.json')
    if s:
        lines += [f'## FSD training ({fsd})', '', '| Step | Replay tok/round (dev) | Decode tok/round (dev) | Identical outputs | Correct | Train KL |', '|---:|---:|---:|---:|---:|---:|']
        for e in s['evals']:
            al = e['all']
            lines.append(f"| {e['step']} | {fmt(al['replay_tokens_per_round'])} | {fmt(al['decode_tokens_per_round'])} | {al['identical_outputs']}/{al['decoded']} | {al['correct']}/{al['checked']} | {fmt(e.get('train_kl_recent'),6)} |")
        lines += ['', f"Best: {s['best']}", '']
    ev = load(RESULTS / fsd / 'paired-eval.json')
    if ev:
        lines += paired_table(ev, f'FSD paired evaluation ({fsd})')
    for extra in ['fsd-v1-lowlr']:
        s = load(RESULTS / extra / 'summary.json')
        if s:
            lines += [f'## FSD gentle run ({extra})', '', '| Step | Replay tok/round (dev) | Decode tok/round (dev) | Identical outputs | Correct | Train KL |', '|---:|---:|---:|---:|---:|---:|']
            for e in s['evals']:
                al = e['all']
                lines.append(f"| {e['step']} | {fmt(al['replay_tokens_per_round'])} | {fmt(al['decode_tokens_per_round'])} | {al['identical_outputs']}/{al['decoded']} | {al['correct']}/{al['checked']} | {fmt(e.get('train_kl_recent'),6)} |")
            lines.append('')
        ev = load(RESULTS / extra / 'paired-eval.json')
        if ev:
            lines += paired_table(ev, f'FSD gentle run paired evaluation ({extra})')
    timing = load(RESULTS / 'timing' / 'sld-v1-r1.json')
    if timing:
        lines += ['## Paired timing of the selected SLD adapter (shared GPU, matched conditions)', '',
                  '| Domain | Tokens/round ratio | Ref spec tok/s | Adapted spec tok/s | Speed ratio | Ref AR tok/s | Adapted AR tok/s |', '|---|---:|---:|---:|---:|---:|---:|']
        for d, s in timing['summary'].items():
            lines.append(f"| {d} | {fmt(s.get('tokens_per_round_ratio'))} | {fmt(s.get('ref_spec_tokens_per_second'),1)} | {fmt(s['spec_tokens_per_second'],1)} | {fmt(s.get('spec_speed_ratio'))} | {fmt(s.get('ref_ar_tokens_per_second'),1)} | {fmt(s['ar_tokens_per_second'],1)} |")
        lines += ['', f"GPU tenants at the end of the adapted pass: {timing.get('gpu_tenants_at_end')}. Timing is provisional under a shared GPU.", '']
    timing = load(RESULTS / 'timing-exclusive' / 'sld-v1-r1.json')
    if timing:
        lines += ['## Paired timing of the selected SLD adapter, three repeats (intended exclusive; see tenants and AR control ratio)', '',
                  '| Domain | Tokens/round ratio | Ref spec tok/s | Adapted spec tok/s | Speed ratio | Ref AR tok/s | Adapted AR tok/s | AR control ratio |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for d, s in timing['summary'].items():
            ar = s['ar_tokens_per_second'] / s['ref_ar_tokens_per_second'] if s.get('ref_ar_tokens_per_second') else None
            lines.append(f"| {d} | {fmt(s.get('tokens_per_round_ratio'))} | {fmt(s.get('ref_spec_tokens_per_second'),1)} | {fmt(s['spec_tokens_per_second'],1)} | {fmt(s.get('spec_speed_ratio'))} | {fmt(s.get('ref_ar_tokens_per_second'),1)} | {fmt(s['ar_tokens_per_second'],1)} | {fmt(ar)} |")
        lines += ['', f"GPU tenants at the end of the adapted pass: {timing.get('gpu_tenants_at_end')}. Bootstrap intervals: scripts/analyze_paired.py.", '']
    for r in range(1, cfg['sld']['rounds'] + 1):
        name = f"{cfg['sld']['run_name']}-r{r}"
        c = load(RESULTS / f"{cfg['sld']['run_name']}-collect-r{r}" / 'manifest.json')
        sel_path = RESULTS / f"{cfg['sld']['run_name']}-collect-r{r}" / 'selected.jsonl'
        if sel_path.exists():
            sel = [json.loads(l) for l in sel_path.read_text().splitlines() if l.strip()]
            reasons = {}
            for x in sel:
                reasons[x['reason']] = reasons.get(x['reason'], 0) + 1
            g = sum(x['greedy_tokens_per_round'] for x in sel) / len(sel)
            ch = sum(x['chosen_tokens_per_round'] for x in sel) / len(sel)
            lines += [f'## SLD round {r} collection', '', f'Prompts: {len(sel)}; reasons: {reasons}; mean greedy tok/round {g:.3f}; mean selected tok/round {ch:.3f}.', '']
        b = load(common.MODELS / 'target-drift' / 'levers-v1' / name / 'best-checkpoint.json')
        if b:
            lines += [f'## SLD round {r} training ({name})', '', f"Baseline dev decode: {fmt(b['baseline']['decode_tokens_per_round'])} tok/round; final: {fmt(b['final']['all']['decode_tokens_per_round'])} tok/round; identical outputs {b['final']['all']['identical_outputs']}/{b['final']['all']['decoded']}; correct {b['final']['all']['correct']}/{b['final']['all']['checked']}; train KL {fmt(b['best']['kl'],6)}.", '']
        ev = load(RESULTS / name / 'paired-eval.json')
        if ev:
            lines += paired_table(ev, f'SLD paired evaluation ({name})')
    covered = {f"{cfg['sld']['run_name']}-r{r}" for r in range(1, cfg['sld']['rounds'] + 1)}
    variants = sorted(d for d in RESULTS.glob('sld-v1-*') if d.is_dir() and d.name not in covered
                      and (common.MODELS / 'target-drift' / 'levers-v1' / d.name / 'run-config.json').exists())
    for d in variants:
        rc = load(common.MODELS / 'target-drift' / 'levers-v1' / d.name / 'run-config.json')
        b = load(common.MODELS / 'target-drift' / 'levers-v1' / d.name / 'best-checkpoint.json')
        lines += [f'## SLD variant {d.name}', '',
                  f"Objective: {rc.get('objective', 'sft')}; LoRA preset: {rc.get('lora_preset')}; layers {rc['config']['lora']['layers_to_transform'][0]}-{rc['config']['lora']['layers_to_transform'][-1]} on {rc['config']['lora']['target_modules']}; trainable parameters {rc['trainable_parameters']}; steps {rc['optimizer_steps']}; LR {rc['config']['learning_rate']}; epochs {rc['config']['epochs_per_round']}; selected {rc['selected']}; pref {rc.get('pref')}.", '']
        if b:
            lines += [f"Dev check (18 prompts): baseline {fmt(b['baseline']['decode_tokens_per_round'])} -> final {fmt(b['final']['all']['decode_tokens_per_round'])} tok/round; identical {b['final']['all']['identical_outputs']}/{b['final']['all']['decoded']}; correct {b['final']['all']['correct']}/{b['final']['all']['checked']}; anchor KL {fmt(b['best']['kl'],6)}.", '']
        ev = load(d / 'paired-eval.json')
        if ev:
            lines += paired_table(ev, f'Paired evaluation ({d.name})')
        evx = load(d / 'paired-eval-x.json')
        if evx:
            lines += paired_table(evx, f'Paired evaluation with the official-format development group ({d.name}, 96 prompts)')
    for name in [f"{cfg['sld']['run_name']}-r{r}" for r in range(1, cfg['sld']['rounds'] + 1)]:
        evx = load(RESULTS / name / 'paired-eval-x.json')
        if evx:
            lines += paired_table(evx, f'Paired evaluation with the official-format development group ({name}, 96 prompts)')
    sel = load(RESULTS / 'final-selection.json')
    if sel:
        lines += ['## Final selection', '', f"Rule: {sel['rule']}", '', '| Candidate | All ratio | Code | Math | General | Correct | Regressions | Drift | Eligible |', '|---|---:|---:|---:|---:|---:|---:|---:|---|']
        for c in sel['candidates']:
            if c.get('missing'):
                lines.append(f"| {c['path']} | missing | | | | | | | no |"); continue
            lines.append(f"| {c['name']} | {fmt(c['tokens_per_round_ratio'])} | {fmt(c['code'])} | {fmt(c['math'])} | {fmt(c['general'])} | {c['ref_correct']} -> {c['correct']} | {c['regressions']} | {fmt(c['drift_mean_kl'],4)} | {'yes' if c['eligible'] else 'no'} |")
        lines += ['', f"Selected: {sel['selected']['name'] if sel['selected'] else 'none'}", '']
    for cdir in sorted(RESULTS.glob('sld-v1-collect-*')):
        if cdir.name in {f"{cfg['sld']['run_name']}-collect-r{r}" for r in range(1, cfg['sld']['rounds'] + 1)}:
            continue
        sel_path = cdir / 'selected.jsonl'
        if not sel_path.exists():
            continue
        sel = [json.loads(l) for l in sel_path.read_text().splitlines() if l.strip()]
        by = {}
        for x in sel:
            src_name = x['prompt_id'].split(':')[0]
            by.setdefault(src_name, []).append(x)
        lines += [f'## Collection {cdir.name}', '', '| Source | Prompts | Greedy correct | Improved | Greedy incorrect, fixed | No correct candidate | Mean greedy tok/round | Mean selected tok/round |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for src_name, xs in sorted(by.items()):
            g = sum(x['greedy_tokens_per_round'] for x in xs) / len(xs); ch = sum(x['chosen_tokens_per_round'] for x in xs) / len(xs)
            lines.append(f"| {src_name} | {len(xs)} | {sum(1 for x in xs if x['greedy_correct'])} | {sum(1 for x in xs if x['reason']=='improved')} | {sum(1 for x in xs if x['reason']=='greedy-incorrect')} | {sum(1 for x in xs if x['reason']=='no-correct-candidate')} | {g:.3f} | {ch:.3f} |")
        lines.append('')
    (RESULTS / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
