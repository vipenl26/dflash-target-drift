"""E0: headroom of the two drift levers, measured before any training.

E0a (sequence level). Compare the greedy trajectory with relaxed-verification
trajectories and temperature samples on training-partition prompts. Report the
oracle gain: tokens per decoder round of the best correct candidate against
the greedy trajectory. This is the ceiling for sequence-level drift.

E0b (feature side). Optimize a norm-bounded perturbation of the drafter's input
features so the frozen drafter predicts the greedy trajectory better. Report
tokens per round against the relative perturbation size. This bounds what any
feature change could give, before LoRA capacity or output constraints.
"""
import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict

import torch

import common
import levers
from sld_collect import load_prompts, load_models, generate_candidates, select_candidate


def summarize_candidates(cands, selections):
    by_prompt = defaultdict(list)
    for c in cands:
        by_prompt[c['prompt_id']].append(c)
    sel = {s['prompt_id']: s for s in selections}
    report = {}
    for domain in sorted({c['domain'] for c in cands}):
        prompts = [pid for pid, cs in by_prompt.items() if cs[0]['domain'] == domain]
        greedy = {pid: next(c for c in by_prompt[pid] if c['generator'] == 'greedy') for pid in prompts}
        rows = {}
        gen_stats = defaultdict(lambda: defaultdict(list))
        for pid in prompts:
            g = greedy[pid]
            for c in by_prompt[pid]:
                key = c['generator'] if c['generator'] == 'greedy' else (
                    f"relaxed-{c['delta']}" if c['generator'] == 'relaxed' else f"sample-T{c['temperature']}")
                s = gen_stats[key]
                s['tokens_per_round'].append(c['strict']['tokens_per_round'])
                s['gain'].append(c['strict']['tokens_per_round'] - g['strict']['tokens_per_round'])
                s['correct'].append(1.0 if c['check'].get('passed') else 0.0 if c['check'].get('passed') is False else float('nan'))
                s['completed'].append(1.0 if c['completed'] else 0.0)
                s['length_ratio'].append(c['output_tokens'] / max(g['output_tokens'], 1))
                s['non_greedy_per_100'].append(100 * c['strict']['non_greedy_tokens'] / max(c['output_tokens'], 1))
                s['mean_logprob'].append(c['strict']['mean_logprob'])
        for key, s in gen_stats.items():
            rows[key] = {k: round(statistics.fmean(x for x in v if not math.isnan(x)), 4) if any(not math.isnan(x) for x in v) else None
                         for k, v in s.items()}
            rows[key]['n'] = len(s['tokens_per_round'])
        g_tpr = [greedy[pid]['strict']['tokens_per_round'] for pid in prompts]
        best_correct, best_any, best_relaxed, best_sample = [], [], [], []
        improved = 0
        for pid in prompts:
            cs = by_prompt[pid]
            g = greedy[pid]['strict']['tokens_per_round']
            ok = [c for c in cs if c['check'].get('passed') or domain == 'general']
            lim = lambda c: c['output_tokens'] <= 1.5 * max(greedy[pid]['output_tokens'], 1)
            ok = [c for c in ok if lim(c)]
            best_any.append(max(c['strict']['tokens_per_round'] for c in cs if lim(c)))
            if ok:
                b = max(c['strict']['tokens_per_round'] for c in ok)
                best_correct.append(b)
                improved += b - g >= 0.5
            rel = [c['strict']['tokens_per_round'] for c in ok if c['generator'] == 'relaxed']
            sam = [c['strict']['tokens_per_round'] for c in ok if c['generator'] == 'sample']
            if rel: best_relaxed.append(max(rel) - g)
            if sam: best_sample.append(max(sam) - g)
        chosen = [sel[pid] for pid in prompts if pid in sel]
        report[domain] = dict(
            prompts=len(prompts),
            greedy_tokens_per_round=round(statistics.fmean(g_tpr), 4),
            greedy_correct_rate=rows['greedy'].get('correct'),
            best_correct_tokens_per_round=round(statistics.fmean(best_correct), 4) if best_correct else None,
            best_any_tokens_per_round=round(statistics.fmean(best_any), 4),
            oracle_ratio=round(statistics.fmean(best_correct) / statistics.fmean(g_tpr), 4) if best_correct else None,
            prompts_with_correct_gain_ge_0_5=improved,
            best_relaxed_gain=round(statistics.fmean(best_relaxed), 4) if best_relaxed else None,
            best_sample_gain=round(statistics.fmean(best_sample), 4) if best_sample else None,
            selection_reasons=dict(sorted(((r, sum(1 for s in chosen if s['reason'] == r)) for r in {s['reason'] for s in chosen}))),
            selected_tokens_per_round=round(statistics.fmean(s['chosen_tokens_per_round'] for s in chosen), 4) if chosen else None,
            generators=rows)
    return report


@torch.no_grad()
def _greedy_features(scorer, ids_full):
    out = scorer.base(ids_full, use_cache=False, output_hidden_states=True)
    return levers.features_from_hidden(out.hidden_states, scorer.meta['taps'])


def feature_probe(scorer, cands, cfg, per_domain, seed=17):
    """Bounded adversarial perturbation of drafter inputs; upper bound for feature-side drift."""
    rng = random.Random(seed)
    greedy = [c for c in cands if c['generator'] == 'greedy' and c['output_tokens'] >= 48]
    by_domain = defaultdict(list)
    for c in greedy:
        by_domain[c['domain']].append(c)
    prompts = {r['id']: r for r in load_prompts(cfg['source_run'], ('train',), ('math', 'code', 'general'))}
    results = []
    meta = scorer.meta
    block, mask = meta['block'], meta['mask']
    for domain, items in by_domain.items():
        rng.shuffle(items)
        for c in items[:per_domain]:
            row = prompts[c['prompt_id']]
            ids = torch.tensor([row['input_ids'] + c['output_ids']], device='cuda')
            n = len(row['input_ids'])
            feats = _greedy_features(scorer, ids).detach()
            base_rounds = levers.forced_acceptance(scorer.target, scorer.draft, ids, n, features=feats, meta=meta, eos=scorer.eos)
            record = dict(prompt_id=c['prompt_id'], domain=domain, output_tokens=c['output_tokens'],
                          baseline=levers.rounds_summary(base_rounds, c['output_tokens']), epsilons={})
            starts = levers.block_starts(n, ids.shape[1], block)
            if len(starts) > cfg['e0'].get('probe_blocks', 8):
                starts = sorted(rng.sample(starts, cfg['e0'].get('probe_blocks', 8)))
            labels = levers.block_labels(ids, starts, block)
            norms = feats.float().norm(dim=-1, keepdim=True)
            rms = float(feats.float().pow(2).mean().sqrt())
            for eps in cfg['e0']['probe_epsilons']:
                delta = torch.zeros(feats.shape, device='cuda', dtype=torch.float32, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=rms * eps / 4)
                first = last = None
                for it in range(cfg['e0']['probe_steps']):
                    opt.zero_grad(set_to_none=True)
                    with torch.enable_grad():
                        logits = levers.draft_blocks(scorer.draft, scorer.base.lm_head, scorer.base.model.embed_tokens,
                                                     (feats.float() + delta).to(feats.dtype), ids, starts, block, mask)
                        loss, _, _ = levers.decayed_block_loss(logits, labels, decay=cfg['e0']['decay'])
                        loss.backward()
                    opt.step()
                    with torch.no_grad():
                        scale = (eps * norms / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
                        delta.mul_(scale)
                    first = first if first is not None else float(loss)
                    last = float(loss)
                with torch.no_grad():
                    perturbed = (feats.float() + delta).to(feats.dtype)
                    rounds = levers.forced_acceptance(scorer.target, scorer.draft, ids, n, features=perturbed, meta=meta, eos=scorer.eos)
                record['epsilons'][str(eps)] = dict(levers.rounds_summary(rounds, c['output_tokens']),
                                                    loss_first=first, loss_last=last,
                                                    relative_norm=float((delta.norm(dim=-1, keepdim=True) / norms).mean()))
                del delta, opt, perturbed, rounds
                torch.cuda.empty_cache()
            results.append(record)
            print(json.dumps(dict(probe=c['prompt_id'], base=round(record['baseline']['tokens_per_round'], 3),
                                  **{e: round(v['tokens_per_round'], 3) for e, v in record['epsilons'].items()})), flush=True)
    summary = {}
    for domain in by_domain:
        recs = [r for r in results if r['domain'] == domain]
        if not recs:
            continue
        summary[domain] = dict(prompts=len(recs),
                               baseline_tokens_per_round=round(statistics.fmean(r['baseline']['tokens_per_round'] for r in recs), 4),
                               **{f'eps_{e}': round(statistics.fmean(r['epsilons'][str(e)]['tokens_per_round'] for r in recs), 4)
                                  for e in cfg['e0']['probe_epsilons']})
    return dict(summary=summary, records=results)


def write_markdown(path, headroom, probe, calibration_note):
    lines = ['# E0 headroom: sequence-level and feature-side drift', '']
    lines.append('Tokens per round = output tokens / decoder rounds. The decode speed ratio of two trajectories is approximately the ratio of their tokens per round when round time is constant.')
    lines.append('')
    lines.append('## E0a sequence-level oracle (training-partition prompts)')
    lines.append('')
    lines.append('| Domain | Prompts | Greedy tok/round | Greedy correct | Best correct tok/round | Oracle ratio | Prompts with gain >= 0.5 | Best relaxed gain | Best sample gain |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for d, r in headroom.items():
        lines.append(f"| {d} | {r['prompts']} | {r['greedy_tokens_per_round']} | {r['greedy_correct_rate']} | {r['best_correct_tokens_per_round']} | {r['oracle_ratio']} | {r['prompts_with_correct_gain_ge_0_5']} | {r['best_relaxed_gain']} | {r['best_sample_gain']} |")
    lines.append('')
    lines.append('Per generator (mean over candidates): tokens per round, gain over greedy, correctness rate, length ratio, non-greedy tokens per 100, mean log-probability.')
    lines.append('')
    for d, r in headroom.items():
        lines.append(f'### {d}')
        lines.append('')
        lines.append('| Generator | n | tok/round | gain | correct | completed | length ratio | non-greedy/100 | mean logp |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for g, s in r['generators'].items():
            lines.append(f"| {g} | {s['n']} | {s['tokens_per_round']} | {s['gain']} | {s['correct']} | {s['completed']} | {s['length_ratio']} | {s['non_greedy_per_100']} | {s['mean_logprob']} |")
        lines.append('')
        lines.append(f"Selection reasons: {r['selection_reasons']}; selected tokens per round: {r['selected_tokens_per_round']}.")
        lines.append('')
    lines.append('## E0b feature-side probe (bounded perturbation of drafter inputs, greedy trajectories)')
    lines.append('')
    if probe['summary']:
        eps = [k for k in next(iter(probe['summary'].values())).keys() if k.startswith('eps_')]
        lines.append('| Domain | Prompts | Baseline tok/round | ' + ' | '.join(e.replace('eps_', 'rel. norm ') for e in eps) + ' |')
        lines.append('|---|---:|---:|' + '---:|' * len(eps))
        for d, s in probe['summary'].items():
            lines.append(f"| {d} | {s['prompts']} | {s['baseline_tokens_per_round']} | " + ' | '.join(str(s[e]) for e in eps) + ' |')
    lines.append('')
    lines.append('The probe perturbs the concatenated tap features directly. It is an upper bound for feature-side drift; LoRA must realize the change through the network and keep the target output.')
    lines.append('')
    lines.append(calibration_note)
    path.write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--output-dir', default='results/levers-v1/e0')
    p.add_argument('--skip-probe', action='store_true')
    p.add_argument('--skip-collection', action='store_true')
    a = p.parse_args()
    cfg = json.loads((common.ROOT / a.config).read_text())
    e0 = dict(cfg['e0'])
    out = common.ROOT / a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    scorer = load_models() if not (a.skip_collection and a.skip_probe) else None
    cand_path, sel_path = out / 'candidates.jsonl', out / 'selected.jsonl'
    done = {json.loads(l)['prompt_id'] for l in sel_path.read_text().splitlines()} if sel_path.exists() else set()
    rows = load_prompts(cfg['source_run'], ('train',), ('math', 'code', 'general'), e0['prompts_per_domain'], cfg['seed'])
    rng = random.Random(cfg['seed'])
    started = time.time()
    if not a.skip_collection:
        for i, row in enumerate(rows):
            if row['id'] in done:
                continue
            t0 = time.time()
            cands = generate_candidates(row, scorer, e0, ('greedy', 'relaxed', 'samples'), rng)
            chosen = select_candidate(cands, e0)
            with cand_path.open('a') as f:
                for c in cands:
                    f.write(json.dumps(c) + '\n')
            with sel_path.open('a') as f:
                f.write(json.dumps(chosen) + '\n')
            print(json.dumps(dict(i=i, n=len(rows), prompt=row['id'], reason=chosen['reason'],
                                  greedy_tpr=round(chosen['greedy_tokens_per_round'], 3),
                                  chosen_tpr=round(chosen['chosen_tokens_per_round'], 3),
                                  seconds=round(time.time() - t0, 1), elapsed=round(time.time() - started))), flush=True)
    cands = [json.loads(l) for l in cand_path.read_text().splitlines() if l.strip()]
    selections = [json.loads(l) for l in sel_path.read_text().splitlines() if l.strip()]
    headroom = summarize_candidates(cands, selections)
    probe = dict(summary={}, records=[])
    existing = out / 'headroom.json'
    if existing.exists():
        probe = json.loads(existing.read_text()).get('probe', probe)
    if not a.skip_probe:
        probe = feature_probe(scorer, cands, cfg, e0['probe_prompts_per_domain'], cfg['seed'])
    common.write_json(out / 'headroom.json', dict(config=e0, headroom=headroom, probe=probe,
                                                  prompts_collected=len(selections),
                                                  elapsed_seconds=time.time() - started))
    note = 'KL calibration is reported separately in calibration.json when available.'
    write_markdown(out / 'headroom.md', headroom, probe, note)
    print(json.dumps(dict(headroom=headroom, probe=probe['summary']), indent=1))


if __name__ == '__main__':
    main()
