"""Paired evaluation of an adapter against the original target, one model resident.

Pass 1 (`--reference`): the original target records, for each development
prompt, its greedy output, strict DFlash rounds and timings, correctness, and
a replay of its own trajectory. The record is cached.

Pass 2 (`--adapter`): the adapter is loaded unmerged for exact teacher-forced
drift (adapters disabled supply the reference), then merged in BF16 for
decoding: strict DFlash rounds and timings, greedy output and its agreement with
the cached reference output, correctness, and replay of the reference trajectory
under the adapted features. Only one 4B target is resident at any time, so the
evaluation fits beside another GPU tenant. Timings measured under contention
are provisional.
"""
import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

import common
import levers
import levers_train as T
from mdpd_checks import check_answer
from speculation import speculative


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - t


def drift_unmerged(model, tok, cfg):
    contexts = [json.loads(l) for l in (common.DATA / 'drift-contexts.jsonl').read_text().splitlines()]
    groups = {d: [c for c in contexts if c['domain'] == d] for d in sorted({c['domain'] for c in contexts})}
    ordered = []
    for k in range(max(len(g) for g in groups.values())):
        ordered.extend(g[k] for g in groups.values() if k < len(g))
    acc = defaultdict(lambda: defaultdict(float))
    tails = defaultdict(list)
    for c in ordered[:cfg['drift_limit']]:
        cids = tok(c['text'], return_tensors='pt', truncation=True, max_length=cfg['drift_max_tokens']).input_ids.to('cuda')
        with model.disable_adapter():
            ref_logits = model(cids, use_cache=False).logits[0, :-1].float()
        adp_logits = model(cids, use_cache=False).logits[0, :-1]
        kl = levers.kl_rows(ref_logits, adp_logits)
        flips = ref_logits.argmax(-1).ne(adp_logits.argmax(-1)).float()
        for d in ('all', c['domain']):
            acc[d]['tokens'] += kl.numel(); acc[d]['kl'] += float(kl.sum()); acc[d]['flips'] += float(flips.sum())
            tails[d].extend(kl.cpu().tolist())
        del ref_logits, adp_logits
    drift = {}
    for d, m in acc.items():
        nn = int(m['tokens'])
        top = sorted(tails[d], reverse=True)[:max(1, math.ceil(0.1 * nn))]
        drift[d] = dict(tokens=nn, mean_kl=m['kl'] / nn, tail_kl=sum(top) / len(top), argmax_flip_rate=m['flips'] / nn)
    return drift


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--adapter')
    p.add_argument('--reference', action='store_true', help='Record the original target pass')
    p.add_argument('--reference-file', default='results/levers-v1/reference-dev.json')
    p.add_argument('--output', required=True)
    p.add_argument('--timing-repeats', type=int)
    p.add_argument('--max-new-tokens', type=int)
    p.add_argument('--limit-per-domain', type=int)
    p.add_argument('--skip-drift', action='store_true')
    p.add_argument('--extra-dev', help='JSONL of extra development prompts (id, domain, group, input_ids, answer/test fields)')
    p.add_argument('--draft', help='Trained drafter directory (co-align stages); the reference pass must use the same one')
    a = p.parse_args()
    if bool(a.adapter) == bool(a.reference):
        p.error('Use exactly one of --reference or --adapter')
    full = json.loads((common.ROOT / a.config).read_text())
    cfg = dict(full['eval'])
    repeats = a.timing_repeats or cfg['timing_repeats']
    cap = a.max_new_tokens or cfg['max_new_tokens']
    levers.apply_memory_cap()
    model, tok = common.load_target(a.adapter)
    drift = None
    if a.adapter and not a.skip_drift:
        with torch.inference_mode():
            drift = drift_unmerged(model, tok, cfg)
    if a.adapter:
        model = model.merge_and_unload(safe_merge=True).eval()
    model.requires_grad_(False)
    draft = levers.load_draft(a.draft)
    meta = levers.draft_meta(draft)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    eos_t = torch.tensor(eos_ids, device='cuda')
    table = T.load_prompt_table(full['source_run'])
    dev = T.load_rollouts(full['source_run'], tuple(cfg['dev_partitions']), 0)
    if a.limit_per_domain:
        by = defaultdict(list)
        for r in dev:
            by[r['domain']].append(r)
        dev = [r for d in sorted(by) for r in by[d][:a.limit_per_domain]]
    if a.extra_dev:
        for line in (common.ROOT / a.extra_dev).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            table[row['id']] = row
            dev.append(dict(prompt_id=row['id'], domain=row['domain'], input_ids=row['input_ids'], output_ids=[], completed=None))
    reference = None
    if a.adapter:
        ref_path = common.ROOT / a.reference_file
        if not ref_path.exists():
            raise SystemExit(f'Reference pass missing: {ref_path}')
        reference = {r['prompt_id']: r for r in json.loads(ref_path.read_text())['records']}
    records = []
    started = time.time()
    gen = dict(max_new_tokens=cap, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=eos_ids)
    with torch.inference_mode():
        for i, r in enumerate(dev):
            row = table[r['prompt_id']]
            ids = torch.tensor([r['input_ids']], device='cuda')
            n = ids.shape[1]
            ar_out, _ = timed(lambda: model.generate(ids, attention_mask=torch.ones_like(ids), **gen))
            ar = ar_out[0, n:].tolist()
            speculative(model, draft, ids, cap, eos_t)
            times = []
            for rep in range(repeats):
                (result, trace), seconds = timed(lambda: speculative(model, draft, ids, cap, eos_t))
                times.append(seconds)
            spec_out = result[0, n:].tolist()
            _, ar_seconds = timed(lambda: model.generate(ids, attention_mask=torch.ones_like(ids), **gen))
            completed = bool(ar) and ar[-1] in eos_ids
            correct = None if row['domain'] == 'general' else check_answer(row, tok.decode(ar, skip_special_tokens=True), completed).get('passed')
            rec = dict(prompt_id=r['prompt_id'], domain=row.get('group', row['domain']), check_domain=row['domain'], prompt_tokens=n, ar_output_ids=ar,
                       ar_tokens=len(ar), ar_seconds=ar_seconds, spec_tokens=len(spec_out), spec_rounds=len(trace),
                       tokens_per_round=len(spec_out) / max(len(trace), 1), spec_seconds=statistics.fmean(times),
                       lossless=spec_out == ar, correct=correct, completed=completed)
            if reference is not None:
                ref = reference[r['prompt_id']]
                ref_ids = torch.tensor([r['input_ids'] + ref['ar_output_ids']], device='cuda')
                replay = levers.forced_acceptance(model, draft, ref_ids, n, meta=meta, eos=eos_t)
                prefix = 0
                for x, y in zip(ref['ar_output_ids'], ar):
                    if x != y:
                        break
                    prefix += 1
                rec.update(replay_tokens_per_round=levers.rounds_summary(replay, len(ref['ar_output_ids']))['tokens_per_round'],
                           output_identical=ref['ar_output_ids'] == ar, common_prefix_fraction=prefix / max(len(ref['ar_output_ids']), 1),
                           ref_tokens_per_round=ref['tokens_per_round'], ref_correct=ref['correct'],
                           ref_spec_seconds=ref['spec_seconds'], ref_ar_seconds=ref['ar_seconds'],
                           ref_spec_tokens=ref['spec_tokens'], ref_ar_tokens=ref['ar_tokens'],
                           ref_replay_tokens_per_round=ref.get('replay_tokens_per_round'))
            else:
                own = levers.forced_acceptance(model, draft, torch.tensor([r['input_ids'] + ar], device='cuda'), n, meta=meta, eos=eos_t)
                rec.update(replay_tokens_per_round=levers.rounds_summary(own, len(ar))['tokens_per_round'])
            records.append(rec)
            print(json.dumps(dict(i=i, n=len(dev), prompt=r['prompt_id'], group=rec['domain'], tpr=round(rec['tokens_per_round'], 3),
                                  ref_tpr=round(rec.get('ref_tokens_per_round', float('nan')), 3), correct=rec['correct'],
                                  identical=rec.get('output_identical'), elapsed=round(time.time() - started))), flush=True)
    summary = {}
    domains = sorted({r['domain'] for r in records})
    for d in domains + ['all']:
        rs = [r for r in records if d == 'all' or r['domain'] == d]
        if not rs:
            continue
        checked = [r for r in rs if r['correct'] is not None]
        s = dict(prompts=len(rs), tokens_per_round=statistics.fmean(r['tokens_per_round'] for r in rs),
                 replay_tokens_per_round=statistics.fmean(r['replay_tokens_per_round'] for r in rs),
                 spec_tokens_per_second=sum(r['spec_tokens'] for r in rs) / sum(r['spec_seconds'] for r in rs),
                 ar_tokens_per_second=sum(r['ar_tokens'] for r in rs) / sum(r['ar_seconds'] for r in rs),
                 lossless=sum(r['lossless'] for r in rs), correct=sum(1 for r in checked if r['correct']), checked=len(checked),
                 output_tokens=sum(r['ar_tokens'] for r in rs))
        if reference is not None:
            s.update(ref_tokens_per_round=statistics.fmean(r['ref_tokens_per_round'] for r in rs),
                     ref_replay_tokens_per_round=statistics.fmean(r['ref_replay_tokens_per_round'] for r in rs if r['ref_replay_tokens_per_round'] is not None),
                     ref_spec_tokens_per_second=sum(r['ref_spec_tokens'] for r in rs) / sum(r['ref_spec_seconds'] for r in rs),
                     ref_ar_tokens_per_second=sum(r['ref_ar_tokens'] for r in rs) / sum(r['ref_ar_seconds'] for r in rs),
                     tokens_per_round_ratio=statistics.fmean(r['tokens_per_round'] for r in rs) / statistics.fmean(r['ref_tokens_per_round'] for r in rs),
                     spec_speed_ratio=(sum(r['spec_tokens'] for r in rs) / sum(r['spec_seconds'] for r in rs)) / (sum(r['ref_spec_tokens'] for r in rs) / sum(r['ref_spec_seconds'] for r in rs)),
                     outputs_identical=sum(r['output_identical'] for r in rs),
                     mean_common_prefix=statistics.fmean(r['common_prefix_fraction'] for r in rs),
                     ref_correct=sum(1 for r in checked if r['ref_correct']),
                     regressions=sum(1 for r in checked if r['ref_correct'] and not r['correct']),
                     improvements=sum(1 for r in checked if r['correct'] and not r['ref_correct']))
        summary[d] = s
    snapshot = None
    try:
        import subprocess
        snapshot = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                                  capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception:
        pass
    common.write_json(common.ROOT / a.output, dict(adapter=a.adapter, reference=a.reference, settings=vars(a), summary=summary,
        drift=drift, drift_inference='unmerged_peft_vs_disabled_adapter' if drift else None, records=records,
        gpu_tenants_at_end=snapshot, elapsed_seconds=time.time() - started,
        note='One resident target. Decoding uses the merged BF16 adapter; drift uses the unmerged adapter against adapters disabled. Timings include prefill and host loop and are provisional when the GPU is shared.'))
    print(json.dumps(dict(summary=summary, drift=drift), indent=1))


if __name__ == '__main__':
    main()
