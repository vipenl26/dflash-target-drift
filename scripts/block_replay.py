"""Paired block replay: a position-level, generation-free measurement of a layer-34/35 adapter.

The strict DFlash decoder accepts a draft token when it equals the target's
argmax at that position. An adapter that lives in layers 34 and 35 is never
seen by the drafter (it taps layers 1, 9, 17, 25, 33), so the draft block at a
given prefix is the same for the original and the adapted target. The two
targets can therefore be compared on identical (prefix, draft block) pairs:
one forward per block, no generation, no sampling noise.

Pass 1, ``--reference``: with the original target, walk each prompt's stored
trajectory as the strict decoder would (forced acceptance), record every block
start with its draft tokens, verify each block once, and store the original's
argmax at the 16 block positions and the log-probability gap of every draft
token. The result is the block cache for that prompt set.

Pass 2, ``--adapter`` (one or more): re-verify every cached block with the
adapted target (merged in BF16, as deployed) and compare position by position:
blocks and tokens gained (the original rejected a draft token, the adapter
accepts it; counted by the gap tier of that token), blocks and tokens lost
(the adapter rejects a token the original accepted), the per-position hazard
before and after, the block-level tokens per round with a paired bootstrap
interval over prompts, and, over every position of every block, the recall of
the original's mismatches by gap tier and the fraction of its matches kept.

Positions beyond the trajectory's length are verified but not counted
(``available`` per block), so every counted decision lies on the original
target's path. The real decoder diverges after the first changed decision, so
this is a one-step measurement of the hazard, not a substitute for the paired
decode evaluation; it is far more precise and needs no generation.

Prompt sources: a levers reference file (``--source levers``: the development
prompts with their AR outputs) or an official-evaluator directory
(``--source dflash``: the benchmark prompts with their DFlash outputs; prompt
ids are rebuilt with the chat template and checked against the stored hashes;
multi-turn sets contribute their first turn only).
"""
import argparse
import hashlib
import json
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import torch

import common
import levers

TIERS = (0.5, 1.0, 2.0, 4.0)
TIER_NAMES = ('<=0.5', '<=1', '<=2', '<=4', '>4')


def tier_of(gap):
    for limit, name in zip(TIERS, TIER_NAMES):
        if gap <= limit:
            return name
    return TIER_NAMES[-1]


def implied_tau(hazard, positions=15):
    """Tokens per round for a constant per-position rejection probability."""
    if hazard <= 0:
        return 1.0 + positions
    q = 1.0 - hazard
    return 1.0 + q * (1.0 - q ** positions) / hazard


# ---------------------------------------------------------------------------
# Prompt sources
# ---------------------------------------------------------------------------

def prompts_from_levers(reference_file, config_path, extra_dev=None):
    import levers_train as T
    ref = json.loads((common.ROOT / reference_file).read_text())
    full = json.loads((common.ROOT / config_path).read_text())
    table = T.load_prompt_table(full['source_run'])
    extra = extra_dev or (ref.get('settings') or {}).get('extra_dev')
    if extra:
        for line in (common.ROOT / extra).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                table[row['id']] = row
    prompts = []
    for r in ref['records']:
        row = table[r['prompt_id']]
        prompts.append(dict(prompt_id=r['prompt_id'], group=r['domain'], input_ids=list(row['input_ids']),
                            output_ids=list(r['ar_output_ids'])))
    return prompts, dict(source='levers', reference_file=str(reference_file), extra_dev=extra)


def prompts_from_dflash(dflash_dir, datasets, tok):
    """Benchmark prompts of an official-evaluator run, first turn, paired with their DFlash outputs by input hash."""
    d = common.ROOT / dflash_dir
    prompts, skipped = [], []
    for name in datasets:
        records = json.loads((d / f'{name}.json').read_text())['records']
        by_hash = {r['input_hash']: r for r in records if r.get('mode') == 'dflash'}
        for k, item in enumerate(json.loads((d / f'{name}-prompts.json').read_text())):
            text = tok.apply_chat_template([{'role': 'user', 'content': item['turns'][0]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(text, return_tensors='pt')
            rec = by_hash.get(hashlib.sha256(ids.numpy().tobytes()).hexdigest())
            if rec is None:
                skipped.append(f'{name}:{k}')
                continue
            prompts.append(dict(prompt_id=f'{name}:{k}', group=name, input_ids=ids[0].tolist(),
                                output_ids=list(rec['output_ids'])))
    return prompts, dict(source='dflash', dflash_dir=str(dflash_dir), datasets=list(datasets), skipped=skipped)


# ---------------------------------------------------------------------------
# Blocks along a trajectory, and their verification
# ---------------------------------------------------------------------------

@torch.no_grad()
def trajectory_blocks(target, draft, ids, n_prompt, meta, eos=None):
    """Block starts and draft tokens along a fixed trajectory, placed as forced acceptance places them.

    Returns a list of dict(start, drafts[block-1], available, forced_accepted).
    """
    base = levers.base_of(target)
    out = base.model(ids, use_cache=False, output_hidden_states=True)
    feats = levers.features_from_hidden(out.hidden_states, meta['taps'])
    length = ids.shape[1]
    ended = eos is not None and bool(torch.isin(ids[0, -1], eos).item())
    limit = length - 1 if ended else length
    blocks = []
    start = n_prompt
    while start < limit:
        proposed = levers.draft_propose(draft, base.lm_head, base.model.embed_tokens, feats, ids[0, start], start,
                                        meta['block'], meta['mask'])
        truth = ids[0, start + 1:start + meta['block']]
        m = truth.numel()
        accepted = int(proposed[:m].eq(truth).long().cumprod(0).sum().item())
        blocks.append(dict(start=start, drafts=proposed.tolist(), available=m, forced_accepted=accepted))
        start += accepted + 1
    return blocks


@torch.no_grad()
def verify_blocks(target, ids, blocks, block):
    """Verify every cached block with `target`: one forward per block on the trajectory's KV cache.

    The cache is filled once up to the largest block start and cropped to each
    start in descending order, so each block sees exactly the committed prefix.
    Returns, per block, dict(argmax[block], gap[block-1]) where gap[i] is the
    log-probability distance of draft i below the model's argmax at that position.
    """
    from transformers import DynamicCache
    if not blocks:
        return []
    base = levers.base_of(target)
    device = ids.device
    positions = torch.arange(ids.shape[1] + block, device=device)[None]
    max_start = max(b['start'] for b in blocks)
    cache = DynamicCache()
    base(ids[:, :max_start], position_ids=positions[:, :max_start], past_key_values=cache, use_cache=True,
         logits_to_keep=1)
    results = [None] * len(blocks)
    for k in sorted(range(len(blocks)), key=lambda i: blocks[i]['start'], reverse=True):
        b = blocks[k]
        s = b['start']
        cache.crop(s)
        cand = torch.tensor([[int(ids[0, s])] + list(b['drafts'])], device=device)
        out = base(cand, position_ids=positions[:, s:s + block], past_key_values=cache, use_cache=True)
        logp = out.logits[0].float().log_softmax(-1)
        argmax = logp.argmax(-1)
        best = logp.gather(-1, argmax[:, None])[:, 0]
        draft_logp = logp[:-1].gather(-1, cand[0, 1:, None])[:, 0]
        gap = (best[:-1] - draft_logp).clamp_min(0)
        results[k] = dict(argmax=argmax.tolist(), gap=[round(float(g), 4) for g in gap])
    return results


def accepted_count(matches):
    k = 0
    for x in matches:
        if not x:
            break
        k += 1
    return k


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------

def block_outcome(block, orig, new):
    """Compare the original's and the adapter's decisions on one block (positions < available)."""
    m = block['available']
    drafts = block['drafts'][:m]
    om = [d == a for d, a in zip(drafts, orig['argmax'][:m])]
    nm = [d == a for d, a in zip(drafts, new['argmax'][:m])]
    ao, an = accepted_count(om), accepted_count(nm)
    out = dict(available=m, acc_orig=ao, acc_new=an, gained=max(an - ao, 0), lost=max(ao - an, 0),
               gain_tier=tier_of(orig['gap'][ao]) if an > ao else None,
               recall={t: [0, 0] for t in TIER_NAMES}, kept=[0, 0])
    for i in range(m):
        if om[i]:
            out['kept'][1] += 1
            out['kept'][0] += int(nm[i])
        else:
            t = tier_of(orig['gap'][i])
            out['recall'][t][1] += 1
            out['recall'][t][0] += int(nm[i])
    return out


def _bootstrap_ratio(prompt_sums, draws=1000, seed=17):
    rng = random.Random(seed)
    n = len(prompt_sums)
    vals = []
    for _ in range(draws):
        o = a = 0.0
        for _ in range(n):
            s = prompt_sums[rng.randrange(n)]
            o += s[0]
            a += s[1]
        vals.append(a / o if o else 1.0)
    vals.sort()
    return [vals[int(0.025 * draws)], vals[min(draws - 1, int(0.975 * draws))]]


def aggregate(prompt_records):
    """Summaries per group and overall from per-prompt lists of block outcomes."""
    summary = {}
    groups = sorted({r['group'] for r in prompt_records}) + ['all']
    for g in groups:
        rs = [r for r in prompt_records if g == 'all' or r['group'] == g]
        blocks = [o for r in rs for o in r['outcomes']]
        n = len(blocks)
        if n == 0:
            continue
        acc_o = sum(o['acc_orig'] for o in blocks)
        acc_n = sum(o['acc_new'] for o in blocks)
        rej_o = sum(1 for o in blocks if o['acc_orig'] < o['available'])
        rej_n = sum(1 for o in blocks if o['acc_new'] < o['available'])
        tried_o, tried_n = acc_o + rej_o, acc_n + rej_n
        hz_o = rej_o / tried_o if tried_o else 0.0
        hz_n = rej_n / tried_n if tried_n else 0.0
        recall = {}
        for t in TIER_NAMES:
            hit = sum(o['recall'][t][0] for o in blocks)
            total = sum(o['recall'][t][1] for o in blocks)
            recall[t] = dict(hit=hit, total=total, rate=(hit / total) if total else None)
        kept = sum(o['kept'][0] for o in blocks)
        kept_total = sum(o['kept'][1] for o in blocks)
        prompt_sums = [(sum(o['acc_orig'] for o in r['outcomes']) + len(r['outcomes']),
                        sum(o['acc_new'] for o in r['outcomes']) + len(r['outcomes'])) for r in rs if r['outcomes']]
        summary[g] = dict(
            prompts=len(rs), blocks=n, positions=sum(o['available'] for o in blocks),
            tokens_per_round_orig=1 + acc_o / n, tokens_per_round_new=1 + acc_n / n,
            ratio=(acc_n + n) / (acc_o + n), ratio_ci=_bootstrap_ratio(prompt_sums),
            hazard_orig=hz_o, hazard_new=hz_n, hazard_ratio=(hz_n / hz_o) if hz_o else None,
            implied_tau_orig=implied_tau(hz_o), implied_tau_new=implied_tau(hz_n),
            blocks_gained=sum(1 for o in blocks if o['gained']), tokens_gained=sum(o['gained'] for o in blocks),
            blocks_lost=sum(1 for o in blocks if o['lost']), tokens_lost=sum(o['lost'] for o in blocks),
            gained_by_tier={t: sum(1 for o in blocks if o['gain_tier'] == t) for t in TIER_NAMES},
            mismatch_recall_by_tier=recall,
            matches_kept=dict(kept=kept, total=kept_total, rate=(kept / kept_total) if kept_total else None))
    return summary


def replay_cache(target, cache, label=None, started=None):
    """Pass 2 core: verify every cached block with `target` and return per-prompt outcome records."""
    block = cache['meta']['block']
    device = next(levers.base_of(target).parameters()).device
    records = []
    for i, pr in enumerate(cache['prompts']):
        ids = torch.tensor([pr['ids']], device=device)
        verified = verify_blocks(target, ids, pr['blocks'], block)
        outcomes = [block_outcome(b, dict(argmax=b['orig_argmax'], gap=b['orig_gap']), v)
                    for b, v in zip(pr['blocks'], verified)]
        records.append(dict(prompt_id=pr['prompt_id'], group=pr['group'], blocks=len(outcomes),
                            acc_orig=sum(o['acc_orig'] for o in outcomes), acc_new=sum(o['acc_new'] for o in outcomes),
                            tokens_gained=sum(o['gained'] for o in outcomes), tokens_lost=sum(o['lost'] for o in outcomes),
                            outcomes=outcomes))
        if label is not None:
            print(json.dumps(dict(adapter=label, i=i, n=len(cache['prompts']), prompt=pr['prompt_id'], blocks=len(outcomes),
                                  acc_orig=records[-1]['acc_orig'], acc_new=records[-1]['acc_new'],
                                  elapsed=round(time.time() - started) if started else None)), flush=True)
    return records


def limit_per_group(prompts, limit):
    """The first `limit` prompts of each group, in the given order (--limit in pass 1 and pass 2)."""
    per = defaultdict(int)
    kept = []
    for pr in prompts:
        if per[pr['group']] < limit:
            kept.append(pr)
            per[pr['group']] += 1
    return kept


def compact(records):
    """Per-prompt records without the per-position tallies (the JSON stays small)."""
    out = []
    for r in records:
        rr = {k: v for k, v in r.items() if k != 'outcomes'}
        rr['blocks_detail'] = [[o['acc_orig'], o['acc_new'], o['available'], o['gain_tier']] for o in r['outcomes']]
        out.append(rr)
    return out


# ---------------------------------------------------------------------------
# Summaries over many outputs
# ---------------------------------------------------------------------------

def summarize(paths):
    files = []
    for p in paths:
        p = common.ROOT / p
        files.extend(sorted(p.glob('*.json')) if p.is_dir() else [p])
    lines = ['| Adapter | Prompt set | Group | Blocks | Tok/round orig -> new | Ratio (95%) | Hazard orig -> new | Gained blocks (<=1 / <=2 / <=4 / >4) | Lost blocks | Recall <=1 | Recall <=2 | Matches kept |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for f in files:
        d = json.loads(f.read_text())
        if 'summary' not in d or 'adapter_name' not in d:
            continue
        for g, s in d['summary'].items():
            if g != 'all' and len(d['summary']) > 6:
                continue
            gt = s['gained_by_tier']
            r1, r2 = s['mismatch_recall_by_tier']['<=1'], s['mismatch_recall_by_tier']['<=2']
            lines.append(f"| {d['adapter_name']} | {d['cache_name']} | {g} | {s['blocks']} | "
                         f"{s['tokens_per_round_orig']:.3f} -> {s['tokens_per_round_new']:.3f} | "
                         f"{s['ratio']:.3f} ({s['ratio_ci'][0]:.3f}-{s['ratio_ci'][1]:.3f}) | "
                         f"{s['hazard_orig']:.3f} -> {s['hazard_new']:.3f} | "
                         f"{s['blocks_gained']} ({gt['<=0.5'] + gt['<=1']} / {gt['<=2']} / {gt['<=4']} / {gt['>4']}) | {s['blocks_lost']} | "
                         f"{r1['hit']}/{r1['total']} | {r2['hit']}/{r2['total']} | "
                         f"{s['matches_kept']['kept']}/{s['matches_kept']['total']} |")
    return '\n'.join(lines)


def gpu_tenants():
    try:
        return subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--source', choices=['levers', 'dflash'], default='levers')
    p.add_argument('--reference-file', default='results/levers-v1/reference-dev-x.json',
                   help='levers source: the evaluator reference pass whose prompts and AR outputs define the trajectories')
    p.add_argument('--extra-dev', help='levers source: override the extra development prompt file recorded in the reference')
    p.add_argument('--dflash-dir', default='results/dflash-baseline-vipen-3090')
    p.add_argument('--datasets', nargs='+', default=['gsm8k', 'math500', 'humaneval', 'mbpp', 'mt-bench'])
    p.add_argument('--cache', help='Block cache JSON: written by --reference, read by --adapter')
    p.add_argument('--reference', action='store_true', help='Pass 1: build the block cache with the original target')
    p.add_argument('--adapter', nargs='*', default=[], help='Pass 2: adapter directories to replay against the cache')
    p.add_argument('--output-dir', default='results/levers-v1/block-replay')
    p.add_argument('--no-merge', action='store_true', help='Keep the adapter unmerged (exact LoRA forward instead of merged BF16 weights)')
    p.add_argument('--skip-missing', action='store_true', help='Skip adapters whose directory does not exist')
    p.add_argument('--skip-existing', action='store_true', help='Skip adapters whose output file already exists')
    p.add_argument('--limit', type=int, help='Prompts per group (quick checks; pass 1: prompts built, pass 2: cached prompts replayed)')
    p.add_argument('--summarize', nargs='*', help='Collect outputs (JSON files or directories) into a markdown table and exit')
    p.add_argument('--summary-output', help='With --summarize: also write the table to this file')
    p.add_argument('--draft', help='Trained drafter directory (co-align stages); cache and replay must use the same one')
    a = p.parse_args()
    if a.summarize is not None:
        table = summarize(a.summarize)
        print(table)
        if a.summary_output:
            out = common.ROOT / a.summary_output
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(table + '\n')
        return
    if not a.cache or a.reference == bool(a.adapter):
        p.error('Use --cache with exactly one of --reference or --adapter')
    cache_path = common.ROOT / a.cache
    started = time.time()
    levers.apply_memory_cap()

    if a.reference:
        model, tok = common.load_target()
        model.requires_grad_(False)
        draft = levers.load_draft(a.draft)
        meta = levers.draft_meta(draft)
        eos = model.generation_config.eos_token_id
        eos_t = torch.tensor([eos] if isinstance(eos, int) else list(eos), device='cuda')
        if a.source == 'levers':
            prompts, source = prompts_from_levers(a.reference_file, a.config, a.extra_dev)
        else:
            prompts, source = prompts_from_dflash(a.dflash_dir, a.datasets, tok)
        if a.limit:
            prompts = limit_per_group(prompts, a.limit)
        cache = dict(source=source, settings=vars(a), meta=meta, target_source=common.model_source('Qwen3-4B'),
                     draft_source=common.model_source('Qwen3-4B-DFlash-b16'), prompts=[])
        agree = total = 0
        with torch.inference_mode():
            for i, pr in enumerate(prompts):
                ids = torch.tensor([pr['input_ids'] + pr['output_ids']], device='cuda')
                n = len(pr['input_ids'])
                blocks = trajectory_blocks(model, draft, ids, n, meta, eos_t)
                verified = verify_blocks(model, ids, blocks, meta['block'])
                for b, v in zip(blocks, verified):
                    b.update(orig_argmax=v['argmax'], orig_gap=v['gap'])
                    replay = accepted_count(d == x for d, x in zip(b['drafts'][:b['available']], v['argmax']))
                    agree += int(replay == b['forced_accepted'])
                    total += 1
                cache['prompts'].append(dict(prompt_id=pr['prompt_id'], group=pr['group'], n_prompt=n,
                                             ids=ids[0].tolist(), blocks=blocks))
                print(json.dumps(dict(i=i, n=len(prompts), prompt=pr['prompt_id'], group=pr['group'], blocks=len(blocks),
                                      tokens=len(pr['output_ids']), elapsed=round(time.time() - started))), flush=True)
        cache.update(blocks=total, replay_matches_forced=(agree / total) if total else None,
                     elapsed_seconds=time.time() - started, gpu_tenants_at_end=gpu_tenants())
        common.write_json(cache_path, cache)
        print(json.dumps(dict(cache=str(cache_path), prompts=len(prompts), blocks=total,
                              replay_matches_forced=cache['replay_matches_forced'], skipped=source.get('skipped'))), flush=True)
        return

    cache = json.loads(cache_path.read_text())
    cache_name = cache_path.stem
    if a.limit:  # pass 2 quick check (2026-11-20): the first L cached prompts of each group
        cache['prompts'] = limit_per_group(cache['prompts'], a.limit)
    out_dir = common.ROOT / a.output_dir
    for adapter in a.adapter:
        adir = Path(adapter)
        name = adir.parent.name if adir.name == 'adapter' else adir.name
        out_path = out_dir / f'{name}--{cache_name}.json'
        if a.skip_existing and out_path.exists():
            print(json.dumps(dict(skip=str(out_path), reason='exists')), flush=True)
            continue
        if not adir.exists():
            if a.skip_missing:
                print(json.dumps(dict(skip=adapter, reason='missing')), flush=True)
                continue
            raise SystemExit(f'Adapter missing: {adapter}')
        t0 = time.time()
        model, tok = common.load_target(adapter)
        if not a.no_merge:
            model = model.merge_and_unload(safe_merge=True).eval()
        model.requires_grad_(False)
        with torch.inference_mode():
            records = replay_cache(model, cache, label=name, started=t0)
        summary = aggregate(records)
        common.write_json(out_path, dict(adapter=adapter, adapter_name=name, cache=str(cache_path), cache_name=cache_name,
                                         merged=not a.no_merge, settings=vars(a), summary=summary, records=compact(records),
                                         elapsed_seconds=time.time() - t0, gpu_tenants_at_end=gpu_tenants()))
        s = summary['all']
        print(json.dumps(dict(adapter=name, cache=cache_name, blocks=s['blocks'], ratio=round(s['ratio'], 4),
                              ci=[round(x, 4) for x in s['ratio_ci']], hazard=[round(s['hazard_orig'], 4), round(s['hazard_new'], 4)],
                              gained=s['blocks_gained'], lost=s['blocks_lost'], output=str(out_path))), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
