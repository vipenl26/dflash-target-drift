"""Overnight 2026-10-29, Q3 (agent C): plain AUF support against the relaxed support on the same blocks.

No training. For a fixed sample of training rollouts, the script builds the
training blocks as train_drafter.py does (levers.block_starts with a random
offset, at most blocks_per_sequence blocks per sequence, the same seed for
every drafter, so every drafter sees the same blocks). For each drafter it
reports the mean support per block under the plain AUF cut (first mismatch)
and under the relaxed cut (train_drafter.relaxed_walk: gap <= --relax-gap,
at most --relax-max-admit admissions per block, --relax-k-min matches after an
admission), the admitted mismatches per block, and the fraction of blocks with
a longer relaxed support.

Usage: ov_d_support_stats.py --drafter pinned --drafter auf=<dir> [--sequences 256] --output <json>
"""
import argparse
import datetime as dt
import json
import random
import time

import torch

import common
import levers
import levers_train as T
import train_drafter as TD

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return dict(utc=now.isoformat(timespec='seconds'), ist=now.astimezone(IST).isoformat(timespec='seconds'))


def sample_blocks(data, n_sequences, block, blocks_per_sequence, seed):
    """[(rollout, starts)] for a fixed sample; the same for every drafter."""
    rng = random.Random(seed)
    rows = rng.sample(data, min(n_sequences, len(data)))
    out = []
    for r in rows:
        n, length = len(r['input_ids']), len(r['input_ids']) + len(r['output_ids'])
        starts = levers.block_starts(n, length, block, rng.randrange(block))
        if len(starts) > blocks_per_sequence:
            starts = sorted(rng.sample(starts, blocks_per_sequence))
        if starts:
            out.append((r, starts))
    return out


@torch.inference_mode()
def measure(target, draft, meta, blocks, gap, max_admit, k_min):
    base = levers.base_of(target)
    sums = dict(blocks=0, support_auf=0.0, support_relaxed=0.0, admitted=0.0, longer=0.0, valid=0.0,
                strict_accepted=0.0, relaxed_accepted=0.0)
    for r, starts in blocks:
        ids = torch.tensor([r['input_ids'] + r['output_ids']], device='cuda')
        out = base.model(ids, use_cache=False, output_hidden_states=True)
        feats = levers.features_from_hidden(out.hidden_states, meta['taps'])
        tlogp = TD.target_block_logp(out.last_hidden_state, base.lm_head, starts, meta['block'] - 1)
        del out
        logits = levers.draft_blocks(draft, base.lm_head, base.model.embed_tokens, feats, ids, starts, meta['block'],
                                     meta['mask'])
        labels = levers.block_labels(ids, starts, meta['block'])
        valid = labels.ne(-100)
        argmax = logits.argmax(-1)
        match = argmax.eq(labels) & valid
        g = (tlogp.max(-1).values - tlogp.gather(-1, argmax[..., None])[..., 0]).clamp_min(0)
        keep, admitted = TD.relaxed_walk(match, g, valid, gap, max_admit, k_min)
        keep_auf, _ = TD.relaxed_walk(match, g, valid, gap, 0, k_min)
        # Accepted draft tokens: the support minus its last position when that position is the stop (a mismatch).
        stop = keep & ~match & ~admitted
        stop_auf = keep_auf & ~match
        sums['blocks'] += len(starts)
        sums['support_auf'] += float(keep_auf.sum())
        sums['support_relaxed'] += float(keep.sum())
        sums['admitted'] += float(admitted.sum())
        sums['longer'] += float((keep.sum(1) > keep_auf.sum(1)).sum())
        sums['valid'] += float(valid.sum())
        sums['strict_accepted'] += float(keep_auf.sum() - stop_auf.sum())
        sums['relaxed_accepted'] += float(keep.sum() - stop.sum())
    b = max(sums['blocks'], 1)
    return dict(blocks=sums['blocks'], sequences=len(blocks),
                support_auf_per_block=sums['support_auf'] / b, support_relaxed_per_block=sums['support_relaxed'] / b,
                support_ratio=sums['support_relaxed'] / max(sums['support_auf'], 1.0),
                admitted_per_block=sums['admitted'] / b, blocks_with_longer_support=sums['longer'] / b,
                valid_positions_per_block=sums['valid'] / b,
                accepted_strict_per_block=sums['strict_accepted'] / b,
                accepted_relaxed_per_block=sums['relaxed_accepted'] / b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/co-align-v1.json')
    p.add_argument('--source-run', default='co-align-v1')
    p.add_argument('--drafter', action='append', required=True, help='name=<dir>, or "pinned"')
    p.add_argument('--sequences', type=int, default=256)
    p.add_argument('--seed', type=int, default=29)
    p.add_argument('--relax-gap', type=float, default=4.0)
    p.add_argument('--relax-max-admit', type=int, default=2)
    p.add_argument('--relax-k-min', type=int, default=1)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    cfg = json.loads((common.ROOT / a.config).read_text())['drafter']
    started = time.time()
    target, _ = common.load_target()
    target.requires_grad_(False)
    data = [r for r in T.load_rollouts(a.source_run, ('train',), 0)
            if len(r['input_ids']) + len(r['output_ids']) <= cfg['max_context_tokens'] and len(r['output_ids']) >= 8]
    results = {}
    blocks = None
    for spec in a.drafter:
        name, _, path = spec.partition('=')
        draft = levers.load_draft(path or None)
        meta = levers.draft_meta(draft)
        if blocks is None:
            blocks = sample_blocks(data, a.sequences, meta['block'], cfg['blocks_per_sequence'], a.seed)
        results[name] = dict(path=path or str(common.DRAFT),
                             **measure(target, draft, meta, blocks, a.relax_gap, a.relax_max_admit, a.relax_k_min))
        print(json.dumps({name: results[name]}), flush=True)
        del draft
        torch.cuda.empty_cache()
    out = dict(kind='ov_d-support-stats', time=stamp(), source_run=a.source_run, sequences=a.sequences, seed=a.seed,
               relax=dict(gap=a.relax_gap, max_admit=a.relax_max_admit, k_min=a.relax_k_min, ledger='not modelled'),
               drafters=results, seconds=time.time() - started,
               note='Same blocks for every drafter. Teacher forcing: the target is conditioned on the label prefix.')
    common.write_json(common.ROOT / a.output if not a.output.startswith('/') else a.output, out)


if __name__ == '__main__':
    main()
