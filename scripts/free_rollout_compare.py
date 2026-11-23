"""Free rollouts (drafter writes alone, no check) with DSpark and DFlash on a few pilot prompts.

Request (user, 2026-11-21): "add a slide to show that dspark drafter has better free rollouts, have two json
files for comparison and do free rollouts on couple of samples".

Free mode, same as scripts/dr_v1_collect.py --mode free: every draft token is kept without a check. The target
only reads each block (it gives the drafter its features) and adds 1 bonus token (its own argmax) after the
block. So per round: 1 current token + k drafter tokens are committed, and the bonus token is the next current.

Arms (one process per drafter, so only one drafter is on the GPU with the target):
* --drafter dspark: official deepseek-ai/dspark_qwen3_4b_block7, k = 7 drafts per round (8 tokens/round).
* --drafter dflash: pinned Qwen3-4B-DFlash-b16, two arms in the same file:
  - dflash-k15: k = 15 drafts per round (16 tokens/round, the pilot setting of slide 4);
  - dflash-k7: the first 7 of the 15 drafts only (8 tokens/round), the same target share as DSpark.

Prompts: rows of the dflash5-free-pilot-v1 prompts.jsonl (the same input_ids as the 18 Nov DFlash free pilot);
default = the six deck examples. Greedy, cap 2,048 new tokens (the pilot cap). No timing.

Per record: output text and ids, output tokens, completed (a stop id within the cap), rounds, target agreement
(share of drafts equal to the target argmax at that position), drafter share (draft tokens / output tokens),
loop flag (scripts/dflash_free_budget.py measure: distinct 32-gram ratio of the last 512 tokens < 0.5) and the
first position of a repeated 16-gram. For dflash-k15 also the first position that differs from the pilot output.

usage:
  free_rollout_compare.py --drafter dspark --output results/dspark-free-compare/dspark-free.json
  free_rollout_compare.py --drafter dflash --output results/dspark-free-compare/dflash-free.json
"""
import common
import argparse
import datetime as dt
import json
import os
from pathlib import Path

import torch
from transformers import AutoModel, DynamicCache

REQUEST = ('user 2026-11-21: dspark vs dflash free rollouts on a couple of samples for a slide; then '
           '"run the rollout on praj, and copy the data" (256 pilot train prompts)')
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
PILOT = common.DATA
DEFAULT_IDS = [
    'nemotron-stem:04ab6827-5b29-4ece-b2ef-182e0cf3313a',  # coal / acid rain (slide 4)
    'nemotron-chat:4638cfa1-b0a8-45ee-8c59-3fc13e18c3b6',  # haunted mansion (slide 5)
    'nemotron-chat:3c956f37-1571-47bc-b476-9edaac40a990',  # quaternion C# (slide 5)
    'nemotron-chat:21d0775b-c8c6-4c08-ad12-bad2c209fc59',  # cell wall (slide 5)
    'nemotron-math:c7de4e79-2c05-4c48-80bc-22dfa062ecc2',  # log limit (slide 5)
    'mbpp:train:102',                                      # remove nested tuples (code)
]


def loop_stats(ids, window=512, n=32, threshold=0.5):
    w = ids[-window:]
    if len(w) < n:
        ratio = 1.0
    else:
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        ratio = len(set(grams)) / len(grams)
    seen, first = {}, None
    for i in range(len(ids) - 16):
        key = tuple(ids[i:i + 16])
        if key in seen:
            first = seen[key]
            break
        seen[key] = i
    return dict(distinct_32gram_ratio=round(ratio, 4), loop=ratio < threshold, first_repeat_16gram=first)


def load_dspark_shared(path, target, device='cuda:0'):
    """load_dspark, but embed_tokens and lm_head use the target's tensors (saves 1.55 GB on a shared GPU).

    The DSpark checkpoint stores both as copies of the Qwen3-4B tied embedding; this is checked bit for bit
    before sharing (on 2026-11-21 both were equal). The state is read on the CPU, so the GPU holds one copy only.
    """
    from pathlib import Path
    from safetensors.torch import load_file
    from dspark_model import DSparkDraft, dspark_config, Qwen3RotaryEmbedding
    config = dspark_config(path)
    config._attn_implementation = 'sdpa'
    state = load_file(str(Path(path) / 'model.safetensors'), device='cpu')
    shared = target.model.embed_tokens.weight
    assert target.lm_head.weight.data_ptr() == shared.data_ptr(), 'target embeddings are not tied'
    reference = shared.detach().cpu()
    for key in ('embed_tokens.weight', 'lm_head.weight'):
        assert torch.equal(state.pop(key), reference), f'{key} differs from the target embedding'
    del reference
    with torch.device('meta'):
        model = DSparkDraft(config)
    embed, head = model.embed_tokens, model.lm_head
    model.embed_tokens, model.lm_head = torch.nn.Identity(), torch.nn.Identity()
    model = model.to_empty(device=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model = model.to(torch.bfloat16)
    del embed, head
    model.embed_tokens, model.lm_head = target.model.embed_tokens, target.lm_head
    model.rotary_emb = Qwen3RotaryEmbedding(config, device=device)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def free_decode(target, propose, features, k, ids, max_new_tokens, eos, mask_id):
    """propose(hidden, tokens, start, positions, dc) -> drafts [1, k]. Returns (output ids, rounds, drafted, matches)."""
    n = ids.shape[1]
    end = n + max_new_tokens
    tokens = torch.full((1, end + 32), mask_id, dtype=torch.long, device=ids.device)
    positions = torch.arange(tokens.shape[1], device=ids.device)[None]
    tc, dc = DynamicCache(), DynamicCache()
    out = target(ids, position_ids=positions[:, :n], past_key_values=tc, use_cache=True,
                 logits_to_keep=1, output_hidden_states=True)
    tokens[:, :n] = ids
    tokens[:, n] = out.logits[:, -1].argmax(-1)
    hidden = features(out.hidden_states)
    start, rounds, drafted, matches = n, 0, 0, 0
    if torch.isin(tokens[0, n:n + 1], eos).any():
        return tokens[0, n:n + 1].tolist(), 0, 0, 0
    while start < end:
        drafts = propose(hidden, tokens, start, positions, dc)
        candidates = torch.cat([tokens[:, start:start + 1], drafts], 1)
        out = target(candidates, position_ids=positions[:, start:start + k + 1], past_key_values=tc,
                     use_cache=True, output_hidden_states=True)
        posterior = out.logits.argmax(-1)
        keep = min(k, end - start - 1)
        matches += int(drafts[0, :keep].eq(posterior[0, :keep]).sum())
        drafted += keep
        tokens[:, start:start + k + 1] = candidates
        tokens[:, start + k + 1] = posterior[:, k]
        rounds += 1
        stops = torch.isin(candidates[0], eos).nonzero(as_tuple=True)[0]
        start += k + 1
        hidden = features(out.hidden_states)
        if len(stops):
            break
    result = tokens[0, n:min(start, end)].tolist()
    eos_set = set(eos.tolist())
    for i, t in enumerate(result):
        if t in eos_set:
            result = result[:i + 1]
            break
    return result, rounds, drafted, matches


def summarize(records):
    """Per arm (and per arm and domain): prompts, stops on its own, loops, mean output tokens, agreement."""
    def cell(rs):
        drafted = sum(r['output_tokens'] * (r['drafter_share'] or 0) for r in rs)
        return dict(prompts=len(rs), completed=sum(r['completed'] for r in rs), loops=sum(r['loop'] for r in rs),
                    completed_without_loop=sum(r['completed'] and not r['loop'] for r in rs),
                    mean_output_tokens=round(sum(r['output_tokens'] for r in rs) / len(rs), 1),
                    at_cap=sum(not r['completed'] for r in rs),
                    target_agreement=round(sum(r['target_agreement'] * r['output_tokens'] * r['drafter_share']
                                               for r in rs if r['target_agreement'] is not None) / drafted, 4)
                    if drafted else None)
    out = {}
    for arm in sorted({r['arm'] for r in records}):
        rs = [r for r in records if r['arm'] == arm]
        out[arm] = dict(all=cell(rs), domains={d: cell([r for r in rs if r['domain'] == d])
                                               for d in sorted({r['domain'] for r in rs})})
    return out


NOTE = ('Free rollouts: every draft token kept without a check; the target gives features + 1 bonus token per round. '
        'Greedy. No timing. target_agreement = share of drafts equal to the target argmax (high for looping text, '
        'since the target also follows a loop). loop = distinct 32-gram ratio of the last 512 tokens < 0.5.')


def merge(a):
    """--merge: read the shard JSONL files (a cut last line is dropped) and write the one JSON file (CPU)."""
    import glob
    records, seen = [], set()
    files = sorted(glob.glob(a.merge))
    for f in files:
        for line in open(f):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (rec['arm'], rec['prompt_id'])
            if key not in seen:
                seen.add(key)
                records.append(rec)
    meta = [json.loads(open(f + '.meta').read()) for f in files if os.path.exists(f + '.meta')]
    common.write_json(a.output, dict(
        note=NOTE, request=REQUEST, drafter=a.drafter, shard_files=[os.path.basename(f) for f in files],
        shard_meta=meta, merged_ist=dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
        summary=summarize(records), records=records))
    print(json.dumps({k: v['all'] for k, v in summarize(records).items()}, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--drafter', choices=('dspark', 'dflash'), required=True)
    p.add_argument('--prompt-ids', default=','.join(DEFAULT_IDS))
    p.add_argument('--partition', choices=('train', 'validation', 'all'),
                   help='use all rows of this partition of the pilot prompts (overrides --prompt-ids)')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--records', help='append one JSON line per record here; done (arm, prompt) pairs are skipped')
    p.add_argument('--merge', help='glob of record JSONL files: merge them into --output (CPU, no decoding)')
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--output')
    a = p.parse_args()
    if a.merge:
        return merge(a)

    started = dt.datetime.now(IST)
    prompts = {}
    for line in (PILOT / 'dflash5-free-pilot-v1' / 'prompts.jsonl').open():
        row = json.loads(line)
        prompts[row['id']] = row
    pilot = {}
    for line in (PILOT / 'dflash5-free-pilot' / 'rollouts.jsonl').open():
        row = json.loads(line)
        pilot[row['prompt_id']] = row['output_ids']
    if a.partition:
        wanted = [pid for pid, row in prompts.items() if a.partition == 'all' or row['partition'] == a.partition]
    else:
        wanted = a.prompt_ids.split(',')
    wanted = wanted[a.shard::a.shards]
    done = set()
    if a.records and os.path.exists(a.records):
        for line in open(a.records):
            try:
                rec = json.loads(line)
                done.add((rec['arm'], rec['prompt_id']))
            except json.JSONDecodeError:
                pass

    target, tok = common.load_target()
    eot = target.generation_config.eos_token_id
    eot = [eot] if isinstance(eot, int) else list(eot)
    eos = torch.tensor(eot, device='cuda')

    arms = []
    if a.drafter == 'dspark':
        draft = load_dspark_shared(str(common.MODELS / 'dspark_qwen3_4b_block7'), target)
        k = draft.block_size

        def propose(hidden, tokens, start, positions, dc):
            return draft.propose(hidden, tokens[:, start], start, positions, dc)[0]
        arms.append(('dspark-k7', propose, draft.target_features, k, draft.mask_token_id))
        source = common.model_source('dspark_qwen3_4b_block7')
    else:
        draft = AutoModel.from_pretrained(common.DRAFT, local_files_only=True, trust_remote_code=True,
                                          torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                          device_map={'': 'cuda:0'}).eval().requires_grad_(False)
        block = draft.block_size
        mask_id = draft.config.dflash_config['mask_token_id']

        def features(hs):
            return torch.cat([hs[i + 1] for i in draft.target_layer_ids], dim=-1)

        def make(kk):
            def propose(hidden, tokens, start, positions, dc):
                cand = tokens[:, start:start + block].clone()
                cand[:, 1:] = mask_id
                h = draft(target_hidden=hidden, noise_embedding=target.model.embed_tokens(cand),
                          position_ids=positions[:, dc.get_seq_length():start + block],
                          past_key_values=dc, use_cache=True, is_causal=False)
                dc.crop(start)
                return target.lm_head(h[:, -block + 1:]).argmax(-1)[:, :kk]
            return propose
        arms.append(('dflash-k15', make(block - 1), features, block - 1, mask_id))
        arms.append(('dflash-k7', make(7), features, 7, mask_id))
        source = common.model_source('Qwen3-4B-DFlash-b16')

    if a.records:
        Path(a.records).parent.mkdir(parents=True, exist_ok=True)
        Path(a.records + '.meta').write_text(json.dumps(dict(
            drafter=a.drafter, drafter_source=source, args=vars(a), prompts=len(wanted),
            started_ist=started.strftime('%Y-%m-%d %H:%M:%S IST'))) + '\n')
    sink = open(a.records, 'a') if a.records else None
    records = []
    for pid in wanted:
        row = prompts[pid]
        ids = torch.tensor([row['input_ids']], device='cuda')
        for name, propose, features, k, mask_id in arms:
            if (name, pid) in done:
                continue
            out, rounds, drafted, matches = free_decode(target, propose, features, k, ids,
                                                        a.max_new_tokens, eos, mask_id)
            completed = bool(out) and out[-1] in eot
            rec = dict(arm=name, prompt_id=pid, domain=row['domain'], partition=row['partition'],
                       prompt=row['prompt'], drafts_per_round=k, output_tokens=len(out), completed=completed,
                       rounds=rounds, target_agreement=round(matches / drafted, 4) if drafted else None,
                       drafter_share=round(drafted / len(out), 4) if out else None,
                       **loop_stats(out), text=tok.decode(out), output_ids=out)
            if name == 'dflash-k15' and pid in pilot:
                ref = pilot[pid]
                diff = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), None)
                if diff is None and len(out) != len(ref):
                    diff = min(len(out), len(ref))
                rec['first_diff_vs_pilot'] = diff
            records.append(rec)
            if sink:
                sink.write(json.dumps(rec, ensure_ascii=False) + '\n')
                sink.flush()
            print(f"{dt.datetime.now(IST):%H:%M:%S} {name} {pid[:40]} tokens={len(out)} completed={completed} "
                  f"loop={rec['loop']}", flush=True)
    if sink:
        sink.close()
    if a.output:
        common.write_json(a.output, dict(
            note=NOTE, request=REQUEST, drafter=a.drafter, drafter_source=source, args=vars(a),
            started_ist=started.strftime('%Y-%m-%d %H:%M:%S IST'),
            finished_ist=dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
            summary=summarize(records), records=records))
    print(f'done {len(records)} records {dt.datetime.now(IST):%Y-%m-%d %H:%M:%S} IST', flush=True)


if __name__ == '__main__':
    main()
