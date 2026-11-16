"""Overnight 2026-10-29, target line: draftability of a fixed text.

Draftability = tokens per round of a fixed text (prompt + response) under the pinned DFlash drafter, with the
original target's features on that text. It is the block replay of levers.forced_acceptance (scripts/levers.py,
used by block_replay.trajectory_blocks):

1. One target forward pass over the text gives the tapped hidden states (the drafter's features).
2. Sequential greedy block rounds: a round starts at position s (the first response position for the first
   round). The drafter proposes block-1 tokens from the features of positions < s and the token at s.
   The round accepts the longest proposal prefix that equals the text, plus 1 bonus token (the next text
   token). The next round starts at s + accepted + 1.
3. A text that ends with a stop id gets no round at its final position (the decoder stops once the stop
   token is committed). A text without a stop id runs to its end.

Per text: rounds R, accepted draft tokens per round, committed = sum(accepted + 1), output_tokens L.
Tokens per round = committed / R (the vd-v1 definition: sum of acceptance lengths over rounds).

Speed. The drafter's context keys and values depend only on the projected features of each context position
(hidden_norm(fc(features)) goes to every drafter layer), so this module computes them once per text and every
layer. Each round then runs the drafter only on its 16 block tokens. Texts run in lockstep batches: one block
per text per step, with an attention mask that hides the context at positions >= s of each text. The
computation is the drafter's own forward (same modules, same RoPE, same attention function); only the order of
the operations differs, so BF16 results can differ in rare near-ties.

Checks:
- tests/test_ov_t_draftability.py (CPU, tiny models, float32): equal to levers.forced_acceptance round by round.
- --check-fullset (GPU): replay the target's own strict DFlash outputs (results/vd-v1-fullset/strict) and compare
  the rounds with the real decoder's rounds (pre-registered tolerance: pooled tokens per round within 1 %).
"""
import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import torch

import common
import levers

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
STOP_IDS = (151643, 151645)  # <|endoftext|>, <|im_end|> (vd_v1_correctness.STOP_IDS)


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC | {now.astimezone(IST):%H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


# ---------------------------------------------------------------------------
# Drafter pieces
# ---------------------------------------------------------------------------

def _attention_fn(attn):
    from dflash.model import ALL_ATTENTION_FUNCTIONS, eager_attention_forward
    impl = attn.config._attn_implementation
    return eager_attention_forward if impl == 'eager' else ALL_ATTENTION_FUNCTIONS[impl]


def _mask(allow, dtype, impl):
    """Boolean allow-mask (True = attend) in the form the attention function takes."""
    if impl == 'sdpa':
        return allow
    out = torch.zeros(allow.shape, dtype=dtype, device=allow.device)
    return out.masked_fill(~allow, torch.finfo(dtype).min)


@torch.no_grad()
def context_kv(draft, features, length):
    """Per drafter layer, the context keys and values of positions 0..length-1 (RoPE applied).

    features: (T, S, taps*H) tapped target states, S >= length. Returns a list of (K, V), each (T, kvh, S, hd).
    """
    from dflash.model import rotate_half
    ctx = draft.hidden_norm(draft.fc(features))
    T, S, _ = ctx.shape
    positions = torch.arange(S, device=ctx.device)[None].expand(T, S)
    cos, sin = draft.rotary_emb(ctx, positions)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    out = []
    for layer in draft.layers:
        attn = layer.self_attn
        k = attn.k_proj(ctx).view(T, S, -1, attn.head_dim)
        k = attn.k_norm(k).transpose(1, 2)
        v = attn.v_proj(ctx).view(T, S, -1, attn.head_dim).transpose(1, 2)
        k = (k * cos) + (rotate_half(k) * sin)
        out.append((k, v))
    return out


@torch.no_grad()
def propose(draft, lm_head, embed, kv, tokens, starts, ctx_allow, block, mask_id):
    """Proposals for one block per row: rows b with known token tokens[b] at position starts[b].

    kv: context_kv output (rows = texts). ctx_allow: (T, S) bool, True where a context position is visible.
    Returns (T, block-1) argmax tokens for positions starts+1 .. starts+block-1.
    """
    from dflash.model import rotate_half
    T = tokens.shape[0]
    device = tokens.device
    cand = torch.full((T, block), mask_id, dtype=torch.long, device=device)
    cand[:, 0] = tokens
    h = embed(cand)
    pos = starts[:, None] + torch.arange(block, device=device)[None]
    cos, sin = draft.rotary_emb(h, pos)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    allow = torch.cat([ctx_allow, torch.ones(T, block, dtype=torch.bool, device=device)], dim=1)
    impl = draft.config._attn_implementation
    attn_mask = _mask(allow[:, None, None, :].expand(T, 1, block, allow.shape[1]), h.dtype, impl)
    for layer, (k_ctx, v_ctx) in zip(draft.layers, kv):
        attn = layer.self_attn
        residual = h
        x = layer.input_layernorm(h)
        q = attn.q_norm(attn.q_proj(x).view(T, block, -1, attn.head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(T, block, -1, attn.head_dim)).transpose(1, 2)
        v = attn.v_proj(x).view(T, block, -1, attn.head_dim).transpose(1, 2)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        k = torch.cat([k_ctx, k], dim=2)
        v = torch.cat([v_ctx, v], dim=2)
        out, _ = _attention_fn(attn)(attn, q, k, v, attn_mask, dropout=0.0, scaling=attn.scaling,
                                     sliding_window=attn.sliding_window, is_causal=False)
        h = residual + attn.o_proj(out.reshape(T, block, -1))
        residual = h
        h = residual + layer.mlp(layer.post_attention_layernorm(h))
    h = draft.norm(h)
    return lm_head(h[:, 1:]).argmax(-1)


@torch.no_grad()
def tapped_features(target, ids_list, taps):
    """Tapped hidden states for a list of 1-D LongTensors (right padding, causal: padding is never attended).

    Returns (T, S_max, taps*H)."""
    base = levers.base_of(target)
    device = next(base.parameters()).device
    S = max(int(x.numel()) for x in ids_list)
    pad = torch.zeros(len(ids_list), S, dtype=torch.long, device=device)
    for i, x in enumerate(ids_list):
        pad[i, :x.numel()] = x.to(device)
    out = base.model(pad, use_cache=False, output_hidden_states=True)
    return levers.features_from_hidden(out.hidden_states, taps)


@torch.no_grad()
def score_batch(target, draft, items, meta=None, stop_ids=STOP_IDS):
    """Block replay of a batch of texts in lockstep.

    items: dicts with input_ids (list) and output_ids (list). Returns one dict per item:
    rounds, accepted (list per round), committed, output_tokens, ended (text ends with a stop id),
    tokens_per_round (committed / rounds; None without rounds).
    """
    meta = meta or levers.draft_meta(draft)
    base = levers.base_of(target)
    device = next(base.parameters()).device
    block, mask_id = meta['block'], meta['mask']
    ids_list = [torch.tensor(list(it['input_ids']) + list(it['output_ids']), dtype=torch.long) for it in items]
    feats = tapped_features(target, ids_list, meta['taps'])
    T, S = feats.shape[0], feats.shape[1]
    kv = context_kv(draft, feats, S)
    del feats
    ids = torch.zeros(T, S + block, dtype=torch.long, device=device)
    lengths = torch.tensor([x.numel() for x in ids_list], device=device)
    for i, x in enumerate(ids_list):
        ids[i, :x.numel()] = x.to(device)
    stops = set(stop_ids)
    ended = [bool(it['output_ids']) and int(it['output_ids'][-1]) in stops for it in items]
    limit = torch.tensor([int(n) - 1 if e else int(n) for n, e in zip(lengths.tolist(), ended)], device=device)
    start = torch.tensor([len(it['input_ids']) for it in items], device=device)
    accepted = [[] for _ in items]
    positions = torch.arange(S, device=device)[None]
    lm_head, embed = base.lm_head, base.model.embed_tokens
    steps = 0
    while True:
        active = start < limit
        if not bool(active.any()):
            break
        safe = torch.minimum(start, lengths - 1)
        tokens = ids.gather(1, safe[:, None])[:, 0]
        proposals = propose(draft, lm_head, embed, kv, tokens, safe, positions < safe[:, None], block, mask_id)
        truth = ids.gather(1, safe[:, None] + 1 + torch.arange(block - 1, device=device)[None])
        avail = (lengths - 1 - safe).clamp(min=0, max=block - 1)
        inside = torch.arange(block - 1, device=device)[None] < avail[:, None]
        match = (proposals.eq(truth) & inside).long().cumprod(1).sum(1)
        for i in active.nonzero(as_tuple=True)[0].tolist():
            accepted[i].append(int(match[i]))
        start = torch.where(active, start + match + 1, start)
        steps += 1
    out = []
    for it, acc, e in zip(items, accepted, ended):
        committed = sum(a + 1 for a in acc)
        out.append(dict(rounds=len(acc), accepted=acc, committed=committed, output_tokens=len(it['output_ids']),
                        ended=e, tokens_per_round=(committed / len(acc)) if acc else None))
    return out


def batches(items, max_tokens, max_texts):
    """Index batches of similar total length (sorted), each at most max_tokens padded tokens and max_texts texts."""
    order = sorted(range(len(items)), key=lambda i: len(items[i]['input_ids']) + len(items[i]['output_ids']))
    batch, longest = [], 0
    for i in order:
        n = len(items[i]['input_ids']) + len(items[i]['output_ids'])
        if batch and (max(longest, n) * (len(batch) + 1) > max_tokens or len(batch) >= max_texts):
            yield batch
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, n)
    if batch:
        yield batch


def score_texts(target, draft, items, meta=None, max_tokens=24000, max_texts=48, progress=None, stop_ids=STOP_IDS):
    """score_batch over many texts in length-sorted batches; results in the input order."""
    results = [None] * len(items)
    done = 0
    started = time.time()
    for idx in batches(items, max_tokens, max_texts):
        res = score_batch(target, draft, [items[i] for i in idx], meta, stop_ids)
        for i, r in zip(idx, res):
            results[i] = r
        done += len(idx)
        if progress:
            progress(done, len(items), time.time() - started)
    return results


def pooled(results):
    """Pooled tokens per round: sum of committed tokens over sum of rounds."""
    rounds = sum(r['rounds'] for r in results)
    return sum(r['committed'] for r in results) / rounds if rounds else None


# ---------------------------------------------------------------------------
# GPU check against the real strict decoder (full-set strict records)
# ---------------------------------------------------------------------------

def load_fullset_strict(run_dir, datasets, per_set):
    """The first per_set records (by index) of each set of a full-set strict arm, with rebuilt input_ids."""
    import vd_v1_fullset as F
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    items = []
    for name in datasets:
        recs = {}
        for path in sorted((Path(run_dir)).glob(f'{name}.shard*of*.jsonl')):
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    recs[r['index']] = r
        turns, _ = F.load_turns(name)
        keep = sorted(recs)[:per_set]
        prompts = F.build_prompts(tok, name, turns, max(keep) + 1 if keep else 0)
        for i in keep:
            p, r = prompts[i], recs[i]
            if p['input_hash'] != r['input_hash']:
                raise ValueError(f'{name}[{i}]: input hash differs from the full-set record')
            items.append(dict(dataset=name, index=i, input_ids=p['input_ids'][0].tolist(), output_ids=r['output_ids'],
                              real_rounds=r['rounds'], real_committed=sum(r['acceptance_lengths'])))
    return items


def check_fullset(a):
    target, _ = common.load_target()
    target.requires_grad_(False)
    draft = levers.load_draft(a.drafter)
    meta = levers.draft_meta(draft)
    items = load_fullset_strict(common.ROOT / a.run_dir, a.datasets, a.per_set)
    log(f'check: {len(items)} strict full-set outputs from {a.run_dir} ({a.per_set} per set)')
    t0 = time.time()
    res = score_texts(target, draft, items, meta, a.max_tokens, a.max_texts,
                      progress=lambda d, n, s: log(f'scored {d}/{n} texts in {s:.0f} s'))
    seconds = time.time() - t0
    rows, by_set = [], {}
    for it, r in zip(items, res):
        rows.append(dict(dataset=it['dataset'], index=it['index'], output_tokens=r['output_tokens'],
                         replay_rounds=r['rounds'], real_rounds=it['real_rounds'], replay_committed=r['committed'],
                         real_committed=it['real_committed']))
        by_set.setdefault(it['dataset'], []).append(rows[-1])

    def summary(rs):
        rr = sum(x['replay_rounds'] for x in rs)
        real = sum(x['real_rounds'] for x in rs)
        tpr_replay = sum(x['replay_committed'] for x in rs) / rr
        tpr_real = sum(x['real_committed'] for x in rs) / real
        tpr_len_replay = sum(x['output_tokens'] for x in rs) / rr
        tpr_len_real = sum(x['output_tokens'] for x in rs) / real
        return dict(texts=len(rs), rounds_equal=sum(x['replay_rounds'] == x['real_rounds'] for x in rs),
                    replay_rounds=rr, real_rounds=real, rounds_ratio=rr / real,
                    tokens_per_round_replay=tpr_replay, tokens_per_round_real=tpr_real,
                    tokens_per_round_ratio=tpr_replay / tpr_real,
                    length_per_round_ratio=tpr_len_replay / tpr_len_real)
    report = dict(kind='ov_t draftability check against the real strict decoder', generated=stamp(),
                  run_dir=str(a.run_dir), drafter=str(a.drafter or common.DRAFT), per_set=a.per_set,
                  tolerance=0.01, seconds=seconds, pooled=summary(rows),
                  per_set_summary={k: summary(v) for k, v in by_set.items()}, rows=rows)
    p = report['pooled']
    report['passed'] = abs(p['tokens_per_round_ratio'] - 1) <= 0.01 and abs(p['rounds_ratio'] - 1) <= 0.01
    common.write_json(Path(a.output), report)
    log(f"check: rounds equal {p['rounds_equal']}/{p['texts']} | pooled tokens/round replay "
        f"{p['tokens_per_round_replay']:.4f} real {p['tokens_per_round_real']:.4f} ratio "
        f"{p['tokens_per_round_ratio']:.4f} | rounds ratio {p['rounds_ratio']:.4f} | {seconds:.0f} s | "
        f"{'PASS' if report['passed'] else 'FAIL'} (tolerance 1 %)")
    return 0 if report['passed'] else 4


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--check-fullset', action='store_true', help='GPU check against the strict full-set records')
    p.add_argument('--run-dir', default='results/vd-v1-fullset/strict')
    p.add_argument('--datasets', nargs='+', default=['gsm8k', 'math500', 'humaneval', 'mbpp'])
    p.add_argument('--per-set', type=int, default=64)
    p.add_argument('--drafter', help='drafter directory (default: the pinned drafter)')
    p.add_argument('--max-tokens', type=int, default=24000, help='padded tokens per lockstep batch')
    p.add_argument('--max-texts', type=int, default=48)
    p.add_argument('--output', default='results/overnight-1029/draftability-check.json')
    a = p.parse_args(argv)
    if not a.check_fullset:
        p.error('nothing to do: use --check-fullset (the data pipeline imports this module)')
    sys.path.insert(0, str(common.ROOT / 'third_party/dflash'))
    return check_fullset(a)


if __name__ == '__main__':
    sys.path.insert(0, str(common.ROOT / 'third_party/dflash'))
    sys.exit(main())
