"""Overnight 2026-10-29: a fast batched sampler for Qwen3 (plain temperature sampling, no top-k, no top-p).

Why: HF generate with left padding repeats the grouped KV heads (repeat_kv) and concatenates the dynamic cache
in every step; on praj it gave about 460 tokens/s for 128 sequences. This sampler uses the model's own modules
with a preallocated KV buffer and a grouped-query attention that reads each KV head once.

Method:
1. Prefill: the HF forward of the left-padded batch (attention mask, position ids = cumulative mask - 1, as HF
   generate does), with a DynamicCache. Its keys and values are copied into the buffer.
2. Decode: per step, one token per row. Per layer: input norm, q/k/v projections, q/k norms, RoPE at each row's
   own position, write k and v into the buffer, attention over the buffer (left padding masked), o_proj,
   residual, MLP, residual. Then the final norm, lm_head and sampling: softmax(logits / T) and multinomial
   (temperature 0 = argmax).
3. A row stops at its first stop id (the stop id is kept) or at max_new tokens. Finished rows are removed from
   the batch when at least a quarter of the rows have finished (in-place compaction, layer by layer).

Check: tests/test_ov_t_sampler.py (CPU, tiny Qwen3, float32): with temperature 0 the tokens equal HF generate
(greedy, left padding) token for token.
"""
import math

import torch


def _layers(model):
    return model.model.layers


@torch.no_grad()
def prefill(model, prompts, pad_id):
    """Left-padded prefill. Returns (last logits (B, V) float, cache, lengths (B,), width P)."""
    from transformers import DynamicCache
    device = model.device
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    att = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p)
        att[i, width - len(p):] = 1
    ids, att = ids.to(device), att.to(device)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache()
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True,
                logits_to_keep=1)
    lengths = torch.tensor([len(p) for p in prompts], device=device)
    return out.logits[:, -1].float(), cache, lengths, width


def _pick(logits, temperature, generator):
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, 1, generator=generator)[:, 0]


@torch.no_grad()
def sample(model, prompts, *, temperature, max_new, stop_ids, pad_id, seed=0, compact_frac=0.25, min_compact=1):
    """Sample one continuation per prompt (repeat a prompt in `prompts` for several samples).

    Returns a list of (token list, complete) per prompt: the tokens up to and including the first stop id
    (complete True), or max_new tokens without a stop id (complete False).
    """
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    device = model.device
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    logits, cache, lengths, width = prefill(model, prompts, pad_id)
    B = len(prompts)
    layers = _layers(model)
    attn0 = layers[0].self_attn
    kvh = model.config.num_key_value_heads
    hd = attn0.head_dim
    groups = model.config.num_attention_heads // kvh
    total = width + max_new
    dtype = next(model.parameters()).dtype
    kbuf, vbuf = [], []
    for i, layer in enumerate(cache.layers):
        k = torch.empty((B, kvh, total, hd), dtype=dtype, device=device)
        v = torch.empty((B, kvh, total, hd), dtype=dtype, device=device)
        k[:, :, :width] = layer.keys
        v[:, :, :width] = layer.values
        kbuf.append(k)
        vbuf.append(v)
    del cache
    pad = width - lengths                      # left padding of each row
    pos = lengths.clone()                      # position id of the next token of each row
    rid = torch.arange(B, device=device)       # batch row -> prompt index
    stops = torch.tensor(list(stop_ids), device=device)
    outs = [[] for _ in range(B)]
    ended = torch.zeros(B, dtype=torch.bool, device=device)  # the row has produced a stop id
    cur = width                                # buffer column of the next token
    n = B
    tok = _pick(logits, temperature, generator)
    keys = torch.arange(total, device=device)
    for step in range(max_new):
        toks = tok.tolist()
        rows = rid.tolist()
        for r, t in zip(rows, toks):
            outs[r].append(t)
        ended |= torch.isin(tok, stops)
        if step == max_new - 1:
            break
        n_done = int(ended.sum())
        if n_done == n:
            break
        if n_done and n_done >= max(min_compact, math.ceil(compact_frac * n)):
            keep = (~ended).nonzero(as_tuple=True)[0]
            m = keep.numel()
            for buf in kbuf + vbuf:
                buf[:m] = buf[:n].index_select(0, keep)
            tok, pos, pad, rid = tok[keep], pos[keep], pad[keep], rid[keep]
            ended = ended[keep]
            n = m
        # Rows that finished but were not removed keep decoding; their extra tokens are dropped below.
        h = model.model.embed_tokens(tok[:, None])
        cos, sin = model.model.rotary_emb(h, pos[:, None])
        valid = (keys[None, :cur + 1] >= pad[:, None])
        bias = torch.zeros((n, 1, 1, cur + 1), dtype=torch.float32, device=device)
        bias.masked_fill_(~valid[:, None, None, :], float('-inf'))
        for li, layer in enumerate(layers):
            a = layer.self_attn
            residual = h
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(n, 1, -1, hd)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(n, 1, -1, hd)).transpose(1, 2)
            v = a.v_proj(x).view(n, 1, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kbuf[li][:n, :, cur] = k[:, :, 0]
            vbuf[li][:n, :, cur] = v[:, :, 0]
            K = kbuf[li][:n, :, :cur + 1]
            V = vbuf[li][:n, :, :cur + 1]
            qg = q.reshape(n, kvh, groups, hd)
            scores = torch.matmul(qg, K.transpose(-1, -2)).float() * a.scaling + bias
            probs = torch.softmax(scores, dim=-1).to(V.dtype)
            o = torch.matmul(probs, V).reshape(n, 1, kvh * groups * hd)
            h = residual + a.o_proj(o)
            residual = h
            h = residual + layer.mlp(layer.post_attention_layernorm(h))
        h = model.model.norm(h)
        logits = model.lm_head(h[:, -1]).float()
        tok = _pick(logits, temperature, generator)
        pos = pos + 1
        cur += 1
    result = []
    for seq in outs:
        cut = None
        for k, t in enumerate(seq):
            if t in stop_ids:
                cut = k
                break
        result.append((seq[:cut + 1], True) if cut is not None else (seq[:max_new], False))
    return result
