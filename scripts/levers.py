"""Target-drift levers: shared model I/O and block mechanics.

Two levers move the target toward a frozen DFlash drafter:

* Feature-side drift (FSD). The drafter reads target hidden states from
  layers [1, 9, 17, 25, 33]. Gradients can flow from the drafter's block
  logits into those features. LoRA in layers 0-33 can change what the
  features tell the drafter while a KL term keeps the target's own output.
* Sequence-level drift (SLD). Relaxed verification lets the drafter lead
  whenever the target is nearly indifferent. The resulting trajectory is
  checked for correctness and distilled into the target.

This module has no experiment logic. It gives exact block mechanics that
match the pinned DFlash decoder, with and without gradients.
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F

__all__ = ['apply_memory_cap', 'load_draft', 'draft_meta', 'base_of', 'features_from_hidden', 'draft_propose',
           'forced_acceptance', 'relaxed_speculative', 'draft_blocks', 'block_starts',
           'block_labels', 'decayed_block_loss', 'kl_rows', 'rounds_summary']


def apply_memory_cap(device=0):
    """Cap this process's CUDA caching allocator (GiB from LEVERS_MEM_CAP_GIB) for shared-GPU runs."""
    import os
    cap = os.environ.get('LEVERS_MEM_CAP_GIB')
    if not cap:
        return None
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = min(1.0, float(cap) * 1024 ** 3 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    return fraction


def load_draft(path=None, device='cuda:0'):
    """The pinned drafter, or a trained one saved by train_drafter.py (same remote-code layout)."""
    import common
    from transformers import AutoModel
    source = Path(path).resolve() if path else common.DRAFT
    if path and not (source / 'config.json').exists():
        raise FileNotFoundError(f'Drafter config missing: {source}')
    draft = AutoModel.from_pretrained(source, local_files_only=True, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                      device_map={'': device}).eval()
    draft.requires_grad_(False)
    return draft


def draft_meta(draft):
    """Immutable decoder constants read from the pinned drafter."""
    return dict(taps=[int(i) for i in draft.target_layer_ids], block=int(draft.block_size),
                mask=int(draft.config.dflash_config['mask_token_id']))


def base_of(model):
    """The underlying causal LM. LoRA layers stay injected; use disable_adapter() for the reference."""
    return model.get_base_model() if hasattr(model, 'get_base_model') else model


def features_from_hidden(hidden_states, taps):
    """Concatenate the tapped residual streams, as the DFlash decoder does (offset 1 for embeddings)."""
    return torch.cat([hidden_states[i + 1] for i in taps], dim=-1)


def _run_draft_layers(draft, hidden, target_hidden, position_ids, attention_mask):
    position_embeddings = draft.rotary_emb(hidden, position_ids)
    for layer in draft.layers:
        hidden = layer(hidden_states=hidden, target_hidden=target_hidden, attention_mask=attention_mask,
                       position_ids=position_ids, past_key_value=None, use_cache=False,
                       position_embeddings=position_embeddings, is_causal=False)
    return draft.norm(hidden)


def draft_propose(draft, lm_head, embed, features, known_token, start, block, mask):
    """Propose block-1 tokens for positions start+1..start+block-1 from context features[:, :start].

    Uses no drafter cache; the computation equals the cached decoder's block step.
    Returns a LongTensor of shape (block-1,).
    """
    device = features.device
    cand = torch.full((1, block), mask, dtype=torch.long, device=device)
    cand[0, 0] = known_token
    position_ids = torch.arange(start + block, device=device)[None]
    hidden = draft(target_hidden=features[:, :start], noise_embedding=embed(cand), position_ids=position_ids,
                   past_key_values=None, use_cache=False, is_causal=False)
    return lm_head(hidden[:, 1:]).argmax(-1)[0]


@torch.no_grad()
def forced_acceptance(target, draft, ids, n_prompt, features=None, meta=None, eos=None):
    """Replay the DFlash loop with the target forced to emit ids[0, n_prompt:].

    When the target's greedy output equals ids, this reproduces the real decoder's
    per-round accepted draft counts. For any other trajectory it measures how
    many rounds the decoder would need if the target produced that trajectory.
    A trajectory that ends with EOS gets no round at its final position, because
    the decoder stops once EOS is committed. A truncated trajectory gets that
    round with zero available proposals, as the decoder does.
    Returns a list of rounds: dict(start, accepted, available).
    """
    meta = meta or draft_meta(draft)
    base = base_of(target)
    length = ids.shape[1]
    if features is None:
        out = base.model(ids, use_cache=False, output_hidden_states=True)
        features = features_from_hidden(out.hidden_states, meta['taps'])
    ended = eos is not None and bool(torch.isin(ids[0, -1], torch.as_tensor(eos, device=ids.device)).item())
    limit = length - 1 if ended else length
    rounds = []
    start = n_prompt
    while start < limit:
        proposed = draft_propose(draft, base.lm_head, base.model.embed_tokens, features,
                                 ids[0, start], start, meta['block'], meta['mask'])
        truth = ids[0, start + 1:start + meta['block']]
        m = truth.numel()
        accepted = int(proposed[:m].eq(truth).long().cumprod(0).sum().item())
        rounds.append(dict(start=start, accepted=accepted, available=m))
        start += accepted + 1
    return rounds


def rounds_summary(rounds, n_output):
    """Decode-relevant statistics for one trajectory."""
    n_rounds = max(len(rounds), 1)
    accepted = sum(r['accepted'] for r in rounds)
    proposed = sum(r['available'] for r in rounds)
    return dict(rounds=len(rounds), output_tokens=n_output, accepted_draft_tokens=accepted,
                tokens_per_round=n_output / n_rounds,
                mean_accepted_per_round=accepted / n_rounds,
                prefix_acceptance_rate=accepted / max(proposed, 1))


@torch.no_grad()
def relaxed_speculative(target, draft, ids, max_new_tokens, eos, delta=0.0, meta=None):
    """DFlash greedy loop with relaxed verification.

    A draft token is accepted when its target log-probability is within `delta`
    nats of the target's argmax at that position. delta=0 is the strict rule used
    by the pinned decoder. Later positions in the block were verified with the
    accepted draft tokens as input, so the committed sequence is self-consistent.
    Returns (tokens, rounds). Each round records accepted, strict_accepted,
    deviations and deviation_cost (sum of accepted gaps, nats).
    """
    meta = meta or draft_meta(draft)
    base = base_of(target)
    block, mask = meta['block'], meta['mask']
    n = ids.shape[1]
    end = n + max_new_tokens
    device = ids.device
    tokens = torch.full((1, end + block), mask, dtype=torch.long, device=device)
    positions = torch.arange(tokens.shape[1], device=device)[None]
    from transformers import DynamicCache
    tc, dc = DynamicCache(), DynamicCache()
    out = base(ids, position_ids=positions[:, :n], past_key_values=tc, use_cache=True,
               logits_to_keep=1, output_hidden_states=True)
    tokens[:, :n] = ids
    tokens[:, n] = out.logits[:, -1].argmax(-1)
    hidden = features_from_hidden(out.hidden_states, meta['taps'])
    start = n
    rounds = []
    while start < end:
        cand = tokens[:, start:start + block].clone()
        proposed = base.lm_head(draft(target_hidden=hidden, noise_embedding=base.model.embed_tokens(cand),
                                      position_ids=positions[:, dc.get_seq_length():start + block],
                                      past_key_values=dc, use_cache=True, is_causal=False)[:, 1:]).argmax(-1)
        dc.crop(start)
        cand[:, 1:] = proposed
        out = base(cand, position_ids=positions[:, start:start + block], past_key_values=tc,
                   use_cache=True, output_hidden_states=True)
        logp = out.logits[0].float().log_softmax(-1)          # (block, V)
        posterior = logp.argmax(-1)                            # (block,)
        best = logp.gather(-1, posterior[:, None])[:, 0]       # (block,)
        draft_logp = logp[:-1].gather(-1, cand[0, 1:, None])[:, 0]  # (block-1,)
        gap = best[:-1] - draft_logp                           # >= 0
        exact = cand[0, 1:].eq(posterior[:-1])
        ok = exact | (gap <= delta) if delta > 0 else exact
        accepted = int(ok.long().cumprod(0).sum().item())
        strict = int(exact.long().cumprod(0).sum().item())
        deviations = int((~exact[:accepted]).sum().item())
        cost = float(gap[:accepted][~exact[:accepted]].sum().item()) if deviations else 0.0
        tokens[:, start:start + accepted + 1] = cand[:, :accepted + 1]
        tokens[:, start + accepted + 1] = posterior[accepted]
        committed = cand[0, :accepted + 1]
        rounds.append(dict(start=start, accepted=accepted, strict_accepted=strict,
                           deviations=deviations, deviation_cost=cost))
        start += accepted + 1
        tc.crop(start)
        hidden = features_from_hidden(out.hidden_states, meta['taps'])[:, :accepted + 1]
        if torch.isin(committed, eos).any() or torch.isin(tokens[0, start:start + 1], eos).any():
            break
    result = tokens[:, :min(start + 1, end)]
    stops = torch.isin(result[0, n:], eos).nonzero(as_tuple=True)[0]
    if len(stops):
        result = result[:, :n + int(stops[0].item()) + 1]
    return result, rounds


def block_starts(n_prompt, length, block, offset=0):
    """Fixed-stride block starts over the response; each start < length-1."""
    return list(range(n_prompt + offset, length - 1, block))


def block_labels(ids, starts, block, ignore_index=-100):
    """Labels for positions start+1..start+block-1, padded past the sequence end."""
    length = ids.shape[1]
    labels = torch.full((len(starts), block - 1), ignore_index, dtype=torch.long, device=ids.device)
    for b, s in enumerate(starts):
        truth = ids[0, s + 1:s + block]
        labels[b, :truth.numel()] = truth
    return labels


def draft_blocks(draft, lm_head, embed, features, ids, starts, block, mask):
    """Draft every block in `starts` from one sequence in one batched drafter pass.

    Block b sees context features at positions < starts[b] and its own block
    positions. Gradients flow into `features` and nowhere else when the drafter
    is frozen. Returns logits of shape (B, block-1, V) for positions start+1..
    """
    length = features.shape[1]
    device = features.device
    n_blocks = len(starts)
    starts_t = torch.as_tensor(starts, device=device, dtype=torch.long)
    ctx = draft.hidden_norm(draft.fc(features))
    cand = torch.full((n_blocks, block), mask, dtype=torch.long, device=device)
    cand[:, 0] = ids[0, starts_t]
    noise = embed(cand)
    block_pos = starts_t[:, None] + torch.arange(block, device=device)[None]
    position_ids = torch.cat([torch.arange(length, device=device)[None].expand(n_blocks, length), block_pos], dim=1)
    allow = torch.arange(length, device=device)[None, :] < starts_t[:, None]
    allow = torch.cat([allow, torch.ones(n_blocks, block, dtype=torch.bool, device=device)], dim=1)
    attention_mask = allow[:, None, None, :].expand(n_blocks, 1, block, length + block)
    hidden = _run_draft_layers(draft, noise, ctx.expand(n_blocks, length, ctx.shape[-1]), position_ids, attention_mask)
    return lm_head(hidden[:, 1:])


def decayed_block_loss(logits, labels, decay=0.9, ignore_index=-100):
    """Position-weighted cross-entropy over block proposals; early positions weigh more."""
    n_blocks, width, vocab = logits.shape
    ce = F.cross_entropy(logits.reshape(-1, vocab).float(), labels.reshape(-1), reduction='none',
                         ignore_index=ignore_index).view(n_blocks, width)
    valid = labels.ne(ignore_index).float()
    weight = (decay ** torch.arange(width, device=logits.device, dtype=torch.float32))[None] * valid
    return (ce * weight).sum() / weight.sum().clamp_min(1.0), ce.detach(), valid


def kl_rows(ref_logits, cur_logits):
    """Forward KL(ref || cur) per row in nats, full vocabulary, float32."""
    ref = ref_logits.float().log_softmax(-1)
    cur = cur_logits.float().log_softmax(-1)
    return (ref.exp() * (ref - cur)).sum(-1).clamp_min(0)


def math_round(x):
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None
