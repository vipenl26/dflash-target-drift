"""Greedy DSpark speculative decoding, same block records as speculation.py.

Strict (lossless) rule: a draft token is accepted when it equals the target
argmax; the first mismatch ends the block and the target argmax is committed.
DSpark proposes block_size drafts per round (7 for the released Qwen3-4B
checkpoint), DFlash b16 proposes 15. The confidence head is recorded but not
used to cut blocks (DeepSpec eval default threshold 0.0).
"""
import torch
from transformers import DynamicCache


@torch.inference_mode()
def speculative_dspark(target, draft, ids, max_new_tokens, eos, keep_confidence=False):
    n = ids.shape[1]
    end = n + max_new_tokens
    k = draft.block_size
    tokens = torch.full((1, end + k + 1), draft.mask_token_id, dtype=torch.long, device=ids.device)
    positions = torch.arange(tokens.shape[1], device=ids.device)[None]
    tc, dc = DynamicCache(), DynamicCache()
    out = target(ids, position_ids=positions[:, :n], past_key_values=tc,
                 use_cache=True, logits_to_keep=1, output_hidden_states=True)
    tokens[:, :n] = ids
    tokens[:, n] = out.logits[:, -1].argmax(-1)
    hidden = draft.target_features(out.hidden_states)
    start = n
    blocks = []
    if torch.isin(tokens[0, n:n + 1], eos).any():
        return tokens[:, :n + 1], blocks
    while start < end:
        drafts, confidence = draft.propose(hidden, tokens[:, start], start, positions, dc)
        candidates = torch.cat([tokens[:, start:start + 1], drafts], 1)
        out = target(candidates, position_ids=positions[:, start:start + k + 1],
                     past_key_values=tc, use_cache=True, output_hidden_states=True)
        posterior = out.logits.argmax(-1)
        accepted = int(candidates[:, 1:].eq(posterior[:, :-1]).cumprod(-1).sum().item())
        committed = candidates[:, :accepted + 1]
        tokens[:, start:start + accepted + 1] = committed
        tokens[:, start + accepted + 1] = posterior[:, accepted]
        remaining = end - start
        stops = torch.isin(committed[0, :remaining], eos).nonzero(as_tuple=True)[0]
        visible = min(accepted + 1, remaining)
        if len(stops):
            visible = int(stops[0].item()) + 1
        record = dict(accepted_draft_tokens=accepted, proposed_draft_tokens=k,
                      committed_tokens=accepted + 1, visible_committed_tokens=visible,
                      censored=visible < accepted + 1,
                      first_rejection_position=(accepted + 1 if accepted < k else None))
        if keep_confidence and confidence is not None:
            record['confidence'] = [round(float(x), 4) for x in confidence]
        blocks.append(record)
        start += accepted + 1
        tc.crop(start)
        hidden = draft.target_features(out.hidden_states)[:, :accepted + 1]
        if len(stops):
            break
    result = tokens[:, :min(start, end)]
    stops = torch.isin(result[0, n:], eos).nonzero(as_tuple=True)[0]
    if len(stops):
        result = result[:, :n + int(stops[0].item()) + 1]
    return result, blocks
