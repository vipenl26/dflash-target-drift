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


# ---------------------------------------------------------------------------
# 2026-11-23: DSpark decoder with the admission hook (DSpark drafter-led rollouts, docs/dspark-rollouts-plan-2026-11-23.md)
# ---------------------------------------------------------------------------

def _clock(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    import time
    return time.perf_counter()


@torch.inference_mode()
def dspark_generate(model, target, input_ids, max_new_tokens, stop_token_ids, temperature, block_size=None,
                    mask_token_id=None, return_stats=False, admission=None, draft_temperature=0.0, generator=None):
    """The pinned official `dflash_generate` loop (third_party/dflash/dflash/model.py) with the DSpark drafter.

    Same signature and return as admission.generate_with_admission, so vd_v1_fullset.generate_one and
    dr_v1_collect.make_dflash_decode use it unchanged. Differences to the DFlash loop:
    * the draft block comes from DSparkDraft.propose (7 drafts for the released checkpoint);
    * block_size is the VERIFY block: the current token + model.block_size drafts (8 for the released checkpoint);
    * greedy only (temperature 0).
    The rest follows the official loop line by line: the accept count is the strict prefix match, or the value
    of `admission(logits, block_ids, posterior, hidden_states, start)` when a hook is given; the target argmax
    after the accepted tokens is committed; the run stops when a stop id is in the output (also the bonus token);
    the output keeps the bonus token (start + 1) and is cut after the first stop id.
    With admission=None the output equals plain greedy decoding of the target (tests/test_dspark_rollouts.py).

    2026-11-24 (docs/dspark-ladder-plan-2026-11-24.md): draft_temperature > 0 makes the drafter sample its drafts
    (DSparkDraft.propose with temperature and generator). The target stays greedy: `temperature` must stay 0, and
    the bonus token is the target argmax. draft_temperature 0 (default) calls propose exactly as before.
    With return_stats, the result also has drafter_only_positions: the output-relative indices of the committed
    draft tokens that differ from the target argmax at that position (the admitted mismatches).
    """
    if temperature >= 1e-5:
        raise ValueError('dspark_generate is greedy only (temperature 0)')
    device = input_ids.device
    n = input_ids.shape[1]
    max_length = n + max_new_tokens
    k = int(model.block_size)
    block_size = k + 1 if block_size is None else int(block_size)
    if block_size != k + 1:
        raise ValueError(f'block_size {block_size}: DSpark verifies the current token + {k} drafts = {k + 1}')
    mask_token_id = model.mask_token_id if mask_token_id is None else mask_token_id
    stops = torch.tensor(list(stop_token_ids) if stop_token_ids is not None else [], dtype=torch.long, device=device)
    if bool(torch.isin(torch.tensor([mask_token_id], device=device), stops).any()):
        raise ValueError('the mask id is a stop id')
    output_ids = torch.full((1, max_length + block_size), mask_token_id, dtype=torch.long, device=device)
    position_ids = torch.arange(output_ids.shape[1], device=device)[None]
    tc, dc = DynamicCache(), DynamicCache()
    t0 = _clock(device) if return_stats else None
    out = target(input_ids, position_ids=position_ids[:, :n], past_key_values=tc, use_cache=True,
                 logits_to_keep=1, output_hidden_states=True)
    output_ids[:, :n] = input_ids
    output_ids[:, n] = out.logits[:, -1].argmax(-1)
    hidden = model.target_features(out.hidden_states)
    ttft = _clock(device) - t0 if return_stats else None
    decode_start = _clock(device) if return_stats else None
    acceptance_lengths = []
    drafter_only = []
    start = n
    while start < max_length:
        if draft_temperature > 0:
            drafts, _ = model.propose(hidden, output_ids[:, start], start, position_ids, dc,
                                      temperature=draft_temperature, generator=generator)
        else:
            drafts, _ = model.propose(hidden, output_ids[:, start], start, position_ids, dc)
        block_ids = torch.cat([output_ids[:, start:start + 1], drafts], 1)
        out = target(block_ids, position_ids=position_ids[:, start:start + block_size], past_key_values=tc,
                     use_cache=True, output_hidden_states=True)
        posterior = out.logits.argmax(-1)
        if admission is not None:
            accepted = int(admission(out.logits, block_ids, posterior, out.hidden_states, start))
        else:
            accepted = int(block_ids[:, 1:].eq(posterior[:, :-1]).cumprod(1).sum(1)[0].item())
        output_ids[:, start:start + accepted + 1] = block_ids[:, :accepted + 1]
        output_ids[:, start + accepted + 1] = posterior[:, accepted]
        if return_stats and accepted:
            miss = block_ids[0, 1:accepted + 1].ne(posterior[0, :accepted]).nonzero(as_tuple=True)[0].tolist()
            drafter_only.extend(start + 1 + j - n for j in miss)
        new_start = start + accepted + 1
        tc.crop(new_start)
        acceptance_lengths.append(accepted + 1)
        hidden = model.target_features(out.hidden_states)[:, :accepted + 1]
        # The official loop scans the whole output for a stop id; the slots after new_start still hold the mask
        # id, and the slots before start were scanned in earlier rounds, so this slice gives the same answer.
        hit = len(stops) and bool(torch.isin(output_ids[0, start:new_start + 1], stops).any())
        start = new_start
        if hit:
            break
    output_ids = output_ids[:, :min(start + 1, max_length)]
    if len(stops):
        idx = torch.isin(output_ids[0, n:], stops).nonzero(as_tuple=True)[0]
        if idx.numel():
            output_ids = output_ids[:, :n + int(idx[0]) + 1]
    if not return_stats:
        return output_ids
    from types import SimpleNamespace
    n_out = output_ids.shape[1] - n
    return SimpleNamespace(output_ids=output_ids, num_input_tokens=n, num_output_tokens=n_out,
                           time_to_first_token=ttft,
                           time_per_output_token=(_clock(device) - decode_start) / max(n_out, 1),
                           acceptance_lengths=acceptance_lengths,
                           drafter_only_positions=[p for p in drafter_only if p < n_out])
