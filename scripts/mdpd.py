"""Minimum forward-KL projection and prefix planning. No model I/O."""
import math
import torch


@torch.no_grad()
def project_teacher(logits, draft_ids, margin):
    """Return detached log q* and KL(p0 || q*) over the entire vocabulary.

    Pool the draft token with all competitors whose constraints are active.
    Work in log space so very small draft probabilities remain representable.
    """
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError('margin must be finite and positive')
    if logits.ndim < 1 or logits.shape[-1] < 2 or logits.shape[:-1] != draft_ids.shape:
        raise ValueError('Invalid vocabulary or draft shape')
    if draft_ids.dtype != torch.long or (draft_ids < 0).any() or (draft_ids >= logits.shape[-1]).any():
        raise ValueError('Invalid draft token IDs')
    if not torch.isfinite(logits).all():
        raise ValueError('Reference logits must be finite')
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    logp = logits.detach().to(dtype).log_softmax(-1)
    ids = draft_ids.unsqueeze(-1)
    draft = logp.gather(-1, ids)
    competitors = logp.scatter(-1, ids, -torch.inf).sort(-1, descending=True).values[..., :-1]
    pooled = torch.cat((draft, competitors), -1).logcumsumexp(-1)
    counts = torch.arange(logp.shape[-1], device=logp.device, dtype=dtype)
    log_s = pooled - torch.log1p(math.exp(-margin) * counts)
    active_count = (competitors > log_s[..., :-1] - margin).sum(-1, keepdim=True)
    s = log_s.gather(-1, active_count)
    logq = torch.minimum(logp, s - margin).scatter(-1, ids, s)
    # Only FP roundoff can change the normalizer. Preserve exact log arithmetic.
    logq = logq - logq.logsumexp(-1, keepdim=True)
    cost = (logp.exp() * (logp - logq)).sum(-1).clamp_min(0)
    return logq, cost


def forward_kl(teacher_logp, student_logits):
    dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    logq = teacher_logp.detach().to(dtype)
    logp = student_logits.to(dtype).log_softmax(-1)
    return (logq.exp() * (logq - logp)).sum(-1)


def accepted_count(logits, draft_ids):
    return int(logits.argmax(-1).eq(draft_ids).long().cumprod(-1).sum().item())


@torch.no_grad()
def select_prefix(reference, current, draft_ids, *, margin, cost_cap, cost_weight,
                  min_gain=2, one_edit=True):
    """Choose a positive-value endpoint; a later gain must pay all prior costs."""
    _, costs = project_teacher(reference, draft_ids, margin)
    accepted = accepted_count(current, draft_ids)
    cumulative = costs.cumsum(-1)
    failures = current.argmax(-1).ne(draft_ids).long().cumsum(-1)
    best = None
    for endpoint in range(accepted + min_gain, draft_ids.numel() + 1):
        cost = float(cumulative[endpoint-1])
        gain = endpoint - accepted
        score = gain - cost_weight * cost
        if cost > cost_cap or score <= 0 or (one_edit and int(failures[endpoint-1]) != 1):
            continue
        if best is None or score > best['score']:
            best = dict(endpoint=endpoint, gain=gain, cost=cost, score=score,
                        accepted_before=accepted, decisions_to_change=int(failures[endpoint-1]))
    return best


def context_key(ids):
    # Tuple identity is exact, with no hash collision affecting teacher choice.
    return tuple(ids)


def teacher_table(blocks):
    """One winner per exact context. Reject a whole conflicting block."""
    table, kept, conflicts = {}, [], 0
    for block in sorted(blocks, key=lambda b: b['plan']['score'], reverse=True):
        entries = [(context_key(block['prefix_ids'] + block['proposal_ids'][:i]), token)
                   for i, token in enumerate(block['proposal_ids'][:block['plan']['endpoint']])]
        if any(key in table and table[key] != token for key, token in entries):
            conflicts += 1
            continue
        table.update(entries)
        kept.append(block)
    return table, kept, conflicts
