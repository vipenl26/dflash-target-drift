"""Greedy draft ranking and exact forward-KL preservation."""
import torch
import torch.nn.functional as F

def forward_kl(logits,reference_log_probs):
    log_probs=F.log_softmax(logits.float(),dim=-1)
    reference=reference_log_probs.detach()
    return (reference.exp()*(reference-log_probs)).sum(-1).mean()

def ranking_loss(logits,draft_token_id,margin):
    z=logits.float()
    candidate=z[...,draft_token_id]
    other=z.clone()
    other[...,draft_token_id]=-torch.inf
    competitor=other.max(-1).values
    return F.relu(margin+competitor-candidate).mean()


def token_rank(logits,token_id):
    """One-based rank; equal logits break toward the lower token ID, as argmax does."""
    score=logits[token_id]
    return 1+int((logits>score).sum().item())+int((logits[:token_id]==score).sum().item())
