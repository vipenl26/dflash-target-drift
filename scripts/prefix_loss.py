"""Experimental target-only prefix objective; no training or model loading.

Inputs are aligned [batch, draft_position, vocabulary] target logits on complete
recorded DFlash blocks. Row j predicts proposal j under the preceding proposals.
The reference is always the original target, never the previous adapter.
See docs/prefix-loss-design.md for the derivation and integration contract.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


def _logits32_or64(logits):
    # Keep float64 for finite-difference checks; perform BF16/FP16 math in FP32.
    return logits if logits.dtype == torch.float64 else logits.float()


def _validate_rows(logits, ids, valid):
    if logits.ndim != 3 or logits.shape[-1] < 2:
        raise ValueError('Expected [batch, positions, vocabulary>=2] logits')
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError('Batch and position dimensions must be nonempty')
    if ids.shape != logits.shape[:-1] or ids.dtype != torch.long:
        raise ValueError('Proposal IDs must be int64 with shape [batch, positions]')
    if valid.shape != ids.shape or valid.dtype != torch.bool:
        raise ValueError('valid must be a bool mask with shape [batch, positions]')
    if bool(((ids < 0) | (ids >= logits.shape[-1])).any()):
        raise ValueError('Proposal IDs, including padded rows, must be in vocabulary')
    if bool((valid[:, 1:] & ~valid[:, :-1]).any()):
        raise ValueError('Each valid block must be a contiguous prefix')


def draft_margins(logits, proposal_ids):
    """Draft-token logit minus strongest other-token logit, for every row."""
    z = _logits32_or64(logits)
    candidate = z.gather(-1, proposal_ids.unsqueeze(-1)).squeeze(-1)
    other = z.scatter(-1, proposal_ids.unsqueeze(-1), -torch.inf)
    return candidate - other.max(-1).values


@torch.no_grad()
def minimum_pair_kl(reference_logits, proposal_ids, margin=0.1):
    """Lower bound on forward KL needed to beat every competitor by margin.

    Exact minimum for beating just the strongest reference competitor. Other
    competitors, shared LoRA parameters, and changed prefixes can cost more.
    With pair mass M, original draft share r, required share t=sigmoid(margin),
    the cost is M*KL(Bernoulli(r)||Bernoulli(t)) when r<t, otherwise zero.
    """
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError('margin must be positive and finite')
    reference = _logits32_or64(reference_logits.detach())
    log_probs = reference.log_softmax(-1)
    draft = log_probs.gather(-1, proposal_ids.unsqueeze(-1)).squeeze(-1)
    other = log_probs.scatter(-1, proposal_ids.unsqueeze(-1), -torch.inf).max(-1).values
    pair_mass_log = torch.logaddexp(draft, other)
    log_r, log_other_share = draft - pair_mass_log, other - pair_mass_log
    log_t = -math.log1p(math.exp(-margin))
    log_one_minus_t = -margin - math.log1p(math.exp(-margin))
    cost = pair_mass_log.exp() * (
        log_r.exp() * (log_r-log_t) +
        log_other_share.exp() * (log_other_share-log_one_minus_t))
    return torch.where(draft-other < margin, cost.clamp_min(0), torch.zeros_like(cost))


def prefix_acceptance_loss(
    logits, reference_logits, proposal_ids, valid=None, *, margin=0.1,
    temperature=0.5, max_reference_gap=0.5, top_k=5,
    first_rejection_weight=0.2, max_reference_cost=0.02,
):
    """Return a differentiable alignment loss and detached diagnostics.

    s_i = eligible_i * exp(-relu(margin - current_margin_i)/temperature).
    The prefix part is a detached-weight hinge whose gradient equals that of
    -mean_b(sum_k(prod_{i<=k} s_i) / valid_length_b), almost everywhere.
    A first-rejection hinge supplies a gradient when prefix products are tiny.

    Eligibility uses the immutable reference's gap, tie-aware top-k rank, and
    an optional lower bound on KL-to-margin (None disables the last filter).
    Ineligible positions are hard barriers: do not reward an incompatible suffix.
    Smooth gates are NOT calibrated acceptance probabilities. Reference and
    weights receive no gradients. Batch reduction ignores completely padded rows.
    """
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError('margin must be positive and finite')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be positive and finite')
    if not math.isfinite(max_reference_gap) or max_reference_gap < 0:
        raise ValueError('max_reference_gap must be nonnegative and finite')
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    if not 0 <= first_rejection_weight <= 1:
        raise ValueError('first_rejection_weight must lie in [0, 1]')
    if max_reference_cost is not None and (
        not math.isfinite(max_reference_cost) or max_reference_cost < 0
    ):
        raise ValueError('max_reference_cost must be nonnegative, finite, or None')
    if reference_logits.shape != logits.shape:
        raise ValueError('Reference and adapted logits must have identical shapes')
    if valid is None:
        valid = torch.ones_like(proposal_ids, dtype=torch.bool)
    _validate_rows(logits, proposal_ids, valid)
    z = _logits32_or64(logits)
    reference = _logits32_or64(reference_logits.detach())
    lead = draft_margins(z, proposal_ids)
    hinge = F.relu(margin - lead)
    lengths = valid.sum(-1).clamp_min(1)
    nonempty = valid.any(-1)
    denominator = nonempty.sum().clamp_min(1)

    with torch.no_grad():
        score = reference.gather(-1, proposal_ids.unsqueeze(-1)).squeeze(-1)
        vocab_ids = torch.arange(z.shape[-1], device=z.device)
        # torch.argmax resolves ties to the lowest token ID.
        ranks = 1 + (reference > score.unsqueeze(-1)).sum(-1)
        ranks += ((reference == score.unsqueeze(-1)) &
                  (vocab_ids < proposal_ids.unsqueeze(-1))).sum(-1)
        reference_gap = reference.max(-1).values - score
        eligible = valid & (ranks <= top_k) & (reference_gap <= max_reference_gap)
        reference_cost = minimum_pair_kl(reference, proposal_ids, margin)
        if max_reference_cost is not None:
            eligible = eligible & (reference_cost <= max_reference_cost)
        gates = torch.exp(-hinge.detach() / temperature) * eligible
        prefix = gates.cumprod(-1)
        # Sum prefix-survival terms that depend on each hinge; avoids division
        # by zero at excluded tokens and handles underflow with the rescue term.
        weights = prefix.flip(-1).cumsum(-1).flip(-1) / temperature
        weights = weights * eligible
        accepted = z.argmax(-1).eq(proposal_ids) & valid
        reached = torch.cat((torch.ones_like(accepted[:, :1]),
                             accepted[:, :-1].cumprod(-1).bool()), dim=-1)
        # Do not use the rescue term to optimize a suffix behind a reference
        # barrier, even if incidental target drift currently passes that token.
        allowed_prefix = eligible.cumprod(-1).bool()
        first_rejection = reached & ~accepted & allowed_prefix

    prefix_loss_per_block = (weights * hinge).sum(-1) / lengths
    first_loss_per_block = (first_rejection * hinge).sum(-1) / temperature
    prefix_loss = (prefix_loss_per_block * nonempty).sum() / denominator
    first_loss = (first_loss_per_block * nonempty).sum() / denominator
    loss = ((1 - first_rejection_weight) * prefix_loss +
            first_rejection_weight * first_loss)
    diagnostics = {
        'prefix_weighted_hinge': prefix_loss.detach(),
        'first_rejection_hinge': first_loss.detach(),
        'soft_prefix_length': (prefix.sum(-1) * nonempty).sum() / denominator,
        'hard_prefix_length': (accepted.cumprod(-1).sum(-1) * nonempty).sum() / denominator,
        'eligible_tokens': eligible.sum(),
        'first_rejections_eligible': first_rejection.sum(),
        'weights': weights,
        'eligible': eligible,
        'minimum_pair_kl': reference_cost,
    }
    return loss, diagnostics


def preservation_costs(logits, reference_log_probs, valid=None, *, tail_fraction=0.1,
                       return_per_token=False):
    """Full-vocabulary forward KL mean and largest-fraction mean over token rows.

    Call separately for each domain/anchor source. Tail reduction across a tiny
    minibatch is noisy: aggregate monitoring windows before controller updates.
    Tail selection is differentiable through selected costs, not selected indices.
    """
    if logits.shape != reference_log_probs.shape or logits.ndim < 2:
        raise ValueError('Adapted logits and reference log probabilities must align')
    if not 0 < tail_fraction <= 1:
        raise ValueError('tail_fraction must lie in (0, 1]')
    z = _logits32_or64(logits)
    reference = reference_log_probs.detach().to(dtype=z.dtype)
    log_probs = F.log_softmax(z, dim=-1)
    # xlogy handles reference probability zero (log probability -inf).
    probability = reference.exp()
    per_token = (torch.xlogy(probability, probability) - probability * log_probs).sum(-1)
    # Exact KL is nonnegative; protect against small roundoff errors.
    per_token = per_token.clamp_min(0)
    if valid is None:
        valid = torch.ones_like(per_token, dtype=torch.bool)
    if valid.shape != per_token.shape or valid.dtype != torch.bool:
        raise ValueError('Invalid preservation mask')
    selected = per_token[valid]
    if selected.numel() == 0:
        raise ValueError('Preservation requires at least one valid token')
    n_tail = max(1, math.ceil(tail_fraction * selected.numel()))
    costs = {'mean_kl': selected.mean(), 'tail_kl': selected.topk(n_tail).values.mean()}
    if return_per_token:
        costs['per_token_kl'] = selected
    return costs


@dataclass
class DriftBudget:
    """One projected dual controller; instantiate per domain and drift statistic.

    Serialize all fields (dataclasses.asdict) in each optimizer checkpoint.
    Update only from detached monitoring-window costs, after optimizer updates.
    Reaching maximum does not satisfy a constraint: reject/stop if still violated.
    """
    budget: float
    multiplier: float = 10.0
    dual_lr: float = 0.05
    maximum: float = 1000.0
    ema_decay: float = 0.9
    ema: float | None = None

    def __post_init__(self):
        vals = (self.budget, self.multiplier, self.dual_lr, self.maximum, self.ema_decay)
        if not all(math.isfinite(x) for x in vals):
            raise ValueError('Controller parameters must be finite')
        if self.budget <= 0 or self.dual_lr <= 0 or self.maximum <= 0:
            raise ValueError('Budget, dual_lr, and maximum must be positive')
        if not 0 <= self.multiplier <= self.maximum or not 0 <= self.ema_decay < 1:
            raise ValueError('Invalid multiplier or EMA decay')
        if self.ema is not None and (not math.isfinite(self.ema) or self.ema < 0):
            raise ValueError('Invalid restored EMA')

    def penalty(self, cost):
        # The offset matters for interpreting the constrained objective, though
        # it does not affect gradients with respect to target parameters.
        return self.multiplier * (cost - self.budget)

    def update(self, measured_cost):
        value = float(measured_cost.detach()) if torch.is_tensor(measured_cost) else float(measured_cost)
        if not math.isfinite(value) or value < 0:
            raise ValueError('Measured drift must be nonnegative and finite')
        self.ema = value if self.ema is None else self.ema_decay * self.ema + (1-self.ema_decay) * value
        # Budget-normalized projected ascent; this is a controller heuristic,
        # not a convergence or task-quality guarantee for nonconvex training.
        self.multiplier = min(self.maximum, max(0.0, self.multiplier +
                              self.dual_lr * (self.ema / self.budget - 1)))
        return self.multiplier
