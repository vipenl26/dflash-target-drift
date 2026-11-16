# Proposed loss: accepted-prefix utility with constrained target drift

Designed 12 October 2026 for greedy Qwen3-4B verification of a frozen DFlash-b16 drafter. This is an experimental proposal with a tested implementation, not an empirically demonstrated improvement. The new `prefix_training.py` integrates the loss; earlier trainers and checkpoints retain the original loss.

## Plain-language design

Teach the target to accommodate draft tokens when the original target regarded them as plausible, especially when accepting one token unlocks several more. Stop applying acceptance pressure once the token wins by a small margin. Use the original model as a permanent reference, with separate limits on average drift and unusually large local changes. Measure actual task quality before accepting a checkpoint.

There are four mechanisms:

1. **Select relatively cheap edits.** Filter candidates by original-model rank, logit gap, and a lower bound on the KL change required to make them win.
2. **Reward consecutive acceptance.** A correction receives more weight if the prefix reaches it and later proposals can also pass. A hard reference mismatch stops credit for the suffix.
3. **Keep a first-rejection training signal.** Products can become very small. A small ordinary capped-margin term keeps a useful gradient at the first eligible failure.
4. **Adapt preservation penalties.** Increase pressure to preserve the original model when a measured drift budget is exceeded; decrease it when comfortably below budget. Track both mean drift and the largest token-level changes, separately by domain.

Example: changing a nearly tied token followed by five compatible tokens can save a verification round. Changing an equally tied token followed immediately by an incompatible token offers less immediate benefit. The original uniform near-miss hinge does not distinguish these cases.

## Definitions and fixed-reference eligibility

For a recorded block, let `d_i` be draft proposal i. Evaluate every target row on the actual preceding **draft tokens**, not on a teacher completion substituted into the middle of the block. In this implementation B=15 proposals; DFlash's target-provided initial token is context, not an extra trainable proposal.

Let `z_theta,i` be the adapted target logits and `p_0,i` the original target distribution at the same prefix. Define the draft margin:

\[
g_i=z_{\theta,i}(d_i)-\max_{v\ne d_i}z_{\theta,i}(v),
\qquad h_i=[m-g_i]_+.
\]

`h_i` is the capped hinge: it vanishes once the draft token leads by m. The maximum competitor is recomputed from the adapted logits, so moving down one original competitor does not hide a new competitor. Ties in actual greedy decoding are resolved by token ID; diagnostics and rank filtering follow that rule. Positive m avoids intentionally settling on a tie.

An eligibility mask `e_i`, detached from training, requires:

- original-target draft rank ≤ k;
- original-target winner-minus-draft logit gap ≤ delta;
- minimum pairwise KL-to-margin ≤ c_max;
- a valid proposal position, truncated at the relevant EOS/output boundary.

This mask uses the immutable original target. The adapted model cannot make a costly edit become eligible by redefining its own reference. Passing these filters does **not** imply semantic equivalence or downstream correctness.

### A lower bound on the distributional cost of an edit

Let w be the strongest original competitor to d. Let their total probability mass be M=p_0(d)+p_0(w), their original within-pair draft share r=p_0(d)/M, and the required share t=sigmoid(m). To achieve a logit lead m over w, the adapted distribution must satisfy p_theta(d)/p_theta(w) ≥ exp(m).

The minimum forward KL for just that pairwise constraint is:

\[
c_i=\begin{cases}
M\left[r\log\frac r t+(1-r)\log\frac{1-r}{1-t}\right],&r<t,\\
0,&r\ge t.
\end{cases}
\]

Derivation: minimize KL(p_0||p) subject to the ratio constraint and normalization. The minimizing distribution preserves the pair's total mass M and all probabilities outside the pair; inside it, set p(d)=Mt and p(w)=M(1-t). The constraint is inactive if the original ratio already suffices.

This is an exact cost for that **single pair constraint** and a **lower bound** for making d beat every competitor by m. Other competitors can still win after the pairwise projection. Shared LoRA parameters, other prefixes, and task behavior introduce further costs. A low bound does not guarantee a feasible, low-cost target update. A high bound can nevertheless screen out plainly expensive candidates. This derivation is our local analytic design, not a claimed result of the draft-training papers below.

It improves on gap alone: moving a near tie that carries most of the distribution's mass can cost more KL than moving the same logit ratio between two low-mass alternatives. The top-k requirement prevents interpreting arbitrary low-probability vocabulary tokens as good edits.

## Prefix objective

Define a smooth acceptance gate:

\[
s_i=e_i\exp(-h_i/T),\qquad
P_k=\prod_{i=1}^{k}s_i,\qquad
U=\frac1B\sum_{k=1}^{B}P_k.
\]

T is a **training smoothing scale**, not the decoding temperature; decoding remains greedy. A gate reaches 1 when the eligible draft token has margin m, and becomes small as its deficit grows. An excluded proposal has gate zero, so later proposals receive no prefix-utility credit. These gates are not calibrated probabilities and U is not measured acceptance or throughput.

The actual greedy accepted count on a fixed block is the sum of cumulative products of binary matches. U replaces those binary matches with capped smooth gates. This makes it sensitive to reachability and continuation value while restricting which target edits we encourage.

Minimizing -U has, almost everywhere, the same gradient as the following detached-weight hinge:

\[
w_i=\frac{e_i}{T}\sum_{k=i}^{B}P_k,
\qquad
L_{\mathrm{prefix}}=\frac1B\sum_i \operatorname{stopgrad}(w_i)h_i.
\]

Indeed, each active hinge h_i influences all prefix products ending at or after i, with derivative dP_k/dh_i=-P_k/T. The detached-weight form exposes the training priorities and avoids differentiating the weights a second time. Its numerical loss value is **not** -U; recomputing weights can change that value without a corresponding performance change. Log U, true contiguous acceptance, and task quality instead of selecting checkpoints by this weighted loss alone.

### Preventing gradient starvation

Let f be the first actual greedy mismatch in the recorded block under the current target. Define:

\[
L_{\mathrm{first}}=\mathbf1\{f\text{ exists}\}\,\left(\prod_{i=1}^{f}e_i\right)h_f/T,
\qquad
L_{\mathrm{align}}=(1-\rho)L_{\mathrm{prefix}}+\rho L_{\mathrm{first}}.
\]

If a prefix product underflows, this local term can still move an eligible first rejection. Apply it only if all positions through f are reference-eligible; an earlier reference barrier cannot be bypassed merely because incidental drift currently accepts it. If the first rejection is ineligible, it does not push a later token whose acceptance is currently unreachable. When all proposals are accepted but some have less than margin m, the prefix term can add the small margin; once all eligible margins are satisfied, alignment gradients stop.

Start with rho=0.5 during a short fitting diagnostic, then test rho=0.2. The schedule is provisional. Compare against both the old uniform hinge and the prefix objective without the first-rejection term.

## Preservation objective and constraints

At an anchor position x, define full-vocabulary forward KL:

\[
D(x)=D_{\mathrm{KL}}\big(p_0(\cdot\mid x)\,\|\,p_\theta(\cdot\mid x)\big).
\]

For each domain j (math, code, general/chat), measure mean KL C_j and the mean of the largest ceil(0.1 N_j) token costs H_j. H_j is an empirical upper-tail mean, approximating a CVaR-style statistic. It catches cases where a low average conceals a few badly changed predictions. It does not identify semantic importance: one low-KL answer-token change may still make an entire solution wrong.

The proposed constrained problem is:

\[
\min_\theta\;\mathbb E[L_{\mathrm{align}}]
\quad\text{subject to}\quad
C_j\le\epsilon_j,\;H_j\le\epsilon_{j,\mathrm{tail}}\quad\forall j.
\]

The training Lagrangian is:

\[
L=L_{\mathrm{align}}+
\sum_j\lambda_j(C_j-\epsilon_j)+
\sum_j\mu_j(H_j-\epsilon_{j,\mathrm{tail}}).
\]

Both preservation terms compare original and adapted **targets**. They serve a different purpose from draft–target KL or TV alignment. Do not replace the reference with the previous checkpoint: doing so would permit cumulative drift.

Controllers use projected ascent on a budget-normalized, exponentially averaged cost:

```text
multiplier <- clip(multiplier + dual_lr * (EMA(cost)/budget - 1), 0, maximum)
```

Budget normalization changes the controller's step scale. This is a practical controller heuristic for nonconvex training, not a constraint-satisfaction theorem. Persistent violations at the multiplier cap require stopping or rejecting the checkpoint. Mean/tail controllers must be separate per domain; averaging math and chat together can hide a regression. Keep anchor-source statistics separate as well.

Use a mixture of original-target training completions, newly generated adapted-target prefixes, and full draft-block counterfactual prefixes. Retain original-reference scores at identical prefixes. Use deliberate coverage of response and answer/code positions instead of relying entirely on a few uniformly spaced positions. Do not use held-out benchmark examples as training anchors.

## Provisional configuration

The [configuration](../configs/prefix-loss.json) records the starting hypotheses:

| Parameter | Initial value | Purpose |
|---|---:|---|
| Winning margin m | 0.1 logits | Stop acceptance pressure after a small positive lead |
| Smoothing T | 0.5 | Avoid overly sharp, vanishing prefix gates |
| Reference top-k | 5 | Restrict changes to plausible alternatives |
| Reference gap delta | 0.5 logits | Start more conservatively than the old gap-1 pool |
| Pairwise KL lower-bound cutoff | 0.02 nats | Exclude edits with clearly high local distribution cost |
| First-rejection weight rho | 0.5 warmup, then 0.2 | Preserve an optimization signal when prefix products are small |
| Mean KL budget | 5e-4 nats/token/domain | Provisional average-drift limit |
| Upper-tail fraction and budget | 10%, 5e-3 nats/token/domain | Provisional local-drift control |
| Initial mean/tail multipliers | 10 / 1 | Initial penalty strengths, then controlled adaptively |

These numerical budgets do not imply a one-percentage-point quality limit. Calibrate them against validation quality and observed costs. The 0.02 eligibility cutoff is only a lower-bound screen; actual updates still face the tighter mean/tail penalties. A required edit may be rejected by those penalties even after it passes eligibility.

The existing pool provides a useful coverage check: gap≤0.25 retains 133/453 training and 22/97 validation near misses; gap≤0.5 retains 260/453 and 46/97; gap≤1 retains all of them. These counts ignore the new KL-cost filter because the old rows do not store full reference distributions. Collection observed 4,099 first rejections across 96 prompts. The 306 near misses retained by gap≤0.5 are about 7.5% of those original first-rejection observations. This fraction is not a speedup estimate or a ceiling: recovered suffixes and changed trajectories matter.

If useful edits are rare or their true quality cost is too high, this constrained design may produce little gain. A very large improvement and a very small quality budget may be incompatible for this fixed drafter. Measure the opportunity instead of loosening quality controls to force an acceptance headline.

## Implementation and data contract

[scripts/prefix_loss.py](../scripts/prefix_loss.py) implements:

- `minimum_pair_kl`: fixed-reference local cost bound;
- `prefix_acceptance_loss`: eligibility, prefix weights, first-rejection rescue, and diagnostics;
- `preservation_costs`: full-vocabulary mean and upper-tail KL;
- `DriftBudget`: serializable mean/tail controller.

The API accepts aligned `[batch, proposal_position, vocabulary]` logits. Reference logits must come from the immutable original target. Proposal IDs use int64; valid masks contain one contiguous prefix per block. Padded IDs must still be valid vocabulary IDs. Entirely padded blocks contribute zero alignment loss and do not dilute nonempty blocks. Preservation batches require at least one valid position.

For a full input consisting of a committed context followed by draft tokens, logit row t predicts token t+1: select the row **before** each proposal, not the row at that proposal's input position. Verify this alignment against the online decoder before training. Respect EOS and generation-cap censoring. If the target-provided anchor is EOS, there is no trainable draft suffix.

Compute reference logits under `no_grad` with adapters disabled. Stop gradients through original-reference filters, proposals, sampled prefixes, and priority weights. Gradients flow through adapted target logits only. Keep drafter weights, shared embedding/head, and the layers tapped by DFlash frozen. FP16/BF16 loss calculations are promoted to FP32; a later BF16 merge may still change near-tied greedy decisions.

Conceptual use inside a future trainer:

```python
alignment, diagnostics = prefix_acceptance_loss(
    adapted_block_logits, original_block_logits, proposal_ids, valid_mask,
)
loss = alignment
for domain in anchor_domains:
    costs = preservation_costs(
        adapted_anchor_logits[domain], original_anchor_log_probs[domain],
        anchor_masks[domain], tail_fraction=0.1,
    )
    loss = loss + mean_controller[domain].penalty(costs['mean_kl'])
    loss = loss + tail_controller[domain].penalty(costs['tail_kl'])
loss.backward()
# Clip gradients, optimizer.step(), then periodically update controllers from
# detached monitoring windows. Save all controller EMA/multiplier state.
```

For the 3090, process blocks and anchor sources as separate accumulated microbatches to avoid retaining multiple long-context graphs. Compute tail costs over sufficiently many sampled rows; controller monitoring windows should span hundreds of protected positions per domain. A mean of minibatch top-10% means is not exactly the pooled top-10% mean, so label that training approximation and calculate the pooled statistic for monitoring.

The existing `train_lora.py` continues to use the original loss; do not pass the experimental JSON to that trainer. The new `prefix_training.py` collects complete proposal IDs and context/anchor IDs from speculative rollouts, with source prompt groups and collection step, and recomputes immutable original/current logits at identical prefixes. It uses unpadded single-block inputs, fresh train-only prompts, ordinary answer and original-completion anchors, fixed held-out prompt groups, and adapted rollouts refreshed every 256 steps. Replay chooses active alignment blocks with 80% probability when available, with 20% exploration; blocks that lose their alignment signal are removed from that priority pool. Validation samples are fixed and unprioritized. Per-domain and per-source mean/tail controllers use actual pooled token costs for monitoring. These practical sampling choices also require empirical validation.

`run_prefix_overnight.py` runs this trainer with an eight-hour total limit and reserves 90 minutes for quality, distribution-drift, and matched DFlash speed diagnostics. It saves the best checkpoint within measured held-out drift budgets and stops on numerical failures or persistent large training-drift violations. The zero-step adapter remains the fallback when no qualified acceptance gain is found. A limited quality evaluation cannot approve the one-point quality budget, and the run does not automatically promote any checkpoint.

The first overnight run completed on 12 October 2026. Its [result note](prefix-overnight-results-2026-10-12.md) documents the fixed-block acceptance and KL measurements. No trained checkpoint met all provisional KL limits, so the selected checkpoint was the zero-step adapter. Post-run quality and speed results apply to that fallback only.

## Validation and next experiment

The CPU tests check finite-difference agreement with negative prefix utility, stronger weighting for compatible suffixes, no acceptance gradient beyond an excluded rejection, margin saturation, a nonzero rescue gradient under product underflow, greedy tie behavior, padding, reduced-precision finiteness, the analytic KL projection, upper-tail sensitivity, and dual-controller direction/state restoration. These validate the mathematics and implementation, not model-level efficacy.

Run with the required environment:

```bash
/home/harsha/miniconda3/envs/viplol/bin/python tests/test_prefix_loss.py
/home/harsha/miniconda3/envs/viplol/bin/python tests/test_losses.py
```

Before scaling, compare equal-budget runs from a common adapter initialization:

1. Old margin+fixed-KL control.
2. Prefix weighting plus first-rejection rescue, fixed preservation penalties.
3. Add KL-cost eligibility.
4. Add mean/tail drift constraints and adaptive controllers.

Use common data/prompt groups and report ablation coverage: filtering out difficult blocks can artificially inflate a selected-subset acceptance rate. Always evaluate real contiguous acceptance on the same full held-out workloads, including ineligible mismatches, along with speed and generated task quality.

First verify fit on a tiny training-only block set; then validate on new prompt groups. If the model cannot fit easy examples, inspect gradients, clipping, adapter capacity, and BF16 numerics. If only training acceptance improves, refresh/expand data rather than increasing repetitions. Controllers cannot repair an objective or dataset with no useful generalization signal.

Checkpoint eligibility still requires the agreed per-benchmark quality budget. Full generated math/code evaluations and dialogue assessment remain necessary; mean/tail KL cannot certify them. Repeat end-to-end timings under matched inputs, including frozen second-turn histories, and evaluate the deployed merged representation. Report acceptance gain, output length, and actual tokens/second separately. A practical research target is ≥10% more committed tokens/round and ≥5% measured throughput improvement within the quality budget; these are success criteria, not predictions.

## Relation to the literature

[D-PACE](https://arxiv.org/abs/2605.18810) motivates prefix-dependent credit assignment, but trains the drafter with weighted cross-entropy. Our target-logit hinge gates, immutable-reference cost filter, and constrained preservation are a proposed adaptation to a different optimization problem. [LK Losses](https://proceedings.mlr.press/v306/samarin26a.html) concerns overlap-based draft training; its sampled acceptance identity should not be substituted for deterministic greedy agreement.

[xPress](https://arxiv.org/abs/2608.02438) identifies missing causal conditioning in diffusion proposals, which target-only adaptation cannot directly repair. [Approximate Speculative Decoding](https://arxiv.org/abs/2608.03447) motivates inspecting near-miss suffix opportunity, but changes verification rather than weights. [Halfway Speculative Decoding](https://sergiu-nistor.com/assets/publications/Halfway_Speculative_Decoding.pdf) is a target-LoRA precedent with a jointly trained autoregressive drafter; its results do not establish this frozen-DFlash design's efficacy.
