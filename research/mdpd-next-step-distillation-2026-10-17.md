# Target drift after MDPD: warm-start distillation and thinking models

Date: 17 October 2026. Status: research recommendation, not a training run.

Recommendation: test a short distillation warm start on checked draft prefixes,
then continue with MDPD on fresh rollouts. First resolve the decoder's output
disagreements and improve the supply of checked examples. Keep thinking-mode
adaptation as a separate comparison with a drafter trained for that mode.

## What the latest run establishes

Source: [MDPD r03 final report](../results/mdpd-v1-full-s17-r03/final-report.md).

| Observation | Consequence |
|---|---|
| Fixed validation acceptance: 4.555556 -> 4.597222 over 72 blocks. | Three additional accepted tokens; weak transfer to unseen prompts. |
| 64 optimizer steps; cycle 1 at step 32 selected. | This was a short pilot, not a converged test of target adaptation. |
| Next cycle had 31 checked blocks and required 32. | Collection and replay rules stopped training. Drift failure did not stop it. |
| 175 selected records: 170 math and 5 code; no general-language edits. | Alignment data were strongly concentrated in math. General language had preservation data only. |
| 7,416 candidate blocks scored; 311 continuation pairs checked; 260 checks passed. | These are different stages and include repeat checks. They do not measure an intrinsic ceiling on useful edits. |
| Merged mean KL 0.00021849; top-10% mean 0.00155652. | The selected model passed the measured drift limits. |
| Throughput +0.604%; prompt-bootstrap ratio interval 0.9855-1.0160. | The small workload did not establish a speed gain. |
| Exact AR/spec matches: 9/24 base, 6/24 adapted. | Resolve decoder and numerical differences before claiming lossless speedup. |

At LR 3e-5, merged fitting acceptance was 2.431818 for hinge, 2.363636 for CE,
and 2.340909 for projected teachers, from a common 1.954545 baseline. Projected
teachers had lower pooled KL. The comparison does not establish a winner at
equal drift, but it does not support treating projection as the best loss.

The full pilot reset weights after the six fitting controls. Thus CE was a
separate diagnostic, not a warm start for MDPD. This is confirmed in
`scripts/mdpd_training.py`, in `fitting()` and the full-pilot initialization.

The refresh code retains at most 32 fresh and 32 rechecked replay blocks. It
replaces the active pool with this subset. Once an edit no longer provides the
required additional gain, it can leave the alignment pool. This can discard
useful persistent teacher labels. Whether that caused forgetting is untested.

The report supports investigating coverage, optimization strength, and short
training exposure. It does not prove that the target cannot be adapted, that
the KL limit is too tight, or that changing to a thinking model solves the issue.

## Papers with the most direct use for the next decision

Primary papers and author sources were read for their methods and limits.
The following implications for MDPD are proposals, not results from those papers.

| Source | Relevant result or method | Use and limit for this project |
|---|---|---|
| [GKD: On-policy Distillation of Language Models](https://arxiv.org/html/2306.13649), ICLR 2024 | Mixes fixed data with student-generated prefixes and teacher distribution feedback; compares divergences. | Use current adapted-target contexts, plus separately labelled counterfactual draft contexts. The drafter need not be the teacher. |
| [DistillSpec](https://arxiv.org/html/2310.08461v2), ICLR 2024 | Draft-generated data and the choice of divergence affect speculative alignment. | Treat data source and loss as separate variables. It trains the drafter; it does not validate copying a weak drafter into the target. |
| [Medusa](https://arxiv.org/html/2401.10774v3), ICML 2024 | Medusa-2 trains the backbone and prediction heads with a backbone language-model loss and staged training. | Target updates can work with preservation. Its head warmup is not the target-on-draft warm start proposed here. |
| [Halfway Speculative Decoding](https://sergiu-nistor.com/assets/publications/Halfway_Speculative_Decoding.pdf), author manuscript | Joint target-LoRA and EAGLE-style drafter training, with acceptance alignment and target CE. | Close conceptual precedent; not a frozen-DFlash result. It identifies diffusion-drafter transfer as unresolved. |
| [D-PACE](https://arxiv.org/html/2605.18810), preprint | Uses detached prefix/continuation weights with CE for parallel drafting. | Useful credit-assignment control. It trains the drafter; target-side weighting would be our extension. |
| [LK Losses](https://proceedings.mlr.press/v306/samarin26a.html), ICML 2026 | Uses KL/TV scheduling and negative log distribution overlap for drafter training. | Supports a loss curriculum. Its sampled-acceptance identity is not the moving greedy target's argmax objective. |
| [MiniLLM](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8ac015d409635f196f9e3e9dcfb9a94e-Abstract-Conference.html), ICLR 2024 | Uses reverse-KL distillation with a sequence optimization method. | A divergence control, not a reason to reverse KL toward an unchecked drafter. |
| [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/), EMNLP 2016 | Trains on generated sequences as hard labels. | Simple warm-start baseline using checked continuations. Its translation results do not establish DFlash target adaptation. |
| [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), Thinking Machines Lab report | Reasoning experiments start with offline teacher-data SFT, then use on-policy distillation. | Supports testing a two-stage recipe. This is an author experiment report, not proof of our reversed teacher/student setup. |

GKD uses a usable student initialization and does not differentiate through
sampled trajectories in its imitation update. DistillSpec finds that the best
divergence depends on task and decoding mode. These findings argue against
selecting reverse KL, forward KL, or JSD as a universal winner before a matched
comparison. Neither paper makes raw draft proposals correct labels.

## Three meanings of distillation on drafter tokens

1. **Use draft tokens as contexts and p0 as the teacher.** This is useful for
   preservation and recovery. At exact initialization p_theta=p0, full
   distribution KL has zero gradient at every such context. It supplies no
   direct force to accept a currently rejected draft token.
2. **Use draft tokens as hard next-token labels.** This pushes the target
   toward the drafter's decisions. It can also teach draft errors. Restrict
   this signal to selected edits whose completed continuations pass checks.
3. **Use a modified p0 distribution as the teacher at draft contexts.** MDPD
   does this. It directly changes the preferred token while retaining most
   of p0's distribution.

Use the second or third mechanism for acceptance pressure, and the first for
protection. Keep the roles explicit: p0 is the immutable quality reference;
DFlash proposes candidates; p_theta is the model being trained.

DFlash produces parallel block predictions. Its slot distributions are not
automatically the same conditional distributions as p_theta(.|x,d_<i).
Training the target uses the actual preceding proposed tokens and causal
attention. Do not substitute a clean teacher prefix while keeping a label from
a different draft prefix. Do not train arbitrary tokens after an unchecked
earlier rejection as if they were a usable accepted suffix.

## Proposed warm-start loss

Let q_i^* be the MDPD minimum-forward-KL teacher at an approved draft position,
and let delta_d be a point mass at its draft token. Define

\[
q_{i,\rho}=(1-\rho)q_i^*+\rho\delta_{d_i},\qquad 0\le\rho\le1.
\]

Train with

\[
\mathcal L_t=
\mathbb E_{i\in\mathcal E_t}w_i\left[
(1-\rho_t)D_{\rm KL}(q_i^*\|p_{\theta,i})
-\rho_t\log p_{\theta,i}(d_i)\right]
+\lambda\mathbb E_{x\in\mathcal P_t}
D_{\rm KL}(p_0(.|x)\|p_\theta(.|x)).
\]

E_t contains approved edits. P_t contains protected, unedited contexts from
original and current rollouts. Previously approved edits retain consistent
teacher labels in replay; do not silently relabel the same context back to p0.
Start with unit edit weights or the existing selection rule. Compare prefix
value weights separately, with detached and capped weights.

For fixed teachers, the edit loss has the same parameter gradient as
KL(q_i,rho || p_theta); they differ only by a constant with respect to theta.
The logit gradient is p_theta-q_i,rho. At rho=0, this is MDPD. At rho=1, it is
selected-token CE. Intermediate values provide a controlled stronger label.

This has a cost: q_i,rho is not the minimum-drift teacher when rho>0. It can
spend more KL than q_i^*. Compare losses at actual matched drift, and reject
updates that break the budget. Do not describe stronger gradients as proof of
better generalization.

Test a short rho>0 phase, then reduce rho toward zero as the selected draft
tokens acquire a stable winning margin in merged inference. Keep the trained
weights between phases. This is a proposed curriculum, not an established
MDPD improvement. The hard-CE endpoint is an essential control.

Protect unedited contexts from the start. A period of unrestricted drift
followed by an attempted repair is not required. Use p0 permanently as the
drift reference. Reducing the acceptance loss later does not authorize changing
the reference to the warm-start checkpoint.

## Which distillation methods to compare

| Method | Recommended use | Main limitation |
|---|---|---|
| Selected-token CE | Short warm start on checked prefix edits. | Keeps raising confidence; early-stop or transition to a finite teacher. |
| Checked sequence SFT | Higher-coverage alternative using successful forced-prefix completions. | Mask or weight edit spans separately; otherwise the many ordinary tokens can dominate the loss. |
| Forward-KL soft distillation | MDPD or mixed teacher on edited rows; p0 on protected rows. | Soft edit gradients can be small. Shared parameters can still cause broad changes. |
| GKD-style refreshed data | Update the training state distribution after each short cycle. | Actual rollout states and forced draft states are different sources; record both. |
| Reverse KL or generalized JSD | Secondary loss controls against a quality-approved teacher. | They do not directly optimize deterministic prefix agreement. Reverse KL to a weak draft can suppress useful alternatives. |
| Sequence preference or reward training | Later comparison if enough correctly scored competing completions exist. | Task correctness and acceptance are different rewards; overhead and credit assignment are larger. |

Accepted-only draft labels mainly reinforce decisions the target already makes.
Include checked rejected tokens to test whether the method can change the
acceptance boundary. A successful final answer is a useful filter, but it does
not prove every intermediate token is correct or preserve all task behavior.

## Will thinking models do better?

There are two separate questions: can thinking models gain from speculation,
and can their weights be changed toward a frozen drafter with less quality
loss? The first has evidence. The second remains a hypothesis here.

DFlash's thinking experiments use drafters trained on reasoning traces. For
Qwen3-4B on MATH-500 at temperature zero, its reported emitted length is 5.74
with thinking and 7.84 without thinking. These are different trained settings,
not a controlled mode-only ablation. They do not support a general claim that
thinking raises acceptance. [DFlash, Tables 1 and 2](https://arxiv.org/html/2602.06036v1).

The current checkpoint is explicitly documented for thinking disabled.
Enabling thinking changes its input distribution. Use a matched drafter for a
meaningful thinking-mode trial. [Current drafter model card](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16).

Reasoning may offer more alternative wordings and recoverable intermediate
steps while preserving a final answer. SpecReason exploits semantic flexibility
by verifying whole reasoning steps. It changes the inference method and does
not prove that greedy token acceptance or target adaptation improves.
[SpecReason](https://arxiv.org/html/2504.07891).

There is also a specific negative result: privileged-context self-distillation
can harm long reasoning traces and reduce correction-related behavior, while
ordinary on-policy distillation can help in the same study. This is not a
general failure of distillation. It cautions against training an answer-blind
student to copy the confidence of a teacher that has seen a gold solution.
[Rethinking On-Policy Self-Distillation for Thinking Models](https://arxiv.org/html/2607.05184).

My inference: thinking models are an interesting second branch because many
reasoning paths can reach the same answer. They are not the simplest repair
for the present pilot. Longer traces also expose more opportunities for an
early change to affect later reasoning and make outcome checks more expensive.

If tested, start with separate budgets for reasoning and final-answer spans.
Retain protection at both. Treat span-dependent budgets as an ablation, not
proof that reasoning tokens are safe to change. Evaluate long completions,
answer accuracy, truncation, and latency per completed correct answer. The
current 512-token rollout cap is not an adequate default for long reasoning.

## Next experiment in order

1. Diagnose the first AR/spec divergence on identical prefixes. Check cache
   positions, masks, token offsets, and logit margins. Compare block and
   single-token arithmetic under a more stable precision setting. Also check
   merged/unmerged differences separately. Do not assume all mismatches have
   one numerical cause.
2. Separate the persistent checked-teacher archive from the active rejection
   pool. Refill the latter with new prompts. Preserve useful solved labels.
   Allow a declared smaller batch with accumulation when appropriate, instead
   of treating 31 versus 32 examples as a scientific stopping criterion.
3. Improve coverage. Permit checked one-token gains as an ablation. Compare
   one versus multiple edits per prefix at matched cost; validate the whole
   combined prefix. Increase code training diversity. General-language
   alignment needs its own quality checks, not unchecked imitation.
4. Compare hinge, MDPD, CE-only, and CE/mixed-teacher warm start followed by
   MDPD. Carry weights across the warm-start transition. Hold data, update
   exposure, adapter scope, and monitoring fixed in the first comparison.
   Reuse existing records only within their original train/development roles.
5. Then compare fixed data with refreshed data. A proposed diagnostic budget
   is 128-256 total steps, with checkpoints every 32 steps, but only after the
   fresh-data supply and drift checks permit it. This is a test budget, not a
   prediction that more steps improve quality or acceptance.
6. If fitting fails, test adapter capacity within layers 34-35 before changing
   earlier feature taps. If training improves but held-out results do not,
   increase diverse checked data rather than merely repeating the same edits.
7. Require fresh-rollout acceptance, repeated throughput, and complete declared
   task-quality checks before selecting a result. Use multiple training seeds
   for a promising configuration. Report data-generation cost separately.
8. Test a matched thinking target/drafter only after measuring its baseline
   acceptance and the yield of checked low-cost edits. Compare each mode
   against its own unchanged baseline and report task quality and output length.

No training, model changes, downloads, or experiment configuration changes were
performed for this review. Future work must use the `viplol` environment, models
under `/home/vipen/Documents/viplol/models`, and data under
`/home/vipen/Documents/viplol/data`, as required by the current AGENTS.md.
