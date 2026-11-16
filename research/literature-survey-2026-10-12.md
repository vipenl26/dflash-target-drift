# Target drift: literature review and next-experiment recommendation

Review date: 12 October 2026. Project: Qwen3-4B target, frozen Qwen3-4B-DFlash-b16 drafter, greedy decoding, target-only LoRA, provisional maximum quality loss of one percentage point per benchmark.

## Recommendation

Continue investigating target adaptation, but do not simply add steps to the existing configuration. First establish that the adapter can change decisions on a fixed training subset, finish quality evaluation of the continued checkpoint, and test a small, controlled ablation with fresh rollout data. Scale training only after held-out acceptance improves and that improvement translates into repeatable throughput gains within the quality budget.

The literature supports acceptance-aware objectives, realistic rollout prefixes, and explicitly protected target quality. It does **not** establish that more steps on our particular frozen-DFlash, final-two-layer margin-loss experiment will help. The closest joint-target-training paper explicitly leaves diffusion-drafter transfer unresolved.

This recommendation is an inference from the papers and our measurements, not a published result about our exact configuration.

## Search scope and evidence handling

Searched primary papers and official proceedings for target adaptation, joint drafter–target training, acceptance losses, diffusion drafting, near-miss verification, online adaptation, and deterministic acceptance theory. Followed references from Halfway, LK Losses, DFlash, D-PACE, xPress, and AngelSpec. Screened 21 primary papers and inspected relevant methods and experimental sections, with greatest attention to the eight papers discussed below. This is a focused review, not an exhaustive systematic review or a proof of novelty.

Official proceedings verify ICML 2023 for Leviathan et al., ICML 2024 for Medusa, ICML 2026 for LK Losses, and ICLR 2025 for Judge Decoding. DistillSpec's paper identifies ICLR 2024; Direct Alignment identifies an ICLR 2024 workshop. Other entries are described as preprints or as having unverified review status rather than assigning an unsupported venue. Halfway is an author-hosted manuscript with no verified proceedings record here.

PDFs and extracted text are stored under `/home/harsha/viplol/data/target-drift/literature/2026-10-12/`, following AGENTS.md. The [source manifest](literature-sources-2026-10-12.json) records URLs, local paths, byte counts, and SHA-256 hashes. Unversioned arXiv PDF URLs resolve to the versions retrieved on the review date; hashes identify the exact copies. The PDF library preserves sources, not executable instructions.

The [paper index](paper-index-2026-10-12.json) includes titles, authors, publication-status notes, and local PDF paths. A [BibTeX bibliography](target-drift-literature.bib) is provided for citing these sources; some author lists use BibTeX's `and others` abbreviation.

## What our experiment actually establishes

| Measurement | Before continuation | After 256 additional steps | Interpretation |
|---|---:|---:|---|
| Acceptance on 97 held-out near-miss prefixes | 1/97 | 1/97 | No observed improvement on this selected rejection set |
| Mean draft-token logit lead over strongest competitor | −0.59794 | −0.58763 | Small movement, usually insufficient to change the winner |
| Aggregate DFlash throughput on sampled workload | 146.94 tokens/s, original target | 146.58 tokens/s, continued adapter | −0.24%; no clear speed benefit |

Sources: [validation before](/home/harsha/viplol/target-drift/checkpoints/margin-kl-continued-256/validation-before.json), [validation after](/home/harsha/viplol/target-drift/checkpoints/margin-kl-continued-256/validation-after.json), and [speed comparison](/home/harsha/viplol/target-drift/results/dflash-continued-256/comparison.md).

Important qualifications:

- The 97 examples are selected near misses, not random generated tokens. Their low acceptance rate is not the model's overall draft acceptance rate.
- Training used 453 rejection examples from a small set of prompt groups, with 79 ordinary anchor contexts. The extra run made 1,024 rejection-example draws, about 2.26 draws per example on average, sampled with replacement. Including the initial 32 steps gives 288 optimizer steps and approximately 2.54 draws per example; the continuation restarted the optimizer.
- Only 303,104 parameters were trainable: rank-8 LoRA on `o_proj` and `down_proj` in layers 34 and 35. Learning rate was 1e-5, margin 0.1, and preservation-KL weight 10.
- The sampled training ranking loss averaged 0.6551 over the first 32 continuation steps and 0.6256 over the last 32. These use different random examples, so they are not a convergence curve on a fixed set. Mean pre-clipping gradient norm was 3.8868; clipping at 1.0 was active. Nonzero gradients do not prove useful generalization.
- A fixed training-set acceptance evaluation has not been recorded. Consequently we cannot distinguish failure to fit from fitting without generalization.
- Speed checks used one timed run per prompt, 32 prompts per dataset, and up to 512 generated tokens; MT-Bench used 64 turns. The stratified workload bootstrap gave a throughput-ratio interval of approximately 0.9792–1.0157. That reflects prompt variation, not repeated-timing noise.
- MT-Bench second-turn histories differ for some conversations. The comparison reports input identity. Speed measurements used BF16-merged adapters, while training validation used unmerged PEFT inference; numerical equivalence is not guaranteed.
- The earlier quality checks applied to the initial 32-step pilot. They do not approve the continued checkpoint or its merged deployment representation. The one-point quality budget remains unverified.

## Closest papers and critical reading

### 1. Halfway Speculative Decoding — Nistor, author-hosted manuscript

[Halfway Speculative Decoding: Direct Acceptance Rate Optimization with Joint Drafter-Target Training](https://sergiu-nistor.com/assets/publications/Halfway_Speculative_Decoding.pdf).

**Closest conceptual precedent.** Jointly trains an EAGLE-style drafter and target LoRA with adaptive KL/TV alignment plus target cross-entropy. Uses Llama-3.1-8B-Instruct, rank 16 across attention/feed-forward projections, and independently trained runs on 10K–60K target-generated examples. Evaluation uses temperature-1 chain sampling.

It reports MT-Bench emitted length 3.88, but Table 1 mixes temperature-labelled external baselines; this is not a controlled estimate of the target update's contribution. Perplexity and multiple-choice accuracy do not replace generated math/code quality checks. Accuracy also trends downward. The limitations explicitly leave transfer to parallel diffusion drafters unresolved. It trains both models, unlike our fixed-drafter experiment. Treat it as a related-method baseline and preliminary evidence, not certification of our quality budget or a reason to copy its learning rate.

### 2. Medusa / Medusa-2 — Cai et al., ICML 2024

[Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://proceedings.mlr.press/v235/cai24b.html); [full paper](https://arxiv.org/abs/2401.10774), Sections 2.2 and Appendix B.

**Established target-training precedent.** Medusa-1 trains heads with the backbone frozen; Medusa-2 jointly trains heads and backbone. The recipe protects the backbone through its own next-token loss, different learning rates, and warmup. The proceedings report 2.3–2.8× speedup for Medusa-2.

This demonstrates that updating a target for speculative inference is not a new idea in itself. Its heads, tree verification, and optional typical acceptance differ substantially from DFlash. Quality protection must be evaluated on the resulting target; updating its weights does not preserve the original model's distribution.

### 3. LK Losses — Samarin et al., ICML 2026

[LK Losses: Direct Acceptance Rate Optimization for Speculative Decoding](https://proceedings.mlr.press/v306/samarin26a.html); [full paper](https://arxiv.org/abs/2602.23881), Sections 3–5 and Appendices B/D.

**Strong acceptance-loss reference.** Compares adaptive KL/TV blending and negative log-overlap against KL-only draft training. Across four drafter architectures and six targets, reports up to 8–10% improvement in average accepted length. The target is fixed. Training uses target-generated responses to 660K prompts.

The overlap identity concerns rejection sampling, not our deterministic token-ID rule. A point-mass target makes negative log-overlap become drafter cross-entropy; that observation does not provide a gradient through a moving target's argmax. The paper's gradient arguments are for trainable draft logits. Accepted-length improvements are not equivalent to equal throughput improvements.

### 4. D-PACE — Wu et al., 2026 preprint

[D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting](https://arxiv.org/abs/2605.18810), Sections 3–5 and Appendices B/C.

**Closest model-and-decoder loss study.** Tests Qwen3-4B DFlash, block size 16, greedy and sampled decoding. Replaces fixed position decay with detached weights derived from cumulative prefix confidence and continuation value. Reports roughly 8.0–9.7% better average decoding speedup in the main Qwen3-4B configurations.

Uses a released 100K target-generated dataset; trains the drafter, not the target. Its confidence product is explicitly a surrogate. Table 3 shows acceptance flattening late in training, with a small decline at epoch 9 for the full objective. This supports diagnosing bottlenecks and choosing checkpoints, not monotonically increasing steps. Applying its weighting to target ranking losses would be our proposed extension, not D-PACE's tested algorithm.

### 5. xPress — Wang et al., 2026 preprint

[xPress: Parallel Refinement for Diffusion Drafters in Speculative Decoding](https://arxiv.org/abs/2608.02438), Sections 3–5.

**Relevant architectural bottleneck.** Parallel diffusion proposals may be individually likely but inconsistent with preceding proposed tokens. A causal refiner and parallel Jacobi iterations repair those dependencies. On Qwen3-8B it reports about 30% higher average acceptance length and approximately 1.3× throughput relative to DFlash under greedy decoding.

The drafter/refiner is trained; the target remains the verifier. Our target adapter cannot add causality to a frozen drafter. Making one rejected token win may expose another rejection immediately afterward. This makes full-block and actual rollout evaluation essential. It does not prove that all our rejections arise from this mechanism.

### 6. AngelSpec — Liu et al., 2026 preprint

[AngelSpec: Towards Real-World High Performance Inference with Speculative Decoding](https://arxiv.org/abs/2607.25852), Sections 2.2–2.3 and 3.3.

**Useful objective and rollout framework.** Combines training-time self-conditioning, acceptance-aligned losses, and block-diffusion architecture changes. The MTP recipe starts with LK and then switches to a product-based accepted-length surrogate; DFly cold-start additionally uses D-PACE weighting. Target backbone and language-model head are frozen.

Early rejections remove later tokens' value, motivating prefix-based credit assignment. Products can give weak gradients before alignment improves, motivating staged training. Its architecture, domain data, and scheduling also change, so end-to-end gains cannot be attributed solely to the loss. Its sampled overlap objective is not directly our deterministic target-only objective.

### 7. Approximate Speculative Decoding — Feng et al., 2026 preprint

[Approximate Speculative Decoding](https://arxiv.org/abs/2608.03447), Method and Experiments.

**Closest near-miss alternative.** Accepts selected non-greedy draft tokens using target-logit regret, a per-block exception cap, and a persistent request budget, reusing an already-scored compatible suffix. Needs no model fine-tuning. Reports 3.05–15.26% fixed-work throughput gains on its primary tasks.

This is approximate verification, not strict verification with a trained target. It bounds local regret rather than semantic error. Some reported quality drops reach 1.52 percentage points, exceeding our provisional budget. It is an informative comparison for whether small mismatches contain useful speed opportunity, not an automatically acceptable replacement.

### 8. When Is a Draft Accepted? — Sharma, 2026 preprint

[When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding](https://arxiv.org/abs/2606.30265).

**Relevant deterministic theory.** Derives local KL certificates and margin-based bounds for greedy, relaxed, and tree acceptance, with Qwen3 distribution analysis. It distinguishes deterministic ranking events from stochastic distribution-preserving verification.

This supports reasoning about local margins. It does not validate our particular target hinge loss, prove training convergence, or translate a small logit gap into a bound on math/code accuracy. Its KL compares target and draft distributions; our preservation KL compares original and adapted targets. Those are different quantities.

## Additional papers screened

| Paper and primary source | What changes | Relevance and boundary |
|---|---|---|
| [Fast Inference from Transformers via Speculative Decoding — Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html) | Verification algorithm | Foundation for exact rejection sampling and acceptance overlap. Exactness refers to the verifier being used. |
| [DFlash — Chen et al., 2026](https://arxiv.org/abs/2602.06036) | Parallel drafter | Our architecture reference. Frozen-target distillation, target-generated data, masked-block training, and exponentially decayed position loss. The paper describes a mixture of around 800K samples; this is not a minimum required dataset size for target LoRA. |
| [DistillSpec — Zhou et al., ICLR 2024](https://arxiv.org/abs/2310.08461) | Drafter | Finds student-generated on-policy data and task/decoding-specific divergence important. Reinforces prefix-distribution alignment rather than supervised loss alone. |
| [Direct Alignment of Draft Model for Speculative Decoding with Chat-Fine-Tuned LLMs — Goel et al., ICLR 2024 workshop](https://arxiv.org/abs/2403.00858) | Drafter | Target-generated instruction responses and TVD++ loss with variance reduction. Fixed target; a useful alternative acceptance-loss baseline. |
| [EAGLE-3 — Li et al., 2025](https://arxiv.org/abs/2503.01840) | Feature-conditioned drafter | Training-time testing uses drafter-produced states rather than perfect training states. Its larger-data gains depend on an improved architecture/training setup. |
| [Online Speculative Decoding — Liu et al., 2023/2024 versions](https://arxiv.org/abs/2310.07177) | Drafter updated online | Uses live verification information for distillation. Supports refreshing relevant rollout data as the workload changes; does not adapt the target. |
| [Efficiently Aligning Draft Models via Parameter- and Data-Efficient Adaptation — Lin et al., 2026](https://arxiv.org/abs/2603.09527) | Private draft expert/router | Shows fine-tuned targets can reduce old-drafter acceptance; adapts only lightweight private components with selected, regenerated data. Relevant evidence for target-change distribution mismatch. |
| [DFlare — Zhang et al., 2026](https://arxiv.org/abs/2606.02091) | Draft conditioning/capacity/data | Layer-specific fusion of broader target features and data scaling improve DFlash baselines. A frozen drafter's conditioning/capacity may remain a bottleneck regardless of target training duration. |
| [Accelerating Speculative Decoding with Block Diffusion Draft Trees / DDTree — Ringel and Romano, 2026](https://arxiv.org/abs/2604.12989) | Candidate-tree construction/verification | Reuses one-pass DFlash distributions without retraining the drafter. A useful fixed-weights control; needs tree-attention integration and a cost-aware node budget. Its optimality is for a draft-based surrogate. |
| [Judge Decoding — Bachmann et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/656d6174fd5ffb01c843f269649ab5cb-Abstract-Conference.html) | Learned verification head | Accepts correct continuations that may not align tokenwise. Separates task correctness from exact distribution preservation. Judge errors need quality evaluation. |
| [Steering Pretrained Drafters during Speculative Decoding — Berdoz et al., AAAI 2026](https://arxiv.org/abs/2511.09844) | Steering mechanism and drafter | Full method also fine-tunes the drafter while freezing the verifier. A frozen-drafter ablation is not evidence that the main method trains only the target. [Official proceedings](https://ojs.aaai.org/index.php/AAAI/article/download/40255/44216). |
| [Draft, Verify, & Improve — Bhansali and Heck, 2025](https://arxiv.org/abs/2510.05421) | Online LoRA draft head | Turns acceptance feedback into KL/RL training signals. Despite the title, backbone and verifier are frozen; not target-adaptation evidence. |
| [TSS: Target-Side Sparsification — Hu et al., 2026](https://arxiv.org/abs/2609.26100) | Target layer-skip path | Selects domain-specific verification paths using acceptance and task metrics, without retraining. Target-side acceptance optimization precedent, but changes computation rather than LoRA weights. The abstract page's submission date and identifier month are inconsistent; do not infer a precise publication date from them. |

Unless a venue is explicitly verified above, the table's year describes the manuscript, not an asserted peer-reviewed publication.

## What follows for our loss

### Keep alignment and preservation separate

Our existing ranking term tries to make a proposed draft token become the adapted target's greedy winner. Our anchor KL tries to preserve the **original target**. In LK Losses, the alignment divergence instead compares **draft versus target**. Replacing our preservation KL with that alignment loss would remove the same preservation objective rather than improve it.

The current capped hinge is a reasonable first surrogate for greedy agreement: it stops rewarding a token once the desired lead is reached. It is not a directly validated method from these papers. Candidate selection by top-5 rank and logit gap ≤1.0 is a heuristic, not a task-quality guarantee. The margin, selection threshold, KL weight, and adapter scope all require ablation.

### The decoder rewards a contiguous prefix

For a fixed recorded block of B draft proposals, let `I_i` be 1 if proposal i is the current target's greedy winner under that block's preceding draft tokens, and 0 otherwise. The number of accepted draft tokens is exactly:

```text
accepted_draft_tokens = sum over k=1..B of (I_1 × ... × I_k)
```

This is an accounting identity for a fixed block; averaging it over actual rollout blocks gives the relevant acceptance measurement. There is no independence assumption in this indicator identity. In our b16 implementation, B is 15 draft proposals; the additional target-produced token is accounted for separately.

For training, a possible **new hypothesis** is to replace the indicators with sigmoid functions of target draft-token margins and maximize the resulting prefix sum, plus original-target preservation. These sigmoid values are smooth gates, not calibrated acceptance probabilities. They do not make the objective an exact estimator of real throughput. Any rollout is treated as fixed during the update; fresh rollouts are needed after the model changes. Prefix products can suppress gradients, so first-rejection ranking remains a useful warmup/control.

A cheaper ablation is to keep the capped hinge and weight each first rejection by the compatible suffix it could unlock. That value must be estimated from block records and rechecked under the adapted target, not assumed equal to the entire remaining block. This is inspired by prefix-value objectives; it is not a published D-PACE target-training recipe.

### Small KL is not a one-point accuracy certificate

KL controls disagreement at measured prefixes. Adaptation can change future generated prefixes, where the model encounters other distributions. A small token-level divergence, perplexity change, or mean logit gap does not establish that generated math answers or executable code remain correct. This is why acceptance, drift, generated task quality, and measured speed must all be tracked.

### Freezing features protects only identical prefixes

Our adapters sit after all drafter feature taps, so they leave those taps unchanged on identical token prefixes. Once target outputs change, subsequent prefixes and their features can still change. The fixed DFlash model then receives contexts absent from the original recorded training set. This is our inference from the architecture and rollout mechanism, consistent with the adaptation and exposure-bias literature above.

## Proposed next experiment, before a longer run

### A. Diagnose fitting and deployment numerics

1. Score a fixed training subset and all 97 validation examples at the original model, pilot, and continuation checkpoints. Record greedy match, satisfied margin, and gap quantiles, broken down by domain and rejection position. Comparing random training losses is insufficient.
2. Overfit 16–32 training-only examples with the same scope as a short diagnostic. Compare ranking-only versus ranking-plus-KL. This distinguishes basic fitting capacity from preservation interference; do not select the ranking-only model for deployment.
3. Log the ranking and preservation gradient norms separately, their relative direction, clipping frequency, and adapter update norm. The KL scalar being small does not prove its gradients are negligible; λ=10 does not prove it is excessive.
4. Compare unmerged and merged BF16 decisions on identical saved prefixes, especially near ties. Small changes can be hidden or changed by numerical rounding. Diagnose this before interpreting tiny acceptance or speed differences.

### B. Run a small staged ablation

| Stage | Proposed comparison | Question answered |
|---|---|---|
| Learning rate | 1e-5 versus 3e-5 versus 1e-4, same examples/scope | Are current updates simply too small? |
| Preservation strength | Weights 1, 10, 100 at the best diagnostically useful learning rate | Which setting gives a useful acceptance–drift tradeoff? |
| Data | Existing pool versus fresh rollouts from disjoint training prompts | Is training constrained by repetition or stale prefixes? |
| Objective | Existing hinge versus suffix-value-weighted hinge; later, smooth prefix objective | Does accounting for block utility help? |
| Capacity, if fitting still fails | Rank 8 versus 16, or additional projections only in layers after the last tap | Is the current adapter scope restrictive? |

These values are proposed experimental ranges, not copied prescriptions or expected guarantees. Use staged comparisons rather than a full combinatorial grid, fixed seeds and evaluation prompts, comparable example exposure, and separate fresh optimizer runs. Keep the original checkpoint as the common reference. Avoid expanding adapters into tapped layers without explicitly changing the feature-preservation assumption.

For an initial fresh-data pilot, 500–1,000 disjoint training prompts is a practical proposed budget, not a paper-derived minimum. Collect complete draft blocks: all proposal IDs, per-position target decisions/gaps, first rejection position, compatible suffix length, prompt group, domain, and target checkpoint. Maintain separate replay of earlier rollouts and original-target anchors. Keep all evaluation prompts out of training and refresh collection.

Checkpoint selection should use a validation set that differs from the final speed and quality tests. Choose by the speed–quality tradeoff, not minimum training loss. Early-stop when held-out accepted length stops improving or quality exceeds the budget.

### C. Require evidence before scaling

- Finish generated-task quality checks for the continued checkpoint, including the merged representation used for speed tests. Preserve benchmark-specific metrics: math answer accuracy and code pass@1; use an appropriate dialogue evaluator separately.
- Evaluate full benchmark sets where feasible for the finite-benchmark one-point budget. At 32 examples, one changed answer is 3.125 percentage points; the current sample cannot substantiate that budget. Report paired outcomes and uncertainty when making a claim about generalization beyond those examples.
- Repeat paired timings in alternating original/adapted order, with the same prompts and frozen second-turn histories. A practical proposed target is at least three repetitions and a predeclared improvement threshold such as 3%; neither is a literature-established universal standard. Extend timing if uncertainty still covers zero.
- Track committed tokens per round, end-to-end tokens/s, decode tokens/s, prefill time, and verification cost. Extra accepted tokens can be offset by overhead or by changes in output lengths.

If the adapter can fit training examples but held-out acceptance remains flat, additional passes over the same 453 examples have weak justification: prioritize fresh data, objective design, or a drafter-side control. If it cannot fit, investigate optimizer/numerics/scope before collecting much more data. If acceptance improves but throughput does not, investigate block size and runtime cost. If speed improves but quality exceeds the budget, reject that checkpoint.

## Positioning the research contribution

Do not claim the first use of target fine-tuning for speculative decoding: Medusa-2 and Halfway are relevant precedents. The more specific candidate contribution is **feature-preserving, target-only adaptation for an existing frozen parallel DFlash drafter, trained on selected rejection prefixes and evaluated on a measured speed–quality frontier**. The search did not establish a paper with exactly that entire setup; this is an identified gap within this review, not a novelty proof.

Useful controls are the unchanged target/drafter pair, current hinge-plus-KL, an equivalent-budget drafter adaptation where feasible, and an inference-only tree or approximate-verifier alternative with its quality contract clearly specified. A credible result needs matched data and decoding conditions, several seeds or repetitions, and evidence that gains generalize across domains and longer outputs.

## Reading order

Read Halfway and Medusa-2 for target-training precedents; D-PACE and LK Losses for objective design; xPress and AngelSpec for prefix/causality constraints; ASD for the near-miss alternative; then DistillSpec, EAGLE-3, and EDA for rollout-data and adaptation lessons.
