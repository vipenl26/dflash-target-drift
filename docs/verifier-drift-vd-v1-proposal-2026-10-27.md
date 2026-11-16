# Verifier drift (vd-v1): move the drift from the target's logits to the target's accept decision

Status: proposal. Written 27 October 2026, 05:50 UTC (11:20 IST). No code
and no run yet. This note continues
[target-drift-report-2026-10-25.md](target-drift-report-2026-10-25.md)
(sections 1 to 12) and
[results/co-align-v1/report.md](../results/co-align-v1/report.md).
Literature read on 27 October 2026: 40 papers, with the limitation and
future-work sections of the 25 closest ones (section 3).

## Contents

1. The idea in six lines
2. Why the weights are the wrong place for the drift
3. What the papers say, and what we borrow
4. The experiment: vd-v1
5. Gates and pre-registered outcomes
6. Cost and plan
7. Risks
8. Alternatives considered, and why not now
9. Sources

## 1. The idea in six lines

1. Keep the target weights frozen. Keep the DFlash drafter frozen.
2. Change the target's accept decision. At the first mismatch of a block,
   a small judge head on the target's own signals decides if the draft token
   is a safe alternative. If yes, the target admits it and keeps the draft
   tokens after it that it already verified.
3. Train the judge on labels that we can check: "after this admission, the
   original target still gets the answer right, in no more verifier rounds".
4. Give the judge the same drift budget that we gave the LoRA adapters:
   at most 2.8 changed tokens per 100, the argmax-flip rate of INT8
   quantization, with a per-request ledger.
5. Measure verifier rounds per completion, not only tokens per round.
   Rounds are time. Report completion length, correctness on full
   benchmark sets, and wall-clock in an exclusive window.
6. Our own data says the admissible set is there: relaxed verification at
   1 nat gives +13% tokens per round on math with correctness unchanged, at
   2.3 changed tokens per 100. Every trained adapter gave at most +0.4%.

## 2. Why the weights are the wrong place for the drift

### 2.1 Under greedy decoding, every target-side gain is a change of output

The output of strict verification equals the output of the target alone.
A change in acceptance with a fixed drafter therefore needs a change in
the target's output. Weight drift and verifier relaxation are two ways to
make the same kind of change. They differ in what the decision can see.

- A weight-drifted target decides at position t from the context before t.
  It does not see the draft token c_t. To prefer c_t over its own choice
  r_t, layers 34 and 35 must predict, from context alone, what the drafter
  will propose and that the proposal is safe. The design note of 24 October
  (section 4) showed that a 0.6 M parameter adapter cannot copy a 0.5 B
  drafter. The measured result: near-tie recall rose from 7% to 29%, but
  gained and lost blocks stayed in balance on new prompts (ratio 0.77 to
  1.38). Best net change: +0.4%.
- A verifier rule decides after it sees both tokens, r_t and c_t, the gap
  between them, the target's state after it reads c_t, and the draft tokens
  after t that the same forward pass already verified. No learning of the
  drafter is needed. The rule only has to tell a safe alternative from an
  unsafe one.

### 2.2 The mismatch distribution leaves only this route for a frozen pair

Of 74,869 drafter-target mismatches on the benchmark blocks, 6.3% have a
gap of 1 nat or less, 11.3% of 2 nats or less, and 80% are above 4 nats.
A weight change inside the INT8 budget can only reach the near ties. A
verifier rule can admit a token at any gap, because the cost is measured
on the answer, not on the logits. The hazard is flat along the block
(about 0.15 on GSM8K), so one admitted first rejection unlocks about 1/h,
that is 5 to 7 more accepted tokens. This is why the small tier moves
tokens per round by 13%.

### 2.3 The measured headroom, in rounds

E0 (19 October, original target, 40 math, 32 code, 16 general prompts):

| Domain | Rule | Tokens/round | Correct | Length ratio | Changed tokens per 100 | Rounds ratio (length / tau) |
|---|---|---:|---:|---:|---:|---:|
| math | greedy | 6.14 | 97.5% | 1.000 | 0.2 | 1.000 |
| math | delta 1 | 6.95 (x1.13) | 97.5% | 1.025 | 2.3 | 0.905 |
| math | delta 4 | 7.68 (x1.25) | 95.0% | 1.017 | 5.5 | 0.812 |
| code | greedy | 6.05 | 50.0% | 1.000 | 0.2 | 1.000 |
| code | delta 1 | 6.34 (x1.05) | 46.9% | 1.057 | 1.7 | 1.007 |
| code | delta 4 | 6.70 (x1.11) | 56.3% | 1.071 | 3.9 | 0.966 |
| general | greedy | 2.98 | - | 1.000 | 0.3 | 1.000 |
| general | delta 1 | 3.21 (x1.08) | - | 1.002 | 2.9 | 0.932 |
| general | delta 4 | 3.59 (x1.20) | - | 0.991 | 10.5 | 0.825 |

Three readings:

1. INT8 quantization changes 2.8 argmax decisions per 100 tokens and costs
   0.0057 nats per token. The delta-1 rule changes 2.3 per 100 on math and
   costs 0.0007 nats per token in the minimum-KL accounting of the design
   note (section 3). The delta-1 rule is a smaller drift than INT8.
2. On code the delta-1 rule makes completions 5.7% longer, so it saves no
   rounds. This is the "length inflation" effect that arXiv 2610.23818
   reports for twelve model pairs. Tokens per round is not time. Rounds are.
3. The admissions are not equal in value. A fixed delta admits a near tie
   also when no verified draft token follows it. A rule that admits only
   when the admission unlocks verified tokens spends less of the budget for
   the same gain. The verification pass already knows this value.

### 2.4 The literature agrees

No paper gains by training a target against a frozen drafter. Every
target-side gain in print (Medusa-2, LayerSkip, multi-token prediction,
DeepSeek MTP, Speculative Streaming, SPACE, Halfway) comes with the
drafter's gradient inside the target and a co-adapting drafter, at a
quality cost of 0.4 to 9 points at 8 B scale or below. The only joint
target-drafter paper on acceptance (Halfway, 2026) reports about +1%
for the target's share, the same as our co-align-v1. Section 3 has the
quotes.

## 3. What the papers say, and what we borrow

Quotes are exact fragments from the arXiv text, with the section named.
Paraphrases are marked. Section 9 lists the identifiers.

### 3.1 Verifier side

| Paper | What it does | Result | What they leave open, what we borrow |
|---|---|---|---|
| Judge Decoding (2501.19309, ICLR 2025) | Linear judge on the target's last-layer state at the draft token; about 500 hand-annotated answers | Llama 8B to 70B: accepted length 6.4 to 18.8 | App. A: "An obvious limitation is the loss of the mathematical guarantee to match target quality." "the target model needs to be of sufficient size to be able to provide accurate judgements." "new tasks do require careful annotation of data to maintain quality." Sec. 5.3: "to maintain target quality it is required to train the judge on data of similar nature." App. B.2: "the judge was tuned to rather reject than accept when in doubt". We borrow the judge on the hidden state, the reject-when-in-doubt tuning, and in-domain supervision. Warning: they name a light drafter with a small target as their weak case. |
| Approximate Speculative Decoding, ASD (2608.03447, 2026) | Training-free greedy rule: admit a mismatch if the target log-prob gap is small; at most 2 per block; a per-request regret ledger; keep the verified suffix after an admission | Qwen3-14B + DSpark: accepted length 3.85 to 4.20, throughput +3.6% to +11.7%, accuracy -0.64 to +1.17 points | "ASD bounds accumulated local regret but does not guarantee identical outputs, semantic preservation, or task correctness." The regret "is an accounting quantity, rather than a calibrated error probability". Protocol: "freeze the verifier controls on disjoint data, then audit natural-EOS task quality". We borrow the ledger, the suffix reuse and the audit protocol. The open item is the calibration of the gate. |
| SelfJudge (2510.02329) | Logistic head on the target state; self-supervised labels from token substitution and suffix likelihood | Llama-3.1 8B/1B GSM8K: accepted length 9.14 to 11.29, +23% tokens/s, accuracy -1.6 on average (MATH-500 -3.2) | Conclusion: "we have not yet investigated the scaling laws that relate the volume of training data to verifier performance". We borrow automatic labels. Warning: a likelihood proxy as label loses accuracy. |
| Revisiting Lossy Verification (2607.26627) | Diagnoses lossy rules; mines labels by answer equivalence (swap the token, let the target finish, compare the final answer) | Abstract: "well-designed relaxation principles, namely overshoot suppression and supervision quality, matter far more than the linear interpolation between draft and target." | App. E: "The discarded set thus appears to be a promising target for further acceleration at negligible quality cost." We borrow answer-equivalence labels and target-anchored admission. |
| Acceptance Is Not Speed (2610.23818, October 2026) | Five relaxed rules on twelve pairs, including Qwen3-8B + DSpark | 1.34x accepted tokens per round, 1.54x longer completions, median wall-clock 1.01x, accuracy down in 198 of 300 cells | "Overall, accepted tokens per round alone is an unreliable measure of decoding speed under relaxed verification." "the promising direction is not accepting more of the drafter's tokens but choosing which ones to admit". "completion length and verifier rounds have to be reported next to it". We borrow rounds and length as the metric, and admission by value. |
| A Practical Investigation of Training-free Relaxed SD (2607.08690) | Relaxed rules with a light MTP drafter | Only rules that bound the deviation from the target survive | "Relaxation hyperparameters are not guaranteed to generalise between evaluation tasks". We use target-anchored signals only. TriSpec (2601.23180) agrees: drafter-confidence rules lose 11 to 21 points on Qwen3-32B. |
| Fuzzy Speculative Decoding (2502.20704) | Divergence threshold between draft and target distributions | Tunable accuracy-runtime trade-off | Sec. 7.1 names "training a classifier to predict which tokens will be accepted and which will be rejected" and "the testing and development of a novel divergence types to identify which candidate tokens should be accepted". Sec. 9: "The biggest limitation of our method is that it is not preemptively known what threshold" gives what quality. The learned admission is their named next step. |
| MARS (2601.15498), AdaptiveSpec (2609.02897), Nucleus SD (2610.07822) | Fixed margin or top-p rules on the target distribution | AdaptiveSpec keeps 94% to 96% of lossless accuracy; MARS GSM8K 0.934 to 0.929 | MARS: "exploring margin-aware decisions at higher semantic or structural levels is beyond the scope of this work." |
| Reward-Guided SD (2501.19324) | Accept a draft step if a process reward model scores it above a threshold | MATH-500 85.6 to 88.0 with 4.4x fewer FLOPs | "We believe that a general-domain PRM and dedicated tuning of delta could further boost the performance." Their Prop. 2.2 is the formal template: a reward-monotone gate keeps the expected reward. |
| When Is a Draft Accepted? (2606.30265) | Exact KL certificates for greedy and relaxed acceptance on Qwen3 | Relaxed criteria certify acceptance on low-margin steps | No bound on output quality. Sec. 6.4: "Some relaxed acceptance schemes can cause almost every draft to be accepted." The quality side needs measurement, which is what the labels in section 4 do. |
| Medusa typical acceptance (2401.10774); Leviathan lenience (2211.17192, App. A.5); DistillSpec (2310.08461) | Entropy-scaled or probability-ratio thresholds | Typical acceptance reduces to greedy at temperature 0 | Our delta rule is Leviathan's argmax lenience with delta = -ln(l). DistillSpec Sec. 5.3: "a leniency parameter (eps) can help interpolate between these two approaches". |

### 3.2 Target side

| Paper | What it changes on the target | Result and quality cost | What they leave open |
|---|---|---|---|
| Medusa-2 (2401.10774) | Backbone LoRA trained with the heads; self-distillation with KL to the original model | Medusa-1 2.18x to Medusa-2 2.83x on Vicuna-7B; MT-Bench -0.14 to +0.05 | Sec. 2.3.2 (paraphrase): training the backbone on self-generated data degrades quality, so the loss uses KL to the original model. The backbone's share is never isolated from the heads. |
| LayerSkip (2404.16710) | Early-exit loss and layer dropout; the target drafts itself | Llama3-8B GSM8K 54.2 to 45.0, HumanEval 37.8 to 28.7 | Conclusion: "we would like to increase the accuracy of early-exit layers"; "we hope that our proposed techniques may be combined with parameter efficient techniques suchs as LoRA". |
| Multi-token prediction (2404.19737) | n prediction heads during pretraining | Gains only at 6.7 B and above on code; losses at 0.3 to 0.6 B | Conclusion: "we would like to develop improved auxiliary prediction losses that operate in embedding spaces". |
| DeepSeek-V3 MTP (2412.19437) | One MTP module trained with the backbone for 14.8 T tokens | Second-token acceptance 85% to 90% | Nothing about external drafters. The acceptance is a property of co-training at pretraining scale. |
| AdaMTP (2608.00434) | LoRA retrofit of MTP on 7 B to 12 B models | Fixed-horizon MTP "injects noisy, conflicting gradients into the shared backbone, corrupting its core capabilities" (Qwen GSM8K 52.75 to 47.69); adaptive version -0.4 to -1.3 points | The quality cost of a lookahead loss on a small trunk. |
| Your LLM Knows the Future (2507.11851) | Gated LoRA active only at mask tokens; next-token outputs unchanged | 5.2 tokens per step on GSM8K, below DFlash's 6.5 | "explore the impact of this approach during pretraining or downstream task adaptation". It replaces the drafter. |
| Halfway SD (2026, no arXiv id) | Target LoRA trained with an EAGLE-3 head on an acceptance loss | Tau 3.88 against 3.84 drafter-only; "a slight downward trend" in accuracy | Limitations: "it is unclear whether the LK loss transfers directly to this setting ... We leave this extension to future work." (block drafters). |
| EAGLE-3 (2503.01840) | Nothing; the target is frozen | 4.1x to 5.5x | Intro: "predicting the next-next token based solely on top-layer features—which are inherently limited to the next token—". The confident-wrong failure is representational. Their fix is drafter-side: fused features and more data. |
| Bebop (2606.12370), Speed of Light (2512.11718) | Entropy analysis | Acceptance in RL rises because entropy falls; Qwen3 is already low-entropy (0.32 nats) | Sharpening the target is a weak lever for this pair. |

### 3.3 DFlash family

| Paper | What it does | Result for Qwen3-4B | What they leave open |
|---|---|---|---|
| DFlash (2602.06036, ICML 2026) | Block-diffusion drafter on five target layers; target frozen | Mean tau 6.54, 4.91x | "Our key insight is simple: the target knows best." Sec. 5.5.4: "We leave adaptive block-size scheduling to future work." No limitation section. |
| DSpark (2607.05147) | Markov head and confidence scheduling | +16.3% tau over DFlash | Limitations: "Future optimizations could introduce difficulty-aware early exiting within the draft model". Nothing on lossy acceptance. |
| DBloom (2608.30427) | Continuation fine-tune and block expansion of the drafter | Continuation alone: GSM8K 6.47 to 7.50, MBPP 5.95 to 6.75 | "extending the recipe to more drafters and targets is the natural next step." |
| Spec-AUF (2607.01893) | Accept-until-fail drafter loss | +8.8% tau on a ShareGPT drafter (our AUF run: +4.2%) | "whether AUF's stable SFT-side update is preferable to a tuned on-policy RL objective, or only cheaper, is untested." |
| DDTree (2604.12989) | Lossless draft tree from DFlash's per-position distributions | MATH-500 tau 7.72 to 10.71 | "naively using multiple continuations increases the verifier cost and can erase the latency benefit". The largest lossless verifier-side gain for our pair. |
| DFlare (2606.02091) | Deeper drafter, 2.4 M prompts | Mean tau 6.47 to 7.47 | "the training cost of DFlare is high". |
| TSS (2609.26100) | Skip target layers at verification, chosen per domain | Vicuna-7B + EAGLE: accept length 2.70 to 4.53 on translation, within a 5% metric tolerance | Conclusion: "full-depth target verification is not always optimal". Not tested on math or code. |

### 3.4 What follows

1. Relaxed admission is the only frozen-pair route with measured headroom,
   here and in print.
2. The 2026 papers name the four failure modes: trust in the drafter,
   proxy labels, thresholds that do not transfer, and longer completions.
   Each one has a design answer in section 4.
3. The named next steps converge: a learned admission classifier (Fuzzy
   7.1), a calibrated gate (ASD), "choosing which ones to admit" (2610.23818),
   the discarded set (Revisiting App. E), data scaling of verifiers
   (SelfJudge), and higher-level margin decisions (MARS).
4. No paper has done this for a block drafter, where one admission unlocks
   a verified suffix. That is the gap vd-v1 fills.

## 4. The experiment: vd-v1

### 4.1 Hypothesis

A judge head on the target's own verification-pass signals, trained on
answer-checked, round-counted labels, admits enough safe draft tokens to
cut verifier rounds by 10% or more on math and general prompts, inside an
INT8-equivalent decision-drift budget, with no loss on the full benchmark
sets. A fixed gap threshold at the same budget does worse.

### 4.2 The accept rule (one verification pass, no extra target compute)

In each round the target verifies the block as now. Let t be the first
position where the draft token c_t differs from the target argmax r_t.

1. Candidate check. Consider admission only if the gap
   g_t = log p(r_t) - log p(c_t) is at most G_max = 4 nats, fewer than
   M = 2 admissions were made in this block, and the request ledger has
   room (section 4.5).
2. Value. Let Omega_t be the number of draft tokens after t that the same
   pass verified against the draft prefix. Admission of c_t commits
   Omega_t + 1 tokens. Require Omega_t >= k_min (k_min = 1 in the main run).
3. Judge. Compute J(x_t) from the features in 4.3. Admit if J >= theta.
4. Commit. On admission, commit c_t and the verified suffix, and continue
   to the next mismatch in the block (back to step 1). Otherwise commit the
   strict prefix as now.
5. Record per round: admissions, their gaps, Omega_t, tokens committed.

With theta = 1 the rule is strict verification. With J = 1 and
k_min = 0 it is the delta rule of E0. With the ASD controls and no judge it
is ASD.

### 4.3 Features (target-anchored only)

- Scalars: g_t; target entropy at t; log p(c_t); rank of c_t under the
  target; block position; Omega_t; token class of c_t and of r_t (space,
  newline, punctuation, digit, word, other).
- Vector: the last-layer hidden state at position t + 1, after the target
  reads c_t (2,560 values), and at t.
- Not a feature: the drafter's confidence. Two 2026 studies show that rules
  that trust a light drafter fail (3.1). The drafter's confidence enters
  only in an ablation, to measure what it adds.

### 4.4 Labels: single-admission branches off the strict path

For each training prompt, run the strict decoder once and keep its rounds,
length and answer check. Then, for every round's first mismatch with
g_t <= 4 nats: admit c_t and its verified suffix, continue with strict
verification to the end, and record the branch's answer check, its
remaining rounds and its length.

Label y_t = 1 if the branch answer is correct and the branch needs no more
remaining rounds than the strict path from the same round. Otherwise
y_t = 0. Keep both kinds of negatives (wrong answer; correct but slower).
Store the features of 4.3 at the branch point.

- Prompts: 2,000 training-partition math and code prompts from the stage-0
  pools (GSM8K train, MATH train, MBPP train) plus official-format copies
  (`prepare_official_format.py`). No development or benchmark prompt ids.
- Expected: 8 to 10 branches per prompt, 16,000 to 20,000 labelled
  admissions, mixed over gap tiers 0 to 4 nats.
- General prompts have no checker. They are not in the training set. The
  judge is applied to them unchanged and only acceptance, rounds and length
  are reported for MT-Bench. This is stated as unaudited.

### 4.5 Budget: decision drift in INT8 units

- Mean budget: at most 2.8 admitted mismatches per 100 committed tokens,
  measured on the development prompts. This is the INT8 argmax-flip rate.
- KL-equivalent: the sum over admissions of the minimum KL per flipped
  position (design note section 3), divided by committed tokens. Report it
  against 0.0057. At the delta-1 tier it is 0.0007.
- Per-request ledger: admissions so far <= 0.028 x committed tokens + 2.
  When the ledger is full, verification is strict for the rest of the
  request. This bounds the damage on any single prompt.
- Reporting: fraction of outputs identical to strict decoding, completion
  length ratio, verifier rounds.

### 4.6 The judge

- Model A: logistic regression on the scalars of 4.3.
- Model B: a two-layer MLP, inputs = scalars + the two hidden states
  (projected 2,560 to 256), class-weighted cross-entropy, early stopping on
  held-out prompt pools. Minutes to train.
- Threshold theta: the largest admission rate on the 96 development prompts
  that stays inside the 2.8 per 100 budget. Reject when in doubt (Judge
  Decoding App. B.2).
- Report held-out AUC and precision at the budget, by domain and by gap tier.

### 4.7 Controls (same GPU, same prompts, same block size 16)

| Run | Rule |
|---|---|
| strict | the pinned decoder |
| delta-0.5, delta-1, delta-2 | fixed gap, k_min = 0 (E0 rule) |
| asd | ASD defaults: gate 0.25 per remaining position, 2 per block, ledger 8 nats |
| value-delta-1 | fixed gap 1 nat, k_min = 1, our ledger |
| judge-A, judge-B | section 4.6, k_min = 1, our ledger |
| judge-B + drafter confidence | ablation of 4.3 |
| ddtree (optional) | the lossless tree verifier of 2604.12989, as the lossless reference |

### 4.8 Evaluation

1. Official evaluator, 5 sets x 32 prompts, on praj: tokens per round,
   verifier rounds, completion length, admissions per 100, KL-equivalent,
   identical-output fraction, paired bootstrap intervals
   (`compare_acceptance.py`, extended with rounds and length).
2. Full generative sets through the same decoder: GSM8K test (1,319),
   MATH-500, HumanEval (164), MBPP test (500). Strict, the best fixed rule,
   and the best judge. Code rows scored locally in the sandbox
   (`rescore_code.py`).
3. Paired development evaluation, 96 prompts (`eval_levers.py` with the
   judge hook): correctness, regressions, admissions.
4. Speed: strict against the best judge in an exclusive window on the 3090
   (`run_jobs.py --exclusive`), three repeats, with the judge's own time
   measured.

The primary metric is verifier rounds per completion, as a paired ratio.
With an unchanged round cost, it is the decode-time ratio. Tokens per round
is secondary.

## 5. Gates and pre-registered outcomes

Gates for a rule to count:

1. Admissions <= 2.8 per 100 committed tokens on the development prompts.
2. Full-set accuracy within 1 point of strict on each of GSM8K, MATH-500,
   HumanEval and MBPP.
3. Paired development correctness >= reference, at most 1 regression.
4. Mean completion length <= +5% on every set.
5. Judge time <= 2% of the round time.

Outcomes, decided before the run:

- O1, success: judge-B passes all gates, rounds ratio <= 0.90 pooled with
  the 95% interval below 0.95, and beats the best fixed rule at the same
  admission rate by at least 3% in rounds. Claim: the target's accept
  decision is the lever; the verifier-side alignment of the project title
  works at the decision, not at the logits.
- O2, simple rule: a fixed or value-gated rule passes the gates at
  rounds <= 0.92 and the judge adds less than 3%. Claim: the gap plus the
  value gate is enough; publish the budgeted rule.
- O3, fail: no rule passes gates 2 and 3 at the budget. Claim: at this
  budget the admissible set is empty for this pair; the drafter is the only
  lever (DBloom continuation, DFlare, DDTree).

In every outcome, report the math, code and general numbers separately.
Code is expected to gain least (delta-4 oracle +11%, length +7%).

## 6. Cost and plan

| Stage | Work | Cost |
|---|---|---|
| D0 | From the existing block caches: for every first mismatch, gap tier and Omega_t. Table of expected tokens per admission by tier and by k_min. Decides k_min and G_max. | 1 GPU hour |
| D1 | Branch labels (4.4) on 2,000 prompts with the strict DFlash decoder | about 3 GPU hours on praj |
| D2 | Judges A and B, threshold on development prompts | minutes |
| D3 | Official evaluator for the runs of 4.7; full sets for three runs; paired development evaluation | 4 to 5 GPU hours |
| D4 | Exclusive-window speed on the 3090 | 1 to 2 hours, when the GPU is idle |

Code, 1 to 2 days, in `scripts/`: an admission hook in
`levers.relaxed_speculative` (features, judge, ledger, suffix reuse,
round records); the same hook in the official decoder
(`third_party/dflash/dflash/model.py`, behind a flag, strict by default); a
branch labeller; a judge trainer; a full-set runner that saves outputs for
the existing checkers; tests for the rule (theta = 1 equals strict; J = 1
with k_min = 0 equals the delta rule; ledger stops admissions).

Everything runs on praj under `flowdrift`, `specrnn` env, with the
approval rule: prepare, show the command and the cost, then ask.

## 7. Risks

1. Transfer across formats. The judge can learn the prompt format, as the
   SLD adapters did. Mitigation: mixed pools and official-format copies in
   training, hold-out by pool, and the per-format report.
2. Judge false positives on rare contexts. Mitigation: the ledger bounds
   admissions per request; G_max = 4 bounds the gap; reject when in doubt.
3. Small gain on code. The oracle at 4 nats is +11% with 7% longer
   completions. Rounds, not tokens per round, decide.
4. Development set resolution. 80 checked prompts resolve one answer. The
   full sets are the gate, not the development prompts.
5. MT-Bench quality is unaudited. Report acceptance, rounds and length only,
   and say so.
6. Wall-clock can lag rounds if the judge or the longer blocks cost time.
   The exclusive window measures it.

## 8. Alternatives considered, and why not now

- More target LoRA variants (narrow, mid, wide, flip, rank 64). Capped at
  +0.4% by the information argument of 2.1 and by eleven runs. Not again.
- An embedding-space lookahead loss on the tapped layers 9, 17 and 25
  (Gloeckle's future-work item). It is the only target-side mechanism aimed
  at the confident-wrong tokens. Our feature-side drift and co-align-v1
  tested the same direction through the drafter and measured a null target
  share; AdaMTP measured -0.4 to -1.3 points for a LoRA lookahead retrofit.
  Keep as a later line if vd-v1 reaches O1 and the budget allows a target
  change.
- Simultaneous Medusa-2-style joint training with DFlash unfrozen. The
  closest published result (Halfway) gives about +1% for the target's share.
- Layer skipping of the target (LayerSkip, TSS). Quality costs of 6 to 9
  points with training, or a 5% metric tolerance without. Outside the
  budget.
- Sharpening the target (entropy minimization). Qwen3 is already at 0.32
  nats; drafters sit about 2x below the entropy bound; the 80% of mismatches
  are at confident positions.
- Drafter-side and lossless verifier-side options: DBloom continuation
  (+1.0 GSM8K, +0.8 MBPP), DFlare (+1.0 mean), DDTree (+3.0 MATH-500). These
  are bigger lossless gains than any target-side result. They do not drift
  the target. DDTree is the right lossless comparator for vd-v1, and the
  next line if vd-v1 ends in O3.

## 9. Sources

Verifier side: Judge Decoding arXiv 2501.19309; Approximate Speculative
Decoding 2608.03447; SelfJudge 2510.02329; Revisiting Lossy Verification
2607.26627; Acceptance Is Not Speed 2610.23818; Practical Investigation
of Training-free Relaxed SD 2607.08690; TriSpec 2601.23180; Fuzzy SD
2502.20704; MARS 2601.15498; AdaptiveSpec 2609.02897; Nucleus SD
2610.07822; Reward-Guided SD 2501.19324; When Is a Draft Accepted?
2606.30265; Medusa 2401.10774; Leviathan et al. 2211.17192; DistillSpec
2310.08461.

Target side: LayerSkip 2404.16710; Multi-token prediction 2404.19737;
DeepSeek-V3 2412.19437; Speculative Streaming 2402.11131; SPACE
2402.11809; AdaMTP 2608.00434; Your LLM Knows the Future 2507.11851;
Halfway Speculative Decoding (author-hosted, 2026); EAGLE-3 2503.01840;
Bebop 2606.12370; Speed of Light 2512.11718; TSS 2609.26100.

DFlash family: DFlash 2602.06036; DSpark 2607.05147; DBloom 2608.30427;
Spec-AUF 2607.01893; DDTree 2604.12989; DFlare 2606.02091; D-PACE
2605.18810; LK Losses 2602.23881.

## 10. Stage D0 results (27 October 2026, 06:07 UTC / 11:37 IST)

Source: `results/vd-v1/d0-omega.md` and `d0-omega.json`, written by
`scripts/d0_omega.py` from the two block caches of 24 October (10,218
benchmark blocks from 160 official prompts; 4,666 development blocks from
96 prompts). The caches hold the original target's argmax and gap at every
block position, so this stage needs no GPU. It ran in one second on the CPU.

### 10.1 The value of one admission, by gap tier (benchmark cache, all groups)

| Tier of the first mismatch | Share of first mismatches | Mean omega | omega >= 1 | omega >= 2 | Tokens unlocked (1 + omega) |
|---|---:|---:|---:|---:|---:|
| <= 0.5 nats | 10.5% | 1.73 | 54% | 34% | 2.73 |
| <= 1 | 7.3% | 1.47 | 50% | 29% | 2.47 |
| <= 2 | 10.7% | 1.35 | 47% | 27% | 2.35 |
| <= 4 | 12.8% | 1.21 | 44% | 25% | 2.21 |
| > 4 | 58.7% | 0.76 | 29% | 15% | 1.76 |

Readings:

1. About half of the near-tie first mismatches have no verified draft token
   after them. An admission there buys one token and costs one unit of the
   budget. The E0 rule admits them all.
2. Omega falls slowly with the gap. A 2 to 4 nat mismatch that is followed by
   verified tokens is worth as much as a near tie.
3. Code and chat have the lowest omega (HumanEval and MBPP 0.9 to 2.1, MT-Bench
   0.5 to 1.2). Math has the highest. This matches the E0 gains by domain.
4. In the > 4 nat tier, 29% of mismatches still have omega >= 1. The drafter
   often recovers after one token that the target rejects with confidence.
   That is the "discarded set" that a judge could open later. Section 4 keeps
   G_max = 4 for the first run.

### 10.2 One-step rules on the cached blocks (benchmark cache, all groups)

Ratio = tokens per round of the rule over strict, first round only. Gain per
unit of budget = (ratio - 1) / admissions per 100 committed tokens.

| Rule | Ratio | Admissions per 100 | Nominal KL-eq (nats/token) | Gain per unit of budget |
|---|---:|---:|---:|---:|
| delta 1, no gate (E0 rule) | 1.078 | 2.76 | 0.0010 | 0.028 |
| delta 1, k_min 1, M 2 | 1.066 | 1.53 | 0.0006 | 0.043 |
| delta 2, no gate | 1.120 | 4.25 | 0.0036 | 0.028 |
| delta 2, k_min 1, M 2 | 1.101 | 2.33 | 0.0019 | 0.043 |
| delta 2, k_min 2, M 2 | 1.078 | 1.35 | 0.0011 | 0.058 |
| delta 4, no gate | 1.167 | 5.91 | 0.0091 | 0.028 |
| delta 4, k_min 1, M 2 | 1.140 | 3.17 | 0.0046 | 0.044 |
| delta 4, k_min 2, M 2 | 1.106 | 1.82 | 0.0026 | 0.058 |
| delta 4, k_min 1, M 2, INT8 ledger | 1.104 | 2.40 | 0.0035 | 0.043 |

Readings:

1. The gain per unit of budget does not depend on delta. It depends on the
   value gate: 0.028 without a gate, 0.043 with k_min = 1, 0.058 with
   k_min = 2. The gate makes each admission 1.5 to 2 times more valuable.
   Delta only sets how much budget the rule can spend.
2. At the INT8 budget (2.8 admissions per 100), the value-gated rule at 4 nats
   with the ledger gives +10.4% one-step, against +7.8% for the E0 rule at
   1 nat. Same drift, 1.3 times the gain, with a nominal KL-equivalent of
   0.0035 (INT8: 0.0057).
3. One-step ratios are below the decode ratios, because later rounds start
   from a longer committed prefix. E0 measured 1.13 online at delta 1 on
   math; the one-step value on MATH-500 is 1.086. The online run (section 12)
   measures the real ratio, the rounds and the completion length.
4. Decision for the runs: G_max = 4, k_min = 1, M = 2, the INT8 ledger.
   Fixed controls: delta 1 without gate (E0), delta 2 and delta 4 with the gate
   and the ledger. The judge later replaces delta with a learned score at the
   same budget.

## 11. Implementation (27 October 2026)

| File | Content |
|---|---|
| `scripts/admission.py` | `AdmissionConfig`, `Ledger`, `walk_block` (the rule on one verified block), `verified_suffix`, `min_flip_kl`, `block_features` (target-anchored features at the admission), `judge_from_spec` (constant or logistic judge), `admitted_speculative` (the project decoder with the rule), `AdmissionHook` and `generate_with_admission` (the pinned official decoder plus the rule, compiled from the upstream source at first use; the vendored file is unchanged and its hash check passes) |
| `scripts/d0_omega.py` | Stage D0 on the block caches: omega by tier, one-step rules, markdown and JSON |
| `scripts/run_dflash_baseline.py` | New options `--admission CONFIG.json` and `--judge SPEC.json`; records admissions, verifier rounds, output length ratio against the AR pass, admissions per 100 and KL-equivalent in the summary |
| `scripts/compare_acceptance.py` | Also compares verifier rounds and output length, with paired bootstrap intervals |
| `configs/vd-v1/*.json` | `strict`, `delta-1-k0` (E0 rule), `delta-2-k1-m2-ledger`, `delta-4-k1-m2-ledger` |
| `results/vd-v1/chain-d0-online-praj.sh`, `sync-to-praj.sh` | The first GPU chain and the code copy to praj |
| `scripts/vd_v1_online_table.py`, `tests/test_vd_v1_online_table.py` | The online D0 table (section 13) from the compare files and the run records; 6 CPU tests on a synthetic layout |
| `results/vd-v1/pull-from-praj.sh` | Copies the praj outputs and logs to this machine (results only) |
| `tests/test_admission.py` | 14 CPU tests: strict and open-delta equivalences of the block walk, value gate, judge threshold, ledger, the KL table of the design note, decoder equivalences (strict decoder, relaxed decoder, official decoder with the hook), judge features, vendored-source hash, the builder under the evaluator's wrapper of `dflash_generate`, D0 arithmetic |

## 12. First GPU step: the fixed rules inside the official evaluator (ran 27 October 2026, results in section 13)

Chain `results/vd-v1/chain-d0-online-praj.sh` on praj (Slurm job 703):

1. Smoke: 2 GSM8K prompts with the delta-2 rule (about 2 minutes). The chain
   stops if the hook fails.
2. Three rules on the official 5 x 32 prompts, pinned to the prompts of
   `results/dflash-baseline-praj`: `delta-2-k1-m2-ledger`,
   `delta-4-k1-m2-ledger`, `delta-1-k0`. About 15 to 20 minutes each.
3. `compare_acceptance.py` against the strict praj baseline after each rule:
   tokens per round, verifier rounds and output length, with intervals.

Cost: about 1 GPU hour on the 96 GB slice, about 10 GB of memory. The step
answers the online version of section 10: tokens per round, rounds, length
and admissions per 100 for the fixed controls, before any label is made. It
does not score correctness; the outputs are saved for the D3 scorer.

## 13. Online D0 results (27 October 2026, 08:17 UTC / 13:47 IST)

The chain of section 12 ran on praj (Slurm job 703, RTX PRO 6000 Blackwell)
from 07:31 to 08:17 UTC (13:01 to 13:47 IST). All steps exited with code 0.
Each rule run took about 15 minutes. The total GPU time was 46 minutes.

A first attempt at 07:27 UTC stopped in the smoke step after 14 seconds. The
evaluator replaces `dflash.model.dflash_generate` with a capture wrapper at
startup, and the hook builder read the source of that wrapper. The builder
now reads the upstream function from the vendored file. A new test makes the
same replacement and checks the builder.

Full tables: `results/vd-v1/online-d0.md` (from `scripts/vd_v1_online_table.py`).
The pooled numbers were checked again from the raw records. The round count
of the hook is equal to the official round count on every record.

### 13.1 Pooled result: 160 prompts (5 sets x 32) against the strict praj baseline

| Rule | Tokens per round ratio [95% CI] | Rounds ratio [95% CI] | Length ratio [95% CI] | Admissions per 100 | Mean omega | KL-eq per token | Rounds cut per unit of budget | D0 one-step ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `delta-2-k1-m2-ledger` | 1.094 [1.074, 1.115] | 0.909 [0.888, 0.929] | 0.994 [0.975, 1.012] | 2.13 | 2.88 | 0.0020 | 0.043 | 1.088 |
| `delta-4-k1-m2-ledger` | 1.104 [1.077, 1.130] | 0.895 [0.867, 0.923] | 0.988 [0.967, 1.008] | 2.45 | 2.84 | 0.0045 | 0.043 | 1.104 |
| `delta-1-k0` (E0 rule, no gate, no cap, no ledger) | 1.111 [1.092, 1.129] | 0.915 [0.896, 0.936] | 1.015 [1.000, 1.031] | 3.01 | 1.44 | 0.0011 | 0.028 | 1.084 (closest D0 row, cap 2) |

Rounds cut per unit of budget = (1 - rounds ratio) / admissions per 100.
Strict baseline: 13,075 verifier rounds, 5.035 tokens per round.

### 13.2 Rounds ratio by set (rule rounds / strict rounds, 95% CI)

| Dataset | delta-2-k1-m2-ledger | delta-4-k1-m2-ledger | delta-1-k0 |
|---|---:|---:|---:|
| gsm8k | 0.884 [0.842, 0.927] | 0.901 [0.841, 0.959] | 0.904 [0.858, 0.951] |
| math500 | 0.892 [0.855, 0.933] | 0.879 [0.821, 0.928] | 0.880 [0.840, 0.921] |
| humaneval | 0.852 [0.795, 0.912] | 0.842 [0.783, 0.900] | 0.935 [0.891, 0.988] |
| mbpp | 0.917 [0.848, 0.981] | 0.859 [0.802, 0.915] | 0.933 [0.873, 0.991] |
| mt-bench | 0.938 [0.910, 0.965] | 0.927 [0.878, 0.979] | 0.918 [0.891, 0.953] |
| **pooled** | 0.909 [0.888, 0.929] | 0.895 [0.867, 0.923] | 0.915 [0.896, 0.936] |

### 13.3 Readings

1. All three rules cut verifier rounds by 8.5% to 10.5%. All pooled
   intervals are below 0.94.
2. The value gate holds online. Per unit of admission budget, the two gated
   rules cut 0.043 of the rounds and the ungated rule cuts 0.028. D0
   predicted the same two values on the CPU (section 10.2).
3. The gated rule at 4 nats cut more rounds than the E0 rule (0.895 against
   0.915) with 19% fewer admissions (2.45 against 3.01 per 100). This
   difference is inside the intervals at 32 prompts per set. The intervals
   are not paired between rules.
4. The gated rules did not make the outputs longer (length ratio 0.988 and
   0.994). The E0 rule made them 1.5% longer, and 2.5% to 2.8% longer on
   code. Thus the E0 rule has the highest tokens-per-round ratio (1.111) but
   not the fewest rounds. This agrees with E0 on the 3090, where the delta-1
   rule gave no round gain on code.
5. Code gains most with the gate: HumanEval 0.842 and MBPP 0.859 (gated rule
   at 4 nats), against 0.935 and 0.933 for the E0 rule. MT-Bench gains least
   with the gate (0.927 and 0.938). MT-Bench has the lowest mean omega (2.2).
6. D0 predicted the online tokens-per-round ratio of the gated rules (1.104
   against 1.104, 1.088 against 1.094). D0 has no row for the uncapped E0
   rule.
7. The ledger kept the gated rules below the INT8 rate of 2.8 admissions per
   100 tokens (2.13 and 2.45). The E0 rule has no ledger and used 3.01. The
   KL-equivalent of all three rules is below the INT8 reference of 0.0057
   nats per token. The KL-equivalent is the smallest KL that a weight change
   needs to make the same flips. It is a lower bound, not a measured drift.

### 13.4 Limits of this step

- **Correctness is not scored.** The admitted outputs differ from the strict
  outputs on almost all turns. Turn equivalence is not a quality measure: the
  strict baseline itself matches the autoregressive pass on only 13 of 32
  GSM8K turns (bf16 numerics). The saved outputs must be graded (D3) before
  any rule is called safe. 32 prompts per set give a wide interval on
  accuracy; the full-set check stays necessary.
- **Speed is not reported.** The summaries contain wall-clock numbers, but
  the praj slice was not an exclusive window. The hook also adds CPU work in
  each round. Stage D4 measures speed in an exclusive window.
- **No judge yet.** These rules are the fixed controls. The judge must beat
  `delta-4-k1-m2-ledger` at the same budget (outcome O1). If it does not,
  the result is the gated rule and the budget framing (outcome O2).

### 13.5 Next step

Grade the saved outputs (done 27 October 2026, section 14). Then build the
D1 branch labeller.

## 14. Correctness of the online D0 outputs (27 October 2026, 09:12 UTC / 14:42 IST)

Graded on the CPU from the saved outputs of section 13. No new GPU run.
Full tables: `results/vd-v1/correctness.md`. Per-record grades with the
decoded text: `results/vd-v1/correctness/grades-<run>.json`.

### 14.1 Method

- Sets: GSM8K, MATH-500, HumanEval, MBPP; the same 32 prompts in every run.
  MT-Bench is not graded (it needs a judge model).
- Alignment: each prompt maps to exactly one row of the pinned HF split. The
  driver rebuilds every benchmark line from the HF rows and checks all lines
  of the DFlash cache. It also checks the input hash of every record.
- Math (`scripts/answer_grading.py`): the last closed `\boxed{}` answer. No
  answer is a fail. GSM8K: exact rational compare. MATH-500: Hendrycks
  normalization plus structure rules (tuples, sets, matrices) and a small
  symbolic check. Checks: 1319 of 1319 GSM8K reference values round-trip;
  500 of 500 MATH-500 solution answers match; a scan of all 45,150 pairs of
  distinct MATH-500 answers finds no false match.
- Code (`scripts/code_grading.py`): the unit tests in a bwrap sandbox (no
  network, read-only system, CPU and memory limits). Checks: all 164
  HumanEval and all 257 MBPP reference solutions pass; `return None` bodies
  fail on all tasks; loops time out; writes outside `/tmp` fail.
- Statistics: paired over prompts. Exact two-sided McNemar test and a paired
  bootstrap interval (10,000 resamples, seed 0, stratified by set).
- A second full run of the driver gave the same grades.

### 14.2 Result: rule against strict DFlash, pooled over 128 prompts

| Rule | Rule pass | Strict pass | Difference (points) [95% CI] | Rule only / strict only | McNemar p | Both completed: difference |
|---|---:|---:|---:|---:|---:|---:|
| `delta-2-k1-m2-ledger` | 79 | 78 | +0.8 [-3.1, +4.7] | 4 / 3 | 1.000 | -1.1 (88 prompts) |
| `delta-4-k1-m2-ledger` | 83 | 78 | +3.9 [+0.0, +7.8] | 6 / 1 | 0.125 | +1.1 (88 prompts) |
| `delta-1-k0` | 80 | 78 | +1.6 [-1.6, +4.7] | 3 / 1 | 0.625 | +0.0 (87 prompts) |

Noise floor: strict DFlash against the plain target (both from the strict
run) is 78 against 79, -0.8 points, 1 / 2 discordant prompts. The plain
target outputs are token-identical in all four runs (0 of 128 differ).

### 14.3 Readings

1. No rule shows a measurable loss of correctness on these 128 prompts. No
   difference is significant, in either direction.
2. Most changed grades come from the 512-token cap. In 16 of the 18 changed
   prompts, one of the two outputs stops at 512 tokens. Then the shorter
   output has its answer or its code inside the cap, or the longer output
   loses it.
3. Two changed grades occur where both outputs are complete. Both were
   checked by hand:
   - `delta-2-k1-m2-ledger`, HumanEval/59: strict passes, the rule fails.
     The rule output writes a different algorithm that returns 1 for input
     27. This is a real loss caused by the admissions.
   - `delta-4-k1-m2-ledger`, HumanEval/67: strict fails, the rule passes.
     This is a real gain. Admissions can move the output in both directions.
4. The low power is the main limit. One set of 32 prompts shows a
   difference only if it is about 19 points or more. Over 128 prompts, the
   minimum detectable difference is about 6 points. A loss of 2 to 5
   points is not excluded.
5. MATH-500 grades mostly show where the answer appears: only 7 to 10 of 32
   outputs end within 512 tokens.

### 14.4 Next step

A test that can exclude a small loss needs full sets and a token cap that
lets MATH-500 finish. This is a GPU run on praj. It needs a prepared
command, a cost estimate and the user's approval before launch.

## 15. Full-set correctness run (prepared and ran 27 October 2026, results in section 16)

Purpose: exclude a small correctness loss. The 128-prompt check of section 14
cannot exclude a loss of 2 to 5 points.

### 15.1 Design

- Prompts: all lines of GSM8K (1319), MATH-500 (500), HumanEval (164) and
  MBPP (257): 2240 prompts. The prompts are tokenized by the official
  functions; the 32 prompts per set of sections 13 and 14 are a subset (32 of
  32 found by input hash in each set, local and on praj).
- Arms: `strict`, `delta-2-k1-m2-ledger`, `delta-4-k1-m2-ledger`,
  `delta-1-k0`. All arms use the pinned official decoder with the admission
  hook. The strict arm is the reference.
- Cap: 2048 new tokens (512 before). No plain-target pass: it runs at 92
  tokens per second against about 400 for DFlash, and strict DFlash is the
  output that the system serves.
- Order: prompt-major, so partial results stay paired. The run resumes from
  the last complete line.
- Generator: `scripts/vd_v1_fullset.py` (9 CPU tests). Grader:
  `scripts/vd_v1_fullset_grade.py` (20 CPU tests); it reproduced the section 14
  tables from the earlier outputs. Chain: `results/vd-v1/chain-fullset-praj.sh`
  (smoke on 2 prompts per set, then 3 shards at the same time on the one GPU).
  Pull: `results/vd-v1/pull-fullset-from-praj.sh`. Grading runs on this
  machine (bwrap sandbox).
- Checks in the grader: first 512 tokens equal to the earlier praj outputs
  for the 32 shared prompts per set; paired McNemar and bootstrap; lower 95%
  bound of the pooled difference against -1, -2 and -3 points; tokens per
  round, rounds and length on the full sets.

### 15.2 Cost

| Item | Estimate |
|---|---|
| Decoder calls | 8960 (2240 prompts x 4 arms) |
| GPU work, sum over shards | 2.6 h (cut outputs end near 900 tokens) to 4.4 h (all cut outputs run to 2048) |
| Wall time with 3 shards | between about 1 h (full overlap) and 2.6 to 4.4 h (no overlap gain); not measured |
| GPU memory | about 10 to 12 GB per shard, 30 to 36 GB of 96 GB |
| Host memory | about 25 GB for a short time at model load (job limit 300 GB) |
| Disk | tens of MB |
| Power | about 1.3 points minimum detectable difference at 5% discordance |

Rates are from the praj strict run of section 13 (DFlash 353 to 475 tokens
per second per set, bs 1). The wall-clock numbers of this run are not speed
results.

## 16. Full-set correctness results (27 October 2026, 12:04 UTC / 17:34 IST)

The run of section 15 ran on praj (job 703) from 09:51:20 to 12:03:12 UTC
(15:21:20 to 17:33:12 IST): 2 h 12 min with 3 shards at the same time. The
smoke step and all 3 shards ended with exit 0. Peak GPU memory was 9.0 GiB
per shard. The run wrote 8960 outputs, 2240 per arm, with no broken or
duplicate lines.

Grading ran on this machine. The grader had 0 errors. All 8960 input hashes
agree with the rebuilt prompts. For each arm and set, the outputs of all 32
shared prompts agree with the earlier praj runs (first 512 tokens). A
separate script recomputed the accuracy, McNemar and efficiency values from
the raw outputs, and all values agree. Full tables:
`results/vd-v1/fullset-correctness.md`. Per-record grades:
`results/vd-v1/fullset-correctness/grades-<arm>.json`.

### 16.1 Accuracy: rule against strict DFlash, 2240 paired prompts

Strict DFlash passes 1920 of 2240 (85.7%).

| Rule | Rule pass | Difference (points) [95% CI] | Rule only / strict only | McNemar p | Lower bound above -1 / -2 | MDE (points) |
|---|---:|---:|---:|---:|---|---:|
| `delta-2-k1-m2-ledger` | 1901 (84.9%) | -0.8 [-1.8, +0.1] | 55 / 74 | 0.113 | no / yes | 1.4 |
| `delta-4-k1-m2-ledger` | 1910 (85.3%) | -0.4 [-1.6, +0.7] | 78 / 88 | 0.485 | no / yes | 1.6 |
| `delta-1-k0` | 1907 (85.1%) | -0.6 [-1.6, +0.4] | 58 / 71 | 0.291 | no / yes | 1.4 |

Per set, difference in points (McNemar p):

| Rule | GSM8K (1319) | MATH-500 (500) | HumanEval (164) | MBPP (257) |
|---|---:|---:|---:|---:|
| `delta-2-k1-m2-ledger` | +0.2 (0.89) | -2.0 (0.15) | -4.9 (0.096) | -1.2 (0.63) |
| `delta-4-k1-m2-ledger` | -0.2 (0.91) | -0.8 (0.68) | -1.2 (0.80) | -0.8 (0.84) |
| `delta-1-k0` | +0.3 (0.69) | -1.6 (0.30) | -4.9 (0.021) | -0.4 (1.00) |

When only the prompts where both outputs completed are used, the pooled
differences are -0.7, -0.4 and -0.6 points. The conclusions do not change.

### 16.2 Readings

1. All three rules exclude a loss of 2 points or more (95% level). No rule
   excludes a loss of 1 to 2 points.
2. All three point estimates are negative (-0.4 to -0.8 points). The
   positive estimates of section 14 came mostly from the 512-token cap.
3. HumanEval is the weak set. The E0 rule (`delta-1-k0`) loses 4.9 points:
   1 prompt gained, 9 lost, p = 0.021. This is the only one of the 12
   per-set cells with p < 0.05. It does not pass a Bonferroni correction
   (0.05 / 12 = 0.0042). The gate at 2 nats also loses 4.9 points
   (p = 0.096). The gate at 4 nats loses 1.2 points (p = 0.80).
4. Six HumanEval tasks (70, 75, 83, 89, 126 and 159) pass under strict and
   fail under all three rules. All six were read by hand. In each task, the
   rules leave the strict output at the same token of the first sentence
   (token 2 to 23; for example " solution" becomes " Python"). After that
   point, the rule writes code with a real logic error. Examples: task 75
   accepts only three distinct primes, so 8 = 2 x 2 x 2 fails; task 89
   shifts by 2 places, not 4.
5. The rules change almost every output: 2218 to 2232 of 2240 outputs are
   different from strict. The median first difference is at token 17 to 24.
   In about 70% of the prompts with a changed grade, the first difference
   is in the first 32 tokens, before the reasoning or the code starts. Thus
   an admitted token is almost never wrong by itself. It moves the output to
   a different greedy path, and the test measures if that path is as good
   as the strict path. On GSM8K, MATH-500 and MBPP, the difference is within
   noise. On HumanEval, the data suggest that the new path is worse, but
   164 prompts give weak evidence.

### 16.3 Grader artifacts in MATH-500

A scan of all MATH-500 prompts with a changed grade found four correct
answers that the grader marks wrong:

- 74: `\frac{\cos x}{\sin x}` against the expected `\cot x` (the gates at
  2 and 4 nats).
- 255: "(E) Hyperbola" against the expected "(E)" (strict).
- 296: "(B) 3(1 + r/10)^x = 7" against the expected "(B)" (strict and the
  E0 rule).
- 380: `(0, 36) \setminus \{9\}` against the expected `(0,9) \cup (9,36)`
  (strict).

Most of these count against strict. With the four grades corrected (strict
1923, rules 1902, 1911 and 1908 of 2240):

| Rule | MATH-500 difference | Pooled difference [95% CI] |
|---|---:|---:|
| `delta-2-k1-m2-ledger` | -2.4 | -0.9 [-1.9, +0.0] |
| `delta-4-k1-m2-ledger` | -1.2 | -0.5 [-1.6, +0.6] |
| `delta-1-k0` | -2.0 | -0.7 [-1.7, +0.3] |

The readings do not change, but the gate at 2 nats is then near the
-2-point margin. The grader is not changed. The report file shows the
uncorrected grades.

### 16.4 Efficiency on the full sets (cap 2048, no MT-Bench)

Strict DFlash commits 6.818 tokens per round, pooled over the four sets.

| Rule | Tokens per round [95% CI] | Rounds [95% CI] | Length [95% CI] | Adm/100 | Mean omega | KL-eq per token | Rounds cut per unit of budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| `delta-2-k1-m2-ledger` | x1.113 [1.103, 1.122] | x0.890 [0.878, 0.902] | x0.990 [0.975, 1.006] | 1.88 | 3.31 | 0.00167 | 0.059 |
| `delta-4-k1-m2-ledger` | x1.128 [1.119, 1.137] | x0.866 [0.854, 0.878] | x0.977 [0.962, 0.991] | 2.23 | 3.23 | 0.00380 | 0.060 |
| `delta-1-k0` | x1.112 [1.104, 1.121] | x0.901 [0.889, 0.915] | x1.003 [0.987, 1.019] | 2.60 | 1.87 | 0.00089 | 0.038 |

- The gains are a little larger than in section 13 (32 prompts per set,
  cap 512, MT-Bench included). The gate again cuts about 1.5 times more
  rounds per unit of budget than the E0 rule, as in D0 and section 13.
- Part of the round cut of the gate at 4 nats comes from shorter outputs
  (length x0.977).
- All KL-equivalent values stay below the INT8 reference (0.0057).
- Speed is not measured. The shards shared the GPU, and praj was not
  exclusive. Speed results come only from an exclusive window.

### 16.5 Status and next steps

The gate at 4 nats (`delta-4-k1-m2-ledger`) is the best fixed rule: the
largest cut in rounds (x0.866) and the smallest loss (-0.4 points, -0.5 with
the corrected grades). No per-set cell has p below 0.68. It stays the
reference for D2: a judge must beat it at the same budget. The E0 rule has
the HumanEval loss, so it is not a candidate.

Not started. Each GPU run needs a prepared command, a cost estimate and the
user's approval:

- D4: wall-clock speed of `delta-4-k1-m2-ledger` against strict in an
  exclusive window.
- D1 and D2: branch labels and the judge head.
- A CPU check that uses only these outputs: do outcome changes depend on
  where the first admission occurs? This is a hypothesis from reading 16.2
  item 5, not a result.

## 17. Position of the first admission and outcome changes (27 October 2026, 13:36 UTC / 19:06 IST)

Question: do outcome changes against strict depend on where the first
admission occurs in the output? This is the CPU check of section 16.5. It
uses only the outputs and grades of section 16. Script:
`scripts/vd_v1_admission_position.py` (30 tests; suite 198 tests pass).
Report: `results/vd-v1/admission-position.md`. A separate script
recomputed the mapping, the bins, the slopes, the regions and the costs, and
all values agree.

### 17.1 Method

- p1 is the output offset of the first admitted token:
  `start + t + 1 - input_tokens`. In 6669 of 6669 outputs with an admission,
  p1 is the first token where the rule output differs from strict. The 51
  outputs with no admission are identical to strict.
- A flip is a pass/fail change against strict.
- Primary test, set before the analysis: the set-stratified trend of the
  flip rate against log2(p1 + 1), pooled over the three rules. The p-value
  comes from a permutation test inside each set.
- The 32-token cut came from a look at the data in section 16. It is not a
  pre-set threshold.

### 17.2 Results

Flip rate by p1, pooled over the three rules (6669 outputs):

| p1 | 0-7 | 8-15 | 16-31 | 32-63 | 64-127 | 128-255 | 256 and more |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flips / outputs | 118 / 1703 | 79 / 1257 | 97 / 1293 | 86 / 1384 | 35 / 770 | 9 / 239 | 0 / 23 |
| Rate | 6.9% | 6.3% | 7.5% | 6.2% | 4.5% | 3.8% | 0% |

- Trend, pooled: -0.70 points per doubling of p1 + 1, 95% CI [-1.18, -0.24].
  The permutation p is 0.004 in the script and 0.006 in a separate run with
  another seed. The Bonferroni limit for the 10 tests in the report is
  0.005, so the result is at the limit.
- Trend per rule: `delta-2-k1-m2-ledger` -1.02 (p = 0.001),
  `delta-4-k1-m2-ledger` -0.41 (p = 0.29), `delta-1-k0` -0.69 (p = 0.03).
- Region of p1 in the strict output:
  - Code: before the code (preamble) 9.9% [7.1, 12.9], inside the graded
    code 7.2% [3.2, 12.1], after the graded code 0 of 179.
  - Math: before the final `\boxed{}` 5.7%.
  - No output flips when its first admission comes after the graded content
    (0 of 180).
- Net change, gains minus losses, three rules together: GSM8K +4, MATH-500
  -22, HumanEval -18, MBPP -6.
- HumanEval: the same first swap (" Let" to " Here" at offset 2) comes before
  a loss on some tasks, a gain on others and no change on most. Of the 9
  flipped prompts where all three rules make the same first swap, the
  outcomes agree in only 5.
- Cost of a rule with no admission in the first 32 tokens: it moves the first
  admission of 58% to 68% of the prompts. It removes 9% to 10% of the
  admitted value (proxy: the sum of omega + 1).

### 17.3 Readings

1. The first tokens are not the risk. For first admissions at offsets 0 to
   63, the flip rate is flat (6.2% to 7.5%). The 32-token hypothesis of
   section 16.5 is not supported.
2. The flip rate falls only for first admissions at offset 64 or later. Part
   of this fall is mechanical: an admission after the answer or the code
   cannot change the grade. Without these 180 outputs, the trend is weaker
   (post-hoc, not pre-set: about -0.5 points per doubling, p about 0.04).
   Most of the remaining trend comes from the code sets (post-hoc: code
   -1.84, math -0.41).
3. Thus the risk comes from a change of path before the graded content, at
   any position. The new path is a little more often worse on code.
4. A rule with no admission in the first N tokens is not a good next step.
   It gives up about 10% of the admitted value, and the first 32 tokens are
   not riskier than tokens 32 to 63.
5. The position of a token does not tell the judge (D2) which admissions
   cause a flip. The same first swap leads to different outcomes on
   different tasks.

### 17.4 Next steps

These are the same as in 16.5: D4 (wall-clock speed of
`delta-4-k1-m2-ledger` in an exclusive window), then D1 and D2. Each GPU
run needs a prepared command, a cost estimate and the user's approval.

## 18. D4 speed run (prepared and ran 27 October 2026, results in section 19)

Purpose: measure the wall-clock speed of `delta-4-k1-m2-ledger` against strict
DFlash in an exclusive GPU window on praj.

- Prompts: the official 5 sets x 32 prompts of `results/dflash-baseline-praj`
  (MT-Bench included, 192 turns). Cap: 2048 new tokens.
- Arms, in one process: `ar` (plain target, pass 0 only), `strict` (official
  decoder), `hook-strict` (the hook with the strict rule; it measures the hook
  overhead and must give the same outputs as `strict`) and `delta-4`.
- Schedule: 3 passes. In each pass, each prompt runs the three DFlash arms
  back to back. The arm order rotates (Latin squares), so each arm is equally
  often first, second and third. 1920 timed calls.
- Exclusive gate: each step starts only after 3 quiet polls 20 s apart (no
  GPU compute process, GPU utilization at most 5%, load average at most 16).
  A watcher marks a call as contaminated when another GPU process or a high
  load occurs during the call. Contaminated results are provisional.
- Primary metric: output tokens per second, `delta-4` over `strict`, paired
  bootstrap over prompts stratified by set.
- Files: `scripts/vd_v1_speed.py`, `scripts/vd_v1_speed_report.py`,
  `tests/test_vd_v1_speed.py` (36 tests; suite 234 tests pass),
  `results/vd-v1/chain-speed-praj.sh`, `results/vd-v1/pull-speed-from-praj.sh`.
  The dry run passed locally and on the praj login node (prompt selection and
  32 of 32 input hashes per set agree).
- Cost: 47 to 88 min of GPU time for the main run, 52 to 104 min for the whole
  chain, plus any wait for a quiet GPU. GPU memory about 10 GB of 96 GB.

## 19. D4 speed results (27 October 2026, 15:20 UTC / 20:50 IST)

The chain of section 18 ran on praj from 14:15:39 to 15:19:47 UTC (19:45:39
to 20:49:47 IST). The gate opened before each step (load about 3, GPU
idle). The smoke step passed (strict through the hook equal to strict on 12
of 12 calls). The timed calls of the main run took 0.98 h. All 1920 calls
ran, and 0 calls were contaminated. The report status is FINAL. Report:
`results/vd-v1/speed.md`. A subagent and I recomputed the main numbers from
`records.jsonl` with separate scripts, and they agree.

### 19.1 Result (160 prompts, median time over 3 passes)

| Arm | Tokens per second |
|---|---:|
| Plain target (`ar`) | 93.5 |
| `strict` | 325.1 |
| `hook-strict` | 323.4 |
| `delta-4` | 352.8 |

| Ratio | All 5 sets [95% CI] | GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench |
|---|---:|---:|---:|---:|---:|---:|
| Throughput `delta-4` / `strict` (primary) | x1.085 [1.059, 1.113] | x1.116 | x1.115 | x1.141 | x1.139 | x1.058 |
| Throughput `hook-strict` / `strict` | x0.995 [0.994, 0.995] | x0.995 | x0.995 | x0.995 | x0.995 | x0.995 |
| Throughput `delta-4` / `hook-strict` | x1.091 [1.065, 1.119] | x1.122 | x1.121 | x1.146 | x1.145 | x1.063 |
| Wall time `delta-4` / `strict` | x0.897 [0.853, 0.941] | x1.016 | x0.861 | x0.766 | x0.854 | x0.937 |

- Without MT-Bench (128 prompts; a subset chosen after the run, to compare
  with section 16): throughput x1.121 [1.096, 1.148].
- Speedup against the plain target (wall time): strict x3.43, `delta-4`
  x3.82. With the official decode TPOT: x3.36 and x3.70.

### 19.2 Checks

- Outputs are identical in all 3 passes (0 differences in 768 checks).
- Strict through the hook equals strict on 576 of 576 calls.
- Strict and `delta-4` outputs equal the full-set outputs of section 16 on
  384 of 384 calls each (4 sets).
- Strict throughput per pass: 325.1, 324.6 and 324.7 tokens per second
  (spread 0.17%). The `delta-4` / `strict` ratio per pass: 1.085, 1.085,
  1.084.
- During the timed calls: SM clock 2407 to 2422 MHz, 44 to 49 C, host load
  3.5 to 7.1, no other GPU process.

### 19.3 Why x1.085 and not x1.13

The throughput ratio is the tokens-per-round ratio (x1.095) divided by the
seconds-per-round ratio (x1.009).

1. MT-Bench explains most of the gap. On MT-Bench, strict commits only 3.3
   tokens per round, and `delta-4` raises this by only x1.065. MT-Bench takes
   47% of the strict time, so it pulls the pooled ratio down. The x1.13 of
   section 16 did not include MT-Bench. On the other 4 sets, tokens per round
   rise x1.131 in this run, the same as in the full sets.
2. The hook costs 0.5% (measured: +0.085 ms per round, the same in every
   set).
3. A slightly longer mean context per round under `delta-4` (635 against
   625 tokens) and the fixed prefill time add about 0.3% (estimate from a
   linear fit; a hypothesis, not a measurement).
4. An admission has no measurable cost of its own.

### 19.4 Readings

1. The gate at 4 nats makes DFlash 8.5% faster end to end on the official 5
   sets x 32 prompts (CI 5.9% to 11.3%), and 12.1% faster on the 4 sets
   without MT-Bench. This is the first wall-clock result of target drift in
   this project that comes from a clean, exclusive window.
2. Almost all of the acceptance gain becomes speed: the hook loses 0.5%, and
   the round time does not change in a measurable way.
3. The speed gain comes with the correctness cost of section 16: -0.4 points
   pooled (95% CI -1.6 to +0.7), with HumanEval as the weak set.
4. One machine, one GPU type and batch size 1 only. The hook is written in
   Python and is not optimized.

## 20. D1 and D2: branch labels and the judge (prepared and ran 27 October 2026, results in section 21)

Purpose: find out if a learned judge can choose admissions better than the
gate at 4 nats (`delta-4-k1-m2-ledger`) at the same admission rate. D1 makes
the labels on praj. D2 grades them, trains the judges and makes the decision
on the CPU. D3 (online runs of a judge) starts only after a GO in D2, and it
needs a new approval.

### 20.1 What the earlier results change

1. The reference is `delta-4-k1-m2-ledger`: rounds x0.866, accuracy -0.4
   points, wall-clock speed x1.085 (sections 16 and 19).
2. Most outcome changes look like a new sample of a fragile prompt, not like
   the effect of a bad token. For the three rules of section 16, the loss rate
   given a strict pass is 3.9%, 4.6% and 3.7%, and the gain rate given a strict
   fail is 17%, 24% and 18%. The rules make 7.9, 9.3 and 11.1 admissions per
   output, and more admissions do not give more losses. Thus the label "the
   branch is correct" of 4.4 measures mostly how hard the prompt is.
3. The position of an admission is not a signal (section 17).
4. bf16 numerics change the path: strict DFlash and the plain target agree on
   only 13 of 32 GSM8K turns (13.4). Thus a branch must use the same code path
   as the strict run. A new prefill of the prefix is not permitted.

### 20.2 D1: the labels (changes against 4.4 are marked)

- Prompts (`data/target-drift/vd-v1-d1/prompts.jsonl`): training partitions
  only, in the official formats of the benchmark sets. GSM8K train 600 (ids
  that earlier stages used are excluded), MATH train 400 (fresh pool), MBPP
  train 254 (the fresh official pool; earlier stages used these tasks for
  training only). Development: the 48 prompts of `dev-official` (recording
  only). Train and development share no source id and no token sequence.
  Changed: 1,254 prompts, not 2,000, because MATH outputs are long.
- Recording run: the official decoder with a strict hook that records each
  round. A candidate is the first mismatch of a round with a gap of at most
  8 nats and omega >= 1, inside the strict output. For each candidate, the run
  keeps the scalar features of 4.3 (`admission.block_features`) and the two
  hidden states (float16). Changed: G_max is 8 nats for the labels, so a judge
  can choose from more candidates than the 4-nat gate.
- Branches: at most 8 per prompt (16 for MBPP), in equal shares over the gap
  tiers 0-1, 1-2, 2-4 and 4-8 nats. The run keeps the probability of each
  choice, so the analysis can weight back to all candidates. A branch runs the
  official decoder again from the prompt start. The hook is strict in all
  rounds except one, where it admits the candidate and its verified suffix. It
  admits only if start, position, token, gap and omega agree with the
  recording.
- Labels (on the CPU, after the pull): d_correct = branch pass - strict pass
  (-1, 0 or +1); the change in rounds; value_k8 (tokens committed in the 8
  rounds from the branch point, branch minus strict); the change in length;
  and the label of 4.4. Changed: the training target is d_correct, a paired
  difference. Its mean for given features is the effect of the admission on
  accuracy. The label of 4.4 is reported, but the judges do not train on it.

### 20.3 D2: the judges and the decision

- Safety judges, 3 classes of d_correct, class-weighted: A = multinomial
  logistic regression on the scalars; B = MLP on the scalars and the two
  hidden states (each projected from 2,560 to 256). Score = P(+1) - P(-1).
- Value judges (secondary), target value_k8: A_v = ridge regression on the
  scalars; B_v = MLP with the inputs of B.
- Evaluation: 5 folds by prompt. Each prompt gets a score from a model that
  did not see that prompt (cross-fitting). Intervals: bootstrap over prompts.
- Main check: take the share of candidates that the 4-nat gate admits
  (gap <= 4), but choose it by the judge score from all candidates up to
  8 nats, inside each fold. Compare the two sets on mean d_correct per
  admission, value_k8, omega + 1 and the change in length. A random choice at
  the same share is the control.
- Decision, fixed before the run:
  - GO-safety: for A or B, the within-prompt harm AUC has a 95% lower bound
    above 0.5, AND the judge set beats the gap <= 4 set on mean d_correct with
    a 97.5% interval above 0.
  - GO-value: for A_v or B_v, mean value_k8 of the judge set is at least
    x1.03 of the gap <= 4 set with a 97.5% lower bound above x1.0, AND mean
    d_correct is lower by at most 0.5 points per admission (97.5% lower
    bound).
  - Otherwise NO-GO: outcome O2 of section 5. The 4-nat gate is the result,
    and no D3 run follows.
- Threshold for D3: on the development candidates, the score at which the
  judge admits as many candidates as the 4-nat gate.

### 20.4 Expected power (estimates, not measurements)

- Branches: at most 12,064. Short outputs have fewer candidates; the D0
  shares (10.1) give about 13 candidates per GSM8K output and about 26 per
  MATH output, but fewer than 16 for most MBPP outputs. Expected: about 10,500
  to 12,000 branches.
- Harm events (strict pass, branch fail): about 300 to 400, if one admission
  has a loss rate near the per-output rate of section 16. This is an
  assumption.
- Detectable effect: for a set of 10% of the candidates (about 1,100
  branches), the standard error of the mean d_correct is about 0.7 points (more
  with the correlation inside a prompt). A judge must find a set that is about
  3 points per admission better to give a GO.

### 20.5 Files, checks, cost and commands

- Files: `scripts/vd_v1_d1_prompts.py`, `scripts/vd_v1_d1_labels.py`,
  `tests/test_vd_v1_d1_labels.py` (26 tests), `scripts/vd_v1_d1_grade.py`,
  `scripts/vd_v1_d2_judge.py`, `tests/test_vd_v1_d2.py` (25 tests), the new
  judge type `mlp` in `scripts/admission.py` (additive),
  `results/vd-v1/chain-d1-praj.sh`, `results/vd-v1/pull-d1-from-praj.sh` and
  new lines in `results/vd-v1/sync-to-praj.sh`.
- Checks on the CPU: the suite passes (285 tests). The tests use tiny models
  in the official decoder: the recording run equals the strict decoder; a
  branch admits once, at its round, and equals strict up to the admitted
  token; resume repeats no work. A schema check ran the real labeller on tiny
  models and the real grader on its output: 12 of 12 branches gave label rows,
  and an independent recomputation of value_k8, the change in rounds and the
  change in length agreed on 12 of 12. A synthetic test with a planted harm
  signal gives GO-safety for B only, as it should. Every reference answer
  passes its own grader, except one MBPP task (`mbpp-official:train:927`;
  its test setup uses a class before the code defines it, so d_correct is
  always 0 there).
- Not checked: the bf16 identity of the branch replay with the real model
  (the praj smoke step checks it), real candidate counts, the GPU path of the
  `mlp` judge. For D3, the online hook must get
  `token_class=admission.token_class_fn(tokenizer)`, else the judge sees
  other inputs than in training.
- Cost:

| Step | Where | Work | Estimate |
|---|---|---|---|
| Smoke | praj GPU, 1 process | 4 prompts, plain decoder + recording + up to 2 branches each, identity checks; a failure stops the chain | 3 to 5 min |
| Development recording | praj GPU, 1 process | 48 prompts, no branches | about 3 min |
| Training labels | praj GPU, 3 processes | 1,254 recordings + up to 12,064 branches, at most 5.9 M generated tokens | 3.45 h at the measured 477 tokens/s of section 16 (range 3 to 4.5 h) |
| Grading and labels | local CPU, bwrap for code | about 13,000 outputs | 30 to 60 min |
| Judges and decision | local CPU | 4 models, cross-fitting, bootstrap | 15 to 30 min |

  GPU memory: about 10 GB per process (30 GB of 96 GB). Disk: about 0.5 GB
  (features and outputs). Timing is not measured, so an exclusive window is
  not necessary.
- Commands (not run):
  1. Local: `bash results/vd-v1/sync-to-praj.sh`
  2. Launch: `ssh praj "cd /data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift && nohup bash results/vd-v1/chain-d1-praj.sh > ../logs/vd-v1-d1-chain.out 2>&1 < /dev/null &"`
  3. When the chain log shows `chain end failed=0`: `bash results/vd-v1/pull-d1-from-praj.sh`
  4. Local CPU: `python scripts/vd_v1_d1_grade.py`, then
     `python scripts/vd_v1_d2_judge.py --threads 8`

## 21. D1 and D2 results (27 October 2026, 20:57 UTC / 02:27 IST, 28 October)

Result: **GO-value for A_v and B_v.** GO-safety is not met. No judge
predicts which admission changes the answer. The value judges choose
admissions that commit more tokens than the 4-nat gate at the same rate.
D3 (section 6) is the next step.

### 21.1 The run

- praj chain 17:23:28 to 20:51:51 UTC (22:53:28 to 02:21:51 IST). Smoke,
  dev and the 3 training shards exit 0. 0 problems. Peak 8.95 GiB per
  process. Train step 3 h 27 min, 5,425,816 generated tokens, 436.5 tokens/s
  for the 3 processes (section 20.5 assumed 477).
- Smoke identity: 4 of 4 identical; 8 of 8 branches admitted, with the prefix
  identical to strict.
- Records: 1,254 train (418 per shard), 48 dev. Branches: 10,212 (expected
  10,500 to 12,000). 0 branches with a failed admission or a different
  prefix. 0 duplicates. 1,251 prompts have branches.
- Grading (local CPU, code in bwrap): 11,466 outputs in 21 s, 0 errors,
  0 timeouts. Judges: 93 s.
- Strict accuracy on the training prompts: GSM8K 568/600 (94.7%), MATH
  330/400 (82.5%), MBPP 127/254 (50.0%).

### 21.2 Labels

| Domain | Branches | d = -1 | d = +1 | Mean d_correct, IPW (pts per admission) | value_k8, IPW |
|---|---:|---:|---:|---|---:|
| GSM8K | 4,250 | 24 | 24 | -0.19 [-0.68, +0.30] | 3.72 |
| MATH | 2,989 | 65 | 73 | +0.90 [-1.68, +3.32] | 5.81 |
| MBPP | 2,973 | 18 | 27 | +0.20 [-0.44, +0.95] | 3.82 |
| Pooled | 10,212 | 107 | 124 | +0.40 [-0.81, +1.59] | 4.72 [4.27, 5.19] |

- One admission does not change accuracy on average. 97.7% of branches have
  the same pass/fail result as strict. Many MATH changes come from the
  2,048-token cap (34 losses and 25 gains are "no answer" outputs).
- There are 107 harm events. Section 20.4 assumed 300 to 400.
- value_k8 is positive in every gap tier (5.78, 4.00, 4.07, 3.87 tokens).
  The change in total rounds per admission is not resolved: -0.07
  [-1.58, +1.52], because the output length changes too (d_len +7.7
  [-0.6, +16.4] tokens).

### 21.3 Judges

| Model | Harm AUC | Within-prompt harm AUC | Value fit |
|---|---|---|---|
| A (logistic, scalars) | 0.414 [0.357, 0.472] | 0.505 [0.425, 0.574] | |
| B (MLP, scalars + hidden) | 0.440 [0.356, 0.524] | 0.447 [0.374, 0.519] | |
| A_v (ridge, scalars) | | | R^2 0.021, Spearman 0.136 |
| B_v (MLP, scalars + hidden) | | | R^2 0.023, Spearman 0.141 |

A pooled harm AUC below 0.5 is a domain effect. MATH has more harm and more
help, and the score P(+1) - P(-1) is higher for MATH. Inside a prompt, the
AUC is 0.5. A chose the strongest regularization on every fold. Early
stopping kept the MLPs at 1 or 2 epochs.

### 21.4 Policy check at the matched rate and the decision

Matched rate r4 = 0.855 (the IPW share of candidates with gap <= 4).
Cross-fitted over 5 prompt folds. Brackets are 97.5% intervals.

| Set | value_k8 | Ratio to gap <= 4 | d_correct (pts) | Difference to gap <= 4 | omega + 1 |
|---|---:|---|---:|---|---:|
| gap <= 4 (reference) | 4.86 | | 0.39 | | 4.24 |
| random | 4.72 | | 0.40 | | 4.19 |
| A | 4.80 | 0.988 | 0.28 | -0.11 [-0.45, +0.14] | 4.27 |
| B | 4.72 | 0.972 | 0.03 | -0.36 [-0.91, +0.24] | 4.24 |
| A_v | 5.28 | **1.086 [1.038, 1.133]** | 0.71 | +0.32 [-0.11, +0.79] | 4.47 |
| B_v | 5.34 | **1.098 [1.059, 1.148]** | 0.89 | +0.50 [+0.15, +0.95] | 4.22 |

- GO-value needs a ratio >= 1.03 with the lower bound above 1.0, and a
  d_correct lower bound >= -0.5 points. A_v and B_v meet both.
- GO-safety needs a within-prompt harm AUC lower bound above 0.5. A (0.425)
  and B (0.374) do not meet it.
- The secondary line (fold 4 only, models trained on folds 0 to 3) is NO-GO.
  It has about one fifth of the data. A_v fails the d_correct floor there
  (97.5% [-0.58, +0.28]), and the B_v ratio interval includes 1.0.
- Thresholds for D3 (609 of 732 dev candidates admitted): A_v 2.554,
  B_v 3.319.

### 21.5 Checks in the main thread

- I recomputed all 10,212 labels from the raw records, branches and grades:
  0 mismatches for d_correct, value_k8, d_rounds_total, d_len, omega and the
  inclusion probabilities. The counts and rates agree.
- An independent ridge on the same scalars with other prompt folds gives
  value ratio 1.081 [1.036, 1.128] and a d_correct difference of
  [-0.15, +0.74] (97.5%). This agrees with A_v.
- A sample of flips has real answer changes, not grader artifacts.
- The judge features (gap, best and candidate log-probability, entropy,
  rank, position, omega, token classes, hidden states) are all known at the
  decision. No feature uses the future of the output.

### 21.6 Readings and limits

1. These features give no safety signal: no judge finds the admissions
   that change the answer. Thus a judge cannot lower the accuracy cost of
   section 16 at this rate. It can only change the value per admission.
2. Some of the value gain is omega. A post-hoc rule that ranks by omega and
   then by a lower gap gives a ratio of 1.054 [1.024, 1.087] at the same
   rate. A_v gives 1.086 and B_v 1.098. Outcome O1 needs a judge to beat the
   best fixed rule by at least 3% in rounds. Thus D3 includes this rule as a
   control.
3. value_k8 counts tokens in 8 rounds after one admission. It is not a
   measured speed-up. Only D3 measures rounds and speed online, with many
   admissions, the per-block cap and the ledger.
4. B_v gains only after the admission round (omega + 1 is unchanged), so
   its gain depends on the continuation. It is less direct than the gain
   of A_v.
5. The weak fold-4 line and the few harm events are reasons to read the
   d_correct differences as "no loss found", not as a gain.

### 21.7 Files

- Labels: `results/vd-v1/d1-labels.{jsonl,md,json}`, grades
  `results/vd-v1/d1-grades.jsonl`, data `results/vd-v1-d1/`, logs
  `results/vd-v1/praj-logs/vd-v1-d1-*.log`.
- Judges: `results/vd-v1/d2-judge.{md,json}`,
  `configs/vd-v1/judge-{A,B,A_v,B_v}.{json,spec.json,npz}`.
- Next: D3, the online runs of A_v, B_v and the omega-rank control on the
  full sets, then speed in an exclusive window. Section 22 gives its design.

## 22. D3: the judges online (prepared 27 October 2026, launched 28 October 2026, 05:37 UTC / 11:07 IST)

The user asked on 27 October to run the next experiment after D2. D2 gave
GO-value, so the next step is D3. The user approved the launch on
28 October, after a note that another user waited for the praj 96 GB GPU.

### 22.1 Arms

- judge-A_v and judge-B_v (D2): max gap 8 nats, k_min 1, at most 2
  admissions per block, the ledger of delta-4, theta from D2 (2.554 and
  3.319).
- omega-rank-k1-m2-ledger, a **post-hoc** control (not pre-registered). It
  uses the same configuration and ranks by omega, then by the lower gap
  (score = omega - 0.01 x gap, theta 0.98375). On the 48 dev records it
  admits 609 of 732 candidates, the same count as gap <= 4: every candidate
  with omega >= 2, and omega = 1 up to 1.625 nats. Reason: offline, this
  ranking gives value ratio 1.054 (section 21.6), so it is the fair simple
  rule for the O1 test.
- strict and delta-4-k1-m2-ledger come from the 27 October full-set
  outputs. The smoke step checks that strict still gives the same tokens.

### 22.2 Chain (`results/vd-v1/chain-d3-praj.sh`)

| Step | Work | Check | Estimate |
|---|---|---|---|
| 1. Smoke | 2 prompts per set, strict + 3 arms | strict equal to 27 October (else exit 4) | 2 to 3 min |
| 2. Parity | 48 dev prompts, cap 256 | online judge score = offline score from the D1 features within 1e-3, same token classes (else exit 5) | 5 to 7 min |
| 3. Full sets | 3 arms x 2,240 prompts, cap 2048, 3 processes | | 1.6 to 1.9 h |
| 4. Gate | 3 quiet polls | | about 1 min |
| 5. Speed smoke | 6 arms, 2 prompts per set | hook-strict equal to strict | 3 to 5 min |
| 6. Speed | strict, hook-strict, delta-4 and the 3 arms; 5 sets x 32; 3 passes; one process | judge time per round (gate 5) | 1.4 to 1.8 h |

Code: judges and token classes reach the hook in the full-set and speed
runners; the hook records every scored candidate and the judge time; the
grader reads strict and delta-4 from a second directory. Suite: 317 tests.
The copies on praj have the same sha256 as the local files.

### 22.3 Analysis (fixed before the results)

- Accuracy against strict and against delta-4, per set and pooled, as in
  section 16.
- Rounds ratio judge / delta-4 with a 95% interval. O1 needs a judge to beat
  the best fixed rule by at least 3% in rounds, with the gates of section 5.
  The admission rate must be close to that of delta-4 for the comparison to
  be fair. The grader reports admissions per 100 tokens for each arm.
- Speed: each arm / strict and each judge arm / delta-4, same bootstrap as
  section 19. Judge time as a share of round time (gate 5: at most 2%).
- Risk: the arms admit some candidates with gaps of 4 to 8 nats online for
  the first time. KL-eq per token and HumanEval need a check.

### 22.4 Status

- 05:37:19 UTC (11:07:19 IST) chain start. 05:37:52 UTC smoke exit 0:
  8 of 8 strict outputs equal the 27 October outputs.
- 05:40:46 UTC parity exit 0: online judge score = offline score (largest
  difference 9.5e-7), hidden-state difference 0, same token classes.
- 05:40:46 to 07:15:26 UTC (11:10:46 to 12:45:26 IST) full sets: 3 shards,
  exit 0.
- 07:16:08 UTC gate exit 0. 07:19:05 UTC speed smoke exit 0: hook-strict
  equal to strict on 12 of 12, 0 contaminated, judge time 0.18% to 0.43% of
  the decoder time.
- 07:19 UTC (12:49 IST) speed step started (exclusive window). Results of
  the full sets: section 23.
- 08:42:27 UTC (14:12:27 IST) speed exit 0, chain end failed=0. Results:
  section 24.

## 23. D3 results: the full sets (28 October 2026, graded 07:20 UTC / 12:50 IST)

Short result: **no judge beats the 4-nat gate online.** Rounds against
`delta-4-k1-m2-ledger` are x1.006 (judge-A_v), x1.020 (judge-B_v) and
x1.003 (omega-rank). The O1 target x0.97 is outside all three intervals.
All three arms also lose 0.7 to 1.0 points of accuracy against delta-4.
The offline value gain of D2 (x1.09 on value_k8) does not transfer to fewer
rounds.

### 23.1 The run and the checks

- 3 arms x 2,240 prompts (GSM8K 1,319, MATH-500 500, HumanEval 164,
  MBPP 257), cap 2048. Each arm has 2,240 unique prompts, 0 broken lines,
  0 duplicates. The input hashes are equal in all 5 arms (strict and
  delta-4 from 27 October).
- Grader (`scripts/vd_v1_fullset_grade.py`, code in the bwrap sandbox):
  11,200 outputs, 0 grader errors. The new grades of strict and delta-4 are
  equal to the 27 October grades on 2,240 of 2,240 prompts.
- Main-thread check: a separate script reads the raw records and the grade
  files. Its accuracy, rounds, tokens per round, length, admission rate and
  KL-eq numbers agree with the grader report (bootstrap intervals agree to
  0.001).
- One code-grader timeout (judge-B_v, MBPP task 260). All arms fail this
  task, so it does not change a comparison.

### 23.2 Accuracy (percent; differences in points, 95% interval, McNemar p)

| Arm | GSM8K | MATH-500 | HumanEval | MBPP | Pooled |
|---|---|---|---|---|---|
| strict | 91.6 | 81.4 | 86.6 | 63.4 | 85.7 |
| delta-4 | 91.4 | 80.6 | 85.4 | 62.6 | 85.3 |
| judge-A_v | 90.8 | 79.2 | 85.4 | 61.1 | 84.4 |
| judge-B_v | 90.4 | 80.0 | 86.0 | 63.0 | 84.6 |
| omega-rank | 91.6 | 77.4 | 82.3 | 61.1 | 84.2 |

| Arm | minus strict, pooled | minus delta-4, pooled | Worst set against delta-4 |
|---|---|---|---|
| delta-4 | -0.4 [-1.6, +0.7], p 0.485 | - | - |
| judge-A_v | -1.3 [-2.5, -0.2], p 0.026 | -0.9 [-2.0, +0.2], p 0.113 | MBPP -1.6, p 0.454 |
| judge-B_v | -1.1 [-2.2, +0.0], p 0.061 | -0.7 [-1.6, +0.3], p 0.191 | GSM8K -1.1, p 0.070 |
| omega-rank | -1.5 [-2.5, -0.4], p 0.011 | -1.0 [-2.0, -0.0], p 0.054 | MATH-500 -3.2, p 0.040 |

The p values are not corrected for the number of tests. Gate 2 (each set
within 1 point of strict) fails for all three new arms: worst sets -2.3
(A_v, MBPP), -1.4 (B_v, MATH-500), -4.3 (omega-rank, HumanEval).

### 23.3 Efficiency (pooled; ratios of sums over prompts, 95% interval)

| Arm | Tokens per round | Rounds / strict | Rounds / delta-4 | Length / delta-4 | Adm. per 100 tokens | Rate / delta-4 | Rounds cut per admission |
|---|---|---|---|---|---|---|---|
| delta-4 | 7.693 | x0.866 [0.854, 0.878] | - | - | 2.23 | x1.000 | 0.903 |
| judge-A_v | 7.694 | x0.871 [0.858, 0.884] | x1.006 [0.992, 1.020] | x1.006 | 2.11 | x0.943 | 0.915 |
| judge-B_v | 7.665 | x0.883 [0.869, 0.898] | x1.020 [1.006, 1.035] | x1.016 | 2.14 | x0.959 | 0.807 |
| omega-rank | 7.766 | x0.868 [0.855, 0.881] | x1.003 [0.989, 1.015] | x1.012 | 2.19 | x0.983 | 0.893 |

Strict commits 6.818 tokens per round. The judge arms admit a little less
often than delta-4 (x0.94 to x0.98), so the rate is not exactly matched.
Per admission, judge-A_v cuts 1.3% more rounds than delta-4. At the rate of
delta-4 it would give about x0.998 rounds against delta-4. The rate
difference thus does not change the result.

### 23.4 What the judges admit

| Arm | Admissions | Mean gap (nats) | Gap > 4 nats | Mean omega | KL-eq per token (GSM8K / MATH-500 / HumanEval / MBPP) |
|---|---|---|---|---|---|
| delta-4 | 20,807 | 1.33 | 0% | 3.23 | 0.0046 / 0.0027 / 0.0044 / 0.0050 |
| judge-A_v | 19,750 | 1.94 | 14% | 3.61 | 0.0057 / 0.0031 / 0.0055 / **0.0071** |
| judge-B_v | 20,276 | 1.93 | 14% | 3.18 | **0.0058** / 0.0032 / 0.0055 / **0.0067** |
| omega-rank | 20,692 | 1.60 | 10% | 3.63 | 0.0049 / 0.0028 / 0.0048 / **0.0059** |

Bold: above the INT8 reference (0.0057). This is the first time that a rule
goes above it on a set. Pooled KL-eq: 0.0038 (delta-4), 0.0047, 0.0048 and
0.0041.

### 23.5 Readings

1. **The local value label does not predict total rounds.** judge-A_v
   admits candidates with 12% more verified suffix (omega 3.61 against
   3.23), but its tokens per round are equal to delta-4 (x1.000). D2 found
   value_k8 x1.09 at the matched rate, but the per-admission change in
   total rounds was not resolved in D1 (-0.07 [-1.58, +1.52]). D3 shows
   that the 8-round gain does not become a gain over the full output.
   Longer outputs (x1.006 to x1.016 against delta-4) take part of it.
2. **Larger gaps cost accuracy.** The judges take 14% of their admissions
   from gaps of 4 to 8 nats. All three new arms lose against delta-4
   (-0.7 to -1.0 points). No single difference is significant after a
   correction, but the three agree in direction. This agrees with D2: the
   features give no safety signal, so a judge cannot avoid harmful
   admissions when the gap limit is wider.
3. **Omega ranking is not a better simple rule.** The post-hoc control
   cuts the same rounds as delta-4 (x1.003) and loses 1.0 point, with
   MATH-500 -3.2 (p 0.040) and HumanEval -3.0.
4. **Limits.** One greedy run per arm. Thresholds set on 48 dev prompts.
   Rates matched to within 6%, not exactly.

### 23.6 Decision

- **O1 is not met.** No judge beats delta-4 by 3% in rounds. All three
  intervals exclude x0.97, and none is below x1.0.
- The judges add less than 3%, so the judge question ends with the O2
  claim: the gap plus the value gate is enough. `delta-4-k1-m2-ledger`
  stays the result (rounds x0.866, accuracy -0.4 points, speed x1.085).
- Honest note on the gates: by the letter of gate 2 (each set within
  1 point), delta-4 also misses on HumanEval (-1.2 points = 2 of 164 tasks,
  p 0.80). Gate 3 (paired development correctness) was not measured. The
  formal O2 claim thus needs this note. By the letter of the gates, O2 is
  not fully shown.
- No further judge run is proposed. The speed step (section 24) cannot
  change this decision. It gives the judge time (gate 5) and clean
  throughput.

### 23.7 Files

- Outputs: `results/vd-v1-d3-fullset/` (3 arms), `results/vd-v1-d3-smoke/`,
  `results/vd-v1-d3-parity/`, logs in `results/vd-v1/praj-logs/`.
- Grades: `results/vd-v1/d3-fullset-correctness.md` and `.json`,
  `results/vd-v1/d3-fullset-correctness/grades-<arm>.json`.

## 24. D3 results: speed (28 October 2026, exclusive window 07:20 to 08:42 UTC / 12:50 to 14:12 IST)

- Run: 5 sets x 32 prompts (official speed set, MT-Bench included), cap
  2048, 3 passes, 6 arms, 3,456 of 3,456 calls, 0 contaminated. SM clock
  2,362 to 2,422 MHz, host load at most 6.1. Report:
  `results/vd-v1/d3-speed.md`.
- The outputs are equal over the passes, and on the four official sets
  they are equal to the full-set outputs (128 of 128 for each arm). The
  accuracy of section 23 thus applies to these outputs. hook-strict gives
  the same tokens as strict.

| Arm | Tokens/s | / strict | / delta-4 | / delta-4, four official sets | Judge time (gate 5) |
|---|---|---|---|---|---|
| strict | 323.4 | - | - | - | - |
| hook-strict | 321.8 | x0.995 | - | - | - |
| delta-4 | 350.9 | x1.085 [1.059, 1.113] | - | - | - |
| judge-A_v | 359.3 | x1.111 [1.068, 1.164] | x1.024 [0.985, 1.069] | x1.003 | 0.21% |
| judge-B_v | 348.5 | x1.077 [1.047, 1.107] | x0.993 [0.960, 1.026] | x0.976 | 0.32% |
| omega-rank | 353.3 | x1.092 [1.062, 1.124] | x1.007 [0.977, 1.037] | x1.006 | 0.14% |

Readings:

1. delta-4 against strict gives x1.085 [1.059, 1.113] again (section 19:
   the same ratio; tokens per second 350.9 and 323.4 against 352.8 and
   325.1). The speed result of delta-4 is thus repeatable.
2. Gate 5 passes for all judge arms (at most 0.32% of the decoder time,
   about 0.05 ms per round).
3. No judge arm is faster than delta-4 with a 95% interval above 1. The
   point gain of judge-A_v (x1.024) comes from MT-Bench (throughput
   x1.094 [0.991, 1.262], tokens per round x1.105). Five long MT-Bench
   prompts (indices 6, 23, 22, 18, 1) give most of it. On the four
   official sets judge-A_v is x1.003.
4. MT-Bench is not in the D1 training data and has no accuracy check. The
   MT-Bench gain is a post-hoc subset of 32 prompts, so it is a lead, not a
   result.
5. The speed results agree with section 23: the judges give no gain over
   delta-4 that can be measured, and the decision of section 23.6 stays.

## 25. The rerun on the local RTX 3090 (28 October 2026, 14:59 to 19:07 UTC / 20:29 to 00:37 IST)

Purpose: measure the accuracy change and the speed of
`delta-4-k1-m2-ledger` against strict DFlash on a second GPU type with the
same code. The second GPU is the local RTX 3090 (host friday, torch
2.6.0+cu124). praj has an RTX PRO 6000 Blackwell and torch 2.13.

### 25.1 The run and the checks

- Chain: `results/vd-v1/chain-3090-friday.sh`, logs in
  `results/vd-v1/friday-logs/`. All steps exit 0.
- Full sets: strict and delta-4, 2,240 prompts each (GSM8K 1,319, MATH-500
  500, HumanEval 164, MBPP 257), cap 2048. Two processes on the one GPU,
  15:00 to 16:51 UTC (20:30 to 22:21 IST). The input hashes are equal to
  the praj inputs on 2,240 of 2,240 prompts. Grader errors: 0.
- Speed: exclusive window 17:01 to 19:07 UTC (22:31 to 00:37 IST). 5 sets x
  32 prompts (MT-Bench included), 3 passes for strict, hook-strict and
  delta-4, 1 pass for ar. 1,920 of 1,920 calls, 0 contaminated. One
  process. SM clock 1,890 to 1,950 MHz, temperature at most 69 C, host load
  at most 1.70. The full sets ran before the speed run, and the grading ran
  after it.
- hook-strict gives the same tokens as strict on 576 of 576 calls. The
  outputs are equal over the passes (0 of 768 differ). On the four official
  sets the speed outputs are equal to the 3090 full-set outputs (384 of 384
  calls for each arm). The accuracy of 25.2 thus applies to the timed
  outputs.
- Numerics: the 3090 strict outputs are equal to the praj strict outputs on
  only 760 of 2,240 prompts (delta-4: 449 of 2,240). bf16 on another GPU and
  another torch version gives another decode path (as in section 13.4).
  On the same GPU the decode path is stable: the 3090 strict outputs agree
  with the earlier 3090 baseline (`results/dflash-baseline-vipen-3090`, cap
  512) on 128 of 128 prompts.

### 25.2 Accuracy (percent; differences in points, 95% interval, McNemar p)

| Set | n | strict | delta-4 | delta-4 - strict | Gained / lost | p | praj: delta-4 - strict |
|---|---:|---:|---:|---|---:|---:|---:|
| GSM8K | 1,319 | 92.04 | 91.05 | -0.99 [-2.27, +0.30] | 31 / 44 | 0.165 | -0.15 |
| MATH-500 | 500 | 78.80 | 78.80 | +0.00 [-3.00, +3.00] | 29 / 29 | 1.000 | -0.80 |
| HumanEval | 164 | 85.37 | 82.32 | -3.05 [-7.93, +1.83] | 6 / 11 | 0.332 | -1.22 |
| MBPP | 257 | 62.26 | 61.87 | -0.39 [-3.89, +3.11] | 9 / 10 | 1.000 | -0.78 |
| Pooled | 2,240 | 85.18 | 84.33 | **-0.85 [-1.96, +0.27]** | 75 / 94 | 0.166 | -0.45 [-1.6, +0.7] |

Effect of the GPU change alone: 3090 strict - praj strict = -0.54
[-1.38, +0.36] points pooled (44 gained, 56 lost, p 0.271), and -2.60
points on MATH-500.

Non-inferiority of delta-4 (pooled, lower bound of the interval): above -2
points, not above -1 point. The smallest change that the run can find (MDE)
is about 1.6 points.

### 25.3 Efficiency (full sets; ratios of sums, 95% interval)

| Measure | 3090 | praj (section 23.3) |
|---|---|---|
| Rounds, delta-4 / strict | x0.867 [0.853, 0.881] | x0.866 [0.854, 0.878] |
| Tokens per round, strict -> delta-4 | 6.773 -> 7.665 (x1.132 [1.122, 1.141]) | 6.818 -> 7.693 (x1.128) |
| Length, delta-4 / strict | x0.981 [0.964, 0.998] | - |
| Admissions per 100 tokens (gate 1: at most 2.8) | 2.22 | 2.23 |
| KL-eq per token (INT8 reference 0.0057) | 0.0038 | 0.0038 |
| Rounds cut per admission | 0.904 | 0.903 |

### 25.4 Speed (160 prompts, median time over 3 passes; report `results/vd-v1/3090-speed.md`)

| Ratio | 3090 | praj (section 19) |
|---|---|---|
| Throughput delta-4 / strict (primary) | **x1.098 [1.065, 1.134]** | x1.085 [1.059, 1.113] |
| Throughput hook-strict / strict | x0.997 [0.996, 0.998] | x0.995 [0.994, 0.995] |
| Wall time delta-4 / strict (includes the length change) | x0.933 [0.885, 0.987] | x0.897 [0.853, 0.941] |
| Speedup against ar, wall time: strict -> delta-4 | x3.99 -> x4.28 | x3.43 -> x3.82 |
| Speedup against ar, official decode TPOT: strict -> delta-4 | x3.75 -> x4.12 | x3.36 -> x3.70 |

- Tokens per second on the 3090: ar 39.5, strict 156.2, hook-strict 155.7,
  delta-4 171.5.
- Throughput delta-4 / strict per set: GSM8K x1.071, MATH-500 x1.158,
  HumanEval x1.109, MBPP x1.142, MT-Bench x1.060. All 95% intervals are
  above 1.
- delta-4 / strict per pass: x1.0978, x1.0979, x1.0976. The tokens per round
  predict x1.102 (time per round x1.004), and the run measures x1.098.

### 25.5 Readings

1. The efficiency result repeats on a second GPU: rounds x0.867 against
   x0.866, tokens per round +13.2% against +12.8%, the same admission rate
   and the same KL-eq. The rule does not depend on the hardware.
2. The speed result repeats: x1.098 against x1.085, and the intervals
   overlap. The speedup against the plain target is larger on the 3090
   (wall time x3.99 to x4.28) than on praj (x3.43 to x3.82). Thus the
   decoder is relatively faster than the plain target on the 3090. The
   delta-4 gain on top of DFlash is almost the same on the two GPUs.
3. The pooled accuracy change is -0.85 points [-1.96, +0.27], p 0.17. The
   interval includes 0, as on praj (-0.45 [-1.6, +0.7]). Both point values
   are negative. The correct statement is: a cost of about 0.4 to 0.9
   points, not different from 0 at 95%.
4. Gate 2 (each set within 1 point of strict) does not pass on the 3090:
   HumanEval is -3.05 points (11 lost, 6 gained of 164 prompts; interval
   [-7.93, +1.83]). GSM8K is -0.99, at the limit. On praj HumanEval was
   -1.22. HumanEval is small: the net change is 5 prompts.
5. The GPU change alone changes 66% of the strict outputs and moves strict
   accuracy by -0.54 points pooled and by -2.60 points on MATH-500. Thus
   per-set changes of 1 to 3 points are of the same size as a new sample of
   the decode path. The delta-4 effect on accuracy is of the same size as
   this numerics noise.
6. Decision: no change. `delta-4-k1-m2-ledger` stays the vd-v1 result.
   Claim: throughput x1.085 to x1.098 on two GPU types, accuracy -0.4 to
   -0.9 points (intervals include 0). Gate 2 is not met on the 3090
   (HumanEval), and gate 3 (paired dev correctness) is not measured.

### 25.6 Files

- Full-set outputs: `results/vd-v1-3090-fullset/{strict,delta-4-k1-m2-ledger}/`.
- Grades: `results/vd-v1/3090-fullset-correctness.{md,json}` and
  `results/vd-v1/3090-fullset-correctness/grades-*.json`.
- Speed: `results/vd-v1-3090-speed/` and `results/vd-v1/3090-speed.{md,json}`.
- Logs: `results/vd-v1/friday-logs/`.
