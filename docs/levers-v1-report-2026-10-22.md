# Target Drift, experiment family levers-v1: complete report

Date: 22 October 2026. Status: all runs stopped on 21 October at the user's
request; the final round-3 chain is armed and resumable. This file is the
single handoff for levers-v1. The chronological log, with the protocol
decisions as they were made, is `docs/drift-levers-plan-2026-10-19.md`.

Writing rule: ASD-STE100. Models, data and environment follow `AGENTS.md`.

## Contents

1. Problem, diagnosis and the two new levers
2. Methods
3. Setup, hardware and the shared-GPU policy
4. Results, in the order they were measured
5. What is established and what is not
6. Implementation: modules, data formats, configuration, tests
7. State at the stop and how to resume
8. Recommended next experiments
9. Timeline and decision log
10. Artifact inventory

## 1. Problem, diagnosis and the two new levers

The project adapts the target model Qwen3-4B to a frozen DFlash-b16 drafter
so that speculative decoding accepts more draft tokens per round, without a
measurable loss of task quality. Three earlier runs (margin+KL, 288 steps; the
prefix loss, 12,000 steps; MDPD, 64 steps) used one mechanism: flip the
target's argmax at single near-tie positions while the target stays within
0.0005 nats/token of the original. They changed held-out acceptance by 0 to
1% and gave no speedup.

Three facts explain this:

1. The drafter was distilled from this target. Where it disagrees, the target
   is usually confident. Near ties are rare.
2. The budget of 0.0005 nats/token was never calibrated. Per-channel INT8
   weight quantization, which deployments treat as lossless, moves the
   distribution by 0.0057 nats/token (section 4.2). The budget was 11 times
   tighter than quantization noise.
3. DFlash proposes a block in one parallel pass. One flipped token exposes the
   next proposal. Single edits do not compound.

levers-v1 tests two mechanisms that do not depend on near ties.

**Lever A, sequence-level drift (SLD).** Under greedy decoding the target
writes one of many correct answers. Relaxed verification finds a correct
answer that the drafter already predicts: during the DFlash loop, accept a
draft token when its target log-probability is within delta nats of the
target's argmax. Check the final answer. Fine-tune the target to write that
trajectory greedily. Inference stays strict and lossless with respect to the
adapted target; the relaxation only generates training data.

**Lever B, feature-side drift (FSD).** The drafter reads the target's residual
stream at layers 1, 9, 17, 25 and 33, so it is a differentiable function of
those features. LoRA in layers 0-33 trains on the drafter's block
cross-entropy, with gradients flowing through the frozen drafter into the
target's hidden states, plus a KL term that keeps the target's own output.

**Lever C, calibration.** Measure drift against INT8 and INT4 quantization,
and select checkpoints by paired task correctness, not by a token KL limit.

## 2. Methods

### 2.1 Decoder conventions

A DFlash round drafts 15 tokens after one known token and verifies the block
with one target forward pass. Tokens per round is the number of output tokens
divided by the number of rounds. Decode throughput is proportional to tokens
per round when the round time is constant. The strict replay of a trajectory
re-runs the DFlash loop with the target forced to emit that trajectory; it
reproduces the real decoder's rounds exactly (tests in `tests/test_levers.py`).
Trajectories that end with EOS get no round at the final position; truncated
trajectories get that round, as the decoder does.

### 2.2 Relaxed verification and candidate selection

`levers.relaxed_speculative` accepts a draft token when `log p(argmax) - log
p(draft) <= delta`. Later positions of the block were verified with the
accepted draft tokens as input, so the committed sequence is self-consistent.
Each round records the accepted count, the strict count, the number of
deviations and their summed gap.

`sld_collect.generate_candidates` produces, per prompt: the strict greedy
trajectory, relaxed trajectories at the configured deltas, and optional
temperature samples. Each candidate gets a completed-answer check
(`mdpd_checks.check_answer`: numeric boxed answer for math; isolated unit tests
in `bwrap` for code; no check for general prompts), a strict replay under the
current target, and log-probability statistics.

`sld_collect.select_candidate` keeps, per prompt, the correct candidate with
the most tokens per round, subject to a length ratio within 0.5-1.5 of
greedy, a maximum gap of 6 nats for samples, and a gain of at least 0.5
tokens per round over greedy. If greedy is incorrect and a candidate is
correct, the candidate is selected ("greedy-incorrect"). Otherwise greedy is
kept.

### 2.3 Supervised distillation (objective `sft`)

Loss per selected trajectory: mean next-token cross-entropy over the response
tokens, computed in checkpointed chunks of the LM head
(`levers_train.sft_loss_chunked`) so full-vocabulary logits are never held at
once. Plus a forward KL from the original target (adapters disabled) on 32
random response positions of a general-language anchor rollout, weighted by a
dual multiplier that targets a budget of 0.002 nats/token.

### 2.4 Preference objective on deviating decisions (objective `pref`)

The original target (adapters disabled) is run once over the trajectory. A
response position deviates when the original argmax, the rejected token,
differs from the trajectory token, the chosen token. On deviating positions:

    -log sigmoid(beta * [(log p(c) - log p_ref(c)) - (log p(r) - log p_ref(r))]),  beta = 1

On all other positions: full-vocabulary forward KL from the original. Plus the
general-anchor KL of 2.3. Implemented in `levers_train.pref_loss_chunked`.

### 2.5 Feature-side drift

`levers.draft_blocks` drafts every block of a sequence in one batched drafter
pass with a boolean attention mask, so block b sees context features at
positions before its start. Loss: position-decayed cross-entropy (decay 0.9)
of the drafter's proposals against the target's own greedy tokens, with
gradients flowing into the tapped hidden states and into LoRA in layers 0-33.
Plus forward KL from the original target on 24-32 random response positions
of the same sequence (dual multiplier or fixed weight).

### 2.6 Evaluation protocol

`eval_levers.py` runs one resident 4B model. The reference pass records, per
development prompt, the original target's greedy output, strict DFlash rounds,
timings, correctness, and a replay of its own trajectory. The adapter pass
loads the adapter unmerged for exact teacher-forced drift against the
adapter-disabled reference on 64 shared drift contexts (9,242 tokens), then
merges it in BF16 for decoding: tokens per round, output agreement with the
reference output, correctness, lossless check (speculative output equals
greedy output), replay of the reference trajectory under the adapted features,
and timings. `analyze_paired.py` gives percentile bootstrap intervals over
prompts and the autoregressive control ratio (adapted/reference AR tokens per
second), which is 1.0 when the two passes saw the same GPU conditions.

The official DFlash evaluator (`run_dflash_baseline.py`, vendored upstream
commit 94e4abc) measures acceptance length, output equivalence and throughput
on GSM8K, MATH-500, HumanEval, MBPP and MT-Bench, 32 prompts per set, 512-token
cap, with the adapter merged in BF16. `compare_dflash_runs.py` pairs two runs.

## 3. Setup, hardware and the shared-GPU policy

| Item | Setting |
|---|---|
| Target | Qwen/Qwen3-4B, revision 1cfa9a7, BF16, SDPA |
| Drafter | z-lab/Qwen3-4B-DFlash-b16, revision b74e3a3, frozen, taps [1, 9, 17, 25, 33], block 16 |
| Decoding | greedy, non-thinking chat template, batch 1 |
| Prompt source | MDPD r03 partitions: train 500 (240 math, 64 code, 196 general), validation 24, monitor 24 |
| Development set | validation + monitor, 48 prompts, 16 per domain; never used for training |
| Official-format development group (round 3) | 32 MBPP sanitized validation tasks (ids 511-600) in the bare format and 16 unused numeric MATH training problems |
| Benchmark sets | never used for training, collection or selection |
| GPU | one RTX 3090, 24 GB, shared with another user's training queue for the whole period |
| Environment | conda `viplol`: torch 2.6.0+cu124, transformers 4.57.6, peft 0.18.1 |

Shared-GPU policy. The runner starts a stage only when enough GPU memory is
free, caps its own allocator (`LEVERS_MEM_CAP_GIB`, 10.0 GiB; 10.4 for the
all-layer adapter), and a watchdog kills the runner's own stage when free GPU
memory falls below 768 MiB while another tenant is present. No stage was
killed by the watchdog. Peak allocated memory: 9.5-9.8 GiB in every run.
Wall-clock timings measured beside another tenant are provisional. The user
decided on 20 October that speed evaluations are run again only in an
exclusive window (section 7).

## 4. Results, in the order they were measured

### 4.1 E0a: sequence-level headroom (88 training-partition prompts)

Candidates: greedy; relaxed delta 0.5, 1, 2, 4; four samples at temperature
0.7 and four at 1.0; 512-token cap. Tokens per round under strict replay.

| Domain | Prompts | Greedy tok/round | Greedy correct | Best correct candidate | Oracle ratio | Prompts with gain >= 0.5 | Best relaxed gain | Best sample gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math | 40 | 6.136 | 97.5% | 7.762 | 1.265 | 37 | +1.70 | +0.70 |
| code | 32 | 6.046 | 50.0% | 6.937 | 1.147 | 13 | +0.63 | +0.42 |
| general (unchecked) | 16 | 2.984 | - | 3.624 | 1.214 | 11 | +0.61 | +0.17 |

Per generator, mean over candidates:

| Domain | Generator | tok/round | Gain | Correct | Non-greedy tokens per 100 | Mean log-prob |
|---|---|---:|---:|---:|---:|---:|
| math | greedy | 6.136 | 0 | 97.5% | 0.17 | -0.055 |
| math | relaxed 1 | 6.949 | +0.81 | 97.5% | 2.26 | -0.071 |
| math | relaxed 2 | 7.333 | +1.20 | 95.0% | 3.52 | -0.092 |
| math | relaxed 4 | 7.682 | +1.55 | 95.0% | 5.53 | -0.154 |
| math | sample T0.7 / T1.0 | 6.106 / 5.966 | -0.03 / -0.17 | 93% / 93% | 3.0 / 4.2 | -0.087 / -0.116 |
| code | greedy | 6.046 | 0 | 50.0% | 0.20 | -0.049 |
| code | relaxed 2 | 6.460 | +0.41 | 50.0% | 2.27 | -0.065 |
| code | relaxed 4 | 6.700 | +0.65 | 56.3% | 3.90 | -0.118 |
| code | sample T0.7 / T1.0 | 5.871 / 5.892 | -0.17 / -0.15 | 47% / 45% | 2.2 / 3.4 | -0.067 / -0.098 |
| general | greedy | 2.984 | 0 | - | 0.33 | -0.140 |
| general | relaxed 4 | 3.586 | +0.60 | - | 10.5 | -0.352 |

Selected drafter-led math trajectories diverge from greedy at the median
fifth token and flip about 11 decisions per solution (4.5 per 100 tokens),
each by 1-3 nats, with the answer unchanged. Samples are worse than greedy on
average; relaxed rollouts are the right generator.

The feature-side probe (E0b) was never completed: its first attempt exceeded
the memory cap, and the training runs of section 4.7 replaced it.

### 4.2 E0c: drift calibration (64 shared contexts, 9,242 tokens, 252 linear layers)

| Reference | Mean KL (nats/token) | Top-10% KL | Argmax flips |
|---|---:|---:|---:|
| INT8 per-channel weights, round to nearest | 0.0057 | 0.045 | 2.76% |
| INT4 group-128, round to nearest | 0.248 | 1.76 | 15.1% |
| Earlier project budget | 0.0005 | 0.005 | - |
| MDPD selected adapter (r03) | 0.00022 | 0.0016 | 0.41% |

levers-v1 uses a training budget of 0.002 and a selection limit equal to the
INT8 reference (0.0057).

### 4.3 Reference pass (original target, 48 development prompts, 512-token cap)

| Domain | tok/round | Replay | Correct | Lossless (spec = greedy) |
|---|---:|---:|---:|---:|
| math | 6.460 | 6.548 | 14/16 | 9/16 |
| code | 6.572 | 6.585 | 8/16 | 9/16 |
| general | 3.540 | 3.563 | - | 9/16 |
| all | 5.524 | 5.565 | 22/32 | 27/48 |

Lossless failures are BF16 near-tie differences between block and
single-token verification; the official evaluator shows the same effect.

### 4.4 SLD round 1 (`sld-v1-r1`): the first held-out gain

Collection: 304 training prompts (240 math, 64 code), original target, greedy
plus relaxed delta 1, 2, 4, 6; 57 minutes. Selection: math 190 improved, 14
greedy-incorrect fixed, 24 greedy-kept, 12 no correct candidate; code 18
improved, 9 fixed, 16 kept, 21 none. Selected tokens per round: math 6.40 ->
7.96, code 6.11 -> 6.77. Delta 4 and 6 were chosen most often.

Training: 271 trajectories, LoRA rank 16 / alpha 32 on `o_proj` and
`down_proj` in layers 34 and 35 (606,208 parameters), 101 steps, LR 1e-4,
accumulation 8, 3 epochs, 196 general anchors; 8 minutes. Token match stayed
near 0.955 and the SFT loss near 0.12: the adapter fitted a fraction of the
deviations.

Paired evaluation (merged BF16, 48 development prompts):

| Domain | tok/round ref -> adapted | Ratio (95% bootstrap) | Replay ref -> adapted | Correct ref -> adapted | Regressions | Drift mean KL |
|---|---:|---:|---:|---:|---:|---:|
| math | 6.460 -> 6.695 | 1.036 (0.989-1.101) | 6.548 -> 6.548 | 14 -> 15 /16 | 0 | 0.0034 |
| code | 6.572 -> 7.293 | 1.110 (1.021-1.216) | 6.585 -> 6.585 | 8 -> 9 /16 | 0 | 0.0016 |
| general | 3.540 -> 3.512 | 0.992 (0.964-1.014) | 3.563 -> 3.563 | - | - | 0.0028 |
| all | 5.524 -> 5.833 | 1.056 (1.012-1.105) | 5.565 -> 5.565 | 22 -> 24 /32 | 0 | 0.0029 |

Argmax flips on the drift contexts: 1.74%. The replay is identical before and
after: with LoRA only in layers 34/35, the drafter's input features for a
given prefix do not change, so all of the gain comes from the target writing
different text. This property was confirmed exactly in every later evaluation
of this adapter.

### 4.5 Fitting variants on the round-1 data (18-prompt development check, 384-token cap)

| Variant | Parameters | Dev tok/round | Ratio | Correct | Note |
|---|---:|---:|---:|---:|---|
| baseline (original) | - | 5.298 | 1.000 | 3/12 | |
| narrow, 3 epochs, LR 1e-4 (round 1) | 606,208 | 5.668 | 1.070 | 4/12 | token match 0.955 |
| narrow, 8 epochs, LR 3e-4 | 606,208 | 5.641 | 1.065 | 5/12 | token match 0.962; no better transfer |
| wide, all linear layers, LR 1e-4, dual cap 1000 | 33,030,144 | diverged | - | - | anchor KL 0.085; stopped |
| wide, LR 5e-5, dual cap 30 | 33,030,144 | 5.732 | 1.082 | 3/12 | anchor KL 0.004-0.024 |

Decision: continue with the narrow adapter. The wide gain is inside the noise
of 18 prompts and comes with 2-3 times the drift and no feature invariance.

### 4.6 SLD round 2 (`sld-v1-r2`): on-policy recollection did not compound

Collection with the round-1 adapter merged: 304 original prompts plus 200
unused GSM8K training questions, delta 1, 2, 4, 6, 8; 2.5 hours. The adapted
target's own greedy paths on the 304 prompts moved from 6.34 to 6.51 tokens
per round (1.027x), while the drafter-led selections still offered 1.25x. On
the 200 fresh prompts: greedy 6.59, selected 8.32, 88% of the adapted model's
greedy answers correct.

Training: 731 trajectories (round 1 plus round 2), 274 steps from the round-1
weights. Paired evaluation: all 1.046 (code 1.114, math 0.999, general 1.005),
correct 22 -> 22 /32, drift 0.0115. Round 2 lost the math gain and quadrupled
drift. The selected SLD adapter remains round 1.

### 4.7 FSD (`fsd-v1`, `fsd-v1-lowlr`)

LoRA rank 16 on `o_proj`/`down_proj` in layers 0-33 (10,305,536 parameters),
497 original greedy rollouts, up to 8 blocks per sequence, context cap 768.

`fsd-v1`: 400 steps, LR 1e-4, dual KL budget 0.002 with multiplier cap 30.
The acceptance loss stayed at 1.9-2.0; training KL ran at 0.004-0.009 with the
multiplier at its cap. Development check: decode 5.298 -> 5.825 (step 100) ->
5.783 (200) -> 5.400 (300) -> 5.375 (400); replay 5.206 -> 5.451 (100) ->
5.336 (400). Paired evaluation of step 200:

| Domain | tok/round ratio | Replay ref -> adapted | Correct | Drift mean KL |
|---|---:|---:|---:|---:|
| math | 1.015 | 6.548 -> 6.512 | 14 -> 13 /16 | 0.0082 |
| code | 1.163 | 6.585 -> 6.825 | 8 -> 8 /16 | 0.0043 |
| general | 1.012 | 3.563 -> 3.661 | - | 0.0127 |
| all | 1.073 | 5.565 -> 5.666 | 22 -> 21 /32 | 0.0091 |

The replay column is the pure feature-side effect: +1.8% overall, +3.6% on
code, the first direct evidence that the target's hidden states can be trained
to help the frozen drafter on unchanged text. The decode gain mixes this with
uncontrolled output drift (1.6 times the INT8 reference, one regression).

`fsd-v1-lowlr`: 200 steps, LR 2e-5, fixed KL weight 30. Training KL
0.0007-0.0017. Development check at step 200: replay 5.366, decode 5.659.
Paired evaluation: all 1.011 (0.998-1.027), replay 1.000 (0.987-1.014),
correct 22 -> 22, drift 0.0024. With drift held near the budget, the effect is
within noise on 48 prompts.

### 4.8 Round 3: preference objective and LoRA scope (round-1 data, 101 steps, LR 1e-4)

| Run | Objective | Scope | All (95%) | Code | Math | General | Replay | Correct | Regressions | Drift mean KL |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sld-v1-r1 (control) | sft | 34/35 | 1.056 (1.01-1.11) | 1.110 | 1.036 | 0.992 | 1.000 | 22 -> 24 | 0 | 0.0029 |
| sld-v1-pref-narrow | pref | 34/35 | 1.055 (1.02-1.10) | 1.084 | 1.031 | 1.047 | 1.000 | 22 -> 24 | 0 | 0.0045 |
| sld-v1-pref-mid | pref | 26-35 | 1.066 (1.02-1.12) | 1.124 | 1.051 | 0.986 | 1.011 | 22 -> 22 | 0 | 0.0035 |
| sld-v1-sft-mid | sft | 26-35 | 1.028 (1.00-1.06) | 1.044 | 1.014 | 1.024 | 1.004 | 22 -> 24 | 0 | 0.0030 |

The preference margin on deviating positions reached 0.6 nats (narrow) and
1.1 nats (mid) against required gaps of 1.6-2.2 nats; 7-25% of deviating
positions flipped. All four intervals overlap. Neither the objective nor the
scope doubles the gain. The 18-prompt development check ranked the runs
differently from the paired evaluation; only the paired evaluation is a
selection signal at this effect size.

### 4.9 Official DFlash evaluator: the development gain does not transfer

The evaluator ran on this machine for the original target and for the merged
`sld-v1-r1` adapter (32 prompts per set, 512-token cap, another tenant
present). The baseline reproduces the stored baseline exactly: the same
acceptance lengths to three decimals and the same equivalence counts.

| Set | Prompt format | Acceptance length original -> adapted | Ratio (95% paired bootstrap) | Prompts up / down |
|---|---|---:|---:|---:|
| GSM8K test | same template as training | 6.286 -> 6.312 | 1.004 (0.980-1.027) | 13 / 16 |
| MATH-500 | same instruction | 7.861 -> 7.827 | 0.996 (0.964-1.029) | 11 / 16 |
| HumanEval | completion of a signature | 6.799 -> 6.828 | 1.004 (0.978-1.032) | 14 / 13 |
| MBPP test | official template | 5.778 -> 5.718 | 0.990 (0.961-1.017) | 15 / 12 |
| MT-Bench, 38 matched turns | chat | 4.366 -> 4.387 | 1.005 (0.988-1.020) | 13 / 7 |

On 160 benchmark prompts the adapted target accepts the same number of draft
tokens per block as the original. The 1.056 ratio on the 48 development
prompts is not a general property of the adapter. GSM8K test uses the exact
training template and gives 1.004, so the true math effect is about
1.00-1.03. The development code gain was measured on 16 MBPP training-split
tasks in the project's own prompt format; on MBPP test in the official format
and on HumanEval it is absent. The provisional full-generation throughput of
this contended run was 132.4 -> 140.9 tokens per second over the workload mix
(+6.4%), which is not evidence of a speedup for the reasons in 4.10.

### 4.10 Throughput measurements

| Run | Conditions | Spec speed ratio, all (95%) | AR control ratio | Reading |
|---|---|---:|---:|---|
| 20 Oct 03:54-04:33 UTC, 2 repeats | same neighbour in both passes | 1.021 (0.983-1.072) | 1.003 | matched, small, interval includes 1 |
| 20 Oct 09:42-10:30 UTC, 3 repeats | neighbour arrived mid-run; host load 13.5/16 | 1.033 (0.93-1.16) | 0.968 (0.90-1.04); per prompt 0.57-1.68 | contaminated; not evidence |

Tokens per round (1.056) and the correctness counts reproduced exactly in
both runs. No wall-clock speedup is established. The exclusive speed chain of
section 7 is the planned measurement.

### 4.11 Fresh collections for the final round (original target)

`prepare_fresh_pools.py` built two pools from training splits only: 4,825
MATH training problems with a plain numeric answer (EleutherAI/hendrycks_math,
revision 21a5633; 2,609 symbolic-answer problems excluded; prompt <= 400
tokens) and 254 MBPP full-configuration training tasks (ids 601-974) not
reachable through any sanitized row used before.

| Source | Prompts | Greedy correct | Drafter-led selected | Greedy wrong, fixed | No correct candidate | Usable trajectories | Greedy tok/round | Selected tok/round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K train (unused) | 600 | 531 (88%) | 507 | 26 | 43 | 557 | 6.47 | 8.15 |
| MATH train, numeric | 400 | 177 (44%) | 165 | 35 | 188 | 212 | 7.77 | 8.72 |
| MBPP full train, interface format | 254 | 144 (57%) | 93 | 19 | 91 | 163 | 5.97 | 6.72 |
| total | 1,254 | 852 | 765 | 80 | 322 | 932 | | |

Collection time: 5 hours (13:17-18:18 UTC, 20 October). The data lever holds
on every fresh source. `prepare_official_format.py` then produced the same 254
MBPP tasks in the official bare format (tests run with function-name aliasing,
`mdpd_checks.alias_function`; 30 of 30 renamed reference solutions pass) and
the official-format development group. The official-format collection reached
241 of 254 prompts when the runs were stopped; it resumes by prompt id.

## 5. What is established and what is not

Established:

1. The old lever is empty, and its budget was miscalibrated by an order of
   magnitude (sections 1, 4.2).
2. Drafter-led trajectories from relaxed verification keep answers correct and
   need 15-26% fewer decoder rounds on training-split prompts, and the same
   headroom exists on 1,254 fresh prompts from three sources (4.1, 4.11).
3. A layer-34/35 adapter distilled from 271 such trajectories raises tokens per
   round by 1.056x on the 48 development prompts (interval 1.01-1.11), with
   correctness 22 -> 24/32, no regressions, drift at half the INT8 reference,
   and exact feature invariance (4.4). The number reproduced in three
   independent evaluations.
4. The gain does not transfer to the five benchmark sets of the official
   evaluator (4.9). It is bound to the development prompts' distribution or
   format, or it was at the top of its interval.
5. Optimization, not data, limits the in-distribution gain: more epochs, a
   second on-policy round, an all-layer adapter, a preference objective and a
   mid scope all stay inside the same interval or get worse (4.5, 4.6, 4.8).
6. Feature-side drift has at most a small effect under this objective: +1.8%
   replay with four times the drift, within noise at drift-safe rates (4.7).

Not established:

- Any wall-clock speedup. Every timing ran beside another tenant (4.10).
- Any acceptance gain on benchmark-format prompts (4.9).
- Full task-quality preservation. The paired correctness counts come from 16
  math and 16 code development prompts; the full suites were not run.
- The feature-side probe (E0b) and the `attn` scope were not run.

## 6. Implementation: modules, data formats, configuration, tests

### 6.1 Modules

| File | Purpose |
|---|---|
| `scripts/levers.py` | Decoder constants, feature extraction, strict replay, relaxed verification, batched block drafting with gradients, decayed block loss, KL rows, allocator cap |
| `scripts/levers_train.py` | Rollout and prompt loaders, dual KL controller, LR schedule, LoRA setup with gradient checkpointing, chunked SFT loss, chunked preference loss, development evaluator, adapter saving |
| `scripts/sld_collect.py` | Candidate generation, correctness checks, selection, fresh GSM8K prompts, extra pools, official-format pools, used-id exclusion |
| `scripts/train_sld.py` | SLD trainer: objectives `sft` and `pref`; presets `narrow` (34/35), `mid` (26-35), `attn` (q/k/v/o, all layers), `wide` (all linear, all layers); epoch and LR overrides |
| `scripts/train_fsd.py` | FSD trainer with dual or fixed KL weight, periodic development checks and checkpoints |
| `scripts/e0_headroom.py` | E0 collection with samples, headroom summary, feature probe |
| `scripts/e0_kl_calibration.py` | INT8 and INT4 fake quantization with one resident model |
| `scripts/eval_levers.py` | Reference pass and adapter pass, unmerged drift, merged decoding, timings, `--extra-dev` groups |
| `scripts/analyze_paired.py` | Bootstrap intervals and the AR control ratio for paired evaluations |
| `scripts/select_final.py`, `scripts/with_selected.py` | Fixed selection rule and command substitution for the selected adapter |
| `scripts/report_levers.py` | `results/levers-v1/report.md` from saved records |
| `scripts/run_levers.py` | Stage orchestrator: memory-aware start, allocator cap, watchdog, done markers, data-driven training order |
| `scripts/run_jobs.py` | Guarded job lists; `--exclusive` mode with idle-GPU and host-load gates and tenant watch |
| `scripts/prepare_fresh_pools.py`, `scripts/prepare_official_format.py` | Training pools and the official-format development group |
| `scripts/run_dflash_baseline.py` | Official evaluator; adapter scope check reads the adapter configuration |
| `scripts/mdpd_checks.py` | Answer checks; `alias_function` for bare-format MBPP tests |
| `tests/test_levers.py` | Ten CPU tests on tiny models: replay equals the decoder trace, relaxed delta 0 equals strict, delta infinity accepts all, batched drafting equals single-block drafting, gradient reaches LoRA below the taps only, chunked losses equal direct computation |

### 6.2 Data formats

- `candidates.jsonl`: one row per candidate with `prompt_id`, `domain`,
  `generator`, `delta` or `temperature`, `output_ids`, `completed`,
  `output_tokens`, `check` (passed, status), `strict` (rounds, tokens per
  round, mean accepted, prefix acceptance, mean and minimum log-prob,
  non-greedy tokens, total and maximum gap), and for relaxed rows `relaxed`
  (rounds, deviations, deviation cost).
- `selected.jsonl`: one row per prompt with `reason` (improved,
  greedy-incorrect, greedy-kept, no-correct-candidate), the chosen
  `output_ids`, `greedy_output_ids`, both tokens-per-round values and both
  correctness flags.
- `extra-prompts.jsonl`: prompt rows for ids outside the source run, read by
  the trainer next to `selected.jsonl`.
- `paired-eval.json`: `summary` per domain and `records` per prompt with
  reference and adapted outputs, rounds, timings, correctness, replay and
  agreement; `drift` per domain; `gpu_tenants_at_end`.
- `training-log.jsonl`: per optimizer step, LR, gradient norm, multiplier,
  peak memory and the loss components.
- Adapters: PEFT directories with `adapter_model.safetensors`,
  `adapter_config.json` and `training-record.json`; `best-checkpoint.json`
  and `run-config.json` next to them.

### 6.3 Configuration

`configs/levers-v1.json` holds the sections `gpu` (sharing policy), `e0`,
`calibration`, `fsd`, `sld`, `eval`, `order_rule` and the LoRA presets
`sld_mid_lora`, `sld_attn_lora`, `sld_wide_lora`. Trainers read the file when
they start, so an edit applies to the next stage.

### 6.4 Commands

```bash
cd /home/vipen/Documents/viplol/target-drift
TD=/home/vipen/.conda/envs/viplol/bin/python
$TD -m pytest tests -q                                   # 49 tests, CPU
$TD scripts/e0_headroom.py --config configs/levers-v1.json
$TD scripts/e0_kl_calibration.py
$TD scripts/eval_levers.py --reference --output results/levers-v1/reference-dev.json \
   --reference-file results/levers-v1/reference-dev.json
$TD scripts/sld_collect.py --section sld --partitions train --domains math code \
   --generators greedy relaxed --output-dir results/levers-v1/<collection>
$TD scripts/train_sld.py --run-name <name> --selected results/levers-v1/<collection>/selected.jsonl \
   --objective sft --lora-preset narrow
$TD scripts/eval_levers.py --adapter <models>/levers-v1/<name>/adapter \
   --reference-file results/levers-v1/reference-dev.json --output results/levers-v1/<name>/paired-eval.json
$TD scripts/analyze_paired.py results/levers-v1/<name>/paired-eval.json
$TD scripts/report_levers.py
```

Run long chains through `scripts/run_jobs.py --jobs <file>.json`, which
applies the memory cap and the watchdog; add `--exclusive` for timing.

## 7. State at the stop and how to resume

All runners were stopped at the user's request on 21 October (01:25 IST).
`artifacts/levers-v1-status.json` reads `stopped-by-user`. No levers process
runs now. On 22 October the GPU is in use by the user's own `twell-exp`
training process; wait for it before resuming.

Done: everything in section 4, the fresh collection, 241 of 254 prompts of the
official-format collection. Pending, in order, in
`results/levers-v1/jobs-final.json`: finish the official-format collection
(resumes by prompt id); the 96-prompt reference pass (48 development prompts
plus the official-format group, `--extra-dev`); training of
`sld-v1-fresh-sft-narrow` and `sld-v1-fresh-pref-mid` on round 1 plus fresh
plus official-format selections (about 1,200-1,350 trajectories); their
96-prompt evaluations; the same evaluations of `sld-v1-r1` and
`sld-v1-pref-mid`; the report; `select_final.py` (no correctness regression,
drift below the INT8 reference, then the highest tokens per round over all
development prompts); the full quality suites for the original target and the
selected adapter. The exclusive speed chain
(`results/levers-v1/jobs-speed-exclusive.json`) then waits for a window with
no other GPU tenant and a quiet host: paired timings with three repeats, the
official evaluator for the original target and the selected adapter, and the
bootstrap analysis. A job that another tenant contaminates is repeated, not
reported.

```bash
bash results/levers-v1/resume.sh              # final chain, then the exclusive speed chain
bash results/levers-v1/resume.sh speed-only   # speed chain only; needs results/levers-v1/final-selection.json
```

Completed jobs are skipped by their done markers.

## 8. Recommended next experiments

The transfer result (4.9) changes the priority. The selection signal must be
benchmark-format acceptance, not the 48 development prompts.

1. Finish the armed final round (section 7). Its 96-prompt evaluations
   separate the in-format gain from the official-format gain for the first
   time, and the official-format MBPP training data tests whether the code
   gain is bound to the prompt template.
2. Make the official evaluator's acceptance length on a held-out slice of each
   benchmark format the primary selection signal; keep the development prompts
   for monitoring only.
3. If the official-format gain stays near 1.00, train on prompts in the
   benchmark formats drawn from training splits only (GSM8K and MATH training
   questions with the boxed instruction, bare-format MBPP training tasks, chat
   prompts with a judge for general text), with the data lever of 4.11.
4. Keep the objective simple: supervised distillation on the narrow scope had
   the best correctness and the lowest drift; the preference objective and the
   mid scope add nothing measurable at 101 steps.
5. Measure speed only in the exclusive window. A tokens-per-round gain under
   1.03 is not worth timing.
6. Do not spend more compute on feature-side drift with the block
   cross-entropy objective. A projected update that removes the
   output-changing gradient component, or an objective on the drafter's hidden
   representations, is the precondition for another attempt.

## 9. Timeline and decision log

| Time (UTC) | Event |
|---|---|
| 19 Oct 17:30 | Diagnosis, plan, library and tests written; runner launched waiting for an idle GPU |
| 19 Oct 19:56 | Another user's queue proved continuous; switched to shared-GPU mode with allocator cap and watchdog |
| 19 Oct 20:02-20:04 | Five smoke stages passed |
| 19 Oct 20:04-21:08 | E0 collection (88 prompts); probe failed on memory; summary written from the collection |
| 19 Oct 21:08-21:10 | Calibration |
| 19 Oct 21:10-21:28 | Reference pass; runner chose FSD first because the summary was 3 minutes late; restarted SLD first |
| 19 Oct 21:30-22:47 | SLD round 1 collection, training, paired evaluation |
| 19 Oct 22:48-23:58 | Variants: wide diverged (controller unbounded), narrow-long, wide at LR 5e-5; controller capped |
| 20 Oct 00:00-03:25 | Round 2 collection with 200 fresh prompts, training, evaluation (negative) |
| 20 Oct 03:25-03:54 | FSD 400 steps and paired evaluation |
| 20 Oct 03:54-05:03 | Shared-GPU timing of the selected adapter; FSD low-LR run and evaluation |
| 20 Oct 09:42-10:30 | Three-repeat timing; contaminated by a new tenant and host load |
| 20 Oct 10:31-12:00 | Preference objective and scope runs with paired evaluations |
| 20 Oct 12:00-13:17 | Official evaluator: baseline reproduced; no transfer of the gain |
| 20 Oct 12:20 | User decision: speed evaluations only in an exclusive window |
| 20 Oct 13:17-18:18 | Fresh collection, 1,254 prompts |
| 20 Oct 18:18-19:25 | Official-format collection to 241 of 254; all runners stopped at the user's request |
| 22 Oct | This report |

## 10. Artifact inventory

| Path | Content |
|---|---|
| `results/levers-v1/report.md` | Auto-built tables from all saved records |
| `results/levers-v1/e0/` | `candidates.jsonl`, `selected.jsonl`, `headroom.json`, `headroom.md`, `calibration.json` |
| `results/levers-v1/reference-dev.json` | Reference pass on the 48 development prompts |
| `results/levers-v1/sld-v1-collect-r1/`, `-r2/`, `-fresh/`, `-official/` | Collections with candidates, selections, manifests, extra prompts |
| `results/levers-v1/sld-v1-r1/`, `-r2/`, `-r1-narrow-long/`, `-r1-wide2/`, `-r1-wide-diverged/`, `-pref-narrow/`, `-pref-mid/`, `-sft-mid/` | Training logs, development checks, paired evaluations |
| `results/levers-v1/fsd-v1/`, `fsd-v1-lowlr/`, `fsd-v1-aborted1/` | FSD runs |
| `results/levers-v1/timing/`, `timing-exclusive/` | Timing passes and bootstrap analyses |
| `results/dflash-baseline-vipen-3090/`, `results/dflash-levers-sld-v1-r1/` | Official evaluator runs and `comparison.md` |
| `results/levers-v1/logs/` | One log per job |
| `results/levers-v1/runner-events.jsonl` | Every stage start and end with GPU snapshots |
| `results/levers-v1/jobs-*.json`, `launch-*.sh`, `resume.sh` | Job chains and launchers |
| `/home/vipen/Documents/viplol/models/target-drift/levers-v1/<run>/` | Adapters, checkpoints, run configurations (449 MB) |
| `/home/vipen/Documents/viplol/data/target-drift/fresh-pools/` | MATH and MBPP pools, official-format pool, development group, manifests |
| `artifacts/levers-v1-status.json`, `artifacts/levers-v1-*-status.json` | Runner and trainer status files |
| `docs/drift-levers-plan-2026-10-19.md` | Chronological plan and results log, sections 1-10 |

Selected adapter of levers-v1 to date:
`/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-r1/adapter`.
It is a research checkpoint. It is not approved for deployment: its gain does
not transfer to benchmark prompts and no speedup is established.

## 11. Continuation (22 to 25 October 2026)

The work after this report is in [target-drift-report-2026-10-25.md](target-drift-report-2026-10-25.md):
the simple-drift learning curve, the block-replay metric, the final round and
selection (no eligible adapter), the flip-and-protect loss, and the conclusion
that the learned flips do not generalize to benchmark prompts.
