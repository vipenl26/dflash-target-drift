# Target drift levers: plan for a measurable speedup

> Status (22 October 2026): this file is the chronological log of levers-v1,
> written as the work happened (sections 1-5 plan, 6-10 results and round 3).
> The consolidated handoff with every result, the implementation and the
> resume procedure is `docs/levers-v1-report-2026-10-22.md`. Where the two
> differ, the report is current.

Date: 19 October 2026. Experiment family: `levers-v1`. Status: scripts ready; GPU run pending.
Hardware: one RTX 3090 (24 GB). Models: pinned Qwen3-4B and frozen Qwen3-4B-DFlash-b16.
Decoding: greedy, non-thinking, BF16, SDPA, block 16.

## 1. Why the first three attempts could not give a speedup

All earlier runs used one mechanism. They tried to flip the target's argmax at
single positions where the drafter was rejected. They kept the target within
0.0005 nats/token of the original. The results were flat:

| Run | Mechanism | Held-out acceptance | Speed |
|---|---|---|---|
| margin+KL, 288 steps | hinge on first rejection | 1/97 near misses, unchanged | -0.24% |
| prefix loss, 12,000 steps | smooth prefix gate + dual KL | 3.52 -> 3.52 tokens/block | not measured |
| MDPD, 64 steps | minimum-KL projected teacher | 4.556 -> 4.597 tokens/block | +0.6% |

Three facts explain this:

1. The drafter was distilled from the original target. Where it disagrees, the
   target is usually confident, not on a knife edge. Near ties are rare.
2. The budget of 0.0005 nats/token was never calibrated. Weight-only INT8
   quantization moves the distribution more than that and is deployed as
   lossless. The runs optimized against a limit that forbids almost any change.
3. One flipped token exposes the next proposal. DFlash proposes a block in one
   parallel pass. Single-position edits do not compound into longer prefixes.

The conclusion is not that target drift fails. The conclusion is that
token-level near-tie flipping is an empty lever.

## 2. Two levers that have not been used

### Lever A: sequence-level drift (SLD). Make the target speak the drafter's dialect.

Under greedy decoding the target writes one of many correct answers. Different
correct answers have very different drafter agreement. If the target's greedy
path moves to a correct answer that the drafter already predicts, acceptance
rises and correctness does not change.

Relaxed verification finds such paths directly. During the DFlash loop, accept a
draft token when its target log-probability is within delta nats of the
target's argmax. The drafter leads whenever the target is nearly indifferent.
The result is a self-consistent trajectory that the drafter agrees with far
more often. Check its final answer: numeric match for math, isolated unit tests
for code. Keep the correct trajectories with the most tokens per decoder round.
Then fine-tune the target to produce them greedily.

This is not approximate decoding. Inference stays strict and lossless with
respect to the adapted target. The approximation is used only to generate
training data, and every kept trajectory passed a completed-answer check.

Invariance property. With LoRA only in layers 34/35, the drafter's input
features for a given token prefix do not change. The strict replay acceptance
measured for a trajectory under the original target is exactly the acceptance
the adapted target will get if it emits that trajectory. Selection therefore
measures the deployed quantity.

### Lever B: feature-side drift (FSD). Teach the target to talk to the drafter.

The drafter reads the target's residual stream at layers 1, 9, 17, 25 and 33.
It is a differentiable function of those features. The target's own output
depends only on the final layer. There is a large null space: directions in
the tapped features that change what the drafter sees but not what the target
says. LoRA in layers 0-33 can use it.

Loss per sequence:

    L = sum over blocks of decayed CE(drafter block proposals, target's own greedy tokens)
        + lambda * KL(p_original || p_adapted) on the target's next-token distribution

Gradients flow from the drafter's block logits through the frozen drafter into
the target's hidden states, then into the LoRA weights. The drafter is a
critic that tells the target which feature directions it reads. The KL term is
held near a calibrated budget by a dual multiplier.

This lever can raise acceptance with the target output unchanged in the limit.
It is the first mechanism in this project that does not need the target to
change a single decision.

### Lever C: calibrate the budget, measure quality directly.

Measure the KL that per-channel INT8 and group-128 INT4 weight quantization
produce on the shared drift contexts. Report every adapter against those
references. Select checkpoints by paired math/code correctness and the
official quality suites, not by a token KL limit alone.

## 3. Experiments

All prompts come from the MDPD r03 training-split partitions. Validation and
monitor partitions (48 prompts, 16 per domain) are the development set. No
benchmark test example is used for training or selection.

### E0. Headroom before any training (script `scripts/e0_headroom.py`)

E0a measures the sequence-level ceiling. For 40 math, 32 code and 16 general
prompts: the greedy trajectory; relaxed trajectories at delta 0.5, 1, 2, 4; and
four samples at temperatures 0.7 and 1.0. Each candidate gets a correctness
check and a strict replay under the original target. Report tokens per round
for greedy, the best correct candidate, and the oracle ratio.

Decision: if the oracle ratio on math and code is below 1.08, lever A has no
room on this drafter and SLD stops. If it is above 1.15, SLD is the main run.

E0b measures the feature-side ceiling. For 8 greedy trajectories per domain,
optimize a perturbation of the concatenated tap features with relative norm
0.5%, 1%, 2%, 5% and 10%, to minimize the drafter's block CE on the same
tokens. Replay acceptance with the perturbed features. This bounds what any
feature change can give before LoRA capacity or output constraints apply.

Decision: if a 2% perturbation does not add at least 0.5 tokens per round, FSD
is unlikely to help and runs only as a short control.

E0c measures the calibration references (script `scripts/e0_kl_calibration.py`).

### E1. FSD training (script `scripts/train_fsd.py`)

| Item | Setting |
|---|---|
| Adapter | LoRA rank 16/alpha 32 on `o_proj` and `down_proj`, layers 0-33 |
| Data | 500 original-target greedy rollouts from MDPD r03 (train partition) |
| Blocks | up to 12 per sequence, stride 16, random offset per visit |
| Acceptance loss | decayed CE, decay 0.9 over the 15 proposal positions |
| Preservation | forward KL on 32 random response positions; dual multiplier, budget 0.002 nats |
| Optimizer | AdamW, LR 1e-4, 20 warmup steps, cosine, accumulation 4, clip 1.0 |
| Steps | 600, evaluation every 100 |
| Development metric | real strict decoding on 18 dev prompts: tokens per round, identical outputs, correctness; replay of 24 original dev trajectories |

Success: dev decode tokens per round up by at least 5% with outputs mostly
identical and no correctness regression; then the paired merged evaluation.

### E2. SLD training (scripts `scripts/sld_collect.py`, `scripts/train_sld.py`)

Round 1: collect greedy and relaxed (delta 0.5, 1, 2) trajectories for the 304
math and code training prompts with the original target. Select per prompt the
correct trajectory with the most tokens per round, length within 0.5-1.5 of
greedy, gain at least 0.5 tokens per round. Train LoRA rank 16 in layers 34/35
with SFT on the selected trajectories plus dual-controlled KL on 196 general
anchors, three epochs. Round 2: recollect with the round-1 adapter merged, so
the data are on-policy, and continue training from the round-1 weights.

Success: dev decode tokens per round up by at least 10% on math and code with
no paired correctness regression; general-domain KL within the INT8 reference.

### E3. Paired evaluation (script `scripts/eval_levers.py`)

For each selected adapter, merged in BF16, against a separate original target:
strict decoding tokens per round and throughput with alternating timing,
ordinary greedy outputs and their agreement, completed-answer correctness,
replay of the original trajectories under the adapted features, and
teacher-forced drift on 64 shared contexts. The official DFlash evaluator and
the full quality suites follow for any adapter that passes.

### E4. Later combinations

FSD plus SLD in one adapter; GRPO with tokens-per-round reward and correctness
constraint; all-layer LoRA for SLD; drafter-led trajectories for general
prompts under a judge.

## 4. Risks and controls

- Reward hacking in SLD: repetitive or short text is predictable. Controls:
  correctness check, length ratio limits, a gap limit for samples, and the
  dev-set correctness gate.
- Adversarial brittleness in FSD: per-example feature attacks do not
  generalize. Controls: LoRA is a shared transformation, not per-example
  noise; selection uses real decoding on unseen prompts.
- Merged versus unmerged numerics: evaluation merges in BF16, as deployment does.
- Shared GPU: the runner waits for an idle GPU and runs stages as separate
  processes with logs and a status file.

## 5. Commands

```bash
cd /home/vipen/Documents/viplol/target-drift
TD=/home/vipen/.conda/envs/viplol/bin/python
$TD -m pytest tests/test_levers.py -q
nohup $TD scripts/run_levers.py --hours 10 > results/levers-v1/runner.out 2>&1 &
# status: artifacts/levers-v1-status.json; logs: results/levers-v1/logs/; report: results/levers-v1/report.md
```

## 6. Results so far (updated 19 October 2026, 21:35 UTC)

Conditions: the GPU was shared with another user's training queue. Acceptance
and correctness do not depend on contention. Throughput numbers do. The runner
capped its allocator at 10 GiB and ran stages as separate processes.

### E0a: sequence-level headroom (88 training-partition prompts)

| Domain | Prompts | Greedy tok/round | Greedy correct | Best correct candidate | Oracle ratio | Prompts with gain >= 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| math | 40 | 6.14 | 97.5% | 7.76 | 1.26 | 37 |
| code | 32 | 6.05 | 50.0% | 6.94 | 1.15 | 13 |
| general (unchecked) | 16 | 2.98 | - | 3.62 | 1.21 | 11 |

Relaxed verification on math: delta 1 gives 6.98 tok/round with every answer
still correct; delta 4 gives 7.59 with 96% correct. Temperature samples are
worse than greedy on average (5.9 to 6.2 tok/round). Drafter-led trajectories
are the right data source; random samples are not.

Decision: SLD trains first (mean math/code oracle ratio 1.21 >= 1.12).

### E0c: drift budget calibration (64 shared contexts, 9,242 tokens)

| Reference | Mean KL (nats/token) | Top-10% KL | Argmax flips |
|---|---:|---:|---:|
| INT8 per-channel weights (deployed as lossless) | 0.0057 | 0.045 | 2.76% |
| INT4 group-128 round-to-nearest | 0.248 | 1.76 | 15.1% |
| Earlier project budget | 0.0005 | 0.005 | - |
| MDPD selected adapter (r03) | 0.00022 | 0.0016 | 0.41% |

The earlier budget was 11 times tighter than INT8 quantization noise. The
levers-v1 budget is 0.002, one third of the INT8 reference.

### Reference pass (48 development prompts, original target)

Tokens per round: math 6.46, code 6.57, general 3.54, all 5.52. Correct: math
14/16, code 8/16. Speculative output equals greedy output on 27/48 prompts; the
rest are BF16 near-tie differences also present in the official evaluator.

### E0b: feature-side probe

Not yet measured. The probe exceeded the 10 GiB cap on its first attempt
(all blocks of a sequence drafted at once). It now drafts eight blocks per
sequence and runs as a separate stage after training.

## 7. SLD results (20 October 2026, 03:30 UTC)

Setup: LoRA rank 16 on `o_proj`/`down_proj` in layers 34/35 (606,208
parameters), supervised on checked drafter-led trajectories from relaxed
verification (delta 1, 2, 4, 6), dual-controlled KL on 196 general anchors
(budget 0.002). Round 1: 271 trajectories from 304 training prompts, 101
steps, LR 1e-4. Evaluation: merged BF16 adapter against the original target on
48 held-out development prompts (16 per domain), strict decoding, 512-token cap.

| Round 1 adapter | Prompts | Tokens/round ref -> adapted | Ratio (95% bootstrap) | Correct ref -> adapted | Regressions | Drift mean KL |
|---|---:|---:|---:|---:|---:|---:|
| math | 16 | 6.46 -> 6.70 | 1.036 (0.99-1.10) | 14 -> 15 /16 | 0 | 0.0034 |
| code | 16 | 6.57 -> 7.29 | 1.110 (1.02-1.22) | 8 -> 9 /16 | 0 | 0.0016 |
| general | 16 | 3.54 -> 3.51 | 0.992 (0.96-1.01) | - | - | 0.0028 |
| all | 48 | 5.52 -> 5.83 | 1.056 (1.01-1.11) | 22 -> 24 /32 | 0 | 0.0029 |

The replay statistic (drafter prediction of the original trajectories under
the adapted model) is identical before and after (5.565 -> 5.565). This is the
feature-invariance property of the layer-34/35 scope, confirmed exactly: all of
the gain comes from the target writing different, drafter-friendly text.

This is the first held-out acceptance gain in the project. It is small, but
it has the right sign in every verifiable domain, no correctness regression,
and drift at half the INT8 reference.

Fitting diagnostics on the same data and the same 18-prompt development
check (unmerged, 384-token cap; baseline 5.30 tokens/round):

| Variant | Dev tokens/round | Ratio | Correct | Note |
|---|---:|---:|---:|---|
| narrow, 3 epochs, LR 1e-4 (round 1) | 5.67 | 1.070 | 4/12 | token-match flat at 0.955 |
| narrow, 8 epochs, LR 3e-4 | 5.64 | 1.065 | 5/12 | better fit (0.962), no better transfer |
| wide (all layers), LR 1e-4 | diverged | - | - | anchor KL 0.085 with the multiplier at 1000 |
| wide (all layers), LR 5e-5, multiplier cap 30 | 5.73 | 1.082 | 3/12 | anchor KL 0.004-0.024; not worth the drift |

Round 2 (on-policy recollection with the round-1 adapter on the 304 prompts
plus 200 fresh GSM8K questions; 731 trajectories; 274 steps from the round-1
weights): paired ratio 1.046 overall, code 1.114, math 0.999, correct 22 -> 22,
drift 0.0115. The second round did not compound; it lost the math gain and
quadrupled drift. The selected SLD adapter is round 1.

Interpretation. The data lever is large and stable: on fresh prompts the
adapted model's own greedy paths still leave a 1.26x selection ratio with 88%
of answers correct. The optimizer lever is the bottleneck: the narrow adapter
captures about a tenth of the available gain per round, more epochs do not
transfer, and the wide adapter moves the general distribution far more than it
moves the drafter-dialect decisions. The next experiments should change what is
trained, not how long: a middle scope (layers 26-35, or attention-only in all
layers) with a KL anchor on the non-deviating positions of the training
trajectories themselves, and a preference objective (chosen = drafter-led,
rejected = greedy) that targets the specific decisions instead of all tokens.

Throughput was measured while another tenant shared the GPU and is not
reported. Decode speed is proportional to tokens per round at constant round
time, so the 1.056 ratio predicts about 5% faster decoding on this workload;
this needs an exclusive-GPU timing run to confirm.

## 8. Throughput and FSD results (20 October 2026, 04:40 UTC)

### Paired timing of the selected SLD adapter

Both passes ran with the same neighbouring job on the GPU. The autoregressive
control ratio (adapted/reference AR tokens per second) is 1.003, so the two
passes had matched conditions. 48 development prompts, two timed repeats each,
512-token cap, SDPA reference decoder.

| Domain | Tokens/round ratio | Speculative tok/s ref -> adapted | Speed ratio (95% bootstrap) |
|---|---:|---:|---:|
| math | 1.036 | 125.2 -> 131.1 | 1.047 (0.97-1.15) |
| code | 1.110 | 113.6 -> 117.5 | 1.035 (0.99-1.12) |
| general | 0.992 | 63.9 -> 63.9 | 1.000 (0.96-1.04) |
| all | 1.056 | 98.0 -> 100.0 | 1.021 (0.98-1.07) |

The acceptance gain is deterministic and reproduced exactly. The throughput
gain is smaller and its interval includes 1. Reasons: timing noise under a
shared GPU, output-length changes, and prefill and host overhead that do not
scale with acceptance. An exclusive-GPU timing with more repeats is still
required before claiming a wall-clock speedup.

### FSD, first run (`fsd-v1`)

LoRA rank 16 on `o_proj`/`down_proj` in layers 0-33, 400 steps, LR 1e-4, 500
original greedy rollouts, decayed block CE through the frozen drafter, dual KL
with budget 0.002 and multiplier cap 30.

The acceptance loss did not decrease (1.9-2.0 throughout). The KL term held
the multiplier at its cap with training KL at 0.004-0.009, four times the
budget: at this learning rate and scope the controller could not keep the
target in place and the acceptance objective made no progress.

Paired evaluation of the step-200 checkpoint (merged, 48 development prompts):

| Domain | Tokens/round ref -> adapted | Replay ref -> adapted | Correct | Drift mean KL |
|---|---:|---:|---:|---:|
| math | 6.46 -> 6.55 (1.015) | 6.55 -> 6.51 | 14 -> 13 /16 | 0.0082 |
| code | 6.57 -> 7.64 (1.163) | 6.59 -> 6.83 | 8 -> 8 /16 | 0.0043 |
| general | 3.54 -> 3.58 (1.012) | 3.56 -> 3.66 | - | 0.0127 |
| all | 5.52 -> 5.93 (1.073) | 5.57 -> 5.67 | 22 -> 21 /32 | 0.0091 |

The replay column is the pure feature-side effect: the frozen drafter predicts
the unchanged original trajectories 1.8% better overall and 3.6% better on
code. This is the first direct evidence that the target's hidden states can be
trained to help the frozen drafter without the target saying anything
different. The decode gain mixes this with uncontrolled output drift (1.6
times the INT8 reference, one math regression), so this checkpoint is not
selected. A gentler run (200 steps, LR 2e-5, fixed KL weight 30) follows.

### FSD, gentle run (`fsd-v1-lowlr`)

200 steps, LR 2e-5, fixed KL weight 30, same scope and data. Training KL
stayed at 0.0007-0.0017, inside the budget. On the 18-prompt development check
replay rose 3.1% and decode 6.8%, but the 48-prompt paired evaluation did not
confirm it:

| Domain | Tokens/round ratio (95% bootstrap) | Replay ratio (95% bootstrap) | Correct | Drift mean KL |
|---|---:|---:|---:|---:|
| math | 1.002 (0.98-1.03) | 0.990 (0.97-1.01) | 14 -> 14 /16 | 0.0024 |
| code | 1.015 (1.00-1.04) | 1.003 (0.98-1.04) | 8 -> 8 /16 | 0.0011 |
| general | 1.021 (1.00-1.05) | 1.014 (1.00-1.03) | - | 0.0031 |
| all | 1.011 (1.00-1.03) | 1.000 (0.99-1.01) | 22 -> 22 /32 | 0.0024 |

Conclusion for lever B: with drift held near the budget, the feature-side
effect of this objective is within noise on 48 prompts. The larger replay
gain of the first run (1.8%, code 3.6%) came with four times the drift. The
decayed block CE through the frozen drafter is a valid gradient path (the
tests prove it), but 200-400 LoRA steps at drift-safe learning rates do not
move the drafter's predictions measurably. FSD needs a different formulation
before more compute: a projected update that removes the output-changing
component of the gradient, or an objective on the drafter's hidden
representations rather than its logits.

## 9. Summary and next steps

What the night established:

1. Near-tie token flipping is an empty lever; the earlier KL budget was 11
   times tighter than INT8 quantization noise (section 1, E0c).
2. Drafter-led trajectories from relaxed verification keep answers correct
   and need 15-26% fewer decoder rounds (E0a). This is the data lever, and
   it is large on fresh prompts too (1.26x on 200 unused GSM8K questions).
3. Distilling those trajectories into the target with a layer-34/35 adapter
   gives the project's first held-out gain: 1.056x tokens per round over 48
   prompts (95% interval 1.01-1.11), correctness 22 -> 24/32, no regressions,
   drift at half the INT8 reference, and exact feature invariance (section 7).
4. Measured throughput under a shared GPU is 1.021x (interval includes 1).
   Exclusive-GPU timing is still required (section 8).
5. The bottleneck is optimization, not data: more epochs do not transfer, a
   second on-policy round does not compound, an all-layer adapter drifts, and
   the feature-side objective does not move at drift-safe rates.

Recommended next experiments, in order:

- A preference objective on the specific deviating decisions (chosen =
  drafter-led token, rejected = greedy token, at the same prefix), with
  the rest of the trajectory as a KL anchor. This targets the 4-5% of tokens
  that carry the gain instead of all tokens.
- Scope between narrow and wide: layers 26-35, or attention projections only
  in all layers, with the KL anchor on non-deviating positions of the training
  trajectories themselves.
- Larger fresh-prompt pools (1,000-2,000 GSM8K and MATH training questions)
  for one round, instead of repeated rounds on the same prompts.
- Exclusive-GPU timing of the selected adapter with three repeats, then the
  official DFlash evaluator and the full quality suites.

Selected adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-r1/adapter`.
Records: `results/levers-v1/` (report.md, e0/, reference-dev.json, timing/,
sld-v1-*/, fsd-v1*/, logs/). Status file: `artifacts/levers-v1-status.json`.

## 10. Round 3 (20 October 2026): protocol

This round executes the four recommendations of section 9. All stages run as
chained background jobs through `scripts/run_jobs.py`. Each job records a GPU
snapshot at its start and the evaluation records the GPU tenants at its end.

### 10.1 Exclusive-GPU timing of the selected adapter

The GPU had no other tenant at 09:42 UTC. The paired timing of section 8 was
repeated with three timed speculative repeats per prompt instead of two:
reference pass, then the merged `sld-v1-r1` adapter, 48 development prompts,
512-token cap. The autoregressive control ratio (adapted/reference AR tokens
per second) must stay near 1.0 for the two passes to be comparable.
Records: `results/levers-v1/timing-exclusive/`. Bootstrap intervals:
`scripts/analyze_paired.py`.

### 10.2 Preference objective and LoRA scope

`scripts/train_sld.py` has a second objective, `pref`. For each selected
trajectory the original target (adapters disabled) is run once over the
trajectory. A response position deviates when the original argmax, the
rejected token, differs from the trajectory token, the chosen token. In round-1
data 5-6% of positions deviate, with a mean gap of 1.6-2.2 nats. The loss is:

    on deviating positions:  -log sigmoid(beta * [(log p(c) - log p_ref(c)) - (log p(r) - log p_ref(r))])
    on all other positions:  KL(p_ref || p) over the full vocabulary
    plus the dual-controlled KL on 196 general anchors, as before

The first term is token-level direct preference optimization with beta 1. It
stops pushing once the chosen token is preferred by a margin, so large gaps
are not fitted at any cost. The second term keeps the model in place on the
95% of positions that need no change; supervised cross-entropy sharpens them
instead. `levers_train.pref_loss_chunked` computes both per chunk of 128
positions and recomputes the chunk in the backward pass; two CPU tests check
the value against an unchunked computation and the zero-adapter limit
(preference loss log 2, anchor 0).

Scopes: `narrow` (layers 34/35, feature-invariant), `mid` (layers 26-35,
`o_proj`/`down_proj`, rank 16; changes only tap 33), `attn` (q/k/v/o in all
36 layers; not run in this round), `wide` (section 7, diverged or drifted).

| Run | Objective | Scope | Data | Steps |
|---|---|---|---|---:|
| sld-v1-pref-narrow | pref | layers 34/35 | round-1 selection (271) | 101 |
| sld-v1-pref-mid | pref | layers 26-35 | round-1 selection (271) | 101 |
| sld-v1-sft-mid | sft | layers 26-35 | round-1 selection (271) | 101 |

`sld-v1-r1` (sft, narrow) is the control. LR 1e-4, 3 epochs, accumulation 8,
dual KL budget 0.002 with multiplier cap 30. Each run gets the 48-prompt
paired evaluation of section 3 (E3).

### 10.3 Official DFlash evaluator on this machine

The stored baseline (`results/dflash-baseline`) was recorded under another
account's paths, so the official evaluator runs again here: original target to
`results/dflash-baseline-vipen-3090`, then the merged `sld-v1-r1` adapter to
`results/dflash-levers-sld-v1-r1` with the same 32 prompts per dataset and
512-token cap, then `scripts/compare_dflash_runs.py`. The adapter scope check in
`scripts/run_dflash_baseline.py` now reads the adapter's own configuration
instead of assuming layers 34/35.

### 10.4 Fresh prompt pools for one round

`scripts/prepare_fresh_pools.py` downloaded two training pools into
`data/target-drift/fresh-pools/`:

| Pool | Source | Rows | Kept | Rule |
|---|---|---:|---:|---|
| math-train | EleutherAI/hendrycks_math, train, 7 subjects, revision 21a5633 | 7,500 | 4,825 | the reference answer is a plain number, so the existing numeric checker applies; prompt <= 400 tokens |
| mbpp-full-train | google-research-datasets/mbpp, full, train (task ids 601-974) | 374 | 254 | task id not reachable through any sanitized row used by an earlier run |

MATH problems with symbolic answers (2,609) are excluded because
`mdpd_checks.math_answer` verifies plain numbers only. No benchmark test or
validation example is used: MATH-500 is drawn from the MATH test split, and
sanitized MBPP test task ids (11-510) are outside the full train split.

Collection `sld-v1-collect-fresh`: 600 unused GSM8K training questions, 400
MATH problems, 254 MBPP tasks (1,254 prompts, none used before by any run),
original target, greedy plus relaxed verification at delta 1, 2, 4, 6, 8,
same selection rule as round 1. The training round that follows uses the
round-1 selection plus this collection, with the objective and scope that
section 10.2 selects.

### 10.1 Result: the timing could not be made exclusive

The GPU was idle when the reference pass started at 09:42 UTC. Another user's
jobs started on the GPU at about 10:00 UTC, during the reference pass, and
ran through the adapted pass (10:07-10:30 UTC; 2.4-3.3 GiB each, high
utilization). The host CPUs were also saturated by other users' training
processes for the whole run. The per-prompt autoregressive control ratio
ranges from 0.57 to 1.68 across the 48 prompts, so the two passes did not see
matched conditions, and the absolute throughput is lower than in the shared
run of section 8 (reference 82.6 against 98.0 speculative tokens per second).

| Domain | Tokens/round ratio | Spec speed ratio (95% bootstrap) | AR control ratio (95%) | Correct ref -> adapted |
|---|---:|---:|---:|---:|
| math | 1.036 | 1.038 (0.86-1.26) | 0.956 (0.85-1.07) | 14 -> 15 /16 |
| code | 1.110 | 0.963 (0.86-1.10) | 0.903 (0.81-1.02) | 8 -> 9 /16 |
| general | 0.992 | 1.072 (0.89-1.34) | 1.047 (0.90-1.29) | - |
| all | 1.056 | 1.033 (0.93-1.16) | 0.968 (0.90-1.04) | 22 -> 24 /32 |

What this run establishes: the acceptance gain and the correctness counts are
reproduced exactly for the third time (they do not depend on contention). What
it does not establish: a wall-clock speedup. The speed ratios of this run are
not evidence either way. Records: `results/levers-v1/timing-exclusive/`
(`analysis.json` holds the bootstrap intervals). A clean timing needs a window
with no other GPU tenant and an idle host, which this machine did not offer on
20 October; the official evaluator run of section 10.3 reports acceptance
lengths that are contention-independent, and its speedups are provisional for
the same reason.

### 10.2 Results: preference objective and scope (paired, 48 held-out prompts)

All runs: round-1 data (271 trajectories), 101 steps, LR 1e-4, merged BF16
evaluation against the original target, 512-token cap. Replay is the drafter's
prediction of the unchanged original trajectories under the adapted features
(1.000 means exact feature invariance).

| Run | Objective | Scope | All (95% bootstrap) | Code | Math | General | Replay | Correct ref -> adapted | Regressions | Drift mean KL | Training-trajectory KL at end |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sld-v1-r1 (control) | sft | 34/35 | 1.056 (1.02-1.11) | 1.110 | 1.036 | 0.992 | 1.000 | 22 -> 24 /32 | 0 | 0.0029 | - |
| sld-v1-pref-narrow | pref | 34/35 | 1.055 (1.02-1.10) | 1.084 | 1.031 | 1.047 | 1.000 | 22 -> 24 /32 | 0 | 0.0045 | 0.007 |
| sld-v1-pref-mid | pref | 26-35 | 1.066 (1.02-1.12) | 1.124 | 1.051 | 0.986 | 1.011 | 22 -> 22 /32 | 0 | 0.0035 | 0.034 |
| sld-v1-sft-mid | sft | 26-35 | 1.028 (1.00-1.06) | 1.044 | 1.014 | 1.024 | 1.004 | 22 -> 24 /32 | 0 | 0.0030 | - |

Training dynamics of the preference runs (mean over the deviating positions of
each batch): the preference margin rose to 0.6 nats (narrow) and 1.1 nats
(mid) against required gaps of 1.6-2.2 nats, and the share of deviating
positions flipped to the chosen token stayed at 7-25%. The anchor KL on the
non-deviating positions of the training trajectories rose to 0.007 (narrow)
and 0.034 (mid) at weight 1.0, so the preference term moved the model more
than the anchor held it, while the held-out drift stayed below the INT8
reference. With the mid scope the general anchor's dual multiplier fell to its
floor, which shows the general-language distribution was not the part that
moved.

The 18-prompt development check inside training (384-token cap) ranked the
runs as sft-mid 5.81 > pref-mid 5.74 > sft-narrow 5.67 > pref-narrow 5.64
tokens per round against 5.30; the paired evaluation ranks them pref-mid >
sft-narrow = pref-narrow > sft-mid. The development check is not a selection
signal at this effect size; only the paired evaluation is.

Reading. On the narrow scope the preference objective gives the same total
gain as supervised cross-entropy with the same correctness and about 1.5 times
the drift: parity. The mid scope adds a small amount (1.066 against 1.056) and
the first replay gain of the SLD family (tap 33 now moves: 1.011), but loses
the two correctness improvements of the control. The intervals of all three
runs overlap. Neither the objective nor the scope is the lever that doubles
the gain; both runs fit the deviating decisions only partially after 101
steps, which points to the amount of data and the number of updates as the
next variable (section 10.4). The fresh-data round trains two recipes, sft on
layers 34/35 (the control recipe, best correctness and lowest drift) and pref
on layers 26-35 (highest point estimate), and selects by the paired rule: no
correctness regression, drift below the INT8 reference, then the highest
tokens per round.

### 10.5 Speed evaluations: deferred to an exclusive window

Decision (user, 20 October, 12:20 UTC): all wall-clock speed evaluations are
run again when no other user occupies the GPU. The official evaluator runs of
section 10.3 that were in progress continue, because their acceptance lengths
and output-equivalence counts on the five benchmark sets do not depend on
contention; their speedups are provisional. The overnight chain no longer
contains timing jobs.

Protocol for the clean run, `results/levers-v1/jobs-speed-exclusive.json`,
launched by `results/levers-v1/launch-speed-exclusive.sh`:

1. The runner's exclusive mode (`scripts/run_jobs.py --exclusive`) starts a
   job only after three consecutive polls (30 s apart) with no other GPU
   compute process, GPU utilization at most 5%, at most 1.5 GiB used, and a
   one-minute host load average at most 4. The host gate matters because the
   batch-1 decode loops are host-bound.
2. During each job a watcher polls every 10 s and records any other tenant
   that appears; the job's end event then carries `contaminated: true` with the
   tenant list and the time. A contaminated speed job is repeated, not reported.
3. Jobs: paired timing of the original target, of the selected adapter and of
   `sld-v1-r1` (three repeats each, 48 development prompts, AR control ratio);
   the official DFlash evaluator for the original target and the selected
   adapter (32 prompts per dataset, 512-token cap) with the comparison; the
   bootstrap analysis.

The chain is armed behind the overnight chain and waits up to 48 hours for
the gate to open; it can also be started by hand with the launcher.

### 10.3 Result: the development-set gain does not transfer to the benchmark sets

The official evaluator ran on this machine for the original target and for the
merged `sld-v1-r1` adapter (32 prompts per dataset, 512-token cap, another
tenant present, so speedups are provisional). The baseline reproduces the
stored baseline exactly: the same acceptance lengths to three decimals and the
same output-equivalence counts on all five sets.

| Dataset | Prompt format | Acceptance length original -> adapted | Ratio (95% paired bootstrap) | Prompts up / down | Output tokens original -> adapted |
|---|---|---:|---:|---:|---:|
| GSM8K test | same as training (`\boxed{}` instruction) | 6.286 -> 6.312 | 1.004 (0.980-1.027) | 13 / 16 | 9,338 -> 8,944 |
| MATH-500 | same instruction | 7.861 -> 7.827 | 0.996 (0.964-1.029) | 11 / 16 | 15,003 -> 14,868 |
| HumanEval | completion of a signature | 6.799 -> 6.828 | 1.004 (0.978-1.032) | 14 / 13 | 12,666 -> 12,779 |
| MBPP test | official template (task text plus tests) | 5.778 -> 5.718 | 0.990 (0.961-1.017) | 15 / 12 | 9,026 -> 9,165 |
| MT-Bench (38 matched turns) | chat | 4.366 -> 4.387 | 1.005 (0.988-1.020) | 13 / 7 | 19,102 -> 19,016 |

On 160 benchmark prompts the adapted target accepts the same number of draft
tokens per block as the original. The 1.056 ratio on the 48 development
prompts (interval 1.02-1.11) is therefore not a general property of the
adapter. Two facts narrow the cause:

1. GSM8K test uses the exact training template, and its ratio is 1.004. The
   development math ratio was 1.036 with an interval that includes 1.0. The
   true math effect is small, about 1.00-1.03, and the development number was
   at the top of its interval.
2. The development code gain (1.110, interval 1.02-1.21) was measured on 16
   MBPP training-split tasks in the project's own prompt format (task text
   plus the function interface). On MBPP test in the official format and on
   HumanEval it is absent. Either the gain is bound to the prompt format the
   adapter was trained on, or 16 prompts overstated it. Both are testable.

Consequences for the remaining round. Selection on the 48 development prompts
alone is not enough. The fresh-data round adds (a) training trajectories for
MBPP tasks in the official MBPP template, so the code data covers both
formats, and (b) a second development group in the official formats that is
not used for training: unused MBPP sanitized validation tasks in the official
template and unused numeric MATH training problems, evaluated in the same
paired protocol. The official evaluator's acceptance lengths remain the final
transfer measurement for the selected adapter; its speedups wait for the
exclusive window (section 10.5).

### 10.6 Round-3 final chain, revised after the transfer result

`scripts/prepare_official_format.py` adds two files under
`data/target-drift/fresh-pools/`:

- `mbpp-full-train-official.jsonl`: the same 254 unused MBPP training tasks in
  the official bare format (task text only). Because the bare prompt does not
  name the function the tests call, `mdpd_checks.check_answer` now binds the
  single undefined test name to the model's first defined function before the
  isolated tests run (`alias_function`); 30 of 30 renamed reference solutions
  pass this check and a wrong solution fails it.
- `dev-official.jsonl`: 32 MBPP sanitized validation tasks (ids 511-600,
  unused by any run) in the bare format, group `code-official`, and 16 numeric
  MATH training problems the fresh collection did not draw, group
  `math-extra`. The collector excludes these ids from every future pool.

The paired evaluator takes `--extra-dev`, so every paired evaluation of the
final chain runs on 96 prompts: the 48 original development prompts plus the
48 official-format prompts, each group reported separately. Chain, in order:
official-format collection; a new reference pass on the 96 prompts; training
of `sld-v1-fresh-sft-narrow` and `sld-v1-fresh-pref-mid` on round-1 plus
fresh plus official-format selections; their 96-prompt evaluations; the same
96-prompt evaluation of `sld-v1-r1` and `sld-v1-pref-mid` so the selection
compares like with like; the selection rule of `scripts/select_final.py`;
the full quality suites (original target and selected merged adapter). The
exclusive speed chain (section 10.5) follows when the GPU is free.

### 10.4 Result: fresh collection (original target, 1,254 prompts, 13:17-18:18 UTC)

| Source | Prompts | Greedy correct | Drafter-led selected | Greedy wrong, fixed by a candidate | No correct candidate | Usable trajectories | Greedy tok/round | Selected tok/round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K train (fresh) | 600 | 531 (88%) | 507 | 26 | 43 | 557 | 6.47 | 8.15 |
| MATH train, numeric answers | 400 | 177 (44%) | 165 | 35 | 188 | 212 | 7.77 | 8.72 |
| MBPP full train, interface format | 254 | 144 (57%) | 93 | 19 | 91 | 163 | 5.97 | 6.72 |
| total | 1,254 | 852 | 765 | 80 | 322 | 932 | | |

The data lever holds on every fresh source: where a correct trajectory exists,
a drafter-led one with at least 0.5 more tokens per round exists for most
prompts (GSM8K 95%, MATH 93%, MBPP 65% of the correct ones). MATH problems are
harder for the non-thinking target (44% correct under the 512-token cap) and
start from a higher acceptance (7.77), so they add fewer and smaller gains
than GSM8K. With round 1 (271) and the official-format MBPP collection that
follows, the final round trains on about 1,200-1,350 trajectories, 4-5 times
round 1. Records: `results/levers-v1/sld-v1-collect-fresh/`.

### 10.7 Stopped on 21 October (user request); how to resume

All runners were stopped cleanly at the user's request. State at the stop:
the official-format MBPP collection had 241 of 254 prompts (the collector
resumes by prompt id); the 96-prompt reference pass, the two fresh-data
trainings, the like-for-like re-evaluations, the selection, the quality suites
and the exclusive speed chain had not started. `artifacts/levers-v1-status.json`
reads `stopped-by-user`.

To resume everything in order: `bash results/levers-v1/resume.sh`. Completed
jobs are skipped by their done markers. To run only the clean speed
evaluations (after a selection exists): `bash results/levers-v1/resume.sh speed-only`.
