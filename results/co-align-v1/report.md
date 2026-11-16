# co-align-v1: report (26 to 27 October 2026)

Status at 27 October 2026, 05:25 UTC (10:55 IST). The experiment is
complete. The plan is in
[docs/co-align-v1-plan-2026-10-25.md](../../docs/co-align-v1-plan-2026-10-25.md).

## 1. Result

1. A drafter trained with the AUF loss increases the acceptance length by
   4.2% on the official evaluator. Two seeds give the same result.
2. The target model does not add a gain that we can measure. Its share is
   within noise in stage 2, stage 3 and stage 4.
3. The stop rule (plan 5.3) applies. The experiment stops after stage 4.
4. Pre-registered outcome (plan 5.4): the target is not the lever, also with a
   moving drafter. The drafter share is +4.2%. This is less than the +5% that
   the outcome text names.
5. The adapted targets keep the drift budget. They miss the correctness gate
   by one answer (42 of 80 correct, reference 43 of 80, 2 regressions).
6. All numbers are acceptance length (tokens per round). This report gives no
   speed result. The GPU on praj is not the GPU of the speed baseline.

## 2. Setup

| Item | Value |
|---|---|
| Target | Qwen3-4B, BF16 |
| Drafter | Qwen3-4B-DFlash-b16, block 16, 537 M parameters |
| Verification | Strict greedy, block 16 |
| GPU | NVIDIA RTX PRO 6000 Blackwell (96 GB), Slurm job 703 on praj |
| Software on praj | `specrnn` env, plus transformers 4.57.6, peft 0.18.1 in `flowdrift/pylibs` |
| Official evaluator | z-lab DFlash, 5 sets x 32 prompts, 512-token cap, temperature 0 |
| Statistic | Pooled tokens per round, ratio of two runs, paired bootstrap over prompts (2,000 resamples, MT-Bench conversations stay whole) |
| Comparison script | `scripts/compare_acceptance.py` |

Compare acceptance length only between runs on the same GPU. GPU numerics
change the greedy outputs. For this reason, all runs below use one baseline
on praj: (a) = original target + pinned drafter, 5.035 tokens per round.

### 2.1 Stage 0 data

8,491 prompts with original-target greedy rollouts
(`data/target-drift/co-align-v1/`). 1,995 rollouts come from earlier runs.
The rollout rate on praj was about 0.8 s per prompt.

| Source | Prompts |
|---|---|
| alpaca | 996 |
| code-alpaca | 1,000 |
| gsm8k | 3,000 |
| math-train | 1,500 |
| MDPD r03 | 500 |
| levers-v1 collect (fresh) | 1,254 |
| levers-v1 collect (official) | 241 |

MBPP overlap check: of the 32 official MBPP prompts, 0 are exact copies of a
training prompt. One is a near copy (#29). Overlap does not explain the MBPP
gain.

## 3. Drafter (stage 1 and variants)

Every drafter trains 6,280 steps (3 epochs) with LoRA r64 on all projections
plus a trainable `fc`. Each run takes about 28 minutes and peaks at 10.7 GiB.

| Run | Change | Pooled ratio vs (a) | 95% CI | Train block loss (first → last 300 steps) |
|---|---|---|---|---|
| drafter-1 | decay loss, LR 1e-4 | x1.017 | 1.011 – 1.024 | 1.565 → 1.395 |
| drafter-lr | decay loss, LR 5e-4 | x0.988 | 0.980 – 0.998 | 1.600 → 1.301 |
| drafter-full | all weights, FP32 master copies, LR 2e-5 | x1.018 | 1.011 – 1.025 | 1.589 → 1.328 |
| **drafter-auf** | AUF loss, LR 1e-4, seed 17 | **x1.042** | 1.035 – 1.051 | 0.531 → 0.465 |
| drafter-auf-s2 | as drafter-auf, seed 18 | x1.041 | 1.034 – 1.049 | 0.531 → 0.466 |
| drafter-auf-cont (b′) | drafter-auf + 6,280 more steps, original target | x1.043 (x1.001 vs drafter-auf, CI 0.997 – 1.005) | | 0.444 → 0.448 |

AUF loss values are not comparable with decay loss values.

Per set, drafter-auf vs (a):

| GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench |
|---|---|---|---|---|
| 6.021 → 6.607 (x1.097) | 7.418 → 7.772 (x1.048) | 6.540 → 6.715 (x1.027) | 5.506 → 5.769 (x1.048) | 3.309 → 3.412 (x1.031) |

Findings:

- The stage-1 gate (plan 5.1) failed for drafter-1. It passed for
  drafter-auf. Every set is above 0.99.
- The second seed agrees within 0.1%. Selecting the best of three variants
  did not inflate the result.
- More training does not help. The drafter-auf-cont control gives x1.001.
- drafter-lr has the lowest training loss and the worst benchmark result.
  It overfits the training distribution.
- On the original target, every drafter gives the same greedy output.
  71 of 192 turns match plain autoregressive decoding for every drafter.
  This confirms that the drafter does not change the output.

## 4. Target (stages 2 to 4)

Target LoRA: layers 0 to 33, `o_proj` and `down_proj`, r16, LR 2e-5,
400 steps, fixed KL multiplier 30. The loss goes through the frozen drafter.
Each run takes about 6 minutes and peaks at 9.8 GiB.

| Stage | Target | Drafter | Pooled tokens/round |
|---|---|---|---|
| (a) | original | pinned | 5.035 |
| (b) | original | drafter-auf | 5.250 |
| (b′) | original | drafter-auf-cont | 5.253 |
| 2 | target-2 | drafter-auf | 5.292 |
| 3 (c) | target-2 | drafter-3 (drafter-auf retrained on target-2 features) | 5.319 |
| 4, target step | target-4 (from target-2, through drafter-3) | drafter-3 | 5.247 |
| 4, full | target-4 | drafter-5 (drafter-3 retrained on target-4 features) | 5.271 |

### 4.1 Target share (gate 5.2: gain only if ≥ 1.02 and CI excludes 1.00)

| Comparison | Ratio | 95% CI | Gain? |
|---|---|---|---|
| Stage 2 vs (b) | x1.008 | 0.993 – 1.025 | no |
| Stage 3 (c) vs (b), as pre-registered | x1.013 | 0.997 – 1.031 | no |
| Stage 3 (c) vs (b′), training-matched control | x1.012 | 0.996 – 1.031 | no |
| Stage 3 vs stage 2 (drafter re-adapts) | x1.005 | 1.000 – 1.010 | – |
| Stage 4 target step vs stage 3 | x0.987 | 0.968 – 1.004 | no |
| Stage 4 full vs stage 3 | x0.991 | 0.973 – 1.008 | no |
| Stage 4 full vs (b′) | x1.003 | 0.989 – 1.018 | no |
| Stage 3 vs (a), best pair | x1.056 | 1.041 – 1.074 | – |
| Stage 4 full vs (a) | x1.047 | 1.031 – 1.063 | – |

Drafter-3 trains twice as long as drafter-auf. For this reason, (c) − (b)
mixes the target effect with more drafter training. The control (b′) removes
that confound. The control changes the result by less than 0.1%.

Per set, stage 3 vs (b′):

| GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench |
|---|---|---|---|---|
| x1.004 | x1.003 | x1.021 | x1.013 | x1.022 |

### 4.2 Paired evaluation (96 development prompts)

The reference is the original target with the same drafter. Greedy reference
outputs are the same for drafter-auf and drafter-3 (96 of 96).

| Item | Stage 2 (target-2, drafter-auf) | Stage 4 (target-4, drafter-3) |
|---|---|---|
| Decode tokens/round, adapted vs reference | 6.231 vs 6.145 (x1.014) | 6.081 vs 6.142 (x0.990) |
| Replay of the reference text | 6.203 vs 6.257 (x0.991) | 6.146 vs 6.190 (x0.993) |
| Outputs identical to the reference | 24 of 96 | 20 of 96 |
| Mean common prefix | 0.555 | 0.446 |
| Mean KL on drift contexts (budget 0.0057) | 0.00224 | 0.00505 |
| Tail KL | 0.0142 | 0.0325 |
| Argmax flips (budget 2.8%) | 1.62% | 2.36% |

Drift is measured from the original target. Target-4 starts from target-2, so
its drift is cumulative. Stage 4 uses 89% of the KL budget.

Replay is below 1.00 at both stages. The adapted features do not make the
reference text easier to draft. The small decode gain at stage 2 comes from
changed text, not from more readable features (plan 5.4, first outcome).

### 4.3 Correctness

Code rows were scored on this machine in the bwrap sandbox
(`scripts/rescore_code.py`, output `code-rescore.json`). praj has no
sandbox, so praj did not run model code. Math rows use the numeric
final-answer check. General rows have no check.

| Group | Reference | Stage 2 | Stage 4 |
|---|---|---|---|
| math (16) | 10 | 10 | 10 |
| math-extra (16) | 8 | 7 | 7 |
| code (16) | 6 | 7 | 7 |
| code-official (32) | 19 | 18 | 18 |
| **Total (80)** | **43** | **42** | **42** |
| Regressions | | 2 | 2 |
| Improvements | | 1 | 1 |

Each stage has one math regression, on a different prompt
(stage 2: `dev-math:train:number_theory:846`; stage 4:
`dev-math:train:geometry:125`). Both stages have the same code regression
(`mbpp-official:validation:586`) and the same code improvement
(`mbpp:train:63`).
Gate 5.2 asks for correct count ≥ reference and at most 1 regression.
Both adapters miss this gate by one answer. With 80 checked prompts, a
difference of one answer is not a measured quality loss. By the
pre-registered rule, it is still a fail.

Code test failures in the sandbox are real failures: 13 assertion errors,
3 syntax errors and 2 type errors in the reference outputs. No failure comes
from the sandbox.

### 4.4 Development-best checkpoints (added 27 October, 05:25 UTC / 10:55 IST)

The plan (3.4) selects the target checkpoint with the best development
decode score. That is step 200 for target-2 and step 100 for target-4. The
first evaluation used step 400 (see 5, item 1). This section gives the
official result for the plan's checkpoints. Same GPU, same 160 prompts.

| Comparison | Ratio | 95% CI |
|---|---|---|
| target-2 step 200 + drafter-auf vs (b) | x1.001 | 0.988 – 1.013 |
| target-2 step 200 vs step 400 (both with drafter-auf) | x0.993 | 0.979 – 1.006 |
| target-4 step 100 + drafter-3 vs stage 3 | x0.987 | 0.972 – 1.001 |
| target-4 step 100 vs step 400 (both with drafter-3) | x1.000 | 0.985 – 1.018 |
| target-4 step 100 + drafter-3 vs (b′) | x0.999 | 0.980 – 1.019 |
| target-2 step 200 + drafter-auf vs (a) | x1.043 | 1.030 – 1.057 |
| target-4 step 100 + drafter-3 vs (a) | x1.042 | 1.023 – 1.061 |

Pooled tokens per round: 5.253 for target-2 step 200, 5.248 for target-4
step 100.

Findings:

- The plan's checkpoints do not change the result. The target share is
  within noise at every checkpoint.
- The development gains (+0.8% at target-2 step 200, +3.5% at target-4
  step 100, 18 prompts) do not transfer to the official sets. They were noise.
- Drift and correctness were not measured for these two checkpoints. They do
  not show a gain, so gate 5.2 does not need them.

## 5. Deviations from the plan

1. **Checkpoint choice.** The plan (3.4) selects the best development
   checkpoint with training KL ≤ 0.004. We evaluated the final checkpoint
   (step 400) for both target runs. The rule selects step 200 for target-2
   (development decode 5.987 vs 5.939 at step 0) and step 100 for target-4
   (6.063 vs 5.857 at step 0, KL 0.0004). The development set has 18 prompts.
   Section 4.4 gives the official result for these checkpoints. It does not
   change the conclusion.
2. **Baseline (a).** The plan uses the 3090 baseline. We used a new baseline
   on praj, because acceptance length changes with the GPU.
3. **Comparison script.** `compare_dflash_runs.py` compares speed and needs
   an adapter. We used the new `compare_acceptance.py`.
4. **Full fine-tune.** The plan names 8-bit AdamW. We used AdamW with FP32
   master copies of the BF16 weights.
5. **Extra runs.** The control (b′) and the second AUF seed are not in the
   plan. We added them to remove a confound and to test the winner selection.
6. **Code tests on praj.** praj has no bwrap. The evaluations on praj skipped
   code tests (`TD_SKIP_CODE_TESTS=1`). This report rescored them locally.

The plan's KL restart rules (3.4) did not trigger. For target-2, KL went
above 0.001 before step 100. Neither run had 20 consecutive steps above
0.002.

## 6. What is established and what is not

Established:

- Drafter-side training with the AUF loss gives +4.2% acceptance length on
  the official sets, on one GPU, with two seeds.
- Under a drift budget of 0.0057, a target LoRA through the drafter does not
  give a measurable gain on top of a trained drafter. This is true at the
  final checkpoints and at the development-best checkpoints.

Not established:

- Wall-clock speed. No speed run used an exclusive window on the speed
  baseline GPU.
- Any result for thinking mode, sampling, or a different block size.

## 7. Timeline

Times in UTC, with IST (UTC + 5:30) in brackets.

| Time | Event |
|---|---|
| 26 Oct 13:16-15:02 (18:46-20:32) | Stage 0 prompts and rollouts |
| 26 Oct 15:08-16:10 (20:38-21:40) | drafter-1 trained and evaluated, baseline (a) run on praj; gate 5.1 failed |
| 26 Oct 16:36-18:46 (22:06-00:16) | drafter-auf, drafter-lr, drafter-full trained and evaluated |
| 26 Oct 19:14-20:08 (00:44-01:38) | Stage 2: target-2, reference pass, paired, official |
| 26 Oct 20:31-21:18 (02:01-02:48) | Stage 3: drafter-3 and official |
| 26 Oct 21:18-22:45 (02:48-04:15) | Control b′ and AUF seed 18 |
| 26 Oct 22:45-27 Oct 00:19 (04:15-05:49) | Stage 4: target-4, reference, paired, official, drafter-5, official |
| 27 Oct 04:40 (10:10) | Code rescored locally; report written |
| 27 Oct 04:50-05:21 (10:20-10:51) | Official evaluator on target-2 step 200 and target-4 step 100 |

Total GPU time on job 703: about 10.5 hours.

## 8. Artifacts

On praj under `/data/group_ravi/users/pratyush.jena/misc/flowdrift/`, and
copied here for the results:

| Path | Content |
|---|---|
| `results/co-align-v1/compare-*.json`, `*-acceptance.json`, `target-2-*.json` | Official-evaluator comparisons |
| `results/co-align-v1/paired-target-{2,4}.json`, `reference-dev-{auf,d3}.json` | Paired evaluations and reference passes |
| `results/co-align-v1/code-rescore.json` | Local sandbox scores for the code rows |
| `results/co-align-v1/<run>/` | Training logs and development evaluations |
| `results/dflash-co-align-*/`, `results/dflash-baseline-praj/` | Official-evaluator runs (praj only) |
| `models/target-drift/co-align-v1/<run>/checkpoint-*` | Drafters and adapters (praj only) |
| `logs/chain-*.log`, `logs/night-*.log` | Job logs (praj only) |
