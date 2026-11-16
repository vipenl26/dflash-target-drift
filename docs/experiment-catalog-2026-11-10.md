# Target Drift: catalog of all experiments, 10 to 29 October 2026

Written on 10 November 2026 (09:20 UTC / 14:50 IST). This catalog lists every experiment of
the project in the order it was run. It takes its numbers from the result files
(JSON, CSV, TSV) where they exist, and from the narrative reports where they
do not. Each entry names the files that hold the evidence. The catalog does not
replace the detailed reports. It is the index to them.

Project: make speculative decoding with the frozen block drafter
z-lab/Qwen3-4B-DFlash-b16 faster for the target Qwen/Qwen3-4B. The first eight
lines change the target (LoRA or full fine-tune). Line 10 trains the drafter.
Line 11 relaxes the verifier. Line 12 combines the two levers that worked.

## Contents

1. How to read an entry
2. Common setup, baselines and gates
3. The math: what a gain needs
4. Line 1: margin + KL LoRA pilot and 256-step continuation (10 to 12 Oct)
5. Line 2: prefix loss with constrained drift (12 Oct)
6. Line 3: minimum-drift prefix distillation, MDPD (17 Oct)
7. Line 4: checked-token CE, CTCE-v1 and CTCE-Lite (18 to 19 Oct, plan only)
8. Line 5: levers-v1, sequence-level and feature-side drift (19 to 22 Oct)
9. Line 6: simple drift, block replay and flip-and-protect (22 to 25 Oct)
10. Line 7: co-align-v1, drafter and target trained in turns (26 to 27 Oct)
11. Line 8: vd-v1, verifier drift (27 to 29 Oct)
12. Line 9: overnight batch (28 to 29 Oct)
13. Line 10: quick 3090 check of the stack (29 Oct)
14. Summary table
15. What is established and what is not
16. Known inconsistencies in the record
17. Ideas not run
18. File index

## 1. How to read an entry

Each entry has these fields.

- **Dates.** As written in the source. Times are UTC with IST (UTC + 5:30) in
  brackets.
- **Hardware.** Local RTX 3090 (24 GB, shared with other users) or praj
  (RTX PRO 6000 Blackwell, 96 GB, Slurm job 703). "Exclusive" means no other
  GPU process ran during a timed call. Only exclusive timings are speed results.
- **Question.** What the run was to decide.
- **Method.** What was trained, with which data, loss and scope.
- **Evaluation.** Metric, prompt count, cap and protocol.
- **Result.** The key numbers. Intervals are 95 percent paired bootstrap over
  prompts unless the entry says otherwise. "Confirmed" means the number was read
  in a result file during this catalog's preparation; other numbers come from
  the report text.
- **Verdict.** Pass or fail against the gate that was set before the run.
- **Files.** Where the evidence is.

Metrics:

- **Tokens per round** (acceptance length): committed tokens per target
  verification pass. Includes the target's own token. Higher is better.
- **Rounds**: number of verification passes for a full output. Lower is better.
  Rounds fall if the text gets shorter, so the length ratio is given with it.
- **Throughput**: output tokens per second over a whole set, timed in an
  exclusive window.
- **Drift**: mean forward KL from the original target, teacher-forced, in nats
  per token. The gate is 0.0057 (INT8 quantization reference).
- **Block replay**: re-verify the original decode's blocks with the adapted
  target. Paired, with about plus or minus 0.4 percent resolution on 10,218
  benchmark blocks. Valid only for adapters in layers 34 and 35 (the drafts do
  not change).

## 2. Common setup, baselines and gates

Models: target Qwen/Qwen3-4B (revision 1cfa9a7), BF16, greedy, thinking off.
Drafter z-lab/Qwen3-4B-DFlash-b16 (revision b74e3a3), block 16 (1 known
token, 15 drafted), reads target hidden states at layers 1, 9, 17, 25 and 33.
Official evaluator: vendored DFlash repository at commit 94e4abc, 5 sets
(GSM8K, MATH-500, HumanEval, MBPP, MT-Bench), 32 prompts per set.

Baseline, official evaluator, local 3090, 512-token cap (confirmed in
results/dflash-baseline-vipen-3090/summary.json):

| Set | Tokens per round | Decode speedup over plain target |
|---|---:|---:|
| GSM8K | 6.286 | 4.68 |
| MATH-500 | 7.861 | 5.69 |
| HumanEval | 6.799 | 4.93 |
| MBPP | 5.778 | 4.22 |
| MT-Bench | 4.184 | 2.48 |

Pooled strict tokens per round in other protocols: 5.035 (praj, 5 sets, cap
512), 6.818 (praj, 4 graded sets, 2,240 prompts, cap 2048), 5.431 (block
replay cache, first turns). Quote the protocol with the number.

Full-set accuracy of strict DFlash (praj, cap 2048): GSM8K 91.6, MATH-500
81.4, HumanEval 86.6, MBPP 63.4, pooled 85.7 percent of 2,240 prompts.

Gates used from 19 October on:

- Drift at most 0.0057 nats per token (INT8 reference, measured 0.005707 on
  64 contexts, 9,242 tokens). Training budget for anchored objectives 0.002.
  Before 19 October the budget was 0.0005, which is 11 times tighter than INT8.
- No correctness regression on the paired development prompts; correct count
  at least the reference.
- Full quality suites within 1 point of the original (never reached, because no
  adapter passed the first two gates).
- Speed: timed only in an exclusive window (user decision, 20 October 12:20 UTC,
  17:50 IST). A contaminated timing is repeated, not reported.

Shared-GPU rule on the 3090: a job starts only when enough memory is free; a
watchdog stops the project's own job when memory runs out next to another
tenant; other users' jobs are never stopped.

## 3. The math: what a gain needs

From docs/simple-drift-design-2026-10-24.md sections 1 to 4.

- The rejection probability per draft position (hazard h) is almost flat along
  the block: about 0.15 on GSM8K, 0.11 on MATH-500, 0.17 on MBPP, 0.30 on
  MT-Bench. Tokens per round tau = 1 + (1 - h)(1 - (1 - h)^15) / h.
- One round costs about 1.35 plain decoding steps, so the speed ratio is about
  the tau ratio.
- A 10 percent gain needs 12 percent of rejections removed. A 25 percent gain
  needs 27 percent.
- Of 74,869 drafter-target mismatches in the benchmark cache, 6.3 percent are
  within 1 nat, 11.3 percent within 2 nats, 19.6 percent within 4 nats. About
  80 percent are clearly wrong. So a drift-safe target-side change that flips
  only near-ties can give at most about +5 to +9 percent tokens per round, even
  at perfect recall.
- The minimum drift cost of the near-tie flips is below the INT8 reference
  (0.0007 nats per token for the 1-nat tier, 0.0028 for the 2-nat tier). The
  drift budget is not the limit.

## 4. Line 1: margin + KL LoRA pilot and 256-step continuation (10 to 12 Oct)

### 4.1 margin-kl-pilot, 32 steps

- **Dates.** Files dated 10 to 11 October 2026 (pilot adapter saved 11 Oct
  17:55 UTC, 23:25 IST). No dates in the report text.
- **Hardware.** RTX 3090. Exclusive or shared: not recorded.
- **Question.** Can a ranking loss on near-miss first rejections, plus a KL
  anchor to the original target, raise acceptance within a 1-point quality
  budget?
- **Method.** LoRA rank 8, alpha 16, on o_proj and down_proj in layers 34 and
  35 (303,104 parameters). Loss: hinge margin 0.1 on near-miss rejections
  (drafter token in the top 5 within 1 logit) plus forward KL with weight 10.
  Data: 96 prompts (32 GSM8K, 32 MBPP, 32 Alpaca), 4,099 first rejections,
  550 near misses, 453 training examples. 32 steps, LR 1e-5.
- **Evaluation.** Near-miss acceptance on 32 held-out examples; drift on 128
  contexts; lm-eval on 32 examples per task.
- **Result** (confirmed in results/pilot/summary.json). Validation acceptance
  0 of 32 before, 1 of 32 after. Drift forward KL 0.0002 nats per token,
  argmax flips 0.35 percent. Quality unchanged on every task except GSM8K
  flexible, +3.12 points, which is one example.
- **Verdict.** No gate defined. The report says the 32-example quality check
  cannot establish the budget and speed was not measured.
- **Files.** docs/loss-discussion.md, results/pilot/, checkpoints/margin-kl-pilot.

### 4.2 margin-kl-continued-256

- **Dates.** Adapter saved 11 Oct 18:05 to 18:08 UTC (23:35 to 23:38 IST);
  speed report 11 Oct 19:10 UTC (12 Oct 00:40 IST).
- **Hardware.** RTX 3090. Exclusive or shared: not recorded.
- **Method.** 256 more steps from the pilot adapter, same loss and data, fresh
  optimizer, seed 43. 288 steps in total.
- **Evaluation.** All 97 held-out near misses; official evaluator, 32 prompts
  per set, cap 512, adapter merged.
- **Result** (confirmed in checkpoints and results/dflash-continued-256/
  comparison.json). Near-miss acceptance 1 of 97 before and after. Tokens per
  round: GSM8K 6.29 to 6.24, MATH-500 7.86 to 7.94, HumanEval 6.80 to 6.69,
  MBPP 5.78 to 5.78, MT-Bench 4.18 to 4.18. Aggregate throughput 146.94 to
  146.58 tokens per second (-0.24 percent, interval 0.979 to 1.016).
- **Verdict.** No clear speed gain. Quality of this checkpoint never measured.
- **Why** (documented later). Near ties are rare because the drafter was
  distilled from this target; the 0.0005 budget was never calibrated; single
  flips do not compound.
- **Files.** results/dflash-continued-256/, research/literature-survey-2026-10-12.md.

## 5. Line 2: prefix loss with constrained drift (12 Oct)

### 5.1 prefix-overnight-20261012-r1, 12,000 steps

- **Dates.** Started 11 Oct 20:29 UTC (12 Oct 01:59 IST); training done 23:42
  UTC (05:12 IST); diagnostics done 12 Oct 00:29 UTC (05:59 IST). Attempt r0
  failed at data preparation ("Insufficient disjoint code prompts: 88/168").
- **Hardware.** RTX 3090. Exclusive or shared: not recorded.
- **Question.** Does a loss that rewards consecutive acceptance, with per-domain
  KL controllers, raise contiguous accepted tokens per block inside a drift
  budget of 0.0005 mean and 0.005 tail?
- **Method.** Same LoRA scope as line 1. Prefix-weighted hinge gates plus a
  first-rejection term, pairwise-KL filter on edits, Lagrangian KL controllers.
  Data: 160 GSM8K, 80 MBPP, 160 Alpaca training prompts; replay buffer up to
  4,000 blocks per domain, refreshed every 256 steps. 12,000 steps, LR 3e-5.
- **Evaluation.** Checkpoint selection on 48 fixed held-out blocks per domain
  (144 blocks), subject to the KL limits. Post-run quality (64 examples per
  task), drift and official evaluator only on the selected checkpoint.
- **Result** (confirmed in checkpoint validation files). Step 0: 3.521
  accepted draft tokens per block, limits met. Step 2,304: 3.556 (+1.0
  percent, five more tokens in 144 blocks), mean KL 0.00071 math, 0.00065 code,
  0.00068 general, all over the 0.0005 limit. Step 12,000: 3.521, limits not
  met. Only step 0 met every limit, so the zero-step adapter was selected. Its
  official-evaluator throughput was 146.94 to 147.12 tokens per second (+0.12
  percent), which compares the original with an unchanged copy of itself.
- **Verdict.** "No trained checkpoint met every measured KL budget." No trained
  checkpoint was evaluated for quality or speed.
- **Why.** The drift monitor stopped only at four times the budget, while
  selection required the budget itself; the acceptance signal was small even
  where drift exceeded the limits.
- **Files.** docs/prefix-loss-design.md, docs/prefix-overnight-results-2026-10-12.md,
  results/prefix-overnight-20261012-r1/, checkpoints/prefix-overnight-20261012-r1/.

## 6. Line 3: minimum-drift prefix distillation, MDPD (17 Oct)

Plan: docs/minimum-drift-plan-2026-10-17.md. Hypothesis: minimum-KL teacher
distributions for selected draft prefixes raise held-out acceptance at matched
drift and quality. Success: higher end-to-end throughput with each task within
1 point and all drift limits met.

### 6.1 mdpd-v1-full-s17-r01 and r02 (stopped before training)

- **Dates.** r01 created 16 Oct 21:57 UTC (17 Oct 03:27 IST); r02 created
  22:08 UTC (03:38 IST).
- **Result.** r01 stopped by protocol correction (MBPP prompts lacked function
  names). r02 reached 21 checked blocks of the 32 required
  ("insufficient-checked-blocks") and made no optimizer step. Zero-step
  validation 4.556 accepted tokens per block on 72 blocks.
- **Files.** results/mdpd-v1-full-s17-r01/, results/mdpd-v1-full-s17-r02/,
  artifacts/mdpd-protocol-correction.json.

### 6.2 mdpd-v1-full-s17-r03

- **Dates.** Created 16 Oct 22:30 UTC (17 Oct 04:00 IST); worker ran 22:32 to
  17 Oct 00:22 UTC (04:02 to 05:52 IST); follow-up checks 08:43 to 09:01 UTC
  (14:13 to 14:31 IST).
- **Hardware.** RTX 3090, GPU idle by nvitop check (effectively exclusive).
- **Method.** Same LoRA scope. Loss: forward KL from a projected teacher (the
  closest distribution in KL that makes the draft token win by margin 0.1) on
  selected edited rows, original-target teachers elsewhere. Edits approved only
  if both continuations pass the task check. Fitting gate first (32-step
  models, hinge vs CE vs projection, LR 1e-5 and 3e-5, 44 blocks), then two
  32-step cycles with fresh rollouts on a 500-prompt pool.
- **Result** (confirmed in results/mdpd-v1-full-s17-r03/final-report.json).
  Fitting gate: projection at LR 3e-5 gained 0.61 accepted tokens per block
  unmerged (0.39 merged); hinge and CE at the same LR gave 0.66 and 0.66
  unmerged, so the projection did not beat the controls. Pilot: fixed
  validation 4.556 to 4.597 (three more tokens in 72 blocks, all code),
  budgets met. Speed on 8 prompts, 3 repeats: 73.30 to 73.75 tokens per second,
  ratio 1.006 (interval 0.986 to 1.016). Drift merged 0.00022 mean. Functional
  math 60 to 61 of 64, code 36 to 36 of 64. Full WinoGrande 55.8 percent both
  ways, 5 regressions, 5 improvements.
- **Verdict.** "No demonstrated useful speed gain. The complete per-task
  quality criterion is not established." Stopped because fresh checked blocks
  fell below 32 per cycle.
- **Files.** docs/mdpd-run-notes-2026-10-17.md, results/mdpd-v1-full-s17-r03/,
  adapter models/target-drift/mdpd-v1-full-s17-r03/cycle-01.

## 7. Line 4: checked-token CE, CTCE-v1 and CTCE-Lite (18 to 19 Oct, plan only)

- **Dates.** docs/ctce-v1-experiment.md dated 18 October, hardware plan revised
  19 October 2026.
- **Status.** Never run. The document says "No CTCE training has been started."
  No result, script or test named ctce exists in the repository. H100s were not
  available; a single-GPU Lite variant was specified but not implemented. The
  19 October pivot to levers-v1 replaced it.
- **Planned method.** Same LoRA scope; loss 0.5 CE on the hard draft label at
  the first reachable rejection + 0.25 KL on unedited block rows + 0.25 KL on
  protected prefixes; LR 3e-5.
- **Files.** docs/ctce-v1-experiment.md, docs/checked-token-ce-h100-coding-instructions.md,
  docs/portability-and-storage.md.

## 8. Line 5: levers-v1, sequence-level and feature-side drift (19 to 22 Oct)

Report: docs/levers-v1-report-2026-10-22.md. Decision log:
docs/drift-levers-plan-2026-10-19.md. Every run on the shared 3090.

LoRA presets: narrow = layers 34 and 35, o_proj and down_proj, rank 16
(606,208 parameters); mid = layers 26 to 35 (3.0 M); wide = all layers, all
linear modules (33.0 M); FSD = layers 0 to 33, o_proj and down_proj, rank 16
(10.3 M).

Development sets: 48 prompts (16 math, 16 code, 16 general) from the MDPD
partition; from round 3, 48 more official-format prompts (32 MBPP validation,
16 MATH) make 96.

### 8.1 E0a: sequence-level headroom oracle

- **Dates.** 19 Oct 20:04 to 21:08 UTC (20 Oct 01:34 to 02:38 IST).
- **Question.** If the target wrote a different correct answer that the drafter
  already predicts, how much acceptance is available? Decision rule: oracle
  ratio on math and code below 1.08 stops the sequence-level line; above 1.15
  runs it.
- **Method.** No training. 88 training prompts. Candidates: greedy; relaxed
  verification at 0.5, 1, 2, 4 nats; 8 temperature samples. Each candidate
  checked for correctness and replayed under strict verification.
- **Result** (confirmed in results/levers-v1/e0/headroom.md). Math oracle
  ratio 1.265 (6.14 to 7.76 tokens per round, 37 of 40 prompts improve). Code
  1.148 (6.05 to 6.94). General 1.214 (unchecked). Temperature samples are
  worse than greedy; relaxed trajectories are the useful generator.
- **Verdict.** Mean math and code ratio 1.21, above 1.15: the sequence-level
  line (SLD) trains first.

### 8.2 E0b: feature-side probe

- **Status.** Never completed. The first attempt exceeded the 10 GiB memory cap.
  The FSD decision rule that depended on it was never applied.

### 8.3 E0c: drift calibration

- **Dates.** 19 Oct 21:08 to 21:10 UTC (02:38 to 02:40 IST).
- **Method.** Fake INT8 per-channel and INT4 group-128 quantization of 252
  linear layers; KL on 64 contexts, 9,242 tokens.
- **Result** (confirmed in results/levers-v1/e0/calibration.json). INT8: mean
  KL 0.005707, tail 0.0452, argmax flips 2.76 percent. INT4: 0.248.
- **Verdict.** The old budget 0.0005 was 11 times tighter than INT8. The
  project adopts 0.0057 as the drift gate.

### 8.4 Reference pass, 48 development prompts

- **Dates.** 19 Oct 21:10 to 21:28 UTC (02:40 to 02:58 IST).
- **Result** (confirmed). 5.524 tokens per round pooled (math 6.460, code
  6.572, general 3.540); 22 of 32 checked prompts correct.

### 8.5 SLD round 1: sld-v1-r1

- **Dates.** Collection 19 Oct 21:30 to 22:27 UTC (03:00 to 03:57 IST);
  training 22:27 to 22:35; evaluation 22:35 to 22:47 UTC.
- **Question.** Does distilling checked drafter-led trajectories into a narrow
  LoRA raise held-out acceptance without correctness loss? Plan criterion: +10
  percent tokens per round on math and code, no regression.
- **Method.** Collect from the original target on 304 training prompts (240
  math, 64 code) with relaxed verification at 1, 2, 4, 6 nats; keep the correct
  trajectory with the most tokens per round (271 trajectories, mean 6.34 to
  7.71). Train narrow LoRA with token CE on response tokens plus a dual KL
  anchor (budget 0.002) on 196 general rollouts; 101 steps, LR 1e-4.
- **Result** (confirmed in results/levers-v1/sld-v1-r1/paired-eval.json and
  timing-exclusive/analysis.json). Tokens per round ratio 1.056 (1.016 to
  1.105) pooled; code 1.110 (1.018 to 1.210); math 1.036 (0.991 to 1.097);
  general 0.992. Correct 22 to 24 of 32, 0 regressions. Drift 0.0029. Replay
  of the reference text identical (feature invariance holds).
- **Verdict.** First held-out gain of the project. The plan's +10 percent on
  math was not met (3.6 percent). Selected as the levers-v1 research
  checkpoint, "not approved for deployment".
- **Later finding.** The gain did not transfer to the official evaluator
  (8.11) and block replay gave 1.002 (0.999 to 1.005) on the benchmark cache.

### 8.6 Fitting variants on round-1 data

- **Dates.** 19 Oct 22:48 to 23:58 UTC (04:18 to 05:28 IST).
- **Runs.** narrow-long (271 steps, LR 3e-4): development check 5.641 (ratio
  1.065 on 18 prompts). wide at LR 1e-4: diverged at step 48 (gradient norm
  609). wide2 (LR 5e-5, multiplier cap 30): 5.732 (1.082), drift 0.004.
- **Verdict.** Continue with the narrow adapter; the wide gain is inside the
  noise of 18 prompts and comes with 2 to 3 times the drift. The KL multiplier
  cap was lowered to 30.

### 8.7 SLD round 2: on-policy recollection, sld-v1-r2

- **Dates.** Collection 19 Oct 23:58 to 20 Oct 02:28 UTC (05:28 to 07:58 IST);
  training and evaluation to 03:25 UTC.
- **Method.** Recollect with the round-1 adapter merged on 504 prompts; train
  from the round-1 adapter on 731 trajectories, 274 steps.
- **Result** (confirmed). Pooled ratio 1.046 (code 1.114, math 0.999, general
  1.005); correct 22 to 22; drift 0.0115, flips 3.3 percent.
- **Verdict.** "Round 2 lost the math gain and quadrupled drift." Rule adopted:
  never recollect on-policy from a drifted target.

### 8.8 FSD: feature-side drift, fsd-v1 and fsd-v1-lowlr

- **Dates.** fsd-v1 20 Oct 03:25 to 03:54 UTC (08:55 to 09:24 IST); lowlr
  04:32 to 05:03 UTC.
- **Question.** Can LoRA in layers 0 to 33 change the hidden states the drafter
  reads, so the frozen drafter predicts the target's own greedy tokens better,
  with the output held in place by KL?
- **Method.** FSD preset; loss = position-decayed CE of the drafter's block
  proposals against the target's greedy tokens, gradients through the frozen
  drafter, plus KL anchor. fsd-v1: 400 steps, LR 1e-4, dual KL cap 30. lowlr:
  200 steps, LR 2e-5, fixed KL weight 30.
- **Result** (confirmed). fsd-v1 best checkpoint (step 200): decode ratio 1.073
  pooled (code 1.163), replay of unchanged text +1.8 percent pooled (+3.6
  percent code), correct 22 to 21 (1 regression), drift 0.0091. lowlr: decode
  1.011 (0.998 to 1.027), replay 1.000, correct 22 to 22, drift 0.0024.
- **Verdict.** Not selected. At drift-safe rates the effect is within noise on
  48 prompts. The +1.8 percent replay of fsd-v1 is the only direct evidence
  that the hidden states can be trained to help the drafter on unchanged text,
  but it came with 1.6 times the INT8 drift. Recommendation: no more compute on
  this objective.

### 8.9 Throughput of sld-v1-r1

- Shared-GPU paired timing, 20 Oct 03:54 to 04:33 UTC: speed ratio 1.021
  (0.98 to 1.07), AR control 1.003. Intended-exclusive 3-repeat timing, 09:42
  to 10:30 UTC: another tenant arrived mid-run and the host CPUs were saturated;
  marked contaminated. Official evaluator provisional throughput +6.4 percent
  on the shared GPU, "not evidence".
- **Verdict.** No wall-clock speedup established. The exclusive speed chain
  (9.8) never ran.

### 8.10 Round 3: preference objective and scope

- **Dates.** 20 Oct 10:30 to 12:00 UTC (16:00 to 17:30 IST).
- **Question.** Does a token-level preference loss on the deviating decisions
  only, or the mid scope, double the round-1 gain?
- **Result** (confirmed, 48 prompts). pref-narrow 1.055 (1.02 to 1.10), 22 to
  24 correct, drift 0.0045. pref-mid 1.066 (1.02 to 1.12), 22 to 22, drift
  0.0035, first replay gain of the family (1.011). sft-mid 1.028, 22 to 24,
  drift 0.0030. Control sld-v1-r1 1.056.
- **Verdict.** All intervals overlap. Neither the objective nor the scope
  doubles the gain. The 18-prompt development check ranked the adapters in the
  opposite order to the paired evaluation, so it is not a selection signal.

### 8.11 Official evaluator transfer check of sld-v1-r1

- **Dates.** 20 Oct 12:00 to 13:17 UTC (17:30 to 18:47 IST).
- **Result** (confirmed in results/dflash-levers-sld-v1-r1/comparison.json).
  Tokens per round original to adapted: GSM8K 6.286 to 6.312, MATH-500 7.861
  to 7.827, HumanEval 6.799 to 6.829, MBPP 5.778 to 5.718, MT-Bench 4.184 to
  4.222. Ratios 0.99 to 1.01.
- **Verdict.** "On 160 benchmark prompts the adapted target accepts the same
  number of draft tokens per block as the original." The development gain is
  bound to the prompt format or overstated by 16 code prompts.

### 8.12 Fresh collections

- **Dates.** fresh 20 Oct 13:17 to 18:18 UTC (18:47 to 23:48 IST); official
  format 18:18 to 19:55 UTC, stopped by the user at 241 of 254 prompts.
- **Result** (confirmed). 1,254 prompts (600 GSM8K, 400 MATH, 254 MBPP): 852
  greedy correct, 932 usable drafter-led trajectories; GSM8K 6.47 to 8.15
  tokens per round, MATH 7.77 to 8.72, MBPP 5.97 to 6.72. Official-format
  MBPP: 241 prompts, 129 usable, 5.81 to 6.65.
- **Verdict.** The data lever holds on every fresh source (65 to 95 percent of
  correct prompts have a more draftable correct trajectory).

## 9. Line 6: simple drift, block replay and flip-and-protect (22 to 25 Oct)

Report: docs/target-drift-report-2026-10-25.md sections 1 to 11. Derivations
and results: docs/simple-drift-design-2026-10-24.md sections 10 to 14. Every
run on the shared 3090.

### 9.1 Reference pass, 96 development prompts

- **Dates.** 24 Oct 11:06 to 11:45 UTC (16:36 to 17:15 IST).
- **Result** (confirmed in results/levers-v1/reference-dev-x.json). 6.108
  tokens per round pooled; 46 of 80 checked prompts correct.

### 9.2 Simple-drift learning curve: sd-v1-p25, p50, p100

- **Dates.** 24 Oct 11:45 to 15:02 UTC (17:15 to 20:32 IST).
- **Question.** Can a plain fine-tune of the target (token CE, no special loss,
  no KL anchor) raise acceptance, and does the gain grow with data?
- **Method.** Pool of 1,332 checked trajectories (997 math, 335 code) from the
  three collections. Nested subsets: p25 = 333 trajectories, 88k tokens; p50 =
  666, 180k; p100 = 1,332, 361k. Plus 49, 98, 196 general rollouts as plain
  CE. Narrow scope, LR 1e-4, 3 epochs (143, 286, 573 steps).
- **Evaluation.** Paired evaluation on 96 prompts; block replay on 4,666
  development blocks and 10,218 benchmark blocks.
- **Result** (confirmed in results/levers-v1/block-replay/summary.md).
  Benchmark replay ratio p25 1.002 (0.998 to 1.005), p50 1.002 (0.998 to
  1.006), p100 1.004 (1.000 to 1.008). Near-tie recall rises 7 to 9 to 11
  percent. Gained blocks 369, 424, 448 against lost blocks 303, 339, 325.
  Drift 0.0087, 0.0119, 0.0176, all over the gate. Correctness 47 to 49 of 80
  against 46. Per set for p100: GSM8K 1.009, HumanEval 1.006, MATH-500 0.999,
  MBPP 1.001, MT-Bench 1.010.
- **Verdict.** "The gain does not grow with data." At this data scale the
  answer to "more data gives more acceptance" is no. The limit is collateral
  loss (lost blocks), not the drift budget and not recall.

### 9.3 Rank-64 run, sd-v1-p100-r64

- **Status.** Not completed. Failed once on a config key (24 Oct 15:07 UTC),
  then stopped four times by the memory watchdog when another user filled the
  GPU (25 Oct). Not requeued: the flip results showed more capacity lowers the
  gained-to-lost ratio.

### 9.4 Block replay metric

- **Dates.** Implemented 24 Oct 10:50 UTC (16:20 IST); caches built 15:07 to
  15:28 UTC; seven older adapters replayed 15:28 to 17:09 UTC.
- **Result** (confirmed). Benchmark cache ratios: sld-v1-r1 1.002, pref-narrow
  1.002, sld-v1-r2 1.003, narrow-long 0.997, fresh-sft-narrow 1.004. Every
  adapter gains and loses about the same number of blocks on new prompts.
- **Verdict.** The metric resolves plus or minus 0.4 percent. The development
  gains of +2 to +3 percent are not confirmed on benchmark prompts.

### 9.5 Final round and selection

- **Dates.** 24 Oct 17:10 UTC to 25 Oct 00:49 UTC (22:40 to 06:19 IST);
  base-model quality suite to 04:53 UTC.
- **Method.** sld-v1-fresh-sft-narrow and sld-v1-fresh-pref-mid trained on all
  1,332 trajectories (499 steps), plus like-for-like re-evaluation of sld-v1-r1
  and sld-v1-pref-mid on 96 prompts. Selection rule: 0 regressions, correct at
  least the reference, drift at most 0.0057, then highest ratio.
- **Result** (confirmed in results/levers-v1/final-selection.json).
  fresh-sft-narrow 0.997, 1 regression, drift 0.0123. fresh-pref-mid 1.024, 0
  regressions, 51 of 80 correct, drift 0.0100. sld-v1-r1 1.025, 1 regression.
  pref-mid 1.028, 1 regression. Selected: none. Official-format groups
  (code-official, math-extra) sit at 0.98 to 1.03 for every adapter.
- **Verdict.** "No eligible adapter." The in-format code gain does not appear
  on bare-format MBPP prompts.

### 9.6 Flip-and-protect: sd-v2-flip-g2-l1, g2-l4, all-l1

- **Dates.** 25 Oct 05:10 to 11:43 UTC (10:40 to 17:13 IST).
- **Question.** Can a two-term loss that learns only near-tie deviations (gap
  at most G) and protects the agreeing positions with KL weight lambda cut the
  lost blocks while keeping the gained blocks? Pre-registered success: lost
  blocks well below 325 (the p100 value), recall near 11 percent, drift at
  most 0.0057.
- **Result** (confirmed in summary.md). g2-l4 (G 2, lambda 4): benchmark
  1.001, recall 10 percent, gained 446, lost 409, drift 0.0124. g2-l1: 0.997,
  recall 18 percent, gained 611, lost 616, drift 0.0268. all-l1 (no gap
  limit): 0.977, recall 29 percent, gained 846, lost 1,102, drift 0.0639.
  Gained-to-lost ratio falls as recall rises: 1.38 (p100), 1.09, 0.99, 0.77.
  Correctness 50 of 80 in every run.
- **Verdict.** "The success test failed. Lost blocks went up, not down." The
  limit is how the flips generalize to new prompts: on held-out text the
  adapter cannot tell a near-tie where the drafter is right from one where it
  is wrong. Conclusion: a verifier-side LoRA in layers 34 and 35 cannot raise
  benchmark acceptance by more than about 0.4 percent with plain or protected
  training.

### 9.7 All-layers variant

- **Status.** Assessed, not run (25 Oct 16:00 UTC). Evidence from the wide, mid
  and FSD runs says the limit is generalization, not capacity. Expected result:
  no gain above about 0.4 percent.

### 9.8 Exclusive speed chain

- **Status.** Never started a job. The runner waited from 25 Oct 11:51 UTC
  (17:21 IST) for an idle GPU and a host load at most 4; the host load never
  fell below 19.5, even with the GPU empty; the runner crashed on 26 Oct 08:50
  UTC (14:20 IST) with an nvidia-smi timeout. No exclusive timing exists for
  lines 5 and 6. The status file still says "waiting-gpu-before-stage".

## 10. Line 7: co-align-v1, drafter and target trained in turns (26 to 27 Oct)

Report: results/co-align-v1/report.md; main report section 12. Plan:
docs/co-align-v1-plan-2026-10-25.md. All on praj (job 703), about 10.5 GPU
hours. Statistic: pooled tokens per round over the official 5 sets x 32
prompts, cap 512. Baseline (a) = original target + pinned drafter = 5.035.

### 10.1 Stage 0: rollouts

- **Dates.** 26 Oct 13:16 to 15:02 UTC (18:46 to 20:32 IST). About 0.8 s per
  prompt.
- **Data.** 8,491 prompts with original-target greedy rollouts: Alpaca 996,
  CodeAlpaca 1,000, GSM8K 3,000, MATH train 1,500, plus 1,995 imported
  (MDPD r03 500, levers fresh 1,254, levers official 241). Token count not
  recorded (plan target about 2.5 M). Overlap with official MBPP: 0 exact
  copies, 1 near copy.

### 10.2 Stage 1: drafter LoRA, four recipes

- **Dates.** 26 Oct 15:08 to 18:46 UTC (20:38 to 00:16 IST).
- **Question.** Which drafter recipe passes the stage-1 gate (pooled ratio at
  least 1.03, interval above 1.00, no set below 0.99)?
- **Method.** Drafter LoRA rank 64 on all projections of the 5 drafter layers
  plus the fc projection; target frozen; 6,280 steps (3 epochs), about 28
  minutes each. drafter-1: decayed block CE, LR 1e-4. drafter-auf: AUF loss
  (zero weight after the drafter's first error in the block), LR 1e-4.
  drafter-lr: decayed CE, LR 5e-4. drafter-full: all 537 M weights, LR 2e-5.
- **Result** (confirmed in results/co-align-v1/*-acceptance.json). drafter-1
  x1.017 (1.011 to 1.024). drafter-auf x1.0425 (1.035 to 1.051), per set
  GSM8K 1.097, MATH-500 1.048, HumanEval 1.027, MBPP 1.048, MT-Bench 1.031.
  drafter-lr x0.988 (0.980 to 0.998). drafter-full x1.018 (1.011 to 1.025).
- **Verdict.** Gate passed for drafter-auf only. Seed 18 repeat (10.4) gives
  x1.041 (1.034 to 1.049), so best-of-three selection did not inflate it.
- **Why.** The high-LR drafter had the lowest training loss and the worst
  benchmark result: it overfits the training distribution.

### 10.3 Stage 2: target LoRA through drafter-auf (target-2)

- **Dates.** 26 Oct 19:14 to 20:08 UTC (00:44 to 01:38 IST).
- **Method.** Target LoRA rank 16 on o_proj and down_proj in layers 0 to 33,
  loss = drafter block CE back-propagated into the tapped features + KL weight
  30; 400 steps, LR 2e-5.
- **Result** (confirmed). Target share vs (b) = original target + drafter-auf:
  x1.008 (0.993 to 1.025). Total vs (a): x1.051. Paired 96 prompts: decode
  x1.014 but replay of the reference text x0.991; 24 of 96 outputs identical.
  Drift 0.0022, flips 1.62 percent. Correct 42 of 80 vs 43, 2 regressions.
- **Verdict.** Not a gain (bar 1.02 with interval excluding 1). The target
  changed its text instead of making its features more readable.

### 10.4 Stage 3, controls, stage 4

- **Dates.** 26 Oct 20:31 UTC to 27 Oct 00:19 UTC (02:01 to 05:49 IST).
- **Result** (confirmed). Stage 3 (drafter-3 retrained on target-2 features)
  vs (b) x1.013 (0.997 to 1.031); vs control b' (drafter-auf + 6,280 more
  steps on the original target) x1.012 (0.996 to 1.031). b' vs drafter-auf
  x1.001: the drafter was converged. Stage 4 (target-4 + drafter-5) vs stage 3
  x0.991 (0.973 to 1.008); cumulative drift 0.0051 (89 percent of the budget),
  flips 2.36 percent. Development-best checkpoints (step 200, step 100) change
  nothing: x1.001 and x0.987.
- **Verdict.** Stop rule met (target share does not move between stages 3 and
  4). Outcome: the target is not the lever, also with a moving drafter. The
  drafter share is +4.2 percent, below the +5 percent named in the plan.
  Correctness: 42 of 80 vs 43 for both adapters (gate missed by one answer).

## 11. Line 8: vd-v1, verifier drift (27 to 29 Oct)

Proposal and results: docs/verifier-drift-vd-v1-proposal-2026-10-27.md
(sections 10 to 25 hold results); main report section 13. The rule admits a
mismatched draft token instead of rejecting it, under conditions. No training
of target or drafter.

The rule delta-4-k1-m2-ledger: at the first mismatch in a verified block,
admit the draft token if the target's log-probability gap to its own argmax is
at most 4 nats, at most 2 admissions per block, the drafted tokens after it
that the same pass already verified number at least 1 (the value gate omega),
and a per-request ledger has room (admissions at most 2.8 per 100 committed
tokens plus 2, the INT8 flip rate).

### 11.1 D0 and online D0: rule tiers at cap 512

- **Dates.** D0 (CPU) 27 Oct 06:07 UTC (11:37 IST); online praj 07:31 to 08:17
  UTC (13:01 to 13:47 IST); correctness graded 09:12 UTC.
- **Result** (confirmed in results/vd-v1/online-d0.json). Pooled 160 prompts,
  tokens per round: delta-4-k1-m2-ledger x1.104 (1.077 to 1.130), rounds
  x0.895; delta-2-k1-m2-ledger x1.094, rounds x0.909; delta-1-k0 (no gates)
  x1.111, rounds x0.915, length +1.5 percent. Rounds cut per unit of budget
  0.043 with the value gate against 0.028 without. Correctness on 128 prompts:
  no measurable loss, but the test cannot exclude 2 to 5 points.
- **Verdict.** All three rules cut rounds by 8.5 to 10.5 percent. Full-set run
  needed.

### 11.2 Full-set accuracy, 2,240 prompts

- **Dates.** praj 27 Oct 09:51 to 12:03 UTC (15:21 to 17:33 IST), 3 shards;
  graded 12:04 UTC.
- **Method.** GSM8K 1,319, MATH-500 500, HumanEval 164, MBPP 257, cap 2048.
  Math graded by the last boxed answer, code by unit tests in a sandbox.
- **Result** (confirmed in results/vd-v1/fullset-correctness.json). Strict
  1,920 of 2,240 (85.7 percent). delta-4: 1,910 (85.3), -0.45 points (-1.56
  to +0.67), p 0.485; rounds x0.866 (0.854 to 0.878); tokens per round x1.128;
  length x0.977; 2.23 admissions per 100 tokens. delta-2: -0.85 (-1.83 to
  +0.13), rounds x0.890. delta-1-k0: -0.58, rounds x0.901, HumanEval -4.9
  points. All three exclude a loss of 2 points; none excludes 1 to 2 points.
- **Verdict.** delta-4-k1-m2-ledger is the best fixed rule and the reference
  for the judge work. By the letter of the per-set gate it misses HumanEval
  (-1.2 points = 2 tasks).
- **Position check** (section 17). Flip rate falls with the position of the
  first admission (6.9 percent in tokens 0 to 7, 0 percent after the graded
  content), but a "no admission in the first 32 tokens" rule would cost 9 to 10
  percent of the admitted value. Not adopted.

### 11.3 D4 speed, praj exclusive window

- **Dates.** 27 Oct 14:21 to 15:19 UTC (19:51 to 20:49 IST). Repeated inside
  D3 on 28 Oct 07:20 to 08:42 UTC.
- **Method.** 5 sets x 32 prompts, cap 2048, 3 timed passes, Latin-square arm
  order, 0 of 1,920 calls contaminated. Arms: plain target, strict, hook-strict
  (same code path with the rule off), delta-4.
- **Result** (confirmed in results/vd-v1/speed.json). Throughput delta-4 /
  strict x1.085 (1.059 to 1.113); per set GSM8K 1.116, MATH-500 1.115,
  HumanEval 1.141, MBPP 1.139, MT-Bench 1.058. Hook cost 0.5 percent. Wall
  time x0.897. Strict vs plain target x3.43, delta-4 x3.82. The D3 repeat gave
  x1.085 again.
- **Verdict.** First clean wall-clock result of the project. Repeatable.

### 11.4 D1 recordings: single-admission branch labels

- **Dates.** praj 27 Oct 17:23 to 20:51 UTC (22:53 to 02:21 IST); labels 20:54
  UTC.
- **Method.** 1,254 training prompts (GSM8K 600, MATH 400, MBPP 254). Record
  every candidate admission in the strict decode; re-run the decoder from the
  prompt start with exactly one admission; label the change in correctness and
  in tokens committed. 10,212 branches.
- **Result** (confirmed in results/vd-v1/d1-labels.json). Correctness
  unchanged on 97.7 percent of branches; harm rate 2.7 percent of
  strict-correct rows, help rate 6.8 percent of strict-wrong rows; net +0.40
  points per admission (-0.81 to +1.59). Value: +4.72 tokens committed in 8
  rounds. Only 107 harm events (300 to 400 expected).
- **Verdict.** One admission does not change accuracy on average. Full-set
  losses look like a new sample of a fragile prompt, not the effect of one bad
  token.

### 11.5 D2 learned judges

- **Dates.** 27 Oct 20:56 UTC (28 Oct 02:26 IST), CPU, 93 s.
- **Method.** Safety judges A (logistic on scalars) and B (MLP with hidden
  states); value judges A_v (ridge) and B_v (MLP). 5 prompt folds. Policy at
  the same admission rate as the 4-nat gate. Decision fixed before the data:
  GO-safety needs within-prompt harm AUC above 0.5; GO-value needs value ratio
  at least 1.03 with no correctness loss.
- **Result** (confirmed in results/vd-v1/d2-judge.json). Harm AUC A 0.414, B
  0.440; within-prompt 0.505 and 0.447: no safety signal. Value ratio A_v
  1.086 (1.038 to 1.133), B_v 1.098 (1.059 to 1.148).
- **Verdict.** GO-value for A_v and B_v; GO-safety not met. "No judge predicts
  which admission changes the answer."

### 11.6 D3 online judges

- **Dates.** 28 Oct 05:37 to 08:42 UTC (11:07 to 14:12 IST); full sets 3
  shards, speed in an exclusive window (0 of 3,456 calls contaminated).
- **Method.** Arms judge-A_v, judge-B_v (gap limit 8 nats, judge threshold
  set to admit as many development candidates as the 4-nat gate), plus a
  post-hoc omega-rank control. Decision O1: a judge beats delta-4 by at least
  3 percent in rounds.
- **Result** (confirmed in results/vd-v1/d3-fullset-correctness.json and
  d3-speed.json). Rounds vs delta-4: A_v x1.006 (0.992 to 1.020), B_v x1.020
  (1.006 to 1.035), omega-rank x1.003. Accuracy vs strict: A_v -1.34 points
  (-2.50 to -0.18), B_v -1.12, omega-rank -1.47; vs delta-4: -0.89, -0.67,
  -1.03. Throughput vs delta-4: A_v x1.024 (0.985 to 1.069), B_v x0.993,
  omega-rank x1.007. Judge time 0.1 to 0.3 percent of wall time.
- **Verdict.** "No judge beats the 4-nat gate online." O1 not met. Larger
  gaps cost accuracy because there is no safety signal. delta-4-k1-m2-ledger
  stays the result.

### 11.7 3090 rerun of delta-4

- **Dates.** 28 Oct 14:59 to 19:07 UTC (20:29 to 00:37 IST); speed exclusive
  17:01 to 19:07 UTC, 0 of 1,920 calls contaminated.
- **Result** (confirmed in results/vd-v1/3090-fullset-correctness.json and
  3090-speed.json). Accuracy delta-4 minus strict -0.85 points (-1.96 to
  +0.27), p 0.166; HumanEval -3.05 (5 prompts of 164). Rounds x0.867, tokens
  per round x1.132, 2.22 admissions per 100 (praj: 0.866, 1.128, 2.23).
  Throughput x1.098 (1.065 to 1.134). The GPU change alone changes 66 percent
  of strict outputs and moves strict accuracy by -0.54 points pooled, -2.60 on
  MATH-500.
- **Verdict.** Efficiency and speed repeat on a second GPU type. The per-set
  accuracy gate fails on HumanEval; the pooled change is the size of the
  numerics noise. Claim: throughput x1.085 to x1.098 on two GPU types,
  accuracy -0.4 to -0.9 points (intervals include 0).

### 11.8 Prior-art check (29 Oct)

- **Result.** The rule is not novel as a mechanism. Gap gate = "Margins, Not
  Windows" (arXiv 2609.02897). Value window = FLy (arXiv 2511.22972). Replay
  labels and learned judge = AutoJudge (arXiv 2504.20039), Judge Decoding
  (arXiv 2501.19309). Rollback = BiLD. Lossless draft trees for DFlash exist
  (DDTree arXiv 2604.12989, BASTION arXiv 2605.29727, +39 percent over
  single-path drafting at no accuracy cost). What is the project's own: the
  value gate raises gain per unit of drift from 0.028 to 0.043 on a block
  drafter; learned judges add nothing and have no safety signal for this pair;
  honest speed accounting (rounds, length and wall-clock together).
- **Record.** This check is recorded only in the session memory, not in a repo
  document (see section 16).

## 12. Line 9: overnight batch (28 to 29 Oct)

Pre-registered plan: docs/overnight-2026-10-29-plan.md. Report:
docs/overnight-2026-10-29-report.md; main report section 14. All on praj (job
703), hands-off, 44 queue steps from 28 Oct 22:10 UTC (29 Oct 03:40 IST) to 29
Oct 05:18 UTC (10:48 IST). Full sets of 2,240 prompts, cap 2048; primary
metric rounds, with tokens per round and length beside it. Code graded locally
in a sandbox through a polling bridge.

### 12.1 G-P pilot: self-distillation draftability

- **Dates.** 28 Oct 22:11 to 22:19 UTC (29 Oct 03:41 to 03:49 IST).
- **Question.** Is there room to teach the target to write its own most
  draftable correct text? Gate: the most draftable correct sample of 8 must
  beat greedy by 5 percent and the median correct sample by 5 percent.
- **Result** (confirmed in decisions/G-P.json). 164 prompts with a correct
  sample. Selected vs greedy x1.013 (0.989 to 1.038); selected vs median
  x1.114 (1.099 to 1.129). Greedy is at least as draftable as the best sample
  on 61 of 164 prompts.
- **Verdict.** NO-GO. Arms T1 to T3 (target LoRA and full FT on selected
  samples) and the drafter refit skipped by rule. Greedy text is already near
  the most draftable correct text; headroom at most 1 to 4 percent.

### 12.2 F1-oldfull: full fine-tune of the target

- **Dates.** Train 29 Oct 02:34 to 02:41 UTC (08:04 to 08:11 IST, 382 s); full
  set to 03:13 UTC; gate 03:14 UTC (08:44 IST).
- **Method.** All 36 decoder layers, LR 1e-5, 2 epochs on the sd-v1-p100 data
  (1,528 sequences, 408,074 response tokens), plain CE. Peak 61.75 GiB.
- **Result** (confirmed in decisions/G-T-F1-oldfull.json). Rounds x0.906
  (0.891 to 0.922), gate met. Accuracy -4.15 points (-5.58 to -2.72), gate not
  met; HumanEval -17.1 points (114 vs 142), MATH-500 -5.6. Length x0.930, gate
  not met. Tokens per round only x1.026.
- **Verdict.** FAIL. The fine-tuned target writes shorter, less careful
  answers. The round cut comes from shorter text, not from more accepted
  tokens.

### 12.3 R1-relaxcut and R2-relaxset: drafters trained for the relaxed rule

- **Dates.** Train 28 Oct 22:21 to 23:19 UTC (03:51 to 04:49 IST); full sets to
  29 Oct 02:34 UTC; gate 02:34 UTC (08:04 IST).
- **Method.** drafter-auf recipe (8,374 sequences, 6,280 steps) with the AUF
  cut moved to the first mismatch delta-4 cannot admit (R1), plus a set loss on
  the admissible tokens (R2). Gate: rounds under delta-4 at most 0.97 of
  drafter-auf under delta-4, interval below 1.
- **Result** (confirmed). R1 rounds x1.015 (1.001 to 1.028); R2 x1.003 (0.990
  to 1.016). Accuracy within 1 point. Strict outputs identical to the pinned
  strict pair, 2,240 of 2,240.
- **Verdict.** FAIL for both. The relaxed rule changes the training signal on
  only about 10 percent of blocks.

### 12.4 CPU analyses: fragility gate, rollback, post-answer bound

- **Dates.** 28 Oct 21:43 to 22:16 UTC (29 Oct 03:13 to 03:46 IST).
- **Result** (results/overnight-1029/cpu/). Harm is a prompt property: 41
  prompts lose under delta-4 on both GPUs against 3.7 by chance (odds ratio 34,
  21 to 56). But no per-prompt feature predicts it: best harm AUC 0.637 (gate
  0.65), and the same scores predict gains. Rollback signal AUC 0.48: none.
  Post-answer free acceptance upper bound on code: 21.5 percent (HumanEval),
  29.0 percent (MBPP) of rounds, assuming unchanged length.
- **Verdict.** Fragility gate NO-GO; rollback no signal; post-answer passes the
  2 percent rule on code, so arm PA-delta4 was added to the plan before it ran.

### 12.5 PA-delta4: free acceptance after the graded code block

- **Dates.** Full set 29 Oct 03:14 to 03:50 UTC (08:44 to 09:20 IST).
- **Result** (confirmed in decisions/G-PA.json). Code rounds vs delta-4 x1.616
  (1.526 to 1.706), gate at most 0.85 not met. Code length x3.02; 183 of 421
  outputs hit the cap (delta-4: 0); tail NLL 0.83 vs 0.12 nats per token; 54
  percent of tails stop parsing. Graded prefix identical 420 of 421; code
  accuracy -0.24 points; math identical 1,819 of 1,819.
- **Verdict.** FAIL. Tokens per round rise x1.87 on code but the text grows
  x3.02. Without the target's check the drafter's text after the answer drifts
  into repetition and does not stop.

### 12.6 STACK: drafter-auf + delta-4 (post hoc, no gate)

- **Dates.** Plan section 8 written 29 Oct 02:39 UTC (08:09 IST), before any
  speed data; STACK.json 02:41 UTC.
- **Result** (confirmed in decisions/STACK.json). Full sets vs pinned strict
  pair: rounds x0.802 (0.790 to 0.813); length x0.978; accuracy 85.13 vs
  85.71 percent, -0.58 points (-1.65 to +0.49). Components: drafter-auf strict
  alone x0.939 rounds with identical text (lossless); pinned delta-4 x0.866,
  -0.45 points. auf-delta4 vs pinned delta-4: rounds x0.926 (0.913 to 0.940).
- **Verdict.** REPORT. "It is a combination of two earlier results. It is not
  a new method."

### 12.7 Step 90: exclusive speed of the stack, praj

- **Dates.** 29 Oct 03:52 to 05:18 UTC (09:22 to 10:48 IST), 0 of 3,072 calls
  contaminated, 3 passes, cap 2048.
- **Result** (confirmed in decisions/speed.json). Tokens per second: plain
  target 92.7, strict 322.9, delta-4 349.5, auf-strict 333.8, auf-delta4
  368.2. auf-delta4 vs strict x1.141 (1.104 to 1.177); vs delta-4 x1.054
  (1.015 to 1.094). auf-strict vs strict x1.034 (1.028 to 1.040). delta-4 vs
  strict x1.083. auf-delta4 vs plain target x3.97. Per set vs strict: GSM8K
  1.278, HumanEval 1.236, MBPP 1.182, MATH-500 1.154, MT-Bench 1.123. Every
  timed output equals its full-set output, so the full-set accuracy applies.
- **Verdict.** Measured, no gate. This combination is the best result of the
  project: throughput x1.14 over strict DFlash, accuracy -0.6 points (not
  significant), praj only, post hoc.

## 13. Line 10: quick 3090 check of the stack (29 Oct)

- **Dates.** 29 Oct 06:59 to 07:29 UTC (12:29 to 12:59 IST), before the course
  evaluation the same day. Local 3090, exclusive gate open, 0 of 576 calls
  contaminated, 1 timed pass.
- **Result** (confirmed in results/vd-v1-3090-stack-quick/summary.json).
  Tokens per second strict 149.6, delta-4 164.1, auf-delta4 173.9. auf-delta4
  vs strict x1.162 (1.127 to 1.202); vs delta-4 x1.060 (1.023 to 1.100);
  delta-4 vs strict x1.097 (the 3-pass run of 28 Oct gave x1.098). Tokens per
  round 5.221, 5.755, 6.107.
- **Limits.** One pass instead of three; no plain-target arm; accuracy of the
  stack not measured on the 3090 (praj full set -0.58 points is the only
  accuracy number). Absolute speed 4 percent below the 28 Oct run; ratios hold
  within the run only.
- **Files.** results/vd-v1/3090-stack-quick.md, docs/eval1-qa-sheet-2026-10-29.md.

## 14. Summary table

| Line | Dates (Oct 2026) | Lever | Key result | Verdict |
|---|---|---|---|---|
| 1 margin + KL | 10 to 12 | target LoRA, layers 34/35 | near-miss acceptance 1 of 97; throughput -0.24 % | no gain |
| 2 prefix loss | 12 | target LoRA | best checkpoint +1.0 % tokens per block, over the KL limit; zero-step selected | no qualifying checkpoint |
| 3 MDPD | 17 | target LoRA, projected teacher | 4.556 to 4.597 tokens per block; speed x1.006 (0.986 to 1.016) | no useful gain |
| 4 CTCE | 18 to 19 | target LoRA, checked CE | never run | plan only |
| 5a E0 | 19 | measurement | math oracle 1.26, code 1.15; INT8 KL 0.0057 | budget was 11x too tight |
| 5b SLD r1 | 19 | target LoRA, distilled trajectories | dev x1.056 (1.02 to 1.11); official evaluator 0.99 to 1.01; replay 1.002 | gain does not transfer |
| 5c SLD r2 | 20 | on-policy recollection | x1.046, drift x4 | worse |
| 5d FSD | 20 | target LoRA, layers 0 to 33 | replay +1.8 % at 1.6x INT8 drift; drift-safe run x1.011 | within noise |
| 5e round 3 | 20 | preference loss, mid scope | 1.055 to 1.066, intervals overlap | no doubling |
| 6a simple drift | 24 | plain CE, 88k to 361k tokens | replay 1.002, 1.002, 1.004 | flat learning curve |
| 6b flip-and-protect | 25 | two-term loss | replay 1.001, 0.997, 0.977; lost blocks 409 to 1,102 | failed success test |
| 6c selection | 25 | gates | no eligible adapter | none selected |
| 7 co-align | 26 to 27 | drafter LoRA (AUF) and target LoRA | drafter x1.0425 (1.035 to 1.051), 2 seeds; target share x1.008, x1.012, x0.987 | drafter yes, target no |
| 8 vd-v1 | 27 to 29 | relaxed verifier, delta-4 rule | rounds x0.866; throughput x1.085 (praj), x1.098 (3090); accuracy -0.45 and -0.85 points | lossy gain; judges add nothing |
| 9a G-P | 28 | self-distillation pilot | best sample vs greedy x1.013 | NO-GO |
| 9b F1 | 29 | full fine-tune of the target | rounds x0.906 but accuracy -4.15 points | FAIL |
| 9c R1, R2 | 28 to 29 | drafter trained for the relaxed rule | rounds x1.015, x1.003 vs AUF drafter | FAIL |
| 9d PA | 29 | free acceptance after the answer | code rounds x1.616, length x3.02 | FAIL |
| 9e STACK | 29 | AUF drafter + delta-4 | rounds x0.802; throughput x1.141 (1.104 to 1.177); -0.58 points | best result, post hoc |
| 10 3090 check | 29 | stack on the 3090 | throughput x1.162 (1.127 to 1.202), 1 pass, no accuracy | consistent |

## 15. What is established and what is not

Established:

1. The DFlash baseline reproduces locally and on praj.
2. The drift budget was never the limit. The INT8 reference is 0.0057 nats per
   token; near-tie flips cost less than that.
3. A target-side LoRA in layers 34 and 35 learns near-tie flips (recall up to
   29 percent) but gains and loses about the same number of blocks on new
   prompts. Best net change +0.4 percent (1.000 to 1.008) with plus or minus
   0.4 percent resolution. More data, more capacity, on-policy rounds, a
   preference loss, a wider scope, a protective loss and a full fine-tune do
   not change this. The limit is generalization of the flips.
4. Greedy text is already near the most draftable correct text (best of 8
   samples x1.013 over greedy). Teaching the target to write differently has
   at most 1 to 4 percent of room.
5. Training the drafter with the AUF loss on 8.5k target rollouts gives
   +4.2 percent tokens per round (2 seeds), lossless, with identical outputs.
6. The relaxed verifier delta-4-k1-m2-ledger gives rounds x0.866 and throughput
   x1.085 to x1.098 on two GPU types at an accuracy change of -0.4 to -0.9
   points (intervals include 0). Learned judges and simple variants do not beat
   it. Harm is a prompt property with no usable predictor.
7. The two levers stack: x1.141 throughput over strict DFlash on praj (x1.162 on
   the 3090, one pass), -0.58 points accuracy (not significant).

Not established:

- Any wall-clock speedup for lines 1 to 7 (no exclusive timing ran for lines
  5 and 6; line 7 had no speed run).
- Any adapter of lines 1 to 6 that passes all gates.
- Accuracy of the stack on the 3090 (never measured).
- Whether the stack's gain survives on top of a lossless draft tree (DDTree or
  BASTION), which the prior-art check names as the right comparator.
- A per-set accuracy gate for the relaxed verifier: HumanEval misses it on
  both GPUs by 2 to 5 tasks of 164.

## 16. Known inconsistencies in the record

Found while checking the documents against the result files. None changes a
conclusion. Listed so that a reader does not stop on them.

1. The official-format MBPP collection (line 5) stopped at 241 of 254 prompts
   and never resumed; the 25 October report describes the pool without saying
   so.
2. The exclusive speed chain of lines 5 and 6 crashed on 26 October 08:50 UTC
   after 21 hours of waiting; no report records the crash; the status file
   still says "waiting-gpu-before-stage".
3. The acceptance-ratio intervals in the levers report section 4.9 (official
   evaluator, sld-v1-r1) are not in any saved file; only the throughput
   intervals are. The point values match.
4. The "wide diverged" anchor KL of 0.085 is not in the saved training log
   (last logged 0.0546 at step 48).
5. The design note says "1,799 trajectories, 545k tokens"; the built pool is
   1,332 trajectories, 360,743 tokens (round-2 on-policy data excluded).
6. co-align: the plan held out 48 development prompts, the report uses 18;
   stage-0 import counts differ between plan and report; the overnight notes
   say "8,374 sequences" against 8,491 prompts; the development-best drafter
   checkpoint (step 1000) was not the one evaluated (step 6280). None is in the
   deviations list.
7. The co-align plan required a drafter share of at least +5 percent; the
   measured +4.2 percent was still reported under the plan's outcome text.
8. The prior-art check of 29 October is recorded only in the session memory,
   not in docs/. arXiv 2609.02897 is called "AdaptiveSpec" in the proposal and
   "Margins, Not Windows" in the memory; one label is wrong.
9. The vd-v1 numbers "x1.121 without MT-Bench" (section 19.1) and the D3
   "four official sets" ratios (section 24) have no counterpart in the JSON.
10. Small interval roundings differ between the decision files and the
    report (G-P 0.989 vs 0.987; G-PA 1.526 vs 1.524); bootstrap seed only.
11. The Eval 1 Q&A sheet says the trained drafter "keeps about 6 percent more
    guesses" (full-set rounds, cap 2048) while co-align reports +4.2 percent
    (official evaluator, cap 512). Both are right for their protocol; the sheet
    does not say which.
12. Line 1 and 2 reports keep paths from an earlier host (/home/harsha/...).

## 17. Ideas not run

From the reports and the 10 November discussion, in the order the record ranks
them.

1. Lossless draft trees for DFlash (DDTree, BASTION) as the comparator and the
   base for the relaxed rule. The prior-art check calls this the bigger lever.
2. Drafter training on more and more diverse rollouts: the AUF gain was largest
   in distribution (GSM8K x1.097) and smallest on chat (x1.031), where the
   hazard is highest; the training set was 8.5k rollouts (about 2.3 M tokens
   by the per-trajectory length of the target data) with no chat prompts. A
   10 M token set (about 37k prompts) is about one night on praj. Discussed 10
   November 2026; not prepared.
3. On-policy rollouts for the relaxed rule: collect with the drafter leading and
   delta-4 admitting, label every position with the target, train the drafter
   on prefixes that contain admitted mismatches. The R1/R2 runs changed only
   the loss cut, not the data. A four-recipe pilot (target greedy, target
   sampled at temperature 0.8, drafter-led with delta-4 admission, drafter
   free run) was proposed on 10 November and not started ("Not now").
4. Prompt-level fragility gate: switch fragile prompts to strict. The CPU
   analysis found no predictor (AUC 0.637 against a gate of 0.65).
5. Rollback keyed to the next round's target reaction (BiLD style). The CPU
   analysis found no signal (AUC 0.48).
6. Wide flip-and-protect with re-drafting block replay (line 6). Expected no
   gain above 0.4 percent.
7. Re-drafting block replay for mid, wide and FSD adapters (metric extension).

Rejected by evidence: another narrow or mid target-only LoRA variant; more
local features for a judge; position gating of admissions; free acceptance
after the answer; post-hoc re-decode repair.

## 18. File index

| Line | Documents | Result directories |
|---|---|---|
| 1 | docs/loss-discussion.md, research/literature-survey-2026-10-12.md | results/pilot, results/dflash-baseline, results/dflash-continued-256, results/dflash-preflight |
| 2 | docs/prefix-loss-design.md, docs/prefix-overnight-results-2026-10-12.md | results/prefix-overnight-20261012, results/prefix-overnight-20261012-r1, checkpoints/prefix-overnight-20261012-r1 |
| 3 | docs/minimum-drift-plan-2026-10-17.md, docs/mdpd-run-notes-2026-10-17.md | results/mdpd-v1-full-s17-r01, r02, r03 |
| 4 | docs/ctce-v1-experiment.md, docs/checked-token-ce-h100-coding-instructions.md, docs/portability-and-storage.md | none |
| 5 | docs/levers-v1-report-2026-10-22.md, docs/drift-levers-plan-2026-10-19.md | results/levers-v1 (e0, sld-v1-*, fsd-v1*, timing, timing-exclusive, report.md), results/dflash-baseline-vipen-3090, results/dflash-levers-sld-v1-r1 |
| 6 | docs/target-drift-report-2026-10-25.md sections 1 to 11, docs/simple-drift-design-2026-10-24.md | results/levers-v1 (sd-v1-*, sd-v2-*, block-replay, final-selection.json, quality, simple-drift/data) |
| 7 | results/co-align-v1/report.md, docs/co-align-v1-plan-2026-10-25.md, main report section 12 | results/co-align-v1, results/dflash-baseline-praj; checkpoints on praj under models/target-drift/co-align-v1 |
| 8 | docs/verifier-drift-vd-v1-proposal-2026-10-27.md, main report section 13 | results/vd-v1, results/dflash-vd-v1-*, results/vd-v1-fullset, results/vd-v1-speed, results/vd-v1-d1, results/vd-v1-d3-*, results/vd-v1-3090-fullset, results/vd-v1-3090-speed; configs/vd-v1 |
| 9 | docs/overnight-2026-10-29-plan.md, docs/overnight-2026-10-29-report.md, main report section 14 | results/overnight-1029 (decisions, cpu, pulled, bridge); full sets and checkpoints on praj |
| 10 | results/vd-v1/3090-stack-quick.md, docs/eval1-qa-sheet-2026-10-29.md | results/vd-v1-3090-stack-quick |

Adapters of lines 1 to 6 are under /home/vipen/Documents/viplol/models/target-drift/.
The drafter-auf checkpoint is on praj at
/data/group_ravi/users/pratyush.jena/misc/flowdrift/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
and copied locally to models/target-drift/co-align-v1/drafter-auf/checkpoint-006280.
About 16 GB of overnight smoke files remain on praj; their deletion needs the
user's approval.

## 19. Line 11: drafter-rollouts-v1 (12 Nov, praj)

Question: does the drafter keep more tokens per check under delta-4 when it
trains on different rollout data? Plan: docs/drafter-rollouts-v1-plan-2026-11-11.md.
Chain on praj (job 703) from 07:56 to 15:19 UTC (13:26 to 20:49 IST), 0 failures.
Same 8,491 prompts, same recipe as drafter-auf (LoRA r64 + fc, AUF loss,
6,280 steps, seed 17), labels = target top-1 after the real prefix.
Control: drafter-auf under delta-4 (praj overnight full set, identity check passed).
Full sets: 2,240 prompts, cap 2048, delta-4. Intervals: paired bootstrap, 95 %.

| Arm | Data | Rounds vs drafter-auf | Acc. vs strict, pt | MT-Bench rounds | Verdict |
|---|---|---|---|---|---|
| D2-sampled | target, T 0.8 | 1.0303 [1.0155, 1.0459] (worse) | -0.94 [-2.05, 0.22] | 0.989 [0.953, 1.025] | FAIL G1, G2 |
| D3-drafterled | drafter-auf + target, delta-4 | 1.0048 [0.9903, 1.0191] | -0.71 [-1.83, 0.45] | 0.963 [0.927, 0.999] | FAIL G1 |
| D4-free | drafter-auf, no check | 1.0874 [1.0725, 1.1023] (worse) | -0.62 [-1.70, 0.49] | 1.035 [0.997, 1.070] | FAIL G1 |
| R3-relaxcut | D3 data + relaxed AUF cut | 0.9960 [0.9814, 1.0108] | -0.76 [-1.88, 0.40] | 0.957 [0.911, 1.000] | FAIL G1 |

Limit G1 was rounds <= 0.97 with the upper end < 1.00. No arm meets it.
Decision: null result. Step C (scale-up on new prompts) does not start.
The control against strict gives 0.8018 rounds and -0.58 pt (same as line 9).
Rounds ratios were checked again from the raw output files (same values).
Weak signal only: D3 and R3 cut MT-Bench rounds by about 4 % (upper end at
1.00, 32 conversations, rounds only, no speed). D4 data was poor: 77 % target
agreement and 75 % of rows at the 512 cap.
Files: results/drafter-rollouts-v1 (summary.md, summary.json,
fullset-correctness.md, praj-logs, data-manifests),
results/drafter-rollouts-v1-fullset, results/drafter-rollouts-v1-mtbench.
Checkpoints on praj under models/target-drift/drafter-rollouts-v1 (as the chain wrote them).
No speed run (speed only on the 3090, when the user says).

## 20. Line 12: final 3090 evaluation of the stack (13 Nov)

Stack = drafter-auf (co-align-v1 checkpoint-006280) + delta-4 rule (delta-4-k1-m2-ledger).
RTX 3090 (friday), chain results/stack-3090/chain-stack-3090.sh, 14:41 to 20:16 UTC
(20:11 to 01:46 IST), 0 failures. Full report: results/stack-3090/final-report.md.

| Item | Result |
|---|---|
| Speed, auf-delta4 vs strict DFlash (3 passes, 160 prompts, 0 contaminated calls) | x1.163 [1.126, 1.200] throughput |
| Speed, auf-delta4 vs delta-4 (pinned drafter) | x1.060 [1.021, 1.099] |
| Speed, auf-strict vs strict (lossless) | x1.038 [1.031, 1.045] |
| Speed, auf-delta4 vs autoregressive | x4.62 [4.23, 5.08] |
| Accuracy, auf-delta4 vs strict (2,240 prompts) | -0.22 pt [-1.38, +0.94] (1,903 vs 1,908 correct; McNemar p 0.76) |
| Accuracy per set, auf-delta4 vs strict | gsm8k -0.45, math500 +1.00, humaneval -4.88 [-10.37, +0.61] (132 vs 140 of 164), mbpp +1.56 |
| Lossless (G4), auf-strict vs strict | 2,240 of 2,240 outputs identical |
| Rounds vs strict (full sets) | auf-delta4 x0.807, delta-4 x0.867, auf-strict x0.939 |

Earlier: praj stack x1.141 and -0.58 pt; 3090 quick 1-pass x1.162. This run confirms
the speed on the 3090 with 3 passes and adds accuracy. Weak spot: HumanEval (also
-3.05 for delta-4 alone); the interval crosses zero.
Timing note: nvidia-smi listed a stale GPU context (pid 3331875, no process, 638 MiB,
0 % utilization) during the whole run. It was ignored with SPEED_IGNORE_STALE_PIDS
(scripts/vd_v1_speed.py, only while nameless and <= 1024 MiB); it stayed at 638 MiB
in all 922 watcher samples; no other GPU process; host load <= 3.0.
Numbers checked again from records.jsonl and the grade records (same values).
