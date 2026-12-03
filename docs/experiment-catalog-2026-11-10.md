# Target Drift: catalog of all experiments, 10 October to 3 December 2026

Written on 10 November 2026 (09:20 UTC / 14:50 IST). This catalog lists every experiment of
the project in the order it was run. It takes its numbers from the result files
(JSON, CSV, TSV) where they exist, and from the narrative reports where they
do not. Each entry names the files that hold the evidence. The catalog does not
replace the detailed reports. It is the index to them.

Project: make speculative decoding with the frozen block drafter
z-lab/Qwen3-4B-DFlash-b16 faster for the target Qwen/Qwen3-4B. Most lines change
the target (LoRA or full fine-tune). Lines 7, 11, 12 and 14 trained a drafter
(record only: from 2 December 2026 the drafter stays frozen, AGENTS.md). Line 8
relaxes the verifier. Line 16 (guarded RL on the target) is the final result.
Final summary: docs/final-report-2026-12-03.md (3 December 2026). Section 32
records the release (GitHub and Hugging Face).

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
19. Line 11: drafter-rollouts-v1 (12 Nov)
20. Line 12: final 3090 evaluation of the stack (13 Nov)
21. Failure-case analysis (17 Nov)
22. Line 13: target finetune on 10 % drafter-only rollouts (18 to 20 Nov)
23. Line 9b again: F1-oldfull on the 3090 (20 Nov)
24. Line 14: drafter-led delta-4 rollouts and drafter D5 (14 to 18 Nov)
25. Line 13 preliminary runs (18 Nov)
26. Line 15: DSpark pair smoke (20 Nov)
27. File index, November lines
28. Per-position miss rate of the drafter (29 Nov)
29. Types of drafter misses: synonyms and slips (29 Nov)
29b. Meaning check of the D1 branches (30 Nov)
30. Line 16: guarded RL LoRA on the target (30 Nov to 1 Dec, PASS)
31. draft-start-v1: earlier drafter start, frozen drafter (2 Dec, NO-GO)
32. Final state and release (3 Dec)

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

(3090 re-evaluation with strict and delta-4 on 20 Nov: section 23.)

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
| 11 drafter-rollouts-v1 (Nov) | 12 Nov | drafter trained on other rollout data | best R3 rounds x0.996 | NULL |
| 12 final 3090 stack (Nov) | 13 Nov | AUF + delta-4, 3 passes | throughput x1.163 (1.126 to 1.200), -0.22 points, lossless 2240/2240 | best result |
| 13 target LoRA g8k0 (Nov) | 18 to 20 Nov | target LoRA on 10 % drafter-only rollouts | strict x1.107, -1.34 points; + delta-4 x1.185, -2.90 points | small gain, costs accuracy |
| 9b F1 on 3090 (Nov) | 20 Nov | full fine-tune, strict and delta-4 | strict x1.054, -3.35 points; + delta-4 x1.194, -5.36 points | FAIL |
| 14 D5 drafter (Nov) | 14 to 18 Nov | drafter on 40K DFlash-mix delta-4 rollouts | x1.010 vs AUF + delta-4 (n.s.); no accuracy | no gain |
| 15 DSpark smoke (Nov) | 20 Nov | other drafter (DSpark block 7) | 5.04 vs 4.51 tokens per round, 12 prompts | smoke only |
| 16 guarded RL (Nov) | 30 Nov to 1 Dec | target LoRA, RL with reward correct x (1 + ln tpr), start g8k0 | strict: tokens/round x1.030, throughput x1.039, wall x0.937, +0.18 pt; vs g8k0 +1.52 pt; lam = 0 control: draft term +1.0 % [0.0, 2.0] | PASS (pre-registered); draft term helps by a hair |
| 16 + delta-4 (Dec) | 2 Dec | RL target + delta-4 rule, pinned drafter | vs strict: throughput x1.159, wall x0.853, -0.40 pt (n.s.); vs delta-4: x1.057, +0.45 pt | PASS (pre-registered); best frozen-drafter trade |
| 15 DSpark rollouts (Nov) | 24 to 28 Nov | DSpark drafter-led rollouts (ladder, gap sweep, gap-4 40K) | share caps at about 12.5 % without loss; gap 4 keeps correctness at 9.9 % | input to W1/W3 |
| 15 DSpark W1/W3 (Nov) | 28 to 29 Nov | target LoRA, weighted loss on drafter-only tokens | W1 -1.43 pt, tokens per round x1.015; W3 -2.05 pt, x1.000 (vs DSpark base) | FAIL |
| 15 DSpark + relaxed rule (Nov) | 29 to 30 Nov | official DSpark drafter, gap-4 and delta-4 rules | dspark-g4 x1.236 vs strict, +0.09 pt, but graded sets x0.867 vs AUF + delta-4 | FAIL (pre-registered) |
| analyses (Nov) | 29 to 30 Nov | per-position misses, miss types, meaning check | no weak position; synonym ceiling x1.020; meaning judge no safety signal | NO-GO |
| 16 lam = 0 control (Dec) | 1 Dec | same RL, reward = correct only | main / lam0 tokens per round x1.010 [1.0002, 1.020]; lam0 vs strict x1.020, +0.54 pt | draft term helps by a hair |
| draft-start-v1 (Dec) | 2 Dec | earlier start of the frozen drafter | oracle 0-2 x1.048; fixed d = 1 x0.745; best online rule x0.959 | NO-GO |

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
8. (Added 3 Dec.) With the frozen drafter, a guarded-RL target LoRA (line 16,
   section 30) passes the lossless gate on the 3090: tokens per round x1.030
   [1.021, 1.039], throughput x1.039 [1.005, 1.075], wall time x0.937, accuracy
   +0.18 points [-0.89, +1.21]. With delta-4: throughput x1.159 [1.111, 1.209],
   accuracy -0.40 points [-1.52, +0.71]. The draftability term adds x1.010
   [1.0002, 1.020] (lam = 0 control).
9. (Added 3 Dec.) Target SFT on drafter-written text (lines 13 and 15) moves
   acceptance (x1.015 to x1.035) but costs 1.3 to 2.1 points. Correctness RL on
   the model's own samples wins the accuracy back.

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
   Plan written 2 Dec 2026 (not run): docs/draft-tree-probe-plan-2026-12-02.md
   (offline top-K tree probe on the draft-start-v1 prompts, then verify-width
   timing in an exclusive window).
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

## 21. Failure-case analysis of the trained models (17 Nov)

No new run. CPU analysis of the saved full-set outputs (friday). Report: docs/failure-analysis-2026-11-17.md.
Script: scripts/failure_analysis.py. Files: results/failure-analysis (summary.json, cases.json, index.html).

| Item | Result |
|---|---|
| Target adapters, benchmark blocks | 0 of 11 above x1.004; lost blocks grow faster than gained blocks (325 to 1,102 lost) |
| Full fine-tune (F1) | 184 prompts lost, 91 gained; 87 % of the lost prompts have a wrong result in the correct form |
| Trained drafter, strict, 3090 | misses 120,873 to 110,032; 44,322 repaired, 33,792 new; 60 % of the misses are the first token of a word |
| Trained drafter, prompts with more checks | 246 of 2,240 (GSM8K 5 %, MATH-500 16 %, HumanEval 23 %, MBPP 25 %) |
| Relaxed rule, 8 systems | 85 to 95 lost, 71 to 83 gained; GPU change alone: 56 lost, 44 gained |
| Fragile prompts, 6 systems on praj | 53 prompts lost by 4 or more systems (0.1 expected if random); 18 lost by all 6 |
| Fix checks (report section 7, scripts/failure_fix_checks.py) | HumanEval lost > gained in 8 of 8 relaxed runs (final 14 / 6); first let-through token before the code: 150 lost / 96 gained, inside the code: 15 / 27 (8 runs together); strict on HumanEval only (post hoc): +0.13 pt, checks x0.820; 16 of 53 fragile prompts also flip with the GPU alone |
| Proposals, not run | strict rule until the code block opens (code prompts); drafter training on the 40K dflash5 rollouts (later run: section 24); probe of the drafter's second choice at word starts |

## 22. Line 13: target finetune on drafter-led rollouts, 10 % drafter-only tokens (18 to 20 Nov)

- **Rollouts (praj).** Original DFlash drafter (Qwen3-4B-DFlash-b16) leads, the target checks with rule
  relax-g8-k0-open (gap 8 nats, no next-token check, open budget). Rule sweep on 256 pilot prompts first
  (results/dflash5-free/rule-sweep.md): with the next-token check (k_min 1) the drafter-only share stays at
  2.3 to 3.9 %; g8-k0 gives 10.3 % with clean text (loops 7.8 %); g16-k0 breaks (67 % loops).
  Full run dflash5-g8k0: 40,000 dflash5-v1 prompts, cap 2048, 18 Nov 23:57 to 19 Nov 23:19 IST, failed 0;
  35.6M output + 9.2M prompt = 44.8M tokens; drafter-only 10.3 %; 86.1 % completed.
- **Finetune (friday).** LoRA narrow64 (r64, layers 34-35), plain SFT, LR 1e-4, 2 epochs, rows cut at the cap
  left out (34,106 rows), 8,527 steps, 19 Nov 13:13 to 20 Nov 01:47 IST. Adapter
  models/target-drift/d5-target-sft/g8k0; wandb d5-target-sft-g8k0. Held-out eval: CE 0.501 -> 0.397,
  token match 87.05 % -> 87.05 %, KL 0.093.
- **3090 evaluation** (results/d5g8k0-3090/report.md; 20 Nov 02:14 to 05:58 IST, failed 0). Strict DFlash,
  pinned drafter, finetuned target vs original target (28 Oct strict records, identity re-checked 8/8):
  - tokens per round x1.035 [1.024, 1.046] on 2,240 prompts (x1.016 [1.010, 1.022] on 1,371 prompts with
    length within 10 %); rounds x0.973; length x1.006 (not a length effect).
  - throughput x1.110 [1.046, 1.183] vs hook-strict on 160 prompts, 3 passes, 0 contaminated calls; but the
    speed set length is x1.073 and wall time x0.966 [0.917, 1.026] (n.s.); per set gsm8k x1.039, math500 x0.998,
    mt-bench x1.252.
  - accuracy -1.34 points [-2.41, -0.31], McNemar p 0.018 (83.84 % vs 85.18 %); HumanEval -5.49 (131 vs 140).
- **Verdict.** First target-side acceptance gain that is clearly above noise (earlier target lines: x1.004,
  x1.008), but small and it costs accuracy. Weaker than the drafter-side stack (x1.163, -0.22 pt).
- **Relaxed rule (delta-4) on the finetuned target, 3090 (20 Nov 12:39-16:32 IST, failed 0).** Folder
  `results/d5g8k0-relax-3090` (report.md, summary.json). Pinned (frozen) DFlash drafter; LoRA target + delta-4-k1-m2-ledger,
  2240 prompts; baselines reused (28 Oct base strict and base delta-4; smoke identity 8/8 for base delta-4); speed
  arms strict, hook-strict, delta-4, d5g8k0-strict, d5g8k0-delta4, 3 passes, 160 prompts, 0 contaminated calls.
  - finetuned + delta-4 vs original + delta-4: tokens/round x1.026 [1.016, 1.035] (length-matched x1.012); drafter-only
    share 2.29 % vs 2.22 %; accuracy -2.05 points [-3.21, -0.89], p 0.00075 (82.28 % vs 84.33 %; math500 -4.40);
    throughput x1.080 [1.027, 1.142], wall time x0.922, length x0.997 (gain mostly mt-bench x1.18; graded sets ~x1.00).
  - finetuned + delta-4 vs original strict (full stack): throughput x1.185 [1.129, 1.245], wall time x0.861;
    tokens/round x1.161; accuracy -2.90 points [-4.15, -1.65], p 6e-6.
  - same window: original delta-4 vs strict x1.097 (equal to 13 Nov). Drafter-side stack (AUF + delta-4) stays better:
    x1.163 for -0.22 points.
  - **Verdict.** The relaxed rule stacks on the finetuned target (x1.185), but the accuracy costs add up (-2.9 pt).
    Not a useful trade against the drafter-side stack.
- **praj repeat of E8 (20 Nov 12:10-13:28 IST, failed 0).** Folder `results/e8-g8k0` (e8-fullset-correctness.md,
  praj-rounds.md, block-replay/summary.md). Both targets run again on the praj Blackwell GPU (paired, same GPU).
  - block replay: benchmark cache x1.017 [1.011, 1.022], dev cache x1.011 [1.003, 1.019]; zero-adapter control x1.001
    and x1.002 (the GPU change alone is small). mt-bench x1.046 is the largest set.
  - full set, strict, pinned drafter: tokens per round x1.034 [1.023, 1.045], rounds x0.972, length x1.005;
    accuracy -1.8 points [-2.9, -0.8], McNemar p 0.001 (83.9 % vs 85.7 %); humaneval -6.1, math500 -3.2.
  - Agrees with the 3090 result (x1.035, -1.34 points). Same verdict.
- **gp2 opening probe (praj, 20 Nov 13:28-15:44 IST, failed 0).** Folder `results/gp2-opening-probe` (summary.md).
  600 prompts x 9 arms (greedy opening + 8 sampled 32-token openings, then greedy strict continuation).
  Chat+stem, guarded: held-out x1.007 [0.991, 1.023]; oracle x1.099 (upper bound, selection noise); persistence
  r 0.03 (the best opening of a prompt does not stay best). All sets: held-out x1.001. **Decision NO-GO**: the
  start of the answer does not make the rest easier to draft. Confirms G-P (28 Oct, x1.013).

## 23. Line 9b again: F1-oldfull (full finetune) on the 3090, strict and delta-4 (20 Nov)

- **What.** The 29 Oct full finetune of the target (section 12.2; all 36 layers, trained on praj) evaluated again
  on the friday 3090 with the pinned (frozen) DFlash drafter, with the strict rule and with delta-4-k1-m2-ledger.
  Checkpoint copied from praj flowdrift (sha256 match; shard1 9e0deb47..., shard2 2dc2dbd8...) to
  models/target-drift/overnight-1029/F1-oldfull. Baselines reused: 28 Oct 3090 strict and delta-4 records
  (smoke identity 8/8 for each). Folder `results/f1-3090` (report.md, summary.json, f1-fullset-correctness.md);
  outputs `results/f1-3090-fullset`, `results/f1-3090-speed`.
- **Dates.** 20 Nov 17:23 to 22:20 IST, failed 0. Full set 17:25 to 19:47 IST; speed 19:55 to 22:19 IST
  (exclusive, 3 passes, 160 prompts, 2,880 calls, 0 contaminated; hook-strict identity 576/576).
- **Finetuned + strict vs original + strict** (2,240 prompts):
  - accuracy -3.35 points [-4.78, -1.92], McNemar p 5e-6 (81.83 % vs 85.18 %); humaneval -14.0 (117 vs 140),
    gsm8k -3.1, math500 -2.2, mbpp 0.0. (praj 29 Oct: -4.15 points.)
  - tokens per round x1.034 [1.024, 1.044] (length-matched x1.031); rounds x0.900; length x0.931.
  - throughput x1.054 [1.010, 1.101], wall time x0.902, length x0.951.
- **Finetuned + delta-4 vs original + delta-4:**
  - accuracy -4.51 points [-5.98, -3.08], p 1e-9 (79.82 % vs 84.33 %); gsm8k -4.8, math500 -3.8, humaneval -7.9.
  - tokens per round x1.021 [1.011, 1.031] (length-matched x1.016); drafter-only share 2.21 % vs 2.22 %;
    rounds x0.938; length x0.958.
  - throughput x1.088 [1.038, 1.138], wall time x0.864.
- **Full stack (finetuned + delta-4) vs original strict:** throughput x1.194 [1.147, 1.239], wall time x0.807;
  tokens per round x1.155; accuracy -5.36 points [-6.88, -3.84], p 3e-12.
- **Same window:** original delta-4 vs strict x1.097 (equal to 13 Nov and to the LoRA run).
- **Checked in the main thread** from the raw records: pass counts, tokens per round (7.825 / 7.665 / 7.001 /
  6.773), drafter-only shares and the four throughput ratios (per call, median over passes) agree with report.md.
- **Verdict.** FAIL, same as 29 Oct. The full finetune gives the highest stack speed so far (x1.194), but most of
  the gain is shorter answers (length x0.93 to x0.96), and the accuracy cost is the largest of all target lines
  (-3.4 pt strict, -5.4 pt stacked). The drafter-side stack (AUF + delta-4: x1.163, -0.22 pt) stays the best trade.
  Target-side lines compared: LoRA g8k0 + delta-4 x1.185 for -2.90 pt; F1 + delta-4 x1.194 for -5.36 pt.

## 24. Line 14: drafter-led delta-4 rollouts on the DFlash data mix and drafter D5 (14 to 18 Nov)

- **Question.** Does the drafter keep more tokens per round when it trains on a larger, DFlash-style prompt mix
  (drafter leads, the target checks with delta-4)?
- **Prompt sets (CPU, friday).** Nemotron Post-Training V2 English (chat, code, math, stem) + CodeAlpaca-20k,
  downloaded 14 Nov (data/target-drift/hf/raw, manifest-2026-11-14.json). The DFlash paper gives no per-subset
  ratio, so the mix is proportional to the source sizes. dflash10-v1 = 80,000 train prompts (chat 35,434, stem
  20,039, math 13,518, code 9,879, CodeAlpaca 1,130) + the 48 co-align-v1 dev rows; prompt cap 1,024 tokens,
  dedup, 13-gram decontamination against GSM8K, MATH-500, HumanEval, MBPP and MT-Bench
  (scripts/dflash10_prompts.py; results/dflash10-rollouts/README.md). dflash5-v1 = the first 40,000 train rows
  of dflash10-v1 (user, 15 Nov: "5 % of the dflash rollouts"; scripts/dflash_prefix_subset.py).
- **Rollouts dflash5-delta4 (15 to 17 Nov).** Pinned DFlash-b16 drafter, rule delta-4-k1-m2-ledger, cap 512.
  The run moved between harshajarvis and friday five times because other users stopped the jobs (resumed each
  time from the saved shards; checksums matched at each copy). The 80K run (dflash10-delta4) was stopped at 685
  rows. Done 17 Nov 21:04 IST on friday: 40,048 rows (40,000 train + 48 dev), 17.63M output tokens (mean
  440.7), tokens per round 4.74, 2.68 admissions per 100 tokens; 25,578 rows (64 %) at the 512 cap.
- **Cap fix (17 Nov).** Sample of 64 cut prompts at cap 2048: 59/64 complete, mean 1,114 tokens, first 512 tokens
  equal to the old rows 64/64. Regeneration of the 25,539 cut rows at cap 2048 started on friday, then on praj
  (flowday, 6 and then 8 workers; 8 workers were not faster: 333 against 353 tok/s, the GPU compute is the
  limit). Stopped 18 Nov about 16:20 IST at the user's request. At least 8,775 regenerated rows existed at
  08:04 IST (used for D5-new; friday 1,840, praj rest 458, the rest from rest2); the final count was not recorded
  before the deletion.
  Code: scripts/dflash_replace_capped.py, tests/test_dflash_capfix.py.
- **Drafter training on harshajarvis.** Same recipe as drafter-auf (AUF loss, LR 1e-4, seed 17, pinned init,
  labels = target argmax), configs/dflash5-v1.json, results/dflash5-train/run-harshajarvis.sh.
  - D5-drafterled: dflash5-delta4 at cap 512, 39,947 rows, 3 epochs, 29,960 steps, 18 Nov 01:00 to 07:58
    IST. Dev decode tokens per round (18 dev prompts): 5.81 at the start, best 5.90 at step 7,500, 5.86 at
    the end. Log /home/vipen/Documents/viplol/logs/dflash5-train-harshajarvis.
  - D5-new: snapshot with 8,775 cut rows replaced by the cap-2048 rows; ended 18 Nov 16:05 IST; dev best 5.94 at
    step 12,500, late steps 5.77 to 5.81 (D5-drafterled 5.83 to 5.90). No sign of a gain; not evaluated on the 3090.
  - Checkpoints on friday: models/target-drift/dflash5-v1/{D5-drafterled, D5-new}.
- **3090 speed of D5-drafterled checkpoint 7,500 (18 Nov, results/d5-3090).** Exclusive, 160 prompts, 3 passes,
  2,880 calls, 0 contaminated; speed run 13:15 to 15:40 IST. Recomputed in the main thread from records.jsonl
  (per call, median over passes):

  | Pair | Throughput | Tokens per round (pass 0) |
  |---|---:|---|
  | d5old-delta4 / strict | x1.175 | 6.166 / 5.221 |
  | auf-delta4 / strict | x1.163 (same as 13 Nov) | 6.107 / 5.221 |
  | d5old-delta4 / auf-delta4 | x1.010 [0.986, 1.034], n.s. | |
  | d5old-strict / strict | x1.028 | 5.388 / 5.221 |
  | d5old-strict / auf-strict | x0.991 (gsm8k x0.949) | 5.388 / 5.438 |

  The full set of d5old-delta4 was stopped at the user's request (18 Nov 16:20 IST) at gsm8k 1,319/1,319 and
  math500 176/500; it is not graded, so there is no accuracy result for D5.
- **Data deleted (18 Nov ~16:20 IST, user request).** User: "delete all the target rollout data, we need rollouts
  from drafter". The delta-4 rows are 97.3 % target top-1 tokens, so they count as target rollouts. All
  *-delta4 answer sets were deleted on friday, praj and harshajarvis. Kept: prompt sets, capfix id lists, the D5
  checkpoints.
- **Verdict.** NO GAIN. A 5x larger and more varied prompt set did not beat drafter-auf (x1.010, n.s.). The
  drafter-side stack AUF + delta-4 (x1.163, -0.22 pt) stays the best result.

## 25. Line 13 preliminary runs: drafter free run, short delta-4 rollouts and stream SFT (18 Nov)

These runs came before the 10 % drafter-only line (section 22).

- **Free-run pilot (praj, 18 Nov 16:38 to 16:49 IST, failed 0).** Run dflash5-free-pilot: 256 dflash5-v1 prompts,
  pinned drafter, free mode (all draft tokens accepted; the target gives only features and the bonus token),
  cap 2048. 237/256 (93 %) at the cap; every capped row loops; median loop start at token 83; only 26K of 488K
  output tokens come before the first repeated 16-gram, and that text is broken. Target agreement 89 %.
  Sizing: 42M tokens (5 % of the estimated DFlash token count) would need about 20,658 prompts
  (results/dflash5-free/size.json). Verdict: the text is not usable for SFT; full run not launched.
- **dflash5-pinned-delta4 (praj, 18 Nov 17:05 to 19:06 IST).** Pinned drafter, delta-4, cap 2048. Stopped at
  2,774 rows because the drafter-only share was only 2.3 % (user: "only 3% is drafter token, very low").
- **Rule sweep (praj, 18 Nov 19:11 to 22:34 IST).** Section 22 and results/dflash5-free/rule-sweep.md: with
  k_min 1 the drafter-only share stays at 3.2 to 3.9 %; g8-k0 gives 10.3 % with clean text; g16-k0 loops (67 %).
  Loop-guard rules (configs/vd-v1/relax-*-lg8.json; admission.py loop_guard, tests/test_loop_guard.py) were
  prepared but not run.
- **Stream SFT d5-target-sft-stream (friday, 18 Nov 18:58 to 19:36 IST).** LoRA narrow64 (layers 34-35), LR 1e-4,
  trained while the rows arrived, on the 2,774 dflash5-pinned-delta4 rows only (686 steps); eval KL 0.085.
  Stopped when the rollout run changed; not evaluated. Code scripts/d5_target_stream_sft.py,
  results/d5-target-sft/run-friday.sh; wandb run 1f5686d898be.
- **Stopped chain lora-target-3090 (20 Nov 12:47 to 12:48 IST).** A second eval chain for the g8k0 LoRA (block
  replay, full set, speed) from another session. Stopped by hand after 11 of 160 block-replay prompts because the
  d5g8k0-relax-3090 chain used the GPU. No result; the d5g8k0-3090 and d5g8k0-relax-3090 runs (section 22) cover it.

## 26. Line 15: DSpark drafter pair, GPU smoke test (20 Nov)

- **What.** Official DeepSeek DSpark drafter for Qwen3-4B (deepseek-ai/dspark_qwen3_4b_block7, rev 3457dff1;
  models/dspark_qwen3_4b_block7, 1.39B parameters, block 7). Official code github.com/deepseek-ai/DeepSpec
  (rev 005e03b8, MIT; third_party/deepspec, configs/deepspec-source.json) ported to transformers 4.57
  (scripts/dspark_model.py, scripts/dspark_speculation.py; tests/test_dspark.py pass on the CPU, including
  parity with the upstream code). No official block-16 DSpark exists.
- **Smoke (friday 3090, 20 Nov 16:41 to 16:44 IST, exit 0).** results/dspark-smoke (smoke.json, smoke.log).
  12 prompts (3 each of gsm8k, math500, humaneval, mt-bench), cap 512, greedy strict, no timing.
  - Committed tokens per target round: DSpark 5.04, DFlash-b16 4.51 (same 12 prompts).
  - Output identical to the plain target output: DSpark 5/12, DFlash 6/12 (similar rate for both drafters; not
    checked further).
  - DSpark per-position acceptance 0.85 to 0.88; confidence head mean 0.93 on accepted tokens, 0.68 on the first
    rejected token.
- **Verdict.** The port runs on the GPU. 12 prompts are too few to rank the drafters. Not done: full set, speed,
  and the fair pair deepseek-ai/dflash_qwen3_4b_block7 (same training data as DSpark).

## 26b. Line 15: DSpark vs DFlash free rollouts, 6 prompts (21 Nov)

- **What.** User request 21 Nov: show that the DSpark drafter writes better free rollouts. Each drafter writes
  alone (free mode as dr_v1_collect --mode free: all drafts kept, no check; the target reads each block and adds
  1 bonus token). Greedy, cap 2,048. Script scripts/free_rollout_compare.py. Folder results/dspark-free-compare
  (dspark-free.json, dflash-free.json, run logs).
- **Prompts.** 6 rows of dflash5-free-pilot-v1 (same input_ids as the 18 Nov DFlash free pilot): coal/acid rain,
  haunted mansion, quaternion C#, cell wall, log limit (the deck examples of slides 4-5) and mbpp:train:102.
- **Arms.** dspark-k7 (official deepseek-ai/dspark_qwen3_4b_block7, 7 drafts per round); dflash-k15 (pinned
  DFlash-b16, 15 drafts); dflash-k7 (DFlash-b16, first 7 drafts only: the same target share as DSpark).
- **Dates.** friday 3090, 21 Nov 01:11 to 01:15 IST, GPU shared with another user's job (11.8 GB, not ours). The
  first DSpark attempt ran out of memory at load (target + DSpark did not fit in 11.4 GB). Fix: DSpark
  embed_tokens and lm_head are bit-identical to the Qwen3-4B tied embedding (checked in the script before
  sharing), so the DSpark arm uses the target tensors and reads its state on the CPU. Numbers are unchanged.
- **Result** (loop = distinct 32-gram ratio of the last 512 tokens < 0.5; stop = a stop token within the cap):

| Arm | Stop on their own | Loop | Mean output tokens |
|---|---:|---:|---:|
| dflash-k15 | 1 / 6 | 5 / 6 | 1,709.5 |
| dflash-k7 | 2 / 6 | 5 / 6 | 1,590.7 |
| dspark-k7 | 4 / 6 | 2 / 6 | 924.2 |

  DSpark loops on cell wall and log limit; its other answers are readable with small slips ("acid rainwater
  vapor"). The share of drafts equal to the target argmax is high for looping text (the target also follows a
  loop), so it is not used as a quality measure. dflash-k15 is not token-identical to the 18 Nov pilot (first
  differences at tokens 1 to 42; that run used the batched collector), but the text is of the same kind.
- **Verdict.** Supports the DSpark proposal (fewer loops in free runs, also at an equal block size). 6 prompts
  only: the 256-prompt pilot is the real test. Deck slide 17 (dspark-free).

## 26c. Line 15: DSpark vs DFlash free rollouts, 256 pilot prompts on praj (21 Nov)

- **What.** User 21 Nov: "run the rollout on praj, and copy the data". Same script and arms as section 26b
  (scripts/free_rollout_compare.py: dspark-k7, dflash-k15, dflash-k7; free mode, greedy, cap 2,048) on the 256 train
  prompts of dflash5-free-pilot-v1 (the slide-4 pilot set; prompts.jsonl sha256 fb6fa483..., same on praj).
- **Run.** praj RTX PRO 6000 (Slurm job 1526, GPU shared: about 71 GB in use by other work), flowday only, env specrnn
  with pylibs (transformers 4.57.6, torch 2.13). Two processes under the overnight GPU lock: A = dflash shard 0/2;
  B = dspark (all), then dflash shard 1/2. 21 Nov 01:38 to 02:22 IST, all exits 0. Files:
  results/dspark-free-compare/run-praj.sh, push-to-praj.sh, pull-from-praj.sh, praj-logs/.
- **Copied back to friday (master).** Records data/target-drift/dspark-free-compare/{dspark.shard0of1,
  dflash.shard0of2,dflash.shard1of2}.jsonl (+ .meta; sha256 equal to praj). Merged here (CPU):
  results/dspark-free-compare/dspark-free-256.json and dflash-free-256.json.
- **Check.** dflash-k15 is token-identical to the 18 Nov praj pilot (dflash5-free-pilot) on 256 of 256 prompts.
  The friday 6-prompt run (26b) differed from it, and friday vs praj DSpark outputs differ after 16 to 111 tokens:
  free runs follow small GPU numeric differences (quaternion: no loop on friday, loop on praj).
- **Result** (256 prompts; clean = a stop token within the cap and no loop):

| Arm | Clean | Loop | At cap | Mean output tokens | Median loop start (16-gram) |
|---|---:|---:|---:|---:|---:|
| dflash-k15 | 19 (7.4 %) | 237 (92.6 %) | 237 | 1,906.8 | 83 |
| dflash-k7 | 80 (31.3 %) | 172 (67.2 %) | 176 | 1,559.4 | - |
| dspark-k7 | 139 (54.3 %) | 105 (41.0 %) | 116 | 1,273.7 | 159 |

  Per domain, clean / prompts: dspark chat 51/112, code 15/32, math 19/51, stem 54/61; dflash-k7 chat 23/112,
  code 12/32, math 19/51, stem 26/61; dflash-k15 chat 14/112, code 2/32, math 0/51, stem 3/61.
  Paired with dflash-k7: dspark clean and dflash-k7 not on 77 prompts, the reverse on 18.
- **Verdict.** DSpark free runs loop much less than DFlash, also at the same block size (41 % vs 67 %), and loops
  start later. But 4 in 10 DSpark answers still loop, so a loop guard is still needed for drafter-written data.
  The 6-prompt test (26b, 2/6 loops) was optimistic. Deck slide 17 updated to these numbers.

## 26d. Line 15: DSpark drafter-led rollouts, plan and code (23 Nov, not run)

- **What.** User 23 Nov: "let's plan new rollout for dspark pair on praj", then "Yes, write the code". Goal from the
  deck final plan: 20 % to 30 % drafter-only tokens without loops, with the official DSpark drafter. Plan
  docs/dspark-rollouts-plan-2026-11-23.md.
- **Fact found (CPU, from 26c records).** The 139 clean DSpark free rows (stop token, no loop) have 20.5 % drafter-only
  tokens (target agreement 76.7 %); all 256 rows 10.4 % (loops raise the agreement). DFlash-k7 clean rows: 23.6 %
  (80 rows). Thus the work is to stop the DSpark loops, not to find more mismatches.
- **Code (friday, CPU tests only).** dspark_speculation.dspark_generate (official DFlash loop + DSpark proposals +
  admission hook, verify block 8); dr_v1_collect --drafter-kind dspark; chain-praj.sh DRAFTER_KIND; new rule
  configs/vd-v1/relax-ginf-k0-lg8.json; GPU parity script scripts/dspark_rollout_parity.py; wrappers in
  results/dspark-rollouts. tests/test_dspark_rollouts.py 21 pass; full suite 585 passed, 1 skipped.
- **Planned, not run.** Smoke + parity on praj; step A sweep on the 256 pilot prompts (relax-g8-k0-open,
  relax-g12-k0-open, relax-g16-k0-open, relax-g16-k0-lg8, relax-ginf-k0-lg8); rule pick: loops <= 10 %, completed
  >= 85 %, then the most drafter-only tokens (stop if none >= 20 %); step B 40,000 dflash5-v1 prompts, cap 2,048.
- **Ladder plan (24 Nov 18:30 IST, plan only).** User: "small set of rollouts from 10% drafter only, 20%, 30%, 50%,
  60%, 80% and check the quality of the text". Greedy DSpark tops out near 20 % (clean rows 20.5 %, per-row p90
  36 %), so 30 % to 80 % need drafter sampling (recommended) or a forced second choice. Arms L0, L10, L20 (greedy),
  L20s, L30, L50, L60, L80 (sampled; ledger cap = level), 128 pilot train + 48 dev prompts. Pass rule fixed before
  the run (loops, completed, blind grade, GSM8K + MBPP). Replaces step A. Plan docs/dspark-ladder-plan-2026-11-24.md.
- **Ladder code (24 Nov, user "Yes, write it").** Drafter sampling in DSparkDraft.propose / dspark_generate
  (draft_temperature; target greedy), rules ladder-p10..p80, scripts/dspark_ladder.py, ladder_score.py, ladder_quality.py,
  results/dspark-ladder. tests/test_dspark_ladder.py 22 pass; full suite 607 passed, 1 skipped. Not pushed, not run.
- **Ladder run (praj, 24 Nov 19:54-21:20 IST, user "run it on praj", failed 0).** 8 arms x 176 prompts. T check: T 1.0 /
  1.5 / 2.0 give 20 / 47 / 79 % share. Measured share L10 8.7 %, L20 12.5 %, L20s 18.2 %, L30 27.8 %, L50 49.7 %,
  L60 59.6 %, L80 78.1 %. Correct of 32: L0 20, L10 13, L20 15, L20s 12, L30 10, L50 4, L60 1, L80 0. Blind grade (1-5):
  L0 4.17, L10 3.17, L20 2.42, L20s 2.92, L30 2.42, L50-L80 1.1-1.2. Drafter-only tokens: target NLL ~7 nats at L10
  (no gap limit in the ladder rules). **Verdict: no level passes; only the target's own text.** Plan doc section 8,
  results/dspark-ladder/quality.md, samples.html; data friday data/target-drift/dspark-ladder.
- **Gap ladder (praj, 24 Nov 21:58-22:31 IST, user "Yes, run gap ladder", failed 0).** Greedy, gap 4 or 8 nats, cap 10 /
  20 %: share G4-10 7.6 %, G4-20 9.7 %, G8-10 8.3 %, G8-20 12.3 %. Correct of 32: L0 20, G4 21 / 21, G8 19 / 20.
  Drafter-only NLL 2.1 (gap 4), 3.2 (gap 8) against 7.1 without a gap limit. Blind grade (one grader, same 12 prompts):
  L0 3.83, G4-10 3.67, G8-10 3.67, G4-20 3.50, G8-20 3.33. **Verdict: the gap limit keeps correctness at the L0 value;
  share stays at 8 to 12 %; 20 % is not reached.** Absolute grade rule fails also for L0 with this grader. Plan doc
  section 9, results/dspark-ladder/gap/.
- **Full run G8-20 (friday RTX 3090, launched 25 Nov 17:58 IST, user "run the full run with G8-20 on friday").**
  Rule configs/vd-v1/ladder-g8-p20.json, dflash5-v1 prompts (40,000 train), cap 2,048, 2 processes. Launch file
  results/dspark-rollouts/full-g8-p20-friday.sh; logs logs/dspark-g8-p20; data data/target-drift/dspark-g8-p20.
  Smoke OK (18:00 IST; 11.2 admissions per 100 tokens, 6.5 tokens per round). Collect start 18:00 IST, about
  7-8 s per prompt per process, estimate 38-46 h (end about 27 Nov 08:30-16:30 IST). At 6,615 rows: share 11.6 %,
  loops 8.2 %, completed 85.7 %. **PAUSED 26 Nov 01:13 IST at 6,744 / 40,000 rows** (user: "pause the rollout and run
  the sweep"); resume = launch the same file. Plan doc section 10.
- **Gap sweep (friday, 26 Nov, user "pause the rollout and run the sweep").** L0 + gap 2/4/6/8/12/16, cap 30 %, greedy;
  128 pilot train + 48 dev + 150 new reference rows (182 with answers). Run 01:22-03:06 IST, 2,282 rows, failed 0.
  Share (train prompts) S2 6.9, S4 9.9, S6 11.9, S8 12.7, S12 12.5, S16 12.4 %; loops 5.5 / 6.2 / 7.8 / 10.2 / 16.4 /
  24.2 % (L0 2.3 %). Correct of 182 paired with L0 (135): net +3, 0, -6, -11 (p 0.007), -2, -13 (p 0.011). Blind grade
  L0 3.67, S2 3.42, S4 3.17, S6 3.33, S8 2.92, S12 2.83, S16 2.00. **Verdict: share stops at ~12.5 %; gap 8 (the
  paused run) loses correctness; gap 4 = best trade (9.9 %, correct = L0).** Plan doc section 11,
  results/dspark-ladder/gapsweep/.
- **Full run gap 4 (friday, launched 26 Nov 03:22 IST, user "start gap 4 rollout on friday and we will give more
  weigh to drafter-only tokens").** Rule configs/vd-v1/sweep-g4-p30.json, dflash5-v1 (40,000), cap 2,048, 2 processes;
  launch file results/dspark-rollouts/full-g4-p30-friday.sh; data data/target-drift/dspark-g4-p30; logs
  logs/dspark-g4-p30. Smoke OK (8.8 admissions per 100 tokens). Estimate end 27 Nov 16:30 IST to 28 Nov 04:30 IST.
  Status: DONE 27 Nov 23:24 IST (44 h), 40,000 rows merged, failed 0. Share 9.4 % (10.7 % in the 35,039 rows kept
  after the cut/loop filter), loops 5.8 %, completed 88.0 %, 6.03 tokens per round. Math 65.5 % completed, code 19.5 %
  loops. Training plan: weighted loss, more weight on drafter-only tokens. Plan doc sections 12, 12.2.
- **Weighted-loss trainer (code only, 26 Nov 03:50 IST, user "Yes, write it").** d5_target_stream_sft.py
  `--drafter-weight W` (sum(w*CE)/sum(w); W=1 = old loss bit for bit), drafter-only positions from the rollout record
  (exact against dspark_generate on a tiny model), `--drop-loops`, eval match at drafter-only / other positions.
  Runner results/dspark-g4-sft/run-friday.sh (W default 3). Tests 27 pass; suite 626 passed. NOT RUN. Plan doc 12.1.
- **Weighted-loss training W = 3 (friday, launched 28 Nov 01:15 IST, user "dspark rollout is done, start training the
  target model with higher weightage for drafter only tokens").** results/dspark-g4-sft/run-friday.sh as written:
  LoRA r64 layers 34-35, lr 1e-4, 2 epochs, W 3. Data: 34,706 trainable rows (4,769 cut, 148 loop rows dropped,
  377 held out), 25.1 M response tokens, 10.7 % drafter-only. Out models/target-drift/dspark-g4-sft/w3, logs
  logs/dspark-g4-sft, wandb run 19c31d1a5d4b. Step 0: base match at drafter-only positions 1.7 %, at other
  positions 99.6 % (positions correct). 1.75 s per step, about 4.5 h, end about 05:45 IST. W = 1 control queued
  01:39 IST (user "Queue W=1 after"; results/dspark-g4-sft/queue-w1-after-w3.sh, starts only if W = 3 completes;
  out models/target-drift/dspark-g4-sft/w1), expected 05:45-10:30 IST. Plan doc 12.3.
  **DONE:** W = 3 01:15-05:59 IST, W = 1 06:01-10:44 IST, 8,677 steps each. Held-out eval (64 rows, teacher forced):
  argmax = drafter token at drafter-only positions base 1.7 %, W = 1 26.6 %, W = 3 35.0 %; argmax = own greedy
  token at other positions base 99.6 %, W = 1 97.1 %, W = 3 95.4 %; KL to base W = 1 0.076, W = 3 0.102; eval ce
  0.348 -> 0.289 (W = 1), 0.308 (W = 3). W = 3 moves more toward the drafter and drifts more. 3090 eval next.
- **3090 eval with the DSpark drafter (friday, launched 28 Nov 15:35 IST, user "queue the 3090 eval after both runs
  finish").** New: vd_v1_fullset.py --drafter-kind dspark, DSpark spec arms in ov_b2_speed.py (suite 638 passed).
  Strict rule. Full sets dspark-base / W3 / W1 (2,240 prompts each); speed 3 passes in two processes (A: ar, strict
  DFlash, dspark-base, dspark-w3; B: strict, dspark-base, dspark-w1). Smoke: DSpark base vs 28 Oct DFlash strict
  identical 1 of 8, all 7 differences BF16 near-ties (verify width 8 vs 16), so compare adapters only with
  dspark-base. Smoke throughput DSpark x0.85 of DFlash. Files results/dspark-g4-3090 (README, chain, report).
  DONE 29 Nov 00:25 IST, failed 0. **Result: FAIL.** W3 / base: accuracy -2.05 pt (p 0.0008), tokens per round
  x1.000 (length matched x0.981), length x1.054, speed-set throughput x1.039 but wall time x0.978. W1 / base:
  -1.43 pt (p 0.013), tokens per round x1.015 (length matched x0.999), throughput x1.054, wall time x1.003.
  W3 / W1: tokens per round x0.986, -0.62 pt (n.s.). Extra weight does not help; target drift cancels the gain.
  Base DSpark vs DFlash strict: tokens per round x0.914, throughput x0.972 (n.s.). Plan doc 12.4,
  results/dspark-g4-3090/report.md.
- **Why no gain (analysis, 29 Nov IST, no new run).** Teacher-forced held-out eval: drafter-only match 1.7 % (base)
  to 26.6 % (W1) / 35.0 % (W3); own-token match 99.6 % to 97.1 % / 95.4 %. As a share of all tokens: W1 gain +2.8 %,
  loss -2.2 %; W3 gain +3.7 %, loss -3.7 %; this matches the measured x1.015 / x1.000. Ceiling from the gap sweep
  (S4 vs L0, same drafter): x1.43 tokens per round on the train prompts. The data holds the gain; the LoRA cannot learn
  the drafter tokens without changing its own tokens elsewhere. Plan doc 12.4.
- **DSpark + relaxed rule at decode time on the 3090 (prepared 29 Nov IST; launched 29 Nov 23:10 IST, user "Launch now").** User "Prepare it". No
  training: base target, official DSpark drafter, full sets dspark-g4 (rule sweep-g4-p30) and dspark-d4 (rule
  delta-4-k1-m2-ledger); speed in one process with strict, delta-4, auf-delta4, dspark-base, dspark-g4, dspark-d4.
  Pre-registered PASS: speed vs auf-delta4 CI lower end > x1.00 and wall time < x1.00; accuracy vs DFlash strict
  >= -1.0 pt (lower end >= -2.0); no set < -3.0 pt (the bar itself has humaneval -4.88). About 6.1-6.6 h.
  Files results/dspark-relax-3090, scripts/dspark_relax_3090_report.py, tests/test_dspark_relax_3090.py. Plan doc 13.
  DONE 30 Nov 04:57 IST, failed 0. **Result: FAIL (pre-registered (a)).** dspark-g4: accuracy 85.27 % (+0.09 pt vs
  strict), speed x1.236 vs strict, x1.063 [0.991, 1.135] vs auf-delta4 (wall x0.928); the gain is MT-Bench only
  (x1.387 vs auf-delta4); on the 4 graded sets x0.867 vs auf-delta4. dspark-d4: +0.00 pt, x0.914 vs auf-delta4,
  x0.970 vs DFlash delta-4 (n.s.). MT-Bench quality not graded. Plan doc 13.1, results/dspark-relax-3090/report.md.

## 27. File index, November lines

| Line (section) | Documents | Result directories |
|---|---|---|
| 11 (19) | docs/drafter-rollouts-v1-plan-2026-11-11.md | results/drafter-rollouts-v1*, results/drafter-rollouts-v1-smoke |
| 12 (20) | results/stack-3090/final-report.json | results/stack-3090, results/stack-3090-fullset, results/stack-3090-fullset-smoke, results/stack-3090-speed, results/stack-3090-speed-smoke |
| failure analysis (21) | docs/failure-analysis-2026-11-17.md | results/failure-analysis |
| 13 (22, 25) | docs/e8-praj-and-opening-probe-2026-11-20.md | results/dflash5-free, results/d5-target-sft, results/d5g8k0-3090, results/d5g8k0-3090-fullset, results/d5g8k0-3090-fullset-smoke, results/d5g8k0-3090-speed, results/d5g8k0-3090-speed-smoke, results/d5g8k0-relax-3090, results/d5g8k0-relax-3090-fullset, results/d5g8k0-relax-3090-fullset-smoke, results/d5g8k0-relax-3090-speed, results/d5g8k0-relax-3090-speed-smoke, results/e8-g8k0, results/gp2-opening-probe, results/lora-target-3090 (stopped) |
| 9b again (23) | results/f1-3090/report.md | results/f1-3090, results/f1-3090-fullset, results/f1-3090-fullset-smoke, results/f1-3090-speed, results/f1-3090-speed-smoke |
| 14 (24) | results/dflash10-rollouts/README.md | results/dflash10-rollouts, results/dflash5-train, results/d5-3090, results/d5-3090-fullset (partial), results/d5-3090-speed, results/d5-3090-speed-smoke |
| 15 (26, 26b, 26c, 26d) | configs/deepspec-source.json, docs/dspark-rollouts-plan-2026-11-23.md | results/dspark-smoke, results/dspark-free-compare, results/dspark-rollouts |
| mid-eval | docs/mid-eval-material-2026-11-20.md | none |
| position check (28) | this catalog | results/position-hazard |
| 15 rollouts, W1/W3, relaxed (26d) | docs/dspark-rollouts-plan-2026-11-23.md, docs/dspark-ladder-plan-2026-11-24.md | results/dspark-rollouts, results/dspark-ladder (gap, gapsweep), results/dspark-g4-sft, results/dspark-g4-3090, results/dspark-relax-3090 |
| miss types, meaning check (29, 29b) | this catalog | results/miss-types, results/meaning-check |
| 16 (30) | docs/guarded-rl-plan-2026-11-30.md | results/guarded-rl-v1 (runners, README), results/grl-3090 (eval chain), results/grl-3090-fullset, results/grl-3090-speed, results/grl-lam0-3090, results/grl-relax-3090; logs/guarded-rl-v1/{smoke,smoke-bridge,main,lam0}-praj* |
| draft-start-v1 (31) | docs/draft-start-selection-plan-2026-12-02.md, docs/draft-tree-probe-plan-2026-12-02.md (next, not run) | results/draft-start-v1, logs/draft-start-v1 |
| final (32) | docs/final-report-2026-12-03.md, README.md | none |

Older output folders not named elsewhere: results/dflash-vd-v1-delta-1-k0, results/dflash-vd-v1-delta-2-k1-m2-ledger, results/dflash-vd-v1-delta-4-k1-m2-ledger
(line 8 DFlash eval logs), results/vd-v1-d1-smoke, results/vd-v1-d3-fullset, results/vd-v1-d3-parity,
results/vd-v1-d3-smoke, results/vd-v1-d3-speed, results/vd-v1-d3-speed-smoke, results/vd-v1-speed-smoke,
results/vd-v1-3090-fullset-smoke, results/vd-v1-3090-speed-smoke (line 8); results/mdpd-v1-full-s17-r01-smoke, results/mdpd-v1-full-s17-r02-smoke, results/mdpd-v1-full-s17-r03-smoke
(line 3).

## 28. Per-position miss rate of the drafter (29 Nov, analysis, no new run)

- **Date.** 29 Nov 2026, IST. CPU only, from saved files.
- **Question.** The average acceptance length is about 6 to 7. Is there a weak spot at draft positions 5, 6 and 7? Can a
  fix at these positions give +1 token per round?
- **Method.** scripts/position_hazard.py reads the per-round acceptance lengths of the 3090 full sets (2,240 prompts,
  cap 2048, 4 graded sets): original drafter strict (results/vd-v1-3090-fullset/strict), trained drafter AUF strict and
  AUF + delta-4 (results/stack-3090-fullset). The last round of each output is dropped. Miss rate at position k =
  rounds that stop at draft k / rounds that reach draft k. A hazard model then gives tokens per round when the misses at
  some positions go down. The model gives back the measured value exactly (6.750, 7.194, 8.277).
- **Result.** Original drafter, strict, pooled: tokens per round 6.750. Miss rate per position 0.117 (pos 1), 0.150,
  0.154, 0.145, 0.138 (pos 5), 0.131, 0.120 (pos 7), then 0.11 to 0.13 to pos 15. Positions 5 to 7 are NOT a weak
  spot: their miss rate is lower than at positions 2 to 4. 46 % of rounds stop before position 5. Positions 1 to 3 hold
  42 % of all misses, positions 5 to 7 hold 21 %. Gain if the misses at positions 5 to 7 go down: 30 % cut +0.35,
  50 % cut +0.60, no misses at all +1.28. +1 from positions 5 to 7 alone needs 80 % of their misses removed. +1 with an
  equal cut at all positions needs 18 % of all misses removed. Same shape on every set and for AUF and AUF + delta-4.
  For scale: the AUF training removed about 9 % of all misses (6.750 to 7.194, +0.44) and about 12 % at positions 5 to
  7. AUF + delta-4 is at 8.277 (+1.53 vs original strict, lossy, -0.22 pt, section 20).
- **Verdict.** A loss that puts weight on positions 5 to 7 cannot give +1. The value of a fix is highest at the first
  positions (each later position is reached by fewer rounds). The DFlash training loss already puts more weight on early
  positions. Open lossless path to +1: a second guess per position (draft tree). The probe of the drafter's 2nd and 3rd
  choice at misses (failure analysis 7.3) is still not run.
- **Files.** scripts/position_hazard.py, results/position-hazard/summary.txt.

## 29. Types of drafter misses: synonyms and slips (29 Nov, analysis, no new run)

- **Date.** 29 Nov 2026, 22:30 to 23:30 IST. friday, CPU only, from saved files.
- **Question.** The user idea: target writes "New York is a huge city", drafter writes "a big city". The meaning is the
  same. How many misses are of this type ("same meaning")? How many of them does delta-4 refuse (target gap above 4
  nats)? Where else does the drafter go wrong?
- **Method.** scripts/miss_types.py reads the block-replay benchmark cache (section 9.4; strict DFlash, original
  drafter, 5 sets x 32 prompts, 10,218 rounds, 5.430 tokens per round). A miss is the first wrong guess of a round:
  9,169 misses. A text rule puts each (drafter token, target token) pair into a class. 120 word-vs-word misses (seed 0;
  60 with gap at most 4 nats, 60 with gap above 4 nats) were labelled by hand by Claude, one rater, one pass:
  same-meaning, other-wording (meaning probably kept), broken (repeated or missing word), meaning-change (fact, number,
  variable, logic). The script also finds two slip types: the guess is the token before (repeat) or the token after
  (skip) the target token.
- **Result** (confirmed in results/miss-types/summary.json and hand-labels.json).
  - Classes of all 9,169 misses: word vs word 44.3 % (MT-Bench 58 %, GSM8K 34 %, MATH-500 29 %), word vs
    symbol or code 19.6 %, number involved 12.8 %, word piece 8.0 %, space or newline 5.7 %, punctuation 3.6 %, same
    word split differently 3.2 %, same text except space or case 2.8 %. Gap at most 4 nats: 40.7 % of first misses.
  - Most frequent word pairs are small words: "the" -> "a" 51, "a" -> "the" 25, "it" -> "the" 11.
  - Hand labels, gap at most 4 nats (delta-4 can admit): same-meaning 40 %, other-wording 55 %, meaning-change 3 %,
    broken 2 %. Gap above 4 nats (delta-4 refuses): same-meaning 33 %, other-wording 30 %, broken 25 % ("to to",
    "in in", "a the"), meaning-change 12 % ("sin A" for "sin B", "profit" for "revenue", wrong variable).
  - Same-meaning misses that delta-4 refuses: 2,268 big-gap word misses x 33 % = 8.2 % of all misses (about 5 to 11 %
    from the label uncertainty, n = 60). With the hazard model of section 3 (h = 0.176): if a perfect gate admitted
    all of them and the drafter tail after each one were accepted, tokens per round x1.073 (x1.045 to x1.10).
    **Corrected 30 Nov (section 29b):** this bound is too high. After a big-gap miss the next drafter token is wrong in
    67 to 76 % of cases (omega 0). With the real omega of each miss the bound is x1.020 (4-8 nats x1.012, above 8
    nats x1.008).
  - Slips: 8.3 % of misses repeat the previous token (99 % of them with gap above 4 nats), 11.5 % are the next token
    (the drafter skipped one token). Together about 20 % of misses are the right token in the wrong place.
  - Lossless shift repair (one extra branch in the check): drop the repeated token, x1.008 tokens per round; insert
    the skipped token, upper bound x1.044 for both together (skip needs the missing token before the check, thus a
    guess, for example the drafter's 2nd choice; not measured).
- **Verdict.** The "big/huge" type exists: about 8 % of misses, refused by delta-4 because the target is sure of its
  own word. The first bound (+4 to +10 % tokens per round) was wrong; the corrected bound is about +2 % (section
  29b). Caution: (1) one rater, 120 labels; (2) a gap-8 judge already failed online (section 11.6, -0.7 to
  -0.9 points vs delta-4), but that judge was trained on answer correctness, not on meaning; (3) the accuracy losses of
  relaxed rules come mostly from fragile prompts that change with any text change (section 21), a correct synonym
  does not protect them. The training version (teach the target to say "big") is the target-LoRA path of sections 8
  and 9, which failed on lost blocks, not on safety. The repeat fix is lossless but too small (+0.8 %).
- **Next (not run).** Meaning branch test on training prompts: force the drafter word at big-gap same-meaning misses,
  decode again, measure answer change and tokens gained (like D1, section 11.4, which covered only gap at most 4).
- **Files.** scripts/miss_types.py, results/miss-types/summary.json, results/miss-types/hand-labels.json.

## 29b. Meaning check of the D1 branches (30 Nov, judge run on friday)

- **Date.** 30 Nov 2026, 00:50 to 01:30 IST. friday: CPU, and one GPU job of 7 min (Qwen3-4B judge) next to the
  DSpark full-set stage (not timed). User: "run on friday itself".
- **Question.** Is a drafter token that keeps the meaning of the line ("big" for "huge") safer or more valuable to
  admit than one that changes it? Is a meaning gate above 4 nats worth building?
- **Method.** No new decode: D1 (section 11.4) already forced one drafter token (gap at most 8 nats, omega >= 1) into
  10,212 strict decodes and graded them; results/vd-v1-d1 keeps both outputs. scripts/meaning_pairs.py builds the line
  before the change and the two continuations (strict A, branch B). Claude labelled 100 rows by hand (60 of tier 3,
  40 of tiers 0-2). scripts/meaning_judge.py (written by a subagent; 12 CPU tests) scores all rows with Qwen3-4B
  (thinking off, score = logit "Same" - logit "Different"). scripts/meaning_report.py joins the scores with d_correct
  and value_k8 (weights 1 / incl_prob, bootstrap over prompts). Decision rule written before the judge run
  (results/meaning-check/README.md): J = judge AUC at least 0.80 against the hand labels; S = harm rate of
  judged-different minus judged-same with a 95 % interval above 0.
- **Ceiling (before the judge run).** D1 candidates per 100 output tokens: 1.35, 0.77, 0.70, 0.51 (tiers 0 to 3).
  2/3 of tier 3 same -> about 0.34 more admissions per 100 tokens next to the 2.23 of delta-4: about 2 % fewer
  rounds. Block-replay cache with the real omega: x1.020 tokens per round. Below the 3 % bar of D3.
- **Result** (confirmed in results/meaning-check/report.json and report-calibrated.json). Hand labels: tier 3 40 of
  60 same, tiers 0-2 33 of 40. Judge: AUC 0.805 (J passes by a small margin); strict at score 0 (34 of 100 same). S at
  score 0: harm rate different minus same +1.2 points [-1.0, +2.9] (all tiers), +1.6 [-0.3, +3.4] (tiers 0-2): S
  fails. At a threshold matched to the hand rate (chosen after the results, secondary): -0.2 [-2.0, +1.5]. At both
  thresholds a different-meaning admission gives more tokens in 8 rounds: value_k8 +1.27 [+0.29, +2.09] and +1.17
  [+0.20, +2.21].
- **Verdict.** NO-GO for a meaning gate: ceiling about +2 %, no safety signal, and the same-meaning admissions are
  the ones with less value. Agrees with D2 (no feature predicts harm) and with section 21 (losses are a property of
  fragile prompts). Limits: one judge, one hand rater, 107 harm events in D1, no branches above 8 nats.
- **Files.** scripts/meaning_pairs.py, scripts/meaning_judge.py, tests/test_meaning_judge.py,
  scripts/meaning_report.py, results/meaning-check/ (README.md, pairs.jsonl, hand-labels-d1.json, judge.jsonl,
  judge-smoke.jsonl, report.*, report-calibrated.*, logs/judge.log).

## 30. Line 16: guarded RL LoRA on the target (30 Nov to 1 Dec, PASS)

- **Request (user, 30 Nov).** "we need to lora finetune the model some way to make it more agreeable with the
  drafter model", then "Write the RL code", "don't run anything on praj for now", "write the code, can we run it on
  friday?". Plan: docs/guarded-rl-plan-2026-11-30.md.
- **Why.** All earlier target lines trained on fixed text with a teacher-forced loss. The best (line 13, section 22)
  gave tokens per round x1.035 for -1.34 points; DSpark W1/W3 (section 26d) showed that the LoRA also changes 2.5 to
  4 % of the target's own tokens, which cancels the gain and breaks answers. No line checked correctness on the
  model's own output during training.
- **Method.** On-policy RL with a group baseline (GRPO style, no std division, Dr. GRPO token normalization) of the
  line-13 LoRA (g8k0, r64, layers 34-35). 8 prompts x 8 samples per step at T 1.0, cap 2,048. Reward
  r = correct x (1 + ln(tpr)); tpr = tokens per round of the sample under the pinned DFlash drafter (block replay,
  ov_t_draftability); a wrong or cut answer gets 0. KL penalty (k3, beta 0.02) to the original target (adapter
  off). AdamW lr 2e-5, 300 steps. Prompts: MATH train 4,773, GSM8K train 7,441, MBPP train 218 (eval overlap
  removed; prompt format = eval builder); dev 96. Greedy dev check every 25 steps.
- **Pass rule (fixed before any run).** 3090 full set (2,240 prompts, strict DFlash, pinned drafter) against the
  original target: tokens per round interval above x1.00, and accuracy change -0.5 points or better with an interval
  that includes 0. Also reported against the g8k0 start adapter.
- **Status.** Code and CPU tests only (34 new tests; suite 697 passed, 1 skipped). Data prepared (CPU). Memory
  estimate: peak 15.8 GiB at sampler batch 16. Time per step not measured (estimates 1 to 3.5 min, 5 to 18 h for
  300 steps). Smoke and full run on friday each need a yes from the user. No praj use.
- **Files.** configs/guarded-rl-v1.json, scripts/grl_data.py, scripts/grl_reward.py, scripts/guarded_rl.py,
  tests/test_guarded_rl.py, results/guarded-rl-v1/{run-friday.sh, run-praj.sh, push-to-praj.sh, pull-from-praj.sh,
  README.md}, data/target-drift/guarded-rl-v1.
- **praj (user, 30 Nov: "run it on praj").** praj has no bwrap and blocks unprivileged user namespaces, so the
  MBPP sandbox cannot run there; run-praj.sh trains on math 0.55 / gsm8k 0.45 / mbpp 0 by default (NO_MBPP=1).
  Full-run defaults on praj: sampler batch 64 (estimate peak 36 GiB), wait for 45,000 MiB free, no wandb.
- **Smoke (praj, 30 Nov 15:57:18-15:58:05 IST, failed 0).** SMOKE=1: 2 steps, P 2, G 4, max_new 256, 8 dev prompts,
  no MBPP. Exit 0; checkpoints, dev adapters and the final adapter saved; pulled to friday
  (logs/guarded-rl-v1/smoke-praj, models/target-drift/guarded-rl-v1/smoke-praj). Models loaded 8.52 GiB; peak 10.45
  GiB. Step times 5.0 and 4.4 s (sample 3.6 s, score 0.5 s, train 0.3-0.9 s). lr 4e-6 and 8e-6 (warmup) in the
  JSONL; the console line rounded them to 0.0 (display only, fixed). Step 2: pass 2/8, reward mean 0.70, KL 0.059,
  grad norm 0.21. Dev MBPP rows: 2 grader errors as expected (no sandbox). Accuracy numbers mean nothing at a
  256-token cap (75 % of dev answers cut). Full run not launched (needs a yes and an MBPP choice).
- **MBPP grading bridge (user choice 30 Nov: "praj + friday grades MBPP").** scripts/grl_bridge.py (friday loop:
  rsync pull every 3 s over one ssh connection, bwrap grading, push back), Bridge class in scripts/grl_reward.py,
  results/guarded-rl-v1/bridge-friday.sh; run-praj.sh MBPP=bridge (default) keeps the full mix (0.40 / 0.35 / 0.25).
  Timeout 900 s per file -> MBPP answers 0 (zero advantage); 3 in a row -> exit 4. Handshake before the models
  load. Written by a subagent; 21 new tests (tests/test_grl_bridge.py); suite 718 passed, 1 skipped; default
  path proven identical (same logs, dev files and adapter sha256 on a tiny 3-step run).
- **Bridge smoke (praj + friday, 30 Nov 16:31:56-16:32:55 IST praj clock, failed 0).** SMOKE=1, RUN smoke-bridge:
  2 steps, P 3 (math, gsm8k, mbpp), G 4, max_new 256. Handshake OK in 12.0 s (reference passed, broken code
  syntax-error). friday graded 5 files (handshake, dev x3, train-00001); bridge wait 0 to 2 s; the bridge stopped on
  the trainer's DONE. Step times 8.4 s and 4.8 s. Pulled to friday (logs/guarded-rl-v1/smoke-bridge-praj,
  models/target-drift/guarded-rl-v1/smoke-bridge-praj; bridge files logs/guarded-rl-v1/smoke-bridge-praj-bridge).
  The friday clock is about 1 minute behind the praj clock.
- **Full run LAUNCHED (praj, 30 Nov 16:33:43 IST praj clock).** RUN main, MBPP=bridge (friday bridge pid 421090,
  logs/guarded-rl-v1/main-praj-bridge), 300 steps, P 8, G 8, sampler batch 64, max_new 2048, full mix 0.40 / 0.35 /
  0.25, no wandb. Logs praj $R/logs/guarded-rl-v1/main; adapter $R/models/target-drift/guarded-rl-v1/main.
  First numbers (praj clock): handshake OK; step-0 dev (96 prompts, greedy, cap 2048): original target acc 75.0 %,
  tpr 7.40; g8k0 start adapter acc 72.9 %, tpr 7.95 (math 68.8 -> 62.5, gsm8k 90.6 -> 93.8, mbpp 65.6 -> 62.5;
  small n). Steps 1-3: 53.1, 23.8, 28.5 s; pass 0.50, 0.94, 0.84; KL 0.071, 0.033, 0.031; bridge wait 0 s; peak 28.7
  GiB. Step 1 MBPP 0/16: one wrong regex answer, one wrong argument count (the official MBPP prompt has no function
  name or tests; the eval uses the same format, so the reward matches the eval rule). Expected end about 3 to 4 h
  after the start.
- **3090 eval QUEUED (friday, 30 Nov 16:58 IST; user "Yes, queue the eval").** results/grl-3090/ (chain copied from
  results/d5g8k0-3090; only the adapter path, the label grl-strict and the folders differ). wait-then-chain.sh waits
  for praj run main to complete, pulls it, checks the adapter sha256 against praj, waits for 12,000 MiB free in 10
  checks, then starts the chain (smoke, full set 2,240 prompts, gate, speed 3 passes, post). Evaluated adapter: the
  final one (step 300), fixed before any result. Pre-check with the smoke adapter: merge check GOOD, 8-prompt
  full-set smoke exit 0. Progress at 16:59 IST: step 34, about 40 s per step; expected end of training about 20:15
  IST, of the eval about 00:30 IST.
- **Training DONE (praj, 30 Nov 16:33:43-20:06:25 IST, 300/300 steps, exit 0, failed 0).** 3.5 h; about 39 s per
  step; bridge timeouts 0 in 300 steps; friday bridge stopped on DONE. Pulled to friday
  (models/target-drift/guarded-rl-v1/main-praj, adapter sha256 6467c6b1...; logs/guarded-rl-v1/main-praj).
  Train blocks of 50 steps: pass rate 0.761, 0.730, 0.762, 0.757, 0.769, 0.770; tpr of correct samples 6.36, 6.22,
  6.35, 6.35, 6.31, 6.44; KL to the original 0.039, 0.029, 0.023, 0.022, 0.018, 0.016 (the adapter moves back toward
  the original target); mean |A| 0.22-0.26.
  Dev (96 prompts, greedy, cap 2048; one prompt = 1.04 points): original 75.0 % / tpr 7.40; step 0 (g8k0) 72.9 % /
  7.95; steps 25-300 accuracy 69.8 to 74.0 %, tpr 7.52 to 7.79, no trend; step 300 70.8 % / 7.72. Read: on dev the
  RL did not win back accuracy and lost part of the tpr gain; the dev set is too small to decide (the 3090 full set
  decides).
- **3090 eval chain STARTED (friday, 30 Nov 20:17:49 IST).** Queue: adapter sha256 matches praj (20:08:49), 10 free
  checks, start. Smoke: merge check exit 0, pinned-target identity exit 0, adapter arm exit 0. Full set started
  20:18:43 IST (1 shard).
- **Full set DONE (friday, 20:18:43-21:39:01 IST, 2,240 prompts, exit 0). PRE-REGISTERED RULE: PASS (speed part still
  running).** Graded at 21:39 IST into a scratch folder (post step with ALLOW_INCOMPLETE=1, SPEED_DIR=-; the chain's
  own post step writes results/grl-3090/report.md after the speed run).
  - grl-strict vs original strict: tokens per round x1.030 [1.021, 1.039] (6.977 vs 6.773); completed x1.020;
    length-matched (within 10 %) x1.014 [1.009, 1.019]; rounds x0.959; length x0.988. Accuracy +0.18 points
    [-0.89, +1.21], McNemar p 0.8 (85.36 % vs 85.18 %; 72 vs 68 discordant). Per set: gsm8k +0.15, math500 +1.00,
    humaneval -3.05 [-7.93, +1.83] (n.s.), mbpp +0.78.
  - grl-strict vs g8k0 start adapter (paired, same 2,240 input hashes; computed by hand from the two grade files):
    accuracy +1.52 points [+0.49, +2.59], McNemar p 0.0058 (89 vs 55 discordant); gsm8k +1.14, math500 +2.40,
    humaneval +2.44, mbpp +1.17. Tokens per round x0.995 [0.985, 1.006] (humaneval x0.976, mbpp x0.978).
  - Read: the RL kept almost all of the line-13 tokens-per-round gain (x1.030 vs x1.035) and won back the accuracy
    (line 13: -1.34 points; now +0.18). First target-side adapter that passes the accuracy gate. The 96-prompt dev
    check (70.8 % at step 300) was too small to show this.
- **Speed DONE, chain end failed=0 (friday, speed 30 Nov 21:49:06 to 1 Dec 00:03:31 IST, exclusive window, 1,920 of
  1,920 calls, 0 contaminated; post exit 0).** results/grl-3090/report.md, summary.json (status FINAL).
  - grl-strict / strict (official decoder): throughput x1.039 [1.005, 1.075], wall time x0.937 [0.893, 0.987],
    length x0.973, tokens per round x1.043 [1.009, 1.080] (160 prompts, 3 passes). grl-strict / hook-strict x1.042.
  - grl-strict / ar (plain target decoding): throughput x4.119 [3.819, 4.460], wall time x0.235; strict / ar x3.965.
  - Per set throughput vs strict: gsm8k x0.975 [0.951, 0.999], math500 x1.013, humaneval x1.025, mbpp x1.020,
    mt-bench x1.049 (32 prompts each; only gsm8k has an interval off 1, and it is below 1).
  - tok/s: strict 146.6, grl-strict 152.3, ar 37.0; ms per round 35.6 vs 35.8 (merged LoRA: same round cost).
  - **Verdict (pre-registered rule): PASS.** Tokens per round x1.030 [1.021, 1.039] (full set) and accuracy +0.18
    [-0.89, +1.21]. Wall time per answer -6.3 % against strict DFlash (part of it from 2.7 % shorter answers). First
    target-side line with a significant wall-time gain and no accuracy loss. Smaller than the lossy drafter-side
    stack (AUF + delta-4, x1.163, -0.22 pt) and about equal to the lossless AUF drafter (+4.2 % tokens per round).
    Open then: lam = 0 control (done below). The AUF-drafter stack is RULED OUT (user hard rule, 2 Dec 2026: the
    drafter stays frozen; only the pinned DFlash drafter; see AGENTS.md).
- **lam = 0 control PREPARED (1 Dec, not launched; user: "lam = 0 control").** Run lam0 = run main with lam 0 and
  beta 0.00701 (= 0.02 / K, K = 2.854 = mean reward of a correct sample in run main; keeps the policy-gradient / KL
  balance; run main never clipped, max gradient norm 0.024). Dry-run: same plan except the reward line. Eval chain
  results/grl-lam0-3090 (full set only, no speed) + scripts/grl_compare_arms.py (new; 4 tests; reproduces the
  grl-3090 numbers x1.030 / +0.18 and the hand numbers vs g8k0 +1.52 / x0.995). Decision rule fixed in
  docs/guarded-rl-plan-2026-11-30.md section 9: draft term helps if main / lam0 tokens per round has its 95 %
  interval above x1.00.
- **lam = 0 control LAUNCHED (1 Dec; user "Yes, launch").** friday bridge 14:52:08 IST (pid 1690854,
  logs/guarded-rl-v1/lam0-praj-bridge); praj trainer 14:53:16 IST (RUN lam0, --set lam=0 beta=0.00701); eval queue
  results/grl-lam0-3090/wait-then-chain.sh (pid 1690985). Handshake OK in 2.0 s. Pairing check: step-0 dev identical
  to run main (base 75.0 % / 7.397, g8k0 72.9 % / 7.952); step 1 samples identical (pass 0.50, tpr 5.506, length
  577.3, KL 0.0714; reward 0.50 vs 1.41 as designed); steps 2-3 diverge (pass 0.922 / 0.859 vs 0.938 / 0.844).
  Expected: training end about 18:30 IST, eval end about 20:00 IST.
- **lam = 0 control DONE (training praj 1 Dec 14:53-about 18:35 IST, 300/300; eval friday 18:42-20:06:49 IST, chain
  end failed=0).** results/grl-lam0-3090/ (report.md, compare-*.md / .json).
  - DECISION (pre-registered, plan section 9): main / lam0 tokens per round x1.010 [1.0002, 1.020] (10,000 draws,
    seed 0) -> DRAFT TERM HELPS, by a hair: one-sided bootstrap share <= 1.00 is 0.023-0.025 over seeds 0-2 (lower end
    1.0000-1.0003). Length-matched (1,570 prompts) x1.009; length main / lam0 x0.983; rounds x0.974. Per set: gsm8k
    x1.016 [1.006, 1.026], math500 x1.013, humaneval x1.012, mbpp x0.953 [0.906, 1.001]. Accuracy main - lam0 -0.36
    [-1.34, +0.58], p 0.52.
  - lam0 vs original strict: tokens per round x1.020 [1.010, 1.030], accuracy +0.54 [-0.49, +1.56] (also passes the
    line-16 rule). lam0 vs g8k0: accuracy +1.88 [+0.80, +2.99] (p 0.001), tokens per round x0.985 [0.974, 0.997].
  - Read: correctness-only RL from g8k0 wins back the accuracy just as well (+1.88 vs +1.52 for main) but loses part of
    the g8k0 acceptance gain (x0.985); the draftability term keeps it (main vs g8k0 x0.995). The draft term is worth
    about +1 % tokens per round, one third of the total x1.030 over the original target; the other two thirds come from
    the g8k0 SFT start kept through correctness RL.
- **RL target + delta-4, pinned drafter: LAUNCHED overnight (friday, 2 Dec; user "Yes, prepare it", "run it
  overnight").** Chain results/grl-relax-3090 (copy of results/d5g8k0-relax-3090; code differs only in the adapter
  path). Queue 01:19:14 IST, chain start 01:28:14; smoke: merge check exit 0, pinned-target delta-4 identity exit 0,
  adapter arm exit 0; full set grl-delta4 started 01:29:06 IST. Then gate, speed (strict, hook-strict, delta-4,
  grl-strict, grl-delta4; 3 passes), post. Expected end about 05:30 IST. Decision rule: plan section 10 (grl-delta4
  vs base delta-4: tokens per round interval above x1.00 and accuracy -0.5 points or better, interval includes 0).
  - **DONE (chain end failed=0 05:16:33 IST; full set 01:29-02:39, speed 02:45-05:15 IST, 0 failures).**
    results/grl-relax-3090/report.md, summary.json (status FINAL).
    - MAIN, grl-delta4 vs base delta-4: tokens per round x1.014 [1.006, 1.023] (length-matched x1.006 [1.000, 1.012]);
      accuracy +0.45 [-0.62, +1.52], p 0.47 -> **PASS** (pre-registered). Throughput x1.057 [1.011, 1.102], wall time
      x0.913 [0.859, 0.970]. Drafter-only share 2.19 % vs 2.22 %.
    - HEADLINE, grl-delta4 vs strict DFlash (original target): throughput x1.159 [1.111, 1.209], wall time x0.853
      [0.812, 0.899], tokens per round x1.148, rounds x0.845, length x0.970; accuracy -0.40 [-1.52, +0.71], p 0.53
      (84.78 % vs 85.18 %). Per set vs strict: gsm8k -0.15, math500 +0.20, humaneval -4.88 (132 vs 140 of 164),
      mbpp 0.00. HumanEval is the weak spot of delta-4 (delta-4 alone 135/164).
    - grl-delta4 vs grl-strict (what delta-4 adds on the RL target): tokens per round x1.114, accuracy -0.58 (n.s.).
    - Reference: line-13 g8k0 + delta-4 vs strict x1.185, -2.90 points (p 6e-6); delta-4 alone x1.097, -0.85.
    - Read: with the frozen drafter, RL target + delta-4 is the best trade so far: about 15 % less time per answer
      than strict DFlash at -0.40 points (n.s.). The RL target's own gain shrinks under delta-4 (x1.014 tokens per
      round vs x1.030 under strict): delta-4 already admits part of the same near-ties.

## 31. draft-start-v1: earlier drafter start with the frozen drafter (2 Dec, NO-GO)

- **Date.** 2 Dec 2026, 14:38 to 14:44 IST. friday (RTX 3090), user "Yes, run both". About 6 min of GPU time. Not a
  timing run.
- **Question.** Plan docs/draft-start-selection-plan-2026-12-02.md. Keep all verified output, but start the pinned
  DFlash drafter (frozen, b74e3a3) d positions before the pending token and use only its proposals beyond the known
  output. Does a choice of start (d = 0, 1, 2, ...) cut the number of verify rounds? Original target, strict, greedy.
- **Method.** scripts/draft_start_collect.py: 72 prompts (seed 17): main 64 = 12 MATH + 12 GSM8K (train) + 24 MBPP
  (full train) + 16 English Nemotron V2 chat, split 32 calibration / 32 pilot; smoke 8. Strict DFlash with cap 512
  (recording copy of the vendored loop). Then one target forward per text and drafter proposals at EVERY response
  anchor a (context < a). The proposal at anchor a does not depend on the decode state, so one table serves every
  offset. scripts/draft_start_oracle.py (CPU) counts rounds for oracles (retained output, early restart), fixed
  offsets, same-width controls, random offsets, and three online rules (recent acceptance, overlap agreement, draft
  confidence). The rule grids are chosen on calibration and used once on pilot. Plan section 11 gates.
- **Parity (stage 0).** Main: replay vs real decoder rounds 5,060 vs 5,062, tokens per round ratio 0.9959 (PASS,
  rule 1 %); 26/64 texts with equal round count (BF16 near-ties, as on 28 Oct); replay drafts equal the real drafts
  on 97.0 % of tokens at the real round starts. Smoke: HF greedy equals the DFlash output on 4/8 texts only (BF16),
  so no token-exact claim.
- **Result (pilot split, 32 prompts, rounds at constant round cost; normal 4.712 tokens per round).**
  - Oracle, retained output, offsets 0-2: x1.048 [1.041, 1.054]; offsets 0-14: x1.064 [1.054, 1.074]; offsets 0-1:
    x1.036. Early-restart oracle: x1.037 (any back-off), x1.030 (back-off <= 2). These use the future output.
  - Fixed earlier start: d = 1 x0.745, d = 2 x0.619, d = 4 x0.475. Same-width controls (normal start, horizon cut):
    x0.995, x0.989, x0.971. The loss comes from the start position, not from the shorter horizon.
  - At normal-decoder states, d = 1 is better than the normal start (same horizon) in 6.6 % of states and worse in
    41.7 %; after a miss: 6.6 % better, 43.0 % worse.
  - Online rules (chosen on calibration): recent acceptance x0.904; overlap agreement x0.899 (3 drafter calls per
    round); draft confidence x0.959 (3 calls). All 32 pilot prompts are slower with the first two. Random offset
    x0.781.
  - Tree of the 3 candidates verified together: x1.045 in rounds, but 2.97 drafter calls and 43.7 verify tokens per
    round against 15.7.
  - Calibration split gives the same picture (oracle 0-2 x1.050, fixed d = 1 x0.756).
  - Main-thread check: an independent recount from table-main.npz gives the same pilot rounds (normal 2,572, d = 1
    3,454, width control 2,585, oracle 0-2 2,455).
- **Verdict.** NO-GO, as the plan predicted before the run (plan section 16.1). An earlier start drops the true
  pending token and the newest features; the frozen drafter then predicts worse in most states. The oracle with
  offsets 0-2 stays under the 5 % stop line. The oracle with all offsets (x1.064) is in the "small selector test"
  band, but no online rule gets above x1.00. Stage 3 (online decoder) is not built.
- **Next (proposed 2 Dec, not run).** Lossless draft tree from ONE drafter call (top guesses per position):
  docs/draft-tree-probe-plan-2026-12-02.md. The tree of 3 start positions above gave x1.045 at 3 drafter calls;
  a tree from one draft puts the extra width on different guesses.
- **Files.** scripts/draft_start_collect.py, scripts/draft_start_oracle.py, tests/test_draft_start_collect.py,
  tests/test_draft_start_oracle.py, results/draft-start-v1 (oracle-main.md/json, parity-main.json, run manifests,
  chain.sh), logs/draft-start-v1, data in /home/vipen/Documents/viplol/data/target-drift/draft-start-v1 (prompts,
  responses, tables).

## 32. Final state and release (3 Dec)

- **Date.** 3 Dec 2026 (IST), the day before the final evaluation (in person, 4 and 5 Dec, 15 minutes, 10 slides
  maximum). User: "we are wrapping up ... push the code to github and weights to hf under a new repo name, document
  everything properly". No new GPU run.
- **Final result.** Line 16 (section 30): guarded-RL target LoRA with the pinned DFlash drafter. Strict: throughput
  x1.039, accuracy +0.18 points. With delta-4: throughput x1.159, accuracy -0.40 points (n.s.). The drafter-side
  results (lines 7, 11, 12, 14) stay in this record but are not a base for new work (hard rule of 2 Dec).
- **Documents.** docs/final-report-2026-12-03.md (summary, method, all lines, lessons learned, release, 10-slide
  outline). New README.md; the old README moved to docs/readme-history-2026-11-23.md.
- **Tests.** pytest tests: 769 passed, 1 skipped (3 Dec, friday, CPU).
- **Code.** GitHub vipenl26/dflash-target-drift (private, new name; full git history). The earlier private repo
  vipenl26/target-drift stays as it was. Raw run outputs (JSONL) are not in git; they stay on friday under
  results/ and /home/vipen/Documents/viplol/data/target-drift.
- **Weights.** Hugging Face vipenl26/dflash-target-drift (private, model repo). Target LoRA adapters only: guarded-rl-main
  (sha256 6467c6b1...), guarded-rl-lam0 (e1ba0844...), g8k0-sft (e9201eb9...), dspark-g4-w1 (f4a24580...),
  dspark-g4-w3 (df0877be...). In each adapter_config.json the base path is set to Qwen/Qwen3-4B (it was a local
  path). Not uploaded: drafters (hard rule), F1 full finetune (7.6 GB, failed), LoRAs of lines 1 to 6. Master copies
  stay on friday under /home/vipen/Documents/viplol/models/target-drift.
