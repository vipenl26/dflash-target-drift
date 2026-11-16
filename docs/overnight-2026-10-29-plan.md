# Overnight plan, 2026-10-29 (pre-registered)

Written 2026-10-28 21:40 UTC / 2026-10-29 03:10 IST, before any run.
The user authorized this batch to run hands-off on praj. Decisions follow the gates
below. Do not change a gate after its data exists. Write every number with its interval.

## 1. Questions

- Q1. Can a target LoRA trained for acceptance length on its own samples increase acceptance?
  (Select the most draftable correct sample per prompt, then fine-tune on it.)
- Q2. Does a full fine-tune of the target do better than LoRA? (Same data. Also the old
  simple-drift p100 data, because a full fine-tune of the target was never run.)
- Q3. Does a drafter trained for the relaxed delta-4 rule increase acceptance under that rule?
- Q4 (CPU only). Is relaxation harm predictable per prompt? Is there a rollback signal?
  How much does free acceptance after the final answer give?

## 2. Fixed facts

- Local repo: /home/vipen/Documents/viplol/target-drift. Not a git repo.
- praj root R=/data/group_ravi/users/pratyush.jena/misc/flowdrift. Code: $R/target-drift.
  Slurm job 703 (RTX PRO 6000 Blackwell 96 GB, time limit 365 days).
  Run wrapper: $R/run703.sh <logfile> <script.py> [args]. Env: specrnn, pylibs, transformers 4.57.6, peft 0.18.1.
  No vLLM. No sandbox on praj (no bwrap, user namespaces off): code is NEVER executed on praj.
- Models on praj: $R/models/Qwen3-4B, $R/models/Qwen3-4B-DFlash-b16, $R/models/target-drift/co-align-v1/<run>/checkpoint-006280 (drafter-auf = the converged AUF drafter).
- Vendored dflash must stay untouched (common.vendor_revision() hashes it).
- References already on praj, same GPU: strict and delta-4-k1-m2-ledger full sets (results/vd-v1-fullset): strict accuracy 85.7 %, delta-4 rounds x0.866, accuracy -0.4 pts.
- Local GPU: RTX 3090, shared. Use it only when no other process is on it, forward passes only, at most 1 hour.

## 3. Overnight directory and runner

O=$R/target-drift/results/overnight-1029 (local mirror: results/overnight-1029).

- queue/NN-name.sh: one step per file. The runner (nohup on the praj login node) always runs the
  lexically smallest queue file that has no line in status.tsv. It runs `timeout <TIMEOUT_MIN> bash file`
  (header line `# TIMEOUT_MIN=90`).
- Exit code 0 = OK, 3 = SKIP (gate not met or input missing; print `SKIP: <reason>`), other = FAIL.
  The runner continues after SKIP and FAIL. Dependent steps check their inputs and SKIP.
- status.tsv: name, start UTC, end UTC, exit code, status.
- Every GPU process goes through $R/run703-locked.sh (flock on $O/gpu.lock, then run703.sh). Manual smoke tests
  use the same lock, so nothing overlaps on the GPU.
- decisions/<gate>.json: inputs, numbers, intervals, verdict, time UTC and IST.
- The runner exits when queue/END exists and nothing is pending. Then it writes $O/DONE.
  Only the main session creates END. Safety: the runner also exits after 6 h with nothing pending.
- Number ranges: 00-09 smoke, 10-19 pilot and data, 20-29 target training, 30-39 target evaluation (agent B);
  40-49 drafter relaxed line (agent C); 50-59 drafter refit, 60-69 old-data full fine-tune, 90-99 speed (agent B2, later).
- Full-set arm folders: $O/fullset/<arm>. Fixed names: auf-strict, auf-delta4, T1-sel-lora, T2-rand-lora,
  T3-sel-full, R1-relaxcut-delta4, R1-relaxcut-strict, R2-relaxset-delta4, R2-relaxset-strict, F1-oldfull, refit-<arm>.
  A step that finds a complete arm folder reuses it.
- Code grading bridge: praj steps write $O/to-grade/<name>.jsonl. A local loop (nohup on this machine) pulls them
  every 3 min, grades in bwrap with scripts/code_grading.py, and pushes $O/graded/<name>.jsonl. A praj step waits
  at most 60 min for its graded file, then continues without code labels and records that.

## 4. Gates

Primary cost metric: total verifier rounds (lower is better), with tokens per round and length beside it.
Intervals: 95 % paired prompt-level bootstrap. Accuracy: full sets (GSM8K, MATH-500, HumanEval, MBPP; 2240
outputs, cap 2048), code graded locally in bwrap.

- G-P (pilot, 200 prompts x 8 samples, T 0.8, plus the greedy output): draftability = tokens per round of a fixed
  text under the pinned drafter with the original target's features (block replay of that text).
  GO if the most draftable correct sample per prompt gives pooled tokens per round >= 1.05 x the greedy output
  AND >= 1.05 x the median correct sample. Else NO-GO: skip T1-T3 and refit; still run R1/R2 and F1.
- G-T (each target arm, strict decoding with the pinned drafter, vs strict original on the same GPU):
  S1 rounds ratio <= 0.95 and its upper bound <= 0.98; S2 accuracy diff >= -1.0 pt and lower bound > -2.0 pt;
  S3 length ratio within [0.95, 1.05]. Attribution S4: T1 rounds <= 0.97 x T2 rounds (else the gain is
  self-distillation, not selection).
- G-F: drafter refit runs only on the best target arm, and only if its rounds ratio <= 0.98.
  The refit pair is compared with (original target + drafter-auf), strict.
- G-R (drafter relaxed line, under delta-4-k1-m2-ledger, vs drafter-auf under the same rule):
  rounds ratio <= 0.97 with upper bound < 1.00; accuracy within 1 pt of the pinned delta-4 run; strict tokens per
  round >= 0.98 x drafter-auf strict.
- Speed: only for arms that pass every gate, only with nothing else on the GPU (exclusive), 5 x 32 official prompts,
  3 passes, as in vd-v1 D4. Else skip.

## 5. Arms

- T1-sel-lora: narrow64 preset (layers 34/35, all linear, rank 64; drafter input features unchanged), plain CE on
  the most draftable correct sample per prompt, 2 epochs.
- T2-rand-lora: the same, on a random correct sample per prompt (fixed seed). Control.
- T3-sel-full: full fine-tune, all transformer layers, embeddings frozen, lr 1e-5, FP32 master weights,
  gradient checkpointing, T1's data.
- F1-oldfull: full fine-tune with T3's recipe on the simple-drift p100 data (results/levers-v1/simple-drift/data).
- R1-relaxcut: drafter-auf recipe (seed 17, lr 1e-4, 6,280 steps, LoRA r64), but the AUF cut is the first
  mismatch that the delta-4 rule cannot admit (gap > 4 nats, or the third mismatch in the block). Labels unchanged.
- R2-relaxset: R1 plus a set loss at admissible mismatch positions: -log sum of drafter probability over the
  tokens within 4 nats of the target top-1.
- refit-<best T arm>: drafter-auf recipe re-run on the new target's greedy outputs.

## 6. Expected results (written before the runs)

T1 x0.95-1.00 rounds; T2 near T1; T3 x0.95-1.02 with accuracy risk; F1 flat or worse; R1 x0.97-1.00;
R2 x0.95-1.00 with more admissions. Any arm that passes its gate is a finding; flat results close the question.

## 7. Addendum, 2026-10-28 22:25 UTC / 2026-10-29 03:55 IST (before any run of these arms)

CPU results (results/overnight-1029/cpu/summary.md): prompt-level fragility gate NO-GO (best AUC 0.637 approximate,
0.612 exact; rule 0.65); rollback signal none (within-prompt AUC 0.48). Post-answer free acceptance passes the
pre-registered 2 % rule on code only: incremental cut on delta-4 outputs, upper bound, from the end of the graded
code block: HumanEval 21.5 % [19.8, 23.4], MBPP 29.0 % [27.2, 30.8]; math below 2 %.

Arm PA-delta4 (numbers 70-79): delta-4-k1-m2-ledger plus free acceptance of every mismatch after the end of the
graded code block (the first closed Python block that defines the tested function, as in
scripts/ov_cpu_post_answer.py). EOS is never admitted for free. Free admissions are not counted in the ledger.
Math prompts are unaffected by design. Full sets, same GPU.

Gate G-PA: code rounds ratio vs delta-4 <= 0.85 with upper bound <= 0.90; graded prefix identical to delta-4 on
>= 99 % of code outputs; code accuracy equal to delta-4 within 1 pt; math outputs identical to delta-4 on >= 99 %.
Report without a threshold (flag if bad): tail length ratio, tail mean target NLL per token vs the delta-4 tail
(flag if worse by > 0.5 nats), share of tails that do not parse as Python where the delta-4 tail does.
Honest framing: this arm leaves the text after the graded answer unverified. It is a speed result on ungraded text,
not an acceptance gain on the answer itself.

## 8. Addendum, 2026-10-29 02:39 UTC / 08:09 IST (after the G-R full sets, before any speed data)

This addendum is post-hoc. The main session wrote it after it saw the full-set rounds of the AUF drafter.
It adds a measurement. It does not change a gate.

Observation (G-R files, recomputed by the main session from the raw outputs, 2240 prompts, praj):

- auf-delta4 (drafter-auf + delta-4-k1-m2-ledger, pinned target) vs the pinned strict pair: rounds x0.802
  [0.790, 0.813]; length x0.978; accuracy 85.13 % vs 85.71 %, -0.58 pts [-1.65, +0.49].
- auf-strict vs the pinned strict pair: rounds x0.939 [0.936, 0.941]; outputs identical (lossless).
- These numbers meet the G-T rules S1-S3 if they are applied to this pair. The pair is a combination of two earlier
  results (co-align-v1 drafter-auf, vd-v1 delta-4). It is not a new method.

Arm STACK: add auf-strict and auf-delta4 as candidates to the exclusive speed run of step 90 (same protocol: 5 x 32
official prompts, 3 passes, exclusive gate). Report throughput and wall time vs strict (pinned pair) and vs delta-4
(pinned pair), with paired bootstrap intervals. No gate. Label the result as post-hoc. Step 90 runs for STACK even
when no pre-registered arm passes.
