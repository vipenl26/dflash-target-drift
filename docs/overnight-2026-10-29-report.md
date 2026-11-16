# Overnight report, 2026-10-29

Written 2026-10-29 03:25 to 05:40 UTC / 08:55 to 11:10 IST. The chain finished at 05:18 UTC / 10:48 IST.

The user authorized this batch to run hands-off on praj. The main session took every decision by the
pre-registered gates in docs/overnight-2026-10-29-plan.md. The main session recomputed every key number in this
report from the raw outputs. All intervals are 95 % paired prompt-level bootstrap intervals.

Setup: target Qwen3-4B, drafter DFlash-b16, greedy decoding, cap 2048 tokens. Full sets: GSM8K (1,319),
MATH-500 (500), HumanEval (164), MBPP (257), 2,240 prompts. GPU: praj RTX PRO 6000 Blackwell (job 703).
"Rounds" = verifier rounds, the primary cost. Lower is better.

## 1. Summary

| Question | Answer | Key number |
|---|---|---|
| Q1. Can a target LoRA trained on its most draftable correct samples increase acceptance? | Very unlikely. Not trained: the pilot gate G-P showed too little room. | Most draftable correct sample vs greedy output: tokens per round x1.013 [0.989, 1.038]. Gate: 1.05. |
| Q2. Does a full fine-tune of the target do better? | No. F1 cuts rounds, but by shorter and worse answers. | Rounds x0.906, accuracy -4.15 pts [-5.58, -2.72], tokens per round only x1.026. |
| Q3. Does a drafter trained for the delta-4 rule increase acceptance under that rule? | No. | Rounds vs the AUF drafter under delta-4: R1 x1.015 [1.001, 1.028], R2 x1.003 [0.990, 1.016]. Gate: 0.97. |
| Q4. Can a gate predict relaxation harm? Is there a rollback signal? Does free text after the answer help? | No, no, and no. | Gate AUC 0.637 (rule 0.65). Rollback AUC 0.48. Post-answer code rounds x1.616 (rule 0.85). |
| Side result (not gated). AUF drafter + delta-4 rule. | Best setup measured so far. | Rounds x0.802 [0.790, 0.813] vs strict, accuracy -0.58 pts [-1.65, +0.49], throughput x1.141 [1.104, 1.177] vs strict and x1.054 [1.015, 1.094] vs delta-4. |

Plain meaning:

1. The target model's own greedy text is already close to the easiest correct text for the drafter. Selecting
   easier samples and training on them can give at most about 1 % to 4 %.
2. A full fine-tune changes the target a lot. The changed target writes shorter answers, which need fewer rounds,
   but it loses 4 points of accuracy (17 points on HumanEval). The drafter accepts only 2.6 % more tokens per round.
3. Training the drafter for the relaxed rule changes the training signal on only about 10 % of blocks. It gives
   no gain.
4. Free acceptance of the text after the code answer makes decoding slower, not faster. Without the target's
   check, that text grows into repeated tokens and runs to the length cap.
5. The two earlier results stack. The AUF drafter (co-align-v1) and the delta-4 rule (vd-v1) together cut rounds by
   about 20 % and give 14 % more throughput than strict decoding, 5 % more than delta-4 alone.

## 2. Timeline

| Time UTC | Time IST | Event |
|---|---|---|
| 2026-10-28 21:40 | 2026-10-29 03:10 | Plan written and pre-registered (sections 1-6). |
| 22:10 | 03:40 | Runner starts on the praj login node. |
| 22:19 | 03:49 | G-P: NO-GO. Steps 15-39 (T1, T2, T3) give SKIP by rule. |
| 22:25 | 03:55 | Plan section 7: arm PA-delta4 added from the CPU results, before any run of it. |
| 22:21 - 23:19 | 03:51 - 04:49 | R1 and R2 drafter training (29 min each). |
| 23:19 - 02:34 | 04:49 - 08:04 | Full sets of the three drafters under delta-4 and strict. |
| 2026-10-29 01:05 | 06:35 | Main session stops two leftover smoke jobs that waited for the GPU lock (refit smoke, PA tail-NLL smoke). |
| 01:06 | 06:36 | Main session creates queue/END. |
| 02:34 | 08:04 | G-R: FAIL for R1 and R2. Steps 50-54 (refit) give SKIP (G-P NO-GO). |
| 02:39 | 08:09 | Plan section 8 (post-hoc): STACK added to the speed run, before any speed data. |
| 02:34 - 03:14 | 08:04 - 08:44 | F1 training (6.4 min), full set, gate: FAIL. |
| 03:14 - 03:50 | 08:44 - 09:20 | PA-delta4 full set, tail NLL, gate: FAIL. |
| 03:51 - 05:18 | 09:21 - 10:48 | Step 90: exclusive speed run (STACK only), 0 contaminated calls. |
| 05:18 | 10:48 | Runner writes DONE. The local grading bridge exits at 05:20 UTC / 10:50 IST. |

## 3. Target line (Q1, Q2)

### 3.1 Pilot gate G-P

Method: 200 prompts (GSM8K, MATH, MBPP), 8 samples per prompt at temperature 0.8, plus the greedy output.
Draftability = tokens per round when the pinned drafter replays the fixed text with the original target's
features. The scorer agrees with the real decoder (0.9969 pooled over 256 texts).

| Comparison (164 prompts with at least one correct sample) | Tokens per round ratio | Interval |
|---|---|---|
| Most draftable correct sample vs median correct sample | x1.114 | [1.099, 1.129] |
| Most draftable correct sample vs greedy output | x1.013 | [0.989, 1.038] |
| Same, on the 148 prompts where greedy is correct | x1.043 | [1.019, 1.065] |

Per set vs greedy: GSM8K x1.055, MATH x0.981, MBPP x1.027. The greedy output is at least as draftable as the
best correct sample on 61 of 164 prompts. Rule: GO needs x1.05 vs greedy AND vs median. Verdict: NO-GO.

Meaning: random samples are less draftable than greedy text. Thus a "best of 8" choice looks good against the
median, but not against greedy. Greedy decoding already picks high-probability text, and the drafter predicts
high-probability text well. Selection-based self-distillation has little room.

### 3.2 F1-oldfull (full fine-tune on the simple-drift p100 data)

Recipe: all 36 decoder layers train; embeddings, final norm and lm_head frozen; lr 1e-5; FP32 master weights;
2 epochs; 1,528 sequences (408,074 response tokens); 382 optimizer steps; 6.4 min; peak 61.8 GiB. Loss 0.175 to
0.097. Strict decoding with the pinned drafter, against the pinned strict pair on the same GPU.

| Item | Value | Rule | Met |
|---|---|---|---|
| S1 rounds | x0.906 [0.891, 0.922] | <= 0.95, upper <= 0.98 | yes |
| S2 accuracy | -4.15 pts [-5.58, -2.72] (1,827 vs 1,920 of 2,240) | >= -1.0, lower > -2.0 | no |
| S3 length | x0.930 [0.911, 0.948] | within [0.95, 1.05] | no |
| Tokens per round | x1.026 [1.016, 1.036] | (report) | - |

| Set | Rounds | Length | Tokens per round | Accuracy |
|---|---|---|---|---|
| GSM8K | x0.916 | x0.971 | x1.060 | -2.35 pts |
| MATH-500 | x0.893 | x0.897 | x1.004 | -5.60 pts |
| HumanEval | x0.900 | x0.891 | x0.990 | -17.1 pts (114 vs 142; 34 lost, 6 won) |
| MBPP | x0.915 | x0.927 | x1.014 | -2.33 pts (157 vs 163; 28 lost, 22 won) |

Verdict: FAIL. The code outputs keep their code blocks, so this is not a format break. The fine-tuned target
writes shorter and less careful answers. Most of the round cut comes from shorter text, not from more accepted
tokens per round. The code grades were complete (421 of 421).

## 4. Drafter trained for the relaxed rule (Q3)

Arms (co-align-v1 drafter-auf recipe: 8,374 sequences, seed 17, lr 1e-4, 6,280 steps):

- R1-relaxcut: the AUF loss stops at the first mismatch that delta-4 cannot admit (gap > 4 nats, third mismatch
  in a block, or omega < 1), not at the first mismatch.
- R2-relaxset: R1 plus a set loss (weight 1.0) at admitted mismatches: -log of the drafter probability mass on the
  tokens within 4 nats of the target top-1.

Before training, the support statistics predicted a small effect. On 1,974 training blocks, the relaxed support
is only x1.046 longer than the AUF support, and only 9.7 % of blocks change.

| Item (vs drafter-auf under delta-4, 2,240 prompts) | R1-relaxcut | R2-relaxset | Rule |
|---|---|---|---|
| Rounds | x1.015 [1.001, 1.028] | x1.003 [0.990, 1.016] | <= 0.97, upper < 1.00 |
| Tokens per round | x0.997 | x1.003 | (report) |
| Length | x1.011 | x1.006 | (report) |
| Accuracy vs pinned delta-4 | -0.31 pts [-1.38, +0.76] | +0.09 pts [-0.94, +1.16] | within 1 pt |
| Strict tokens per round vs drafter-auf strict | x0.999 | x1.000 | >= 0.98 |
| Strict outputs identical to pinned strict | 2,240 of 2,240 | 2,240 of 2,240 | (lossless check) |
| Verdict | FAIL | FAIL | |

Code pass counts under delta-4 (of 421): drafter-auf 300, R1 298, R2 302. Refit (steps 50-54) did not run,
because it needs a G-P GO.

## 5. CPU analyses (Q4)

Inputs: the existing praj and 3090 full sets and 10,212 D1 branches. No new praj job.

1. **Harm is a property of the prompt.** 41 prompts lose accuracy under delta-4 on both GPUs. Chance gives 3.7
   (odds ratio 34 [21, 56]).
2. **A gate cannot use this.** The best harm AUC is 0.637 [0.594, 0.679] (approximate) and 0.612 [0.567, 0.658]
   (exact). The rule needed 0.65. The same scores also predict gains (AUC 0.60 to 0.66). At 10 % gated, a gate
   avoids 26 to 39 harms and loses 24 to 32 gains.
3. **No rollback signal.** Within-prompt AUC 0.481 [0.422, 0.540].
4. **Post-answer free acceptance, upper bound.** On delta-4 outputs, free acceptance after the end of the graded
   code block could cut 21.5 % [19.8, 23.4] of HumanEval rounds and 29.0 % [27.2, 30.8] of MBPP rounds, if the
   length stays the same. Math gives less than 2 %. This led to the arm PA-delta4 (plan section 7).

## 6. Post-answer arm PA-delta4

Rule: delta-4-k1-m2-ledger, plus free acceptance of every mismatch after the end of the graded code block. Code
sets only. Full set 2026-10-29 03:14 to 03:50 UTC / 08:44 to 09:20 IST. Gate 03:50 UTC / 09:20 IST.

| Item (vs pinned delta-4) | Value | Rule | Met |
|---|---|---|---|
| C1 code rounds | x1.616 [1.524, 1.705] | <= 0.85, upper <= 0.90 | no |
| C2 graded prefix identical | 420 of 421 (99.8 %) | >= 99 % | yes |
| C3 code accuracy | 300 vs 301 of 421, -0.24 pts | within 1 pt | yes |
| C4 math outputs identical | 1,819 of 1,819 | >= 99 % | yes |
| Verdict | FAIL | | |

| Report item (no threshold) | Value |
|---|---|
| Code length | x3.02 [2.81, 3.24] (HumanEval x2.66, MBPP x3.34) |
| Tail length (text after the graded block) | x5.72 [5.21, 6.24] |
| Outputs at the 2,048 cap | 183 of 421 (delta-4: 0) |
| Tail target NLL per token | 0.826 vs 0.122 nats (+0.70 [0.61, 0.82]); flag: worse by more than 0.5 nats |
| Tails that stop parsing as Python | 217 of the 400 tails that parse under delta-4 (54 %) |
| Free admissions, free rounds | 35,500 admissions in 22,811 rounds |

Tokens per round go up (x1.87 on code), but the text grows more (x3.02), so the total rounds go up. Without the
target's check, the drafter's text after the answer drifts into repeated tokens. The target's own stop token wins
only at a mismatch (389 rounds), and in the drifted text the target seldom wants to stop. The CPU estimate assumed
the same length. That assumption is false. The graded answers do not change, so this arm is safe for the grade,
but it is slower.

Smoke result before the run (6 to 8 code prompts): code rounds x1.39 to x1.72. The full run agrees.

Two rule choices were made during the smoke test, before any full run (agent B2). Both follow
scripts/ov_cpu_post_answer.py, which plan section 7 names. No gate changed.

1. A mismatch is not free if the draft token or the target's own token is a stop token. The first version
   blocked only a draft stop token. Then free text replaced the target's decision to stop.
2. For MBPP, the graded block is also the grader's fallback: the first closed code block with a `def`. MBPP prompts
   do not give the function name. Without the fallback, free mode started on only 23 of 257 outputs.

Smoke result (6 to 8 code prompts): the free text after the answer turns into repeated tokens until the cap.
Code rounds went UP (x1.39 to x1.72), because the CPU estimate assumed the same length.

## 7. STACK and speed

Exclusive speed run (step 90): 2026-10-29 03:51 to 05:18 UTC / 09:21 to 10:48 IST. Official evaluator, 5 sets x 32
prompts (MT-Bench has 2 turns: 192 prompt-turns), cap 2048, 3 passes, 3,072 timed calls. The exclusive gate opened
at once. Contaminated calls: 0 of 3,072. hook-strict outputs equal strict outputs on 576 of 576 calls. Every timed
output of strict, delta-4, auf-strict and auf-delta4 equals its full-set output (96 of 96 per arm and set), so the
full-set accuracy applies to these outputs. The main session recomputed every ratio from records.jsonl.

| Pair (throughput, tokens per second) | Ratio | Interval | Rounds on the full sets |
|---|---|---|---|
| auf-delta4 vs strict | x1.141 | [1.104, 1.177] | x0.802 |
| auf-delta4 vs delta-4 | x1.054 | [1.015, 1.094] | x0.926 |
| auf-strict vs strict | x1.034 | [1.028, 1.040] | x0.939 (lossless) |
| delta-4 vs strict | x1.083 | [1.054, 1.113] | x0.866 (vd-v1: x1.085) |
| strict vs the plain target (no drafter) | x3.48 | [3.24, 3.75] | - |
| auf-delta4 vs the plain target | x3.97 | [3.67, 4.32] | - |

Throughput: plain target 92.7, strict 322.9, auf-strict 333.8, delta-4 349.5, auf-delta4 368.2 tokens per second.
Wall-time ratio of auf-delta4 vs strict: x0.843 [0.797, 0.889].

| Set (32 prompts; MT-Bench 64 turns) | auf-delta4 vs strict | auf-delta4 vs delta-4 | auf-strict vs strict |
|---|---|---|---|
| GSM8K | x1.278 [1.232, 1.328] | x1.150 [1.106, 1.195] | x1.084 [1.060, 1.111] |
| HumanEval | x1.236 [1.149, 1.329] | x1.086 [1.020, 1.169] | x1.026 [1.010, 1.042] |
| MATH-500 | x1.154 [1.106, 1.204] | x1.040 [0.987, 1.104] | x1.034 [1.021, 1.048] |
| MBPP | x1.182 [1.131, 1.243] | x1.040 [0.990, 1.099] | x1.041 [1.025, 1.060] |
| MT-Bench | x1.123 [1.085, 1.169] | x1.063 [1.020, 1.116] | x1.025 [1.017, 1.034] |

Notes:

1. A round cut of 20 % gives a speed gain of 14 %. Each round also has a fixed cost (drafter pass, verify pass
   overhead), so speed grows less than 1 / rounds.
2. auf-strict runs through the admission hook path. That path costs 0.5 % (hook-strict vs strict x0.995). Against
   hook-strict, auf-strict is x1.040 [1.034, 1.046].
3. The pooled ratio (x1.141) is below most per-set ratios, because MT-Bench has the longest outputs and so the most
   weight in a tokens-per-second pool. MT-Bench has no accuracy check.
4. This is post-hoc (plan section 8). It combines two earlier results. It is not a new method. Its accuracy cost
   (-0.58 pts [-1.65, +0.49]) is not different from 0 at 95 %, but the interval allows a loss of up to 1.65 points.

Full-set numbers (plan section 8, post-hoc, recomputed by the main session):

| Pair vs the pinned strict pair | Rounds | Length | Accuracy |
|---|---|---|---|
| drafter-auf, strict | x0.939 [0.936, 0.941] | x1.000 (identical text) | equal |
| pinned drafter, delta-4 | x0.866 [0.854, 0.878] | x0.977 | -0.45 pts |
| drafter-auf, delta-4 | x0.802 [0.790, 0.813] | x0.978 [0.963, 0.993] | -0.58 pts [-1.65, +0.49] (1,907 vs 1,920) |

drafter-auf under delta-4 against the pinned drafter under delta-4: rounds x0.926 [0.913, 0.940].
The drafter-auf checkpoint is a full BF16 drafter (no adapter), so it has no extra cost at run time.

## 8. What is established

1. **Target fine-tuning does not raise acceptance in this setup.** Selection on own samples has no room (G-P), and
   a full fine-tune buys rounds with accuracy (F1). Together with the earlier LoRA results (simple-drift,
   levers-v1, co-align-v1 stages 2-4), every target-side line tried is now closed.
2. **The drafter side and the verifier side work, and they add up.** The AUF drafter (lossless) and the delta-4 rule
   (small accuracy cost) together give x1.141 throughput over strict on praj.
3. **Training the drafter for the relaxed rule adds nothing.** The relaxed rule changes the drafter's training
   signal on only about 10 % of blocks.
4. **Unverified text is not free.** Free acceptance after the answer removes the target's control, and the text
   then does not stop.

What to claim: AUF drafter + delta-4 = x1.14 throughput, -0.6 pts accuracy (not significant), praj only, post-hoc
combination of two pre-registered results. What not to claim: a new method, a 3090 result for the stack, or any
target fine-tune gain.

Open next steps (not run; each needs the user's approval):

1. Run the stack on the local 3090 (full sets and exclusive speed), to check it on a second GPU as vd-v1 did.
2. Lossless tree verification for DFlash (DDTree / BASTION report up to +39 %) is the largest known lever left.

## 9. Deviations and notes

1. Plan section 8 is post-hoc. The main session wrote it after it saw the full-set rounds of drafter-auf, but
   before any speed data. It adds a measurement and changes no gate.
2. The main session stopped two smoke jobs of agent B2 that waited for the GPU lock (refit smoke step 53, PA smoke
   step 71). They wrote only to $O/smoke-B2. Refit gives SKIP tonight, and the real step 71 does the same work.
3. Step 90 compares auf-strict also with hook-strict, because auf-strict runs through the admission hook path and
   strict runs through the official decoder path.
4. The G-P interval is [0.989, 1.038] in the decision file and [0.987, 1.038] in the main session's own bootstrap.
   The difference comes from the bootstrap seed.

## 10. Files

- Plan: docs/overnight-2026-10-29-plan.md. Decisions: praj $O/decisions; local copies in
  results/overnight-1029/pulled/decisions/. Speed records: results/overnight-1029/pulled/speed/.
- Agent notes: results/overnight-1029/HARNESS.md, agent-C-notes.md, agent-B2-notes.md, cpu/summary.md.
- Full-set outputs: praj $O/fullset/<arm>; local copies in results/overnight-1029/pulled/fullset/.
- Code grades: results/overnight-1029/bridge/graded/.
- Smoke files to delete after review (about 16 GB, on praj): $R/models/target-drift/overnight-1029/
  {F1-oldfull-smoke-B2, refit-smoke-target-layers, refit-smoke-smoke} and
  $R/data/target-drift/overnight-1029-refit-smoke-B2. Not deleted: deletion needs the user's approval.
