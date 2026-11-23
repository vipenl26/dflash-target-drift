# E8 check on praj and the opening probe (20 November 2026)

Written on 20 November 2026, 16:50 IST. All times are IST. All numbers come from the result files in section 7.

## 1. Summary

- **E8 (big model trained on drafter-written text): small gain, real accuracy cost.** The fine-tuned big model
  (LoRA g8k0) needs 3 % fewer checks: tokens per check x1.034 [1.023, 1.045] on 2,240 problems. But accuracy
  falls by **1.8 points** [-2.9, -0.8], p = 0.001. HumanEval loses 6.1 points and MATH-500 loses 3.2 points.
- The 3090 run of the same model (another session, `results/d5g8k0-3090`) gives the same answer: x1.035 and
  -1.34 points. Two GPUs agree.
- This trade is worse than the drafter-side stack (trained drafter + delta-4 rule): x1.163 speed for -0.22 points.
- **Opening probe: NO-GO.** If the answer starts in a different way, the rest of the answer is not easier to draft.
  Chat and STEM, fair selection: x1.007 [0.991, 1.023]. This confirms the G-P pilot of 28 October (x1.013).
- praj is idle again. Nothing is committed to git.

## 2. Why we ran this

On 20 November praj (RTX PRO 6000 Blackwell, 96 GB, Slurm job 1526) was idle. The user chose two runs:

1. **E8 check.** Item 1 of the future work in `docs/mid-eval-material-2026-11-20.md`. The LoRA g8k0 finished at
   01:47 IST on 20 November. Nobody had measured it yet. Stop rule: stop E8 if block replay is below x1.01.
2. **Opening probe (gp2).** Item 7 of the same list. It was prepared on 17 November and not run.

## 3. What ran and when

| Step | Start | End | Time | Result |
|---|---|---|---|---|
| Set-up and smoke tests (helper agent) | - | 02:08 | - | both smokes passed (E8 2 min 23 s, probe 2 min 16 s) |
| Launch of the wrapper `run-both-praj.sh` | 12:10 | - | - | E8 first, then the probe |
| E8 block replay (2 processes) | 12:10 | 12:17 | 6 min 47 s | done, GPU peak 17,614 MiB |
| E8 full set (4 processes: 2 per arm) | 12:17 | 13:28 | 70 min 31 s | 2,240 of 2,240 per arm, GPU peak 40,433 MiB |
| Opening probe (openings, then 4 decode processes) | 13:28 | 15:44 | 136 min | 600 prompts x 9 arms |
| Copy back to friday and grade | 16:36 | 16:40 | about 4 min | graders: 0 errors |

All steps ended with failed = 0.

### 3.1 Set-up

- The code tree, the eval prompt caches, the two block caches, the g8k0 adapter (4 final files) and a zero adapter
  went to praj `flowday` (`/data/group_ravi/users/pratyush.jena/misc/flowday`). All sha256 sums matched.
- The probe scripts moved from the old `flowdrift` folder to `flowday`. The probe design did not change.
- `scripts/block_replay.py`: `--limit` now works in the second pass (`--adapter`). Before, it did nothing.
  New test: `tests/test_block_replay.py`. All 64 local tests pass.

## 4. E8: the fine-tuned big model

### 4.1 Model and protocol

- Big model: Qwen3-4B with LoRA g8k0 (rank 64, layers 34 and 35, `models/target-drift/d5-target-sft/g8k0`).
- Training data: `dflash5-g8k0`. The original drafter wrote the text and the big model checked it with a relaxed rule
  (gap 8 nats, no value gate). 40,000 prompts, 44.8 M tokens, 10.3 % drafter-only tokens.
- Training: plain SFT, LR 1e-4, 2 epochs, 34,106 rows, 8,527 steps (19 Nov 13:13 to 20 Nov 01:47, friday).
  Held-out loss 0.501 to 0.397. Agreement with the drafter text did not change (87.05 % to 87.05 %).
  Drift 0.093 nats per token (16 times the INT8 reference).
- Drafter: the original pinned DFlash-b16 (the same drafter that wrote the training text).
- Rule: strict DFlash (lossless). Thus the output is the greedy output of the big model that is used.
- Both big models (original and fine-tuned) ran on praj. Thus the comparison uses the same GPU.

### 4.2 Block replay

Block replay checks the stored draft blocks again with the new big model. It does not generate text. The blocks
come from the 3090. Thus we also replay a **zero adapter** (equal to the original model). The zero adapter shows
how much the GPU change alone moves the result.

| Prompt set | Blocks | g8k0 | Zero adapter (GPU change only) |
|---|---:|---|---|
| Benchmark cache (32 prompts x 5 sets) | 10,218 | **x1.017** [1.011, 1.022] | x1.001 [0.999, 1.003] |
| Development cache (96 prompts) | 4,666 | **x1.011** [1.003, 1.019] | x1.002 [0.999, 1.005] |

Benchmark cache, per set (g8k0): GSM8K x1.020, MATH-500 x1.004, HumanEval x1.004, MBPP x1.021,
**MT-Bench x1.046**. Blocks gained 886, blocks lost 460.

The result is above the stop line of x1.01, but only just.

### 4.3 Full set: checks and accuracy

Tokens per check (all 2,240 paired problems, cap 2,048 tokens):

| Set | Problems | Original | g8k0 | Ratio [95 % CI] |
|---|---:|---:|---:|---|
| GSM8K | 1,319 | 6.264 | 6.422 | x1.025 [1.015, 1.037] |
| MATH-500 | 500 | 7.850 | 8.240 | x1.050 [1.030, 1.071] |
| HumanEval | 164 | 6.558 | 6.600 | x1.006 [0.986, 1.028] |
| MBPP | 257 | 5.864 | 6.083 | x1.037 [0.978, 1.102] |
| **All** | 2,240 | 6.818 | 7.050 | **x1.034** [1.023, 1.045] |

- Checks (rounds): x0.972 [0.958, 0.986]. Answer length: x1.005 [0.986, 1.025]. Thus the gain does not come
  from shorter answers.
- Only 18 of 2,240 answers are the same text. The fine-tune changes almost every answer.

Accuracy (same problems, paired):

| Set | Original | g8k0 | Change [95 % CI] | McNemar p |
|---|---:|---:|---|---:|
| GSM8K | 91.6 % (1,208) | 90.9 % (1,199) | -0.7 [-2.0, +0.6] | 0.368 |
| MATH-500 | 81.4 % (407) | 78.2 % (391) | -3.2 [-5.8, -0.6] | 0.023 |
| HumanEval | 86.6 % (142) | 80.5 % (132) | **-6.1** [-11.0, -1.8] | 0.021 |
| MBPP | 63.4 % (163) | 61.5 % (158) | -1.9 [-4.7, +0.8] | 0.267 |
| **All** | 85.7 % (1,920) | 83.9 % (1,880) | **-1.8** [-2.9, -0.8] | 0.001 |

- Only answers that finished below the cap (2,142 problems): -1.3 points [-2.3, -0.2], p = 0.019.
  Thus the loss is not only from cut answers.
- HumanEval is again the weakest set. The failure analysis of 17 November found the same weak set for the relaxed rule.

### 4.4 Comparison with the 3090 run

Another session tested the same adapter on the 3090 (`results/d5g8k0-3090/report.md`, 20 Nov 02:14 to 05:58).

| Measure | praj (this run) | 3090 |
|---|---|---|
| Tokens per check | x1.034 [1.023, 1.045] | x1.035 [1.024, 1.046] |
| Accuracy | -1.8 [-2.9, -0.8] | -1.34 [-2.41, -0.31] |
| HumanEval | -6.1 | -5.49 |
| Speed (3090 only; speed is measured only on the 3090) | - | x1.110 [1.046, 1.183], but the wall time is x0.966 (not significant) and the answers are 7 % longer |

The original model scores 85.7 % on praj and 85.2 % on the 3090. The two GPUs give slightly different greedy text.
Thus compare each GPU only with its own baseline.

The same session also tested g8k0 with the delta-4 rule on the 3090 (`results/d5g8k0-relax-3090`): x1.185 speed
against strict DFlash, but -2.90 points. The accuracy losses add up.

### 4.5 What E8 tells us

- Training the big model on drafter-written text **does** move acceptance. This is the first target-side gain
  above noise (earlier target lines: x1.004, x1.008).
- But the gain is small (about 3 %) and it costs 1.3 to 1.8 points. The trained drafter with the delta-4 rule gives
  x1.163 for -0.22 points. Thus g8k0 is not a useful addition.
- The held-out agreement with the drafter text stayed flat during training (87.05 %). The model learned the
  training text (loss fell), but it did not learn to agree with the drafter in general.

## 5. Opening probe (gp2)

### 5.1 Question and design

Question: if the answer starts in a different way, is the rest of the greedy answer easier to draft?

- 600 prompts: chat 200, STEM 120, math 90, code 90, GSM8K 100.
- 9 arms per prompt. Arm 0: the first 32 tokens of the greedy answer. Arms 1 to 8: 32 sampled tokens
  (temperature 0.8, top-p 0.95, seed 17).
- After the opening, the original big model continues greedy with strict DFlash (trained drafter AUF, at most
  480 new tokens). Only the continuation is scored: tokens per check.
- Guards: the arm must finish like arm 0, the length must be 0.8 to 1.25 times that of arm 0, and for GSM8K the
  answer must be correct.
- Two scores:
  - **Oracle**: pick the best arm with the same data that is scored. Luck makes this number too high. It is an
    upper limit only.
  - **Held-out**: pick the arm with one half of the checks and score it on the other half. This is the fair number.
- Decision rule (written before the run): GO if held-out >= 1.05 with the lower end > 1.0 and oracle >= 1.1.
  NO-GO if oracle < 1.05 or the upper end of held-out < 1.03.

### 5.2 Results (guarded)

| Set | Prompts used | Arm 0 tokens per check | Mean sampled arm | Oracle | Held-out (fair) | Persistence r |
|---|---:|---:|---|---|---|---|
| Chat | 183 | 3.04 | 0.993 | 1.117 | 1.012 [0.990, 1.034] | 0.03 |
| STEM | 119 | 4.39 | 0.997 | 1.057 | 0.993 [0.973, 1.014] | 0.05 |
| Math | 90 | 7.48 | 1.000 | 1.097 | 1.005 [0.978, 1.033] | 0.02 |
| Code | 90 | 5.23 | 0.994 | 1.134 | 0.975 [0.946, 1.010] | -0.03 |
| GSM8K | 94 | 7.34 | 1.003 | 1.096 | 0.994 [0.970, 1.017] | 0.02 |
| **Chat + STEM** | 302 | 3.42 | 0.994 | 1.099 | **1.007** [0.991, 1.023] | 0.03 |
| **All** | 576 | 4.34 | 0.995 | 1.104 | **1.001** [0.988, 1.014] | 0.01 |

- **Decision: NO-GO.** The upper end of the held-out interval (1.023) is below 1.03.
- The oracle (x1.10) looks good, but it is luck: the arm that is best on one half of an answer is not best on the
  other half (persistence r = 0.01 to 0.05, near zero).
- The unguarded numbers are the same (chat + STEM held-out x1.012 [0.994, 1.031]).

### 5.3 What the probe tells us

The start of the answer does not control how easy the rest is to draft. Differences between samples are noise.
This closes the "choose a better answer" idea for both gaps of the G-P pilot (no chat or STEM prompts, and
scoring of sampled text).

## 6. Effect on the plan to the final evaluation

Changes to section 3 of `docs/mid-eval-material-2026-11-20.md`:

- Item 1 (finish E8): **done**. Result: x1.034 checks, -1.3 to -1.8 points. Not kept.
- Item 7 (opening probe): **done**, NO-GO.
- The next items stay: HumanEval fix (strict rule until the code block opens), lossless draft trees, drafter
  word-start misses, D5 drafter full-set accuracy, DSpark pair.

## 7. Files

| What | Where |
|---|---|
| E8 chain, wrapper, push and pull scripts | `results/e8-g8k0/` (`README.md`, `chain-praj.sh`, `run-both-praj.sh`) |
| E8 block replay | `results/e8-g8k0/block-replay/summary.md` |
| E8 tokens per check | `results/e8-g8k0/praj-rounds.md` |
| E8 accuracy report | `results/e8-g8k0/e8-fullset-correctness.md` |
| E8 3090 run (other session) | `results/d5g8k0-3090/report.md`, `results/d5g8k0-relax-3090/report.md` |
| Opening probe | `results/gp2-opening-probe/summary.md`, `README.md` |
| praj logs | `flowday/logs/e8-g8k0/`, `flowday/logs/gp2-opening-probe/` (copied to friday) |
| Catalog entry | `docs/experiment-catalog-2026-11-10.md`, end of the E8 line |

To run again: see `results/e8-g8k0/README.md` and `results/gp2-opening-probe/README.md`. A new launch skips the
outputs that exist.
