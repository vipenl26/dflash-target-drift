# vd-v1 correctness: do the admission rules keep answers correct?

Generated 2026-10-27 09:15 UTC / 2026-10-27 14:45 IST by `scripts/vd_v1_correctness.py`.

- Runs (under `results/`): `dflash-baseline-praj`, `dflash-vd-v1-delta-2-k1-m2-ledger`, `dflash-vd-v1-delta-4-k1-m2-ledger`, `dflash-vd-v1-delta-1-k0`. Strict run: `dflash-baseline-praj`.
- Sets: gsm8k, math500, humaneval, mbpp; 32 prompts per set (the same prompts in every run). MT-Bench is not graded.
- Decoding: greedy, max_new_tokens 512, thinking off. `ar` is the plain target; `dflash` is the decoder under test.
- Graded outputs: 1024 (572 unique gradings; identical outputs for the same prompt are graded once).
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Grader errors: 0.

## How to read

Each set has only 32 prompts, so power is low. With 32 paired prompts the exact McNemar test reaches p < 0.05 only if at least 6 discordant prompts all go the same way (6 vs 0 gives p = 0.031; 5 vs 0 gives p = 0.0625), so one set cannot show a difference smaller than about 6/32 = 19 points. Pooled over 128 prompts, with the largest discordance rate seen here (5.5% of prompts change pass/fail between the two outputs), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.055/128) = 5.8 points. A confidence interval that includes 0 does not show that the rules are safe; it shows that a loss smaller than the interval width is not excluded. With few discordant prompts the percentile bootstrap interval is coarse and one-sided (one discordant prompt out of 32 gives [+0.0, +9.4] or [-9.4, +0.0]); read the paired counts and the McNemar p with it. Compare every rule difference with the noise floor (section 3): strict dflash and ar already differ on some prompts because BF16 verification is not exact. MATH-500 outputs reach a stop token within 512 tokens in only 7-10 of 32 cases per run and mode. A cut output passes only if a correct \boxed{} answer appears before the cut, so the MATH-500 grade mainly measures whether the answer appears early, not whether the reasoning is correct. The "both completed" tables remove this effect but keep only a few MATH-500 prompts.

## 1. Accuracy per run, set and mode

Cells: passed/n, then completed outputs (a stop token within 512 tokens) in brackets.

| run | mode | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---|---:|---:|---:|---:|---:|
| baseline-praj | ar | 29/32 [31] | 8/32 [7] | 26/32 [24] | 16/32 [31] | 79/128 [93] |
| baseline-praj | dflash | 27/32 [29] | 9/32 [8] | 26/32 [23] | 16/32 [31] | 78/128 [91] |
| delta-2-k1-m2-ledger | ar | 29/32 [31] | 8/32 [7] | 26/32 [24] | 16/32 [31] | 79/128 [93] |
| delta-2-k1-m2-ledger | dflash | 28/32 [30] | 8/32 [8] | 27/32 [25] | 16/32 [31] | 79/128 [94] |
| delta-4-k1-m2-ledger | ar | 29/32 [31] | 8/32 [7] | 26/32 [24] | 16/32 [31] | 79/128 [93] |
| delta-4-k1-m2-ledger | dflash | 28/32 [30] | 9/32 [10] | 30/32 [24] | 16/32 [31] | 83/128 [95] |
| delta-1-k0 | ar | 29/32 [31] | 8/32 [7] | 26/32 [24] | 16/32 [31] | 79/128 [93] |
| delta-1-k0 | dflash | 27/32 [30] | 10/32 [10] | 27/32 [23] | 16/32 [30] | 80/128 [93] |

Grade status counts (dflash and ar):

| run | mode | set | statuses |
|---|---|---|---|
| baseline-praj | ar | gsm8k | correct: 29, no-answer: 1, wrong: 2 |
| baseline-praj | ar | math500 | correct: 8, no-answer: 24 |
| baseline-praj | ar | humaneval | failed: 5, passed: 26, syntax-error: 1 |
| baseline-praj | ar | mbpp | failed: 16, passed: 16 |
| baseline-praj | dflash | gsm8k | correct: 27, no-answer: 3, wrong: 2 |
| baseline-praj | dflash | math500 | correct: 9, no-answer: 22, wrong: 1 |
| baseline-praj | dflash | humaneval | failed: 5, passed: 26, syntax-error: 1 |
| baseline-praj | dflash | mbpp | failed: 16, passed: 16 |
| delta-2-k1-m2-ledger | ar | gsm8k | correct: 29, no-answer: 1, wrong: 2 |
| delta-2-k1-m2-ledger | ar | math500 | correct: 8, no-answer: 24 |
| delta-2-k1-m2-ledger | ar | humaneval | failed: 5, passed: 26, syntax-error: 1 |
| delta-2-k1-m2-ledger | ar | mbpp | failed: 16, passed: 16 |
| delta-2-k1-m2-ledger | dflash | gsm8k | correct: 28, no-answer: 2, wrong: 2 |
| delta-2-k1-m2-ledger | dflash | math500 | correct: 8, no-answer: 24 |
| delta-2-k1-m2-ledger | dflash | humaneval | failed: 5, passed: 27 |
| delta-2-k1-m2-ledger | dflash | mbpp | failed: 16, passed: 16 |
| delta-4-k1-m2-ledger | ar | gsm8k | correct: 29, no-answer: 1, wrong: 2 |
| delta-4-k1-m2-ledger | ar | math500 | correct: 8, no-answer: 24 |
| delta-4-k1-m2-ledger | ar | humaneval | failed: 5, passed: 26, syntax-error: 1 |
| delta-4-k1-m2-ledger | ar | mbpp | failed: 16, passed: 16 |
| delta-4-k1-m2-ledger | dflash | gsm8k | correct: 28, no-answer: 2, wrong: 2 |
| delta-4-k1-m2-ledger | dflash | math500 | correct: 9, no-answer: 22, wrong: 1 |
| delta-4-k1-m2-ledger | dflash | humaneval | failed: 2, passed: 30 |
| delta-4-k1-m2-ledger | dflash | mbpp | failed: 16, passed: 16 |
| delta-1-k0 | ar | gsm8k | correct: 29, no-answer: 1, wrong: 2 |
| delta-1-k0 | ar | math500 | correct: 8, no-answer: 24 |
| delta-1-k0 | ar | humaneval | failed: 5, passed: 26, syntax-error: 1 |
| delta-1-k0 | ar | mbpp | failed: 16, passed: 16 |
| delta-1-k0 | dflash | gsm8k | correct: 27, no-answer: 2, wrong: 3 |
| delta-1-k0 | dflash | math500 | correct: 10, no-answer: 22 |
| delta-1-k0 | dflash | humaneval | failed: 4, passed: 27, timeout: 1 |
| delta-1-k0 | dflash | mbpp | failed: 15, passed: 16, timeout: 1 |

## 2. Determinism of the ar outputs

Each run decodes the same prompts with plain target decoding (`ar`) before its dflash pass. Differ = ar outputs whose token ids differ from the `baseline-praj` ar outputs; grade differs = ar outputs whose pass/fail differs.

| run | gsm8k | math500 | humaneval | mbpp |
|---|---:|---:|---:|---:|
| delta-2-k1-m2-ledger | 0/32 differ, 0 grade | 0/32 differ, 0 grade | 0/32 differ, 0 grade | 0/32 differ, 0 grade |
| delta-4-k1-m2-ledger | 0/32 differ, 0 grade | 0/32 differ, 0 grade | 0/32 differ, 0 grade | 0/32 differ, 0 grade |
| delta-1-k0 | 0/32 differ, 0 grade | 0/32 differ, 0 grade | 0/32 differ, 0 grade | 0/32 differ, 0 grade |

ar accuracy per run (pooled): baseline-praj 79/128; delta-2-k1-m2-ledger 79/128; delta-4-k1-m2-ledger 79/128; delta-1-k0 79/128.

dflash outputs whose token ids equal the ar output of the same run and prompt:

| run | gsm8k | math500 | humaneval | mbpp |
|---|---:|---:|---:|---:|
| baseline-praj | 13/32 | 7/32 | 12/32 | 18/32 |
| delta-2-k1-m2-ledger | 0/32 | 0/32 | 0/32 | 0/32 |
| delta-4-k1-m2-ledger | 0/32 | 0/32 | 0/32 | 0/32 |
| delta-1-k0 | 0/32 | 0/32 | 0/32 | 1/32 |

## 3. Noise floor: strict dflash vs strict ar

Both outputs come from the strict run. Strict verification keeps the target output in exact arithmetic; in BF16 the two paths can still drift apart. Paired over prompts: diff = dflash - ar; the bootstrap resamples prompts (10,000 resamples, seed 0; pooled: stratified by set).

| set | n | dflash | ar | diff (pts) | 95% CI (pts) | both | dflash only | ar only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 32 | 27 (84.4%) | 29 (90.6%) | -6.2 | [-15.6, +0.0] | 27 | 0 | 2 | 3 | 0.500 |
| math500 | 32 | 9 (28.1%) | 8 (25.0%) | +3.1 | [+0.0, +9.4] | 8 | 1 | 0 | 23 | 1.000 |
| humaneval | 32 | 26 (81.2%) | 26 (81.2%) | +0.0 | [+0.0, +0.0] | 26 | 0 | 0 | 6 | 1.000 |
| mbpp | 32 | 16 (50.0%) | 16 (50.0%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 16 | 1.000 |
| **pooled** | 128 | 78 (60.9%) | 79 (61.7%) | -0.8 | [-3.1, +1.6] | 77 | 1 | 2 | 48 | 1.000 |

## 4. Main comparison: rule dflash vs strict dflash

Same prompts. diff = rule - strict. Pooled concatenates the prompts of all sets; the bootstrap is stratified by set.

### delta-2-k1-m2-ledger: all prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 32 | 28 (87.5%) | 27 (84.4%) | +3.1 | [+0.0, +9.4] | 27 | 1 | 0 | 4 | 1.000 |
| math500 | 32 | 8 (25.0%) | 9 (28.1%) | -3.1 | [-12.5, +6.2] | 7 | 1 | 2 | 22 | 1.000 |
| humaneval | 32 | 27 (84.4%) | 26 (81.2%) | +3.1 | [-6.2, +12.6] | 25 | 2 | 1 | 4 | 1.000 |
| mbpp | 32 | 16 (50.0%) | 16 (50.0%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 16 | 1.000 |
| **pooled** | 128 | 79 (61.7%) | 78 (60.9%) | +0.8 | [-3.1, +4.7] | 75 | 4 | 3 | 46 | 1.000 |

### delta-2-k1-m2-ledger: prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 29 | 27 (93.1%) | 27 (93.1%) | +0.0 | [+0.0, +0.0] | 27 | 0 | 0 | 2 | 1.000 |
| math500 | 7 | 7 (100.0%) | 7 (100.0%) | +0.0 | [+0.0, +0.0] | 7 | 0 | 0 | 0 | 1.000 |
| humaneval | 21 | 19 (90.5%) | 20 (95.2%) | -4.8 | [-14.3, +0.0] | 19 | 0 | 1 | 1 | 1.000 |
| mbpp | 31 | 16 (51.6%) | 16 (51.6%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 15 | 1.000 |
| **pooled** | 88 | 69 (78.4%) | 70 (79.5%) | -1.1 | [-3.4, +0.0] | 69 | 0 | 1 | 18 | 1.000 |

### delta-4-k1-m2-ledger: all prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 32 | 28 (87.5%) | 27 (84.4%) | +3.1 | [+0.0, +9.4] | 27 | 1 | 0 | 4 | 1.000 |
| math500 | 32 | 9 (28.1%) | 9 (28.1%) | +0.0 | [-9.4, +9.4] | 8 | 1 | 1 | 22 | 1.000 |
| humaneval | 32 | 30 (93.8%) | 26 (81.2%) | +12.5 | [+3.1, +25.0] | 26 | 4 | 0 | 2 | 0.125 |
| mbpp | 32 | 16 (50.0%) | 16 (50.0%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 16 | 1.000 |
| **pooled** | 128 | 83 (64.8%) | 78 (60.9%) | +3.9 | [+0.0, +7.8] | 77 | 6 | 1 | 44 | 0.125 |

### delta-4-k1-m2-ledger: prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 29 | 27 (93.1%) | 27 (93.1%) | +0.0 | [+0.0, +0.0] | 27 | 0 | 0 | 2 | 1.000 |
| math500 | 7 | 7 (100.0%) | 7 (100.0%) | +0.0 | [+0.0, +0.0] | 7 | 0 | 0 | 0 | 1.000 |
| humaneval | 21 | 21 (100.0%) | 20 (95.2%) | +4.8 | [+0.0, +14.3] | 20 | 1 | 0 | 0 | 1.000 |
| mbpp | 31 | 16 (51.6%) | 16 (51.6%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 15 | 1.000 |
| **pooled** | 88 | 71 (80.7%) | 70 (79.5%) | +1.1 | [+0.0, +3.4] | 70 | 1 | 0 | 17 | 1.000 |

### delta-1-k0: all prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 32 | 27 (84.4%) | 27 (84.4%) | +0.0 | [+0.0, +0.0] | 27 | 0 | 0 | 5 | 1.000 |
| math500 | 32 | 10 (31.2%) | 9 (28.1%) | +3.1 | [-6.2, +12.5] | 8 | 2 | 1 | 21 | 1.000 |
| humaneval | 32 | 27 (84.4%) | 26 (81.2%) | +3.1 | [+0.0, +9.4] | 26 | 1 | 0 | 5 | 1.000 |
| mbpp | 32 | 16 (50.0%) | 16 (50.0%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 16 | 1.000 |
| **pooled** | 128 | 80 (62.5%) | 78 (60.9%) | +1.6 | [-1.6, +4.7] | 77 | 3 | 1 | 47 | 0.625 |

### delta-1-k0: prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 29 | 27 (93.1%) | 27 (93.1%) | +0.0 | [+0.0, +0.0] | 27 | 0 | 0 | 2 | 1.000 |
| math500 | 8 | 8 (100.0%) | 8 (100.0%) | +0.0 | [+0.0, +0.0] | 8 | 0 | 0 | 0 | 1.000 |
| humaneval | 20 | 19 (95.0%) | 19 (95.0%) | +0.0 | [+0.0, +0.0] | 19 | 0 | 0 | 1 | 1.000 |
| mbpp | 30 | 15 (50.0%) | 15 (50.0%) | +0.0 | [+0.0, +0.0] | 15 | 0 | 0 | 15 | 1.000 |
| **pooled** | 87 | 69 (79.3%) | 69 (79.3%) | +0.0 | [+0.0, +0.0] | 69 | 0 | 0 | 18 | 1.000 |

## 5. Rule dflash vs strict ar (the target output)

diff = rule dflash - strict ar.

### delta-2-k1-m2-ledger

| set | n | rule | target | diff (pts) | 95% CI (pts) | both | rule only | target only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 32 | 28 (87.5%) | 29 (90.6%) | -3.1 | [-12.6, +6.2] | 27 | 1 | 2 | 2 | 1.000 |
| math500 | 32 | 8 (25.0%) | 8 (25.0%) | +0.0 | [-9.4, +9.4] | 7 | 1 | 1 | 23 | 1.000 |
| humaneval | 32 | 27 (84.4%) | 26 (81.2%) | +3.1 | [-6.2, +12.6] | 25 | 2 | 1 | 4 | 1.000 |
| mbpp | 32 | 16 (50.0%) | 16 (50.0%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 16 | 1.000 |
| **pooled** | 128 | 79 (61.7%) | 79 (61.7%) | +0.0 | [-4.7, +4.7] | 75 | 4 | 4 | 45 | 1.000 |

### delta-4-k1-m2-ledger

| set | n | rule | target | diff (pts) | 95% CI (pts) | both | rule only | target only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 32 | 28 (87.5%) | 29 (90.6%) | -3.1 | [-9.4, +0.0] | 28 | 0 | 1 | 3 | 1.000 |
| math500 | 32 | 9 (28.1%) | 8 (25.0%) | +3.1 | [+0.0, +9.4] | 8 | 1 | 0 | 23 | 1.000 |
| humaneval | 32 | 30 (93.8%) | 26 (81.2%) | +12.5 | [+3.1, +25.0] | 26 | 4 | 0 | 2 | 0.125 |
| mbpp | 32 | 16 (50.0%) | 16 (50.0%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 16 | 1.000 |
| **pooled** | 128 | 83 (64.8%) | 79 (61.7%) | +3.1 | [+0.0, +7.0] | 78 | 5 | 1 | 44 | 0.219 |

### delta-1-k0

| set | n | rule | target | diff (pts) | 95% CI (pts) | both | rule only | target only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 32 | 27 (84.4%) | 29 (90.6%) | -6.2 | [-15.6, +0.0] | 27 | 0 | 2 | 3 | 0.500 |
| math500 | 32 | 10 (31.2%) | 8 (25.0%) | +6.2 | [-6.2, +18.8] | 7 | 3 | 1 | 21 | 0.625 |
| humaneval | 32 | 27 (84.4%) | 26 (81.2%) | +3.1 | [+0.0, +9.4] | 26 | 1 | 0 | 5 | 1.000 |
| mbpp | 32 | 16 (50.0%) | 16 (50.0%) | +0.0 | [+0.0, +0.0] | 16 | 0 | 0 | 16 | 1.000 |
| **pooled** | 128 | 80 (62.5%) | 79 (61.7%) | +0.8 | [-3.1, +4.7] | 76 | 4 | 3 | 45 | 1.000 |

## 6. Discordant prompts (rule dflash vs strict dflash)

set:prompt (row or task id): strict status -> rule status; tokens strict -> rule; admissions in the rule output.

- **delta-2-k1-m2-ledger** (7): gsm8k:3 (991): no-answer -> correct, 512 -> 429 tok, 12 adm; math500:8 (test/number_theory/109.json): correct -> no-answer, 397 -> 512 tok, 13 adm; math500:19 (test/precalculus/1199.json): correct -> no-answer, 512 -> 512 tok, 16 adm; math500:23 (test/prealgebra/1558.json): no-answer -> correct, 512 -> 480 tok, 10 adm; humaneval:15 (HumanEval/121): syntax-error -> passed, 512 -> 434 tok, 12 adm; humaneval:25 (HumanEval/39): failed -> passed, 512 -> 512 tok, 11 adm; humaneval:28 (HumanEval/59): passed -> failed, 432 -> 379 tok, 8 adm
- **delta-4-k1-m2-ledger** (7): gsm8k:12 (1070): no-answer -> correct, 512 -> 420 tok, 11 adm; math500:8 (test/number_theory/109.json): correct -> no-answer, 397 -> 512 tok, 12 adm; math500:23 (test/prealgebra/1558.json): no-answer -> correct, 512 -> 480 tok, 10 adm; humaneval:1 (HumanEval/67): failed -> passed, 469 -> 360 tok, 9 adm; humaneval:13 (HumanEval/108): failed -> passed, 512 -> 403 tok, 12 adm; humaneval:15 (HumanEval/121): syntax-error -> passed, 512 -> 512 tok, 9 adm; humaneval:25 (HumanEval/39): failed -> passed, 512 -> 512 tok, 13 adm
- **delta-1-k0** (4): math500:2 (test/number_theory/753.json): no-answer -> correct, 512 -> 493 tok, 17 adm; math500:19 (test/precalculus/1199.json): correct -> no-answer, 512 -> 512 tok, 22 adm; math500:23 (test/prealgebra/1558.json): no-answer -> correct, 512 -> 498 tok, 19 adm; humaneval:25 (HumanEval/39): failed -> passed, 512 -> 512 tok, 15 adm
