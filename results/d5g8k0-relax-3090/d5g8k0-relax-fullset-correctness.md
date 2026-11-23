# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-20 11:02 UTC / 2026-11-20 16:32 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090/grade-input`. Strict arm: `strict`. Rule arms: `delta-4-k1-m2-ledger`, `d5g8k0-strict`, `d5g8k0-delta4`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`, `delta-4-k1-m2-ledger`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 8960 (8909 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (9.1%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.091/2240) = 1.8 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| delta-4-k1-m2-ledger | 1319/1319 [1318] | 500/500 [442] | 164/164 [164] | 257/257 [256] | 2240/2240 [2180] |
| d5g8k0-strict | 1319/1319 [1314] | 500/500 [437] | 164/164 [160] | 257/257 [252] | 2240/2240 [2163] |
| d5g8k0-delta4 | 1319/1319 [1315] | 500/500 [439] | 164/164 [162] | 257/257 [254] | 2240/2240 [2170] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-delta4 | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-delta4 | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-delta4 | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-delta4 | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1316 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 421 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 164 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 253 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2154 |
| d5g8k0-strict | gsm8k | 1319 | 0 | 0 | 1312 |
| d5g8k0-strict | math500 | 500 | 0 | 0 | 418 |
| d5g8k0-strict | humaneval | 164 | 0 | 0 | 160 |
| d5g8k0-strict | mbpp | 257 | 0 | 0 | 250 |
| d5g8k0-strict | **pooled** | 2240 | 0 | 0 | 2140 |
| d5g8k0-delta4 | gsm8k | 1319 | 0 | 0 | 1313 |
| d5g8k0-delta4 | math500 | 500 | 0 | 0 | 419 |
| d5g8k0-delta4 | humaneval | 164 | 0 | 0 | 162 |
| d5g8k0-delta4 | mbpp | 257 | 0 | 0 | 252 |
| d5g8k0-delta4 | **pooled** | 2240 | 0 | 0 | 2146 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| delta-4-k1-m2-ledger | 1201/1319 (91.1%) | 394/500 (78.8%) | 135/164 (82.3%) | 159/257 (61.9%) | 1889/2240 (84.3%) |
| d5g8k0-strict | 1201/1319 (91.1%) | 387/500 (77.4%) | 131/164 (79.9%) | 159/257 (61.9%) | 1878/2240 (83.8%) |
| d5g8k0-delta4 | 1188/1319 (90.1%) | 372/500 (74.4%) | 130/164 (79.3%) | 153/257 (59.5%) | 1843/2240 (82.3%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1214, no-answer: 2, unparsed: 3, wrong: 100 |
| strict | math500 | correct: 394, no-answer: 60, wrong: 46 |
| strict | humaneval | failed: 24, passed: 140 |
| strict | mbpp | failed: 96, no-code: 1, passed: 160 |
| delta-4-k1-m2-ledger | gsm8k | correct: 1201, no-answer: 1, unparsed: 2, wrong: 115 |
| delta-4-k1-m2-ledger | math500 | correct: 394, no-answer: 56, wrong: 50 |
| delta-4-k1-m2-ledger | humaneval | failed: 29, passed: 135 |
| delta-4-k1-m2-ledger | mbpp | failed: 98, passed: 159 |
| d5g8k0-strict | gsm8k | correct: 1201, no-answer: 4, unparsed: 2, wrong: 112 |
| d5g8k0-strict | math500 | correct: 387, no-answer: 59, wrong: 54 |
| d5g8k0-strict | humaneval | failed: 32, no-code: 1, passed: 131 |
| d5g8k0-strict | mbpp | failed: 92, no-code: 5, passed: 159, syntax-error: 1 |
| d5g8k0-delta4 | gsm8k | correct: 1188, no-answer: 4, unparsed: 2, wrong: 125 |
| d5g8k0-delta4 | math500 | correct: 372, no-answer: 60, wrong: 68 |
| d5g8k0-delta4 | humaneval | failed: 33, no-code: 1, passed: 130 |
| d5g8k0-delta4 | mbpp | failed: 101, no-code: 3, passed: 153 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

### delta-4-k1-m2-ledger: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1201 (91.1%) | 1214 (92.0%) | -1.0 | [-2.3, +0.3] | 1170 | 31 | 44 | 74 | 0.165 |
| math500 | 500 | 394 (78.8%) | 394 (78.8%) | +0.0 | [-3.0, +3.0] | 365 | 29 | 29 | 77 | 1.000 |
| humaneval | 164 | 135 (82.3%) | 140 (85.4%) | -3.0 | [-7.9, +1.8] | 129 | 6 | 11 | 18 | 0.332 |
| mbpp | 257 | 159 (61.9%) | 160 (62.3%) | -0.4 | [-3.9, +3.1] | 150 | 9 | 10 | 88 | 1.000 |
| **pooled** | 2240 | 1889 (84.3%) | 1908 (85.2%) | -0.8 | [-2.0, +0.3] | 1814 | 75 | 94 | 257 | 0.166 |

### delta-4-k1-m2-ledger: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1200 (91.2%) | 1213 (92.2%) | -1.0 | [-2.3, +0.3] | 1170 | 30 | 43 | 73 | 0.160 |
| math500 | 421 | 383 (91.0%) | 385 (91.4%) | -0.5 | [-3.3, +2.4] | 365 | 18 | 20 | 18 | 0.871 |
| humaneval | 164 | 135 (82.3%) | 140 (85.4%) | -3.0 | [-7.9, +1.8] | 129 | 6 | 11 | 18 | 0.332 |
| mbpp | 253 | 159 (62.8%) | 159 (62.8%) | +0.0 | [-3.6, +3.2] | 150 | 9 | 9 | 85 | 1.000 |
| **pooled** | 2154 | 1877 (87.1%) | 1897 (88.1%) | -0.9 | [-2.0, +0.2] | 1814 | 63 | 83 | 194 | 0.116 |

### d5g8k0-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1201 (91.1%) | 1214 (92.0%) | -1.0 | [-2.3, +0.2] | 1173 | 28 | 41 | 77 | 0.148 |
| math500 | 500 | 387 (77.4%) | 394 (78.8%) | -1.4 | [-4.4, +1.4] | 364 | 23 | 30 | 83 | 0.410 |
| humaneval | 164 | 131 (79.9%) | 140 (85.4%) | -5.5 | [-10.4, -0.6] | 127 | 4 | 13 | 20 | 0.049 |
| mbpp | 257 | 159 (61.9%) | 160 (62.3%) | -0.4 | [-3.1, +2.3] | 153 | 6 | 7 | 91 | 1.000 |
| **pooled** | 2240 | 1878 (83.8%) | 1908 (85.2%) | -1.3 | [-2.4, -0.3] | 1817 | 61 | 91 | 271 | 0.018 |

### d5g8k0-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1312 | 1200 (91.5%) | 1211 (92.3%) | -0.8 | [-2.1, +0.4] | 1173 | 27 | 38 | 74 | 0.215 |
| math500 | 418 | 374 (89.5%) | 380 (90.9%) | -1.4 | [-4.1, +1.0] | 362 | 12 | 18 | 26 | 0.362 |
| humaneval | 160 | 129 (80.6%) | 137 (85.6%) | -5.0 | [-10.0, -0.6] | 125 | 4 | 12 | 19 | 0.077 |
| mbpp | 250 | 158 (63.2%) | 159 (63.6%) | -0.4 | [-2.8, +2.0] | 153 | 5 | 6 | 86 | 1.000 |
| **pooled** | 2140 | 1861 (87.0%) | 1887 (88.2%) | -1.2 | [-2.2, -0.2] | 1813 | 48 | 74 | 205 | 0.023 |

### d5g8k0-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1188 (90.1%) | 1214 (92.0%) | -2.0 | [-3.4, -0.6] | 1155 | 33 | 59 | 72 | 0.009 |
| math500 | 500 | 372 (74.4%) | 394 (78.8%) | -4.4 | [-7.6, -1.2] | 350 | 22 | 44 | 84 | 0.009 |
| humaneval | 164 | 130 (79.3%) | 140 (85.4%) | -6.1 | [-11.0, -1.2] | 126 | 4 | 14 | 20 | 0.031 |
| mbpp | 257 | 153 (59.5%) | 160 (62.3%) | -2.7 | [-6.6, +1.2] | 143 | 10 | 17 | 87 | 0.248 |
| **pooled** | 2240 | 1843 (82.3%) | 1908 (85.2%) | -2.9 | [-4.2, -1.7] | 1774 | 69 | 134 | 263 | 5.9e-06 |

### d5g8k0-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1313 | 1186 (90.3%) | 1212 (92.3%) | -2.0 | [-3.4, -0.6] | 1155 | 31 | 57 | 70 | 0.007 |
| math500 | 419 | 361 (86.2%) | 381 (90.9%) | -4.8 | [-7.9, -1.7] | 349 | 12 | 32 | 26 | 0.004 |
| humaneval | 162 | 130 (80.2%) | 139 (85.8%) | -5.6 | [-10.5, -0.6] | 126 | 4 | 13 | 19 | 0.049 |
| mbpp | 252 | 153 (60.7%) | 160 (63.5%) | -2.8 | [-6.7, +1.2] | 143 | 10 | 17 | 82 | 0.248 |
| **pooled** | 2146 | 1830 (85.3%) | 1892 (88.2%) | -2.9 | [-4.1, -1.7] | 1773 | 57 | 119 | 197 | 3.4e-06 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-4-k1-m2-ledger: q = 7.5% (169 of 2240), MDE = 1.6 points.
- d5g8k0-strict: q = 6.8% (152 of 2240), MDE = 1.5 points.
- d5g8k0-delta4: q = 9.1% (203 of 2240), MDE = 1.8 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-4-k1-m2-ledger | all paired | 2240 | -0.8 | [-2.0, +0.3] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2154 | -0.9 | [-2.0, +0.2] | no | no | yes |
| d5g8k0-strict | all paired | 2240 | -1.3 | [-2.4, -0.3] | no | no | yes |
| d5g8k0-strict | both completed | 2140 | -1.2 | [-2.2, -0.2] | no | no | yes |
| d5g8k0-delta4 | all paired | 2240 | -2.9 | [-4.2, -1.7] | no | no | no |
| d5g8k0-delta4 | both completed | 2146 | -2.9 | [-4.1, -1.7] | no | no | no |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### delta-4-k1-m2-ledger

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.999 | x1.120 [1.109, 1.131] | x0.879 [0.863, 0.896] | x0.985 [0.968, 1.002] | 2.34 | 3.14 | 0.00458 |
| math500 | 500 | 7.778 | 8.908 | x1.145 [1.129, 1.161] | x0.868 [0.839, 0.898] | x0.994 [0.963, 1.026] | 2.04 | 3.35 | 0.00264 |
| humaneval | 164 | 6.438 | 7.392 | x1.148 [1.122, 1.175] | x0.831 [0.791, 0.869] | x0.954 [0.918, 0.989] | 2.19 | 3.10 | 0.00408 |
| mbpp | 257 | 5.853 | 6.469 | x1.105 [1.062, 1.151] | x0.838 [0.796, 0.881] | x0.926 [0.856, 1.003] | 2.49 | 3.08 | 0.00501 |
| **pooled** | 2240 | 6.773 | 7.665 | x1.132 [1.123, 1.141] | x0.867 [0.852, 0.881] | x0.981 [0.964, 0.997] | 2.22 | 3.21 | 0.00377 |

Strict admissions on these prompts: 0 (expected 0).

### d5g8k0-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.421 | x1.028 [1.016, 1.041] | x0.976 [0.960, 0.994] | x1.003 [0.982, 1.027] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 8.100 | x1.041 [1.024, 1.060] | x0.961 [0.932, 0.991] | x1.001 [0.969, 1.034] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 6.734 | x1.046 [0.998, 1.101] | x0.996 [0.942, 1.055] | x1.042 [0.963, 1.135] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 6.074 | x1.038 [0.988, 1.097] | x0.978 [0.927, 1.028] | x1.015 [0.932, 1.109] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 7.009 | x1.035 [1.024, 1.046] | x0.973 [0.958, 0.987] | x1.006 [0.987, 1.026] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

### d5g8k0-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 7.196 | x1.152 [1.139, 1.165] | x0.858 [0.842, 0.875] | x0.988 [0.967, 1.011] | 2.43 | 3.10 | 0.00431 |
| math500 | 500 | 7.778 | 9.085 | x1.168 [1.150, 1.187] | x0.862 [0.835, 0.891] | x1.007 [0.975, 1.042] | 2.08 | 3.39 | 0.00318 |
| humaneval | 164 | 6.438 | 7.613 | x1.183 [1.141, 1.234] | x0.829 [0.780, 0.880] | x0.980 [0.921, 1.049] | 2.33 | 3.09 | 0.00425 |
| mbpp | 257 | 5.853 | 6.695 | x1.144 [1.092, 1.198] | x0.853 [0.812, 0.897] | x0.976 [0.901, 1.059] | 2.54 | 3.14 | 0.00455 |
| **pooled** | 2240 | 6.773 | 7.862 | x1.161 [1.150, 1.172] | x0.857 [0.843, 0.870] | x0.994 [0.976, 1.013] | 2.28 | 3.21 | 0.00385 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

### delta-4-k1-m2-ledger (169: 75 rule only, 94 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 37 | - | correct -> wrong | 507 -> 281 | yes / yes | 9 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 310 | yes / yes | 7 |
| gsm8k | 122 | - | wrong -> correct | 321 -> 311 | yes / yes | 9 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 299 | yes / yes | 7 |
| gsm8k | 157 | - | correct -> wrong | 497 -> 408 | yes / yes | 12 |
| gsm8k | 159 | - | correct -> wrong | 217 -> 326 | yes / yes | 7 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 249 | yes / yes | 7 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 302 | yes / yes | 3 |
| gsm8k | 182 | - | correct -> wrong | 330 -> 370 | yes / yes | 10 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 595 | yes / yes | 15 |
| gsm8k | 205 | - | correct -> wrong | 873 -> 578 | yes / yes | 15 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 319 | yes / yes | 9 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 527 | yes / yes | 15 |
| gsm8k | 357 | - | no-answer -> correct | 2048 -> 318 | no / yes | 9 |
| gsm8k | 386 | - | wrong -> correct | 185 -> 209 | yes / yes | 7 |
| gsm8k | 403 | - | wrong -> correct | 328 -> 381 | yes / yes | 7 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 432 | yes / yes | 13 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 364 | yes / yes | 7 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 399 | yes / yes | 11 |
| gsm8k | 427 | - | correct -> wrong | 385 -> 425 | yes / yes | 11 |
| gsm8k | 439 | - | correct -> wrong | 522 -> 409 | yes / yes | 12 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 386 | yes / yes | 11 |
| gsm8k | 450 | - | wrong -> correct | 568 -> 1580 | yes / yes | 42 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 407 | yes / yes | 12 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 486 | yes / yes | 14 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 194 | yes / yes | 4 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 294 | yes / yes | 7 |
| gsm8k | 547 | - | correct -> wrong | 304 -> 274 | yes / yes | 5 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 117 | yes / yes | 3 |
| gsm8k | 562 | - | correct -> wrong | 312 -> 313 | yes / yes | 10 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 266 | yes / yes | 9 |
| gsm8k | 574 | - | correct -> wrong | 450 -> 422 | yes / yes | 10 |
| gsm8k | 575 | - | correct -> wrong | 226 -> 345 | yes / yes | 7 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 406 | yes / yes | 9 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 473 | yes / yes | 11 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 273 | yes / yes | 6 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 413 | yes / yes | 5 |
| gsm8k | 611 | - | correct -> wrong | 400 -> 400 | yes / yes | 9 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 482 | yes / yes | 14 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 172 | yes / yes | 2 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 275 | yes / yes | 8 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 374 | yes / yes | 8 |
| gsm8k | 750 | - | correct -> wrong | 267 -> 274 | yes / yes | 9 |
| gsm8k | 754 | - | wrong -> correct | 594 -> 690 | yes / yes | 18 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 223 | yes / yes | 5 |
| gsm8k | 779 | - | correct -> wrong | 352 -> 381 | yes / yes | 8 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 310 | yes / yes | 8 |
| gsm8k | 809 | - | correct -> wrong | 269 -> 336 | yes / yes | 7 |
| gsm8k | 840 | - | wrong -> correct | 389 -> 278 | yes / yes | 8 |
| gsm8k | 858 | - | correct -> wrong | 421 -> 459 | yes / yes | 13 |
| gsm8k | 880 | - | correct -> wrong | 515 -> 407 | yes / yes | 10 |
| gsm8k | 894 | - | correct -> no-answer | 678 -> 2048 | yes / no | 28 |
| gsm8k | 938 | - | correct -> wrong | 347 -> 336 | yes / yes | 6 |
| gsm8k | 940 | - | correct -> wrong | 221 -> 259 | yes / yes | 8 |
| gsm8k | 956 | - | correct -> wrong | 285 -> 225 | yes / yes | 6 |
| gsm8k | 969 | - | correct -> wrong | 230 -> 250 | yes / yes | 7 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 336 | yes / yes | 10 |
| gsm8k | 982 | - | correct -> wrong | 346 -> 355 | yes / yes | 7 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 342 | yes / yes | 9 |
| gsm8k | 1006 | - | correct -> wrong | 407 -> 308 | yes / yes | 6 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 281 | yes / yes | 7 |
| gsm8k | 1034 | - | correct -> wrong | 181 -> 231 | yes / yes | 6 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 340 | yes / yes | 11 |
| gsm8k | 1077 | - | wrong -> correct | 801 -> 595 | yes / yes | 14 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 405 | yes / yes | 12 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 672 | yes / yes | 20 |
| gsm8k | 1089 | - | correct -> wrong | 276 -> 324 | yes / yes | 10 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 423 | yes / yes | 13 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 201 | yes / yes | 5 |
| gsm8k | 1247 | - | correct -> wrong | 240 -> 262 | yes / yes | 4 |
| gsm8k | 1251 | - | wrong -> correct | 357 -> 409 | yes / yes | 11 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 387 | yes / yes | 11 |
| gsm8k | 1273 | - | correct -> wrong | 254 -> 323 | yes / yes | 10 |
| gsm8k | 1282 | - | correct -> wrong | 277 -> 335 | yes / yes | 10 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 248 | yes / yes | 7 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 335 | yes / yes | 5 |
| math500 | 18 | test/geometry/434.json | no-answer -> correct | 2048 -> 869 | no / yes | 24 |
| math500 | 19 | test/intermediate_algebra/1000.json | correct -> no-answer | 948 -> 2048 | yes / no | 35 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1171 | no / yes | 19 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 429 | yes / yes | 10 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 1102 | yes / yes | 17 |
| math500 | 46 | test/precalculus/285.json | correct -> no-answer | 1267 -> 2048 | yes / no | 34 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 1647 | yes / yes | 31 |
| math500 | 62 | test/precalculus/675.json | correct -> no-answer | 2048 -> 2048 | no / no | 36 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 927 | yes / yes | 15 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 485 | yes / yes | 10 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 388 -> 543 | yes / yes | 14 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 471 -> 450 | yes / yes | 12 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 231 | yes / yes | 7 |
| math500 | 136 | test/intermediate_algebra/2022.json | correct -> no-answer | 1318 -> 2048 | yes / no | 56 |
| math500 | 156 | test/precalculus/117.json | no-answer -> correct | 2048 -> 1692 | no / yes | 28 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 470 | yes / yes | 9 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 524 | yes / yes | 11 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 2048 | yes / no | 58 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 1918 | no / yes | 24 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1223 -> 751 | yes / yes | 20 |
| math500 | 180 | test/prealgebra/1908.json | correct -> wrong | 556 -> 312 | yes / yes | 9 |
| math500 | 190 | test/counting_and_probability/51.json | correct -> wrong | 508 -> 520 | yes / yes | 11 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1278 | no / yes | 36 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 425 | yes / yes | 10 |
| math500 | 216 | test/prealgebra/1436.json | correct -> wrong | 393 -> 586 | yes / yes | 17 |
| math500 | 246 | test/algebra/1787.json | wrong -> correct | 358 -> 358 | yes / yes | 8 |
| math500 | 248 | test/precalculus/920.json | no-answer -> correct | 2048 -> 1760 | no / yes | 26 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 432 | yes / yes | 13 |
| math500 | 274 | test/geometry/686.json | correct -> wrong | 873 -> 855 | yes / yes | 24 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1317 | yes / yes | 17 |
| math500 | 297 | test/number_theory/1172.json | correct -> wrong | 720 -> 764 | yes / yes | 23 |
| math500 | 301 | test/prealgebra/1044.json | correct -> wrong | 529 -> 499 | yes / yes | 12 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 568 -> 974 | yes / yes | 28 |
| math500 | 317 | test/intermediate_algebra/2152.json | wrong -> correct | 1292 -> 1215 | yes / yes | 35 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 1376 | yes / yes | 36 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 312 | yes / yes | 4 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1421 -> 2048 | yes / no | 43 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 757 | no / yes | 17 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 476 | yes / yes | 12 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1385 | yes / yes | 40 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 324 | yes / yes | 9 |
| math500 | 371 | test/intermediate_algebra/955.json | wrong -> correct | 2048 -> 713 | no / yes | 20 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 763 | yes / yes | 22 |
| math500 | 382 | test/intermediate_algebra/1111.json | correct -> wrong | 980 -> 843 | yes / yes | 18 |
| math500 | 394 | test/intermediate_algebra/1791.json | wrong -> correct | 1925 -> 1333 | yes / yes | 23 |
| math500 | 409 | test/intermediate_algebra/1797.json | correct -> wrong | 1438 -> 1730 | yes / yes | 41 |
| math500 | 412 | test/intermediate_algebra/2146.json | no-answer -> correct | 2048 -> 2001 | no / yes | 39 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 707 | no / yes | 6 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 33 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1122 | yes / yes | 25 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 31 |
| math500 | 434 | test/prealgebra/1640.json | correct -> wrong | 735 -> 660 | yes / yes | 18 |
| math500 | 461 | test/algebra/824.json | correct -> wrong | 543 -> 579 | yes / yes | 14 |
| math500 | 475 | test/counting_and_probability/1003.json | no-answer -> correct | 2048 -> 1775 | no / yes | 34 |
| math500 | 486 | test/geometry/477.json | correct -> wrong | 313 -> 843 | yes / yes | 23 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 563 | yes / yes | 15 |
| math500 | 493 | test/algebra/2779.json | correct -> no-answer | 1055 -> 2048 | yes / no | 29 |
| humaneval | 10 | HumanEval/10 | failed -> passed | 561 -> 428 | yes / yes | 12 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 608 | yes / yes | 12 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 437 | yes / yes | 12 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 473 | yes / yes | 11 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 394 | yes / yes | 7 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 392 -> 448 | yes / yes | 12 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 713 -> 499 | yes / yes | 12 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 557 -> 561 | yes / yes | 17 |
| humaneval | 93 | HumanEval/93 | failed -> passed | 688 -> 530 | yes / yes | 10 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 525 -> 458 | yes / yes | 11 |
| humaneval | 108 | HumanEval/108 | failed -> passed | 486 -> 467 | yes / yes | 7 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 519 -> 479 | yes / yes | 12 |
| humaneval | 121 | HumanEval/121 | passed -> failed | 1616 -> 970 | yes / yes | 18 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 461 | yes / yes | 8 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 447 | yes / yes | 11 |
| humaneval | 147 | HumanEval/147 | passed -> failed | 991 -> 1011 | yes / yes | 18 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 442 -> 576 | yes / yes | 8 |
| mbpp | 0 | 11 | failed -> passed | 277 -> 259 | yes / yes | 9 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 193 | yes / yes | 7 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 371 | yes / yes | 11 |
| mbpp | 44 | 97 | passed -> failed | 257 -> 251 | yes / yes | 7 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 329 | yes / yes | 10 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 699 | yes / yes | 21 |
| mbpp | 66 | 125 | passed -> failed | 1150 -> 484 | yes / yes | 15 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 227 | yes / yes | 7 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 424 | yes / yes | 12 |
| mbpp | 156 | 293 | passed -> failed | 454 -> 493 | yes / yes | 15 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 314 | yes / yes | 10 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 253 | yes / yes | 7 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 290 | yes / yes | 7 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 161 | yes / yes | 6 |
| mbpp | 215 | 434 | failed -> passed | 308 -> 217 | yes / yes | 6 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 251 | yes / yes | 5 |
| mbpp | 239 | 459 | passed -> failed | 235 -> 2048 | yes / no | 10 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 241 | yes / yes | 4 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 224 | yes / yes | 7 |

### d5g8k0-strict (152: 61 rule only, 91 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 7 | - | correct -> wrong | 527 -> 366 | yes / yes | 0 |
| gsm8k | 58 | - | correct -> wrong | 352 -> 553 | yes / yes | 0 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 279 | yes / yes | 0 |
| gsm8k | 87 | - | wrong -> correct | 463 -> 533 | yes / yes | 0 |
| gsm8k | 101 | - | correct -> wrong | 256 -> 261 | yes / yes | 0 |
| gsm8k | 114 | - | correct -> no-answer | 393 -> 2048 | yes / no | 0 |
| gsm8k | 122 | - | wrong -> correct | 321 -> 314 | yes / yes | 0 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 256 | yes / yes | 0 |
| gsm8k | 157 | - | correct -> wrong | 497 -> 486 | yes / yes | 0 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 266 | yes / yes | 0 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 246 | yes / yes | 0 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 523 | yes / yes | 0 |
| gsm8k | 340 | - | wrong -> correct | 313 -> 288 | yes / yes | 0 |
| gsm8k | 363 | - | correct -> wrong | 273 -> 409 | yes / yes | 0 |
| gsm8k | 395 | - | correct -> wrong | 280 -> 313 | yes / yes | 0 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 444 | yes / yes | 0 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 400 | no / yes | 0 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 381 | yes / yes | 0 |
| gsm8k | 425 | - | correct -> wrong | 244 -> 349 | yes / yes | 0 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 379 | yes / yes | 0 |
| gsm8k | 466 | - | correct -> wrong | 386 -> 375 | yes / yes | 0 |
| gsm8k | 475 | - | correct -> wrong | 255 -> 196 | yes / yes | 0 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 540 | yes / yes | 0 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 298 | yes / yes | 0 |
| gsm8k | 529 | - | correct -> wrong | 402 -> 320 | yes / yes | 0 |
| gsm8k | 530 | - | correct -> wrong | 347 -> 255 | yes / yes | 0 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 267 | yes / yes | 0 |
| gsm8k | 549 | - | correct -> wrong | 260 -> 318 | yes / yes | 0 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 240 | yes / yes | 0 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 341 | yes / yes | 0 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 284 | yes / yes | 0 |
| gsm8k | 584 | - | correct -> wrong | 373 -> 326 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 305 | yes / yes | 0 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 337 | yes / yes | 0 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 364 | yes / yes | 0 |
| gsm8k | 608 | - | correct -> wrong | 305 -> 359 | yes / yes | 0 |
| gsm8k | 672 | - | correct -> wrong | 412 -> 334 | yes / yes | 0 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 193 | yes / yes | 0 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 297 | yes / yes | 0 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 491 | yes / yes | 0 |
| gsm8k | 729 | - | correct -> wrong | 481 -> 412 | yes / yes | 0 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 230 | yes / yes | 0 |
| gsm8k | 779 | - | correct -> wrong | 352 -> 348 | yes / yes | 0 |
| gsm8k | 781 | - | correct -> wrong | 243 -> 231 | yes / yes | 0 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 272 | yes / yes | 0 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 331 | yes / yes | 0 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 428 | yes / yes | 0 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 449 | yes / yes | 0 |
| gsm8k | 830 | - | wrong -> correct | 472 -> 489 | yes / yes | 0 |
| gsm8k | 880 | - | correct -> wrong | 515 -> 338 | yes / yes | 0 |
| gsm8k | 894 | - | correct -> no-answer | 678 -> 2048 | yes / no | 0 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 237 | yes / yes | 0 |
| gsm8k | 969 | - | correct -> wrong | 230 -> 210 | yes / yes | 0 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 345 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 358 | yes / yes | 0 |
| gsm8k | 1030 | - | correct -> wrong | 1156 -> 907 | yes / yes | 0 |
| gsm8k | 1031 | - | correct -> wrong | 277 -> 260 | yes / yes | 0 |
| gsm8k | 1056 | - | wrong -> correct | 365 -> 384 | yes / yes | 0 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 291 | yes / yes | 0 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 280 | yes / yes | 0 |
| gsm8k | 1145 | - | correct -> wrong | 454 -> 297 | yes / yes | 0 |
| gsm8k | 1166 | - | correct -> no-answer | 988 -> 2048 | yes / no | 0 |
| gsm8k | 1183 | - | wrong -> correct | 369 -> 419 | yes / yes | 0 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 644 | yes / yes | 0 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 276 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 318 | yes / yes | 0 |
| gsm8k | 1247 | - | correct -> wrong | 240 -> 237 | yes / yes | 0 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 373 | yes / yes | 0 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 235 | yes / yes | 0 |
| math500 | 4 | test/algebra/1349.json | correct -> wrong | 1080 -> 2031 | yes / yes | 0 |
| math500 | 17 | test/precalculus/1199.json | correct -> wrong | 773 -> 910 | yes / yes | 0 |
| math500 | 18 | test/geometry/434.json | no-answer -> correct | 2048 -> 555 | no / yes | 0 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1431 | no / yes | 0 |
| math500 | 26 | test/counting_and_probability/525.json | no-answer -> correct | 2048 -> 783 | no / yes | 0 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 1156 | yes / yes | 0 |
| math500 | 51 | test/intermediate_algebra/1217.json | correct -> wrong | 504 -> 686 | yes / yes | 0 |
| math500 | 68 | test/precalculus/1313.json | no-answer -> correct | 2048 -> 823 | no / yes | 0 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 667 | yes / yes | 0 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 388 -> 442 | yes / yes | 0 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 850 | no / yes | 0 |
| math500 | 83 | test/intermediate_algebra/2046.json | correct -> no-answer | 592 -> 2048 | yes / no | 0 |
| math500 | 112 | test/algebra/2058.json | correct -> wrong | 901 -> 906 | yes / yes | 0 |
| math500 | 120 | test/intermediate_algebra/128.json | correct -> no-answer | 527 -> 2048 | yes / no | 0 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 0 |
| math500 | 156 | test/precalculus/117.json | no-answer -> correct | 2048 -> 2048 | no / no | 0 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 596 | yes / yes | 0 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 2048 | no / no | 0 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 487 | yes / yes | 0 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 1990 | no / yes | 0 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1223 -> 599 | yes / yes | 0 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 454 | yes / yes | 0 |
| math500 | 214 | test/counting_and_probability/765.json | correct -> wrong | 707 -> 938 | yes / yes | 0 |
| math500 | 224 | test/precalculus/190.json | correct -> no-answer | 881 -> 2048 | yes / no | 0 |
| math500 | 272 | test/number_theory/533.json | correct -> wrong | 923 -> 898 | yes / yes | 0 |
| math500 | 274 | test/geometry/686.json | correct -> wrong | 873 -> 768 | yes / yes | 0 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1198 -> 613 | yes / yes | 0 |
| math500 | 285 | test/intermediate_algebra/1411.json | no-answer -> correct | 2048 -> 1522 | no / yes | 0 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1367 | yes / yes | 0 |
| math500 | 295 | test/precalculus/1201.json | correct -> no-answer | 1390 -> 2048 | yes / no | 0 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 1407 | yes / yes | 0 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1421 -> 2048 | yes / no | 0 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 1369 | no / yes | 0 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 505 | yes / yes | 0 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 478 | yes / yes | 0 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1320 | yes / yes | 0 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 658 | yes / yes | 0 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 746 | yes / yes | 0 |
| math500 | 382 | test/intermediate_algebra/1111.json | correct -> wrong | 980 -> 848 | yes / yes | 0 |
| math500 | 394 | test/intermediate_algebra/1791.json | wrong -> correct | 1925 -> 1848 | yes / yes | 0 |
| math500 | 408 | test/precalculus/398.json | correct -> no-answer | 2046 -> 2048 | yes / no | 0 |
| math500 | 419 | test/precalculus/145.json | correct -> no-answer | 1682 -> 2048 | yes / no | 0 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 0 |
| math500 | 428 | test/intermediate_algebra/121.json | no-answer -> correct | 2048 -> 728 | no / yes | 0 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1072 | yes / yes | 0 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 0 |
| math500 | 450 | test/number_theory/13.json | correct -> wrong | 803 -> 794 | yes / yes | 0 |
| math500 | 454 | test/precalculus/323.json | correct -> wrong | 1213 -> 1359 | yes / yes | 0 |
| math500 | 458 | test/prealgebra/805.json | correct -> no-answer | 606 -> 2048 | yes / no | 0 |
| math500 | 480 | test/precalculus/1252.json | correct -> no-answer | 821 -> 2048 | yes / no | 0 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 540 | yes / yes | 0 |
| math500 | 495 | test/intermediate_algebra/1981.json | correct -> wrong | 683 -> 733 | yes / yes | 0 |
| math500 | 498 | test/intermediate_algebra/1508.json | wrong -> correct | 1403 -> 1446 | yes / yes | 0 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 487 | yes / yes | 0 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 418 | yes / yes | 0 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 425 | yes / yes | 0 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 279 | yes / yes | 0 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 397 | yes / yes | 0 |
| humaneval | 64 | HumanEval/64 | passed -> failed | 493 -> 530 | yes / yes | 0 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 379 -> 362 | yes / yes | 0 |
| humaneval | 109 | HumanEval/109 | passed -> failed | 334 -> 2048 | yes / no | 0 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 519 -> 547 | yes / yes | 0 |
| humaneval | 118 | HumanEval/118 | passed -> failed | 394 -> 429 | yes / yes | 0 |
| humaneval | 122 | HumanEval/122 | passed -> failed | 410 -> 316 | yes / yes | 0 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 628 | yes / yes | 0 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 482 | yes / yes | 0 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 339 | yes / yes | 0 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 568 -> 469 | yes / yes | 0 |
| humaneval | 153 | HumanEval/153 | passed -> failed | 397 -> 404 | yes / yes | 0 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 442 -> 601 | yes / yes | 0 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 594 | no / yes | 0 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 186 | yes / yes | 0 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 339 | yes / yes | 0 |
| mbpp | 49 | 102 | failed -> passed | 242 -> 202 | yes / yes | 0 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 346 | yes / yes | 0 |
| mbpp | 66 | 125 | passed -> failed | 1150 -> 579 | yes / yes | 0 |
| mbpp | 87 | 163 | passed -> failed | 311 -> 347 | yes / yes | 0 |
| mbpp | 101 | 228 | failed -> passed | 394 -> 385 | yes / yes | 0 |
| mbpp | 113 | 244 | passed -> failed | 389 -> 281 | yes / yes | 0 |
| mbpp | 158 | 295 | failed -> passed | 282 -> 315 | yes / yes | 0 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 274 | yes / yes | 0 |
| mbpp | 232 | 452 | failed -> passed | 263 -> 336 | yes / yes | 0 |
| mbpp | 243 | 463 | passed -> no-code | 378 -> 2048 | yes / no | 0 |

### d5g8k0-delta4 (203: 69 rule only, 134 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 37 | - | correct -> wrong | 507 -> 334 | yes / yes | 10 |
| gsm8k | 58 | - | correct -> wrong | 352 -> 379 | yes / yes | 11 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 283 | yes / yes | 6 |
| gsm8k | 93 | - | correct -> wrong | 398 -> 413 | yes / yes | 11 |
| gsm8k | 102 | - | correct -> wrong | 246 -> 224 | yes / yes | 6 |
| gsm8k | 144 | - | correct -> wrong | 291 -> 349 | yes / yes | 11 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 324 | yes / yes | 10 |
| gsm8k | 157 | - | correct -> wrong | 497 -> 473 | yes / yes | 13 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 257 | yes / yes | 8 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 269 | yes / yes | 6 |
| gsm8k | 205 | - | correct -> wrong | 873 -> 631 | yes / yes | 16 |
| gsm8k | 206 | - | correct -> wrong | 266 -> 283 | yes / yes | 5 |
| gsm8k | 242 | - | correct -> wrong | 353 -> 360 | yes / yes | 11 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 512 | yes / yes | 13 |
| gsm8k | 340 | - | wrong -> correct | 313 -> 373 | yes / yes | 11 |
| gsm8k | 357 | - | no-answer -> correct | 2048 -> 339 | no / yes | 11 |
| gsm8k | 365 | - | correct -> wrong | 153 -> 202 | yes / yes | 6 |
| gsm8k | 395 | - | correct -> wrong | 280 -> 304 | yes / yes | 9 |
| gsm8k | 403 | - | wrong -> correct | 328 -> 365 | yes / yes | 7 |
| gsm8k | 408 | - | correct -> wrong | 300 -> 392 | yes / yes | 12 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 345 | yes / yes | 8 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 359 | no / yes | 11 |
| gsm8k | 425 | - | correct -> wrong | 244 -> 312 | yes / yes | 7 |
| gsm8k | 427 | - | correct -> wrong | 385 -> 361 | yes / yes | 8 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 362 | yes / yes | 11 |
| gsm8k | 450 | - | wrong -> correct | 568 -> 439 | yes / yes | 11 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 433 | yes / yes | 13 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 530 | yes / yes | 16 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 252 | yes / yes | 8 |
| gsm8k | 530 | - | correct -> wrong | 347 -> 236 | yes / yes | 7 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 253 | yes / yes | 8 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 119 | yes / yes | 2 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 302 | yes / yes | 8 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 392 | yes / yes | 7 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 261 | yes / yes | 6 |
| gsm8k | 584 | - | correct -> wrong | 373 -> 335 | yes / yes | 9 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 271 | yes / yes | 7 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 418 | yes / yes | 6 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 441 | yes / yes | 13 |
| gsm8k | 611 | - | correct -> wrong | 400 -> 367 | yes / yes | 9 |
| gsm8k | 651 | - | correct -> wrong | 252 -> 188 | yes / yes | 5 |
| gsm8k | 660 | - | correct -> wrong | 317 -> 1240 | yes / yes | 33 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 368 | yes / yes | 11 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 183 | yes / yes | 5 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 251 | yes / yes | 8 |
| gsm8k | 692 | - | correct -> wrong | 416 -> 443 | yes / yes | 12 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 442 | yes / yes | 10 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 200 | yes / yes | 7 |
| gsm8k | 779 | - | correct -> wrong | 352 -> 404 | yes / yes | 10 |
| gsm8k | 781 | - | correct -> wrong | 243 -> 217 | yes / yes | 6 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 300 | yes / yes | 8 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 341 | yes / yes | 7 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 442 | yes / yes | 12 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 430 | yes / yes | 8 |
| gsm8k | 827 | - | wrong -> correct | 465 -> 379 | yes / yes | 11 |
| gsm8k | 831 | - | correct -> wrong | 432 -> 439 | yes / yes | 12 |
| gsm8k | 840 | - | wrong -> correct | 389 -> 275 | yes / yes | 7 |
| gsm8k | 852 | - | wrong -> correct | 460 -> 234 | yes / yes | 8 |
| gsm8k | 912 | - | correct -> wrong | 223 -> 226 | yes / yes | 6 |
| gsm8k | 926 | - | wrong -> correct | 581 -> 555 | yes / yes | 15 |
| gsm8k | 938 | - | correct -> wrong | 347 -> 300 | yes / yes | 6 |
| gsm8k | 953 | - | correct -> wrong | 581 -> 508 | yes / yes | 14 |
| gsm8k | 958 | - | correct -> wrong | 272 -> 559 | yes / yes | 17 |
| gsm8k | 960 | - | correct -> wrong | 556 -> 561 | yes / yes | 16 |
| gsm8k | 961 | - | correct -> wrong | 134 -> 210 | yes / yes | 6 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 242 | yes / yes | 7 |
| gsm8k | 969 | - | correct -> wrong | 230 -> 202 | yes / yes | 6 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 316 | yes / yes | 8 |
| gsm8k | 991 | - | correct -> wrong | 714 -> 615 | yes / yes | 16 |
| gsm8k | 997 | - | wrong -> correct | 272 -> 359 | yes / yes | 9 |
| gsm8k | 999 | - | correct -> wrong | 286 -> 294 | yes / yes | 7 |
| gsm8k | 1003 | - | correct -> wrong | 338 -> 407 | yes / yes | 11 |
| gsm8k | 1012 | - | wrong -> correct | 1473 -> 383 | yes / yes | 11 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 335 | yes / yes | 9 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 223 | yes / yes | 5 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 298 | yes / yes | 7 |
| gsm8k | 1089 | - | correct -> wrong | 276 -> 334 | yes / yes | 8 |
| gsm8k | 1105 | - | correct -> wrong | 547 -> 656 | yes / yes | 19 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 216 | yes / yes | 6 |
| gsm8k | 1166 | - | correct -> no-answer | 988 -> 2048 | yes / no | 13 |
| gsm8k | 1176 | - | correct -> wrong | 590 -> 855 | yes / yes | 24 |
| gsm8k | 1183 | - | wrong -> correct | 369 -> 446 | yes / yes | 13 |
| gsm8k | 1188 | - | correct -> no-answer | 379 -> 2048 | yes / no | 31 |
| gsm8k | 1190 | - | correct -> wrong | 587 -> 527 | yes / yes | 15 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 340 | yes / yes | 10 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 224 | yes / yes | 6 |
| gsm8k | 1252 | - | correct -> wrong | 338 -> 295 | yes / yes | 8 |
| gsm8k | 1306 | - | correct -> wrong | 522 -> 435 | yes / yes | 12 |
| gsm8k | 1310 | - | correct -> wrong | 540 -> 464 | yes / yes | 10 |
| gsm8k | 1312 | - | correct -> wrong | 212 -> 257 | yes / yes | 8 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 247 | yes / yes | 7 |
| gsm8k | 1317 | - | correct -> wrong | 389 -> 765 | yes / yes | 18 |
| math500 | 7 | test/precalculus/927.json | correct -> wrong | 614 -> 867 | yes / yes | 21 |
| math500 | 10 | test/number_theory/1032.json | correct -> no-answer | 629 -> 2048 | yes / no | 28 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 409 | yes / yes | 11 |
| math500 | 17 | test/precalculus/1199.json | correct -> no-answer | 773 -> 2048 | yes / no | 19 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1230 | no / yes | 23 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 876 | yes / yes | 10 |
| math500 | 41 | test/geometry/627.json | correct -> no-answer | 930 -> 2048 | yes / no | 31 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 865 | yes / yes | 18 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 552 | yes / yes | 13 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 471 -> 465 | yes / yes | 10 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 824 | no / yes | 24 |
| math500 | 83 | test/intermediate_algebra/2046.json | correct -> wrong | 592 -> 1878 | yes / yes | 16 |
| math500 | 88 | test/algebra/892.json | correct -> wrong | 1242 -> 2048 | yes / no | 44 |
| math500 | 89 | test/number_theory/357.json | correct -> wrong | 408 -> 434 | yes / yes | 12 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1074 -> 1373 | yes / yes | 30 |
| math500 | 136 | test/intermediate_algebra/2022.json | correct -> no-answer | 1318 -> 2048 | yes / no | 30 |
| math500 | 156 | test/precalculus/117.json | no-answer -> correct | 2048 -> 1905 | no / yes | 42 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 551 | yes / yes | 8 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 631 | no / yes | 18 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 493 | yes / yes | 6 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 1918 | no / yes | 15 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1223 -> 573 | yes / yes | 17 |
| math500 | 197 | test/number_theory/838.json | correct -> wrong | 1067 -> 1007 | yes / yes | 20 |
| math500 | 202 | test/algebra/291.json | correct -> no-answer | 818 -> 2048 | yes / no | 42 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 443 | yes / yes | 11 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 1399 | yes / yes | 31 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 179 | yes / yes | 5 |
| math500 | 234 | test/intermediate_algebra/1837.json | correct -> wrong | 700 -> 517 | yes / yes | 14 |
| math500 | 248 | test/precalculus/920.json | no-answer -> correct | 2048 -> 1807 | no / yes | 33 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 436 | yes / yes | 8 |
| math500 | 307 | test/precalculus/695.json | correct -> wrong | 780 -> 927 | yes / yes | 25 |
| math500 | 320 | test/geometry/947.json | correct -> wrong | 1813 -> 1712 | yes / yes | 35 |
| math500 | 321 | test/prealgebra/954.json | correct -> wrong | 423 -> 341 | yes / yes | 8 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 774 | yes / yes | 21 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 634 | yes / yes | 11 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1421 -> 2048 | yes / no | 25 |
| math500 | 331 | test/algebra/509.json | correct -> wrong | 827 -> 1745 | yes / yes | 25 |
| math500 | 333 | test/intermediate_algebra/776.json | correct -> wrong | 961 -> 799 | yes / yes | 22 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 877 | no / yes | 20 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 613 | yes / yes | 16 |
| math500 | 359 | test/intermediate_algebra/1407.json | correct -> no-answer | 712 -> 2048 | yes / no | 47 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 683 | yes / yes | 13 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 312 | yes / yes | 9 |
| math500 | 371 | test/intermediate_algebra/955.json | wrong -> correct | 2048 -> 1407 | no / yes | 35 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 780 | yes / yes | 21 |
| math500 | 382 | test/intermediate_algebra/1111.json | correct -> wrong | 980 -> 807 | yes / yes | 16 |
| math500 | 391 | test/algebra/2277.json | correct -> wrong | 481 -> 955 | yes / yes | 22 |
| math500 | 394 | test/intermediate_algebra/1791.json | wrong -> correct | 1925 -> 1370 | yes / yes | 33 |
| math500 | 396 | test/prealgebra/631.json | correct -> no-answer | 555 -> 2048 | yes / no | 26 |
| math500 | 398 | test/prealgebra/1991.json | correct -> wrong | 563 -> 558 | yes / yes | 12 |
| math500 | 408 | test/precalculus/398.json | correct -> no-answer | 2046 -> 2048 | yes / no | 41 |
| math500 | 412 | test/intermediate_algebra/2146.json | no-answer -> correct | 2048 -> 1568 | no / yes | 37 |
| math500 | 415 | test/number_theory/769.json | correct -> wrong | 1005 -> 830 | yes / yes | 18 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 726 | no / yes | 13 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1176 | yes / yes | 23 |
| math500 | 434 | test/prealgebra/1640.json | correct -> wrong | 735 -> 684 | yes / yes | 18 |
| math500 | 435 | test/algebra/2043.json | correct -> wrong | 733 -> 695 | yes / yes | 19 |
| math500 | 448 | test/number_theory/1000.json | correct -> wrong | 696 -> 592 | yes / yes | 14 |
| math500 | 474 | test/intermediate_algebra/752.json | correct -> wrong | 656 -> 765 | yes / yes | 17 |
| math500 | 476 | test/prealgebra/1252.json | correct -> wrong | 397 -> 456 | yes / yes | 12 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 934 -> 1135 | yes / yes | 29 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1914 -> 2048 | yes / no | 53 |
| math500 | 488 | test/prealgebra/1203.json | correct -> wrong | 185 -> 259 | yes / yes | 7 |
| math500 | 489 | test/intermediate_algebra/1365.json | correct -> wrong | 641 -> 1033 | yes / yes | 24 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 660 | yes / yes | 14 |
| math500 | 493 | test/algebra/2779.json | correct -> no-answer | 1055 -> 2048 | yes / no | 38 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 420 | yes / yes | 13 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 460 | yes / yes | 10 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 433 | yes / yes | 13 |
| humaneval | 40 | HumanEval/40 | passed -> failed | 614 -> 450 | yes / yes | 10 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 403 | yes / yes | 11 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 713 -> 512 | yes / yes | 15 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 557 -> 482 | yes / yes | 8 |
| humaneval | 90 | HumanEval/90 | passed -> failed | 302 -> 262 | yes / yes | 6 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 379 -> 366 | yes / yes | 9 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 525 -> 434 | yes / yes | 14 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 519 -> 533 | yes / yes | 13 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 568 | yes / yes | 5 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 485 | yes / yes | 13 |
| humaneval | 134 | HumanEval/134 | passed -> failed | 441 -> 2048 | yes / no | 14 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 568 -> 421 | yes / yes | 12 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 431 | yes / yes | 9 |
| humaneval | 153 | HumanEval/153 | passed -> failed | 397 -> 422 | yes / yes | 13 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 442 -> 559 | yes / yes | 13 |
| mbpp | 0 | 11 | failed -> passed | 277 -> 317 | yes / yes | 9 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 237 | yes / yes | 7 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 358 | yes / yes | 11 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 386 | yes / yes | 12 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 788 | yes / yes | 19 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 337 | yes / yes | 11 |
| mbpp | 64 | 123 | failed -> passed | 447 -> 383 | yes / yes | 11 |
| mbpp | 87 | 163 | passed -> failed | 311 -> 305 | yes / yes | 7 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 385 | yes / yes | 12 |
| mbpp | 110 | 239 | passed -> failed | 929 -> 944 | yes / yes | 27 |
| mbpp | 114 | 245 | passed -> failed | 808 -> 793 | yes / yes | 21 |
| mbpp | 139 | 273 | passed -> failed | 238 -> 274 | yes / yes | 9 |
| mbpp | 152 | 287 | passed -> failed | 212 -> 411 | yes / yes | 12 |
| mbpp | 156 | 293 | passed -> failed | 454 -> 447 | yes / yes | 10 |
| mbpp | 157 | 294 | passed -> failed | 380 -> 378 | yes / yes | 12 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 280 | yes / yes | 9 |
| mbpp | 171 | 311 | failed -> passed | 617 -> 536 | yes / yes | 14 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 214 | yes / yes | 7 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 281 | yes / yes | 9 |
| mbpp | 179 | 394 | passed -> failed | 163 -> 171 | yes / yes | 6 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 162 | yes / yes | 5 |
| mbpp | 196 | 413 | passed -> failed | 288 -> 290 | yes / yes | 9 |
| mbpp | 233 | 453 | failed -> passed | 243 -> 359 | yes / yes | 11 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 251 | yes / yes | 8 |
| mbpp | 239 | 459 | passed -> failed | 235 -> 310 | yes / yes | 10 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 264 | yes / yes | 7 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 230 | yes / yes | 8 |
