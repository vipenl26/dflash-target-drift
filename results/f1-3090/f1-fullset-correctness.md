# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-20 16:50 UTC / 2026-11-20 22:20 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/f1-3090-fullset`. Strict arm: `strict`. Rule arms: `delta-4-k1-m2-ledger`, `f1-strict`, `f1-delta4`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`, `delta-4-k1-m2-ledger`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 8960 (8940 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (13.4%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.134/2240) = 2.2 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| delta-4-k1-m2-ledger | 1319/1319 [1318] | 500/500 [442] | 164/164 [164] | 257/257 [256] | 2240/2240 [2180] |
| f1-strict | 1319/1319 [1317] | 500/500 [463] | 164/164 [162] | 257/257 [255] | 2240/2240 [2197] |
| f1-delta4 | 1319/1319 [1314] | 500/500 [459] | 164/164 [164] | 257/257 [254] | 2240/2240 [2191] |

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
| f1-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| f1-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| f1-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| f1-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| f1-delta4 | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| f1-delta4 | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| f1-delta4 | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| f1-delta4 | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1316 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 421 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 164 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 253 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2154 |
| f1-strict | gsm8k | 1319 | 0 | 0 | 1316 |
| f1-strict | math500 | 500 | 0 | 0 | 426 |
| f1-strict | humaneval | 164 | 0 | 0 | 162 |
| f1-strict | mbpp | 257 | 0 | 0 | 253 |
| f1-strict | **pooled** | 2240 | 0 | 0 | 2157 |
| f1-delta4 | gsm8k | 1319 | 0 | 0 | 1313 |
| f1-delta4 | math500 | 500 | 0 | 0 | 429 |
| f1-delta4 | humaneval | 164 | 0 | 0 | 164 |
| f1-delta4 | mbpp | 257 | 0 | 0 | 252 |
| f1-delta4 | **pooled** | 2240 | 0 | 0 | 2158 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| delta-4-k1-m2-ledger | 1201/1319 (91.1%) | 394/500 (78.8%) | 135/164 (82.3%) | 159/257 (61.9%) | 1889/2240 (84.3%) |
| f1-strict | 1173/1319 (88.9%) | 383/500 (76.6%) | 117/164 (71.3%) | 160/257 (62.3%) | 1833/2240 (81.8%) |
| f1-delta4 | 1138/1319 (86.3%) | 375/500 (75.0%) | 122/164 (74.4%) | 153/257 (59.5%) | 1788/2240 (79.8%) |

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
| f1-strict | gsm8k | correct: 1173, no-answer: 2, unparsed: 4, wrong: 140 |
| f1-strict | math500 | correct: 383, no-answer: 35, wrong: 82 |
| f1-strict | humaneval | failed: 46, passed: 117, syntax-error: 1 |
| f1-strict | mbpp | failed: 94, no-code: 3, passed: 160 |
| f1-delta4 | gsm8k | correct: 1138, no-answer: 5, unparsed: 2, wrong: 174 |
| f1-delta4 | math500 | correct: 375, no-answer: 40, wrong: 85 |
| f1-delta4 | humaneval | failed: 42, passed: 122 |
| f1-delta4 | mbpp | failed: 99, no-code: 5, passed: 153 |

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

### f1-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1173 (88.9%) | 1214 (92.0%) | -3.1 | [-4.7, -1.5] | 1138 | 35 | 76 | 70 | 1.2e-04 |
| math500 | 500 | 383 (76.6%) | 394 (78.8%) | -2.2 | [-5.6, +1.0] | 354 | 29 | 40 | 77 | 0.228 |
| humaneval | 164 | 117 (71.3%) | 140 (85.4%) | -14.0 | [-20.7, -7.3] | 110 | 7 | 30 | 17 | 1.9e-04 |
| mbpp | 257 | 160 (62.3%) | 160 (62.3%) | +0.0 | [-5.4, +5.4] | 136 | 24 | 24 | 73 | 1.000 |
| **pooled** | 2240 | 1833 (81.8%) | 1908 (85.2%) | -3.3 | [-4.8, -1.9] | 1738 | 95 | 170 | 237 | 4.8e-06 |

### f1-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1173 (89.1%) | 1213 (92.2%) | -3.0 | [-4.6, -1.4] | 1138 | 35 | 75 | 68 | 1.7e-04 |
| math500 | 426 | 370 (86.9%) | 385 (90.4%) | -3.5 | [-6.8, -0.2] | 353 | 17 | 32 | 24 | 0.044 |
| humaneval | 162 | 117 (72.2%) | 139 (85.8%) | -13.6 | [-20.4, -6.8] | 110 | 7 | 29 | 16 | 3.1e-04 |
| mbpp | 253 | 159 (62.8%) | 159 (62.8%) | +0.0 | [-5.1, +5.1] | 136 | 23 | 23 | 71 | 1.000 |
| **pooled** | 2157 | 1819 (84.3%) | 1896 (87.9%) | -3.6 | [-5.0, -2.1] | 1737 | 82 | 159 | 179 | 8.0e-07 |

### f1-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1138 (86.3%) | 1214 (92.0%) | -5.8 | [-7.5, -4.1] | 1105 | 33 | 109 | 72 | 1.1e-10 |
| math500 | 500 | 375 (75.0%) | 394 (78.8%) | -3.8 | [-7.2, -0.4] | 347 | 28 | 47 | 78 | 0.037 |
| humaneval | 164 | 122 (74.4%) | 140 (85.4%) | -11.0 | [-17.7, -4.3] | 115 | 7 | 25 | 17 | 0.002 |
| mbpp | 257 | 153 (59.5%) | 160 (62.3%) | -2.7 | [-8.2, +2.7] | 131 | 22 | 29 | 75 | 0.401 |
| **pooled** | 2240 | 1788 (79.8%) | 1908 (85.2%) | -5.4 | [-6.9, -3.8] | 1698 | 90 | 210 | 242 | 3.3e-12 |

### f1-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1313 | 1138 (86.7%) | 1212 (92.3%) | -5.6 | [-7.4, -3.9] | 1105 | 33 | 107 | 68 | 2.6e-10 |
| math500 | 429 | 368 (85.8%) | 386 (90.0%) | -4.2 | [-7.7, -0.7] | 347 | 21 | 39 | 22 | 0.027 |
| humaneval | 164 | 122 (74.4%) | 140 (85.4%) | -11.0 | [-17.7, -4.3] | 115 | 7 | 25 | 17 | 0.002 |
| mbpp | 252 | 152 (60.3%) | 159 (63.1%) | -2.8 | [-8.3, +2.8] | 131 | 21 | 28 | 72 | 0.392 |
| **pooled** | 2158 | 1780 (82.5%) | 1897 (87.9%) | -5.4 | [-6.9, -3.9] | 1698 | 82 | 199 | 179 | 2.2e-12 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-4-k1-m2-ledger: q = 7.5% (169 of 2240), MDE = 1.6 points.
- f1-strict: q = 11.8% (265 of 2240), MDE = 2.0 points.
- f1-delta4: q = 13.4% (300 of 2240), MDE = 2.2 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-4-k1-m2-ledger | all paired | 2240 | -0.8 | [-2.0, +0.3] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2154 | -0.9 | [-2.0, +0.2] | no | no | yes |
| f1-strict | all paired | 2240 | -3.3 | [-4.8, -1.9] | no | no | no |
| f1-strict | both completed | 2157 | -3.6 | [-5.0, -2.1] | no | no | no |
| f1-delta4 | all paired | 2240 | -5.4 | [-6.9, -3.8] | no | no | no |
| f1-delta4 | both completed | 2158 | -5.4 | [-6.9, -3.9] | no | no | no |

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

### f1-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.620 | x1.060 [1.050, 1.071] | x0.915 [0.899, 0.931] | x0.970 [0.952, 0.988] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 7.902 | x1.016 [1.000, 1.033] | x0.876 [0.845, 0.909] | x0.891 [0.858, 0.925] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 6.610 | x1.027 [0.984, 1.075] | x0.921 [0.862, 0.983] | x0.945 [0.872, 1.030] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 5.970 | x1.020 [0.976, 1.065] | x0.905 [0.853, 0.958] | x0.922 [0.853, 0.997] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 7.001 | x1.034 [1.024, 1.044] | x0.900 [0.885, 0.916] | x0.931 [0.912, 0.949] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

### f1-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 7.344 | x1.176 [1.163, 1.190] | x0.831 [0.813, 0.848] | x0.977 [0.955, 1.001] | 2.21 | 3.21 | 0.00466 |
| math500 | 500 | 7.778 | 8.902 | x1.145 [1.127, 1.163] | x0.783 [0.755, 0.811] | x0.896 [0.864, 0.928] | 2.06 | 3.47 | 0.00385 |
| humaneval | 164 | 6.438 | 7.324 | x1.138 [1.106, 1.169] | x0.836 [0.787, 0.888] | x0.952 [0.909, 0.997] | 2.50 | 3.30 | 0.00475 |
| mbpp | 257 | 5.853 | 6.787 | x1.160 [1.110, 1.209] | x0.824 [0.775, 0.875] | x0.955 [0.881, 1.038] | 2.61 | 3.13 | 0.00532 |
| **pooled** | 2240 | 6.773 | 7.825 | x1.155 [1.145, 1.166] | x0.813 [0.799, 0.828] | x0.939 [0.921, 0.958] | 2.21 | 3.31 | 0.00441 |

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

### f1-strict (265: 95 rule only, 170 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 8 | - | correct -> wrong | 449 -> 344 | yes / yes | 0 |
| gsm8k | 37 | - | correct -> no-answer | 507 -> 2048 | yes / no | 0 |
| gsm8k | 45 | - | correct -> wrong | 339 -> 258 | yes / yes | 0 |
| gsm8k | 87 | - | wrong -> correct | 463 -> 415 | yes / yes | 0 |
| gsm8k | 89 | - | wrong -> correct | 241 -> 233 | yes / yes | 0 |
| gsm8k | 100 | - | correct -> wrong | 360 -> 380 | yes / yes | 0 |
| gsm8k | 102 | - | correct -> wrong | 246 -> 248 | yes / yes | 0 |
| gsm8k | 107 | - | correct -> wrong | 358 -> 373 | yes / yes | 0 |
| gsm8k | 124 | - | correct -> wrong | 292 -> 270 | yes / yes | 0 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 238 | yes / yes | 0 |
| gsm8k | 147 | - | wrong -> correct | 1006 -> 505 | yes / yes | 0 |
| gsm8k | 154 | - | correct -> wrong | 238 -> 268 | yes / yes | 0 |
| gsm8k | 156 | - | correct -> wrong | 292 -> 305 | yes / yes | 0 |
| gsm8k | 157 | - | correct -> wrong | 497 -> 423 | yes / yes | 0 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 240 | yes / yes | 0 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 221 | yes / yes | 0 |
| gsm8k | 187 | - | wrong -> correct | 410 -> 249 | yes / yes | 0 |
| gsm8k | 236 | - | correct -> wrong | 462 -> 293 | yes / yes | 0 |
| gsm8k | 247 | - | correct -> wrong | 225 -> 223 | yes / yes | 0 |
| gsm8k | 265 | - | correct -> wrong | 356 -> 432 | yes / yes | 0 |
| gsm8k | 301 | - | correct -> wrong | 274 -> 392 | yes / yes | 0 |
| gsm8k | 313 | - | correct -> wrong | 438 -> 597 | yes / yes | 0 |
| gsm8k | 330 | - | wrong -> correct | 336 -> 344 | yes / yes | 0 |
| gsm8k | 371 | - | correct -> wrong | 306 -> 311 | yes / yes | 0 |
| gsm8k | 386 | - | wrong -> correct | 185 -> 152 | yes / yes | 0 |
| gsm8k | 392 | - | correct -> wrong | 287 -> 364 | yes / yes | 0 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 366 | yes / yes | 0 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 376 | yes / yes | 0 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 356 | yes / yes | 0 |
| gsm8k | 427 | - | correct -> wrong | 385 -> 1744 | yes / yes | 0 |
| gsm8k | 464 | - | correct -> wrong | 413 -> 261 | yes / yes | 0 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 484 | yes / yes | 0 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 233 | yes / yes | 0 |
| gsm8k | 529 | - | correct -> wrong | 402 -> 361 | yes / yes | 0 |
| gsm8k | 535 | - | correct -> wrong | 247 -> 265 | yes / yes | 0 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 172 | yes / yes | 0 |
| gsm8k | 547 | - | correct -> wrong | 304 -> 267 | yes / yes | 0 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 262 | yes / yes | 0 |
| gsm8k | 570 | - | wrong -> correct | 453 -> 436 | yes / yes | 0 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 276 | yes / yes | 0 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 261 | yes / yes | 0 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 333 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 314 | yes / yes | 0 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 349 | yes / yes | 0 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 313 | yes / yes | 0 |
| gsm8k | 608 | - | correct -> wrong | 305 -> 354 | yes / yes | 0 |
| gsm8k | 611 | - | correct -> unparsed | 400 -> 723 | yes / yes | 0 |
| gsm8k | 629 | - | correct -> wrong | 345 -> 295 | yes / yes | 0 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 454 | yes / yes | 0 |
| gsm8k | 677 | - | correct -> wrong | 334 -> 406 | yes / yes | 0 |
| gsm8k | 683 | - | correct -> wrong | 521 -> 234 | yes / yes | 0 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 214 | yes / yes | 0 |
| gsm8k | 689 | - | correct -> wrong | 377 -> 362 | yes / yes | 0 |
| gsm8k | 692 | - | correct -> wrong | 416 -> 264 | yes / yes | 0 |
| gsm8k | 699 | - | correct -> wrong | 191 -> 246 | yes / yes | 0 |
| gsm8k | 706 | - | correct -> wrong | 253 -> 235 | yes / yes | 0 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 493 | yes / yes | 0 |
| gsm8k | 734 | - | correct -> wrong | 325 -> 228 | yes / yes | 0 |
| gsm8k | 757 | - | correct -> wrong | 395 -> 398 | yes / yes | 0 |
| gsm8k | 769 | - | correct -> wrong | 364 -> 318 | yes / yes | 0 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 236 | yes / yes | 0 |
| gsm8k | 781 | - | correct -> wrong | 243 -> 260 | yes / yes | 0 |
| gsm8k | 784 | - | correct -> wrong | 299 -> 315 | yes / yes | 0 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 269 | yes / yes | 0 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 283 | yes / yes | 0 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 426 | yes / yes | 0 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 374 | yes / yes | 0 |
| gsm8k | 812 | - | correct -> wrong | 410 -> 377 | yes / yes | 0 |
| gsm8k | 843 | - | wrong -> correct | 253 -> 222 | yes / yes | 0 |
| gsm8k | 852 | - | wrong -> correct | 460 -> 280 | yes / yes | 0 |
| gsm8k | 854 | - | correct -> wrong | 262 -> 208 | yes / yes | 0 |
| gsm8k | 858 | - | correct -> wrong | 421 -> 273 | yes / yes | 0 |
| gsm8k | 880 | - | correct -> unparsed | 515 -> 307 | yes / yes | 0 |
| gsm8k | 901 | - | wrong -> correct | 392 -> 318 | yes / yes | 0 |
| gsm8k | 906 | - | unparsed -> correct | 222 -> 247 | yes / yes | 0 |
| gsm8k | 920 | - | correct -> wrong | 402 -> 345 | yes / yes | 0 |
| gsm8k | 923 | - | correct -> wrong | 389 -> 472 | yes / yes | 0 |
| gsm8k | 943 | - | correct -> wrong | 344 -> 369 | yes / yes | 0 |
| gsm8k | 960 | - | correct -> wrong | 556 -> 296 | yes / yes | 0 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 218 | yes / yes | 0 |
| gsm8k | 966 | - | correct -> wrong | 365 -> 372 | yes / yes | 0 |
| gsm8k | 967 | - | correct -> wrong | 303 -> 307 | yes / yes | 0 |
| gsm8k | 968 | - | correct -> wrong | 309 -> 324 | yes / yes | 0 |
| gsm8k | 969 | - | correct -> wrong | 230 -> 191 | yes / yes | 0 |
| gsm8k | 976 | - | correct -> wrong | 485 -> 306 | yes / yes | 0 |
| gsm8k | 1000 | - | correct -> wrong | 373 -> 475 | yes / yes | 0 |
| gsm8k | 1012 | - | wrong -> correct | 1473 -> 424 | yes / yes | 0 |
| gsm8k | 1014 | - | correct -> wrong | 429 -> 417 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 396 | yes / yes | 0 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 234 | yes / yes | 0 |
| gsm8k | 1033 | - | correct -> wrong | 284 -> 339 | yes / yes | 0 |
| gsm8k | 1048 | - | wrong -> correct | 400 -> 313 | yes / yes | 0 |
| gsm8k | 1056 | - | wrong -> correct | 365 -> 347 | yes / yes | 0 |
| gsm8k | 1068 | - | correct -> wrong | 277 -> 226 | yes / yes | 0 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 381 | yes / yes | 0 |
| gsm8k | 1075 | - | correct -> wrong | 469 -> 384 | yes / yes | 0 |
| gsm8k | 1077 | - | wrong -> correct | 801 -> 544 | yes / yes | 0 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 359 | yes / yes | 0 |
| gsm8k | 1165 | - | correct -> wrong | 416 -> 485 | yes / yes | 0 |
| gsm8k | 1176 | - | correct -> wrong | 590 -> 426 | yes / yes | 0 |
| gsm8k | 1190 | - | correct -> wrong | 587 -> 471 | yes / yes | 0 |
| gsm8k | 1199 | - | correct -> unparsed | 260 -> 322 | yes / yes | 0 |
| gsm8k | 1209 | - | correct -> wrong | 272 -> 302 | yes / yes | 0 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 297 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 316 | yes / yes | 0 |
| gsm8k | 1247 | - | correct -> wrong | 240 -> 406 | yes / yes | 0 |
| gsm8k | 1263 | - | correct -> wrong | 352 -> 251 | yes / yes | 0 |
| gsm8k | 1265 | - | correct -> wrong | 407 -> 238 | yes / yes | 0 |
| gsm8k | 1274 | - | correct -> wrong | 215 -> 221 | yes / yes | 0 |
| gsm8k | 1306 | - | correct -> wrong | 522 -> 446 | yes / yes | 0 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 265 | yes / yes | 0 |
| math500 | 18 | test/geometry/434.json | no-answer -> correct | 2048 -> 676 | no / yes | 0 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 454 | yes / yes | 0 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 1073 | yes / yes | 0 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 985 | yes / yes | 0 |
| math500 | 68 | test/precalculus/1313.json | no-answer -> correct | 2048 -> 954 | no / yes | 0 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 692 | yes / yes | 0 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 388 -> 356 | yes / yes | 0 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 471 -> 451 | yes / yes | 0 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 554 | no / yes | 0 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 607 | yes / yes | 0 |
| math500 | 108 | test/intermediate_algebra/894.json | no-answer -> correct | 2048 -> 1077 | no / yes | 0 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> no-answer | 1074 -> 2048 | yes / no | 0 |
| math500 | 129 | test/geometry/1140.json | correct -> wrong | 1778 -> 719 | yes / yes | 0 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 695 | yes / yes | 0 |
| math500 | 145 | test/intermediate_algebra/1408.json | no-answer -> correct | 2048 -> 1473 | no / yes | 0 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 0 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 511 | yes / yes | 0 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 669 | yes / yes | 0 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1223 -> 654 | yes / yes | 0 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1095 | no / yes | 0 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 440 | yes / yes | 0 |
| math500 | 210 | test/prealgebra/378.json | correct -> wrong | 471 -> 502 | yes / yes | 0 |
| math500 | 214 | test/counting_and_probability/765.json | correct -> wrong | 707 -> 762 | yes / yes | 0 |
| math500 | 217 | test/number_theory/417.json | correct -> no-answer | 1521 -> 2048 | yes / no | 0 |
| math500 | 223 | test/number_theory/183.json | correct -> wrong | 558 -> 717 | yes / yes | 0 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 1048 | yes / yes | 0 |
| math500 | 246 | test/algebra/1787.json | wrong -> correct | 358 -> 380 | yes / yes | 0 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 535 | yes / yes | 0 |
| math500 | 267 | test/geometry/226.json | correct -> wrong | 568 -> 387 | yes / yes | 0 |
| math500 | 274 | test/geometry/686.json | correct -> wrong | 873 -> 501 | yes / yes | 0 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1198 -> 469 | yes / yes | 0 |
| math500 | 281 | test/prealgebra/260.json | correct -> wrong | 596 -> 403 | yes / yes | 0 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1187 | yes / yes | 0 |
| math500 | 292 | test/intermediate_algebra/90.json | no-answer -> correct | 2048 -> 1519 | no / yes | 0 |
| math500 | 295 | test/precalculus/1201.json | correct -> no-answer | 1390 -> 2048 | yes / no | 0 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 666 | yes / yes | 0 |
| math500 | 301 | test/prealgebra/1044.json | correct -> wrong | 529 -> 480 | yes / yes | 0 |
| math500 | 311 | test/number_theory/911.json | correct -> wrong | 670 -> 639 | yes / yes | 0 |
| math500 | 320 | test/geometry/947.json | correct -> wrong | 1813 -> 714 | yes / yes | 0 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 470 | yes / yes | 0 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1421 -> 2048 | yes / no | 0 |
| math500 | 333 | test/intermediate_algebra/776.json | correct -> wrong | 961 -> 497 | yes / yes | 0 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 479 | no / yes | 0 |
| math500 | 343 | test/counting_and_probability/737.json | correct -> wrong | 348 -> 340 | yes / yes | 0 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 575 | yes / yes | 0 |
| math500 | 364 | test/intermediate_algebra/690.json | correct -> wrong | 642 -> 1356 | yes / yes | 0 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 330 | yes / yes | 0 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 937 | yes / yes | 0 |
| math500 | 375 | test/number_theory/427.json | correct -> wrong | 625 -> 535 | yes / yes | 0 |
| math500 | 377 | test/number_theory/1185.json | correct -> wrong | 1476 -> 824 | yes / yes | 0 |
| math500 | 385 | test/prealgebra/2066.json | correct -> wrong | 407 -> 409 | yes / yes | 0 |
| math500 | 408 | test/precalculus/398.json | correct -> wrong | 2046 -> 1824 | yes / yes | 0 |
| math500 | 419 | test/precalculus/145.json | correct -> no-answer | 1682 -> 2048 | yes / no | 0 |
| math500 | 421 | test/precalculus/1202.json | correct -> wrong | 1525 -> 1314 | yes / yes | 0 |
| math500 | 428 | test/intermediate_algebra/121.json | no-answer -> correct | 2048 -> 749 | no / yes | 0 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 979 | yes / yes | 0 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 0 |
| math500 | 433 | test/number_theory/410.json | correct -> wrong | 272 -> 644 | yes / yes | 0 |
| math500 | 435 | test/algebra/2043.json | correct -> wrong | 733 -> 544 | yes / yes | 0 |
| math500 | 462 | test/number_theory/679.json | correct -> no-answer | 526 -> 2048 | yes / no | 0 |
| math500 | 466 | test/precalculus/703.json | no-answer -> correct | 2048 -> 1750 | no / yes | 0 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 227 -> 264 | yes / yes | 0 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 1473 | no / yes | 0 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 1566 | no / yes | 0 |
| math500 | 477 | test/number_theory/22.json | correct -> wrong | 507 -> 550 | yes / yes | 0 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 934 -> 743 | yes / yes | 0 |
| math500 | 486 | test/geometry/477.json | correct -> wrong | 313 -> 505 | yes / yes | 0 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 524 | yes / yes | 0 |
| math500 | 498 | test/intermediate_algebra/1508.json | wrong -> correct | 1403 -> 1076 | yes / yes | 0 |
| humaneval | 5 | HumanEval/5 | passed -> failed | 289 -> 234 | yes / yes | 0 |
| humaneval | 6 | HumanEval/6 | passed -> failed | 350 -> 376 | yes / yes | 0 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 339 | yes / yes | 0 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 379 | yes / yes | 0 |
| humaneval | 49 | HumanEval/49 | passed -> failed | 537 -> 387 | yes / yes | 0 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 390 | yes / yes | 0 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 378 | yes / yes | 0 |
| humaneval | 64 | HumanEval/64 | passed -> failed | 493 -> 1955 | yes / yes | 0 |
| humaneval | 67 | HumanEval/67 | failed -> passed | 470 -> 393 | yes / yes | 0 |
| humaneval | 70 | HumanEval/70 | passed -> failed | 489 -> 355 | yes / yes | 0 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 392 -> 506 | yes / yes | 0 |
| humaneval | 82 | HumanEval/82 | passed -> failed | 347 -> 348 | yes / yes | 0 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 379 -> 371 | yes / yes | 0 |
| humaneval | 93 | HumanEval/93 | failed -> passed | 688 -> 876 | yes / yes | 0 |
| humaneval | 95 | HumanEval/95 | passed -> failed | 382 -> 360 | yes / yes | 0 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 525 -> 371 | yes / yes | 0 |
| humaneval | 102 | HumanEval/102 | passed -> failed | 343 -> 432 | yes / yes | 0 |
| humaneval | 103 | HumanEval/103 | passed -> failed | 493 -> 584 | yes / yes | 0 |
| humaneval | 104 | HumanEval/104 | passed -> failed | 322 -> 345 | yes / yes | 0 |
| humaneval | 113 | HumanEval/113 | passed -> failed | 403 -> 2048 | yes / no | 0 |
| humaneval | 117 | HumanEval/117 | passed -> failed | 435 -> 317 | yes / yes | 0 |
| humaneval | 122 | HumanEval/122 | passed -> failed | 410 -> 360 | yes / yes | 0 |
| humaneval | 125 | HumanEval/125 | failed -> passed | 458 -> 583 | yes / yes | 0 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 357 | yes / yes | 0 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 593 | yes / yes | 0 |
| humaneval | 131 | HumanEval/131 | passed -> failed | 322 -> 212 | yes / yes | 0 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 237 | yes / yes | 0 |
| humaneval | 134 | HumanEval/134 | passed -> failed | 441 -> 603 | yes / yes | 0 |
| humaneval | 135 | HumanEval/135 | failed -> passed | 356 -> 393 | yes / yes | 0 |
| humaneval | 137 | HumanEval/137 | passed -> failed | 397 -> 362 | yes / yes | 0 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 568 -> 487 | yes / yes | 0 |
| humaneval | 139 | HumanEval/139 | passed -> failed | 506 -> 239 | yes / yes | 0 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 250 | yes / yes | 0 |
| humaneval | 141 | HumanEval/141 | passed -> failed | 498 -> 356 | yes / yes | 0 |
| humaneval | 148 | HumanEval/148 | passed -> failed | 515 -> 363 | yes / yes | 0 |
| humaneval | 151 | HumanEval/151 | passed -> failed | 316 -> 246 | yes / yes | 0 |
| humaneval | 158 | HumanEval/158 | passed -> failed | 369 -> 248 | yes / yes | 0 |
| mbpp | 0 | 11 | failed -> passed | 277 -> 223 | yes / yes | 0 |
| mbpp | 3 | 16 | failed -> passed | 319 -> 258 | yes / yes | 0 |
| mbpp | 9 | 57 | failed -> passed | 189 -> 198 | yes / yes | 0 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 514 | no / yes | 0 |
| mbpp | 14 | 63 | failed -> passed | 415 -> 335 | yes / yes | 0 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 180 | yes / yes | 0 |
| mbpp | 20 | 69 | passed -> failed | 343 -> 225 | yes / yes | 0 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 348 | yes / yes | 0 |
| mbpp | 37 | 90 | failed -> passed | 182 -> 230 | yes / yes | 0 |
| mbpp | 49 | 102 | failed -> passed | 242 -> 213 | yes / yes | 0 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 240 | yes / yes | 0 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 372 | yes / yes | 0 |
| mbpp | 64 | 123 | failed -> passed | 447 -> 571 | yes / yes | 0 |
| mbpp | 67 | 126 | passed -> failed | 328 -> 379 | yes / yes | 0 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 248 | yes / yes | 0 |
| mbpp | 92 | 168 | passed -> failed | 193 -> 190 | yes / yes | 0 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 361 | yes / yes | 0 |
| mbpp | 101 | 228 | failed -> passed | 394 -> 427 | yes / yes | 0 |
| mbpp | 111 | 240 | passed -> failed | 294 -> 269 | yes / yes | 0 |
| mbpp | 114 | 245 | passed -> failed | 808 -> 649 | yes / yes | 0 |
| mbpp | 130 | 264 | passed -> failed | 353 -> 223 | yes / yes | 0 |
| mbpp | 133 | 267 | passed -> failed | 199 -> 182 | yes / yes | 0 |
| mbpp | 134 | 268 | failed -> passed | 358 -> 262 | yes / yes | 0 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 259 | yes / yes | 0 |
| mbpp | 140 | 274 | passed -> failed | 415 -> 488 | yes / yes | 0 |
| mbpp | 152 | 287 | passed -> failed | 212 -> 187 | yes / yes | 0 |
| mbpp | 154 | 291 | failed -> passed | 968 -> 950 | yes / yes | 0 |
| mbpp | 156 | 293 | passed -> failed | 454 -> 463 | yes / yes | 0 |
| mbpp | 162 | 300 | passed -> no-code | 1281 -> 644 | yes / yes | 0 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 243 | yes / yes | 0 |
| mbpp | 168 | 308 | passed -> failed | 437 -> 413 | yes / yes | 0 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 310 | yes / yes | 0 |
| mbpp | 177 | 392 | passed -> failed | 497 -> 792 | yes / yes | 0 |
| mbpp | 179 | 394 | passed -> failed | 163 -> 194 | yes / yes | 0 |
| mbpp | 184 | 399 | failed -> passed | 265 -> 297 | yes / yes | 0 |
| mbpp | 186 | 401 | passed -> failed | 400 -> 321 | yes / yes | 0 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 194 | yes / yes | 0 |
| mbpp | 194 | 411 | failed -> passed | 223 -> 222 | yes / yes | 0 |
| mbpp | 196 | 413 | passed -> failed | 288 -> 240 | yes / yes | 0 |
| mbpp | 198 | 415 | failed -> passed | 420 -> 358 | yes / yes | 0 |
| mbpp | 205 | 424 | failed -> passed | 184 -> 164 | yes / yes | 0 |
| mbpp | 207 | 426 | passed -> failed | 203 -> 194 | yes / yes | 0 |
| mbpp | 214 | 433 | failed -> passed | 239 -> 262 | yes / yes | 0 |
| mbpp | 215 | 434 | failed -> passed | 308 -> 231 | yes / yes | 0 |
| mbpp | 220 | 439 | passed -> failed | 158 -> 212 | yes / yes | 0 |
| mbpp | 232 | 452 | failed -> passed | 263 -> 233 | yes / yes | 0 |
| mbpp | 239 | 459 | passed -> no-code | 235 -> 2048 | yes / no | 0 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 255 | yes / yes | 0 |

### f1-delta4 (300: 90 rule only, 210 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 2 | - | correct -> wrong | 360 -> 366 | yes / yes | 8 |
| gsm8k | 7 | - | correct -> wrong | 527 -> 366 | yes / yes | 10 |
| gsm8k | 8 | - | correct -> wrong | 449 -> 530 | yes / yes | 16 |
| gsm8k | 37 | - | correct -> wrong | 507 -> 370 | yes / yes | 9 |
| gsm8k | 65 | - | correct -> wrong | 253 -> 189 | yes / yes | 6 |
| gsm8k | 87 | - | wrong -> correct | 463 -> 411 | yes / yes | 12 |
| gsm8k | 102 | - | correct -> wrong | 246 -> 300 | yes / yes | 8 |
| gsm8k | 107 | - | correct -> wrong | 358 -> 378 | yes / yes | 11 |
| gsm8k | 143 | - | correct -> wrong | 351 -> 304 | yes / yes | 9 |
| gsm8k | 153 | - | correct -> wrong | 536 -> 834 | yes / yes | 23 |
| gsm8k | 154 | - | correct -> wrong | 238 -> 225 | yes / yes | 5 |
| gsm8k | 156 | - | correct -> wrong | 292 -> 335 | yes / yes | 9 |
| gsm8k | 157 | - | correct -> wrong | 497 -> 400 | yes / yes | 11 |
| gsm8k | 159 | - | correct -> wrong | 217 -> 205 | yes / yes | 6 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 249 | yes / yes | 5 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 235 | yes / yes | 3 |
| gsm8k | 177 | - | correct -> wrong | 437 -> 493 | yes / yes | 13 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 524 | yes / yes | 14 |
| gsm8k | 187 | - | wrong -> correct | 410 -> 281 | yes / yes | 7 |
| gsm8k | 205 | - | correct -> wrong | 873 -> 326 | yes / yes | 6 |
| gsm8k | 214 | - | correct -> wrong | 506 -> 1336 | yes / yes | 38 |
| gsm8k | 236 | - | correct -> wrong | 462 -> 350 | yes / yes | 9 |
| gsm8k | 247 | - | correct -> wrong | 225 -> 232 | yes / yes | 7 |
| gsm8k | 256 | - | correct -> wrong | 359 -> 234 | yes / yes | 8 |
| gsm8k | 258 | - | correct -> wrong | 240 -> 221 | yes / yes | 6 |
| gsm8k | 267 | - | correct -> wrong | 384 -> 424 | yes / yes | 11 |
| gsm8k | 301 | - | correct -> wrong | 274 -> 243 | yes / yes | 7 |
| gsm8k | 306 | - | wrong -> correct | 325 -> 305 | yes / yes | 8 |
| gsm8k | 307 | - | correct -> wrong | 374 -> 314 | yes / yes | 7 |
| gsm8k | 313 | - | correct -> wrong | 438 -> 580 | yes / yes | 12 |
| gsm8k | 330 | - | wrong -> correct | 336 -> 365 | yes / yes | 8 |
| gsm8k | 365 | - | correct -> wrong | 153 -> 178 | yes / yes | 5 |
| gsm8k | 369 | - | correct -> wrong | 423 -> 420 | yes / yes | 8 |
| gsm8k | 371 | - | correct -> wrong | 306 -> 411 | yes / yes | 10 |
| gsm8k | 373 | - | correct -> no-answer | 228 -> 2048 | yes / no | 15 |
| gsm8k | 386 | - | wrong -> correct | 185 -> 156 | yes / yes | 2 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 560 | yes / yes | 14 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 347 | yes / yes | 7 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 366 | yes / yes | 8 |
| gsm8k | 422 | - | correct -> wrong | 327 -> 295 | yes / yes | 6 |
| gsm8k | 439 | - | correct -> wrong | 522 -> 1025 | yes / yes | 26 |
| gsm8k | 459 | - | correct -> wrong | 321 -> 332 | yes / yes | 10 |
| gsm8k | 497 | - | correct -> wrong | 223 -> 284 | yes / yes | 8 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 467 | yes / yes | 11 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 247 | yes / yes | 4 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 257 | yes / yes | 5 |
| gsm8k | 529 | - | correct -> wrong | 402 -> 439 | yes / yes | 10 |
| gsm8k | 531 | - | correct -> wrong | 243 -> 282 | yes / yes | 6 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 236 | yes / yes | 5 |
| gsm8k | 547 | - | correct -> wrong | 304 -> 280 | yes / yes | 8 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 201 | yes / yes | 7 |
| gsm8k | 575 | - | correct -> wrong | 226 -> 265 | yes / yes | 4 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 245 | yes / yes | 8 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 353 | yes / yes | 8 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 237 | yes / yes | 5 |
| gsm8k | 593 | - | correct -> wrong | 430 -> 519 | yes / yes | 11 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 286 | yes / yes | 4 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 339 | yes / yes | 7 |
| gsm8k | 602 | - | correct -> wrong | 222 -> 269 | yes / yes | 7 |
| gsm8k | 608 | - | correct -> wrong | 305 -> 344 | yes / yes | 7 |
| gsm8k | 619 | - | correct -> wrong | 218 -> 267 | yes / yes | 6 |
| gsm8k | 629 | - | correct -> wrong | 345 -> 310 | yes / yes | 4 |
| gsm8k | 635 | - | correct -> wrong | 549 -> 488 | yes / yes | 13 |
| gsm8k | 651 | - | correct -> wrong | 252 -> 356 | yes / yes | 10 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 497 | yes / yes | 11 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 219 | yes / yes | 4 |
| gsm8k | 689 | - | correct -> wrong | 377 -> 351 | yes / yes | 4 |
| gsm8k | 692 | - | correct -> wrong | 416 -> 367 | yes / yes | 9 |
| gsm8k | 696 | - | correct -> wrong | 409 -> 414 | yes / yes | 8 |
| gsm8k | 706 | - | correct -> wrong | 253 -> 311 | yes / yes | 7 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 454 | yes / yes | 9 |
| gsm8k | 722 | - | correct -> wrong | 322 -> 380 | yes / yes | 11 |
| gsm8k | 734 | - | correct -> wrong | 325 -> 274 | yes / yes | 8 |
| gsm8k | 750 | - | correct -> wrong | 267 -> 309 | yes / yes | 6 |
| gsm8k | 757 | - | correct -> wrong | 395 -> 282 | yes / yes | 6 |
| gsm8k | 763 | - | correct -> wrong | 288 -> 302 | yes / yes | 9 |
| gsm8k | 769 | - | correct -> wrong | 364 -> 300 | yes / yes | 4 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 234 | yes / yes | 5 |
| gsm8k | 781 | - | correct -> wrong | 243 -> 207 | yes / yes | 5 |
| gsm8k | 784 | - | correct -> wrong | 299 -> 291 | yes / yes | 6 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 273 | yes / yes | 7 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 270 | yes / yes | 7 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 474 | yes / yes | 11 |
| gsm8k | 802 | - | correct -> wrong | 409 -> 310 | yes / yes | 10 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 437 | yes / yes | 8 |
| gsm8k | 812 | - | correct -> wrong | 410 -> 335 | yes / yes | 6 |
| gsm8k | 813 | - | correct -> wrong | 386 -> 318 | yes / yes | 10 |
| gsm8k | 814 | - | wrong -> correct | 487 -> 443 | yes / yes | 10 |
| gsm8k | 837 | - | correct -> wrong | 334 -> 345 | yes / yes | 11 |
| gsm8k | 843 | - | wrong -> correct | 253 -> 236 | yes / yes | 3 |
| gsm8k | 852 | - | wrong -> correct | 460 -> 272 | yes / yes | 7 |
| gsm8k | 854 | - | correct -> wrong | 262 -> 212 | yes / yes | 7 |
| gsm8k | 858 | - | correct -> wrong | 421 -> 329 | yes / yes | 10 |
| gsm8k | 882 | - | correct -> wrong | 523 -> 423 | yes / yes | 8 |
| gsm8k | 894 | - | correct -> wrong | 678 -> 401 | yes / yes | 6 |
| gsm8k | 898 | - | correct -> wrong | 349 -> 193 | yes / yes | 5 |
| gsm8k | 906 | - | unparsed -> correct | 222 -> 299 | yes / yes | 7 |
| gsm8k | 920 | - | correct -> wrong | 402 -> 337 | yes / yes | 3 |
| gsm8k | 923 | - | correct -> wrong | 389 -> 323 | yes / yes | 7 |
| gsm8k | 938 | - | correct -> wrong | 347 -> 279 | yes / yes | 7 |
| gsm8k | 943 | - | correct -> wrong | 344 -> 335 | yes / yes | 11 |
| gsm8k | 953 | - | correct -> wrong | 581 -> 423 | yes / yes | 9 |
| gsm8k | 956 | - | correct -> wrong | 285 -> 264 | yes / yes | 3 |
| gsm8k | 958 | - | correct -> wrong | 272 -> 296 | yes / yes | 8 |
| gsm8k | 960 | - | correct -> wrong | 556 -> 550 | yes / yes | 14 |
| gsm8k | 967 | - | correct -> wrong | 303 -> 297 | yes / yes | 6 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 295 | yes / yes | 6 |
| gsm8k | 982 | - | correct -> wrong | 346 -> 379 | yes / yes | 11 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 291 | yes / yes | 7 |
| gsm8k | 997 | - | wrong -> correct | 272 -> 176 | yes / yes | 5 |
| gsm8k | 1000 | - | correct -> unparsed | 373 -> 432 | yes / yes | 12 |
| gsm8k | 1007 | - | correct -> wrong | 248 -> 239 | yes / yes | 4 |
| gsm8k | 1012 | - | wrong -> correct | 1473 -> 417 | yes / yes | 10 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 411 | yes / yes | 10 |
| gsm8k | 1030 | - | correct -> wrong | 1156 -> 533 | yes / yes | 9 |
| gsm8k | 1031 | - | correct -> wrong | 277 -> 211 | yes / yes | 6 |
| gsm8k | 1034 | - | correct -> wrong | 181 -> 216 | yes / yes | 3 |
| gsm8k | 1046 | - | wrong -> correct | 372 -> 300 | yes / yes | 7 |
| gsm8k | 1056 | - | wrong -> correct | 365 -> 326 | yes / yes | 9 |
| gsm8k | 1059 | - | wrong -> correct | 239 -> 265 | yes / yes | 5 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 373 | yes / yes | 10 |
| gsm8k | 1075 | - | correct -> wrong | 469 -> 496 | yes / yes | 15 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 302 | yes / yes | 8 |
| gsm8k | 1093 | - | correct -> wrong | 357 -> 350 | yes / yes | 5 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 229 | yes / yes | 6 |
| gsm8k | 1133 | - | correct -> wrong | 420 -> 498 | yes / yes | 7 |
| gsm8k | 1158 | - | correct -> wrong | 330 -> 463 | yes / yes | 12 |
| gsm8k | 1165 | - | correct -> wrong | 416 -> 468 | yes / yes | 13 |
| gsm8k | 1174 | - | correct -> wrong | 395 -> 439 | yes / yes | 12 |
| gsm8k | 1176 | - | correct -> wrong | 590 -> 678 | yes / yes | 19 |
| gsm8k | 1209 | - | correct -> wrong | 272 -> 195 | yes / yes | 4 |
| gsm8k | 1217 | - | correct -> wrong | 457 -> 309 | yes / yes | 8 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 203 | yes / yes | 5 |
| gsm8k | 1247 | - | correct -> wrong | 240 -> 240 | yes / yes | 7 |
| gsm8k | 1252 | - | correct -> wrong | 338 -> 300 | yes / yes | 7 |
| gsm8k | 1263 | - | correct -> wrong | 352 -> 237 | yes / yes | 8 |
| gsm8k | 1264 | - | correct -> wrong | 348 -> 413 | yes / yes | 11 |
| gsm8k | 1265 | - | correct -> wrong | 407 -> 239 | yes / yes | 6 |
| gsm8k | 1288 | - | wrong -> correct | 328 -> 284 | yes / yes | 5 |
| gsm8k | 1298 | - | correct -> wrong | 324 -> 327 | yes / yes | 7 |
| gsm8k | 1306 | - | correct -> no-answer | 522 -> 2048 | yes / no | 21 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 246 | yes / yes | 7 |
| math500 | 4 | test/algebra/1349.json | correct -> wrong | 1080 -> 1065 | yes / yes | 22 |
| math500 | 7 | test/precalculus/927.json | correct -> wrong | 614 -> 655 | yes / yes | 10 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 337 | yes / yes | 8 |
| math500 | 18 | test/geometry/434.json | no-answer -> correct | 2048 -> 539 | no / yes | 14 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1240 | no / yes | 27 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 449 | yes / yes | 13 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 1564 | yes / yes | 35 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 2048 -> 610 | no / yes | 17 |
| math500 | 68 | test/precalculus/1313.json | no-answer -> correct | 2048 -> 595 | no / yes | 12 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 488 | yes / yes | 9 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 388 -> 345 | yes / yes | 9 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 471 -> 442 | yes / yes | 9 |
| math500 | 88 | test/algebra/892.json | correct -> no-answer | 1242 -> 2048 | yes / no | 39 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 529 | yes / yes | 11 |
| math500 | 94 | test/prealgebra/1646.json | wrong -> correct | 849 -> 782 | yes / yes | 20 |
| math500 | 97 | test/prealgebra/105.json | correct -> wrong | 308 -> 408 | yes / yes | 13 |
| math500 | 100 | test/geometry/183.json | wrong -> correct | 445 -> 1762 | yes / yes | 37 |
| math500 | 112 | test/algebra/2058.json | correct -> no-answer | 901 -> 2048 | yes / no | 31 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1074 -> 1042 | yes / yes | 20 |
| math500 | 128 | test/algebra/661.json | correct -> wrong | 320 -> 430 | yes / yes | 13 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 614 | yes / yes | 18 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 26 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 512 | yes / yes | 8 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 1114 | no / yes | 31 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 848 | yes / yes | 21 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 1069 | yes / yes | 27 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 1765 | no / yes | 27 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1223 -> 799 | yes / yes | 18 |
| math500 | 192 | test/geometry/221.json | correct -> wrong | 999 -> 735 | yes / yes | 18 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 400 | yes / yes | 7 |
| math500 | 213 | test/intermediate_algebra/102.json | correct -> wrong | 1228 -> 1594 | yes / yes | 44 |
| math500 | 214 | test/counting_and_probability/765.json | correct -> wrong | 707 -> 691 | yes / yes | 12 |
| math500 | 216 | test/prealgebra/1436.json | correct -> wrong | 393 -> 425 | yes / yes | 12 |
| math500 | 217 | test/number_theory/417.json | correct -> no-answer | 1521 -> 2048 | yes / no | 9 |
| math500 | 223 | test/number_theory/183.json | correct -> wrong | 558 -> 462 | yes / yes | 11 |
| math500 | 224 | test/precalculus/190.json | correct -> no-answer | 881 -> 2048 | yes / no | 39 |
| math500 | 236 | test/precalculus/989.json | correct -> wrong | 1402 -> 988 | yes / yes | 24 |
| math500 | 244 | test/prealgebra/1251.json | correct -> wrong | 632 -> 1484 | yes / yes | 36 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 391 | yes / yes | 11 |
| math500 | 272 | test/number_theory/533.json | correct -> wrong | 923 -> 797 | yes / yes | 18 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1198 -> 482 | yes / yes | 10 |
| math500 | 281 | test/prealgebra/260.json | correct -> wrong | 596 -> 470 | yes / yes | 13 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1096 | yes / yes | 11 |
| math500 | 294 | test/number_theory/488.json | correct -> wrong | 1039 -> 969 | yes / yes | 20 |
| math500 | 295 | test/precalculus/1201.json | correct -> no-answer | 1390 -> 2048 | yes / no | 51 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 957 | yes / yes | 25 |
| math500 | 315 | test/algebra/791.json | correct -> wrong | 865 -> 1309 | yes / yes | 37 |
| math500 | 317 | test/intermediate_algebra/2152.json | wrong -> correct | 1292 -> 877 | yes / yes | 23 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 711 | yes / yes | 21 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 391 | no / yes | 9 |
| math500 | 343 | test/counting_and_probability/737.json | correct -> wrong | 348 -> 449 | yes / yes | 8 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 403 | yes / yes | 11 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 594 | yes / yes | 11 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 291 | yes / yes | 8 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 739 | yes / yes | 15 |
| math500 | 375 | test/number_theory/427.json | correct -> wrong | 625 -> 594 | yes / yes | 15 |
| math500 | 391 | test/algebra/2277.json | correct -> wrong | 481 -> 688 | yes / yes | 15 |
| math500 | 394 | test/intermediate_algebra/1791.json | wrong -> correct | 1925 -> 1600 | yes / yes | 29 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 555 -> 422 | yes / yes | 12 |
| math500 | 408 | test/precalculus/398.json | correct -> wrong | 2046 -> 1378 | yes / yes | 16 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 729 | no / yes | 17 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 30 |
| math500 | 429 | test/intermediate_algebra/1014.json | correct -> wrong | 614 -> 615 | yes / yes | 6 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1236 | yes / yes | 25 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> wrong | 1499 -> 1069 | yes / yes | 24 |
| math500 | 435 | test/algebra/2043.json | correct -> wrong | 733 -> 469 | yes / yes | 12 |
| math500 | 448 | test/number_theory/1000.json | correct -> wrong | 696 -> 799 | yes / yes | 17 |
| math500 | 450 | test/number_theory/13.json | correct -> wrong | 803 -> 636 | yes / yes | 15 |
| math500 | 456 | test/intermediate_algebra/1102.json | correct -> wrong | 850 -> 993 | yes / yes | 19 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 227 -> 258 | yes / yes | 6 |
| math500 | 477 | test/number_theory/22.json | correct -> wrong | 507 -> 1236 | yes / yes | 28 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 934 -> 673 | yes / yes | 12 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 405 | yes / yes | 12 |
| math500 | 495 | test/intermediate_algebra/1981.json | correct -> wrong | 683 -> 635 | yes / yes | 18 |
| math500 | 498 | test/intermediate_algebra/1508.json | wrong -> correct | 1403 -> 1227 | yes / yes | 26 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 488 | yes / yes | 15 |
| humaneval | 10 | HumanEval/10 | failed -> passed | 561 -> 426 | yes / yes | 11 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 380 | yes / yes | 7 |
| humaneval | 20 | HumanEval/20 | passed -> failed | 523 -> 534 | yes / yes | 12 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 503 | yes / yes | 15 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 325 | yes / yes | 10 |
| humaneval | 64 | HumanEval/64 | passed -> failed | 493 -> 346 | yes / yes | 9 |
| humaneval | 67 | HumanEval/67 | failed -> passed | 470 -> 432 | yes / yes | 13 |
| humaneval | 70 | HumanEval/70 | passed -> failed | 489 -> 380 | yes / yes | 7 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 392 -> 465 | yes / yes | 9 |
| humaneval | 76 | HumanEval/76 | passed -> failed | 432 -> 690 | yes / yes | 20 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 713 -> 443 | yes / yes | 10 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 557 -> 802 | yes / yes | 18 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 525 -> 545 | yes / yes | 16 |
| humaneval | 102 | HumanEval/102 | passed -> failed | 343 -> 419 | yes / yes | 11 |
| humaneval | 103 | HumanEval/103 | passed -> failed | 493 -> 571 | yes / yes | 15 |
| humaneval | 111 | HumanEval/111 | passed -> failed | 488 -> 423 | yes / yes | 8 |
| humaneval | 125 | HumanEval/125 | failed -> passed | 458 -> 525 | yes / yes | 14 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 645 | yes / yes | 11 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 558 | yes / yes | 15 |
| humaneval | 131 | HumanEval/131 | passed -> failed | 322 -> 303 | yes / yes | 9 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 409 | yes / yes | 12 |
| humaneval | 134 | HumanEval/134 | passed -> failed | 441 -> 613 | yes / yes | 15 |
| humaneval | 137 | HumanEval/137 | passed -> failed | 397 -> 290 | yes / yes | 9 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 568 -> 365 | yes / yes | 9 |
| humaneval | 139 | HumanEval/139 | passed -> failed | 506 -> 261 | yes / yes | 8 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 306 | yes / yes | 7 |
| humaneval | 141 | HumanEval/141 | passed -> failed | 498 -> 444 | yes / yes | 14 |
| humaneval | 142 | HumanEval/142 | failed -> passed | 972 -> 457 | yes / yes | 10 |
| humaneval | 144 | HumanEval/144 | passed -> failed | 387 -> 456 | yes / yes | 8 |
| humaneval | 147 | HumanEval/147 | passed -> failed | 991 -> 1109 | yes / yes | 24 |
| humaneval | 151 | HumanEval/151 | passed -> failed | 316 -> 236 | yes / yes | 7 |
| mbpp | 3 | 16 | failed -> passed | 319 -> 256 | yes / yes | 5 |
| mbpp | 9 | 57 | failed -> passed | 189 -> 244 | yes / yes | 6 |
| mbpp | 11 | 59 | passed -> failed | 335 -> 248 | yes / yes | 6 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 544 | no / yes | 13 |
| mbpp | 14 | 63 | failed -> passed | 415 -> 335 | yes / yes | 11 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 231 | yes / yes | 8 |
| mbpp | 20 | 69 | passed -> failed | 343 -> 272 | yes / yes | 9 |
| mbpp | 31 | 84 | failed -> passed | 496 -> 695 | yes / yes | 19 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 422 | yes / yes | 12 |
| mbpp | 43 | 96 | passed -> failed | 286 -> 329 | yes / yes | 9 |
| mbpp | 44 | 97 | passed -> failed | 257 -> 299 | yes / yes | 9 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 317 | yes / yes | 10 |
| mbpp | 49 | 102 | failed -> passed | 242 -> 214 | yes / yes | 7 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 482 | yes / yes | 14 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 353 | yes / yes | 10 |
| mbpp | 64 | 123 | failed -> passed | 447 -> 504 | yes / yes | 15 |
| mbpp | 66 | 125 | passed -> failed | 1150 -> 507 | yes / yes | 14 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 257 | yes / yes | 8 |
| mbpp | 87 | 163 | passed -> failed | 311 -> 326 | yes / yes | 10 |
| mbpp | 88 | 164 | passed -> failed | 521 -> 426 | yes / yes | 12 |
| mbpp | 90 | 166 | passed -> failed | 643 -> 366 | yes / yes | 11 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 360 | yes / yes | 11 |
| mbpp | 101 | 228 | failed -> passed | 394 -> 470 | yes / yes | 13 |
| mbpp | 111 | 240 | passed -> failed | 294 -> 285 | yes / yes | 9 |
| mbpp | 114 | 245 | passed -> failed | 808 -> 720 | yes / yes | 19 |
| mbpp | 120 | 251 | failed -> passed | 215 -> 200 | yes / yes | 7 |
| mbpp | 124 | 256 | passed -> failed | 339 -> 309 | yes / yes | 9 |
| mbpp | 130 | 264 | passed -> failed | 353 -> 171 | yes / yes | 6 |
| mbpp | 133 | 267 | passed -> failed | 199 -> 184 | yes / yes | 5 |
| mbpp | 134 | 268 | failed -> passed | 358 -> 298 | yes / yes | 6 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 259 | yes / yes | 6 |
| mbpp | 140 | 274 | passed -> failed | 415 -> 579 | yes / yes | 15 |
| mbpp | 152 | 287 | passed -> failed | 212 -> 180 | yes / yes | 2 |
| mbpp | 156 | 293 | passed -> failed | 454 -> 386 | yes / yes | 12 |
| mbpp | 162 | 300 | passed -> no-code | 1281 -> 692 | yes / yes | 18 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 233 | yes / yes | 5 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 271 | yes / yes | 8 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 259 | yes / yes | 9 |
| mbpp | 177 | 392 | passed -> no-code | 497 -> 2048 | yes / no | 27 |
| mbpp | 179 | 394 | passed -> failed | 163 -> 187 | yes / yes | 6 |
| mbpp | 186 | 401 | passed -> failed | 400 -> 334 | yes / yes | 9 |
| mbpp | 194 | 411 | failed -> passed | 223 -> 166 | yes / yes | 6 |
| mbpp | 196 | 413 | passed -> failed | 288 -> 252 | yes / yes | 4 |
| mbpp | 198 | 415 | failed -> passed | 420 -> 354 | yes / yes | 4 |
| mbpp | 202 | 420 | passed -> failed | 337 -> 461 | yes / yes | 12 |
| mbpp | 205 | 424 | failed -> passed | 184 -> 179 | yes / yes | 4 |
| mbpp | 214 | 433 | failed -> passed | 239 -> 243 | yes / yes | 6 |
| mbpp | 215 | 434 | failed -> passed | 308 -> 250 | yes / yes | 8 |
| mbpp | 220 | 439 | passed -> failed | 158 -> 210 | yes / yes | 1 |
| mbpp | 233 | 453 | failed -> passed | 243 -> 308 | yes / yes | 8 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 303 | yes / yes | 9 |
