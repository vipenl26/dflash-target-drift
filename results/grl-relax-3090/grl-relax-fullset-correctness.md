# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-12-01 23:46 UTC / 2026-12-02 05:16 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/grl-relax-3090/grade-input`. Strict arm: `strict`. Rule arms: `delta-4-k1-m2-ledger`, `grl-strict`, `grl-delta4`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`, `delta-4-k1-m2-ledger`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 8960 (8820 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (7.5%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.075/2240) = 1.6 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| delta-4-k1-m2-ledger | 1319/1319 [1318] | 500/500 [442] | 164/164 [164] | 257/257 [256] | 2240/2240 [2180] |
| grl-strict | 1319/1319 [1315] | 500/500 [439] | 164/164 [163] | 257/257 [254] | 2240/2240 [2171] |
| grl-delta4 | 1319/1319 [1318] | 500/500 [445] | 164/164 [164] | 257/257 [256] | 2240/2240 [2183] |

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
| grl-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| grl-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| grl-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| grl-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| grl-delta4 | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| grl-delta4 | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| grl-delta4 | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| grl-delta4 | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1316 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 421 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 164 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 253 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2154 |
| grl-strict | gsm8k | 1319 | 0 | 0 | 1313 |
| grl-strict | math500 | 500 | 0 | 0 | 424 |
| grl-strict | humaneval | 164 | 0 | 0 | 163 |
| grl-strict | mbpp | 257 | 0 | 0 | 252 |
| grl-strict | **pooled** | 2240 | 0 | 0 | 2152 |
| grl-delta4 | gsm8k | 1319 | 0 | 0 | 1316 |
| grl-delta4 | math500 | 500 | 0 | 0 | 422 |
| grl-delta4 | humaneval | 164 | 0 | 0 | 164 |
| grl-delta4 | mbpp | 257 | 0 | 0 | 253 |
| grl-delta4 | **pooled** | 2240 | 0 | 0 | 2155 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| delta-4-k1-m2-ledger | 1201/1319 (91.1%) | 394/500 (78.8%) | 135/164 (82.3%) | 159/257 (61.9%) | 1889/2240 (84.3%) |
| grl-strict | 1216/1319 (92.2%) | 399/500 (79.8%) | 135/164 (82.3%) | 162/257 (63.0%) | 1912/2240 (85.4%) |
| grl-delta4 | 1212/1319 (91.9%) | 395/500 (79.0%) | 132/164 (80.5%) | 160/257 (62.3%) | 1899/2240 (84.8%) |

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
| grl-strict | gsm8k | correct: 1216, no-answer: 4, unparsed: 2, wrong: 97 |
| grl-strict | math500 | correct: 399, no-answer: 60, wrong: 41 |
| grl-strict | humaneval | failed: 27, passed: 135, timeout: 2 |
| grl-strict | mbpp | failed: 93, no-code: 2, passed: 162 |
| grl-delta4 | gsm8k | correct: 1212, no-answer: 1, unparsed: 2, wrong: 104 |
| grl-delta4 | math500 | correct: 395, no-answer: 53, wrong: 52 |
| grl-delta4 | humaneval | failed: 32, passed: 132 |
| grl-delta4 | mbpp | failed: 97, passed: 160 |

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

### grl-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1216 (92.2%) | 1214 (92.0%) | +0.2 | [-1.1, +1.4] | 1184 | 32 | 30 | 73 | 0.899 |
| math500 | 500 | 399 (79.8%) | 394 (78.8%) | +1.0 | [-1.6, +3.6] | 375 | 24 | 19 | 82 | 0.542 |
| humaneval | 164 | 135 (82.3%) | 140 (85.4%) | -3.0 | [-7.9, +1.8] | 129 | 6 | 11 | 18 | 0.332 |
| mbpp | 257 | 162 (63.0%) | 160 (62.3%) | +0.8 | [-2.3, +3.9] | 152 | 10 | 8 | 87 | 0.815 |
| **pooled** | 2240 | 1912 (85.4%) | 1908 (85.2%) | +0.2 | [-0.9, +1.2] | 1840 | 72 | 68 | 260 | 0.800 |

### grl-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1313 | 1214 (92.5%) | 1212 (92.3%) | +0.2 | [-1.0, +1.3] | 1184 | 30 | 28 | 71 | 0.896 |
| math500 | 424 | 391 (92.2%) | 385 (90.8%) | +1.4 | [-0.9, +3.8] | 374 | 17 | 11 | 22 | 0.345 |
| humaneval | 163 | 135 (82.8%) | 140 (85.9%) | -3.1 | [-8.0, +1.8] | 129 | 6 | 11 | 17 | 0.332 |
| mbpp | 252 | 161 (63.9%) | 159 (63.1%) | +0.8 | [-2.4, +4.0] | 152 | 9 | 7 | 84 | 0.804 |
| **pooled** | 2152 | 1901 (88.3%) | 1896 (88.1%) | +0.2 | [-0.8, +1.2] | 1839 | 62 | 57 | 194 | 0.714 |

### grl-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1212 (91.9%) | 1214 (92.0%) | -0.2 | [-1.3, +1.0] | 1185 | 27 | 29 | 78 | 0.894 |
| math500 | 500 | 395 (79.0%) | 394 (78.8%) | +0.2 | [-3.0, +3.4] | 363 | 32 | 31 | 74 | 1.000 |
| humaneval | 164 | 132 (80.5%) | 140 (85.4%) | -4.9 | [-10.4, +0.0] | 126 | 6 | 14 | 18 | 0.115 |
| mbpp | 257 | 160 (62.3%) | 160 (62.3%) | +0.0 | [-3.5, +3.5] | 149 | 11 | 11 | 86 | 1.000 |
| **pooled** | 2240 | 1899 (84.8%) | 1908 (85.2%) | -0.4 | [-1.5, +0.7] | 1823 | 76 | 85 | 256 | 0.529 |

### grl-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1211 (92.0%) | 1213 (92.2%) | -0.2 | [-1.2, +0.9] | 1185 | 26 | 28 | 77 | 0.892 |
| math500 | 422 | 380 (90.0%) | 385 (91.2%) | -1.2 | [-4.0, +1.7] | 363 | 17 | 22 | 20 | 0.522 |
| humaneval | 164 | 132 (80.5%) | 140 (85.4%) | -4.9 | [-10.4, +0.0] | 126 | 6 | 14 | 18 | 0.115 |
| mbpp | 253 | 160 (63.2%) | 160 (63.2%) | +0.0 | [-3.6, +3.6] | 149 | 11 | 11 | 82 | 1.000 |
| **pooled** | 2155 | 1883 (87.4%) | 1898 (88.1%) | -0.7 | [-1.8, +0.3] | 1823 | 60 | 75 | 197 | 0.228 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-4-k1-m2-ledger: q = 7.5% (169 of 2240), MDE = 1.6 points.
- grl-strict: q = 6.2% (140 of 2240), MDE = 1.5 points.
- grl-delta4: q = 7.2% (161 of 2240), MDE = 1.6 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-4-k1-m2-ledger | all paired | 2240 | -0.8 | [-2.0, +0.3] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2154 | -0.9 | [-2.0, +0.2] | no | no | yes |
| grl-strict | all paired | 2240 | +0.2 | [-0.9, +1.2] | yes | yes | yes |
| grl-strict | both completed | 2152 | +0.2 | [-0.8, +1.2] | yes | yes | yes |
| grl-delta4 | all paired | 2240 | -0.4 | [-1.5, +0.7] | no | yes | yes |
| grl-delta4 | both completed | 2155 | -0.7 | [-1.8, +0.3] | no | yes | yes |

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

### grl-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.416 | x1.027 [1.017, 1.038] | x0.967 [0.952, 0.981] | x0.993 [0.975, 1.011] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 8.086 | x1.040 [1.024, 1.057] | x0.953 [0.925, 0.982] | x0.991 [0.963, 1.020] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 6.574 | x1.021 [0.997, 1.047] | x0.935 [0.890, 0.975] | x0.954 [0.910, 0.994] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 5.939 | x1.015 [0.979, 1.058] | x0.969 [0.926, 1.010] | x0.984 [0.921, 1.052] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 6.977 | x1.030 [1.021, 1.039] | x0.959 [0.946, 0.973] | x0.988 [0.973, 1.004] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

### grl-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 7.155 | x1.145 [1.135, 1.156] | x0.845 [0.831, 0.860] | x0.968 [0.951, 0.986] | 2.33 | 3.16 | 0.00483 |
| math500 | 500 | 7.778 | 9.029 | x1.161 [1.143, 1.180] | x0.845 [0.817, 0.875] | x0.981 [0.947, 1.017] | 1.98 | 3.36 | 0.00299 |
| humaneval | 164 | 6.438 | 7.364 | x1.144 [1.117, 1.172] | x0.827 [0.790, 0.864] | x0.946 [0.909, 0.982] | 2.17 | 3.09 | 0.00430 |
| mbpp | 257 | 5.853 | 6.470 | x1.106 [1.061, 1.152] | x0.857 [0.817, 0.897] | x0.948 [0.883, 1.012] | 2.48 | 3.18 | 0.00501 |
| **pooled** | 2240 | 6.773 | 7.775 | x1.148 [1.138, 1.158] | x0.845 [0.832, 0.859] | x0.970 [0.953, 0.987] | 2.18 | 3.23 | 0.00403 |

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

### grl-strict (140: 72 rule only, 68 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 13 | - | correct -> wrong | 479 -> 546 | yes / yes | 0 |
| gsm8k | 37 | - | correct -> wrong | 507 -> 724 | yes / yes | 0 |
| gsm8k | 40 | - | correct -> wrong | 309 -> 321 | yes / yes | 0 |
| gsm8k | 58 | - | correct -> wrong | 352 -> 410 | yes / yes | 0 |
| gsm8k | 122 | - | wrong -> correct | 321 -> 365 | yes / yes | 0 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 272 | yes / yes | 0 |
| gsm8k | 153 | - | correct -> wrong | 536 -> 463 | yes / yes | 0 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 262 | yes / yes | 0 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 247 | yes / yes | 0 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 355 | yes / yes | 0 |
| gsm8k | 297 | - | wrong -> correct | 330 -> 352 | yes / yes | 0 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 484 | yes / yes | 0 |
| gsm8k | 353 | - | wrong -> correct | 335 -> 357 | yes / yes | 0 |
| gsm8k | 357 | - | no-answer -> correct | 2048 -> 399 | no / yes | 0 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 353 | yes / yes | 0 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 406 | no / yes | 0 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 357 | yes / yes | 0 |
| gsm8k | 466 | - | correct -> wrong | 386 -> 390 | yes / yes | 0 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 406 | yes / yes | 0 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 516 | yes / yes | 0 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 216 | yes / yes | 0 |
| gsm8k | 530 | - | correct -> wrong | 347 -> 312 | yes / yes | 0 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 246 | yes / yes | 0 |
| gsm8k | 547 | - | correct -> wrong | 304 -> 403 | yes / yes | 0 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 315 | yes / yes | 0 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 427 | yes / yes | 0 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 437 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 342 | yes / yes | 0 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 336 | yes / yes | 0 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 381 | yes / yes | 0 |
| gsm8k | 672 | - | correct -> wrong | 412 -> 354 | yes / yes | 0 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 397 | yes / yes | 0 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 188 | yes / yes | 0 |
| gsm8k | 734 | - | correct -> wrong | 325 -> 295 | yes / yes | 0 |
| gsm8k | 750 | - | correct -> wrong | 267 -> 228 | yes / yes | 0 |
| gsm8k | 752 | - | wrong -> correct | 217 -> 214 | yes / yes | 0 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 270 | yes / yes | 0 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 385 | yes / yes | 0 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 486 | yes / yes | 0 |
| gsm8k | 827 | - | wrong -> correct | 465 -> 508 | yes / yes | 0 |
| gsm8k | 894 | - | correct -> wrong | 678 -> 1061 | yes / yes | 0 |
| gsm8k | 961 | - | correct -> wrong | 134 -> 221 | yes / yes | 0 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 207 | yes / yes | 0 |
| gsm8k | 969 | - | correct -> wrong | 230 -> 196 | yes / yes | 0 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 289 | yes / yes | 0 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 388 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 407 | yes / yes | 0 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 251 | yes / yes | 0 |
| gsm8k | 1030 | - | correct -> wrong | 1156 -> 698 | yes / yes | 0 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 433 | yes / yes | 0 |
| gsm8k | 1075 | - | correct -> no-answer | 469 -> 2048 | yes / no | 0 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 241 | yes / yes | 0 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 272 | yes / yes | 0 |
| gsm8k | 1166 | - | correct -> no-answer | 988 -> 2048 | yes / no | 0 |
| gsm8k | 1183 | - | wrong -> correct | 369 -> 381 | yes / yes | 0 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 208 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 340 | yes / yes | 0 |
| gsm8k | 1251 | - | wrong -> correct | 357 -> 369 | yes / yes | 0 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 369 | yes / yes | 0 |
| gsm8k | 1279 | - | correct -> wrong | 319 -> 354 | yes / yes | 0 |
| gsm8k | 1282 | - | correct -> wrong | 277 -> 323 | yes / yes | 0 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 235 | yes / yes | 0 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1619 -> 1074 | yes / yes | 0 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 393 | yes / yes | 0 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 1178 | yes / yes | 0 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 1038 | yes / yes | 0 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 407 | yes / yes | 0 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 989 | no / yes | 0 |
| math500 | 88 | test/algebra/892.json | correct -> no-answer | 1242 -> 2048 | yes / no | 0 |
| math500 | 128 | test/algebra/661.json | correct -> wrong | 320 -> 321 | yes / yes | 0 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 791 | yes / yes | 0 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> wrong | 1779 -> 1942 | yes / yes | 0 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 573 | yes / yes | 0 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 734 | no / yes | 0 |
| math500 | 166 | test/prealgebra/1003.json | correct -> no-answer | 1008 -> 2048 | yes / no | 0 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 2048 | no / no | 0 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1305 | no / yes | 0 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 503 | yes / yes | 0 |
| math500 | 220 | test/prealgebra/1961.json | correct -> wrong | 396 -> 378 | yes / yes | 0 |
| math500 | 222 | test/geometry/547.json | wrong -> correct | 590 -> 558 | yes / yes | 0 |
| math500 | 242 | test/algebra/2626.json | correct -> wrong | 504 -> 506 | yes / yes | 0 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 434 | yes / yes | 0 |
| math500 | 274 | test/geometry/686.json | correct -> wrong | 873 -> 819 | yes / yes | 0 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 819 | yes / yes | 0 |
| math500 | 302 | test/prealgebra/465.json | correct -> no-answer | 568 -> 2048 | yes / no | 0 |
| math500 | 317 | test/intermediate_algebra/2152.json | wrong -> correct | 1292 -> 1844 | yes / yes | 0 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 765 | yes / yes | 0 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 402 | no / yes | 0 |
| math500 | 351 | test/precalculus/826.json | correct -> wrong | 833 -> 786 | yes / yes | 0 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 519 | yes / yes | 0 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 633 | yes / yes | 0 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1337 | yes / yes | 0 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 636 | yes / yes | 0 |
| math500 | 382 | test/intermediate_algebra/1111.json | correct -> wrong | 980 -> 764 | yes / yes | 0 |
| math500 | 394 | test/intermediate_algebra/1791.json | wrong -> correct | 1925 -> 1557 | yes / yes | 0 |
| math500 | 408 | test/precalculus/398.json | correct -> no-answer | 2046 -> 2048 | yes / no | 0 |
| math500 | 415 | test/number_theory/769.json | correct -> wrong | 1005 -> 816 | yes / yes | 0 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 0 |
| math500 | 428 | test/intermediate_algebra/121.json | no-answer -> correct | 2048 -> 1497 | no / yes | 0 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1064 | yes / yes | 0 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 0 |
| math500 | 466 | test/precalculus/703.json | no-answer -> correct | 2048 -> 1937 | no / yes | 0 |
| math500 | 489 | test/intermediate_algebra/1365.json | correct -> wrong | 641 -> 1046 | yes / yes | 0 |
| math500 | 491 | test/prealgebra/1128.json | correct -> no-answer | 530 -> 2048 | yes / no | 0 |
| math500 | 493 | test/algebra/2779.json | correct -> no-answer | 1055 -> 2048 | yes / no | 0 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 481 | yes / yes | 0 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 416 | yes / yes | 0 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 518 | yes / yes | 0 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 370 | yes / yes | 0 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 373 | yes / yes | 0 |
| humaneval | 69 | HumanEval/69 | passed -> failed | 364 -> 595 | yes / yes | 0 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 644 | yes / yes | 0 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 379 -> 363 | yes / yes | 0 |
| humaneval | 93 | HumanEval/93 | failed -> passed | 688 -> 814 | yes / yes | 0 |
| humaneval | 96 | HumanEval/96 | passed -> timeout | 525 -> 527 | yes / yes | 0 |
| humaneval | 118 | HumanEval/118 | passed -> failed | 394 -> 468 | yes / yes | 0 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 624 | yes / yes | 0 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 541 | yes / yes | 0 |
| humaneval | 129 | HumanEval/129 | failed -> passed | 742 -> 965 | yes / yes | 0 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 343 | yes / yes | 0 |
| humaneval | 153 | HumanEval/153 | passed -> failed | 397 -> 391 | yes / yes | 0 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 442 -> 570 | yes / yes | 0 |
| mbpp | 3 | 16 | failed -> passed | 319 -> 324 | yes / yes | 0 |
| mbpp | 8 | 56 | passed -> no-code | 755 -> 2048 | yes / no | 0 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 588 | no / yes | 0 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 318 | yes / yes | 0 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 676 | yes / yes | 0 |
| mbpp | 87 | 163 | passed -> failed | 311 -> 315 | yes / yes | 0 |
| mbpp | 110 | 239 | passed -> failed | 929 -> 806 | yes / yes | 0 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 370 | yes / yes | 0 |
| mbpp | 154 | 291 | failed -> passed | 968 -> 863 | yes / yes | 0 |
| mbpp | 157 | 294 | passed -> failed | 380 -> 397 | yes / yes | 0 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 252 | yes / yes | 0 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 274 | yes / yes | 0 |
| mbpp | 177 | 392 | passed -> failed | 497 -> 864 | yes / yes | 0 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 168 | yes / yes | 0 |
| mbpp | 198 | 415 | failed -> passed | 420 -> 354 | yes / yes | 0 |
| mbpp | 206 | 425 | passed -> failed | 334 -> 323 | yes / yes | 0 |
| mbpp | 232 | 452 | failed -> passed | 263 -> 358 | yes / yes | 0 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 225 | yes / yes | 0 |

### grl-delta4 (161: 76 rule only, 85 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 58 | - | correct -> wrong | 352 -> 351 | yes / yes | 11 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 299 | yes / yes | 8 |
| gsm8k | 93 | - | correct -> wrong | 398 -> 447 | yes / yes | 13 |
| gsm8k | 122 | - | wrong -> correct | 321 -> 329 | yes / yes | 10 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 301 | yes / yes | 7 |
| gsm8k | 157 | - | correct -> wrong | 497 -> 467 | yes / yes | 13 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 243 | yes / yes | 7 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 213 | yes / yes | 2 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 578 | yes / yes | 13 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 281 | yes / yes | 9 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 446 | yes / yes | 10 |
| gsm8k | 310 | - | correct -> wrong | 500 -> 492 | yes / yes | 14 |
| gsm8k | 330 | - | wrong -> correct | 336 -> 358 | yes / yes | 10 |
| gsm8k | 371 | - | correct -> wrong | 306 -> 351 | yes / yes | 10 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 348 | yes / yes | 9 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 336 | no / yes | 8 |
| gsm8k | 427 | - | correct -> wrong | 385 -> 420 | yes / yes | 8 |
| gsm8k | 439 | - | correct -> wrong | 522 -> 369 | yes / yes | 10 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 368 | yes / yes | 10 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 444 | yes / yes | 10 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 531 | yes / yes | 16 |
| gsm8k | 529 | - | correct -> wrong | 402 -> 280 | yes / yes | 8 |
| gsm8k | 530 | - | correct -> wrong | 347 -> 328 | yes / yes | 7 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 273 | yes / yes | 9 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 119 | yes / yes | 2 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 264 | yes / yes | 8 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 317 | yes / yes | 6 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 261 | yes / yes | 7 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 412 | yes / yes | 11 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 272 | yes / yes | 9 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 257 | yes / yes | 8 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 456 | yes / yes | 8 |
| gsm8k | 734 | - | correct -> wrong | 325 -> 242 | yes / yes | 7 |
| gsm8k | 754 | - | wrong -> correct | 594 -> 726 | yes / yes | 20 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 236 | yes / yes | 2 |
| gsm8k | 779 | - | correct -> wrong | 352 -> 378 | yes / yes | 8 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 337 | yes / yes | 6 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 432 | yes / yes | 10 |
| gsm8k | 840 | - | wrong -> correct | 389 -> 287 | yes / yes | 6 |
| gsm8k | 852 | - | wrong -> correct | 460 -> 281 | yes / yes | 9 |
| gsm8k | 926 | - | wrong -> correct | 581 -> 572 | yes / yes | 16 |
| gsm8k | 960 | - | correct -> wrong | 556 -> 607 | yes / yes | 18 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 318 | yes / yes | 10 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 320 | yes / yes | 8 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 309 | yes / yes | 8 |
| gsm8k | 1046 | - | wrong -> correct | 372 -> 286 | yes / yes | 7 |
| gsm8k | 1068 | - | correct -> wrong | 277 -> 377 | yes / yes | 11 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 243 | yes / yes | 7 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 277 | yes / yes | 7 |
| gsm8k | 1089 | - | correct -> wrong | 276 -> 348 | yes / yes | 10 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 252 | yes / yes | 8 |
| gsm8k | 1145 | - | correct -> wrong | 454 -> 358 | yes / yes | 10 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 216 | yes / yes | 4 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 364 | yes / yes | 9 |
| gsm8k | 1310 | - | correct -> wrong | 540 -> 473 | yes / yes | 12 |
| gsm8k | 1317 | - | correct -> no-answer | 389 -> 2048 | yes / no | 28 |
| math500 | 10 | test/number_theory/1032.json | correct -> no-answer | 629 -> 2048 | yes / no | 18 |
| math500 | 19 | test/intermediate_algebra/1000.json | correct -> no-answer | 948 -> 2048 | yes / no | 33 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1226 | no / yes | 18 |
| math500 | 26 | test/counting_and_probability/525.json | no-answer -> correct | 2048 -> 1658 | no / yes | 38 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 454 | yes / yes | 11 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 884 | yes / yes | 10 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 828 | yes / yes | 20 |
| math500 | 62 | test/precalculus/675.json | correct -> no-answer | 2048 -> 2048 | no / no | 32 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 1173 | yes / yes | 25 |
| math500 | 68 | test/precalculus/1313.json | no-answer -> correct | 2048 -> 760 | no / yes | 15 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 424 | yes / yes | 12 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 1447 | no / yes | 28 |
| math500 | 88 | test/algebra/892.json | correct -> wrong | 1242 -> 2048 | yes / no | 45 |
| math500 | 115 | test/counting_and_probability/1060.json | correct -> wrong | 499 -> 433 | yes / yes | 13 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 983 -> 2048 | yes / no | 38 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 753 | yes / yes | 20 |
| math500 | 139 | test/intermediate_algebra/1151.json | correct -> no-answer | 882 -> 2048 | yes / no | 23 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 23 |
| math500 | 151 | test/precalculus/986.json | correct -> wrong | 895 -> 798 | yes / yes | 23 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 466 | yes / yes | 11 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 1140 | no / yes | 21 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 1619 | yes / yes | 44 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 1791 | no / yes | 16 |
| math500 | 176 | test/number_theory/598.json | correct -> wrong | 469 -> 847 | yes / yes | 21 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1902 | no / yes | 31 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 439 | yes / yes | 8 |
| math500 | 210 | test/prealgebra/378.json | correct -> wrong | 471 -> 574 | yes / yes | 13 |
| math500 | 214 | test/counting_and_probability/765.json | correct -> wrong | 707 -> 721 | yes / yes | 13 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 2006 | yes / yes | 25 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 179 | yes / yes | 4 |
| math500 | 230 | test/intermediate_algebra/986.json | correct -> wrong | 1113 -> 1305 | yes / yes | 32 |
| math500 | 246 | test/algebra/1787.json | wrong -> correct | 358 -> 365 | yes / yes | 10 |
| math500 | 248 | test/precalculus/920.json | no-answer -> correct | 2048 -> 1702 | no / yes | 28 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 413 | yes / yes | 12 |
| math500 | 267 | test/geometry/226.json | correct -> no-answer | 568 -> 2048 | yes / no | 16 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1198 -> 516 | yes / yes | 15 |
| math500 | 292 | test/intermediate_algebra/90.json | no-answer -> correct | 2048 -> 1938 | no / yes | 11 |
| math500 | 297 | test/number_theory/1172.json | correct -> wrong | 720 -> 767 | yes / yes | 22 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 568 -> 1593 | yes / yes | 43 |
| math500 | 317 | test/intermediate_algebra/2152.json | wrong -> correct | 1292 -> 1272 | yes / yes | 35 |
| math500 | 320 | test/geometry/947.json | correct -> wrong | 1813 -> 1393 | yes / yes | 24 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 740 | yes / yes | 21 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 363 | yes / yes | 9 |
| math500 | 332 | test/intermediate_algebra/190.json | no-answer -> correct | 2048 -> 1015 | no / yes | 19 |
| math500 | 338 | test/number_theory/368.json | correct -> wrong | 262 -> 689 | yes / yes | 15 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 855 | no / yes | 21 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 646 | yes / yes | 13 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 654 | yes / yes | 11 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1181 | yes / yes | 30 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 902 | yes / yes | 21 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 696 | yes / yes | 17 |
| math500 | 408 | test/precalculus/398.json | correct -> wrong | 2046 -> 1875 | yes / yes | 43 |
| math500 | 412 | test/intermediate_algebra/2146.json | no-answer -> correct | 2048 -> 1480 | no / yes | 29 |
| math500 | 415 | test/number_theory/769.json | correct -> wrong | 1005 -> 658 | yes / yes | 10 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 743 | no / yes | 12 |
| math500 | 419 | test/precalculus/145.json | correct -> no-answer | 1682 -> 2048 | yes / no | 11 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1020 | yes / yes | 16 |
| math500 | 444 | test/counting_and_probability/731.json | no-answer -> correct | 2048 -> 1473 | no / yes | 36 |
| math500 | 448 | test/number_theory/1000.json | correct -> wrong | 696 -> 1012 | yes / yes | 16 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 955 | no / yes | 21 |
| math500 | 476 | test/prealgebra/1252.json | correct -> wrong | 397 -> 462 | yes / yes | 8 |
| math500 | 490 | test/intermediate_algebra/1350.json | wrong -> correct | 1420 -> 1370 | yes / yes | 37 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 554 | yes / yes | 13 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 477 | yes / yes | 12 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 506 | yes / yes | 15 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 347 | yes / yes | 5 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 475 | yes / yes | 12 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 372 | yes / yes | 9 |
| humaneval | 69 | HumanEval/69 | passed -> failed | 364 -> 255 | yes / yes | 4 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 392 -> 548 | yes / yes | 16 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 713 -> 496 | yes / yes | 9 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 557 -> 539 | yes / yes | 10 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 638 | yes / yes | 16 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 379 -> 363 | yes / yes | 8 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 519 -> 488 | yes / yes | 11 |
| humaneval | 118 | HumanEval/118 | passed -> failed | 394 -> 390 | yes / yes | 8 |
| humaneval | 121 | HumanEval/121 | passed -> failed | 1616 -> 900 | yes / yes | 22 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 426 | yes / yes | 7 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 748 | yes / yes | 22 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 568 -> 447 | yes / yes | 11 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 448 | yes / yes | 5 |
| humaneval | 153 | HumanEval/153 | passed -> failed | 397 -> 338 | yes / yes | 9 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 442 -> 562 | yes / yes | 9 |
| mbpp | 14 | 63 | failed -> passed | 415 -> 497 | yes / yes | 13 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 334 | yes / yes | 10 |
| mbpp | 39 | 92 | passed -> failed | 374 -> 439 | yes / yes | 12 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 348 | yes / yes | 8 |
| mbpp | 66 | 125 | passed -> failed | 1150 -> 613 | yes / yes | 17 |
| mbpp | 87 | 163 | passed -> failed | 311 -> 297 | yes / yes | 5 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 436 | yes / yes | 9 |
| mbpp | 101 | 228 | failed -> passed | 394 -> 458 | yes / yes | 13 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 329 | yes / yes | 8 |
| mbpp | 139 | 273 | passed -> failed | 238 -> 213 | yes / yes | 4 |
| mbpp | 157 | 294 | passed -> failed | 380 -> 404 | yes / yes | 12 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 256 | yes / yes | 7 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 257 | yes / yes | 7 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 280 | yes / yes | 7 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 164 | yes / yes | 6 |
| mbpp | 193 | 410 | failed -> passed | 440 -> 353 | yes / yes | 11 |
| mbpp | 196 | 413 | passed -> failed | 288 -> 277 | yes / yes | 9 |
| mbpp | 206 | 425 | passed -> failed | 334 -> 495 | yes / yes | 14 |
| mbpp | 230 | 450 | failed -> passed | 326 -> 239 | yes / yes | 8 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 246 | yes / yes | 8 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 254 | yes / yes | 6 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 264 | yes / yes | 6 |
