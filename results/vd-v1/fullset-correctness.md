# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-10-27 12:04 UTC / 2026-10-27 17:34 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-fullset`. Strict arm: `strict`. Rule arms: `delta-2-k1-m2-ledger`, `delta-4-k1-m2-ledger`, `delta-1-k0`.
- Arms in the manifest: strict, delta-2-k1-m2-ledger, delta-4-k1-m2-ledger, delta-1-k0. max_new_tokens (cap): 2048.
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 8960 (8582 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (7.4%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.074/2240) = 1.6 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within 2048 tokens is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of 2048 tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [443] | 164/164 [162] | 257/257 [255] | 2240/2240 [2177] |
| delta-2-k1-m2-ledger | 1319/1319 [1315] | 500/500 [439] | 164/164 [163] | 257/257 [253] | 2240/2240 [2170] |
| delta-4-k1-m2-ledger | 1319/1319 [1315] | 500/500 [447] | 164/164 [164] | 257/257 [257] | 2240/2240 [2183] |
| delta-1-k0 | 1319/1319 [1316] | 500/500 [443] | 164/164 [161] | 257/257 [255] | 2240/2240 [2175] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| delta-2-k1-m2-ledger | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| delta-2-k1-m2-ledger | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| delta-2-k1-m2-ledger | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| delta-2-k1-m2-ledger | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| delta-1-k0 | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| delta-1-k0 | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| delta-1-k0 | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| delta-1-k0 | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-2-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1314 |
| delta-2-k1-m2-ledger | math500 | 500 | 0 | 0 | 424 |
| delta-2-k1-m2-ledger | humaneval | 164 | 0 | 0 | 162 |
| delta-2-k1-m2-ledger | mbpp | 257 | 0 | 0 | 251 |
| delta-2-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2151 |
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1314 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 431 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 162 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 255 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2162 |
| delta-1-k0 | gsm8k | 1319 | 0 | 0 | 1314 |
| delta-1-k0 | math500 | 500 | 0 | 0 | 429 |
| delta-1-k0 | humaneval | 164 | 0 | 0 | 161 |
| delta-1-k0 | mbpp | 257 | 0 | 0 | 254 |
| delta-1-k0 | **pooled** | 2240 | 0 | 0 | 2158 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1208/1319 (91.6%) | 407/500 (81.4%) | 142/164 (86.6%) | 163/257 (63.4%) | 1920/2240 (85.7%) |
| delta-2-k1-m2-ledger | 1210/1319 (91.7%) | 397/500 (79.4%) | 134/164 (81.7%) | 160/257 (62.3%) | 1901/2240 (84.9%) |
| delta-4-k1-m2-ledger | 1206/1319 (91.4%) | 403/500 (80.6%) | 140/164 (85.4%) | 161/257 (62.6%) | 1910/2240 (85.3%) |
| delta-1-k0 | 1212/1319 (91.9%) | 399/500 (79.8%) | 134/164 (81.7%) | 162/257 (63.0%) | 1907/2240 (85.1%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1208, no-answer: 2, unparsed: 2, wrong: 107 |
| strict | math500 | correct: 407, no-answer: 55, wrong: 38 |
| strict | humaneval | failed: 21, passed: 142, syntax-error: 1 |
| strict | mbpp | failed: 92, no-code: 1, passed: 163, syntax-error: 1 |
| delta-2-k1-m2-ledger | gsm8k | correct: 1210, no-answer: 3, unparsed: 2, wrong: 104 |
| delta-2-k1-m2-ledger | math500 | correct: 397, no-answer: 60, wrong: 43 |
| delta-2-k1-m2-ledger | humaneval | failed: 30, passed: 134 |
| delta-2-k1-m2-ledger | mbpp | failed: 95, no-code: 2, passed: 160 |
| delta-4-k1-m2-ledger | gsm8k | correct: 1206, no-answer: 4, unparsed: 3, wrong: 106 |
| delta-4-k1-m2-ledger | math500 | correct: 403, no-answer: 52, wrong: 45 |
| delta-4-k1-m2-ledger | humaneval | failed: 24, passed: 140 |
| delta-4-k1-m2-ledger | mbpp | failed: 96, passed: 161 |
| delta-1-k0 | gsm8k | correct: 1212, no-answer: 3, unparsed: 2, wrong: 102 |
| delta-1-k0 | math500 | correct: 399, no-answer: 55, wrong: 46 |
| delta-1-k0 | humaneval | failed: 28, passed: 134, syntax-error: 2 |
| delta-1-k0 | mbpp | failed: 92, no-code: 1, passed: 162, syntax-error: 1, timeout: 1 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

### delta-2-k1-m2-ledger: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1210 (91.7%) | 1208 (91.6%) | +0.2 | [-0.9, +1.2] | 1182 | 28 | 26 | 83 | 0.892 |
| math500 | 500 | 397 (79.4%) | 407 (81.4%) | -2.0 | [-4.6, +0.4] | 382 | 15 | 25 | 78 | 0.154 |
| humaneval | 164 | 134 (81.7%) | 142 (86.6%) | -4.9 | [-10.4, +0.0] | 129 | 5 | 13 | 17 | 0.096 |
| mbpp | 257 | 160 (62.3%) | 163 (63.4%) | -1.2 | [-4.3, +1.9] | 153 | 7 | 10 | 87 | 0.629 |
| **pooled** | 2240 | 1901 (84.9%) | 1920 (85.7%) | -0.8 | [-1.8, +0.1] | 1846 | 55 | 74 | 265 | 0.113 |

### delta-2-k1-m2-ledger: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1314 | 1209 (92.0%) | 1208 (91.9%) | +0.1 | [-1.0, +1.1] | 1182 | 27 | 26 | 79 | 1.000 |
| math500 | 424 | 389 (91.7%) | 394 (92.9%) | -1.2 | [-3.3, +0.9] | 380 | 9 | 14 | 21 | 0.405 |
| humaneval | 162 | 133 (82.1%) | 141 (87.0%) | -4.9 | [-10.5, +0.0] | 128 | 5 | 13 | 16 | 0.096 |
| mbpp | 251 | 159 (63.3%) | 161 (64.1%) | -0.8 | [-4.0, +2.4] | 152 | 7 | 9 | 83 | 0.804 |
| **pooled** | 2151 | 1890 (87.9%) | 1904 (88.5%) | -0.7 | [-1.6, +0.3] | 1842 | 48 | 62 | 199 | 0.215 |

### delta-4-k1-m2-ledger: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1206 (91.4%) | 1208 (91.6%) | -0.2 | [-1.4, +1.1] | 1171 | 35 | 37 | 76 | 0.906 |
| math500 | 500 | 403 (80.6%) | 407 (81.4%) | -0.8 | [-3.6, +2.0] | 378 | 25 | 29 | 68 | 0.683 |
| humaneval | 164 | 140 (85.4%) | 142 (86.6%) | -1.2 | [-6.1, +3.7] | 133 | 7 | 9 | 15 | 0.804 |
| mbpp | 257 | 161 (62.6%) | 163 (63.4%) | -0.8 | [-4.7, +3.1] | 150 | 11 | 13 | 83 | 0.839 |
| **pooled** | 2240 | 1910 (85.3%) | 1920 (85.7%) | -0.4 | [-1.6, +0.7] | 1832 | 78 | 88 | 242 | 0.485 |

### delta-4-k1-m2-ledger: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1314 | 1206 (91.8%) | 1206 (91.8%) | +0.0 | [-1.2, +1.2] | 1171 | 35 | 35 | 73 | 1.000 |
| math500 | 431 | 393 (91.2%) | 398 (92.3%) | -1.2 | [-3.9, +1.6] | 378 | 15 | 20 | 18 | 0.500 |
| humaneval | 162 | 139 (85.8%) | 141 (87.0%) | -1.2 | [-6.2, +3.7] | 132 | 7 | 9 | 14 | 0.804 |
| mbpp | 255 | 161 (63.1%) | 163 (63.9%) | -0.8 | [-4.7, +3.1] | 150 | 11 | 13 | 81 | 0.839 |
| **pooled** | 2162 | 1899 (87.8%) | 1908 (88.3%) | -0.4 | [-1.5, +0.6] | 1831 | 68 | 77 | 186 | 0.507 |

### delta-1-k0: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1212 (91.9%) | 1208 (91.6%) | +0.3 | [-0.8, +1.4] | 1181 | 31 | 27 | 80 | 0.694 |
| math500 | 500 | 399 (79.8%) | 407 (81.4%) | -1.6 | [-4.2, +1.0] | 380 | 19 | 27 | 74 | 0.302 |
| humaneval | 164 | 134 (81.7%) | 142 (86.6%) | -4.9 | [-8.5, -1.2] | 133 | 1 | 9 | 21 | 0.021 |
| mbpp | 257 | 162 (63.0%) | 163 (63.4%) | -0.4 | [-3.5, +2.7] | 155 | 7 | 8 | 87 | 1.000 |
| **pooled** | 2240 | 1907 (85.1%) | 1920 (85.7%) | -0.6 | [-1.6, +0.4] | 1849 | 58 | 71 | 262 | 0.291 |

### delta-1-k0: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1314 | 1211 (92.2%) | 1206 (91.8%) | +0.4 | [-0.8, +1.5] | 1181 | 30 | 25 | 78 | 0.590 |
| math500 | 429 | 389 (90.7%) | 398 (92.8%) | -2.1 | [-4.4, +0.5] | 379 | 10 | 19 | 21 | 0.136 |
| humaneval | 161 | 133 (82.6%) | 140 (87.0%) | -4.3 | [-8.1, -1.2] | 132 | 1 | 8 | 20 | 0.039 |
| mbpp | 254 | 161 (63.4%) | 162 (63.8%) | -0.4 | [-3.5, +2.8] | 154 | 7 | 8 | 85 | 1.000 |
| **pooled** | 2158 | 1894 (87.8%) | 1906 (88.3%) | -0.6 | [-1.5, +0.4] | 1846 | 48 | 60 | 204 | 0.290 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-2-k1-m2-ledger: q = 5.8% (129 of 2240), MDE = 1.4 points.
- delta-4-k1-m2-ledger: q = 7.4% (166 of 2240), MDE = 1.6 points.
- delta-1-k0: q = 5.8% (129 of 2240), MDE = 1.4 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-2-k1-m2-ledger | all paired | 2240 | -0.8 | [-1.8, +0.1] | no | yes | yes |
| delta-2-k1-m2-ledger | both completed | 2151 | -0.7 | [-1.6, +0.3] | no | yes | yes |
| delta-4-k1-m2-ledger | all paired | 2240 | -0.4 | [-1.6, +0.7] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2162 | -0.4 | [-1.5, +0.6] | no | yes | yes |
| delta-1-k0 | all paired | 2240 | -0.6 | [-1.6, +0.4] | no | yes | yes |
| delta-1-k0 | both completed | 2158 | -0.6 | [-1.5, +0.4] | no | yes | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### delta-2-k1-m2-ledger

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 6.915 | x1.104 [1.095, 1.114] | x0.897 [0.886, 0.909] | x0.990 [0.977, 1.005] | 1.93 | 3.22 | 0.00195 |
| math500 | 500 | 7.850 | 8.847 | x1.127 [1.111, 1.144] | x0.882 [0.856, 0.908] | x0.993 [0.963, 1.023] | 1.83 | 3.47 | 0.00134 |
| humaneval | 164 | 6.558 | 7.188 | x1.096 [1.059, 1.129] | x0.870 [0.838, 0.902] | x0.953 [0.914, 0.988] | 1.84 | 3.12 | 0.00177 |
| mbpp | 257 | 5.864 | 6.529 | x1.113 [1.061, 1.169] | x0.905 [0.861, 0.950] | x1.008 [0.927, 1.094] | 1.87 | 3.16 | 0.00181 |
| **pooled** | 2240 | 6.818 | 7.585 | x1.113 [1.103, 1.122] | x0.890 [0.878, 0.902] | x0.990 [0.975, 1.006] | 1.88 | 3.31 | 0.00167 |

Strict admissions on these prompts: 0 (expected 0).

### delta-4-k1-m2-ledger

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.059 | x1.127 [1.117, 1.137] | x0.876 [0.863, 0.891] | x0.987 [0.972, 1.005] | 2.34 | 3.14 | 0.00458 |
| math500 | 500 | 7.850 | 8.914 | x1.136 [1.119, 1.153] | x0.865 [0.842, 0.890] | x0.983 [0.956, 1.009] | 2.06 | 3.40 | 0.00265 |
| humaneval | 164 | 6.558 | 7.429 | x1.133 [1.102, 1.164] | x0.840 [0.792, 0.882] | x0.951 [0.893, 1.001] | 2.27 | 3.08 | 0.00437 |
| mbpp | 257 | 5.864 | 6.433 | x1.097 [1.059, 1.131] | x0.841 [0.804, 0.879] | x0.923 [0.865, 0.975] | 2.49 | 3.08 | 0.00504 |
| **pooled** | 2240 | 6.818 | 7.693 | x1.128 [1.119, 1.137] | x0.866 [0.854, 0.878] | x0.977 [0.962, 0.991] | 2.23 | 3.23 | 0.00380 |

Strict admissions on these prompts: 0 (expected 0).

### delta-1-k0

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 6.873 | x1.097 [1.088, 1.107] | x0.916 [0.902, 0.930] | x1.005 [0.987, 1.024] | 2.52 | 1.88 | 0.00096 |
| math500 | 500 | 7.850 | 8.944 | x1.139 [1.122, 1.157] | x0.875 [0.849, 0.902] | x0.998 [0.969, 1.027] | 2.71 | 1.92 | 0.00080 |
| humaneval | 164 | 6.558 | 7.253 | x1.106 [1.079, 1.134] | x0.923 [0.876, 0.976] | x1.020 [0.971, 1.084] | 2.59 | 1.63 | 0.00094 |
| mbpp | 257 | 5.864 | 6.437 | x1.098 [1.064, 1.134] | x0.912 [0.876, 0.950] | x1.001 [0.946, 1.059] | 2.47 | 1.77 | 0.00090 |
| **pooled** | 2240 | 6.818 | 7.583 | x1.112 [1.104, 1.121] | x0.901 [0.889, 0.915] | x1.003 [0.987, 1.019] | 2.60 | 1.87 | 0.00089 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

| arm | earlier run | gsm8k | math500 | humaneval | mbpp |
|---|---|---:|---:|---:|---:|
| strict | dflash-baseline-praj | 32/32 (32) | 32/32 (32) | 32/32 (32) | 32/32 (32) |
| delta-2-k1-m2-ledger | dflash-vd-v1-delta-2-k1-m2-ledger | 32/32 (32) | 32/32 (32) | 32/32 (32) | 32/32 (32) |
| delta-4-k1-m2-ledger | dflash-vd-v1-delta-4-k1-m2-ledger | 32/32 (32) | 32/32 (32) | 32/32 (32) | 32/32 (32) |
| delta-1-k0 | dflash-vd-v1-delta-1-k0 | 32/32 (32) | 32/32 (32) | 32/32 (32) | 32/32 (32) |

First mismatches (arm, set, index, hash prefix, first differing token, tokens earlier -> full set): none.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

### delta-2-k1-m2-ledger (129: 55 rule only, 74 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 234 | yes / yes | 6 |
| gsm8k | 70 | - | correct -> wrong | 347 -> 274 | yes / yes | 8 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 310 | yes / yes | 7 |
| gsm8k | 86 | - | correct -> wrong | 344 -> 368 | yes / yes | 11 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 529 | yes / yes | 15 |
| gsm8k | 93 | - | correct -> wrong | 398 -> 437 | yes / yes | 11 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 309 | yes / yes | 7 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 295 | yes / yes | 7 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 491 | yes / yes | 11 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 317 | yes / yes | 7 |
| gsm8k | 330 | - | wrong -> correct | 388 -> 360 | yes / yes | 10 |
| gsm8k | 394 | - | correct -> wrong | 302 -> 329 | yes / yes | 9 |
| gsm8k | 408 | - | correct -> wrong | 300 -> 317 | yes / yes | 3 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 399 | yes / yes | 8 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 381 | yes / yes | 9 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 423 | yes / yes | 13 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 116 | yes / yes | 1 |
| gsm8k | 563 | - | wrong -> correct | 264 -> 247 | yes / yes | 7 |
| gsm8k | 576 | - | wrong -> correct | 325 -> 359 | yes / yes | 6 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 403 | yes / yes | 8 |
| gsm8k | 611 | - | correct -> wrong | 425 -> 406 | yes / yes | 11 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 172 | yes / yes | 3 |
| gsm8k | 699 | - | correct -> wrong | 191 -> 223 | yes / yes | 6 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 341 | yes / yes | 6 |
| gsm8k | 821 | - | wrong -> correct | 343 -> 336 | yes / yes | 6 |
| gsm8k | 827 | - | wrong -> correct | 565 -> 408 | yes / yes | 6 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 360 | yes / yes | 8 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 251 | yes / yes | 2 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 636 | yes / yes | 16 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 240 | yes / yes | 5 |
| gsm8k | 969 | - | correct -> wrong | 232 -> 240 | yes / yes | 5 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 334 | yes / yes | 7 |
| gsm8k | 982 | - | correct -> wrong | 379 -> 466 | yes / yes | 13 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 344 | yes / yes | 7 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 446 | yes / yes | 10 |
| gsm8k | 1006 | - | correct -> wrong | 309 -> 306 | yes / yes | 5 |
| gsm8k | 1030 | - | no-answer -> correct | 2048 -> 1443 | no / yes | 38 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 280 | yes / yes | 6 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 556 | yes / yes | 16 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 258 | yes / yes | 7 |
| gsm8k | 1089 | - | correct -> wrong | 247 -> 293 | yes / yes | 10 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 441 | yes / yes | 12 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 309 | yes / yes | 6 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 407 | yes / yes | 10 |
| gsm8k | 1183 | - | correct -> wrong | 433 -> 442 | yes / yes | 11 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 949 | yes / yes | 27 |
| gsm8k | 1190 | - | wrong -> correct | 532 -> 546 | yes / yes | 14 |
| gsm8k | 1201 | - | wrong -> correct | 370 -> 660 | yes / yes | 20 |
| gsm8k | 1230 | - | correct -> wrong | 300 -> 261 | yes / yes | 3 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 320 | yes / yes | 9 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 312 | yes / yes | 8 |
| gsm8k | 1247 | - | correct -> wrong | 241 -> 258 | yes / yes | 4 |
| gsm8k | 1288 | - | correct -> wrong | 415 -> 355 | yes / yes | 7 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 246 | yes / yes | 5 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 1038 | yes / yes | 11 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1105 -> 884 | yes / yes | 9 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 1092 | yes / yes | 20 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 451 | no / yes | 9 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 391 | yes / yes | 8 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 456 -> 380 | yes / yes | 7 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 858 -> 2048 | yes / no | 56 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 544 | no / yes | 16 |
| math500 | 145 | test/intermediate_algebra/1408.json | no-answer -> correct | 2048 -> 1711 | no / yes | 43 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> no-answer | 1447 -> 2048 | yes / no | 34 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 36 |
| math500 | 163 | test/algebra/2517.json | correct -> no-answer | 1757 -> 2048 | yes / no | 27 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1355 -> 665 | yes / yes | 11 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1396 | yes / yes | 34 |
| math500 | 222 | test/geometry/547.json | correct -> wrong | 500 -> 432 | yes / yes | 8 |
| math500 | 223 | test/number_theory/183.json | correct -> wrong | 558 -> 754 | yes / yes | 18 |
| math500 | 239 | test/geometry/229.json | wrong -> correct | 2033 -> 1833 | yes / yes | 47 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 451 | yes / yes | 8 |
| math500 | 267 | test/geometry/226.json | correct -> no-answer | 460 -> 2048 | yes / no | 28 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1098 -> 484 | yes / yes | 11 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 716 -> 836 | yes / yes | 18 |
| math500 | 302 | test/prealgebra/465.json | correct -> no-answer | 545 -> 2048 | yes / no | 19 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 1252 | yes / yes | 21 |
| math500 | 332 | test/intermediate_algebra/190.json | correct -> no-answer | 1517 -> 2048 | yes / no | 41 |
| math500 | 338 | test/number_theory/368.json | correct -> wrong | 262 -> 584 | yes / yes | 10 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 292 | yes / yes | 9 |
| math500 | 358 | test/intermediate_algebra/860.json | correct -> wrong | 574 -> 589 | yes / yes | 8 |
| math500 | 365 | test/number_theory/820.json | correct -> no-answer | 1451 -> 2048 | yes / no | 19 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 625 | yes / yes | 15 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 723 -> 504 | yes / yes | 14 |
| math500 | 409 | test/intermediate_algebra/1797.json | correct -> wrong | 1395 -> 1445 | yes / yes | 33 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 1000 | no / yes | 14 |
| math500 | 428 | test/intermediate_algebra/121.json | correct -> no-answer | 1925 -> 2048 | yes / no | 32 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 41 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 1192 | no / yes | 27 |
| math500 | 474 | test/intermediate_algebra/752.json | correct -> wrong | 609 -> 707 | yes / yes | 6 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1444 -> 2048 | yes / no | 23 |
| math500 | 491 | test/prealgebra/1128.json | wrong -> correct | 426 -> 475 | yes / yes | 13 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 1057 | no / yes | 14 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 760 | yes / yes | 12 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 435 | yes / yes | 10 |
| humaneval | 59 | HumanEval/59 | passed -> failed | 432 -> 379 | yes / yes | 8 |
| humaneval | 64 | HumanEval/64 | failed -> passed | 491 -> 484 | yes / yes | 7 |
| humaneval | 70 | HumanEval/70 | passed -> failed | 363 -> 510 | yes / yes | 12 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 453 | yes / yes | 13 |
| humaneval | 77 | HumanEval/77 | failed -> passed | 354 -> 437 | yes / yes | 7 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 552 | yes / yes | 8 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 651 | yes / yes | 16 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 699 | yes / yes | 18 |
| humaneval | 90 | HumanEval/90 | passed -> failed | 271 -> 312 | yes / yes | 6 |
| humaneval | 93 | HumanEval/93 | passed -> failed | 670 -> 444 | yes / yes | 13 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 567 -> 455 | yes / yes | 12 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 667 | yes / yes | 7 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 434 | yes / yes | 12 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 643 | yes / yes | 9 |
| humaneval | 127 | HumanEval/127 | failed -> passed | 523 -> 545 | yes / yes | 7 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 782 | yes / yes | 18 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 568 | yes / yes | 6 |
| mbpp | 8 | 56 | passed -> no-code | 782 -> 2048 | yes / no | 6 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 493 | yes / yes | 14 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 352 | yes / yes | 10 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 244 | yes / yes | 5 |
| mbpp | 55 | 109 | passed -> failed | 478 -> 690 | yes / yes | 17 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 330 | yes / yes | 7 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 469 | yes / yes | 13 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 274 | yes / yes | 5 |
| mbpp | 156 | 293 | passed -> failed | 448 -> 551 | yes / yes | 13 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 359 | yes / yes | 8 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 255 | yes / yes | 7 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 174 | yes / yes | 3 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 473 | yes / yes | 15 |
| mbpp | 215 | 434 | failed -> passed | 257 -> 217 | yes / yes | 7 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 250 | yes / yes | 5 |
| mbpp | 239 | 459 | passed -> failed | 257 -> 435 | yes / yes | 10 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 230 | yes / yes | 3 |

### delta-4-k1-m2-ledger (166: 78 rule only, 88 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 12 | - | wrong -> correct | 387 -> 706 | yes / yes | 20 |
| gsm8k | 16 | - | wrong -> correct | 237 -> 234 | yes / yes | 6 |
| gsm8k | 37 | - | correct -> wrong | 562 -> 258 | yes / yes | 8 |
| gsm8k | 54 | - | correct -> wrong | 522 -> 471 | yes / yes | 13 |
| gsm8k | 58 | - | correct -> wrong | 352 -> 425 | yes / yes | 13 |
| gsm8k | 70 | - | correct -> wrong | 347 -> 270 | yes / yes | 8 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 310 | yes / yes | 7 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 579 | yes / yes | 17 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 311 | yes / yes | 9 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 290 | yes / yes | 7 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 434 | yes / yes | 13 |
| gsm8k | 159 | - | correct -> wrong | 217 -> 581 | yes / yes | 15 |
| gsm8k | 162 | - | wrong -> correct | 446 -> 315 | yes / yes | 8 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 624 | yes / yes | 15 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 307 | yes / yes | 10 |
| gsm8k | 307 | - | correct -> wrong | 371 -> 367 | yes / yes | 8 |
| gsm8k | 330 | - | wrong -> correct | 388 -> 360 | yes / yes | 10 |
| gsm8k | 357 | - | correct -> wrong | 385 -> 355 | yes / yes | 11 |
| gsm8k | 394 | - | correct -> wrong | 302 -> 442 | yes / yes | 11 |
| gsm8k | 403 | - | wrong -> correct | 492 -> 337 | yes / yes | 10 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 374 | yes / yes | 9 |
| gsm8k | 439 | - | correct -> wrong | 485 -> 525 | yes / yes | 16 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 397 | yes / yes | 10 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 483 | yes / yes | 12 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 210 | yes / yes | 6 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 257 | yes / yes | 4 |
| gsm8k | 527 | - | correct -> wrong | 416 -> 423 | yes / yes | 11 |
| gsm8k | 530 | - | wrong -> correct | 385 -> 288 | yes / yes | 8 |
| gsm8k | 539 | - | correct -> wrong | 255 -> 298 | yes / yes | 8 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 117 | yes / yes | 4 |
| gsm8k | 563 | - | wrong -> correct | 264 -> 274 | yes / yes | 8 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 380 | yes / yes | 9 |
| gsm8k | 607 | - | wrong -> correct | 339 -> 347 | yes / yes | 11 |
| gsm8k | 611 | - | correct -> no-answer | 425 -> 2048 | yes / no | 19 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 172 | yes / yes | 3 |
| gsm8k | 699 | - | correct -> wrong | 191 -> 247 | yes / yes | 7 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 392 | yes / yes | 8 |
| gsm8k | 779 | - | correct -> wrong | 358 -> 377 | yes / yes | 9 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 311 | yes / yes | 7 |
| gsm8k | 798 | - | wrong -> correct | 483 -> 976 | yes / yes | 25 |
| gsm8k | 821 | - | wrong -> correct | 343 -> 321 | yes / yes | 7 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 360 | yes / yes | 8 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 227 | yes / yes | 4 |
| gsm8k | 846 | - | correct -> wrong | 271 -> 205 | yes / yes | 7 |
| gsm8k | 858 | - | correct -> wrong | 275 -> 427 | yes / yes | 11 |
| gsm8k | 938 | - | correct -> wrong | 347 -> 351 | yes / yes | 7 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 683 | yes / yes | 17 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 227 | yes / yes | 6 |
| gsm8k | 969 | - | correct -> wrong | 232 -> 240 | yes / yes | 5 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 329 | yes / yes | 8 |
| gsm8k | 982 | - | correct -> wrong | 379 -> 356 | yes / yes | 5 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 342 | yes / yes | 9 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 397 | yes / yes | 8 |
| gsm8k | 991 | - | correct -> no-answer | 774 -> 2048 | yes / no | 58 |
| gsm8k | 1006 | - | correct -> wrong | 309 -> 306 | yes / yes | 5 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 399 | yes / yes | 12 |
| gsm8k | 1028 | - | wrong -> correct | 280 -> 252 | yes / yes | 6 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 283 | yes / yes | 8 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 420 | yes / yes | 11 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 258 | yes / yes | 7 |
| gsm8k | 1089 | - | correct -> wrong | 247 -> 323 | yes / yes | 8 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 460 | yes / yes | 13 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 297 | yes / yes | 9 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 409 | yes / yes | 12 |
| gsm8k | 1183 | - | correct -> wrong | 433 -> 488 | yes / yes | 14 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 1225 | yes / yes | 32 |
| gsm8k | 1190 | - | wrong -> correct | 532 -> 517 | yes / yes | 15 |
| gsm8k | 1199 | - | correct -> unparsed | 260 -> 315 | yes / yes | 8 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 343 | yes / yes | 10 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 325 | yes / yes | 10 |
| gsm8k | 1251 | - | wrong -> correct | 356 -> 379 | yes / yes | 12 |
| gsm8k | 1288 | - | correct -> wrong | 415 -> 417 | yes / yes | 11 |
| math500 | 18 | test/geometry/434.json | wrong -> correct | 815 -> 1599 | yes / yes | 45 |
| math500 | 19 | test/intermediate_algebra/1000.json | correct -> no-answer | 1336 -> 2048 | yes / no | 32 |
| math500 | 26 | test/counting_and_probability/525.json | wrong -> correct | 1246 -> 741 | yes / yes | 17 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 822 | yes / yes | 19 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 1049 | yes / yes | 18 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 479 | no / yes | 9 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 594 | yes / yes | 16 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 456 -> 460 | yes / yes | 11 |
| math500 | 82 | test/algebra/2700.json | correct -> wrong | 1122 -> 1589 | yes / yes | 44 |
| math500 | 88 | test/algebra/892.json | correct -> wrong | 1247 -> 1489 | yes / yes | 42 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 225 | yes / yes | 5 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 619 | yes / yes | 11 |
| math500 | 101 | test/intermediate_algebra/582.json | no-answer -> correct | 2048 -> 1768 | no / yes | 43 |
| math500 | 104 | test/intermediate_algebra/362.json | no-answer -> correct | 2048 -> 1818 | no / yes | 49 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 471 | no / yes | 13 |
| math500 | 128 | test/algebra/661.json | correct -> wrong | 469 -> 300 | yes / yes | 8 |
| math500 | 134 | test/intermediate_algebra/1126.json | correct -> wrong | 976 -> 879 | yes / yes | 18 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1914 | no / yes | 54 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> no-answer | 1447 -> 2048 | yes / no | 58 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 58 |
| math500 | 156 | test/precalculus/117.json | no-answer -> correct | 2048 -> 1881 | no / yes | 34 |
| math500 | 164 | test/precalculus/697.json | wrong -> correct | 530 -> 766 | yes / yes | 18 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1217 -> 1709 | yes / yes | 47 |
| math500 | 170 | test/algebra/297.json | correct -> no-answer | 1993 -> 2048 | yes / no | 20 |
| math500 | 176 | test/number_theory/598.json | correct -> wrong | 469 -> 532 | yes / yes | 14 |
| math500 | 180 | test/prealgebra/1908.json | correct -> wrong | 557 -> 314 | yes / yes | 10 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1106 | yes / yes | 32 |
| math500 | 222 | test/geometry/547.json | correct -> wrong | 500 -> 941 | yes / yes | 25 |
| math500 | 246 | test/algebra/1787.json | wrong -> correct | 380 -> 358 | yes / yes | 9 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 430 | yes / yes | 11 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1283 | yes / yes | 19 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 716 -> 1064 | yes / yes | 31 |
| math500 | 317 | test/intermediate_algebra/2152.json | correct -> wrong | 1837 -> 1981 | yes / yes | 50 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 781 | yes / yes | 15 |
| math500 | 323 | test/counting_and_probability/870.json | correct -> wrong | 2048 -> 1027 | no / yes | 26 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1022 -> 349 | yes / yes | 9 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1418 -> 2048 | yes / no | 30 |
| math500 | 332 | test/intermediate_algebra/190.json | correct -> no-answer | 1517 -> 2048 | yes / no | 45 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 292 | yes / yes | 9 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 312 | yes / yes | 8 |
| math500 | 372 | test/geometry/846.json | wrong -> correct | 910 -> 856 | yes / yes | 23 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 746 | yes / yes | 17 |
| math500 | 391 | test/algebra/2277.json | correct -> wrong | 433 -> 1322 | yes / yes | 22 |
| math500 | 394 | test/intermediate_algebra/1791.json | no-answer -> correct | 2048 -> 1390 | no / yes | 29 |
| math500 | 412 | test/intermediate_algebra/2146.json | correct -> wrong | 1418 -> 2036 | yes / yes | 55 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 713 | no / yes | 11 |
| math500 | 428 | test/intermediate_algebra/121.json | correct -> no-answer | 1925 -> 2048 | yes / no | 31 |
| math500 | 461 | test/algebra/824.json | correct -> wrong | 530 -> 579 | yes / yes | 14 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 36 |
| math500 | 475 | test/counting_and_probability/1003.json | no-answer -> correct | 2048 -> 1995 | no / yes | 42 |
| math500 | 483 | test/precalculus/1082.json | correct -> wrong | 1208 -> 1044 | yes / yes | 19 |
| math500 | 490 | test/intermediate_algebra/1350.json | no-answer -> correct | 2048 -> 1623 | no / yes | 37 |
| math500 | 491 | test/prealgebra/1128.json | wrong -> correct | 426 -> 592 | yes / yes | 17 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1057 | yes / yes | 25 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 392 | yes / yes | 11 |
| humaneval | 64 | HumanEval/64 | failed -> passed | 491 -> 526 | yes / yes | 7 |
| humaneval | 67 | HumanEval/67 | failed -> passed | 469 -> 360 | yes / yes | 9 |
| humaneval | 70 | HumanEval/70 | passed -> failed | 363 -> 466 | yes / yes | 13 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 467 | yes / yes | 14 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 688 | yes / yes | 16 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 581 | yes / yes | 16 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 464 | yes / yes | 10 |
| humaneval | 108 | HumanEval/108 | failed -> passed | 540 -> 403 | yes / yes | 12 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 668 | yes / yes | 7 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 536 | yes / yes | 9 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 526 | yes / yes | 12 |
| humaneval | 127 | HumanEval/127 | failed -> passed | 523 -> 585 | yes / yes | 12 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 831 | yes / yes | 17 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 514 | yes / yes | 15 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 580 | yes / yes | 12 |
| mbpp | 0 | 11 | failed -> passed | 408 -> 257 | yes / yes | 8 |
| mbpp | 7 | 20 | failed -> passed | 322 -> 409 | yes / yes | 11 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 497 | yes / yes | 15 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 193 | yes / yes | 7 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 328 | yes / yes | 9 |
| mbpp | 44 | 97 | passed -> failed | 257 -> 251 | yes / yes | 5 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 638 | yes / yes | 18 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 244 | yes / yes | 5 |
| mbpp | 55 | 109 | passed -> failed | 478 -> 685 | yes / yes | 17 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 347 | yes / yes | 6 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 443 | yes / yes | 12 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 330 | yes / yes | 8 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 279 | yes / yes | 8 |
| mbpp | 101 | 228 | failed -> passed | 556 -> 352 | yes / yes | 11 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 363 | yes / yes | 10 |
| mbpp | 156 | 293 | passed -> failed | 448 -> 577 | yes / yes | 14 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 295 | yes / yes | 10 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 281 | yes / yes | 9 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 167 | yes / yes | 6 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 520 | yes / yes | 15 |
| mbpp | 207 | 426 | passed -> failed | 207 -> 214 | yes / yes | 4 |
| mbpp | 215 | 434 | failed -> passed | 257 -> 223 | yes / yes | 6 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 251 | yes / yes | 6 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 248 | yes / yes | 4 |

### delta-1-k0 (129: 58 rule only, 71 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 237 | yes / yes | 8 |
| gsm8k | 37 | - | correct -> wrong | 562 -> 406 | yes / yes | 15 |
| gsm8k | 60 | - | correct -> wrong | 325 -> 341 | yes / yes | 14 |
| gsm8k | 70 | - | correct -> wrong | 347 -> 278 | yes / yes | 8 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 484 | yes / yes | 28 |
| gsm8k | 93 | - | correct -> wrong | 398 -> 549 | yes / yes | 26 |
| gsm8k | 102 | - | correct -> wrong | 251 -> 241 | yes / yes | 17 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 323 | yes / yes | 8 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 269 | yes / yes | 5 |
| gsm8k | 154 | - | correct -> wrong | 302 -> 285 | yes / yes | 13 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 457 | yes / yes | 15 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 286 | yes / yes | 9 |
| gsm8k | 236 | - | correct -> no-answer | 464 -> 2048 | yes / no | 33 |
| gsm8k | 306 | - | wrong -> correct | 325 -> 298 | yes / yes | 9 |
| gsm8k | 373 | - | correct -> wrong | 228 -> 239 | yes / yes | 8 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 464 | yes / yes | 9 |
| gsm8k | 427 | - | wrong -> correct | 500 -> 376 | yes / yes | 11 |
| gsm8k | 428 | - | wrong -> correct | 466 -> 438 | yes / yes | 23 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 385 | yes / yes | 7 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 488 | yes / yes | 26 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 219 | yes / yes | 6 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 303 | yes / yes | 6 |
| gsm8k | 530 | - | wrong -> correct | 385 -> 348 | yes / yes | 9 |
| gsm8k | 547 | - | correct -> wrong | 265 -> 272 | yes / yes | 7 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 120 | yes / yes | 3 |
| gsm8k | 574 | - | wrong -> correct | 312 -> 432 | yes / yes | 14 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 273 | yes / yes | 8 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 419 | yes / yes | 11 |
| gsm8k | 608 | - | correct -> wrong | 309 -> 338 | yes / yes | 21 |
| gsm8k | 611 | - | correct -> no-answer | 425 -> 2048 | yes / no | 27 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 179 | yes / yes | 4 |
| gsm8k | 754 | - | wrong -> correct | 607 -> 594 | yes / yes | 19 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 357 | yes / yes | 7 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 227 | yes / yes | 1 |
| gsm8k | 880 | - | correct -> wrong | 526 -> 419 | yes / yes | 11 |
| gsm8k | 926 | - | wrong -> correct | 606 -> 593 | yes / yes | 21 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 499 | yes / yes | 21 |
| gsm8k | 956 | - | correct -> wrong | 286 -> 233 | yes / yes | 6 |
| gsm8k | 961 | - | correct -> wrong | 126 -> 219 | yes / yes | 3 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 206 | yes / yes | 9 |
| gsm8k | 969 | - | correct -> wrong | 232 -> 205 | yes / yes | 11 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 312 | yes / yes | 9 |
| gsm8k | 982 | - | correct -> wrong | 379 -> 467 | yes / yes | 11 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 338 | yes / yes | 11 |
| gsm8k | 1003 | - | correct -> wrong | 354 -> 707 | yes / yes | 41 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 338 | yes / yes | 9 |
| gsm8k | 1030 | - | no-answer -> correct | 2048 -> 947 | no / yes | 41 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 302 | yes / yes | 7 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 354 | yes / yes | 18 |
| gsm8k | 1084 | - | wrong -> correct | 378 -> 294 | yes / yes | 8 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 286 | yes / yes | 5 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 285 | yes / yes | 7 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 421 | yes / yes | 13 |
| gsm8k | 1183 | - | correct -> wrong | 433 -> 496 | yes / yes | 18 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 269 | yes / yes | 5 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 272 | yes / yes | 6 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 344 | yes / yes | 12 |
| gsm8k | 1251 | - | wrong -> correct | 356 -> 390 | yes / yes | 8 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 975 | yes / yes | 14 |
| math500 | 32 | test/counting_and_probability/134.json | correct -> wrong | 475 -> 422 | yes / yes | 18 |
| math500 | 62 | test/precalculus/675.json | correct -> no-answer | 1115 -> 2048 | yes / no | 43 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 1095 | yes / yes | 20 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 598 | no / yes | 21 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 666 | yes / yes | 12 |
| math500 | 115 | test/counting_and_probability/1060.json | correct -> wrong | 499 -> 371 | yes / yes | 12 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1276 -> 1322 | yes / yes | 29 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 737 | no / yes | 21 |
| math500 | 126 | test/intermediate_algebra/1063.json | no-answer -> correct | 2048 -> 1867 | no / yes | 43 |
| math500 | 134 | test/intermediate_algebra/1126.json | correct -> wrong | 976 -> 842 | yes / yes | 25 |
| math500 | 141 | test/number_theory/612.json | correct -> no-answer | 800 -> 2048 | yes / no | 53 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> wrong | 1447 -> 1503 | yes / yes | 40 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 49 |
| math500 | 164 | test/precalculus/697.json | wrong -> correct | 530 -> 612 | yes / yes | 10 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1355 -> 824 | yes / yes | 33 |
| math500 | 194 | test/intermediate_algebra/2196.json | correct -> wrong | 1419 -> 1180 | yes / yes | 48 |
| math500 | 214 | test/counting_and_probability/765.json | wrong -> correct | 636 -> 1064 | yes / yes | 27 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 873 | yes / yes | 40 |
| math500 | 222 | test/geometry/547.json | correct -> wrong | 500 -> 659 | yes / yes | 40 |
| math500 | 246 | test/algebra/1787.json | wrong -> correct | 380 -> 337 | yes / yes | 14 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 439 | yes / yes | 14 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1416 | yes / yes | 21 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 545 -> 1983 | yes / yes | 58 |
| math500 | 317 | test/intermediate_algebra/2152.json | correct -> wrong | 1837 -> 1577 | yes / yes | 70 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1418 -> 2048 | yes / no | 45 |
| math500 | 334 | test/algebra/1457.json | correct -> wrong | 550 -> 446 | yes / yes | 7 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 1301 | yes / yes | 66 |
| math500 | 355 | test/intermediate_algebra/1166.json | no-answer -> correct | 2048 -> 1660 | no / yes | 42 |
| math500 | 358 | test/intermediate_algebra/860.json | correct -> wrong | 574 -> 432 | yes / yes | 15 |
| math500 | 365 | test/number_theory/820.json | correct -> wrong | 1451 -> 1148 | yes / yes | 50 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 330 | yes / yes | 12 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 599 | yes / yes | 25 |
| math500 | 381 | test/counting_and_probability/188.json | no-answer -> correct | 2048 -> 2019 | no / yes | 102 |
| math500 | 385 | test/prealgebra/2066.json | correct -> wrong | 427 -> 440 | yes / yes | 6 |
| math500 | 389 | test/geometry/795.json | correct -> no-answer | 1127 -> 2048 | yes / no | 70 |
| math500 | 394 | test/intermediate_algebra/1791.json | no-answer -> correct | 2048 -> 1401 | no / yes | 44 |
| math500 | 408 | test/precalculus/398.json | no-answer -> correct | 2048 -> 1509 | no / yes | 31 |
| math500 | 412 | test/intermediate_algebra/2146.json | correct -> no-answer | 1418 -> 2048 | yes / no | 56 |
| math500 | 419 | test/precalculus/145.json | no-answer -> correct | 2048 -> 1248 | no / yes | 30 |
| math500 | 423 | test/number_theory/1002.json | correct -> wrong | 946 -> 1224 | yes / yes | 23 |
| math500 | 428 | test/intermediate_algebra/121.json | correct -> no-answer | 1925 -> 2048 | yes / no | 47 |
| math500 | 448 | test/number_theory/1000.json | correct -> no-answer | 638 -> 2048 | yes / no | 19 |
| math500 | 474 | test/intermediate_algebra/752.json | correct -> wrong | 609 -> 696 | yes / yes | 8 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 1121 | no / yes | 19 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1029 | yes / yes | 26 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 444 | yes / yes | 11 |
| humaneval | 36 | HumanEval/36 | passed -> syntax-error | 421 -> 2048 | yes / no | 45 |
| humaneval | 70 | HumanEval/70 | passed -> failed | 363 -> 437 | yes / yes | 11 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 407 | yes / yes | 12 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 631 | yes / yes | 14 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 653 | yes / yes | 19 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 660 | yes / yes | 12 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 444 | yes / yes | 9 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 448 | yes / yes | 10 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 560 | yes / yes | 11 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 339 | yes / yes | 14 |
| mbpp | 47 | 100 | passed -> failed | 315 -> 331 | yes / yes | 10 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 243 | yes / yes | 5 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 338 | yes / yes | 6 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 403 | yes / yes | 9 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 278 | yes / yes | 4 |
| mbpp | 110 | 239 | passed -> failed | 810 -> 1003 | yes / yes | 48 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 294 | yes / yes | 13 |
| mbpp | 156 | 293 | passed -> failed | 448 -> 542 | yes / yes | 9 |
| mbpp | 173 | 388 | failed -> passed | 249 -> 252 | yes / yes | 6 |
| mbpp | 192 | 409 | passed -> failed | 374 -> 422 | yes / yes | 15 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 507 | yes / yes | 16 |
| mbpp | 204 | 422 | passed -> failed | 260 -> 248 | yes / yes | 6 |
| mbpp | 233 | 453 | failed -> passed | 261 -> 292 | yes / yes | 8 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 222 | yes / yes | 2 |
