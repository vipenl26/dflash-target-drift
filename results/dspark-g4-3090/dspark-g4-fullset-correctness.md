# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-28 18:54 UTC / 2026-11-29 00:24 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-fullset`. Strict arm: `strict`. Rule arms: `dspark-base-strict`, `dspark-w3-strict`, `dspark-w1-strict`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 8960 (7897 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (7.5%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.075/2240) = 1.6 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| dspark-base-strict | 1319/1319 [1318] | 500/500 [448] | 164/164 [163] | 257/257 [254] | 2240/2240 [2183] |
| dspark-w3-strict | 1319/1319 [1312] | 500/500 [417] | 164/164 [161] | 257/257 [252] | 2240/2240 [2142] |
| dspark-w1-strict | 1319/1319 [1319] | 500/500 [434] | 164/164 [162] | 257/257 [254] | 2240/2240 [2169] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| dspark-w3-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| dspark-w3-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| dspark-w3-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| dspark-w3-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| dspark-w1-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| dspark-w1-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| dspark-w1-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| dspark-w1-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| dspark-base-strict | gsm8k | 1319 | 0 | 0 | 1316 |
| dspark-base-strict | math500 | 500 | 0 | 0 | 428 |
| dspark-base-strict | humaneval | 164 | 0 | 0 | 163 |
| dspark-base-strict | mbpp | 257 | 0 | 0 | 252 |
| dspark-base-strict | **pooled** | 2240 | 0 | 0 | 2159 |
| dspark-w3-strict | gsm8k | 1319 | 0 | 0 | 1310 |
| dspark-w3-strict | math500 | 500 | 0 | 0 | 406 |
| dspark-w3-strict | humaneval | 164 | 0 | 0 | 161 |
| dspark-w3-strict | mbpp | 257 | 0 | 0 | 249 |
| dspark-w3-strict | **pooled** | 2240 | 0 | 0 | 2126 |
| dspark-w1-strict | gsm8k | 1319 | 0 | 0 | 1317 |
| dspark-w1-strict | math500 | 500 | 0 | 0 | 419 |
| dspark-w1-strict | humaneval | 164 | 0 | 0 | 162 |
| dspark-w1-strict | mbpp | 257 | 0 | 0 | 251 |
| dspark-w1-strict | **pooled** | 2240 | 0 | 0 | 2149 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| dspark-base-strict | 1214/1319 (92.0%) | 404/500 (80.8%) | 142/164 (86.6%) | 159/257 (61.9%) | 1919/2240 (85.7%) |
| dspark-w3-strict | 1196/1319 (90.7%) | 379/500 (75.8%) | 137/164 (83.5%) | 161/257 (62.6%) | 1873/2240 (83.6%) |
| dspark-w1-strict | 1207/1319 (91.5%) | 394/500 (78.8%) | 132/164 (80.5%) | 154/257 (59.9%) | 1887/2240 (84.2%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1214, no-answer: 2, unparsed: 3, wrong: 100 |
| strict | math500 | correct: 394, no-answer: 60, wrong: 46 |
| strict | humaneval | failed: 24, passed: 140 |
| strict | mbpp | failed: 96, no-code: 1, passed: 160 |
| dspark-base-strict | gsm8k | correct: 1214, no-answer: 1, unparsed: 3, wrong: 101 |
| dspark-base-strict | math500 | correct: 404, no-answer: 49, wrong: 47 |
| dspark-base-strict | humaneval | failed: 22, passed: 142 |
| dspark-base-strict | mbpp | failed: 96, no-code: 2, passed: 159 |
| dspark-w3-strict | gsm8k | correct: 1196, no-answer: 7, unparsed: 3, wrong: 113 |
| dspark-w3-strict | math500 | correct: 379, no-answer: 82, wrong: 39 |
| dspark-w3-strict | humaneval | failed: 27, passed: 137 |
| dspark-w3-strict | mbpp | failed: 95, no-code: 1, passed: 161 |
| dspark-w1-strict | gsm8k | correct: 1207, unparsed: 2, wrong: 110 |
| dspark-w1-strict | math500 | correct: 394, no-answer: 66, wrong: 40 |
| dspark-w1-strict | humaneval | failed: 31, passed: 132, syntax-error: 1 |
| dspark-w1-strict | mbpp | failed: 101, no-code: 1, passed: 154, syntax-error: 1 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

### dspark-base-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1214 (92.0%) | 1214 (92.0%) | +0.0 | [-0.7, +0.8] | 1202 | 12 | 12 | 93 | 1.000 |
| math500 | 500 | 404 (80.8%) | 394 (78.8%) | +2.0 | [+0.0, +4.0] | 385 | 19 | 9 | 87 | 0.087 |
| humaneval | 164 | 142 (86.6%) | 140 (85.4%) | +1.2 | [-1.8, +4.3] | 138 | 4 | 2 | 20 | 0.688 |
| mbpp | 257 | 159 (61.9%) | 160 (62.3%) | -0.4 | [-1.6, +0.8] | 158 | 1 | 2 | 96 | 1.000 |
| **pooled** | 2240 | 1919 (85.7%) | 1908 (85.2%) | +0.5 | [-0.2, +1.2] | 1883 | 36 | 25 | 296 | 0.200 |

### dspark-base-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1213 (92.2%) | 1214 (92.2%) | -0.1 | [-0.8, +0.6] | 1202 | 11 | 12 | 91 | 1.000 |
| math500 | 428 | 390 (91.1%) | 390 (91.1%) | +0.0 | [-1.6, +1.6] | 383 | 7 | 7 | 31 | 1.000 |
| humaneval | 163 | 141 (86.5%) | 139 (85.3%) | +1.2 | [-1.8, +4.3] | 137 | 4 | 2 | 20 | 0.688 |
| mbpp | 252 | 159 (63.1%) | 160 (63.5%) | -0.4 | [-1.6, +0.8] | 158 | 1 | 2 | 91 | 1.000 |
| **pooled** | 2159 | 1903 (88.1%) | 1903 (88.1%) | +0.0 | [-0.6, +0.6] | 1880 | 23 | 23 | 233 | 1.000 |

### dspark-w3-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1196 (90.7%) | 1214 (92.0%) | -1.4 | [-2.7, -0.1] | 1164 | 32 | 50 | 73 | 0.060 |
| math500 | 500 | 379 (75.8%) | 394 (78.8%) | -3.0 | [-6.0, -0.2] | 360 | 19 | 34 | 87 | 0.053 |
| humaneval | 164 | 137 (83.5%) | 140 (85.4%) | -1.8 | [-6.7, +3.0] | 129 | 8 | 11 | 16 | 0.648 |
| mbpp | 257 | 161 (62.6%) | 160 (62.3%) | +0.4 | [-2.7, +3.5] | 153 | 8 | 7 | 89 | 1.000 |
| **pooled** | 2240 | 1873 (83.6%) | 1908 (85.2%) | -1.6 | [-2.7, -0.4] | 1806 | 67 | 102 | 265 | 0.009 |

### dspark-w3-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1310 | 1195 (91.2%) | 1209 (92.3%) | -1.1 | [-2.4, +0.2] | 1164 | 31 | 45 | 70 | 0.135 |
| math500 | 406 | 372 (91.6%) | 374 (92.1%) | -0.5 | [-3.0, +2.0] | 359 | 13 | 15 | 19 | 0.851 |
| humaneval | 161 | 136 (84.5%) | 138 (85.7%) | -1.2 | [-6.8, +3.7] | 128 | 8 | 10 | 15 | 0.815 |
| mbpp | 249 | 159 (63.9%) | 159 (63.9%) | +0.0 | [-2.8, +2.8] | 152 | 7 | 7 | 83 | 1.000 |
| **pooled** | 2126 | 1862 (87.6%) | 1880 (88.4%) | -0.8 | [-1.9, +0.2] | 1803 | 59 | 77 | 187 | 0.145 |

### dspark-w1-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1207 (91.5%) | 1214 (92.0%) | -0.5 | [-1.8, +0.8] | 1173 | 34 | 41 | 71 | 0.489 |
| math500 | 500 | 394 (78.8%) | 394 (78.8%) | +0.0 | [-2.6, +2.6] | 372 | 22 | 22 | 84 | 1.000 |
| humaneval | 164 | 132 (80.5%) | 140 (85.4%) | -4.9 | [-10.4, +0.6] | 126 | 6 | 14 | 18 | 0.115 |
| mbpp | 257 | 154 (59.9%) | 160 (62.3%) | -2.3 | [-5.1, +0.0] | 151 | 3 | 9 | 94 | 0.146 |
| **pooled** | 2240 | 1887 (84.2%) | 1908 (85.2%) | -0.9 | [-2.0, +0.1] | 1822 | 65 | 86 | 267 | 0.103 |

### dspark-w1-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1317 | 1206 (91.6%) | 1214 (92.2%) | -0.6 | [-1.9, +0.7] | 1173 | 33 | 41 | 70 | 0.416 |
| math500 | 419 | 385 (91.9%) | 384 (91.6%) | +0.2 | [-2.1, +2.6] | 372 | 13 | 12 | 22 | 1.000 |
| humaneval | 162 | 132 (81.5%) | 139 (85.8%) | -4.3 | [-9.3, +0.6] | 126 | 6 | 13 | 17 | 0.167 |
| mbpp | 251 | 154 (61.4%) | 159 (63.3%) | -2.0 | [-4.8, +0.4] | 151 | 3 | 8 | 89 | 0.227 |
| **pooled** | 2149 | 1877 (87.3%) | 1896 (88.2%) | -0.9 | [-1.9, +0.1] | 1822 | 55 | 74 | 198 | 0.113 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- dspark-base-strict: q = 2.7% (61 of 2240), MDE = 1.0 points.
- dspark-w3-strict: q = 7.5% (169 of 2240), MDE = 1.6 points.
- dspark-w1-strict: q = 6.7% (151 of 2240), MDE = 1.5 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| dspark-base-strict | all paired | 2240 | +0.5 | [-0.2, +1.2] | yes | yes | yes |
| dspark-base-strict | both completed | 2159 | +0.0 | [-0.6, +0.6] | yes | yes | yes |
| dspark-w3-strict | all paired | 2240 | -1.6 | [-2.7, -0.4] | no | no | yes |
| dspark-w3-strict | both completed | 2126 | -0.8 | [-1.9, +0.2] | no | yes | yes |
| dspark-w1-strict | all paired | 2240 | -0.9 | [-2.0, +0.1] | no | no | yes |
| dspark-w1-strict | both completed | 2149 | -0.9 | [-1.9, +0.1] | no | yes | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### dspark-base-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.396 | x1.024 [1.015, 1.032] | x0.973 [0.961, 0.985] | x0.997 [0.984, 1.008] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 6.271 | x0.806 [0.795, 0.818] | x1.222 [1.194, 1.252] | x0.986 [0.967, 1.008] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 5.727 | x0.890 [0.869, 0.912] | x1.125 [1.073, 1.186] | x1.001 [0.955, 1.061] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 5.452 | x0.931 [0.907, 0.957] | x1.100 [1.053, 1.154] | x1.025 [0.973, 1.090] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 6.190 | x0.914 [0.906, 0.922] | x1.088 [1.075, 1.102] | x0.995 [0.983, 1.008] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

### dspark-w3-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.271 | x1.004 [0.994, 1.014] | x1.032 [1.010, 1.055] | x1.037 [1.014, 1.062] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 6.360 | x0.818 [0.803, 0.832] | x1.313 [1.272, 1.357] | x1.074 [1.041, 1.112] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 5.794 | x0.900 [0.872, 0.930] | x1.138 [1.063, 1.219] | x1.024 [0.954, 1.107] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 5.487 | x0.937 [0.899, 0.974] | x1.081 [1.008, 1.156] | x1.014 [0.921, 1.111] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 6.193 | x0.914 [0.906, 0.923] | x1.147 [1.126, 1.168] | x1.049 [1.028, 1.071] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

### dspark-w1-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.409 | x1.026 [1.017, 1.035] | x0.977 [0.960, 0.994] | x1.004 [0.986, 1.019] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 6.450 | x0.829 [0.816, 0.843] | x1.248 [1.212, 1.287] | x1.036 [1.007, 1.067] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 5.750 | x0.893 [0.867, 0.920] | x1.126 [1.052, 1.205] | x1.006 [0.936, 1.087] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 5.495 | x0.939 [0.902, 0.974] | x1.048 [0.991, 1.109] | x0.984 [0.906, 1.066] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 6.280 | x0.927 [0.919, 0.936] | x1.094 [1.076, 1.112] | x1.015 [0.998, 1.033] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

### dspark-base-strict (61: 36 rule only, 25 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 87 | - | wrong -> correct | 463 -> 443 | yes / yes | 0 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 632 | yes / yes | 0 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 697 | yes / yes | 0 |
| gsm8k | 357 | - | no-answer -> correct | 2048 -> 378 | no / yes | 0 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 420 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 275 | yes / yes | 0 |
| gsm8k | 641 | - | wrong -> correct | 374 -> 349 | yes / yes | 0 |
| gsm8k | 651 | - | correct -> wrong | 252 -> 205 | yes / yes | 0 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 391 | yes / yes | 0 |
| gsm8k | 740 | - | correct -> wrong | 369 -> 374 | yes / yes | 0 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 697 | yes / yes | 0 |
| gsm8k | 843 | - | wrong -> correct | 253 -> 256 | yes / yes | 0 |
| gsm8k | 926 | - | wrong -> correct | 581 -> 613 | yes / yes | 0 |
| gsm8k | 990 | - | correct -> wrong | 349 -> 337 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 407 | yes / yes | 0 |
| gsm8k | 1030 | - | correct -> wrong | 1156 -> 1029 | yes / yes | 0 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 635 | yes / yes | 0 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 262 | yes / yes | 0 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 507 | yes / yes | 0 |
| gsm8k | 1183 | - | wrong -> correct | 369 -> 402 | yes / yes | 0 |
| gsm8k | 1203 | - | correct -> wrong | 294 -> 399 | yes / yes | 0 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 242 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 329 | yes / yes | 0 |
| gsm8k | 1303 | - | correct -> wrong | 366 -> 643 | yes / yes | 0 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 394 | yes / yes | 0 |
| math500 | 26 | test/counting_and_probability/525.json | no-answer -> correct | 2048 -> 1656 | no / yes | 0 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 907 | yes / yes | 0 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 1279 | no / yes | 0 |
| math500 | 126 | test/intermediate_algebra/1063.json | no-answer -> correct | 2048 -> 1613 | no / yes | 0 |
| math500 | 136 | test/intermediate_algebra/2022.json | correct -> no-answer | 1318 -> 2048 | yes / no | 0 |
| math500 | 147 | test/intermediate_algebra/966.json | no-answer -> correct | 2048 -> 1409 | no / yes | 0 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 586 | yes / yes | 0 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 1244 | no / yes | 0 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 1957 | yes / yes | 0 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 2007 | no / yes | 0 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1973 | no / yes | 0 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 503 | yes / yes | 0 |
| math500 | 210 | test/prealgebra/378.json | correct -> wrong | 471 -> 550 | yes / yes | 0 |
| math500 | 214 | test/counting_and_probability/765.json | correct -> wrong | 707 -> 682 | yes / yes | 0 |
| math500 | 222 | test/geometry/547.json | wrong -> correct | 590 -> 808 | yes / yes | 0 |
| math500 | 274 | test/geometry/686.json | correct -> wrong | 873 -> 1789 | yes / yes | 0 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1335 | yes / yes | 0 |
| math500 | 320 | test/geometry/947.json | correct -> wrong | 1813 -> 1265 | yes / yes | 0 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 1237 | yes / yes | 0 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 1395 | no / yes | 0 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 573 | yes / yes | 0 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 555 -> 585 | yes / yes | 0 |
| math500 | 412 | test/intermediate_algebra/2146.json | no-answer -> correct | 2048 -> 1722 | no / yes | 0 |
| math500 | 419 | test/precalculus/145.json | correct -> no-answer | 1682 -> 2048 | yes / no | 0 |
| math500 | 428 | test/intermediate_algebra/121.json | no-answer -> correct | 2048 -> 1607 | no / yes | 0 |
| math500 | 466 | test/precalculus/703.json | no-answer -> correct | 2048 -> 1924 | no / yes | 0 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 1503 | no / yes | 0 |
| humaneval | 10 | HumanEval/10 | failed -> passed | 561 -> 541 | yes / yes | 0 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 870 | yes / yes | 0 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 368 | yes / yes | 0 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 717 | yes / yes | 0 |
| humaneval | 93 | HumanEval/93 | failed -> passed | 688 -> 672 | yes / yes | 0 |
| humaneval | 129 | HumanEval/129 | failed -> passed | 742 -> 976 | yes / yes | 0 |
| mbpp | 18 | 67 | failed -> passed | 772 -> 865 | yes / yes | 0 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 711 | yes / yes | 0 |
| mbpp | 177 | 392 | passed -> failed | 497 -> 616 | yes / yes | 0 |

### dspark-w3-strict (169: 67 rule only, 102 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 2 | - | correct -> no-answer | 360 -> 2048 | yes / no | 0 |
| gsm8k | 37 | - | correct -> no-answer | 507 -> 2048 | yes / no | 0 |
| gsm8k | 54 | - | correct -> wrong | 521 -> 617 | yes / yes | 0 |
| gsm8k | 70 | - | correct -> wrong | 347 -> 286 | yes / yes | 0 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 284 | yes / yes | 0 |
| gsm8k | 86 | - | correct -> wrong | 269 -> 418 | yes / yes | 0 |
| gsm8k | 87 | - | wrong -> correct | 463 -> 505 | yes / yes | 0 |
| gsm8k | 101 | - | correct -> wrong | 256 -> 242 | yes / yes | 0 |
| gsm8k | 102 | - | correct -> wrong | 246 -> 270 | yes / yes | 0 |
| gsm8k | 122 | - | wrong -> correct | 321 -> 299 | yes / yes | 0 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 328 | yes / yes | 0 |
| gsm8k | 156 | - | correct -> wrong | 292 -> 314 | yes / yes | 0 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 247 | yes / yes | 0 |
| gsm8k | 173 | - | correct -> wrong | 276 -> 337 | yes / yes | 0 |
| gsm8k | 182 | - | correct -> wrong | 330 -> 378 | yes / yes | 0 |
| gsm8k | 242 | - | correct -> wrong | 353 -> 353 | yes / yes | 0 |
| gsm8k | 297 | - | wrong -> correct | 330 -> 339 | yes / yes | 0 |
| gsm8k | 301 | - | correct -> wrong | 274 -> 319 | yes / yes | 0 |
| gsm8k | 330 | - | wrong -> correct | 336 -> 412 | yes / yes | 0 |
| gsm8k | 392 | - | correct -> wrong | 287 -> 300 | yes / yes | 0 |
| gsm8k | 394 | - | correct -> wrong | 247 -> 1112 | yes / yes | 0 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 443 | yes / yes | 0 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 374 | yes / yes | 0 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 529 | no / yes | 0 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 380 | yes / yes | 0 |
| gsm8k | 425 | - | correct -> wrong | 244 -> 357 | yes / yes | 0 |
| gsm8k | 434 | - | correct -> no-answer | 384 -> 2048 | yes / no | 0 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 452 | yes / yes | 0 |
| gsm8k | 466 | - | correct -> wrong | 386 -> 509 | yes / yes | 0 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 468 | yes / yes | 0 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 577 | yes / yes | 0 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 267 | yes / yes | 0 |
| gsm8k | 529 | - | correct -> wrong | 402 -> 303 | yes / yes | 0 |
| gsm8k | 530 | - | correct -> wrong | 347 -> 338 | yes / yes | 0 |
| gsm8k | 552 | - | correct -> wrong | 261 -> 295 | yes / yes | 0 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 247 | yes / yes | 0 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 385 | yes / yes | 0 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 406 | yes / yes | 0 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 521 | yes / yes | 0 |
| gsm8k | 584 | - | correct -> wrong | 373 -> 341 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 303 | yes / yes | 0 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 312 | yes / yes | 0 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 187 | yes / yes | 0 |
| gsm8k | 687 | - | correct -> wrong | 406 -> 456 | yes / yes | 0 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 248 | yes / yes | 0 |
| gsm8k | 699 | - | correct -> wrong | 191 -> 238 | yes / yes | 0 |
| gsm8k | 729 | - | correct -> wrong | 481 -> 448 | yes / yes | 0 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 245 | yes / yes | 0 |
| gsm8k | 781 | - | correct -> wrong | 243 -> 215 | yes / yes | 0 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 307 | yes / yes | 0 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 367 | yes / yes | 0 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 434 | yes / yes | 0 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 449 | yes / yes | 0 |
| gsm8k | 821 | - | correct -> wrong | 529 -> 298 | yes / yes | 0 |
| gsm8k | 827 | - | wrong -> correct | 465 -> 430 | yes / yes | 0 |
| gsm8k | 840 | - | wrong -> correct | 389 -> 311 | yes / yes | 0 |
| gsm8k | 843 | - | wrong -> correct | 253 -> 255 | yes / yes | 0 |
| gsm8k | 846 | - | correct -> wrong | 271 -> 260 | yes / yes | 0 |
| gsm8k | 888 | - | correct -> wrong | 162 -> 191 | yes / yes | 0 |
| gsm8k | 894 | - | correct -> no-answer | 678 -> 2048 | yes / no | 0 |
| gsm8k | 926 | - | wrong -> correct | 581 -> 568 | yes / yes | 0 |
| gsm8k | 940 | - | correct -> wrong | 221 -> 272 | yes / yes | 0 |
| gsm8k | 997 | - | wrong -> correct | 272 -> 339 | yes / yes | 0 |
| gsm8k | 1003 | - | correct -> wrong | 338 -> 433 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 328 | yes / yes | 0 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 252 | yes / yes | 0 |
| gsm8k | 1031 | - | correct -> wrong | 277 -> 617 | yes / yes | 0 |
| gsm8k | 1038 | - | correct -> wrong | 485 -> 492 | yes / yes | 0 |
| gsm8k | 1056 | - | wrong -> correct | 365 -> 341 | yes / yes | 0 |
| gsm8k | 1071 | - | correct -> wrong | 306 -> 356 | yes / yes | 0 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 288 | yes / yes | 0 |
| gsm8k | 1097 | - | correct -> no-answer | 390 -> 2048 | yes / no | 0 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 205 | yes / yes | 0 |
| gsm8k | 1176 | - | correct -> wrong | 590 -> 614 | yes / yes | 0 |
| gsm8k | 1217 | - | correct -> wrong | 457 -> 480 | yes / yes | 0 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 214 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 309 | yes / yes | 0 |
| gsm8k | 1251 | - | wrong -> correct | 357 -> 354 | yes / yes | 0 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 355 | yes / yes | 0 |
| gsm8k | 1264 | - | correct -> wrong | 348 -> 546 | yes / yes | 0 |
| gsm8k | 1310 | - | correct -> wrong | 540 -> 513 | yes / yes | 0 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 235 | yes / yes | 0 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 507 | yes / yes | 0 |
| math500 | 19 | test/intermediate_algebra/1000.json | correct -> no-answer | 948 -> 2048 | yes / no | 0 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 504 | yes / yes | 0 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 746 | yes / yes | 0 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 1720 | yes / yes | 0 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 716 | yes / yes | 0 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 1300 | no / yes | 0 |
| math500 | 88 | test/algebra/892.json | correct -> wrong | 1242 -> 1429 | yes / yes | 0 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 536 | yes / yes | 0 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1074 -> 1356 | yes / yes | 0 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 983 -> 2048 | yes / no | 0 |
| math500 | 136 | test/intermediate_algebra/2022.json | correct -> no-answer | 1318 -> 2048 | yes / no | 0 |
| math500 | 141 | test/number_theory/612.json | correct -> no-answer | 549 -> 2048 | yes / no | 0 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> wrong | 1779 -> 1586 | yes / yes | 0 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 620 | yes / yes | 0 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 652 | yes / yes | 0 |
| math500 | 166 | test/prealgebra/1003.json | correct -> no-answer | 1008 -> 2048 | yes / no | 0 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 2005 | no / yes | 0 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1598 | no / yes | 0 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 537 | yes / yes | 0 |
| math500 | 217 | test/number_theory/417.json | correct -> wrong | 1521 -> 799 | yes / yes | 0 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 760 | yes / yes | 0 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 452 | yes / yes | 0 |
| math500 | 267 | test/geometry/226.json | correct -> no-answer | 568 -> 2048 | yes / no | 0 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1198 -> 602 | yes / yes | 0 |
| math500 | 282 | test/algebra/1184.json | correct -> no-answer | 340 -> 2048 | yes / no | 0 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1376 | yes / yes | 0 |
| math500 | 295 | test/precalculus/1201.json | correct -> no-answer | 1390 -> 2048 | yes / no | 0 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 1202 | yes / yes | 0 |
| math500 | 297 | test/number_theory/1172.json | correct -> no-answer | 720 -> 2048 | yes / no | 0 |
| math500 | 302 | test/prealgebra/465.json | correct -> no-answer | 568 -> 2048 | yes / no | 0 |
| math500 | 320 | test/geometry/947.json | correct -> wrong | 1813 -> 1532 | yes / yes | 0 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 361 | yes / yes | 0 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1421 -> 2048 | yes / no | 0 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 624 | yes / yes | 0 |
| math500 | 371 | test/intermediate_algebra/955.json | wrong -> correct | 2048 -> 844 | no / yes | 0 |
| math500 | 372 | test/geometry/846.json | correct -> no-answer | 965 -> 2048 | yes / no | 0 |
| math500 | 377 | test/number_theory/1185.json | correct -> no-answer | 1476 -> 2048 | yes / no | 0 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 824 | yes / yes | 0 |
| math500 | 408 | test/precalculus/398.json | correct -> no-answer | 2046 -> 2048 | yes / no | 0 |
| math500 | 409 | test/intermediate_algebra/1797.json | correct -> no-answer | 1438 -> 2048 | yes / no | 0 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 0 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1213 | yes / yes | 0 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 0 |
| math500 | 448 | test/number_theory/1000.json | correct -> no-answer | 696 -> 2048 | yes / no | 0 |
| math500 | 456 | test/intermediate_algebra/1102.json | correct -> wrong | 850 -> 914 | yes / yes | 0 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 957 | no / yes | 0 |
| math500 | 475 | test/counting_and_probability/1003.json | no-answer -> correct | 2048 -> 1918 | no / yes | 0 |
| math500 | 477 | test/number_theory/22.json | correct -> wrong | 507 -> 662 | yes / yes | 0 |
| math500 | 480 | test/precalculus/1252.json | correct -> no-answer | 821 -> 2048 | yes / no | 0 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 934 -> 923 | yes / yes | 0 |
| math500 | 489 | test/intermediate_algebra/1365.json | correct -> wrong | 641 -> 1271 | yes / yes | 0 |
| math500 | 490 | test/intermediate_algebra/1350.json | wrong -> correct | 1420 -> 1944 | yes / yes | 0 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 482 | yes / yes | 0 |
| humaneval | 11 | HumanEval/11 | passed -> failed | 408 -> 416 | yes / yes | 0 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 456 | yes / yes | 0 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 427 | yes / yes | 0 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 456 | yes / yes | 0 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 373 | yes / yes | 0 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 392 -> 443 | yes / yes | 0 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 713 -> 687 | yes / yes | 0 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 676 | yes / yes | 0 |
| humaneval | 109 | HumanEval/109 | passed -> failed | 334 -> 2048 | yes / no | 0 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 519 -> 530 | yes / yes | 0 |
| humaneval | 115 | HumanEval/115 | passed -> failed | 448 -> 662 | yes / yes | 0 |
| humaneval | 120 | HumanEval/120 | passed -> failed | 516 -> 467 | yes / yes | 0 |
| humaneval | 122 | HumanEval/122 | passed -> failed | 410 -> 281 | yes / yes | 0 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 621 | yes / yes | 0 |
| humaneval | 135 | HumanEval/135 | failed -> passed | 356 -> 455 | yes / yes | 0 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 568 -> 440 | yes / yes | 0 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 442 -> 583 | yes / yes | 0 |
| humaneval | 160 | HumanEval/160 | failed -> passed | 896 -> 599 | yes / yes | 0 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 462 | no / yes | 0 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 187 | yes / yes | 0 |
| mbpp | 39 | 92 | passed -> failed | 374 -> 467 | yes / yes | 0 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 395 | yes / yes | 0 |
| mbpp | 55 | 109 | passed -> failed | 422 -> 606 | yes / yes | 0 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 387 | yes / yes | 0 |
| mbpp | 66 | 125 | passed -> failed | 1150 -> 707 | yes / yes | 0 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 256 | yes / yes | 0 |
| mbpp | 101 | 228 | failed -> passed | 394 -> 579 | yes / yes | 0 |
| mbpp | 110 | 239 | passed -> failed | 929 -> 887 | yes / yes | 0 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 349 | yes / yes | 0 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 244 | yes / yes | 0 |
| mbpp | 215 | 434 | failed -> passed | 308 -> 267 | yes / yes | 0 |
| mbpp | 232 | 452 | failed -> passed | 263 -> 365 | yes / yes | 0 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 219 | yes / yes | 0 |

### dspark-w1-strict (151: 65 rule only, 86 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 75 | - | correct -> wrong | 370 -> 290 | yes / yes | 0 |
| gsm8k | 86 | - | correct -> wrong | 269 -> 816 | yes / yes | 0 |
| gsm8k | 101 | - | correct -> wrong | 256 -> 258 | yes / yes | 0 |
| gsm8k | 116 | - | correct -> wrong | 284 -> 316 | yes / yes | 0 |
| gsm8k | 122 | - | wrong -> correct | 321 -> 220 | yes / yes | 0 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 313 | yes / yes | 0 |
| gsm8k | 153 | - | correct -> wrong | 536 -> 611 | yes / yes | 0 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 264 | yes / yes | 0 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 251 | yes / yes | 0 |
| gsm8k | 173 | - | correct -> wrong | 276 -> 340 | yes / yes | 0 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 575 | yes / yes | 0 |
| gsm8k | 236 | - | correct -> wrong | 462 -> 745 | yes / yes | 0 |
| gsm8k | 242 | - | correct -> wrong | 353 -> 389 | yes / yes | 0 |
| gsm8k | 297 | - | wrong -> correct | 330 -> 372 | yes / yes | 0 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 454 | yes / yes | 0 |
| gsm8k | 330 | - | wrong -> correct | 336 -> 360 | yes / yes | 0 |
| gsm8k | 340 | - | wrong -> correct | 313 -> 290 | yes / yes | 0 |
| gsm8k | 373 | - | correct -> wrong | 228 -> 302 | yes / yes | 0 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 575 | yes / yes | 0 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 350 | yes / yes | 0 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 403 | no / yes | 0 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 373 | yes / yes | 0 |
| gsm8k | 425 | - | correct -> wrong | 244 -> 351 | yes / yes | 0 |
| gsm8k | 439 | - | correct -> wrong | 522 -> 574 | yes / yes | 0 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 484 | yes / yes | 0 |
| gsm8k | 450 | - | wrong -> correct | 568 -> 483 | yes / yes | 0 |
| gsm8k | 464 | - | correct -> wrong | 413 -> 281 | yes / yes | 0 |
| gsm8k | 466 | - | correct -> wrong | 386 -> 381 | yes / yes | 0 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 434 | yes / yes | 0 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 558 | yes / yes | 0 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 276 | yes / yes | 0 |
| gsm8k | 539 | - | correct -> wrong | 288 -> 275 | yes / yes | 0 |
| gsm8k | 540 | - | correct -> wrong | 335 -> 758 | yes / yes | 0 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 403 | yes / yes | 0 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 291 | yes / yes | 0 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 437 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 303 | yes / yes | 0 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 293 | yes / yes | 0 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 438 | yes / yes | 0 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 424 | yes / yes | 0 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 484 | yes / yes | 0 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 180 | yes / yes | 0 |
| gsm8k | 687 | - | correct -> wrong | 406 -> 427 | yes / yes | 0 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 238 | yes / yes | 0 |
| gsm8k | 750 | - | correct -> wrong | 267 -> 248 | yes / yes | 0 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 222 | yes / yes | 0 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 271 | yes / yes | 0 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 369 | yes / yes | 0 |
| gsm8k | 798 | - | wrong -> correct | 779 -> 428 | yes / yes | 0 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 453 | yes / yes | 0 |
| gsm8k | 809 | - | correct -> wrong | 269 -> 299 | yes / yes | 0 |
| gsm8k | 813 | - | correct -> wrong | 386 -> 453 | yes / yes | 0 |
| gsm8k | 831 | - | correct -> wrong | 432 -> 369 | yes / yes | 0 |
| gsm8k | 846 | - | correct -> wrong | 271 -> 242 | yes / yes | 0 |
| gsm8k | 880 | - | correct -> wrong | 515 -> 390 | yes / yes | 0 |
| gsm8k | 926 | - | wrong -> correct | 581 -> 515 | yes / yes | 0 |
| gsm8k | 940 | - | correct -> wrong | 221 -> 267 | yes / yes | 0 |
| gsm8k | 960 | - | correct -> wrong | 556 -> 526 | yes / yes | 0 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 306 | yes / yes | 0 |
| gsm8k | 1003 | - | correct -> wrong | 338 -> 543 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 375 | yes / yes | 0 |
| gsm8k | 1031 | - | correct -> wrong | 277 -> 290 | yes / yes | 0 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 450 | yes / yes | 0 |
| gsm8k | 1077 | - | wrong -> correct | 801 -> 553 | yes / yes | 0 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 295 | yes / yes | 0 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 511 | yes / yes | 0 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 236 | yes / yes | 0 |
| gsm8k | 1166 | - | correct -> wrong | 988 -> 990 | yes / yes | 0 |
| gsm8k | 1176 | - | correct -> wrong | 590 -> 958 | yes / yes | 0 |
| gsm8k | 1183 | - | wrong -> correct | 369 -> 499 | yes / yes | 0 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 762 | yes / yes | 0 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 205 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 318 | yes / yes | 0 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 359 | yes / yes | 0 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 247 | yes / yes | 0 |
| math500 | 14 | test/precalculus/1303.json | correct -> no-answer | 517 -> 2048 | yes / no | 0 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1582 | no / yes | 0 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 439 | yes / yes | 0 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 570 | yes / yes | 0 |
| math500 | 46 | test/precalculus/285.json | correct -> no-answer | 1267 -> 2048 | yes / no | 0 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 2048 -> 717 | no / yes | 0 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 1053 | yes / yes | 0 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 595 | yes / yes | 0 |
| math500 | 71 | test/number_theory/516.json | correct -> no-answer | 388 -> 2048 | yes / no | 0 |
| math500 | 126 | test/intermediate_algebra/1063.json | no-answer -> correct | 2048 -> 1774 | no / yes | 0 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 0 |
| math500 | 152 | test/geometry/172.json | no-answer -> correct | 2048 -> 1753 | no / yes | 0 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 1063 | yes / yes | 0 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 1935 | no / yes | 0 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1223 -> 399 | yes / yes | 0 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 412 | yes / yes | 0 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 514 | yes / yes | 0 |
| math500 | 272 | test/number_theory/533.json | correct -> wrong | 923 -> 950 | yes / yes | 0 |
| math500 | 274 | test/geometry/686.json | correct -> no-answer | 873 -> 2048 | yes / no | 0 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1198 -> 597 | yes / yes | 0 |
| math500 | 285 | test/intermediate_algebra/1411.json | no-answer -> correct | 2048 -> 1423 | no / yes | 0 |
| math500 | 287 | test/number_theory/631.json | correct -> wrong | 628 -> 1812 | yes / yes | 0 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1299 | yes / yes | 0 |
| math500 | 295 | test/precalculus/1201.json | correct -> wrong | 1390 -> 1797 | yes / yes | 0 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 665 | yes / yes | 0 |
| math500 | 317 | test/intermediate_algebra/2152.json | wrong -> correct | 1292 -> 1314 | yes / yes | 0 |
| math500 | 320 | test/geometry/947.json | correct -> wrong | 1813 -> 1607 | yes / yes | 0 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 670 | yes / yes | 0 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 1091 | no / yes | 0 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 594 | yes / yes | 0 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1492 | yes / yes | 0 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 497 | yes / yes | 0 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 864 | yes / yes | 0 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 995 | yes / yes | 0 |
| math500 | 381 | test/counting_and_probability/188.json | no-answer -> correct | 2048 -> 1936 | no / yes | 0 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1108 | yes / yes | 0 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 0 |
| math500 | 436 | test/counting_and_probability/10.json | correct -> no-answer | 1078 -> 2048 | yes / no | 0 |
| math500 | 445 | test/intermediate_algebra/1779.json | no-answer -> correct | 2048 -> 859 | no / yes | 0 |
| math500 | 448 | test/number_theory/1000.json | correct -> no-answer | 696 -> 2048 | yes / no | 0 |
| math500 | 466 | test/precalculus/703.json | no-answer -> correct | 2048 -> 1807 | no / yes | 0 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 934 -> 1234 | yes / yes | 0 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1914 -> 2048 | yes / no | 0 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 971 | yes / yes | 0 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 566 | yes / yes | 0 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 463 | yes / yes | 0 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 427 | yes / yes | 0 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 486 | yes / yes | 0 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 327 | yes / yes | 0 |
| humaneval | 64 | HumanEval/64 | passed -> failed | 493 -> 483 | yes / yes | 0 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 392 -> 434 | yes / yes | 0 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 713 -> 647 | yes / yes | 0 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 533 | yes / yes | 0 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 379 -> 388 | yes / yes | 0 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 525 -> 506 | yes / yes | 0 |
| humaneval | 109 | HumanEval/109 | passed -> failed | 334 -> 2048 | yes / no | 0 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 519 -> 558 | yes / yes | 0 |
| humaneval | 120 | HumanEval/120 | passed -> failed | 516 -> 468 | yes / yes | 0 |
| humaneval | 122 | HumanEval/122 | passed -> failed | 410 -> 340 | yes / yes | 0 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 452 | yes / yes | 0 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 567 | yes / yes | 0 |
| humaneval | 129 | HumanEval/129 | failed -> passed | 742 -> 777 | yes / yes | 0 |
| humaneval | 153 | HumanEval/153 | passed -> failed | 397 -> 436 | yes / yes | 0 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 442 -> 570 | yes / yes | 0 |
| mbpp | 8 | 56 | passed -> no-code | 755 -> 2048 | yes / no | 0 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 319 | yes / yes | 0 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 339 | yes / yes | 0 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 641 | yes / yes | 0 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 321 | yes / yes | 0 |
| mbpp | 66 | 125 | passed -> failed | 1150 -> 532 | yes / yes | 0 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 543 | yes / yes | 0 |
| mbpp | 130 | 264 | passed -> failed | 353 -> 233 | yes / yes | 0 |
| mbpp | 157 | 294 | passed -> failed | 380 -> 446 | yes / yes | 0 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 323 | yes / yes | 0 |
| mbpp | 232 | 452 | failed -> passed | 263 -> 228 | yes / yes | 0 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 320 | yes / yes | 0 |
