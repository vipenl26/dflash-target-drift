# vd-v1 D3 full-set correctness: the judge arms against strict DFlash and `delta-4-k1-m2-ledger`

Generated 2026-11-13 20:16 UTC / 2026-11-14 01:46 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/stack-3090-fullset`. Strict arm: `strict`. Rule arms: `delta-4-k1-m2-ledger`, `auf-strict`, `auf-delta4`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`, `delta-4-k1-m2-ledger`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 8960 (6694 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (7.6%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.076/2240) = 1.6 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| delta-4-k1-m2-ledger | 1319/1319 [1318] | 500/500 [442] | 164/164 [164] | 257/257 [256] | 2240/2240 [2180] |
| auf-strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| auf-delta4 | 1319/1319 [1318] | 500/500 [443] | 164/164 [163] | 257/257 [257] | 2240/2240 [2181] |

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
| auf-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| auf-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| auf-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| auf-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1316 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 421 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 164 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 253 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2154 |
| auf-strict | gsm8k | 1319 | 0 | 0 | 1317 |
| auf-strict | math500 | 500 | 0 | 0 | 438 |
| auf-strict | humaneval | 164 | 0 | 0 | 164 |
| auf-strict | mbpp | 257 | 0 | 0 | 254 |
| auf-strict | **pooled** | 2240 | 0 | 0 | 2173 |
| auf-delta4 | gsm8k | 1319 | 0 | 0 | 1316 |
| auf-delta4 | math500 | 500 | 0 | 0 | 424 |
| auf-delta4 | humaneval | 164 | 0 | 0 | 163 |
| auf-delta4 | mbpp | 257 | 0 | 0 | 254 |
| auf-delta4 | **pooled** | 2240 | 0 | 0 | 2157 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| delta-4-k1-m2-ledger | 1201/1319 (91.1%) | 394/500 (78.8%) | 135/164 (82.3%) | 159/257 (61.9%) | 1889/2240 (84.3%) |
| auf-strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| auf-delta4 | 1208/1319 (91.6%) | 399/500 (79.8%) | 132/164 (80.5%) | 164/257 (63.8%) | 1903/2240 (85.0%) |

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
| auf-strict | gsm8k | correct: 1214, no-answer: 2, unparsed: 3, wrong: 100 |
| auf-strict | math500 | correct: 394, no-answer: 60, wrong: 46 |
| auf-strict | humaneval | failed: 24, passed: 140 |
| auf-strict | mbpp | failed: 96, no-code: 1, passed: 160 |
| auf-delta4 | gsm8k | correct: 1208, no-answer: 1, unparsed: 1, wrong: 109 |
| auf-delta4 | math500 | correct: 399, no-answer: 57, wrong: 44 |
| auf-delta4 | humaneval | failed: 32, passed: 132 |
| auf-delta4 | mbpp | failed: 93, passed: 164 |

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

### auf-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1214 (92.0%) | 1214 (92.0%) | +0.0 | [+0.0, +0.0] | 1214 | 0 | 0 | 105 | 1.000 |
| math500 | 500 | 394 (78.8%) | 394 (78.8%) | +0.0 | [+0.0, +0.0] | 394 | 0 | 0 | 106 | 1.000 |
| humaneval | 164 | 140 (85.4%) | 140 (85.4%) | +0.0 | [+0.0, +0.0] | 140 | 0 | 0 | 24 | 1.000 |
| mbpp | 257 | 160 (62.3%) | 160 (62.3%) | +0.0 | [+0.0, +0.0] | 160 | 0 | 0 | 97 | 1.000 |
| **pooled** | 2240 | 1908 (85.2%) | 1908 (85.2%) | +0.0 | [+0.0, +0.0] | 1908 | 0 | 0 | 332 | 1.000 |

### auf-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1317 | 1214 (92.2%) | 1214 (92.2%) | +0.0 | [+0.0, +0.0] | 1214 | 0 | 0 | 103 | 1.000 |
| math500 | 438 | 393 (89.7%) | 393 (89.7%) | +0.0 | [+0.0, +0.0] | 393 | 0 | 0 | 45 | 1.000 |
| humaneval | 164 | 140 (85.4%) | 140 (85.4%) | +0.0 | [+0.0, +0.0] | 140 | 0 | 0 | 24 | 1.000 |
| mbpp | 254 | 160 (63.0%) | 160 (63.0%) | +0.0 | [+0.0, +0.0] | 160 | 0 | 0 | 94 | 1.000 |
| **pooled** | 2173 | 1907 (87.8%) | 1907 (87.8%) | +0.0 | [+0.0, +0.0] | 1907 | 0 | 0 | 266 | 1.000 |

### auf-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1208 (91.6%) | 1214 (92.0%) | -0.5 | [-1.7, +0.8] | 1175 | 33 | 39 | 72 | 0.556 |
| math500 | 500 | 399 (79.8%) | 394 (78.8%) | +1.0 | [-2.0, +4.0] | 369 | 30 | 25 | 76 | 0.590 |
| humaneval | 164 | 132 (80.5%) | 140 (85.4%) | -4.9 | [-10.4, +0.6] | 126 | 6 | 14 | 18 | 0.115 |
| mbpp | 257 | 164 (63.8%) | 160 (62.3%) | +1.6 | [-2.3, +5.1] | 150 | 14 | 10 | 83 | 0.541 |
| **pooled** | 2240 | 1903 (85.0%) | 1908 (85.2%) | -0.2 | [-1.4, +0.9] | 1820 | 83 | 88 | 249 | 0.760 |

### auf-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1207 (91.7%) | 1213 (92.2%) | -0.5 | [-1.7, +0.8] | 1175 | 32 | 38 | 71 | 0.550 |
| math500 | 424 | 390 (92.0%) | 385 (90.8%) | +1.2 | [-1.7, +4.0] | 369 | 21 | 16 | 18 | 0.511 |
| humaneval | 163 | 131 (80.4%) | 139 (85.3%) | -4.9 | [-10.4, +0.0] | 125 | 6 | 14 | 18 | 0.115 |
| mbpp | 254 | 163 (64.2%) | 160 (63.0%) | +1.2 | [-2.4, +4.7] | 150 | 13 | 10 | 81 | 0.678 |
| **pooled** | 2157 | 1891 (87.7%) | 1897 (87.9%) | -0.3 | [-1.4, +0.8] | 1819 | 72 | 78 | 188 | 0.683 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-4-k1-m2-ledger: q = 7.5% (169 of 2240), MDE = 1.6 points.
- auf-strict: q = 0.0% (0 of 2240), MDE = 0.0 points.
- auf-delta4: q = 7.6% (171 of 2240), MDE = 1.6 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-4-k1-m2-ledger | all paired | 2240 | -0.8 | [-2.0, +0.3] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2154 | -0.9 | [-2.0, +0.2] | no | no | yes |
| auf-strict | all paired | 2240 | +0.0 | [+0.0, +0.0] | yes | yes | yes |
| auf-strict | both completed | 2173 | +0.0 | [+0.0, +0.0] | yes | yes | yes |
| auf-delta4 | all paired | 2240 | -0.2 | [-1.4, +0.9] | no | yes | yes |
| auf-delta4 | both completed | 2157 | -0.3 | [-1.4, +0.8] | no | yes | yes |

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

### auf-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.886 | x1.102 [1.098, 1.107] | x0.906 [0.903, 0.910] | x1.000 [1.000, 1.000] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 8.067 | x1.037 [1.033, 1.041] | x0.964 [0.961, 0.968] | x1.000 [1.000, 1.000] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 6.624 | x1.029 [1.022, 1.036] | x0.972 [0.965, 0.979] | x1.000 [1.000, 1.000] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 6.039 | x1.032 [1.025, 1.039] | x0.969 [0.963, 0.976] | x1.000 [1.000, 1.000] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 7.211 | x1.065 [1.062, 1.067] | x0.939 [0.937, 0.941] | x1.000 [1.000, 1.000] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

### auf-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 7.877 | x1.261 [1.248, 1.273] | x0.785 [0.772, 0.799] | x0.991 [0.974, 1.008] | 2.33 | 3.71 | 0.00436 |
| math500 | 500 | 7.778 | 9.284 | x1.194 [1.176, 1.211] | x0.833 [0.807, 0.861] | x0.995 [0.965, 1.027] | 2.14 | 3.59 | 0.00276 |
| humaneval | 164 | 6.438 | 7.779 | x1.208 [1.172, 1.248] | x0.813 [0.767, 0.863] | x0.982 [0.927, 1.049] | 2.25 | 3.26 | 0.00414 |
| mbpp | 257 | 5.853 | 6.763 | x1.156 [1.121, 1.185] | x0.804 [0.766, 0.840] | x0.929 [0.875, 0.980] | 2.61 | 3.43 | 0.00527 |
| **pooled** | 2240 | 6.773 | 8.277 | x1.222 [1.213, 1.232] | x0.807 [0.794, 0.819] | x0.986 [0.971, 1.002] | 2.27 | 3.60 | 0.00375 |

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

### auf-strict (0: 0 rule only, 0 strict only)

None.

### auf-delta4 (171: 83 rule only, 88 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | correct -> wrong | 215 -> 215 | yes / yes | 6 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 304 | yes / yes | 8 |
| gsm8k | 87 | - | wrong -> correct | 463 -> 695 | yes / yes | 17 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 261 | yes / yes | 7 |
| gsm8k | 154 | - | correct -> wrong | 238 -> 342 | yes / yes | 10 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 252 | yes / yes | 8 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 289 | yes / yes | 9 |
| gsm8k | 182 | - | correct -> wrong | 330 -> 370 | yes / yes | 10 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 606 | yes / yes | 14 |
| gsm8k | 297 | - | wrong -> correct | 330 -> 357 | yes / yes | 10 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 499 | yes / yes | 13 |
| gsm8k | 330 | - | wrong -> correct | 336 -> 361 | yes / yes | 10 |
| gsm8k | 386 | - | wrong -> correct | 185 -> 218 | yes / yes | 6 |
| gsm8k | 392 | - | correct -> wrong | 287 -> 311 | yes / yes | 10 |
| gsm8k | 403 | - | wrong -> correct | 328 -> 481 | yes / yes | 13 |
| gsm8k | 407 | - | correct -> wrong | 305 -> 303 | yes / yes | 5 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 472 | yes / yes | 13 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 331 | yes / yes | 10 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 604 | no / yes | 17 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 397 | yes / yes | 8 |
| gsm8k | 427 | - | correct -> wrong | 385 -> 381 | yes / yes | 11 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 390 | yes / yes | 5 |
| gsm8k | 466 | - | correct -> wrong | 386 -> 396 | yes / yes | 6 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 460 | yes / yes | 14 |
| gsm8k | 494 | - | wrong -> correct | 796 -> 862 | yes / yes | 24 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 228 | yes / yes | 4 |
| gsm8k | 511 | - | correct -> wrong | 140 -> 169 | yes / yes | 4 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 284 | yes / yes | 6 |
| gsm8k | 547 | - | correct -> wrong | 304 -> 293 | yes / yes | 6 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 134 | yes / yes | 4 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 378 | yes / yes | 11 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 294 | yes / yes | 5 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 395 | yes / yes | 11 |
| gsm8k | 584 | - | correct -> wrong | 373 -> 366 | yes / yes | 12 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 301 | yes / yes | 8 |
| gsm8k | 593 | - | correct -> wrong | 430 -> 450 | yes / yes | 8 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 388 | yes / yes | 8 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 398 | yes / yes | 7 |
| gsm8k | 608 | - | correct -> wrong | 305 -> 377 | yes / yes | 11 |
| gsm8k | 611 | - | correct -> wrong | 400 -> 391 | yes / yes | 8 |
| gsm8k | 672 | - | correct -> wrong | 412 -> 621 | yes / yes | 19 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 510 | yes / yes | 15 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 170 | yes / yes | 5 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 207 | yes / yes | 7 |
| gsm8k | 740 | - | correct -> wrong | 369 -> 424 | yes / yes | 10 |
| gsm8k | 763 | - | correct -> wrong | 288 -> 1000 | yes / yes | 23 |
| gsm8k | 768 | - | correct -> wrong | 335 -> 332 | yes / yes | 6 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 304 | yes / yes | 6 |
| gsm8k | 779 | - | correct -> wrong | 352 -> 395 | yes / yes | 9 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 303 | yes / yes | 6 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 378 | yes / yes | 9 |
| gsm8k | 821 | - | correct -> wrong | 529 -> 303 | yes / yes | 7 |
| gsm8k | 843 | - | wrong -> correct | 253 -> 255 | yes / yes | 4 |
| gsm8k | 926 | - | wrong -> correct | 581 -> 525 | yes / yes | 15 |
| gsm8k | 960 | - | correct -> wrong | 556 -> 420 | yes / yes | 11 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 211 | yes / yes | 6 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 333 | yes / yes | 10 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 459 | yes / yes | 13 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 231 | yes / yes | 7 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 288 | yes / yes | 9 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 368 | yes / yes | 8 |
| gsm8k | 1158 | - | correct -> wrong | 330 -> 454 | yes / yes | 8 |
| gsm8k | 1166 | - | correct -> no-answer | 988 -> 2048 | yes / no | 33 |
| gsm8k | 1176 | - | correct -> wrong | 590 -> 677 | yes / yes | 20 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 297 | yes / yes | 10 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 229 | yes / yes | 6 |
| gsm8k | 1230 | - | correct -> wrong | 300 -> 308 | yes / yes | 5 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 312 | yes / yes | 9 |
| gsm8k | 1265 | - | correct -> wrong | 407 -> 476 | yes / yes | 13 |
| gsm8k | 1282 | - | correct -> wrong | 277 -> 314 | yes / yes | 9 |
| gsm8k | 1288 | - | wrong -> correct | 328 -> 410 | yes / yes | 12 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 231 | yes / yes | 6 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 379 | yes / yes | 11 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1200 | no / yes | 22 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 1088 | yes / yes | 14 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 1796 | yes / yes | 35 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 2048 -> 977 | no / yes | 20 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 926 | yes / yes | 22 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 1648 | yes / yes | 47 |
| math500 | 71 | test/number_theory/516.json | correct -> no-answer | 388 -> 2048 | yes / no | 29 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 743 | no / yes | 20 |
| math500 | 88 | test/algebra/892.json | correct -> no-answer | 1242 -> 2048 | yes / no | 52 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 225 | yes / yes | 5 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 584 | yes / yes | 14 |
| math500 | 109 | test/precalculus/44.json | correct -> wrong | 1357 -> 1460 | yes / yes | 21 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 937 | yes / yes | 23 |
| math500 | 145 | test/intermediate_algebra/1408.json | no-answer -> correct | 2048 -> 1274 | no / yes | 26 |
| math500 | 149 | test/number_theory/931.json | correct -> wrong | 898 -> 944 | yes / yes | 23 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 32 |
| math500 | 152 | test/geometry/172.json | no-answer -> correct | 2048 -> 1655 | no / yes | 29 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 556 | yes / yes | 10 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 494 | yes / yes | 9 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 848 | yes / yes | 25 |
| math500 | 197 | test/number_theory/838.json | correct -> wrong | 1067 -> 937 | yes / yes | 15 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 424 | yes / yes | 12 |
| math500 | 212 | test/algebra/2102.json | correct -> wrong | 493 -> 673 | yes / yes | 18 |
| math500 | 219 | test/counting_and_probability/282.json | wrong -> correct | 872 -> 1016 | yes / yes | 29 |
| math500 | 222 | test/geometry/547.json | wrong -> correct | 590 -> 583 | yes / yes | 17 |
| math500 | 223 | test/number_theory/183.json | correct -> no-answer | 558 -> 2048 | yes / no | 30 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 1805 | yes / yes | 28 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 199 | yes / yes | 5 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 449 | yes / yes | 12 |
| math500 | 267 | test/geometry/226.json | correct -> no-answer | 568 -> 2048 | yes / no | 44 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1198 -> 563 | yes / yes | 16 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1392 | yes / yes | 20 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 1148 | yes / yes | 32 |
| math500 | 313 | test/prealgebra/1423.json | correct -> wrong | 359 -> 384 | yes / yes | 9 |
| math500 | 317 | test/intermediate_algebra/2152.json | wrong -> correct | 1292 -> 1984 | yes / yes | 52 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 1122 | no / yes | 32 |
| math500 | 355 | test/intermediate_algebra/1166.json | no-answer -> correct | 2048 -> 1994 | no / yes | 35 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 450 | yes / yes | 12 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 549 | yes / yes | 14 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1075 | yes / yes | 31 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 797 | yes / yes | 23 |
| math500 | 394 | test/intermediate_algebra/1791.json | wrong -> correct | 1925 -> 1489 | yes / yes | 36 |
| math500 | 403 | test/number_theory/928.json | correct -> wrong | 574 -> 680 | yes / yes | 12 |
| math500 | 408 | test/precalculus/398.json | correct -> no-answer | 2046 -> 2048 | yes / no | 52 |
| math500 | 412 | test/intermediate_algebra/2146.json | no-answer -> correct | 2048 -> 1742 | no / yes | 36 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 739 | no / yes | 12 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 21 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1077 | yes / yes | 22 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 38 |
| math500 | 466 | test/precalculus/703.json | no-answer -> correct | 2048 -> 1582 | no / yes | 45 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 934 -> 998 | yes / yes | 21 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> wrong | 1914 -> 1701 | yes / yes | 35 |
| math500 | 490 | test/intermediate_algebra/1350.json | wrong -> correct | 1420 -> 1452 | yes / yes | 36 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 546 | yes / yes | 17 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 479 | yes / yes | 14 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 497 | yes / yes | 9 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 382 | yes / yes | 11 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 474 | yes / yes | 14 |
| humaneval | 40 | HumanEval/40 | passed -> failed | 614 -> 763 | yes / yes | 17 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 412 | yes / yes | 7 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 366 | yes / yes | 7 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 392 -> 383 | yes / yes | 12 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 713 -> 536 | yes / yes | 16 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 557 -> 648 | yes / yes | 17 |
| humaneval | 93 | HumanEval/93 | failed -> passed | 688 -> 437 | yes / yes | 12 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 525 -> 434 | yes / yes | 13 |
| humaneval | 101 | HumanEval/101 | failed -> passed | 318 -> 344 | yes / yes | 8 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 519 -> 461 | yes / yes | 12 |
| humaneval | 113 | HumanEval/113 | passed -> failed | 403 -> 385 | yes / yes | 11 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 586 | yes / yes | 10 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 459 | yes / yes | 10 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 303 | yes / yes | 7 |
| humaneval | 134 | HumanEval/134 | passed -> failed | 441 -> 476 | yes / yes | 15 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 816 | yes / yes | 23 |
| mbpp | 0 | 11 | failed -> passed | 277 -> 338 | yes / yes | 11 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 570 | no / yes | 17 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 198 | yes / yes | 7 |
| mbpp | 18 | 67 | failed -> passed | 772 -> 731 | yes / yes | 20 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 322 | yes / yes | 10 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 317 | yes / yes | 10 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 641 | yes / yes | 19 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 216 | yes / yes | 5 |
| mbpp | 55 | 109 | passed -> failed | 422 -> 628 | yes / yes | 17 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 293 | yes / yes | 9 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 239 | yes / yes | 8 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 352 | yes / yes | 9 |
| mbpp | 102 | 229 | failed -> passed | 483 -> 533 | yes / yes | 16 |
| mbpp | 130 | 264 | passed -> failed | 353 -> 272 | yes / yes | 8 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 229 | yes / yes | 6 |
| mbpp | 156 | 293 | passed -> failed | 454 -> 504 | yes / yes | 15 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 306 | yes / yes | 10 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 380 | yes / yes | 9 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 254 | yes / yes | 8 |
| mbpp | 184 | 399 | failed -> passed | 265 -> 458 | yes / yes | 13 |
| mbpp | 200 | 418 | passed -> failed | 222 -> 243 | yes / yes | 7 |
| mbpp | 215 | 434 | failed -> passed | 308 -> 225 | yes / yes | 8 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 242 | yes / yes | 8 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 220 | yes / yes | 5 |

## 8. Each arm against the reference rule `delta-4-k1-m2-ledger` (paired)

diff = arm - `delta-4-k1-m2-ledger`, in points; ratios are arm over `delta-4-k1-m2-ledger`. The statistics are the ones of sections 3 and 5 (paired percentile bootstrap over prompts, stratified by set for the pooled row; exact McNemar). The O1 rounds criterion of proposal section 5 is a rounds ratio of at most x0.97 against the best fixed rule at the same admission rate (section 9 shows the rates).

### auf-strict against delta-4-k1-m2-ledger: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1214 (92.0%) | 1201 (91.1%) | +1.0 | [-0.3, +2.3] | 1170 | 44 | 31 | 74 | 0.165 |
| math500 | 500 | 394 (78.8%) | 394 (78.8%) | +0.0 | [-3.0, +3.0] | 365 | 29 | 29 | 77 | 1.000 |
| humaneval | 164 | 140 (85.4%) | 135 (82.3%) | +3.0 | [-1.8, +7.9] | 129 | 11 | 6 | 18 | 0.332 |
| mbpp | 257 | 160 (62.3%) | 159 (61.9%) | +0.4 | [-3.1, +3.9] | 150 | 10 | 9 | 88 | 1.000 |
| **pooled** | 2240 | 1908 (85.2%) | 1889 (84.3%) | +0.8 | [-0.3, +2.0] | 1814 | 94 | 75 | 257 | 0.166 |

### auf-strict against delta-4-k1-m2-ledger: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 6.999 | 6.886 | x0.984 [0.974, 0.994] | x1.031 [1.011, 1.051] | x1.015 [0.998, 1.033] | 2.34 | 0.00 | 0.00458 | 0.00000 |
| math500 | 500 | 8.908 | 8.067 | x0.906 [0.894, 0.919] | x1.111 [1.073, 1.148] | x1.006 [0.975, 1.038] | 2.04 | 0.00 | 0.00264 | 0.00000 |
| humaneval | 164 | 7.392 | 6.624 | x0.896 [0.875, 0.917] | x1.170 [1.117, 1.230] | x1.048 [1.011, 1.090] | 2.19 | 0.00 | 0.00408 | 0.00000 |
| mbpp | 257 | 6.469 | 6.039 | x0.934 [0.895, 0.973] | x1.157 [1.101, 1.217] | x1.080 [0.997, 1.168] | 2.49 | 0.00 | 0.00501 | 0.00000 |
| **pooled** | 2240 | 7.665 | 7.211 | x0.941 [0.933, 0.948] | x1.083 [1.065, 1.102] | x1.019 [1.003, 1.037] | 2.22 | 0.00 | 0.00377 | 0.00000 |

### auf-delta4 against delta-4-k1-m2-ledger: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1208 (91.6%) | 1201 (91.1%) | +0.5 | [-0.8, +1.8] | 1167 | 41 | 34 | 77 | 0.489 |
| math500 | 500 | 399 (79.8%) | 394 (78.8%) | +1.0 | [-2.0, +4.0] | 367 | 32 | 27 | 74 | 0.603 |
| humaneval | 164 | 132 (80.5%) | 135 (82.3%) | -1.8 | [-6.1, +2.4] | 127 | 5 | 8 | 24 | 0.581 |
| mbpp | 257 | 164 (63.8%) | 159 (61.9%) | +1.9 | [-1.2, +5.1] | 154 | 10 | 5 | 88 | 0.302 |
| **pooled** | 2240 | 1903 (85.0%) | 1889 (84.3%) | +0.6 | [-0.4, +1.7] | 1815 | 88 | 74 | 263 | 0.307 |

### auf-delta4 against delta-4-k1-m2-ledger: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 6.999 | 7.877 | x1.125 [1.115, 1.136] | x0.893 [0.876, 0.911] | x1.006 [0.989, 1.024] | 2.34 | 2.33 | 0.00458 | 0.00436 |
| math500 | 500 | 8.908 | 9.284 | x1.042 [1.027, 1.058] | x0.960 [0.927, 0.995] | x1.001 [0.968, 1.036] | 2.04 | 2.14 | 0.00264 | 0.00276 |
| humaneval | 164 | 7.392 | 7.779 | x1.052 [1.026, 1.082] | x0.979 [0.940, 1.026] | x1.030 [0.987, 1.092] | 2.19 | 2.25 | 0.00408 | 0.00414 |
| mbpp | 257 | 6.469 | 6.763 | x1.045 [1.012, 1.076] | x0.960 [0.917, 1.001] | x1.004 [0.939, 1.062] | 2.49 | 2.61 | 0.00501 | 0.00527 |
| **pooled** | 2240 | 7.665 | 8.277 | x1.080 [1.071, 1.088] | x0.931 [0.915, 0.947] | x1.006 [0.988, 1.023] | 2.22 | 2.27 | 0.00377 | 0.00375 |

## 9. Admission rate per arm: is the online rate matched to the reference?

Admissions per 100 committed tokens on all prompts of each arm (paired with strict). The judge thresholds match the D1 dev count of the gate at 4 nats; this table shows the online rate on the full sets, under the ledger and with up to 2 admissions per block. Last column: pooled rate / the rate of the reference.

| arm | gsm8k | math500 | humaneval | mbpp | pooled | mean omega | KL-eq/token | rate / reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | 2.34 | 2.04 | 2.19 | 2.49 | 2.22 | 3.21 | 0.00377 | x1.000 |
| auf-strict | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | 0.00000 | x0.000 |
| auf-delta4 | 2.33 | 2.14 | 2.25 | 2.61 | 2.27 | 3.60 | 0.00375 | x1.023 |

## 10. Gates and the O1 rounds criteria (computed; the decision is not made here)

- Gate 2: accuracy diff against strict >= -1 point on each set (point estimate).
- Gate 4: length ratio against strict <= x1.05 on each set.
- Gate 1 (proxy): pooled admissions per 100 committed tokens <= 2.8 on the full sets (gate 1 is defined on the dev prompts).
- O1 against strict: rounds ratio <= x0.90 with the upper 95% bound < 0.95.
- O1 against `delta-4-k1-m2-ledger`: rounds ratio <= x0.97 (point), and the upper 95% bound below 1 and below 0.97.
- Gate 3 (paired dev correctness) is not measured by this script. Gate 5 (judge time <= 2% of the round time) comes from the speed report.

| arm | gate 2 (worst set diff) | gate 4 (worst set length) | gate 1 proxy (adm/100) | rounds vs strict [95% CI] | O1 vs strict | rounds vs delta-4-k1-m2-ledger [95% CI] | <= x0.97 | CI < 1 | CI < 0.97 | acc diff vs delta-4-k1-m2-ledger [95% CI] (pts) |
|---|---|---|---|---|---|---|---|---|---|---|
| delta-4-k1-m2-ledger | no (-3.0) | yes (x0.994) | yes (2.22) | x0.867 [0.852, 0.881] | yes | reference | - | - | - | - |
| auf-strict | yes (+0.0) | yes (x1.000) | yes (0.00) | x0.939 [0.937, 0.941] | no | x1.083 [1.065, 1.102] | no | no | no | +0.8 [-0.3, +2.0] |
| auf-delta4 | no (-4.9) | yes (x0.995) | yes (2.27) | x0.807 [0.794, 0.819] | yes | x0.931 [0.915, 0.947] | yes | yes | yes | +0.6 [-0.4, +1.7] |

O1 also needs gate 3 and gate 5 and the paired dev check; O2 holds when a fixed or value-gated rule passes the gates at rounds <= x0.92 and the judge adds less than 3%. The omega-rank arm is a post-hoc control (not pre-registered): it shows how much of a judge gain a plain rank by omega gives at the same rate.
