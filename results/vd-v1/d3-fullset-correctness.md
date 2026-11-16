# vd-v1 D3 full-set correctness: the judge arms against strict DFlash and `delta-4-k1-m2-ledger`

Generated 2026-10-28 07:20 UTC / 2026-10-28 12:50 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-d3-fullset`. Strict arm: `strict`. Rule arms: `delta-4-k1-m2-ledger`, `judge-A_v`, `judge-B_v`, `omega-rank-k1-m2-ledger`.
- Arms in the manifest: judge-A_v, judge-B_v, omega-rank-k1-m2-ledger. max_new_tokens (cap): 2048.
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-fullset`: `strict`, `delta-4-k1-m2-ledger`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; no other difference in versions, GPU or host.
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 11200 (9999 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (7.6%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.076/2240) = 1.6 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within 2048 tokens is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of 2048 tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [443] | 164/164 [162] | 257/257 [255] | 2240/2240 [2177] |
| delta-4-k1-m2-ledger | 1319/1319 [1315] | 500/500 [447] | 164/164 [164] | 257/257 [257] | 2240/2240 [2183] |
| judge-A_v | 1319/1319 [1318] | 500/500 [449] | 164/164 [163] | 257/257 [256] | 2240/2240 [2186] |
| judge-B_v | 1319/1319 [1313] | 500/500 [449] | 164/164 [162] | 257/257 [256] | 2240/2240 [2180] |
| omega-rank-k1-m2-ledger | 1319/1319 [1318] | 500/500 [437] | 164/164 [164] | 257/257 [255] | 2240/2240 [2174] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| delta-4-k1-m2-ledger | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| judge-A_v | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| judge-A_v | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| judge-A_v | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| judge-A_v | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| judge-B_v | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| judge-B_v | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| judge-B_v | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| judge-B_v | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| omega-rank-k1-m2-ledger | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| omega-rank-k1-m2-ledger | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| omega-rank-k1-m2-ledger | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| omega-rank-k1-m2-ledger | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1314 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 431 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 162 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 255 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2162 |
| judge-A_v | gsm8k | 1319 | 0 | 0 | 1316 |
| judge-A_v | math500 | 500 | 0 | 0 | 426 |
| judge-A_v | humaneval | 164 | 0 | 0 | 161 |
| judge-A_v | mbpp | 257 | 0 | 0 | 254 |
| judge-A_v | **pooled** | 2240 | 0 | 0 | 2157 |
| judge-B_v | gsm8k | 1319 | 0 | 0 | 1311 |
| judge-B_v | math500 | 500 | 0 | 0 | 430 |
| judge-B_v | humaneval | 164 | 0 | 0 | 162 |
| judge-B_v | mbpp | 257 | 0 | 0 | 254 |
| judge-B_v | **pooled** | 2240 | 0 | 0 | 2157 |
| omega-rank-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1316 |
| omega-rank-k1-m2-ledger | math500 | 500 | 0 | 0 | 424 |
| omega-rank-k1-m2-ledger | humaneval | 164 | 0 | 0 | 162 |
| omega-rank-k1-m2-ledger | mbpp | 257 | 0 | 0 | 253 |
| omega-rank-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2155 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1208/1319 (91.6%) | 407/500 (81.4%) | 142/164 (86.6%) | 163/257 (63.4%) | 1920/2240 (85.7%) |
| delta-4-k1-m2-ledger | 1206/1319 (91.4%) | 403/500 (80.6%) | 140/164 (85.4%) | 161/257 (62.6%) | 1910/2240 (85.3%) |
| judge-A_v | 1197/1319 (90.8%) | 396/500 (79.2%) | 140/164 (85.4%) | 157/257 (61.1%) | 1890/2240 (84.4%) |
| judge-B_v | 1192/1319 (90.4%) | 400/500 (80.0%) | 141/164 (86.0%) | 162/257 (63.0%) | 1895/2240 (84.6%) |
| omega-rank-k1-m2-ledger | 1208/1319 (91.6%) | 387/500 (77.4%) | 135/164 (82.3%) | 157/257 (61.1%) | 1887/2240 (84.2%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1208, no-answer: 2, unparsed: 2, wrong: 107 |
| strict | math500 | correct: 407, no-answer: 55, wrong: 38 |
| strict | humaneval | failed: 21, passed: 142, syntax-error: 1 |
| strict | mbpp | failed: 92, no-code: 1, passed: 163, syntax-error: 1 |
| delta-4-k1-m2-ledger | gsm8k | correct: 1206, no-answer: 4, unparsed: 3, wrong: 106 |
| delta-4-k1-m2-ledger | math500 | correct: 403, no-answer: 52, wrong: 45 |
| delta-4-k1-m2-ledger | humaneval | failed: 24, passed: 140 |
| delta-4-k1-m2-ledger | mbpp | failed: 96, passed: 161 |
| judge-A_v | gsm8k | correct: 1197, no-answer: 1, unparsed: 5, wrong: 116 |
| judge-A_v | math500 | correct: 396, no-answer: 47, wrong: 57 |
| judge-A_v | humaneval | failed: 24, passed: 140 |
| judge-A_v | mbpp | failed: 99, no-code: 1, passed: 157 |
| judge-B_v | gsm8k | correct: 1192, no-answer: 6, unparsed: 3, wrong: 118 |
| judge-B_v | math500 | correct: 400, no-answer: 51, wrong: 49 |
| judge-B_v | humaneval | failed: 23, passed: 141 |
| judge-B_v | mbpp | failed: 94, passed: 162, timeout: 1 |
| omega-rank-k1-m2-ledger | gsm8k | correct: 1208, unparsed: 2, wrong: 109 |
| omega-rank-k1-m2-ledger | math500 | correct: 387, no-answer: 63, wrong: 50 |
| omega-rank-k1-m2-ledger | humaneval | failed: 29, passed: 135 |
| omega-rank-k1-m2-ledger | mbpp | failed: 99, no-code: 1, passed: 157 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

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

### judge-A_v: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1197 (90.8%) | 1208 (91.6%) | -0.8 | [-2.0, +0.4] | 1167 | 30 | 41 | 81 | 0.235 |
| math500 | 500 | 396 (79.2%) | 407 (81.4%) | -2.2 | [-5.0, +0.6] | 375 | 21 | 32 | 72 | 0.169 |
| humaneval | 164 | 140 (85.4%) | 142 (86.6%) | -1.2 | [-6.7, +4.3] | 131 | 9 | 11 | 13 | 0.824 |
| mbpp | 257 | 157 (61.1%) | 163 (63.4%) | -2.3 | [-6.2, +1.6] | 147 | 10 | 16 | 84 | 0.327 |
| **pooled** | 2240 | 1890 (84.4%) | 1920 (85.7%) | -1.3 | [-2.5, -0.2] | 1820 | 70 | 100 | 250 | 0.026 |

### judge-A_v: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1196 (90.9%) | 1207 (91.7%) | -0.8 | [-2.1, +0.4] | 1167 | 29 | 40 | 80 | 0.228 |
| math500 | 426 | 383 (89.9%) | 395 (92.7%) | -2.8 | [-5.4, +0.0] | 372 | 11 | 23 | 20 | 0.058 |
| humaneval | 161 | 139 (86.3%) | 140 (87.0%) | -0.6 | [-6.2, +4.3] | 130 | 9 | 10 | 12 | 1.000 |
| mbpp | 254 | 157 (61.8%) | 163 (64.2%) | -2.4 | [-6.3, +1.6] | 147 | 10 | 16 | 81 | 0.327 |
| **pooled** | 2157 | 1875 (86.9%) | 1905 (88.3%) | -1.4 | [-2.5, -0.3] | 1816 | 59 | 89 | 193 | 0.017 |

### judge-B_v: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1192 (90.4%) | 1208 (91.6%) | -1.2 | [-2.5, +0.1] | 1161 | 31 | 47 | 80 | 0.089 |
| math500 | 500 | 400 (80.0%) | 407 (81.4%) | -1.4 | [-4.0, +1.4] | 379 | 21 | 28 | 72 | 0.392 |
| humaneval | 164 | 141 (86.0%) | 142 (86.6%) | -0.6 | [-5.5, +4.3] | 134 | 7 | 8 | 15 | 1.000 |
| mbpp | 257 | 162 (63.0%) | 163 (63.4%) | -0.4 | [-3.9, +3.1] | 151 | 11 | 12 | 83 | 1.000 |
| **pooled** | 2240 | 1895 (84.6%) | 1920 (85.7%) | -1.1 | [-2.2, +0.0] | 1825 | 70 | 95 | 250 | 0.061 |

### judge-B_v: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1311 | 1190 (90.8%) | 1203 (91.8%) | -1.0 | [-2.2, +0.3] | 1161 | 29 | 42 | 79 | 0.154 |
| math500 | 430 | 391 (90.9%) | 398 (92.6%) | -1.6 | [-4.2, +0.9] | 379 | 12 | 19 | 20 | 0.281 |
| humaneval | 162 | 140 (86.4%) | 141 (87.0%) | -0.6 | [-5.6, +4.3] | 133 | 7 | 8 | 14 | 1.000 |
| mbpp | 254 | 161 (63.4%) | 162 (63.8%) | -0.4 | [-3.9, +3.1] | 150 | 11 | 12 | 81 | 1.000 |
| **pooled** | 2157 | 1882 (87.3%) | 1904 (88.3%) | -1.0 | [-2.1, +0.1] | 1823 | 59 | 81 | 194 | 0.076 |

### omega-rank-k1-m2-ledger: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1208 (91.6%) | 1208 (91.6%) | +0.0 | [-1.1, +1.1] | 1178 | 30 | 30 | 81 | 1.000 |
| math500 | 500 | 387 (77.4%) | 407 (81.4%) | -4.0 | [-7.0, -1.2] | 369 | 18 | 38 | 75 | 0.010 |
| humaneval | 164 | 135 (82.3%) | 142 (86.6%) | -4.3 | [-9.8, +0.6] | 129 | 6 | 13 | 16 | 0.167 |
| mbpp | 257 | 157 (61.1%) | 163 (63.4%) | -2.3 | [-6.2, +1.6] | 148 | 9 | 15 | 85 | 0.307 |
| **pooled** | 2240 | 1887 (84.2%) | 1920 (85.7%) | -1.5 | [-2.5, -0.4] | 1824 | 63 | 96 | 257 | 0.011 |

### omega-rank-k1-m2-ledger: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1207 (91.7%) | 1208 (91.8%) | -0.1 | [-1.2, +1.1] | 1178 | 29 | 30 | 79 | 1.000 |
| math500 | 424 | 380 (89.6%) | 393 (92.7%) | -3.1 | [-5.9, -0.2] | 368 | 12 | 25 | 19 | 0.047 |
| humaneval | 162 | 134 (82.7%) | 141 (87.0%) | -4.3 | [-9.9, +1.2] | 128 | 6 | 13 | 15 | 0.167 |
| mbpp | 253 | 157 (62.1%) | 163 (64.4%) | -2.4 | [-5.9, +1.2] | 148 | 9 | 15 | 81 | 0.307 |
| **pooled** | 2155 | 1878 (87.1%) | 1905 (88.4%) | -1.3 | [-2.3, -0.2] | 1822 | 56 | 83 | 194 | 0.027 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-4-k1-m2-ledger: q = 7.4% (166 of 2240), MDE = 1.6 points.
- judge-A_v: q = 7.6% (170 of 2240), MDE = 1.6 points.
- judge-B_v: q = 7.4% (165 of 2240), MDE = 1.6 points.
- omega-rank-k1-m2-ledger: q = 7.1% (159 of 2240), MDE = 1.6 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-4-k1-m2-ledger | all paired | 2240 | -0.4 | [-1.6, +0.7] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2162 | -0.4 | [-1.5, +0.6] | no | yes | yes |
| judge-A_v | all paired | 2240 | -1.3 | [-2.5, -0.2] | no | no | yes |
| judge-A_v | both completed | 2157 | -1.4 | [-2.5, -0.3] | no | no | yes |
| judge-B_v | all paired | 2240 | -1.1 | [-2.2, +0.0] | no | no | yes |
| judge-B_v | both completed | 2157 | -1.0 | [-2.1, +0.1] | no | no | yes |
| omega-rank-k1-m2-ledger | all paired | 2240 | -1.5 | [-2.5, -0.4] | no | no | yes |
| omega-rank-k1-m2-ledger | both completed | 2155 | -1.3 | [-2.3, -0.2] | no | no | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### delta-4-k1-m2-ledger

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.059 | x1.127 [1.117, 1.137] | x0.876 [0.863, 0.891] | x0.987 [0.972, 1.005] | 2.34 | 3.14 | 0.00458 |
| math500 | 500 | 7.850 | 8.914 | x1.136 [1.119, 1.153] | x0.865 [0.842, 0.890] | x0.983 [0.956, 1.009] | 2.06 | 3.40 | 0.00265 |
| humaneval | 164 | 6.558 | 7.429 | x1.133 [1.102, 1.164] | x0.840 [0.792, 0.882] | x0.951 [0.893, 1.001] | 2.27 | 3.08 | 0.00437 |
| mbpp | 257 | 5.864 | 6.433 | x1.097 [1.059, 1.131] | x0.841 [0.804, 0.879] | x0.923 [0.865, 0.975] | 2.49 | 3.08 | 0.00504 |
| **pooled** | 2240 | 6.818 | 7.693 | x1.128 [1.119, 1.137] | x0.866 [0.854, 0.878] | x0.977 [0.962, 0.991] | 2.23 | 3.23 | 0.00380 |

Strict admissions on these prompts: 0 (expected 0).

### judge-A_v

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.069 | x1.128 [1.118, 1.139] | x0.880 [0.866, 0.895] | x0.993 [0.977, 1.011] | 2.22 | 3.54 | 0.00574 |
| math500 | 500 | 7.850 | 8.861 | x1.129 [1.112, 1.146] | x0.867 [0.840, 0.894] | x0.978 [0.948, 1.008] | 1.89 | 3.79 | 0.00307 |
| humaneval | 164 | 6.558 | 7.542 | x1.150 [1.111, 1.191] | x0.844 [0.797, 0.892] | x0.971 [0.906, 1.043] | 2.18 | 3.49 | 0.00553 |
| mbpp | 257 | 5.864 | 6.544 | x1.116 [1.071, 1.161] | x0.865 [0.824, 0.908] | x0.965 [0.896, 1.037] | 2.52 | 3.38 | 0.00714 |
| **pooled** | 2240 | 6.818 | 7.694 | x1.129 [1.119, 1.138] | x0.871 [0.858, 0.884] | x0.983 [0.966, 0.999] | 2.11 | 3.61 | 0.00474 |

Strict admissions on these prompts: 0 (expected 0).

### judge-B_v

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.050 | x1.125 [1.114, 1.137] | x0.898 [0.879, 0.917] | x1.010 [0.988, 1.035] | 2.24 | 3.07 | 0.00583 |
| math500 | 500 | 7.850 | 8.902 | x1.134 [1.117, 1.152] | x0.868 [0.839, 0.896] | x0.984 [0.952, 1.016] | 2.00 | 3.29 | 0.00321 |
| humaneval | 164 | 6.558 | 7.363 | x1.123 [1.097, 1.149] | x0.879 [0.842, 0.918] | x0.987 [0.953, 1.026] | 2.11 | 3.23 | 0.00552 |
| mbpp | 257 | 5.864 | 6.404 | x1.092 [1.047, 1.136] | x0.876 [0.833, 0.926] | x0.956 [0.890, 1.024] | 2.36 | 3.21 | 0.00668 |
| **pooled** | 2240 | 6.818 | 7.665 | x1.124 [1.115, 1.134] | x0.883 [0.869, 0.898] | x0.993 [0.975, 1.011] | 2.14 | 3.18 | 0.00480 |

Strict admissions on these prompts: 0 (expected 0).

### omega-rank-k1-m2-ledger

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.059 | x1.127 [1.118, 1.135] | x0.865 [0.852, 0.879] | x0.975 [0.961, 0.987] | 2.30 | 3.66 | 0.00494 |
| math500 | 500 | 7.850 | 8.989 | x1.145 [1.127, 1.163] | x0.886 [0.858, 0.914] | x1.015 [0.983, 1.047] | 2.03 | 3.61 | 0.00279 |
| humaneval | 164 | 6.558 | 7.475 | x1.140 [1.101, 1.176] | x0.826 [0.782, 0.867] | x0.942 [0.888, 0.989] | 2.26 | 3.64 | 0.00480 |
| mbpp | 257 | 5.864 | 6.709 | x1.144 [1.091, 1.203] | x0.850 [0.812, 0.892] | x0.973 [0.899, 1.051] | 2.45 | 3.61 | 0.00585 |
| **pooled** | 2240 | 6.818 | 7.766 | x1.139 [1.129, 1.149] | x0.868 [0.855, 0.881] | x0.989 [0.972, 1.005] | 2.19 | 3.63 | 0.00410 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

| arm | earlier run | gsm8k | math500 | humaneval | mbpp |
|---|---|---:|---:|---:|---:|
| strict | dflash-baseline-praj | 32/32 (32) | 32/32 (32) | 32/32 (32) | 32/32 (32) |
| delta-4-k1-m2-ledger | dflash-vd-v1-delta-4-k1-m2-ledger | 32/32 (32) | 32/32 (32) | 32/32 (32) | 32/32 (32) |
| judge-A_v | - | no file | no file | no file | no file |
| judge-B_v | - | no file | no file | no file | no file |
| omega-rank-k1-m2-ledger | - | no file | no file | no file | no file |

First mismatches (arm, set, index, hash prefix, first differing token, tokens earlier -> full set): none.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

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

### judge-A_v (170: 70 rule only, 100 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 231 | yes / yes | 4 |
| gsm8k | 54 | - | correct -> wrong | 522 -> 472 | yes / yes | 13 |
| gsm8k | 58 | - | correct -> wrong | 352 -> 523 | yes / yes | 13 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 314 | yes / yes | 7 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 714 | yes / yes | 19 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 311 | yes / yes | 8 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 319 | yes / yes | 9 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 425 | yes / yes | 12 |
| gsm8k | 162 | - | wrong -> correct | 446 -> 338 | yes / yes | 9 |
| gsm8k | 165 | - | correct -> unparsed | 244 -> 225 | yes / yes | 4 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 597 | yes / yes | 14 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 312 | yes / yes | 9 |
| gsm8k | 236 | - | correct -> wrong | 464 -> 521 | yes / yes | 15 |
| gsm8k | 304 | - | wrong -> correct | 420 -> 440 | yes / yes | 8 |
| gsm8k | 353 | - | wrong -> correct | 335 -> 284 | yes / yes | 6 |
| gsm8k | 357 | - | correct -> wrong | 385 -> 284 | yes / yes | 6 |
| gsm8k | 383 | - | correct -> wrong | 600 -> 358 | yes / yes | 11 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 345 | yes / yes | 8 |
| gsm8k | 413 | - | correct -> no-answer | 536 -> 2048 | yes / no | 14 |
| gsm8k | 422 | - | correct -> wrong | 301 -> 361 | yes / yes | 6 |
| gsm8k | 464 | - | correct -> wrong | 355 -> 400 | yes / yes | 12 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 542 | yes / yes | 15 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 247 | yes / yes | 4 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 260 | yes / yes | 6 |
| gsm8k | 534 | - | correct -> wrong | 332 -> 320 | yes / yes | 8 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 117 | yes / yes | 2 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 278 | yes / yes | 5 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 458 | yes / yes | 12 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 439 | yes / yes | 11 |
| gsm8k | 660 | - | correct -> unparsed | 317 -> 591 | yes / yes | 17 |
| gsm8k | 672 | - | correct -> wrong | 427 -> 794 | yes / yes | 23 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 171 | yes / yes | 5 |
| gsm8k | 697 | - | correct -> wrong | 232 -> 225 | yes / yes | 5 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 409 | yes / yes | 7 |
| gsm8k | 734 | - | correct -> wrong | 301 -> 263 | yes / yes | 7 |
| gsm8k | 754 | - | wrong -> correct | 607 -> 634 | yes / yes | 18 |
| gsm8k | 763 | - | correct -> wrong | 255 -> 339 | yes / yes | 7 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 262 | yes / yes | 8 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 308 | yes / yes | 8 |
| gsm8k | 810 | - | correct -> wrong | 501 -> 486 | yes / yes | 13 |
| gsm8k | 813 | - | correct -> wrong | 372 -> 368 | yes / yes | 10 |
| gsm8k | 821 | - | wrong -> correct | 343 -> 279 | yes / yes | 6 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 226 | yes / yes | 5 |
| gsm8k | 846 | - | correct -> wrong | 271 -> 255 | yes / yes | 7 |
| gsm8k | 852 | - | wrong -> correct | 456 -> 303 | yes / yes | 7 |
| gsm8k | 880 | - | correct -> wrong | 526 -> 290 | yes / yes | 8 |
| gsm8k | 956 | - | correct -> wrong | 286 -> 250 | yes / yes | 7 |
| gsm8k | 960 | - | correct -> wrong | 571 -> 1682 | yes / yes | 47 |
| gsm8k | 969 | - | correct -> wrong | 232 -> 209 | yes / yes | 6 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 329 | yes / yes | 8 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 349 | yes / yes | 11 |
| gsm8k | 1025 | - | correct -> wrong | 281 -> 360 | yes / yes | 9 |
| gsm8k | 1030 | - | no-answer -> correct | 2048 -> 1322 | no / yes | 31 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 278 | yes / yes | 8 |
| gsm8k | 1046 | - | wrong -> correct | 375 -> 275 | yes / yes | 8 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 397 | yes / yes | 12 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 258 | yes / yes | 7 |
| gsm8k | 1084 | - | wrong -> correct | 378 -> 375 | yes / yes | 9 |
| gsm8k | 1097 | - | correct -> wrong | 496 -> 358 | yes / yes | 10 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 326 | yes / yes | 8 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 268 | yes / yes | 8 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 405 | yes / yes | 8 |
| gsm8k | 1176 | - | correct -> wrong | 818 -> 720 | yes / yes | 21 |
| gsm8k | 1183 | - | correct -> wrong | 433 -> 459 | yes / yes | 10 |
| gsm8k | 1190 | - | wrong -> correct | 532 -> 551 | yes / yes | 15 |
| gsm8k | 1199 | - | correct -> unparsed | 260 -> 351 | yes / yes | 11 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 309 | yes / yes | 9 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 337 | yes / yes | 6 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 387 | yes / yes | 11 |
| gsm8k | 1273 | - | correct -> wrong | 316 -> 324 | yes / yes | 10 |
| gsm8k | 1288 | - | correct -> wrong | 415 -> 396 | yes / yes | 9 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 1051 | yes / yes | 15 |
| math500 | 32 | test/counting_and_probability/134.json | correct -> wrong | 475 -> 484 | yes / yes | 13 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1105 -> 951 | yes / yes | 5 |
| math500 | 50 | test/number_theory/1055.json | correct -> no-answer | 1152 -> 2048 | yes / no | 48 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 1910 | yes / yes | 31 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 920 | yes / yes | 23 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 498 | no / yes | 12 |
| math500 | 82 | test/algebra/2700.json | correct -> no-answer | 1122 -> 2048 | yes / no | 32 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 638 | yes / yes | 10 |
| math500 | 97 | test/prealgebra/105.json | correct -> wrong | 324 -> 469 | yes / yes | 14 |
| math500 | 108 | test/intermediate_algebra/894.json | no-answer -> correct | 2048 -> 1776 | no / yes | 29 |
| math500 | 109 | test/precalculus/44.json | correct -> wrong | 1499 -> 1331 | yes / yes | 7 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 589 | no / yes | 17 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1288 | no / yes | 30 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> wrong | 1447 -> 1729 | yes / yes | 36 |
| math500 | 151 | test/precalculus/986.json | correct -> wrong | 891 -> 791 | yes / yes | 17 |
| math500 | 152 | test/geometry/172.json | correct -> wrong | 1662 -> 1755 | yes / yes | 39 |
| math500 | 163 | test/algebra/2517.json | correct -> wrong | 1757 -> 641 | yes / yes | 14 |
| math500 | 164 | test/precalculus/697.json | wrong -> correct | 530 -> 716 | yes / yes | 11 |
| math500 | 166 | test/prealgebra/1003.json | correct -> no-answer | 1217 -> 2048 | yes / no | 39 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1355 -> 700 | yes / yes | 18 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1032 | yes / yes | 28 |
| math500 | 220 | test/prealgebra/1961.json | correct -> wrong | 396 -> 390 | yes / yes | 9 |
| math500 | 222 | test/geometry/547.json | correct -> wrong | 500 -> 580 | yes / yes | 14 |
| math500 | 232 | test/intermediate_algebra/1354.json | wrong -> correct | 861 -> 729 | yes / yes | 17 |
| math500 | 245 | test/intermediate_algebra/1210.json | correct -> wrong | 1316 -> 1206 | yes / yes | 21 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 448 | yes / yes | 9 |
| math500 | 285 | test/intermediate_algebra/1411.json | correct -> no-answer | 1473 -> 2048 | yes / no | 33 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 716 -> 986 | yes / yes | 27 |
| math500 | 323 | test/counting_and_probability/870.json | correct -> wrong | 2048 -> 1092 | no / yes | 28 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1022 -> 714 | yes / yes | 10 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 312 | yes / yes | 9 |
| math500 | 365 | test/number_theory/820.json | correct -> no-answer | 1451 -> 2048 | yes / no | 58 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 347 | yes / yes | 6 |
| math500 | 372 | test/geometry/846.json | wrong -> correct | 910 -> 895 | yes / yes | 17 |
| math500 | 385 | test/prealgebra/2066.json | correct -> wrong | 427 -> 449 | yes / yes | 7 |
| math500 | 394 | test/intermediate_algebra/1791.json | no-answer -> correct | 2048 -> 1523 | no / yes | 24 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 723 -> 523 | yes / yes | 15 |
| math500 | 412 | test/intermediate_algebra/2146.json | correct -> no-answer | 1418 -> 2048 | yes / no | 34 |
| math500 | 415 | test/number_theory/769.json | correct -> wrong | 1005 -> 589 | yes / yes | 10 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 688 | no / yes | 10 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1324 -> 2048 | yes / no | 41 |
| math500 | 423 | test/number_theory/1002.json | correct -> wrong | 946 -> 1147 | yes / yes | 18 |
| math500 | 432 | test/intermediate_algebra/1462.json | no-answer -> correct | 2048 -> 1399 | no / yes | 18 |
| math500 | 448 | test/number_theory/1000.json | correct -> wrong | 638 -> 1304 | yes / yes | 25 |
| math500 | 459 | test/algebra/2780.json | correct -> wrong | 914 -> 892 | yes / yes | 18 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 46 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 263 -> 288 | yes / yes | 9 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 1106 | no / yes | 21 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 1345 | no / yes | 28 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 933 -> 981 | yes / yes | 26 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 1185 | no / yes | 21 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1152 | yes / yes | 24 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 415 | yes / yes | 10 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 374 | yes / yes | 12 |
| humaneval | 40 | HumanEval/40 | passed -> failed | 611 -> 545 | yes / yes | 13 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 410 | yes / yes | 8 |
| humaneval | 64 | HumanEval/64 | failed -> passed | 491 -> 511 | yes / yes | 8 |
| humaneval | 67 | HumanEval/67 | failed -> passed | 469 -> 360 | yes / yes | 9 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 428 | yes / yes | 13 |
| humaneval | 77 | HumanEval/77 | failed -> passed | 354 -> 437 | yes / yes | 9 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 696 | yes / yes | 20 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 577 | yes / yes | 14 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 487 | yes / yes | 12 |
| humaneval | 108 | HumanEval/108 | failed -> passed | 540 -> 462 | yes / yes | 9 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 673 | yes / yes | 7 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 914 | yes / yes | 24 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 622 | yes / yes | 13 |
| humaneval | 127 | HumanEval/127 | failed -> passed | 523 -> 549 | yes / yes | 8 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 844 | yes / yes | 14 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 411 -> 341 | yes / yes | 7 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 2048 | yes / no | 14 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 553 | yes / yes | 11 |
| mbpp | 7 | 20 | failed -> passed | 322 -> 331 | yes / yes | 10 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 519 | yes / yes | 15 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 327 | yes / yes | 10 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 637 | yes / yes | 19 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 215 | yes / yes | 4 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 302 | yes / yes | 7 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 511 | yes / yes | 11 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 356 | yes / yes | 10 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 267 | yes / yes | 8 |
| mbpp | 88 | 164 | passed -> failed | 500 -> 522 | yes / yes | 14 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 573 | yes / yes | 17 |
| mbpp | 109 | 238 | passed -> failed | 282 -> 333 | yes / yes | 10 |
| mbpp | 114 | 245 | passed -> failed | 602 -> 1127 | yes / yes | 20 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 363 | yes / yes | 11 |
| mbpp | 156 | 293 | passed -> failed | 448 -> 412 | yes / yes | 12 |
| mbpp | 162 | 300 | passed -> failed | 1279 -> 617 | yes / yes | 17 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 248 | yes / yes | 8 |
| mbpp | 179 | 394 | passed -> failed | 183 -> 215 | yes / yes | 6 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 181 | yes / yes | 4 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 375 | yes / yes | 12 |
| mbpp | 204 | 422 | passed -> failed | 260 -> 256 | yes / yes | 4 |
| mbpp | 215 | 434 | failed -> passed | 257 -> 218 | yes / yes | 7 |
| mbpp | 233 | 453 | failed -> passed | 261 -> 395 | yes / yes | 11 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 254 | yes / yes | 5 |
| mbpp | 239 | 459 | passed -> failed | 257 -> 378 | yes / yes | 11 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 253 | yes / yes | 8 |

### judge-B_v (165: 70 rule only, 95 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 234 | yes / yes | 6 |
| gsm8k | 54 | - | correct -> wrong | 522 -> 471 | yes / yes | 13 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 284 | yes / yes | 7 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 467 | yes / yes | 14 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 311 | yes / yes | 9 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 305 | yes / yes | 8 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 431 | yes / yes | 12 |
| gsm8k | 159 | - | correct -> wrong | 217 -> 364 | yes / yes | 11 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 586 | yes / yes | 14 |
| gsm8k | 201 | - | correct -> wrong | 342 -> 356 | yes / yes | 8 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 315 | yes / yes | 8 |
| gsm8k | 236 | - | correct -> wrong | 464 -> 573 | yes / yes | 17 |
| gsm8k | 303 | - | correct -> wrong | 518 -> 510 | yes / yes | 14 |
| gsm8k | 304 | - | wrong -> correct | 420 -> 453 | yes / yes | 11 |
| gsm8k | 307 | - | correct -> wrong | 371 -> 384 | yes / yes | 11 |
| gsm8k | 313 | - | correct -> wrong | 438 -> 399 | yes / yes | 9 |
| gsm8k | 357 | - | correct -> wrong | 385 -> 355 | yes / yes | 11 |
| gsm8k | 394 | - | correct -> wrong | 302 -> 469 | yes / yes | 11 |
| gsm8k | 395 | - | correct -> wrong | 279 -> 307 | yes / yes | 7 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 384 | yes / yes | 6 |
| gsm8k | 413 | - | correct -> no-answer | 536 -> 2048 | yes / no | 16 |
| gsm8k | 428 | - | wrong -> correct | 466 -> 567 | yes / yes | 16 |
| gsm8k | 439 | - | correct -> no-answer | 485 -> 2048 | yes / no | 39 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 389 | yes / yes | 10 |
| gsm8k | 464 | - | correct -> wrong | 355 -> 402 | yes / yes | 12 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 256 | yes / yes | 8 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 244 | yes / yes | 6 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 117 | yes / yes | 4 |
| gsm8k | 580 | - | correct -> wrong | 444 -> 385 | yes / yes | 10 |
| gsm8k | 584 | - | correct -> wrong | 373 -> 436 | yes / yes | 13 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 273 | yes / yes | 7 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 398 | yes / yes | 9 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 444 | yes / yes | 10 |
| gsm8k | 607 | - | wrong -> correct | 339 -> 349 | yes / yes | 9 |
| gsm8k | 611 | - | correct -> no-answer | 425 -> 2048 | yes / no | 21 |
| gsm8k | 660 | - | correct -> unparsed | 317 -> 541 | yes / yes | 16 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 171 | yes / yes | 5 |
| gsm8k | 697 | - | correct -> wrong | 232 -> 225 | yes / yes | 5 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 392 | yes / yes | 9 |
| gsm8k | 779 | - | correct -> wrong | 358 -> 362 | yes / yes | 7 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 265 | yes / yes | 8 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 312 | yes / yes | 5 |
| gsm8k | 821 | - | wrong -> correct | 343 -> 321 | yes / yes | 9 |
| gsm8k | 827 | - | wrong -> correct | 565 -> 449 | yes / yes | 12 |
| gsm8k | 831 | - | correct -> wrong | 424 -> 377 | yes / yes | 11 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 354 | yes / yes | 6 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 242 | yes / yes | 6 |
| gsm8k | 846 | - | correct -> wrong | 271 -> 258 | yes / yes | 8 |
| gsm8k | 852 | - | wrong -> correct | 456 -> 344 | yes / yes | 9 |
| gsm8k | 880 | - | correct -> wrong | 526 -> 442 | yes / yes | 13 |
| gsm8k | 938 | - | correct -> wrong | 347 -> 296 | yes / yes | 9 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 683 | yes / yes | 17 |
| gsm8k | 960 | - | correct -> no-answer | 571 -> 2048 | yes / no | 46 |
| gsm8k | 969 | - | correct -> wrong | 232 -> 209 | yes / yes | 6 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 329 | yes / yes | 8 |
| gsm8k | 982 | - | correct -> wrong | 379 -> 398 | yes / yes | 11 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 414 | yes / yes | 12 |
| gsm8k | 991 | - | correct -> no-answer | 774 -> 2048 | yes / no | 47 |
| gsm8k | 1006 | - | correct -> wrong | 309 -> 302 | yes / yes | 5 |
| gsm8k | 1012 | - | wrong -> correct | 1926 -> 412 | yes / yes | 11 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 293 | yes / yes | 9 |
| gsm8k | 1030 | - | no-answer -> correct | 2048 -> 1782 | no / yes | 44 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 296 | yes / yes | 8 |
| gsm8k | 1046 | - | wrong -> correct | 375 -> 300 | yes / yes | 9 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 353 | yes / yes | 11 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 258 | yes / yes | 7 |
| gsm8k | 1089 | - | correct -> wrong | 247 -> 349 | yes / yes | 9 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 331 | yes / yes | 7 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 286 | yes / yes | 9 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 518 | yes / yes | 13 |
| gsm8k | 1166 | - | no-answer -> correct | 2048 -> 746 | no / yes | 20 |
| gsm8k | 1176 | - | correct -> wrong | 818 -> 755 | yes / yes | 18 |
| gsm8k | 1183 | - | correct -> wrong | 433 -> 450 | yes / yes | 11 |
| gsm8k | 1190 | - | wrong -> correct | 532 -> 570 | yes / yes | 14 |
| gsm8k | 1230 | - | correct -> wrong | 300 -> 258 | yes / yes | 4 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 392 | yes / yes | 11 |
| gsm8k | 1273 | - | correct -> wrong | 316 -> 329 | yes / yes | 9 |
| gsm8k | 1288 | - | correct -> wrong | 415 -> 396 | yes / yes | 8 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 996 | yes / yes | 16 |
| math500 | 41 | test/geometry/627.json | correct -> no-answer | 1268 -> 2048 | yes / no | 55 |
| math500 | 46 | test/precalculus/285.json | correct -> no-answer | 927 -> 2048 | yes / no | 40 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 868 | yes / yes | 20 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 883 | yes / yes | 14 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 474 | no / yes | 14 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 564 | yes / yes | 14 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 227 | yes / yes | 6 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 610 | yes / yes | 13 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 643 | no / yes | 17 |
| math500 | 134 | test/intermediate_algebra/1126.json | correct -> no-answer | 976 -> 2048 | yes / no | 40 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1673 | no / yes | 40 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> no-answer | 1447 -> 2048 | yes / no | 44 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 33 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1217 -> 1410 | yes / yes | 39 |
| math500 | 180 | test/prealgebra/1908.json | correct -> wrong | 557 -> 334 | yes / yes | 10 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1612 | yes / yes | 37 |
| math500 | 222 | test/geometry/547.json | correct -> wrong | 500 -> 558 | yes / yes | 14 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 726 -> 577 | yes / yes | 9 |
| math500 | 245 | test/intermediate_algebra/1210.json | correct -> wrong | 1316 -> 1195 | yes / yes | 17 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 518 | yes / yes | 8 |
| math500 | 274 | test/geometry/686.json | wrong -> correct | 1446 -> 892 | yes / yes | 24 |
| math500 | 282 | test/algebra/1184.json | correct -> no-answer | 340 -> 2048 | yes / no | 7 |
| math500 | 285 | test/intermediate_algebra/1411.json | correct -> no-answer | 1473 -> 2048 | yes / no | 35 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1302 | yes / yes | 19 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 716 -> 1151 | yes / yes | 31 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 545 -> 934 | yes / yes | 26 |
| math500 | 317 | test/intermediate_algebra/2152.json | correct -> wrong | 1837 -> 1532 | yes / yes | 44 |
| math500 | 323 | test/counting_and_probability/870.json | correct -> wrong | 2048 -> 800 | no / yes | 23 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1022 -> 349 | yes / yes | 9 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 293 | yes / yes | 9 |
| math500 | 358 | test/intermediate_algebra/860.json | correct -> wrong | 574 -> 489 | yes / yes | 14 |
| math500 | 359 | test/intermediate_algebra/1407.json | correct -> wrong | 712 -> 793 | yes / yes | 15 |
| math500 | 365 | test/number_theory/820.json | correct -> wrong | 1451 -> 1349 | yes / yes | 36 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 347 | yes / yes | 6 |
| math500 | 372 | test/geometry/846.json | wrong -> correct | 910 -> 856 | yes / yes | 23 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 636 | yes / yes | 12 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 723 -> 842 | yes / yes | 25 |
| math500 | 398 | test/prealgebra/1991.json | correct -> wrong | 566 -> 547 | yes / yes | 11 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 691 | no / yes | 11 |
| math500 | 419 | test/precalculus/145.json | no-answer -> correct | 2048 -> 1516 | no / yes | 24 |
| math500 | 423 | test/number_theory/1002.json | correct -> wrong | 946 -> 1107 | yes / yes | 17 |
| math500 | 432 | test/intermediate_algebra/1462.json | no-answer -> correct | 2048 -> 1625 | no / yes | 25 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 57 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 1866 | no / yes | 34 |
| math500 | 475 | test/counting_and_probability/1003.json | no-answer -> correct | 2048 -> 1931 | no / yes | 45 |
| math500 | 491 | test/prealgebra/1128.json | wrong -> correct | 426 -> 529 | yes / yes | 12 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 649 | no / yes | 7 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1245 | yes / yes | 28 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 436 | yes / yes | 11 |
| humaneval | 67 | HumanEval/67 | failed -> passed | 469 -> 363 | yes / yes | 8 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 443 | yes / yes | 13 |
| humaneval | 77 | HumanEval/77 | failed -> passed | 354 -> 420 | yes / yes | 12 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 490 | yes / yes | 7 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 570 | yes / yes | 15 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 477 | yes / yes | 10 |
| humaneval | 101 | HumanEval/101 | failed -> passed | 318 -> 380 | yes / yes | 10 |
| humaneval | 108 | HumanEval/108 | failed -> passed | 540 -> 387 | yes / yes | 10 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 683 | yes / yes | 11 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 689 | yes / yes | 20 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 605 | yes / yes | 9 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 847 | yes / yes | 19 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 437 | yes / yes | 10 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 407 | yes / yes | 11 |
| mbpp | 0 | 11 | failed -> passed | 408 -> 325 | yes / yes | 8 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 1531 | yes / yes | 44 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 327 | yes / yes | 10 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 637 | yes / yes | 18 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 215 | yes / yes | 5 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 332 | yes / yes | 10 |
| mbpp | 64 | 123 | failed -> passed | 437 -> 392 | yes / yes | 12 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 480 | yes / yes | 8 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 357 | yes / yes | 7 |
| mbpp | 88 | 164 | passed -> failed | 500 -> 492 | yes / yes | 11 |
| mbpp | 101 | 228 | failed -> passed | 556 -> 435 | yes / yes | 12 |
| mbpp | 114 | 245 | passed -> failed | 602 -> 680 | yes / yes | 17 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 297 | yes / yes | 7 |
| mbpp | 156 | 293 | passed -> failed | 448 -> 401 | yes / yes | 12 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 307 | yes / yes | 9 |
| mbpp | 173 | 388 | failed -> passed | 249 -> 262 | yes / yes | 5 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 288 | yes / yes | 6 |
| mbpp | 179 | 394 | passed -> failed | 183 -> 188 | yes / yes | 6 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 166 | yes / yes | 5 |
| mbpp | 204 | 422 | passed -> failed | 260 -> 253 | yes / yes | 4 |
| mbpp | 215 | 434 | failed -> passed | 257 -> 218 | yes / yes | 6 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 253 | yes / yes | 5 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 261 | yes / yes | 8 |

### omega-rank-k1-m2-ledger (159: 63 rule only, 96 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 234 | yes / yes | 6 |
| gsm8k | 70 | - | correct -> wrong | 347 -> 270 | yes / yes | 8 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 284 | yes / yes | 7 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 738 | yes / yes | 20 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 302 | yes / yes | 8 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 321 | yes / yes | 9 |
| gsm8k | 154 | - | correct -> wrong | 302 -> 382 | yes / yes | 8 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 578 | yes / yes | 13 |
| gsm8k | 162 | - | wrong -> correct | 446 -> 336 | yes / yes | 9 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 321 | yes / yes | 10 |
| gsm8k | 307 | - | correct -> wrong | 371 -> 367 | yes / yes | 8 |
| gsm8k | 340 | - | wrong -> correct | 435 -> 350 | yes / yes | 11 |
| gsm8k | 353 | - | wrong -> correct | 335 -> 265 | yes / yes | 8 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 403 | yes / yes | 9 |
| gsm8k | 428 | - | wrong -> correct | 466 -> 455 | yes / yes | 12 |
| gsm8k | 439 | - | correct -> wrong | 485 -> 282 | yes / yes | 9 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 405 | yes / yes | 11 |
| gsm8k | 450 | - | wrong -> correct | 633 -> 515 | yes / yes | 15 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 478 | yes / yes | 12 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 221 | yes / yes | 5 |
| gsm8k | 527 | - | correct -> wrong | 416 -> 409 | yes / yes | 9 |
| gsm8k | 547 | - | correct -> wrong | 265 -> 283 | yes / yes | 7 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 117 | yes / yes | 3 |
| gsm8k | 576 | - | wrong -> correct | 325 -> 371 | yes / yes | 4 |
| gsm8k | 584 | - | correct -> wrong | 373 -> 438 | yes / yes | 12 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 273 | yes / yes | 7 |
| gsm8k | 607 | - | wrong -> correct | 339 -> 378 | yes / yes | 10 |
| gsm8k | 610 | - | correct -> wrong | 295 -> 283 | yes / yes | 5 |
| gsm8k | 611 | - | correct -> wrong | 425 -> 410 | yes / yes | 9 |
| gsm8k | 660 | - | correct -> unparsed | 317 -> 850 | yes / yes | 25 |
| gsm8k | 675 | - | wrong -> correct | 564 -> 499 | yes / yes | 14 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 172 | yes / yes | 3 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 376 | yes / yes | 8 |
| gsm8k | 734 | - | correct -> wrong | 301 -> 263 | yes / yes | 7 |
| gsm8k | 763 | - | correct -> wrong | 255 -> 387 | yes / yes | 11 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 270 | yes / yes | 8 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 302 | yes / yes | 7 |
| gsm8k | 821 | - | wrong -> correct | 343 -> 305 | yes / yes | 9 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 387 | yes / yes | 10 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 250 | yes / yes | 5 |
| gsm8k | 852 | - | wrong -> correct | 456 -> 352 | yes / yes | 6 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 581 | yes / yes | 14 |
| gsm8k | 969 | - | correct -> wrong | 232 -> 209 | yes / yes | 6 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 469 | yes / yes | 12 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 278 | yes / yes | 8 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 337 | yes / yes | 11 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 258 | yes / yes | 7 |
| gsm8k | 1089 | - | correct -> wrong | 247 -> 294 | yes / yes | 9 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 326 | yes / yes | 8 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 290 | yes / yes | 7 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 466 | yes / yes | 11 |
| gsm8k | 1166 | - | no-answer -> correct | 2048 -> 776 | no / yes | 22 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 291 | yes / yes | 8 |
| gsm8k | 1201 | - | wrong -> correct | 370 -> 885 | yes / yes | 25 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 297 | yes / yes | 8 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 325 | yes / yes | 10 |
| gsm8k | 1247 | - | correct -> wrong | 241 -> 262 | yes / yes | 4 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 393 | yes / yes | 10 |
| gsm8k | 1273 | - | correct -> wrong | 316 -> 324 | yes / yes | 10 |
| gsm8k | 1288 | - | correct -> wrong | 415 -> 386 | yes / yes | 10 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1105 -> 1038 | yes / yes | 9 |
| math500 | 50 | test/number_theory/1055.json | correct -> wrong | 1152 -> 1320 | yes / yes | 32 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 896 | yes / yes | 24 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 1111 | yes / yes | 24 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 484 | no / yes | 11 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 391 | yes / yes | 11 |
| math500 | 82 | test/algebra/2700.json | correct -> no-answer | 1122 -> 2048 | yes / no | 46 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 731 | yes / yes | 17 |
| math500 | 108 | test/intermediate_algebra/894.json | no-answer -> correct | 2048 -> 1924 | no / yes | 40 |
| math500 | 109 | test/precalculus/44.json | correct -> wrong | 1499 -> 1452 | yes / yes | 10 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 858 -> 2048 | yes / no | 34 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 646 | no / yes | 18 |
| math500 | 130 | test/number_theory/753.json | correct -> wrong | 603 -> 545 | yes / yes | 15 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1872 | no / yes | 39 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> wrong | 1447 -> 1490 | yes / yes | 22 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 49 |
| math500 | 163 | test/algebra/2517.json | correct -> no-answer | 1757 -> 2048 | yes / no | 30 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1355 -> 1187 | yes / yes | 20 |
| math500 | 180 | test/prealgebra/1908.json | correct -> wrong | 557 -> 311 | yes / yes | 9 |
| math500 | 190 | test/counting_and_probability/51.json | correct -> wrong | 485 -> 542 | yes / yes | 12 |
| math500 | 194 | test/intermediate_algebra/2196.json | correct -> no-answer | 1419 -> 2048 | yes / no | 36 |
| math500 | 216 | test/prealgebra/1436.json | correct -> wrong | 447 -> 501 | yes / yes | 13 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1444 | yes / yes | 34 |
| math500 | 220 | test/prealgebra/1961.json | correct -> wrong | 396 -> 390 | yes / yes | 9 |
| math500 | 222 | test/geometry/547.json | correct -> no-answer | 500 -> 2048 | yes / no | 30 |
| math500 | 232 | test/intermediate_algebra/1354.json | wrong -> correct | 861 -> 749 | yes / yes | 19 |
| math500 | 239 | test/geometry/229.json | wrong -> correct | 2033 -> 1586 | yes / yes | 41 |
| math500 | 245 | test/intermediate_algebra/1210.json | correct -> wrong | 1316 -> 1205 | yes / yes | 18 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 445 | yes / yes | 13 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1296 | yes / yes | 24 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 545 -> 1902 | yes / yes | 39 |
| math500 | 307 | test/precalculus/695.json | correct -> wrong | 819 -> 660 | yes / yes | 17 |
| math500 | 317 | test/intermediate_algebra/2152.json | correct -> wrong | 1837 -> 1885 | yes / yes | 46 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 781 | yes / yes | 15 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1022 -> 296 | yes / yes | 6 |
| math500 | 332 | test/intermediate_algebra/190.json | correct -> no-answer | 1517 -> 2048 | yes / no | 51 |
| math500 | 339 | test/intermediate_algebra/1566.json | correct -> no-answer | 1017 -> 2048 | yes / no | 55 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 312 | yes / yes | 9 |
| math500 | 358 | test/intermediate_algebra/860.json | correct -> wrong | 574 -> 589 | yes / yes | 8 |
| math500 | 365 | test/number_theory/820.json | correct -> no-answer | 1451 -> 2048 | yes / no | 46 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 354 | yes / yes | 9 |
| math500 | 372 | test/geometry/846.json | wrong -> correct | 910 -> 904 | yes / yes | 24 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 658 | yes / yes | 16 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 723 -> 619 | yes / yes | 16 |
| math500 | 412 | test/intermediate_algebra/2146.json | correct -> no-answer | 1418 -> 2048 | yes / no | 56 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 713 | no / yes | 11 |
| math500 | 423 | test/number_theory/1002.json | correct -> wrong | 946 -> 1110 | yes / yes | 20 |
| math500 | 446 | test/algebra/2430.json | correct -> no-answer | 699 -> 2048 | yes / no | 47 |
| math500 | 448 | test/number_theory/1000.json | correct -> wrong | 638 -> 1175 | yes / yes | 17 |
| math500 | 456 | test/intermediate_algebra/1102.json | correct -> wrong | 846 -> 905 | yes / yes | 18 |
| math500 | 466 | test/precalculus/703.json | correct -> wrong | 1525 -> 1948 | yes / yes | 48 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 263 -> 302 | yes / yes | 9 |
| math500 | 474 | test/intermediate_algebra/752.json | correct -> no-answer | 609 -> 2048 | yes / no | 38 |
| math500 | 475 | test/counting_and_probability/1003.json | no-answer -> correct | 2048 -> 1754 | no / yes | 35 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1444 -> 2048 | yes / no | 22 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1404 | yes / yes | 26 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 430 | yes / yes | 10 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 433 | yes / yes | 13 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 346 | yes / yes | 8 |
| humaneval | 64 | HumanEval/64 | failed -> passed | 491 -> 481 | yes / yes | 12 |
| humaneval | 67 | HumanEval/67 | failed -> passed | 469 -> 364 | yes / yes | 9 |
| humaneval | 70 | HumanEval/70 | passed -> failed | 363 -> 466 | yes / yes | 14 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 457 | yes / yes | 10 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 490 | yes / yes | 7 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 662 | yes / yes | 18 |
| humaneval | 93 | HumanEval/93 | passed -> failed | 670 -> 394 | yes / yes | 12 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 412 | yes / yes | 10 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 567 -> 442 | yes / yes | 10 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 673 | yes / yes | 7 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 408 | yes / yes | 11 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 541 | yes / yes | 10 |
| humaneval | 127 | HumanEval/127 | failed -> passed | 523 -> 585 | yes / yes | 12 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 920 | yes / yes | 27 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 436 | yes / yes | 11 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 570 | yes / yes | 11 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 497 | yes / yes | 15 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 329 | yes / yes | 10 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 567 | yes / yes | 17 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 215 | yes / yes | 5 |
| mbpp | 55 | 109 | passed -> failed | 478 -> 496 | yes / yes | 15 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 275 | yes / yes | 9 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 482 | yes / yes | 15 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 357 | yes / yes | 10 |
| mbpp | 88 | 164 | passed -> failed | 500 -> 660 | yes / yes | 18 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 401 | yes / yes | 12 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 363 | yes / yes | 10 |
| mbpp | 156 | 293 | passed -> failed | 448 -> 610 | yes / yes | 18 |
| mbpp | 173 | 388 | failed -> passed | 249 -> 262 | yes / yes | 5 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 268 | yes / yes | 6 |
| mbpp | 179 | 394 | passed -> failed | 183 -> 219 | yes / yes | 7 |
| mbpp | 186 | 401 | passed -> failed | 454 -> 430 | yes / yes | 9 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 164 | yes / yes | 4 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 365 | yes / yes | 10 |
| mbpp | 204 | 422 | passed -> failed | 260 -> 280 | yes / yes | 6 |
| mbpp | 205 | 424 | failed -> passed | 187 -> 206 | yes / yes | 6 |
| mbpp | 215 | 434 | failed -> passed | 257 -> 218 | yes / yes | 7 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 250 | yes / yes | 5 |
| mbpp | 239 | 459 | passed -> failed | 257 -> 251 | yes / yes | 8 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 251 | yes / yes | 8 |

## 8. Each arm against the reference rule `delta-4-k1-m2-ledger` (paired)

diff = arm - `delta-4-k1-m2-ledger`, in points; ratios are arm over `delta-4-k1-m2-ledger`. The statistics are the ones of sections 3 and 5 (paired percentile bootstrap over prompts, stratified by set for the pooled row; exact McNemar). The O1 rounds criterion of proposal section 5 is a rounds ratio of at most x0.97 against the best fixed rule at the same admission rate (section 9 shows the rates).

### judge-A_v against delta-4-k1-m2-ledger: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1197 (90.8%) | 1206 (91.4%) | -0.7 | [-1.9, +0.5] | 1169 | 28 | 37 | 85 | 0.321 |
| math500 | 500 | 396 (79.2%) | 403 (80.6%) | -1.4 | [-4.4, +1.6] | 371 | 25 | 32 | 72 | 0.427 |
| humaneval | 164 | 140 (85.4%) | 140 (85.4%) | +0.0 | [-3.0, +3.0] | 137 | 3 | 3 | 21 | 1.000 |
| mbpp | 257 | 157 (61.1%) | 161 (62.6%) | -1.6 | [-4.7, +1.6] | 151 | 6 | 10 | 90 | 0.454 |
| **pooled** | 2240 | 1890 (84.4%) | 1910 (85.3%) | -0.9 | [-2.0, +0.2] | 1828 | 62 | 82 | 268 | 0.113 |

### judge-A_v against delta-4-k1-m2-ledger: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 7.059 | 7.069 | x1.001 [0.993, 1.011] | x1.005 [0.987, 1.022] | x1.006 [0.987, 1.024] | 2.34 | 2.22 | 0.00458 | 0.00574 |
| math500 | 500 | 8.914 | 8.861 | x0.994 [0.981, 1.008] | x1.001 [0.974, 1.029] | x0.995 [0.970, 1.021] | 2.06 | 1.89 | 0.00265 | 0.00307 |
| humaneval | 164 | 7.429 | 7.542 | x1.015 [0.991, 1.045] | x1.005 [0.974, 1.041] | x1.020 [0.982, 1.076] | 2.27 | 2.18 | 0.00437 | 0.00553 |
| mbpp | 257 | 6.433 | 6.544 | x1.017 [0.997, 1.042] | x1.028 [0.992, 1.067] | x1.046 [1.005, 1.095] | 2.49 | 2.52 | 0.00504 | 0.00714 |
| **pooled** | 2240 | 7.693 | 7.694 | x1.000 [0.993, 1.008] | x1.006 [0.992, 1.020] | x1.006 [0.992, 1.020] | 2.23 | 2.11 | 0.00380 | 0.00474 |

### judge-B_v against delta-4-k1-m2-ledger: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1192 (90.4%) | 1206 (91.4%) | -1.1 | [-2.1, +0.0] | 1173 | 19 | 33 | 94 | 0.070 |
| math500 | 500 | 400 (80.0%) | 403 (80.6%) | -0.6 | [-3.2, +2.0] | 380 | 20 | 23 | 77 | 0.761 |
| humaneval | 164 | 141 (86.0%) | 140 (85.4%) | +0.6 | [-2.4, +3.7] | 137 | 4 | 3 | 20 | 1.000 |
| mbpp | 257 | 162 (63.0%) | 161 (62.6%) | +0.4 | [-2.3, +3.1] | 155 | 7 | 6 | 89 | 1.000 |
| **pooled** | 2240 | 1895 (84.6%) | 1910 (85.3%) | -0.7 | [-1.6, +0.3] | 1845 | 50 | 65 | 280 | 0.191 |

### judge-B_v against delta-4-k1-m2-ledger: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 7.059 | 7.050 | x0.999 [0.990, 1.009] | x1.025 [1.007, 1.043] | x1.024 [1.002, 1.046] | 2.34 | 2.24 | 0.00458 | 0.00583 |
| math500 | 500 | 8.914 | 8.902 | x0.999 [0.986, 1.012] | x1.003 [0.976, 1.030] | x1.001 [0.975, 1.028] | 2.06 | 2.00 | 0.00265 | 0.00321 |
| humaneval | 164 | 7.429 | 7.363 | x0.991 [0.970, 1.013] | x1.047 [1.003, 1.099] | x1.037 [0.988, 1.104] | 2.27 | 2.11 | 0.00437 | 0.00552 |
| mbpp | 257 | 6.433 | 6.404 | x0.996 [0.968, 1.030] | x1.041 [0.997, 1.099] | x1.036 [0.992, 1.095] | 2.49 | 2.36 | 0.00504 | 0.00668 |
| **pooled** | 2240 | 7.693 | 7.665 | x0.996 [0.989, 1.004] | x1.020 [1.006, 1.035] | x1.016 [1.001, 1.032] | 2.23 | 2.14 | 0.00380 | 0.00480 |

### omega-rank-k1-m2-ledger against delta-4-k1-m2-ledger: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1208 (91.6%) | 1206 (91.4%) | +0.2 | [-0.9, +1.2] | 1180 | 28 | 26 | 85 | 0.892 |
| math500 | 500 | 387 (77.4%) | 403 (80.6%) | -3.2 | [-6.0, -0.4] | 368 | 19 | 35 | 78 | 0.040 |
| humaneval | 164 | 135 (82.3%) | 140 (85.4%) | -3.0 | [-6.1, +0.0] | 134 | 1 | 6 | 23 | 0.125 |
| mbpp | 257 | 157 (61.1%) | 161 (62.6%) | -1.6 | [-4.7, +1.6] | 151 | 6 | 10 | 90 | 0.454 |
| **pooled** | 2240 | 1887 (84.2%) | 1910 (85.3%) | -1.0 | [-2.0, -0.0] | 1833 | 54 | 77 | 276 | 0.054 |

### omega-rank-k1-m2-ledger against delta-4-k1-m2-ledger: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 7.059 | 7.059 | x1.000 [0.991, 1.008] | x0.987 [0.969, 1.005] | x0.987 [0.968, 1.005] | 2.34 | 2.30 | 0.00458 | 0.00494 |
| math500 | 500 | 8.914 | 8.989 | x1.008 [0.995, 1.021] | x1.024 [0.999, 1.049] | x1.033 [1.008, 1.057] | 2.06 | 2.03 | 0.00265 | 0.00279 |
| humaneval | 164 | 7.429 | 7.475 | x1.006 [0.988, 1.024] | x0.984 [0.955, 1.014] | x0.990 [0.971, 1.011] | 2.27 | 2.26 | 0.00437 | 0.00480 |
| mbpp | 257 | 6.433 | 6.709 | x1.043 [1.013, 1.079] | x1.011 [0.975, 1.052] | x1.054 [0.998, 1.122] | 2.49 | 2.45 | 0.00504 | 0.00585 |
| **pooled** | 2240 | 7.693 | 7.766 | x1.009 [1.002, 1.017] | x1.002 [0.989, 1.015] | x1.012 [0.998, 1.026] | 2.23 | 2.19 | 0.00380 | 0.00410 |

## 9. Admission rate per arm: is the online rate matched to the reference?

Admissions per 100 committed tokens on all prompts of each arm (paired with strict). The judge thresholds match the D1 dev count of the gate at 4 nats; this table shows the online rate on the full sets, under the ledger and with up to 2 admissions per block. Last column: pooled rate / the rate of the reference.

| arm | gsm8k | math500 | humaneval | mbpp | pooled | mean omega | KL-eq/token | rate / reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | 2.34 | 2.06 | 2.27 | 2.49 | 2.23 | 3.23 | 0.00380 | x1.000 |
| judge-A_v | 2.22 | 1.89 | 2.18 | 2.52 | 2.11 | 3.61 | 0.00474 | x0.943 |
| judge-B_v | 2.24 | 2.00 | 2.11 | 2.36 | 2.14 | 3.18 | 0.00480 | x0.959 |
| omega-rank-k1-m2-ledger | 2.30 | 2.03 | 2.26 | 2.45 | 2.19 | 3.63 | 0.00410 | x0.983 |

## 10. Gates and the O1 rounds criteria (computed; the decision is not made here)

- Gate 2: accuracy diff against strict >= -1 point on each set (point estimate).
- Gate 4: length ratio against strict <= x1.05 on each set.
- Gate 1 (proxy): pooled admissions per 100 committed tokens <= 2.8 on the full sets (gate 1 is defined on the dev prompts).
- O1 against strict: rounds ratio <= x0.90 with the upper 95% bound < 0.95.
- O1 against `delta-4-k1-m2-ledger`: rounds ratio <= x0.97 (point), and the upper 95% bound below 1 and below 0.97.
- Gate 3 (paired dev correctness) is not measured by this script. Gate 5 (judge time <= 2% of the round time) comes from the speed report.

| arm | gate 2 (worst set diff) | gate 4 (worst set length) | gate 1 proxy (adm/100) | rounds vs strict [95% CI] | O1 vs strict | rounds vs delta-4-k1-m2-ledger [95% CI] | <= x0.97 | CI < 1 | CI < 0.97 | acc diff vs delta-4-k1-m2-ledger [95% CI] (pts) |
|---|---|---|---|---|---|---|---|---|---|---|
| delta-4-k1-m2-ledger | no (-1.2) | yes (x0.987) | yes (2.23) | x0.866 [0.854, 0.878] | yes | reference | - | - | - | - |
| judge-A_v | no (-2.3) | yes (x0.993) | yes (2.11) | x0.871 [0.858, 0.884] | yes | x1.006 [0.992, 1.020] | no | no | no | -0.9 [-2.0, +0.2] |
| judge-B_v | no (-1.4) | yes (x1.010) | yes (2.14) | x0.883 [0.869, 0.898] | yes | x1.020 [1.006, 1.035] | no | no | no | -0.7 [-1.6, +0.3] |
| omega-rank-k1-m2-ledger | no (-4.3) | yes (x1.015) | yes (2.19) | x0.868 [0.855, 0.881] | yes | x1.002 [0.989, 1.015] | no | no | no | -1.0 [-2.0, -0.0] |

O1 also needs gate 3 and gate 5 and the paired dev check; O2 holds when a fixed or value-gated rule passes the gates at rounds <= x0.92 and the judge adds less than 3%. The omega-rank arm is a post-hoc control (not pre-registered): it shows how much of a judge gain a plain rank by omega gives at the same rate.
