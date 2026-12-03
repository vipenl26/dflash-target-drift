# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-29 23:26 UTC / 2026-11-30 04:56 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/dspark-relax-3090/grade-input`. Strict arm: `strict`. Rule arms: `delta-4-k1-m2-ledger`, `auf-delta4`, `dspark-base-strict`, `dspark-g4`, `dspark-d4`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`, `delta-4-k1-m2-ledger`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 13440 (12294 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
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
| auf-delta4 | 1319/1319 [1318] | 500/500 [443] | 164/164 [163] | 257/257 [257] | 2240/2240 [2181] |
| dspark-base-strict | 1319/1319 [1318] | 500/500 [448] | 164/164 [163] | 257/257 [254] | 2240/2240 [2183] |
| dspark-g4 | 1319/1319 [1317] | 500/500 [445] | 164/164 [164] | 257/257 [254] | 2240/2240 [2180] |
| dspark-d4 | 1319/1319 [1318] | 500/500 [444] | 164/164 [164] | 257/257 [254] | 2240/2240 [2180] |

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
| auf-delta4 | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| dspark-base-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| dspark-g4 | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| dspark-g4 | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| dspark-g4 | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| dspark-g4 | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |
| dspark-d4 | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| dspark-d4 | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| dspark-d4 | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| dspark-d4 | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1316 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 421 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 164 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 253 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2154 |
| auf-delta4 | gsm8k | 1319 | 0 | 0 | 1316 |
| auf-delta4 | math500 | 500 | 0 | 0 | 424 |
| auf-delta4 | humaneval | 164 | 0 | 0 | 163 |
| auf-delta4 | mbpp | 257 | 0 | 0 | 254 |
| auf-delta4 | **pooled** | 2240 | 0 | 0 | 2157 |
| dspark-base-strict | gsm8k | 1319 | 0 | 0 | 1316 |
| dspark-base-strict | math500 | 500 | 0 | 0 | 428 |
| dspark-base-strict | humaneval | 164 | 0 | 0 | 163 |
| dspark-base-strict | mbpp | 257 | 0 | 0 | 252 |
| dspark-base-strict | **pooled** | 2240 | 0 | 0 | 2159 |
| dspark-g4 | gsm8k | 1319 | 0 | 0 | 1315 |
| dspark-g4 | math500 | 500 | 0 | 0 | 423 |
| dspark-g4 | humaneval | 164 | 0 | 0 | 164 |
| dspark-g4 | mbpp | 257 | 0 | 0 | 251 |
| dspark-g4 | **pooled** | 2240 | 0 | 0 | 2153 |
| dspark-d4 | gsm8k | 1319 | 0 | 0 | 1316 |
| dspark-d4 | math500 | 500 | 0 | 0 | 422 |
| dspark-d4 | humaneval | 164 | 0 | 0 | 164 |
| dspark-d4 | mbpp | 257 | 0 | 0 | 252 |
| dspark-d4 | **pooled** | 2240 | 0 | 0 | 2154 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| delta-4-k1-m2-ledger | 1201/1319 (91.1%) | 394/500 (78.8%) | 135/164 (82.3%) | 159/257 (61.9%) | 1889/2240 (84.3%) |
| auf-delta4 | 1208/1319 (91.6%) | 399/500 (79.8%) | 132/164 (80.5%) | 164/257 (63.8%) | 1903/2240 (85.0%) |
| dspark-base-strict | 1214/1319 (92.0%) | 404/500 (80.8%) | 142/164 (86.6%) | 159/257 (61.9%) | 1919/2240 (85.7%) |
| dspark-g4 | 1211/1319 (91.8%) | 394/500 (78.8%) | 140/164 (85.4%) | 165/257 (64.2%) | 1910/2240 (85.3%) |
| dspark-d4 | 1205/1319 (91.4%) | 400/500 (80.0%) | 138/164 (84.1%) | 165/257 (64.2%) | 1908/2240 (85.2%) |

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
| auf-delta4 | gsm8k | correct: 1208, no-answer: 1, unparsed: 1, wrong: 109 |
| auf-delta4 | math500 | correct: 399, no-answer: 57, wrong: 44 |
| auf-delta4 | humaneval | failed: 32, passed: 132 |
| auf-delta4 | mbpp | failed: 93, passed: 164 |
| dspark-base-strict | gsm8k | correct: 1214, no-answer: 1, unparsed: 3, wrong: 101 |
| dspark-base-strict | math500 | correct: 404, no-answer: 49, wrong: 47 |
| dspark-base-strict | humaneval | failed: 22, passed: 142 |
| dspark-base-strict | mbpp | failed: 96, no-code: 2, passed: 159 |
| dspark-g4 | gsm8k | correct: 1211, no-answer: 2, unparsed: 3, wrong: 103 |
| dspark-g4 | math500 | correct: 394, no-answer: 54, wrong: 52 |
| dspark-g4 | humaneval | failed: 24, passed: 140 |
| dspark-g4 | mbpp | failed: 89, no-code: 2, passed: 165, syntax-error: 1 |
| dspark-d4 | gsm8k | correct: 1205, unparsed: 2, wrong: 112 |
| dspark-d4 | math500 | correct: 400, no-answer: 54, wrong: 46 |
| dspark-d4 | humaneval | failed: 26, passed: 138 |
| dspark-d4 | mbpp | failed: 90, no-code: 2, passed: 165 |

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

### dspark-g4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1211 (91.8%) | 1214 (92.0%) | -0.2 | [-1.6, +1.1] | 1173 | 38 | 41 | 67 | 0.822 |
| math500 | 500 | 394 (78.8%) | 394 (78.8%) | +0.0 | [-3.0, +3.0] | 366 | 28 | 28 | 78 | 1.000 |
| humaneval | 164 | 140 (85.4%) | 140 (85.4%) | +0.0 | [-4.3, +4.3] | 134 | 6 | 6 | 18 | 1.000 |
| mbpp | 257 | 165 (64.2%) | 160 (62.3%) | +1.9 | [-1.2, +5.1] | 154 | 11 | 6 | 86 | 0.332 |
| **pooled** | 2240 | 1910 (85.3%) | 1908 (85.2%) | +0.1 | [-1.0, +1.2] | 1827 | 83 | 81 | 249 | 0.938 |

### dspark-g4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1315 | 1209 (91.9%) | 1213 (92.2%) | -0.3 | [-1.6, +1.0] | 1173 | 36 | 40 | 66 | 0.731 |
| math500 | 423 | 385 (91.0%) | 385 (91.0%) | +0.0 | [-2.8, +2.8] | 366 | 19 | 19 | 19 | 1.000 |
| humaneval | 164 | 140 (85.4%) | 140 (85.4%) | +0.0 | [-4.3, +4.3] | 134 | 6 | 6 | 18 | 1.000 |
| mbpp | 251 | 164 (65.3%) | 159 (63.3%) | +2.0 | [-0.8, +5.2] | 154 | 10 | 5 | 82 | 0.302 |
| **pooled** | 2153 | 1898 (88.2%) | 1897 (88.1%) | +0.0 | [-1.1, +1.1] | 1827 | 71 | 70 | 185 | 1.000 |

### dspark-d4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1205 (91.4%) | 1214 (92.0%) | -0.7 | [-1.9, +0.5] | 1176 | 29 | 38 | 76 | 0.328 |
| math500 | 500 | 400 (80.0%) | 394 (78.8%) | +1.2 | [-1.6, +4.0] | 371 | 29 | 23 | 77 | 0.488 |
| humaneval | 164 | 138 (84.1%) | 140 (85.4%) | -1.2 | [-6.1, +3.7] | 131 | 7 | 9 | 17 | 0.804 |
| mbpp | 257 | 165 (64.2%) | 160 (62.3%) | +1.9 | [-1.6, +5.4] | 152 | 13 | 8 | 84 | 0.383 |
| **pooled** | 2240 | 1908 (85.2%) | 1908 (85.2%) | +0.0 | [-1.1, +1.1] | 1830 | 78 | 78 | 254 | 1.000 |

### dspark-d4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1204 (91.5%) | 1213 (92.2%) | -0.7 | [-1.9, +0.5] | 1176 | 28 | 37 | 75 | 0.321 |
| math500 | 422 | 389 (92.2%) | 386 (91.5%) | +0.7 | [-1.9, +3.3] | 370 | 19 | 16 | 17 | 0.736 |
| humaneval | 164 | 138 (84.1%) | 140 (85.4%) | -1.2 | [-6.1, +3.7] | 131 | 7 | 9 | 17 | 0.804 |
| mbpp | 252 | 164 (65.1%) | 159 (63.1%) | +2.0 | [-1.2, +5.6] | 152 | 12 | 7 | 81 | 0.359 |
| **pooled** | 2154 | 1895 (88.0%) | 1898 (88.1%) | -0.1 | [-1.2, +0.9] | 1829 | 66 | 69 | 190 | 0.863 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-4-k1-m2-ledger: q = 7.5% (169 of 2240), MDE = 1.6 points.
- auf-delta4: q = 7.6% (171 of 2240), MDE = 1.6 points.
- dspark-base-strict: q = 2.7% (61 of 2240), MDE = 1.0 points.
- dspark-g4: q = 7.3% (164 of 2240), MDE = 1.6 points.
- dspark-d4: q = 7.0% (156 of 2240), MDE = 1.6 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-4-k1-m2-ledger | all paired | 2240 | -0.8 | [-2.0, +0.3] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2154 | -0.9 | [-2.0, +0.2] | no | no | yes |
| auf-delta4 | all paired | 2240 | -0.2 | [-1.4, +0.9] | no | yes | yes |
| auf-delta4 | both completed | 2157 | -0.3 | [-1.4, +0.8] | no | yes | yes |
| dspark-base-strict | all paired | 2240 | +0.5 | [-0.2, +1.2] | yes | yes | yes |
| dspark-base-strict | both completed | 2159 | +0.0 | [-0.6, +0.6] | yes | yes | yes |
| dspark-g4 | all paired | 2240 | +0.1 | [-1.0, +1.2] | no | yes | yes |
| dspark-g4 | both completed | 2153 | +0.0 | [-1.1, +1.1] | no | yes | yes |
| dspark-d4 | all paired | 2240 | +0.0 | [-1.1, +1.1] | no | yes | yes |
| dspark-d4 | both completed | 2154 | -0.1 | [-1.2, +0.9] | no | yes | yes |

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

### auf-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 7.877 | x1.261 [1.248, 1.273] | x0.785 [0.772, 0.799] | x0.991 [0.974, 1.008] | 2.33 | 3.71 | 0.00436 |
| math500 | 500 | 7.778 | 9.284 | x1.194 [1.176, 1.211] | x0.833 [0.807, 0.861] | x0.995 [0.965, 1.027] | 2.14 | 3.59 | 0.00276 |
| humaneval | 164 | 6.438 | 7.779 | x1.208 [1.172, 1.248] | x0.813 [0.767, 0.863] | x0.982 [0.927, 1.049] | 2.25 | 3.26 | 0.00414 |
| mbpp | 257 | 5.853 | 6.763 | x1.156 [1.121, 1.185] | x0.804 [0.766, 0.840] | x0.929 [0.875, 0.980] | 2.61 | 3.43 | 0.00527 |
| **pooled** | 2240 | 6.773 | 8.277 | x1.222 [1.213, 1.232] | x0.807 [0.794, 0.819] | x0.986 [0.971, 1.002] | 2.27 | 3.60 | 0.00375 |

Strict admissions on these prompts: 0 (expected 0).

### dspark-base-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.396 | x1.024 [1.015, 1.032] | x0.973 [0.961, 0.985] | x0.997 [0.984, 1.008] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 6.271 | x0.806 [0.795, 0.818] | x1.222 [1.194, 1.252] | x0.986 [0.967, 1.008] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 5.727 | x0.890 [0.869, 0.912] | x1.125 [1.073, 1.186] | x1.001 [0.955, 1.061] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 5.452 | x0.931 [0.907, 0.957] | x1.100 [1.053, 1.154] | x1.025 [0.973, 1.090] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 6.190 | x0.914 [0.906, 0.922] | x1.088 [1.075, 1.102] | x0.995 [0.983, 1.008] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

### dspark-g4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 7.472 | x1.196 [1.184, 1.208] | x0.834 [0.818, 0.850] | x0.998 [0.979, 1.017] | 4.27 | 1.77 | 0.00691 |
| math500 | 500 | 7.778 | 7.477 | x0.961 [0.943, 0.979] | x1.038 [1.003, 1.074] | x0.998 [0.970, 1.028] | 5.06 | 1.46 | 0.00671 |
| humaneval | 164 | 6.438 | 7.003 | x1.088 [1.057, 1.120] | x0.884 [0.835, 0.934] | x0.961 [0.914, 1.007] | 5.39 | 1.52 | 0.01027 |
| mbpp | 257 | 5.853 | 6.622 | x1.132 [1.087, 1.173] | x0.883 [0.825, 0.945] | x1.000 [0.915, 1.092] | 5.82 | 1.54 | 0.01142 |
| **pooled** | 2240 | 6.773 | 7.352 | x1.085 [1.075, 1.096] | x0.917 [0.900, 0.933] | x0.995 [0.979, 1.012] | 4.82 | 1.59 | 0.00748 |

Strict admissions on these prompts: 0 (expected 0).

### dspark-d4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 7.040 | x1.127 [1.117, 1.137] | x0.886 [0.870, 0.903] | x1.000 [0.981, 1.018] | 2.11 | 2.79 | 0.00312 |
| math500 | 500 | 7.778 | 6.969 | x0.896 [0.882, 0.910] | x1.118 [1.083, 1.156] | x1.003 [0.975, 1.032] | 2.07 | 2.55 | 0.00240 |
| humaneval | 164 | 6.438 | 6.419 | x0.997 [0.974, 1.020] | x0.953 [0.905, 1.004] | x0.950 [0.907, 0.992] | 2.42 | 2.52 | 0.00468 |
| mbpp | 257 | 5.853 | 6.061 | x1.036 [1.004, 1.067] | x0.968 [0.910, 1.030] | x1.003 [0.932, 1.080] | 2.56 | 2.61 | 0.00489 |
| **pooled** | 2240 | 6.773 | 6.862 | x1.013 [1.004, 1.022] | x0.984 [0.967, 1.001] | x0.997 [0.982, 1.013] | 2.15 | 2.65 | 0.00309 |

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

### dspark-g4 (164: 83 rule only, 81 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 70 | - | correct -> wrong | 347 -> 277 | yes / yes | 9 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 358 | yes / yes | 11 |
| gsm8k | 102 | - | correct -> wrong | 246 -> 297 | yes / yes | 25 |
| gsm8k | 138 | - | correct -> unparsed | 332 -> 348 | yes / yes | 19 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 257 | yes / yes | 10 |
| gsm8k | 162 | - | wrong -> correct | 448 -> 298 | yes / yes | 10 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 273 | yes / yes | 17 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 206 | yes / yes | 10 |
| gsm8k | 205 | - | correct -> wrong | 873 -> 732 | yes / yes | 70 |
| gsm8k | 241 | - | correct -> wrong | 292 -> 245 | yes / yes | 12 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 489 | yes / yes | 30 |
| gsm8k | 304 | - | wrong -> correct | 370 -> 396 | yes / yes | 15 |
| gsm8k | 357 | - | no-answer -> correct | 2048 -> 374 | no / yes | 25 |
| gsm8k | 369 | - | correct -> wrong | 423 -> 518 | yes / yes | 19 |
| gsm8k | 386 | - | wrong -> correct | 185 -> 241 | yes / yes | 9 |
| gsm8k | 407 | - | correct -> wrong | 305 -> 302 | yes / yes | 13 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 368 | yes / yes | 19 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 550 | no / yes | 64 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 376 | yes / yes | 10 |
| gsm8k | 439 | - | correct -> wrong | 522 -> 672 | yes / yes | 73 |
| gsm8k | 464 | - | correct -> wrong | 413 -> 363 | yes / yes | 33 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 387 | yes / yes | 26 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 642 | yes / yes | 62 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 226 | yes / yes | 8 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 298 | yes / yes | 11 |
| gsm8k | 547 | - | correct -> wrong | 304 -> 287 | yes / yes | 18 |
| gsm8k | 563 | - | correct -> wrong | 238 -> 273 | yes / yes | 19 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 410 | yes / yes | 15 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 400 | yes / yes | 11 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 382 | yes / yes | 15 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 305 | yes / yes | 10 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 367 | yes / yes | 16 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 427 | yes / yes | 15 |
| gsm8k | 607 | - | wrong -> correct | 317 -> 314 | yes / yes | 14 |
| gsm8k | 610 | - | correct -> wrong | 295 -> 270 | yes / yes | 8 |
| gsm8k | 611 | - | correct -> wrong | 400 -> 421 | yes / yes | 23 |
| gsm8k | 672 | - | correct -> wrong | 412 -> 375 | yes / yes | 25 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 460 | yes / yes | 49 |
| gsm8k | 687 | - | correct -> no-answer | 406 -> 2048 | yes / no | 91 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 223 | yes / yes | 10 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 389 | yes / yes | 30 |
| gsm8k | 725 | - | correct -> wrong | 238 -> 570 | yes / yes | 24 |
| gsm8k | 763 | - | correct -> wrong | 288 -> 546 | yes / yes | 35 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 416 | yes / yes | 25 |
| gsm8k | 813 | - | correct -> wrong | 386 -> 315 | yes / yes | 16 |
| gsm8k | 821 | - | correct -> wrong | 529 -> 375 | yes / yes | 27 |
| gsm8k | 827 | - | wrong -> correct | 465 -> 375 | yes / yes | 24 |
| gsm8k | 830 | - | wrong -> correct | 472 -> 464 | yes / yes | 18 |
| gsm8k | 831 | - | correct -> wrong | 432 -> 487 | yes / yes | 39 |
| gsm8k | 840 | - | wrong -> correct | 389 -> 339 | yes / yes | 18 |
| gsm8k | 843 | - | wrong -> correct | 253 -> 253 | yes / yes | 5 |
| gsm8k | 847 | - | wrong -> correct | 447 -> 393 | yes / yes | 26 |
| gsm8k | 852 | - | wrong -> correct | 460 -> 473 | yes / yes | 35 |
| gsm8k | 926 | - | wrong -> correct | 581 -> 592 | yes / yes | 49 |
| gsm8k | 942 | - | correct -> wrong | 365 -> 318 | yes / yes | 33 |
| gsm8k | 943 | - | correct -> wrong | 344 -> 362 | yes / yes | 26 |
| gsm8k | 961 | - | correct -> wrong | 134 -> 295 | yes / yes | 18 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 262 | yes / yes | 11 |
| gsm8k | 991 | - | correct -> wrong | 714 -> 498 | yes / yes | 25 |
| gsm8k | 1016 | - | wrong -> correct | 396 -> 301 | yes / yes | 20 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 409 | yes / yes | 34 |
| gsm8k | 1025 | - | correct -> wrong | 281 -> 721 | yes / yes | 77 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 246 | yes / yes | 14 |
| gsm8k | 1032 | - | correct -> wrong | 265 -> 290 | yes / yes | 14 |
| gsm8k | 1056 | - | wrong -> correct | 365 -> 350 | yes / yes | 25 |
| gsm8k | 1059 | - | wrong -> correct | 239 -> 262 | yes / yes | 8 |
| gsm8k | 1070 | - | correct -> wrong | 435 -> 296 | yes / yes | 15 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 275 | yes / yes | 14 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 383 | yes / yes | 16 |
| gsm8k | 1089 | - | correct -> wrong | 276 -> 273 | yes / yes | 14 |
| gsm8k | 1105 | - | correct -> wrong | 547 -> 474 | yes / yes | 30 |
| gsm8k | 1119 | - | wrong -> correct | 429 -> 372 | yes / yes | 30 |
| gsm8k | 1217 | - | correct -> wrong | 457 -> 371 | yes / yes | 34 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 337 | yes / yes | 22 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 314 | yes / yes | 12 |
| gsm8k | 1251 | - | wrong -> correct | 357 -> 388 | yes / yes | 28 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 415 | yes / yes | 29 |
| gsm8k | 1312 | - | correct -> wrong | 212 -> 183 | yes / yes | 7 |
| gsm8k | 1314 | - | correct -> wrong | 378 -> 418 | yes / yes | 21 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 420 | yes / yes | 27 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1619 -> 1119 | yes / yes | 38 |
| math500 | 17 | test/precalculus/1199.json | correct -> wrong | 773 -> 695 | yes / yes | 40 |
| math500 | 19 | test/intermediate_algebra/1000.json | correct -> no-answer | 948 -> 2048 | yes / no | 93 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1261 | no / yes | 47 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 466 | yes / yes | 39 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 1025 | yes / yes | 28 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 903 | yes / yes | 54 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 2048 -> 908 | no / yes | 68 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 1587 | yes / yes | 73 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 1000 | yes / yes | 32 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 471 -> 516 | yes / yes | 16 |
| math500 | 82 | test/algebra/2700.json | no-answer -> correct | 2048 -> 775 | no / yes | 74 |
| math500 | 88 | test/algebra/892.json | correct -> wrong | 1242 -> 1607 | yes / yes | 142 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 744 | yes / yes | 26 |
| math500 | 102 | test/intermediate_algebra/431.json | correct -> wrong | 228 -> 264 | yes / yes | 15 |
| math500 | 120 | test/intermediate_algebra/128.json | correct -> wrong | 527 -> 702 | yes / yes | 55 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 470 | yes / yes | 30 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 52 |
| math500 | 152 | test/geometry/172.json | no-answer -> correct | 2048 -> 1936 | no / yes | 93 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 545 | yes / yes | 16 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 1472 | no / yes | 90 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 850 | yes / yes | 40 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 2048 | yes / no | 188 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 2033 | no / yes | 47 |
| math500 | 180 | test/prealgebra/1908.json | correct -> wrong | 556 -> 593 | yes / yes | 24 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 447 | yes / yes | 15 |
| math500 | 221 | test/number_theory/89.json | correct -> wrong | 632 -> 662 | yes / yes | 37 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 2030 | yes / yes | 106 |
| math500 | 228 | test/precalculus/1056.json | wrong -> correct | 1426 -> 1655 | yes / yes | 45 |
| math500 | 236 | test/precalculus/989.json | correct -> no-answer | 1402 -> 2048 | yes / no | 71 |
| math500 | 242 | test/algebra/2626.json | correct -> wrong | 504 -> 498 | yes / yes | 27 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 683 | yes / yes | 48 |
| math500 | 279 | test/prealgebra/1512.json | wrong -> correct | 590 -> 616 | yes / yes | 32 |
| math500 | 287 | test/number_theory/631.json | correct -> wrong | 628 -> 672 | yes / yes | 51 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1235 | yes / yes | 32 |
| math500 | 291 | test/counting_and_probability/25149.json | correct -> wrong | 486 -> 459 | yes / yes | 34 |
| math500 | 292 | test/intermediate_algebra/90.json | no-answer -> correct | 2048 -> 1705 | no / yes | 37 |
| math500 | 298 | test/precalculus/881.json | correct -> wrong | 1299 -> 1089 | yes / yes | 14 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 1396 | yes / yes | 189 |
| math500 | 338 | test/number_theory/368.json | correct -> wrong | 262 -> 536 | yes / yes | 16 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 755 | no / yes | 64 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 679 | yes / yes | 36 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1661 | yes / yes | 129 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 839 | yes / yes | 86 |
| math500 | 394 | test/intermediate_algebra/1791.json | wrong -> correct | 1925 -> 1364 | yes / yes | 56 |
| math500 | 408 | test/precalculus/398.json | correct -> no-answer | 2046 -> 2048 | yes / no | 85 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 1058 | no / yes | 29 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 50 |
| math500 | 428 | test/intermediate_algebra/121.json | no-answer -> correct | 2048 -> 1072 | no / yes | 18 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 107 |
| math500 | 450 | test/number_theory/13.json | correct -> wrong | 803 -> 697 | yes / yes | 20 |
| math500 | 484 | test/intermediate_algebra/101.json | correct -> wrong | 851 -> 1302 | yes / yes | 41 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1914 -> 2048 | yes / no | 89 |
| math500 | 491 | test/prealgebra/1128.json | correct -> wrong | 530 -> 682 | yes / yes | 60 |
| math500 | 498 | test/intermediate_algebra/1508.json | wrong -> correct | 1403 -> 1585 | yes / yes | 63 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 387 | yes / yes | 23 |
| humaneval | 10 | HumanEval/10 | failed -> passed | 561 -> 505 | yes / yes | 38 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 374 | yes / yes | 20 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 462 | yes / yes | 23 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 424 | yes / yes | 14 |
| humaneval | 64 | HumanEval/64 | passed -> failed | 493 -> 550 | yes / yes | 34 |
| humaneval | 69 | HumanEval/69 | passed -> failed | 364 -> 270 | yes / yes | 12 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 757 | yes / yes | 39 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 525 -> 450 | yes / yes | 19 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 439 | yes / yes | 13 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 528 | yes / yes | 29 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 405 | yes / yes | 18 |
| mbpp | 8 | 56 | passed -> no-code | 755 -> 2048 | yes / no | 48 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 535 | no / yes | 31 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 347 | yes / yes | 27 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 820 | yes / yes | 64 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 222 | yes / yes | 12 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 248 | yes / yes | 17 |
| mbpp | 111 | 240 | passed -> failed | 294 -> 253 | yes / yes | 18 |
| mbpp | 134 | 268 | failed -> passed | 358 -> 651 | yes / yes | 24 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 304 | yes / yes | 29 |
| mbpp | 186 | 401 | passed -> failed | 400 -> 437 | yes / yes | 31 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 159 | yes / yes | 12 |
| mbpp | 204 | 422 | failed -> passed | 249 -> 447 | yes / yes | 22 |
| mbpp | 232 | 452 | failed -> passed | 263 -> 267 | yes / yes | 19 |
| mbpp | 233 | 453 | failed -> passed | 243 -> 309 | yes / yes | 12 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 182 | yes / yes | 10 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 217 | yes / yes | 8 |
| mbpp | 256 | 479 | passed -> failed | 204 -> 208 | yes / yes | 17 |

### dspark-d4 (156: 78 rule only, 78 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 70 | - | correct -> wrong | 347 -> 288 | yes / yes | 7 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 354 | yes / yes | 7 |
| gsm8k | 102 | - | correct -> wrong | 246 -> 280 | yes / yes | 7 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 290 | yes / yes | 8 |
| gsm8k | 157 | - | correct -> wrong | 497 -> 416 | yes / yes | 11 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 293 | yes / yes | 9 |
| gsm8k | 165 | - | unparsed -> correct | 302 -> 299 | yes / yes | 5 |
| gsm8k | 303 | - | wrong -> correct | 1007 -> 417 | yes / yes | 9 |
| gsm8k | 369 | - | correct -> wrong | 423 -> 403 | yes / yes | 10 |
| gsm8k | 383 | - | correct -> wrong | 398 -> 370 | yes / yes | 11 |
| gsm8k | 386 | - | wrong -> correct | 185 -> 211 | yes / yes | 6 |
| gsm8k | 392 | - | correct -> wrong | 287 -> 350 | yes / yes | 9 |
| gsm8k | 407 | - | correct -> wrong | 305 -> 303 | yes / yes | 7 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 445 | yes / yes | 12 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 353 | yes / yes | 8 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 471 | no / yes | 13 |
| gsm8k | 417 | - | wrong -> correct | 368 -> 365 | yes / yes | 7 |
| gsm8k | 422 | - | correct -> wrong | 327 -> 376 | yes / yes | 8 |
| gsm8k | 427 | - | correct -> wrong | 385 -> 381 | yes / yes | 10 |
| gsm8k | 428 | - | wrong -> correct | 465 -> 528 | yes / yes | 15 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 405 | yes / yes | 7 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 535 | yes / yes | 16 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 227 | yes / yes | 4 |
| gsm8k | 515 | - | wrong -> correct | 281 -> 290 | yes / yes | 9 |
| gsm8k | 530 | - | correct -> wrong | 347 -> 248 | yes / yes | 6 |
| gsm8k | 574 | - | correct -> wrong | 450 -> 692 | yes / yes | 19 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 411 | yes / yes | 11 |
| gsm8k | 577 | - | correct -> wrong | 389 -> 403 | yes / yes | 7 |
| gsm8k | 580 | - | wrong -> correct | 389 -> 451 | yes / yes | 12 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 269 | yes / yes | 5 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 325 | yes / yes | 10 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 490 | yes / yes | 10 |
| gsm8k | 608 | - | correct -> wrong | 305 -> 449 | yes / yes | 14 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 484 | yes / yes | 13 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 255 | yes / yes | 6 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 439 | yes / yes | 10 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 229 | yes / yes | 5 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 386 | yes / yes | 6 |
| gsm8k | 821 | - | correct -> wrong | 529 -> 356 | yes / yes | 10 |
| gsm8k | 831 | - | correct -> wrong | 432 -> 364 | yes / yes | 10 |
| gsm8k | 843 | - | wrong -> correct | 253 -> 262 | yes / yes | 4 |
| gsm8k | 865 | - | correct -> wrong | 365 -> 380 | yes / yes | 8 |
| gsm8k | 894 | - | correct -> unparsed | 678 -> 2048 | yes / no | 51 |
| gsm8k | 906 | - | unparsed -> correct | 222 -> 262 | yes / yes | 7 |
| gsm8k | 940 | - | correct -> wrong | 221 -> 233 | yes / yes | 6 |
| gsm8k | 969 | - | correct -> wrong | 230 -> 217 | yes / yes | 4 |
| gsm8k | 972 | - | wrong -> correct | 349 -> 303 | yes / yes | 8 |
| gsm8k | 982 | - | correct -> wrong | 346 -> 376 | yes / yes | 10 |
| gsm8k | 991 | - | correct -> wrong | 714 -> 561 | yes / yes | 12 |
| gsm8k | 1006 | - | correct -> wrong | 407 -> 332 | yes / yes | 6 |
| gsm8k | 1012 | - | wrong -> correct | 1473 -> 433 | yes / yes | 10 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 359 | yes / yes | 11 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 235 | yes / yes | 6 |
| gsm8k | 1077 | - | wrong -> correct | 801 -> 754 | yes / yes | 22 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 269 | yes / yes | 8 |
| gsm8k | 1084 | - | correct -> wrong | 391 -> 439 | yes / yes | 13 |
| gsm8k | 1089 | - | correct -> wrong | 276 -> 355 | yes / yes | 7 |
| gsm8k | 1118 | - | correct -> wrong | 388 -> 336 | yes / yes | 7 |
| gsm8k | 1158 | - | correct -> wrong | 330 -> 346 | yes / yes | 10 |
| gsm8k | 1165 | - | correct -> wrong | 416 -> 470 | yes / yes | 14 |
| gsm8k | 1166 | - | correct -> wrong | 988 -> 995 | yes / yes | 26 |
| gsm8k | 1201 | - | wrong -> correct | 376 -> 674 | yes / yes | 19 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 298 | yes / yes | 9 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 397 | yes / yes | 10 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 371 | yes / yes | 10 |
| gsm8k | 1303 | - | correct -> wrong | 366 -> 877 | yes / yes | 24 |
| gsm8k | 1314 | - | correct -> wrong | 378 -> 483 | yes / yes | 14 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 444 | yes / yes | 8 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1619 -> 1048 | yes / yes | 19 |
| math500 | 19 | test/intermediate_algebra/1000.json | correct -> wrong | 948 -> 2048 | yes / no | 53 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1166 | no / yes | 25 |
| math500 | 25 | test/intermediate_algebra/1388.json | correct -> no-answer | 1161 -> 2048 | yes / no | 34 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 403 | yes / yes | 10 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 1070 | yes / yes | 14 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 1154 | yes / yes | 25 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 902 | yes / yes | 14 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 531 | yes / yes | 12 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 471 -> 484 | yes / yes | 9 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 535 | yes / yes | 11 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1074 -> 1186 | yes / yes | 26 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 785 | yes / yes | 19 |
| math500 | 145 | test/intermediate_algebra/1408.json | no-answer -> correct | 2048 -> 1426 | no / yes | 25 |
| math500 | 158 | test/algebra/2570.json | wrong -> correct | 621 -> 580 | yes / yes | 7 |
| math500 | 163 | test/algebra/2517.json | no-answer -> correct | 2048 -> 1469 | no / yes | 35 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 602 | yes / yes | 17 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1008 -> 1071 | yes / yes | 25 |
| math500 | 180 | test/prealgebra/1908.json | correct -> wrong | 556 -> 557 | yes / yes | 11 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1866 | no / yes | 35 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 438 | yes / yes | 7 |
| math500 | 213 | test/intermediate_algebra/102.json | correct -> wrong | 1228 -> 1759 | yes / yes | 37 |
| math500 | 217 | test/number_theory/417.json | correct -> no-answer | 1521 -> 2048 | yes / no | 16 |
| math500 | 219 | test/counting_and_probability/282.json | wrong -> correct | 872 -> 1307 | yes / yes | 36 |
| math500 | 220 | test/prealgebra/1961.json | correct -> wrong | 396 -> 437 | yes / yes | 10 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 1788 | yes / yes | 49 |
| math500 | 242 | test/algebra/2626.json | correct -> wrong | 504 -> 673 | yes / yes | 14 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 449 | yes / yes | 7 |
| math500 | 274 | test/geometry/686.json | correct -> no-answer | 873 -> 2048 | yes / no | 32 |
| math500 | 285 | test/intermediate_algebra/1411.json | no-answer -> correct | 2048 -> 1685 | no / yes | 32 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1287 | yes / yes | 15 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 909 | yes / yes | 27 |
| math500 | 321 | test/prealgebra/954.json | correct -> wrong | 423 -> 332 | yes / yes | 8 |
| math500 | 338 | test/number_theory/368.json | correct -> wrong | 262 -> 556 | yes / yes | 13 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 981 | no / yes | 24 |
| math500 | 358 | test/intermediate_algebra/860.json | wrong -> correct | 544 -> 543 | yes / yes | 16 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 643 | yes / yes | 9 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 707 | yes / yes | 21 |
| math500 | 380 | test/intermediate_algebra/1992.json | correct -> wrong | 905 -> 814 | yes / yes | 21 |
| math500 | 398 | test/prealgebra/1991.json | correct -> wrong | 563 -> 593 | yes / yes | 13 |
| math500 | 412 | test/intermediate_algebra/2146.json | no-answer -> correct | 2048 -> 1577 | no / yes | 34 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 28 |
| math500 | 428 | test/intermediate_algebra/121.json | no-answer -> correct | 2048 -> 1022 | no / yes | 13 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1054 | yes / yes | 26 |
| math500 | 432 | test/intermediate_algebra/1462.json | correct -> no-answer | 1499 -> 2048 | yes / no | 57 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 227 -> 207 | yes / yes | 4 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 928 | no / yes | 21 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 1681 | no / yes | 46 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 934 -> 1000 | yes / yes | 28 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1914 -> 2048 | yes / no | 33 |
| math500 | 498 | test/intermediate_algebra/1508.json | wrong -> correct | 1403 -> 1285 | yes / yes | 36 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 476 | yes / yes | 14 |
| humaneval | 5 | HumanEval/5 | passed -> failed | 289 -> 373 | yes / yes | 11 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 515 | yes / yes | 10 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 373 | yes / yes | 6 |
| humaneval | 64 | HumanEval/64 | passed -> failed | 493 -> 410 | yes / yes | 12 |
| humaneval | 65 | HumanEval/65 | passed -> failed | 537 -> 399 | yes / yes | 11 |
| humaneval | 69 | HumanEval/69 | passed -> failed | 364 -> 279 | yes / yes | 7 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 678 | yes / yes | 18 |
| humaneval | 101 | HumanEval/101 | failed -> passed | 318 -> 303 | yes / yes | 10 |
| humaneval | 125 | HumanEval/125 | failed -> passed | 458 -> 439 | yes / yes | 13 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 504 | yes / yes | 8 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 529 | yes / yes | 13 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 318 | yes / yes | 9 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 568 -> 418 | yes / yes | 10 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 417 | yes / yes | 7 |
| humaneval | 147 | HumanEval/147 | passed -> failed | 991 -> 1509 | yes / yes | 33 |
| mbpp | 7 | 20 | failed -> passed | 260 -> 278 | yes / yes | 7 |
| mbpp | 8 | 56 | passed -> no-code | 755 -> 2048 | yes / no | 16 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 488 | no / yes | 12 |
| mbpp | 36 | 89 | passed -> failed | 442 -> 373 | yes / yes | 11 |
| mbpp | 47 | 100 | failed -> passed | 332 -> 401 | yes / yes | 11 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 688 | yes / yes | 21 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 212 | yes / yes | 6 |
| mbpp | 62 | 119 | passed -> failed | 389 -> 343 | yes / yes | 11 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 261 | yes / yes | 7 |
| mbpp | 130 | 264 | passed -> failed | 353 -> 271 | yes / yes | 9 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 266 | yes / yes | 9 |
| mbpp | 139 | 273 | passed -> failed | 238 -> 234 | yes / yes | 8 |
| mbpp | 154 | 291 | failed -> passed | 968 -> 862 | yes / yes | 25 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 308 | yes / yes | 6 |
| mbpp | 173 | 388 | failed -> passed | 248 -> 229 | yes / yes | 5 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 287 | yes / yes | 9 |
| mbpp | 198 | 415 | failed -> passed | 420 -> 332 | yes / yes | 11 |
| mbpp | 204 | 422 | failed -> passed | 249 -> 262 | yes / yes | 5 |
| mbpp | 235 | 455 | passed -> failed | 468 -> 249 | yes / yes | 8 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 179 | yes / yes | 5 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 295 | yes / yes | 10 |
