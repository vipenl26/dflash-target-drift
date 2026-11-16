# vd-v1 D3 full-set correctness: the judge arms against strict DFlash and `auf-delta4`

Generated 2026-11-12 15:21 UTC / 2026-11-12 20:51 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/drafter-rollouts-v1-fullset`. Strict arm: `strict`. Rule arms: `auf-delta4`, `D2-sampled-delta4`, `D3-drafterled-delta4`, `D4-free-delta4`, `R3-relaxcut-delta4`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-fullset`: `strict`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 13440 (12838 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (7.8%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.078/2240) = 1.6 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [443] | 164/164 [162] | 257/257 [255] | 2240/2240 [2177] |
| auf-delta4 | 1319/1319 [1317] | 500/500 [453] | 164/164 [163] | 257/257 [257] | 2240/2240 [2190] |
| D2-sampled-delta4 | 1319/1319 [1315] | 500/500 [442] | 164/164 [163] | 257/257 [253] | 2240/2240 [2173] |
| D3-drafterled-delta4 | 1319/1319 [1318] | 500/500 [443] | 164/164 [164] | 257/257 [253] | 2240/2240 [2178] |
| D4-free-delta4 | 1319/1319 [1318] | 500/500 [444] | 164/164 [162] | 257/257 [257] | 2240/2240 [2181] |
| R3-relaxcut-delta4 | 1319/1319 [1318] | 500/500 [444] | 164/164 [164] | 257/257 [254] | 2240/2240 [2180] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| auf-delta4 | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| D2-sampled-delta4 | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| D2-sampled-delta4 | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| D2-sampled-delta4 | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| D2-sampled-delta4 | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| D3-drafterled-delta4 | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| D3-drafterled-delta4 | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| D3-drafterled-delta4 | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| D3-drafterled-delta4 | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| D4-free-delta4 | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| D4-free-delta4 | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| D4-free-delta4 | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| D4-free-delta4 | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |
| R3-relaxcut-delta4 | gsm8k | 3 | 1319 | 0 | 0 (0) | 0 | 0 |
| R3-relaxcut-delta4 | math500 | 3 | 500 | 0 | 0 (0) | 0 | 0 |
| R3-relaxcut-delta4 | humaneval | 3 | 164 | 0 | 0 (0) | 0 | 0 |
| R3-relaxcut-delta4 | mbpp | 3 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| auf-delta4 | gsm8k | 1319 | 0 | 0 | 1316 |
| auf-delta4 | math500 | 500 | 0 | 0 | 431 |
| auf-delta4 | humaneval | 164 | 0 | 0 | 162 |
| auf-delta4 | mbpp | 257 | 0 | 0 | 255 |
| auf-delta4 | **pooled** | 2240 | 0 | 0 | 2164 |
| D2-sampled-delta4 | gsm8k | 1319 | 0 | 0 | 1314 |
| D2-sampled-delta4 | math500 | 500 | 0 | 0 | 421 |
| D2-sampled-delta4 | humaneval | 164 | 0 | 0 | 162 |
| D2-sampled-delta4 | mbpp | 257 | 0 | 0 | 251 |
| D2-sampled-delta4 | **pooled** | 2240 | 0 | 0 | 2148 |
| D3-drafterled-delta4 | gsm8k | 1319 | 0 | 0 | 1316 |
| D3-drafterled-delta4 | math500 | 500 | 0 | 0 | 425 |
| D3-drafterled-delta4 | humaneval | 164 | 0 | 0 | 162 |
| D3-drafterled-delta4 | mbpp | 257 | 0 | 0 | 252 |
| D3-drafterled-delta4 | **pooled** | 2240 | 0 | 0 | 2155 |
| D4-free-delta4 | gsm8k | 1319 | 0 | 0 | 1317 |
| D4-free-delta4 | math500 | 500 | 0 | 0 | 425 |
| D4-free-delta4 | humaneval | 164 | 0 | 0 | 161 |
| D4-free-delta4 | mbpp | 257 | 0 | 0 | 255 |
| D4-free-delta4 | **pooled** | 2240 | 0 | 0 | 2158 |
| R3-relaxcut-delta4 | gsm8k | 1319 | 0 | 0 | 1316 |
| R3-relaxcut-delta4 | math500 | 500 | 0 | 0 | 425 |
| R3-relaxcut-delta4 | humaneval | 164 | 0 | 0 | 162 |
| R3-relaxcut-delta4 | mbpp | 257 | 0 | 0 | 253 |
| R3-relaxcut-delta4 | **pooled** | 2240 | 0 | 0 | 2156 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1208/1319 (91.6%) | 407/500 (81.4%) | 142/164 (86.6%) | 163/257 (63.4%) | 1920/2240 (85.7%) |
| auf-delta4 | 1207/1319 (91.5%) | 400/500 (80.0%) | 136/164 (82.9%) | 164/257 (63.8%) | 1907/2240 (85.1%) |
| D2-sampled-delta4 | 1205/1319 (91.4%) | 396/500 (79.2%) | 135/164 (82.3%) | 163/257 (63.4%) | 1899/2240 (84.8%) |
| D3-drafterled-delta4 | 1211/1319 (91.8%) | 393/500 (78.6%) | 137/164 (83.5%) | 163/257 (63.4%) | 1904/2240 (85.0%) |
| D4-free-delta4 | 1206/1319 (91.4%) | 403/500 (80.6%) | 134/164 (81.7%) | 163/257 (63.4%) | 1906/2240 (85.1%) |
| R3-relaxcut-delta4 | 1207/1319 (91.5%) | 394/500 (78.8%) | 139/164 (84.8%) | 163/257 (63.4%) | 1903/2240 (85.0%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1208, no-answer: 2, unparsed: 2, wrong: 107 |
| strict | math500 | correct: 407, no-answer: 55, wrong: 38 |
| strict | humaneval | failed: 21, passed: 142, syntax-error: 1 |
| strict | mbpp | failed: 92, no-code: 1, passed: 163, syntax-error: 1 |
| auf-delta4 | gsm8k | correct: 1207, no-answer: 2, unparsed: 1, wrong: 109 |
| auf-delta4 | math500 | correct: 400, no-answer: 46, wrong: 54 |
| auf-delta4 | humaneval | failed: 28, passed: 136 |
| auf-delta4 | mbpp | failed: 93, passed: 164 |
| D2-sampled-delta4 | gsm8k | correct: 1205, no-answer: 4, unparsed: 1, wrong: 109 |
| D2-sampled-delta4 | math500 | correct: 396, no-answer: 55, wrong: 49 |
| D2-sampled-delta4 | humaneval | failed: 29, passed: 135 |
| D2-sampled-delta4 | mbpp | failed: 92, no-code: 2, passed: 163 |
| D3-drafterled-delta4 | gsm8k | correct: 1211, no-answer: 1, unparsed: 1, wrong: 106 |
| D3-drafterled-delta4 | math500 | correct: 393, no-answer: 53, wrong: 54 |
| D3-drafterled-delta4 | humaneval | failed: 27, passed: 137 |
| D3-drafterled-delta4 | mbpp | failed: 89, no-code: 3, passed: 163, syntax-error: 2 |
| D4-free-delta4 | gsm8k | correct: 1206, no-answer: 1, unparsed: 1, wrong: 111 |
| D4-free-delta4 | math500 | correct: 403, no-answer: 55, wrong: 42 |
| D4-free-delta4 | humaneval | failed: 30, passed: 134 |
| D4-free-delta4 | mbpp | failed: 94, passed: 163 |
| R3-relaxcut-delta4 | gsm8k | correct: 1207, no-answer: 1, unparsed: 2, wrong: 109 |
| R3-relaxcut-delta4 | math500 | correct: 394, no-answer: 53, wrong: 53 |
| R3-relaxcut-delta4 | humaneval | failed: 24, passed: 139, syntax-error: 1 |
| R3-relaxcut-delta4 | mbpp | failed: 92, no-code: 2, passed: 163 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

### auf-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1207 (91.5%) | 1208 (91.6%) | -0.1 | [-1.3, +1.1] | 1173 | 34 | 35 | 77 | 1.000 |
| math500 | 500 | 400 (80.0%) | 407 (81.4%) | -1.4 | [-4.4, +1.6] | 374 | 26 | 33 | 67 | 0.435 |
| humaneval | 164 | 136 (82.9%) | 142 (86.6%) | -3.7 | [-7.9, +0.6] | 132 | 4 | 10 | 18 | 0.180 |
| mbpp | 257 | 164 (63.8%) | 163 (63.4%) | +0.4 | [-3.1, +3.9] | 153 | 11 | 10 | 83 | 1.000 |
| **pooled** | 2240 | 1907 (85.1%) | 1920 (85.7%) | -0.6 | [-1.7, +0.5] | 1832 | 75 | 88 | 245 | 0.347 |

### auf-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1206 (91.6%) | 1208 (91.8%) | -0.2 | [-1.4, +1.1] | 1173 | 33 | 35 | 75 | 0.904 |
| math500 | 431 | 387 (89.8%) | 398 (92.3%) | -2.6 | [-5.3, +0.2] | 373 | 14 | 25 | 19 | 0.108 |
| humaneval | 162 | 135 (83.3%) | 141 (87.0%) | -3.7 | [-8.0, +0.6] | 131 | 4 | 10 | 17 | 0.180 |
| mbpp | 255 | 164 (64.3%) | 163 (63.9%) | +0.4 | [-3.1, +3.9] | 153 | 11 | 10 | 81 | 1.000 |
| **pooled** | 2164 | 1892 (87.4%) | 1910 (88.3%) | -0.8 | [-1.9, +0.2] | 1830 | 62 | 80 | 192 | 0.153 |

### D2-sampled-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1205 (91.4%) | 1208 (91.6%) | -0.2 | [-1.6, +1.1] | 1164 | 41 | 44 | 70 | 0.828 |
| math500 | 500 | 396 (79.2%) | 407 (81.4%) | -2.2 | [-5.0, +0.6] | 376 | 20 | 31 | 73 | 0.161 |
| humaneval | 164 | 135 (82.3%) | 142 (86.6%) | -4.3 | [-8.5, -0.6] | 133 | 2 | 9 | 20 | 0.065 |
| mbpp | 257 | 163 (63.4%) | 163 (63.4%) | +0.0 | [-3.5, +3.5] | 153 | 10 | 10 | 84 | 1.000 |
| **pooled** | 2240 | 1899 (84.8%) | 1920 (85.7%) | -0.9 | [-2.1, +0.2] | 1826 | 73 | 94 | 247 | 0.121 |

### D2-sampled-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1314 | 1205 (91.7%) | 1206 (91.8%) | -0.1 | [-1.4, +1.3] | 1164 | 41 | 42 | 67 | 1.000 |
| math500 | 421 | 387 (91.9%) | 392 (93.1%) | -1.2 | [-3.6, +1.2] | 376 | 11 | 16 | 18 | 0.442 |
| humaneval | 162 | 134 (82.7%) | 141 (87.0%) | -4.3 | [-8.6, -0.6] | 132 | 2 | 9 | 19 | 0.065 |
| mbpp | 251 | 163 (64.9%) | 162 (64.5%) | +0.4 | [-2.8, +4.0] | 153 | 10 | 9 | 79 | 1.000 |
| **pooled** | 2148 | 1889 (87.9%) | 1901 (88.5%) | -0.6 | [-1.6, +0.6] | 1825 | 64 | 76 | 183 | 0.353 |

### D3-drafterled-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1211 (91.8%) | 1208 (91.6%) | +0.2 | [-1.2, +1.6] | 1165 | 46 | 43 | 65 | 0.832 |
| math500 | 500 | 393 (78.6%) | 407 (81.4%) | -2.8 | [-5.6, +0.0] | 374 | 19 | 33 | 74 | 0.070 |
| humaneval | 164 | 137 (83.5%) | 142 (86.6%) | -3.0 | [-6.7, +0.6] | 135 | 2 | 7 | 20 | 0.180 |
| mbpp | 257 | 163 (63.4%) | 163 (63.4%) | +0.0 | [-3.5, +3.5] | 151 | 12 | 12 | 82 | 1.000 |
| **pooled** | 2240 | 1904 (85.0%) | 1920 (85.7%) | -0.7 | [-1.8, +0.4] | 1825 | 79 | 95 | 241 | 0.255 |

### D3-drafterled-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1209 (91.9%) | 1207 (91.7%) | +0.2 | [-1.2, +1.5] | 1165 | 44 | 42 | 65 | 0.914 |
| math500 | 425 | 386 (90.8%) | 397 (93.4%) | -2.6 | [-5.4, +0.2] | 373 | 13 | 24 | 15 | 0.099 |
| humaneval | 162 | 136 (84.0%) | 141 (87.0%) | -3.1 | [-6.8, +0.6] | 134 | 2 | 7 | 19 | 0.180 |
| mbpp | 252 | 163 (64.7%) | 162 (64.3%) | +0.4 | [-3.2, +4.0] | 151 | 12 | 11 | 78 | 1.000 |
| **pooled** | 2155 | 1894 (87.9%) | 1907 (88.5%) | -0.6 | [-1.7, +0.5] | 1823 | 71 | 84 | 177 | 0.335 |

### D4-free-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1206 (91.4%) | 1208 (91.6%) | -0.2 | [-1.4, +1.1] | 1172 | 34 | 36 | 77 | 0.905 |
| math500 | 500 | 403 (80.6%) | 407 (81.4%) | -0.8 | [-3.6, +2.0] | 379 | 24 | 28 | 69 | 0.678 |
| humaneval | 164 | 134 (81.7%) | 142 (86.6%) | -4.9 | [-9.1, -0.6] | 131 | 3 | 11 | 19 | 0.057 |
| mbpp | 257 | 163 (63.4%) | 163 (63.4%) | +0.0 | [-3.5, +3.5] | 153 | 10 | 10 | 84 | 1.000 |
| **pooled** | 2240 | 1906 (85.1%) | 1920 (85.7%) | -0.6 | [-1.7, +0.5] | 1835 | 71 | 85 | 249 | 0.298 |

### D4-free-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1317 | 1206 (91.6%) | 1208 (91.7%) | -0.2 | [-1.4, +1.1] | 1172 | 34 | 36 | 75 | 0.905 |
| math500 | 425 | 392 (92.2%) | 394 (92.7%) | -0.5 | [-2.8, +2.1] | 379 | 13 | 15 | 18 | 0.851 |
| humaneval | 161 | 132 (82.0%) | 140 (87.0%) | -5.0 | [-9.3, -0.6] | 129 | 3 | 11 | 18 | 0.057 |
| mbpp | 255 | 163 (63.9%) | 163 (63.9%) | +0.0 | [-3.5, +3.5] | 153 | 10 | 10 | 82 | 1.000 |
| **pooled** | 2158 | 1893 (87.7%) | 1905 (88.3%) | -0.6 | [-1.6, +0.5] | 1833 | 60 | 72 | 193 | 0.338 |

### R3-relaxcut-delta4: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1207 (91.5%) | 1208 (91.6%) | -0.1 | [-1.4, +1.2] | 1171 | 36 | 37 | 75 | 1.000 |
| math500 | 500 | 394 (78.8%) | 407 (81.4%) | -2.6 | [-5.6, +0.4] | 371 | 23 | 36 | 70 | 0.117 |
| humaneval | 164 | 139 (84.8%) | 142 (86.6%) | -1.8 | [-6.1, +1.8] | 135 | 4 | 7 | 18 | 0.549 |
| mbpp | 257 | 163 (63.4%) | 163 (63.4%) | +0.0 | [-3.9, +3.5] | 151 | 12 | 12 | 82 | 1.000 |
| **pooled** | 2240 | 1903 (85.0%) | 1920 (85.7%) | -0.8 | [-1.9, +0.4] | 1828 | 75 | 92 | 245 | 0.216 |

### R3-relaxcut-delta4: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1316 | 1205 (91.6%) | 1207 (91.7%) | -0.2 | [-1.4, +1.1] | 1171 | 34 | 36 | 75 | 0.905 |
| math500 | 425 | 383 (90.1%) | 397 (93.4%) | -3.3 | [-6.1, -0.5] | 370 | 13 | 27 | 15 | 0.038 |
| humaneval | 162 | 138 (85.2%) | 141 (87.0%) | -1.9 | [-5.6, +1.9] | 134 | 4 | 7 | 17 | 0.549 |
| mbpp | 253 | 162 (64.0%) | 161 (63.6%) | +0.4 | [-3.2, +4.3] | 150 | 12 | 11 | 80 | 1.000 |
| **pooled** | 2156 | 1888 (87.6%) | 1906 (88.4%) | -0.8 | [-1.9, +0.2] | 1825 | 63 | 81 | 187 | 0.156 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- auf-delta4: q = 7.3% (163 of 2240), MDE = 1.6 points.
- D2-sampled-delta4: q = 7.5% (167 of 2240), MDE = 1.6 points.
- D3-drafterled-delta4: q = 7.8% (174 of 2240), MDE = 1.6 points.
- D4-free-delta4: q = 7.0% (156 of 2240), MDE = 1.6 points.
- R3-relaxcut-delta4: q = 7.5% (167 of 2240), MDE = 1.6 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| auf-delta4 | all paired | 2240 | -0.6 | [-1.7, +0.5] | no | yes | yes |
| auf-delta4 | both completed | 2164 | -0.8 | [-1.9, +0.2] | no | yes | yes |
| D2-sampled-delta4 | all paired | 2240 | -0.9 | [-2.1, +0.2] | no | no | yes |
| D2-sampled-delta4 | both completed | 2148 | -0.6 | [-1.6, +0.6] | no | yes | yes |
| D3-drafterled-delta4 | all paired | 2240 | -0.7 | [-1.8, +0.4] | no | yes | yes |
| D3-drafterled-delta4 | both completed | 2155 | -0.6 | [-1.7, +0.5] | no | yes | yes |
| D4-free-delta4 | all paired | 2240 | -0.6 | [-1.7, +0.5] | no | yes | yes |
| D4-free-delta4 | both completed | 2158 | -0.6 | [-1.6, +0.5] | no | yes | yes |
| R3-relaxcut-delta4 | all paired | 2240 | -0.8 | [-1.9, +0.4] | no | yes | yes |
| R3-relaxcut-delta4 | both completed | 2156 | -0.8 | [-1.9, +0.2] | no | yes | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### auf-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.936 | x1.267 [1.257, 1.277] | x0.782 [0.771, 0.794] | x0.992 [0.980, 1.004] | 2.32 | 3.68 | 0.00430 |
| math500 | 500 | 7.850 | 9.339 | x1.190 [1.170, 1.210] | x0.820 [0.794, 0.846] | x0.976 [0.945, 1.006] | 2.11 | 3.69 | 0.00274 |
| humaneval | 164 | 6.558 | 7.843 | x1.196 [1.157, 1.233] | x0.804 [0.765, 0.847] | x0.961 [0.912, 1.011] | 2.26 | 3.25 | 0.00419 |
| mbpp | 257 | 5.864 | 6.682 | x1.139 [1.100, 1.174] | x0.822 [0.791, 0.854] | x0.937 [0.882, 0.986] | 2.63 | 3.39 | 0.00533 |
| **pooled** | 2240 | 6.818 | 8.313 | x1.219 [1.209, 1.229] | x0.802 [0.790, 0.813] | x0.978 [0.963, 0.993] | 2.26 | 3.62 | 0.00373 |

Strict admissions on these prompts: 0 (expected 0).

### D2-sampled-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.834 | x1.251 [1.241, 1.261] | x0.802 [0.789, 0.815] | x1.004 [0.989, 1.020] | 2.30 | 3.62 | 0.00430 |
| math500 | 500 | 7.850 | 9.298 | x1.185 [1.166, 1.204] | x0.856 [0.829, 0.884] | x1.014 [0.982, 1.047] | 2.01 | 3.57 | 0.00263 |
| humaneval | 164 | 6.558 | 7.740 | x1.180 [1.145, 1.216] | x0.810 [0.777, 0.842] | x0.955 [0.917, 0.991] | 2.32 | 3.30 | 0.00449 |
| mbpp | 257 | 5.864 | 6.915 | x1.179 [1.121, 1.240] | x0.842 [0.807, 0.876] | x0.992 [0.914, 1.075] | 2.41 | 3.39 | 0.00468 |
| **pooled** | 2240 | 6.818 | 8.277 | x1.214 [1.204, 1.225] | x0.826 [0.814, 0.839] | x1.004 [0.987, 1.020] | 2.19 | 3.56 | 0.00365 |

Strict admissions on these prompts: 0 (expected 0).

### D3-drafterled-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.954 | x1.270 [1.259, 1.281] | x0.783 [0.769, 0.796] | x0.995 [0.977, 1.013] | 2.29 | 3.71 | 0.00431 |
| math500 | 500 | 7.850 | 9.347 | x1.191 [1.172, 1.210] | x0.819 [0.792, 0.846] | x0.975 [0.942, 1.008] | 2.13 | 3.64 | 0.00277 |
| humaneval | 164 | 6.558 | 7.663 | x1.168 [1.128, 1.207] | x0.817 [0.784, 0.851] | x0.955 [0.908, 0.998] | 2.33 | 3.24 | 0.00438 |
| mbpp | 257 | 5.864 | 6.971 | x1.189 [1.145, 1.237] | x0.852 [0.818, 0.887] | x1.012 [0.950, 1.081] | 2.39 | 3.31 | 0.00466 |
| **pooled** | 2240 | 6.818 | 8.333 | x1.222 [1.212, 1.233] | x0.806 [0.793, 0.818] | x0.985 [0.968, 1.002] | 2.24 | 3.61 | 0.00371 |

Strict admissions on these prompts: 0 (expected 0).

### D4-free-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.088 | x1.132 [1.122, 1.141] | x0.872 [0.859, 0.885] | x0.987 [0.974, 1.000] | 2.31 | 3.37 | 0.00444 |
| math500 | 500 | 7.850 | 8.853 | x1.128 [1.111, 1.145] | x0.875 [0.848, 0.904] | x0.987 [0.955, 1.019] | 2.02 | 3.47 | 0.00258 |
| humaneval | 164 | 6.558 | 7.453 | x1.136 [1.100, 1.175] | x0.867 [0.826, 0.912] | x0.985 [0.940, 1.046] | 2.19 | 3.20 | 0.00412 |
| mbpp | 257 | 5.864 | 6.260 | x1.068 [1.030, 1.100] | x0.866 [0.829, 0.903] | x0.925 [0.867, 0.977] | 2.46 | 3.15 | 0.00499 |
| **pooled** | 2240 | 6.818 | 7.670 | x1.125 [1.116, 1.134] | x0.872 [0.859, 0.884] | x0.981 [0.965, 0.997] | 2.19 | 3.37 | 0.00369 |

Strict admissions on these prompts: 0 (expected 0).

### R3-relaxcut-delta4

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 7.988 | x1.275 [1.264, 1.286] | x0.773 [0.759, 0.787] | x0.986 [0.968, 1.003] | 2.32 | 3.77 | 0.00435 |
| math500 | 500 | 7.850 | 9.391 | x1.196 [1.178, 1.214] | x0.825 [0.801, 0.849] | x0.986 [0.957, 1.016] | 2.13 | 3.65 | 0.00278 |
| humaneval | 164 | 6.558 | 7.761 | x1.183 [1.147, 1.219] | x0.794 [0.749, 0.838] | x0.939 [0.879, 0.993] | 2.34 | 3.30 | 0.00450 |
| mbpp | 257 | 5.864 | 6.974 | x1.189 [1.147, 1.237] | x0.826 [0.795, 0.856] | x0.982 [0.929, 1.042] | 2.43 | 3.28 | 0.00487 |
| **pooled** | 2240 | 6.818 | 8.384 | x1.230 [1.220, 1.240] | x0.799 [0.787, 0.810] | x0.982 [0.966, 0.998] | 2.25 | 3.64 | 0.00375 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

### auf-delta4 (163: 75 rule only, 88 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 210 | yes / yes | 4 |
| gsm8k | 37 | - | correct -> wrong | 562 -> 330 | yes / yes | 9 |
| gsm8k | 54 | - | correct -> wrong | 522 -> 972 | yes / yes | 27 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 308 | yes / yes | 7 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 596 | yes / yes | 18 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 348 | yes / yes | 9 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 308 | yes / yes | 9 |
| gsm8k | 154 | - | correct -> wrong | 302 -> 302 | yes / yes | 9 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 496 | yes / yes | 14 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 272 | yes / yes | 8 |
| gsm8k | 182 | - | correct -> wrong | 330 -> 387 | yes / yes | 10 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 614 | yes / yes | 14 |
| gsm8k | 330 | - | wrong -> correct | 388 -> 381 | yes / yes | 10 |
| gsm8k | 403 | - | wrong -> correct | 492 -> 518 | yes / yes | 13 |
| gsm8k | 408 | - | correct -> wrong | 300 -> 305 | yes / yes | 9 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 374 | yes / yes | 8 |
| gsm8k | 417 | - | wrong -> correct | 370 -> 398 | yes / yes | 8 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 390 | yes / yes | 5 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 555 | yes / yes | 17 |
| gsm8k | 494 | - | wrong -> correct | 640 -> 797 | yes / yes | 22 |
| gsm8k | 505 | - | correct -> wrong | 555 -> 444 | yes / yes | 12 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 229 | yes / yes | 5 |
| gsm8k | 511 | - | correct -> wrong | 150 -> 166 | yes / yes | 5 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 286 | yes / yes | 6 |
| gsm8k | 547 | - | correct -> wrong | 265 -> 281 | yes / yes | 4 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 134 | yes / yes | 4 |
| gsm8k | 563 | - | wrong -> correct | 264 -> 284 | yes / yes | 9 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 302 | yes / yes | 8 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 487 | yes / yes | 14 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 406 | yes / yes | 11 |
| gsm8k | 608 | - | correct -> wrong | 309 -> 367 | yes / yes | 11 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 174 | yes / yes | 5 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 333 | yes / yes | 10 |
| gsm8k | 734 | - | correct -> wrong | 301 -> 256 | yes / yes | 6 |
| gsm8k | 740 | - | correct -> wrong | 348 -> 424 | yes / yes | 10 |
| gsm8k | 763 | - | correct -> wrong | 255 -> 530 | yes / yes | 14 |
| gsm8k | 768 | - | correct -> wrong | 328 -> 361 | yes / yes | 10 |
| gsm8k | 779 | - | correct -> wrong | 358 -> 410 | yes / yes | 10 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 303 | yes / yes | 6 |
| gsm8k | 798 | - | wrong -> correct | 483 -> 440 | yes / yes | 12 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 388 | yes / yes | 11 |
| gsm8k | 821 | - | wrong -> correct | 343 -> 252 | yes / yes | 7 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 457 | yes / yes | 9 |
| gsm8k | 858 | - | correct -> wrong | 275 -> 487 | yes / yes | 13 |
| gsm8k | 960 | - | correct -> wrong | 571 -> 456 | yes / yes | 13 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 235 | yes / yes | 8 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 325 | yes / yes | 9 |
| gsm8k | 982 | - | correct -> wrong | 379 -> 451 | yes / yes | 13 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 362 | yes / yes | 10 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 325 | yes / yes | 10 |
| gsm8k | 1006 | - | correct -> wrong | 309 -> 332 | yes / yes | 6 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 444 | yes / yes | 12 |
| gsm8k | 1030 | - | no-answer -> correct | 2048 -> 623 | no / yes | 16 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 314 | yes / yes | 8 |
| gsm8k | 1056 | - | wrong -> correct | 370 -> 364 | yes / yes | 10 |
| gsm8k | 1105 | - | correct -> wrong | 559 -> 731 | yes / yes | 21 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 406 | yes / yes | 11 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 304 | yes / yes | 9 |
| gsm8k | 1158 | - | correct -> wrong | 328 -> 389 | yes / yes | 10 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 489 | yes / yes | 13 |
| gsm8k | 1176 | - | correct -> wrong | 818 -> 710 | yes / yes | 21 |
| gsm8k | 1190 | - | wrong -> correct | 532 -> 595 | yes / yes | 16 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 279 | yes / yes | 8 |
| gsm8k | 1230 | - | correct -> wrong | 300 -> 308 | yes / yes | 5 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 369 | yes / yes | 11 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 312 | yes / yes | 9 |
| gsm8k | 1258 | - | wrong -> correct | 368 -> 291 | yes / yes | 8 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 439 | yes / yes | 13 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 231 | yes / yes | 6 |
| math500 | 7 | test/precalculus/927.json | correct -> wrong | 614 -> 874 | yes / yes | 19 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 1320 | yes / yes | 30 |
| math500 | 17 | test/precalculus/1199.json | correct -> wrong | 518 -> 874 | yes / yes | 25 |
| math500 | 26 | test/counting_and_probability/525.json | wrong -> correct | 1246 -> 1910 | yes / yes | 53 |
| math500 | 32 | test/counting_and_probability/134.json | correct -> wrong | 475 -> 486 | yes / yes | 14 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1105 -> 1105 | yes / yes | 18 |
| math500 | 50 | test/number_theory/1055.json | correct -> wrong | 1152 -> 1268 | yes / yes | 31 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 711 | yes / yes | 19 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 884 | yes / yes | 20 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 588 | no / yes | 12 |
| math500 | 82 | test/algebra/2700.json | correct -> wrong | 1122 -> 924 | yes / yes | 25 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 225 | yes / yes | 5 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 551 | yes / yes | 10 |
| math500 | 109 | test/precalculus/44.json | correct -> wrong | 1499 -> 1460 | yes / yes | 19 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 858 -> 2048 | yes / no | 32 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 511 | no / yes | 13 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1946 | no / yes | 37 |
| math500 | 141 | test/number_theory/612.json | correct -> wrong | 800 -> 618 | yes / yes | 18 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> wrong | 1447 -> 1402 | yes / yes | 40 |
| math500 | 150 | test/intermediate_algebra/964.json | no-answer -> correct | 2048 -> 1988 | no / yes | 28 |
| math500 | 152 | test/geometry/172.json | correct -> wrong | 1662 -> 1028 | yes / yes | 29 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1217 -> 1009 | yes / yes | 28 |
| math500 | 170 | test/algebra/297.json | correct -> no-answer | 1993 -> 2048 | yes / no | 30 |
| math500 | 194 | test/intermediate_algebra/2196.json | correct -> no-answer | 1419 -> 2048 | yes / no | 19 |
| math500 | 202 | test/algebra/291.json | correct -> wrong | 815 -> 865 | yes / yes | 19 |
| math500 | 214 | test/counting_and_probability/765.json | wrong -> correct | 636 -> 725 | yes / yes | 13 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 749 | yes / yes | 21 |
| math500 | 223 | test/number_theory/183.json | correct -> wrong | 558 -> 798 | yes / yes | 20 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 199 | yes / yes | 5 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 413 | yes / yes | 12 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1098 -> 479 | yes / yes | 14 |
| math500 | 285 | test/intermediate_algebra/1411.json | correct -> no-answer | 1473 -> 2048 | yes / no | 27 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1351 | yes / yes | 26 |
| math500 | 292 | test/intermediate_algebra/90.json | no-answer -> correct | 2048 -> 1471 | no / yes | 20 |
| math500 | 295 | test/precalculus/1201.json | correct -> wrong | 1187 -> 1424 | yes / yes | 33 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 545 -> 2043 | yes / yes | 48 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 1248 | yes / yes | 19 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1418 -> 2048 | yes / no | 41 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 483 | yes / yes | 14 |
| math500 | 351 | test/precalculus/826.json | correct -> wrong | 909 -> 1002 | yes / yes | 19 |
| math500 | 355 | test/intermediate_algebra/1166.json | no-answer -> correct | 2048 -> 1979 | no / yes | 37 |
| math500 | 358 | test/intermediate_algebra/860.json | correct -> wrong | 574 -> 604 | yes / yes | 17 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 340 | yes / yes | 9 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 694 | yes / yes | 20 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 723 -> 738 | yes / yes | 17 |
| math500 | 403 | test/number_theory/928.json | correct -> wrong | 546 -> 698 | yes / yes | 8 |
| math500 | 408 | test/precalculus/398.json | no-answer -> correct | 2048 -> 2026 | no / yes | 42 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 707 | no / yes | 8 |
| math500 | 419 | test/precalculus/145.json | no-answer -> correct | 2048 -> 1065 | no / yes | 19 |
| math500 | 428 | test/intermediate_algebra/121.json | correct -> no-answer | 1925 -> 2048 | yes / no | 39 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 39 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 263 -> 262 | yes / yes | 8 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 2013 | no / yes | 53 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 1237 | no / yes | 29 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 933 -> 752 | yes / yes | 21 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1444 -> 2048 | yes / no | 59 |
| math500 | 491 | test/prealgebra/1128.json | wrong -> correct | 426 -> 480 | yes / yes | 13 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 680 | no / yes | 19 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1708 | yes / yes | 46 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 495 | yes / yes | 13 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 431 | yes / yes | 12 |
| humaneval | 64 | HumanEval/64 | failed -> passed | 491 -> 477 | yes / yes | 8 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 383 | yes / yes | 12 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 493 | yes / yes | 15 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 517 | yes / yes | 16 |
| humaneval | 93 | HumanEval/93 | passed -> failed | 670 -> 436 | yes / yes | 13 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 423 | yes / yes | 8 |
| humaneval | 101 | HumanEval/101 | failed -> passed | 318 -> 344 | yes / yes | 8 |
| humaneval | 116 | HumanEval/116 | passed -> failed | 369 -> 590 | yes / yes | 15 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 580 | yes / yes | 8 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 708 | yes / yes | 13 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 303 | yes / yes | 7 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 434 | yes / yes | 12 |
| mbpp | 0 | 11 | failed -> passed | 408 -> 340 | yes / yes | 11 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 790 | yes / yes | 23 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 198 | yes / yes | 7 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 324 | yes / yes | 10 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 671 | yes / yes | 18 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 244 | yes / yes | 7 |
| mbpp | 55 | 109 | passed -> failed | 478 -> 440 | yes / yes | 14 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 334 | yes / yes | 10 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 275 | yes / yes | 9 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 260 | yes / yes | 9 |
| mbpp | 102 | 229 | failed -> passed | 495 -> 502 | yes / yes | 10 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 251 | yes / yes | 4 |
| mbpp | 162 | 300 | passed -> failed | 1279 -> 819 | yes / yes | 22 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 315 | yes / yes | 8 |
| mbpp | 173 | 388 | failed -> passed | 249 -> 370 | yes / yes | 11 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 253 | yes / yes | 7 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 176 | yes / yes | 5 |
| mbpp | 191 | 408 | failed -> passed | 572 -> 567 | yes / yes | 15 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 437 | yes / yes | 13 |
| mbpp | 207 | 426 | passed -> failed | 207 -> 203 | yes / yes | 2 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 244 | yes / yes | 8 |

### D2-sampled-delta4 (167: 73 rule only, 94 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 215 | yes / yes | 2 |
| gsm8k | 54 | - | correct -> wrong | 522 -> 445 | yes / yes | 12 |
| gsm8k | 70 | - | correct -> wrong | 347 -> 260 | yes / yes | 6 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 341 | yes / yes | 10 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 714 | yes / yes | 20 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 329 | yes / yes | 8 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 295 | yes / yes | 9 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 553 | yes / yes | 13 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 269 | yes / yes | 6 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 626 | yes / yes | 15 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 375 | yes / yes | 11 |
| gsm8k | 267 | - | correct -> wrong | 384 -> 417 | yes / yes | 8 |
| gsm8k | 330 | - | wrong -> correct | 388 -> 412 | yes / yes | 10 |
| gsm8k | 340 | - | wrong -> correct | 435 -> 290 | yes / yes | 9 |
| gsm8k | 357 | - | correct -> wrong | 385 -> 319 | yes / yes | 10 |
| gsm8k | 373 | - | correct -> wrong | 228 -> 250 | yes / yes | 8 |
| gsm8k | 386 | - | wrong -> correct | 187 -> 221 | yes / yes | 6 |
| gsm8k | 403 | - | wrong -> correct | 492 -> 489 | yes / yes | 13 |
| gsm8k | 408 | - | correct -> wrong | 300 -> 301 | yes / yes | 8 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 342 | yes / yes | 9 |
| gsm8k | 410 | - | correct -> wrong | 331 -> 358 | yes / yes | 10 |
| gsm8k | 417 | - | wrong -> correct | 370 -> 355 | yes / yes | 8 |
| gsm8k | 422 | - | correct -> wrong | 301 -> 277 | yes / yes | 7 |
| gsm8k | 427 | - | wrong -> correct | 500 -> 359 | yes / yes | 11 |
| gsm8k | 439 | - | correct -> wrong | 485 -> 647 | yes / yes | 18 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 460 | yes / yes | 12 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 241 | yes / yes | 6 |
| gsm8k | 530 | - | wrong -> correct | 385 -> 339 | yes / yes | 7 |
| gsm8k | 539 | - | correct -> wrong | 255 -> 303 | yes / yes | 10 |
| gsm8k | 547 | - | correct -> wrong | 265 -> 285 | yes / yes | 5 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 134 | yes / yes | 4 |
| gsm8k | 563 | - | wrong -> correct | 264 -> 269 | yes / yes | 7 |
| gsm8k | 570 | - | wrong -> correct | 453 -> 525 | yes / yes | 15 |
| gsm8k | 574 | - | wrong -> correct | 312 -> 464 | yes / yes | 13 |
| gsm8k | 580 | - | correct -> wrong | 444 -> 315 | yes / yes | 8 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 375 | yes / yes | 11 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 394 | yes / yes | 10 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 440 | yes / yes | 8 |
| gsm8k | 608 | - | correct -> wrong | 309 -> 386 | yes / yes | 8 |
| gsm8k | 611 | - | correct -> wrong | 425 -> 388 | yes / yes | 10 |
| gsm8k | 651 | - | correct -> wrong | 252 -> 251 | yes / yes | 7 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 180 | yes / yes | 4 |
| gsm8k | 688 | - | correct -> wrong | 337 -> 259 | yes / yes | 7 |
| gsm8k | 699 | - | correct -> wrong | 191 -> 242 | yes / yes | 5 |
| gsm8k | 706 | - | correct -> wrong | 253 -> 266 | yes / yes | 8 |
| gsm8k | 734 | - | correct -> wrong | 301 -> 267 | yes / yes | 7 |
| gsm8k | 763 | - | correct -> wrong | 255 -> 417 | yes / yes | 13 |
| gsm8k | 768 | - | correct -> wrong | 328 -> 337 | yes / yes | 8 |
| gsm8k | 770 | - | correct -> wrong | 239 -> 206 | yes / yes | 4 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 310 | yes / yes | 8 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 419 | yes / yes | 12 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 232 | yes / yes | 3 |
| gsm8k | 847 | - | wrong -> correct | 444 -> 361 | yes / yes | 9 |
| gsm8k | 894 | - | correct -> no-answer | 716 -> 2048 | yes / no | 34 |
| gsm8k | 926 | - | wrong -> correct | 606 -> 498 | yes / yes | 14 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 467 | yes / yes | 11 |
| gsm8k | 960 | - | correct -> no-answer | 571 -> 2048 | yes / no | 35 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 223 | yes / yes | 6 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 327 | yes / yes | 8 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 363 | yes / yes | 8 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 405 | yes / yes | 12 |
| gsm8k | 991 | - | correct -> wrong | 774 -> 1176 | yes / yes | 32 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 414 | yes / yes | 11 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 269 | yes / yes | 8 |
| gsm8k | 1056 | - | wrong -> correct | 370 -> 358 | yes / yes | 8 |
| gsm8k | 1059 | - | wrong -> correct | 239 -> 262 | yes / yes | 7 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 381 | yes / yes | 11 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 295 | yes / yes | 7 |
| gsm8k | 1084 | - | wrong -> correct | 378 -> 296 | yes / yes | 6 |
| gsm8k | 1089 | - | correct -> wrong | 247 -> 323 | yes / yes | 8 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 274 | yes / yes | 8 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 343 | yes / yes | 11 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 420 | yes / yes | 10 |
| gsm8k | 1183 | - | correct -> wrong | 433 -> 436 | yes / yes | 12 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 755 | yes / yes | 20 |
| gsm8k | 1190 | - | wrong -> correct | 532 -> 563 | yes / yes | 14 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 290 | yes / yes | 9 |
| gsm8k | 1201 | - | wrong -> correct | 370 -> 514 | yes / yes | 15 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 268 | yes / yes | 7 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 322 | yes / yes | 9 |
| gsm8k | 1251 | - | wrong -> correct | 356 -> 487 | yes / yes | 12 |
| gsm8k | 1258 | - | wrong -> correct | 368 -> 324 | yes / yes | 9 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 413 | yes / yes | 13 |
| gsm8k | 1282 | - | correct -> wrong | 277 -> 320 | yes / yes | 9 |
| gsm8k | 1310 | - | correct -> wrong | 488 -> 432 | yes / yes | 13 |
| math500 | 7 | test/precalculus/927.json | correct -> wrong | 614 -> 850 | yes / yes | 15 |
| math500 | 14 | test/precalculus/1303.json | wrong -> correct | 394 -> 486 | yes / yes | 12 |
| math500 | 19 | test/intermediate_algebra/1000.json | correct -> no-answer | 1336 -> 2048 | yes / no | 28 |
| math500 | 26 | test/counting_and_probability/525.json | wrong -> correct | 1246 -> 1809 | yes / yes | 51 |
| math500 | 32 | test/counting_and_probability/134.json | correct -> wrong | 475 -> 465 | yes / yes | 11 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 873 | yes / yes | 17 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 994 | yes / yes | 18 |
| math500 | 68 | test/precalculus/1313.json | no-answer -> correct | 2048 -> 877 | no / yes | 14 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 492 | no / yes | 9 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 436 | yes / yes | 12 |
| math500 | 82 | test/algebra/2700.json | correct -> no-answer | 1122 -> 2048 | yes / no | 34 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 224 | yes / yes | 6 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 586 | yes / yes | 11 |
| math500 | 97 | test/prealgebra/105.json | correct -> no-answer | 324 -> 2048 | yes / no | 36 |
| math500 | 108 | test/intermediate_algebra/894.json | no-answer -> correct | 2048 -> 1749 | no / yes | 43 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 858 -> 2048 | yes / no | 32 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 461 | no / yes | 14 |
| math500 | 130 | test/number_theory/753.json | correct -> wrong | 603 -> 555 | yes / yes | 16 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1205 | no / yes | 30 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> no-answer | 1447 -> 2048 | yes / no | 37 |
| math500 | 150 | test/intermediate_algebra/964.json | no-answer -> correct | 2048 -> 1886 | no / yes | 20 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 37 |
| math500 | 165 | test/prealgebra/1356.json | correct -> no-answer | 364 -> 2048 | yes / no | 18 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1217 -> 1231 | yes / yes | 32 |
| math500 | 194 | test/intermediate_algebra/2196.json | correct -> wrong | 1419 -> 1739 | yes / yes | 35 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> no-answer | 1036 -> 2048 | yes / no | 14 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 197 | yes / yes | 5 |
| math500 | 242 | test/algebra/2626.json | correct -> wrong | 504 -> 685 | yes / yes | 18 |
| math500 | 249 | test/number_theory/1065.json | correct -> no-answer | 1335 -> 2048 | yes / no | 47 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 439 | yes / yes | 9 |
| math500 | 274 | test/geometry/686.json | wrong -> correct | 1446 -> 563 | yes / yes | 15 |
| math500 | 285 | test/intermediate_algebra/1411.json | correct -> wrong | 1473 -> 2048 | yes / no | 33 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1442 | yes / yes | 19 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 545 -> 824 | yes / yes | 23 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 1348 | yes / yes | 30 |
| math500 | 323 | test/counting_and_probability/870.json | correct -> wrong | 2048 -> 1786 | no / yes | 35 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1022 -> 788 | yes / yes | 21 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 391 | yes / yes | 12 |
| math500 | 355 | test/intermediate_algebra/1166.json | no-answer -> correct | 2048 -> 2048 | no / no | 47 |
| math500 | 359 | test/intermediate_algebra/1407.json | correct -> no-answer | 712 -> 2048 | yes / no | 44 |
| math500 | 360 | test/precalculus/96.json | correct -> wrong | 675 -> 586 | yes / yes | 16 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 514 | yes / yes | 13 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 822 | yes / yes | 23 |
| math500 | 382 | test/intermediate_algebra/1111.json | correct -> wrong | 1087 -> 746 | yes / yes | 12 |
| math500 | 394 | test/intermediate_algebra/1791.json | no-answer -> correct | 2048 -> 1906 | no / yes | 42 |
| math500 | 403 | test/number_theory/928.json | correct -> wrong | 546 -> 914 | yes / yes | 22 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 825 | no / yes | 15 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1324 -> 2048 | yes / no | 34 |
| math500 | 436 | test/counting_and_probability/10.json | correct -> no-answer | 893 -> 2048 | yes / no | 16 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 49 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1070 | yes / yes | 21 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 414 | yes / yes | 11 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 367 | yes / yes | 11 |
| humaneval | 40 | HumanEval/40 | passed -> failed | 611 -> 644 | yes / yes | 14 |
| humaneval | 75 | HumanEval/75 | passed -> failed | 409 -> 451 | yes / yes | 10 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 530 | yes / yes | 15 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 544 | yes / yes | 16 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 685 | yes / yes | 15 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 407 | yes / yes | 6 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 368 | yes / yes | 10 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 580 | yes / yes | 16 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 432 | yes / yes | 11 |
| mbpp | 8 | 56 | passed -> no-code | 782 -> 2048 | yes / no | 15 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 588 | yes / yes | 17 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 194 | yes / yes | 6 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 327 | yes / yes | 7 |
| mbpp | 47 | 100 | passed -> failed | 315 -> 288 | yes / yes | 7 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 242 | yes / yes | 6 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 289 | yes / yes | 9 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 570 | yes / yes | 17 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 336 | yes / yes | 10 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 261 | yes / yes | 6 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 221 | yes / yes | 4 |
| mbpp | 158 | 295 | failed -> passed | 283 -> 322 | yes / yes | 9 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 330 | yes / yes | 9 |
| mbpp | 173 | 388 | failed -> passed | 249 -> 249 | yes / yes | 8 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 259 | yes / yes | 7 |
| mbpp | 184 | 399 | failed -> passed | 265 -> 359 | yes / yes | 10 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 165 | yes / yes | 6 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 383 | yes / yes | 11 |
| mbpp | 207 | 426 | passed -> failed | 207 -> 203 | yes / yes | 2 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 218 | yes / yes | 7 |

### D3-drafterled-delta4 (174: 79 rule only, 95 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 216 | yes / yes | 6 |
| gsm8k | 37 | - | correct -> wrong | 562 -> 499 | yes / yes | 15 |
| gsm8k | 54 | - | correct -> no-answer | 522 -> 2048 | yes / no | 23 |
| gsm8k | 58 | - | correct -> wrong | 352 -> 385 | yes / yes | 12 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 386 | yes / yes | 10 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 522 | yes / yes | 15 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 272 | yes / yes | 8 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 482 | yes / yes | 11 |
| gsm8k | 162 | - | wrong -> correct | 446 -> 306 | yes / yes | 8 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 267 | yes / yes | 4 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 608 | yes / yes | 14 |
| gsm8k | 187 | - | wrong -> correct | 410 -> 304 | yes / yes | 9 |
| gsm8k | 234 | - | wrong -> correct | 305 -> 375 | yes / yes | 11 |
| gsm8k | 236 | - | correct -> wrong | 464 -> 1502 | yes / yes | 31 |
| gsm8k | 313 | - | correct -> wrong | 438 -> 485 | yes / yes | 13 |
| gsm8k | 323 | - | correct -> wrong | 339 -> 419 | yes / yes | 9 |
| gsm8k | 330 | - | wrong -> correct | 388 -> 342 | yes / yes | 10 |
| gsm8k | 340 | - | wrong -> correct | 435 -> 269 | yes / yes | 8 |
| gsm8k | 373 | - | correct -> wrong | 228 -> 249 | yes / yes | 8 |
| gsm8k | 403 | - | wrong -> correct | 492 -> 413 | yes / yes | 7 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 370 | yes / yes | 5 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 390 | yes / yes | 9 |
| gsm8k | 450 | - | wrong -> correct | 633 -> 657 | yes / yes | 19 |
| gsm8k | 464 | - | correct -> wrong | 355 -> 301 | yes / yes | 6 |
| gsm8k | 466 | - | correct -> wrong | 446 -> 405 | yes / yes | 9 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 519 | yes / yes | 14 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 232 | yes / yes | 4 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 302 | yes / yes | 4 |
| gsm8k | 530 | - | wrong -> correct | 385 -> 391 | yes / yes | 10 |
| gsm8k | 539 | - | correct -> wrong | 255 -> 310 | yes / yes | 9 |
| gsm8k | 547 | - | correct -> wrong | 265 -> 287 | yes / yes | 6 |
| gsm8k | 556 | - | correct -> wrong | 192 -> 106 | yes / yes | 2 |
| gsm8k | 563 | - | wrong -> correct | 264 -> 276 | yes / yes | 8 |
| gsm8k | 574 | - | wrong -> correct | 312 -> 372 | yes / yes | 9 |
| gsm8k | 580 | - | correct -> wrong | 444 -> 390 | yes / yes | 11 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 370 | yes / yes | 10 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 400 | yes / yes | 7 |
| gsm8k | 608 | - | correct -> wrong | 309 -> 417 | yes / yes | 6 |
| gsm8k | 611 | - | correct -> wrong | 425 -> 377 | yes / yes | 10 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 172 | yes / yes | 3 |
| gsm8k | 711 | - | correct -> wrong | 347 -> 372 | yes / yes | 9 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 509 | yes / yes | 13 |
| gsm8k | 734 | - | correct -> wrong | 301 -> 251 | yes / yes | 5 |
| gsm8k | 754 | - | wrong -> correct | 607 -> 633 | yes / yes | 18 |
| gsm8k | 763 | - | correct -> wrong | 255 -> 834 | yes / yes | 24 |
| gsm8k | 768 | - | correct -> wrong | 328 -> 331 | yes / yes | 9 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 266 | yes / yes | 6 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 309 | yes / yes | 8 |
| gsm8k | 798 | - | wrong -> correct | 483 -> 562 | yes / yes | 12 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 396 | yes / yes | 11 |
| gsm8k | 814 | - | wrong -> correct | 529 -> 504 | yes / yes | 14 |
| gsm8k | 827 | - | wrong -> correct | 565 -> 444 | yes / yes | 12 |
| gsm8k | 830 | - | wrong -> correct | 472 -> 392 | yes / yes | 10 |
| gsm8k | 837 | - | correct -> wrong | 334 -> 312 | yes / yes | 7 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 362 | yes / yes | 6 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 240 | yes / yes | 5 |
| gsm8k | 894 | - | correct -> wrong | 716 -> 1822 | yes / yes | 29 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 514 | yes / yes | 14 |
| gsm8k | 960 | - | correct -> wrong | 571 -> 633 | yes / yes | 19 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 225 | yes / yes | 7 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 327 | yes / yes | 8 |
| gsm8k | 982 | - | correct -> wrong | 379 -> 506 | yes / yes | 14 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 335 | yes / yes | 9 |
| gsm8k | 1003 | - | correct -> wrong | 354 -> 503 | yes / yes | 11 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 408 | yes / yes | 11 |
| gsm8k | 1030 | - | no-answer -> correct | 2048 -> 758 | no / yes | 20 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 270 | yes / yes | 7 |
| gsm8k | 1046 | - | wrong -> correct | 375 -> 331 | yes / yes | 8 |
| gsm8k | 1056 | - | wrong -> correct | 370 -> 346 | yes / yes | 7 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 472 | yes / yes | 14 |
| gsm8k | 1077 | - | wrong -> correct | 779 -> 630 | yes / yes | 18 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 280 | yes / yes | 6 |
| gsm8k | 1084 | - | wrong -> correct | 378 -> 283 | yes / yes | 9 |
| gsm8k | 1089 | - | correct -> wrong | 247 -> 259 | yes / yes | 5 |
| gsm8k | 1105 | - | correct -> wrong | 559 -> 541 | yes / yes | 12 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 256 | yes / yes | 8 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 307 | yes / yes | 10 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 423 | yes / yes | 11 |
| gsm8k | 1166 | - | no-answer -> correct | 2048 -> 1027 | no / yes | 22 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 1041 | yes / yes | 30 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 264 | yes / yes | 9 |
| gsm8k | 1227 | - | wrong -> correct | 242 -> 312 | yes / yes | 7 |
| gsm8k | 1230 | - | correct -> wrong | 300 -> 277 | yes / yes | 8 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 311 | yes / yes | 8 |
| gsm8k | 1251 | - | wrong -> correct | 356 -> 294 | yes / yes | 8 |
| gsm8k | 1258 | - | wrong -> correct | 368 -> 303 | yes / yes | 8 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 356 | yes / yes | 11 |
| gsm8k | 1314 | - | correct -> wrong | 377 -> 506 | yes / yes | 14 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 235 | yes / yes | 6 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 922 | yes / yes | 18 |
| math500 | 46 | test/precalculus/285.json | correct -> wrong | 927 -> 1597 | yes / yes | 41 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 775 | yes / yes | 14 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 1003 | yes / yes | 19 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 531 | no / yes | 15 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 520 | yes / yes | 12 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 224 | yes / yes | 6 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 531 | yes / yes | 12 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1276 -> 1317 | yes / yes | 21 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 858 -> 2048 | yes / no | 40 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 452 | no / yes | 13 |
| math500 | 130 | test/number_theory/753.json | correct -> wrong | 603 -> 819 | yes / yes | 19 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1994 | no / yes | 40 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> no-answer | 1447 -> 2048 | yes / no | 45 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 52 |
| math500 | 166 | test/prealgebra/1003.json | correct -> wrong | 1217 -> 1100 | yes / yes | 27 |
| math500 | 176 | test/number_theory/598.json | correct -> wrong | 469 -> 731 | yes / yes | 20 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1355 -> 664 | yes / yes | 18 |
| math500 | 180 | test/prealgebra/1908.json | correct -> wrong | 557 -> 362 | yes / yes | 10 |
| math500 | 194 | test/intermediate_algebra/2196.json | correct -> no-answer | 1419 -> 2048 | yes / no | 54 |
| math500 | 206 | test/precalculus/541.json | correct -> wrong | 487 -> 375 | yes / yes | 10 |
| math500 | 217 | test/number_theory/417.json | correct -> no-answer | 876 -> 2048 | yes / no | 28 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1565 | yes / yes | 45 |
| math500 | 222 | test/geometry/547.json | correct -> wrong | 500 -> 512 | yes / yes | 11 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 726 -> 1443 | yes / yes | 23 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 185 | yes / yes | 4 |
| math500 | 246 | test/algebra/1787.json | wrong -> correct | 380 -> 300 | yes / yes | 8 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 408 | yes / yes | 8 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1098 -> 484 | yes / yes | 13 |
| math500 | 281 | test/prealgebra/260.json | correct -> wrong | 443 -> 457 | yes / yes | 12 |
| math500 | 282 | test/algebra/1184.json | correct -> wrong | 340 -> 687 | yes / yes | 16 |
| math500 | 285 | test/intermediate_algebra/1411.json | correct -> no-answer | 1473 -> 2048 | yes / no | 43 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1341 | yes / yes | 20 |
| math500 | 291 | test/counting_and_probability/25149.json | correct -> wrong | 462 -> 530 | yes / yes | 14 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 716 -> 829 | yes / yes | 24 |
| math500 | 297 | test/number_theory/1172.json | correct -> wrong | 749 -> 831 | yes / yes | 21 |
| math500 | 317 | test/intermediate_algebra/2152.json | correct -> no-answer | 1837 -> 2048 | yes / no | 52 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 1576 | yes / yes | 29 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1418 -> 2048 | yes / no | 34 |
| math500 | 338 | test/number_theory/368.json | correct -> wrong | 262 -> 688 | yes / yes | 14 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 301 | yes / yes | 8 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 329 | yes / yes | 8 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 633 | yes / yes | 14 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 806 | no / yes | 15 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1324 -> 2048 | yes / no | 48 |
| math500 | 466 | test/precalculus/703.json | correct -> wrong | 1525 -> 1530 | yes / yes | 38 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 263 -> 296 | yes / yes | 9 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 997 | no / yes | 20 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 933 -> 928 | yes / yes | 24 |
| math500 | 491 | test/prealgebra/1128.json | wrong -> correct | 426 -> 536 | yes / yes | 16 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 567 | no / yes | 8 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1330 | yes / yes | 25 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 465 | yes / yes | 14 |
| humaneval | 64 | HumanEval/64 | failed -> passed | 491 -> 498 | yes / yes | 10 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 494 | yes / yes | 13 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 597 | yes / yes | 15 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 971 | yes / yes | 25 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 440 | yes / yes | 11 |
| humaneval | 116 | HumanEval/116 | passed -> failed | 369 -> 433 | yes / yes | 13 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 458 | yes / yes | 8 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 835 | yes / yes | 23 |
| mbpp | 0 | 11 | failed -> passed | 408 -> 332 | yes / yes | 11 |
| mbpp | 8 | 56 | passed -> no-code | 782 -> 2048 | yes / no | 9 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 194 | yes / yes | 6 |
| mbpp | 24 | 74 | failed -> passed | 607 -> 394 | yes / yes | 12 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 324 | yes / yes | 7 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 627 | yes / yes | 19 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 237 | yes / yes | 3 |
| mbpp | 56 | 111 | passed -> failed | 341 -> 327 | yes / yes | 10 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 293 | yes / yes | 9 |
| mbpp | 63 | 120 | passed -> failed | 335 -> 538 | yes / yes | 9 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 337 | yes / yes | 5 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 272 | yes / yes | 7 |
| mbpp | 130 | 264 | passed -> failed | 242 -> 270 | yes / yes | 8 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 221 | yes / yes | 4 |
| mbpp | 158 | 295 | failed -> passed | 283 -> 288 | yes / yes | 8 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 324 | yes / yes | 9 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 277 | yes / yes | 9 |
| mbpp | 184 | 399 | failed -> passed | 265 -> 400 | yes / yes | 13 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 175 | yes / yes | 5 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 400 | yes / yes | 11 |
| mbpp | 200 | 418 | passed -> failed | 222 -> 249 | yes / yes | 8 |
| mbpp | 233 | 453 | failed -> passed | 261 -> 278 | yes / yes | 8 |
| mbpp | 239 | 459 | passed -> failed | 257 -> 404 | yes / yes | 12 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 218 | yes / yes | 7 |

### D4-free-delta4 (156: 71 rule only, 85 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 236 | yes / yes | 6 |
| gsm8k | 37 | - | correct -> wrong | 562 -> 401 | yes / yes | 11 |
| gsm8k | 70 | - | correct -> wrong | 347 -> 259 | yes / yes | 7 |
| gsm8k | 86 | - | correct -> wrong | 344 -> 481 | yes / yes | 14 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 549 | yes / yes | 14 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 326 | yes / yes | 9 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 316 | yes / yes | 9 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 447 | yes / yes | 13 |
| gsm8k | 201 | - | correct -> wrong | 342 -> 318 | yes / yes | 9 |
| gsm8k | 303 | - | correct -> wrong | 518 -> 510 | yes / yes | 14 |
| gsm8k | 330 | - | wrong -> correct | 388 -> 416 | yes / yes | 9 |
| gsm8k | 369 | - | correct -> wrong | 423 -> 455 | yes / yes | 12 |
| gsm8k | 403 | - | wrong -> correct | 492 -> 390 | yes / yes | 8 |
| gsm8k | 407 | - | correct -> wrong | 305 -> 299 | yes / yes | 5 |
| gsm8k | 408 | - | correct -> wrong | 300 -> 297 | yes / yes | 6 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 334 | yes / yes | 10 |
| gsm8k | 410 | - | correct -> wrong | 331 -> 363 | yes / yes | 8 |
| gsm8k | 417 | - | wrong -> correct | 370 -> 402 | yes / yes | 10 |
| gsm8k | 427 | - | wrong -> correct | 500 -> 377 | yes / yes | 10 |
| gsm8k | 428 | - | wrong -> correct | 466 -> 609 | yes / yes | 16 |
| gsm8k | 450 | - | wrong -> correct | 633 -> 470 | yes / yes | 12 |
| gsm8k | 464 | - | correct -> wrong | 355 -> 301 | yes / yes | 6 |
| gsm8k | 466 | - | correct -> wrong | 446 -> 435 | yes / yes | 10 |
| gsm8k | 473 | - | correct -> wrong | 250 -> 368 | yes / yes | 10 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 584 | yes / yes | 14 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 196 | yes / yes | 5 |
| gsm8k | 527 | - | correct -> wrong | 416 -> 414 | yes / yes | 11 |
| gsm8k | 530 | - | wrong -> correct | 385 -> 362 | yes / yes | 9 |
| gsm8k | 539 | - | correct -> wrong | 255 -> 267 | yes / yes | 8 |
| gsm8k | 547 | - | correct -> wrong | 265 -> 314 | yes / yes | 8 |
| gsm8k | 563 | - | wrong -> correct | 264 -> 224 | yes / yes | 7 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 374 | yes / yes | 11 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 391 | yes / yes | 9 |
| gsm8k | 603 | - | wrong -> correct | 443 -> 432 | yes / yes | 12 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 221 | yes / yes | 4 |
| gsm8k | 740 | - | correct -> wrong | 348 -> 451 | yes / yes | 13 |
| gsm8k | 768 | - | correct -> wrong | 328 -> 327 | yes / yes | 5 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 330 | yes / yes | 7 |
| gsm8k | 798 | - | wrong -> correct | 483 -> 732 | yes / yes | 18 |
| gsm8k | 831 | - | correct -> wrong | 424 -> 441 | yes / yes | 13 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 406 | yes / yes | 5 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 237 | yes / yes | 6 |
| gsm8k | 847 | - | wrong -> correct | 444 -> 296 | yes / yes | 7 |
| gsm8k | 880 | - | correct -> wrong | 526 -> 339 | yes / yes | 9 |
| gsm8k | 906 | - | unparsed -> correct | 224 -> 268 | yes / yes | 7 |
| gsm8k | 953 | - | wrong -> correct | 589 -> 571 | yes / yes | 17 |
| gsm8k | 960 | - | correct -> wrong | 571 -> 500 | yes / yes | 11 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 218 | yes / yes | 6 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 328 | yes / yes | 10 |
| gsm8k | 1003 | - | correct -> wrong | 354 -> 408 | yes / yes | 10 |
| gsm8k | 1006 | - | correct -> wrong | 309 -> 315 | yes / yes | 8 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 265 | yes / yes | 8 |
| gsm8k | 1056 | - | wrong -> correct | 370 -> 429 | yes / yes | 12 |
| gsm8k | 1068 | - | correct -> wrong | 256 -> 294 | yes / yes | 8 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 425 | yes / yes | 12 |
| gsm8k | 1077 | - | wrong -> correct | 779 -> 545 | yes / yes | 15 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 243 | yes / yes | 6 |
| gsm8k | 1084 | - | wrong -> correct | 378 -> 302 | yes / yes | 6 |
| gsm8k | 1089 | - | correct -> wrong | 247 -> 322 | yes / yes | 9 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 256 | yes / yes | 6 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 313 | yes / yes | 9 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 472 | yes / yes | 12 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 776 | yes / yes | 22 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 333 | yes / yes | 9 |
| gsm8k | 1201 | - | wrong -> correct | 370 -> 859 | yes / yes | 25 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 403 | yes / yes | 10 |
| gsm8k | 1258 | - | wrong -> correct | 368 -> 288 | yes / yes | 9 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 358 | yes / yes | 9 |
| gsm8k | 1310 | - | correct -> wrong | 488 -> 491 | yes / yes | 13 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 237 | yes / yes | 5 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 976 | yes / yes | 14 |
| math500 | 18 | test/geometry/434.json | wrong -> correct | 815 -> 1351 | yes / yes | 36 |
| math500 | 26 | test/counting_and_probability/525.json | wrong -> correct | 1246 -> 1215 | yes / yes | 34 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1105 -> 1078 | yes / yes | 14 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 1115 -> 859 | yes / yes | 24 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 981 | yes / yes | 24 |
| math500 | 64 | test/precalculus/1146.json | no-answer -> correct | 2048 -> 616 | no / yes | 15 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 499 | no / yes | 9 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 393 | yes / yes | 10 |
| math500 | 74 | test/precalculus/24313.json | correct -> wrong | 456 -> 477 | yes / yes | 10 |
| math500 | 82 | test/algebra/2700.json | correct -> no-answer | 1122 -> 2048 | yes / no | 23 |
| math500 | 88 | test/algebra/892.json | correct -> no-answer | 1247 -> 2048 | yes / no | 59 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1276 -> 1408 | yes / yes | 23 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 539 | no / yes | 12 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1408 | no / yes | 33 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> no-answer | 1447 -> 2048 | yes / no | 44 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 32 |
| math500 | 156 | test/precalculus/117.json | no-answer -> correct | 2048 -> 2035 | no / yes | 31 |
| math500 | 163 | test/algebra/2517.json | correct -> no-answer | 1757 -> 2048 | yes / no | 24 |
| math500 | 164 | test/precalculus/697.json | wrong -> correct | 530 -> 579 | yes / yes | 15 |
| math500 | 166 | test/prealgebra/1003.json | correct -> no-answer | 1217 -> 2048 | yes / no | 40 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1372 | yes / yes | 37 |
| math500 | 222 | test/geometry/547.json | correct -> no-answer | 500 -> 2048 | yes / no | 17 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 190 | yes / yes | 3 |
| math500 | 236 | test/precalculus/989.json | correct -> wrong | 1689 -> 1076 | yes / yes | 23 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 420 | yes / yes | 11 |
| math500 | 267 | test/geometry/226.json | correct -> no-answer | 460 -> 2048 | yes / no | 40 |
| math500 | 285 | test/intermediate_algebra/1411.json | correct -> no-answer | 1473 -> 2048 | yes / no | 41 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1400 | yes / yes | 26 |
| math500 | 295 | test/precalculus/1201.json | correct -> wrong | 1187 -> 1676 | yes / yes | 41 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 716 -> 997 | yes / yes | 28 |
| math500 | 302 | test/prealgebra/465.json | correct -> wrong | 545 -> 1553 | yes / yes | 39 |
| math500 | 307 | test/precalculus/695.json | correct -> wrong | 819 -> 731 | yes / yes | 18 |
| math500 | 323 | test/counting_and_probability/870.json | correct -> wrong | 2048 -> 1482 | no / yes | 40 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1022 -> 639 | yes / yes | 11 |
| math500 | 332 | test/intermediate_algebra/190.json | correct -> no-answer | 1517 -> 2048 | yes / no | 20 |
| math500 | 338 | test/number_theory/368.json | correct -> wrong | 262 -> 560 | yes / yes | 12 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 303 | yes / yes | 9 |
| math500 | 351 | test/precalculus/826.json | correct -> wrong | 909 -> 1186 | yes / yes | 21 |
| math500 | 358 | test/intermediate_algebra/860.json | correct -> wrong | 574 -> 534 | yes / yes | 16 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 363 | yes / yes | 10 |
| math500 | 380 | test/intermediate_algebra/1992.json | wrong -> correct | 932 -> 673 | yes / yes | 19 |
| math500 | 408 | test/precalculus/398.json | no-answer -> correct | 2048 -> 1601 | no / yes | 35 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 689 | no / yes | 11 |
| math500 | 419 | test/precalculus/145.json | no-answer -> correct | 2048 -> 1616 | no / yes | 34 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1324 -> 2048 | yes / no | 43 |
| math500 | 468 | test/algebra/224.json | wrong -> correct | 263 -> 301 | yes / yes | 8 |
| math500 | 470 | test/intermediate_algebra/158.json | no-answer -> correct | 2048 -> 1055 | no / yes | 23 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 1933 | no / yes | 44 |
| math500 | 491 | test/prealgebra/1128.json | wrong -> correct | 426 -> 463 | yes / yes | 10 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 1042 | no / yes | 20 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> no-answer | 1382 -> 2048 | yes / no | 40 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 385 | yes / yes | 12 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 483 | yes / yes | 12 |
| humaneval | 67 | HumanEval/67 | failed -> passed | 469 -> 377 | yes / yes | 10 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 498 | yes / yes | 12 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 600 | yes / yes | 18 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 572 | yes / yes | 14 |
| humaneval | 93 | HumanEval/93 | passed -> failed | 670 -> 525 | yes / yes | 14 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 417 | yes / yes | 9 |
| humaneval | 102 | HumanEval/102 | passed -> failed | 343 -> 359 | yes / yes | 10 |
| humaneval | 115 | HumanEval/115 | failed -> passed | 648 -> 360 | yes / yes | 7 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 617 | yes / yes | 10 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 894 | yes / yes | 24 |
| humaneval | 140 | HumanEval/140 | passed -> failed | 333 -> 426 | yes / yes | 7 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 555 | yes / yes | 8 |
| mbpp | 12 | 61 | passed -> failed | 638 -> 503 | yes / yes | 13 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 217 | yes / yes | 7 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 320 | yes / yes | 9 |
| mbpp | 50 | 103 | passed -> failed | 743 -> 659 | yes / yes | 20 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 241 | yes / yes | 2 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 370 | yes / yes | 11 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 517 | yes / yes | 16 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 426 | yes / yes | 11 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 272 | yes / yes | 5 |
| mbpp | 101 | 228 | failed -> passed | 556 -> 449 | yes / yes | 14 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 228 | yes / yes | 8 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 319 | yes / yes | 5 |
| mbpp | 173 | 388 | failed -> passed | 249 -> 245 | yes / yes | 8 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 265 | yes / yes | 6 |
| mbpp | 184 | 399 | failed -> passed | 265 -> 364 | yes / yes | 12 |
| mbpp | 186 | 401 | passed -> failed | 454 -> 415 | yes / yes | 13 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 412 | yes / yes | 13 |
| mbpp | 196 | 413 | passed -> failed | 279 -> 302 | yes / yes | 10 |
| mbpp | 233 | 453 | failed -> passed | 261 -> 399 | yes / yes | 10 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 242 | yes / yes | 7 |

### R3-relaxcut-delta4 (167: 75 rule only, 92 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 16 | - | wrong -> correct | 237 -> 218 | yes / yes | 6 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 491 | yes / yes | 14 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 306 | yes / yes | 7 |
| gsm8k | 157 | - | wrong -> correct | 477 -> 463 | yes / yes | 13 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 289 | yes / yes | 7 |
| gsm8k | 165 | - | correct -> unparsed | 244 -> 291 | yes / yes | 9 |
| gsm8k | 184 | - | correct -> wrong | 520 -> 600 | yes / yes | 16 |
| gsm8k | 297 | - | wrong -> correct | 328 -> 343 | yes / yes | 6 |
| gsm8k | 313 | - | correct -> wrong | 438 -> 626 | yes / yes | 17 |
| gsm8k | 323 | - | correct -> wrong | 339 -> 449 | yes / yes | 10 |
| gsm8k | 330 | - | wrong -> correct | 388 -> 339 | yes / yes | 10 |
| gsm8k | 373 | - | correct -> wrong | 228 -> 249 | yes / yes | 8 |
| gsm8k | 392 | - | correct -> wrong | 284 -> 306 | yes / yes | 10 |
| gsm8k | 403 | - | wrong -> correct | 492 -> 530 | yes / yes | 15 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 393 | yes / yes | 7 |
| gsm8k | 417 | - | wrong -> correct | 370 -> 399 | yes / yes | 11 |
| gsm8k | 427 | - | wrong -> correct | 500 -> 353 | yes / yes | 11 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 390 | yes / yes | 9 |
| gsm8k | 450 | - | wrong -> correct | 633 -> 453 | yes / yes | 12 |
| gsm8k | 464 | - | correct -> wrong | 355 -> 301 | yes / yes | 6 |
| gsm8k | 466 | - | correct -> wrong | 446 -> 437 | yes / yes | 12 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 468 | yes / yes | 12 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 255 | yes / yes | 6 |
| gsm8k | 530 | - | wrong -> correct | 385 -> 314 | yes / yes | 7 |
| gsm8k | 547 | - | correct -> wrong | 265 -> 265 | yes / yes | 5 |
| gsm8k | 563 | - | wrong -> correct | 264 -> 281 | yes / yes | 8 |
| gsm8k | 574 | - | wrong -> correct | 312 -> 343 | yes / yes | 10 |
| gsm8k | 576 | - | wrong -> correct | 325 -> 362 | yes / yes | 7 |
| gsm8k | 580 | - | correct -> wrong | 444 -> 469 | yes / yes | 12 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 367 | yes / yes | 10 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 394 | yes / yes | 10 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 167 | yes / yes | 4 |
| gsm8k | 699 | - | correct -> wrong | 191 -> 239 | yes / yes | 6 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 494 | yes / yes | 11 |
| gsm8k | 734 | - | correct -> wrong | 301 -> 251 | yes / yes | 5 |
| gsm8k | 750 | - | correct -> wrong | 267 -> 246 | yes / yes | 7 |
| gsm8k | 779 | - | correct -> wrong | 358 -> 396 | yes / yes | 10 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 316 | yes / yes | 5 |
| gsm8k | 798 | - | wrong -> correct | 483 -> 437 | yes / yes | 11 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 380 | yes / yes | 11 |
| gsm8k | 827 | - | wrong -> correct | 565 -> 363 | yes / yes | 11 |
| gsm8k | 831 | - | correct -> wrong | 424 -> 460 | yes / yes | 14 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 227 | yes / yes | 2 |
| gsm8k | 894 | - | correct -> wrong | 716 -> 1312 | yes / yes | 37 |
| gsm8k | 924 | - | correct -> no-answer | 358 -> 2048 | yes / no | 19 |
| gsm8k | 928 | - | correct -> wrong | 343 -> 221 | yes / yes | 6 |
| gsm8k | 952 | - | wrong -> correct | 309 -> 270 | yes / yes | 5 |
| gsm8k | 960 | - | correct -> wrong | 571 -> 578 | yes / yes | 17 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 250 | yes / yes | 8 |
| gsm8k | 972 | - | wrong -> correct | 351 -> 318 | yes / yes | 9 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 359 | yes / yes | 10 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 332 | yes / yes | 8 |
| gsm8k | 1003 | - | correct -> wrong | 354 -> 516 | yes / yes | 12 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 406 | yes / yes | 12 |
| gsm8k | 1030 | - | no-answer -> correct | 2048 -> 708 | no / yes | 21 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 235 | yes / yes | 6 |
| gsm8k | 1056 | - | wrong -> correct | 370 -> 344 | yes / yes | 8 |
| gsm8k | 1068 | - | correct -> wrong | 256 -> 236 | yes / yes | 4 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 414 | yes / yes | 12 |
| gsm8k | 1082 | - | correct -> wrong | 287 -> 286 | yes / yes | 7 |
| gsm8k | 1105 | - | correct -> wrong | 559 -> 509 | yes / yes | 12 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 256 | yes / yes | 7 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 315 | yes / yes | 10 |
| gsm8k | 1166 | - | no-answer -> correct | 2048 -> 590 | no / yes | 13 |
| gsm8k | 1188 | - | correct -> wrong | 379 -> 881 | yes / yes | 25 |
| gsm8k | 1199 | - | correct -> wrong | 260 -> 264 | yes / yes | 9 |
| gsm8k | 1217 | - | correct -> wrong | 415 -> 349 | yes / yes | 9 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 308 | yes / yes | 10 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 311 | yes / yes | 9 |
| gsm8k | 1258 | - | wrong -> correct | 368 -> 307 | yes / yes | 8 |
| gsm8k | 1265 | - | correct -> wrong | 462 -> 372 | yes / yes | 12 |
| gsm8k | 1282 | - | correct -> wrong | 277 -> 323 | yes / yes | 9 |
| gsm8k | 1314 | - | correct -> wrong | 377 -> 370 | yes / yes | 11 |
| math500 | 4 | test/algebra/1349.json | correct -> wrong | 821 -> 901 | yes / yes | 26 |
| math500 | 10 | test/number_theory/1032.json | correct -> wrong | 629 -> 967 | yes / yes | 26 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1513 -> 940 | yes / yes | 20 |
| math500 | 18 | test/geometry/434.json | wrong -> correct | 815 -> 700 | yes / yes | 16 |
| math500 | 21 | test/intermediate_algebra/607.json | correct -> wrong | 1504 -> 1025 | yes / yes | 24 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1105 -> 1188 | yes / yes | 15 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 833 -> 967 | yes / yes | 23 |
| math500 | 64 | test/precalculus/1146.json | no-answer -> correct | 2048 -> 1375 | no / yes | 27 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 744 | no / yes | 19 |
| math500 | 71 | test/number_theory/516.json | correct -> wrong | 374 -> 586 | yes / yes | 15 |
| math500 | 88 | test/algebra/892.json | correct -> wrong | 1247 -> 1170 | yes / yes | 30 |
| math500 | 90 | test/prealgebra/1761.json | wrong -> correct | 217 -> 224 | yes / yes | 6 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 525 | yes / yes | 9 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1276 -> 1361 | yes / yes | 25 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 858 -> 2048 | yes / no | 51 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 738 | no / yes | 18 |
| math500 | 136 | test/intermediate_algebra/2022.json | no-answer -> correct | 2048 -> 1451 | no / yes | 28 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> wrong | 1447 -> 1146 | yes / yes | 28 |
| math500 | 151 | test/precalculus/986.json | correct -> wrong | 891 -> 702 | yes / yes | 19 |
| math500 | 152 | test/geometry/172.json | correct -> no-answer | 1662 -> 2048 | yes / no | 33 |
| math500 | 153 | test/counting_and_probability/230.json | correct -> wrong | 408 -> 1082 | yes / yes | 30 |
| math500 | 163 | test/algebra/2517.json | correct -> no-answer | 1757 -> 2048 | yes / no | 33 |
| math500 | 166 | test/prealgebra/1003.json | correct -> no-answer | 1217 -> 2048 | yes / no | 29 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1355 -> 717 | yes / yes | 18 |
| math500 | 206 | test/precalculus/541.json | correct -> wrong | 487 -> 375 | yes / yes | 10 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 1916 | yes / yes | 53 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 726 -> 660 | yes / yes | 12 |
| math500 | 225 | test/algebra/2159.json | correct -> wrong | 326 -> 199 | yes / yes | 5 |
| math500 | 242 | test/algebra/2626.json | correct -> wrong | 504 -> 561 | yes / yes | 15 |
| math500 | 248 | test/precalculus/920.json | no-answer -> correct | 2048 -> 2040 | no / yes | 34 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 412 | yes / yes | 10 |
| math500 | 274 | test/geometry/686.json | wrong -> correct | 1446 -> 948 | yes / yes | 27 |
| math500 | 285 | test/intermediate_algebra/1411.json | correct -> no-answer | 1473 -> 2048 | yes / no | 30 |
| math500 | 287 | test/number_theory/631.json | correct -> wrong | 626 -> 670 | yes / yes | 19 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1463 | yes / yes | 30 |
| math500 | 291 | test/counting_and_probability/25149.json | correct -> wrong | 462 -> 473 | yes / yes | 11 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 716 -> 886 | yes / yes | 26 |
| math500 | 317 | test/intermediate_algebra/2152.json | correct -> wrong | 1837 -> 1608 | yes / yes | 46 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 1418 | yes / yes | 26 |
| math500 | 338 | test/number_theory/368.json | correct -> wrong | 262 -> 594 | yes / yes | 14 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 408 | yes / yes | 11 |
| math500 | 351 | test/precalculus/826.json | correct -> wrong | 909 -> 793 | yes / yes | 17 |
| math500 | 355 | test/intermediate_algebra/1166.json | no-answer -> correct | 2048 -> 1900 | no / yes | 36 |
| math500 | 358 | test/intermediate_algebra/860.json | correct -> wrong | 574 -> 468 | yes / yes | 12 |
| math500 | 365 | test/number_theory/820.json | correct -> no-answer | 1451 -> 2048 | yes / no | 59 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 329 | yes / yes | 8 |
| math500 | 390 | test/algebra/853.json | correct -> wrong | 1098 -> 1121 | yes / yes | 25 |
| math500 | 394 | test/intermediate_algebra/1791.json | no-answer -> correct | 2048 -> 1524 | no / yes | 36 |
| math500 | 396 | test/prealgebra/631.json | correct -> wrong | 723 -> 503 | yes / yes | 14 |
| math500 | 416 | test/precalculus/681.json | no-answer -> correct | 2048 -> 635 | no / yes | 11 |
| math500 | 419 | test/precalculus/145.json | no-answer -> correct | 2048 -> 1047 | no / yes | 17 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1324 -> 2048 | yes / no | 15 |
| math500 | 423 | test/number_theory/1002.json | correct -> wrong | 946 -> 1251 | yes / yes | 27 |
| math500 | 428 | test/intermediate_algebra/121.json | correct -> wrong | 1925 -> 1474 | yes / yes | 38 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 50 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1444 -> 2048 | yes / no | 37 |
| math500 | 491 | test/prealgebra/1128.json | wrong -> correct | 426 -> 612 | yes / yes | 17 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 583 | no / yes | 8 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1136 | yes / yes | 32 |
| humaneval | 19 | HumanEval/19 | failed -> passed | 467 -> 446 | yes / yes | 10 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 408 | yes / yes | 10 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 412 | yes / yes | 8 |
| humaneval | 64 | HumanEval/64 | failed -> passed | 491 -> 468 | yes / yes | 9 |
| humaneval | 81 | HumanEval/81 | passed -> failed | 771 -> 505 | yes / yes | 14 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 459 | yes / yes | 13 |
| humaneval | 93 | HumanEval/93 | passed -> failed | 670 -> 391 | yes / yes | 12 |
| humaneval | 96 | HumanEval/96 | passed -> failed | 529 -> 442 | yes / yes | 10 |
| humaneval | 116 | HumanEval/116 | passed -> failed | 369 -> 464 | yes / yes | 14 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 509 | yes / yes | 10 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 552 | yes / yes | 10 |
| mbpp | 0 | 11 | failed -> passed | 408 -> 381 | yes / yes | 11 |
| mbpp | 8 | 56 | passed -> no-code | 782 -> 2048 | yes / no | 9 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 198 | yes / yes | 7 |
| mbpp | 36 | 89 | passed -> failed | 466 -> 317 | yes / yes | 8 |
| mbpp | 39 | 92 | passed -> failed | 366 -> 370 | yes / yes | 10 |
| mbpp | 51 | 104 | failed -> passed | 215 -> 237 | yes / yes | 3 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 293 | yes / yes | 9 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 768 | yes / yes | 21 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 382 | yes / yes | 11 |
| mbpp | 83 | 145 | failed -> passed | 283 -> 254 | yes / yes | 9 |
| mbpp | 97 | 223 | passed -> failed | 542 -> 373 | yes / yes | 12 |
| mbpp | 130 | 264 | passed -> failed | 242 -> 268 | yes / yes | 8 |
| mbpp | 136 | 270 | failed -> passed | 318 -> 226 | yes / yes | 4 |
| mbpp | 156 | 293 | passed -> failed | 448 -> 559 | yes / yes | 17 |
| mbpp | 158 | 295 | failed -> passed | 283 -> 311 | yes / yes | 9 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 323 | yes / yes | 7 |
| mbpp | 173 | 388 | failed -> passed | 249 -> 251 | yes / yes | 7 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 265 | yes / yes | 8 |
| mbpp | 184 | 399 | failed -> passed | 265 -> 402 | yes / yes | 11 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 176 | yes / yes | 5 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 414 | yes / yes | 11 |
| mbpp | 207 | 426 | passed -> failed | 207 -> 203 | yes / yes | 2 |
| mbpp | 233 | 453 | failed -> passed | 261 -> 278 | yes / yes | 8 |
| mbpp | 251 | 474 | failed -> passed | 287 -> 218 | yes / yes | 7 |

## 8. Each arm against the reference rule `auf-delta4` (paired)

diff = arm - `auf-delta4`, in points; ratios are arm over `auf-delta4`. The statistics are the ones of sections 3 and 5 (paired percentile bootstrap over prompts, stratified by set for the pooled row; exact McNemar). The O1 rounds criterion of proposal section 5 is a rounds ratio of at most x0.97 against the best fixed rule at the same admission rate (section 9 shows the rates).

### D2-sampled-delta4 against auf-delta4: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1205 (91.4%) | 1207 (91.5%) | -0.2 | [-1.4, +1.1] | 1175 | 30 | 32 | 82 | 0.899 |
| math500 | 500 | 396 (79.2%) | 400 (80.0%) | -0.8 | [-3.4, +1.8] | 375 | 21 | 25 | 79 | 0.659 |
| humaneval | 164 | 135 (82.3%) | 136 (82.9%) | -0.6 | [-4.3, +3.0] | 131 | 4 | 5 | 24 | 1.000 |
| mbpp | 257 | 163 (63.4%) | 164 (63.8%) | -0.4 | [-2.7, +1.9] | 158 | 5 | 6 | 88 | 1.000 |
| **pooled** | 2240 | 1899 (84.8%) | 1907 (85.1%) | -0.4 | [-1.3, +0.6] | 1839 | 60 | 68 | 273 | 0.536 |

### D2-sampled-delta4 against auf-delta4: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 7.936 | 7.834 | x0.987 [0.980, 0.994] | x1.025 [1.008, 1.042] | x1.012 [0.998, 1.028] | 2.32 | 2.30 | 0.00430 | 0.00430 |
| math500 | 500 | 9.339 | 9.298 | x0.996 [0.981, 1.011] | x1.044 [1.013, 1.076] | x1.039 [1.008, 1.073] | 2.11 | 2.01 | 0.00274 | 0.00263 |
| humaneval | 164 | 7.843 | 7.740 | x0.987 [0.951, 1.018] | x1.007 [0.958, 1.056] | x0.994 [0.940, 1.050] | 2.26 | 2.32 | 0.00419 | 0.00449 |
| mbpp | 257 | 6.682 | 6.915 | x1.035 [1.000, 1.075] | x1.023 [0.981, 1.071] | x1.059 [0.992, 1.140] | 2.63 | 2.41 | 0.00533 | 0.00468 |
| **pooled** | 2240 | 8.313 | 8.277 | x0.996 [0.988, 1.004] | x1.030 [1.016, 1.046] | x1.026 [1.010, 1.043] | 2.26 | 2.19 | 0.00373 | 0.00365 |

### D3-drafterled-delta4 against auf-delta4: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1211 (91.8%) | 1207 (91.5%) | +0.3 | [-0.8, +1.4] | 1180 | 31 | 27 | 81 | 0.694 |
| math500 | 500 | 393 (78.6%) | 400 (80.0%) | -1.4 | [-4.0, +1.4] | 373 | 20 | 27 | 80 | 0.382 |
| humaneval | 164 | 137 (83.5%) | 136 (82.9%) | +0.6 | [-3.0, +4.3] | 132 | 5 | 4 | 23 | 1.000 |
| mbpp | 257 | 163 (63.4%) | 164 (63.8%) | -0.4 | [-3.5, +2.7] | 155 | 8 | 9 | 85 | 1.000 |
| **pooled** | 2240 | 1904 (85.0%) | 1907 (85.1%) | -0.1 | [-1.2, +0.9] | 1840 | 64 | 67 | 269 | 0.861 |

### D3-drafterled-delta4 against auf-delta4: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 7.936 | 7.954 | x1.002 [0.994, 1.011] | x1.001 [0.985, 1.016] | x1.003 [0.987, 1.018] | 2.32 | 2.29 | 0.00430 | 0.00431 |
| math500 | 500 | 9.339 | 9.347 | x1.001 [0.987, 1.016] | x0.998 [0.969, 1.028] | x0.999 [0.972, 1.028] | 2.11 | 2.13 | 0.00274 | 0.00277 |
| humaneval | 164 | 7.843 | 7.663 | x0.977 [0.942, 1.005] | x1.017 [0.965, 1.067] | x0.993 [0.938, 1.043] | 2.26 | 2.33 | 0.00419 | 0.00438 |
| mbpp | 257 | 6.682 | 6.971 | x1.043 [1.005, 1.087] | x1.035 [0.991, 1.087] | x1.080 [1.007, 1.170] | 2.63 | 2.39 | 0.00533 | 0.00466 |
| **pooled** | 2240 | 8.313 | 8.333 | x1.002 [0.995, 1.011] | x1.005 [0.990, 1.019] | x1.007 [0.991, 1.023] | 2.26 | 2.24 | 0.00373 | 0.00371 |

### D4-free-delta4 against auf-delta4: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1206 (91.4%) | 1207 (91.5%) | -0.1 | [-1.3, +1.1] | 1175 | 31 | 32 | 81 | 1.000 |
| math500 | 500 | 403 (80.6%) | 400 (80.0%) | +0.6 | [-2.0, +3.2] | 379 | 24 | 21 | 76 | 0.766 |
| humaneval | 164 | 134 (81.7%) | 136 (82.9%) | -1.2 | [-5.5, +3.0] | 129 | 5 | 7 | 23 | 0.774 |
| mbpp | 257 | 163 (63.4%) | 164 (63.8%) | -0.4 | [-3.1, +2.3] | 157 | 6 | 7 | 87 | 1.000 |
| **pooled** | 2240 | 1906 (85.1%) | 1907 (85.1%) | -0.0 | [-1.1, +1.0] | 1840 | 66 | 67 | 267 | 1.000 |

### D4-free-delta4 against auf-delta4: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 7.936 | 7.088 | x0.893 [0.885, 0.901] | x1.115 [1.098, 1.131] | x0.995 [0.984, 1.007] | 2.32 | 2.31 | 0.00430 | 0.00444 |
| math500 | 500 | 9.339 | 8.853 | x0.948 [0.933, 0.963] | x1.067 [1.036, 1.099] | x1.011 [0.981, 1.043] | 2.11 | 2.02 | 0.00274 | 0.00258 |
| humaneval | 164 | 7.843 | 7.453 | x0.950 [0.926, 0.977] | x1.078 [1.031, 1.132] | x1.025 [0.982, 1.074] | 2.26 | 2.19 | 0.00419 | 0.00412 |
| mbpp | 257 | 6.682 | 6.260 | x0.937 [0.922, 0.953] | x1.053 [1.016, 1.091] | x0.987 [0.957, 1.018] | 2.63 | 2.46 | 0.00533 | 0.00499 |
| **pooled** | 2240 | 8.313 | 7.670 | x0.923 [0.915, 0.930] | x1.087 [1.073, 1.102] | x1.003 [0.990, 1.018] | 2.26 | 2.19 | 0.00373 | 0.00369 |

### R3-relaxcut-delta4 against auf-delta4: accuracy

| set | n | arm | ref | diff (pts) | 95% CI (pts) | both | arm only | ref only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1207 (91.5%) | 1207 (91.5%) | +0.0 | [-1.1, +1.1] | 1177 | 30 | 30 | 82 | 1.000 |
| math500 | 500 | 394 (78.8%) | 400 (80.0%) | -1.2 | [-4.2, +1.6] | 370 | 24 | 30 | 76 | 0.497 |
| humaneval | 164 | 139 (84.8%) | 136 (82.9%) | +1.8 | [-1.8, +5.5] | 133 | 6 | 3 | 22 | 0.508 |
| mbpp | 257 | 163 (63.4%) | 164 (63.8%) | -0.4 | [-3.5, +2.7] | 156 | 7 | 8 | 86 | 1.000 |
| **pooled** | 2240 | 1903 (85.0%) | 1907 (85.1%) | -0.2 | [-1.2, +0.8] | 1836 | 67 | 71 | 266 | 0.799 |

### R3-relaxcut-delta4 against auf-delta4: efficiency

| set | n | tok/round ref | tok/round arm | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 ref | adm/100 arm | KL-eq/token ref | KL-eq/token arm |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| gsm8k | 1319 | 7.936 | 7.988 | x1.006 [0.998, 1.014] | x0.988 [0.971, 1.005] | x0.994 [0.977, 1.011] | 2.32 | 2.32 | 0.00430 | 0.00435 |
| math500 | 500 | 9.339 | 9.391 | x1.006 [0.991, 1.020] | x1.006 [0.976, 1.037] | x1.011 [0.982, 1.043] | 2.11 | 2.13 | 0.00274 | 0.00278 |
| humaneval | 164 | 7.843 | 7.761 | x0.990 [0.960, 1.014] | x0.987 [0.935, 1.035] | x0.977 [0.915, 1.027] | 2.26 | 2.34 | 0.00419 | 0.00450 |
| mbpp | 257 | 6.682 | 6.974 | x1.044 [1.008, 1.087] | x1.004 [0.967, 1.049] | x1.048 [0.986, 1.130] | 2.63 | 2.43 | 0.00533 | 0.00487 |
| **pooled** | 2240 | 8.313 | 8.384 | x1.009 [1.001, 1.016] | x0.996 [0.981, 1.011] | x1.004 [0.989, 1.021] | 2.26 | 2.25 | 0.00373 | 0.00375 |

## 9. Admission rate per arm: is the online rate matched to the reference?

Admissions per 100 committed tokens on all prompts of each arm (paired with strict). The judge thresholds match the D1 dev count of the gate at 4 nats; this table shows the online rate on the full sets, under the ledger and with up to 2 admissions per block. Last column: pooled rate / the rate of the reference.

| arm | gsm8k | math500 | humaneval | mbpp | pooled | mean omega | KL-eq/token | rate / reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| auf-delta4 | 2.32 | 2.11 | 2.26 | 2.63 | 2.26 | 3.62 | 0.00373 | x1.000 |
| D2-sampled-delta4 | 2.30 | 2.01 | 2.32 | 2.41 | 2.19 | 3.56 | 0.00365 | x0.972 |
| D3-drafterled-delta4 | 2.29 | 2.13 | 2.33 | 2.39 | 2.24 | 3.61 | 0.00371 | x0.994 |
| D4-free-delta4 | 2.31 | 2.02 | 2.19 | 2.46 | 2.19 | 3.37 | 0.00369 | x0.972 |
| R3-relaxcut-delta4 | 2.32 | 2.13 | 2.34 | 2.43 | 2.25 | 3.64 | 0.00375 | x0.999 |

## 10. Gates and the O1 rounds criteria (computed; the decision is not made here)

- Gate 2: accuracy diff against strict >= -1 point on each set (point estimate).
- Gate 4: length ratio against strict <= x1.05 on each set.
- Gate 1 (proxy): pooled admissions per 100 committed tokens <= 2.8 on the full sets (gate 1 is defined on the dev prompts).
- O1 against strict: rounds ratio <= x0.90 with the upper 95% bound < 0.95.
- O1 against `auf-delta4`: rounds ratio <= x0.97 (point), and the upper 95% bound below 1 and below 0.97.
- Gate 3 (paired dev correctness) is not measured by this script. Gate 5 (judge time <= 2% of the round time) comes from the speed report.

| arm | gate 2 (worst set diff) | gate 4 (worst set length) | gate 1 proxy (adm/100) | rounds vs strict [95% CI] | O1 vs strict | rounds vs auf-delta4 [95% CI] | <= x0.97 | CI < 1 | CI < 0.97 | acc diff vs auf-delta4 [95% CI] (pts) |
|---|---|---|---|---|---|---|---|---|---|---|
| auf-delta4 | no (-3.7) | yes (x0.992) | yes (2.26) | x0.802 [0.790, 0.813] | yes | reference | - | - | - | - |
| D2-sampled-delta4 | no (-4.3) | yes (x1.014) | yes (2.19) | x0.826 [0.814, 0.839] | yes | x1.030 [1.016, 1.046] | no | no | no | -0.4 [-1.3, +0.6] |
| D3-drafterled-delta4 | no (-3.0) | yes (x1.012) | yes (2.24) | x0.806 [0.793, 0.818] | yes | x1.005 [0.990, 1.019] | no | no | no | -0.1 [-1.2, +0.9] |
| D4-free-delta4 | no (-4.9) | yes (x0.987) | yes (2.19) | x0.872 [0.859, 0.884] | yes | x1.087 [1.073, 1.102] | no | no | no | -0.0 [-1.1, +1.0] |
| R3-relaxcut-delta4 | no (-2.6) | yes (x0.986) | yes (2.25) | x0.799 [0.787, 0.810] | yes | x0.996 [0.981, 1.011] | no | no | no | -0.2 [-1.2, +0.8] |

O1 also needs gate 3 and gate 5 and the paired dev check; O2 holds when a fixed or value-gated rule passes the gates at rounds <= x0.92 and the judge adds less than 3%. The omega-rank arm is a post-hoc control (not pre-registered): it shows how much of a judge gain a plain rank by omega gives at the same rate.
