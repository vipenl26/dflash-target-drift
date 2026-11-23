# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-20 11:06 UTC / 2026-11-20 16:36 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/e8-g8k0/fullset`. Strict arm: `base-strict`. Rule arms: `g8k0-strict`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 4480 (4462 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (6.8%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.068/2240) = 1.5 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| base-strict | 1319/1319 [1317] | 500/500 [443] | 164/164 [162] | 257/257 [255] | 2240/2240 [2177] |
| g8k0-strict | 1319/1319 [1315] | 500/500 [430] | 164/164 [162] | 257/257 [252] | 2240/2240 [2159] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| base-strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| base-strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| base-strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| base-strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| g8k0-strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| g8k0-strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| g8k0-strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| g8k0-strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `base-strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| g8k0-strict | gsm8k | 1319 | 0 | 0 | 1313 |
| g8k0-strict | math500 | 500 | 0 | 0 | 417 |
| g8k0-strict | humaneval | 164 | 0 | 0 | 162 |
| g8k0-strict | mbpp | 257 | 0 | 0 | 250 |
| g8k0-strict | **pooled** | 2240 | 0 | 0 | 2142 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| base-strict | 1208/1319 (91.6%) | 407/500 (81.4%) | 142/164 (86.6%) | 163/257 (63.4%) | 1920/2240 (85.7%) |
| g8k0-strict | 1199/1319 (90.9%) | 391/500 (78.2%) | 132/164 (80.5%) | 158/257 (61.5%) | 1880/2240 (83.9%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| base-strict | gsm8k | correct: 1208, no-answer: 2, unparsed: 2, wrong: 107 |
| base-strict | math500 | correct: 407, no-answer: 55, wrong: 38 |
| base-strict | humaneval | failed: 21, passed: 142, syntax-error: 1 |
| base-strict | mbpp | failed: 92, no-code: 1, passed: 163, syntax-error: 1 |
| g8k0-strict | gsm8k | correct: 1199, no-answer: 4, unparsed: 2, wrong: 114 |
| g8k0-strict | math500 | correct: 391, no-answer: 68, wrong: 41 |
| g8k0-strict | humaneval | failed: 31, no-code: 1, passed: 132 |
| g8k0-strict | mbpp | failed: 95, no-code: 3, passed: 158, syntax-error: 1 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

### g8k0-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1199 (90.9%) | 1208 (91.6%) | -0.7 | [-2.0, +0.6] | 1164 | 35 | 44 | 76 | 0.368 |
| math500 | 500 | 391 (78.2%) | 407 (81.4%) | -3.2 | [-5.8, -0.6] | 377 | 14 | 30 | 79 | 0.023 |
| humaneval | 164 | 132 (80.5%) | 142 (86.6%) | -6.1 | [-11.0, -1.8] | 129 | 3 | 13 | 19 | 0.021 |
| mbpp | 257 | 158 (61.5%) | 163 (63.4%) | -1.9 | [-4.7, +0.8] | 154 | 4 | 9 | 90 | 0.267 |
| **pooled** | 2240 | 1880 (83.9%) | 1920 (85.7%) | -1.8 | [-2.9, -0.8] | 1824 | 56 | 96 | 264 | 0.001 |

### g8k0-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1313 | 1198 (91.2%) | 1205 (91.8%) | -0.5 | [-1.8, +0.8] | 1164 | 34 | 41 | 74 | 0.489 |
| math500 | 417 | 384 (92.1%) | 390 (93.5%) | -1.4 | [-3.6, +0.7] | 377 | 7 | 13 | 20 | 0.263 |
| humaneval | 162 | 131 (80.9%) | 141 (87.0%) | -6.2 | [-11.1, -1.9] | 128 | 3 | 13 | 18 | 0.021 |
| mbpp | 250 | 158 (63.2%) | 162 (64.8%) | -1.6 | [-4.4, +1.2] | 154 | 4 | 8 | 84 | 0.388 |
| **pooled** | 2142 | 1871 (87.3%) | 1898 (88.6%) | -1.3 | [-2.3, -0.2] | 1823 | 48 | 75 | 196 | 0.019 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- g8k0-strict: q = 6.8% (152 of 2240), MDE = 1.5 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| g8k0-strict | all paired | 2240 | -1.8 | [-2.9, -0.8] | no | no | yes |
| g8k0-strict | both completed | 2142 | -1.3 | [-2.3, -0.2] | no | no | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### g8k0-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.264 | 6.422 | x1.025 [1.015, 1.037] | x0.976 [0.960, 0.992] | x1.000 [0.980, 1.022] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.850 | 8.240 | x1.050 [1.030, 1.071] | x0.964 [0.934, 0.994] | x1.011 [0.977, 1.047] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.558 | 6.600 | x1.006 [0.986, 1.028] | x0.968 [0.936, 0.999] | x0.974 [0.951, 0.997] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.864 | 6.083 | x1.037 [0.978, 1.102] | x0.990 [0.941, 1.041] | x1.026 [0.935, 1.131] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.818 | 7.050 | x1.034 [1.023, 1.045] | x0.972 [0.958, 0.986] | x1.005 [0.986, 1.025] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

### g8k0-strict (152: 56 rule only, 96 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 7 | - | correct -> wrong | 482 -> 362 | yes / yes | 0 |
| gsm8k | 16 | - | wrong -> correct | 237 -> 236 | yes / yes | 0 |
| gsm8k | 54 | - | correct -> no-answer | 522 -> 2048 | yes / no | 0 |
| gsm8k | 58 | - | correct -> wrong | 352 -> 603 | yes / yes | 0 |
| gsm8k | 75 | - | correct -> wrong | 370 -> 271 | yes / yes | 0 |
| gsm8k | 87 | - | correct -> wrong | 494 -> 432 | yes / yes | 0 |
| gsm8k | 101 | - | correct -> wrong | 256 -> 261 | yes / yes | 0 |
| gsm8k | 114 | - | correct -> no-answer | 607 -> 2048 | yes / no | 0 |
| gsm8k | 122 | - | wrong -> correct | 306 -> 314 | yes / yes | 0 |
| gsm8k | 145 | - | wrong -> correct | 372 -> 256 | yes / yes | 0 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 237 | yes / yes | 0 |
| gsm8k | 303 | - | correct -> wrong | 518 -> 509 | yes / yes | 0 |
| gsm8k | 357 | - | correct -> wrong | 385 -> 307 | yes / yes | 0 |
| gsm8k | 373 | - | correct -> wrong | 228 -> 246 | yes / yes | 0 |
| gsm8k | 394 | - | correct -> no-answer | 302 -> 2048 | yes / no | 0 |
| gsm8k | 395 | - | correct -> wrong | 279 -> 310 | yes / yes | 0 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 475 | yes / yes | 0 |
| gsm8k | 410 | - | correct -> wrong | 331 -> 363 | yes / yes | 0 |
| gsm8k | 417 | - | wrong -> correct | 370 -> 383 | yes / yes | 0 |
| gsm8k | 425 | - | correct -> wrong | 350 -> 334 | yes / yes | 0 |
| gsm8k | 427 | - | wrong -> correct | 500 -> 395 | yes / yes | 0 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 379 | yes / yes | 0 |
| gsm8k | 466 | - | correct -> wrong | 446 -> 375 | yes / yes | 0 |
| gsm8k | 475 | - | correct -> wrong | 258 -> 197 | yes / yes | 0 |
| gsm8k | 493 | - | wrong -> correct | 430 -> 435 | yes / yes | 0 |
| gsm8k | 515 | - | wrong -> correct | 287 -> 298 | yes / yes | 0 |
| gsm8k | 529 | - | correct -> wrong | 380 -> 320 | yes / yes | 0 |
| gsm8k | 539 | - | correct -> wrong | 255 -> 257 | yes / yes | 0 |
| gsm8k | 549 | - | correct -> wrong | 279 -> 312 | yes / yes | 0 |
| gsm8k | 576 | - | wrong -> correct | 325 -> 340 | yes / yes | 0 |
| gsm8k | 584 | - | correct -> wrong | 373 -> 335 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 305 | yes / yes | 0 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 337 | yes / yes | 0 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 315 | yes / yes | 0 |
| gsm8k | 672 | - | correct -> wrong | 427 -> 334 | yes / yes | 0 |
| gsm8k | 675 | - | wrong -> correct | 564 -> 449 | yes / yes | 0 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 193 | yes / yes | 0 |
| gsm8k | 697 | - | correct -> wrong | 232 -> 228 | yes / yes | 0 |
| gsm8k | 721 | - | wrong -> correct | 309 -> 517 | yes / yes | 0 |
| gsm8k | 729 | - | correct -> wrong | 472 -> 412 | yes / yes | 0 |
| gsm8k | 752 | - | wrong -> correct | 217 -> 224 | yes / yes | 0 |
| gsm8k | 779 | - | correct -> wrong | 358 -> 348 | yes / yes | 0 |
| gsm8k | 781 | - | correct -> wrong | 243 -> 231 | yes / yes | 0 |
| gsm8k | 790 | - | correct -> wrong | 313 -> 269 | yes / yes | 0 |
| gsm8k | 796 | - | correct -> wrong | 423 -> 366 | yes / yes | 0 |
| gsm8k | 798 | - | wrong -> correct | 483 -> 428 | yes / yes | 0 |
| gsm8k | 806 | - | correct -> wrong | 456 -> 449 | yes / yes | 0 |
| gsm8k | 821 | - | wrong -> correct | 343 -> 297 | yes / yes | 0 |
| gsm8k | 830 | - | wrong -> correct | 472 -> 489 | yes / yes | 0 |
| gsm8k | 840 | - | correct -> wrong | 332 -> 409 | yes / yes | 0 |
| gsm8k | 843 | - | correct -> wrong | 256 -> 240 | yes / yes | 0 |
| gsm8k | 880 | - | correct -> wrong | 526 -> 342 | yes / yes | 0 |
| gsm8k | 901 | - | wrong -> correct | 392 -> 528 | yes / yes | 0 |
| gsm8k | 926 | - | wrong -> correct | 606 -> 489 | yes / yes | 0 |
| gsm8k | 940 | - | correct -> wrong | 205 -> 262 | yes / yes | 0 |
| gsm8k | 960 | - | correct -> wrong | 571 -> 516 | yes / yes | 0 |
| gsm8k | 962 | - | wrong -> correct | 209 -> 237 | yes / yes | 0 |
| gsm8k | 969 | - | correct -> wrong | 232 -> 213 | yes / yes | 0 |
| gsm8k | 989 | - | correct -> wrong | 373 -> 348 | yes / yes | 0 |
| gsm8k | 990 | - | wrong -> correct | 337 -> 381 | yes / yes | 0 |
| gsm8k | 997 | - | wrong -> correct | 320 -> 332 | yes / yes | 0 |
| gsm8k | 1003 | - | correct -> wrong | 354 -> 513 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 477 -> 358 | yes / yes | 0 |
| gsm8k | 1028 | - | wrong -> correct | 280 -> 240 | yes / yes | 0 |
| gsm8k | 1032 | - | wrong -> correct | 310 -> 227 | yes / yes | 0 |
| gsm8k | 1056 | - | wrong -> correct | 370 -> 399 | yes / yes | 0 |
| gsm8k | 1070 | - | wrong -> correct | 567 -> 474 | yes / yes | 0 |
| gsm8k | 1119 | - | wrong -> correct | 436 -> 279 | yes / yes | 0 |
| gsm8k | 1147 | - | correct -> wrong | 378 -> 320 | yes / yes | 0 |
| gsm8k | 1165 | - | wrong -> correct | 478 -> 425 | yes / yes | 0 |
| gsm8k | 1166 | - | no-answer -> correct | 2048 -> 723 | no / yes | 0 |
| gsm8k | 1190 | - | wrong -> correct | 532 -> 594 | yes / yes | 0 |
| gsm8k | 1203 | - | correct -> wrong | 294 -> 437 | yes / yes | 0 |
| gsm8k | 1217 | - | correct -> wrong | 415 -> 417 | yes / yes | 0 |
| gsm8k | 1239 | - | wrong -> correct | 328 -> 338 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 363 -> 318 | yes / yes | 0 |
| gsm8k | 1247 | - | correct -> wrong | 241 -> 270 | yes / yes | 0 |
| gsm8k | 1270 | - | correct -> wrong | 429 -> 403 | yes / yes | 0 |
| gsm8k | 1288 | - | correct -> wrong | 415 -> 367 | yes / yes | 0 |
| math500 | 14 | test/precalculus/1303.json | wrong -> correct | 394 -> 552 | yes / yes | 0 |
| math500 | 18 | test/geometry/434.json | wrong -> correct | 815 -> 555 | yes / yes | 0 |
| math500 | 26 | test/counting_and_probability/525.json | wrong -> correct | 1246 -> 749 | yes / yes | 0 |
| math500 | 32 | test/counting_and_probability/134.json | correct -> wrong | 475 -> 380 | yes / yes | 0 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1105 -> 999 | yes / yes | 0 |
| math500 | 68 | test/precalculus/1313.json | no-answer -> correct | 2048 -> 834 | no / yes | 0 |
| math500 | 69 | test/intermediate_algebra/207.json | no-answer -> correct | 2048 -> 522 | no / yes | 0 |
| math500 | 82 | test/algebra/2700.json | correct -> no-answer | 1122 -> 2048 | yes / no | 0 |
| math500 | 83 | test/intermediate_algebra/2046.json | correct -> no-answer | 586 -> 2048 | yes / no | 0 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 665 | yes / yes | 0 |
| math500 | 120 | test/intermediate_algebra/128.json | no-answer -> correct | 2048 -> 506 | no / yes | 0 |
| math500 | 130 | test/number_theory/753.json | correct -> wrong | 603 -> 504 | yes / yes | 0 |
| math500 | 147 | test/intermediate_algebra/966.json | correct -> wrong | 1447 -> 1646 | yes / yes | 0 |
| math500 | 152 | test/geometry/172.json | correct -> wrong | 1662 -> 2017 | yes / yes | 0 |
| math500 | 163 | test/algebra/2517.json | correct -> wrong | 1757 -> 773 | yes / yes | 0 |
| math500 | 166 | test/prealgebra/1003.json | correct -> no-answer | 1217 -> 2048 | yes / no | 0 |
| math500 | 177 | test/geometry/65.json | correct -> wrong | 1355 -> 717 | yes / yes | 0 |
| math500 | 194 | test/intermediate_algebra/2196.json | correct -> no-answer | 1419 -> 2048 | yes / no | 0 |
| math500 | 217 | test/number_theory/417.json | correct -> no-answer | 876 -> 2048 | yes / no | 0 |
| math500 | 219 | test/counting_and_probability/282.json | correct -> wrong | 1036 -> 904 | yes / yes | 0 |
| math500 | 222 | test/geometry/547.json | correct -> wrong | 500 -> 567 | yes / yes | 0 |
| math500 | 224 | test/precalculus/190.json | correct -> no-answer | 726 -> 2048 | yes / no | 0 |
| math500 | 244 | test/prealgebra/1251.json | correct -> no-answer | 620 -> 2048 | yes / no | 0 |
| math500 | 276 | test/algebra/1282.json | correct -> wrong | 1098 -> 613 | yes / yes | 0 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1045 -> 1305 | yes / yes | 0 |
| math500 | 295 | test/precalculus/1201.json | correct -> wrong | 1187 -> 2048 | yes / no | 0 |
| math500 | 302 | test/prealgebra/465.json | correct -> no-answer | 545 -> 2048 | yes / no | 0 |
| math500 | 320 | test/geometry/947.json | wrong -> correct | 1529 -> 963 | yes / yes | 0 |
| math500 | 323 | test/counting_and_probability/870.json | correct -> no-answer | 2048 -> 2048 | no / no | 0 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1418 -> 2048 | yes / no | 0 |
| math500 | 332 | test/intermediate_algebra/190.json | correct -> no-answer | 1517 -> 2048 | yes / no | 0 |
| math500 | 349 | test/counting_and_probability/238.json | correct -> wrong | 714 -> 349 | yes / yes | 0 |
| math500 | 365 | test/number_theory/820.json | correct -> no-answer | 1451 -> 2048 | yes / no | 0 |
| math500 | 371 | test/intermediate_algebra/955.json | wrong -> correct | 2048 -> 1178 | no / yes | 0 |
| math500 | 394 | test/intermediate_algebra/1791.json | no-answer -> correct | 2048 -> 1549 | no / yes | 0 |
| math500 | 408 | test/precalculus/398.json | no-answer -> correct | 2048 -> 1814 | no / yes | 0 |
| math500 | 412 | test/intermediate_algebra/2146.json | correct -> no-answer | 1418 -> 2048 | yes / no | 0 |
| math500 | 454 | test/precalculus/323.json | correct -> wrong | 1200 -> 1297 | yes / yes | 0 |
| math500 | 458 | test/prealgebra/805.json | correct -> no-answer | 587 -> 2048 | yes / no | 0 |
| math500 | 466 | test/precalculus/703.json | correct -> no-answer | 1525 -> 2048 | yes / no | 0 |
| math500 | 482 | test/number_theory/1090.json | correct -> wrong | 933 -> 932 | yes / yes | 0 |
| math500 | 485 | test/counting_and_probability/199.json | correct -> no-answer | 1444 -> 2048 | yes / no | 0 |
| math500 | 493 | test/algebra/2779.json | no-answer -> correct | 2048 -> 686 | no / yes | 0 |
| math500 | 498 | test/intermediate_algebra/1508.json | correct -> wrong | 1382 -> 1320 | yes / yes | 0 |
| humaneval | 10 | HumanEval/10 | passed -> failed | 520 -> 396 | yes / yes | 0 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 469 -> 418 | yes / yes | 0 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 279 | yes / yes | 0 |
| humaneval | 83 | HumanEval/83 | passed -> failed | 597 -> 570 | yes / yes | 0 |
| humaneval | 89 | HumanEval/89 | passed -> failed | 618 -> 561 | yes / yes | 0 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 378 -> 362 | yes / yes | 0 |
| humaneval | 93 | HumanEval/93 | passed -> failed | 670 -> 838 | yes / yes | 0 |
| humaneval | 110 | HumanEval/110 | passed -> failed | 567 -> 547 | yes / yes | 0 |
| humaneval | 118 | HumanEval/118 | passed -> failed | 393 -> 414 | yes / yes | 0 |
| humaneval | 121 | HumanEval/121 | failed -> passed | 1055 -> 955 | yes / yes | 0 |
| humaneval | 122 | HumanEval/122 | passed -> failed | 346 -> 262 | yes / yes | 0 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 617 -> 628 | yes / yes | 0 |
| humaneval | 129 | HumanEval/129 | passed -> failed | 974 -> 773 | yes / yes | 0 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 342 | yes / yes | 0 |
| humaneval | 138 | HumanEval/138 | failed -> passed | 411 -> 469 | yes / yes | 0 |
| humaneval | 159 | HumanEval/159 | passed -> failed | 438 -> 452 | yes / yes | 0 |
| mbpp | 16 | 65 | passed -> failed | 217 -> 184 | yes / yes | 0 |
| mbpp | 62 | 119 | passed -> failed | 403 -> 368 | yes / yes | 0 |
| mbpp | 66 | 125 | passed -> failed | 675 -> 592 | yes / yes | 0 |
| mbpp | 81 | 142 | syntax-error -> passed | 328 -> 366 | yes / yes | 0 |
| mbpp | 87 | 163 | passed -> failed | 310 -> 347 | yes / yes | 0 |
| mbpp | 114 | 245 | passed -> failed | 602 -> 677 | yes / yes | 0 |
| mbpp | 157 | 294 | failed -> passed | 350 -> 407 | yes / yes | 0 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 285 | yes / yes | 0 |
| mbpp | 175 | 390 | failed -> passed | 355 -> 264 | yes / yes | 0 |
| mbpp | 193 | 410 | passed -> failed | 353 -> 476 | yes / yes | 0 |
| mbpp | 232 | 452 | failed -> passed | 260 -> 336 | yes / yes | 0 |
| mbpp | 243 | 463 | passed -> no-code | 349 -> 2048 | yes / no | 0 |
| mbpp | 255 | 478 | passed -> failed | 214 -> 258 | yes / yes | 0 |
