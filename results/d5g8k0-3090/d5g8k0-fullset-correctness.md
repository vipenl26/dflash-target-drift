# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-20 00:27 UTC / 2026-11-20 05:57 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090-fullset`. Strict arm: `strict`. Rule arms: `d5g8k0-strict`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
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
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| d5g8k0-strict | 1319/1319 [1314] | 500/500 [437] | 164/164 [160] | 257/257 [252] | 2240/2240 [2163] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| d5g8k0-strict | gsm8k | 1319 | 0 | 0 | 1312 |
| d5g8k0-strict | math500 | 500 | 0 | 0 | 418 |
| d5g8k0-strict | humaneval | 164 | 0 | 0 | 160 |
| d5g8k0-strict | mbpp | 257 | 0 | 0 | 250 |
| d5g8k0-strict | **pooled** | 2240 | 0 | 0 | 2140 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| d5g8k0-strict | 1201/1319 (91.1%) | 387/500 (77.4%) | 131/164 (79.9%) | 159/257 (61.9%) | 1878/2240 (83.8%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1214, no-answer: 2, unparsed: 3, wrong: 100 |
| strict | math500 | correct: 394, no-answer: 60, wrong: 46 |
| strict | humaneval | failed: 24, passed: 140 |
| strict | mbpp | failed: 96, no-code: 1, passed: 160 |
| d5g8k0-strict | gsm8k | correct: 1201, no-answer: 4, unparsed: 2, wrong: 112 |
| d5g8k0-strict | math500 | correct: 387, no-answer: 59, wrong: 54 |
| d5g8k0-strict | humaneval | failed: 32, no-code: 1, passed: 131 |
| d5g8k0-strict | mbpp | failed: 92, no-code: 5, passed: 159, syntax-error: 1 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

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

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- d5g8k0-strict: q = 6.8% (152 of 2240), MDE = 1.5 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| d5g8k0-strict | all paired | 2240 | -1.3 | [-2.4, -0.3] | no | no | yes |
| d5g8k0-strict | both completed | 2140 | -1.2 | [-2.2, -0.2] | no | no | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### d5g8k0-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.421 | x1.028 [1.016, 1.041] | x0.976 [0.960, 0.994] | x1.003 [0.982, 1.027] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 8.100 | x1.041 [1.024, 1.060] | x0.961 [0.932, 0.991] | x1.001 [0.969, 1.034] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 6.734 | x1.046 [0.998, 1.101] | x0.996 [0.942, 1.055] | x1.042 [0.963, 1.135] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 6.074 | x1.038 [0.988, 1.097] | x0.978 [0.927, 1.028] | x1.015 [0.932, 1.109] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 7.009 | x1.035 [1.024, 1.046] | x0.973 [0.958, 0.987] | x1.006 [0.987, 1.026] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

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
