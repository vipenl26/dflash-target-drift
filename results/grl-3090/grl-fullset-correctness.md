# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-30 18:33 UTC / 2026-12-01 00:03 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/grl-3090-fullset`. Strict arm: `strict`. Rule arms: `grl-strict`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 4480 (4443 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (6.2%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.062/2240) = 1.5 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| grl-strict | 1319/1319 [1315] | 500/500 [439] | 164/164 [163] | 257/257 [254] | 2240/2240 [2171] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| grl-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| grl-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| grl-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| grl-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| grl-strict | gsm8k | 1319 | 0 | 0 | 1313 |
| grl-strict | math500 | 500 | 0 | 0 | 424 |
| grl-strict | humaneval | 164 | 0 | 0 | 163 |
| grl-strict | mbpp | 257 | 0 | 0 | 252 |
| grl-strict | **pooled** | 2240 | 0 | 0 | 2152 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| grl-strict | 1216/1319 (92.2%) | 399/500 (79.8%) | 135/164 (82.3%) | 162/257 (63.0%) | 1912/2240 (85.4%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1214, no-answer: 2, unparsed: 3, wrong: 100 |
| strict | math500 | correct: 394, no-answer: 60, wrong: 46 |
| strict | humaneval | failed: 24, passed: 140 |
| strict | mbpp | failed: 96, no-code: 1, passed: 160 |
| grl-strict | gsm8k | correct: 1216, no-answer: 4, unparsed: 2, wrong: 97 |
| grl-strict | math500 | correct: 399, no-answer: 60, wrong: 41 |
| grl-strict | humaneval | failed: 27, passed: 135, timeout: 2 |
| grl-strict | mbpp | failed: 93, no-code: 2, passed: 162 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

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

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- grl-strict: q = 6.2% (140 of 2240), MDE = 1.5 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| grl-strict | all paired | 2240 | +0.2 | [-0.9, +1.2] | yes | yes | yes |
| grl-strict | both completed | 2152 | +0.2 | [-0.8, +1.2] | yes | yes | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### grl-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.416 | x1.027 [1.017, 1.038] | x0.967 [0.952, 0.981] | x0.993 [0.975, 1.011] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 8.086 | x1.040 [1.024, 1.057] | x0.953 [0.925, 0.982] | x0.991 [0.963, 1.020] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 6.574 | x1.021 [0.997, 1.047] | x0.935 [0.890, 0.975] | x0.954 [0.910, 0.994] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 5.939 | x1.015 [0.979, 1.058] | x0.969 [0.926, 1.010] | x0.984 [0.921, 1.052] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 6.977 | x1.030 [1.021, 1.039] | x0.959 [0.946, 0.973] | x0.988 [0.973, 1.004] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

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
