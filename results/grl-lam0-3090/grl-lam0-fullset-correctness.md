# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-12-01 14:34 UTC / 2026-12-01 20:04 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/grl-lam0-3090-fullset`. Strict arm: `strict`. Rule arms: `grl-lam0-strict`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 4480 (4434 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (6.2%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.062/2240) = 1.5 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| grl-lam0-strict | 1319/1319 [1316] | 500/500 [441] | 164/164 [162] | 257/257 [250] | 2240/2240 [2169] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| grl-lam0-strict | gsm8k | 1 | 1319 | 0 | 0 (0) | 0 | 0 |
| grl-lam0-strict | math500 | 1 | 500 | 0 | 0 (0) | 0 | 0 |
| grl-lam0-strict | humaneval | 1 | 164 | 0 | 0 (0) | 0 | 0 |
| grl-lam0-strict | mbpp | 1 | 257 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| grl-lam0-strict | gsm8k | 1319 | 0 | 0 | 1314 |
| grl-lam0-strict | math500 | 500 | 0 | 0 | 419 |
| grl-lam0-strict | humaneval | 164 | 0 | 0 | 162 |
| grl-lam0-strict | mbpp | 257 | 0 | 0 | 248 |
| grl-lam0-strict | **pooled** | 2240 | 0 | 0 | 2143 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| grl-lam0-strict | 1218/1319 (92.3%) | 404/500 (80.8%) | 137/164 (83.5%) | 161/257 (62.6%) | 1920/2240 (85.7%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1214, no-answer: 2, unparsed: 3, wrong: 100 |
| strict | math500 | correct: 394, no-answer: 60, wrong: 46 |
| strict | humaneval | failed: 24, passed: 140 |
| strict | mbpp | failed: 96, no-code: 1, passed: 160 |
| grl-lam0-strict | gsm8k | correct: 1218, no-answer: 3, unparsed: 4, wrong: 94 |
| grl-lam0-strict | math500 | correct: 404, no-answer: 56, wrong: 40 |
| grl-lam0-strict | humaneval | failed: 25, passed: 137, syntax-error: 1, timeout: 1 |
| grl-lam0-strict | mbpp | failed: 92, no-code: 4, passed: 161 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

### grl-lam0-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 1218 (92.3%) | 1214 (92.0%) | +0.3 | [-0.8, +1.4] | 1191 | 27 | 23 | 78 | 0.672 |
| math500 | 500 | 404 (80.8%) | 394 (78.8%) | +2.0 | [-0.8, +4.8] | 372 | 32 | 22 | 74 | 0.220 |
| humaneval | 164 | 137 (83.5%) | 140 (85.4%) | -1.8 | [-7.3, +3.7] | 128 | 9 | 12 | 15 | 0.664 |
| mbpp | 257 | 161 (62.6%) | 160 (62.3%) | +0.4 | [-2.7, +3.5] | 153 | 8 | 7 | 89 | 1.000 |
| **pooled** | 2240 | 1920 (85.7%) | 1908 (85.2%) | +0.5 | [-0.5, +1.6] | 1844 | 76 | 64 | 256 | 0.353 |

### grl-lam0-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 1314 | 1217 (92.6%) | 1213 (92.3%) | +0.3 | [-0.8, +1.3] | 1191 | 26 | 22 | 75 | 0.665 |
| math500 | 419 | 391 (93.3%) | 383 (91.4%) | +1.9 | [-0.7, +4.5] | 371 | 20 | 12 | 16 | 0.215 |
| humaneval | 162 | 136 (84.0%) | 139 (85.8%) | -1.9 | [-7.4, +3.7] | 127 | 9 | 12 | 14 | 0.664 |
| mbpp | 248 | 158 (63.7%) | 157 (63.3%) | +0.4 | [-2.4, +3.2] | 151 | 7 | 6 | 84 | 1.000 |
| **pooled** | 2143 | 1902 (88.8%) | 1892 (88.3%) | +0.5 | [-0.5, +1.4] | 1840 | 62 | 52 | 189 | 0.399 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- grl-lam0-strict: q = 6.2% (140 of 2240), MDE = 1.5 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| grl-lam0-strict | all paired | 2240 | +0.5 | [-0.5, +1.6] | yes | yes | yes |
| grl-lam0-strict | both completed | 2143 | +0.5 | [-0.5, +1.4] | yes | yes | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### grl-lam0-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.316 | x1.011 [1.000, 1.022] | x0.998 [0.982, 1.014] | x1.009 [0.989, 1.029] | 0.00 | - | 0.00000 |
| math500 | 500 | 7.778 | 7.985 | x1.027 [1.010, 1.045] | x0.956 [0.924, 0.990] | x0.981 [0.949, 1.014] | 0.00 | - | 0.00000 |
| humaneval | 164 | 6.438 | 6.495 | x1.009 [0.977, 1.045] | x1.034 [0.966, 1.113] | x1.043 [0.974, 1.123] | 0.00 | - | 0.00000 |
| mbpp | 257 | 5.853 | 6.235 | x1.065 [1.011, 1.128] | x0.998 [0.945, 1.053] | x1.063 [0.973, 1.168] | 0.00 | - | 0.00000 |
| **pooled** | 2240 | 6.773 | 6.907 | x1.020 [1.010, 1.030] | x0.986 [0.970, 1.002] | x1.005 [0.987, 1.024] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

### grl-lam0-strict (140: 76 rule only, 64 strict only)

| set | index | task id | strict -> rule status | tokens strict -> rule | completed | rule admissions |
|---|---:|---|---|---|---|---:|
| gsm8k | 40 | - | correct -> wrong | 309 -> 317 | yes / yes | 0 |
| gsm8k | 87 | - | wrong -> correct | 463 -> 483 | yes / yes | 0 |
| gsm8k | 116 | - | correct -> no-answer | 284 -> 2048 | yes / no | 0 |
| gsm8k | 122 | - | wrong -> correct | 321 -> 324 | yes / yes | 0 |
| gsm8k | 145 | - | wrong -> correct | 397 -> 292 | yes / yes | 0 |
| gsm8k | 164 | - | wrong -> correct | 297 -> 233 | yes / yes | 0 |
| gsm8k | 267 | - | correct -> wrong | 384 -> 335 | yes / yes | 0 |
| gsm8k | 273 | - | correct -> wrong | 423 -> 348 | yes / yes | 0 |
| gsm8k | 330 | - | wrong -> correct | 336 -> 372 | yes / yes | 0 |
| gsm8k | 408 | - | correct -> wrong | 300 -> 315 | yes / yes | 0 |
| gsm8k | 409 | - | correct -> wrong | 535 -> 406 | yes / yes | 0 |
| gsm8k | 410 | - | wrong -> correct | 344 -> 356 | yes / yes | 0 |
| gsm8k | 413 | - | no-answer -> correct | 2048 -> 391 | no / yes | 0 |
| gsm8k | 427 | - | correct -> wrong | 385 -> 382 | yes / yes | 0 |
| gsm8k | 443 | - | wrong -> correct | 355 -> 379 | yes / yes | 0 |
| gsm8k | 466 | - | correct -> wrong | 386 -> 392 | yes / yes | 0 |
| gsm8k | 493 | - | wrong -> correct | 429 -> 457 | yes / yes | 0 |
| gsm8k | 505 | - | wrong -> correct | 610 -> 575 | yes / yes | 0 |
| gsm8k | 506 | - | wrong -> correct | 229 -> 311 | yes / yes | 0 |
| gsm8k | 530 | - | correct -> wrong | 347 -> 253 | yes / yes | 0 |
| gsm8k | 549 | - | correct -> wrong | 260 -> 368 | yes / yes | 0 |
| gsm8k | 576 | - | wrong -> correct | 398 -> 410 | yes / yes | 0 |
| gsm8k | 589 | - | correct -> wrong | 351 -> 349 | yes / yes | 0 |
| gsm8k | 598 | - | wrong -> correct | 239 -> 360 | yes / yes | 0 |
| gsm8k | 601 | - | wrong -> correct | 373 -> 381 | yes / yes | 0 |
| gsm8k | 672 | - | correct -> wrong | 412 -> 704 | yes / yes | 0 |
| gsm8k | 675 | - | correct -> wrong | 581 -> 430 | yes / yes | 0 |
| gsm8k | 680 | - | wrong -> correct | 203 -> 186 | yes / yes | 0 |
| gsm8k | 688 | - | wrong -> correct | 345 -> 214 | yes / yes | 0 |
| gsm8k | 721 | - | wrong -> correct | 315 -> 452 | yes / yes | 0 |
| gsm8k | 754 | - | wrong -> correct | 594 -> 912 | yes / yes | 0 |
| gsm8k | 770 | - | wrong -> correct | 210 -> 226 | yes / yes | 0 |
| gsm8k | 821 | - | correct -> wrong | 529 -> 358 | yes / yes | 0 |
| gsm8k | 847 | - | wrong -> correct | 447 -> 515 | yes / yes | 0 |
| gsm8k | 969 | - | correct -> wrong | 230 -> 195 | yes / yes | 0 |
| gsm8k | 993 | - | correct -> wrong | 432 -> 382 | yes / yes | 0 |
| gsm8k | 1016 | - | wrong -> correct | 396 -> 315 | yes / yes | 0 |
| gsm8k | 1019 | - | wrong -> correct | 439 -> 399 | yes / yes | 0 |
| gsm8k | 1028 | - | correct -> wrong | 234 -> 249 | yes / yes | 0 |
| gsm8k | 1075 | - | correct -> wrong | 469 -> 604 | yes / yes | 0 |
| gsm8k | 1082 | - | wrong -> correct | 257 -> 266 | yes / yes | 0 |
| gsm8k | 1089 | - | correct -> unparsed | 276 -> 242 | yes / yes | 0 |
| gsm8k | 1124 | - | correct -> wrong | 360 -> 297 | yes / yes | 0 |
| gsm8k | 1147 | - | wrong -> correct | 747 -> 363 | yes / yes | 0 |
| gsm8k | 1176 | - | correct -> wrong | 590 -> 760 | yes / yes | 0 |
| gsm8k | 1183 | - | wrong -> correct | 369 -> 509 | yes / yes | 0 |
| gsm8k | 1227 | - | correct -> wrong | 359 -> 332 | yes / yes | 0 |
| gsm8k | 1240 | - | wrong -> correct | 364 -> 381 | yes / yes | 0 |
| gsm8k | 1258 | - | correct -> wrong | 359 -> 369 | yes / yes | 0 |
| gsm8k | 1316 | - | wrong -> correct | 231 -> 234 | yes / yes | 0 |
| math500 | 14 | test/precalculus/1303.json | correct -> wrong | 517 -> 710 | yes / yes | 0 |
| math500 | 15 | test/precalculus/990.json | wrong -> correct | 1619 -> 1103 | yes / yes | 0 |
| math500 | 18 | test/geometry/434.json | no-answer -> correct | 2048 -> 1010 | no / yes | 0 |
| math500 | 21 | test/intermediate_algebra/607.json | no-answer -> correct | 2048 -> 1652 | no / yes | 0 |
| math500 | 26 | test/counting_and_probability/525.json | no-answer -> correct | 2048 -> 638 | no / yes | 0 |
| math500 | 32 | test/counting_and_probability/134.json | wrong -> correct | 478 -> 416 | yes / yes | 0 |
| math500 | 36 | test/intermediate_algebra/428.json | wrong -> correct | 1103 -> 1172 | yes / yes | 0 |
| math500 | 50 | test/number_theory/1055.json | wrong -> correct | 1343 -> 1234 | yes / yes | 0 |
| math500 | 62 | test/precalculus/675.json | correct -> wrong | 2048 -> 889 | no / yes | 0 |
| math500 | 63 | test/intermediate_algebra/279.json | wrong -> correct | 829 -> 1114 | yes / yes | 0 |
| math500 | 68 | test/precalculus/1313.json | no-answer -> correct | 2048 -> 722 | no / yes | 0 |
| math500 | 69 | test/intermediate_algebra/207.json | wrong -> correct | 1002 -> 425 | yes / yes | 0 |
| math500 | 88 | test/algebra/892.json | correct -> no-answer | 1242 -> 2048 | yes / no | 0 |
| math500 | 92 | test/counting_and_probability/377.json | wrong -> correct | 661 -> 707 | yes / yes | 0 |
| math500 | 118 | test/intermediate_algebra/232.json | correct -> wrong | 1074 -> 1393 | yes / yes | 0 |
| math500 | 119 | test/prealgebra/1733.json | correct -> no-answer | 983 -> 2048 | yes / no | 0 |
| math500 | 130 | test/number_theory/753.json | wrong -> correct | 560 -> 910 | yes / yes | 0 |
| math500 | 147 | test/intermediate_algebra/966.json | no-answer -> correct | 2048 -> 1537 | no / yes | 0 |
| math500 | 150 | test/intermediate_algebra/964.json | correct -> no-answer | 1779 -> 2048 | yes / no | 0 |
| math500 | 164 | test/precalculus/697.json | correct -> wrong | 1038 -> 1252 | yes / yes | 0 |
| math500 | 166 | test/prealgebra/1003.json | correct -> no-answer | 1008 -> 2048 | yes / no | 0 |
| math500 | 170 | test/algebra/297.json | no-answer -> correct | 2048 -> 1771 | no / yes | 0 |
| math500 | 194 | test/intermediate_algebra/2196.json | no-answer -> correct | 2048 -> 1766 | no / yes | 0 |
| math500 | 206 | test/precalculus/541.json | wrong -> correct | 353 -> 504 | yes / yes | 0 |
| math500 | 214 | test/counting_and_probability/765.json | correct -> wrong | 707 -> 789 | yes / yes | 0 |
| math500 | 223 | test/number_theory/183.json | correct -> wrong | 558 -> 525 | yes / yes | 0 |
| math500 | 224 | test/precalculus/190.json | correct -> wrong | 881 -> 697 | yes / yes | 0 |
| math500 | 242 | test/algebra/2626.json | correct -> wrong | 504 -> 525 | yes / yes | 0 |
| math500 | 255 | test/precalculus/452.json | wrong -> correct | 549 -> 460 | yes / yes | 0 |
| math500 | 274 | test/geometry/686.json | correct -> no-answer | 873 -> 2048 | yes / no | 0 |
| math500 | 288 | test/precalculus/1172.json | wrong -> correct | 1036 -> 1401 | yes / yes | 0 |
| math500 | 296 | test/intermediate_algebra/754.json | wrong -> correct | 808 -> 913 | yes / yes | 0 |
| math500 | 317 | test/intermediate_algebra/2152.json | wrong -> correct | 1292 -> 1249 | yes / yes | 0 |
| math500 | 323 | test/counting_and_probability/870.json | wrong -> correct | 1581 -> 697 | yes / yes | 0 |
| math500 | 326 | test/precalculus/742.json | correct -> wrong | 1135 -> 370 | yes / yes | 0 |
| math500 | 328 | test/algebra/2176.json | correct -> no-answer | 1421 -> 2048 | yes / no | 0 |
| math500 | 339 | test/intermediate_algebra/1566.json | no-answer -> correct | 2048 -> 405 | no / yes | 0 |
| math500 | 349 | test/counting_and_probability/238.json | wrong -> correct | 390 -> 442 | yes / yes | 0 |
| math500 | 360 | test/precalculus/96.json | wrong -> correct | 597 -> 444 | yes / yes | 0 |
| math500 | 365 | test/number_theory/820.json | wrong -> correct | 1662 -> 1556 | yes / yes | 0 |
| math500 | 369 | test/prealgebra/1187.json | wrong -> correct | 335 -> 421 | yes / yes | 0 |
| math500 | 372 | test/geometry/846.json | correct -> wrong | 965 -> 1067 | yes / yes | 0 |
| math500 | 408 | test/precalculus/398.json | correct -> no-answer | 2046 -> 2048 | yes / no | 0 |
| math500 | 409 | test/intermediate_algebra/1797.json | correct -> wrong | 1438 -> 966 | yes / yes | 0 |
| math500 | 412 | test/intermediate_algebra/2146.json | no-answer -> correct | 2048 -> 1409 | no / yes | 0 |
| math500 | 421 | test/precalculus/1202.json | correct -> no-answer | 1525 -> 2048 | yes / no | 0 |
| math500 | 428 | test/intermediate_algebra/121.json | no-answer -> correct | 2048 -> 1488 | no / yes | 0 |
| math500 | 431 | test/precalculus/499.json | wrong -> correct | 1289 -> 1002 | yes / yes | 0 |
| math500 | 466 | test/precalculus/703.json | no-answer -> correct | 2048 -> 1983 | no / yes | 0 |
| math500 | 473 | test/prealgebra/1930.json | no-answer -> correct | 2048 -> 1489 | no / yes | 0 |
| math500 | 474 | test/intermediate_algebra/752.json | correct -> wrong | 656 -> 822 | yes / yes | 0 |
| math500 | 477 | test/number_theory/22.json | correct -> wrong | 507 -> 854 | yes / yes | 0 |
| math500 | 493 | test/algebra/2779.json | correct -> no-answer | 1055 -> 2048 | yes / no | 0 |
| math500 | 498 | test/intermediate_algebra/1508.json | wrong -> correct | 1403 -> 1416 | yes / yes | 0 |
| humaneval | 1 | HumanEval/1 | failed -> passed | 387 -> 463 | yes / yes | 0 |
| humaneval | 19 | HumanEval/19 | passed -> failed | 486 -> 511 | yes / yes | 0 |
| humaneval | 37 | HumanEval/37 | failed -> passed | 398 -> 617 | yes / yes | 0 |
| humaneval | 38 | HumanEval/38 | failed -> passed | 506 -> 451 | yes / yes | 0 |
| humaneval | 39 | HumanEval/39 | passed -> failed | 611 -> 1193 | yes / yes | 0 |
| humaneval | 54 | HumanEval/54 | passed -> failed | 317 -> 299 | yes / yes | 0 |
| humaneval | 57 | HumanEval/57 | failed -> passed | 361 -> 339 | yes / yes | 0 |
| humaneval | 89 | HumanEval/89 | failed -> passed | 605 -> 654 | yes / yes | 0 |
| humaneval | 92 | HumanEval/92 | passed -> failed | 379 -> 377 | yes / yes | 0 |
| humaneval | 93 | HumanEval/93 | failed -> passed | 688 -> 645 | yes / yes | 0 |
| humaneval | 96 | HumanEval/96 | passed -> timeout | 525 -> 505 | yes / yes | 0 |
| humaneval | 109 | HumanEval/109 | passed -> failed | 334 -> 517 | yes / yes | 0 |
| humaneval | 118 | HumanEval/118 | passed -> failed | 394 -> 411 | yes / yes | 0 |
| humaneval | 121 | HumanEval/121 | passed -> failed | 1616 -> 494 | yes / yes | 0 |
| humaneval | 125 | HumanEval/125 | failed -> passed | 458 -> 651 | yes / yes | 0 |
| humaneval | 126 | HumanEval/126 | passed -> failed | 592 -> 624 | yes / yes | 0 |
| humaneval | 127 | HumanEval/127 | passed -> failed | 528 -> 548 | yes / yes | 0 |
| humaneval | 129 | HumanEval/129 | failed -> passed | 742 -> 750 | yes / yes | 0 |
| humaneval | 133 | HumanEval/133 | passed -> failed | 286 -> 300 | yes / yes | 0 |
| humaneval | 135 | HumanEval/135 | failed -> passed | 356 -> 502 | yes / yes | 0 |
| humaneval | 153 | HumanEval/153 | passed -> failed | 397 -> 402 | yes / yes | 0 |
| mbpp | 0 | 11 | failed -> passed | 277 -> 363 | yes / yes | 0 |
| mbpp | 8 | 56 | passed -> no-code | 755 -> 2048 | yes / no | 0 |
| mbpp | 12 | 61 | failed -> passed | 2048 -> 583 | no / yes | 0 |
| mbpp | 56 | 111 | passed -> failed | 341 -> 424 | yes / yes | 0 |
| mbpp | 87 | 163 | passed -> failed | 311 -> 315 | yes / yes | 0 |
| mbpp | 114 | 245 | passed -> failed | 808 -> 772 | yes / yes | 0 |
| mbpp | 163 | 301 | passed -> failed | 326 -> 262 | yes / yes | 0 |
| mbpp | 175 | 390 | failed -> passed | 351 -> 276 | yes / yes | 0 |
| mbpp | 186 | 401 | passed -> failed | 400 -> 345 | yes / yes | 0 |
| mbpp | 188 | 405 | failed -> passed | 173 -> 159 | yes / yes | 0 |
| mbpp | 204 | 422 | failed -> passed | 249 -> 299 | yes / yes | 0 |
| mbpp | 206 | 425 | passed -> failed | 334 -> 760 | yes / yes | 0 |
| mbpp | 232 | 452 | failed -> passed | 263 -> 347 | yes / yes | 0 |
| mbpp | 251 | 474 | failed -> passed | 289 -> 255 | yes / yes | 0 |
| mbpp | 255 | 478 | failed -> passed | 251 -> 220 | yes / yes | 0 |
