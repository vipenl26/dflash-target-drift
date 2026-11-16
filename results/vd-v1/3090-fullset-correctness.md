# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-10-28 19:08 UTC / 2026-10-29 00:38 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`. Strict arm: `strict`. Rule arms: `delta-4-k1-m2-ledger`.
- Arms in the manifest: strict, delta-4-k1-m2-ledger. max_new_tokens (cap): 2048.
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 4480 (4473 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 2240 paired prompts, with the largest discordance rate seen here (7.5%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.075/2240) = 1.6 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within 2048 tokens is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of 2048 tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| delta-4-k1-m2-ledger | 1319/1319 [1318] | 500/500 [442] | 164/164 [164] | 257/257 [256] | 2240/2240 [2180] |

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

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| delta-4-k1-m2-ledger | gsm8k | 1319 | 0 | 0 | 1316 |
| delta-4-k1-m2-ledger | math500 | 500 | 0 | 0 | 421 |
| delta-4-k1-m2-ledger | humaneval | 164 | 0 | 0 | 164 |
| delta-4-k1-m2-ledger | mbpp | 257 | 0 | 0 | 253 |
| delta-4-k1-m2-ledger | **pooled** | 2240 | 0 | 0 | 2154 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| delta-4-k1-m2-ledger | 1201/1319 (91.1%) | 394/500 (78.8%) | 135/164 (82.3%) | 159/257 (61.9%) | 1889/2240 (84.3%) |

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

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- delta-4-k1-m2-ledger: q = 7.5% (169 of 2240), MDE = 1.6 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| delta-4-k1-m2-ledger | all paired | 2240 | -0.8 | [-2.0, +0.3] | no | yes | yes |
| delta-4-k1-m2-ledger | both completed | 2154 | -0.9 | [-2.0, +0.2] | no | no | yes |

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

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

| arm | earlier run | gsm8k | math500 | humaneval | mbpp |
|---|---|---:|---:|---:|---:|
| strict | dflash-baseline-vipen-3090 | 32/32 (32) | 32/32 (32) | 32/32 (32) | 32/32 (32) |
| delta-4-k1-m2-ledger | dflash-vd-v1-delta-4-k1-m2-ledger | 8/32 (32) | 4/32 (32) | 6/32 (32) | 7/32 (32) |

First mismatches (arm, set, index, hash prefix, first differing token, tokens earlier -> full set): delta-4-k1-m2-ledger gsm8k[1101] 4d1ae8be5f5e at 125, 237 -> 214; delta-4-k1-m2-ledger gsm8k[120] fb15abcb3d32 at 56, 187 -> 188; delta-4-k1-m2-ledger gsm8k[991] a1bea08798de at 115, 512 -> 1942; delta-4-k1-m2-ledger gsm8k[192] 8d5dc1623b18 at 93, 397 -> 362; delta-4-k1-m2-ledger gsm8k[350] b72d8111673f at 149, 254 -> 215; delta-4-k1-m2-ledger math500[419] 7c689d61c36b at 213, 512 -> 1840; delta-4-k1-m2-ledger math500[459] 9b8c20abe044 at 340, 512 -> 1000; delta-4-k1-m2-ledger math500[130] 0b729c3605ad at 205, 512 -> 2048; delta-4-k1-m2-ledger math500[370] 9242b56e7bec at 182, 248 -> 324; delta-4-k1-m2-ledger math500[26] b308b294069b at 36, 512 -> 1264; delta-4-k1-m2-ledger humaneval[146] c84f0b840937 at 130, 300 -> 292; delta-4-k1-m2-ledger humaneval[67] 95870c8489cd at 6, 360 -> 402; delta-4-k1-m2-ledger humaneval[68] 0ad610343b8f at 493, 511 -> 510; delta-4-k1-m2-ledger humaneval[94] 32db87a4a820 at 132, 512 -> 704; delta-4-k1-m2-ledger humaneval[50] e1b0d3b4f633 at 31, 395 -> 381; delta-4-k1-m2-ledger mbpp[118] 8eb11f1de0c6 at 204, 284 -> 283; delta-4-k1-m2-ledger mbpp[210] f74252d63b45 at 149, 357 -> 329; delta-4-k1-m2-ledger mbpp[227] 67a5191a1564 at 73, 264 -> 349; delta-4-k1-m2-ledger mbpp[76] 38492308d40d at 250, 368 -> 329; delta-4-k1-m2-ledger mbpp[19] 6f1ce791c465 at 199, 339 -> 323.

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
