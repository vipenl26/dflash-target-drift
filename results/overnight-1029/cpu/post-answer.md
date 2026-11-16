# Q4 task 3: free acceptance after the final answer

Generated 2026-10-28 21:56 UTC / 2026-10-29 03:26 IST. Script `scripts/ov_cpu_post_answer.py`. CPU only.

Definitions: see the script header. Primary answer end: math = last closed box, code = closing fence of the final closed Python block. Variant: math = first closed box (online-feasible), code = the graded block (grade-safe). "Upper" assumes that every round after the first free admission commits 16 tokens and that the length does not change. "Estimate" = 0.903 rounds per admissible post-answer rejection. On strict outputs the cut is against strict; on delta-4 outputs it is the incremental cut on top of delta-4. Intervals: 95% bootstrap over prompts.

## praj, strict, primary answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1317 | 63834 | 4.03% | 56953 | 4.07% | 34 | 12 | 2.56% [2.39, 2.72] | 2.52% [2.35, 2.68] |
| math500 | 500 | 445 | 50463 | 0.89% | 40114 | 0.93% | 8 | 2 | 0.50% [0.30, 0.81] | 0.50% [0.30, 0.81] |
| humaneval | 164 | 164 | 11104 | 16.98% | 9465 | 17.97% | 11 | 18 | 11.14% [9.47, 12.88] | 11.05% [9.37, 12.81] |
| mbpp | 257 | 255 | 14507 | 24.11% | 13103 | 25.88% | 8 | 62 | 17.65% [16.13, 19.12] | 17.63% [16.10, 19.09] |
| pooled | 2240 | 2181 | 139908 | 6.00% | 119635 | 6.51% | 61 | 12 | 4.06% [3.72, 4.42] | 4.03% [3.69, 4.39] |

## praj, strict, variant answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1317 | 63834 | 4.97% | 56953 | 4.67% | 34 | 17 | 2.85% [2.65, 3.07] | 2.81% [2.61, 3.02] |
| math500 | 500 | 446 | 50463 | 2.38% | 40114 | 2.36% | 8 | 2 | 1.24% [0.65, 2.11] | 1.24% [0.65, 2.11] |
| humaneval | 164 | 164 | 11104 | 42.26% | 9465 | 42.60% | 11 | 167 | 25.30% [23.41, 27.34] | 25.30% [23.41, 27.34] |
| mbpp | 257 | 255 | 14507 | 45.76% | 13103 | 46.65% | 8 | 141 | 29.62% [27.50, 31.77] | 29.62% [27.50, 31.77] |
| pooled | 2240 | 2182 | 139908 | 11.23% | 119635 | 11.49% | 61 | 18 | 6.83% [6.29, 7.42] | 6.81% [6.26, 7.40] |

## praj, delta-4-k1-m2-ledger, primary answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1315 | 55929 | 3.06% | 48396 | 3.07% | 31 | 2 | 1.81% [1.67, 1.97] | 1.78% [1.63, 1.93] |
| math500 | 500 | 448 | 43673 | 0.46% | 32808 | 0.41% | 4 | 2 | 0.19% [0.13, 0.26] | 0.19% [0.13, 0.26] |
| humaneval | 164 | 164 | 9323 | 15.65% | 7697 | 17.99% | 10 | 22 | 10.34% [8.72, 11.97] | 10.29% [8.68, 11.94] |
| mbpp | 257 | 257 | 12205 | 24.47% | 10924 | 26.35% | 21 | 62 | 16.70% [15.52, 17.99] | 16.68% [15.50, 17.97] |
| pooled | 2240 | 2184 | 121130 | 5.25% | 99825 | 5.90% | 66 | 2 | 3.39% [3.09, 3.69] | 3.36% [3.06, 3.66] |

## praj, delta-4-k1-m2-ledger, variant answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1315 | 55929 | 3.99% | 48396 | 3.47% | 31 | 16 | 1.98% [1.82, 2.15] | 1.95% [1.79, 2.10] |
| math500 | 500 | 450 | 43673 | 1.47% | 32808 | 1.28% | 4 | 2 | 0.55% [0.25, 1.09] | 0.55% [0.25, 1.09] |
| humaneval | 164 | 164 | 9323 | 39.18% | 7697 | 39.79% | 10 | 158 | 21.52% [19.80, 23.38] | 21.52% [19.80, 23.38] |
| mbpp | 257 | 257 | 12205 | 47.96% | 10924 | 48.43% | 21 | 136 | 29.00% [27.22, 30.75] | 29.00% [27.22, 30.75] |
| pooled | 2240 | 2186 | 121130 | 10.22% | 99825 | 10.47% | 66 | 18 | 5.69% [5.21, 6.19] | 5.67% [5.19, 6.17] |

## 3090, strict, primary answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1317 | 64061 | 4.06% | 57136 | 4.08% | 40 | 12 | 2.59% [2.43, 2.76] | 2.55% [2.39, 2.71] |
| math500 | 500 | 440 | 50930 | 0.76% | 40718 | 0.78% | 3 | 2 | 0.42% [0.27, 0.63] | 0.42% [0.27, 0.62] |
| humaneval | 164 | 164 | 11211 | 13.59% | 9616 | 14.93% | 8 | 16 | 9.58% [8.15, 11.27] | 9.49% [8.05, 11.18] |
| mbpp | 257 | 254 | 14815 | 22.45% | 13336 | 24.21% | 16 | 61 | 16.45% [14.91, 18.03] | 16.42% [14.88, 18.01] |
| pooled | 2240 | 2175 | 141017 | 5.56% | 120806 | 6.05% | 67 | 12 | 3.82% [3.50, 4.13] | 3.79% [3.47, 4.10] |

## 3090, strict, variant answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1317 | 64061 | 5.02% | 57136 | 4.69% | 40 | 17 | 2.90% [2.70, 3.11] | 2.86% [2.66, 3.07] |
| math500 | 500 | 441 | 50930 | 1.91% | 40718 | 1.83% | 3 | 2 | 0.96% [0.56, 1.58] | 0.96% [0.56, 1.57] |
| humaneval | 164 | 164 | 11211 | 40.75% | 9616 | 41.17% | 8 | 168 | 24.76% [22.75, 26.82] | 24.76% [22.75, 26.82] |
| mbpp | 257 | 254 | 14815 | 44.56% | 13336 | 45.60% | 16 | 139 | 28.93% [26.44, 31.28] | 28.93% [26.44, 31.27] |
| pooled | 2240 | 2176 | 141017 | 10.89% | 120806 | 11.14% | 67 | 18 | 6.67% [6.12, 7.22] | 6.65% [6.10, 7.20] |

## 3090, delta-4-k1-m2-ledger, primary answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1318 | 56319 | 3.16% | 48970 | 3.19% | 24 | 2 | 1.88% [1.73, 2.02] | 1.84% [1.70, 1.99] |
| math500 | 500 | 444 | 44197 | 0.69% | 33253 | 0.68% | 2 | 2 | 0.32% [0.18, 0.54] | 0.32% [0.17, 0.54] |
| humaneval | 164 | 164 | 9314 | 14.81% | 7667 | 17.16% | 10 | 20 | 9.83% [8.51, 11.23] | 9.78% [8.45, 11.18] |
| mbpp | 257 | 257 | 12411 | 24.92% | 11061 | 26.99% | 24 | 65 | 17.11% [15.93, 18.40] | 17.09% [15.90, 18.38] |
| pooled | 2240 | 2183 | 122241 | 5.36% | 100951 | 6.03% | 60 | 2 | 3.47% [3.18, 3.76] | 3.44% [3.16, 3.74] |

## 3090, delta-4-k1-m2-ledger, variant answer end

| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |
|---|---:|---:|---:|---|---:|---|---:|---:|---|---|
| gsm8k | 1319 | 1318 | 56319 | 4.08% | 48970 | 3.58% | 24 | 16 | 2.03% [1.87, 2.19] | 2.00% [1.84, 2.16] |
| math500 | 500 | 444 | 44197 | 1.83% | 33253 | 1.70% | 2 | 2 | 0.78% [0.45, 1.22] | 0.77% [0.44, 1.21] |
| humaneval | 164 | 164 | 9314 | 38.57% | 7667 | 39.02% | 10 | 157 | 20.99% [19.36, 22.74] | 20.99% [19.36, 22.74] |
| mbpp | 257 | 257 | 12411 | 48.76% | 11061 | 48.94% | 24 | 139 | 29.07% [27.27, 30.84] | 29.07% [27.27, 30.84] |
| pooled | 2240 | 2183 | 122241 | 10.43% | 100951 | 10.62% | 60 | 18 | 5.77% [5.27, 6.27] | 5.75% [5.26, 6.25] |

## Decision

Rule: recommend an online arm only if the incremental cut on delta-4 outputs is at least 2% on some official set (upper bound, primary definition, either GPU).

Largest incremental upper-bound cut: 17.11% (3090, mbpp). Largest incremental estimate: 17.09% (3090, mbpp).

**RECOMMEND an online free-acceptance arm**

The threshold is met on the code sets only. GSM8K and MATH-500 stay below 2% (after the last box there are usually only 1 to 2 tokens). Limits of this estimate: (1) the primary code definition (the final block) is not known online; the grade-safe variant (the closing fence of the first block that defines the tested function, which the grader reads) is known online and gives the larger cut in the variant tables; before that point the output is token-identical to delta-4, so the grade cannot change. (2) For math, the online-feasible first box is not safe: in about one quarter of the math outputs a later box follows, sometimes after more reasoning. (3) The text after the answer (explanation, example usage) becomes unverified drafter text that the user sees. Its quality is not graded, and these admissions are not counted by the ledger. (4) Same-length assumption: the real output changes after the first free admission. An online arm must report the length and a quality check of the post-answer text.

## Checks

- praj/strict outputs: 2240
- praj/strict rounds equal len(acceptance_lengths): 2240
- praj/strict math: first box != last box: 439
- praj/strict code: graded block != final block: 390
- praj/delta-4-k1-m2-ledger outputs: 2240
- praj/delta-4-k1-m2-ledger rounds equal len(acceptance_lengths): 2240
- praj/delta-4-k1-m2-ledger math: first box != last box: 460
- praj/delta-4-k1-m2-ledger code: graded block != final block: 388
- 3090/strict outputs: 2240
- 3090/strict rounds equal len(acceptance_lengths): 2240
- 3090/strict math: first box != last box: 440
- 3090/strict code: graded block != final block: 394
- 3090/delta-4-k1-m2-ledger outputs: 2240
- 3090/delta-4-k1-m2-ledger rounds equal len(acceptance_lengths): 2240
- 3090/delta-4-k1-m2-ledger math: first box != last box: 470
- 3090/delta-4-k1-m2-ledger code: graded block != final block: 392
