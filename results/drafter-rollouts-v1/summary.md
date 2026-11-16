# drafter-rollouts-v1: limits G1-G3 against drafter-auf under delta-4

Generated 2026-11-12 15:21:51 UTC (2026-11-12 20:51:51 IST) by `scripts/dr_v1_summary.py`.

Control: `auf-delta4` (drafter-auf, delta-4). Strict reference: `strict`. Rule of every arm: delta-4-k1-m2-ledger. Intervals: 95 %, paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0).

**Decision: null result: no arm meets G1; step C does not start.**

## Limits

| arm | rounds ratio vs control [95 %] | G1 | acc. change vs strict, pt [95 %] | G2 | worst set vs control, pt | G3 | verdict |
|---|---|---|---|---|---|---|---|
| D2-sampled | 1.0303 [1.0155, 1.0459] | NO | -0.94 [-2.05, 0.22] | NO | math500 -0.80 | yes | FAIL |
| D3-drafterled | 1.0048 [0.9903, 1.0191] | NO | -0.71 [-1.83, 0.45] | yes | math500 -1.40 | yes | FAIL |
| D4-free | 1.0874 [1.0725, 1.1023] | NO | -0.62 [-1.70, 0.49] | yes | humaneval -1.22 | yes | FAIL |
| R3-relaxcut | 0.9960 [0.9814, 1.0108] | NO | -0.76 [-1.88, 0.40] | yes | math500 -1.20 | yes | FAIL |

G4 (lossless under strict) is not part of this summary.

## Efficiency and accuracy per arm

| arm | tokens/round (arm / control) | tokens/round ratio [95 %] | length ratio [95 %] | admissions per 100 (arm / control) | acc. vs control, pt [95 %] |
|---|---|---|---|---|---|
| D2-sampled | 8.277 / 8.313 | 0.9957 [0.9878, 1.0037] | 1.0261 [1.0098, 1.0434] | 2.19 / 2.26 | -0.36 [-1.34, 0.62] |
| D3-drafterled | 8.333 / 8.313 | 1.0025 [0.9946, 1.0106] | 1.0072 [0.9913, 1.0229] | 2.24 / 2.26 | -0.13 [-1.16, 0.89] |
| D4-free | 7.670 / 8.313 | 0.9227 [0.9154, 0.9301] | 1.0033 [0.9895, 1.0180] | 2.19 / 2.26 | -0.04 [-1.07, 0.98] |
| R3-relaxcut | 8.384 / 8.313 | 1.0085 [1.0010, 1.0165] | 1.0045 [0.9887, 1.0208] | 2.25 / 2.26 | -0.18 [-1.21, 0.85] |

## Per set

| arm | set | rounds ratio vs control [95 %] | acc. vs control, pt | acc. vs strict, pt |
|---|---|---|---|---|
| D2-sampled | gsm8k | 1.0250 [1.0085, 1.0422] | -0.15 | -0.23 |
| D2-sampled | math500 | 1.0439 [1.0128, 1.0764] | -0.80 | -2.20 |
| D2-sampled | humaneval | 1.0067 [0.9583, 1.0562] | -0.61 | -4.27 |
| D2-sampled | mbpp | 1.0232 [0.9809, 1.0712] | -0.39 | 0.00 |
| D3-drafterled | gsm8k | 1.0007 [0.9853, 1.0157] | 0.30 | 0.23 |
| D3-drafterled | math500 | 0.9983 [0.9693, 1.0285] | -1.40 | -2.80 |
| D3-drafterled | humaneval | 1.0166 [0.9654, 1.0675] | 0.61 | -3.05 |
| D3-drafterled | mbpp | 1.0354 [0.9911, 1.0868] | -0.39 | 0.00 |
| D4-free | gsm8k | 1.1146 [1.0981, 1.1312] | -0.08 | -0.15 |
| D4-free | math500 | 1.0667 [1.0362, 1.0994] | 0.60 | -0.80 |
| D4-free | humaneval | 1.0777 [1.0314, 1.1318] | -1.22 | -4.88 |
| D4-free | mbpp | 1.0529 [1.0164, 1.0914] | -0.39 | 0.00 |
| R3-relaxcut | gsm8k | 0.9877 [0.9708, 1.0048] | 0.00 | -0.08 |
| R3-relaxcut | math500 | 1.0056 [0.9764, 1.0366] | -1.20 | -2.60 |
| R3-relaxcut | humaneval | 0.9870 [0.9353, 1.0345] | 1.83 | -1.83 |
| R3-relaxcut | mbpp | 1.0042 [0.9669, 1.0486] | -0.39 | 0.00 |

## MT-Bench under delta-4 (tokens per round; correctness of rounds only, not speed)

| arm | conversations | tokens/round (arm / control) | ratio [95 %] | rounds ratio [95 %] |
|---|---|---|---|---|
| D2-sampled | 32 | 3.803 / 3.747 | 1.0150 [0.9932, 1.0374] | 0.9893 [0.9532, 1.0245] |
| D3-drafterled | 32 | 3.827 / 3.747 | 1.0213 [0.9983, 1.0444] | 0.9632 [0.9267, 0.9990] |
| D4-free | 32 | 3.556 / 3.747 | 0.9491 [0.9234, 0.9746] | 1.0347 [0.9968, 1.0702] |
| R3-relaxcut | 32 | 3.746 / 3.747 | 0.9998 [0.9539, 1.0455] | 0.9574 [0.9110, 0.9996] |

## Control against strict (context)

Rounds ratio 0.8018 [0.7902, 0.8133]; accuracy change -0.58 pt [-1.65, 0.49].

## Inputs

| folder | outputs per set | complete | grades file | graded per set |
|---|---|---|---|---|
| D2-sampled (`results/drafter-rollouts-v1-fullset/D2-sampled-delta4`) | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} | yes | `/home/vipen/Documents/viplol/target-drift/results/drafter-rollouts-v1/fullset-correctness/grades-D2-sampled-delta4.json` | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} |
| D3-drafterled (`results/drafter-rollouts-v1-fullset/D3-drafterled-delta4`) | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} | yes | `/home/vipen/Documents/viplol/target-drift/results/drafter-rollouts-v1/fullset-correctness/grades-D3-drafterled-delta4.json` | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} |
| D4-free (`results/drafter-rollouts-v1-fullset/D4-free-delta4`) | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} | yes | `/home/vipen/Documents/viplol/target-drift/results/drafter-rollouts-v1/fullset-correctness/grades-D4-free-delta4.json` | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} |
| R3-relaxcut (`results/drafter-rollouts-v1-fullset/R3-relaxcut-delta4`) | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} | yes | `/home/vipen/Documents/viplol/target-drift/results/drafter-rollouts-v1/fullset-correctness/grades-R3-relaxcut-delta4.json` | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} |
| auf-delta4 (`results/drafter-rollouts-v1-fullset/auf-delta4`) | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} | yes | `/home/vipen/Documents/viplol/target-drift/results/drafter-rollouts-v1/fullset-correctness/grades-auf-delta4.json` | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} |
| strict (`results/vd-v1-fullset/strict`) | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} | yes | `/home/vipen/Documents/viplol/target-drift/results/drafter-rollouts-v1/fullset-correctness/grades-strict.json` | {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 257} |
