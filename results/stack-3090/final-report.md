# Stack on the RTX 3090: AUF drafter + delta-4 rule

Written 2026-11-13 20:16:34 UTC (2026-11-14 01:46:34 IST) by `scripts/stack_3090_report.py`.

## Headline

- **x1.163 throughput** [1.126, 1.200]: auf-delta4 against strict DFlash on the NVIDIA GeForce RTX 3090 (passes: 3; 160 uncontaminated prompts; status FINAL). Wall time x0.853 [0.819, 0.891] (below 1 = faster).
- **-0.22 points accuracy** [-1.38, +0.94]: auf-delta4 against strict, 2240 paired prompts (auf-delta4 84.96 %, strict 85.18 %).
- **2240 of 2240** auf-strict outputs are identical to strict outputs (lossless check G4; 0 differ). Accuracy change auf-strict - strict: +0.00 points.

## 1. Speed

- Run: 2026-11-13 17:13:41 UTC (2026-11-13 22:43:41 IST) to 2026-11-13 20:16:08 UTC (2026-11-14 01:46:08 IST) (3.04 h), NVIDIA GeForce RTX 3090, host friday. DFlash arms: strict, hook-strict, delta-4, auf-strict, auf-delta4. Passes: 3 (ar: 1).
- Calls: 3072 of 3072 scheduled. Contaminated calls: 0 (0 prompts). Prompts used: 160 of 160 (only prompts with no contaminated call in any arm or pass).
- hook-strict identity: 576 of 576 calls equal strict.
- Method: per prompt, the median over passes; ratio = (sum tokens / sum seconds) of one arm over the other; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0); functions of `scripts/vd_v1_speed_report.py`. Against ar: only the prompts where ar ran (pass 0).

| Comparison | Throughput ratio [95 % CI] | Wall-time ratio [95 % CI] | Length ratio | Prompts |
|---|---|---|---:|---:|
| auf-delta4 / strict | x1.163 [1.126, 1.200] | x0.853 [0.819, 0.891] | x0.993 | 160 |
| auf-delta4 / ar | x4.621 [4.229, 5.075] | x0.213 [0.192, 0.235] | x0.985 | 160 |
| auf-delta4 / delta-4 | x1.060 [1.021, 1.099] | x0.915 [0.871, 0.958] | x0.969 | 160 |
| auf-strict / strict | x1.038 [1.031, 1.045] | x0.963 [0.957, 0.970] | x1.000 | 160 |
| delta-4 / strict | x1.097 [1.065, 1.134] | x0.933 [0.886, 0.987] | x1.024 | 160 |
| hook-strict / strict | x0.997 [0.996, 0.997] | x1.003 [1.003, 1.004] | x1.000 | 160 |

Throughput ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| auf-delta4 / strict | x1.251 [1.212, 1.293] | x1.160 [1.095, 1.224] | x1.209 [1.114, 1.321] | x1.177 [1.122, 1.233] | x1.154 [1.103, 1.205] |
| auf-delta4 / ar | x5.733 [5.395, 6.093] | x7.066 [6.424, 7.709] | x6.076 [5.510, 6.669] | x4.867 [4.563, 5.198] | x2.967 [2.606, 3.458] |
| auf-delta4 / delta-4 | x1.166 [1.107, 1.210] | x1.001 [0.953, 1.048] | x1.094 [1.023, 1.180] | x1.029 [0.990, 1.072] | x1.091 [1.050, 1.134] |
| auf-strict / strict | x1.111 [1.086, 1.137] | x1.028 [1.014, 1.042] | x1.026 [1.010, 1.043] | x1.043 [1.024, 1.060] | x1.032 [1.023, 1.041] |
| delta-4 / strict | x1.073 [1.019, 1.141] | x1.159 [1.107, 1.213] | x1.105 [1.061, 1.158] | x1.144 [1.096, 1.192] | x1.058 [1.018, 1.097] |
| hook-strict / strict | x0.997 [0.995, 0.998] | x0.997 [0.996, 0.999] | x0.997 [0.996, 0.998] | x0.997 [0.995, 0.998] | x0.996 [0.996, 0.997] |

| Arm | tok/s | tokens/round | ms/round | tokens | seconds |
|---|---:|---:|---:|---:|---:|
| strict | 153.9 | 5.221 | 33.9 | 92,213 | 599.1 |
| hook-strict | 153.4 | 5.221 | 34.0 | 92,213 | 601.0 |
| delta-4 | 168.9 | 5.755 | 34.1 | 94,430 | 559.0 |
| auf-strict | 159.8 | 5.438 | 34.0 | 92,213 | 577.2 |
| auf-delta4 | 179.0 | 6.107 | 34.1 | 91,524 | 511.3 |
| ar | 38.7 | 1.002 | 25.9 | 92,905 | 2398.3 |

Speed outputs against the full-set outputs of the same prompts (first turn; first min(len) tokens): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; delta-4/gsm8k 96/96; delta-4/math500 96/96; delta-4/humaneval 96/96; delta-4/mbpp 96/96; auf-strict/gsm8k 96/96; auf-strict/math500 96/96; auf-strict/humaneval 96/96; auf-strict/mbpp 96/96; auf-delta4/gsm8k 96/96; auf-delta4/math500 96/96; auf-delta4/humaneval 96/96; auf-delta4/mbpp 96/96.

## 2. Accuracy (full sets, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), report written 2026-11-13 20:16 UTC / 2026-11-14 01:46 IST. Grader errors: 0. Prompts per arm: strict 2240, delta-4 2240, auf-strict 2240, auf-delta4 2240.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| delta-4 | 91.05 % (1201/1319) | 78.80 % (394/500) | 82.32 % (135/164) | 61.87 % (159/257) | 84.33 % (1889/2240) |
| auf-strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| auf-delta4 | 91.58 % (1208/1319) | 79.80 % (399/500) | 80.49 % (132/164) | 63.81 % (164/257) | 84.96 % (1903/2240) |

Change against strict, in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---|---|---|---|---|
| delta-4 | -0.99 [-2.27, +0.30] | +0.00 [-3.00, +3.00] | -3.05 [-7.93, +1.83] | -0.39 [-3.89, +3.11] | -0.85 [-1.96, +0.31] |
| auf-strict | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| auf-delta4 | -0.45 [-1.74, +0.83] | +1.00 [-2.00, +4.00] | -4.88 [-10.37, +0.61] | +1.56 [-2.33, +5.06] | -0.22 [-1.38, +0.94] |

auf-delta4 against strict, pooled: 83 prompts pass only with auf-delta4, 88 only with strict, McNemar p = 0.76.
Lower 95 % bound above -1 / -2 / -3 points: no / yes / yes.

Change against delta-4 (pinned drafter), in points:

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---|---|---|---|---|
| auf-strict | +0.99 [-0.30, +2.27] | +0.00 [-3.00, +3.00] | +3.05 [-1.83, +7.93] | +0.39 [-3.11, +3.89] | +0.85 [-0.31, +1.96] |
| auf-delta4 | +0.53 [-0.76, +1.82] | +1.00 [-2.00, +4.00] | -1.83 [-6.10, +2.44] | +1.95 [-1.17, +5.06] | +0.62 [-0.45, +1.74] |

## 3. Lossless check (G4): auf-strict against strict

The AUF drafter under the strict rule must give the same output as the pinned drafter (the strict rule keeps only the target tokens). BF16 numerics can change a few outputs; this table counts them.

| Set | Paired | Identical | Differ | Identical fraction |
|---|---:|---:|---:|---:|
| gsm8k | 1319 | 1319 | 0 | 100.00 % |
| math500 | 500 | 500 | 0 | 100.00 % |
| humaneval | 164 | 164 | 0 | 100.00 % |
| mbpp | 257 | 257 | 0 | 100.00 % |
| pooled | 2240 | 2240 | 0 | 100.00 % |
Accuracy auf-strict - strict: +0.00 points [+0.00, +0.00] (0 pass only with auf-strict, 0 only with strict).

## 4. Rounds and tokens per round (full sets)

tokens/round = committed tokens / verifier rounds, pooled by sums. Rounds ratio against strict: `vd_v1_fullset_grade.efficiency` (paired prompts, 95 % paired bootstrap).

| Arm | gsm8k tok/round | math500 tok/round | humaneval tok/round | mbpp tok/round | pooled tok/round | rounds / prompt | rounds vs strict [95 % CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| strict | 6.246 | 7.778 | 6.438 | 5.853 | 6.773 | 63.0 | - |
| delta-4 | 6.999 | 8.908 | 7.392 | 6.469 | 7.665 | 54.6 | x0.867 [0.852, 0.881] |
| auf-strict | 6.886 | 8.067 | 6.624 | 6.039 | 7.211 | 59.1 | x0.939 [0.937, 0.941] |
| auf-delta4 | 7.877 | 9.284 | 7.779 | 6.763 | 8.277 | 50.8 | x0.807 [0.794, 0.819] |

## 5. Compare with earlier results

- praj overnight stack: throughput x1.141 [1.105, 1.178] vs strict (`results/overnight-1029/pulled/decisions/speed.json`); accuracy -0.58 points [-1.65, +0.49] (`results/overnight-1029/pulled/decisions/STACK.json`); 3090 quick check 1 pass: x1.162 vs strict, no accuracy (`results/vd-v1-3090-stack-quick/summary.json`).
- This run: x1.163 [1.126, 1.200], -0.22 points.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/stack-3090-fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/stack-3090/stack-3090-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/stack-3090-speed`
- speed_report_json: `/home/vipen/Documents/viplol/target-drift/results/stack-3090/speed-report.json`
