# DSpark drafter on the RTX 3090: finetuned targets against the base target (strict rule)

Generated 2026-11-29 00:25:03 IST.

Strict (lossless) verification with the official DSpark drafter: does each finetuned target (W3: drafter-only tokens with loss weight 3; W1: plain control) accept more drafts per verifier round than the base target, how fast is it, and does accuracy drop?

Full sets: complete. Speed runs: `dspark-g4-3090-speed-a` FINAL, `dspark-g4-3090-speed-b` FINAL.

## Headline (number first)

### dspark-w3-strict / dspark-base-strict

- **Accuracy -2.05 points** [-3.26, -0.89]: 83.62 % against 85.67 %, 2240 paired prompts; 68 pass only with dspark-w3-strict, 114 only with dspark-base-strict; McNemar p = 0.000804.
- **Tokens per round x1.000** [0.995, 1.006], p = 0.873: 6.193 against 6.190 accepted tokens per verifier round (2240 paired prompts). No clear change (the interval includes x1.000).
- **Verifier rounds x1.054** [1.035, 1.073], p < 0.0002 = answer length x1.054 x acceptance x1.000. Output length x1.054 [1.034, 1.076], p < 0.0002.
- Length-matched prompts (both completed, length within 10 %, 1197 prompts): tokens per round x0.981 [0.977, 0.986], rounds x1.021 [1.014, 1.027].
- Identical outputs: 4 of 2240 prompts.
- **Throughput x1.039** [1.006, 1.076], p = 0.0182 (dspark-w3 / dspark-base, same process `dspark-g4-3090-speed-a`, 160 clean prompts, passes 3, status FINAL); wall time x0.978, tokens per round x1.040 [1.007, 1.077].

### dspark-w1-strict / dspark-base-strict

- **Accuracy -1.43 points** [-2.50, -0.36]: 84.24 % against 85.67 %, 2240 paired prompts; 62 pass only with dspark-w1-strict, 94 only with dspark-base-strict; McNemar p = 0.0128.
- **Tokens per round x1.015** [1.010, 1.020], p < 0.0002: 6.280 against 6.190 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x1.005** [0.990, 1.022], p = 0.502 = answer length x1.020 x acceptance x0.986. Output length x1.020 [1.004, 1.037], p = 0.0172.
- Length-matched prompts (both completed, length within 10 %, 1370 prompts): tokens per round x0.999 [0.996, 1.003], rounds x1.002 [0.998, 1.007].
- Identical outputs: 38 of 2240 prompts.
- **Throughput x1.054** [1.027, 1.084], p < 0.0002 (dspark-w1 / dspark-base, same process `dspark-g4-3090-speed-b`, 160 clean prompts, passes 3, status FINAL); wall time x1.003, tokens per round x1.054 [1.027, 1.083].

### dspark-w3-strict / dspark-w1-strict

- **Accuracy -0.62 points** [-1.70, +0.45]: 83.62 % against 84.24 %, 2240 paired prompts; 66 pass only with dspark-w3-strict, 80 only with dspark-w1-strict; McNemar p = 0.282.
- **Tokens per round x0.986** [0.981, 0.991], p < 0.0002: 6.193 against 6.280 accepted tokens per verifier round (2240 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.048** [1.030, 1.066], p < 0.0002 = answer length x1.033 x acceptance x1.014. Output length x1.033 [1.014, 1.053], p = 0.0004.
- Length-matched prompts (both completed, length within 10 %, 1395 prompts): tokens per round x0.979 [0.976, 0.983], rounds x1.022 [1.017, 1.027].
- Identical outputs: 45 of 2240 prompts.
- **Throughput x0.986** [0.954, 1.017], p = 0.38 (INDIRECT: (dspark-w3 / dspark-base) over (dspark-w1 / dspark-base), two processes, 160 prompts clean in both).

## Base target with DSpark against the 28 Oct DFlash strict records (dspark-base-strict / strict)

- **Identical outputs 975 of 2240 (43.53 %)**. Both are the greedy output of the same target, but the verify width differs (8 against 16), thus the BF16 rounding differs: a long output can change at a near-tie of the two best target tokens (smoke: all differences were near-ties). Differing outputs: 1265; first differing token at median position 141.0 (minimum 2).
- Per set: gsm8k 690/1319; math500 129/500; humaneval 60/164; mbpp 96/257.
- **Accuracy +0.49 points** [-0.18, +1.16]: 85.67 % against 85.18 %, 2240 paired prompts; 36 pass only with dspark-base-strict, 25 only with strict; McNemar p = 0.2.
- **Tokens per round x0.914** [0.906, 0.922], p < 0.0002: 6.190 against 6.773 accepted tokens per verifier round (2240 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.088** [1.075, 1.102], p < 0.0002 = answer length x0.995 x acceptance x1.094. Output length x0.995 [0.983, 1.008], p = 0.438.
- **Throughput x0.972** [0.929, 1.016], p = 0.214 (dspark-base / strict, same process `dspark-g4-3090-speed-a`, 160 clean prompts, passes 3, status FINAL); wall time x1.048, tokens per round x0.985 [0.940, 1.031].

## Per arm (full sets, cap 2048)

| Arm | Set | Prompts | Accuracy | Tokens per round | Mean rounds | Mean output tokens | Cap hits |
|---|---|---|---|---|---|---|---|
| strict | gsm8k | 1319 | 92.04 % (1214/1319) | 6.246 | 48.6 | 302.5 | 2 |
| strict | math500 | 500 | 78.80 % (394/500) | 7.778 | 101.9 | 790.8 | 62 |
| strict | humaneval | 164 | 85.37 % (140/164) | 6.438 | 68.4 | 439.2 | 0 |
| strict | mbpp | 257 | 62.26 % (160/257) | 5.853 | 57.6 | 336.4 | 3 |
| strict | pooled | 2240 | 85.18 % (1908/2240) | 6.773 | 63.0 | 425.4 | 67 |
| dspark-base-strict | gsm8k | 1319 | 92.04 % (1214/1319) | 6.396 | 47.2 | 301.6 | 1 |
| dspark-base-strict | math500 | 500 | 80.80 % (404/500) | 6.271 | 124.5 | 779.9 | 52 |
| dspark-base-strict | humaneval | 164 | 86.59 % (142/164) | 5.727 | 76.9 | 439.6 | 1 |
| dspark-base-strict | mbpp | 257 | 61.87 % (159/257) | 5.452 | 63.4 | 344.9 | 3 |
| dspark-base-strict | pooled | 2240 | 85.67 % (1919/2240) | 6.190 | 68.5 | 423.4 | 57 |
| dspark-w3-strict | gsm8k | 1319 | 90.67 % (1196/1319) | 6.271 | 50.1 | 313.6 | 7 |
| dspark-w3-strict | math500 | 500 | 75.80 % (379/500) | 6.360 | 133.7 | 849.5 | 83 |
| dspark-w3-strict | humaneval | 164 | 83.54 % (137/164) | 5.794 | 77.8 | 449.7 | 3 |
| dspark-w3-strict | mbpp | 257 | 62.65 % (161/257) | 5.487 | 62.3 | 341.1 | 5 |
| dspark-w3-strict | pooled | 2240 | 83.62 % (1873/2240) | 6.193 | 72.2 | 446.3 | 98 |
| dspark-w1-strict | gsm8k | 1319 | 91.51 % (1207/1319) | 6.409 | 47.5 | 303.6 | 0 |
| dspark-w1-strict | math500 | 500 | 78.80 % (394/500) | 6.450 | 127.1 | 819.1 | 66 |
| dspark-w1-strict | humaneval | 164 | 80.49 % (132/164) | 5.750 | 77.0 | 441.7 | 2 |
| dspark-w1-strict | mbpp | 257 | 59.92 % (154/257) | 5.495 | 60.4 | 331.0 | 3 |
| dspark-w1-strict | pooled | 2240 | 84.24 % (1887/2240) | 6.280 | 68.9 | 431.9 | 71 |

## Per set: dspark-w3-strict / dspark-base-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -1.36 [-2.81, +0.00] | 0.0662 | x0.981 [0.975, 0.986] | < 0.0002 | x1.061 [1.040, 1.083] | x1.040 [1.020, 1.063] | 2/1319 |
| math500 | 500 | -5.00 [-8.00, -2.00] | 0.00126 | x1.014 [1.004, 1.024] | 0.0082 | x1.074 [1.041, 1.109] | x1.089 [1.055, 1.126] | 1/500 |
| humaneval | 164 | -3.05 [-8.54, +2.44] | 0.383 | x1.012 [0.986, 1.039] | 0.396 | x1.011 [0.940, 1.089] | x1.023 [0.940, 1.117] | 0/164 |
| mbpp | 257 | +0.78 [-2.33, +3.89] | 0.815 | x1.006 [0.978, 1.036] | 0.675 | x0.983 [0.911, 1.057] | x0.989 [0.898, 1.087] | 1/257 |
| pooled | 2240 | -2.05 [-3.26, -0.89] | 0.000804 | x1.000 [0.995, 1.006] | 0.873 | x1.054 [1.035, 1.073] | x1.054 [1.034, 1.076] | 4/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.000 [0.995, 1.006], rounds x1.054; both_completed 2130 prompts, tokens per round x0.981 [0.977, 0.985], rounds x1.033; similar_length 1197 prompts, tokens per round x0.981 [0.977, 0.986], rounds x1.021; identical_outputs 4 prompts, tokens per round x1.000 [1.000, 1.000], rounds x1.000.

## Per set: dspark-w1-strict / dspark-base-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.53 [-1.82, +0.76] | 0.477 | x1.002 [0.997, 1.007] | 0.398 | x1.005 [0.989, 1.020] | x1.007 [0.993, 1.020] | 26/1319 |
| math500 | 500 | -2.00 [-4.80, +0.80] | 0.212 | x1.029 [1.019, 1.038] | < 0.0002 | x1.021 [0.993, 1.051] | x1.050 [1.020, 1.081] | 7/500 |
| humaneval | 164 | -6.10 [-11.59, -0.61] | 0.0414 | x1.004 [0.983, 1.027] | 0.742 | x1.001 [0.932, 1.074] | x1.005 [0.923, 1.094] | 0/164 |
| mbpp | 257 | -1.95 [-4.67, +0.78] | 0.267 | x1.008 [0.983, 1.033] | 0.514 | x0.952 [0.895, 1.010] | x0.960 [0.886, 1.035] | 5/257 |
| pooled | 2240 | -1.43 [-2.50, -0.36] | 0.0128 | x1.015 [1.010, 1.020] | < 0.0002 | x1.005 [0.990, 1.022] | x1.020 [1.004, 1.037] | 38/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.015 [1.010, 1.020], rounds x1.005; both_completed 2153 prompts, tokens per round x1.003 [0.999, 1.007], rounds x1.006; similar_length 1370 prompts, tokens per round x0.999 [0.996, 1.003], rounds x1.002; identical_outputs 38 prompts, tokens per round x1.000 [1.000, 1.000], rounds x1.000.

## Per set: dspark-w3-strict / dspark-w1-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.83 [-2.05, +0.38] | 0.215 | x0.978 [0.973, 0.984] | < 0.0002 | x1.056 [1.035, 1.078] | x1.033 [1.012, 1.057] | 26/1319 |
| math500 | 500 | -3.00 [-5.80, -0.20] | 0.0534 | x0.986 [0.977, 0.995] | 0.002 | x1.052 [1.019, 1.086] | x1.037 [1.002, 1.074] | 6/500 |
| humaneval | 164 | +3.05 [-0.61, +7.32] | 0.227 | x1.008 [0.987, 1.028] | 0.45 | x1.010 [0.961, 1.068] | x1.018 [0.958, 1.090] | 0/164 |
| mbpp | 257 | +2.72 [-0.39, +5.84] | 0.143 | x0.999 [0.972, 1.024] | 0.892 | x1.032 [0.970, 1.097] | x1.031 [0.948, 1.117] | 13/257 |
| pooled | 2240 | -0.62 [-1.70, +0.45] | 0.282 | x0.986 [0.981, 0.991] | < 0.0002 | x1.048 [1.030, 1.066] | x1.033 [1.014, 1.053] | 45/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x0.986 [0.981, 0.991], rounds x1.048; both_completed 2122 prompts, tokens per round x0.979 [0.975, 0.982], rounds x1.025; similar_length 1395 prompts, tokens per round x0.979 [0.976, 0.983], rounds x1.022; identical_outputs 45 prompts, tokens per round x1.000 [1.000, 1.000], rounds x1.000.

## Per set: dspark-base-strict / strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | +0.00 [-0.68, +0.76] | 1 | x1.024 [1.015, 1.032] | < 0.0002 | x0.973 [0.961, 0.985] | x0.997 [0.984, 1.008] | 690/1319 |
| math500 | 500 | +2.00 [+0.00, +4.00] | 0.0872 | x0.806 [0.795, 0.818] | < 0.0002 | x1.222 [1.194, 1.252] | x0.986 [0.967, 1.008] | 129/500 |
| humaneval | 164 | +1.22 [-1.83, +4.27] | 0.688 | x0.890 [0.869, 0.912] | < 0.0002 | x1.125 [1.073, 1.186] | x1.001 [0.955, 1.061] | 60/164 |
| mbpp | 257 | -0.39 [-1.56, +0.78] | 1 | x0.931 [0.907, 0.957] | < 0.0002 | x1.100 [1.053, 1.154] | x1.025 [0.973, 1.090] | 96/257 |
| pooled | 2240 | +0.49 [-0.18, +1.16] | 0.2 | x0.914 [0.906, 0.922] | < 0.0002 | x1.088 [1.075, 1.102] | x0.995 [0.983, 1.008] | 975/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x0.914 [0.906, 0.922], rounds x1.088; both_completed 2159 prompts, tokens per round x0.941 [0.934, 0.947], rounds x1.059; similar_length 1942 prompts, tokens per round x0.946 [0.939, 0.953], rounds x1.054; identical_outputs 975 prompts, tokens per round x0.959 [0.948, 0.970], rounds x1.042.

## Speed (official 5 sets x 32 prompts, exclusive GPU window, median over passes per prompt)

### `dspark-g4-3090-speed-a`: FINAL

- 2026-11-28 20:32:30 IST to 2026-11-28 22:46:11 IST (2.23 h), 1920/1920 calls, passes 3, ar passes 1, clean prompts 160/160, contaminated calls 0, GPU NVIDIA GeForce RTX 3090.

| Pair | Prompts | Throughput [95 % CI] | p | Wall time | Length | Tokens per round [95 % CI] |
|---|---|---|---|---|---|---|
| dspark-w3 / dspark-base | 160 | x1.039 [1.006, 1.076] | 0.0182 | x0.978 | x1.017 | x1.040 [1.007, 1.077] |
| dspark-base / strict | 160 | x0.972 [0.929, 1.016] | 0.214 | x1.048 | x1.019 | x0.985 [0.940, 1.031] |
| dspark-w3 / strict | 160 | x1.011 [0.948, 1.076] | 0.758 | x1.025 | x1.036 | x1.025 [0.961, 1.092] |
| strict / ar | 160 | x3.967 [3.630, 4.351] | < 0.0002 | x0.250 | x0.993 | - - |
| dspark-base / ar | 160 | x3.857 [3.659, 4.068] | < 0.0002 | x0.262 | x1.011 | - - |
| dspark-w3 / ar | 160 | x4.010 [3.853, 4.178] | < 0.0002 | x0.256 | x1.028 | - - |

| Arm | Tokens per second | Tokens per round (committed / rounds) |
|---|---|---|
| strict | 152.0 | 5.231 |
| dspark-base | 147.8 | 5.155 |
| dspark-w3 | 153.6 | 5.363 |
| ar | 38.3 | 1.000 |

Speed outputs against the full-set outputs (first turns, cap 2048; exact / found): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; dspark-base/gsm8k 96/96; dspark-base/math500 96/96; dspark-base/humaneval 96/96; dspark-base/mbpp 96/96; dspark-w3/gsm8k 96/96; dspark-w3/math500 96/96; dspark-w3/humaneval 96/96; dspark-w3/mbpp 96/96.

### `dspark-g4-3090-speed-b`: FINAL

- 2026-11-28 22:47:58 IST to 2026-11-29 00:24:42 IST (1.61 h), 1728/1728 calls, passes 3, ar passes 0, clean prompts 160/160, contaminated calls 0, GPU NVIDIA GeForce RTX 3090.

| Pair | Prompts | Throughput [95 % CI] | p | Wall time | Length | Tokens per round [95 % CI] |
|---|---|---|---|---|---|---|
| dspark-w1 / dspark-base | 160 | x1.054 [1.027, 1.084] | < 0.0002 | x1.003 | x1.057 | x1.054 [1.027, 1.083] |
| dspark-base / strict | 160 | x0.972 [0.928, 1.015] | 0.206 | x1.048 | x1.019 | x0.985 [0.940, 1.031] |
| dspark-w1 / strict | 160 | x1.025 [0.969, 1.082] | 0.406 | x1.051 | x1.077 | x1.039 [0.982, 1.098] |
| strict / ar | - | not available (arm not in this run) | | | | |
| dspark-base / ar | - | not available (arm not in this run) | | | | |
| dspark-w1 / ar | - | not available (arm not in this run) | | | | |

| Arm | Tokens per second | Tokens per round (committed / rounds) |
|---|---|---|
| strict | 147.8 | 5.231 |
| dspark-base | 143.6 | 5.155 |
| dspark-w1 | 151.4 | 5.436 |

Speed outputs against the full-set outputs (first turns, cap 2048; exact / found): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; dspark-base/gsm8k 96/96; dspark-base/math500 96/96; dspark-base/humaneval 96/96; dspark-base/mbpp 96/96; dspark-w1/gsm8k 96/96; dspark-w1/math500 96/96; dspark-w1/humaneval 96/96; dspark-w1/mbpp 96/96.

- Indirect throughput dspark-w3 / dspark-w1: x0.986 [0.954, 1.017], p = 0.38, 160 prompts (indirect: (dspark-w3 / dspark-base) in the first run over (dspark-w1 / dspark-base) in the second run).

## Checks

- Adapter merge check dspark-w3-strict: ok True, 7340032 LoRA parameters (record 7340032), layers changed [34, 35], min cosine 0.9996, problems [] (2026-11-28 15:44:24 IST).
- Adapter merge check dspark-w1-strict: ok True, 7340032 LoRA parameters (record 7340032), layers changed [34, 35], min cosine 0.9994, problems [] (2026-11-28 15:44:33 IST).
- Smoke: dspark-base-strict on 2 prompts per set, 1 of 8 outputs identical to the 28 Oct DFlash strict records (chain count rule: SMOKE_IDENTITY_MAX).
- Near-tie check of the smoke (2026-11-28 15:45:25 IST, float32 target on the CPU): 1/8 identical, 7 near-ties, 0 problems; largest margin 0.446 logit (limit 1.0). A near-tie: the two outputs first differ at a token where the two tokens are the two best tokens of the target.
- Grader: 2026-11-29 00:24 IST; grader errors 0; missing 0.

## How to read

- Tokens per round = committed tokens / verifier rounds (the current token + accepted drafts; at most 8 with DSpark). Above x1 = more drafts accepted per round.
- Rounds ratio = answer length (committed-token ratio) x acceptance (1 / tokens-per-round ratio). Shorter answers also cut rounds; the length-matched subset removes most of that effect.
- Intervals: 95 % paired bootstrap (10,000 resamples, seed 0), stratified by set. p (ratios): two-sided bootstrap p from the same resamples (resolution 0.0002). Accuracy p: exact McNemar.
- Speed: ratio of summed tokens per second over the clean prompts (median over passes per prompt). The adapters run in two processes (three targets do not fit in 24 GiB); W3 against W1 speed is indirect.
- The DSpark arms of the speed run use the plain DSpark loop (strict rule, no hook); the strict arm is the plain official DFlash decoder. The full sets use the strict hook for all arms (same outputs).

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-fullset`
- dflash_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090/dspark-g4-fullset-correctness.json`
- speed_dirs: `['/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-speed-a', '/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-speed-b']`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-fullset-smoke`
- adapter_checks: `{'dspark-w3-strict': 'results/dspark-g4-3090/adapter-check-w3.json', 'dspark-w1-strict': 'results/dspark-g4-3090/adapter-check-w1.json'}`
