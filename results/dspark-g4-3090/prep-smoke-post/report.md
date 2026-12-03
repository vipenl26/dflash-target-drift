# DSpark drafter on the RTX 3090: finetuned targets against the base target (strict rule)

Generated 2026-11-28 15:29:31 IST.

Strict (lossless) verification with the official DSpark drafter: does each finetuned target (W3: drafter-only tokens with loss weight 3; W1: plain control) accept more drafts per verifier round than the base target, how fast is it, and does accuracy drop?

Full sets: NOT complete (fewer than 2240 prompts in an arm). Speed runs: `dspark-g4-3090-speed-a-smoke` FINAL, `dspark-g4-3090-speed-b-smoke` FINAL.

## Headline (number first)

### dspark-w3-strict / dspark-base-strict

- **Accuracy +12.50 points** [+0.00, +25.00]: 87.50 % against 75.00 %, 8 paired prompts; 1 pass only with dspark-w3-strict, 0 only with dspark-base-strict; McNemar p = 1.
- **Tokens per round x0.970** [0.949, 0.993], p < 0.0002: 5.679 against 5.853 accepted tokens per verifier round (8 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.182** [1.060, 1.273], p = 0.0072 = answer length x1.146 x acceptance x1.031. Output length x1.148 [1.030, 1.231], p = 0.0288.
- Length-matched prompts (both completed, length within 10 %, 1 prompts): tokens per round x1.017 [1.017, 1.017], rounds x1.000 [1.000, 1.000].
- Identical outputs: 0 of 8 prompts.
- **Throughput x1.013** [0.998, 1.050], p = 0.251 (dspark-w3 / dspark-base, same process `dspark-g4-3090-speed-a-smoke`, 10 clean prompts, passes 1, status FINAL); wall time x0.928, tokens per round x1.013 [1.000, 1.047].

### dspark-w1-strict / dspark-base-strict

- **Accuracy +12.50 points** [+0.00, +25.00]: 87.50 % against 75.00 %, 8 paired prompts; 1 pass only with dspark-w1-strict, 0 only with dspark-base-strict; McNemar p = 1.
- **Tokens per round x0.999** [0.976, 1.031], p = 0.877: 5.849 against 5.853 accepted tokens per verifier round (8 paired prompts). No clear change (the interval includes x1.000).
- **Verifier rounds x1.096** [1.004, 1.179], p = 0.03 = answer length x1.095 x acceptance x1.001. Output length x1.095 [1.035, 1.156], p < 0.0002.
- Length-matched prompts (both completed, length within 10 %, 5 prompts): tokens per round x1.027 [1.018, 1.043], rounds x0.958 [0.924, 0.978].
- Identical outputs: 0 of 8 prompts.
- **Throughput x1.017** [1.003, 1.032], p = 0.0064 (dspark-w1 / dspark-base, same process `dspark-g4-3090-speed-b-smoke`, 10 clean prompts, passes 1, status FINAL); wall time x0.950, tokens per round x1.021 [1.009, 1.033].

### dspark-w3-strict / dspark-w1-strict

- **Accuracy +0.00 points** [+0.00, +0.00]: 87.50 % against 87.50 %, 8 paired prompts; 0 pass only with dspark-w3-strict, 0 only with dspark-w1-strict; McNemar p = 1.
- **Tokens per round x0.971** [0.945, 0.990], p < 0.0002: 5.679 against 5.849 accepted tokens per verifier round (8 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.078** [0.961, 1.179], p = 0.186 = answer length x1.047 x acceptance x1.030. Output length x1.048 [0.930, 1.139], p = 0.469.
- Length-matched prompts (both completed, length within 10 %, 4 prompts): tokens per round x1.016 [1.002, 1.027], rounds x0.986 [0.984, 0.989].
- Identical outputs: 0 of 8 prompts.
- **Throughput x0.996** [0.976, 1.034], p = 0.856 (INDIRECT: (dspark-w3 / dspark-base) over (dspark-w1 / dspark-base), two processes, 10 prompts clean in both).

## Base target with DSpark against the 28 Oct DFlash strict records (dspark-base-strict / strict)

- **Identical outputs 1 of 8 (12.50 %)**. Both are the greedy output of the same target, but the verify width differs (8 against 16), thus the BF16 rounding differs: a long output can change at a near-tie of the two best target tokens (smoke: all differences were near-ties). Differing outputs: 7; first differing token at median position 97.0 (minimum 39).
- Per set: gsm8k 1/2; math500 0/2; humaneval 0/2; mbpp 0/2.
- **Accuracy +0.00 points** [+0.00, +0.00]: 75.00 % against 75.00 %, 8 paired prompts; 0 pass only with dspark-base-strict, 0 only with strict; McNemar p = 1.
- **Tokens per round x0.904** [0.841, 0.983], p < 0.0002: 5.853 against 6.472 accepted tokens per verifier round (8 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.096** [0.951, 1.231], p = 0.331 = answer length x0.991 x acceptance x1.106. Output length x0.992 [0.906, 1.061], p = 0.715.
- **Throughput x0.851** [0.770, 0.903], p < 0.0002 (dspark-base / strict, same process `dspark-g4-3090-speed-a-smoke`, 10 clean prompts, passes 1, status FINAL); wall time x1.247, tokens per round x0.862 [0.781, 0.916].

## Per arm (full sets, cap 2048)

| Arm | Set | Prompts | Accuracy | Tokens per round | Mean rounds | Mean output tokens | Cap hits |
|---|---|---|---|---|---|---|---|
| strict | gsm8k | 1319 | 92.04 % (1214/1319) | 6.246 | 48.6 | 302.5 | 2 |
| strict | math500 | 500 | 78.80 % (394/500) | 7.778 | 101.9 | 790.8 | 62 |
| strict | humaneval | 164 | 85.37 % (140/164) | 6.438 | 68.4 | 439.2 | 0 |
| strict | mbpp | 257 | 62.26 % (160/257) | 5.853 | 57.6 | 336.4 | 3 |
| strict | pooled | 2240 | 85.18 % (1908/2240) | 6.773 | 63.0 | 425.4 | 67 |
| dspark-base-strict | gsm8k | 2 | 100.00 % (2/2) | 6.234 | 32.0 | 198.5 | 0 |
| dspark-base-strict | math500 | 2 | 100.00 % (2/2) | 6.354 | 90.5 | 574.5 | 0 |
| dspark-base-strict | humaneval | 2 | 50.00 % (1/2) | 5.420 | 75.0 | 405.5 | 0 |
| dspark-base-strict | mbpp | 2 | 50.00 % (1/2) | 5.326 | 47.5 | 252.0 | 0 |
| dspark-base-strict | pooled | 8 | 75.00 % (6/8) | 5.853 | 61.2 | 357.6 | 0 |
| dspark-w3-strict | gsm8k | 2 | 100.00 % (2/2) | 5.759 | 41.5 | 238.5 | 0 |
| dspark-w3-strict | math500 | 2 | 100.00 % (2/2) | 5.976 | 105.0 | 627.5 | 0 |
| dspark-w3-strict | humaneval | 2 | 100.00 % (2/2) | 5.480 | 85.5 | 467.5 | 0 |
| dspark-w3-strict | mbpp | 2 | 50.00 % (1/2) | 5.374 | 57.5 | 308.5 | 0 |
| dspark-w3-strict | pooled | 8 | 87.50 % (7/8) | 5.679 | 72.4 | 410.5 | 0 |
| dspark-w1-strict | gsm8k | 2 | 100.00 % (2/2) | 6.215 | 32.5 | 201.0 | 0 |
| dspark-w1-strict | math500 | 2 | 100.00 % (2/2) | 6.619 | 84.0 | 555.0 | 0 |
| dspark-w1-strict | humaneval | 2 | 100.00 % (2/2) | 5.420 | 94.0 | 508.5 | 0 |
| dspark-w1-strict | mbpp | 2 | 50.00 % (1/2) | 5.224 | 58.0 | 302.0 | 0 |
| dspark-w1-strict | pooled | 8 | 87.50 % (7/8) | 5.849 | 67.1 | 391.6 | 0 |

## Per set: dspark-w3-strict / dspark-base-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 2 | +0.00 [+0.00, +0.00] | 1 | x0.924 [0.873, 0.987] | < 0.0002 | x1.297 [0.852, 1.622] | x1.202 [0.840, 1.421] | 0/2 |
| math500 | 2 | +0.00 [+0.00, +0.00] | 1 | x0.941 [0.907, 0.953] | < 0.0002 | x1.160 [0.932, 1.270] | x1.092 [0.843, 1.213] | 0/2 |
| humaneval | 2 | +50.00 [+0.00, +100.00] | 1 | x1.011 [0.968, 1.061] | 0.49 | x1.140 [1.097, 1.179] | x1.153 [1.142, 1.165] | 0/2 |
| mbpp | 2 | +0.00 [+0.00, +0.00] | 1 | x1.009 [1.009, 1.024] | < 0.0002 | x1.211 [1.000, 1.357] | x1.224 [1.018, 1.395] | 0/2 |
| pooled | 8 | +12.50 [+0.00, +25.00] | 1 | x0.970 [0.949, 0.993] | < 0.0002 | x1.182 [1.060, 1.273] | x1.148 [1.030, 1.231] | 0/8 |

Subsets (pooled): all 8 prompts, tokens per round x0.970 [0.949, 0.993], rounds x1.182; both_completed 8 prompts, tokens per round x0.970 [0.949, 0.993], rounds x1.182; similar_length 1 prompts, tokens per round x1.017 [1.017, 1.017], rounds x1.000.

## Per set: dspark-w1-strict / dspark-base-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 2 | +0.00 [+0.00, +0.00] | 1 | x0.997 [0.987, 0.997] | < 0.0002 | x1.016 [0.926, 1.081] | x1.013 [0.913, 1.073] | 0/2 |
| math500 | 2 | +0.00 [+0.00, +0.00] | 1 | x1.042 [1.025, 1.078] | < 0.0002 | x0.928 [0.898, 0.943] | x0.966 [0.965, 0.966] | 0/2 |
| humaneval | 2 | +50.00 [+0.00, +100.00] | 1 | x1.000 [0.959, 1.056] | 0.49 | x1.253 [1.097, 1.397] | x1.254 [1.159, 1.341] | 0/2 |
| mbpp | 2 | +0.00 [+0.00, +0.00] | 1 | x0.981 [0.979, 1.017] | 0.49 | x1.221 [1.000, 1.375] | x1.198 [1.018, 1.348] | 0/2 |
| pooled | 8 | +12.50 [+0.00, +25.00] | 1 | x0.999 [0.976, 1.031] | 0.877 | x1.096 [1.004, 1.179] | x1.095 [1.035, 1.156] | 0/8 |

Subsets (pooled): all 8 prompts, tokens per round x0.999 [0.976, 1.031], rounds x1.096; both_completed 8 prompts, tokens per round x0.999 [0.976, 1.031], rounds x1.096; similar_length 5 prompts, tokens per round x1.027 [1.018, 1.043], rounds x0.958.

## Per set: dspark-w3-strict / dspark-w1-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 2 | +0.00 [+0.00, +0.00] | 1 | x0.927 [0.880, 1.000] | 0.49 | x1.277 [0.920, 1.500] | x1.187 [0.920, 1.325] | 0/2 |
| math500 | 2 | +0.00 [+0.00, +0.00] | 1 | x0.903 [0.842, 0.929] | < 0.0002 | x1.250 [1.038, 1.348] | x1.131 [0.873, 1.256] | 0/2 |
| humaneval | 2 | +0.00 [+0.00, +0.00] | 1 | x1.011 [1.004, 1.011] | < 0.0002 | x0.910 [0.844, 1.000] | x0.919 [0.852, 1.004] | 0/2 |
| mbpp | 2 | +0.00 [+0.00, +0.00] | 1 | x1.029 [1.000, 1.046] | 0.49 | x0.991 [0.987, 1.000] | x1.022 [1.000, 1.035] | 0/2 |
| pooled | 8 | +0.00 [+0.00, +0.00] | 1 | x0.971 [0.945, 0.990] | < 0.0002 | x1.078 [0.961, 1.179] | x1.048 [0.930, 1.139] | 0/8 |

Subsets (pooled): all 8 prompts, tokens per round x0.971 [0.945, 0.990], rounds x1.078; both_completed 8 prompts, tokens per round x0.971 [0.945, 0.990], rounds x1.078; similar_length 4 prompts, tokens per round x1.016 [1.002, 1.027], rounds x0.986.

## Per set: dspark-base-strict / strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 2 | +0.00 [+0.00, +0.00] | 1 | x1.138 [1.093, 1.162] | < 0.0002 | x0.831 [0.794, 0.860] | x0.945 [0.867, 1.000] | 1/2 |
| math500 | 2 | +0.00 [+0.00, +0.00] | 1 | x0.742 [0.649, 0.910] | < 0.0002 | x1.496 [1.113, 1.794] | x1.111 [1.016, 1.164] | 0/2 |
| humaneval | 2 | +0.00 [+0.00, +0.00] | 1 | x0.948 [0.885, 1.020] | 0.49 | x1.027 [0.986, 1.068] | x0.974 [0.872, 1.090] | 0/2 |
| mbpp | 2 | +0.00 [+0.00, +0.00] | 1 | x0.914 [0.914, 0.930] | < 0.0002 | x0.922 [0.765, 1.077] | x0.843 [0.710, 0.996] | 0/2 |
| pooled | 8 | +0.00 [+0.00, +0.00] | 1 | x0.904 [0.841, 0.983] | < 0.0002 | x1.096 [0.951, 1.231] | x0.992 [0.906, 1.061] | 1/8 |

Subsets (pooled): all 8 prompts, tokens per round x0.904 [0.841, 0.983], rounds x1.096; both_completed 8 prompts, tokens per round x0.904 [0.841, 0.983], rounds x1.096; similar_length 4 prompts, tokens per round x0.990 [0.990, 0.990], rounds x1.041; identical_outputs 1 prompts, tokens per round x1.162 [1.162, 1.162], rounds x0.860.

## Speed (official 5 sets x 32 prompts, exclusive GPU window, median over passes per prompt)

### `dspark-g4-3090-speed-a-smoke`: FINAL

- 2026-11-28 15:19:54 IST to 2026-11-28 15:24:27 IST (0.08 h), 48/48 calls, passes 1, ar passes 1, clean prompts 10/10, contaminated calls 0, GPU NVIDIA GeForce RTX 3090.

| Pair | Prompts | Throughput [95 % CI] | p | Wall time | Length | Tokens per round [95 % CI] |
|---|---|---|---|---|---|---|
| dspark-w3 / dspark-base | 10 | x1.013 [0.998, 1.050] | 0.251 | x0.928 | x0.940 | x1.013 [1.000, 1.047] |
| dspark-base / strict | 10 | x0.851 [0.770, 0.903] | < 0.0002 | x1.247 | x1.061 | x0.862 [0.781, 0.916] |
| dspark-w3 / strict | 10 | x0.862 [0.776, 0.930] | < 0.0002 | x1.157 | x0.997 | x0.873 [0.792, 0.938] |
| strict / ar | 10 | x5.133 [4.590, 6.028] | < 0.0002 | x0.186 | x0.956 | - - |
| dspark-base / ar | 10 | x4.365 [4.138, 4.651] | < 0.0002 | x0.232 | x1.014 | - - |
| dspark-w3 / ar | 10 | x4.423 [4.242, 4.750] | < 0.0002 | x0.216 | x0.953 | - - |

| Arm | Tokens per second | Tokens per round (committed / rounds) |
|---|---|---|
| strict | 191.4 | 6.783 |
| dspark-base | 162.8 | 5.847 |
| dspark-w3 | 164.9 | 5.924 |
| ar | 37.3 | 1.000 |

Speed outputs against the full-set outputs (first turns, cap 2048; exact / found): strict/gsm8k 2/2; strict/math500 2/2; strict/humaneval 2/2; strict/mbpp 2/2.

### `dspark-g4-3090-speed-b-smoke`: FINAL

- 2026-11-28 15:26:14 IST to 2026-11-28 15:28:01 IST (0.03 h), 36/36 calls, passes 1, ar passes 0, clean prompts 10/10, contaminated calls 0, GPU NVIDIA GeForce RTX 3090.

| Pair | Prompts | Throughput [95 % CI] | p | Wall time | Length | Tokens per round [95 % CI] |
|---|---|---|---|---|---|---|
| dspark-w1 / dspark-base | 10 | x1.017 [1.003, 1.032] | 0.0064 | x0.950 | x0.967 | x1.021 [1.009, 1.033] |
| dspark-base / strict | 10 | x0.861 [0.786, 0.908] | < 0.0002 | x1.232 | x1.061 | x0.862 [0.781, 0.916] |
| dspark-w1 / strict | 10 | x0.875 [0.795, 0.930] | < 0.0002 | x1.171 | x1.025 | x0.880 [0.799, 0.931] |
| strict / ar | - | not available (arm not in this run) | | | | |
| dspark-base / ar | - | not available (arm not in this run) | | | | |
| dspark-w1 / ar | - | not available (arm not in this run) | | | | |

| Arm | Tokens per second | Tokens per round (committed / rounds) |
|---|---|---|
| strict | 190.2 | 6.783 |
| dspark-base | 163.7 | 5.847 |
| dspark-w1 | 166.5 | 5.967 |

Speed outputs against the full-set outputs (first turns, cap 2048; exact / found): strict/gsm8k 2/2; strict/math500 2/2; strict/humaneval 2/2; strict/mbpp 2/2.

- Indirect throughput dspark-w3 / dspark-w1: x0.996 [0.976, 1.034], p = 0.856, 10 prompts (indirect: (dspark-w3 / dspark-base) in the first run over (dspark-w1 / dspark-base) in the second run).

## Checks

- Adapter merge check dspark-w3-strict: ok True, 7340032 LoRA parameters (record 7340032), layers changed [34, 35], min cosine 0.9996, problems [] (2026-11-28 15:15:24 IST).
- Adapter merge check dspark-w1-strict: ok True, 7340032 LoRA parameters (record 7340032), layers changed [34, 35], min cosine 0.9994, problems [] (2026-11-28 15:15:32 IST).
- Smoke: dspark-base-strict on 2 prompts per set, 1 of 8 outputs identical to the 28 Oct DFlash strict records (chain count rule: SMOKE_IDENTITY_MAX).
- Near-tie check of the smoke (2026-11-28 15:16:25 IST, float32 target on the CPU): 1/8 identical, 7 near-ties, 0 problems; largest margin 0.446 logit (limit 1.0). A near-tie: the two outputs first differ at a token where the two tokens are the two best tokens of the target.
- Grader: 2026-11-28 15:28 IST; grader errors 0; missing 0.

## How to read

- Tokens per round = committed tokens / verifier rounds (the current token + accepted drafts; at most 8 with DSpark). Above x1 = more drafts accepted per round.
- Rounds ratio = answer length (committed-token ratio) x acceptance (1 / tokens-per-round ratio). Shorter answers also cut rounds; the length-matched subset removes most of that effect.
- Intervals: 95 % paired bootstrap (10,000 resamples, seed 0), stratified by set. p (ratios): two-sided bootstrap p from the same resamples (resolution 0.0002). Accuracy p: exact McNemar.
- Speed: ratio of summed tokens per second over the clean prompts (median over passes per prompt). The adapters run in two processes (three targets do not fit in 24 GiB); W3 against W1 speed is indirect.
- The DSpark arms of the speed run use the plain DSpark loop (strict rule, no hook); the strict arm is the plain official DFlash decoder. The full sets use the strict hook for all arms (same outputs).

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-fullset-smoke`
- dflash_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `<scratch>/post-smoke/dspark-g4-fullset-correctness.json`
- speed_dirs: `['/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-speed-a-smoke', '/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-speed-b-smoke']`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-fullset-smoke`
- adapter_checks: `{'dspark-w3-strict': 'results/dspark-g4-3090/adapter-check-w3.json', 'dspark-w1-strict': 'results/dspark-g4-3090/adapter-check-w1.json'}`
