# Finetuned target on the RTX 3090: grl-strict against the pinned target (strict DFlash)

Written 2026-12-01 00:03:48 IST by `scripts/target_eval_3090_report.py`.

Adapter: `/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/main-praj`. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule: strict (lossless: the output is the greedy output of the target that is used).

## Headline

- **Tokens per round x1.030** [1.021, 1.039]: grl-strict 6.977 against strict 6.773 accepted tokens per verifier round, full sets, 2240 paired prompts. Clear acceptance up.
- **Verifier rounds x0.959** [0.946, 0.973] = answer length x0.988 (committed tokens) x acceptance x0.971 (1 / tokens-per-round ratio). Output length ratio x0.988 [0.973, 1.004].
- Identical outputs: 37 of 2240 prompts. On these prompts (same text, so length cannot change) tokens per round x1.000 [1.000, 1.000].
- **Throughput x1.042** [1.008, 1.079] for grl-strict / hook-strict (wall time x0.934 [0.890, 0.984], length x0.973; 160 uncontaminated prompts, passes: 3, status FINAL).
- **Throughput x1.039** [1.005, 1.075] for grl-strict / strict (wall time x0.937 [0.893, 0.987], length x0.973; 160 uncontaminated prompts, passes: 3, status FINAL).
- **Accuracy +0.18 points** [-0.89, +1.21]: grl-strict 85.36 % against strict 85.18 % on the same 2240 paired prompts; 72 pass only with grl-strict, 68 only with strict, McNemar p = 0.8.

## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)

Ratios are grl-strict over strict, ratio of sums over paired prompts; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor (1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per round. The subsets remove the length effect step by step; on identical outputs the text is the same, so only the agreement of target and drafter changes.

| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| all paired prompts | 2240 | x1.030 [1.021, 1.039] | x0.959 [0.946, 0.973] | x0.988 [0.973, 1.004] | x0.988 | x0.971 |
| both outputs completed (no cap hit) | 2152 | x1.020 [1.013, 1.026] | x0.965 [0.954, 0.976] | x0.984 [0.973, 0.995] | x0.984 | x0.981 |
| both completed, length within 10 % | 1455 | x1.014 [1.009, 1.019] | x0.980 [0.975, 0.986] | x0.994 [0.991, 0.997] | x0.994 | x0.986 |
| identical outputs | 37 | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 | x1.000 |

All paired prompts, per set:

| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| gsm8k | 1319 | x1.027 [1.017, 1.038] | x0.967 [0.952, 0.981] | x0.993 [0.975, 1.011] | x0.993 | x0.974 |
| math500 | 500 | x1.040 [1.024, 1.057] | x0.953 [0.925, 0.982] | x0.991 [0.963, 1.020] | x0.991 | x0.962 |
| humaneval | 164 | x1.021 [0.997, 1.047] | x0.935 [0.890, 0.975] | x0.954 [0.910, 0.994] | x0.954 | x0.979 |
| mbpp | 257 | x1.015 [0.979, 1.058] | x0.969 [0.926, 1.010] | x0.984 [0.921, 1.052] | x0.984 | x0.985 |
| pooled | 2240 | x1.030 [1.021, 1.039] | x0.959 [0.946, 0.973] | x0.988 [0.973, 1.004] | x0.988 | x0.971 |

Output length per arm (all prompts of each arm; the strict arm always has 2240):

| Arm | gsm8k mean tokens (cap hits) | math500 mean tokens (cap hits) | humaneval mean tokens (cap hits) | mbpp mean tokens (cap hits) | pooled mean tokens (cap hits) |
|---|---:|---:|---:|---:|---:|
| strict | 302.5 (2) | 790.8 (62) | 439.2 (0) | 336.4 (3) | 425.4 (67) |
| grl-strict | 300.3 (4) | 783.5 (61) | 419.1 (1) | 330.9 (3) | 420.4 (69) |

Identical outputs per set: gsm8k 20/1319, math500 10/500, humaneval 0/164, mbpp 7/257, pooled 37/2240.

## 2. Accuracy (full sets, 2240 prompts, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), written 2026-12-01 00:03 IST. Grader errors: 0. Prompts: strict 2240, grl-strict 2240.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| grl-strict | 92.19 % (1216/1319) | 79.80 % (399/500) | 82.32 % (135/164) | 63.04 % (162/257) | 85.36 % (1912/2240) |

grl-strict - strict in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Set | Prompts | Change [95 % CI] | Pass only finetuned | Pass only strict | McNemar p |
|---|---:|---|---:|---:|---:|
| gsm8k | 1319 | +0.15 [-1.06, +1.36] | 32 | 30 | 0.899 |
| math500 | 500 | +1.00 [-1.60, +3.60] | 24 | 19 | 0.542 |
| humaneval | 164 | -3.05 [-7.93, +1.83] | 6 | 11 | 0.332 |
| mbpp | 257 | +0.78 [-2.33, +3.89] | 10 | 8 | 0.815 |
| pooled | 2240 | +0.18 [-0.89, +1.21] | 72 | 68 | 0.8 |

Only prompts where both outputs completed: +0.23 points [-0.79, +1.21] (2152 prompts).

## 3. Speed (exclusive window)

- Run: 2026-11-30 21:49:06 IST to 2026-12-01 00:03:31 IST (2.24 h), NVIDIA GeForce RTX 3090, host friday. DFlash arms: strict, hook-strict, grl-strict. Passes: 3 (ar: 1). Limit: None.
- Calls: 1920 of 1920. Contaminated calls: 0 (0 prompts). Prompts used: 160 of 160.
- hook-strict identity: 576 of 576 calls equal strict.
- grl-strict runs through the admission hook with the strict config (the hook-strict path), so grl-strict / hook-strict has no hook overhead; grl-strict / strict is the ratio against the official decoder.
- ar is the pinned target (block size 1). The merged LoRA has the same shapes and the same work per token, so its AR speed per token is the same; this run does not time an AR pass of the finetuned target.
- Method: per prompt, the median over passes; ratio of sums; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0).

| Comparison | Throughput [95 % CI] | Wall time [95 % CI] | Length | Tokens/round [95 % CI] | Prompts |
|---|---|---|---:|---|---:|
| grl-strict / hook-strict | x1.042 [1.008, 1.079] | x0.934 [0.890, 0.984] | x0.973 | x1.043 [1.009, 1.080] | 160 |
| grl-strict / strict | x1.039 [1.005, 1.075] | x0.937 [0.893, 0.987] | x0.973 | x1.043 [1.009, 1.080] | 160 |
| grl-strict / ar | x4.119 [3.819, 4.460] | x0.235 [0.214, 0.256] | x0.966 | - | 160 |
| strict / ar | x3.965 [3.627, 4.352] | x0.250 [0.226, 0.275] | x0.993 | - | 160 |
| hook-strict / strict | x0.997 [0.996, 0.997] | x1.003 [1.003, 1.004] | x1.000 | x1.000 [1.000, 1.000] | 160 |

Throughput ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| grl-strict / hook-strict | x0.979 [0.954, 1.002] | x1.016 [0.978, 1.054] | x1.028 [0.994, 1.066] | x1.024 [0.975, 1.070] | x1.052 [0.964, 1.123] |
| grl-strict / strict | x0.975 [0.951, 0.999] | x1.013 [0.975, 1.051] | x1.025 [0.990, 1.063] | x1.020 [0.972, 1.066] | x1.049 [0.961, 1.120] |
| grl-strict / ar | x4.475 [4.237, 4.749] | x6.154 [5.732, 6.597] | x5.148 [4.736, 5.561] | x4.215 [3.986, 4.462] | x2.685 [2.427, 3.036] |
| strict / ar | x4.588 [4.377, 4.835] | x6.074 [5.559, 6.647] | x5.024 [4.677, 5.389] | x4.133 [3.931, 4.366] | x2.560 [2.241, 3.013] |
| hook-strict / strict | x0.996 [0.995, 0.998] | x0.997 [0.996, 0.998] | x0.997 [0.996, 0.998] | x0.996 [0.995, 0.997] | x0.997 [0.996, 0.998] |

| Arm | tok/s | tokens/round | ms/round | tokens | seconds |
|---|---:|---:|---:|---:|---:|
| strict | 146.6 | 5.221 | 35.6 | 92,213 | 629.2 |
| hook-strict | 146.1 | 5.221 | 35.7 | 92,213 | 631.2 |
| grl-strict | 152.3 | 5.449 | 35.8 | 89,765 | 589.5 |
| ar | 37.0 | 1.002 | 27.1 | 92,905 | 2513.2 |

Speed outputs against the full-set outputs of the same prompts (first turn, first min(len) tokens): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; hook-strict/gsm8k 96/96; hook-strict/math500 96/96; hook-strict/humaneval 96/96; hook-strict/mbpp 96/96; grl-strict/gsm8k 96/96; grl-strict/math500 96/96; grl-strict/humaneval 96/96; grl-strict/mbpp 96/96.

## 4. Checks

- Adapter merge check (2026-11-30 20:17:56 IST): GOOD. 14 LoRA modules, 7,340,032 LoRA parameters, layers [34, 35], 14 of 398 weights changed, min cosine to B @ A x scale 0.9995, mean relative change 1.076e-01, sha256 `6467c6b147f3...`.
- Baseline reuse: the strict arm is the 28 Oct 3090 run (`/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`). The chain smoke ran the pinned target again on 8 prompts: 8 outputs are identical to the 28 Oct outputs.
- 13 Nov lossless check (`/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`): 2240 of 2240 outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; strict accuracy then 85.18 %.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-3090-fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/grl-3090/grl-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-3090-speed`
- adapter_check: `/home/vipen/Documents/viplol/target-drift/results/grl-3090/adapter-check.json`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-3090-fullset-smoke`
