# Finetuned target on the RTX 3090: d5g8k0-strict against the pinned target (strict DFlash)

Written 2026-11-20 05:58:02 IST by `scripts/target_eval_3090_report.py`.

Adapter: `/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0`. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule: strict (lossless: the output is the greedy output of the target that is used).

## Headline

- **Tokens per round x1.035** [1.024, 1.046]: d5g8k0-strict 7.009 against strict 6.773 accepted tokens per verifier round, full sets, 2240 paired prompts. Clear acceptance up.
- **Verifier rounds x0.973** [0.958, 0.987] = answer length x1.007 (committed tokens) x acceptance x0.966 (1 / tokens-per-round ratio). Output length ratio x1.006 [0.987, 1.026].
- Identical outputs: 18 of 2240 prompts. On these prompts (same text, so length cannot change) tokens per round x1.000 [1.000, 1.001].
- **Throughput x1.110** [1.046, 1.183] for d5g8k0-strict / hook-strict (wall time x0.966 [0.917, 1.026], length x1.073; 160 uncontaminated prompts, passes: 3, status FINAL).
- **Throughput x1.107** [1.043, 1.180] for d5g8k0-strict / strict (wall time x0.970 [0.920, 1.029], length x1.073; 160 uncontaminated prompts, passes: 3, status FINAL).
- **Accuracy -1.34 points** [-2.41, -0.31]: d5g8k0-strict 83.84 % against strict 85.18 % on the same 2240 paired prompts; 61 pass only with d5g8k0-strict, 91 only with strict, McNemar p = 0.0184.

## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)

Ratios are d5g8k0-strict over strict, ratio of sums over paired prompts; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor (1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per round. The subsets remove the length effect step by step; on identical outputs the text is the same, so only the agreement of target and drafter changes.

| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| all paired prompts | 2240 | x1.035 [1.024, 1.046] | x0.973 [0.958, 0.987] | x1.006 [0.987, 1.026] | x1.007 | x0.966 |
| both outputs completed (no cap hit) | 2140 | x1.016 [1.009, 1.022] | x0.975 [0.963, 0.986] | x0.990 [0.979, 1.001] | x0.990 | x0.985 |
| both completed, length within 10 % | 1371 | x1.016 [1.010, 1.022] | x0.981 [0.974, 0.987] | x0.997 [0.994, 1.000] | x0.997 | x0.984 |
| identical outputs | 18 | x1.000 [1.000, 1.001] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 | x1.000 |

All paired prompts, per set:

| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| gsm8k | 1319 | x1.028 [1.016, 1.041] | x0.976 [0.960, 0.994] | x1.003 [0.982, 1.027] | x1.004 | x0.973 |
| math500 | 500 | x1.041 [1.024, 1.060] | x0.961 [0.932, 0.991] | x1.001 [0.969, 1.034] | x1.001 | x0.960 |
| humaneval | 164 | x1.046 [0.998, 1.101] | x0.996 [0.942, 1.055] | x1.042 [0.963, 1.135] | x1.042 | x0.956 |
| mbpp | 257 | x1.038 [0.988, 1.097] | x0.978 [0.927, 1.028] | x1.015 [0.932, 1.109] | x1.015 | x0.964 |
| pooled | 2240 | x1.035 [1.024, 1.046] | x0.973 [0.958, 0.987] | x1.006 [0.987, 1.026] | x1.007 | x0.966 |

Output length per arm (all prompts of each arm; the strict arm always has 2240):

| Arm | gsm8k mean tokens (cap hits) | math500 mean tokens (cap hits) | humaneval mean tokens (cap hits) | mbpp mean tokens (cap hits) | pooled mean tokens (cap hits) |
|---|---:|---:|---:|---:|---:|
| strict | 302.5 (2) | 790.8 (62) | 439.2 (0) | 336.4 (3) | 425.4 (67) |
| d5g8k0-strict | 303.5 (5) | 791.5 (63) | 457.5 (4) | 341.5 (5) | 428.1 (77) |

Identical outputs per set: gsm8k 11/1319, math500 3/500, humaneval 0/164, mbpp 4/257, pooled 18/2240.

## 2. Accuracy (full sets, 2240 prompts, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), written 2026-11-20 05:57 IST. Grader errors: 0. Prompts: strict 2240, d5g8k0-strict 2240.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| d5g8k0-strict | 91.05 % (1201/1319) | 77.40 % (387/500) | 79.88 % (131/164) | 61.87 % (159/257) | 83.84 % (1878/2240) |

d5g8k0-strict - strict in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Set | Prompts | Change [95 % CI] | Pass only finetuned | Pass only strict | McNemar p |
|---|---:|---|---:|---:|---:|
| gsm8k | 1319 | -0.99 [-2.27, +0.23] | 28 | 41 | 0.148 |
| math500 | 500 | -1.40 [-4.40, +1.40] | 23 | 30 | 0.41 |
| humaneval | 164 | -5.49 [-10.37, -0.61] | 4 | 13 | 0.049 |
| mbpp | 257 | -0.39 [-3.11, +2.33] | 6 | 7 | 1 |
| pooled | 2240 | -1.34 [-2.41, -0.31] | 61 | 91 | 0.0184 |

Only prompts where both outputs completed: -1.21 points [-2.24, -0.23] (2140 prompts).

## 3. Speed (exclusive window)

- Run: 2026-11-20 03:45:25 IST to 2026-11-20 05:57:48 IST (2.21 h), NVIDIA GeForce RTX 3090, host friday. DFlash arms: strict, hook-strict, d5g8k0-strict. Passes: 3 (ar: 1). Limit: None.
- Calls: 1920 of 1920. Contaminated calls: 0 (0 prompts). Prompts used: 160 of 160.
- hook-strict identity: 576 of 576 calls equal strict.
- d5g8k0-strict runs through the admission hook with the strict config (the hook-strict path), so d5g8k0-strict / hook-strict has no hook overhead; d5g8k0-strict / strict is the ratio against the official decoder.
- ar is the pinned target (block size 1). The merged LoRA has the same shapes and the same work per token, so its AR speed per token is the same; this run does not time an AR pass of the finetuned target.
- Method: per prompt, the median over passes; ratio of sums; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0).

| Comparison | Throughput [95 % CI] | Wall time [95 % CI] | Length | Tokens/round [95 % CI] | Prompts |
|---|---|---|---:|---|---:|
| d5g8k0-strict / hook-strict | x1.110 [1.046, 1.183] | x0.966 [0.917, 1.026] | x1.073 | x1.113 [1.049, 1.185] | 160 |
| d5g8k0-strict / strict | x1.107 [1.043, 1.180] | x0.970 [0.920, 1.029] | x1.073 | x1.113 [1.049, 1.185] | 160 |
| d5g8k0-strict / ar | x4.404 [4.059, 4.791] | x0.242 [0.221, 0.264] | x1.065 | - | 160 |
| strict / ar | x3.979 [3.640, 4.365] | x0.249 [0.226, 0.274] | x0.993 | - | 160 |
| hook-strict / strict | x0.997 [0.996, 0.998] | x1.003 [1.002, 1.004] | x1.000 | x1.000 [1.000, 1.000] | 160 |

Throughput ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| d5g8k0-strict / hook-strict | x1.039 [1.004, 1.073] | x0.998 [0.939, 1.062] | x1.055 [0.961, 1.180] | x1.156 [1.002, 1.382] | x1.252 [1.077, 1.478] |
| d5g8k0-strict / strict | x1.038 [1.004, 1.072] | x0.994 [0.936, 1.056] | x1.051 [0.958, 1.175] | x1.152 [0.999, 1.381] | x1.248 [1.073, 1.475] |
| d5g8k0-strict / ar | x4.740 [4.489, 5.013] | x6.063 [5.538, 6.646] | x5.301 [4.707, 5.971] | x4.778 [4.106, 5.691] | x3.210 [2.777, 3.789] |
| strict / ar | x4.567 [4.361, 4.810] | x6.101 [5.592, 6.662] | x5.045 [4.700, 5.405] | x4.147 [3.948, 4.378] | x2.573 [2.253, 3.027] |
| hook-strict / strict | x0.999 [0.996, 1.002] | x0.996 [0.993, 0.999] | x0.996 [0.993, 0.999] | x0.997 [0.994, 1.001] | x0.997 [0.995, 0.999] |

| Arm | tok/s | tokens/round | ms/round | tokens | seconds |
|---|---:|---:|---:|---:|---:|
| strict | 150.1 | 5.221 | 34.8 | 92,213 | 614.3 |
| hook-strict | 149.6 | 5.221 | 34.9 | 92,213 | 616.3 |
| d5g8k0-strict | 166.1 | 5.809 | 35.0 | 98,955 | 595.6 |
| ar | 37.7 | 1.002 | 26.6 | 92,905 | 2462.8 |

Speed outputs against the full-set outputs of the same prompts (first turn, first min(len) tokens): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; hook-strict/gsm8k 96/96; hook-strict/math500 96/96; hook-strict/humaneval 96/96; hook-strict/mbpp 96/96; d5g8k0-strict/gsm8k 96/96; d5g8k0-strict/math500 96/96; d5g8k0-strict/humaneval 96/96; d5g8k0-strict/mbpp 96/96.

## 4. Checks

- Adapter merge check (2026-11-20 02:14:31 IST): GOOD. 14 LoRA modules, 7,340,032 LoRA parameters, layers [34, 35], 14 of 398 weights changed, min cosine to B @ A x scale 0.9995, mean relative change 1.081e-01, sha256 `e9201eb985b5...`.
- Baseline reuse: the strict arm is the 28 Oct 3090 run (`/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`). The chain smoke ran the pinned target again on 8 prompts: 8 outputs are identical to the 28 Oct outputs.
- 13 Nov lossless check (`/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`): 2240 of 2240 outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; strict accuracy then 85.18 %.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090-fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/d5g8k0-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090-speed`
- adapter_check: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/adapter-check.json`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090-fullset-smoke`
