# Finetuned target on the RTX 3090: d5g8k0-delta4 against delta-4-k1-m2-ledger (rule delta-4-k1-m2-ledger)

Written 2026-11-20 16:32:10 IST by `scripts/target_eval_3090_report.py`.

Adapter: `/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0`. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule of d5g8k0-delta4: delta-4-k1-m2-ledger (relaxed, not lossless: at the first mismatch of a block, the draft token is accepted although it is not the target argmax when the target log-probability gap is at most 4 nats, at least 1 later draft token matches the target, fewer than 2 such tokens are in the block, and the per-request budget (2 + 2.8 per 100 tokens) has room). Base arm: delta-4-k1-m2-ledger (pinned target, 28 Oct 3090 full sets).

Question: Same relaxed rule (delta-4-k1-m2-ledger), finetuned target (d5g8k0-delta4) against the original target (delta-4-k1-m2-ledger): does the finetuned target accept more draft tokens per round, is it faster, and does accuracy drop?

## Headline

- **Accuracy -2.05 points** [-3.21, -0.89] for d5g8k0-delta4 against delta-4-k1-m2-ledger: 82.28 % against 84.33 % on the same 2240 paired prompts; 67 pass only with d5g8k0-delta4, 113 only with delta-4-k1-m2-ledger, McNemar p = 0.000751.
- **Tokens per round x1.026** [1.016, 1.035]: d5g8k0-delta4 7.862 against delta-4-k1-m2-ledger 7.665 accepted tokens per verifier round, full sets, 2240 paired prompts. Clear acceptance up.
- **Verifier rounds x0.988** [0.972, 1.005] = answer length x1.014 (committed tokens) x acceptance x0.975 (1 / tokens-per-round ratio). Output length ratio x1.013 [0.995, 1.032].
- Length-matched prompts (both completed, length within 10 %, 1278 prompts): tokens per round x1.012 [1.006, 1.018], rounds x0.987 [0.980, 0.994].
- Identical outputs: 23 of 2240 prompts. On these prompts (same text, so length cannot change) tokens per round x1.000 [1.000, 1.000].
- **d5g8k0-delta4 / strict** (the full stack against the lossless baseline): accuracy **-2.90 points** [-4.15, -1.65] (McNemar p = 5.94e-06, 2240 prompts); tokens per round x1.161 [1.150, 1.172]; rounds x0.857 [0.843, 0.870]; length x0.994 [0.976, 1.013].
- **d5g8k0-delta4 / d5g8k0-strict** (what the relaxed rule adds on the finetuned target): accuracy **-1.56 points** [-2.77, -0.36] (McNemar p = 0.0132, 2240 prompts); tokens per round x1.122 [1.109, 1.134]; rounds x0.881 [0.867, 0.895]; length x0.988 [0.967, 1.009].
- **d5g8k0-strict / strict** (the finetuned target with the strict rule, this morning): accuracy **-1.34 points** [-2.41, -0.31] (McNemar p = 0.0184, 2240 prompts); tokens per round x1.035 [1.024, 1.046]; rounds x0.973 [0.958, 0.987]; length x1.006 [0.987, 1.026].
- **delta-4-k1-m2-ledger / strict** (what the relaxed rule adds on the original target): accuracy **-0.85 points** [-1.96, +0.31] (McNemar p = 0.166, 2240 prompts); tokens per round x1.132 [1.123, 1.141]; rounds x0.867 [0.852, 0.881]; length x0.981 [0.964, 0.997].
- **Drafter-only tokens 2.29 % of output tokens** for d5g8k0-delta4 against 2.22 % for delta-4-k1-m2-ledger (ratio x1.031 [1.011, 1.050], 2240 paired prompts). A drafter-only token is a draft token that the rule accepts although it is not the first choice of the target.
- **Throughput x1.080** [1.027, 1.142] for d5g8k0-delta4 / delta-4; wall time x0.922 [0.872, 0.979] (below 1 = less time); output length x0.997 [0.928, 1.074]; 160 uncontaminated prompts, passes: 3, status FINAL.
- **Throughput x1.185** [1.129, 1.245] for d5g8k0-delta4 / strict; wall time x0.861 [0.813, 0.916] (below 1 = less time); output length x1.021 [0.943, 1.111]; 160 uncontaminated prompts, passes: 3, status FINAL.
- **Throughput x1.108** [1.044, 1.180] for d5g8k0-strict / strict; wall time x0.969 [0.919, 1.028] (below 1 = less time); output length x1.073 [0.984, 1.179]; 160 uncontaminated prompts, passes: 3, status FINAL.
- Earlier on this GPU (13 Nov, pinned target, `final-report.json`): delta-4 / strict throughput x1.097 [1.065, 1.134], accuracy -0.85 points [-1.96, +0.31] (the 28 Oct 3-pass run gave x1.098); AUF drafter + delta-4 / strict throughput x1.163 [1.126, 1.200], accuracy -0.22 points [-1.38, +0.94].

## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)

Ratios are d5g8k0-delta4 over delta-4-k1-m2-ledger, ratio of sums over paired prompts; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor (1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per round. The subsets remove the length effect step by step; on identical outputs the text is the same, so only the agreement of target and drafter changes.

| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| all paired prompts | 2240 | x1.026 [1.016, 1.035] | x0.988 [0.972, 1.005] | x1.013 [0.995, 1.032] | x1.014 | x0.975 |
| both outputs completed (no cap hit) | 2150 | x1.016 [1.009, 1.023] | x0.987 [0.972, 1.001] | x1.002 [0.990, 1.014] | x1.002 | x0.985 |
| both completed, length within 10 % | 1278 | x1.012 [1.006, 1.018] | x0.987 [0.980, 0.994] | x0.999 [0.996, 1.002] | x0.999 | x0.988 |
| identical outputs | 23 | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 | x1.000 |

All paired prompts, per set:

| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| gsm8k | 1319 | x1.028 [1.018, 1.039] | x0.976 [0.954, 0.999] | x1.003 [0.982, 1.026] | x1.004 | x0.973 |
| math500 | 500 | x1.020 [1.003, 1.037] | x0.994 [0.961, 1.027] | x1.013 [0.980, 1.048] | x1.013 | x0.981 |
| humaneval | 164 | x1.030 [1.000, 1.065] | x0.997 [0.956, 1.042] | x1.027 [0.973, 1.096] | x1.027 | x0.971 |
| mbpp | 257 | x1.035 [0.988, 1.086] | x1.018 [0.975, 1.064] | x1.053 [0.975, 1.141] | x1.054 | x0.966 |
| pooled | 2240 | x1.026 [1.016, 1.035] | x0.988 [0.972, 1.005] | x1.013 [0.995, 1.032] | x1.014 | x0.975 |

Output length per arm (all prompts of each arm):

| Arm | gsm8k mean tokens (cap hits) | math500 mean tokens (cap hits) | humaneval mean tokens (cap hits) | mbpp mean tokens (cap hits) | pooled mean tokens (cap hits) |
|---|---:|---:|---:|---:|---:|
| strict | 302.5 (2) | 790.8 (62) | 439.2 (0) | 336.4 (3) | 425.4 (67) |
| delta-4-k1-m2-ledger | 297.9 (1) | 786.0 (58) | 419.0 (0) | 311.6 (1) | 417.3 (60) |
| d5g8k0-strict | 303.5 (5) | 791.5 (63) | 457.5 (4) | 341.5 (5) | 428.1 (77) |
| d5g8k0-delta4 | 298.9 (4) | 796.2 (61) | 430.3 (2) | 328.2 (3) | 422.9 (70) |

Identical outputs per set: gsm8k 13/1319, math500 10/500, humaneval 0/164, mbpp 0/257, pooled 23/2240.

## 1b. Other comparisons (full sets, cap 2048)

X / Y: accuracy change in points (X - Y; paired; 95 % CI = paired bootstrap; p = exact McNemar); tokens per round, rounds and length are ratios of sums (X over Y) with the paired bootstrap of section 1.

| Comparison | Prompts | Accuracy change [95 % CI] | McNemar p | Tokens/round [95 % CI] | Rounds [95 % CI] | Length [95 % CI] | Identical outputs |
|---|---:|---|---:|---|---|---|---:|
| d5g8k0-delta4 / strict | 2240 | -2.90 [-4.15, -1.65] | 5.94e-06 | x1.161 [1.150, 1.172] | x0.857 [0.843, 0.870] | x0.994 [0.976, 1.013] | 0/2240 |
| d5g8k0-delta4 / d5g8k0-strict | 2240 | -1.56 [-2.77, -0.36] | 0.0132 | x1.122 [1.109, 1.134] | x0.881 [0.867, 0.895] | x0.988 [0.967, 1.009] | 3/2240 |
| d5g8k0-strict / strict | 2240 | -1.34 [-2.41, -0.31] | 0.0184 | x1.035 [1.024, 1.046] | x0.973 [0.958, 0.987] | x1.006 [0.987, 1.026] | 18/2240 |
| delta-4-k1-m2-ledger / strict | 2240 | -0.85 [-1.96, +0.31] | 0.166 | x1.132 [1.123, 1.141] | x0.867 [0.852, 0.881] | x0.981 [0.964, 0.997] | 7/2240 |

Accuracy change per set (points [95 % CI], McNemar p):

| Comparison | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---|---|---|---|---|
| d5g8k0-delta4 / strict | -1.97 [-3.41, -0.61], p 0.00878 | -4.40 [-7.60, -1.20], p 0.00921 | -6.10 [-10.98, -1.22], p 0.0309 | -2.72 [-6.61, +1.17], p 0.248 | -2.90 [-4.15, -1.65], p 5.94e-06 |
| d5g8k0-delta4 / d5g8k0-strict | -0.99 [-2.27, +0.30], p 0.165 | -3.00 [-6.20, +0.20], p 0.0912 | -0.61 [-4.88, +4.27], p 1 | -2.33 [-6.61, +1.95], p 0.362 | -1.56 [-2.77, -0.36], p 0.0132 |
| d5g8k0-strict / strict | -0.99 [-2.27, +0.23], p 0.148 | -1.40 [-4.40, +1.40], p 0.41 | -5.49 [-10.37, -0.61], p 0.049 | -0.39 [-3.11, +2.33], p 1 | -1.34 [-2.41, -0.31], p 0.0184 |
| delta-4-k1-m2-ledger / strict | -0.99 [-2.27, +0.30], p 0.165 | +0.00 [-3.00, +3.00], p 1 | -3.05 [-7.93, +1.83], p 0.332 | -0.39 [-3.89, +3.11], p 1 | -0.85 [-1.96, +0.31], p 0.166 |

Tokens per round per set (ratio [95 % CI]); length-matched = both completed, length within 10 %:

| Comparison | gsm8k | math500 | humaneval | mbpp | pooled | length-matched pooled |
|---|---|---|---|---|---|---|
| d5g8k0-delta4 / strict | x1.152 [1.139, 1.165] | x1.168 [1.150, 1.187] | x1.183 [1.141, 1.234] | x1.144 [1.092, 1.198] | x1.161 [1.150, 1.172] | x1.150 [1.142, 1.158] (1128) |
| d5g8k0-delta4 / d5g8k0-strict | x1.121 [1.109, 1.133] | x1.122 [1.101, 1.142] | x1.131 [1.077, 1.184] | x1.102 [1.034, 1.174] | x1.122 [1.109, 1.134] | x1.126 [1.119, 1.133] (1231) |
| d5g8k0-strict / strict | x1.028 [1.016, 1.041] | x1.041 [1.024, 1.060] | x1.046 [0.998, 1.101] | x1.038 [0.988, 1.097] | x1.035 [1.024, 1.046] | x1.016 [1.010, 1.022] (1371) |
| delta-4-k1-m2-ledger / strict | x1.120 [1.109, 1.131] | x1.145 [1.129, 1.161] | x1.148 [1.122, 1.175] | x1.105 [1.062, 1.151] | x1.132 [1.123, 1.141] | x1.128 [1.121, 1.136] (1268) |

## 1c. Drafter-only tokens (admission share, full sets)

A drafter-only token is a draft token that the relaxed rule accepts although it is not the target argmax (one admission = one such token; `admission.admissions` of each record). Share = drafter-only tokens / output tokens, ratio of sums over all prompts of the arm. The strict rule has no admissions.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled | per 100 committed tokens (pooled) |
|---|---:|---:|---:|---:|---:|---:|
| strict | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 |
| delta-4-k1-m2-ledger | 2.35 % | 2.04 % | 2.19 % | 2.49 % | 2.22 % | 2.22 |
| d5g8k0-strict | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 |
| d5g8k0-delta4 | 2.44 % | 2.09 % | 2.33 % | 2.55 % | 2.29 % | 2.28 |

Paired prompts (same input), share of X over share of Y; 95 % CI = paired bootstrap over prompts, stratified by set:

| X / Y | Prompts | Share X | Share Y | Ratio [95 % CI] |
|---|---:|---:|---:|---|
| d5g8k0-delta4 / delta-4-k1-m2-ledger | 2240 | 2.29 % | 2.22 % | x1.031 [1.011, 1.050] |
| d5g8k0-delta4 / strict | 2240 | 2.29 % | 0.00 % | - (Y has no admission) |
| d5g8k0-delta4 / d5g8k0-strict | 2240 | 2.29 % | 0.00 % | - (Y has no admission) |
| delta-4-k1-m2-ledger / strict | 2240 | 2.22 % | 0.00 % | - (Y has no admission) |

## 2. Accuracy (full sets, 2240 prompts, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), written 2026-11-20 16:32 IST. Grader errors: 0. Prompts: strict 2240, delta-4-k1-m2-ledger 2240, d5g8k0-strict 2240, d5g8k0-delta4 2240.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| delta-4-k1-m2-ledger | 91.05 % (1201/1319) | 78.80 % (394/500) | 82.32 % (135/164) | 61.87 % (159/257) | 84.33 % (1889/2240) |
| d5g8k0-strict | 91.05 % (1201/1319) | 77.40 % (387/500) | 79.88 % (131/164) | 61.87 % (159/257) | 83.84 % (1878/2240) |
| d5g8k0-delta4 | 90.07 % (1188/1319) | 74.40 % (372/500) | 79.27 % (130/164) | 59.53 % (153/257) | 82.28 % (1843/2240) |

d5g8k0-delta4 - delta-4-k1-m2-ledger in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Set | Prompts | Change [95 % CI] | Pass only d5g8k0-delta4 | Pass only delta-4-k1-m2-ledger | McNemar p |
|---|---:|---|---:|---:|---:|
| gsm8k | 1319 | -0.99 [-2.35, +0.38] | 37 | 50 | 0.198 |
| math500 | 500 | -4.40 [-7.40, -1.40] | 20 | 42 | 0.00715 |
| humaneval | 164 | -3.05 [-7.93, +1.22] | 5 | 10 | 0.302 |
| mbpp | 257 | -2.33 [-5.45, +0.78] | 5 | 11 | 0.21 |
| pooled | 2240 | -2.05 [-3.21, -0.89] | 67 | 113 | 0.000751 |

Only prompts where both outputs completed: -1.81 points [-2.93, -0.70] (2150 prompts).

## 3. Speed (exclusive window)

- Run: 2026-11-20 14:02:43 IST to 2026-11-20 16:31:49 IST (2.49 h), NVIDIA GeForce RTX 3090, host friday. DFlash arms: strict, hook-strict, delta-4, d5g8k0-strict, d5g8k0-delta4. Passes: 3 (ar: 0). Limit: None.
- Calls: 2880 of 2880. Contaminated calls: 0 (0 prompts). Prompts used: 160 of 160.
- hook-strict identity: 576 of 576 calls equal strict.
- d5g8k0-delta4 and the other rule arms run through the admission hook (hook-strict = the hook with the strict config). A ratio against strict includes the hook overhead; hook-strict / strict measures it.
- Throughput = output tokens / wall time. When the answers get longer, the throughput can go up while each prompt takes more time; read the wall-time and length ratios next to it.
- This run has no ar arm (ar passes 0): all ratios are between DFlash arms.
- Method: per prompt, the median over passes; ratio of sums; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0).

| Comparison | Throughput [95 % CI] | Wall time [95 % CI] | Length | Tokens/round [95 % CI] | Prompts |
|---|---|---|---:|---|---:|
| d5g8k0-delta4 / delta-4 | x1.080 [1.027, 1.142] | x0.922 [0.872, 0.979] | x0.997 [0.928, 1.074] | x1.082 [1.029, 1.144] | 160 |
| d5g8k0-delta4 / strict | x1.185 [1.129, 1.245] | x0.861 [0.813, 0.916] | x1.021 [0.943, 1.111] | x1.193 [1.138, 1.253] | 160 |
| d5g8k0-strict / strict | x1.108 [1.044, 1.180] | x0.969 [0.919, 1.028] | x1.073 [0.984, 1.179] | x1.113 [1.049, 1.185] | 160 |
| d5g8k0-delta4 / d5g8k0-strict | x1.070 [1.005, 1.136] | x0.889 [0.842, 0.941] | x0.951 [0.865, 1.047] | x1.072 [1.008, 1.139] | 160 |
| delta-4 / strict | x1.097 [1.064, 1.133] | x0.934 [0.886, 0.988] | x1.024 [0.961, 1.099] | x1.102 [1.069, 1.138] | 160 |
| d5g8k0-strict / hook-strict | x1.112 [1.048, 1.185] | x0.965 [0.915, 1.024] | x1.073 [0.984, 1.179] | x1.113 [1.049, 1.185] | 160 |
| hook-strict / strict | x0.996 [0.995, 0.997] | x1.004 [1.003, 1.005] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | 160 |

Throughput ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| d5g8k0-delta4 / delta-4 | x1.038 [0.967, 1.095] | x0.978 [0.923, 1.037] | x0.992 [0.963, 1.026] | x1.003 [0.971, 1.039] | x1.178 [1.038, 1.376] |
| d5g8k0-delta4 / strict | x1.110 [1.063, 1.161] | x1.132 [1.075, 1.195] | x1.099 [1.058, 1.152] | x1.145 [1.096, 1.197] | x1.246 [1.095, 1.446] |
| d5g8k0-strict / strict | x1.038 [1.003, 1.072] | x0.993 [0.936, 1.056] | x1.052 [0.959, 1.175] | x1.154 [1.000, 1.381] | x1.249 [1.075, 1.475] |
| d5g8k0-delta4 / d5g8k0-strict | x1.070 [1.026, 1.117] | x1.139 [1.063, 1.219] | x1.045 [0.946, 1.137] | x0.993 [0.842, 1.133] | x0.998 [0.847, 1.192] |
| delta-4 / strict | x1.070 [1.015, 1.140] | x1.157 [1.105, 1.212] | x1.107 [1.065, 1.158] | x1.142 [1.093, 1.190] | x1.058 [1.018, 1.097] |
| d5g8k0-strict / hook-strict | x1.041 [1.006, 1.075] | x0.997 [0.940, 1.059] | x1.055 [0.961, 1.180] | x1.159 [1.003, 1.391] | x1.255 [1.081, 1.483] |
| hook-strict / strict | x0.997 [0.995, 1.000] | x0.996 [0.993, 0.999] | x0.997 [0.994, 0.999] | x0.996 [0.992, 0.999] | x0.995 [0.994, 0.997] |

Wall time ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| d5g8k0-delta4 / delta-4 | x0.848 [0.645, 1.070] | x1.066 [0.960, 1.199] | x0.991 [0.883, 1.097] | x0.989 [0.900, 1.095] | x0.847 [0.789, 0.916] |
| d5g8k0-delta4 / strict | x0.888 [0.835, 0.943] | x0.961 [0.843, 1.125] | x0.867 [0.722, 1.006] | x0.845 [0.754, 0.956] | x0.812 [0.747, 0.889] |
| d5g8k0-strict / strict | x0.952 [0.884, 1.018] | x0.993 [0.824, 1.213] | x1.003 [0.882, 1.156] | x0.989 [0.911, 1.064] | x0.948 [0.899, 1.013] |
| d5g8k0-delta4 / d5g8k0-strict | x0.932 [0.880, 0.990] | x0.968 [0.838, 1.137] | x0.865 [0.731, 0.992] | x0.855 [0.761, 0.956] | x0.857 [0.787, 0.933] |
| delta-4 / strict | x1.047 [0.850, 1.349] | x0.902 [0.762, 1.077] | x0.876 [0.803, 0.944] | x0.855 [0.787, 0.929] | x0.959 [0.916, 1.012] |
| d5g8k0-strict / hook-strict | x0.949 [0.882, 1.015] | x0.989 [0.821, 1.208] | x0.999 [0.878, 1.153] | x0.985 [0.908, 1.060] | x0.943 [0.896, 1.008] |
| hook-strict / strict | x1.003 [1.000, 1.005] | x1.004 [1.001, 1.007] | x1.003 [1.001, 1.006] | x1.004 [1.001, 1.008] | x1.005 [1.003, 1.006] |

Output length ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| d5g8k0-delta4 / delta-4 | x0.880 [0.697, 1.050] | x1.042 [0.926, 1.198] | x0.983 [0.888, 1.075] | x0.992 [0.922, 1.079] | x0.998 [0.853, 1.189] |
| d5g8k0-delta4 / strict | x0.986 [0.934, 1.041] | x1.088 [0.943, 1.283] | x0.953 [0.791, 1.096] | x0.968 [0.894, 1.062] | x1.012 [0.851, 1.241] |
| d5g8k0-strict / strict | x0.988 [0.935, 1.040] | x0.986 [0.842, 1.162] | x1.055 [0.865, 1.352] | x1.141 [0.963, 1.399] | x1.184 [0.998, 1.446] |
| d5g8k0-delta4 / d5g8k0-strict | x0.998 [0.962, 1.036] | x1.103 [0.965, 1.292] | x0.904 [0.707, 1.090] | x0.848 [0.667, 1.028] | x0.855 [0.696, 1.083] |
| delta-4 / strict | x1.121 [0.953, 1.376] | x1.044 [0.885, 1.253] | x0.970 [0.881, 1.045] | x0.976 [0.918, 1.046] | x1.014 [0.973, 1.063] |
| d5g8k0-strict / hook-strict | x0.988 [0.935, 1.040] | x0.986 [0.842, 1.162] | x1.055 [0.865, 1.352] | x1.141 [0.963, 1.399] | x1.184 [0.998, 1.446] |
| hook-strict / strict | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] |

| Arm | tok/s | tokens/round | ms/round | tokens | seconds | admissions / 100 tokens |
|---|---:|---:|---:|---:|---:|---:|
| strict | 147.7 | 5.221 | 35.3 | 92,213 | 624.2 | - |
| hook-strict | 147.1 | 5.221 | 35.5 | 92,213 | 626.9 | 0.00 |
| delta-4 | 162.0 | 5.755 | 35.5 | 94,430 | 582.9 | 2.33 |
| d5g8k0-strict | 163.6 | 5.809 | 35.5 | 98,955 | 604.9 | 0.00 |
| d5g8k0-delta4 | 175.0 | 6.227 | 35.6 | 94,111 | 537.7 | 2.34 |

Speed outputs against the full-set outputs of the same prompts (first turn, first min(len) tokens): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; hook-strict/gsm8k 96/96; hook-strict/math500 96/96; hook-strict/humaneval 96/96; hook-strict/mbpp 96/96; delta-4/gsm8k 96/96; delta-4/math500 96/96; delta-4/humaneval 96/96; delta-4/mbpp 96/96; d5g8k0-strict/gsm8k 96/96; d5g8k0-strict/math500 96/96; d5g8k0-strict/humaneval 96/96; d5g8k0-strict/mbpp 96/96; d5g8k0-delta4/gsm8k 96/96; d5g8k0-delta4/math500 96/96; d5g8k0-delta4/humaneval 96/96; d5g8k0-delta4/mbpp 96/96.

## 4. Checks

- Adapter merge check (2026-11-20 12:47:22 IST): GOOD. 14 LoRA modules, 7,340,032 LoRA parameters, layers [34, 35], 14 of 398 weights changed, min cosine to B @ A x scale 0.9995, mean relative change 1.081e-01, sha256 `e9201eb985b5...`.
- Baseline reuse: the delta-4-k1-m2-ledger arm is the 28 Oct 3090 run (`/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`). The chain smoke ran the pinned target again on 8 prompts: 8 outputs are identical to the 28 Oct outputs.
- Extra full-set arms (reused, not run again): d5g8k0-strict (`/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090-fullset`).
- 13 Nov lossless check (`/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`): 2240 of 2240 outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; strict accuracy then 85.18 %.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090-fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090/d5g8k0-relax-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090-speed`
- adapter_check: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090/adapter-check.json`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090-fullset-smoke`
- extra arm d5g8k0-strict: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090-fullset/d5g8k0-strict`
- earlier: `/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`
