# Finetuned target on the RTX 3090: grl-delta4 against delta-4-k1-m2-ledger (rule delta-4-k1-m2-ledger)

Written 2026-12-02 05:16:17 IST by `scripts/target_eval_3090_report.py`.

Adapter: `/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/main-praj`. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule of grl-delta4: delta-4-k1-m2-ledger (relaxed, not lossless: at the first mismatch of a block, the draft token is accepted although it is not the target argmax when the target log-probability gap is at most 4 nats, at least 1 later draft token matches the target, fewer than 2 such tokens are in the block, and the per-request budget (2 + 2.8 per 100 tokens) has room). Base arm: delta-4-k1-m2-ledger (pinned target, 28 Oct 3090 full sets).

Question: Same relaxed rule (delta-4-k1-m2-ledger), finetuned target (grl-delta4) against the original target (delta-4-k1-m2-ledger): does the finetuned target accept more draft tokens per round, is it faster, and does accuracy drop?

## Headline

- **Accuracy +0.45 points** [-0.62, +1.52] for grl-delta4 against delta-4-k1-m2-ledger: 84.78 % against 84.33 % on the same 2240 paired prompts; 81 pass only with grl-delta4, 71 only with delta-4-k1-m2-ledger, McNemar p = 0.466.
- **Tokens per round x1.014** [1.006, 1.023]: grl-delta4 7.775 against delta-4-k1-m2-ledger 7.665 accepted tokens per verifier round, full sets, 2240 paired prompts. Clear acceptance up.
- **Verifier rounds x0.975** [0.960, 0.990] = answer length x0.989 (committed tokens) x acceptance x0.986 (1 / tokens-per-round ratio). Output length ratio x0.989 [0.972, 1.005].
- Length-matched prompts (both completed, length within 10 %, 1395 prompts): tokens per round x1.006 [1.000, 1.012], rounds x0.991 [0.984, 0.997].
- Identical outputs: 90 of 2240 prompts. On these prompts (same text, so length cannot change) tokens per round x1.000 [1.000, 1.000].
- **grl-delta4 / strict** (the full stack against the lossless baseline): accuracy **-0.40 points** [-1.52, +0.71] (McNemar p = 0.529, 2240 prompts); tokens per round x1.148 [1.138, 1.158]; rounds x0.845 [0.832, 0.859]; length x0.970 [0.953, 0.987].
- **grl-delta4 / grl-strict** (what the relaxed rule adds on the finetuned target): accuracy **-0.58 points** [-1.65, +0.49] (McNemar p = 0.326, 2240 prompts); tokens per round x1.114 [1.104, 1.125]; rounds x0.881 [0.868, 0.894]; length x0.982 [0.963, 1.000].
- **grl-strict / strict** (the finetuned target with the strict rule, 30 Nov): accuracy **+0.18 points** [-0.89, +1.21] (McNemar p = 0.8, 2240 prompts); tokens per round x1.030 [1.021, 1.039]; rounds x0.959 [0.946, 0.973]; length x0.988 [0.973, 1.004].
- **delta-4-k1-m2-ledger / strict** (what the relaxed rule adds on the original target): accuracy **-0.85 points** [-1.96, +0.31] (McNemar p = 0.166, 2240 prompts); tokens per round x1.132 [1.123, 1.141]; rounds x0.867 [0.852, 0.881]; length x0.981 [0.964, 0.997].
- **Drafter-only tokens 2.19 % of output tokens** for grl-delta4 against 2.22 % for delta-4-k1-m2-ledger (ratio x0.986 [0.970, 1.002], 2240 paired prompts). A drafter-only token is a draft token that the rule accepts although it is not the first choice of the target.
- **Throughput x1.057** [1.011, 1.102] for grl-delta4 / delta-4; wall time x0.913 [0.859, 0.970] (below 1 = less time); output length x0.965 [0.897, 1.034]; 160 uncontaminated prompts, passes: 3, status FINAL.
- **Throughput x1.159** [1.111, 1.209] for grl-delta4 / strict; wall time x0.853 [0.812, 0.899] (below 1 = less time); output length x0.989 [0.924, 1.059]; 160 uncontaminated prompts, passes: 3, status FINAL.
- **Throughput x1.039** [1.004, 1.075] for grl-strict / strict; wall time x0.937 [0.893, 0.988] (below 1 = less time); output length x0.973 [0.916, 1.039]; 160 uncontaminated prompts, passes: 3, status FINAL.
- Earlier on this GPU (13 Nov, pinned target, `final-report.json`): delta-4 / strict throughput x1.097 [1.065, 1.134], accuracy -0.85 points [-1.96, +0.31] (the 28 Oct 3-pass run gave x1.098); AUF drafter + delta-4 / strict throughput x1.163 [1.126, 1.200], accuracy -0.22 points [-1.38, +0.94].

## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)

Ratios are grl-delta4 over delta-4-k1-m2-ledger, ratio of sums over paired prompts; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor (1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per round. The subsets remove the length effect step by step; on identical outputs the text is the same, so only the agreement of target and drafter changes.

| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| all paired prompts | 2240 | x1.014 [1.006, 1.023] | x0.975 [0.960, 0.990] | x0.989 [0.972, 1.005] | x0.989 | x0.986 |
| both outputs completed (no cap hit) | 2159 | x1.010 [1.003, 1.016] | x0.982 [0.968, 0.996] | x0.992 [0.980, 1.003] | x0.992 | x0.990 |
| both completed, length within 10 % | 1395 | x1.006 [1.000, 1.012] | x0.991 [0.984, 0.997] | x0.996 [0.993, 0.999] | x0.996 | x0.994 |
| identical outputs | 90 | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 | x1.000 |

All paired prompts, per set:

| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| gsm8k | 1319 | x1.022 [1.013, 1.032] | x0.962 [0.941, 0.982] | x0.983 [0.965, 1.001] | x0.983 | x0.978 |
| math500 | 500 | x1.014 [0.997, 1.030] | x0.974 [0.945, 1.004] | x0.987 [0.956, 1.019] | x0.987 | x0.987 |
| humaneval | 164 | x0.996 [0.976, 1.016] | x0.995 [0.964, 1.028] | x0.992 [0.967, 1.017] | x0.992 | x1.004 |
| mbpp | 257 | x1.000 [0.964, 1.036] | x1.023 [0.984, 1.061] | x1.023 [0.961, 1.080] | x1.024 | x1.000 |
| pooled | 2240 | x1.014 [1.006, 1.023] | x0.975 [0.960, 0.990] | x0.989 [0.972, 1.005] | x0.989 | x0.986 |

Output length per arm (all prompts of each arm):

| Arm | gsm8k mean tokens (cap hits) | math500 mean tokens (cap hits) | humaneval mean tokens (cap hits) | mbpp mean tokens (cap hits) | pooled mean tokens (cap hits) |
|---|---:|---:|---:|---:|---:|
| strict | 302.5 (2) | 790.8 (62) | 439.2 (0) | 336.4 (3) | 425.4 (67) |
| delta-4-k1-m2-ledger | 297.9 (1) | 786.0 (58) | 419.0 (0) | 311.6 (1) | 417.3 (60) |
| grl-strict | 300.3 (4) | 783.5 (61) | 419.1 (1) | 330.9 (3) | 420.4 (69) |
| grl-delta4 | 292.9 (1) | 775.8 (55) | 415.4 (0) | 318.9 (1) | 412.6 (57) |

Identical outputs per set: gsm8k 60/1319, math500 14/500, humaneval 2/164, mbpp 14/257, pooled 90/2240.

## 1b. Other comparisons (full sets, cap 2048)

X / Y: accuracy change in points (X - Y; paired; 95 % CI = paired bootstrap; p = exact McNemar); tokens per round, rounds and length are ratios of sums (X over Y) with the paired bootstrap of section 1.

| Comparison | Prompts | Accuracy change [95 % CI] | McNemar p | Tokens/round [95 % CI] | Rounds [95 % CI] | Length [95 % CI] | Identical outputs |
|---|---:|---|---:|---|---|---|---:|
| grl-delta4 / strict | 2240 | -0.40 [-1.52, +0.71] | 0.529 | x1.148 [1.138, 1.158] | x0.845 [0.832, 0.859] | x0.970 [0.953, 0.987] | 1/2240 |
| grl-delta4 / grl-strict | 2240 | -0.58 [-1.65, +0.49] | 0.326 | x1.114 [1.104, 1.125] | x0.881 [0.868, 0.894] | x0.982 [0.963, 1.000] | 6/2240 |
| grl-strict / strict | 2240 | +0.18 [-0.89, +1.21] | 0.8 | x1.030 [1.021, 1.039] | x0.959 [0.946, 0.973] | x0.988 [0.973, 1.004] | 37/2240 |
| delta-4-k1-m2-ledger / strict | 2240 | -0.85 [-1.96, +0.31] | 0.166 | x1.132 [1.123, 1.141] | x0.867 [0.852, 0.881] | x0.981 [0.964, 0.997] | 7/2240 |

Accuracy change per set (points [95 % CI], McNemar p):

| Comparison | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---|---|---|---|---|
| grl-delta4 / strict | -0.15 [-1.29, +0.99], p 0.894 | +0.20 [-3.00, +3.40], p 1 | -4.88 [-10.37, +0.00], p 0.115 | +0.00 [-3.50, +3.50], p 1 | -0.40 [-1.52, +0.71], p 0.529 |
| grl-delta4 / grl-strict | -0.30 [-1.44, +0.91], p 0.704 | -0.80 [-3.60, +2.00], p 0.678 | -1.83 [-6.10, +2.44], p 0.581 | -0.78 [-4.28, +2.72], p 0.832 | -0.58 [-1.65, +0.49], p 0.326 |
| grl-strict / strict | +0.15 [-1.06, +1.36], p 0.899 | +1.00 [-1.60, +3.60], p 0.542 | -3.05 [-7.93, +1.83], p 0.332 | +0.78 [-2.33, +3.89], p 0.815 | +0.18 [-0.89, +1.21], p 0.8 |
| delta-4-k1-m2-ledger / strict | -0.99 [-2.27, +0.30], p 0.165 | +0.00 [-3.00, +3.00], p 1 | -3.05 [-7.93, +1.83], p 0.332 | -0.39 [-3.89, +3.11], p 1 | -0.85 [-1.96, +0.31], p 0.166 |

Tokens per round per set (ratio [95 % CI]); length-matched = both completed, length within 10 %:

| Comparison | gsm8k | math500 | humaneval | mbpp | pooled | length-matched pooled |
|---|---|---|---|---|---|---|
| grl-delta4 / strict | x1.145 [1.135, 1.156] | x1.161 [1.143, 1.180] | x1.144 [1.117, 1.172] | x1.106 [1.061, 1.152] | x1.148 [1.138, 1.158] | x1.138 [1.130, 1.145] (1185) |
| grl-delta4 / grl-strict | x1.115 [1.103, 1.126] | x1.117 [1.096, 1.138] | x1.120 [1.091, 1.149] | x1.089 [1.041, 1.138] | x1.114 [1.104, 1.125] | x1.122 [1.114, 1.130] (1264) |
| grl-strict / strict | x1.027 [1.017, 1.038] | x1.040 [1.024, 1.057] | x1.021 [0.997, 1.047] | x1.015 [0.979, 1.058] | x1.030 [1.021, 1.039] | x1.014 [1.009, 1.019] (1455) |
| delta-4-k1-m2-ledger / strict | x1.120 [1.109, 1.131] | x1.145 [1.129, 1.161] | x1.148 [1.122, 1.175] | x1.105 [1.062, 1.151] | x1.132 [1.123, 1.141] | x1.128 [1.121, 1.136] (1268) |

## 1c. Drafter-only tokens (admission share, full sets)

A drafter-only token is a draft token that the relaxed rule accepts although it is not the target argmax (one admission = one such token; `admission.admissions` of each record). Share = drafter-only tokens / output tokens, ratio of sums over all prompts of the arm. The strict rule has no admissions.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled | per 100 committed tokens (pooled) |
|---|---:|---:|---:|---:|---:|---:|
| strict | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 |
| delta-4-k1-m2-ledger | 2.35 % | 2.04 % | 2.19 % | 2.49 % | 2.22 % | 2.22 |
| grl-strict | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 |
| grl-delta4 | 2.33 % | 1.99 % | 2.17 % | 2.48 % | 2.19 % | 2.18 |

Paired prompts (same input), share of X over share of Y; 95 % CI = paired bootstrap over prompts, stratified by set:

| X / Y | Prompts | Share X | Share Y | Ratio [95 % CI] |
|---|---:|---:|---:|---|
| grl-delta4 / delta-4-k1-m2-ledger | 2240 | 2.19 % | 2.22 % | x0.986 [0.970, 1.002] |
| grl-delta4 / strict | 2240 | 2.19 % | 0.00 % | - (Y has no admission) |
| grl-delta4 / grl-strict | 2240 | 2.19 % | 0.00 % | - (Y has no admission) |
| delta-4-k1-m2-ledger / strict | 2240 | 2.22 % | 0.00 % | - (Y has no admission) |

## 2. Accuracy (full sets, 2240 prompts, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), written 2026-12-02 05:16 IST. Grader errors: 0. Prompts: strict 2240, delta-4-k1-m2-ledger 2240, grl-strict 2240, grl-delta4 2240.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| delta-4-k1-m2-ledger | 91.05 % (1201/1319) | 78.80 % (394/500) | 82.32 % (135/164) | 61.87 % (159/257) | 84.33 % (1889/2240) |
| grl-strict | 92.19 % (1216/1319) | 79.80 % (399/500) | 82.32 % (135/164) | 63.04 % (162/257) | 85.36 % (1912/2240) |
| grl-delta4 | 91.89 % (1212/1319) | 79.00 % (395/500) | 80.49 % (132/164) | 62.26 % (160/257) | 84.78 % (1899/2240) |

grl-delta4 - delta-4-k1-m2-ledger in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Set | Prompts | Change [95 % CI] | Pass only grl-delta4 | Pass only delta-4-k1-m2-ledger | McNemar p |
|---|---:|---|---:|---:|---:|
| gsm8k | 1319 | +0.83 [-0.30, +1.97] | 34 | 23 | 0.185 |
| math500 | 500 | +0.20 [-2.80, +3.20] | 32 | 31 | 1 |
| humaneval | 164 | -1.83 [-6.10, +2.44] | 5 | 8 | 0.581 |
| mbpp | 257 | +0.39 [-3.11, +3.89] | 10 | 9 | 1 |
| pooled | 2240 | +0.45 [-0.62, +1.52] | 81 | 71 | 0.466 |

Only prompts where both outputs completed: +0.23 points [-0.74, +1.25] (2159 prompts).

## 3. Speed (exclusive window)

- Run: 2026-12-02 02:47:49 IST to 2026-12-02 05:15:51 IST (2.47 h), NVIDIA GeForce RTX 3090, host friday. DFlash arms: strict, hook-strict, delta-4, grl-strict, grl-delta4. Passes: 3 (ar: 0). Limit: None.
- Calls: 2880 of 2880. Contaminated calls: 0 (0 prompts). Prompts used: 160 of 160.
- hook-strict identity: 576 of 576 calls equal strict.
- grl-delta4 and the other rule arms run through the admission hook (hook-strict = the hook with the strict config). A ratio against strict includes the hook overhead; hook-strict / strict measures it.
- Throughput = output tokens / wall time. When the answers get longer, the throughput can go up while each prompt takes more time; read the wall-time and length ratios next to it.
- This run has no ar arm (ar passes 0): all ratios are between DFlash arms.
- Method: per prompt, the median over passes; ratio of sums; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0).

| Comparison | Throughput [95 % CI] | Wall time [95 % CI] | Length | Tokens/round [95 % CI] | Prompts |
|---|---|---|---:|---|---:|
| grl-delta4 / delta-4 | x1.057 [1.011, 1.102] | x0.913 [0.859, 0.970] | x0.965 [0.897, 1.034] | x1.058 [1.012, 1.103] | 160 |
| grl-delta4 / strict | x1.159 [1.111, 1.209] | x0.853 [0.812, 0.899] | x0.989 [0.924, 1.059] | x1.166 [1.118, 1.217] | 160 |
| grl-strict / strict | x1.039 [1.004, 1.075] | x0.937 [0.893, 0.988] | x0.973 [0.916, 1.039] | x1.043 [1.009, 1.080] | 160 |
| grl-delta4 / grl-strict | x1.115 [1.084, 1.152] | x0.911 [0.876, 0.944] | x1.016 [0.961, 1.071] | x1.117 [1.085, 1.154] | 160 |
| delta-4 / strict | x1.096 [1.063, 1.132] | x0.934 [0.887, 0.988] | x1.024 [0.961, 1.099] | x1.102 [1.069, 1.138] | 160 |
| grl-strict / hook-strict | x1.044 [1.010, 1.081] | x0.932 [0.888, 0.982] | x0.973 [0.916, 1.039] | x1.043 [1.009, 1.080] | 160 |
| hook-strict / strict | x0.995 [0.993, 0.996] | x1.005 [1.004, 1.007] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | 160 |

Throughput ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| grl-delta4 / delta-4 | x1.053 [0.986, 1.118] | x0.967 [0.917, 1.024] | x1.006 [0.972, 1.040] | x1.116 [0.987, 1.299] | x1.102 [1.006, 1.180] |
| grl-delta4 / strict | x1.126 [1.086, 1.167] | x1.116 [1.073, 1.158] | x1.112 [1.061, 1.164] | x1.277 [1.109, 1.515] | x1.165 [1.048, 1.263] |
| grl-strict / strict | x0.973 [0.949, 0.996] | x1.010 [0.971, 1.048] | x1.027 [0.992, 1.066] | x1.022 [0.973, 1.067] | x1.050 [0.960, 1.122] |
| grl-delta4 / grl-strict | x1.157 [1.117, 1.199] | x1.105 [1.056, 1.162] | x1.083 [1.035, 1.132] | x1.250 [1.099, 1.446] | x1.110 [1.059, 1.161] |
| delta-4 / strict | x1.070 [1.015, 1.139] | x1.154 [1.102, 1.209] | x1.105 [1.062, 1.157] | x1.144 [1.096, 1.191] | x1.058 [1.019, 1.097] |
| grl-strict / hook-strict | x0.978 [0.954, 1.001] | x1.019 [0.981, 1.056] | x1.029 [0.993, 1.069] | x1.027 [0.979, 1.073] | x1.055 [0.965, 1.128] |
| hook-strict / strict | x0.995 [0.992, 0.998] | x0.991 [0.987, 0.995] | x0.998 [0.994, 1.002] | x0.994 [0.991, 0.998] | x0.995 [0.992, 0.998] |

Wall time ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| grl-delta4 / delta-4 | x0.795 [0.593, 0.996] | x1.007 [0.883, 1.132] | x0.936 [0.889, 0.988] | x1.022 [0.934, 1.120] | x0.872 [0.808, 0.950] |
| grl-delta4 / strict | x0.832 [0.775, 0.899] | x0.911 [0.795, 1.066] | x0.821 [0.763, 0.886] | x0.872 [0.798, 0.944] | x0.836 [0.776, 0.903] |
| grl-strict / strict | x0.978 [0.907, 1.046] | x1.038 [0.900, 1.211] | x0.866 [0.743, 0.965] | x0.950 [0.875, 1.038] | x0.900 [0.848, 0.959] |
| grl-delta4 / grl-strict | x0.851 [0.801, 0.905] | x0.877 [0.786, 0.954] | x0.948 [0.877, 1.052] | x0.917 [0.827, 1.023] | x0.929 [0.882, 0.986] |
| delta-4 / strict | x1.048 [0.851, 1.349] | x0.905 [0.764, 1.080] | x0.877 [0.807, 0.945] | x0.853 [0.785, 0.929] | x0.959 [0.917, 1.010] |
| grl-strict / hook-strict | x0.973 [0.904, 1.040] | x1.029 [0.893, 1.200] | x0.864 [0.740, 0.963] | x0.945 [0.870, 1.032] | x0.895 [0.844, 0.954] |
| hook-strict / strict | x1.005 [1.002, 1.008] | x1.009 [1.005, 1.013] | x1.002 [0.998, 1.006] | x1.006 [1.002, 1.009] | x1.005 [1.002, 1.008] |

Output length ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| grl-delta4 / delta-4 | x0.837 [0.658, 0.998] | x0.973 [0.838, 1.096] | x0.942 [0.909, 0.977] | x1.141 [0.959, 1.423] | x0.961 [0.843, 1.076] |
| grl-delta4 / strict | x0.938 [0.883, 0.997] | x1.016 [0.892, 1.173] | x0.913 [0.826, 0.992] | x1.113 [0.943, 1.373] | x0.974 [0.849, 1.096] |
| grl-strict / strict | x0.952 [0.886, 1.013] | x1.048 [0.920, 1.221] | x0.889 [0.758, 0.994] | x0.971 [0.916, 1.034] | x0.944 [0.844, 1.026] |
| grl-delta4 / grl-strict | x0.985 [0.943, 1.033] | x0.969 [0.860, 1.056] | x1.028 [0.964, 1.108] | x1.146 [0.952, 1.451] | x1.032 [0.947, 1.124] |
| delta-4 / strict | x1.121 [0.953, 1.376] | x1.044 [0.885, 1.253] | x0.970 [0.881, 1.045] | x0.976 [0.918, 1.046] | x1.014 [0.973, 1.063] |
| grl-strict / hook-strict | x0.952 [0.886, 1.013] | x1.048 [0.920, 1.221] | x0.889 [0.758, 0.994] | x0.971 [0.916, 1.034] | x0.944 [0.844, 1.026] |
| hook-strict / strict | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] |

| Arm | tok/s | tokens/round | ms/round | tokens | seconds | admissions / 100 tokens |
|---|---:|---:|---:|---:|---:|---:|
| strict | 147.5 | 5.221 | 35.4 | 92,213 | 625.4 | - |
| hook-strict | 146.7 | 5.221 | 35.6 | 92,213 | 628.8 | 0.00 |
| delta-4 | 161.6 | 5.755 | 35.6 | 94,430 | 584.3 | 2.33 |
| grl-strict | 153.2 | 5.449 | 35.6 | 89,765 | 586.1 | 0.00 |
| grl-delta4 | 170.8 | 6.086 | 35.6 | 91,169 | 533.6 | 2.24 |

Speed outputs against the full-set outputs of the same prompts (first turn, first min(len) tokens): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; hook-strict/gsm8k 96/96; hook-strict/math500 96/96; hook-strict/humaneval 96/96; hook-strict/mbpp 96/96; delta-4/gsm8k 96/96; delta-4/math500 96/96; delta-4/humaneval 96/96; delta-4/mbpp 96/96; grl-strict/gsm8k 96/96; grl-strict/math500 96/96; grl-strict/humaneval 96/96; grl-strict/mbpp 96/96; grl-delta4/gsm8k 96/96; grl-delta4/math500 96/96; grl-delta4/humaneval 96/96; grl-delta4/mbpp 96/96.

## 4. Checks

- Adapter merge check (2026-12-02 01:28:22 IST): GOOD. 14 LoRA modules, 7,340,032 LoRA parameters, layers [34, 35], 14 of 398 weights changed, min cosine to B @ A x scale 0.9995, mean relative change 1.076e-01, sha256 `6467c6b147f3...`.
- Baseline reuse: the delta-4-k1-m2-ledger arm is the 28 Oct 3090 run (`/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`). The chain smoke ran the pinned target again on 8 prompts: 8 outputs are identical to the 28 Oct outputs.
- Extra full-set arms (reused, not run again): grl-strict (`/home/vipen/Documents/viplol/target-drift/results/grl-3090-fullset`).
- 13 Nov lossless check (`/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`): 2240 of 2240 outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; strict accuracy then 85.18 %.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-relax-3090-fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/grl-relax-3090/grl-relax-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-relax-3090-speed`
- adapter_check: `/home/vipen/Documents/viplol/target-drift/results/grl-relax-3090/adapter-check.json`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-relax-3090-fullset-smoke`
- extra arm grl-strict: `/home/vipen/Documents/viplol/target-drift/results/grl-3090-fullset/grl-strict`
- earlier: `/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`
