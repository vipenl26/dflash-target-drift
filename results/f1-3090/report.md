# Finetuned target on the RTX 3090: f1-delta4 against delta-4-k1-m2-ledger (rule delta-4-k1-m2-ledger)

Written 2026-11-20 22:20:15 IST by `scripts/target_eval_3090_report.py`.

Target: full finetune checkpoint `/home/vipen/Documents/viplol/models/target-drift/overnight-1029/F1-oldfull` (all weights of the checkpoint; no adapter). Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule of f1-delta4: delta-4-k1-m2-ledger (relaxed, not lossless: at the first mismatch of a block, the draft token is accepted although it is not the target argmax when the target log-probability gap is at most 4 nats, at least 1 later draft token matches the target, fewer than 2 such tokens are in the block, and the per-request budget (2 + 2.8 per 100 tokens) has room). Base arm: delta-4-k1-m2-ledger (pinned target, 28 Oct 3090 full sets).

Question: F1-oldfull is a full finetune of the target (all weights; no adapter). With each rule (strict and delta-4-k1-m2-ledger), the finetuned target against the original target: does it accept more draft tokens per round, is it faster, and does accuracy drop?

## Headline

### f1-delta4 / delta-4-k1-m2-ledger: finetuned target against the original target, both with the relaxed rule delta-4-k1-m2-ledger

- **Accuracy -4.51 points** [-5.98, -3.08] for f1-delta4 against delta-4-k1-m2-ledger: 79.82 % against 84.33 % on the same 2240 paired prompts; 88 pass only with f1-delta4, 189 only with delta-4-k1-m2-ledger, McNemar p = 1.24e-09.
  - Accuracy per set: gsm8k -4.78 [-6.52, -3.11] (p 3.32e-08, 1319 prompts); math500 -3.80 [-7.20, -0.40] (p 0.037, 500 prompts); humaneval -7.93 [-14.02, -1.83] (p 0.0241, 164 prompts); mbpp -2.33 [-7.39, +2.72] (p 0.441, 257 prompts).
- **Tokens per round x1.021** [1.011, 1.031]: f1-delta4 7.825 against delta-4-k1-m2-ledger 7.665 accepted tokens per verifier round, full sets, 2240 paired prompts. Clear acceptance up.
- **Verifier rounds x0.938** [0.922, 0.954] = answer length x0.958 (committed tokens) x acceptance x0.980 (1 / tokens-per-round ratio). Output length ratio x0.958 [0.939, 0.976].
- Length-matched prompts (both completed, length within 10 %, 1004 prompts): tokens per round x1.016 [1.007, 1.024], rounds x0.978 [0.969, 0.986].
- Identical outputs: 1 of 2240 prompts. On these prompts (same text, so length cannot change) tokens per round x1.000 [1.000, 1.000].
- **Drafter-only tokens 2.21 % of output tokens** for f1-delta4 against 2.22 % for delta-4-k1-m2-ledger (ratio x0.996 [0.978, 1.014], 2240 paired prompts). A drafter-only token is a draft token that the rule accepts although it is not the first choice of the target.

### f1-strict / strict: finetuned target against the original target, both with the strict rule

- **Accuracy -3.35 points** [-4.78, -1.92] for f1-strict against strict: 81.83 % against 85.18 % on the same 2240 paired prompts; 95 pass only with f1-strict, 170 only with strict, McNemar p = 4.77e-06.
  - Accuracy per set: gsm8k -3.11 [-4.70, -1.52] (p 0.000125, 1319 prompts); math500 -2.20 [-5.60, +1.00] (p 0.228, 500 prompts); humaneval -14.02 [-20.73, -7.32] (p 0.000191, 164 prompts); mbpp +0.00 [-5.45, +5.45] (p 1, 257 prompts).
- **Tokens per round x1.034** [1.024, 1.044]: f1-strict 7.001 against strict 6.773 accepted tokens per verifier round, 2240 paired prompts. Clear acceptance up.
- **Verifier rounds x0.900** [0.885, 0.916] = answer length x0.931 (committed tokens) x acceptance x0.967 (1 / tokens-per-round ratio). Output length ratio x0.931 [0.912, 0.949].
- Length-matched prompts (both completed, length within 10 %, 1000 prompts): tokens per round x1.031 [1.022, 1.040], rounds x0.959 [0.951, 0.968].
- Identical outputs: 0 of 2240 prompts.

### Other comparisons

- **f1-delta4 / strict** (the full stack against the lossless baseline): accuracy **-5.36 points** [-6.88, -3.84] (McNemar p = 3.31e-12, 2240 prompts); tokens per round x1.155 [1.145, 1.166]; rounds x0.813 [0.799, 0.828]; length x0.939 [0.921, 0.958].
- **f1-delta4 / f1-strict** (what the relaxed rule adds on the finetuned target): accuracy **-2.01 points** [-3.30, -0.71] (McNemar p = 0.00249, 2240 prompts); tokens per round x1.118 [1.107, 1.128]; rounds x0.903 [0.889, 0.918]; length x1.009 [0.989, 1.030].
- **delta-4-k1-m2-ledger / strict** (what the relaxed rule adds on the original target): accuracy **-0.85 points** [-1.96, +0.31] (McNemar p = 0.166, 2240 prompts); tokens per round x1.132 [1.123, 1.141]; rounds x0.867 [0.852, 0.881]; length x0.981 [0.964, 0.997].

### Speed (exclusive window, 3090)

- **Throughput x1.088** [1.038, 1.138] for f1-delta4 / delta-4; wall time x0.864 [0.809, 0.926] (below 1 = less time); output length x0.940 [0.869, 1.019]; 160 uncontaminated prompts, passes: 3, status FINAL.
- **Throughput x1.054** [1.010, 1.101] for f1-strict / strict; wall time x0.902 [0.848, 0.963] (below 1 = less time); output length x0.951 [0.885, 1.028]; 160 uncontaminated prompts, passes: 3, status FINAL.
- **Throughput x1.194** [1.147, 1.239] for f1-delta4 / strict; wall time x0.807 [0.756, 0.869] (below 1 = less time); output length x0.963 [0.893, 1.046]; 160 uncontaminated prompts, passes: 3, status FINAL.

### Reference results (earlier runs)

- Earlier on this GPU (13 Nov, pinned target, `final-report.json`): delta-4 / strict throughput x1.097 [1.065, 1.134], accuracy -0.85 points [-1.96, +0.31] (the 28 Oct 3-pass run gave x1.098); AUF drafter + delta-4 / strict throughput x1.163 [1.126, 1.200], accuracy -0.22 points [-1.38, +0.94].
- F1-oldfull with strict against the original target with strict, praj (96 GB GPU, 29 Oct; F1 training peak 61.75 GiB): accuracy **-4.15 points** [-5.58, -2.72] (1,827 against 1,920 of 2,240 pass); tokens per round x1.026 [1.016, 1.036], rounds x0.906 [0.891, 0.922], output length x0.930 [0.911, 0.948]: most of the round cut came from shorter answers. Another GPU and no speed run, so only the full-set numbers compare (docs/overnight-2026-10-29-report.md section 3.2).
- LoRA target (d5g8k0, layers 34-35) with strict against the original target with strict (3090, today): throughput **x1.107** [1.043, 1.180], wall time x0.970; accuracy **-1.34 points** [-2.41, -0.31] (McNemar p = 0.0184); tokens per round x1.035 [1.024, 1.046], rounds x0.973, length x1.006 (pair d5g8k0-strict / strict; `d5g8k0-3090/summary.json`, written 2026-11-20 05:58:02 IST).
- LoRA target with delta-4 against the original target with delta-4 (3090, today): throughput **x1.080** [1.027, 1.142], wall time x0.922 (speed pair d5g8k0-delta4 / delta-4); accuracy **-2.05 points** [-3.21, -0.89] (McNemar p = 0.000751); tokens per round x1.026 [1.016, 1.035], rounds x0.988, length x1.013 (pair d5g8k0-delta4 / delta-4-k1-m2-ledger; `d5g8k0-relax-3090/summary.json`, written 2026-11-20 16:32:10 IST).
- LoRA target with delta-4 against the original target with strict (3090, today): throughput **x1.185** [1.129, 1.245], wall time x0.861; accuracy **-2.90 points** [-4.15, -1.65] (McNemar p = 5.94e-06); tokens per round x1.161 [1.150, 1.172], rounds x0.857, length x0.994 (pair d5g8k0-delta4 / strict; `d5g8k0-relax-3090/summary.json`, written 2026-11-20 16:32:10 IST).

## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)

Ratios are f1-delta4 over delta-4-k1-m2-ledger, ratio of sums over paired prompts; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor (1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per round. The subsets remove the length effect step by step; on identical outputs the text is the same, so only the agreement of target and drafter changes.

| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| all paired prompts | 2240 | x1.021 [1.011, 1.031] | x0.938 [0.922, 0.954] | x0.958 [0.939, 0.976] | x0.958 | x0.980 |
| both outputs completed (no cap hit) | 2160 | x1.022 [1.015, 1.030] | x0.943 [0.928, 0.957] | x0.964 [0.951, 0.977] | x0.964 | x0.978 |
| both completed, length within 10 % | 1004 | x1.016 [1.007, 1.024] | x0.978 [0.969, 0.986] | x0.993 [0.989, 0.997] | x0.993 | x0.984 |
| identical outputs | 1 | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 | x1.000 |

All paired prompts, per set:

| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| gsm8k | 1319 | x1.049 [1.037, 1.063] | x0.945 [0.924, 0.967] | x0.992 [0.969, 1.015] | x0.992 | x0.953 |
| math500 | 500 | x0.999 [0.984, 1.015] | x0.902 [0.871, 0.933] | x0.902 [0.870, 0.932] | x0.902 | x1.001 |
| humaneval | 164 | x0.991 [0.964, 1.018] | x1.007 [0.960, 1.056] | x0.998 [0.959, 1.037] | x0.998 | x1.009 |
| mbpp | 257 | x1.049 [1.003, 1.099] | x0.983 [0.934, 1.033] | x1.031 [0.950, 1.119] | x1.032 | x0.953 |
| pooled | 2240 | x1.021 [1.011, 1.031] | x0.938 [0.922, 0.954] | x0.958 [0.939, 0.976] | x0.958 | x0.980 |

Output length per arm (all prompts of each arm):

| Arm | gsm8k mean tokens (cap hits) | math500 mean tokens (cap hits) | humaneval mean tokens (cap hits) | mbpp mean tokens (cap hits) | pooled mean tokens (cap hits) |
|---|---:|---:|---:|---:|---:|
| strict | 302.5 (2) | 790.8 (62) | 439.2 (0) | 336.4 (3) | 425.4 (67) |
| delta-4-k1-m2-ledger | 297.9 (1) | 786.0 (58) | 419.0 (0) | 311.6 (1) | 417.3 (60) |
| f1-strict | 293.3 (2) | 704.3 (37) | 415.1 (2) | 310.1 (2) | 395.9 (43) |
| f1-delta4 | 295.5 (5) | 708.7 (41) | 418.0 (0) | 321.1 (3) | 399.6 (49) |

Identical outputs per set: gsm8k 0/1319, math500 1/500, humaneval 0/164, mbpp 0/257, pooled 1/2240.

## 1b. Other comparisons (full sets, cap 2048)

X / Y: accuracy change in points (X - Y; paired; 95 % CI = paired bootstrap; p = exact McNemar); tokens per round, rounds and length are ratios of sums (X over Y) with the paired bootstrap of section 1.

| Comparison | Prompts | Accuracy change [95 % CI] | McNemar p | Tokens/round [95 % CI] | Rounds [95 % CI] | Length [95 % CI] | Identical outputs |
|---|---:|---|---:|---|---|---|---:|
| f1-strict / strict | 2240 | -3.35 [-4.78, -1.92] | 4.77e-06 | x1.034 [1.024, 1.044] | x0.900 [0.885, 0.916] | x0.931 [0.912, 0.949] | 0/2240 |
| f1-delta4 / strict | 2240 | -5.36 [-6.88, -3.84] | 3.31e-12 | x1.155 [1.145, 1.166] | x0.813 [0.799, 0.828] | x0.939 [0.921, 0.958] | 0/2240 |
| f1-delta4 / f1-strict | 2240 | -2.01 [-3.30, -0.71] | 0.00249 | x1.118 [1.107, 1.128] | x0.903 [0.889, 0.918] | x1.009 [0.989, 1.030] | 11/2240 |
| delta-4-k1-m2-ledger / strict | 2240 | -0.85 [-1.96, +0.31] | 0.166 | x1.132 [1.123, 1.141] | x0.867 [0.852, 0.881] | x0.981 [0.964, 0.997] | 7/2240 |

Accuracy change per set (points [95 % CI], McNemar p):

| Comparison | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---|---|---|---|---|
| f1-strict / strict | -3.11 [-4.70, -1.52], p 0.000125 | -2.20 [-5.60, +1.00], p 0.228 | -14.02 [-20.73, -7.32], p 0.000191 | +0.00 [-5.45, +5.45], p 1 | -3.35 [-4.78, -1.92], p 4.77e-06 |
| f1-delta4 / strict | -5.76 [-7.51, -4.09], p 1.09e-10 | -3.80 [-7.20, -0.40], p 0.037 | -10.98 [-17.68, -4.27], p 0.0021 | -2.72 [-8.17, +2.72], p 0.401 | -5.36 [-6.88, -3.84], p 3.31e-12 |
| f1-delta4 / f1-strict | -2.65 [-4.17, -1.21], p 0.000562 | -1.60 [-4.80, +1.60], p 0.374 | +3.05 [-2.44, +9.15], p 0.424 | -2.72 [-6.61, +1.17], p 0.248 | -2.01 [-3.30, -0.71], p 0.00249 |
| delta-4-k1-m2-ledger / strict | -0.99 [-2.27, +0.30], p 0.165 | +0.00 [-3.00, +3.00], p 1 | -3.05 [-7.93, +1.83], p 0.332 | -0.39 [-3.89, +3.11], p 1 | -0.85 [-1.96, +0.31], p 0.166 |

Tokens per round per set (ratio [95 % CI]); length-matched = both completed, length within 10 %:

| Comparison | gsm8k | math500 | humaneval | mbpp | pooled | length-matched pooled |
|---|---|---|---|---|---|---|
| f1-strict / strict | x1.060 [1.050, 1.071] | x1.016 [1.000, 1.033] | x1.027 [0.984, 1.075] | x1.020 [0.976, 1.065] | x1.034 [1.024, 1.044] | x1.031 [1.022, 1.040] (1000) |
| f1-delta4 / strict | x1.176 [1.163, 1.190] | x1.145 [1.127, 1.163] | x1.138 [1.106, 1.169] | x1.160 [1.110, 1.209] | x1.155 [1.145, 1.166] | x1.145 [1.134, 1.156] (941) |
| f1-delta4 / f1-strict | x1.109 [1.098, 1.121] | x1.127 [1.108, 1.145] | x1.108 [1.065, 1.150] | x1.137 [1.093, 1.184] | x1.118 [1.107, 1.128] | x1.113 [1.107, 1.120] (1240) |
| delta-4-k1-m2-ledger / strict | x1.120 [1.109, 1.131] | x1.145 [1.129, 1.161] | x1.148 [1.122, 1.175] | x1.105 [1.062, 1.151] | x1.132 [1.123, 1.141] | x1.128 [1.121, 1.136] (1268) |

## 1c. Drafter-only tokens (admission share, full sets)

A drafter-only token is a draft token that the relaxed rule accepts although it is not the target argmax (one admission = one such token; `admission.admissions` of each record). Share = drafter-only tokens / output tokens, ratio of sums over all prompts of the arm. The strict rule has no admissions.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled | per 100 committed tokens (pooled) |
|---|---:|---:|---:|---:|---:|---:|
| strict | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 |
| delta-4-k1-m2-ledger | 2.35 % | 2.04 % | 2.19 % | 2.49 % | 2.22 % | 2.22 |
| f1-strict | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 |
| f1-delta4 | 2.21 % | 2.06 % | 2.50 % | 2.62 % | 2.21 % | 2.21 |

Paired prompts (same input), share of X over share of Y; 95 % CI = paired bootstrap over prompts, stratified by set:

| X / Y | Prompts | Share X | Share Y | Ratio [95 % CI] |
|---|---:|---:|---:|---|
| f1-delta4 / delta-4-k1-m2-ledger | 2240 | 2.21 % | 2.22 % | x0.996 [0.978, 1.014] |
| f1-delta4 / strict | 2240 | 2.21 % | 0.00 % | - (Y has no admission) |
| f1-delta4 / f1-strict | 2240 | 2.21 % | 0.00 % | - (Y has no admission) |
| delta-4-k1-m2-ledger / strict | 2240 | 2.22 % | 0.00 % | - (Y has no admission) |

## 2. Accuracy (full sets, 2240 prompts, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), written 2026-11-20 22:20 IST. Grader errors: 0. Prompts: strict 2240, delta-4-k1-m2-ledger 2240, f1-strict 2240, f1-delta4 2240.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| delta-4-k1-m2-ledger | 91.05 % (1201/1319) | 78.80 % (394/500) | 82.32 % (135/164) | 61.87 % (159/257) | 84.33 % (1889/2240) |
| f1-strict | 88.93 % (1173/1319) | 76.60 % (383/500) | 71.34 % (117/164) | 62.26 % (160/257) | 81.83 % (1833/2240) |
| f1-delta4 | 86.28 % (1138/1319) | 75.00 % (375/500) | 74.39 % (122/164) | 59.53 % (153/257) | 79.82 % (1788/2240) |

f1-delta4 - delta-4-k1-m2-ledger in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Set | Prompts | Change [95 % CI] | Pass only f1-delta4 | Pass only delta-4-k1-m2-ledger | McNemar p |
|---|---:|---|---:|---:|---:|
| gsm8k | 1319 | -4.78 [-6.52, -3.11] | 34 | 97 | 3.32e-08 |
| math500 | 500 | -3.80 [-7.20, -0.40] | 28 | 47 | 0.037 |
| humaneval | 164 | -7.93 [-14.02, -1.83] | 8 | 21 | 0.0241 |
| mbpp | 257 | -2.33 [-7.39, +2.72] | 18 | 24 | 0.441 |
| pooled | 2240 | -4.51 [-5.98, -3.08] | 88 | 189 | 1.24e-09 |

Only prompts where both outputs completed: -4.54 points [-6.02, -3.10] (2160 prompts).

## 3. Speed (exclusive window)

- Run: 2026-11-20 19:55:52 IST to 2026-11-20 22:19:49 IST (2.40 h), NVIDIA GeForce RTX 3090, host friday. DFlash arms: strict, hook-strict, delta-4, f1-strict, f1-delta4. Passes: 3 (ar: 0). Limit: None.
- Calls: 2880 of 2880. Contaminated calls: 0 (0 prompts). Prompts used: 160 of 160.
- hook-strict identity: 576 of 576 calls equal strict.
- f1-delta4 and the other rule arms run through the admission hook (hook-strict = the hook with the strict config). A ratio against strict includes the hook overhead; hook-strict / strict measures it.
- Throughput = output tokens / wall time. When the answers get longer, the throughput can go up while each prompt takes more time; read the wall-time and length ratios next to it.
- This run has no ar arm (ar passes 0): all ratios are between DFlash arms.
- Method: per prompt, the median over passes; ratio of sums; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0).

| Comparison | Throughput [95 % CI] | Wall time [95 % CI] | Length | Tokens/round [95 % CI] | Prompts |
|---|---|---|---:|---|---:|
| f1-delta4 / delta-4 | x1.088 [1.038, 1.138] | x0.864 [0.809, 0.926] | x0.940 [0.869, 1.019] | x1.091 [1.040, 1.140] | 160 |
| f1-strict / strict | x1.054 [1.010, 1.101] | x0.902 [0.848, 0.963] | x0.951 [0.885, 1.028] | x1.061 [1.017, 1.108] | 160 |
| f1-delta4 / strict | x1.194 [1.147, 1.239] | x0.807 [0.756, 0.869] | x0.963 [0.893, 1.046] | x1.202 [1.155, 1.248] | 160 |
| f1-delta4 / f1-strict | x1.132 [1.087, 1.178] | x0.895 [0.845, 0.950] | x1.013 [0.951, 1.089] | x1.132 [1.088, 1.178] | 160 |
| delta-4 / strict | x1.097 [1.064, 1.133] | x0.934 [0.886, 0.987] | x1.024 [0.961, 1.099] | x1.102 [1.069, 1.138] | 160 |
| f1-strict / hook-strict | x1.059 [1.015, 1.105] | x0.898 [0.845, 0.959] | x0.951 [0.885, 1.028] | x1.061 [1.017, 1.108] | 160 |
| hook-strict / strict | x0.996 [0.995, 0.997] | x1.004 [1.003, 1.005] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | 160 |

Throughput ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| f1-delta4 / delta-4 | x1.067 [1.002, 1.115] | x0.981 [0.942, 1.020] | x0.993 [0.930, 1.061] | x1.042 [0.991, 1.094] | x1.228 [1.100, 1.387] |
| f1-strict / strict | x1.071 [1.042, 1.101] | x1.040 [0.956, 1.122] | x0.973 [0.925, 1.025] | x1.024 [0.972, 1.078] | x1.098 [1.007, 1.189] |
| f1-delta4 / strict | x1.146 [1.100, 1.195] | x1.135 [1.092, 1.175] | x1.097 [1.035, 1.159] | x1.189 [1.125, 1.254] | x1.300 [1.161, 1.460] |
| f1-delta4 / f1-strict | x1.070 [1.021, 1.120] | x1.092 [1.024, 1.168] | x1.127 [1.060, 1.195] | x1.161 [1.115, 1.209] | x1.184 [1.072, 1.320] |
| delta-4 / strict | x1.074 [1.019, 1.142] | x1.157 [1.105, 1.210] | x1.104 [1.061, 1.156] | x1.142 [1.092, 1.191] | x1.058 [1.019, 1.096] |
| f1-strict / hook-strict | x1.076 [1.046, 1.107] | x1.043 [0.961, 1.125] | x0.977 [0.930, 1.028] | x1.028 [0.976, 1.082] | x1.102 [1.012, 1.193] |
| hook-strict / strict | x0.995 [0.991, 0.998] | x0.996 [0.994, 0.998] | x0.996 [0.993, 0.999] | x0.996 [0.993, 0.999] | x0.996 [0.994, 0.998] |

Wall time ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| f1-delta4 / delta-4 | x0.759 [0.588, 0.933] | x0.903 [0.791, 1.017] | x1.014 [0.928, 1.108] | x0.934 [0.840, 1.045] | x0.819 [0.744, 0.923] |
| f1-strict / strict | x0.890 [0.814, 0.960] | x0.917 [0.766, 1.104] | x0.902 [0.760, 1.048] | x0.994 [0.895, 1.128] | x0.878 [0.813, 0.969] |
| f1-delta4 / strict | x0.792 [0.758, 0.833] | x0.815 [0.703, 0.944] | x0.891 [0.796, 0.994] | x0.798 [0.704, 0.907] | x0.785 [0.706, 0.909] |
| f1-delta4 / f1-strict | x0.890 [0.827, 0.970] | x0.889 [0.786, 1.009] | x0.987 [0.876, 1.115] | x0.803 [0.722, 0.897] | x0.894 [0.811, 0.999] |
| delta-4 / strict | x1.044 [0.848, 1.343] | x0.902 [0.763, 1.077] | x0.878 [0.806, 0.947] | x0.855 [0.786, 0.932] | x0.959 [0.916, 1.010] |
| f1-strict / hook-strict | x0.885 [0.810, 0.955] | x0.913 [0.763, 1.099] | x0.899 [0.757, 1.042] | x0.990 [0.891, 1.124] | x0.875 [0.809, 0.965] |
| hook-strict / strict | x1.005 [1.002, 1.009] | x1.004 [1.002, 1.006] | x1.004 [1.001, 1.007] | x1.004 [1.001, 1.007] | x1.004 [1.002, 1.006] |

Output length ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| f1-delta4 / delta-4 | x0.810 [0.641, 0.965] | x0.886 [0.759, 1.009] | x1.007 [0.911, 1.111] | x0.973 [0.889, 1.069] | x1.006 [0.859, 1.236] |
| f1-strict / strict | x0.953 [0.879, 1.024] | x0.953 [0.798, 1.141] | x0.878 [0.741, 1.004] | x1.018 [0.935, 1.123] | x0.964 [0.865, 1.095] |
| f1-delta4 / strict | x0.908 [0.858, 0.963] | x0.925 [0.804, 1.069] | x0.977 [0.890, 1.079] | x0.949 [0.859, 1.048] | x1.020 [0.853, 1.289] |
| f1-delta4 / f1-strict | x0.953 [0.894, 1.016] | x0.971 [0.869, 1.089] | x1.113 [0.987, 1.273] | x0.933 [0.841, 1.029] | x1.058 [0.922, 1.279] |
| delta-4 / strict | x1.121 [0.953, 1.376] | x1.044 [0.885, 1.253] | x0.970 [0.881, 1.045] | x0.976 [0.918, 1.046] | x1.014 [0.973, 1.063] |
| f1-strict / hook-strict | x0.953 [0.879, 1.024] | x0.953 [0.798, 1.141] | x0.878 [0.741, 1.004] | x1.018 [0.935, 1.123] | x0.964 [0.865, 1.095] |
| hook-strict / strict | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] |

| Arm | tok/s | tokens/round | ms/round | tokens | seconds | admissions / 100 tokens |
|---|---:|---:|---:|---:|---:|---:|
| strict | 149.0 | 5.221 | 35.0 | 92,213 | 619.0 | - |
| hook-strict | 148.4 | 5.221 | 35.2 | 92,213 | 621.6 | 0.00 |
| delta-4 | 163.4 | 5.755 | 35.2 | 94,430 | 578.0 | 2.33 |
| f1-strict | 157.1 | 5.539 | 35.3 | 87,689 | 558.2 | 0.00 |
| f1-delta4 | 177.8 | 6.274 | 35.3 | 88,801 | 499.4 | 2.38 |

Speed outputs against the full-set outputs of the same prompts (first turn, first min(len) tokens): strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; hook-strict/gsm8k 96/96; hook-strict/math500 96/96; hook-strict/humaneval 96/96; hook-strict/mbpp 96/96; delta-4/gsm8k 96/96; delta-4/math500 96/96; delta-4/humaneval 96/96; delta-4/mbpp 96/96; f1-strict/gsm8k 96/96; f1-strict/math500 96/96; f1-strict/humaneval 96/96; f1-strict/mbpp 96/96; f1-delta4/gsm8k 96/96; f1-delta4/math500 96/96; f1-delta4/humaneval 96/96; f1-delta4/mbpp 96/96.

## 4. Checks

- Full finetune checkpoint identity: GOOD. The manifests of f1-delta4, f1-strict record kind full-checkpoint, path `/home/vipen/Documents/viplol/models/target-drift/overnight-1029/F1-oldfull` and sha256 model-00001-of-00002.safetensors `9e0deb47e9ec...`, model-00002-of-00002.safetensors `2dc2dbd83e39...`; the speed run records the same for f1-strict, f1-delta4. The `check --target-checkpoint` step computes the sha256 of the checkpoint files again and compares them with the manifests. No adapter, so no adapter merge check.
- Baseline reuse: the delta-4-k1-m2-ledger arm is the 28 Oct 3090 run (`/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`). The chain smoke ran the pinned target again on 8 prompts: 8 outputs are identical to the 28 Oct outputs.
- Other full-set arms of this run (same folder as f1-delta4): f1-strict.
- 13 Nov lossless check (`/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`): 2240 of 2240 outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; strict accuracy then 85.18 %.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/f1-3090-fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/f1-3090/f1-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/f1-3090-speed`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/f1-3090-fullset-smoke`
- target_checkpoint: `/home/vipen/Documents/viplol/models/target-drift/overnight-1029/F1-oldfull`
- extra arm f1-strict: `/home/vipen/Documents/viplol/target-drift/results/f1-3090-fullset/f1-strict`
- earlier: `/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`
- reference 1: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/summary.json`
- reference 2: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090/summary.json`
- reference 3: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-relax-3090/summary.json`
