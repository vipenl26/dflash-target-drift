# Finetuned target on the RTX 3090: d5g8k0-strict against the pinned target (strict DFlash)

Written 2026-11-20 02:03:31 IST by `scripts/target_eval_3090_report.py`.

Adapter: `/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0`. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule: strict (lossless: the output is the greedy output of the target that is used).

## Headline

- **Tokens per round x0.982** [0.932, 1.044]: d5g8k0-strict 6.358 against strict 6.472 accepted tokens per verifier round, full sets, 8 paired prompts. No clear change (the interval includes x1.000).
- **Verifier rounds x1.112** [0.958, 1.255] = answer length x1.092 (committed tokens) x acceptance x1.018 (1 / tokens-per-round ratio). Output length ratio x1.093 [0.962, 1.205].
- Identical outputs: 0 of 8 prompts (no tokens-per-round value on this subset).
- **Throughput x1.012** [0.970, 1.044] for d5g8k0-strict / hook-strict (wall time x0.968 [0.822, 1.167], length x0.980; 10 uncontaminated prompts, passes: 1, status FINAL).
- **Throughput x1.005** [0.952, 1.036] for d5g8k0-strict / strict (wall time x0.975 [0.824, 1.184], length x0.980; 10 uncontaminated prompts, passes: 1, status FINAL).
- **Accuracy +0.00 points** [+0.00, +0.00]: d5g8k0-strict 75.00 % against strict 75.00 % on the same 8 paired prompts; 0 pass only with d5g8k0-strict, 0 only with strict, McNemar p = 1.

**The full sets are not complete.** The numbers use only the prompts that exist: some sets are short.

## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)

Ratios are d5g8k0-strict over strict, ratio of sums over paired prompts; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor (1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per round. The subsets remove the length effect step by step; on identical outputs the text is the same, so only the agreement of target and drafter changes.

| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| all paired prompts | 8 | x0.982 [0.932, 1.044] | x1.112 [0.958, 1.255] | x1.093 [0.962, 1.205] | x1.092 | x1.018 |
| both outputs completed (no cap hit) | 8 | x0.982 [0.932, 1.044] | x1.112 [0.958, 1.255] | x1.093 [0.962, 1.205] | x1.092 | x1.018 |
| both completed, length within 10 % | 2 | x1.093 [1.093, 1.093] | x0.913 [0.913, 0.913] | x0.998 [0.998, 0.998] | x0.998 | x0.915 |
| identical outputs | 0 | - - | - - | - - | - | - |

All paired prompts, per set:

| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| gsm8k | 2 | x0.860 [0.829, 0.860] | x1.260 [0.853, 1.581] | x1.083 [0.705, 1.348] | x1.083 | x1.163 |
| math500 | 2 | x1.036 [0.997, 1.036] | x1.050 [0.943, 1.132] | x1.087 [0.941, 1.169] | x1.087 | x0.966 |
| humaneval | 2 | x1.041 [0.966, 1.173] | x1.116 [0.890, 1.342] | x1.162 [1.045, 1.297] | x1.162 | x0.961 |
| mbpp | 2 | x0.947 [0.910, 1.005] | x1.068 [0.843, 1.288] | x1.015 [0.766, 1.303] | x1.012 | x1.056 |
| pooled | 8 | x0.982 [0.932, 1.044] | x1.112 [0.958, 1.255] | x1.093 [0.962, 1.205] | x1.092 | x1.018 |

Output length per arm (all prompts of each arm; the strict arm always has 2240):

| Arm | gsm8k mean tokens (cap hits) | math500 mean tokens (cap hits) | humaneval mean tokens (cap hits) | mbpp mean tokens (cap hits) | pooled mean tokens (cap hits) |
|---|---:|---:|---:|---:|---:|
| strict | 302.5 (2) | 790.8 (62) | 439.2 (0) | 336.4 (3) | 425.4 (67) |
| d5g8k0-strict | 227.5 (0) | 562.0 (0) | 484.0 (0) | 303.5 (0) | 394.2 (0) |

Identical outputs per set: gsm8k 0/2, math500 0/2, humaneval 0/2, mbpp 0/2, pooled 0/8.

## 2. Accuracy (full sets, 2240 prompts, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), written 2026-11-20 02:03 IST. Grader errors: 0. Prompts: strict 2240, d5g8k0-strict 8.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| d5g8k0-strict | 100.00 % (2/2) | 100.00 % (2/2) | 50.00 % (1/2) | 50.00 % (1/2) | 75.00 % (6/8) |

d5g8k0-strict - strict in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Set | Prompts | Change [95 % CI] | Pass only finetuned | Pass only strict | McNemar p |
|---|---:|---|---:|---:|---:|
| gsm8k | 2 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |
| math500 | 2 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |
| humaneval | 2 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |
| mbpp | 2 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |
| pooled | 8 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |

Only prompts where both outputs completed: +0.00 points [+0.00, +0.00] (8 prompts).

## 3. Speed (exclusive window)

- Run: 2026-11-20 01:58:26 IST to 2026-11-20 02:02:44 IST (0.07 h), NVIDIA GeForce RTX 3090, host friday. DFlash arms: strict, hook-strict, d5g8k0-strict. Passes: 1 (ar: 1). Limit: 2.
- Calls: 48 of 48. Contaminated calls: 0 (0 prompts). Prompts used: 10 of 10.
- hook-strict identity: 12 of 12 calls equal strict.
- d5g8k0-strict runs through the admission hook with the strict config (the hook-strict path), so d5g8k0-strict / hook-strict has no hook overhead; d5g8k0-strict / strict is the ratio against the official decoder.
- ar is the pinned target (block size 1). The merged LoRA has the same shapes and the same work per token, so its AR speed per token is the same; this run does not time an AR pass of the finetuned target.
- Method: per prompt, the median over passes; ratio of sums; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0).

| Comparison | Throughput [95 % CI] | Wall time [95 % CI] | Length | Tokens/round [95 % CI] | Prompts |
|---|---|---|---:|---|---:|
| d5g8k0-strict / hook-strict | x1.012 [0.970, 1.044] | x0.968 [0.822, 1.167] | x0.980 | x1.011 [0.959, 1.041] | 10 |
| d5g8k0-strict / strict | x1.005 [0.952, 1.036] | x0.975 [0.824, 1.184] | x0.980 | x1.011 [0.959, 1.041] | 10 |
| d5g8k0-strict / ar | x5.184 [4.633, 5.840] | x0.181 [0.163, 0.191] | x0.937 | - | 10 |
| strict / ar | x5.158 [4.592, 6.093] | x0.185 [0.157, 0.209] | x0.956 | - | 10 |
| hook-strict / strict | x0.993 [0.974, 1.007] | x1.007 [0.993, 1.026] | x1.000 | x1.000 [1.000, 1.000] | 10 |

Throughput ratio per set:

| Comparison | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| d5g8k0-strict / hook-strict | x1.034 [0.878, 1.204] | x0.924 [0.873, 1.026] | x1.200 [1.152, 1.274] | x0.910 [0.849, 0.999] | x0.981 [0.979, 0.998] |
| d5g8k0-strict / strict | x1.040 [0.876, 1.218] | x0.919 [0.857, 1.042] | x1.142 [1.142, 1.150] | x0.923 [0.869, 1.003] | x0.985 [0.985, 0.996] |
| d5g8k0-strict / ar | x4.956 [4.421, 5.542] | x6.764 [6.721, 6.888] | x4.895 [4.825, 4.979] | x4.184 [4.077, 4.383] | x3.880 [3.876, 3.936] |
| strict / ar | x4.767 [4.549, 5.048] | x7.360 [6.611, 7.845] | x4.287 [4.225, 4.331] | x4.534 [4.368, 4.690] | x3.938 [3.937, 3.951] |
| hook-strict / strict | x1.005 [0.997, 1.012] | x0.995 [0.982, 1.015] | x0.951 [0.896, 0.998] | x1.015 [1.004, 1.024] | x1.005 [0.998, 1.005] |

| Arm | tok/s | tokens/round | ms/round | tokens | seconds |
|---|---:|---:|---:|---:|---:|
| strict | 193.5 | 6.770 | 35.0 | 5,958 | 30.8 |
| hook-strict | 192.2 | 6.770 | 35.2 | 5,958 | 31.0 |
| d5g8k0-strict | 194.5 | 6.835 | 35.1 | 5,837 | 30.0 |
| ar | 37.5 | 1.002 | 26.7 | 6,232 | 166.1 |

Speed outputs against the full-set outputs of the same prompts (first turn, first min(len) tokens): strict/gsm8k 2/2; strict/math500 2/2; strict/humaneval 2/2; strict/mbpp 2/2; hook-strict/gsm8k 2/2; hook-strict/math500 2/2; hook-strict/humaneval 2/2; hook-strict/mbpp 2/2; d5g8k0-strict/gsm8k 0/0; d5g8k0-strict/math500 0/0; d5g8k0-strict/humaneval 0/0; d5g8k0-strict/mbpp 0/0.

## 4. Checks

- Adapter merge check (2026-11-20 01:54:56 IST): GOOD. 14 LoRA modules, 7,340,032 LoRA parameters, layers [34, 35], 14 of 398 weights changed, min cosine to B @ A x scale 0.9995, mean relative change 1.081e-01, sha256 `e9201eb985b5...`.
- Baseline reuse: the strict arm is the 28 Oct 3090 run (`/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`). The chain smoke ran the pinned target again on 8 prompts: 8 outputs are identical to the 28 Oct outputs.
- 13 Nov lossless check (`/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`): 2240 of 2240 outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; strict accuracy then 85.18 %.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/prep-smoke/fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/prep-smoke/post/d5g8k0-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/prep-smoke/speed`
- adapter_check: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/prep-smoke/adapter-check.json`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/prep-smoke/fullset`
