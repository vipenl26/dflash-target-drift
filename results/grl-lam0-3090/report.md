# Finetuned target on the RTX 3090: grl-lam0-strict against the pinned target (strict DFlash)

Written 2026-12-01 20:04:10 IST by `scripts/target_eval_3090_report.py`.

Adapter: `/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/lam0-praj`. Drafter: pinned DFlash drafter (Qwen3-4B-DFlash-b16). Rule: strict (lossless: the output is the greedy output of the target that is used).

## Headline

- **Tokens per round x1.020** [1.010, 1.030]: grl-lam0-strict 6.907 against strict 6.773 accepted tokens per verifier round, full sets, 2240 paired prompts. Clear acceptance up.
- **Verifier rounds x0.986** [0.970, 1.002] = answer length x1.005 (committed tokens) x acceptance x0.981 (1 / tokens-per-round ratio). Output length ratio x1.005 [0.987, 1.024].
- Identical outputs: 46 of 2240 prompts. On these prompts (same text, so length cannot change) tokens per round x1.000 [1.000, 1.000].
- **Accuracy +0.54 points** [-0.49, +1.56]: grl-lam0-strict 85.71 % against strict 85.18 % on the same 2240 paired prompts; 76 pass only with grl-lam0-strict, 64 only with strict, McNemar p = 0.353.

## 1. Accepted tokens per round or shorter answers? (full sets, cap 2048)

Ratios are grl-lam0-strict over strict, ratio of sums over paired prompts; 95 % interval = paired bootstrap over prompts, stratified by set (10,000 resamples, seed 0; `vd_v1_fullset_grade.efficiency_cell`). The rounds ratio splits exactly: rounds = committed-token ratio (answer length) x acceptance factor (1 / tokens-per-round ratio). A tokens-per-round ratio above 1 means more accepted drafter tokens per round. The subsets remove the length effect step by step; on identical outputs the text is the same, so only the agreement of target and drafter changes.

| Subset (pooled) | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| all paired prompts | 2240 | x1.020 [1.010, 1.030] | x0.986 [0.970, 1.002] | x1.005 [0.987, 1.024] | x1.005 | x0.981 |
| both outputs completed (no cap hit) | 2143 | x1.007 [1.000, 1.013] | x0.991 [0.978, 1.004] | x0.997 [0.985, 1.009] | x0.997 | x0.994 |
| both completed, length within 10 % | 1433 | x1.004 [0.998, 1.009] | x0.993 [0.987, 0.999] | x0.997 [0.994, 1.000] | x0.997 | x0.996 |
| identical outputs | 46 | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 [1.000, 1.000] | x1.000 | x1.000 |

All paired prompts, per set:

| Set | Prompts | Tokens/round ratio [95 % CI] | Rounds ratio [95 % CI] | Length ratio [95 % CI] | Committed ratio | Acceptance factor |
|---|---:|---|---|---|---:|---:|
| gsm8k | 1319 | x1.011 [1.000, 1.022] | x0.998 [0.982, 1.014] | x1.009 [0.989, 1.029] | x1.009 | x0.989 |
| math500 | 500 | x1.027 [1.010, 1.045] | x0.956 [0.924, 0.990] | x0.981 [0.949, 1.014] | x0.982 | x0.974 |
| humaneval | 164 | x1.009 [0.977, 1.045] | x1.034 [0.966, 1.113] | x1.043 [0.974, 1.123] | x1.044 | x0.991 |
| mbpp | 257 | x1.065 [1.011, 1.128] | x0.998 [0.945, 1.053] | x1.063 [0.973, 1.168] | x1.064 | x0.939 |
| pooled | 2240 | x1.020 [1.010, 1.030] | x0.986 [0.970, 1.002] | x1.005 [0.987, 1.024] | x1.005 | x0.981 |

Output length per arm (all prompts of each arm; the strict arm always has 2240):

| Arm | gsm8k mean tokens (cap hits) | math500 mean tokens (cap hits) | humaneval mean tokens (cap hits) | mbpp mean tokens (cap hits) | pooled mean tokens (cap hits) |
|---|---:|---:|---:|---:|---:|
| strict | 302.5 (2) | 790.8 (62) | 439.2 (0) | 336.4 (3) | 425.4 (67) |
| grl-lam0-strict | 305.1 (3) | 776.1 (59) | 458.3 (2) | 357.7 (7) | 427.5 (71) |

Identical outputs per set: gsm8k 36/1319, math500 8/500, humaneval 0/164, mbpp 2/257, pooled 46/2240.

## 2. Accuracy (full sets, 2240 prompts, cap 2048)

Grader: `scripts/vd_v1_fullset_grade.py` (math: last `\boxed{}`; code: bwrap sandbox), written 2026-12-01 20:04 IST. Grader errors: 0. Prompts: strict 2240, grl-lam0-strict 2240.

| Arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 92.04 % (1214/1319) | 78.80 % (394/500) | 85.37 % (140/164) | 62.26 % (160/257) | 85.18 % (1908/2240) |
| grl-lam0-strict | 92.34 % (1218/1319) | 80.80 % (404/500) | 83.54 % (137/164) | 62.65 % (161/257) | 85.71 % (1920/2240) |

grl-lam0-strict - strict in points (paired; 95 % CI = paired bootstrap, stratified by set for the pooled row, 10,000 resamples, seed 0; p = exact McNemar):

| Set | Prompts | Change [95 % CI] | Pass only finetuned | Pass only strict | McNemar p |
|---|---:|---|---:|---:|---:|
| gsm8k | 1319 | +0.30 [-0.76, +1.36] | 27 | 23 | 0.672 |
| math500 | 500 | +2.00 [-0.80, +4.80] | 32 | 22 | 0.22 |
| humaneval | 164 | -1.83 [-7.32, +3.66] | 9 | 12 | 0.664 |
| mbpp | 257 | +0.39 [-2.72, +3.50] | 8 | 7 | 1 |
| pooled | 2240 | +0.54 [-0.49, +1.56] | 76 | 64 | 0.353 |

Only prompts where both outputs completed: +0.47 points [-0.51, +1.45] (2143 prompts).

## 4. Checks

- Adapter merge check (2026-12-01 18:42:24 IST): GOOD. 14 LoRA modules, 7,340,032 LoRA parameters, layers [34, 35], 14 of 398 weights changed, min cosine to B @ A x scale 0.9995, mean relative change 1.078e-01, sha256 `e1ba084429e9...`.
- Baseline reuse: the strict arm is the 28 Oct 3090 run (`/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`). The chain smoke ran the pinned target again on 8 prompts: 8 outputs are identical to the 28 Oct outputs.
- 13 Nov lossless check (`/home/vipen/Documents/viplol/target-drift/results/stack-3090/final-report.json`): 2240 of 2240 outputs of another drafter under the strict rule were identical to the 28 Oct strict outputs; strict accuracy then 85.18 %.

## Inputs

- fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-lam0-3090-fullset`
- base_fullset_dir: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`
- grades_json: `/home/vipen/Documents/viplol/target-drift/results/grl-lam0-3090/grl-lam0-fullset-correctness.json`
- speed_dir: `None`
- adapter_check: `/home/vipen/Documents/viplol/target-drift/results/grl-lam0-3090/adapter-check.json`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/grl-lam0-3090-fullset-smoke`
