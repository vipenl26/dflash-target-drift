# grl-main against lam0 (paired full sets)

A: `results/grl-3090/grl-fullset-correctness/grades-grl-strict.json`

B: `results/grl-lam0-3090/grl-lam0-fullset-correctness/grades-grl-lam0-strict.json`

2240 paired prompts; paired bootstrap over prompts, stratified by set, 10000 resamples, seed 0; exact McNemar.

| Set | Prompts | Accuracy grl-main | Accuracy lam0 | Change, points [95 % CI] | Only grl-main | Only lam0 | McNemar p | Tokens/round ratio [95 % CI] |
|---|---:|---:|---:|---|---:|---:|---:|---|
| gsm8k | 1319 | 92.19 % | 92.34 % | -0.15 [-1.29, +0.99] | 26 | 28 | 0.892 | x1.016 [1.006, 1.026] |
| math500 | 500 | 79.80 % | 80.80 % | -1.00 [-3.60, +1.60] | 18 | 23 | 0.533 | x1.013 [0.993, 1.032] |
| humaneval | 164 | 82.32 % | 83.54 % | -1.22 [-4.88, +1.83] | 3 | 5 | 0.727 | x1.012 [0.989, 1.035] |
| mbpp | 257 | 63.04 % | 62.65 % | +0.39 [-2.72, +3.50] | 8 | 7 | 1 | x0.953 [0.906, 1.001] |
| pooled | 2240 | 85.36 % | 85.71 % | -0.36 [-1.34, +0.58] | 55 | 63 | 0.519 | x1.010 [1.000, 1.020] |
