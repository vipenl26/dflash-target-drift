# lam0 against grl-main (paired full sets)

A: `results/grl-lam0-3090/grl-lam0-fullset-correctness/grades-grl-lam0-strict.json`

B: `results/grl-3090/grl-fullset-correctness/grades-grl-strict.json`

2240 paired prompts; paired bootstrap over prompts, stratified by set, 10000 resamples, seed 0; exact McNemar.

| Set | Prompts | Accuracy lam0 | Accuracy grl-main | Change, points [95 % CI] | Only lam0 | Only grl-main | McNemar p | Tokens/round ratio [95 % CI] |
|---|---:|---:|---:|---|---:|---:|---:|---|
| gsm8k | 1319 | 92.34 % | 92.19 % | +0.15 [-0.99, +1.29] | 28 | 26 | 0.892 | x0.984 [0.975, 0.994] |
| math500 | 500 | 80.80 % | 79.80 % | +1.00 [-1.60, +3.60] | 23 | 18 | 0.533 | x0.988 [0.969, 1.007] |
| humaneval | 164 | 83.54 % | 82.32 % | +1.22 [-1.83, +4.88] | 5 | 3 | 0.727 | x0.988 [0.966, 1.011] |
| mbpp | 257 | 62.65 % | 63.04 % | -0.39 [-3.50, +2.72] | 7 | 8 | 1 | x1.050 [0.999, 1.104] |
| pooled | 2240 | 85.71 % | 85.36 % | +0.36 [-0.58, +1.34] | 63 | 55 | 0.519 | x0.990 [0.980, 1.000] |
