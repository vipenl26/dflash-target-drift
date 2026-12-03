# lam0 against strict (paired full sets)

A: `results/grl-lam0-3090/grl-lam0-fullset-correctness/grades-grl-lam0-strict.json`

B: `results/grl-3090/grl-fullset-correctness/grades-strict.json`

2240 paired prompts; paired bootstrap over prompts, stratified by set, 10000 resamples, seed 0; exact McNemar.

| Set | Prompts | Accuracy lam0 | Accuracy strict | Change, points [95 % CI] | Only lam0 | Only strict | McNemar p | Tokens/round ratio [95 % CI] |
|---|---:|---:|---:|---|---:|---:|---:|---|
| gsm8k | 1319 | 92.34 % | 92.04 % | +0.30 [-0.76, +1.36] | 27 | 23 | 0.672 | x1.011 [1.000, 1.022] |
| math500 | 500 | 80.80 % | 78.80 % | +2.00 [-0.80, +5.00] | 32 | 22 | 0.22 | x1.027 [1.010, 1.045] |
| humaneval | 164 | 83.54 % | 85.37 % | -1.83 [-7.32, +3.66] | 9 | 12 | 0.664 | x1.009 [0.978, 1.046] |
| mbpp | 257 | 62.65 % | 62.26 % | +0.39 [-2.72, +3.50] | 8 | 7 | 1 | x1.065 [1.011, 1.126] |
| pooled | 2240 | 85.71 % | 85.18 % | +0.54 [-0.49, +1.56] | 76 | 64 | 0.353 | x1.020 [1.010, 1.030] |
