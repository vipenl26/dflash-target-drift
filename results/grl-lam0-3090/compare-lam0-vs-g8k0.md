# lam0 against g8k0 (paired full sets)

A: `results/grl-lam0-3090/grl-lam0-fullset-correctness/grades-grl-lam0-strict.json`

B: `results/d5g8k0-3090/d5g8k0-fullset-correctness/grades-d5g8k0-strict.json`

2240 paired prompts; paired bootstrap over prompts, stratified by set, 10000 resamples, seed 0; exact McNemar.

| Set | Prompts | Accuracy lam0 | Accuracy g8k0 | Change, points [95 % CI] | Only lam0 | Only g8k0 | McNemar p | Tokens/round ratio [95 % CI] |
|---|---:|---:|---:|---|---:|---:|---:|---|
| gsm8k | 1319 | 92.34 % | 91.05 % | +1.29 [+0.08, +2.50] | 41 | 24 | 0.0464 | x0.984 [0.971, 0.997] |
| math500 | 500 | 80.80 % | 77.40 % | +3.40 [+0.40, +6.40] | 37 | 20 | 0.0331 | x0.986 [0.966, 1.005] |
| humaneval | 164 | 83.54 % | 79.88 % | +3.66 [-0.61, +7.93] | 10 | 4 | 0.18 | x0.965 [0.925, 1.001] |
| mbpp | 257 | 62.65 % | 61.87 % | +0.78 [-2.72, +4.28] | 11 | 9 | 0.824 | x1.026 [0.970, 1.086] |
| pooled | 2240 | 85.71 % | 83.84 % | +1.88 [+0.80, +2.99] | 99 | 57 | 0.000966 | x0.985 [0.974, 0.997] |
