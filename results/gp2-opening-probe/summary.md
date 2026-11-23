# gp2-opening-probe summary (gp2-opening-probe)

Written 2026-11-20 11:06:57 UTC (2026-11-20 16:36:57 IST).

**Decision: NO-GO** (set chat+stem, guarded).

Rule: GO: held-out >= 1.05 with interval lower end > 1.0 AND oracle >= 1.1. NO-GO: oracle < 1.05 OR held-out interval upper end < 1.03. Else UNCLEAR.

Notes:

- Score of an arm = continuation tokens / rounds. The last round is cut at the end of the continuation.
- All ratios are pooled over prompts: sum of tokens / sum of rounds of the selected arms, divided by the same value of arm 0 on the same prompts.
- Intervals: bootstrap over prompts, 2,000 resamples, seed 0, 2.5 and 97.5 percentiles.
- The oracle selects the best of the sampled arms with the same data that it scores. Selection noise inflates it. It is an upper bound, not an estimate of a gain.
- The held-out (cross-fit) ratio selects an arm with one half of its rounds and scores the other half. Selection noise does not inflate it.
- Fewer rounds from a shorter text are not a gain. Read the rounds ratio together with the length ratio.
- Guards: the completed flag equals that of arm 0; the continuation length is 0.8 to 1.25 times that of arm 0; gsm8k: the full answer is correct and arm 0 is correct. Prompts where the arm 0 continuation has fewer than 64 tokens are not used.

## Guarded

| set | prompts used | arm 0 tokens per round | mean sampled vs arm 0 | oracle vs arm 0 | held-out vs arm 0 | held-out, arm 0 a candidate | persistence r |
|---|---|---|---|---|---|---|---|
| chat | 183 | 3.04 | 0.993 [0.980, 1.004] | 1.117 [1.099, 1.136] | 1.012 [0.990, 1.034] | 1.013 [0.992, 1.034] | 0.028 [-0.100, 0.188] |
| stem | 119 | 4.39 | 0.997 [0.985, 1.009] | 1.057 [1.041, 1.075] | 0.993 [0.973, 1.014] | 0.993 [0.974, 1.014] | 0.051 [-0.130, 0.200] |
| math | 90 | 7.48 | 1.000 [0.981, 1.019] | 1.097 [1.068, 1.126] | 1.005 [0.978, 1.033] | 1.001 [0.974, 1.030] | 0.018 [-0.135, 0.193] |
| code | 90 | 5.23 | 0.994 [0.972, 1.016] | 1.134 [1.105, 1.166] | 0.975 [0.946, 1.010] | 0.979 [0.951, 1.013] | -0.025 [-0.180, 0.122] |
| gsm8k | 94 | 7.34 | 1.003 [0.987, 1.019] | 1.096 [1.074, 1.119] | 0.994 [0.970, 1.017] | 0.992 [0.967, 1.016] | 0.016 [-0.097, 0.123] |
| chat+stem | 302 | 3.42 | 0.994 [0.984, 1.003] | 1.099 [1.086, 1.114] | 1.007 [0.991, 1.023] | 1.008 [0.992, 1.023] | 0.032 [-0.074, 0.154] |
| all | 576 | 4.34 | 0.995 [0.987, 1.003] | 1.104 [1.093, 1.115] | 1.001 [0.988, 1.014] | 1.002 [0.989, 1.014] | 0.012 [-0.053, 0.079] |

| set | oracle: rounds ratio | oracle: length ratio | held-out: rounds ratio | held-out: length ratio | arm 0 at least as good as the best sampled arm |
|---|---|---|---|---|---|
| chat | 0.892 [0.876, 0.907] | 0.996 [0.990, 1.002] | 0.921 [0.905, 0.937] | 0.996 [0.991, 1.001] | 14.2 % |
| stem | 0.942 [0.925, 0.959] | 0.996 [0.989, 1.003] | 0.966 [0.949, 0.983] | 1.002 [0.995, 1.009] | 43.7 % |
| math | 0.911 [0.888, 0.936] | 1.000 [0.998, 1.002] | 0.940 [0.917, 0.963] | 1.000 [0.998, 1.003] | 45.6 % |
| code | 0.881 [0.856, 0.904] | 0.999 [0.992, 1.004] | 0.926 [0.900, 0.950] | 0.997 [0.991, 1.002] | 18.9 % |
| gsm8k | 0.899 [0.874, 0.924] | 0.985 [0.969, 1.002] | 0.943 [0.919, 0.966] | 0.998 [0.983, 1.014] | 20.2 % |
| chat+stem | 0.906 [0.894, 0.918] | 0.996 [0.992, 1.001] | 0.934 [0.922, 0.947] | 0.998 [0.994, 1.002] | 25.8 % |
| all | 0.902 [0.893, 0.912] | 0.996 [0.993, 0.999] | 0.934 [0.924, 0.944] | 0.998 [0.995, 1.001] | 26.9 % |

| set | prompts | used | arm 0 short | arm 0 under 64 tokens | arm 0 wrong | no candidate | sampled arms | short | rejected: completed | rejected: length | rejected: wrong | candidates | duplicate openings per prompt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 200 | 183 | 9 | 6 | 0 | 2 | 1600 | 71 | 110 | 55 | 0 | 1315 | 1.23 |
| stem | 120 | 119 | 0 | 1 | 0 | 0 | 960 | 0 | 89 | 50 | 0 | 813 | 4.21 |
| math | 90 | 90 | 0 | 0 | 0 | 0 | 720 | 0 | 35 | 11 | 0 | 674 | 4.09 |
| code | 90 | 90 | 0 | 0 | 0 | 0 | 720 | 0 | 31 | 10 | 0 | 679 | 0.79 |
| gsm8k | 100 | 94 | 0 | 0 | 6 | 0 | 800 | 0 | 6 | 73 | 7 | 666 | 2.40 |
| chat+stem | 320 | 302 | 9 | 7 | 0 | 2 | 2560 | 71 | 199 | 105 | 0 | 2128 | 2.34 |
| all | 600 | 576 | 9 | 7 | 6 | 2 | 4800 | 71 | 271 | 199 | 7 | 4147 | 2.38 |

## Unguarded (all sampled arms that are not short)

| set | prompts used | arm 0 tokens per round | mean sampled vs arm 0 | oracle vs arm 0 | held-out vs arm 0 | held-out, arm 0 a candidate | persistence r |
|---|---|---|---|---|---|---|---|
| chat | 185 | 3.04 | 0.993 [0.980, 1.004] | 1.130 [1.110, 1.153] | 1.019 [0.996, 1.045] | 1.021 [0.999, 1.045] | 0.074 [-0.045, 0.206] |
| stem | 119 | 4.39 | 0.994 [0.982, 1.007] | 1.075 [1.057, 1.096] | 0.991 [0.968, 1.014] | 0.992 [0.970, 1.015] | 0.085 [-0.057, 0.214] |
| math | 90 | 7.48 | 0.995 [0.975, 1.014] | 1.100 [1.071, 1.129] | 0.997 [0.970, 1.025] | 0.998 [0.971, 1.027] | 0.025 [-0.134, 0.192] |
| code | 90 | 5.23 | 0.995 [0.974, 1.016] | 1.142 [1.114, 1.173] | 0.982 [0.953, 1.015] | 0.984 [0.957, 1.017] | -0.044 [-0.198, 0.105] |
| gsm8k | 100 | 7.17 | 1.002 [0.984, 1.019] | 1.114 [1.089, 1.140] | 0.990 [0.961, 1.018] | 0.988 [0.959, 1.017] | 0.005 [-0.096, 0.098] |
| chat+stem | 304 | 3.42 | 0.993 [0.984, 1.002] | 1.115 [1.099, 1.131] | 1.012 [0.994, 1.031] | 1.014 [0.995, 1.032] | 0.076 [-0.017, 0.180] |
| all | 584 | 4.35 | 0.995 [0.987, 1.002] | 1.114 [1.102, 1.127] | 1.003 [0.991, 1.018] | 1.004 [0.992, 1.018] | 0.025 [-0.037, 0.087] |

| set | oracle: rounds ratio | oracle: length ratio | held-out: rounds ratio | held-out: length ratio | arm 0 at least as good as the best sampled arm |
|---|---|---|---|---|---|
| chat | 0.886 [0.865, 0.906] | 1.001 [0.987, 1.013] | 0.915 [0.895, 0.935] | 1.000 [0.989, 1.012] | 13.0 % |
| stem | 0.941 [0.915, 0.967] | 1.011 [0.990, 1.034] | 0.965 [0.940, 0.988] | 1.013 [0.993, 1.033] | 36.1 % |
| math | 0.908 [0.883, 0.933] | 0.999 [0.995, 1.002] | 0.943 [0.920, 0.967] | 1.001 [0.995, 1.008] | 43.3 % |
| code | 0.865 [0.841, 0.890] | 0.989 [0.977, 0.997] | 0.914 [0.890, 0.939] | 0.992 [0.984, 0.998] | 14.4 % |
| gsm8k | 0.871 [0.836, 0.904] | 0.970 [0.943, 0.996] | 0.918 [0.883, 0.955] | 0.983 [0.959, 1.006] | 18.0 % |
| chat+stem | 0.901 [0.886, 0.917] | 1.005 [0.993, 1.017] | 0.929 [0.915, 0.945] | 1.005 [0.995, 1.015] | 22.0 % |
| all | 0.895 [0.883, 0.907] | 0.997 [0.990, 1.004] | 0.928 [0.916, 0.939] | 1.000 [0.993, 1.006] | 23.5 % |

| set | prompts | used | arm 0 short | arm 0 under 64 tokens | arm 0 wrong | no candidate | sampled arms | short | rejected: completed | rejected: length | rejected: wrong | candidates | duplicate openings per prompt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 200 | 185 | 9 | 6 | 0 | 0 | 1600 | 71 | 0 | 0 | 0 | 1480 | 1.23 |
| stem | 120 | 119 | 0 | 1 | 0 | 0 | 960 | 0 | 0 | 0 | 0 | 952 | 4.21 |
| math | 90 | 90 | 0 | 0 | 0 | 0 | 720 | 0 | 0 | 0 | 0 | 720 | 4.09 |
| code | 90 | 90 | 0 | 0 | 0 | 0 | 720 | 0 | 0 | 0 | 0 | 720 | 0.79 |
| gsm8k | 100 | 100 | 0 | 0 | 0 | 0 | 800 | 0 | 0 | 0 | 0 | 800 | 2.40 |
| chat+stem | 320 | 304 | 9 | 7 | 0 | 0 | 2560 | 71 | 0 | 0 | 0 | 2432 | 2.34 |
| all | 600 | 584 | 9 | 7 | 0 | 0 | 4800 | 71 | 0 | 0 | 0 | 4672 | 2.38 |

