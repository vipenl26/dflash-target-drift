# gp2-opening-probe summary (gp2-opening-probe-smoke)

Written 2026-11-19 20:35:26 UTC (2026-11-20 02:05:26 IST).

**Decision: GO** (set chat+stem, guarded).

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
| chat | 2 | 2.70 | 1.058 [1.050, 1.063] | 1.187 [1.116, 1.312] | 1.144 [1.054, 1.312] | 1.144 [1.054, 1.312] | 0.645 [-0.191, 0.756] |
| stem | 2 | 3.67 | 1.016 [0.985, 1.046] | 1.113 [1.046, 1.185] | 1.084 [0.986, 1.185] | 1.084 [0.986, 1.185] | 0.050 [0.045, 0.065] |
| math | 1 | 9.23 | 0.981 [0.981, 0.981] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| code | 1 | 5.65 | 1.018 [1.018, 1.018] | 1.104 [1.104, 1.104] | 0.929 [0.929, 0.929] | 0.929 [0.929, 0.929] | -0.545 [-0.545, -0.545] |
| gsm8k | 2 | 7.67 | 1.047 [1.002, 1.101] | 1.136 [1.110, 1.151] | 1.073 [1.064, 1.080] | 1.073 [1.064, 1.080] | 0.459 [0.330, 0.474] |
| chat+stem | 4 | 3.06 | 1.043 [1.005, 1.061] | 1.165 [1.079, 1.254] | 1.128 [1.027, 1.248] | 1.128 [1.027, 1.248] | 0.366 [-0.046, 0.704] |
| all | 8 | 4.19 | 1.036 [1.007, 1.055] | 1.137 [1.075, 1.212] | 1.082 [1.001, 1.177] | 1.082 [1.001, 1.177] | 0.181 [-0.387, 0.612] |

| set | oracle: rounds ratio | oracle: length ratio | held-out: rounds ratio | held-out: length ratio | arm 0 at least as good as the best sampled arm |
|---|---|---|---|---|---|
| chat | 0.842 [0.762, 0.896] | 1.000 [1.000, 1.000] | 0.848 [0.762, 0.906] | 1.000 [1.000, 1.000] | 0.0 % |
| stem | 0.975 [0.896, 1.046] | 1.084 [0.935, 1.240] | 1.000 [0.948, 1.046] | 1.101 [0.967, 1.240] | 0.0 % |
| math | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100.0 % |
| code | 0.906 [0.906, 0.906] | 1.000 [1.000, 1.000] | 0.912 [0.912, 0.912] | 1.000 [1.000, 1.000] | 0.0 % |
| gsm8k | 0.903 [0.886, 0.919] | 1.025 [0.983, 1.057] | 0.938 [0.932, 0.943] | 1.043 [1.034, 1.051] | 0.0 % |
| chat+stem | 0.891 [0.807, 0.987] | 1.037 [0.954, 1.167] | 0.903 [0.810, 1.000] | 1.044 [0.977, 1.167] | 0.0 % |
| all | 0.901 [0.838, 0.971] | 1.024 [0.982, 1.085] | 0.914 [0.848, 0.985] | 1.031 [0.995, 1.093] | 12.5 % |

| set | prompts | used | arm 0 short | arm 0 under 64 tokens | arm 0 wrong | no candidate | sampled arms | short | rejected: completed | rejected: length | rejected: wrong | candidates | duplicate openings per prompt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 2 | 2 | 0 | 0 | 0 | 0 | 16 | 0 | 4 | 0 | 0 | 12 | 0.00 |
| stem | 2 | 2 | 0 | 0 | 0 | 0 | 16 | 0 | 2 | 0 | 0 | 14 | 3.00 |
| math | 1 | 1 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 8 | 7.00 |
| code | 1 | 1 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 8 | 0.00 |
| gsm8k | 2 | 2 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 5 | 0 | 11 | 2.50 |
| chat+stem | 4 | 4 | 0 | 0 | 0 | 0 | 32 | 0 | 6 | 0 | 0 | 26 | 1.50 |
| all | 8 | 8 | 0 | 0 | 0 | 0 | 64 | 0 | 6 | 5 | 0 | 53 | 2.25 |

## Unguarded (all sampled arms that are not short)

| set | prompts used | arm 0 tokens per round | mean sampled vs arm 0 | oracle vs arm 0 | held-out vs arm 0 | held-out, arm 0 a candidate | persistence r |
|---|---|---|---|---|---|---|---|
| chat | 2 | 2.70 | 1.043 [1.032, 1.063] | 1.187 [1.116, 1.312] | 1.144 [1.054, 1.312] | 1.144 [1.054, 1.312] | 0.611 [-0.191, 0.676] |
| stem | 2 | 3.67 | 1.022 [0.993, 1.046] | 1.197 [1.185, 1.209] | 1.118 [1.054, 1.185] | 1.118 [1.054, 1.185] | 0.341 [0.045, 0.550] |
| math | 1 | 9.23 | 0.981 [0.981, 0.981] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| code | 1 | 5.65 | 1.018 [1.018, 1.018] | 1.104 [1.104, 1.104] | 0.929 [0.929, 0.929] | 0.929 [0.929, 0.929] | -0.545 [-0.545, -0.545] |
| gsm8k | 2 | 7.67 | 1.010 [1.002, 1.036] | 1.136 [1.110, 1.151] | 1.008 [0.967, 1.080] | 1.008 [0.967, 1.080] | 0.044 [-0.557, 0.474] |
| chat+stem | 4 | 3.06 | 1.041 [1.009, 1.059] | 1.211 [1.147, 1.280] | 1.146 [1.064, 1.255] | 1.146 [1.064, 1.255] | 0.442 [0.003, 0.611] |
| all | 8 | 4.19 | 1.039 [1.004, 1.062] | 1.156 [1.088, 1.225] | 1.090 [1.003, 1.180] | 1.090 [1.003, 1.180] | 0.027 [-0.421, 0.542] |

| set | oracle: rounds ratio | oracle: length ratio | held-out: rounds ratio | held-out: length ratio | arm 0 at least as good as the best sampled arm |
|---|---|---|---|---|---|
| chat | 0.842 [0.762, 0.896] | 1.000 [1.000, 1.000] | 0.848 [0.762, 0.906] | 1.000 [1.000, 1.000] | 0.0 % |
| stem | 1.044 [1.042, 1.046] | 1.248 [1.240, 1.257] | 1.010 [0.969, 1.046] | 1.166 [1.096, 1.240] | 0.0 % |
| math | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 100.0 % |
| code | 0.906 [0.906, 0.906] | 1.000 [1.000, 1.000] | 0.912 [0.912, 0.912] | 1.000 [1.000, 1.000] | 0.0 % |
| gsm8k | 0.903 [0.886, 0.919] | 1.025 [0.983, 1.057] | 1.021 [0.932, 1.114] | 1.117 [1.051, 1.204] | 0.0 % |
| chat+stem | 0.916 [0.813, 1.044] | 1.109 [1.000, 1.248] | 0.907 [0.810, 1.010] | 1.073 [1.000, 1.167] | 0.0 % |
| all | 0.919 [0.846, 1.000] | 1.062 [1.002, 1.145] | 0.924 [0.855, 1.003] | 1.059 [1.010, 1.126] | 12.5 % |

| set | prompts | used | arm 0 short | arm 0 under 64 tokens | arm 0 wrong | no candidate | sampled arms | short | rejected: completed | rejected: length | rejected: wrong | candidates | duplicate openings per prompt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat | 2 | 2 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 16 | 0.00 |
| stem | 2 | 2 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 16 | 3.00 |
| math | 1 | 1 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 8 | 7.00 |
| code | 1 | 1 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 8 | 0.00 |
| gsm8k | 2 | 2 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 16 | 2.50 |
| chat+stem | 4 | 4 | 0 | 0 | 0 | 0 | 32 | 0 | 0 | 0 | 0 | 32 | 1.50 |
| all | 8 | 8 | 0 | 0 | 0 | 0 | 64 | 0 | 0 | 0 | 0 | 64 | 2.25 |

