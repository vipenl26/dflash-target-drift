# vd-v1 online D0: fixed admission rules against the strict baseline

Generated 2026-10-27 08:19 UTC / 2026-10-27 13:49 IST by `scripts/vd_v1_online_table.py`.

Strict baseline: `results/dflash-baseline-praj`. Rules: `delta-2-k1-m2-ledger` (`results/dflash-vd-v1-delta-2-k1-m2-ledger`), `delta-4-k1-m2-ledger` (`results/dflash-vd-v1-delta-4-k1-m2-ledger`), `delta-1-k0` (`results/dflash-vd-v1-delta-1-k0`).

Ratio = rule tokens per round / strict tokens per round, from the compare file (bootstrap over prompts; conversations stay whole). Rounds ratio = rule verifier rounds / strict rounds; lower is fewer rounds. Length ratio = rule output tokens / strict output tokens. Adm/100 = admissions per 100 committed tokens. Mean omega = verified draft tokens after an admitted mismatch, weighted by admissions. KL-eq/token = minimum-flip KL-equivalent per committed token, weighted by committed tokens. Gain/unit = (ratio - 1) / Adm/100; empty without admissions. Committed = tokens the rule committed. Pooled rows are token-weighted sums over all datasets, not means of per-dataset means.

D0 columns: one-step prediction for the same rule name from `results/vd-v1/d0-omega.json` (cache `cache-dflash-32`, group = dataset, pooled = `all`). The decoder diverges after the first admission, so D0 is the first-round effect only.
D0 prediction not available for: `delta-1-k0` (no rule of that name in the D0 file); those cells stay empty.

## Rule `delta-2-k1-m2-ledger`

| Dataset | Prompts | Strict tok/round | Rule tok/round | Ratio [95% CI] | Rounds ratio [95% CI] | Length ratio [95% CI] | Adm/100 | Mean omega | KL-eq/token | Gain/unit | Committed | D0 ratio | D0 adm/100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gsm8k | 32 | 6.021 | 6.705 | 1.114 [1.069, 1.154] | 0.884 [0.842, 0.927] | 0.984 [0.944, 1.026] | 2.12 | 3.11 | 0.0020 | 0.0536 | 9259 | 1.085 | 1.92 |
| math500 | 32 | 7.418 | 8.257 | 1.113 [1.069, 1.161] | 0.892 [0.855, 0.933] | 0.994 [0.971, 1.017] | 2.22 | 3.42 | 0.0017 | 0.0510 | 14978 | 1.098 | 2.04 |
| humaneval | 32 | 6.540 | 7.460 | 1.141 [1.079, 1.199] | 0.852 [0.795, 0.912] | 0.972 [0.934, 1.010] | 1.78 | 3.15 | 0.0018 | 0.0792 | 12503 | 1.080 | 1.82 |
| mbpp | 32 | 5.506 | 5.949 | 1.080 [1.034, 1.128] | 0.917 [0.848, 0.981] | 0.992 [0.932, 1.042] | 2.06 | 2.84 | 0.0019 | 0.0391 | 8995 | 1.090 | 1.99 |
| mt-bench | 32 | 3.309 | 3.591 | 1.085 [1.045, 1.125] | 0.938 [0.910, 0.965] | 1.015 [0.976, 1.062] | 2.34 | 2.28 | 0.0023 | 0.0364 | 19749 | 1.084 | 2.42 |
| **pooled** | 160 | 5.035 | 5.511 | 1.094 [1.074, 1.115] | 0.909 [0.888, 0.929] | 0.994 [0.975, 1.012] | 2.13 | 2.88 | 0.0020 | 0.0443 | 65484 | 1.088 | 2.03 |

## Rule `delta-4-k1-m2-ledger`

| Dataset | Prompts | Strict tok/round | Rule tok/round | Ratio [95% CI] | Rounds ratio [95% CI] | Length ratio [95% CI] | Adm/100 | Mean omega | KL-eq/token | Gain/unit | Committed | D0 ratio | D0 adm/100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gsm8k | 32 | 6.021 | 6.717 | 1.116 [1.069, 1.171] | 0.901 [0.841, 0.959] | 1.008 [0.962, 1.056] | 2.47 | 3.24 | 0.0046 | 0.0467 | 9464 | 1.105 | 2.37 |
| math500 | 32 | 7.418 | 8.228 | 1.109 [1.063, 1.160] | 0.879 [0.821, 0.928] | 0.975 [0.935, 1.011] | 2.30 | 3.35 | 0.0031 | 0.0475 | 14696 | 1.109 | 2.29 |
| humaneval | 32 | 6.540 | 7.609 | 1.164 [1.104, 1.222] | 0.842 [0.783, 0.900] | 0.981 [0.941, 1.020] | 2.12 | 2.89 | 0.0040 | 0.0772 | 12601 | 1.096 | 2.24 |
| mbpp | 32 | 5.506 | 6.281 | 1.141 [1.097, 1.185] | 0.859 [0.802, 0.915] | 0.981 [0.929, 1.029] | 2.58 | 2.97 | 0.0052 | 0.0544 | 8900 | 1.114 | 2.43 |
| mt-bench | 32 | 3.309 | 3.564 | 1.077 [1.026, 1.118] | 0.927 [0.878, 0.979] | 0.996 [0.946, 1.049] | 2.71 | 2.23 | 0.0055 | 0.0283 | 19362 | 1.096 | 2.76 |
| **pooled** | 160 | 5.035 | 5.557 | 1.104 [1.077, 1.130] | 0.895 [0.867, 0.923] | 0.988 [0.967, 1.008] | 2.45 | 2.84 | 0.0045 | 0.0423 | 65023 | 1.104 | 2.40 |

## Rule `delta-1-k0`

| Dataset | Prompts | Strict tok/round | Rule tok/round | Ratio [95% CI] | Rounds ratio [95% CI] | Length ratio [95% CI] | Adm/100 | Mean omega | KL-eq/token | Gain/unit | Committed | D0 ratio | D0 adm/100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gsm8k | 32 | 6.021 | 6.657 | 1.106 [1.067, 1.149] | 0.904 [0.858, 0.951] | 1.000 [0.963, 1.036] | 2.70 | 1.54 | 0.0010 | 0.0391 | 9406 |  |  |
| math500 | 32 | 7.418 | 8.420 | 1.135 [1.092, 1.183] | 0.880 [0.840, 0.921] | 1.000 [0.987, 1.017] | 3.15 | 1.70 | 0.0011 | 0.0429 | 15071 |  |  |
| humaneval | 32 | 6.540 | 7.167 | 1.096 [1.053, 1.144] | 0.935 [0.891, 0.988] | 1.025 [0.983, 1.072] | 2.49 | 1.66 | 0.0010 | 0.0386 | 13188 |  |  |
| mbpp | 32 | 5.506 | 6.069 | 1.102 [1.059, 1.146] | 0.933 [0.873, 0.991] | 1.028 [0.968, 1.090] | 2.17 | 2.00 | 0.0008 | 0.0470 | 9334 |  |  |
| mt-bench | 32 | 3.309 | 3.698 | 1.117 [1.089, 1.142] | 0.918 [0.891, 0.953] | 1.023 [1.000, 1.053] | 3.78 | 1.00 | 0.0014 | 0.0310 | 19897 |  |  |
| **pooled** | 160 | 5.035 | 5.592 | 1.111 [1.092, 1.129] | 0.915 [0.896, 0.936] | 1.015 [1.000, 1.031] | 3.01 | 1.44 | 0.0011 | 0.0368 | 66896 |  |  |

## Pooled, all rules

| Rule | Prompts | Strict tok/round | Rule tok/round | Ratio [95% CI] | Rounds ratio [95% CI] | Length ratio [95% CI] | Adm/100 | Mean omega | KL-eq/token | Gain/unit | Committed | D0 ratio | D0 adm/100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| delta-2-k1-m2-ledger | 160 | 5.035 | 5.511 | 1.094 [1.074, 1.115] | 0.909 [0.888, 0.929] | 0.994 [0.975, 1.012] | 2.13 | 2.88 | 0.0020 | 0.0443 | 65484 | 1.088 | 2.03 |
| delta-4-k1-m2-ledger | 160 | 5.035 | 5.557 | 1.104 [1.077, 1.130] | 0.895 [0.867, 0.923] | 0.988 [0.967, 1.008] | 2.45 | 2.84 | 0.0045 | 0.0423 | 65023 | 1.104 | 2.40 |
| delta-1-k0 | 160 | 5.035 | 5.592 | 1.111 [1.092, 1.129] | 0.915 [0.896, 0.936] | 1.015 [1.000, 1.031] | 3.01 | 1.44 | 0.0011 | 0.0368 | 66896 |  |  |

## Rounds ratio by dataset (rule rounds / strict rounds, 95% CI; lower is fewer verifier rounds)

| Dataset | delta-2-k1-m2-ledger | delta-4-k1-m2-ledger | delta-1-k0 |
|---|---:|---:|---:|
| gsm8k | 0.884 [0.842, 0.927] | 0.901 [0.841, 0.959] | 0.904 [0.858, 0.951] |
| math500 | 0.892 [0.855, 0.933] | 0.879 [0.821, 0.928] | 0.880 [0.840, 0.921] |
| humaneval | 0.852 [0.795, 0.912] | 0.842 [0.783, 0.900] | 0.935 [0.891, 0.988] |
| mbpp | 0.917 [0.848, 0.981] | 0.859 [0.802, 0.915] | 0.933 [0.873, 0.991] |
| mt-bench | 0.938 [0.910, 0.965] | 0.927 [0.878, 0.979] | 0.918 [0.891, 0.953] |
| **pooled** | 0.909 [0.888, 0.929] | 0.895 [0.867, 0.923] | 0.915 [0.896, 0.936] |
