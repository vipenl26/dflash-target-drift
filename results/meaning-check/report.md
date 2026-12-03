# Meaning check of the D1 branches

Judge Qwen3-4B, judged same when score > 0.0. Rows 10212.

Judge against 100 hand labels: AUC 0.805, accuracy 0.59 (hand same 73, judge same 34, both 33).

| Tier (gap nats) | Branches | Judged same | Harm rate same / different | Net d_correct pts same / different | value_k8 same / different |
|---|---:|---:|---:|---:|---:|
| 0 (0-1) | 2981 | 28% | 0.019 / 0.038 | +1.85 / -0.15 | 4.73 / 6.19 |
| 1 (1-2) | 2511 | 26% | 0.016 / 0.021 | +0.68 / +1.25 | 3.22 / 4.27 |
| 2 (2-4) | 2524 | 27% | 0.016 / 0.041 | +1.49 / -1.05 | 2.87 / 4.51 |
| 3 (4-8) | 2196 | 22% | 0.028 / 0.017 | +0.29 / +0.35 | 3.11 / 4.08 |

Main comparison (difference, 95 % bootstrap interval over prompts):

- tier3_same_minus_delta4 harm_rate: -0.0007 [-0.0209, +0.0220]
- tier3_same_minus_delta4 net_d_correct_pts: -0.1210 [-2.2669, +2.2338]
- tier3_same_minus_delta4 value_k8: -1.7625 [-2.9422, -0.5769]
- tier3_same_minus_tier3_different harm_rate: +0.0110 [-0.0138, +0.0399]
- tier3_same_minus_tier3_different net_d_correct_pts: -0.0693 [-2.8720, +2.6268]
- tier3_same_minus_tier3_different value_k8: -0.9749 [-2.4320, +0.3936]
- all_different_minus_same harm_rate: +0.0122 [-0.0099, +0.0287]
- all_different_minus_same net_d_correct_pts: -1.2334 [-3.0420, +0.6361]
- all_different_minus_same value_k8: +1.2653 [+0.2943, +2.0938]
- delta4_range_different_minus_same harm_rate: +0.0164 [-0.0029, +0.0340]
- delta4_range_different_minus_same net_d_correct_pts: -1.4394 [-3.2355, +0.5957]
- delta4_range_different_minus_same value_k8: +1.3526 [+0.3426, +2.3840]
