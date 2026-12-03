# Meaning check of the D1 branches

Judge Qwen3-4B, judged same when score > -12.875. Rows 10212.

Judge against 100 hand labels: AUC 0.805, accuracy 0.78 (hand same 73, judge same 73, both 62).

| Tier (gap nats) | Branches | Judged same | Harm rate same / different | Net d_correct pts same / different | value_k8 same / different |
|---|---:|---:|---:|---:|---:|
| 0 (0-1) | 2981 | 76% | 0.035 / 0.024 | +0.73 / -0.59 | 5.52 / 6.60 |
| 1 (1-2) | 2511 | 74% | 0.020 / 0.015 | +0.66 / +2.37 | 3.67 / 4.97 |
| 2 (2-4) | 2524 | 71% | 0.031 / 0.043 | -0.30 / -0.54 | 3.49 / 5.52 |
| 3 (4-8) | 2196 | 67% | 0.018 / 0.022 | +0.79 / -0.59 | 3.62 / 4.37 |

Main comparison (difference, 95 % bootstrap interval over prompts):

- tier3_same_minus_delta4 harm_rate: -0.0105 [-0.0211, +0.0000]
- tier3_same_minus_delta4 net_d_correct_pts: +0.3850 [-0.7476, +1.5627]
- tier3_same_minus_delta4 value_k8: -1.2478 [-2.2143, -0.1953]
- tier3_same_minus_tier3_different harm_rate: -0.0041 [-0.0216, +0.0136]
- tier3_same_minus_tier3_different net_d_correct_pts: +1.3781 [-0.3288, +3.0081]
- tier3_same_minus_tier3_different value_k8: -0.7467 [-2.1829, +0.7959]
- all_different_minus_same harm_rate: -0.0020 [-0.0198, +0.0153]
- all_different_minus_same net_d_correct_pts: -0.4268 [-1.8910, +1.1514]
- all_different_minus_same value_k8: +1.1704 [+0.1969, +2.2139]
- delta4_range_different_minus_same harm_rate: -0.0028 [-0.0248, +0.0169]
- delta4_range_different_minus_same net_d_correct_pts: -0.2252 [-2.0291, +1.5982]
- delta4_range_different_minus_same value_k8: +1.3216 [+0.1048, +2.4451]
