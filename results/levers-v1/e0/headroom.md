# E0 headroom: sequence-level and feature-side drift

Tokens per round = output tokens / decoder rounds. The decode speed ratio of two trajectories is approximately the ratio of their tokens per round when round time is constant.

## E0a sequence-level oracle (training-partition prompts)

| Domain | Prompts | Greedy tok/round | Greedy correct | Best correct tok/round | Oracle ratio | Prompts with gain >= 0.5 | Best relaxed gain | Best sample gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 32 | 6.0457 | 0.5 | 6.9373 | 1.1475 | 13 | 0.6338 | 0.4203 |
| general | 16 | 2.9839 | None | 3.6237 | 1.2144 | 11 | 0.6116 | 0.171 |
| math | 40 | 6.1364 | 0.975 | 7.7621 | 1.2649 | 37 | 1.7 | 0.6993 |

Per generator (mean over candidates): tokens per round, gain over greedy, correctness rate, length ratio, non-greedy tokens per 100, mean log-probability.

### code

| Generator | n | tok/round | gain | correct | completed | length ratio | non-greedy/100 | mean logp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 32 | 6.0457 | 0.0 | 0.5 | 0.9688 | 1.0 | 0.1952 | -0.0487 |
| relaxed-0.5 | 32 | 6.1298 | 0.0842 | 0.5 | 0.9688 | 1.0582 | 0.93 | -0.0514 |
| relaxed-1.0 | 32 | 6.3425 | 0.2968 | 0.4688 | 0.9688 | 1.0567 | 1.6664 | -0.0551 |
| relaxed-2.0 | 32 | 6.4598 | 0.4142 | 0.5 | 1.0 | 1.0456 | 2.2652 | -0.0652 |
| relaxed-4.0 | 32 | 6.6995 | 0.6538 | 0.5625 | 0.9688 | 1.0707 | 3.898 | -0.1183 |
| sample-T0.7 | 128 | 5.8709 | -0.1747 | 0.4688 | 0.9141 | 1.108 | 2.157 | -0.0665 |
| sample-T1.0 | 128 | 5.8919 | -0.1538 | 0.4531 | 0.8516 | 1.1642 | 3.3755 | -0.0978 |

Selection reasons: {'greedy-incorrect': 7, 'greedy-kept': 6, 'improved': 10, 'no-correct-candidate': 9}; selected tokens per round: 6.4626.

### general

| Generator | n | tok/round | gain | correct | completed | length ratio | non-greedy/100 | mean logp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 16 | 2.9839 | 0.0 | None | 0.6875 | 1.0 | 0.3336 | -0.1398 |
| relaxed-0.5 | 16 | 3.1255 | 0.1416 | None | 0.6875 | 1.0165 | 1.7351 | -0.1489 |
| relaxed-1.0 | 16 | 3.2077 | 0.2238 | None | 0.6875 | 1.0024 | 2.8974 | -0.1527 |
| relaxed-2.0 | 16 | 3.3055 | 0.3216 | None | 0.6875 | 0.9938 | 6.0831 | -0.2088 |
| relaxed-4.0 | 16 | 3.5861 | 0.6022 | None | 0.6875 | 0.991 | 10.5305 | -0.3522 |
| sample-T0.7 | 64 | 2.881 | -0.1029 | None | 0.7031 | 1.0348 | 7.0193 | -0.223 |
| sample-T1.0 | 64 | 2.8714 | -0.1125 | None | 0.6719 | 1.0086 | 9.676 | -0.3113 |

Selection reasons: {'greedy-kept': 16}; selected tokens per round: 2.9839.

### math

| Generator | n | tok/round | gain | correct | completed | length ratio | non-greedy/100 | mean logp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 40 | 6.1364 | 0.0 | 0.975 | 1.0 | 1.0 | 0.1702 | -0.055 |
| relaxed-0.5 | 40 | 6.5359 | 0.3995 | 0.95 | 1.0 | 0.9905 | 1.1539 | -0.0607 |
| relaxed-1.0 | 40 | 6.9485 | 0.8121 | 0.975 | 1.0 | 1.0251 | 2.2561 | -0.0706 |
| relaxed-2.0 | 40 | 7.333 | 1.1966 | 0.95 | 0.975 | 1.045 | 3.5161 | -0.0917 |
| relaxed-4.0 | 40 | 7.6816 | 1.5451 | 0.95 | 0.975 | 1.0165 | 5.5289 | -0.1542 |
| sample-T0.7 | 160 | 6.1055 | -0.0309 | 0.9313 | 0.9688 | 1.0174 | 2.9636 | -0.0865 |
| sample-T1.0 | 160 | 5.966 | -0.1704 | 0.925 | 0.975 | 1.0353 | 4.2419 | -0.1158 |

Selection reasons: {'greedy-kept': 2, 'improved': 37, 'no-correct-candidate': 1}; selected tokens per round: 7.7827.

## E0b feature-side probe (bounded perturbation of drafter inputs, greedy trajectories)


The probe perturbs the concatenated tap features directly. It is an upper bound for feature-side drift; LoRA must realize the change through the network and keep the target output.

KL calibration is reported separately in calibration.json when available.
