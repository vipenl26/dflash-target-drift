# levers-v1 report

Built from saved records; see each JSON for settings and per-prompt details.

## E0 headroom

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

## KL calibration against weight quantization

| Reference | Mean KL (all) | Top-10% KL (all) | Argmax flips (all) |
|---|---:|---:|---:|
| bf16_identity | 0.000000 | 0.000000 | 0.00000 |
| int8_channel | 0.005707 | 0.045220 | 0.02759 |
| int4_g128 | 0.248214 | 1.758484 | 0.15148 |
| project_budget | 0.000500 | 0.005000 | - |
| mdpd_selected_adapter | 0.000218 | 0.001557 | 0.00411 |

## Reference pass (original target, development prompts)

| Domain | Prompts | tok/round | Spec tok/s | AR tok/s | Correct | Lossless |
|---|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 109.5 | 25.4 | 8/16 | 9/16 |
| general | 16 | 3.540 | 61.7 | 25.5 | 0/0 | 9/16 |
| math | 16 | 6.460 | 119.4 | 25.5 | 14/16 | 9/16 |
| all | 48 | 5.524 | 94.1 | 25.5 | 22/32 | 27/48 |

## FSD training (fsd-v1)

| Step | Replay tok/round (dev) | Decode tok/round (dev) | Identical outputs | Correct | Train KL |
|---:|---:|---:|---:|---:|---:|
| 0 | 5.206 | 5.298 | 14/18 | 3/12 | - |
| 100 | 5.451 | 5.825 | 3/18 | 4/12 | 0.016961 |
| 200 | 5.369 | 5.783 | 5/18 | 3/12 | 0.001151 |
| 300 | 5.338 | 5.400 | 4/18 | 4/12 | 0.000962 |
| 400 | 5.336 | 5.375 | 4/18 | 3/12 | 0.006397 |

Best: {'step': 200, 'score': 5.782796978914636, 'path': '/home/vipen/Documents/viplol/models/target-drift/levers-v1/fsd-v1/checkpoint-000200', 'kl': 0.001150680215232569}

### FSD paired evaluation (fsd-v1)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/fsd-v1/checkpoint-000200`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.644 | 1.163 | 6.585 | 6.825 | 1.578 | 7 | 0.517 | 8/16 | 8/16 | 0 | 10/16 |
| general | 16 | 3.540 | 3.582 | 1.012 | 3.563 | 3.661 | 1.517 | 4 | 0.426 | 0/0 | 0/0 | 0 | 8/16 |
| math | 16 | 6.460 | 6.554 | 1.015 | 6.548 | 6.512 | 1.487 | 1 | 0.254 | 14/16 | 13/16 | 1 | 7/16 |
| all | 48 | 5.524 | 5.927 | 1.073 | 5.565 | 5.666 | 1.501 | 12 | 0.399 | 22/32 | 21/32 | 1 | 25/48 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.009135 | 0.056404 | 2.7916% |
| code | 1666 | 0.004317 | 0.027714 | 2.5210% |
| language | 3353 | 0.012707 | 0.058878 | 3.5192% |
| math | 4223 | 0.008199 | 0.062626 | 2.3206% |

GPU tenants at the end of this evaluation: ['1711882, 9294 MiB']

## FSD gentle run (fsd-v1-lowlr)

| Step | Replay tok/round (dev) | Decode tok/round (dev) | Identical outputs | Correct | Train KL |
|---:|---:|---:|---:|---:|---:|
| 0 | 5.206 | 5.298 | 14/18 | 3/12 | - |
| 100 | 5.270 | 5.298 | 6/18 | 4/12 | 0.003438 |
| 200 | 5.366 | 5.659 | 6/18 | 3/12 | 0.000693 |

### FSD gentle run paired evaluation (fsd-v1-lowlr)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/fsd-v1-lowlr/checkpoint-000200`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 6.670 | 1.015 | 6.585 | 6.608 | 1.039 | 9 | 0.671 | 8/16 | 8/16 | 0 | 10/16 |
| general | 16 | 3.540 | 3.614 | 1.021 | 3.563 | 3.612 | 1.053 | 4 | 0.574 | 0/0 | 0/0 | 0 | 6/16 |
| math | 16 | 6.460 | 6.470 | 1.002 | 6.548 | 6.482 | 1.027 | 6 | 0.494 | 14/16 | 14/16 | 0 | 8/16 |
| all | 48 | 5.524 | 5.585 | 1.011 | 5.565 | 5.567 | 1.035 | 19 | 0.580 | 22/32 | 22/32 | 0 | 24/48 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.002422 | 0.015376 | 1.6555% |
| code | 1666 | 0.001088 | 0.006921 | 1.5006% |
| language | 3353 | 0.003133 | 0.015077 | 2.2368% |
| math | 4223 | 0.002382 | 0.018170 | 1.2550% |

GPU tenants at the end of this evaluation: ['1722564, 9962 MiB', '1747100, 9294 MiB']

## Paired timing of the selected SLD adapter (shared GPU, matched conditions)

| Domain | Tokens/round ratio | Ref spec tok/s | Adapted spec tok/s | Speed ratio | Ref AR tok/s | Adapted AR tok/s |
|---|---:|---:|---:|---:|---:|---:|
| code | 1.110 | 113.6 | 117.5 | 1.035 | 26.1 | 25.9 |
| general | 0.992 | 63.9 | 63.9 | 1.000 | 26.2 | 27.5 |
| math | 1.036 | 125.2 | 131.1 | 1.047 | 26.4 | 25.9 |
| all | 1.056 | 98.0 | 100.0 | 1.021 | 26.3 | 26.3 |

GPU tenants at the end of the adapted pass: ['1722564, 8722 MiB', '1732039, 9292 MiB']. Timing is provisional under a shared GPU.

## Paired timing of the selected SLD adapter, three repeats (intended exclusive; see tenants and AR control ratio)

| Domain | Tokens/round ratio | Ref spec tok/s | Adapted spec tok/s | Speed ratio | Ref AR tok/s | Adapted AR tok/s | AR control ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 1.110 | 90.5 | 87.1 | 0.963 | 23.0 | 20.8 | 0.903 |
| general | 0.992 | 53.7 | 57.6 | 1.072 | 23.8 | 24.9 | 1.047 |
| math | 1.036 | 110.6 | 114.8 | 1.038 | 24.6 | 23.5 | 0.956 |
| all | 1.056 | 82.6 | 85.3 | 1.033 | 23.9 | 23.1 | 0.968 |

GPU tenants at the end of the adapted pass: ['3660817, 3328 MiB', '3780058, 9292 MiB', '4085363, 2408 MiB']. Bootstrap intervals: scripts/analyze_paired.py.

## SLD round 1 collection

Prompts: 304; reasons: {'improved': 208, 'no-correct-candidate': 33, 'greedy-incorrect': 23, 'greedy-kept': 40}; mean greedy tok/round 6.337; mean selected tok/round 7.708.

## SLD round 1 training (sld-v1-r1)

Baseline dev decode: 5.298 tok/round; final: 5.668 tok/round; identical outputs 4/18; correct 4/12; train KL 0.001182.

### SLD paired evaluation (sld-v1-r1)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-r1/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.293 | 1.110 | 6.585 | 6.585 | 1.566 | 7 | 0.474 | 8/16 | 9/16 | 0 | 13/16 |
| general | 16 | 3.540 | 3.512 | 0.992 | 3.563 | 3.563 | 1.464 | 5 | 0.497 | 0/0 | 0/0 | 0 | 6/16 |
| math | 16 | 6.460 | 6.695 | 1.036 | 6.548 | 6.548 | 1.595 | 1 | 0.292 | 14/16 | 15/16 | 0 | 6/16 |
| all | 48 | 5.524 | 5.833 | 1.056 | 5.565 | 5.565 | 1.527 | 13 | 0.421 | 22/32 | 24/32 | 0 | 25/48 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.002864 | 0.015408 | 1.7420% |
| code | 1666 | 0.001627 | 0.008633 | 1.5006% |
| language | 3353 | 0.002753 | 0.010443 | 2.2368% |
| math | 4223 | 0.003440 | 0.021263 | 1.4445% |

GPU tenants at the end of this evaluation: ['3238924, 9288 MiB']

## SLD round 2 collection

Prompts: 504; reasons: {'improved': 385, 'no-correct-candidate': 44, 'greedy-incorrect': 36, 'greedy-kept': 39}; mean greedy tok/round 6.541; mean selected tok/round 8.094.

## SLD round 2 training (sld-v1-r2)

Baseline dev decode: 5.668 tok/round; final: 5.524 tok/round; identical outputs 5/18; correct 4/12; train KL 0.002822.

### SLD paired evaluation (sld-v1-r2)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-r2/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.321 | 1.114 | 6.585 | 6.585 | 1.022 | 7 | 0.483 | 8/16 | 8/16 | 0 | 10/16 |
| general | 16 | 3.540 | 3.556 | 1.005 | 3.563 | 3.563 | 0.989 | 6 | 0.539 | 0/0 | 0/0 | 0 | 9/16 |
| math | 16 | 6.460 | 6.453 | 0.999 | 6.548 | 6.548 | 1.018 | 0 | 0.134 | 14/16 | 14/16 | 0 | 8/16 |
| all | 48 | 5.524 | 5.777 | 1.046 | 5.565 | 5.565 | 0.998 | 13 | 0.385 | 22/32 | 22/32 | 0 | 27/48 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.011471 | 0.068512 | 3.3002% |
| code | 1666 | 0.006116 | 0.031979 | 2.1008% |
| language | 3353 | 0.006988 | 0.027013 | 3.5192% |
| math | 4223 | 0.017142 | 0.103029 | 3.5993% |

GPU tenants at the end of this evaluation: ['3242333, 12384 MiB', '1634628, 9290 MiB']

## SLD variant sld-v1-fresh-pref-mid

Objective: pref; LoRA preset: mid; layers 26-35 on ['o_proj', 'down_proj']; trainable parameters 3031040; steps 499; LR 0.0001; epochs 3; selected 1332; pref {'beta': 1.0, 'trajectory_anchor_weight': 1.0, 'deviating_ce_weight': 0.0}.

Dev check (18 prompts): baseline 5.298 -> final 5.757 tok/round; identical 5/18; correct 4/12; anchor KL 0.002171.

### Paired evaluation with the official-format development group (sld-v1-fresh-pref-mid, 96 prompts)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-fresh-pref-mid/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.282 | 1.108 | 6.585 | 6.730 | 1.013 | 2 | 0.230 | 8/16 | 9/16 | 0 | 12/16 |
| code-official | 32 | 6.311 | 6.206 | 0.983 | 6.418 | 6.383 | 0.708 | 3 | 0.272 | 18/32 | 20/32 | 0 | 12/32 |
| general | 16 | 3.540 | 3.549 | 1.003 | 3.563 | 3.569 | 0.948 | 7 | 0.617 | 0/0 | 0/0 | 0 | 7/16 |
| math | 16 | 6.460 | 6.585 | 1.019 | 6.548 | 6.401 | 0.939 | 0 | 0.048 | 14/16 | 14/16 | 0 | 6/16 |
| math-extra | 16 | 7.455 | 7.702 | 1.033 | 7.754 | 7.800 | 0.913 | 0 | 0.083 | 6/16 | 8/16 | 0 | 3/16 |
| all | 96 | 6.108 | 6.255 | 1.024 | 6.214 | 6.211 | 0.873 | 12 | 0.254 | 46/80 | 51/80 | 0 | 40/96 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.009996 | 0.059488 | 2.3696% |
| code | 1666 | 0.009779 | 0.049000 | 2.7011% |
| language | 3353 | 0.003857 | 0.013154 | 1.7298% |
| math | 4223 | 0.014955 | 0.084902 | 2.7469% |

GPU tenants at the end of this evaluation: ['3855840, 9312 MiB']

## SLD variant sld-v1-fresh-sft-narrow

Objective: sft; LoRA preset: narrow; layers 34-35 on ['o_proj', 'down_proj']; trainable parameters 606208; steps 499; LR 0.0001; epochs 3; selected 1332; pref None.

Dev check (18 prompts): baseline 5.298 -> final 5.434 tok/round; identical 6/18; correct 3/12; anchor KL 0.001916.

### Paired evaluation with the official-format development group (sld-v1-fresh-sft-narrow, 96 prompts)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-fresh-sft-narrow/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 6.482 | 0.986 | 6.585 | 6.585 | 0.699 | 5 | 0.413 | 8/16 | 8/16 | 0 | 9/16 |
| code-official | 32 | 6.311 | 6.252 | 0.991 | 6.418 | 6.418 | 0.551 | 1 | 0.335 | 18/32 | 18/32 | 0 | 14/32 |
| general | 16 | 3.540 | 3.471 | 0.980 | 3.563 | 3.563 | 0.718 | 7 | 0.581 | 0/0 | 0/0 | 0 | 8/16 |
| math | 16 | 6.460 | 6.619 | 1.025 | 6.548 | 6.548 | 0.752 | 0 | 0.119 | 14/16 | 15/16 | 0 | 8/16 |
| math-extra | 16 | 7.455 | 7.471 | 1.002 | 7.754 | 7.754 | 0.886 | 1 | 0.174 | 6/16 | 8/16 | 1 | 5/16 |
| all | 96 | 6.108 | 6.091 | 0.997 | 6.214 | 6.214 | 0.695 | 14 | 0.326 | 46/80 | 49/80 | 1 | 44/96 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.012319 | 0.074501 | 3.4625% |
| code | 1666 | 0.008351 | 0.047469 | 2.7611% |
| language | 3353 | 0.008299 | 0.035687 | 3.4894% |
| math | 4223 | 0.017076 | 0.109062 | 3.7177% |

GPU tenants at the end of this evaluation: ['3704082, 9312 MiB']

## SLD variant sld-v1-pref-mid

Objective: pref; LoRA preset: mid; layers 26-35 on ['o_proj', 'down_proj']; trainable parameters 3031040; steps 101; LR 0.0001; epochs 3; selected 271; pref {'beta': 1.0, 'trajectory_anchor_weight': 1.0, 'deviating_ce_weight': 0.0}.

Dev check (18 prompts): baseline 5.298 -> final 5.744 tok/round; identical 5/18; correct 3/12; anchor KL 0.000868.

### Paired evaluation (sld-v1-pref-mid)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-pref-mid/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.387 | 1.124 | 6.585 | 6.757 | 0.886 | 6 | 0.401 | 8/16 | 8/16 | 0 | 12/16 |
| general | 16 | 3.540 | 3.491 | 0.986 | 3.563 | 3.594 | 0.773 | 6 | 0.561 | 0/0 | 0/0 | 0 | 4/16 |
| math | 16 | 6.460 | 6.791 | 1.051 | 6.548 | 6.521 | 1.026 | 0 | 0.124 | 14/16 | 14/16 | 0 | 6/16 |
| all | 48 | 5.524 | 5.890 | 1.066 | 5.565 | 5.624 | 0.856 | 12 | 0.362 | 22/32 | 22/32 | 0 | 22/48 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.003524 | 0.019390 | 1.4932% |
| code | 1666 | 0.002086 | 0.010462 | 1.2605% |
| language | 3353 | 0.002412 | 0.008189 | 1.6701% |
| math | 4223 | 0.004974 | 0.028819 | 1.4445% |

GPU tenants at the end of this evaluation: ['3660817, 3574 MiB', '346078, 9290 MiB']

### Paired evaluation with the official-format development group (sld-v1-pref-mid, 96 prompts)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-pref-mid/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.387 | 1.124 | 6.585 | 6.757 | 0.881 | 6 | 0.401 | 8/16 | 8/16 | 0 | 12/16 |
| code-official | 32 | 6.311 | 6.341 | 1.005 | 6.418 | 6.408 | 0.635 | 4 | 0.401 | 18/32 | 19/32 | 0 | 13/32 |
| general | 16 | 3.540 | 3.491 | 0.986 | 3.563 | 3.594 | 0.901 | 6 | 0.561 | 0/0 | 0/0 | 0 | 4/16 |
| math | 16 | 6.460 | 6.791 | 1.051 | 6.548 | 6.521 | 0.943 | 0 | 0.124 | 14/16 | 14/16 | 0 | 6/16 |
| math-extra | 16 | 7.455 | 7.323 | 0.982 | 7.754 | 7.752 | 0.730 | 0 | 0.166 | 6/16 | 6/16 | 1 | 3/16 |
| all | 96 | 6.108 | 6.279 | 1.028 | 6.214 | 6.240 | 0.775 | 16 | 0.342 | 46/80 | 47/80 | 1 | 38/96 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.003524 | 0.019390 | 1.4932% |
| code | 1666 | 0.002086 | 0.010462 | 1.2605% |
| language | 3353 | 0.002412 | 0.008189 | 1.6701% |
| math | 4223 | 0.004974 | 0.028819 | 1.4445% |

GPU tenants at the end of this evaluation: ['3934009, 9310 MiB', '3969332, 1942 MiB', '3969721, 1322 MiB']

## SLD variant sld-v1-pref-narrow

Objective: pref; LoRA preset: narrow; layers 34-35 on ['o_proj', 'down_proj']; trainable parameters 606208; steps 101; LR 0.0001; epochs 3; selected 271; pref {'beta': 1.0, 'trajectory_anchor_weight': 1.0, 'deviating_ce_weight': 0.0}.

Dev check (18 prompts): baseline 5.298 -> final 5.643 tok/round; identical 6/18; correct 3/12; anchor KL 0.001053.

### Paired evaluation (sld-v1-pref-narrow)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-pref-narrow/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.126 | 1.084 | 6.585 | 6.585 | 1.044 | 6 | 0.474 | 8/16 | 9/16 | 0 | 9/16 |
| general | 16 | 3.540 | 3.706 | 1.047 | 3.563 | 3.563 | 1.063 | 5 | 0.537 | 0/0 | 0/0 | 0 | 6/16 |
| math | 16 | 6.460 | 6.658 | 1.031 | 6.548 | 6.548 | 1.136 | 0 | 0.227 | 14/16 | 15/16 | 0 | 10/16 |
| all | 48 | 5.524 | 5.830 | 1.055 | 5.565 | 5.565 | 1.071 | 11 | 0.413 | 22/32 | 24/32 | 0 | 25/48 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.004459 | 0.021605 | 1.3092% |
| code | 1666 | 0.002652 | 0.013007 | 1.6807% |
| language | 3353 | 0.004339 | 0.015238 | 1.5508% |
| math | 4223 | 0.005267 | 0.028711 | 0.9709% |

GPU tenants at the end of this evaluation: ['3660817, 3574 MiB', '429, 9292 MiB', '87158, 2456 MiB']

## SLD variant sld-v1-pref-smoke

Objective: pref; LoRA preset: mid; layers 26-35 on ['o_proj', 'down_proj']; trainable parameters 3031040; steps 4; LR 0.0001; epochs 1; selected 4; pref {'beta': 1.0, 'trajectory_anchor_weight': 1.0, 'deviating_ce_weight': 0.0}.

Dev check (18 prompts): baseline 3.237 -> final 3.237 tok/round; identical 0/3; correct 0/2; anchor KL 0.000587.

## SLD variant sld-v1-r1-narrow-long

Objective: sft; LoRA preset: narrow; layers 34-35 on ['o_proj', 'down_proj']; trainable parameters 606208; steps 271; LR 0.0003; epochs 8; selected 271; pref None.

Dev check (18 prompts): baseline 5.298 -> final 5.641 tok/round; identical 2/18; correct 5/12; anchor KL 0.000947.

## SLD variant sld-v1-r1-wide-diverged

Objective: sft; LoRA preset: wide; layers 0-35 on ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']; trainable parameters 33030144; steps 101; LR 0.0001; epochs 3; selected 271; pref None.

## SLD variant sld-v1-r1-wide-oom1

Objective: sft; LoRA preset: wide; layers 0-35 on ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']; trainable parameters 33030144; steps 101; LR 0.0001; epochs 3; selected 271; pref None.

## SLD variant sld-v1-r1-wide2

Objective: sft; LoRA preset: wide; layers 0-35 on ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']; trainable parameters 33030144; steps 101; LR 5e-05; epochs 3; selected 271; pref None.

Dev check (18 prompts): baseline 5.298 -> final 5.732 tok/round; identical 6/18; correct 3/12; anchor KL 0.004004.

## SLD variant sld-v1-sft-mid

Objective: sft; LoRA preset: mid; layers 26-35 on ['o_proj', 'down_proj']; trainable parameters 3031040; steps 101; LR 0.0001; epochs 3; selected 271; pref None.

Dev check (18 prompts): baseline 5.298 -> final 5.808 tok/round; identical 4/18; correct 4/12; anchor KL 0.001555.

### Paired evaluation (sld-v1-sft-mid)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-sft-mid/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 6.861 | 1.044 | 6.585 | 6.640 | 1.231 | 7 | 0.485 | 8/16 | 9/16 | 0 | 11/16 |
| general | 16 | 3.540 | 3.626 | 1.024 | 3.563 | 3.579 | 1.373 | 8 | 0.615 | 0/0 | 0/0 | 0 | 8/16 |
| math | 16 | 6.460 | 6.553 | 1.014 | 6.548 | 6.542 | 1.417 | 0 | 0.167 | 14/16 | 15/16 | 0 | 6/16 |
| all | 48 | 5.524 | 5.680 | 1.028 | 5.565 | 5.587 | 1.349 | 15 | 0.422 | 22/32 | 24/32 | 0 | 25/48 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.002996 | 0.019608 | 1.9260% |
| code | 1666 | 0.001342 | 0.008123 | 1.3806% |
| language | 3353 | 0.002035 | 0.008812 | 2.2070% |
| math | 4223 | 0.004411 | 0.030336 | 1.9181% |

GPU tenants at the end of this evaluation: ['598924, 9288 MiB', '598999, 5126 MiB']

## SLD variant sld-v1-smoke

Objective: sft; LoRA preset: None; layers 34-35 on ['o_proj', 'down_proj']; trainable parameters 606208; steps 2; LR 0.0001; epochs 1; selected 2; pref None.

Dev check (18 prompts): baseline 3.237 -> final 3.237 tok/round; identical 0/3; correct 0/2; anchor KL 0.000015.

### Paired evaluation with the official-format development group (sld-v1-r1, 96 prompts)

Adapter: `/home/vipen/Documents/viplol/models/target-drift/levers-v1/sld-v1-r1/adapter`

| Domain | Prompts | Ref tok/round | Adapted tok/round | Ratio | Ref replay | Adapted replay | Spec speed ratio (provisional) | Identical outputs | Mean common prefix | Ref correct | Adapted correct | Regressions | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 16 | 6.572 | 7.293 | 1.110 | 6.585 | 6.585 | 0.844 | 7 | 0.474 | 8/16 | 9/16 | 0 | 13/16 |
| code-official | 32 | 6.311 | 6.343 | 1.005 | 6.418 | 6.418 | 0.723 | 6 | 0.527 | 18/32 | 19/32 | 0 | 10/32 |
| general | 16 | 3.540 | 3.512 | 0.992 | 3.563 | 3.563 | 0.871 | 5 | 0.497 | 0/0 | 0/0 | 0 | 6/16 |
| math | 16 | 6.460 | 6.695 | 1.036 | 6.548 | 6.548 | 1.024 | 1 | 0.292 | 14/16 | 15/16 | 0 | 6/16 |
| math-extra | 16 | 7.455 | 7.374 | 0.989 | 7.754 | 7.754 | 0.821 | 0 | 0.174 | 6/16 | 7/16 | 1 | 5/16 |
| all | 96 | 6.108 | 6.260 | 1.025 | 6.214 | 6.214 | 0.838 | 19 | 0.415 | 46/80 | 50/80 | 1 | 40/96 |

Drift (unmerged_peft_vs_disabled_adapter):

| Domain | Tokens | Mean KL | Top-10% KL | Argmax flips |
|---|---:|---:|---:|---:|
| all | 9242 | 0.002864 | 0.015408 | 1.7420% |
| code | 1666 | 0.001627 | 0.008633 | 1.5006% |
| language | 3353 | 0.002753 | 0.010443 | 2.2368% |
| math | 4223 | 0.003440 | 0.021263 | 1.4445% |

GPU tenants at the end of this evaluation: ['3900794, 9314 MiB', '3933552, 1942 MiB', '3933808, 1422 MiB']

## Final selection

Rule: {'regressions': 0, 'correct_at_least_reference': True, 'drift_limit': 0.0057, 'objective': 'max tokens_per_round_ratio over all prompts'}

| Candidate | All ratio | Code | Math | General | Correct | Regressions | Drift | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sld-v1-fresh-sft-narrow | 0.997 | 0.986 | 1.025 | 0.980 | 46 -> 49 | 1 | 0.0123 | no |
| sld-v1-fresh-pref-mid | 1.024 | 1.108 | 1.019 | 1.003 | 46 -> 51 | 0 | 0.0100 | no |
| sld-v1-r1 | 1.025 | 1.110 | 1.036 | 0.992 | 46 -> 50 | 1 | 0.0029 | no |
| sld-v1-pref-mid | 1.028 | 1.124 | 1.051 | 0.986 | 46 -> 47 | 1 | 0.0035 | no |

Selected: none

## Collection sld-v1-collect-fresh

| Source | Prompts | Greedy correct | Improved | Greedy incorrect, fixed | No correct candidate | Mean greedy tok/round | Mean selected tok/round |
|---|---:|---:|---:|---:|---:|---:|---:|
| gsm8k | 600 | 531 | 507 | 26 | 43 | 6.473 | 8.149 |
| math | 400 | 177 | 165 | 35 | 188 | 7.765 | 8.719 |
| mbpp-full | 254 | 144 | 93 | 19 | 91 | 5.971 | 6.715 |

## Collection sld-v1-collect-official

| Source | Prompts | Greedy correct | Improved | Greedy incorrect, fixed | No correct candidate | Mean greedy tok/round | Mean selected tok/round |
|---|---:|---:|---:|---:|---:|---:|---:|
| mbpp-official | 241 | 110 | 95 | 19 | 112 | 5.812 | 6.652 |

## Collection sld-v1-collect-r2-narrow-partial

| Source | Prompts | Greedy correct | Improved | Greedy incorrect, fixed | No correct candidate | Mean greedy tok/round | Mean selected tok/round |
|---|---:|---:|---:|---:|---:|---:|---:|
| mbpp | 4 | 1 | 1 | 1 | 2 | 7.124 | 7.763 |

