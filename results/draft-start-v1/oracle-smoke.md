# draft-start-v1: offline oracle and rule analysis (smoke set)

Created: 2026-12-02 14:39:56 IST. Script: `scripts/draft_start_oracle.py`.
Input table sha256: `f400c638ddd201bd`. Prompts sha256: `a87fa2e6ee2581c3`. Block size: 16.

This analysis is offline. It uses the saved proposals of the frozen DFlash drafter. It measures rounds, not time. Oracle rows use the future target output. They show an upper reference, not an achieved speed.

Smoke set: the numbers check the pipeline. They are not a decision. There is no grid selection and no gate.

## Counting rules

- One round is one target verify pass.
- N is the terminal position: L-1 for a text that ends with a stop token, L for a text at the cap.
- Tokens per round = sum of N over texts / rounds. All methods use this count.
- Speed factor = normal rounds / method rounds (ratio of sums). It assumes a constant cost per round.
- Modeled factor: a round with k drafter calls costs 1 + r(k-1). The model ignores verify-width costs. Real costs need a timing run in an exclusive GPU window.
- 95 % interval: paired bootstrap over prompts, 2000 resamples, seed 17.

## All smoke prompts: 8 prompts, 7 with a stop token, 1 at the cap

Normal DFlash: 5.035 tokens per round (5.050 with the ov_t count of accepted + 1).

| Method | Type | Rounds | Tokens/round | Speed factor | 95 % interval | Calls/round | Verify/round | Modeled r=0.2 |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `normal` | baseline | 481 | 5.035 | 1.000 | [1.000, 1.000] | 1.00 | 15.7 | 1.000 |
| `oracle_retained_small` | oracle (not deployable) | 464 | 5.220 | 1.037 | [1.020, 1.059] | 1.00 | 15.6 | 1.037 |
| `oracle_retained_d01` | oracle (not deployable) | 469 | 5.164 | 1.026 | [1.014, 1.042] | 1.00 | 15.6 | 1.026 |
| `oracle_retained_full` | oracle (not deployable) | 452 | 5.358 | 1.064 | [1.041, 1.095] | 1.00 | 15.5 | 1.064 |
| `oracle_restart_full` | oracle (not deployable) | 465 | 5.209 | 1.034 | [1.011, 1.067] | 1.00 | 15.7 | 1.034 |
| `oracle_restart_restricted` | oracle (not deployable) | 468 | 5.175 | 1.028 | [1.009, 1.055] | 1.00 | 15.7 | 1.028 |
| `oracle_myopic_small` | oracle (not deployable) | 466 | 5.197 | 1.032 | [1.015, 1.055] | 1.00 | 15.6 | 1.032 |
| `fixed_d1` | deployable rule (control) | 664 | 3.648 | 0.724 | [0.705, 0.751] | 1.00 | 14.7 | 0.724 |
| `fixed_d2` | deployable rule (control) | 787 | 3.078 | 0.611 | [0.593, 0.640] | 1.00 | 13.8 | 0.611 |
| `fixed_d4` | deployable rule (control) | 1053 | 2.300 | 0.457 | [0.436, 0.475] | 1.00 | 11.9 | 0.457 |
| `width_d1` | deployable rule (control) | 482 | 5.025 | 0.998 | [0.993, 1.000] | 1.00 | 14.7 | 0.998 |
| `width_d2` | deployable rule (control) | 488 | 4.963 | 0.986 | [0.968, 0.997] | 1.00 | 13.8 | 0.986 |
| `width_d4` | deployable rule (control) | 497 | 4.873 | 0.968 | [0.937, 0.988] | 1.00 | 11.9 | 0.968 |
| `tree_union_small` | deployable rule (control) | 466 | 5.197 | 1.032 | [1.015, 1.055] | 2.96 | 43.6 | 0.741 |
| `random_small` | deployable rule (control) | 626 | 3.870 | 0.769 | [0.751, 0.791] | 1.00 | 14.7 | 0.769 |
| `recent_acc_d1_k0` | deployable rule | 533 | 4.544 | 0.902 | [0.887, 0.929] | 1.00 | 15.4 | 0.902 |
| `recent_acc_d1_k1` | deployable rule | 576 | 4.205 | 0.835 | [0.817, 0.867] | 1.00 | 15.2 | 0.835 |
| `recent_acc_d1_k2` | deployable rule | 600 | 4.037 | 0.802 | [0.786, 0.831] | 1.00 | 15.1 | 0.802 |
| `recent_acc_d1_k3` | deployable rule | 614 | 3.945 | 0.783 | [0.766, 0.815] | 1.00 | 15.0 | 0.783 |
| `recent_acc_d1_k5` | deployable rule | 635 | 3.814 | 0.757 | [0.743, 0.780] | 1.00 | 14.9 | 0.757 |
| `recent_acc_d2_k0` | deployable rule | 575 | 4.212 | 0.837 | [0.787, 0.898] | 1.00 | 15.0 | 0.837 |
| `recent_acc_d2_k1` | deployable rule | 646 | 3.749 | 0.745 | [0.703, 0.814] | 1.00 | 14.6 | 0.745 |
| `recent_acc_d2_k2` | deployable rule | 695 | 3.485 | 0.692 | [0.662, 0.756] | 1.00 | 14.3 | 0.692 |
| `recent_acc_d2_k3` | deployable rule | 717 | 3.378 | 0.671 | [0.638, 0.742] | 1.00 | 14.2 | 0.671 |
| `recent_acc_d2_k5` | deployable rule | 744 | 3.255 | 0.647 | [0.621, 0.704] | 1.00 | 14.1 | 0.647 |
| `overlap_v1` | deployable rule | 568 | 4.264 | 0.847 | [0.802, 0.883] | 2.97 | 14.7 | 0.607 |
| `overlap_v2` | deployable rule | 567 | 4.272 | 0.848 | [0.808, 0.881] | 2.88 | 14.8 | 0.616 |
| `overlap_v3` | deployable rule | 552 | 4.388 | 0.871 | [0.834, 0.904] | 2.97 | 15.1 | 0.625 |
| `confidence_h1` | deployable rule | 506 | 4.787 | 0.951 | [0.932, 0.970] | 2.97 | 15.4 | 0.682 |
| `confidence_h2` | deployable rule | 505 | 4.796 | 0.952 | [0.942, 0.962] | 2.97 | 15.3 | 0.684 |
| `confidence_h4` | deployable rule | 500 | 4.844 | 0.962 | [0.943, 0.992] | 2.97 | 15.3 | 0.690 |

Gate (plan section 11, pilot split): round reduction below 5 % = stop; 5 to 10 % = small selector test only; 10 % or more with a modeled factor above 1 at r = 0.2 = online pilot. Verify/round is the number of target tokens per verify pass. The modeled factor does not use it.

### Per-prompt speed factor (all)

| Method | Prompts | Min | Q25 | Median | Q75 | Max | Worse than normal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle_retained_small` | 8 | 1.000 | 1.029 | 1.049 | 1.057 | 1.073 | 0 |
| `oracle_retained_d01` | 8 | 1.000 | 1.010 | 1.026 | 1.041 | 1.056 | 0 |
| `oracle_retained_full` | 8 | 1.000 | 1.044 | 1.067 | 1.105 | 1.113 | 0 |
| `oracle_restart_full` | 8 | 1.000 | 1.026 | 1.042 | 1.058 | 1.087 | 0 |
| `oracle_restart_restricted` | 8 | 1.000 | 1.013 | 1.042 | 1.054 | 1.073 | 0 |
| `oracle_myopic_small` | 8 | 1.000 | 1.010 | 1.035 | 1.057 | 1.073 | 0 |
| `fixed_d1` | 8 | 0.690 | 0.697 | 0.716 | 0.750 | 0.885 | 8 |
| `fixed_d2` | 8 | 0.576 | 0.591 | 0.608 | 0.649 | 0.767 | 8 |
| `fixed_d4` | 8 | 0.408 | 0.444 | 0.449 | 0.479 | 0.556 | 8 |
| `width_d1` | 8 | 0.981 | 1.000 | 1.000 | 1.000 | 1.000 | 1 |
| `width_d2` | 8 | 0.941 | 0.974 | 0.993 | 1.000 | 1.000 | 4 |
| `width_d4` | 8 | 0.885 | 0.937 | 0.963 | 0.987 | 1.000 | 6 |
| `tree_union_small` | 8 | 1.000 | 1.010 | 1.035 | 1.057 | 1.073 | 0 |
| `random_small` | 8 | 0.727 | 0.745 | 0.765 | 0.800 | 0.876 | 8 |
| `recent_acc_d1_k0` | 8 | 0.878 | 0.892 | 0.908 | 0.923 | 0.958 | 8 |
| `recent_acc_d1_k1` | 8 | 0.803 | 0.814 | 0.838 | 0.854 | 0.958 | 8 |
| `recent_acc_d1_k2` | 8 | 0.776 | 0.780 | 0.804 | 0.833 | 0.920 | 8 |
| `recent_acc_d1_k3` | 8 | 0.747 | 0.767 | 0.790 | 0.808 | 0.920 | 8 |
| `recent_acc_d1_k5` | 8 | 0.728 | 0.741 | 0.751 | 0.784 | 0.885 | 8 |
| `recent_acc_d2_k0` | 8 | 0.754 | 0.840 | 0.883 | 0.896 | 0.958 | 8 |
| `recent_acc_d2_k1` | 8 | 0.677 | 0.735 | 0.764 | 0.827 | 0.958 | 8 |
| `recent_acc_d2_k2` | 8 | 0.641 | 0.666 | 0.698 | 0.740 | 0.920 | 8 |
| `recent_acc_d2_k3` | 8 | 0.615 | 0.646 | 0.669 | 0.758 | 0.920 | 8 |
| `recent_acc_d2_k5` | 8 | 0.608 | 0.616 | 0.637 | 0.741 | 0.885 | 8 |
| `overlap_v1` | 8 | 0.779 | 0.807 | 0.866 | 0.890 | 0.909 | 8 |
| `overlap_v2` | 8 | 0.779 | 0.811 | 0.860 | 0.890 | 0.909 | 8 |
| `overlap_v3` | 8 | 0.800 | 0.847 | 0.866 | 0.915 | 1.000 | 7 |
| `confidence_h1` | 8 | 0.915 | 0.945 | 0.955 | 0.973 | 0.984 | 8 |
| `confidence_h2` | 8 | 0.909 | 0.941 | 0.952 | 0.961 | 0.981 | 8 |
| `confidence_h4` | 8 | 0.926 | 0.949 | 0.964 | 0.988 | 1.019 | 6 |

Random offset over 20 seeds: speed factor mean 0.769, min 0.750, max 0.800.

## Answers to the three plan questions

**1. Do earlier starts improve useful predictions of this frozen drafter?** No.

At the states of the normal decoder (all prompts), compared with the normal start cut to the same horizon: d = 1: better in 4.0 %, worse in 43.1 %, mean change -1.531 tokens (473 states); d = 2: better in 4.0 %, worse in 53.2 %, mean change -1.977 tokens (472 states); d = 4: better in 4.4 %, worse in 61.7 %, mean change -2.367 tokens (472 states).
Same verify width, all split: d = 1: fixed offset 664 rounds, width control 482 rounds (ratio 0.726); d = 2: fixed offset 787 rounds, width control 488 rounds (ratio 0.620); d = 4: fixed offset 1053 rounds, width control 497 rounds (ratio 0.472). A ratio above 1 means the earlier start needs fewer rounds than the normal start with the same width.

**2. Does the benefit survive when all verified output is kept and the horizon is shorter?** Only a small amount: 3.5 % fewer rounds, even with future knowledge.

Retained-output oracle, offsets 0-2: speed factor 1.037 [1.020, 1.059]. All offsets: 1.064. Offsets 0-1: 1.026. Early-restart oracle: full 1.034, restricted 1.028. Fixed offsets (no selection): d = 1: 0.724, d = 2: 0.611, d = 4: 0.457.

**3. Is the remaining cost reduction large enough for an online selector?** Not decided on the smoke set.

Best selector rule (P4, P5, P6) by modeled factor at r = 0.2: `recent_acc_d1_k0`, speed factor 0.902 [0.887, 0.929], 1.00 calls per round, modeled factor r = 0.0: 0.902, r = 0.1: 0.902, r = 0.2: 0.902, r = 0.3: 0.902.
This row is picked after the fact. Treat it as exploratory.

Tree union control (`tree_union_small`): speed factor 1.032, 2.96 drafter calls per round, 43.6 verify tokens per round against 15.7 for normal. The modeled factor ignores this extra verify width. Do not read its gate label as a selector result.

## Diagnostics: earlier start against the normal start at the same horizon

All prompts. "Better" means m(i, i-d) > min(ell(i), B-1-d). "Agree" means the overlap proposals equal the known tokens.

| States | d | n | Better | Equal | Worse | Mean change | Agree rate | Mean m (agree) | Mean m (disagree) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_states | 1 | 2414 | 8.0 % | 66.0 % | 26.0 % | -0.676 | 89.6 % | 5.51 | 0.77 |
| all_states | 2 | 2406 | 7.6 % | 55.3 % | 37.1 % | -1.186 | 77.2 % | 5.42 | 0.80 |
| all_states | 4 | 2390 | 6.7 % | 42.2 % | 51.2 % | -1.870 | 56.3 % | 5.29 | 0.79 |
| normal_states | 1 | 473 | 4.0 % | 52.9 % | 43.1 % | -1.531 | 54.5 % | 3.75 | 0.81 |
| normal_states | 2 | 472 | 4.0 % | 42.8 % | 53.2 % | -1.977 | 35.2 % | 4.13 | 0.70 |
| normal_states | 4 | 472 | 4.4 % | 33.9 % | 61.7 % | -2.367 | 18.4 % | 4.53 | 0.63 |
| normal_after_miss | 1 | 446 | 3.6 % | 51.6 % | 44.8 % | -1.621 | 52.0 % | 3.31 | 0.81 |
| normal_after_miss | 2 | 445 | 3.8 % | 40.7 % | 55.5 % | -2.070 | 31.5 % | 3.58 | 0.70 |
| normal_after_miss | 4 | 445 | 3.6 % | 32.1 % | 64.3 % | -2.494 | 13.7 % | 3.61 | 0.63 |
| normal_after_full | 1 | 27 | 11.1 % | 74.1 % | 14.8 % | -0.037 | 96.3 % | 7.73 | 0.00 |
| normal_after_full | 2 | 27 | 7.4 % | 77.8 % | 14.8 % | -0.444 | 96.3 % | 7.08 | 0.00 |
| normal_after_full | 4 | 27 | 18.5 % | 63.0 % | 18.5 % | -0.259 | 96.3 % | 6.69 | 0.00 |
| normal_first | 1 | 0 | - | - | - | - | - | - | - |
| normal_first | 2 | 0 | - | - | - | - | - | - | - |
| normal_first | 4 | 0 | - | - | - | - | - | - | - |

At i = 0 no earlier start exists. The row `normal_first` shows this.

Full numbers: the JSON file next to this file.
