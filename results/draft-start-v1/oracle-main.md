# draft-start-v1: offline oracle and rule analysis (main set)

Created: 2026-12-02 14:44:05 IST. Script: `scripts/draft_start_oracle.py`.
Input table sha256: `b49874c504b74720`. Prompts sha256: `a87fa2e6ee2581c3`. Block size: 16.

This analysis is offline. It uses the saved proposals of the frozen DFlash drafter. It measures rounds, not time. Oracle rows use the future target output. They show an upper reference, not an achieved speed.

## Counting rules

- One round is one target verify pass.
- N is the terminal position: L-1 for a text that ends with a stop token, L for a text at the cap.
- Tokens per round = sum of N over texts / rounds. All methods use this count.
- Speed factor = normal rounds / method rounds (ratio of sums). It assumes a constant cost per round.
- Modeled factor: a round with k drafter calls costs 1 + r(k-1). The model ignores verify-width costs. Real costs need a timing run in an exclusive GPU window.
- 95 % interval: paired bootstrap over prompts, 2000 resamples, seed 17.

## Pilot split (held out; used once): 32 prompts, 20 with a stop token, 12 at the cap

Normal DFlash: 4.712 tokens per round (4.719 with the ov_t count of accepted + 1).

| Method | Type | Rounds | Tokens/round | Speed factor | 95 % interval | Calls/round | Verify/round | Modeled r=0.2 | Gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `normal` | baseline | 2572 | 4.712 | 1.000 | [1.000, 1.000] | 1.00 | 15.7 | 1.000 | - |
| `oracle_retained_small` | oracle (not deployable) | 2455 | 4.936 | 1.048 | [1.041, 1.054] | 1.00 | 15.6 | 1.048 | stop |
| `oracle_retained_d01` | oracle (not deployable) | 2482 | 4.882 | 1.036 | [1.031, 1.041] | 1.00 | 15.6 | 1.036 | stop |
| `oracle_retained_full` | oracle (not deployable) | 2418 | 5.012 | 1.064 | [1.054, 1.074] | 1.00 | 15.5 | 1.064 | small selector test only |
| `oracle_restart_full` | oracle (not deployable) | 2481 | 4.884 | 1.037 | [1.029, 1.046] | 1.00 | 15.7 | 1.037 | stop |
| `oracle_restart_restricted` | oracle (not deployable) | 2497 | 4.853 | 1.030 | [1.024, 1.037] | 1.00 | 15.7 | 1.030 | stop |
| `oracle_myopic_small` | oracle (not deployable) | 2462 | 4.922 | 1.045 | [1.038, 1.051] | 1.00 | 15.5 | 1.045 | stop |
| `fixed_d1` | deployable rule (control) | 3454 | 3.508 | 0.745 | [0.735, 0.757] | 1.00 | 14.7 | 0.745 | stop |
| `fixed_d2` | deployable rule (control) | 4154 | 2.917 | 0.619 | [0.607, 0.632] | 1.00 | 13.7 | 0.619 | stop |
| `fixed_d4` | deployable rule (control) | 5415 | 2.238 | 0.475 | [0.457, 0.489] | 1.00 | 11.8 | 0.475 | stop |
| `width_d1` | deployable rule (control) | 2585 | 4.688 | 0.995 | [0.990, 0.999] | 1.00 | 14.7 | 0.995 | stop |
| `width_d2` | deployable rule (control) | 2600 | 4.661 | 0.989 | [0.981, 0.995] | 1.00 | 13.8 | 0.989 | stop |
| `width_d4` | deployable rule (control) | 2649 | 4.575 | 0.971 | [0.956, 0.982] | 1.00 | 11.9 | 0.971 | stop |
| `tree_union_small` | deployable rule (control) | 2462 | 4.922 | 1.045 | [1.038, 1.051] | 2.97 | 43.7 | 0.749 | stop |
| `random_small` | deployable rule (control) | 3293 | 3.680 | 0.781 | [0.773, 0.790] | 1.00 | 14.7 | 0.781 | stop |
| `recent_acc_d1_k0` | deployable rule | 2845 | 4.259 | 0.904 | [0.890, 0.924] | 1.00 | 15.4 | 0.904 | stop |
| `overlap_v3` | deployable rule | 2862 | 4.234 | 0.899 | [0.882, 0.913] | 2.98 | 15.1 | 0.644 | stop |
| `confidence_h1` | deployable rule | 2683 | 4.517 | 0.959 | [0.949, 0.971] | 2.98 | 15.3 | 0.687 | stop |

Gate (plan section 11, pilot split): round reduction below 5 % = stop; 5 to 10 % = small selector test only; 10 % or more with a modeled factor above 1 at r = 0.2 = online pilot. Verify/round is the number of target tokens per verify pass. The modeled factor does not use it.

### Speed factor by domain (pilot split)

| Method | math | code | general |
|---|---:|---:|---:|
| normal tokens/round | 7.227 | 5.616 | 2.913 |
| `oracle_retained_small` | 1.040 | 1.055 | 1.047 |
| `oracle_retained_d01` | 1.029 | 1.043 | 1.036 |
| `oracle_retained_full` | 1.055 | 1.081 | 1.058 |
| `oracle_restart_full` | 1.040 | 1.055 | 1.025 |
| `oracle_restart_restricted` | 1.031 | 1.041 | 1.023 |
| `oracle_myopic_small` | 1.034 | 1.052 | 1.046 |
| `fixed_d1` | 0.748 | 0.758 | 0.735 |
| `fixed_d2` | 0.607 | 0.624 | 0.623 |
| `fixed_d4` | 0.443 | 0.462 | 0.501 |
| `width_d1` | 0.992 | 0.989 | 1.000 |
| `width_d2` | 0.968 | 0.990 | 1.000 |
| `width_d4` | 0.933 | 0.959 | 0.998 |
| `tree_union_small` | 1.034 | 1.052 | 1.046 |
| `random_small` | 0.781 | 0.782 | 0.780 |
| `recent_acc_d1_k0` | 0.947 | 0.929 | 0.870 |
| `overlap_v3` | 0.877 | 0.890 | 0.915 |
| `confidence_h1` | 0.978 | 0.957 | 0.950 |

### Per-prompt speed factor (pilot)

| Method | Prompts | Min | Q25 | Median | Q75 | Max | Worse than normal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle_retained_small` | 32 | 1.000 | 1.021 | 1.054 | 1.063 | 1.125 | 0 |
| `oracle_retained_d01` | 32 | 1.000 | 1.020 | 1.038 | 1.052 | 1.091 | 0 |
| `oracle_retained_full` | 32 | 1.000 | 1.041 | 1.066 | 1.085 | 1.145 | 0 |
| `oracle_restart_full` | 32 | 1.000 | 1.019 | 1.037 | 1.065 | 1.100 | 0 |
| `oracle_restart_restricted` | 32 | 1.000 | 1.015 | 1.027 | 1.056 | 1.091 | 0 |
| `oracle_myopic_small` | 32 | 1.000 | 1.021 | 1.039 | 1.063 | 1.091 | 0 |
| `fixed_d1` | 32 | 0.690 | 0.718 | 0.742 | 0.762 | 0.947 | 32 |
| `fixed_d2` | 32 | 0.561 | 0.589 | 0.614 | 0.652 | 0.727 | 32 |
| `fixed_d4` | 32 | 0.398 | 0.434 | 0.472 | 0.497 | 0.615 | 32 |
| `width_d1` | 32 | 0.897 | 0.987 | 1.000 | 1.000 | 1.029 | 10 |
| `width_d2` | 32 | 0.875 | 0.968 | 1.000 | 1.000 | 1.059 | 15 |
| `width_d4` | 32 | 0.875 | 0.931 | 0.967 | 1.000 | 1.006 | 23 |
| `tree_union_small` | 32 | 1.000 | 1.021 | 1.039 | 1.063 | 1.091 | 0 |
| `random_small` | 32 | 0.743 | 0.758 | 0.780 | 0.794 | 0.897 | 32 |
| `recent_acc_d1_k0` | 32 | 0.800 | 0.885 | 0.927 | 0.965 | 0.983 | 32 |
| `overlap_v3` | 32 | 0.821 | 0.869 | 0.887 | 0.919 | 0.973 | 32 |
| `confidence_h1` | 32 | 0.800 | 0.943 | 0.956 | 0.987 | 1.125 | 25 |

Random offset over 20 seeds: speed factor mean 0.781, min 0.774, max 0.789.

## Grid choices (calibration split only)

- P4: chosen `recent_acc_d1_k0`. Calibration rounds: `recent_acc_d1_k0` 2740, `recent_acc_d1_k1` 2918, `recent_acc_d1_k2` 3005, `recent_acc_d1_k3` 3082, `recent_acc_d1_k5` 3161, `recent_acc_d2_k0` 3006, `recent_acc_d2_k1` 3371, `recent_acc_d2_k2` 3569, `recent_acc_d2_k3` 3707, `recent_acc_d2_k5` 3816.
- P5: chosen `overlap_v3`. Calibration rounds: `overlap_v1` 2855, `overlap_v2` 2834, `overlap_v3` 2748.
- P6: chosen `confidence_h1`. Calibration rounds: `confidence_h1` 2587, `confidence_h2` 2605, `confidence_h4` 2615.

## Answers to the three plan questions

**1. Do earlier starts improve useful predictions of this frozen drafter?** Not on average. Earlier starts help in some states only.

At the states of the normal decoder (all prompts), compared with the normal start cut to the same horizon: d = 1: better in 6.6 %, worse in 41.7 %, mean change -1.271 tokens (4996 states); d = 2: better in 5.1 %, worse in 52.9 %, mean change -1.736 tokens (4995 states); d = 4: better in 3.2 %, worse in 62.4 %, mean change -2.150 tokens (4982 states).
Same verify width, pilot split: d = 1: fixed offset 3454 rounds, width control 2585 rounds (ratio 0.748); d = 2: fixed offset 4154 rounds, width control 2600 rounds (ratio 0.626); d = 4: fixed offset 5415 rounds, width control 2649 rounds (ratio 0.489). A ratio above 1 means the earlier start needs fewer rounds than the normal start with the same width.

**2. Does the benefit survive when all verified output is kept and the horizon is shorter?** Only a small amount: 4.5 % fewer rounds, even with future knowledge.

Retained-output oracle, offsets 0-2: speed factor 1.048 [1.041, 1.054]. All offsets: 1.064. Offsets 0-1: 1.036. Early-restart oracle: full 1.037, restricted 1.030. Fixed offsets (no selection): d = 1: 0.745, d = 2: 0.619, d = 4: 0.475.

**3. Is the remaining cost reduction large enough for an online selector?** No. The oracle gives only 4.5 % fewer rounds. Stop this method for this workload.

Best selector rule (P4, P5, P6) by modeled factor at r = 0.2: `recent_acc_d1_k0`, speed factor 0.904 [0.890, 0.924], 1.00 calls per round, modeled factor r = 0.0: 0.904, r = 0.1: 0.904, r = 0.2: 0.904, r = 0.3: 0.904.
This row is picked after the fact. Treat it as exploratory.

Tree union control (`tree_union_small`): speed factor 1.045, 2.97 drafter calls per round, 43.7 verify tokens per round against 15.7 for normal. The modeled factor ignores this extra verify width. Do not read its gate label as a selector result.

## Diagnostics: earlier start against the normal start at the same horizon

All prompts. "Better" means m(i, i-d) > min(ell(i), B-1-d). "Agree" means the overlap proposals equal the known tokens.

| States | d | n | Better | Equal | Worse | Mean change | Agree rate | Mean m (agree) | Mean m (disagree) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_states | 1 | 23320 | 8.3 % | 66.1 % | 25.6 % | -0.607 | 87.4 % | 5.33 | 1.04 |
| all_states | 2 | 23256 | 7.7 % | 55.8 % | 36.5 % | -1.087 | 73.5 % | 5.36 | 0.89 |
| all_states | 4 | 23128 | 5.6 % | 44.3 % | 50.1 % | -1.759 | 52.6 % | 5.34 | 0.75 |
| normal_states | 1 | 4996 | 6.6 % | 51.7 % | 41.7 % | -1.271 | 47.4 % | 3.71 | 0.99 |
| normal_states | 2 | 4995 | 5.1 % | 42.0 % | 52.9 % | -1.736 | 29.9 % | 4.15 | 0.74 |
| normal_states | 4 | 4982 | 3.2 % | 34.5 % | 62.4 % | -2.150 | 17.2 % | 4.48 | 0.51 |
| normal_after_miss | 1 | 4759 | 6.6 % | 50.4 % | 43.0 % | -1.302 | 44.9 % | 3.21 | 0.99 |
| normal_after_miss | 2 | 4758 | 5.0 % | 40.6 % | 54.4 % | -1.782 | 26.7 % | 3.45 | 0.74 |
| normal_after_miss | 4 | 4745 | 3.1 % | 32.8 % | 64.2 % | -2.209 | 13.4 % | 3.57 | 0.51 |
| normal_after_full | 1 | 237 | 5.5 % | 77.6 % | 16.9 % | -0.637 | 96.2 % | 8.38 | 1.78 |
| normal_after_full | 2 | 237 | 6.3 % | 70.9 % | 22.8 % | -0.806 | 94.1 % | 8.08 | 0.50 |
| normal_after_full | 4 | 237 | 4.6 % | 68.8 % | 26.6 % | -0.966 | 91.6 % | 7.18 | 1.20 |
| normal_first | 1 | 0 | - | - | - | - | - | - | - |
| normal_first | 2 | 0 | - | - | - | - | - | - | - |
| normal_first | 4 | 0 | - | - | - | - | - | - | - |

At i = 0 no earlier start exists. The row `normal_first` shows this.

Full numbers: the JSON file next to this file.
