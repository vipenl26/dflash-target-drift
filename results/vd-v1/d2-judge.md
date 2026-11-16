# vd-v1 D2: judge training and evaluation on the D1 labels

Generated: 2026-10-27 20:56 UTC / 2026-10-28 02:26 IST. Script: `scripts/vd_v1_d2_judge.py`. Labels: `results/vd-v1/d1-labels.jsonl`. Features: `results/vd-v1-d1/features/train`.

## 1. Pre-registered decision

Pre-registered decision (set before the D1 data existed; the script computes it):
- GO-safety if, for model A or model B: (i) the 95% CI lower bound of the within-prompt harm AUC is > 0.5, AND (ii) the judge-set minus gap<=4-set difference in mean d_correct has a 97.5% CI (Bonferroni over 2 models) entirely above 0.
- GO-value if, for A_v or B_v: the ratio of mean value_k8 (judge set / gap<=4 set) is >= 1.03 with its 97.5% CI lower bound > 1.0, AND the d_correct difference has a 97.5% CI lower bound >= -0.5 points per admission.
- Otherwise NO-GO (outcome O2 of section 5: the fixed gate is the result).

Cross-fitting rule (set with the decision, before the data): 5 prompt folds from a stable hash of prompt_id (seed 0). For each fold k, every model is trained on the other 4 folds (hyperparameters chosen inside those 4 folds only) and scores fold k. All main metrics, the matched-rate policy check and the decision use the pooled out-of-fold scores of all prompts, with a cluster bootstrap over prompts. Scores of different folds come from different models and are not comparable in absolute terms. Thus the pooled harm and help AUCs count only pairs inside one fold, and the policy check applies the top-r4 selection inside each fold (threshold per fold at the weighted r4 share of that fold) and then pools the selected rows. Fold-4-only numbers (models trained on folds 0-3) are a secondary line; they do not change the decision.

**Decision (cross-fitted, all prompts): GO-value (A_v, B_v)**

- A: within-prompt harm AUC 0.505, 95% CI lower bound 0.425 ((i) not met); d_correct judge - gap<=4 -0.11 pts, 97.5% CI [-0.45, +0.14] ((ii) not met). GO-safety: no.
- B: within-prompt harm AUC 0.447, 95% CI lower bound 0.374 ((i) not met); d_correct judge - gap<=4 -0.36 pts, 97.5% CI [-0.91, +0.24] ((ii) not met). GO-safety: no.
- A_v: value_k8 ratio judge / gap<=4 1.086, 97.5% CI [1.038, 1.133] (>= 1.03 with lower bound > 1.0: met); d_correct difference +0.32 pts, 97.5% CI [-0.11, +0.79] (lower bound >= -0.5: met). GO-value: yes.
- B_v: value_k8 ratio judge / gap<=4 1.098, 97.5% CI [1.059, 1.148] (>= 1.03 with lower bound > 1.0: met); d_correct difference +0.50 pts, 97.5% CI [+0.15, +0.95] (lower bound >= -0.5: met). GO-value: yes.

Secondary line, fold 4 only (models trained on folds 0-3): NO-GO. A: within-prompt harm AUC 0.442 (95% lower 0.235), d_correct diff -0.51 pts; B: within-prompt harm AUC 0.357 (95% lower 0.213), d_correct diff -0.33 pts; A_v: value ratio 1.123; B_v: value ratio 1.053.

## 2. Data

- Label rows: 10212; joined with features: 10212 (no feature file: 0, no cid in the file: 0). Prompts: 1251.
- Rows by fold: 0: 2115, 1: 2055, 2: 2106, 3: 1895, 4: 2041. Rows by domain: gsm8k: 4250, math: 2989, mbpp: 2973.
- d_correct counts: -1: 107, 0: 9981, 1: 124.
- Scalars: gap, best_logp, logp_c, entropy, rank_log, position, omega, plus one-hot token classes of c and r. Hidden size: 2560.

## 3. Models and hyperparameters

- A: multinomial logistic regression, balanced class weights, C from [0.001, 0.01, 0.1, 1.0, 10.0] by inner CV (class-weighted log loss). A_v: ridge, alpha from [0.1, 1.0, 10.0, 100.0, 1000.0] by inner CV (squared error).
- B and B_v: fixed pre-set hyperparameters {'proj': 256, 'hidden': 256, 'layers': 2, 'dropout': 0.2, 'lr': 0.001, 'weight_decay': 0.0001, 'batch': 256, 'max_epochs': 60, 'patience': 8}, AdamW. The number of epochs comes from early stopping on one inner prompt fold ((k + 1) mod 5) of the 4 training folds; then the model is trained again on the 4 folds for that number of epochs. Deployable B, B_v: median best epoch of early stopping on each of the 5 folds, then training on all 5 folds.
- Class weights change only the training loss. The export lowers the output bias of class c by log(w_c), so m(x) = P(+1) - P(-1) estimates E[d_correct | x] at the natural class rates.

| model | fold | selected | epochs | seconds |
|---|---|---|---|---:|
| A | 0 | 0.001 | - | 1.7 |
| A | 1 | 0.001 | - | 0.8 |
| A | 2 | 0.001 | - | 0.9 |
| A | 3 | 0.001 | - | 0.7 |
| A | 4 | 0.001 | - | 0.7 |
| A | all (deploy) | 0.001 | - | 1.3 |
| B | 0 | - | 2 | 4.7 |
| B | 1 | - | 1 | 3.3 |
| B | 2 | - | 1 | 3.4 |
| B | 3 | - | 1 | 3.4 |
| B | 4 | - | 1 | 3.1 |
| B | all (deploy) | - | 1 | 15.2 |
| A_v | 0 | 100.0 | - | 0.0 |
| A_v | 1 | 10.0 | - | 0.0 |
| A_v | 2 | 100.0 | - | 0.0 |
| A_v | 3 | 10.0 | - | 0.0 |
| A_v | 4 | 100.0 | - | 0.0 |
| A_v | all (deploy) | 100.0 | - | 0.1 |
| B_v | 0 | - | 1 | 3.3 |
| B_v | 1 | - | 1 | 3.2 |
| B_v | 2 | - | 1 | 3.3 |
| B_v | 3 | - | 1 | 3.2 |
| B_v | 4 | - | 1 | 2.9 |
| B_v | all (deploy) | - | 1 | 15.8 |

## 4. Safety models: AUCs (cross-fitted, all prompts)

harm AUC: strict-pass rows, d = -1 against d = 0; 0.5 = no signal, above 0.5 = harmful admissions get lower scores. help AUC: strict-fail rows, d = +1 against d = 0. Pooled AUCs count pairs inside one fold only. Within-prompt: pairs inside one prompt only. Rows are the sampled branches (no IPW).

| model | group | harm AUC [95% CI] (pos/neg) | help AUC [95% CI] (pos/neg) | within-prompt harm AUC [95% CI] (prompts) |
|---|---|---|---|---|
| A | pooled | 0.414 [0.357, 0.472] (107/7623) | 0.494 [0.428, 0.555] (124/2358) | 0.505 [0.425, 0.574] (63) |
| A | domain gsm8k | 0.415 [0.300, 0.538] (24/3976) | 0.367 [0.253, 0.538] (24/226) | 0.487 [0.363, 0.604] (18) |
| A | domain math | 0.420 [0.354, 0.493] (65/2364) | 0.492 [0.403, 0.574] (73/487) | 0.462 [0.371, 0.552] (35) |
| A | domain mbpp | 0.495 [0.314, 0.669] (18/1283) | 0.474 [0.296, 0.601] (27/1645) | 0.586 [0.371, 0.739] (10) |
| A | tier [0,1) | 0.444 [0.321, 0.570] (25/2284) | 0.600 [0.499, 0.693] (30/642) | 0.636 [0.370, 0.815] (21) |
| A | tier [1,2) | 0.361 [0.210, 0.542] (19/1898) | 0.538 [0.425, 0.654] (36/558) | 0.346 [0.091, 0.640] (16) |
| A | tier [2,4) | 0.428 [0.329, 0.541] (37/1859) | 0.411 [0.290, 0.523] (28/600) | 0.486 [0.302, 0.656] (28) |
| A | tier [4,8] | 0.327 [0.229, 0.439] (26/1582) | 0.444 [0.322, 0.588] (30/558) | 0.448 [0.190, 0.703] (21) |
| B | pooled | 0.440 [0.356, 0.524] (107/7623) | 0.442 [0.357, 0.531] (124/2358) | 0.447 [0.374, 0.519] (63) |
| B | domain gsm8k | 0.493 [0.331, 0.618] (24/3976) | 0.575 [0.452, 0.719] (24/226) | 0.494 [0.324, 0.646] (18) |
| B | domain math | 0.446 [0.345, 0.556] (65/2364) | 0.490 [0.390, 0.580] (73/487) | 0.445 [0.344, 0.541] (35) |
| B | domain mbpp | 0.414 [0.296, 0.537] (18/1283) | 0.510 [0.411, 0.601] (27/1645) | 0.419 [0.250, 0.608] (10) |
| B | tier [0,1) | 0.359 [0.231, 0.509] (25/2284) | 0.439 [0.296, 0.612] (30/642) | 0.273 [0.097, 0.464] (21) |
| B | tier [1,2) | 0.580 [0.440, 0.723] (19/1898) | 0.545 [0.432, 0.661] (36/558) | 0.538 [0.308, 0.800] (16) |
| B | tier [2,4) | 0.479 [0.349, 0.605] (37/1859) | 0.386 [0.246, 0.552] (28/600) | 0.432 [0.250, 0.590] (28) |
| B | tier [4,8] | 0.355 [0.225, 0.488] (26/1582) | 0.364 [0.250, 0.478] (30/558) | 0.517 [0.250, 0.717] (21) |

## 5. Value models (cross-fitted, all prompts)

| model | group | rows | R^2 [95% CI] | Spearman [95% CI] |
|---|---|---:|---|---|
| A_v | pooled | 10212 | 0.021 [0.015, 0.026] | 0.136 [0.117, 0.155] |
| A_v | domain gsm8k | 4250 | 0.033 [0.022, 0.042] | 0.166 [0.138, 0.194] |
| A_v | domain math | 2989 | 0.010 [-0.000, 0.020] | 0.110 [0.074, 0.143] |
| A_v | domain mbpp | 2973 | 0.016 [0.004, 0.027] | 0.118 [0.081, 0.152] |
| A_v | tier [0,1) | 2981 | 0.021 [0.009, 0.032] | 0.124 [0.089, 0.159] |
| A_v | tier [1,2) | 2511 | 0.016 [0.003, 0.029] | 0.137 [0.097, 0.178] |
| A_v | tier [2,4) | 2524 | 0.023 [0.012, 0.034] | 0.145 [0.106, 0.183] |
| A_v | tier [4,8] | 2196 | 0.022 [0.010, 0.032] | 0.137 [0.096, 0.175] |
| B_v | pooled | 10212 | 0.023 [0.013, 0.034] | 0.141 [0.120, 0.161] |
| B_v | domain gsm8k | 4250 | 0.054 [0.036, 0.072] | 0.181 [0.150, 0.213] |
| B_v | domain math | 2989 | 0.004 [-0.013, 0.021] | 0.094 [0.058, 0.133] |
| B_v | domain mbpp | 2973 | 0.005 [-0.011, 0.021] | 0.118 [0.079, 0.157] |
| B_v | tier [0,1) | 2981 | 0.029 [0.008, 0.050] | 0.147 [0.112, 0.179] |
| B_v | tier [1,2) | 2511 | 0.016 [-0.005, 0.034] | 0.136 [0.096, 0.176] |
| B_v | tier [2,4) | 2524 | 0.026 [0.005, 0.047] | 0.141 [0.101, 0.182] |
| B_v | tier [4,8] | 2196 | 0.020 [0.001, 0.037] | 0.134 [0.090, 0.178] |

## 6. Policy check at a matched rate (cross-fitted, all prompts; main D2 result)

IPW weights 1/incl_prob. Inside each fold: r4 = weighted share of candidates with gap <= 4; judge set = weighted top-r4 share by score (one threshold per fold); the selected rows of all folds are pooled. random = each candidate selected with probability r4 (the mean over all candidates). d_correct in points per admission. The gap<=4 set is the candidate set of a first-mismatch rule at 4 nats, not the full delta-4-k1-m2-ledger rule (a branch has one admission: no ledger, no second admission per block).

### A (r4 = 0.855 [0.849, 0.862], rows 10212)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 0.28 | 0.39 | 0.40 | -0.11 [-0.40, +0.11] | [-0.45, +0.14] | -0.12 [-0.39, +0.10] |
| value_k8 | 4.80 | 4.86 | 4.72 | -0.06 [-0.21, +0.13] | [-0.23, +0.15] | +0.09 [-0.03, +0.23] |
| omega + 1 | 4.27 | 4.24 | 4.19 | +0.03 [+0.00, +0.06] | [-0.00, +0.06] | +0.09 [+0.06, +0.11] |
| d_len | 8.0 | 7.7 | 7.6 | +0.4 [-2.0, +2.6] | [-2.4, +3.0] | +0.4 [-1.6, +2.3] |
| share gap > 4 | 0.137 | 0.000 | 0.145 | +0.137 [+0.130, +0.144] | [+0.129, +0.145] | -0.008 [-0.012, -0.005] |

value_k8 ratio judge / gap<=4: 0.988 [0.957, 1.027] (95%), 97.5% CI [0.953, 1.034].

### B (r4 = 0.855 [0.849, 0.862], rows 10212)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 0.03 | 0.39 | 0.40 | -0.36 [-0.84, +0.15] | [-0.91, +0.24] | -0.36 [-0.78, +0.07] |
| value_k8 | 4.72 | 4.86 | 4.72 | -0.14 [-0.37, +0.13] | [-0.41, +0.17] | +0.01 [-0.18, +0.24] |
| omega + 1 | 4.24 | 4.24 | 4.19 | -0.00 [-0.05, +0.03] | [-0.06, +0.03] | +0.05 [+0.01, +0.08] |
| d_len | 8.6 | 7.7 | 7.6 | +0.9 [-2.4, +4.2] | [-2.8, +4.7] | +1.0 [-1.8, +3.8] |
| share gap > 4 | 0.145 | 0.000 | 0.145 | +0.145 [+0.138, +0.152] | [+0.137, +0.153] | +0.000 [-0.003, +0.003] |

value_k8 ratio judge / gap<=4: 0.972 [0.927, 1.030] (95%), 97.5% CI [0.920, 1.036].

### A_v (r4 = 0.855 [0.849, 0.862], rows 10212)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 0.71 | 0.39 | 0.40 | +0.32 [-0.07, +0.72] | [-0.11, +0.79] | +0.32 [-0.04, +0.68] |
| value_k8 | 5.28 | 4.86 | 4.72 | +0.42 [+0.22, +0.59] | [+0.19, +0.62] | +0.56 [+0.39, +0.71] |
| omega + 1 | 4.47 | 4.24 | 4.19 | +0.22 [+0.20, +0.25] | [+0.19, +0.25] | +0.28 [+0.26, +0.30] |
| d_len | 8.2 | 7.7 | 7.6 | +0.5 [-1.4, +2.3] | [-1.7, +2.5] | +0.6 [-1.5, +2.4] |
| share gap > 4 | 0.137 | 0.000 | 0.145 | +0.137 [+0.130, +0.143] | [+0.129, +0.144] | -0.008 [-0.011, -0.005] |

value_k8 ratio judge / gap<=4: 1.086 [1.043, 1.127] (95%), 97.5% CI [1.038, 1.133].

### B_v (r4 = 0.855 [0.849, 0.862], rows 10212)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 0.89 | 0.39 | 0.40 | +0.50 [+0.19, +0.88] | [+0.15, +0.95] | +0.50 [+0.18, +0.88] |
| value_k8 | 5.34 | 4.86 | 4.72 | +0.48 [+0.31, +0.66] | [+0.29, +0.69] | +0.62 [+0.48, +0.77] |
| omega + 1 | 4.22 | 4.24 | 4.19 | -0.02 [-0.05, +0.01] | [-0.06, +0.01] | +0.03 [+0.01, +0.06] |
| d_len | 6.3 | 7.7 | 7.6 | -1.4 [-3.6, +0.8] | [-4.0, +1.1] | -1.3 [-3.5, +0.6] |
| share gap > 4 | 0.135 | 0.000 | 0.145 | +0.135 [+0.129, +0.142] | [+0.128, +0.143] | -0.010 [-0.012, -0.006] |

value_k8 ratio judge / gap<=4: 1.098 [1.063, 1.142] (95%), 97.5% CI [1.059, 1.148].

## 7. Secondary: fold 4 only (models trained on folds 0-3)

| model | group | harm AUC [95% CI] (pos/neg) | help AUC [95% CI] (pos/neg) | within-prompt harm AUC [95% CI] (prompts) |
|---|---|---|---|---|
| A | pooled | 0.403 [0.262, 0.560] (17/1546) | 0.417 [0.302, 0.547] (22/456) | 0.442 [0.235, 0.649] (12) |
| B | pooled | 0.251 [0.126, 0.431] (17/1546) | 0.457 [0.306, 0.655] (22/456) | 0.357 [0.213, 0.531] (12) |

### A (r4 = 0.867 [0.853, 0.880], rows 2041)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 0.90 | 1.41 | 1.25 | -0.51 [-1.02, -0.09] | [-1.12, -0.03] | -0.35 [-0.77, -0.01] |
| value_k8 | 4.50 | 4.72 | 4.50 | -0.22 [-0.67, +0.18] | [-0.77, +0.24] | -0.00 [-0.29, +0.24] |
| omega + 1 | 4.42 | 4.46 | 4.37 | -0.05 [-0.11, +0.01] | [-0.12, +0.02] | +0.04 [-0.02, +0.09] |
| d_len | -6.7 | -11.2 | -6.2 | +4.5 [+0.6, +8.9] | [+0.3, +9.5] | -0.5 [-3.0, +1.6] |
| share gap > 4 | 0.131 | 0.000 | 0.133 | +0.131 [+0.115, +0.148] | [+0.113, +0.150] | -0.001 [-0.008, +0.004] |

value_k8 ratio judge / gap<=4: 0.953 [0.861, 1.043] (95%), 97.5% CI [0.847, 1.053].

### B (r4 = 0.867 [0.853, 0.880], rows 2041)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 1.07 | 1.41 | 1.25 | -0.33 [-1.43, +0.27] | [-1.65, +0.34] | -0.17 [-1.12, +0.23] |
| value_k8 | 4.46 | 4.72 | 4.50 | -0.26 [-0.64, +0.13] | [-0.68, +0.17] | -0.04 [-0.32, +0.25] |
| omega + 1 | 4.48 | 4.46 | 4.37 | +0.01 [-0.08, +0.05] | [-0.10, +0.06] | +0.10 [+0.01, +0.14] |
| d_len | -3.6 | -11.2 | -6.2 | +7.6 [-1.3, +18.3] | [-2.4, +20.0] | +2.6 [-4.0, +11.1] |
| share gap > 4 | 0.128 | 0.000 | 0.133 | +0.128 [+0.116, +0.142] | [+0.114, +0.144] | -0.005 [-0.011, +0.003] |

value_k8 ratio judge / gap<=4: 0.946 [0.867, 1.027] (95%), 97.5% CI [0.854, 1.038].

### A_v (r4 = 0.867 [0.853, 0.880], rows 2041)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 1.25 | 1.41 | 1.25 | -0.16 [-0.50, +0.23] | [-0.58, +0.28] | +0.00 [-0.27, +0.35] |
| value_k8 | 5.30 | 4.72 | 4.50 | +0.58 [+0.15, +1.02] | [+0.11, +1.09] | +0.80 [+0.44, +1.20] |
| omega + 1 | 4.66 | 4.46 | 4.37 | +0.19 [+0.14, +0.25] | [+0.13, +0.26] | +0.28 [+0.24, +0.33] |
| d_len | -9.7 | -11.2 | -6.2 | +1.5 [-3.0, +6.3] | [-3.8, +7.0] | -3.5 [-6.5, -0.6] |
| share gap > 4 | 0.122 | 0.000 | 0.133 | +0.122 [+0.109, +0.138] | [+0.107, +0.140] | -0.011 [-0.017, -0.003] |

value_k8 ratio judge / gap<=4: 1.123 [1.029, 1.238] (95%), 97.5% CI [1.020, 1.257].

### B_v (r4 = 0.867 [0.853, 0.880], rows 2041)

| quantity | judge set | gap<=4 set | random (rate r4) | judge - gap<=4 [95% CI] | 97.5% CI | judge - random [95% CI] |
|---|---|---|---|---|---|---|
| d_correct (pts) | 1.41 | 1.41 | 1.25 | -0.00 [-0.39, +0.38] | [-0.45, +0.44] | +0.16 [-0.12, +0.49] |
| value_k8 | 4.97 | 4.72 | 4.50 | +0.25 [-0.08, +0.63] | [-0.12, +0.69] | +0.47 [+0.21, +0.77] |
| omega + 1 | 4.38 | 4.46 | 4.37 | -0.08 [-0.14, -0.02] | [-0.15, -0.01] | +0.01 [-0.04, +0.06] |
| d_len | -7.7 | -11.2 | -6.2 | +3.6 [+0.0, +7.8] | [-0.4, +8.5] | -1.4 [-4.5, +1.8] |
| share gap > 4 | 0.120 | 0.000 | 0.133 | +0.120 [+0.107, +0.135] | [+0.105, +0.137] | -0.013 [-0.019, -0.006] |

value_k8 ratio judge / gap<=4: 1.053 [0.984, 1.148] (95%), 97.5% CI [0.977, 1.166].

## 8. Online thresholds (dev candidates)

Dev: 48 records, 732 candidates, 732 with features. theta = the n4-th largest score of the deployable model, n4 = dev candidates with gap <= 4. Configs: enabled, max_gap 8.0, per_block 2, k_min 1, ledger 0.028 x committed + 2. Not wired into any runner.

| model | theta | dev candidates | gap <= 4 | score >= theta | config | spec |
|---|---:|---:|---:|---:|---|---|
| A | -1.90558e-05 | 732 | 609 | 609 | `configs/vd-v1/judge-A.json` | `configs/vd-v1/judge-A.spec.json` |
| B | -0.000819071 | 732 | 609 | 609 | `configs/vd-v1/judge-B.json` | `configs/vd-v1/judge-B.spec.json` |
| A_v | 2.55436 | 732 | 609 | 609 | `configs/vd-v1/judge-A_v.json` | `configs/vd-v1/judge-A_v.spec.json` |
| B_v | 3.31906 | 732 | 609 | 609 | `configs/vd-v1/judge-B_v.json` | `configs/vd-v1/judge-B_v.spec.json` |

## 9. Limits

- A label is one greedy path. Most outcome flips look like a new sample of a fragile prompt (proposal section 16), so single labels are noisy and the AUCs are expected to be near 0.5.
- The policy check uses single-admission branches. An online judge at gap <= 8 also makes second admissions in a block and meets the ledger; only a GPU run measures that.
- The online hidden states are bfloat16 on the GPU; the D1 features are float16. The judge casts both to float32. The small difference is not measured here.
- theta matches the number of dev candidates of the gap <= 4 set, not the online admission rate under the ledger.
