# Q4 task 1: prompt-level fragility gate for delta-4

Generated 2026-10-28 22:06 UTC / 2026-10-29 03:36 IST. Script `scripts/ov_cpu_fragility.py`. CPU only; target entropy and margin from 3090 forward passes (`scripts/ov_cpu_target_stats.py`).

**Verdict: NO-GO.** Rule: AUC >= 0.65 and lower bound > 0.55; policy keeps >= 70% of the cut and recovers >= 50% of the loss (pooled, primary logistic model).

## Why each feature is causal

- prompt: Dataset and prompt length are known before decoding. The prompt NLL comes from the logits of the prefill pass, which the target computes before the first token.
- strict-K: The first K verify passes compute the target logits at every committed offset, so entropy and margin there are known after round K. Acceptance lengths are known after each round. "Candidate seen" is the delta-4 check (gap <= 4 nats, omega >= 1) on the first mismatch of each of these rounds, also computed by the verifier.
- first-admission: At the first admission (round j) the decoder has run j strict rounds (identical to the strict decode) and the verify pass of round j, which gives the gap, omega, position and p_argmax of the candidate. The gate decides before the token is committed.
- Not used (not causal): the output length, the number of admissions in the whole output, the grade, and anything from the other GPU run. The other-GPU flip appears only as a non-causal reference.

## Harm is a prompt property (full sets, praj against 3090)

- Harm events: praj 88, 3090 94 of 2240 prompts.
- Harm on both GPUs: 41 prompts; 3.7 expected if independent. Odds ratio 34.3 [20.9, 56.4], Fisher p 1.1e-36.
- P(harm on 3090 | harm on praj) = 0.47; base rate 0.042.
- Flip (harm or gain) on both: 90; 12.5 expected.

Non-causal reference (needs a second decode): gate = "the other GPU run flipped".

| GPU | AUC of other-GPU flip for harm | Gate rate | Accuracy vs delta-4 (pts) | Cut kept | Loss recovered |
|---|---:|---:|---:|---:|---:|
| praj | 0.745 | 7.5% | +0.27 | 87.6% | 60% |
| 3090 | 0.733 | 7.4% | +0.36 | 87.3% | 42% |

## Full sets: cross-validated AUC for harm (rows = prompt x GPU)

Rows used: 4465 (left out: 15 rows without any admission; their outputs equal strict, harm 0).

| Variant | Exact policy | Logistic AUC [95% CI] | Refit spread (5 fold seeds) | HGB AUC [95% CI] | praj / 3090 (logistic) | Gain AUC, same score | AUC, strict-pass rows only [95% CI] |
|---|---|---|---|---|---|---:|---|
| prompt | yes | 0.612 [0.567, 0.658] | 0.595 to 0.620 | 0.605 [0.560, 0.652] | 0.617 / 0.607 | 0.656 | 0.645 [0.601, 0.691] |
| strict-K K=1 | approx. | 0.637 [0.594, 0.679] | 0.616 to 0.649 | 0.591 [0.546, 0.636] | 0.635 / 0.639 | 0.605 | 0.664 [0.621, 0.709] |
| strict-K K=2 | approx. | 0.593 [0.546, 0.639] | 0.569 to 0.620 | 0.576 [0.525, 0.625] | 0.591 / 0.594 | 0.636 | 0.621 [0.573, 0.670] |
| strict-K K=4 | approx. | 0.605 [0.555, 0.655] | 0.587 to 0.627 | 0.618 [0.566, 0.670] | 0.612 / 0.598 | 0.629 | 0.631 [0.582, 0.682] |
| first-admission K=1 | yes | 0.611 [0.560, 0.659] | 0.608 to 0.633 | 0.560 [0.510, 0.610] | 0.599 / 0.622 | 0.622 | 0.636 [0.588, 0.686] |
| first-admission K=2 | yes | 0.574 [0.520, 0.625] | 0.572 to 0.596 | 0.539 [0.492, 0.587] | 0.562 / 0.586 | 0.638 | 0.599 [0.549, 0.652] |
| first-admission K=4 | yes | 0.578 [0.526, 0.628] | 0.577 to 0.605 | 0.591 [0.543, 0.636] | 0.565 / 0.591 | 0.635 | 0.602 [0.554, 0.655] |

Per dataset (logistic, out-of-fold scores of the pooled model):

| Variant | gsm8k (events) | math500 (events) | humaneval (events) | mbpp (events) |
|---|---|---|---|---|
| prompt | 0.619 [0.551, 0.686] (81) | 0.579 [0.496, 0.667] (58) | 0.418 [0.248, 0.608] (20) | 0.458 [0.324, 0.609] (23) |
| strict-K K=1 | 0.625 [0.551, 0.690] (81) | 0.611 [0.529, 0.690] (58) | 0.493 [0.339, 0.665] (20) | 0.557 [0.454, 0.670] (23) |
| strict-K K=2 | 0.577 [0.501, 0.648] (81) | 0.529 [0.442, 0.612] (58) | 0.530 [0.377, 0.689] (20) | 0.453 [0.326, 0.593] (23) |
| strict-K K=4 | 0.596 [0.521, 0.670] (81) | 0.592 [0.487, 0.695] (58) | 0.497 [0.348, 0.666] (20) | 0.492 [0.328, 0.651] (23) |
| first-admission K=1 | 0.568 [0.489, 0.645] (81) | 0.603 [0.533, 0.670] (58) | 0.487 [0.315, 0.672] (20) | 0.512 [0.399, 0.624] (23) |
| first-admission K=2 | 0.538 [0.458, 0.615] (81) | 0.571 [0.493, 0.641] (58) | 0.441 [0.251, 0.642] (20) | 0.372 [0.243, 0.519] (23) |
| first-admission K=4 | 0.553 [0.472, 0.631] (81) | 0.579 [0.497, 0.661] (58) | 0.425 [0.228, 0.644] (20) | 0.386 [0.261, 0.522] (23) |

Largest standardized coefficients of the primary model fit on all rows (reading aid; positive = more harm):

- prompt: log_inp +0.51, prompt_nll +0.41, ds_gsm8k -0.21, ds_math500 +0.18, ds_mbpp +0.07, ds_humaneval +0.02
- strict-K K=1: log_inp +0.55, prompt_nll +0.46, k1_margin_min -0.35, k1_acc_min +0.20, k1_acc_mean +0.20, k1_log_tokens -0.19, ds_gsm8k -0.17, k1_near4 -0.15
- first-admission K=4: log_inp +0.52, prompt_nll +0.41, h4_margin_min -0.29, ds_gsm8k -0.20, ds_math500 +0.18, adm_p_argmax -0.17, adm_kl +0.16, h4_acc_min +0.16

## Full sets: simulated gated policy (logistic score, pooled praj + 3090)

Gated prompts take strict, the others delta-4. Reference: delta-4 alone keeps 100% of the cut and recovers 0% of the loss. A random gate at rate q keeps about 1 - q of the cut and recovers about q of the loss.

| Variant | Gate | Acc. vs strict (pts) [CI] | Acc. vs delta-4 (pts) [CI] | Rounds vs strict | Cut kept [CI] | Loss recovered [CI] | Harm avoided / gain lost | Random gate: recovered, kept | Note |
|---|---:|---|---|---:|---|---|---:|---|---|
| prompt | 10% | -0.72 [-1.57, +0.09] | -0.07 [-0.45, +0.31] | x0.889 | 83% [78, 88] | -10% [-227, 51] | 29 / 32 | 9%, 90% |  |
| prompt | 20% | -0.87 [-1.66, -0.09] | -0.22 [-0.74, +0.29] | x0.914 | 64% [59, 70] | -34% [-543, 31] | 50 / 60 | 21%, 80% |  |
| prompt | 30% | -0.67 [-1.35, +0.02] | -0.02 [-0.63, +0.63] | x0.927 | 54% [50, 59] | -3% [-405, 71] | 75 / 76 | 29%, 70% |  |
| strict-K K=1 | 10% | -0.47 [-1.34, +0.36] | +0.18 [-0.18, +0.54] | x0.890 | 82% [78, 87] | 28% [-50, 208] | 33 / 25 | 9%, 90% | 20% inexact; pessimistic kept 63% |
| strict-K K=1 | 20% | -0.36 [-1.16, +0.40] | +0.29 [-0.22, +0.81] | x0.906 | 71% [66, 76] | 45% [-57, 244] | 60 / 47 | 21%, 80% | 18% inexact; pessimistic kept 54% |
| strict-K K=1 | 30% | -0.47 [-1.14, +0.22] | +0.18 [-0.43, +0.76] | x0.923 | 57% [52, 63] | 28% [-172, 142] | 77 / 69 | 29%, 70% | 15% inexact; pessimistic kept 44% |
| strict-K K=2 | 10% | -0.78 [-1.64, +0.04] | -0.13 [-0.49, +0.25] | x0.895 | 79% [74, 84] | -21% [-300, 34] | 26 / 32 | 9%, 90% | 34% inexact; pessimistic kept 51% |
| strict-K K=2 | 20% | -0.63 [-1.43, +0.13] | +0.02 [-0.45, +0.51] | x0.904 | 71% [67, 77] | 3% [-233, 84] | 53 / 52 | 21%, 80% | 30% inexact; pessimistic kept 46% |
| strict-K K=2 | 30% | -0.52 [-1.23, +0.14] | +0.13 [-0.45, +0.74] | x0.922 | 58% [53, 63] | 21% [-214, 105] | 75 / 69 | 29%, 70% | 25% inexact; pessimistic kept 37% |
| strict-K K=4 | 10% | -0.31 [-1.21, +0.51] | +0.34 [-0.02, +0.69] | x0.889 | 83% [78, 88] | 52% [0, 343] | 39 / 24 | 9%, 90% | 56% inexact; pessimistic kept 31% |
| strict-K K=4 | 20% | -0.40 [-1.21, +0.34] | +0.25 [-0.22, +0.74] | x0.907 | 69% [64, 75] | 38% [-71, 204] | 58 / 47 | 21%, 80% | 50% inexact; pessimistic kept 26% |
| strict-K K=4 | 30% | -0.49 [-1.25, +0.22] | +0.16 [-0.43, +0.72] | x0.925 | 56% [51, 61] | 24% [-181, 129] | 72 / 65 | 29%, 70% | 44% inexact; pessimistic kept 22% |
| first-admission K=1 | 10% | -0.63 [-1.52, +0.20] | +0.02 [-0.31, +0.38] | x0.891 | 81% [77, 86] | 3% [-123, 77] | 27 / 26 | 9%, 90% |  |
| first-admission K=1 | 20% | -0.52 [-1.32, +0.22] | +0.13 [-0.36, +0.65] | x0.908 | 69% [64, 74] | 21% [-164, 133] | 58 / 52 | 21%, 80% |  |
| first-admission K=1 | 30% | -0.11 [-0.83, +0.54] | +0.54 [-0.09, +1.19] | x0.921 | 59% [54, 64] | 83% [1, 430] | 91 / 67 | 29%, 70% |  |
| first-admission K=2 | 10% | -0.60 [-1.48, +0.22] | +0.04 [-0.31, +0.43] | x0.891 | 82% [77, 86] | 7% [-123, 98] | 32 / 30 | 9%, 90% |  |
| first-admission K=2 | 20% | -0.56 [-1.37, +0.20] | +0.09 [-0.43, +0.65] | x0.907 | 70% [64, 75] | 14% [-200, 112] | 57 / 53 | 21%, 80% |  |
| first-admission K=2 | 30% | -0.40 [-1.16, +0.29] | +0.25 [-0.34, +0.85] | x0.920 | 60% [55, 65] | 38% [-124, 192] | 77 / 66 | 29%, 70% |  |
| first-admission K=4 | 10% | -0.63 [-1.48, +0.22] | +0.02 [-0.34, +0.40] | x0.889 | 83% [78, 87] | 3% [-142, 81] | 30 / 29 | 9%, 90% |  |
| first-admission K=4 | 20% | -0.81 [-1.59, -0.04] | -0.16 [-0.67, +0.36] | x0.908 | 69% [64, 74] | -24% [-434, 41] | 50 / 57 | 21%, 80% |  |
| first-admission K=4 | 30% | -0.58 [-1.30, +0.11] | +0.07 [-0.52, +0.67] | x0.920 | 59% [55, 65] | 10% [-270, 93] | 74 / 71 | 29%, 70% |  |

Per GPU (logistic, first-admission K=4):

| Gate | GPU | Acc. vs strict | Acc. vs delta-4 | Cut kept | Loss recovered | Harm avoided / gain lost |
|---:|---|---:|---:|---:|---:|---:|
| 10% | praj | -0.49 | -0.04 | 84% | -10% | 14 / 15 |
| 10% | 3090 | -0.76 | +0.09 | 82% | 11% | 16 / 14 |
| 20% | praj | -0.67 | -0.22 | 70% | -50% | 23 / 28 |
| 20% | 3090 | -0.94 | -0.09 | 68% | -11% | 27 / 29 |
| 30% | praj | -0.58 | -0.13 | 61% | -30% | 32 / 35 |
| 30% | 3090 | -0.58 | +0.27 | 58% | 32% | 42 / 36 |

## D1 branches: prompt-level label (training prompts, praj)

1251 prompts with branches; 63 prompts with at least one harm branch (107 harm branches).

Clustering of harm branches inside prompts (strict-pass prompts; permutation of the harm labels over branches within domain):

| Domain | Prompts | Harm branches | Prompts with harm | Prompts with >= 2 | Expected >= 2 if random | p |
|---|---:|---:|---:|---:|---:|---:|
| gsm8k | 567 | 24 | 18 | 5 | 0.4 | 0.0002 |
| math | 329 | 65 | 35 | 17 | 5.2 | 0.0002 |
| mbpp | 126 | 18 | 10 | 7 | 1.2 | 0.0002 |
| pooled | 1022 | 107 | 63 | 29 | 6.8 | 0.0002 |

Label: at least one harm branch (8 branches per prompt, 16 for MBPP). "Strict-pass only" leaves out the prompts where strict fails (there harm is not possible), so it removes the plain difficulty effect.

| Variant | Logistic AUC [95% CI] | Strict-pass only [95% CI] | HGB AUC [95% CI] | Spearman with IPW harm share | gsm8k (events) | math (events) | mbpp (events) |
|---|---|---|---|---:|---|---|---|
| prompt | 0.727 [0.661, 0.788] | 0.739 [0.669, 0.803] | 0.669 [0.600, 0.737] | 0.172 | 0.642 [0.493, 0.783] (18) | 0.671 [0.578, 0.757] (35) | 0.781 [0.599, 0.935] (10) |
| strict-K K=1 | 0.699 [0.634, 0.763] | 0.711 [0.639, 0.777] | 0.670 [0.601, 0.740] | 0.151 | 0.592 [0.460, 0.730] (18) | 0.666 [0.564, 0.754] (35) | 0.699 [0.557, 0.835] (10) |
| strict-K K=2 | 0.724 [0.663, 0.785] | 0.737 [0.671, 0.797] | 0.651 [0.583, 0.720] | 0.170 | 0.652 [0.524, 0.772] (18) | 0.664 [0.572, 0.748] (35) | 0.751 [0.596, 0.900] (10) |
| strict-K K=4 | 0.764 [0.701, 0.821] | 0.783 [0.717, 0.840] | 0.692 [0.624, 0.761] | 0.199 | 0.685 [0.544, 0.816] (18) | 0.727 [0.640, 0.802] (35) | 0.833 [0.701, 0.943] (10) |

## Transfer test: trained on D1 prompts, applied to the full sets

The model is fit on the D1 training prompts (label: at least one harm branch). It scores the full-set rows without their labels. Gate = the top q of the full-set scores. HumanEval and MBPP both use the D1 code domain (MBPP). This is an extra check on other prompts, not part of the pre-registered rule.

| Variant | Exact | AUC for harm [95% CI] | Gain AUC | Strict-pass rows | gsm8k | math500 | humaneval | mbpp | Gate 10%: kept, recovered | Gate 20%: kept, recovered | Gate 30%: kept, recovered |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| prompt | yes | 0.574 [0.519, 0.630] | 0.647 | 0.591 | 0.496 | 0.590 | 0.562 | 0.451 | 84%, -3% [-216, 69] (27/28) | 65%, 24% [-175, 141] (61/54) | 52%, 34% [-133, 171] (76/66) |
| strict-K K=1 | approx. | 0.588 [0.534, 0.643] | 0.631 | 0.604 | 0.508 | 0.616 | 0.577 | 0.511 | 84% (pess. 62%), -10% [-278, 58] (28/31) | 66% (pess. 50%), 34% [-116, 191] (62/52) | 51% (pess. 37%), 52% [-75, 227] (81/66) |
| strict-K K=2 | approx. | 0.587 [0.535, 0.640] | 0.648 | 0.603 | 0.523 | 0.617 | 0.615 | 0.485 | 84% (pess. 52%), 14% [-119, 143] (35/31) | 67% (pess. 42%), 34% [-156, 175] (65/55) | 53% (pess. 33%), 24% [-267, 116] (79/72) |
| strict-K K=4 | approx. | 0.601 [0.547, 0.655] | 0.658 | 0.618 | 0.569 | 0.603 | 0.610 | 0.484 | 82% (pess. 33%), 0% [-200, 80] (32/32) | 65% (pess. 28%), 17% [-200, 117] (61/56) | 54% (pess. 26%), 59% [-57, 259] (87/70) |
| first-admission K=1 | yes | 0.578 [0.526, 0.628] | 0.637 | 0.593 | 0.527 | 0.561 | 0.520 | 0.506 | 83%, 17% [-100, 140] (29/24) | 66%, 3% [-300, 87] (57/56) | 52%, -10% [-423, 60] (73/76) |
| first-admission K=2 | yes | 0.577 [0.523, 0.630] | 0.648 | 0.593 | 0.513 | 0.578 | 0.581 | 0.475 | 82%, 34% [-42, 240] (34/24) | 67%, 10% [-209, 100] (59/56) | 54%, -21% [-546, 47] (74/80) |
| first-admission K=4 | yes | 0.578 [0.523, 0.632] | 0.624 | 0.594 | 0.503 | 0.574 | 0.589 | 0.526 | 82%, 52% [-4, 337] (38/23) | 67%, 14% [-200, 110] (56/52) | 54%, 7% [-300, 82] (78/76) |

Cells: share of the delta-4 round cut kept, share of the delta-4 accuracy loss recovered [95% CI] (harm avoided / gain lost, prompt-GPU rows).

## Decision

Rule: AUC >= 0.65 and lower bound > 0.55; policy keeps >= 70% of the cut and recovers >= 50% of the loss (pooled, primary logistic model).

| Variant | Exact | AUC [95% CI] | AUC criterion | Gate rates that meet the policy criterion | GO |
|---|---|---|---|---|---|
| prompt | yes | 0.612 [0.567, 0.658] | not met | none | no |
| strict-K K=1 | approx. | 0.637 [0.594, 0.679] | not met | none | no |
| strict-K K=2 | approx. | 0.593 [0.546, 0.639] | not met | none | no |
| strict-K K=4 | approx. | 0.605 [0.555, 0.655] | not met | none | no |
| first-admission K=1 | yes | 0.611 [0.560, 0.659] | not met | none | no |
| first-admission K=2 | yes | 0.574 [0.520, 0.625] | not met | none | no |
| first-admission K=4 | yes | 0.578 [0.526, 0.628] | not met | none | no |

**NO-GO.**

## Readings

1. Harm is a prompt property (cross-GPU concordance, D1 clustering), but the causal features predict a single-decode harm only weakly (AUC 0.57 to 0.64; no variant reaches 0.65).
2. The same scores predict gains as well as harms (gain AUC 0.60 to 0.66). The features find fragile prompts, and fragile prompts flip in both directions. Thus a gate removes about as many gains as harms, and the net accuracy changes little.
3. The D1 label (at least one harm in 8 to 16 branches) is predictable inside D1 (AUC about 0.70 to 0.78), but a D1-trained model gives only 0.57 to 0.60 on the full-set harm. One decode is one noisy draw; even the non-causal other-GPU flip reaches only about 0.74.
4. The best AUC comes from prompt length and the target NLL of the prompt (longer, less familiar prompts are more fragile), plus a low margin in the first round.

## Power and limits

- Full sets: 88 + 94 harm rows over two decodes of 2240 prompts. With about 90 events per GPU, the 95% interval of an AUC is about +-0.06; per dataset (10 to 45 events) it is about +-0.10 to +-0.20.
- The accuracy loss of delta-4 is small (praj 10 prompts, 3090 19 prompts net) and its interval includes 0. Thus "loss recovered" is a ratio with a noisy denominator; its interval is very wide. Harm avoided and gain lost (counts) are easier to read.
- Seven variants and two models were compared; a GO from the best of them would need a fresh confirmation. The 3090 forward passes approximate the verifier statistics (other GPU and numerics; checked: entropy within about 0.02 nats of the D1 records).
- strict-K variants are approximate offline: delta-4 often admits inside the first K rounds.

## Checks

- praj: {'with_admission': 2232, 'prefix_rounds_equal': 2232, 'prefix_tokens_equal': 2232, 'p1_is_first_difference': 2232, 'no_admission': 8, 'no_admission_identical': 8}
- 3090: {'with_admission': 2233, 'prefix_rounds_equal': 2233, 'prefix_tokens_equal': 2233, 'p1_is_first_difference': 2233, 'no_admission': 7, 'no_admission_identical': 7}
