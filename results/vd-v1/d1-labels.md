# vd-v1 D1 labels: single-admission branches against strict

Generated: 2026-10-27 20:54 UTC / 2026-10-28 02:24 IST. Script: `scripts/vd_v1_d1_grade.py`. Inputs: `results/vd-v1-d1`, `/home/vipen/Documents/viplol/data/target-drift/vd-v1-d1/prompts.jsonl`. Labels: `results/vd-v1/d1-labels.jsonl` (10212 rows).

## 1. What the labels measure

- d_correct = branch pass - strict pass (-1, 0, +1): the paired change of correctness. This is the primary target of the judge. Its mean, given the features, is the effect of the admission on accuracy.
- d_rounds_total = strict rounds - branch rounds (positive: the branch is faster). value_k8 = tokens the branch commits in rounds j..j+7 minus tokens strict commits in the same rounds (j = the admission round; each side cut at its own output end). downstream_k8 = value_k8 - (omega + 1). d_len = branch length - strict length (tokens).
- y_prereg = branch pass and d_rounds_total >= 0 (the label of proposal section 4.4). It is reported, not trained: it mostly measures how difficult the prompt is.
- IPW: weight 1/incl_prob per branch, so the means refer to all candidates of the train prompts (the natural candidate distribution). Unweighted: the sampled branches as they are.
- 95% CI: cluster bootstrap over prompts, prompts drawn inside each domain (2000 resamples, seed 0).

## 2. Inputs and exclusions

- Strict records (train): 1254 prompts from 3 shard file(s); 0 broken line(s), 0 duplicate(s).
- Branches: 10212 from 3 shard file(s); 0 broken line(s), 0 duplicate(s).
- Excluded branches: no_prompt 0, no_record 0, not_admitted 0, prefix_not_identical 0, no_candidate 0, bad_incl_prob 0. Labelled: 10212.
- Grading: 11466 outputs, 0 from the cache, 11466 graded now (11463 distinct texts). Grader errors: 0.
- Checks (counted, not excluded): first rounds differ from strict in 0 branch(es); the admission round does not commit omega + 1 more tokens in 0; branch and candidate fields differ in 0.

## 3. Branches by domain and gap tier

| domain | prompts | [0,1) | [1,2) | [2,4) | [4,8] | all |
|---|---:|---:|---:|---:|---:|---:|
| gsm8k | 599 | 1216 | 1012 | 1086 | 936 | 4250 |
| math | 399 | 943 | 787 | 709 | 550 | 2989 |
| mbpp | 253 | 822 | 712 | 729 | 710 | 2973 |

## 4. Strict accuracy (train records)

| domain | prompts | strict pass | prompts with labels | strict pass there | incomplete |
|---|---:|---:|---:|---:|---:|
| gsm8k | 600 | 568 (94.7%) | 599 | 567 (94.7%) | 0 |
| math | 400 | 330 (82.5%) | 399 | 329 (82.5%) | 40 |
| mbpp | 254 | 127 (50.0%) | 253 | 126 (49.8%) | 1 |

## 5. Rates and means, IPW weights 1/incl_prob (natural candidate distribution)

harm = P(d = -1 | strict pass), help = P(d = +1 | strict fail), in %. d_correct in points per admission (x100). y_prereg in %. Cells: value [95% CI].

| group | branches | prompts | harm % | help % | d_correct (pts) | d_rounds_total | value_k8 | downstream_k8 | d_len | y_prereg % |
|---|---:|---:|---|---|---|---|---|---|---|---|
| pooled | 10212 | 1251 | 2.7 [1.7, 4.0] | 6.8 [4.5, 9.3] | +0.40 [-0.81, +1.59] | -0.07 [-1.58, +1.52] | +4.72 [+4.27, +5.19] | +0.53 [+0.08, +1.01] | +7.7 [-0.6, +16.4] | 46.3 [43.6, 49.0] |
| domain gsm8k | 4250 | 599 | 0.8 [0.4, 1.2] | 6.6 [3.3, 10.9] | -0.19 [-0.68, +0.30] | -0.37 [-1.72, +0.63] | +3.72 [+3.29, +4.21] | -0.37 [-0.81, +0.13] | +8.5 [+0.8, +20.4] | 65.7 [62.6, 68.5] |
| domain math | 2989 | 399 | 5.2 [2.8, 7.9] | 10.5 [6.4, 15.1] | +0.90 [-1.68, +3.32] | -0.05 [-3.08, +3.09] | +5.81 [+4.94, +6.69] | +1.43 [+0.56, +2.32] | +10.0 [-6.0, +27.1] | 40.6 [36.0, 45.3] |
| domain mbpp | 2973 | 253 | 1.5 [0.6, 2.5] | 1.3 [0.5, 2.3] | +0.20 [-0.44, +0.95] | +0.40 [-0.84, +1.62] | +3.82 [+3.29, +4.34] | -0.08 [-0.64, +0.45] | +0.8 [-7.7, +9.2] | 26.9 [22.3, 31.4] |
| tier [0,1) | 2981 | 1177 | 3.2 [1.4, 5.4] | 6.8 [3.7, 10.5] | +0.41 [-1.43, +2.17] | -0.60 [-2.75, +1.74] | +5.78 [+4.84, +6.76] | +1.34 [+0.38, +2.34] | +10.0 [-3.4, +23.0] | 44.1 [40.6, 47.7] |
| tier [1,2) | 2511 | 1140 | 1.9 [0.9, 3.0] | 7.6 [4.7, 11.1] | +1.10 [-0.22, +2.43] | +0.85 [-0.95, +2.66] | +4.00 [+3.35, +4.67] | -0.14 [-0.78, +0.49] | +4.1 [-7.2, +15.7] | 48.3 [45.2, 51.7] |
| tier [2,4) | 2524 | 1145 | 3.4 [2.1, 4.9] | 6.6 [3.4, 10.3] | -0.37 [-1.90, +1.16] | +0.37 [-1.35, +2.08] | +4.07 [+3.43, +4.72] | +0.11 [-0.52, +0.76] | +6.1 [-3.9, +17.0] | 47.4 [44.6, 50.2] |
| tier [4,8] | 2196 | 1063 | 2.0 [1.2, 3.0] | 5.7 [3.4, 8.4] | +0.34 [-0.70, +1.36] | -0.65 [-1.85, +0.48] | +3.87 [+3.20, +4.64] | -0.01 [-0.70, +0.77] | +9.1 [+1.3, +17.7] | 47.8 [44.9, 50.6] |

## 6. Rates and means, unweighted (sampled branches)

harm = P(d = -1 | strict pass), help = P(d = +1 | strict fail), in %. d_correct in points per admission (x100). y_prereg in %. Cells: value [95% CI].

| group | branches | prompts | harm % | help % | d_correct (pts) | d_rounds_total | value_k8 | downstream_k8 | d_len | y_prereg % |
|---|---:|---:|---|---|---|---|---|---|---|---|
| pooled | 10212 | 1251 | 1.4 [1.0, 1.8] | 5.0 [3.6, 6.5] | +0.17 [-0.31, +0.66] | -0.34 [-0.88, +0.17] | +3.90 [+3.64, +4.17] | -0.26 [-0.52, +0.01] | +6.3 [+2.5, +10.2] | 52.4 [50.4, 54.3] |
| domain gsm8k | 4250 | 599 | 0.6 [0.3, 0.9] | 9.6 [5.0, 15.1] | +0.00 [-0.42, +0.47] | +0.01 [-0.57, +0.48] | +3.48 [+3.09, +3.89] | -0.66 [-1.05, -0.26] | +4.8 [+1.2, +9.7] | 67.0 [64.8, 69.3] |
| domain math | 2989 | 399 | 2.7 [1.8, 3.7] | 13.0 [8.5, 18.0] | +0.27 [-1.10, +1.59] | -1.31 [-2.66, -0.11] | +4.68 [+4.11, +5.23] | +0.28 [-0.29, +0.82] | +12.7 [+4.0, +22.3] | 53.4 [50.2, 56.6] |
| domain mbpp | 2973 | 253 | 1.4 [0.6, 2.3] | 1.6 [0.7, 2.8] | +0.30 [-0.37, +1.10] | +0.12 [-0.82, +1.00] | +3.71 [+3.25, +4.18] | -0.23 [-0.70, +0.24] | +1.9 [-6.4, +9.0] | 30.3 [25.8, 34.7] |
| tier [0,1) | 2981 | 1177 | 1.1 [0.7, 1.6] | 4.5 [2.7, 6.6] | +0.17 [-0.40, +0.74] | -0.36 [-0.93, +0.21] | +4.15 [+3.69, +4.61] | -0.29 [-0.75, +0.17] | +5.7 [+1.5, +9.9] | 55.1 [52.8, 57.5] |
| tier [1,2) | 2511 | 1140 | 1.0 [0.6, 1.5] | 6.1 [3.9, 8.6] | +0.68 [+0.00, +1.40] | +0.04 [-0.68, +0.74] | +3.85 [+3.35, +4.37] | -0.35 [-0.86, +0.17] | +3.5 [-3.2, +9.6] | 52.9 [50.6, 55.4] |
| tier [2,4) | 2524 | 1145 | 2.0 [1.3, 2.6] | 4.5 [2.8, 6.4] | -0.36 [-1.05, +0.35] | -0.33 [-1.16, +0.37] | +3.87 [+3.36, +4.37] | -0.13 [-0.63, +0.38] | +6.7 [+1.0, +12.9] | 50.7 [48.3, 53.1] |
| tier [4,8] | 2196 | 1063 | 1.6 [1.0, 2.3] | 5.1 [3.2, 7.1] | +0.18 [-0.59, +0.92] | -0.78 [-1.69, +0.03] | +3.62 [+3.11, +4.20] | -0.26 [-0.79, +0.34] | +9.8 [+4.2, +16.0] | 49.9 [47.3, 52.5] |

## 7. Grade status counts

| domain | output | statuses |
|---|---|---|
| gsm8k | strict | correct: 568, unparsed: 4, wrong: 28 |
| gsm8k | branch | correct: 4000, no-answer: 8, unparsed: 25, wrong: 217 |
| math | strict | correct: 330, no-answer: 40, wrong: 30 |
| math | branch | correct: 2437, no-answer: 332, wrong: 220 |
| mbpp | strict | failed: 124, no-code: 3, passed: 127 |
| mbpp | branch | failed: 1643, no-code: 20, passed: 1310 |

## 8. Limits

- A label is one greedy path. Section 16 of the proposal shows that most outcome flips look like a new sample of a fragile prompt. A single d_correct is noisy; only means over many branches carry signal.
- Branches are sampled per gap tier (incl_prob). The IPW means refer to the candidates of the train prompts, not to the admissions of an online rule (the ledger and the second admission per block are not in a single-admission branch).
- Grades have errors (proposal section 16.3 lists MATH artifacts). One grader grades strict and branch. A grader error changes d_correct only when it affects one of the two answers and not the other.
