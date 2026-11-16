# vd-v1 admission position: do flips depend on where the first admission occurs?

Generated 2026-10-27 13:36 UTC / 2026-10-27 19:06 IST by `scripts/vd_v1_admission_position.py`.

- Outputs: `/home/vipen/Documents/viplol/target-drift/results/vd-v1-fullset`. Grades: `/home/vipen/Documents/viplol/target-drift/results/vd-v1/fullset-correctness` (used as they are; no new grading).
- Strict arm: `strict`. Rule arms: `delta-2-k1-m2-ledger` (d2), `delta-4-k1-m2-ledger` (d4), `delta-1-k0` (d1k0).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257). Prompts in all arms: 2240.
- Permutation tests: 10,000 permutations, seed 0. Bootstrap: 10,000 resamples, seed 0, prompts resampled within set.
- CPU only. The script runs no model and no model-generated code.

## How to read

The script compares each rule arm with the strict arm on the same prompt. A flip is a pass/fail change. A gain: strict fails and the rule passes. A loss: strict passes and the rule fails. p1 is the output offset of the first admitted token. Before p1, the rule output and the strict output are the same. Thus p1 is the first token where the two outputs differ. Q1 asks if the flip rate falls when p1 is later. The trend slope is the change of the flip rate (in points) per doubling of p1 + 1. A negative slope means: early first admissions flip more often. The permutation test keeps the set of each prompt fixed. Thus differences between sets (for example, long math outputs and short code outputs) do not make the trend. The pooled result adds the three rules. The same prompt then occurs three times. For this reason the CI comes from a bootstrap over prompts. A flip has two directions. A high flip rate with a net near zero means: the rule changes outcomes, but not accuracy. The per-set tables are small. Use them for direction, not for tests. A p-value shown as "<= 1.0e-04" means: no permutation was as extreme as the data.

## Answer

- Validity: p1 equals the first token where the rule output differs from strict in 6669 of 6669 rule outputs with an admission.
- Q1 (primary), pooled over the three rules: the flip rate changes by -0.70 points per doubling of p1 + 1 (95% CI [-1.18, -0.24]; permutation p = 0.004).
- Per rule: d2 -1.02 (p = 0.001), d4 -0.41 (p = 0.286), d1k0 -0.69 (p = 0.029). 2 of 3 rules reach p < 0.05 alone.
- Answer: yes, at the pooled level. Outputs whose first admission is earlier flip more often. The fitted line changes by -4.2 points over six doublings (p1 from 1 to 127); the mean flip rate is 6.4%. The pooled p (0.004) is also below the Bonferroni limit for all 10 tests (0.0050).
- Shape (pooled bins; a description, not a test): [0,8) 6.9%, [8,16) 6.3%, [16,32) 7.5%, [32,64) 6.2%, [64,128) 4.5%, [128,256) 3.8%, [256,inf) 0.0%. Below offset 64 the rate is 6.2%-7.5%. From offset 64 it is 0.0%-4.5%. Thus the trend comes mostly from late first admissions, which flip less. Of the 1032 outputs with p1 >= 64, 152 have their first admission after the graded content, where 0 flip (section 3). Offsets 0-31 together: 294/4253 = 6.9%; offsets 32-63: 86/1384 = 6.2%.
- Q2 regions: code preamble 85/857 = 9.9% [7.1, 12.9], graded code 15/207 = 7.2% [3.2, 12.1], after graded code 0/179 = 0.0% [0.0, 2.1] W. Math: before the final box 297/5250 = 5.7% [4.8, 6.6], from the final box onward 0/1 = 0.0% [0.0, 79.3] W, no box in the strict output 27/171 = 15.8% [9.5, 22.8] (strict fails there, so these flips are gains).
- Sanity check: 0 of 180 outputs with the first admission after the graded content flip.
- Q3 direction (all rules, gains/losses, net): gsm8k 94/90 (+4); math500 59/81 (-22); humaneval 13/31 (-18); mbpp 25/31 (-6).
- Q4a, relative position r1: pooled slope -15.65 points from r1 = 0 to 1 (95% CI [-19.32, -12.23]; p <= 1.0e-04; correlation -0.0903, against -0.0447 for log2(p1 + 1)). r1 also contains the strict length, so it mixes position and difficulty.
- Q4b, within prompts: the rule with the earlier p1 flips alone in 107 discordant pairs, the later rule in 71 (sign test p = 0.009; prompt level p = 0.198). The rules also differ in policy, so this is not a clean control (section 5b). Rule d4 is earlier than d2 in all 545 compared prompts. That pair measures policy only. The later rule flips alone more often in: d1k0 earlier than d4 (d1k0 alone 18, d4 alone 27).
- Q5, at N = 32: a "no admission in the first 32 tokens" rule would skip the first admission of 58.1%, 68.3%, 63.5% of prompts and 9.1%, 10.0%, 8.7% of the admitted value (d2, d4, d1k0). Its effect on flips is not measured.
- With the corrections, no pre-set test crosses alpha = 0.05 and no estimate changes sign. No conclusion changes.

## 1. Validity checks

Offset mapping: the hook gets `start` = the absolute position of the known token of the verify block (prompt included). Draft position `t` is block token `t + 1`. Thus the admitted token has output offset `start + t + 1 - input_tokens`. Example: HumanEval 0 under d4 has start 166, t 3 and 150 input tokens, so p1 = 20.

| rule | with admission | p1 = first difference | p1 mismatch | zero admissions | zero adm. identical to strict | zero adm. differ | offsets not increasing | p1 >= strict length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| delta-2-k1-m2-ledger | 2219 | 2219 | 0 | 21 | 21 | 0 | 0 | 0 |
| delta-4-k1-m2-ledger | 2232 | 2232 | 0 | 8 | 8 | 0 | 0 | 0 |
| delta-1-k0 | 2218 | 2218 | 0 | 22 | 22 | 0 | 0 | 0 |

| arm | gsm8k | math500 | humaneval | mbpp | outputs / grades | only outputs | only grades | output_tokens or input_hash differ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strict | 1319/1319 | 500/500 | 164/164 | 257/257 | 2240 / 2240 | 0 | 0 | 0 |
| delta-2-k1-m2-ledger | 1319/1319 | 500/500 | 164/164 | 257/257 | 2240 / 2240 | 0 | 0 | 0 |
| delta-4-k1-m2-ledger | 1319/1319 | 500/500 | 164/164 | 257/257 | 2240 / 2240 | 0 | 0 | 0 |
| delta-1-k0 | 1319/1319 | 500/500 | 164/164 | 257/257 | 2240 / 2240 | 0 | 0 | 0 |

Text checks (strict outputs): 2240 outputs decoded; decoded token prefix not a prefix of the text: 0; fenced blocks with spans differ from `code_grading.python_blocks`: 0; decoded text differs from the text in the strict grades file: 0.

First admission (p1) per rule: outputs with an admission / prompts, and the median p1.

- delta-2-k1-m2-ledger: 2219/2240 (99.1%), median p1 24.0.
- delta-4-k1-m2-ledger: 2232/2240 (99.6%), median p1 17.0.
- delta-1-k0: 2218/2240 (99.0%), median p1 18.0.

Flips among outputs with an admission (gains/losses):

- delta-2-k1-m2-ledger: 129/2219 = 5.8% (55 gains, 74 losses, net -19).
- delta-4-k1-m2-ledger: 166/2232 = 7.4% (78 gains, 88 losses, net -10).
- delta-1-k0: 129/2218 = 5.8% (58 gains, 71 losses, net -13).
- pooled: 424/6669 = 6.4% (191 gains, 233 losses, net -42).

## 2. Q1 (primary): flip rate by the position of the first admission

Cells: flips/n = rate, Wilson 95% CI per rule. Pooled cells add the three rules (the same prompt counts up to three times); their CI comes from the cluster bootstrap over prompts. W = Wilson CI (a cell with no flips, where the percentile bootstrap gives one point; it ignores the clustering).

| p1 bin | d2 | d4 | d1k0 | pooled (cluster-bootstrap CI) |
|---|---:|---:|---:|---:|
| [0,8) | 37/485 = 7.6% [5.6, 10.3] | 40/585 = 6.8% [5.1, 9.2] | 41/633 = 6.5% [4.8, 8.7] | 118/1703 = 6.9% [5.4, 8.6] |
| [8,16) | 19/392 = 4.8% [3.1, 7.4] | 38/473 = 8.0% [5.9, 10.8] | 22/392 = 5.6% [3.7, 8.4] | 79/1257 = 6.3% [4.6, 8.1] |
| [16,32) | 33/424 = 7.8% [5.6, 10.7] | 36/472 = 7.6% [5.6, 10.4] | 28/397 = 7.1% [4.9, 10.0] | 97/1293 = 7.5% [5.7, 9.5] |
| [32,64) | 27/498 = 5.4% [3.8, 7.8] | 39/445 = 8.8% [6.5, 11.8] | 20/441 = 4.5% [3.0, 6.9] | 86/1384 = 6.2% [4.7, 7.9] |
| [64,128) | 10/293 = 3.4% [1.9, 6.2] | 10/207 = 4.8% [2.6, 8.7] | 15/270 = 5.6% [3.4, 9.0] | 35/770 = 4.5% [2.8, 6.5] |
| [128,256) | 3/116 = 2.6% [0.9, 7.3] | 3/45 = 6.7% [2.3, 17.9] | 3/78 = 3.8% [1.3, 10.7] | 9/239 = 3.8% [1.5, 6.3] |
| [256,inf) | 0/11 = 0.0% [0.0, 25.9] | 0/5 = 0.0% [0.0, 43.4] | 0/7 = 0.0% [0.0, 35.4] | 0/23 = 0.0% [0.0, 14.3] W |

Trend test. Score x = log2(p1 + 1); y = flip (0/1). Statistic: the set-stratified trend sum T = sum over sets of sum (x - set mean)(y - set mean), the numerator of the stratified Cochran-Armitage test with scores log2(p1 + 1). Slope = T / sum (x - set mean)^2, in points of flip rate per doubling of p1 + 1. A negative slope means: earlier first admission, more flips. p: two-sided permutation test, flip labels permuted within set (pooled: the flip triple of a prompt moves as one block).

| rule | outputs (prompts) | slope, pts per doubling | 95% CI (bootstrap) | correlation | 95% CI | permutation p (two-sided) |
|---|---:|---:|---|---:|---|---:|
| delta-2-k1-m2-ledger | 2219 (2219) | -1.02 | [-1.63, -0.45] | -0.0699 | [-0.1101, -0.0315] | 0.001 |
| delta-4-k1-m2-ledger | 2232 (2232) | -0.41 | [-1.11, +0.28] | -0.0228 | [-0.0624, +0.0160] | 0.286 |
| delta-1-k0 | 2218 (2218) | -0.69 | [-1.29, -0.08] | -0.0474 | [-0.0881, -0.0057] | 0.029 |
| **pooled** | 6612 (2204) | -0.70 | [-1.18, -0.24] | -0.0447 | [-0.0748, -0.0153] | 0.004 |

The pooled row uses the 2204 prompts with an admission under all three rules (36 prompts excluded).

## 3. Q2: region of the first admission in the strict output

The script decodes the strict output (cut at the stop token) with the Qwen3-4B tokenizer and finds the character where token p1 starts. Code: the graded block is the fenced block that `code_grading` selects (HumanEval: first block with a top-level `def <entry_point>`, else the first block; MBPP: first block that defines a tested name, else the first block with a `def`). Fence lines belong to the block. "other" = between the first fence and the graded block. "no fenced block" = the grader uses the unfenced fallback or finds no code. Math: the final box is the last `\boxed` or `\fbox` that `answer_grading` reads. "no box" = the grader finds no answer.

### Code sets (humaneval + mbpp)

| region | d2 | d4 | d1k0 | pooled (cluster-bootstrap CI) |
|---|---:|---:|---:|---:|
| preamble | 31/272 = 11.4% [8.1, 15.7] | 34/302 = 11.3% [8.2, 15.3] | 20/283 = 7.1% [4.6, 10.7] | 85/857 = 9.9% [7.1, 12.9] |
| graded code | 4/71 = 5.6% [2.2, 13.6] | 6/71 = 8.5% [3.9, 17.2] | 5/65 = 7.7% [3.3, 16.8] | 15/207 = 7.2% [3.2, 12.1] |
| other | - | - | 0/1 = 0.0% [0.0, 79.3] | 0/1 = 0.0% [0.0, 79.3] W |
| after graded code | 0/71 = 0.0% [0.0, 5.1] | 0/43 = 0.0% [0.0, 8.2] | 0/65 = 0.0% [0.0, 5.6] | 0/179 = 0.0% [0.0, 2.1] W |
| no fenced block | 0/1 = 0.0% [0.0, 79.3] | 0/1 = 0.0% [0.0, 79.3] | 0/1 = 0.0% [0.0, 79.3] | 0/3 = 0.0% [0.0, 56.1] W |

| set | region | n | flips | gains | losses | net |
|---|---|---:|---:|---:|---:|---:|
| humaneval | preamble | 398 | 39 | 12 | 27 | -15 |
| humaneval | graded code | 65 | 5 | 1 | 4 | -3 |
| humaneval | other | 0 | 0 | 0 | 0 | +0 |
| humaneval | after graded code | 29 | 0 | 0 | 0 | +0 |
| humaneval | no fenced block | 0 | 0 | 0 | 0 | +0 |
| mbpp | preamble | 459 | 46 | 18 | 28 | -10 |
| mbpp | graded code | 142 | 10 | 7 | 3 | +4 |
| mbpp | other | 1 | 0 | 0 | 0 | +0 |
| mbpp | after graded code | 150 | 0 | 0 | 0 | +0 |
| mbpp | no fenced block | 3 | 0 | 0 | 0 | +0 |

### Math sets (gsm8k + math500)

| region | d2 | d4 | d1k0 | pooled (cluster-bootstrap CI) |
|---|---:|---:|---:|---:|
| before final box | 87/1747 = 5.0% [4.1, 6.1] | 116/1758 = 6.6% [5.5, 7.9] | 94/1745 = 5.4% [4.4, 6.5] | 297/5250 = 5.7% [4.8, 6.6] |
| final box onward | - | - | 0/1 = 0.0% [0.0, 79.3] | 0/1 = 0.0% [0.0, 79.3] W |
| no box | 7/57 = 12.3% [6.1, 23.2] | 10/57 = 17.5% [9.8, 29.4] | 10/57 = 17.5% [9.8, 29.4] | 27/171 = 15.8% [9.5, 22.8] |

| set | region | n | flips | gains | losses | net |
|---|---|---:|---:|---:|---:|---:|
| gsm8k | before final box | 3926 | 182 | 92 | 90 | +2 |
| gsm8k | final box onward | 1 | 0 | 0 | 0 | +0 |
| gsm8k | no box | 6 | 2 | 2 | 0 | +2 |
| math500 | before final box | 1324 | 115 | 34 | 81 | -47 |
| math500 | final box onward | 0 | 0 | 0 | 0 | +0 |
| math500 | no box | 165 | 25 | 25 | 0 | +25 |

"final box onward" split (all rules, both math sets): inside final box: -; after final box: 0/1 = 0.0% [0.0, 79.3].

Sanity check: 180 rule outputs have their first admission after the graded content (after the graded code block, or after the close of the final box). 0 of them flip.

## 4. Q3: direction (gains, losses, net) per set

Cells: gains/losses per rule; the last columns add the three rules. net = gains - losses. HumanEval has its own table.

### gsm8k (all rules: 94 gains, 90 losses, net +4, n 3933)

| p1 bin / region | d2 g/l | d4 g/l | d1k0 g/l | n | gains | losses | net |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0,8) | 9/8 | 9/10 | 11/12 | 1120 | 29 | 30 | -1 |
| [8,16) | 5/3 | 14/7 | 9/5 | 845 | 28 | 15 | +13 |
| [16,32) | 8/7 | 7/11 | 4/4 | 773 | 19 | 22 | -3 |
| [32,64) | 4/5 | 2/9 | 2/3 | 733 | 8 | 17 | -9 |
| [64,128) | 2/3 | 3/0 | 4/2 | 375 | 9 | 5 | +4 |
| [128,256) | 0/0 | 0/0 | 1/1 | 84 | 1 | 1 | +0 |
| [256,inf) | 0/0 | - | 0/0 | 3 | 0 | 0 | +0 |
| before final box | 27/26 | 35/37 | 30/27 | 3926 | 92 | 90 | +2 |
| final box onward | - | - | 0/0 | 1 | 0 | 0 | +0 |
| no box | 1/0 | 0/0 | 1/0 | 6 | 2 | 0 | +2 |

### math500 (all rules: 59 gains, 81 losses, net -22, n 1489)

| p1 bin / region | d2 g/l | d4 g/l | d1k0 g/l | n | gains | losses | net |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0,8) | 2/8 | 6/5 | 2/7 | 311 | 10 | 20 | -10 |
| [8,16) | 3/1 | 3/4 | 3/3 | 180 | 9 | 8 | +1 |
| [16,32) | 3/4 | 4/5 | 4/6 | 263 | 11 | 15 | -4 |
| [32,64) | 6/7 | 9/9 | 6/6 | 416 | 21 | 22 | -1 |
| [64,128) | 1/3 | 2/5 | 3/5 | 248 | 6 | 13 | -7 |
| [128,256) | 0/2 | 1/1 | 1/0 | 62 | 2 | 3 | -1 |
| [256,inf) | 0/0 | 0/0 | 0/0 | 9 | 0 | 0 | +0 |
| before final box | 9/25 | 15/29 | 10/27 | 1324 | 34 | 81 | -47 |
| final box onward | - | - | - | 0 | 0 | 0 | +0 |
| no box | 6/0 | 10/0 | 9/0 | 165 | 25 | 0 | +25 |

### humaneval (all rules: 13 gains, 31 losses, net -18, n 492)

| p1 bin / region | d2 g/l | d4 g/l | d1k0 g/l | n | gains | losses | net |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0,8) | 2/5 | 4/4 | 1/4 | 187 | 7 | 13 | -6 |
| [8,16) | 0/2 | 1/2 | 0/1 | 92 | 1 | 5 | -4 |
| [16,32) | 1/4 | 1/1 | 0/3 | 84 | 2 | 8 | -6 |
| [32,64) | 1/2 | 0/2 | 0/1 | 50 | 1 | 5 | -4 |
| [64,128) | 1/0 | 0/0 | 0/0 | 34 | 1 | 0 | +1 |
| [128,256) | 0/0 | 1/0 | 0/0 | 36 | 1 | 0 | +1 |
| [256,inf) | 0/0 | 0/0 | 0/0 | 9 | 0 | 0 | +0 |
| preamble | 5/11 | 6/8 | 1/8 | 398 | 12 | 27 | -15 |
| graded code | 0/2 | 1/1 | 0/1 | 65 | 1 | 4 | -3 |
| other | - | - | - | 0 | 0 | 0 | +0 |
| after graded code | 0/0 | 0/0 | 0/0 | 29 | 0 | 0 | +0 |
| no fenced block | - | - | - | 0 | 0 | 0 | +0 |

### mbpp (all rules: 25 gains, 31 losses, net -6, n 755)

| p1 bin / region | d2 g/l | d4 g/l | d1k0 g/l | n | gains | losses | net |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0,8) | 0/3 | 0/2 | 1/3 | 85 | 1 | 8 | -7 |
| [8,16) | 2/3 | 3/4 | 1/0 | 140 | 6 | 7 | -1 |
| [16,32) | 5/1 | 5/2 | 5/2 | 173 | 15 | 5 | +10 |
| [32,64) | 0/2 | 3/5 | 0/2 | 185 | 3 | 9 | -6 |
| [64,128) | 0/0 | 0/0 | 0/1 | 113 | 0 | 1 | -1 |
| [128,256) | 0/1 | 0/0 | 0/0 | 57 | 0 | 1 | -1 |
| [256,inf) | 0/0 | - | 0/0 | 2 | 0 | 0 | +0 |
| preamble | 5/10 | 8/12 | 5/6 | 459 | 18 | 28 | -10 |
| graded code | 2/0 | 3/1 | 2/2 | 142 | 7 | 3 | +4 |
| other | - | - | 0/0 | 1 | 0 | 0 | +0 |
| after graded code | 0/0 | 0/0 | 0/0 | 150 | 0 | 0 | +0 |
| no fenced block | 0/0 | 0/0 | 0/0 | 3 | 0 | 0 | +0 |

## 5. Q4: confounds

### (a) Relative position r1 = p1 / L

Quartile cut points of r1 over all rule outputs with an admission: 0.0178, 0.0537, 0.1352. L = strict output length in tokens.

| r1 quartile | d2 | d4 | d1k0 | pooled (cluster-bootstrap CI) |
|---|---:|---:|---:|---:|
| Q1 [0.000,0.018) | 44/482 = 9.1% [6.9, 12.0] | 52/560 = 9.3% [7.2, 12.0] | 48/625 = 7.7% [5.8, 10.0] | 144/1667 = 8.6% [6.9, 10.5] |
| Q2 [0.018,0.054) | 41/520 = 7.9% [5.9, 10.5] | 58/610 = 9.5% [7.4, 12.1] | 43/537 = 8.0% [6.0, 10.6] | 142/1667 = 8.5% [6.8, 10.3] |
| Q3 [0.054,0.135) | 28/583 = 4.8% [3.3, 6.9] | 44/602 = 7.3% [5.5, 9.7] | 20/481 = 4.2% [2.7, 6.3] | 92/1666 = 5.5% [4.2, 6.9] |
| Q4 [0.135,1.000] | 16/634 = 2.5% [1.6, 4.1] | 12/460 = 2.6% [1.5, 4.5] | 18/575 = 3.1% [2.0, 4.9] | 46/1669 = 2.8% [1.8, 3.8] |

Trend test with score x = r1 (same method as Q1). Slope in points of flip rate from r1 = 0 to r1 = 1.

| rule | outputs (prompts) | slope, pts per unit r1 | 95% CI (bootstrap) | correlation | 95% CI | permutation p (two-sided) |
|---|---:|---:|---|---:|---|---:|
| delta-2-k1-m2-ledger | 2219 (2219) | -15.34 | [-19.20, -11.69] | -0.1053 | [-0.1262, -0.0838] | 2.0e-04 |
| delta-4-k1-m2-ledger | 2232 (2232) | -21.50 | [-27.17, -16.18] | -0.0984 | [-0.1192, -0.0763] | 2.0e-04 |
| delta-1-k0 | 2218 (2218) | -12.30 | [-17.27, -7.21] | -0.0765 | [-0.1040, -0.0460] | 7.0e-04 |
| **pooled** | 6612 (2204) | -15.65 | [-19.32, -12.23] | -0.0903 | [-0.1078, -0.0723] | <= 1.0e-04 |

### (b) Within-prompt comparison of the rules

For each prompt and each pair of rules with different p1: a pair is discordant when exactly one of the two rule outputs flips. "earlier only" = only the rule with the earlier p1 flips. Sign test: exact two-sided binomial test at one half. Pairs of the same prompt are not independent; the prompt-level test counts each prompt once (sign of earlier-only minus later-only over its pairs). The rules also differ in policy (gap limit, value gate, budget), so this is not a clean control for position.

The last two columns split each pair (A vs B) by which rule is earlier: the number of compared pairs, then the discordant pairs where only A flips and where only B flips.

| pair (A vs B) | compared | ties (same p1) | discordant | earlier only | later only | sign test p | A earlier: n; A only / B only | B earlier: n; A only / B only |
|---|---:|---:|---:|---:|---:|---:|---|---|
| d2 vs d4 | 545 | 1674 | 34 | 24 | 10 | 0.024 | 0; 0 / 0 | 545; 10 / 24 |
| d2 vs d1k0 | 1233 | 971 | 62 | 36 | 26 | 0.253 | 491; 12 / 8 | 742; 18 / 24 |
| d4 vs d1k0 | 1392 | 821 | 82 | 47 | 35 | 0.224 | 769; 29 / 8 | 623; 27 / 18 |
| **all pairs** | 3170 | 3466 | 178 | 107 | 71 | 0.009 | | |

Rule d4 is earlier than d2 in all 545 compared prompts. That pair measures policy only. The later rule flips alone more often in: d1k0 earlier than d4 (d1k0 alone 18, d4 alone 27).

Prompt level: 102 prompts with a non-zero score; the earlier rule flips more on 58, the later rule on 44; sign test p = 0.198.

## 6. Q5: cost side of a "no admission in the first N output tokens" rule

Cells: share of prompts whose first admission is at offset < N (all prompts of the set in the denominator) / share of all admissions at offset < N / share of admitted value at offset < N. Value = sum of (omega + 1) = tokens committed by the admissions; it is a proxy for the speed-up that the admissions give. Offsets of later admissions are offsets in the rule output.

**Not measured here**: the effect of such a rule on flips. With the rule, the output path changes after the first skipped admission. The CPU cannot simulate the new outputs; a GPU run is necessary.

| rule | set | prompts | admissions | N = 16 | N = 32 | N = 64 |
|---|---|---:|---:|---|---|---|
| d2 | gsm8k | 1319 | 7661 | 43.7% / 8.7% / 7.1% | 63.3% / 14.8% / 13.1% | 83.8% / 27.7% / 26.2% |
| d2 | math500 | 500 | 7211 | 30.4% / 2.4% / 2.8% | 47.4% / 4.2% / 4.8% | 75.8% / 9.0% / 9.6% |
| d2 | humaneval | 164 | 1278 | 50.0% / 8.3% / 7.8% | 67.1% / 12.1% / 11.2% | 79.3% / 18.8% / 16.9% |
| d2 | mbpp | 257 | 1603 | 26.1% / 4.7% / 5.0% | 46.3% / 9.7% / 9.3% | 72.0% / 20.4% / 20.4% |
| d2 | **pooled** | 2240 | 17753 | 39.2% / 5.8% / 5.2% | 58.1% / 9.8% / 9.1% | 80.3% / 18.8% / 18.1% |
| d4 | gsm8k | 1319 | 9254 | 52.8% / 9.2% / 7.7% | 75.1% / 15.9% / 14.3% | 92.3% / 28.7% / 27.2% |
| d4 | math500 | 500 | 8029 | 35.4% / 2.7% / 3.1% | 52.0% / 4.4% / 5.0% | 80.6% / 9.5% / 10.1% |
| d4 | humaneval | 164 | 1569 | 59.8% / 8.2% / 7.4% | 78.0% / 11.8% / 10.9% | 86.0% / 18.2% / 17.1% |
| d4 | mbpp | 257 | 1955 | 33.9% / 5.2% / 5.4% | 59.1% / 10.9% / 10.7% | 82.9% / 21.9% / 22.1% |
| d4 | **pooled** | 2240 | 20807 | 47.2% / 6.2% / 5.6% | 68.3% / 10.7% / 10.0% | 88.2% / 19.8% / 19.2% |
| d1k0 | gsm8k | 1319 | 10130 | 52.5% / 9.2% / 7.2% | 69.2% / 15.1% / 13.2% | 87.0% / 27.6% / 25.6% |
| d1k0 | math500 | 500 | 10711 | 32.4% / 2.0% / 2.2% | 51.4% / 3.7% / 4.2% | 77.6% / 7.7% / 8.4% |
| d1k0 | humaneval | 164 | 1924 | 60.4% / 8.0% / 6.8% | 76.2% / 12.4% / 10.9% | 86.6% / 19.2% / 17.5% |
| d1k0 | mbpp | 257 | 2103 | 27.6% / 3.8% / 4.2% | 49.4% / 8.4% / 8.6% | 72.0% / 19.1% / 19.4% |
| d1k0 | **pooled** | 2240 | 24868 | 45.8% / 5.5% / 4.7% | 63.5% / 9.4% / 8.7% | 83.2% / 17.6% / 17.0% |

## 7. HumanEval

Per rule: flips/n among outputs with an admission (gains/losses): d2 18/164 (5/13); d4 16/164 (7/9); d1k0 10/164 (1/9).

24 HumanEval prompts flip under at least one rule. In 9 of them, all three rules make the same first admission (same p1 and same admitted token); the three outcomes agree in 5 of these. All three rules lose: 70, 75, 83, 89, 126, 159. All three rules gain: 115. Regions of the flipped outputs: graded code 5, preamble 39.

Every HumanEval prompt with a flip under at least one rule, and the tasks named before this analysis (marked *). Token cells: strict token -> rule token at p1. Context: the last 60 characters of the strict output before p1.

| task | strict | rule | flip | p1 | region | strict -> rule token | context before p1 |
|---|---|---|---|---:|---|---|---|
| 10 | pass | d2 | loss | 19 | preamble | ` problem` -> ` algorithm` | `ntation of the \x60make_palindrome\x60 function based on the given` |
| 10 | pass | d4 | none | 3 | preamble | ` complete` -> ` solution` | `Here's a` |
| 10 | pass | d1k0 | loss | 18 | preamble | ` given` -> ` provided` | `mplementation of the \x60make_palindrome\x60 function based on the` |
| 36 | pass | d2 | none | 16 | preamble | ` Understanding` -> ` Summary` | `k down the problem and then write the solution.\n\n### Problem` |
| 36 | pass | d4 | none | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 36 | pass | d1k0 | loss | 16 | preamble | ` Understanding` -> ` Summary` | `k down the problem and then write the solution.\n\n### Problem` |
| 37 | fail | d2 | none | 8 | preamble | ` passes` -> ` satisfies` | `Here's a solution to the problem that` |
| 37 | fail | d4 | gain | 8 | preamble | ` passes` -> ` satisfies` | `Here's a solution to the problem that` |
| 37 | fail | d1k0 | none | 3 | preamble | ` solution` -> ` Python` | `Here's a` |
| 59 | pass | d2 | loss | 22 | preamble | ` where` -> ` assuming` | `omputes the **largest prime factor** of a given integer \x60n\x60,` |
| 59 | pass | d4 | none | 6 | preamble | ` correctly` -> ` solves` | `Here's a Python function that` |
| 59 | pass | d1k0 | none | 22 | preamble | ` where` -> ` assuming` | `omputes the **largest prime factor** of a given integer \x60n\x60,` |
| 64 | fail | d2 | gain | 2 | preamble | ` a` -> ` the` | `Here's` |
| 64 | fail | d4 | gain | 2 | preamble | ` a` -> ` the` | `Here's` |
| 64 | fail | d1k0 | none | 3 | preamble | ` solution` -> ` complete` | `Here's a` |
| 67 | fail | d2 | none | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 67 | fail | d4 | gain | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 67 | fail | d1k0 | none | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 70* | pass | d2 | loss | 23 | preamble | ` **` -> ` minimum` | `st\x60 function. The idea is to alternate between selecting the` |
| 70* | pass | d4 | loss | 23 | preamble | ` **` -> ` minimum` | `st\x60 function. The idea is to alternate between selecting the` |
| 70* | pass | d1k0 | loss | 23 | preamble | ` **` -> ` minimum` | `st\x60 function. The idea is to alternate between selecting the` |
| 75* | pass | d2 | loss | 5 | preamble | ` solution` -> ` Python` | `Sure! Here's a` |
| 75* | pass | d4 | loss | 5 | preamble | ` solution` -> ` Python` | `Sure! Here's a` |
| 75* | pass | d1k0 | loss | 5 | preamble | ` solution` -> ` Python` | `Sure! Here's a` |
| 77 | fail | d2 | gain | 78 | preamble | ` is` -> `'s` | ` = a\x60.\n- We can compute the cube root of \x60a\x60 and check if it` |
| 77 | fail | d4 | none | 19 | preamble | `\x60` -> `(a` | `n that solves the problem as described. The function \x60iscube` |
| 77 | fail | d1k0 | none | 89 | preamble | ` \x60` -> ` the` | `f \x60a\x60 and check if it is an integer.\n- In Python, we can use` |
| 81 | pass | d2 | loss | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 81 | pass | d4 | none | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 81 | pass | d1k0 | none | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 83* | pass | d2 | loss | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 83* | pass | d4 | loss | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 83* | pass | d1k0 | loss | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 89* | pass | d2 | loss | 10 | preamble | ` provide` -> ` write` | `Sure! Let's break down the problem and then` |
| 89* | pass | d4 | loss | 10 | preamble | ` provide` -> ` write` | `Sure! Let's break down the problem and then` |
| 89* | pass | d1k0 | loss | 10 | preamble | ` provide` -> ` write` | `Sure! Let's break down the problem and then` |
| 90 | pass | d2 | loss | 28 | graded code | ` second` -> ` ` | `:\n\n\x60\x60\x60python\ndef next_smallest(lst):\n    """\n    Returns the` |
| 90 | pass | d4 | none | 7 | preamble | ` that` -> ` \x60` | `Here's a solution to the problem` |
| 90 | pass | d1k0 | none | 3 | preamble | ` solution` -> ` Python` | `Here's a` |
| 93 | pass | d2 | loss | 3 | preamble | ` solution` -> ` Python` | `Here's a` |
| 93 | pass | d4 | none | 3 | preamble | ` solution` -> ` Python` | `Here's a` |
| 93 | pass | d1k0 | none | 3 | preamble | ` solution` -> ` Python` | `Here's a` |
| 96 | pass | d2 | none | 11 | preamble | `.` -> `:\n\n` | `ere's a Python function that solves the problem as described` |
| 96 | pass | d4 | loss | 6 | preamble | ` solves` -> ` satisfies` | `Here's a Python function that` |
| 96 | pass | d1k0 | none | 11 | preamble | `.` -> `:\n\n` | `ere's a Python function that solves the problem as described` |
| 108 | fail | d2 | none | 154 | graded code | ` by` -> `\n` | `_sum(n):\n        total = 0\n        # Handle negative numbers` |
| 108 | fail | d4 | gain | 144 | graded code | ` total` -> ` #` | `t_nums([1, 1, 2]) == 3\n    """\n    def digit_sum(n):\n       ` |
| 108 | fail | d1k0 | none | 184 | graded code | ` =` -> ` //=` | `      while n > 0:\n            total += n % 10\n            n` |
| 110 | pass | d2 | loss | 33 | graded code | ` Determines` -> ` Determine` | `lid inputs:\n\n\x60\x60\x60python\ndef exchange(lst1, lst2):\n    """\n   ` |
| 110 | pass | d4 | none | 13 | preamble | ` and` -> `.` | `s a solution to the problem that passes the given test cases` |
| 110 | pass | d1k0 | none | 3 | preamble | ` solution` -> ` Python` | `Here's a` |
| 115 | fail | d2 | gain | 25 | preamble | ` (` -> ` in` | `he test cases. The idea is to:\n\n1. Iterate through each well` |
| 115 | fail | d4 | gain | 25 | preamble | ` (` -> ` in` | `he test cases. The idea is to:\n\n1. Iterate through each well` |
| 115 | fail | d1k0 | gain | 3 | preamble | ` solution` -> ` Python` | `Here's a` |
| 121 | fail | d2 | gain | 41 | preamble | `**` -> ` that` | `list of integers**.\n- You need to **sum all the odd elements` |
| 121 | fail | d4 | gain | 2 | preamble | ` Let` -> ` Here` | `Sure!` |
| 121 | fail | d1k0 | none | 49 | preamble | ` (` -> `.\n` | ` **sum all the odd elements** that are in **even positions**` |
| 126* | pass | d2 | loss | 14 | preamble | ` the` -> ` all` | `'s a Python solution for the \x60is_sorted\x60 function that meets` |
| 126* | pass | d4 | loss | 14 | preamble | ` the` -> ` all` | `'s a Python solution for the \x60is_sorted\x60 function that meets` |
| 126* | pass | d1k0 | loss | 5 | preamble | ` for` -> ` that` | `Here's a Python solution` |
| 127 | fail | d2 | gain | 3 | preamble | ` complete` -> ` Python` | `Here's a` |
| 127 | fail | d4 | gain | 3 | preamble | ` complete` -> ` Python` | `Here's a` |
| 127 | fail | d1k0 | none | 3 | preamble | ` complete` -> ` Python` | `Here's a` |
| 129 | pass | d2 | loss | 54 | preamble | ` A` -> ` The` | `a unique integer from \x601\x60 to \x60N^2\x60.\n\n### Key Observations:\n-` |
| 129 | pass | d4 | loss | 54 | preamble | ` A` -> ` The` | `a unique integer from \x601\x60 to \x60N^2\x60.\n\n### Key Observations:\n-` |
| 129 | pass | d1k0 | none | 24 | preamble | ` \x60` -> ` grid` | `d the **lexicographically smallest path** of length \x60k\x60 in a` |
| 140 | pass | d2 | none | 328 | after graded code | ` provided` -> ` test` | ` Output: "_Example-3"\n\x60\x60\x60\n\nThis solution should pass all the` |
| 140 | pass | d4 | loss | 60 | graded code | `   ` -> `    \n` | `ve spaces, \n    then replace all consecutive spaces with -.\n` |
| 140 | pass | d1k0 | loss | 59 | graded code | `.\n` -> ` \n    \n` | `tive spaces, \n    then replace all consecutive spaces with -` |
| 159* | pass | d2 | loss | 4 | preamble | ` solution` -> ` function` | `Here's a Python` |
| 159* | pass | d4 | loss | 4 | preamble | ` solution` -> ` function` | `Here's a Python` |
| 159* | pass | d1k0 | loss | 4 | preamble | ` solution` -> ` function` | `Here's a Python` |

## 8. Sensitivity: four MATH-500 grader artifacts

Corrections (set to pass): math500 74 (d2, was fail), math500 74 (d4, was fail), math500 255 (strict, was fail), math500 296 (strict, was fail), math500 296 (d1k0, was fail), math500 380 (strict, was fail).

With the corrections, no pre-set test crosses alpha = 0.05 and no estimate changes sign. No conclusion changes.

| test | estimate | p | estimate (corrected) | p (corrected) |
|---|---:|---:|---:|---:|
| Q1 log2(p1+1) trend, delta-2-k1-m2-ledger | -1.02 | 0.001 | -1.04 | 0.001 |
| Q1 log2(p1+1) trend, delta-4-k1-m2-ledger | -0.41 | 0.286 | -0.40 | 0.286 |
| Q1 log2(p1+1) trend, delta-1-k0 | -0.69 | 0.029 | -0.70 | 0.025 |
| Q1 log2(p1+1) trend, pooled | -0.70 | 0.004 | -0.71 | 0.003 |
| Q4a r1 trend, delta-2-k1-m2-ledger | -15.34 | 2.0e-04 | -15.07 | 1.0e-04 |
| Q4a r1 trend, delta-4-k1-m2-ledger | -21.50 | 2.0e-04 | -21.11 | 2.0e-04 |
| Q4a r1 trend, delta-1-k0 | -12.30 | 7.0e-04 | -12.12 | 6.0e-04 |
| Q4a r1 trend, pooled | -15.65 | 1.0e-04 | -15.40 | 1.0e-04 |
| Q4b earlier vs later, pairs | +36 | 0.009 | +35 | 0.010 |
| Q4b earlier vs later, prompts | +14 | 0.198 | +13 | 0.232 |

(Trend estimates are slopes in points; Q4b estimates are earlier-only minus later-only counts.)

## 9. Limits

- The 32-token cut came from a look at the same data before this analysis. Q5 uses N = 32 for that reason. It is not a pre-set threshold. The p1 bins were set before this analysis, and 32 is one of their edges.
- Per-set and per-region cells are small (HumanEval has 164 prompts). A few flips change their rates a lot.
- The report gives 10 p-values (Q1 and Q4a: per rule and pooled; Q4b: pairs and prompts). They are not adjusted for multiple tests. The pre-set primary test is the pooled Q1 trend. A Bonferroni limit for all of them is 0.0050.
- The three rules use the same prompts, and their outputs share the strict prefix. They are not independent replications.
- Position is not assigned at random. Prompts with an early first admission can differ from other prompts (for example, in how easy the first sentence is to predict). The tests keep the set fixed but no other prompt property.
- A flip is a change of the grade. Grades have errors (section 8 gives one known group). A flip does not show that the rule output is worse or better as text.
- Q5 counts what a "no admission in the first N tokens" rule would give up. It does not measure the effect of that rule on flips: the outputs change after the first skipped admission, and only a GPU run can produce them.
- r1 depends on the strict output length L. Long outputs often belong to hard prompts, so r1 mixes position and difficulty.
- Some late first admissions come after the graded content (180 outputs, 0 flips; 152 of them have p1 >= 64). There a flip is almost impossible by construction. Part of the Q1 trend can come from this mechanism. The report has no pre-set test without these outputs.
