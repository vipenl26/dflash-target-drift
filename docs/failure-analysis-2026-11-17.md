# Failure-case analysis of the trained models

Written on 17 November 2026 (13:40 UTC / 19:10 IST). Machine: friday, CPU only. No GPU job ran for this report.

This report shows where the trained and fine-tuned models fail. It uses the saved outputs of the full sets
(2,240 prompts: GSM8K 1,319, MATH-500 500, HumanEval 164, MBPP 257, cap 2048).

- Script: `scripts/failure_analysis.py` (run time about 15 s).
- Numbers: `results/failure-analysis/summary.json`.
- Lost prompts with text: `results/failure-analysis/cases.json` (732 cases).
- Web page: `results/failure-analysis/index.html` (open the file in a browser).

Words: a *check* is one verification pass of the target. A *guess* is one drafted token. A *miss* is the first
wrong guess in a check. A *lost prompt* is correct with the unchanged system and wrong with the changed system.
A *gained prompt* is the opposite.

## 1. Short answer

1. Target adapters (LoRA): 0 of 11 gain more than 0.4 % on benchmark blocks. Each adapter repairs blocks and
   breaks about as many.
2. Full fine-tune of the target: accuracy -4.15 points. 184 prompts lost, 91 gained. 87 % of the lost prompts
   have a wrong result in the correct form. The fine-tune damages the content of the answers.
3. Trained drafter (AUF loss): 6.1 % fewer checks and 0 changed answers. It still misses 110,032 guesses. 60 % of
   these misses are the first token of a word. 11 % of the prompts need more checks than before.
4. Relaxed rule (with each drafter): 85 to 95 prompts lost and 71 to 83 gained. The same prompts fail again and
   again: 53 prompts are lost by 4 or more of 6 systems. Random losses predict 0.1.

## 2. Checks of the inputs

| Check | Result |
|---|---|
| Final system on the 3090: correct answers | 1,903 against 1,908 (same as `results/stack-3090/final-report.md`) |
| Relaxed rule only, 3090 | 1,889 against 1,908 (-0.85 points, same as catalog 11.7) |
| Full fine-tune, praj | 1,827 against 1,920 (same as `decisions/G-T-F1-oldfull.json`) |
| Math grades made again here against the stored grades | 1,819 of 1,819 agree |
| Code grades made again in the sandbox against the stored grades | 421 of 421 agree |
| Trained drafter against original drafter, strict rule, 3090 | 2,240 of 2,240 outputs identical |
| First different token = first guess that the rule let through | 88 of 88 lost prompts (final system) |

## 3. Target adapters: gained and lost blocks

Source: `results/levers-v1/block-replay/summary.md`, 10,218 benchmark blocks.

| Adapter | Near-tie flips learned | Gained blocks | Lost blocks | Tokens per check |
|---|---:|---:|---:|---:|
| sld-v1-pref-narrow | 1 % | 190 | 160 | x1.002 |
| sld-v1-r1 | 2 % | 250 | 188 | x1.002 |
| sd-v1-p25 | 7 % | 369 | 303 | x1.002 |
| sd-v1-p50 | 9 % | 424 | 339 | x1.002 |
| sd-v2-flip-g2-l4 | 10 % | 446 | 409 | x1.001 |
| sld-v1-r2 | 10 % | 420 | 351 | x1.003 |
| sld-v1-fresh-sft-narrow | 11 % | 423 | 306 | x1.004 |
| sd-v1-p100 | 11 % | 448 | 325 | x1.004 |
| sld-v1-r1-narrow-long | 11 % | 460 | 439 | x0.997 |
| sd-v2-flip-g2-l1 | 18 % | 611 | 616 | x0.997 |
| sd-v2-flip-all-l1 | 29 % | 846 | 1,102 | x0.977 |

Failure mode: when an adapter learns more flips, the lost blocks grow faster than the gained blocks. On a new
prompt the adapter cannot tell a near tie where the drafter is correct from one where the drafter is wrong.

## 4. Full fine-tune of the target (F1-oldfull)

| Set | Original correct | Fine-tuned correct | Lost | Gained |
|---|---:|---:|---:|---:|
| GSM8K | 91.6 % | 89.2 % | 75 | 44 |
| MATH-500 | 81.4 % | 75.8 % | 47 | 19 |
| HumanEval | 86.6 % | 69.5 % | 34 | 6 |
| MBPP | 63.4 % | 61.1 % | 28 | 22 |

Failure types of the 184 lost prompts: wrong final answer 111, code runs but gives a wrong result 49, code
crashes 12, no final answer because of the length cap 10, other 2.

- The lost answers are not shorter. Their length is x0.997 of the original answers. The kept answers are
  x0.952.
- 29 of the 34 lost HumanEval prompts fail a test assertion. The code has the correct form and it runs.
- Thus the failure is not a format problem. The fine-tune makes the reasoning and the program logic worse.

## 5. Trained drafter: the remaining misses

Data: strict rule on the 3090. The two drafters give identical text, thus each position can be compared.

| Item | Original drafter | Trained drafter |
|---|---:|---:|
| Checks | 141,017 | 132,407 (-6.1 %) |
| Misses | 120,873 | 110,032 |

The training repairs 44,322 misses. It makes 33,792 new misses at positions where the original drafter was
correct. 75,727 positions are missed by both drafters. (The two drafters cut the text into different blocks,
so one position can be at a different place in the block for each drafter.)

Miss rate for each type of token:

| Token type | Share of the misses (trained) | Original | Trained |
|---|---:|---:|---:|
| First token of a word | 60 % | 21.0 % | 19.1 % |
| Punctuation | 7 % | 11.8 % | 10.9 % |
| Inside a word | 4 % | 11.8 % | 10.8 % |
| Symbol or markup | 17 % | 8.1 % | 7.5 % |
| Number | 7 % | 7.0 % | 6.2 % |
| Line break or spacing | 4 % | 6.3 % | 5.4 % |
| End of the answer | 0.1 % | 3.1 % | 4.4 % |

- The drafter fails where the target selects the next word. Numbers and layout are easy.
- The start of the answer is the hardest part: 14.5 % misses in tokens 1 to 16, 8.1 % after token 1024.
- In a block of 15 guesses, guess 1 is almost unchanged by the training (11.5 % to 11.2 %). Guesses 2 to 6
  improve most (for example guess 5: 13.6 % to 11.7 %).
- The trained drafter is worse at one item: the end of the answer (67 misses to 93 in about 2,100 answers).

Prompts that need more checks with the trained drafter:

| Set | Change in checks | Worse | Same | Better |
|---|---:|---:|---:|---:|
| GSM8K | -9.4 % | 5 % | 4 % | 91 % |
| MATH-500 | -3.6 % | 16 % | 11 % | 73 % |
| HumanEval | -2.8 % | 23 % | 10 % | 67 % |
| MBPP | -3.1 % | 25 % | 15 % | 60 % |

The training data had 3,000 GSM8K prompts of 8,491. The gain is largest there. On code, one prompt in four
needs more checks than before.

## 6. Lost answers under the relaxed rule

| System | Machine | Lost | Gained | Accuracy change |
|---|---|---:|---:|---:|
| Trained drafter + relaxed rule (final system) | 3090 | 88 | 83 | -0.22 points |
| Relaxed rule, original drafter | 3090 | 94 | 75 | -0.85 points |
| Trained drafter + relaxed rule | praj | 88 | 75 | -0.58 points |
| Relaxed rule, original drafter | praj | 88 | 78 | -0.45 points |
| Drafter-led text + relaxed loss cut (R3) | praj | 92 | 75 | -0.76 points |
| Drafter on drafter-led text (D3) | praj | 95 | 79 | -0.71 points |
| Drafter on sampled target text (D2) | praj | 94 | 73 | -0.94 points |
| Drafter on its own free text (D4) | praj | 85 | 71 | -0.63 points |
| No change of method: strict, praj to 3090 | both | 56 | 44 | -0.54 points |

- The number of lost prompts does not depend on the drafter. It is a property of the rule.
- A change of GPU alone moves 100 prompts. The relaxed rule moves about 170.
- Failure types of the 88 lost prompts of the final system: wrong final answer 55, code runs but gives a wrong
  result 19, no final answer because of the length cap 9, code crashes 5.
- HumanEval is the weak set: 14 lost and 6 gained (final system).

Fragile prompts (6 relaxed systems on praj):

| Lost by | 1 system | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Measured prompts | 89 | 42 | 35 | 19 | 16 | 18 |
| Expected if the losses were random | 426 | 53 | 3.5 | 0.1 | 0.0 | 0.0 |

219 different prompts are lost by one system or more. 18 prompts are lost by all 6 systems.

The lost prompts cannot be found from the admission data. In the lost prompts of the final system the rule
lets through 2.22 tokens per 100, and 2.27 in all prompts. The first token that the rule lets through has a
mean gap of 1.32 nats in the lost prompts and 1.29 nats in all prompts.

Typical case (GSM8K 16, final system): the rule lets through a token that only moves a bold mark
(`**in the two days` to `in the two days**`). Later the answer adds 80 + 150 and writes 130. The first changed
token is harmless. The error comes later, on a different path of the text.

## 7. What can be fixed

Added on 17 November 2026 (about 16:30 UTC / 22:00 IST). Script: `scripts/failure_fix_checks.py` (CPU only, saved
outputs only). No new GPU run. Items 1 to 3 are proposals. They are not results.

### 7.1 HumanEval under the relaxed rule (can be tested with one decode)

HumanEval is the only set with a loss on one side in all 8 relaxed runs.

| Run | GSM8K lost / gained | MATH-500 | HumanEval | MBPP |
|---|---:|---:|---:|---:|
| Final system, 3090 | 39 / 33 | 25 / 30 | 14 / 6 | 10 / 14 |
| Relaxed rule only, 3090 | 44 / 31 | 29 / 29 | 11 / 6 | 10 / 9 |
| Relaxed rule only, praj | 37 / 35 | 29 / 25 | 9 / 7 | 13 / 11 |
| Trained drafter + rule, praj | 35 / 34 | 33 / 26 | 10 / 4 | 10 / 11 |
| D2 | 44 / 41 | 31 / 20 | 9 / 2 | 10 / 10 |
| D3 | 43 / 46 | 33 / 19 | 7 / 2 | 12 / 12 |
| D4 | 36 / 34 | 28 / 24 | 11 / 3 | 10 / 10 |
| R3 | 37 / 36 | 36 / 23 | 7 / 4 | 12 / 12 |

Where the first let-through token is, code sets, 8 runs together (the runs are not independent):

| First let-through token | Prompts | Lost | Gained |
|---|---:|---:|---:|
| In the text before or after the code block | 2,708 | 150 (5.5 %) | 96 (3.5 %) |
| Inside the code block | 649 | 15 (2.3 %) | 27 (4.2 %) |

Final system only: 21 lost and 18 gained (text), 3 lost and 2 gained (code). These counts are small.

- The harm comes from a changed sentence before the code. A changed token inside the code does not show harm.
  This agrees with section 17.3 of the vd-v1 proposal ("a change of path before the graded content").
- The plan of 29 October ("a stricter limit inside code") points the wrong way.
- Proposal: on code prompts, use the strict rule until the code block opens. Then use the relaxed rule.
- Cost: 1,027 of the 21,352 let-through tokens of the final system are before the code block (4.8 %).
- Bound from saved outputs (strict on all of HumanEval, relaxed on the other sets, 3090): 1,911 correct against
  1,908 (+0.13 points; the final system has -0.22). Checks x0.820 against strict (the final system has x0.807).
  This bound was selected after the results were known.
- The rule that was rejected earlier ("no let-through in the first 32 tokens") is a different rule. Its effect on
  the answers was not measured.

### 7.2 Trained drafter on math and code (data is ready)

The gain follows the quantity of training data from the same field.

| Set | Training prompts of this type (of 8,491) | Change in checks | Prompts that got worse |
|---|---:|---:|---:|
| GSM8K | 3,000 (GSM8K train) | -9.4 % | 5 % |
| MATH-500 | 1,500 (MATH train) | -3.6 % | 16 % |
| HumanEval | 1,000 (CodeAlpaca) | -2.8 % | 23 % |
| MBPP | 1,000 (CodeAlpaca) | -3.1 % | 25 % |

- The count does not include the 1,995 imported prompts (catalog 10.1). Their types are mixed. Thus the table
  shows a trend on 4 sets. It is not a proof.
- Proposal: train the drafter on the 40,048 dflash5 rollouts (math 6,844, code 5,559, chat 17,613, STEM 9,984;
  17.6 M output tokens). This is idea 2 of catalog section 17.
- Upper bound: if each set gets the GSM8K gain, the checks go from x0.939 to x0.906 of the original drafter
  (3.5 % fewer than now).
- Caution: the four data variants of 12 November (same size, different text) gave no gain.

### 7.3 First token of a word (needs a small GPU probe first)

- 65,986 of the 110,032 misses are the first token of a word. The training moved this miss rate only from 21.0 %
  to 19.1 %. More training of the same type will not remove it.
- A second guess at these positions (a draft tree, catalog section 17 idea 1) keeps the answers identical.
- No saved file has the second choice of the drafter. A probe must measure how frequently the token of the
  target is choice 2 or 3 of the drafter at a miss. This probe decides if a tree is worth the work.
- 40 % of the misses are guess 1, 2 or 3 of a block (44,544 of 110,032).

### 7.4 What cannot be fixed

- Fragile prompts. 16 of the 53 fragile prompts are also lost by a change of GPU alone (30 %). For the 1,701
  prompts that no system loses, the value is 9 (0.5 %). 61 prompts are gained by 4 or more of the 6 systems.
  Thus these are prompts where the target itself is not stable. The losses and the gains are almost equal. A
  gate for these prompts failed on 28 October (AUC 0.637, catalog 12.4).
- Target adapters: 11 runs, the lost blocks grow faster than the gained blocks.
- Full fine-tune: it damages the logic of the answers.
- End of the answer (26 more misses) and start of the answer (4.4 % of the misses): too small to matter.

## 8. Limits

- All numbers are counts on saved outputs. No interval is given here. The intervals of the accuracy changes are
  in the catalog (sections 11, 12, 19 and 20).
- The token types come from a simple rule on the token text. They are not linguistic classes.
- MT-Bench is not in the full sets. Thus chat prompts are not in this analysis.
- The target adapters of lines 1 to 7 have no full-set outputs. Section 3 uses the block-replay table only.
- The dflash5 drafter is not trained yet. It is not in this report.
