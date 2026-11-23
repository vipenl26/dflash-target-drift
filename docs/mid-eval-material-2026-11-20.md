# Target Drift: material for the mid evaluation

Written on 20 November 2026, 00:40 IST. This file collects the results for the
mid-evaluation deck (E8 and the opening probe updated 20 Nov 16:50 IST). It compares the Eval 1 plan (deck of 29 October 2026,
team24.pdf) with the work that is complete. All numbers come from
docs/experiment-catalog-2026-11-10.md, results/stack-3090/final-report.md and
results/d5-3090-speed/summary.json. All times are IST.

Common protocol (say it once in the deck, on the baseline slide or in backup):

- Target Qwen3-4B, drafter DFlash-b16 (15 guesses per check), greedy decoding.
- Speed: RTX 3090, 160 prompts (5 sets x 32), 3 timed passes, GPU not shared
  (0 contaminated calls). Ratio with 95 % paired bootstrap interval.
- Accuracy: full sets, 2,240 problems (GSM8K 1,319, MATH-500 500, HumanEval 164,
  MBPP 257), answer cap 2,048 tokens. Math graded by the last boxed answer, code
  by unit tests in a sandbox.
- "Strict DFlash" = the original DFlash method (lossless). It is the reference
  for every speed and accuracy change below.

## 1. Eval 1 promises and their status

The Eval 1 deck (slide 9) promised six items.

| # | Eval 1 promise | Status | What we did | Result in one line |
|---|---|---|---|---|
| 1 | Better rollouts: more problems, more varied drafter-led answers | Done | 4 data recipes on 8,491 prompts (12 Nov); DFlash-style mix of 40,000 prompts (Nemotron V2 + CodeAlpaca, 17 Nov); drafter-written rollouts on 40,000 prompts, 44.8 M tokens (19 Nov) | Data recipe alone does not change speed (best x0.996 checks, not significant) |
| 2 | Better fine-tuning: more tokens, more diverse rollouts | Done, result mixed | Target: 88 k to 361 k tokens, LoRA and full fine-tune. Drafter: AUF training on 8.5 k rollouts, then on 40 k rollouts (17.6 M tokens per epoch) | Target: no gain. Drafter: x1.038 speed, lossless. 40 k data: x1.010 over the 8.5 k drafter (not significant) |
| 3 | Better loss function: learn only the close calls that help, protect the rest | Done, negative | Flip-and-protect loss (25 Oct); loss cut for the relaxed rule R1, R2 (29 Oct), R3 (12 Nov) | Gained blocks = lost blocks on new prompts; R1/R2/R3 no change |
| 4 | Better acceptance rule: choose which close guesses to accept, and how many | Done, main result | delta-4 rule (gap gate + value gate + per-answer limit); learned judges; position gate; fragility gate; free acceptance after the answer | delta-4: x1.097 speed on the 3090. Learned judges and gates add nothing |
| 5 | Minimal accuracy drop: limit set before each run | Done, one weak set | Every arm graded on all 2,240 problems; limits written before each run | Best system -0.22 pt (not significant). HumanEval is the weak set (-4.9 pt, interval crosses 0) |
| 6 | DSpark pair (if time permits) | Not started | - | Move to final evaluation or drop |

Note on dates: the acceptance-rule work (vd-v1), the drafter training
(co-align-v1) and the overnight batch ran from 26 to 29 October. Eval 1 showed
only the plan for them. Their results are new for the mid evaluation.

Honest change of direction (say this on one slide):

- Eval 1 proposed "train the big model, freeze the drafter" (Option A LoRA,
  Option B full fine-tune). Both options failed on new prompts.
- The speed now comes from two other levers: the smart accept rule (promise 4)
  and a trained drafter. The target weights stay the same in the best system.

## 2. Presentable experiments

Ranked by how strong and how clean the evidence is.

### E1. Headline: trained drafter + smart accept rule (13 Nov, RTX 3090)

Source: results/stack-3090/final-report.md.

| Comparison | Speed (throughput) | Accuracy change |
|---|---|---|
| Stack vs strict DFlash | x1.163 [1.126, 1.200] | -0.22 pt [-1.38, +0.94], McNemar p 0.76 |
| Stack vs big model alone | x4.62 [4.23, 5.08] | - |
| Accept rule only (delta-4) vs strict | x1.097 [1.065, 1.134] | -0.85 pt [-1.96, +0.31] |
| Trained drafter only, strict rule | x1.038 [1.031, 1.045] | 0.00 (2,240 of 2,240 outputs identical) |

Tokens per second: big model alone 38.7, strict DFlash 153.9, delta-4 168.9,
trained drafter 159.8, stack 179.0. Tokens per check: 5.22 (strict) to 6.11
(stack) on the speed prompts; 6.77 to 8.28 on the full sets.

Stack speed per set vs strict: GSM8K x1.251, HumanEval x1.209, MBPP x1.177,
MATH-500 x1.160, MT-Bench x1.154.

Accuracy per set (stack minus strict, points): GSM8K -0.45, MATH-500 +1.00,
HumanEval -4.88 [-10.37, +0.61] (132 vs 140 of 164), MBPP +1.56.

Repeat: praj GPU (29 Oct) x1.141 and -0.58 pt. Two GPU types agree.

Suggested chart: grouped bars of speed per set for the three systems
(accept rule, trained drafter, stack) against strict = 1.

### E2. Smart accept rule, delta-4 (27 to 28 Oct)

Rule: at the first wrong guess in a block, keep the guess if (1) the big model
gives it a log-probability within 4 nats of its own top choice, (2) at least 1
later guess in the same block also matches, (3) at most 2 per block, and (4) a
per-answer limit is not full (2.8 per 100 tokens + 2, the INT8 flip rate).
No training.

- Checks per answer x0.867, tokens per check x1.13.
- Speed x1.085 (praj) and x1.098 (3090); accuracy -0.45 and -0.85 pt; all
  intervals include 0 and exclude a 2-point loss.
- The value gate (2) gives more gain per accepted mismatch: 0.043 against
  0.028 without it.
- One-admission test on 10,212 branches: correctness unchanged on 97.7 %.

This maps directly to the Eval 1 slide 8 rules "Almost right", "Worth it",
"Not too often".

### E3. Choosing better close guesses: learned judges (27 to 28 Oct), negative

- Offline: no judge predicts which accepted guess changes the answer (harm AUC
  0.41 to 0.51, 0.5 = chance).
- Online: judges vs delta-4: checks x1.006 and x1.020 (worse or same), accuracy
  -0.7 to -0.9 pt more. delta-4 stays the best rule.
- Also tested and rejected: no acceptance in the first 32 tokens (loses 9 to
  10 % of the gain); switch fragile prompts to strict (no predictor, AUC 0.64);
  free acceptance after the code answer (text grows x3.0, loops).

### E4. Trained drafter, AUF loss (26 Oct)

- Drafter LoRA (rank 64) on 8,491 big-model answers. AUF loss: no loss after
  the first wrong guess in the block.
- Tokens per check x1.042 [1.035, 1.051]; seed repeat x1.041. Speed x1.038 on
  the 3090. Lossless: outputs identical on 2,240 of 2,240.
- Of four recipes, only AUF passed the limit. The high learning rate recipe
  had the lowest training loss and the worst result (it overfits).

### E5. Why training the big model does not work (10 to 29 Oct)

This is the Eval 1 proposal (slides 5 and 7). Present it as a clear negative
result with the reason.

- More data does not help: 88 k, 180 k, 361 k training tokens give x1.002,
  x1.002, x1.004 on 10,218 benchmark blocks (resolution +/- 0.4 %).
- A protective loss (flip-and-protect) does not help: as the model learns more
  close calls, it loses more blocks than it gains (gained-to-lost ratio 1.38,
  1.09, 0.99, 0.77).
- Full fine-tune (Option B): checks x0.906 but accuracy -4.15 pt, HumanEval
  -17.1 pt. The answers get shorter and less careful.
- Training the big model together with the drafter (co-align): target share
  x1.008, x1.012, x0.987.
- Reason: on new prompts the big model cannot tell a close call where the
  drafter is right from one where it is wrong. The drift budget is not the
  limit (INT8 reference 0.0057 nats per token).
- Headroom check: the most draftable correct answer of 8 samples is only x1.013
  better than the greedy answer. The greedy text is already easy to draft.

Suggested chart: gained vs lost blocks for the 4 adapters (two bars each).

### E6. Better rollouts for the drafter (12 and 17 to 18 Nov)

- 4 data recipes, same 8,491 prompts, same training (12 Nov, praj), checks
  under delta-4 vs the AUF drafter:
  - big model sampled at T 0.8: x1.030 (worse)
  - drafter-led with delta-4: x1.005
  - drafter free run: x1.087 (worse; 75 % of rows loop to the cap)
  - drafter-led + relaxed loss cut: x0.996 (not significant)
- DFlash-style data, 40,000 prompts (Nemotron V2 + CodeAlpaca, 5 % of the
  DFlash recipe), drafter trained 3 epochs (D5): speed x1.175 [1.138, 1.214] vs
  strict, but x1.010 [0.986, 1.034] vs the AUF drafter. Not significant.
  Full-set accuracy of D5 not measured (run stopped at MATH-500 175 of 500).
- Conclusion: the drafter gain is +4 % and does not grow with these data
  changes. Weak signal: drafter-led data cut MT-Bench checks by about 4 %.

### E7. Failure-case analysis (17 Nov, CPU)

Source: docs/failure-analysis-2026-11-17.md, results/failure-analysis/index.html.

- 60 % of the drafter's wrong guesses are the first token of a word.
- The trained drafter repairs 44,322 wrong guesses and adds 33,792 new ones.
- 53 prompts fail with 4 or more of 6 relaxed systems (0.1 expected by chance):
  the accuracy loss is a property of fragile prompts, not of single tokens.
- HumanEval: most harmful accepted guesses come before the code block opens
  (150 lost / 96 gained before, 15 / 27 inside the code).
- Full fine-tune: 87 % of the lost prompts give a wrong result in the correct
  format (logic error, not format error).

Suggested visual: one example prompt with the accepted guess highlighted.

### E8. Big model trained on drafter-written text (18 to 20 Nov)

- Rollouts: drafter writes, big model checks with a relaxed rule (gap 8 nats,
  no value gate). 40,000 DFlash-mix prompts, 44.8 M tokens, 10.3 % of the
  tokens are drafter-only (not the big model's top choice). Done 19 Nov
  23:19 IST.
- Rule sweep (256 prompts): with the value gate, drafter-only tokens stay near
  4 %. Without it, 10 % is the clean limit; 16 nats gives loops (67 %).
- Fine-tune: LoRA on layers 34 to 35 of the big model, 34,106 rows, 2 epochs,
  done 20 Nov 01:47 IST. Eval loss 0.501 to 0.397; agreement with the drafter
  text flat (87.05 % to 87.05 %); drift 0.093 nats per token.
- Result (strict DFlash, original drafter, 2,240 problems; details in
  docs/e8-praj-and-opening-probe-2026-11-20.md):
  - tokens per check x1.034 (praj) and x1.035 (3090); block replay x1.017
    (zero-adapter control x1.001).
  - accuracy -1.8 points (praj, p 0.001) and -1.34 points (3090, p 0.018);
    HumanEval -6.1 and -5.5 points.
  - 3090 speed x1.110, but wall time x0.966 (not significant): the answers are
    longer.
  - with the delta-4 rule (3090): x1.185 speed, -2.90 points.
- Verdict: the first target-side gain above noise, but small and it costs
  accuracy. The drafter-side stack (x1.163, -0.22 pt) stays the main result.

Suggested visual: tokens per check vs accuracy change, g8k0 next to the stack.

## 3. Future work (to the final evaluation)

In order of value per GPU hour.

1. Done 20 Nov: E8 (see E8 above). x1.034 checks, -1.3 to -1.8 points; not kept.
2. Fix the weak set (HumanEval): strict rule until the code block opens, relaxed
   rule after. The failure analysis predicts most of the HumanEval loss goes away.
3. Lossless draft trees (DDTree, BASTION: +39 % over one path in the papers) as
   the strong comparison, and as the base for the accept rule.
4. Drafter: target the word-start misses (60 % of misses) and chat prompts
   (MT-Bench has the lowest tokens per check). Probe the drafter's second
   choice at word starts.
5. Finish open measurements: D5 drafter full-set accuracy; 3-pass speed of the
   D5-new drafter.
6. DSpark drafter pair (Eval 1 promise 6), if time permits.
7. Done 20 Nov: opening probe (results/gp2-opening-probe), NO-GO. A different
   start of the answer does not make the rest easier to draft (chat + STEM
   x1.007 [0.991, 1.023]).

## 4. Suggested deck (13 slides + backup, 10 minutes)

Keep the Eval 1 look (dark title slide, light content slides, same fonts and
colors) so the two decks read as one series.

| # | Slide | Content | Visual |
|---|---|---|---|
| 1 | Title | Target Drift, mid evaluation, name, date | - |
| 2 | Recap | Problem + baseline in one slide: DFlash x4.0, one wrong guess ends the block | Block strip from Eval 1 slide 3 |
| 3 | Eval 1 promises: scorecard | Table of section 1 (6 rows, status chips) | Status chips |
| 4 | Headline | x1.163 faster than DFlash, -0.22 pt, x4.62 vs big model alone | 3 big numbers |
| 5 | Smart accept rule | E2: the 4 conditions + numbers | Block strip with accepted close call |
| 6 | Choosing better: judges | E3: no gain, why (no safety signal) | Small table |
| 7 | Trained drafter (AUF) | E4: x1.04, lossless | Loss diagram: cut after first error |
| 8 | Both together | E1 per-set speed + per-set accuracy | Grouped bar chart |
| 9 | Training the big model: what we learned | E5: flat curve, gained = lost, full FT -4.15 pt | Gained vs lost bars |
| 10 | Better rollouts | E6: 4 recipes + 40 K data, no extra gain | Small table |
| 11 | Where it fails | E7: word starts, fragile prompts, HumanEval | One example |
| 12 | Training the big model on drafter text | E8: x1.034 checks, -1.8 pt; opening probe NO-GO | Checks vs accuracy scatter |
| 13 | Plan to final | Section 3, items 1 to 6 | 6 cards like Eval 1 slide 9 |
| 14 | Thank you | - | - |
| B1-B3 | Backup | Protocol and statistics; rule details; full number tables | Tables |
