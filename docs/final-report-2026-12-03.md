# Target Drift: final report

Written on 3 December 2026 (IST) for the final evaluation on 4 and 5 December 2026.
All times are IST. All numbers come from the result files named in each section and
from [the experiment catalog](experiment-catalog-2026-11-10.md), which has one entry
per run with the dates, the method and the evidence files.

## 1. Result in one paragraph

We made speculative decoding with the frozen DFlash drafter faster by training only
the target model. The best lossless result is a guarded-RL LoRA on the target
Qwen3-4B (line 16). With the strict DFlash rule it gives **x1.039 throughput**
[1.005, 1.075] and **6.3 % less wall time per answer** against strict DFlash, at
**+0.18 accuracy points** [-0.89, +1.21] on 2,240 graded problems. With the
relaxed delta-4 rule, the same target gives **x1.159 throughput** [1.111, 1.209]
and **14.7 % less wall time** at **-0.40 points** [-1.52, +0.71] (not significant).
This is the best speed-for-accuracy trade with the frozen drafter. Fifteen other
lines did not pass their gates. Section 6 gives the lessons.

## 2. Problem and setup

- **Problem.** Speculative decoding: a small drafter guesses a block of tokens,
  and the large target checks the block in one pass. One wrong guess ends the block.
  The target stays the same in normal practice, and people train the drafter. This
  project asks the reverse question: can we change the **target** so that a fixed
  drafter guesses it better, without loss of accuracy?
- **Models (pinned).** Target Qwen/Qwen3-4B (revision 1cfa9a7), BF16, greedy,
  thinking off. Drafter z-lab/Qwen3-4B-DFlash-b16 (revision b74e3a3), block 16
  (1 known token and 15 guesses). Hard rule from 2 December 2026: the drafter
  stays frozen with its original weights.
- **Decoder.** The official DFlash loop (vendored at commit 94e4abc in
  `third_party/dflash`). "Strict" is the original lossless rule.
  "delta-4" (`configs/vd-v1/delta-4-k1-m2-ledger.json`) is our relaxed rule. At
  the first mismatch it accepts the draft token when the target log-probability gap
  is at most 4 nats, at least 1 later draft token agrees with the target, the block
  has fewer than 2 such tokens, and a per-answer budget has room.
- **Accuracy.** Full sets, 2,240 problems (GSM8K 1,319, MATH-500 500,
  HumanEval 164, MBPP 257), cap 2,048 tokens. Math: last boxed answer. Code: unit
  tests in a sandbox. Paired bootstrap interval (95 %) and exact McNemar test.
- **Speed.** RTX 3090 (friday), 160 prompts (5 sets x 32, MT-Bench included),
  3 timed passes, exclusive GPU window, 0 contaminated calls. Throughput = output
  tokens per second. Ratio of medians over passes with a paired bootstrap interval.
- **Metrics.** Tokens per round = committed tokens per target pass (acceptance
  length). We always report the length change, because shorter answers also cut
  the rounds.
- **Training hardware.** praj (RTX PRO 6000 Blackwell, 96 GB) for long training
  runs. friday (RTX 3090) for all speed and accuracy evaluations.

Baseline on the 3090 (28 Oct, 2,240 problems): strict DFlash 85.18 % accuracy,
6.773 tokens per round; plain target decoding 37.0 tokens per second against
146.6 for strict DFlash (x3.97).

## 3. Final results with the frozen drafter (RTX 3090)

All rows use the pinned DFlash drafter. Reference = strict DFlash with the original
target. Accuracy on 2,240 problems; speed on 160 prompts, 3 passes.

| System | Rule | Tokens per round | Throughput | Wall time | Accuracy change | Verdict |
|---|---|---:|---:|---:|---:|---|
| Original target (reference) | strict | 6.773 | x1.000 | x1.000 | 0 (85.18 %) | lossless baseline |
| Original target | delta-4 | x1.132 | x1.097 | - | -0.85 [-1.96, +0.31] | lossy rule alone |
| **Guarded-RL LoRA (line 16)** | strict | **x1.030** [1.021, 1.039] | **x1.039** [1.005, 1.075] | **x0.937** | **+0.18** [-0.89, +1.21] | **PASS** |
| **Guarded-RL LoRA (line 16)** | delta-4 | **x1.148** | **x1.159** [1.111, 1.209] | **x0.853** | **-0.40** [-1.52, +0.71] | **PASS, best trade** |
| RL control, lam = 0 (no draft term) | strict | x1.020 [1.010, 1.030] | not timed | - | +0.54 [-0.49, +1.56] | control |
| g8k0 SFT LoRA (line 13, RL start) | strict | x1.035 [1.024, 1.046] | x1.110 (length x1.073) | x0.966 (n.s.) | -1.34 [-2.41, -0.31] | costs accuracy |
| g8k0 SFT LoRA (line 13) | delta-4 | x1.161 | x1.185 [1.129, 1.245] | x0.861 | -2.90 [-4.15, -1.65] | costs accuracy |
| F1 full finetune (line 9b) | strict | x1.034 | x1.054 | x0.902 | -3.35 [-4.78, -1.92] | FAIL |
| F1 full finetune (line 9b) | delta-4 | x1.155 | x1.194 [1.147, 1.239] | x0.807 | -5.36 [-6.88, -3.84] | FAIL |

Sources: `results/grl-3090/report.md`, `results/grl-relax-3090/report.md`,
`results/grl-lam0-3090/report.md`, `results/d5g8k0-3090/report.md`,
`results/d5g8k0-relax-3090/report.md`, `results/f1-3090/report.md`.

Speed in tokens per second (RL + delta-4 window, 2 Dec): strict 147.5, delta-4 161.6,
RL strict 153.2, RL + delta-4 170.8. Plain target decoding: 37.0 (30 Nov window). Thus
RL + delta-4 is about 4.6 times as fast as the plain target.

Key facts about the guarded-RL result:

- The pass rule was written before the run (`docs/guarded-rl-plan-2026-11-30.md`
  section 4): tokens per round interval above x1.00 and accuracy -0.5 points or
  better with an interval that includes 0. Both arms passed.
- Against its start adapter (g8k0), the RL won back **+1.52 accuracy points**
  [+0.49, +2.59] (McNemar p 0.006) and kept almost all of the acceptance gain
  (x0.995).
- The lam = 0 control (same RL, reward = correct only) shows that the draft term
  helps, but only by a small amount: tokens per round main / lam0 **x1.010**
  [1.0002, 1.020]. About one third of the x1.030 gain comes from the draft term.
  The other two thirds come from the g8k0 SFT start, which the RL keeps.
- Weak set: HumanEval. RL strict -3.05 points (n.s.); RL + delta-4 -4.88 points
  (132 against 140 of 164; interval [-10.37, 0.00]). The delta-4 rule alone also
  loses 3.05 points on HumanEval.
- Per-set throughput (RL strict against strict): GSM8K x0.975, MATH-500 x1.013,
  HumanEval x1.025, MBPP x1.020, MT-Bench x1.049. Only GSM8K has an interval that
  does not include 1, and it is below 1.

## 4. Method of the final result (line 16, guarded RL)

- **Start.** The g8k0 LoRA of line 13: rank 64, alpha 128, all linear modules of
  target layers 34 and 35 (7.34 M trainable parameters). g8k0 was SFT on 40,000
  drafter-led rollouts where about 10 % of the tokens are drafter-only tokens
  (rule relax-g8-k0-open).
- **Algorithm.** On-policy RL with a group baseline (GRPO style, no division by the
  standard deviation, Dr. GRPO token normalization). Each step: 8 prompts x 8
  samples at temperature 1.0, cap 2,048 tokens.
- **Reward.** r = correct x (1 + ln(tpr)). tpr = tokens per round of the sample
  under the pinned DFlash drafter (block replay). A wrong or cut answer gets 0. Thus
  the model gets no reward for draftable text that is wrong ("guarded").
- **Regularizer.** KL penalty (k3 estimator, beta 0.02) to the original target
  (adapter off).
- **Optimizer.** AdamW, learning rate 2e-5, 5 warmup steps, 300 steps.
- **Data.** MATH train 4,773, GSM8K train 7,441, MBPP train 218 prompts (overlap
  with the test sets removed); mix 0.40 / 0.35 / 0.25. Development set 96 prompts.
- **Compute.** praj, 30 Nov 16:33 to 20:06 IST (3.5 h, about 39 s per step).
  MBPP rewards were graded on friday through a file bridge (`scripts/grl_bridge.py`),
  because praj cannot run the code sandbox.
- **Evaluation.** The final adapter (step 300, chosen before any result), merged in
  BF16, decoded one prompt at a time with the official DFlash loop on the 3090.
- **Code.** `scripts/guarded_rl.py`, `scripts/grl_reward.py`, `scripts/grl_data.py`,
  `configs/guarded-rl-v1.json`, `tests/test_guarded_rl.py`, runners in
  `results/guarded-rl-v1/`.

## 5. All lines of work

"Target" = the line changes the target model. "Drafter" = the line trained a drafter
(before the hard rule of 2 Dec; record only). "Rule" = the line changes the
verification rule. "Analysis" = no new decode.

| Line | Dates (2026) | Side | What | Key result | Verdict |
|---|---|---|---|---|---|
| 1 | 10-12 Oct | target | margin + KL LoRA, layers 34-35 | throughput -0.24 % | no gain |
| 2 | 12 Oct | target | prefix loss with KL limit | no checkpoint in the KL limit | no gain |
| 3 | 17 Oct | target | minimum-drift prefix distillation (MDPD) | speed x1.006 [0.986, 1.016] | no useful gain |
| 4 | 18-19 Oct | target | checked-token CE (CTCE) | plan only | not run |
| 5 | 19-22 Oct | target | sequence-level and feature-side drift (levers-v1) | dev x1.056; official evaluator 0.99-1.01 | gain does not transfer |
| 6 | 22-25 Oct | target | simple drift, flip-and-protect | block replay x1.002-1.004; gained = lost blocks | flat |
| 7 | 26-27 Oct | drafter + target | co-align: AUF drafter, then target | drafter x1.042 lossless; target x0.99-1.01 | drafter only |
| 8 | 27-29 Oct | rule | relaxed verifier delta-4, learned judges | x1.097 throughput, -0.85 pt (n.s.); judges add nothing | lossy gain |
| 9 | 28-29 Oct | mixed | overnight batch (G-P, F1, R1/R2, PA, stack) | best-of-8 x1.013 (NO-GO); F1 -4.15 pt | mostly fail |
| 11 | 12 Nov | drafter | four rollout recipes for the drafter | best x0.996 | null |
| 12 | 13 Nov | drafter + rule | AUF drafter + delta-4 on the 3090 | x1.163, -0.22 pt | record only (drafter trained) |
| 13 | 18-20 Nov | target | SFT LoRA on 10 % drafter-only rollouts (g8k0) | x1.035 tokens per round, -1.34 pt | costs accuracy |
| 9b | 20 Nov | target | F1 full finetune on the 3090 | x1.054, -3.35 pt; + delta-4 x1.194, -5.36 pt | FAIL |
| 14 | 14-18 Nov | drafter | drafter D5 on 40 K delta-4 rollouts | x1.010 against AUF + delta-4 (n.s.) | no gain |
| 15 | 20-30 Nov | target + other drafter | DSpark pair: port, rollouts, W1/W3 LoRA, relaxed rule | drafter share ladder: 10 % already 13/32 vs 20/32 correct; W1 -1.43 pt x1.015; W3 -2.05 pt x1.000; DSpark + gap-4 rule x1.236 vs strict DFlash at +0.09 pt, but below its pre-set bar (x0.867 of the AUF stack on the graded sets) and much of the gain on ungraded chat (MT-Bench x1.601) | FAIL |
| 16 | 30 Nov-2 Dec | target | guarded RL LoRA (this report, section 4) | x1.039 throughput, +0.18 pt; + delta-4 x1.159, -0.40 pt | **PASS** |
| - | 2 Dec | decoder | draft-start-v1: earlier drafter start | oracle x1.048; best online rule x0.959 | NO-GO |
| - | 17 Nov | analysis | failure cases | 60 % of misses at word starts; 53 fragile prompts | input to 13-16 |
| - | 29-30 Nov | analysis | per-position misses, miss types, meaning check | no weak position; synonym ceiling x1.020 | NO-GO |

## 6. Lessons learned

1. **Teacher-forced training of the target hits a generalization wall.** Lines 1
   to 6 learned near-tie flips on training text (recall up to 29 %), but on new
   prompts the gained and lost draft blocks stayed equal (best net +0.4 %). More
   data, more rank, a wider scope and a protective loss did not change this.
2. **The drift budget was never the limit.** INT8 quantization moves the target
   0.0057 nats per token. That is 11 times the first budget we used.
3. **What the target writes matters more than near-ties.** Only 6 to 11 % of the
   mismatches are within 1 to 2 nats. Drafter-written training data (line 13)
   moved acceptance by x1.035. But the SFT LoRAs also changed 2.5 to 4 % of the
   target's own tokens (DSpark W1/W3 check) and broke answers (g8k0 -1.34 pt;
   W1/W3 -1.4 to -2.1 pt).
4. **Check correctness on the model's own output during training.** The guarded
   reward (wrong answer = 0) won back +1.5 points and kept the acceptance gain.
   This was the first target-side line that passed the accuracy gate.
5. **Run the control.** The lam = 0 control showed that most of the RL gain is the
   SFT start plus correctness RL; the draft term adds about +1 %. Without the
   control we would have claimed the full x1.030 for the draft term.
6. **Measure rounds, length and wall time, not only acceptance.** The F1 full
   finetune had the highest stack speed (x1.194), but most of it came from shorter
   answers and it lost 5.4 points.
7. **Relaxed verification is lossy, and the harm is a prompt property.** About 53
   "fragile" prompts change with any small text change (also with a GPU change
   alone). Learned judges, meaning judges and fragility gates found no safety
   signal (AUC 0.45 to 0.64).
8. **Small development sets mislead.** The 96-prompt dev check of the RL run
   showed 70.8 % against 75.0 % (looked negative). The 2,240-problem full set
   showed +0.18 points. Pre-registered rules on the full set kept us honest.
9. **Prior-art checks save GPU time.** The relaxed rule pieces (gap gate, window,
   learned judge) and the 2-token target idea were already published; we stopped
   or reframed those lines.

## 7. What is established and what is not

Established:

- The DFlash baseline reproduces on the 3090 and on praj.
- Guarded RL on the target passes a pre-registered lossless gate: tokens per round
  x1.030, throughput x1.039, wall time x0.937, accuracy +0.18 (n.s.).
- The relaxed delta-4 rule stacks on the RL target: x1.159 throughput at -0.40
  points (n.s.).
- The draft term of the reward helps by a small amount (x1.010, lower end 1.0002).

Not established:

- RL from the original target (without the g8k0 SFT start). Not run.
- Accuracy on MT-Bench (no grader; only the KL penalty protects chat quality).
- A per-set accuracy gate for HumanEval under delta-4 (about -5 points, interval
  touches 0).
- The gain on top of a lossless draft tree (DDTree, BASTION), which is the strong
  comparator. Plan written, not run (`docs/draft-tree-probe-plan-2026-12-02.md`).
- Results with sampling (temperature above 0). All results are greedy.

## 8. Related literature and novelty

| Part | Known from | Our position |
|---|---|---|
| RL with an acceptance-length reward | drafter side only: Acceptance-Aware Draft Model Training (arXiv 2609.24150), RCSD (2610.29527), GTO (2509.22134), PPOW (2605.14978) | we apply it to the **target**, with a frozen drafter |
| Correctness-gated efficiency reward | Arora and Zanette (2502.04463), Short-RL | same gate idea, new efficiency term (draftability) |
| Target trained to be easier to draft | Medusa-2 joint training (SFT, self-distillation) | we use on-policy RL and keep the drafter frozen |
| Relaxed acceptance (gap gate, window, judge) | Margins Not Windows (2609.02897), FLy (2511.22972), AutoJudge (2504.20039), Judge Decoding (2501.19309) | not new; we give a controlled measurement on a block drafter |
| Lossless draft trees for DFlash | DDTree (2604.12989), BASTION (2605.29727) | not run; future work |

Novelty claim (weak, from web searches on 29 Oct and 30 Nov): we found no paper that
trains the target with RL so that a fixed drafter accepts more of its own output.
The parts are known. Source: `docs/guarded-rl-plan-2026-11-30.md` section 8.

## 9. Future scope

1. RL from the original target (no SFT start) and a longer RL run, to find how much
   the draft term alone can give.
2. A lossless draft tree from one frozen-drafter call, then the RL target on top
   (`docs/draft-tree-probe-plan-2026-12-02.md`).
3. HumanEval: strict rule until the code block opens, relaxed rule after
   (failure analysis, `docs/failure-analysis-2026-11-17.md` section 7).
4. Chat quality: a graded chat set for MT-Bench-style prompts.
5. Sampling decoding (temperature above 0) with the same adapters.

## 10. Release

- **Code:** GitHub `vipenl26/dflash-target-drift` (private).
- **Weights:** Hugging Face `vipenl26/dflash-target-drift` (private). Target LoRA
  adapters only; no drafter weights (hard rule). Each folder has
  `adapter_model.safetensors`, `adapter_config.json` (base `Qwen/Qwen3-4B`) and
  `training-record.json`.

| Folder on Hugging Face | Local source | Line | sha256 (first 12) |
|---|---|---|---|
| `guarded-rl-main` | `models/target-drift/guarded-rl-v1/main-praj` | 16, final (step 300) | 6467c6b147f3 |
| `guarded-rl-lam0` | `models/target-drift/guarded-rl-v1/lam0-praj` | 16, lam = 0 control | e1ba084429e9 |
| `g8k0-sft` | `models/target-drift/d5-target-sft/g8k0` | 13, RL start | e9201eb985b5 |
| `dspark-g4-w1` | `models/target-drift/dspark-g4-sft/w1` | 15, W = 1 | f4a245806816 |
| `dspark-g4-w3` | `models/target-drift/dspark-g4-sft/w3` | 15, W = 3 | df0877bea896 |

Not uploaded: the F1 full finetune (7.6 GB, failed), the old LoRAs of lines 1 to 6
(no adapter passed), and all trained drafters (AUF, D5, R1/R2), because of the hard
rule. They stay on friday under `/home/vipen/Documents/viplol/models/target-drift`.

How to load the final adapter:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "vipenl26/dflash-target-drift", subfolder="guarded-rl-main").merge_and_unload()
```

How to repeat the evaluation: the chain scripts `results/grl-3090/chain-grl-3090.sh`
(strict) and `results/grl-relax-3090/chain-grl-relax-3090.sh` (delta-4). Each runs a
smoke check, the full set, a GPU gate, the 3-pass speed run and the report. Set the
adapter path in the script to the downloaded folder.

## 11. Slide outline for the final evaluation (10 slides, 15 minutes)

Format from the course announcement (2 Dec): recap 1 slide, literature and novelty
1 slide, method and results 4 to 5 slides, takeaways and future 1 slide, 10 slides
maximum.

Deck (built 3 Dec 2026, Slides artifact, private, with speaker notes):
https://claude.ai/artifact/5qkvE582xkEPrbwEiqF8Rd. The built deck differs from the
outline below in small points: slide 6 is a speed-against-accuracy chart of all
frozen-drafter systems, slide 7 holds the lam = 0 control and the weak sets, and
slide 8 lists six failed ideas with one reason each.

| # | Slide | Content |
|---|---|---|
| 1 | Title | Target Drift: make the big model easier to guess. Name, date. |
| 2 | Recap: problem, Eval 1, Eval 2 | DFlash x3.97 over plain decoding; one wrong guess ends the block. Eval 1 (29 Oct): plan + delta-4 rule. Eval 2 (20 Nov): target SFT on drafter text x1.035 but -1.34 pt; full finetune -3.35 pt. Since then: hard rule, drafter frozen. |
| 3 | Literature and novelty | Section 8 table: acceptance-length RL exists for drafters only; relaxed rules and trees exist. Ours: RL on the target with a correctness guard. |
| 4 | Method: guarded RL | Diagram: prompt -> 8 samples -> grade (correct?) -> draftability under the frozen drafter -> reward correct x (1 + ln tpr) -> GRPO update of the LoRA (layers 34-35), KL to the original. |
| 5 | Result 1: lossless | x1.030 tokens per round, x1.039 throughput, -6.3 % wall time, +0.18 pt. Against g8k0: +1.52 pt. |
| 6 | Result 2: with delta-4 | x1.159 throughput, -14.7 % wall time, -0.40 pt (n.s.). Speed vs accuracy scatter of all frozen-drafter systems (section 3 table). |
| 7 | Control and analysis | lam = 0: the draft term gives x1.010 (one third of the gain). Per-set view: HumanEval is the weak set; GSM8K throughput x0.975. |
| 8 | What did not work | Teacher-forced target training: gained = lost blocks; F1 -5.36 pt; DSpark W1/W3; draft-start NO-GO. One line each. |
| 9 | Takeaways and future | Section 6 items 1, 3, 4, 5, 7; future items 1 to 3 of section 9. |
| 10 | Thank you / questions | Links to the code and the weights. |

Speaking plan: about 1 minute per slide, 3 to 4 minutes for questions.
