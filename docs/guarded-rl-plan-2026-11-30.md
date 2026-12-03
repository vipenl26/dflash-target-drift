# Line 16, guarded-rl-v1: RL LoRA on the target with a correctness guard (plan, 30 Nov 2026)

Status: DONE, PASS (1 Dec 00:03 IST). Trained on praj 30 Nov 16:33-20:06 IST (MBPP graded by a friday bridge);
3090 eval: tokens per round x1.030 [1.021, 1.039], accuracy +0.18 points [-0.89, +1.21], throughput x1.039
[1.005, 1.075], wall time x0.937 against strict DFlash; vs the g8k0 start +1.52 points. Report results/grl-3090/report.md;
catalog section 30. lam = 0 control done (section 9.1). AUF-drafter stack ruled out (user hard rule 2 Dec: drafter frozen). Data prepared (CPU): data/target-drift/guarded-rl-v1, train 12,432 rows (math 4,773, gsm8k 7,441,
mbpp 218), dev 96 rows (32 per domain). Files: section 7.
Request (user, 30 Nov): "we need to lora finetune the model some way to make it more agreeable with the drafter
model". Then: "Write the RL code". Then: "don't run anything on praj for now" and "write the code, can we run it on
friday?".

## 1. Why a new method

All earlier target-side lines trained on fixed text with a teacher-forced loss (catalog sections 4 to 10, 22, 26d).

| Line | Result (strict DFlash, original target = 1.000) | Accuracy |
|---|---|---|
| 13, g8k0 LoRA (20 Nov) | tokens per round x1.035 | -1.34 points (HumanEval -5.5) |
| 15, DSpark W1 LoRA (29 Nov) | tokens per round x1.015 (length matched x0.999) | -1.43 points |
| 15, DSpark W3 LoRA (29 Nov) | tokens per round x1.000 | -2.05 points |
| 9b, F1 full finetune (20 Nov, 3090) | speed x1.054 | -3.35 points |

The cause (section 26d of the catalog): the LoRA learns the drafter tokens (match 1.7 % to 27-35 %), but it also
changes 2.5 to 4 % of the target's own tokens at other positions. The gain and the loss are almost equal, and the
changed tokens break answers.

No earlier line measured whether the changed model still gets its own answers right during training. This line
does that. The model writes its own answers. A wrong answer scores 0. So a change that breaks answers gets a
direct penalty.

## 2. Method

- Start point: the line-13 LoRA (models/target-drift/d5-target-sft/g8k0; r64, alpha 128, layers 34 and 35). It
  already has the +3.5 % tokens per round. The aim is to keep that gain and win back the accuracy.
- Drafter: the pinned DFlash drafter (Qwen3-4B-DFlash-b16, revision b74e3a3), frozen.
- Prompts: graded training sets with the same prompt format as the evaluation.
  MATH train (4,825 numeric rows, fresh pool), GSM8K train (7,473 rows, HF cache), MBPP train (254 rows, fresh pool).
  Overlap with the evaluation sets is removed. 96 prompts are held out as a dev set.
- Each step: 8 prompts, 8 samples per prompt at temperature 1.0, up to 2,048 new tokens (the evaluation cap).
- Score of one sample:
  - correct = 1 if the grader accepts the answer, else 0. A sample cut at 2,048 tokens gets 0.
  - tpr = tokens per round of the sample under the pinned drafter (block replay, the same measure as G-P).
  - reward r = correct x (1 + lambda x ln(tpr)), lambda = 1.
  - advantage = r minus the mean r of the 8 samples of the same prompt (no division by the spread).
  Effect: a right answer gets r = 1 + ln(tpr), about 2.8 at tpr 6. A wrong answer gets 0. A 10 % tpr difference
  between two right answers is worth about 0.1. Correctness is always the stronger signal (about 28 times).
- Loss: policy gradient on the sampled tokens, plus a KL penalty (beta 0.02) to the original target (the adapter
  switched off). The sum is divided by a fixed number (8 x 8 x 2,048), so long and short answers have equal weight
  per token.
- One optimizer step per batch of samples. AdamW, learning rate 2e-5, 300 steps (2,400 prompts).
- Dev check at step 0 and every 25 steps: greedy answers on the 96 dev prompts, accuracy and tokens per round.
  The greedy text gives the strict DFlash tokens per round directly.

## 3. Where it runs

Update 30 Nov 15:5x IST: the user said "run it on praj". The smoke runs on praj (RTX PRO 6000 Blackwell, 96 GB,
Slurm job 1526) with results/guarded-rl-v1/run-praj.sh. praj has no MBPP sandbox (no bwrap, user namespaces
blocked), so the praj mix is math 0.55, gsm8k 0.45, mbpp 0 unless the user chooses otherwise. The friday notes
below stay valid for a friday run.

User choice (30 Nov, after the first smoke): "praj + friday grades MBPP". The full mix stays (math 0.40, gsm8k
0.35, mbpp 0.25). MBPP grading bridge (scripts/grl_bridge.py, results/guarded-rl-v1/bridge-friday.sh): each step
the trainer on praj writes the MBPP answers to <log dir>/bridge/to-grade/ and does the math grading and the
drafter scoring while it waits. A loop on friday pulls the files every 3 s (one ssh connection), grades them in
bwrap and pushes the grades back. A timeout (900 s) gives 0 to the MBPP answers of that step; then all MBPP groups
have zero advantage, so a timeout teaches nothing wrong. 3 timeouts in a row stop the run (exit 4, state saved).
A handshake (one right and one broken MBPP answer) runs before the models load. friday must stay on during the run.

friday (RTX 3090, 24 GB). Earlier the user said not to use praj for now.

- The model (8 GB), the drafter (1.1 GB) and the LoRA fit. The sampler KV buffer is the limit: about 0.36 GB per
  sample at 2,048 + 400 tokens. A sampler batch of 16 needs about 6 GB. The `estimate` command gives the exact
  number before the run.
- MBPP answers are graded in the bwrap sandbox. bwrap is installed on friday (on praj it needed a bridge).
- The GPU is shared. The job starts only when enough memory is free. On an out-of-memory error it saves its state
  and stops. Other users' jobs are never stopped.
- Expected time: not measured yet. Two estimates: 1 to 1.5 minutes per step (5 to 8 hours), or 2.5 to 3.5 minutes
  per step (12 to 18 hours, subagent estimate: each sampler batch of 16 runs until its longest sample ends, often at
  the 2,048 cap at temperature 1.0). Dev checks add about 1 hour. The smoke run logs the time of each phase.
  If it is slow: sampler batch 24 (peak about 19.2 GiB, needs the GPU nearly free) or fewer steps.
- Memory (`estimate` command, about +-25 %): static 8.6 GiB; peak 15.8 GiB at sampler batch 16, 19.2 GiB at 24,
  22.6 GiB at 32. The full run waits for 18,000 MiB free; the smoke waits for 12,000 MiB.

## 4. Pass rule (fixed before the run)

Evaluation after training, on the 3090, with the existing full-set harness (2,240 prompts, strict DFlash, pinned
drafter), compared with the original target:

- PASS: tokens per round confidence interval above x1.00, and accuracy change of -0.5 points or better with an
  interval that includes 0.
- Adapter (fixed 30 Nov 16:58 IST, before any result): the FINAL adapter of run main (step 300). The dev checkpoints
  are not selected from. A run that stops before step 300 is not evaluated.
- Eval chain: results/grl-3090/ (copy of results/d5g8k0-3090: smoke with merge check and pinned-target identity,
  full set 2,240 prompts, quiet-GPU gate, 3-pass speed run strict / hook-strict / grl-strict, CPU post step).
  Queued 30 Nov 16:58 IST (user: "Yes, queue the eval") with results/grl-3090/wait-then-chain.sh: it waits for the
  praj run, pulls it, checks the adapter sha256 against praj, waits for GPU room, then starts the chain.
  Pre-check 16:58 IST on friday with the smoke adapter: merge check GOOD (layers 34-35 only), 8-prompt full-set
  smoke exit 0.
- Also reported: the same numbers against the line-13 start adapter (does RL win back accuracy?), length-matched
  tokens per round, and per-set results (MT-Bench has no grader, so only the KL penalty protects it).

## 5. Risks

- G-P (28 Oct): the most draftable correct sample of 8 was only x1.013 over greedy. The room for more speed from
  sampling alone is small. The realistic aim is to keep x1.035 and recover accuracy.
- Sampling at temperature 1.0 explores tokens near the target's own choices. Drafter tokens with a large gap are
  rarely sampled. The start adapter gives that exploration.
- MT-Bench (chat) is not in the training data.
- Prior art (search on 30 Nov): RL with an acceptance-length reward exists for drafters (RCSD, PPOW, GTO, LTD). No
  paper found that trains the target this way.

## 6. Steps (each GPU step needs a yes from the user)

1. Code and CPU tests (subagent, 30 Nov). No GPU.
2. Smoke on friday: 2 steps, 2 prompts x 4 samples, 256 tokens. About 10 minutes.
3. Full run on friday: 300 steps, 6 to 9 hours.
4. Evaluation on the 3090: about 4 hours (full set and speed).

## 7. Files (30 Nov, written by a subagent, checked in the main session)

| File | Content |
|---|---|
| configs/guarded-rl-v1.json | All settings. Each key can change with `--set key=value`. |
| scripts/grl_data.py | `prepare`: train and dev prompts. Prompt ids come from vd_v1_fullset.build_prompts (the eval builder). Removed: 16 dev-official, 3 + 1 duplicates, 1 MATH-500 text match, 3 MBPP-test text matches. |
| scripts/grl_reward.py | Graders (math with a 10 s limit, MBPP in the bwrap sandbox), reward, group advantages. A cut sample, a grader error or a timeout gives 0. |
| scripts/guarded_rl.py | `train`, `dev-eval`, `estimate`, `dry-run`. Exit codes: 3 low free memory, 75 CUDA out of memory (state saved), 2 config differs from the checkpoint. STOP file or SIGTERM ends the run after the current step. |
| tests/test_guarded_rl.py | 34 CPU tests (sampler through the LoRA = HF greedy; chunked log-probs; KL 0 for a zero LoRA; only LoRA tensors get gradients; real graders; prompt ids = eval builder; stop and resume give the same weights; forced out-of-memory then resume; saved adapter loads with the eval loader). |
| results/guarded-rl-v1/run-friday.sh | Runner. `SMOKE=1` (2 steps, P 2, G 4, 256 tokens, 8 dev prompts). Waits for free memory, GPU lock, retries on exit 3 or 75 (3 times). |
| results/guarded-rl-v1/README.md | How to launch, watch, stop and resume. |

Outputs (when run): adapter models/target-drift/guarded-rl-v1/<run>, logs logs/guarded-rl-v1/<run>.

Notes from the code check:
- The dev check uses the batched sampler with an unmerged LoRA. The final eval merges the LoRA in BF16 and decodes
  one prompt at a time. Greedy text can differ at near-ties, so the dev numbers are a guide only.
- MBPP has only 218 train prompts. It repeats about 2.75 times in 300 steps.
- The math pool has only numeric answers. MATH-500 also has non-numeric answers.

## 8. Prior-art check (30 Nov 23:50 IST, after the full-set result)

Searches: 7 web searches (2 standard on 30 Nov 15:xx IST, 4 extended and 1 standard at 23:50 IST). No paper found
that trains the TARGET model with RL so that a fixed drafter accepts more of its own outputs. Known parts:

| Part | Known from |
|---|---|
| RL with an acceptance-length reward | drafter side only: Acceptance-Aware Draft Model Training (arXiv 2609.24150, GRPO, reward = simulated acceptance length), RCSD (2610.29527), GTO (2509.22134), PPOW, LTD |
| Correctness-gated efficiency reward on the policy | efficient-reasoning RL: Arora and Zanette (2502.04463, correct answers with short chains of thought), Short-RL (penalty only on correct answers) |
| A target made easier to draft by training it | Medusa-2 style joint training of the target and draft heads (SFT and self-distillation, not RL; named in the Recurrent Drafter paper) |
| RL and speculative decoding together | ReSpec, FastGRPO, EfficientRollout: speculative decoding to speed up RL rollouts (the other direction) |

Status: the combination (target-side RL, reward = correctness x draftability under a fixed drafter, lossless decoder)
seems new; the parts are known. Not a strong novelty claim from a web search alone.

Missing controls before a claim: (1) lam = 0 (correctness + KL only, same start adapter): does the draftability term
matter, or does any correctness RL repair the g8k0 accuracy? (2) RL from the original target (no g8k0 start).
(3) Stack with the AUF drafter: RULED OUT (user hard rule, 2 Dec 2026: the drafter stays frozen; AGENTS.md).

## 9. lam = 0 control (prepared 1 Dec 2026, before any control result; user: "lam = 0 control")

Question: does the draftability term of the reward matter, or does any correctness RL from the g8k0 start give the
same result? Against g8k0, run main changed accuracy (+1.52 points) but not tokens per round (x0.995).

- Run lam0: the same as run main (same code, data, order, seed 17, start adapter g8k0, 300 steps, P 8, G 8, T 1.0,
  sampler batch 64, MBPP bridge), with lam = 0 (reward = correct) and beta = 0.00701.
- Why beta 0.00701: in run main a correct sample had a mean reward K = 2.854 (1 + ln tpr; from the 300-step log),
  in lam0 it has 1. With the same beta, the KL penalty would be 2.85 times stronger relative to the policy gradient,
  and the control would stay nearer the original target for that reason alone. beta / K keeps the balance. AdamW is
  invariant to a constant loss scale (eps aside), and run main never clipped (max gradient norm 0.024 < 1.0), so
  lam = 0 with beta / K is the same as reward = K x correct with beta 0.02.
- Dry-run check: the lam0 plan equals the main plan except the reward line.
- Eval: results/grl-lam0-3090 (full set 2,240 prompts, strict, pinned drafter; no speed run), then
  scripts/grl_compare_arms.py (paired, stratified bootstrap 10,000, exact McNemar).

Decision rule (main = lam 1, A; lam0 = B; full set, paired):
- DRAFT TERM HELPS: tokens per round ratio main / lam0 with the 95 % interval above x1.00.
- NO MEASURABLE EFFECT: the interval includes x1.00. Then the line-16 gain is the g8k0 SFT start plus correctness RL,
  and the draftability reward is not needed (the claim changes to a two-stage recipe).
- DRAFT TERM HURTS SPEED: the interval is below x1.00.
- Also reported (no decision): accuracy main - lam0, lam0 vs g8k0, lam0 vs strict with the line-16 pass rule.

### 9.1 Result (1 Dec 20:06 IST)

- main / lam0 tokens per round x1.010 [1.0002, 1.020]: DRAFT TERM HELPS under the rule, by a hair (one-sided bootstrap
  share <= 1.00 about 0.024; lower end 1.0000-1.0003 over 3 seeds). Length-matched x1.009. Accuracy -0.36 [-1.34, +0.58].
- lam0 vs original: x1.020 [1.010, 1.030], +0.54 points. lam0 vs g8k0: +1.88 points, x0.985 [0.974, 0.997].
- Read: the draftability reward adds about +1 % tokens per round (one third of x1.030). Correctness RL alone repairs the
  accuracy but lets the g8k0 acceptance gain erode; the draft term holds it. Claim for a write-up: a two-stage recipe
  (drafter-led SFT, then correctness-gated RL); the draftability reward is a small, just-significant addition.

## 10. RL target + delta-4 rule, pinned drafter (prepared and started 2 Dec 2026 about 01:25 IST)

User: "Yes, prepare it", then "run it overnight". The drafter stays frozen (hard rule, AGENTS.md, 2 Dec).
Chain results/grl-relax-3090 (copy of results/d5g8k0-relax-3090; only the adapter path, labels and folders differ):
smoke, full set grl-delta4 (2,240 prompts), gate, speed (strict, hook-strict, delta-4, grl-strict, grl-delta4; 3 passes),
post. Reused: 28 Oct strict and delta-4 records of the pinned target, grl-strict (30 Nov).

Decision rule (fixed before any result):
- MAIN (does the RL target stack with delta-4 at no extra accuracy cost?): grl-delta4 against base delta-4 (pinned
  target, same rule). PASS if tokens per round has its 95 % interval above x1.00 and the accuracy change is -0.5
  points or better with an interval that includes 0.
- HEADLINE (reported, no gate): grl-delta4 against strict DFlash with the original target: throughput, wall time,
  accuracy. Reference: line-13 g8k0 + delta-4 against strict x1.185 throughput, -2.90 points (20 Nov).

### 10.1 Result (2 Dec 05:16 IST)

- MAIN, grl-delta4 vs base delta-4: tokens per round x1.014 [1.006, 1.023], accuracy +0.45 [-0.62, +1.52]: PASS.
  Throughput x1.057 [1.011, 1.102], wall time x0.913.
- HEADLINE, grl-delta4 vs strict DFlash: throughput x1.159 [1.111, 1.209], wall time x0.853 [0.812, 0.899],
  accuracy -0.40 [-1.52, +0.71] (n.s.); HumanEval -4.88 (132 vs 140 of 164).
- Reference: line-13 adapter + delta-4 x1.185 at -2.90 points; delta-4 alone x1.097 at -0.85 points.
