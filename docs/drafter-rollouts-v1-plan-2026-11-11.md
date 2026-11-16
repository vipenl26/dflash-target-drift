# drafter-rollouts-v1: plan (11 November 2026)

Status 2026-11-12: step B RAN on praj (07:56 to 15:19 UTC, 0 failures).
Result: NULL. No recipe meets G1 (best: R3-relaxcut rounds 0.9960
[0.9814, 1.0108]). Step C does not start. Step A (3090) did not run.
Numbers: results/drafter-rollouts-v1/summary.md and
docs/experiment-catalog-2026-11-10.md section 19.

This plan covers four cards of the "Next steps" slide: better rollouts,
better fine-tuning, better acceptance rule (train for the relaxed rule), and
minimal accuracy drop (limits set before each run). Card 3 (better loss) gets
one small arm (R3-relaxcut, section 4). Card 6 (DSpark pair) is out of scope.

## 1. Question

Does the drafter keep more tokens per check under the delta-4 rule when we
train it on different rollout data?

The current best drafter (drafter-auf) trained on 8,491 rollouts of the
original target with greedy decoding. Under delta-4, the decoder accepts some
close guesses of the drafter. Then the text continues from a prefix that the
target alone does not write. The drafter never saw such prefixes in training.

## 2. Step A: 3090 baseline of the stack (prepared)

Chain: `results/stack-3090/chain-stack-3090.sh`. Arm list:
`results/stack-3090/spec.json`.

1. Full sets (GSM8K, MATH-500, HumanEval, MBPP; 2,240 prompts; cap 2048) for
   auf-strict and auf-delta4. The strict and delta-4 full sets of 28 October
   on the same GPU are reused.
2. Speed: ar, strict, hook-strict, delta-4, auf-strict, auf-delta4; official
   5 sets x 32 prompts; 3 passes; exclusive gate.
3. Time: about 5 hours on the local RTX 3090, plus waits for a quiet GPU.

Step A has no pass or fail. It gives the numbers that step B must beat, on the
GPU that the user quotes.

## 3. Step B: rollout pilot (to build; praj)

### 3.1 Data recipes

All recipes use the same 8,491 training prompts as drafter-auf
(`data/target-drift/co-align-v1/`), the same 512-token cap, and the same
prompt partitions. Only the text after the prompt changes.

| Recipe | Text after the prompt | Labels at each position |
|---|---|---|
| D1 target-greedy (control) | original target, greedy (the drafter-auf data) | the text tokens (= target greedy) |
| D2 target-sampled | original target, temperature 0.8, top-p 1.0 | target greedy token after the prefix |
| D3 drafter-led | drafter-auf + target, delta-4 rule (the deployed stack) | target greedy token after the prefix |
| D4 drafter-free | drafter-auf blocks, all accepted, no check | target greedy token after the prefix |

Notes:
- D1 needs no new training. drafter-auf is D1. Seed noise is small
  (drafter-auf-s2: x0.999 against drafter-auf).
- For D2 to D4 the text is not target greedy. Thus the label at each position
  must be the target's top-1 token after the real prefix, not the text token.
  The frozen target forward in training gives these tokens at no extra cost.
- D3 is the main bet. D4 shows what happens with no verifier. Free text can
  repeat and not stop (overnight PA arm). The 512 cap limits this.

### 3.2 Training

- Same recipe as drafter-auf: LoRA r64 on all drafter projections plus `fc`,
  AUF loss, LR 1e-4, seed 17, 6,280 steps, init from the pinned drafter.
- One drafter for each of D2, D3, D4 (3 runs, about 28 min each on praj).
- R3-relaxcut (card 3): D3 data with `--auf-cut relaxed` (gap 4, 2 per block,
  k_min 1). R1 used this loss on greedy data and gave x1.015 rounds (fail).
  This arm tests the loss on data that contains admitted mismatches.

### 3.3 Evaluation

For each new drafter, on praj, prompt-major and paired with drafter-auf:
- Full sets (2,240 prompts, cap 2048) under delta-4: rounds, tokens per round,
  accuracy.
- MT-Bench prompts of the official cache under delta-4: tokens per round
  (chat is where drafter-auf gained least, x1.031).
- Strict full sets for the winning recipe only (lossless check).

### 3.4 Limits (set now, before any run)

Compare each new drafter with drafter-auf under delta-4, same GPU, same prompts.

| Item | Pass when |
|---|---|
| G1 rounds | pooled rounds ratio <= 0.97 and the 95 % interval upper end < 1.00 |
| G2 accuracy | pooled accuracy change vs strict >= -1.0 point (point estimate) and the 95 % lower end >= -2.0 points |
| G3 no large set loss | no set loses more than 3 points vs auf-delta4 |
| G4 lossless | the winning drafter under strict gives the same accuracy as strict (outputs equal; it is a lossless rule) |

Ranking: the recipe with the lowest rounds that passes G1 to G3 wins. If no
recipe passes G1, step C does not start and we report a null result.

### 3.5 Cost on praj

| Part | Estimate |
|---|---|
| D2 rollouts (fast sampler, 3.3-4.3k tok/s) | about 0.5 h |
| D3 rollouts (delta-4 decoder, about 0.8 s/prompt) | about 2 h |
| D4 rollouts | about 1.5 h |
| 4 trainings | about 2 h |
| Full sets + MT-Bench, 4 drafters, delta-4 | about 3 to 4 h |
| Total | about 9 to 10 h (one night) |

## 4. Step C: scale-up (after step B, only if a recipe wins)

- The winning recipe on a new, diverse prompt pool: mostly chat and
  instructions, then varied code, then math, plus long multi-turn. Benchmarks
  stay out (exact and near-copy checks, as in co-align-v1 section 2.1).
- Sizes 1 M, 3 M, 10 M tokens (10 M is about 37k prompts, about one night of
  rollouts on praj). Same steps per token, so the learning curve shows if more
  data still helps.
- New datasets must be downloaded to `/home/vipen/Documents/viplol/data`
  (local) and inside `/data/group_ravi/users/pratyush.jena/misc/flowdrift`
  (praj). The download needs approval.
- The best size then gets the full 3090 protocol of step A.

## 5. Code for step B

Status 2026-11-12: written and CPU-tested (suite 411 passed, CPU only, no GPU).
Not run on a GPU. Files: `scripts/dr_v1_collect.py`, `scripts/dr_v1_summary.py`,
`scripts/train_drafter.py --labels`, `tests/test_dr_v1_collect.py`,
`tests/test_dr_v1_summary.py`, `tests/test_train_drafter_labels.py`,
`results/drafter-rollouts-v1/` (chain-praj.sh, push-to-praj.sh,
pull-from-praj.sh, README.md). Control: the praj overnight auf-delta4 full set,
reused only if the chain's identity smoke passes. Free mode accepts all 15
draft positions per round (plus 1 target token). Only train rows get new text;
dev rows are byte copies of co-align-v1, so the in-training evaluation does
not change.

Original list:

1. `scripts/dr_v1_collect.py`: modes `sample` (T 0.8, reuse
   `ov_t_sampler.py`), `delta4` (reuse `admission.generate_with_admission`
   with the drafter-auf checkpoint) and `free` (drafter blocks, all accepted).
   Output in the source-run layout that `levers_train.load_rollouts` reads,
   with the mode, drafter sha256 and rule in the manifest.
2. `scripts/train_drafter.py --labels target-argmax`: the labels are the
   target's top-1 tokens from the training forward, not the text tokens.
   Default stays `text` (no change for old runs).
3. CPU tests: label mode on a tiny fake model; collector output layout;
   `free` mode stops at the cap.
4. Praj chain `results/drafter-rollouts-v1/chain-praj.sh`: smoke (2 prompts
   per mode, 2 training steps), collection, training, evaluation, pull script.
   Lock `run703-locked.sh`; check `squeue` before the launch.

## 6. What this plan does not do

- No target fine-tuning (closed: learning curve flat, full FT lost 4 points).
- No new judge for admissions (closed by D3).
- No DSpark pair.
