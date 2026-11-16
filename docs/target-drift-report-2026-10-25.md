# Target Drift: complete report, 22 to 25 October 2026

Status at 25 October 2026, 16:15 UTC (21:45 IST). This report continues the
[levers-v1 report](levers-v1-report-2026-10-22.md). It records every
experiment, result, code change and decision after that report. The detailed
derivations are in the [simple-drift design note](simple-drift-design-2026-10-24.md),
sections 1 to 14.

## Contents

1. Summary
2. Problem and setup
3. The math: what a gain needs
4. Methods
5. Results
6. What is established and what is not
7. What to claim at the evaluation
8. Implementation
9. Queue state and how to check it
10. Timeline
11. Artifact inventory
12. Addendum: co-align-v1 (26 to 27 October 2026)
13. Next idea: verifier drift (vd-v1), proposal of 27 October 2026

## 1. Summary

The project tests one idea. Fine-tune the target model (Qwen3-4B) a little, so
that it agrees more often with the frozen DFlash drafter. Then strict
speculative decoding accepts more draft tokens per round, and decoding is faster.

Result: with this drafter and this data, the idea does not give a useful gain
on the benchmark prompts.

1. The original DFlash baseline is reproduced on this machine: acceptance
   length 4.18 to 7.86 tokens per round on five benchmark sets.
2. A new paired metric, block replay, measures the change in acceptance with a
   95% interval of about ±0.4% on 10,218 benchmark blocks. The older prompt-level
   evaluation had about ±3%.
3. Plain fine-tuning on 25%, 50% and 100% of 1,332 checked trajectories
   changes benchmark acceptance by +0.2%, +0.2% and +0.4%. More data does not
   give more gain. Drift grows with data and fails the drift gate.
4. A minimal two-term loss (flip and protect) learns more of the wanted flips
   (near-tie recall 11% to 29%), but it loses more blocks than it gains on new
   prompts. Benchmark acceptance: 0.977 to 1.001.
5. The limit is generalization. The model learns the flips on training text, but
   on new text it cannot tell a near-tie where the drafter is right from one
   where the drafter is wrong. The drift budget is not the limit.
6. No adapter passed the selection gates (no correctness regression, drift at
   most 0.0057). No wall-clock speedup is established. The exclusive speed
   chain waits for an idle GPU.
7. Correctness is not damaged: every adapter keeps 47 to 51 of 80 checked
   development prompts correct, against 46 for the original model.

## 2. Problem and setup

### 2.1 Decoder

- Target: Qwen3-4B, BF16, greedy decoding, thinking disabled.
- Drafter: z-lab/Qwen3-4B-DFlash-b16, frozen. It drafts a block of 16 tokens in
  one parallel pass (1 known token and 15 drafted tokens). It reads the target's
  hidden states at layers 1, 9, 17, 25 and 33.
- Verification is strict: the target accepts draft tokens while each one equals
  its own argmax.
- A LoRA only in target layers 34 and 35 does not change the hidden states that
  the drafter reads. So the drafts stay the same, and only the verifier changes.
  This is "feature invariance". It holds exactly for every narrow adapter in this
  report.

### 2.2 Baseline (official DFlash evaluator, this machine, 32 prompts per set, 512-token cap)

Source: `results/dflash-baseline-vipen-3090/summary.json`.

| Set | Acceptance length (tokens/round) | Decode speedup over autoregressive |
|---|---:|---:|
| GSM8K | 6.286 | 4.68 |
| MATH-500 | 7.861 | 5.69 |
| HumanEval | 6.799 | 4.93 |
| MBPP | 5.778 | 4.22 |
| MT-Bench | 4.184 | 2.48 |

This run did not record whether other processes used the GPU. Use the decode
speedup as an indication. The exclusive speed chain (section 9) repeats it.

### 2.3 Hardware and the shared-GPU rule

One RTX 3090 (24 GiB), shared with other users. Our jobs start only when at
least 11.5 GiB is free. A watchdog stops our own job when free memory falls
below the floor while another user is present. We never stop other users' jobs.
Wall-clock timings count only from exclusive windows (`run_jobs.py --exclusive`).

### 2.4 Gates for an adapter

- Drift: mean forward KL from the original target at most 0.0057 nats per
  token. This is the drift of INT8 quantization.
- No correctness regression on the paired development prompts, and correct
  count at least the reference.
- Full quality suites within 1 point of the original.

## 3. The math: what a gain needs

Details: design note sections 1 to 4.

- The rejection probability per draft position (the hazard h) is almost flat
  along the block: about 0.15 for GSM8K, 0.11 for MATH-500, 0.17 for MBPP,
  0.30 for MT-Bench.
- Tokens per round: tau = 1 + (1 - h)(1 - (1 - h)^15) / h. One round costs about
  1.35 autoregressive steps, so the speed ratio is about the tau ratio.
- A 10% gain needs 12% of the rejections removed. DSpark's reported margin
  (about +17%) needs 19%. A 25% gain needs 27%.
- Headroom from relaxed verification (correctness kept): accepting drafts that
  are within 1 nat of the argmax gives +13% on math. Within 2 nats: +19.5%.
- Drift cost of those flips, at the minimum: 0.0007 nats per token for the
  1-nat tier and 0.0028 for the 2-nat tier. Both are below the INT8 reference.
- Conclusion before the experiments: the drift budget is large enough. The open
  question is whether the flips generalize to new prompts.

DSpark (arXiv 2607.05147) changes the drafter. It uses a different harness: its
Qwen3-4B math acceptance (5.57) is below the local DFlash value (6.29 to 7.86).
Compare only local numbers. Target drift can stack on any drafter.

## 4. Methods

### 4.1 Training data

Checked drafter-led trajectories, collected off-policy from the original
target. Relaxed verification accepts a draft token when it is within delta nats
of the argmax (delta 1 to 8). A trajectory is kept only when the answer passes
its check and it needs fewer decoder rounds than the greedy output.

- Pool: 1,332 trajectories (math 997, code 335), from `sld-v1-collect-r1`,
  `sld-v1-collect-fresh` and `sld-v1-collect-official`.
- Nested, subject-stratified subsets (seed 17): p25 333 trajectories, 88k tokens;
  p50 666, 180k; p100 1,332, 361k. Manifest:
  `results/levers-v1/simple-drift/data/manifest.json`.
- General subject coverage: original-target rollouts on general prompts (49, 98
  and 196 rows for p25, p50 and p100).

### 4.2 Objectives

- Plain fine-tuning ("simple drift", objective `sft` with `--no-anchor`):
  token cross-entropy on every response token. No KL term.
- Earlier objectives (for reference): `sft` with a dual-controlled KL anchor on
  general text, and `pref`, a token-level preference loss on deviating positions.
- Flip and protect (objective `flip`): see 4.3.

### 4.3 Flip and protect

For each response position t of a trajectory, the original target gives the
argmax r_t. Let c_t be the trajectory token and g_t = log p_ref(r_t) - log p_ref(c_t).

- Learned positions: c_t differs from r_t and g_t is at most G.
- Protected positions: c_t equals r_t.
- Other positions: no loss.

Loss = mean over learned positions of [-log p(c_t)] + lambda * mean over protected
positions of KL(p_ref || p). No general anchor, no dual controller.

### 4.4 LoRA scopes

| Preset | Layers | Modules | Rank | Drafts change? |
|---|---|---|---:|---|
| narrow | 34, 35 | o_proj, down_proj | 16 | no |
| narrow64 | 34, 35 | all linear | 64 | no |
| mid | 26 to 35 | o_proj, down_proj | 16 | yes |
| wide | 0 to 35 | all linear | 16 | yes |

### 4.5 Evaluation

- Paired evaluation (`eval_levers.py`): 96 development prompts (code 16,
  official-format code 32, general 16, math 16, MATH-format math 16). The
  original and the adapter decode each prompt. Reports tokens per round,
  correctness, regressions and drift on fixed text. Interval about ±3%.
- Block replay (`block_replay.py`, new): see 4.6.

### 4.6 Block replay

The original target's decode of a prompt has fixed blocks: each block has a
start position and 15 draft tokens. A narrow adapter does not change the
drafts. So the adapter can verify the same blocks again, one forward pass per
block, with no new decoding. The comparison is exact and paired over thousands
of positions.

It reports, per group and overall:

- tokens per round, original and adapter, with a paired bootstrap interval over
  prompts;
- hazard before and after;
- blocks and tokens gained, by the gap tier of the flipped token
  (at most 0.5, 1, 2, 4 nats, or more);
- blocks lost, and the fraction of the original's accepted positions that the
  adapter keeps;
- recall of the original's mismatches, by tier.

Caches: 4,666 blocks from the 96 development prompts (`cache-dev-x.json`) and
10,218 blocks from 160 official benchmark prompts, 32 per set
(`cache-dflash-32.json`). All 160 benchmark prompts were rebuilt with the chat
template and matched the stored hashes, with no mismatch. Only narrow adapters
qualify, because other scopes change the drafts.

## 5. Results

### 5.1 Reference pass (96 development prompts)

| Group | Prompts | Tokens/round | Correct |
|---|---:|---:|---:|
| code | 16 | 6.572 | 8/16 |
| code-official | 32 | 6.311 | 18/32 |
| general | 16 | 3.540 | - |
| math | 16 | 6.460 | 14/16 |
| math-extra | 16 | 7.455 | 6/16 |
| all | 96 | 6.108 | 46/80 |

### 5.2 Paired evaluation of every adapter (96 development prompts)

| Adapter | Objective, scope | Drift KL | Tokens/round ratio | Correct (ref 46/80) | Regressions | Improvements |
|---|---|---:|---:|---:|---:|---:|
| sd-v1-p25 | plain, narrow | 0.0087 | 1.006 | 49/80 | 1 | 4 |
| sd-v1-p50 | plain, narrow | 0.0119 | 1.009 | 47/80 | 1 | 2 |
| sd-v1-p100 | plain, narrow | 0.0176 | 0.991 | 48/80 | 1 | 3 |
| sld-v1-r1 | sft + anchor, narrow (round 1 data) | 0.0029 | 1.025 | 50/80 | 1 | 5 |
| sld-v1-pref-mid | pref, mid (round 1 data) | 0.0035 | 1.028 | 47/80 | 1 | 2 |
| sld-v1-fresh-sft-narrow | sft + anchor, narrow (p100 pool) | 0.0123 | 0.997 | 49/80 | 1 | 4 |
| sld-v1-fresh-pref-mid | pref, mid (p100 pool) | 0.0100 | 1.024 | 51/80 | 0 | 5 |
| sd-v2-flip-g2-l1 | flip G=2, lambda=1, narrow | 0.0268 | 1.009 | 50/80 | 0 | 4 |
| sd-v2-flip-g2-l4 | flip G=2, lambda=4, narrow | 0.0124 | 1.000 | 50/80 | 2 | 6 |
| sd-v2-flip-all-l1 | flip no limit, lambda=1, narrow | 0.0639 | 0.989 | 50/80 | 0 | 4 |

All ratios are inside the ±3% noise of this evaluation. Only two adapters stay
below the drift limit (`sld-v1-r1`, `sld-v1-pref-mid`), and both have one
regression.

### 5.3 Block replay on the benchmark cache (10,218 blocks, all groups)

| Adapter | Ratio (95%) | Near-tie recall (<=1 nat) | Blocks gained | Blocks lost | Gained / lost |
|---|---:|---:|---:|---:|---:|
| sd-v1-p25 | 1.002 (0.998-1.005) | 150/2075 (7%) | 369 | 303 | 1.22 |
| sd-v1-p50 | 1.002 (0.998-1.006) | 194/2075 (9%) | 424 | 339 | 1.25 |
| sd-v1-p100 | 1.004 (1.000-1.008) | 230/2075 (11%) | 448 | 325 | 1.38 |
| sld-v1-fresh-sft-narrow | 1.004 (1.000-1.007) | 218/2075 (11%) | 423 | 306 | 1.38 |
| sld-v1-r1 | 1.002 (0.999-1.005) | 41/2075 (2%) | 250 | 188 | 1.33 |
| sld-v1-pref-narrow | 1.002 (0.999-1.004) | 12/2075 (1%) | 190 | 160 | 1.19 |
| sld-v1-r2 | 1.003 (0.999-1.007) | 211/2075 (10%) | 420 | 351 | 1.20 |
| sld-v1-r1-narrow-long | 0.997 (0.993-1.001) | 233/2075 (11%) | 460 | 439 | 1.05 |
| sd-v2-flip-g2-l4 | 1.001 (0.997-1.006) | 200/2075 (10%) | 446 | 409 | 1.09 |
| sd-v2-flip-g2-l1 | 0.997 (0.993-1.002) | 370/2075 (18%) | 611 | 616 | 0.99 |
| sd-v2-flip-all-l1 | 0.977 (0.969-0.984) | 592/2075 (29%) | 846 | 1102 | 0.77 |

Full table with every group: `results/levers-v1/block-replay/summary.md`.

Steady small effects across adapters:

- MT-Bench gains +0.4% to +1.0% in every adapter.
- In-distribution development math gains +0.5% to +2.3% in every adapter
  except `sd-v2-flip-all-l1` (0.981). Best: `sd-v2-flip-g2-l4`, 1.023
  (interval 1.012-1.035).
- MATH-500 gives 0.987 to 1.000 in every adapter except `sd-v2-flip-all-l1`
  (0.961).

### 5.4 Learning curve (plain fine-tuning)

| Data | Trajectories | Drift KL | Benchmark replay ratio | Near-tie recall |
|---|---:|---:|---:|---:|
| 25% | 333 | 0.0087 | 1.002 | 7% |
| 50% | 666 | 0.0119 | 1.002 | 9% |
| 100% | 1,332 | 0.0176 | 1.004 | 11% |

Recall grows with data. The net gain does not, because lost blocks grow too.
Drift grows with data, because cross-entropy also makes the model more confident
on the 95% of tokens that already agree with it.

### 5.5 Flip and protect

- With lambda = 1 the drift is higher than plain fine-tuning (0.0268 against
  0.0176). The KL term does not hold the agreeing tokens as well as plain
  cross-entropy did.
- With lambda = 4 the drift falls to 0.0124. This is still above 0.0057.
- Without the gap limit, drift is 0.0639 and acceptance falls 2.3%.
- In training, 26% to 32% of the learned positions flip by the last step.
- On the benchmark cache, the more flips an adapter learns, the lower its
  gained/lost ratio: 1.38 (plain), 1.09, 0.99, 0.77.

### 5.6 Final round, selection and quality

- `select_final.py` found no eligible adapter. The best candidate,
  `sld-v1-fresh-pref-mid`, had ratio 1.024, no regressions and 51/80 correct,
  but drift 0.0100.
- So `quality-selected-full` had no adapter to evaluate.
- Full quality suite of the original target (`results/levers-v1/quality/base-full.json`):
  ARC-Challenge accuracy 0.367 (normalized 0.370), HellaSwag 0.403 (normalized
  0.461), WinoGrande 0.558, GSM8K exact match 0.608 strict and 0.835 flexible.

### 5.7 Rank-64 run (`sd-v1-p100-r64`): not completed

- 24 October, 15:07 UTC: failed. The preset had a `note` key that `LoraConfig`
  rejects. Fixed: the note is now `sld_narrow64_note`.
- 25 October, 04:53 UTC: the watchdog stopped it (another user filled the GPU).
  The retry failed: the trainer refused to reuse the partial folder. Fixed: the
  trainer now restarts an unfinished run (no `best-checkpoint.json` and no
  `adapter`) and keeps the partial log as `training-log.incomplete-<time>.jsonl`.
- 25 October, 11:43 and 11:48 UTC: the watchdog stopped both attempts again.
  The second attempt had started training, so the restart fix works.
- It is not queued again. The flip results show that more fitting capacity
  raises recall but lowers the gained/lost ratio, so rank 64 is not expected
  to help.

### 5.8 All layers instead of the last two layers

This was asked on 25 October. Assessment (design note section 14):

- A LoRA below layer 34 changes the hidden states that the drafter reads, so the
  drafts change. The drafter was trained on the original features. Moved
  features can make the drafts worse as easily as better.
- Earlier measurements: the wide adapter (all linear modules in all layers,
  33 million parameters) gave 1.082 against 1.070 for narrow on 18 prompts,
  within noise, with 2 to 3 times the drift; one wide run diverged. The mid
  scope gave 1.028 and 1.024 against 1.025 for narrow on 96 prompts. The draft
  quality change from the mid scope was -0.1% to +0.4%. Feature-side drift (`fsd-v1`)
  gave +1.8% with 4 times the drift.
- The limit found in 5.5 is generalization, not capacity. More layers add about
  50 times more trainable parameters, which makes overfitting more likely.
- Not yet tested: a wide adapter trained with flip and protect on the p100 data.
  Block replay cannot measure it now, because it assumes fixed drafts. A fair
  test needs block replay to re-draft with the adapter's features. Cost: a small
  code change and about two to three GPU hours. Expected result: no gain above
  about 0.4%.

## 6. What is established and what is not

Established:

1. The DFlash baseline reproduces on this machine (2.2).
2. Block replay measures acceptance changes of narrow adapters to about ±0.4%
   on 10,218 benchmark blocks.
3. A layer-34/35 LoRA learns near-tie flips: up to 11% recall with plain
   fine-tuning, and up to 29% with flip and protect. Correctness does not fall.
4. On the benchmark blocks, gained and lost blocks are close in number for
   every adapter (ratio 0.77 to 1.38). The best net change is +0.4% (interval
   1.000 to 1.008).
5. More data, more epochs, a second on-policy round, a preference objective,
   the mid scope and the flip-and-protect loss do not change this. The
   flip-and-protect results show that learning more flips makes the net result
   worse.
6. The drift budget is not the limit: the wanted flips cost less than the INT8
   reference. The limit is that the flips do not generalize to new prompts as
   decisions that favour the drafter.

Not established:

- Any wall-clock speedup. The exclusive speed chain has not run yet.
- Any adapter that passes all gates.
- A wide adapter with the new loss, measured with re-drafting replay.
- Rank-64 capacity at 100% data (stopped three times by GPU contention).

## 7. What to claim at the evaluation

Claim:

- We reproduced the DFlash baseline locally.
- We derived what a speedup needs and showed that the drift budget allows it.
- We built a paired metric with ±0.4% resolution.
- We ran a learning curve and a minimal protective loss. Both give at most
  +0.4% on benchmark prompts.
- We identified why: the learned flips do not generalize. Gained and lost blocks
  stay in balance.
- Correctness is preserved in every run.

Do not claim:

- A speedup over DFlash or over DSpark.
- The development-prompt gains (+2% to +3%) as evidence. They are inside the
  ±3% noise, and block replay does not confirm them on benchmark prompts.

Possible next directions (not run):

- Change the drafter side instead of the target (DSpark direction), or train the
  drafter and the target together.
- A decision rule that conditions on the drafter's own confidence, so that the
  target flips only where the drafter is usually right.
- Re-drafting block replay and one wide flip-and-protect run (5.8).

## 8. Implementation

### 8.1 New files

| File | Purpose |
|---|---|
| `scripts/block_replay.py` | Block replay: pass 1 builds a block cache (`--reference`, `--source levers` or `dflash`); pass 2 replays adapters (`--adapter`); `--summarize` writes the markdown table |
| `tests/test_block_replay.py` | 6 CPU tests: block placement, original replay, identity adapter, perturbed adapter invariants, arithmetic, summary table |
| `tests/test_flip_loss.py` | 4 CPU tests: gap limit against an unchunked computation, no limit equals all deviations, skipped positions carry no loss, protection-only rollouts |
| `docs/simple-drift-design-2026-10-24.md` | Design note: math, recipe, metric, results (sections 1 to 14) |
| `results/levers-v1/simple-drift/data/` | p25, p50, p100 subsets, extra prompts, manifest |
| `results/levers-v1/jobs-simple-drift.json`, `jobs-block-replay.json`, `jobs-r64.json`, `jobs-flip.json` | Job lists |
| `results/levers-v1/launch-simple-drift.sh`, `launch-block-replay.sh`, `launch-r64.sh`, `launch-flip.sh` | Chained background launchers |

### 8.2 Changed files

| File | Change |
|---|---|
| `scripts/train_sld.py` | `--no-anchor`, `--general-ce N`, `--dry-run`, preset `narrow64`, objective `flip` with `--flip-max-gap`; restart of unfinished runs |
| `scripts/levers_train.py` | `pref_loss_chunked(..., max_gap=None)`: learn only deviating positions with gap at most `max_gap`; default behaviour unchanged |
| `scripts/run_jobs.py` | A job can set `needed_mib`, so CPU-only jobs do not wait for GPU memory |
| `configs/levers-v1.json` | `sld_narrow64_lora`, `sld_narrow64_note`, `sld_flip` (max_gap 2.0, trajectory_anchor_weight 1.0) |
| `results/levers-v1/jobs-final.json` | Replay jobs added; `needed_mib: 1` for report jobs |

Backups of the edited files are not in the repository.

### 8.3 Tests

```bash
/home/vipen/.conda/envs/viplol/bin/python -m pytest tests -q
```

Result on 25 October: 59 passed.

### 8.4 Commands

Train a flip-and-protect adapter:

```bash
/home/vipen/.conda/envs/viplol/bin/python scripts/train_sld.py --config configs/levers-v1.json --run-name NAME --selected results/levers-v1/simple-drift/data/p100.jsonl --objective flip --flip-max-gap 2.0 --traj-anchor-weight 4.0 --lora-preset narrow --no-anchor --general-ce 196 --skip-baseline-eval
```

Replay an adapter on both caches, then rebuild the table:

```bash
/home/vipen/.conda/envs/viplol/bin/python scripts/block_replay.py --config configs/levers-v1.json --cache results/levers-v1/block-replay/cache-dflash-32.json --adapter /home/vipen/Documents/viplol/models/target-drift/levers-v1/NAME/adapter --skip-existing
```

```bash
/home/vipen/.conda/envs/viplol/bin/python scripts/block_replay.py --summarize results/levers-v1/block-replay --summary-output results/levers-v1/block-replay/summary.md
```

## 9. Queue state and how to check it

Only the exclusive speed chain is alive (runner pid 125742,
`results/levers-v1/jobs-speed-exclusive.json`, gate open 48 hours from
25 October, 11:51 UTC). It starts a job only when no other process uses the GPU.
Jobs: timing of the original target, timing of `sld-v1-r1`, and the official
DFlash baseline. The jobs that need a selected adapter (`timing-x-selected`,
`dflash-x-selected`, `dflash-x-compare`, `timing-x-analysis`) will stop with
"No selected adapter", because no adapter passed the gates.

```bash
tail -2 /home/vipen/Documents/viplol/target-drift/results/levers-v1/speed-exclusive.out
```

```bash
cat /home/vipen/Documents/viplol/target-drift/artifacts/levers-v1-status.json
```

## 10. Timeline

Times in UTC, with IST (UTC + 5:30) in brackets.

| Time | Event |
|---|---|
| 24 Oct 10:35 (16:05) | Simple-drift chain queued; data subsets built |
| 24 Oct 10:50 (16:20) | Block replay implemented and tested; replay jobs queued |
| 24 Oct 11:45 (17:15) | Reference pass on 96 development prompts done |
| 24 Oct 11:50-15:02 (17:20-20:32) | p25, p50, p100 trained and evaluated |
| 24 Oct 15:07 (20:37) | Rank-64 run failed (`note` key) |
| 24 Oct 15:14-17:09 (20:44-22:39) | Block caches built; seven adapters replayed |
| 24 Oct 17:10-25 Oct 00:49 (22:40-06:19) | Final chain: fresh narrow and mid adapters, re-evaluations, replay, selection (no eligible adapter) |
| 24 Oct 19:17 (00:47) | Results 12 recorded; rank-64 requeued |
| 24 Oct 19:25 (00:55) | Flip-and-protect loss implemented and tested; three runs queued |
| 25 Oct 04:53 (10:23) | Base-model full quality suite done (4 hours) |
| 25 Oct 04:53-05:01 (10:23-10:31) | Rank-64 stopped by the watchdog; retry refused |
| 25 Oct 05:10-11:43 (10:40-17:13) | Three flip runs trained, evaluated and replayed |
| 25 Oct 11:43-11:48 (17:13-17:18) | Rank-64 stopped twice by the watchdog |
| 25 Oct 11:51 (17:21) | Exclusive speed chain starts waiting for an idle GPU |

## 11. Artifact inventory

| Path | Content |
|---|---|
| `results/levers-v1/reference-dev-x.json` | Reference pass, 96 development prompts |
| `results/levers-v1/<adapter>/paired-eval-x.json` | Paired evaluation of each adapter |
| `results/levers-v1/<adapter>/training-log.jsonl` | Training metrics per step |
| `results/levers-v1/block-replay/cache-dev-x.json`, `cache-dflash-32.json` | Block caches |
| `results/levers-v1/block-replay/<adapter>--<cache>.json` | Replay outputs |
| `results/levers-v1/block-replay/summary.md` | Replay table, every adapter and group |
| `results/levers-v1/final-selection.json` | Selection rule and candidates |
| `results/levers-v1/quality/base-full.json` | Base-model quality suite |
| `results/levers-v1/*.out`, `results/levers-v1/logs/` | Runner events and job logs |
| `/home/vipen/Documents/viplol/models/target-drift/levers-v1/<adapter>/` | Adapters and run configurations |

## 12. Addendum: co-align-v1 (26 to 27 October 2026)

Added 27 October 2026, 04:55 UTC (10:25 IST). The full report is
[results/co-align-v1/report.md](../results/co-align-v1/report.md). The plan is
[co-align-v1-plan-2026-10-25.md](co-align-v1-plan-2026-10-25.md).

### 12.1 Question

Sections 1 to 11 use a frozen drafter. The literature review of
25 October said: train the drafter too. co-align-v1 trains the drafter first,
then the target through the trained drafter, then the drafter again. The
question: with a drafter that moves, does the target add a share?

### 12.2 Setup changes

- All runs use the RTX PRO 6000 Blackwell (96 GB) on praj, Slurm job 703.
- Acceptance length changes with the GPU. All comparisons use a new
  baseline on praj: original target + pinned drafter, 5.035 tokens per round.
  The 3090 baseline in 2.2 is not comparable.
- praj has no bwrap. Code tests ran locally from the saved outputs
  (`scripts/rescore_code.py`).
- This addendum gives no speed result.

### 12.3 Results

Official evaluator, 5 sets x 32 prompts, pooled tokens per round, paired
bootstrap 95% interval.

| Comparison | Ratio | 95% CI |
|---|---|---|
| Drafter, AUF loss, vs pinned drafter (seed 17) | x1.042 | 1.035 – 1.051 |
| Same, seed 18 | x1.041 | 1.034 – 1.049 |
| Drafter, decay loss (drafter-1) | x1.017 | 1.011 – 1.024 |
| AUF drafter, 2x training, vs AUF drafter | x1.001 | 0.997 – 1.005 |
| Target share, stage 2 | x1.008 | 0.993 – 1.025 |
| Target share, stage 3, vs training-matched control | x1.012 | 0.996 – 1.031 |
| Stage 4 target step vs stage 3 | x0.987 | 0.968 – 1.004 |
| Best pair (stage 3) vs pinned pair | x1.056 | 1.041 – 1.074 |

Paired evaluation, 96 development prompts:

| Item | Stage 2 | Stage 4 |
|---|---|---|
| Mean KL (budget 0.0057) | 0.00224 | 0.00505 |
| Argmax flips (budget 2.8%) | 1.62% | 2.36% |
| Replay of reference text | x0.991 | x0.993 |
| Correct of 80 (reference 43) | 42 | 42 |
| Regressions | 2 | 2 |

### 12.4 What this adds to section 6

1. Training the drafter works. The AUF loss gives +4.2% acceptance length,
   with two seeds. The target-only runs in sections 5.4 to 5.8 gave at most
   +0.4%.
2. The target share stays within noise also with a trained drafter. The stop
   rule ended the experiment after stage 4. This confirms the conclusion of
   section 6 with a moving drafter: the target is not the lever.
3. Replay is below 1.00 at both target stages. The target changes its text.
   It does not make its features easier to draft.
4. Both target adapters miss the correctness gate by one answer (42 vs 43 of
   80, 2 regressions). They keep the drift budget.
5. The plan's checkpoint rule selects step 200 (target-2) and step 100
   (target-4), not step 400. The official evaluator on these checkpoints
   (27 October, 04:50-05:21 UTC / 10:20-10:51 IST) gives x1.001
   (0.988 – 1.013) vs the AUF drafter on the original target, and x0.987
   (0.972 – 1.001) vs stage 3. The checkpoint choice does not change the
   result.

### 12.5 What to claim

- Claim: drafter-side training gives +4.2% acceptance length on the official
  sets, on one GPU, at no quality cost (the target does not change).
- Claim: target-side training through the drafter does not add a measurable
  share under the drift budget. This is a null result.
- Do not claim a wall-clock speedup.

## 13. Next idea: verifier drift (vd-v1), proposal of 27 October 2026

Added 27 October 2026, 05:50 UTC (11:20 IST). Proposal only, no run. The
literature read of 27 October (40 papers, 25 future-work sections) and the
record of sections 5 to 12 agree: no paper gains by training a target
against a frozen drafter, and the headroom of this pair is in the accept
decision, not in the logits. The proposal moves the drift to the target's
accept rule: a judge head on the target's own verification-pass signals,
trained on answer-checked, round-counted labels, under the INT8 budget
expressed as admitted mismatches per 100 tokens (2.8), with verifier rounds
as the primary metric. Design, gates, controls and cost:
[verifier-drift-vd-v1-proposal-2026-10-27.md](verifier-drift-vd-v1-proposal-2026-10-27.md).

Stage D0 ran on 27 October 2026 (CPU, from the block caches; proposal
sections 10 to 12). The gain per unit of admission budget is 0.028 without
a value gate and 0.043 with the gate (k_min = 1), at every delta. At the
INT8 budget the gated rule at 4 nats gives +10.4% one-step against +7.8% for
the E0 rule. The admission rule, the official-decoder hook and 13 tests are
implemented (`scripts/admission.py`).

The first GPU step ran on praj on 27 October 2026, 07:31 to 08:17 UTC (13:01
to 13:47 IST), inside the official evaluator on 5 sets x 32 prompts
(proposal section 13). All three fixed rules cut verifier rounds against the
strict baseline: 0.909 (gate, 2 nats), 0.895 (gate, 4 nats) and 0.915 (E0
rule, no gate). The gated rules did not make outputs longer; the E0 rule made
them 1.5% longer. Per unit of admission budget, the gated rules cut 0.043 of
the rounds and the E0 rule 0.028, as D0 predicted on the CPU.

The saved outputs were graded on 27 October 2026 (proposal section 14):
GSM8K and MATH-500 by answer match, HumanEval and MBPP by unit tests in a
sandbox, 128 prompts. No rule shows a measurable loss against strict
DFlash: +0.8, +3.9 and +1.6 points, all McNemar p >= 0.125. Most changed
grades come from the 512-token cap. One real loss (HumanEval/59, gate at
2 nats) and one real gain (HumanEval/67, gate at 4 nats) occur in complete
outputs. The test cannot exclude a loss of 2 to 5 points; a full-set run is
necessary. Speed is not measured yet.

The full-set correctness run ran on praj on 27 October 2026, 09:51 to 12:03
UTC (15:21 to 17:33 IST): 2240 prompts of GSM8K, MATH-500, HumanEval and
MBPP, 4 arms, cap 2048 tokens, all exits 0 (proposal section 16). Against
strict DFlash (85.7%), the pooled differences are -0.8 points (gate, 2
nats), -0.4 (gate, 4 nats) and -0.6 (E0 rule). All three exclude a loss of
2 points or more at the 95% level. None excludes a loss of 1 to 2 points.
HumanEval is the weak set: the E0 rule loses 4.9 points (p = 0.021, not
significant after a correction for 12 tests). Six HumanEval tasks fail under
all three rules after the same admitted token in the first sentence. The
rules change almost every output, mostly in the first 32 tokens. On the full
sets, the gate at 4 nats cuts verifier rounds to x0.866 (tokens per round
x1.128, length x0.977). It is the best fixed rule and stays the reference
for the judge. Four MATH-500 grader artifacts make the rules look slightly
better; with them corrected, the conclusions do not change. Speed is not
measured yet.

A CPU check on the same outputs (27 October 2026, 13:36 UTC / 19:06 IST;
proposal section 17) asked if outcome changes depend on where the first
admission occurs. For first admissions at offsets 0 to 63, the flip rate is
flat (6.2% to 7.5%). It falls only from offset 64, partly because an
admission after the answer or the code cannot change the grade. The pooled
trend is -0.70 points per doubling (p about 0.005, at the Bonferroni limit).
Thus the early tokens are not riskier than other tokens before the answer,
and a rule that does not admit in the first tokens is not a good next step.

The D4 speed run ran on praj on 27 October 2026, 14:15 to 15:20 UTC (19:45
to 20:50 IST), in an exclusive window with 0 contaminated calls (proposal
section 19). On the official 5 sets x 32 prompts (cap 2048, 3 passes), the
gate at 4 nats raises DFlash throughput from 325.1 to 352.8 tokens per
second: x1.085 [1.059, 1.113]. Without MT-Bench it is x1.121. The admission
hook costs 0.5%. The speedup against the plain target goes from x3.43 to
x3.82 (wall time). The outputs are identical to the full-set outputs, so
the correctness result of section 16 applies to them.

D1 and D2 prepared (27 October 2026, 17:10 UTC / 22:40 IST; not run; proposal
section 20). D1 records the strict path of 1,254 training prompts (GSM8K,
MATH and MBPP train) and replays up to 12,064 single-admission branches on
praj, about 3.5 GPU hours. D2 trains safety and value judges on the CPU. The
training target is now the paired change d_correct = branch pass - strict
pass, because the full-set flips look like a new sample of a fragile prompt
(loss rate 3.7% to 4.6% for 7.9 to 11.1 admissions per output). A pre-set
rule (GO-safety, GO-value or NO-GO) decides if a judge goes to online runs.

D1 and D2 results (27 October 2026, 20:57 UTC / 02:27 IST 28 October;
proposal section 21). The praj chain ran 17:23 to 20:52 UTC with 0 failures:
1,254 recordings and 10,212 single-admission branches, all with an exact
prefix. One admission does not change accuracy on average (pooled IPW
d_correct +0.40 [-0.81, +1.59] points per admission; 107 harm and 124 help
events). The pre-registered decision is **GO-value (A_v, B_v)**, not
GO-safety. No judge predicts harm (within-prompt harm AUC 0.505 and 0.447).
At the matched rate of the 4-nat gate (85.5% of candidates up to 8 nats),
the value judges choose admissions that commit more tokens in the next 8
rounds: x1.086 [1.038, 1.133] (A_v) and x1.098 [1.059, 1.148] (B_v), with no
d_correct loss found. A post-hoc rule that ranks by omega gives x1.054, so
part of the gain is omega. value_k8 is not a measured speed-up. D3 measures
the online rounds, accuracy and speed of A_v, B_v and the omega rule against
delta-4. I recomputed all labels (0 mismatches) and reproduced the A_v
ratio with my own ridge and folds (x1.081).

D3 launched (28 October 2026, 05:37 UTC / 11:07 IST; proposal section 22):
the judge arms A_v and B_v and a post-hoc omega-rank control run online on
the full sets (2,240 prompts), then speed in an exclusive window. strict and
delta-4 come from the 27 October outputs; the smoke step showed that strict
gives the same tokens (8 of 8).

D3 full-set results (28 October 2026, graded 07:20 UTC / 12:50 IST; proposal
section 23). **No judge beats the 4-nat gate online.** Rounds against delta-4
are x1.006 [0.992, 1.020] (A_v), x1.020 [1.006, 1.035] (B_v) and x1.003
[0.989, 1.015] (omega-rank). O1 needed x0.97. Accuracy against delta-4 is
-0.9, -0.7 and -1.0 points (against strict -1.3, -1.1 and -1.5). The judges
take 14% of their admissions from gaps of 4 to 8 nats, and KL-eq per token
goes above the INT8 reference on MBPP (and on GSM8K for B_v). The offline
value gain (value_k8 x1.09) does not become fewer total rounds: A_v admits
candidates with 12% more verified suffix, but its tokens per round are equal
to delta-4. The learned judge is not adopted. delta-4-k1-m2-ledger stays the
result. By the letter of gate 2, delta-4 also misses on HumanEval (-1.2
points, 2 of 164 tasks, p 0.80), and gate 3 was not measured. I recomputed
all key numbers from the raw records and grade files.

D3 speed (28 October 2026, exclusive window 07:20 to 08:42 UTC / 12:50 to
14:12 IST, 0 contaminated; proposal section 24): delta-4 against strict is
x1.085 [1.059, 1.113] again, the same as on 27 October. Against delta-4, the
judges give x1.024 [0.985, 1.069] (A_v), x0.993 [0.960, 1.026] (B_v) and
x1.007 [0.977, 1.037] (omega-rank). On the four official sets A_v is x1.003.
Its point gain comes from MT-Bench (x1.094 [0.991, 1.262]), which has no
accuracy check and is a post-hoc subset. Judge time is at most 0.32% of the
decoder time (gate 5 passes). The speed outputs are equal to the full-set
outputs. The D3 decision does not change: delta-4-k1-m2-ledger is the
result of vd-v1.

vd-v1 rerun on the local RTX 3090 (28 October 2026, 14:59 to 19:07 UTC /
20:29 to 00:37 IST; proposal section 25): the same full sets (2,240 prompts)
and the same exclusive speed run on a second GPU type. delta-4 against
strict: rounds x0.867 [0.853, 0.881] (praj x0.866), tokens per round 6.77 to
7.67 (+13.2%), throughput x1.098 [1.065, 1.134] (praj x1.085), 0 of 1,920
calls contaminated. Speedup against the plain target (wall time): strict
x3.99, delta-4 x4.28. Accuracy: -0.85 points [-1.96, +0.27], p 0.17 (praj
-0.45). HumanEval is -3.05 points (11 lost, 6 gained of 164), so gate 2
does not pass on the 3090. The GPU change alone moves strict accuracy by
-0.54 points and changes 66% of the strict outputs. The result is the same
on both GPUs: about x1.09 to x1.10 throughput for a cost of about 0.4 to 0.9
points that is not different from 0 at 95%.

## 14. Addendum: overnight batch (28 to 29 October 2026)

Full report: docs/overnight-2026-10-29-report.md. Plan (pre-registered, with two dated addenda):
docs/overnight-2026-10-29-plan.md. The chain ran hands-off on praj from 2026-10-28 22:10 UTC / 2026-10-29 03:40 IST
to 2026-10-29 05:18 UTC / 10:48 IST. The main session recomputed all key numbers from the raw outputs.

| Arm | Question | Verdict | Key number |
|---|---|---|---|
| G-P pilot (T1-T3, refit) | Train the target on its most draftable correct samples? | NO-GO, not run | Best correct sample vs greedy: tokens per round x1.013 [0.989, 1.038] (rule 1.05) |
| F1-oldfull | Full fine-tune of the target (simple-drift p100 data) | FAIL | Rounds x0.906, accuracy -4.15 pts [-5.58, -2.72], length x0.930, tokens per round x1.026 |
| R1-relaxcut, R2-relaxset | Drafter trained for the delta-4 rule | FAIL | Rounds vs AUF drafter under delta-4: x1.015, x1.003 (rule 0.97) |
| PA-delta4 | Free acceptance after the graded code block | FAIL | Code rounds x1.616 (rule 0.85); text after the answer x5.7, 183 of 421 at the cap |
| CPU: harm gate, rollback | Predict relaxation harm per prompt or per round | NO-GO | Gate AUC 0.637 (rule 0.65); rollback AUC 0.48 |
| STACK (post-hoc, no gate) | AUF drafter + delta-4 | Measured | Rounds x0.802 [0.790, 0.813]; accuracy -0.58 pts [-1.65, +0.49]; throughput x1.141 [1.104, 1.177] vs strict, x1.054 [1.015, 1.094] vs delta-4; 0 contaminated calls |

What this adds to sections 6 and 12: no target-side change raised acceptance. The full fine-tune is the first
target arm with a large round cut, but the cut comes from shorter and worse answers. The drafter side (AUF,
lossless, x1.034 throughput) and the verifier side (delta-4, x1.083) add up to x1.141. This combination is the best
result of the project so far. It is praj only and post-hoc.
