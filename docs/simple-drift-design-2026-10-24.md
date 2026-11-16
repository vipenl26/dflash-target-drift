# Simple drift: the math, the ceiling and the experiment (24 October 2026)

Status: design note. It answers one question: can a plain fine-tune of the
target (no special loss) raise DFlash acceptance enough to beat the DFlash
numbers, and what would it take to reach the DSpark numbers. The levers-v1
report (`docs/levers-v1-report-2026-10-22.md`) holds all measured results.

## 1. Acceptance as a hazard

The DFlash loop drafts 15 tokens after one known token (block 16). The target
accepts the longest prefix that equals its own greedy choice. Define the
hazard h as the probability that the target rejects a draft position, given
that it accepted all earlier positions of the block. With a constant h:

    tau = 1 + (1 - h) * (1 - (1 - h)^15) / h

The baseline histograms (results/dflash-baseline-vipen-3090, 32 prompts per
set) show a nearly flat hazard across positions 2 to 15. The parallel drafter
does not decay with the offset; it loses a constant fraction at every position.

| Set | tau measured | Hazard, positions 2-15 | DFlash decode speedup | Cost of one round in AR steps |
|---|---:|---:|---:|---:|
| GSM8K | 6.29 | 0.14-0.17 | 4.68 | 1.34 |
| MATH-500 | 7.86 | 0.10-0.14 | 5.69 | 1.38 |
| HumanEval | 6.80 | 0.08-0.16 | 4.93 | 1.38 |
| MBPP | 5.78 | 0.12-0.24 | 4.22 | 1.37 |
| MT-Bench | 4.18 | 0.30-0.36 early, 0.17-0.20 late | 2.48 | 1.69 |

The cost of one round does not change with drift. The speed ratio therefore
equals the tau ratio. A 10% tau gain is a 10% decode speedup.

What each target needs, from the GSM8K-like hazard 0.15 (tau 6.17 in the model):

| Target | Hazard needed | Rejections to remove |
|---|---:|---:|
| x1.05 | 0.141 | 6% |
| x1.10 (clear win over DFlash) | 0.132 | 12% |
| x1.17 (DSpark's reported margin over DFlash) | 0.121 | 19% |
| x1.25 (E0 math oracle) | 0.109 | 27% |

## 2. Which rejections can go: the headroom tiers

E0 (relaxed verification against the original target; 40 math, 32 code,
16 general prompts; results/levers-v1/e0/headroom.json). A draft token is
accepted when it is within delta nats of the target's own argmax.

| Tier | Math tau | Math gain | Math correct | Code gain | General gain | Deviations per 100 tokens (math) |
|---|---:|---:|---:|---:|---:|---:|
| greedy | 6.14 | - | 97.5% | - | - | 0.17 |
| delta 0.5 | 6.54 | +6.5% | 95% | +1.4% | +4.8% | 1.15 |
| delta 1 | 6.95 | +13.2% | 97.5% | +4.9% | +7.5% | 2.26 |
| delta 2 | 7.33 | +19.5% | 95% | +6.8% | +10.8% | 3.52 |
| delta 4 | 7.68 | +25.2% | 95% | +10.8% | +20.2% | 5.53 |

Cross-check: the margin pilot found that 13.4% of first rejections had the
drafter's token within 1 nat of the argmax. Removing 13% of rejections gives
about +11% tau in the hazard model; E0 measured +13% at delta 1. The two
measurements agree. One flip at a first rejection is worth about 1/h, that is
5 to 7 extra accepted tokens on average, because the hazard after the flip is
unchanged. Single flips do compound.

Reading: beating DFlash by 10% on math needs the delta-1 tier. Matching the
DSpark margin needs the whole delta-2 tier on math, learned without loss. On
code the delta-4 oracle is only +11%, so the DSpark margin is out of reach for
target-only drift with this drafter.

## 3. What each tier costs in drift

The smallest forward KL that ties a decision where the drafter's token trails
the argmax by m nats is p_a * [ln(2/(1+e^-m)) + e^-m ln(2e^-m/(1+e^-m))].

| Margin m (nats) | KL per flipped position, p_a = 0.6 |
|---:|---:|
| 0.25 | 0.008 |
| 0.5 | 0.029 |
| 1 | 0.091 |
| 2 | 0.223 |
| 4 | 0.368 |

Multiply by the deviation rate of each tier (math):

| Tier | Mean KL per generated token | Relative to INT8 (0.0057) |
|---|---:|---:|
| delta 0.5 | 0.0001 | 1/50 |
| delta 1 | 0.0007 | 1/8 |
| delta 2 | 0.0028 | 1/2 |
| delta 4 | 0.0091 | 1.6x |

The delta-1 and delta-2 tiers fit inside INT8-level drift. The budget is not
the limit. The `sld-v1-r1` adapter spent 0.0029 nats per token (the price of
the whole delta-2 tier) and gained 1.056x in-format and 1.00x on the
benchmarks. It spent the budget on flips that do not generalize.

## 4. Why generalization is the real limit

At block position i the drafter predicts from the target features of the
context only (taps 1, 9, 17, 25, 33, positions before the block). The target
at the same position sees the same features plus the draft prefix. For i = 1
the two see identical information. To accept the drafter's near-tie choice,
layers 34 and 35 must compute, at that context, what the drafter computes.
The drafter has five full-attention layers (about 0.5 B parameters). The
narrow adapter has 0.6 M parameters. It cannot copy the drafter. It can only
learn a low-rank style shift. The method works if the drafter's near-tie
preferences are a style (systematic across prompts). It fails if they are
idiosyncratic per context. Round 1 says: partly a style, and the part learned
from 271 trajectories was bound to the prompt format.

This is a learnability question. It has a cheap, precise test (section 6).

## 5. The simple-drift recipe

- Data. Drafter-led trajectories from relaxed verification against the
  ORIGINAL target (delta 1, 2, 4; best correct candidate), from training
  splits in the benchmark prompt formats. Never recollect on-policy from a
  drifted target (round 2 compounded drift). Pooled now: 1,799 trajectories,
  1,190 drafter-led, about 545 k tokens, about 12 k deviating positions.
- Scope. LoRA in layers 34 and 35 only. This keeps the drafter's inputs
  exact, so every gain is a verifier gain and the block replay of section 6
  is exact. Raise capacity inside the scope: rank 64 on all seven linear
  modules of the two layers (still invariant).
- Loss. Token cross-entropy on the trajectory tokens. No KL anchor, no dual
  controller, no preference term. The 97% non-deviating tokens are the anchor.
  Optional: a weight of 2 to 4 on deviating positions (`--dev-ce-weight`).
- Training. From the original target each time, all data pooled, 2 to 3
  epochs, LR 1e-4, the round-1 settings otherwise.
- Gates, in order. Mean teacher-forced KL at or below 0.0057 (INT8). No loss
  of correctness on the paired development prompts. Full quality suites
  within one point of the original. Only then timing.

## 6. The position-level metric: paired block replay

Prompt-level evaluations are too noisy. At 32 to 48 prompts the paired
interval is about plus or minus 3%, and the effects are 1 to 5%. Measure at
the position level instead.

For each held-out prompt, record the original decode: every block start, the
16 draft tokens, the target's argmax at each position, and the log-probability
gap of each draft token. Because layers 34 and 35 do not feed the drafter,
the same blocks are the drafter's output for the drifted target too. Run one
forward of the drifted target per block and compare:

- flips gained: positions the original rejected and the drifted target accepts;
- flips lost: positions the original accepted and the drifted target rejects;
- hazard before and after, and the implied tau from section 1;
- gained flips by margin tier, to see which tier the adapter learned.

This is paired, deterministic and uses thousands of positions. It separates
the verifier effect from generation noise. Cost: one target forward per block,
no generation. Implementation: a replay mode next to `levers.forced_acceptance`
that uses the recorded blocks and the drifted target's posterior.

## 7. The decisive experiment: a learning curve

Train the recipe of section 5 on 25%, 50% and 100% of the pooled data (three
runs, about 20 minutes each). Evaluate each with block replay on held-out
prompts in the benchmark formats (unused GSM8K and MATH training questions
with the boxed instruction, unused bare-format MBPP tasks, MT-Bench-like chat).

- Rising curve: the drafter's preferences are learnable. Collect more
  benchmark-format data (delta 2 and 4 only, about 7 s per prompt) and scale.
- Flat curve with high training fit: the narrow scope is capacity-limited.
  Try the rank-64 all-module scope, then an all-layer plain SFT ablation.
- Flat curve with low training fit: the data is inconsistent; raise the
  deviating-position weight and check label conflicts.
- Flat curve either way at zero hazard change: target-only drift at this
  scope is capped near 1.00 on benchmarks. Report that with the oracle
  tiers as the ceiling that a verifier-side method cannot reach alone.

## 8. Week plan

1. Tonight: `bash results/levers-v1/resume.sh`. Final chain (official-format
   collection, two trainings, four 96-prompt evaluations, selection, full
   quality suites), then the exclusive speed chain waits for an empty GPU.
2. Day 1-2: implement block replay; run it for the original, `sld-v1-r1` and
   the two fresh adapters (about 30 GPU minutes).
3. Day 2-3: learning curve, three trainings plus replay (about 2 GPU hours).
4. Day 3-5: act on the curve (section 7). Keep every collection and
   evaluation prompt disjoint from the benchmark sets.
5. Exclusive window, whenever it comes: official evaluator at 128 prompts per
   set for the original and the selected adapter, paired timing with the AR
   control, three repeats.

## 9. What to claim

- Baselines: reproduced exactly; AR 36 tokens/s, DFlash 150-207 tokens/s on
  this GPU; tau 4.2-7.9 by set.
- Headroom: the delta-1 tier is +13% tau on math at the greedy correctness
  rate and costs one eighth of INT8 drift; the delta-2 tier is +19.5% at half
  of INT8.
- Target: beat DFlash by 8-13% on math and 5% on code at zero measured
  quality loss. That is the realistic claim for target-only drift.
- DSpark: its reported 16-18% margin over DFlash comes from a different
  drafter and a different harness (its Qwen3-4B math acceptance is 5.57,
  below the local DFlash 6.29-7.86, so block length or settings differ).
  Compare only under one harness, locally. Target drift changes the verifier,
  not the drafter, so it stacks on top of any drafter. The right claim is
  "drift adds X% on top of drafter Y", not "drift beats DSpark".

## 10. Queued on 24 October 2026, 10:35 UTC (16:05 IST)

`results/levers-v1/launch-simple-drift.sh` started three chained runners.
Each job starts only when at least 11.5 GiB of GPU memory is free, caps its
allocator, and is killed by the watchdog before another tenant is starved.

1. Simple-drift chain, `results/levers-v1/jobs-simple-drift.json`, gate open
   96 hours, log `results/levers-v1/simple-drift.out`:
   reference pass on the 96 development prompts; then train and evaluate
   `sd-v1-p25`, `sd-v1-p50`, `sd-v1-p100` (plain cross-entropy, no KL anchor,
   LoRA rank 16 on layers 34/35) and `sd-v1-p100-r64` (rank 64, all linear
   modules of layers 34/35). Data: nested, subject-stratified subsets of the
   pooled checked trajectories (`results/levers-v1/simple-drift/data/`,
   `manifest.json`), plus original-target general rollouts as cross-entropy
   examples in the same proportion (49, 98, 196).

   | Run | Trajectories | Code | Math | General | Tokens | Steps |
   |---|---:|---:|---:|---:|---:|---:|
   | sd-v1-p25 | 382 | 84 | 249 | 49 | 99 k | 143 |
   | sd-v1-p50 | 764 | 168 | 498 | 98 | 204 k | 286 |
   | sd-v1-p100 | 1,528 | 335 | 997 | 196 | 408 k | 573 |
   | sd-v1-p100-r64 | 1,528 | 335 | 997 | 196 | 408 k | 573 |

   Evaluation: `eval_levers.py` with the official-format development group
   (`paired-eval-x.json` per run): tokens per round by subject, paired
   correctness, drift KL and flips, replay.
2. Final chain (`jobs-final.json`, section 7 of the levers-v1 report) behind
   the first runner: official-format collection remainder, the two recipe
   trainings, 96-prompt evaluations, selection, full quality suites.
3. Exclusive speed chain behind the final chain: waits for an empty GPU and a
   quiet host.

Trainer changes for this round (`scripts/train_sld.py`): `--no-anchor`,
`--general-ce N`, `--dry-run`, preset `narrow64` (`configs/levers-v1.json`,
`sld_narrow64_lora`). Defaults are unchanged, so the final chain runs the
round-1 recipe as before.

Block replay (section 6) is not implemented yet. It is the next piece of
work; it runs on the saved adapters after the chain, with no retraining.

## 11. Block replay: implemented on 24 October 2026, 10:50 UTC (16:20 IST)

`scripts/block_replay.py` implements section 6. Tests: `tests/test_block_replay.py`
(six CPU tests on the tiny models of `tests/test_levers.py`: block placement equals
forced acceptance, the original's replay reproduces the strict decoder's accepted
counts, an identity adapter changes no draft and no decision, a perturbed adapter
keeps the drafts and obeys the counting invariants, the arithmetic on synthetic
blocks, the summary table). The whole suite passes: 55 tests.

Pass 1 (original target) builds a block cache for a prompt set. Pass 2 replays
adapters against it. Only adapters in layers 34 and 35 qualify: the drafter taps
layer 33, so a mid, wide or feature-side adapter changes the drafts themselves and
the cached blocks are no longer its blocks.

```bash
# pass 1: the 96 development prompts (needs results/levers-v1/reference-dev-x.json)
$TD scripts/block_replay.py --reference --source levers --reference-file results/levers-v1/reference-dev-x.json --cache results/levers-v1/block-replay/cache-dev-x.json
# pass 1: the official benchmark sets, 32 prompts each, first turns (prompt ids are rebuilt and checked against the stored hashes)
$TD scripts/block_replay.py --reference --source dflash --dflash-dir results/dflash-baseline-vipen-3090 --cache results/levers-v1/block-replay/cache-dflash-32.json
# pass 2: one or more adapters against one cache
$TD scripts/block_replay.py --cache results/levers-v1/block-replay/cache-dev-x.json --adapter $M/sd-v1-p100/adapter --skip-existing
# table over all outputs
$TD scripts/block_replay.py --summarize results/levers-v1/block-replay --summary-output results/levers-v1/block-replay/summary.md
```

What the output holds, per group and overall: block-level tokens per round
(1 + mean accepted draft tokens) for the original and the adapter, their ratio
with a paired bootstrap interval over prompts, the per-position hazard before
and after with the implied tokens per round of section 1, blocks and tokens
gained with the gap tier of the flipped token, blocks and tokens lost, the
recall of the original's mismatches by tier over every position, and the
fraction of the original's matches that the adapter keeps.

Reading the table. A rising ratio with gains in the `<=1` and `<=2` tiers and
a kept fraction near 1.000 is the learning-curve signal. Gains only in the `>4`
tier are suspicious: the adapter accepts tokens the original found very
unlikely. A kept fraction below 0.99 is collateral drift; compare it with the
flip rate of the drift measurement.

Queue. `results/levers-v1/jobs-block-replay.json` runs behind the simple-drift
chain (launcher `results/levers-v1/launch-block-replay.sh`, log
`results/levers-v1/block-replay.out`): the two caches, then the replay of
`sld-v1-r1`, `sld-v1-pref-narrow`, `sld-v1-r1-narrow-long`, `sld-v1-r2` and the
four `sd-v1-*` adapters against both caches, then the summary. The final chain
got the same replay steps after its evaluations, so `sld-v1-fresh-sft-narrow`
is replayed too (already-replayed adapters are skipped). Chain order now:
simple drift -> block replay -> final round -> exclusive speed. `run_jobs.py`
accepts `needed_mib` per job, so CPU-only report jobs no longer wait for GPU
memory.

## 12. Learning-curve results: 24 October 2026, 15:02 to 17:10 UTC (20:32 to 22:40 IST)

All jobs ran on the shared GPU. These results are token counts and replay counts. They are not wall-clock timings.

### 12.1 What ran

- Reference pass on 96 development prompts (`reference-dev-x.json`).
- Plain cross-entropy training with no KL anchor on 25%, 50% and 100% of the pooled trajectories (`sd-v1-p25`, `sd-v1-p50`, `sd-v1-p100`), then a paired evaluation on the 96 prompts.
- Block replay of these three adapters and of four older layer-34/35 adapters on two caches: 4,666 blocks from the 96 development prompts and 10,218 blocks from the 160 official benchmark prompts.
- The rank-64 run (`sd-v1-p100-r64`) failed in 10 seconds. Cause: the preset had a `note` key, and `LoraConfig` does not accept it. The key is now outside the preset. The run is queued again behind the final chain (`jobs-r64.json`, log `results/levers-v1/r64.out`).

### 12.2 Results

| Adapter | Drift KL (all) | Paired tokens/round ratio, 96 dev prompts | Replay ratio, dev blocks (95%) | Replay ratio, benchmark blocks (95%) | Benchmark mismatches at <=1 nat recovered | Benchmark blocks gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| sd-v1-p25 | 0.0087 | 1.006 | 1.002 (0.997-1.008) | 1.002 (0.998-1.005) | 150/2075 (7%) | 369 / 303 |
| sd-v1-p50 | 0.0119 | 1.009 | 1.001 (0.995-1.007) | 1.002 (0.998-1.006) | 194/2075 (9%) | 424 / 339 |
| sd-v1-p100 | 0.0176 | 0.991 | 0.999 (0.993-1.005) | 1.004 (1.000-1.008) | 230/2075 (11%) | 448 / 325 |
| sld-v1-r1 (KL anchor) | 0.0029 (earlier run) | - | 0.998 (0.993-1.004) | 1.002 (0.999-1.005) | 41/2075 (2%) | 250 / 188 |
| sld-v1-pref-narrow | - | - | 1.000 (0.997-1.004) | 1.002 (0.999-1.004) | 12/2075 (1%) | 190 / 160 |

Correctness: no adapter lost more than one checked prompt on the 80 checked development prompts. Each adapter gained two to four.

### 12.3 What the results show

1. The gain does not grow with data. All replay ratios are between 0.999 and 1.004. The 95% intervals are about ±0.4%, so the metric can see a 1% effect. No adapter reaches 1%.
2. The adapters learn the flips, but they do not keep the rest. Recall of near-tie mismatches (gap <=1 nat) rises from 7% to 11% as data grows. Each gained block comes with a lost block at a different position: about 3 to 4% of blocks gain and 3% lose.
3. Drift grows with data and fails the gate. Plain cross-entropy without an anchor drifts 0.0087 to 0.0176 nats per token. The INT8 reference is 0.0057. The anchored run `sld-v1-r1` drifted 0.0029.
4. Two subsets gain in every adapter: MT-Bench (+0.7% to +1.0%, most intervals above 1) and the in-distribution development math (+0.9% to +1.7%). MATH-500 loses slightly in every adapter.
5. Conclusion for the hypothesis "simple drift on more data gives more acceptance": at this data scale (up to 1,332 trajectories, 361k tokens) the answer is no. The limit is collateral loss, not the drift budget and not the recall of the target flips.

### 12.4 What to claim at the evaluation

- Claim: the block-replay metric resolves effects of ±0.4%, and it shows that a layer-34/35 adapter learns 11% of the near-tie flips with no correctness loss.
- Claim: the net acceptance change is between -0.1% and +0.4% on the official benchmark blocks. This is the measured upper bound for simple drift at this scale.
- Do not claim a speedup over DFlash or DSpark.
- Next step that the data supports: keep the gained flips and stop the lost ones. For example, train only on the deviating positions and keep the non-deviating positions at the original distribution. This is a change to the loss. The user asked for no complicated loss, so this is a decision for the user.

## 13. Flip and protect: a minimal loss (queued 24 October 2026, 19:25 UTC / 25 October, 00:55 IST)

### 13.1 Why the plain cross-entropy fails

Section 12 shows three facts:

1. Plain cross-entropy trains every response token. About 95% of the tokens already equal the original argmax. On these tokens the loss only makes the model more confident. That sharpening is drift, and it is on almost every position. This explains the drift of 0.0176 nats per token.
2. Blocks lost on held-out prompts are about as many as blocks gained. The adapter changes decisions where no change is wanted.
3. The training data has deviations with large gaps (relaxed trajectories with delta up to 8 nats). The gained blocks on held-out prompts are almost all at gaps of 1 nat or less (415 of 448 for `sd-v1-p100`). The large-gap deviations cost drift and give no held-out gain.

The earlier preference run (`sld-v1-pref-narrow`) had a protection term, but its general KL anchor had a dual multiplier of 17 to 28. It learned only 7 to 10% of its training flips and 1% of the held-out near-tie flips.

### 13.2 The loss

For one trajectory, let the original target (adapter disabled) give the argmax r_t and the gap g_t = log p_ref(r_t) - log p_ref(c_t) at each response position t, where c_t is the trajectory token.

- Learned positions L: c_t differs from r_t and g_t <= G.
- Protected positions K: c_t equals r_t.
- Other positions (c_t differs from r_t and g_t > G): no loss.

Loss = mean over L of [-log p(c_t)] + lambda * mean over K of KL(p_ref || p).

There is no general KL anchor and no dual controller. The general rollouts of the original target (`--general-ce 196`) have no deviating positions, so they carry only the KL term. They protect general text.

Code: `scripts/levers_train.py` (`pref_loss_chunked`, new argument `max_gap`), `scripts/train_sld.py` (`--objective flip`, `--flip-max-gap`, `--traj-anchor-weight`; it needs `--no-anchor`). Defaults: `sld_flip` in `configs/levers-v1.json` (G = 2 nats, lambda = 1). Tests: `tests/test_flip_loss.py` (4 tests). The suite has 59 tests, and all pass.

### 13.3 Runs

All runs use the 100% data (`p100.jsonl`, 1,332 trajectories plus 196 general rollouts), the narrow scope (layers 34 and 35, `o_proj` and `down_proj`, rank 16) and 573 optimizer steps. The data and scope are the same as for `sd-v1-p100`, so only the loss changes.

| Run | G (nats) | lambda | Question |
|---|---:|---:|---|
| sd-v2-flip-g2-l1 | 2 | 1 | Main run. Does protection cut lost blocks and keep gained blocks? |
| sd-v2-flip-g2-l4 | 2 | 4 | More protection. Where is the trade-off between gained and lost blocks? |
| sd-v2-flip-all-l1 | none (100) | 1 | Does the gap limit matter? |

Each run has a paired evaluation on the 96 development prompts and block replay on both caches. Job file: `results/levers-v1/jobs-flip.json`. Log: `results/levers-v1/flip.out`.

Queue order: final chain (running) -> rank-64 rerun (`jobs-r64.json`) -> flip and protect (`jobs-flip.json`) -> exclusive speed chain. The flip jobs are before the speed chain because the speed chain can wait up to 48 hours for an idle GPU.

### 13.4 How to read the result

Compare each run with `sd-v1-p100` in `results/levers-v1/block-replay/summary.md`:

- Success: lost blocks fall clearly (for example, from 325 to below 200 on the benchmark cache), the near-tie recall stays near 11%, and drift is at most 0.0057.
- If the lost blocks fall and the recall falls equally, the protection only scales the whole change. Then the limit is generalization of the flips, not collateral drift.
- If `sd-v2-flip-all-l1` equals `sd-v2-flip-g2-l1`, the gap limit does not matter.

### 13.5 Interim results (25 October 2026, 09:15 UTC / 14:45 IST)

Paired evaluation on 96 development prompts. Block replay for the flip runs is not complete yet. These intervals are about ±3%, so the ratios below are within noise.

| Run | Drift KL (all) | Tokens/round ratio (all) | Correct / checked (reference 46) | Regressions | Training flip rate on learned positions |
|---|---:|---:|---:|---:|---:|
| sd-v1-p100 (plain cross-entropy) | 0.0176 | 0.991 | 48/80 | 1 | - |
| sd-v2-flip-g2-l1 | 0.0268 | 1.009 | 50/80 | 0 | 0.32 |
| sd-v2-flip-g2-l4 | 0.0124 | 1.000 | 50/80 | 2 | 0.26 |

Observations:

1. With lambda = 1 the drift is higher than with plain cross-entropy. The trajectory KL does not replace the confidence term that plain cross-entropy put on the 97% agreeing tokens. With lambda = 4 the drift falls to 0.0124. This is still above the 0.0057 limit.
2. The cross-entropy on learned positions goes down in training, but only 26 to 32% of the learned positions flip by the last step.
3. Final chain: no adapter passed the selection gates (no regressions, correct at least the reference, drift at most 0.0057). The best candidate, `sld-v1-fresh-pref-mid`, had ratio 1.024, no regressions and 51 of 80 correct, but drift 0.0100. So `quality-selected-full` had no adapter to evaluate. `quality-base-full` completed.
4. The rank-64 rerun was stopped by the memory watchdog when another user took the GPU. Its retry failed because the trainer refused to reuse the partial folder. The trainer now restarts an unfinished run (no `best-checkpoint.json` and no `adapter`) and keeps the partial log under a new name. The rank-64 rerun is queued again after the flip runs.

### 13.6 Final results: block replay (25 October 2026, 11:43 UTC / 17:13 IST)

Benchmark cache (10,218 blocks from the 160 official prompts), all groups:

| Run | Drift KL | Replay ratio (95%) | Near-tie recall (<=1 nat) | Blocks gained | Blocks lost | Gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| sd-v1-p100 (plain cross-entropy) | 0.0176 | 1.004 (1.000-1.008) | 230/2075 (11%) | 448 | 325 | 1.38 |
| sd-v2-flip-g2-l4 | 0.0124 | 1.001 (0.997-1.006) | 200/2075 (10%) | 446 | 409 | 1.09 |
| sd-v2-flip-g2-l1 | 0.0268 | 0.997 (0.993-1.002) | 370/2075 (18%) | 611 | 616 | 0.99 |
| sd-v2-flip-all-l1 | 0.0639 | 0.977 (0.969-0.984) | 592/2075 (29%) | 846 | 1102 | 0.77 |

Development cache, in-distribution math group (776 blocks): `sd-v2-flip-g2-l4` 1.023 (1.012-1.035), `sd-v2-flip-g2-l1` 1.014 (1.000-1.029), `sd-v1-p100` 1.013 (1.002-1.024).

What the results show:

1. The success test failed. Lost blocks went up, not down: 409, 616 and 1,102, against 325 for plain cross-entropy.
2. The loss does what it is designed to do on the target flips. Near-tie recall rose from 11% to 18%, and to 29% without the gap limit. But each learned flip brings at least one wrong flip at another position. The more flips a run learns, the lower its gained/lost ratio (1.38, 1.09, 0.99, 0.77).
3. This is the case named in 13.4: the limit is how the flips generalize, not collateral drift from the agreeing tokens. On held-out text the adapter cannot tell a near-tie where the drafter is right from a near-tie where it is wrong. The trained rule flips both.
4. The gap limit matters. Without it, drift is 0.0639 and acceptance falls by 2.3%.
5. Only in-distribution held-out math gains clearly (up to +2.3%). The benchmark sets do not.
6. Correctness did not fall: 50 of 80 checked prompts in each flip run against 46 for the reference, and at most 2 regressions.

Conclusion for the evaluation: for this drafter and this data, a verifier-side LoRA in layers 34 and 35 cannot raise benchmark acceptance by more than about 0.4%, with plain or protected training. The drift budget is not the limit, and the near-tie flips are learnable on training data. The flips do not transfer to new prompts as decisions that favour the drafter. This is a measured negative result with ±0.4% resolution.

Rank-64 rerun: two more attempts started at 11:43 and 11:48 UTC. The memory watchdog stopped both when another user's jobs filled the GPU (free memory fell below the floor). The trainer restart fix worked: the second attempt began training before the stop. The run is not queued again.

## 14. All layers instead of layers 34 and 35 (assessment, 25 October 2026, 16:00 UTC / 21:30 IST)

Question: what if the LoRA is in all layers?

1. The drafter reads the target's hidden states at layers 1, 9, 17, 25 and 33. A LoRA below layer 34 changes these states, so the drafts change too. The drafter was trained on the original features. Moved features can make the drafts worse as easily as better.
2. Measured before:
   - Wide (all linear modules, all layers, 33,030,144 parameters): 1.082 against 1.070 for narrow on 18 prompts. This is within noise. Drift was 2 to 3 times higher, and one wide run diverged (levers report 4.5).
   - Mid (layers 26 to 35): 1.028 and 1.024 against 1.025 for narrow on 96 prompts. The draft-side change (replay of the reference trajectory with adapted features) was -0.1% to +0.4%.
   - Feature-side drift (`fsd-v1`): +1.8% with 4 times the drift (levers report 4.7).
3. Section 13.6 shows that the limit is generalization, not capacity. All layers add about 50 times more trainable parameters, so overfitting is more likely.
4. Not tested: a wide adapter trained with flip and protect on the p100 data. Block replay cannot measure it, because it assumes fixed drafts. A fair test needs re-drafting replay: place the blocks on the original trajectory, draft with the adapter's features, and verify with the adapter's target. Cost: a small code change, one CPU test, and about two to three GPU hours. Expected result: no gain above about 0.4%.

The complete report for the evaluation is [target-drift-report-2026-10-25.md](target-drift-report-2026-10-25.md).
