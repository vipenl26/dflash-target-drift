# MDPD final report: mdpd-v1-full-s17-r03

Built: 2026-10-17T09:03:24.950111+00:00.

**Result: no demonstrated useful speed gain. The complete per-task quality criterion is not established.**

The selected adapter is cycle-01, at step 32. Training ran 64 steps in two cycles.
It stopped because the fresh/replay mixing rule supplied 31 checked blocks; the next cycle needs at least 32.
Both cycles met the measured monitor and validation drift limits. No rollback was needed.

Speculative throughput was 73.305 to 73.748 tokens/second (+0.604%). The descriptive paired prompt bootstrap ratio interval is [0.9855346831351847, 1.0160139851313221]. This is a small eight-prompt workload.
AR and speculative outputs did not always match exactly, so this timing does not establish lossless greedy decoding.

## Run history and time

The existing GPU compute job ended at about 03:29 IST. It was not stopped or changed.
r01 passed its disposable GPU smoke test but stopped before an MDPD update. Code prompts omitted the required function names.
The correction supplies function signatures with pass bodies; it does not supply solution bodies.
r02 collected 144 responses and 21 checked blocks, below the required 32. It made no MDPD update.
r03 reused that valid collection and the same validation/monitor partitions. Counters below include r02 once.
The r03 training worker ran from 04:02:17 to 05:52:53 IST (1 h 50 min 35 s), including collection and checks.
The original runner finished at 07:13:03 IST.
The retained eight-hour deadline was 11:39:47 IST. The agent reached its usage limit; the independent runner continued.
The user then requested continuation. Merged drift checks, completion of partial functional checks, full WinoGrande,
and the merged 64-example harness were run after the original window. No further training was done.

The goal tracker is complete. It recorded 502,058 agent tokens and 79 min 23 s of activity.
These tracker figures are separate from experiment generation tokens and GPU job wall time.

## Data generation and token counts

Yes: MDPD generated draft proposals, target rollout responses, and paired checked continuations.
It then trained the target adapter against projected soft teachers and original-target preservation teachers.
The drafter and the original reference target were frozen. Forced prefixes were used only for data checks.

| Item | Count |
|---|---:|
| censored_blocks_excluded | 1,912 |
| rollout_output_tokens | 145,726 |
| rollout_draft_proposals | 512,940 |
| rollout_prompts | 596 |
| development_output_tokens | 11,605 |
| candidate_blocks_scored | 7,416 |
| continuation_output_tokens | 100,207 |
| continuation_pairs_checked | 311 |
| continuation_pairs_passed | 260 |
| teacher_conflicts_excluded | 0 |

The three target-output counters sum to 257,538 tokens.
This excludes draft proposals, prompts, training forward/backward tokens, smoke checks, r01, and final evaluation generation.
The 512,940 proposal tokens are speculative attempts, not additional committed target response tokens.
rollouts.jsonl stores output token IDs and block traces. selected-blocks.jsonl stores the 175 checked block records
and prefix plans. Full-vocabulary soft teachers are reconstructed from the frozen original target during updates;
they are not stored as a second complete set of generated responses.
The 596 rollout records are 548 initial responses (500 training, 24 validation, 24 monitor) plus two refreshes of 24.
The 500 training prompts comprise 240 math, 64 code, and 196 general-language prompts.
Training, validation, and monitor prompt IDs are disjoint. Final math/code checks use separate test splits.
There are 175 selected block records: {'math': 170, 'code': 5}. The 260 passed pair checks include replay rechecks and are not 260 unique edits.
General-language examples supplied preservation anchors, with no unchecked general-language edits.
The counters were independently recomputed from saved rollout and continuation records and matched.

## Fitting controls

The fitting set had 32 checked blocks (29 math, 3 code) and 12 general monitor blocks.
Its baseline was 1.954545 accepted draft tokens/block. This differs from the fixed validation baseline.
Each control started from the original target and ran 32 steps on matched exposure. These are six independent models,
not 192 cumulative updates to the selected adapter. Base tensors and LoRA were reset before the two-cycle pilot.

| Loss | LR | Unmerged accepted/block | Merged BF16 accepted/block | Merged mean KL | Monitor |
|---|---:|---:|---:|---:|---|
| hinge | 1e-05 | 2.000000 | 2.090909 | 0.00027105 | pass |
| ce | 1e-05 | 2.136364 | 1.954545 | 0.00019458 | pass |
| project | 1e-05 | 2.068182 | 2.068182 | 0.00025698 | pass |
| hinge | 3e-05 | 2.613636 | 2.431818 | 0.00039926 | pass |
| ce | 3e-05 | 2.613636 | 2.363636 | 0.00036742 | pass |
| project | 3e-05 | 2.568182 | 2.340909 | 0.00032313 | pass |

The projected teacher passed the fitting gate at LR 3e-5. Its merged gain was 0.386364 tokens/block.
The monitor column uses unmerged PEFT. Merged KL in this table is pooled over the 44 diagnostic blocks.
Hinge and CE had larger fitting gains at that LR. This does not show that MDPD outperforms those controls.

The projected trial also had lower pooled merged KL. These trials match LR and exposure; they do not
supply a full held-out comparison at equal measured drift.

## Full pilot and fixed validation

| Checkpoint | Step | Math | Code | General | Overall accepted/block | Drift budgets |
|---|---:|---:|---:|---:|---:|---|
| original | 0 | 5.166667 | 5.708333 | 2.791667 | 4.555556 | True |
| cycle-01 | 32 | 5.166667 | 5.833333 | 2.791667 | 4.597222 | True |
| cycle-02 | 64 | 5.166667 | 5.833333 | 2.791667 | 4.597222 | True |

Validation used 72 fixed blocks (24/domain) from 24 held-out training-split prompts, with unmerged PEFT inference.
The improvement is three more accepted tokens across 72 blocks. Cycle 2 tied cycle 1, so the earlier checkpoint stayed selected.
All three added validation tokens were in code. Math and general-language acceptance stayed unchanged.
Both cycles retained development correctness: math 7/8 and code 5/8; no correct-to-incorrect regression was recorded.
After cycle 1, refresh supplied 3 fresh and 59 replay blocks, mixed down to 35. After cycle 2 it supplied 5 fresh
and 26 replay blocks, or 31 total. The run stopped at this selection gate.

Settings: BF16 SDPA; rank-8/alpha-16 LoRA on o_proj/down_proj in layers 34/35; 303,104 trainable parameters.
Frozen drafter feature taps: [1, 9, 17, 25, 33]. LR 3e-5; AdamW weight decay 0; gradient accumulation 4; clip 1.
Projected edit/block preservation/ordinary anchor weights: 0.5/0.25/0.25. Margin 0.1; local cost cap 0.02;
minimum planned gain 2; initial selector permits one changed decision per block. Rollout cap 512;
continuation cap 2048; context cap 3072; 32 updates/cycle; at most 64 selected blocks/cycle.

The training API reported peak allocated GPU memory of 9.239 GiB. This excludes allocator reserves and driver memory.
There was one training seed (17). The three timing repeats measured that same trained model.

## Drift after BF16 merging

The zero-step control returned exactly zero KL and no argmax flips, and its short generations matched.
The selected adapter was merged and compared with a separate immutable original target.
The 64 reference contexts cover 22 code, 21 language, and 21 math contexts, for 9,242 teacher-forced tokens.
Limits: mean forward KL <= 0.0005 nats/token and mean of the highest 10% token KL values <= 0.005, per domain.

| Domain | Tokens | Mean forward KL | Top-10% mean KL | Argmax flips (%) |
|---|---:|---:|---:|---:|
| all | 9242 | 0.00021849 | 0.00155652 | 0.4112 |
| code | 1666 | 0.00020041 | 0.00157730 | 0.4202 |
| language | 3353 | 0.00031110 | 0.00174093 | 0.5667 |
| math | 4223 | 0.00015208 | 0.00129526 | 0.2842 |

All measured merged drift limits passed: True. All 12 short (64-token cap) paired generations matched.
The overnight unmerged mean KL was 0.00020939. The JSON report retains both inference modes.
Teacher-forced KL and short generation matches do not establish task-quality noninferiority.

## Throughput

Three alternating base/adapted repeats used the same eight prompts: three math, three code, two MT-Bench first turns.
Timing uses merged BF16 inference, includes prefill and host overhead, and caps each response at 512 tokens.

| Model | Spec tokens/s, pooled | AR tokens/s, pooled | Spec output tokens | Exact AR/spec matches |
|---|---:|---:|---:|---:|
| base | 73.305 | 26.176 | 6483 | 9/24 |
| adapted | 73.748 | 26.334 | 6480 | 6/24 |

Base repeat rates: [73.41356939072453, 73.23679456777857, 73.26345628699201].
Adapted repeat rates: [74.31143857794767, 73.8395161557664, 73.10189907803034].
Each side reached the output cap on one workload per repeat (3/24 runs). Output lengths differ between models.
Raw accepted draft tokens/block changed from 2.744387 to 2.763889.
These raw statistics retain proposals beyond end-of-output caps. They are not the fixed validation statistic.
Exact AR/spec agreement was 9/24 for base and 6/24 for adapted. The cause of each mismatch was not isolated.
Do not treat these measurements as proof of lossless speculation or a reliable throughput win.

## Functional diagnostics

The overnight jobs timed out at 20 minutes each. The base had 64 math and 55 code outputs; the adapted model had
64 math and 61 code outputs. Follow-up resumed only missing examples and preserved all prior outputs exactly.
Both now have 64 math and 64 code examples, with greedy original/merged BF16 generation and a 2048-token cap.
Math checks require a completed numeric boxed final answer. Code checks run cached tests in an isolated bwrap process.
Code prompts expose required function signatures only. Tests have CPU, memory, process, file, and wall-time limits.

| Domain | Base correct | Adapted correct | Change (pp) | Regressions | Paired bootstrap 95% (pp) |
|---|---:|---:|---:|---:|---|
| math | 60/64 | 61/64 | +1.5625 | 0 | [0.0, 4.6875] |
| code | 36/64 | 36/64 | +0.0000 | 0 | [0.0, 0.0] |

These are local diagnostics, not full standard benchmark pass@1 scores. Incomplete outputs fail.
The local functional math check and the harness use different samples, prompts, and answer rules.
The code extractor combines fenced code blocks; extra demonstration code or absent imports can fail a test.
Saved stderr records those failures. No final-test result was used to select training teachers.

## Task-quality harness

All harness pairs use identical task definitions, pinned dataset revisions, chat templates, limits, and seeds.
ARC Challenge/HellaSwag/WinoGrande use the installed harness multiple-choice protocol; GSM8K uses five-shot
generation with a 512-token cap. Its strict and flexible answer filters are shown separately.
The original overnight adapted check used unmerged PEFT. The follow-up uses merged BF16, matching timing.

| Evaluation | Task/metric/filter | N | Base (%) | Adapted (%) | Change (pp) | Regressions | Bootstrap 95% (pp) |
|---|---|---:|---:|---:|---:|---:|---|
| overnight_unmerged_64 | arc_challenge/acc/none | 64 | 39.0625 | 40.6250 | +1.5625 | 0 | [0.0, 4.6875] |
| overnight_unmerged_64 | arc_challenge/acc_norm/none | 64 | 35.9375 | 37.5000 | +1.5625 | 0 | [0.0, 4.6875] |
| overnight_unmerged_64 | hellaswag/acc/none | 64 | 40.6250 | 40.6250 | +0.0000 | 0 | [0.0, 0.0] |
| overnight_unmerged_64 | hellaswag/acc_norm/none | 64 | 48.4375 | 48.4375 | +0.0000 | 0 | [0.0, 0.0] |
| overnight_unmerged_64 | winogrande/acc/none | 64 | 56.2500 | 53.1250 | -3.1250 | 2 | [-7.8125, 0.0] |
| overnight_unmerged_64 | gsm8k/exact_match/flexible-extract | 64 | 79.6875 | 79.6875 | +0.0000 | 1 | [-4.6875, 4.6875] |
| overnight_unmerged_64 | gsm8k/exact_match/strict-match | 64 | 60.9375 | 60.9375 | +0.0000 | 0 | [0.0, 0.0] |
| full_winogrande_merged | winogrande/acc/none | 1267 | 55.8011 | 55.8011 | +0.0000 | 5 | [-0.4735595895816891, 0.4735595895816891] |
| merged_64 | arc_challenge/acc/none | 64 | 39.0625 | 39.0625 | +0.0000 | 0 | [0.0, 0.0] |
| merged_64 | arc_challenge/acc_norm/none | 64 | 35.9375 | 35.9375 | +0.0000 | 0 | [0.0, 0.0] |
| merged_64 | hellaswag/acc/none | 64 | 40.6250 | 40.6250 | +0.0000 | 0 | [0.0, 0.0] |
| merged_64 | hellaswag/acc_norm/none | 64 | 48.4375 | 48.4375 | +0.0000 | 0 | [0.0, 0.0] |
| merged_64 | winogrande/acc/none | 64 | 56.2500 | 56.2500 | +0.0000 | 0 | [0.0, 0.0] |
| merged_64 | gsm8k/exact_match/flexible-extract | 64 | 79.6875 | 81.2500 | +1.5625 | 0 | [0.0, 4.6875] |
| merged_64 | gsm8k/exact_match/strict-match | 64 | 60.9375 | 60.9375 | +0.0000 | 0 | [0.0, 0.0] |

Merging changed decisions in the small samples: the unmerged WinoGrande drop and ARC gain were absent
after merging on the same 64 examples. The full-set WinoGrande result also uses merged inference.
The larger set alone therefore does not explain the change from the earlier unmerged diagnostic.

Full WinoGrande: 707/1267 correct for base and 707/1267 for adapted. There were 5 regressions and 5 improvements. The measured aggregate drop is within 1 pp for this complete task.
The one-sided 95% regression-risk upper bound is 0.8280 pp under binomial sampling assumptions.
The remaining harness tasks used only 64 examples each.
Full ARC Challenge (1,172), HellaSwag (10,042), GSM8K (1,319), and MBPP (257) were not completed in this run.
The complete one-percentage-point criterion is therefore not certified. Small-sample bootstrap intervals,
especially [0,0] intervals from no observed changes, do not establish that criterion. The JSON also gives
a one-sided 95% exact regression-risk upper bound; with zero regressions in 64 examples it is about 4.57 pp.

## Jobs, failures, and records

| Original job | Status |
|---|---|
| gpu-smoke | complete |
| training | complete |
| distribution-drift | complete |
| base-speed-r0 | complete |
| adapted-speed-r0 | complete |
| adapted-speed-r1 | complete |
| base-speed-r1 | complete |
| base-speed-r2 | complete |
| adapted-speed-r2 | complete |
| base-functional | timed-out |
| adapted-functional | timed-out |
| base-quality | complete |
| adapted-quality | complete |

| Follow-up job | Status |
|---|---|
| adapted-functional-complete | complete |
| base-full-winogrande | complete |
| adapted-full-winogrande | complete |
| adapted-merged-quality-64 | complete |

The original functional timeout records remain unchanged. Completed versions are in followup/.
The two merged drift jobs and baseline functional completion were run directly; their JSON files and logs are also in followup/.
The first nvitop command used an absent environment executable. /usr/bin/nvitop 1.5.2 then ran successfully.
It confirmed the RTX 3090, driver 595.99.02, 24 GiB VRAM, and no other compute process before follow-up.
The environment is viplol: torch 2.6.0+cu124, transformers 4.57.6, PEFT 0.18.1, lm_eval 0.4.13.
All 34 CPU tests passed before training and after the follow-up code changes (artifacts/mdpd-final-tests.log).
The functional resume path was compiled, rejected a mismatched adapter,
and was checked against the original partial files after completing actual missing examples.

- [Selected adapter configuration](/home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r03/cycle-01/adapter_config.json); [adapter weights](/home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r03/cycle-01/adapter_model.safetensors).
- Other checkpoints, optimizer/RNG state, source.zip, run config, and integrity manifest: `/home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r03`.
- Prompts, anchors, rollouts, proposals, candidates, and checked continuations: `/home/vipen/Documents/viplol/data/target-drift/mdpd-v1-full-s17-r03`.
  [Rollouts](/home/vipen/Documents/viplol/data/target-drift/mdpd-v1-full-s17-r03/rollouts.jsonl), [selected blocks](/home/vipen/Documents/viplol/data/target-drift/mdpd-v1-full-s17-r03/selected-blocks.jsonl), [continuation checks](/home/vipen/Documents/viplol/data/target-drift/mdpd-v1-full-s17-r03/continuation-checks.jsonl).
- Logs, fitting controls, monitors, original report, and this report: `/home/vipen/Documents/viplol/target-drift/results/mdpd-v1-full-s17-r03`.
- Original and queued follow-up commands and job times: report.json and followup/status.json.
- Direct merged drift and baseline completion settings: their JSON metadata and logs in followup/.
- [Machine-readable final analysis](/home/vipen/Documents/viplol/target-drift/results/mdpd-v1-full-s17-r03/final-report.json). [Analysis source](/home/vipen/Documents/viplol/target-drift/results/mdpd-v1-full-s17-r03/followup/build-report.py).
- Weight hashes: artifacts/mdpd-weight-integrity.json. All four model shards matched recorded SHA-256 hashes.
  Target revision: 1cfa9a7208912126459214e8b04321603b3df60c.
  Drafter revision: b74e3a329c4d963783143b1e970d95b002be72bd.

## Interpretation

The projected-teacher implementation passed numerical tests and could fit selected blocks with limited measured drift.
The gain transferred weakly to fixed held-out blocks and gave only a 0.6% point estimate on the small timing workload.
The fitting controls did not establish an advantage over hinge or CE. Quality evidence is incomplete, and exact
AR/spec decoding agreement is not established. Keep the selected adapter as a research checkpoint; this run does
not support a speed-and-quality success claim. A further large run should first resolve decoding agreement and
increase the yield of fresh checked blocks, then use independent repeats and the full declared quality suites.
