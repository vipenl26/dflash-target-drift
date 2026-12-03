# DSpark drafter-only ladder: plan (24 Nov 2026)

Status: RUN DONE (praj, 24 Nov 19:54-21:20 IST). Result: NO LEVEL PASSES; only L0 (target text) passes (section 8).
Gap ladder done 24 Nov (section 9). Full 40K run with G8-20 on friday: launched 25 Nov 17:58 IST (section 10).
Gap-4 full run (40,000 rows) DONE 27 Nov 23:24 IST on friday (section 12.2). Weighted-loss training: NOT RUN.
Gap ladder DONE (praj, 24 Nov 21:58-22:31 IST, section 9): with a gap limit, correctness stays at the L0 value; share 7.6 to 12.3 %.
Request (user, 24 Nov): "before that, we will do small set of rollouts from 10% drafter only, 20%, 30%, 50%, 60%,
80% and check the quality of the text, which one is good enough to train our target on".
"Before that" = before the full 40K DSpark run (docs/dspark-rollouts-plan-2026-11-23.md, step B).
This ladder replaces step A (the 5-rule sweep) of that plan. The smoke and the GPU parity check stay.

Term: a drafter-only token is a draft token that the target admits although it is not the target argmax.
Share = drafter-only tokens / output tokens.

## 1. The limit of greedy drafting

When the drafter takes its top choice (greedy) and the target admits every draft, the share is the
disagreement of the two models. Measured on the 26c free run (256 pilot prompts, DSpark, greedy):

| Rows | Share |
|---|---:|
| all 256 rows (41 % loop; the target follows the loop, so the share goes down) | 10.4 % |
| 139 clean rows (stop, no loop) | 20.5 % |
| clean rows by domain: math / code / chat / stem | 14.5 / 17.0 / 22.1 / 24.0 % |
| clean rows, per row: 10th / 50th / 90th percentile | 12.5 / 22.6 / 36.3 % |

Result: greedy drafting gives about 20 % at most. 10 % and 20 % are possible. 30 % to 80 % are not possible
with greedy drafting. For these levels the drafter must choose tokens other than its top choice.

## 2. How to make the levels above 20 % (decision for the user)

| Option | What it does | Effect on the target after training |
|---|---|---|
| A. Drafter sampling (recommended) | The drafter samples each draft token from its own distribution (temperature T). T = 1 is the drafter's real distribution. If T = 1 does not reach a level, a higher T is used. | Training on samples from the drafter moves the target toward the drafter's distribution, also toward its top choice. This is the aim. At T > 1 the distribution is flattened and the text is not the drafter's real text. |
| B. Forced second choice | Where the drafter agrees with the target, a ledger replaces the token with the drafter's best token that is not the target argmax. Exact levels. | These tokens are not the drafter's top choice. Training on them moves the target away from what the drafter proposes. Acceptance can go down. |
| C. Only 10 % and 20 % | No arms above 20 %. | No new method. |

Recommendation: A. The rest of this plan uses A.

## 3. Arms

All arms: DSpark (official, revision 3457dff1) + Qwen3-4B. The target stays greedy (its bonus token is its argmax).
Cap 2,048 new tokens. Stop ids 151645, 151643.
Rule for each level: no gap limit (max_gap 1000), k_min 0, loop guard 8, ledger budget_rate = level, budget_base 2.
The ledger admits a mismatch only while (admissions) <= level x (tokens written) + 2.
Thus the share is at most the level. If the drafter gives fewer mismatches, the share is lower. We report the
measured share for each arm.

| Arm | Drafter | Ledger cap | Why |
|---|---|---:|---|
| L0 | greedy | 0 (strict) | reference: the target's own text |
| L10 | greedy | 10 % | same share as the line-13 DFlash data |
| L20 | greedy | 20 % | top of greedy drafting |
| L20s | sampled, T = 1 | 20 % | link arm: the same share as L20, with sampling. It shows the effect of sampling alone. |
| L30 | sampled, T from step 1 | 30 % | |
| L50 | sampled, T from step 1 | 50 % | |
| L60 | sampled, T from step 1 | 60 % | |
| L80 | sampled, T from step 1 | 80 % | |

Prompts: the first 128 train rows of dflash5-free-pilot-v1 (file order; the file is shuffled) + the 48 dev rows
(16 GSM8K with answers, 16 MBPP with tests, 16 general). 176 prompts per arm. The same prompts for all arms.

## 4. Steps (praj, Slurm job 1526, folder flowday)

1. Temperature check: 32 prompts, sampled drafter, no ledger cap, loop guard 8, T = 1.0, 1.5 and 2.0.
   For each level of 30 % or more: the lowest T whose share is at least the level + 5 points.
   If T = 2.0 does not reach a level, that arm runs at T = 2.0 and we report the share that it gets.
2. The 8 arms. One model load. 6 processes. Each process skips the prompts that it wrote (resume).
3. Scoring on the GPU (original Qwen3-4B, one forward pass per row):
   target NLL per token (all tokens and drafter-only tokens), and the rare-token rate (target probability
   below 0.001).
4. Copy to friday (master copy), sha256 check.

Time on praj: about 1.5 h with a free GPU; 2.5 to 3 h when the GPU is shared.
On harshajarvis (idle, 2 processes): about 3 to 4 h. At 18:18 IST on 24 Nov another user's job used that GPU.

## 5. Quality checks (friday, after the pull)

| Check | How |
|---|---|
| Loops | distinct 32-gram ratio of the last 512 tokens < 0.5 (as 26c) |
| Completed | a stop token within the cap |
| Correctness | GSM8K final answer (16 rows), MBPP tests in a subprocess with a time limit (16 rows), math boxed answer equal to the L0 answer (51 train math rows in the 128) |
| Strangeness to the target | target NLL per token and rare-token rate (step 3) |
| Blind reading | 12 prompts x 8 arms, shuffled, arm names hidden. A subagent grades each answer: 5 = fluent and correct, 4 = small slips, 3 = readable with errors, 2 = hard to read, 1 = broken. |
| Your reading | results/dspark-ladder/samples.html: the same 12 prompts at each level, drafter-only tokens marked |

"Good enough to train on" (fixed before the run). An arm passes when all are true:
1. Loops 10 % or less, and completed 85 % or more.
2. Blind grade: mean 4.0 or more, and 10 % or fewer answers graded 2 or 1.
3. GSM8K + MBPP: correct answers at most 3 fewer than L0 (of 32).

The highest level that passes is the level for the full run. NLL and rare-token rate are reported, not gated.
If L20s passes and L20 passes, sampling does not damage the text at that share.

Caution: good text does not prove that training is safe. The line-13 data (10 % share) was readable, but the
finetuned target lost 1.34 points of accuracy (catalog section 22). Only the training and the 3090 eval show this.

## 6. Code to write (friday, CPU tests first)

1. scripts/dspark_model.py: `propose(..., temperature=0.0, generator=None)`. 0 = argmax (no change). Above 0 =
   each draft token is sampled from softmax((logits + Markov bias) / T), one at a time.
2. scripts/dspark_speculation.py: `dspark_generate(..., draft_temperature=0.0, generator=None)`. The target stays greedy.
3. configs/vd-v1/ladder-p10.json ... ladder-p80.json (5 files; the T = 1 link arm uses ladder-p20).
4. scripts/dspark_ladder.py: one model load, all arms, sharded, resume, records in the collector format plus arm and
   temperature; the temperature-check mode.
5. scripts/ladder_quality.py: the checks of section 5 and the samples page.
6. results/dspark-ladder/: run, push, pull scripts and README.
7. tests/test_dspark_ladder.py: temperature 0 = old output token for token; a fixed seed gives the same sample;
   the ledger keeps the share at or below the level; MBPP runner and answer parsers.

## 7. Code written (24 Nov 2026, IST)

User: "Yes, write it" (drafter sampling for 30 % to 80 %). Nothing is pushed to praj. Nothing is launched.

| File | Change |
|---|---|
| scripts/dspark_model.py | `propose(..., temperature=0.0, generator=None)`. 0 = the old argmax code. Above 0 = each of the 7 drafts is sampled (torch.multinomial); the next Markov bias uses the sampled token. |
| scripts/dspark_speculation.py | `dspark_generate(..., draft_temperature=0.0, generator=None)`. Target stays greedy. Stats get `drafter_only_positions` (admitted mismatches in the output). |
| configs/vd-v1/ladder-p10 ... p80.json | Rules of section 3 (budget_rate = level, budget_base 2, loop guard 8, no gap limit). |
| scripts/dspark_ladder.py | Modes calibrate, calib-merge, plan (T per sampled arm, arms.json), run, merge. Resume. Seed per (arm, prompt). A new admission hook (new ledger) for each row. |
| scripts/ladder_score.py | GPU: target NLL (all tokens, drafter-only tokens), rare-token rate. |
| scripts/ladder_quality.py | friday CPU: table, pass rule, blind-grading packet and key (reads grades.json), samples.html. |
| results/dspark-ladder/ | run-praj.sh (preflight, calibrate, plan, run, merge, score; 6 processes under one GPU lock, Slurm job 1526), push-to-praj.sh, pull-from-praj.sh, README.md. |
| tests/test_dspark_ladder.py | 22 CPU tests. |

Differences to sections 3 and 5:
- The 32 dev rows with answers are 8 GSM8K, 8 MATH and 16 MBPP (not 16 GSM8K). MATH uses answer_grading.grade_math500.
- MBPP uses code_grading.grade_mbpp (bwrap sandbox, 10 s limit).
- The share counts only the tokens in the output. The last round can pass the cap; its cut tokens are not counted.

Tests (friday CPU): tests/test_dspark_ladder.py 22 pass. Full suite: 607 passed, 1 skipped.
Next steps (each needs the user's yes): push (DRY=1 first), smoke (LIMIT=2 SHARDS=2, about 10 min), the ladder (about 1.5 h).

## 8. Results (24 Nov 2026, IST)

User: "run it on praj". Push 19:50 IST (328 files, sha256 equal). Smoke 19:51-19:53 IST, failed 0.
Full run 19:54-21:20 IST on praj (Slurm job 1526, 6 processes), failed 0: 1,408 rows (8 arms x 176), scored.
Pulled to friday 21:20 IST: data/target-drift/dspark-ladder (sha256 of 40 files equal on both machines).
Blind grades: 2 subagents, 48 answers each, arm names hidden (results/dspark-ladder/grading/grades.json).

Temperature check (32 prompts, sampled drafter, no ledger cap, loop guard 8):

| T | Share | Completed | Loops |
|---:|---:|---:|---:|
| 1.0 | 20.3 % | 63 % | 28 % |
| 1.5 | 47.2 % | 81 % | 3 % |
| 2.0 | 78.8 % | 22 % | 0 % |

Ladder (results/dspark-ladder/quality.md; correct = GSM8K 8 + MATH 8 + MBPP 16):

| Arm | T | Share | Loops | Completed | Correct | NLL all | NLL drafter-only | Rare tokens | Grade | Graded 1-2 | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L0 | 0 | 0 % | 1.7 % | 95.5 % | 20/32 | 0.13 | - | 0.0 % | 4.17 | 0 % | yes |
| L10 | 0 | 8.7 % | 5.7 % | 89.8 % | 13/32 | 0.81 | 7.10 | 3.1 % | 3.17 | 25 % | no |
| L20 | 0 | 12.5 % | 15.3 % | 82.4 % | 15/32 | 1.15 | 6.87 | 5.0 % | 2.42 | 58 % | no |
| L20s | 1.0 | 18.2 % | 1.1 % | 90.3 % | 12/32 | 1.51 | 7.58 | 6.7 % | 2.92 | 33 % | no |
| L30 | 1.5 | 27.8 % | 1.7 % | 90.3 % | 10/32 | 2.68 | 9.08 | 13.5 % | 2.42 | 58 % | no |
| L50 | 2.0 | 49.7 % | 0 % | 72.2 % | 4/32 | 6.34 | 12.60 | 39.8 % | 1.17 | 100 % | no |
| L60 | 2.0 | 59.6 % | 0 % | 64.8 % | 1/32 | 7.53 | 12.50 | 49.0 % | 1.17 | 100 % | no |
| L80 | 2.0 | 78.1 % | 0 % | 34.1 % | 0/32 | 9.81 | 12.76 | 68.6 % | 1.08 | 100 % | no |

Findings:
- No level passes. Even L10 (8.7 % measured) loses 7 of 32 correct answers (MBPP 2/16 against 7/16) and its blind grade
  falls from 4.17 to 3.17. The MBPP grader was checked by hand: the L10 code is really broken (`import r`,
  `return sum[n - 1])`, `def count_digits to_check(x):`).
- The drafter-only tokens have a mean target NLL of about 7 nats (target probability about 0.001) already at L10.
  The ladder rules have no gap limit (max_gap 1000). Thus the target admits tokens that it finds almost impossible.
  The line-13 DFlash data used a gap limit of 8 nats.
- Greedy L20 reaches only 12.5 % (the loop guard and the cap stop the rest) and loops 15 %.
- L50, L60 and L80 are garbage (grade 1.1 to 1.2, 0 to 4 of 32 correct).
- Limits: 12 graded prompts per arm, 2 graders; 32 reference rows. The large differences (L0 against all others) are
  larger than this noise. The order of L10 to L30 is not certain.

Not done: a ladder with a gap limit (for example 4 or 8 nats) at 10 % and 20 %. It needs the user's decision.

## 9. Gap ladder (24 Nov 2026, IST)

User: "Yes, run gap ladder". The 10 % and 20 % levels again, greedy drafter, with a gap limit (max_gap) of 4 or 8 nats.
Rules configs/vd-v1/ladder-g{4,8}-p{10,20}.json (budget_base 2, k_min 0, loop guard 8). Code: dspark_ladder.py
`--arm-set gap` (no calibration), run-praj.sh `ARM_SET=gap`, pull-from-praj.sh `QRUN=`. CPU tests: 40 pass (ladder + rollouts).
Run on praj 21:58-22:31 IST (Slurm job 1526, 6 processes), failed 0: 880 rows (5 arms x 176). Pulled to friday
(data/target-drift/dspark-ladder-gap, sha256 of 54 files equal). Blind grades: 1 subagent, 60 answers, arm names hidden.
Table: results/dspark-ladder/gap/quality.md, samples: results/dspark-ladder/gap/samples.html.

| Arm | Gap | Cap | Share | Loops | Completed | Correct /32 | NLL all | NLL drafter-only | Rare tokens | Grade | Graded 1-2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L0 | - | 0 | 0 % | 1.7 % | 95.5 % | 20 | 0.13 | - | 0.0 % | 3.83 | 17 % |
| G4-10 | 4 | 10 % | 7.6 % | 4.5 % | 92.0 % | 21 | 0.26 | 2.09 | 0.0 % | 3.67 | 17 % |
| G4-20 | 4 | 20 % | 9.7 % | 4.5 % | 93.2 % | 21 | 0.30 | 2.12 | 0.0 % | 3.50 | 42 % |
| G8-10 | 8 | 10 % | 8.3 % | 4.5 % | 92.0 % | 19 | 0.38 | 3.18 | 0.7 % | 3.67 | 17 % |
| G8-20 | 8 | 20 % | 12.3 % | 4.0 % | 92.6 % | 20 | 0.51 | 3.22 | 1.1 % | 3.33 | 25 % |
| (section 8) L10, no gap limit | - | 10 % | 8.7 % | 5.7 % | 89.8 % | 13 | 0.81 | 7.10 | 3.1 % | 3.17 * | 25 % * |

\* Other graders. The L0 answers are the same in both runs (176 of 176 equal) and the 12 graded prompts are the same.
L0 got 4.17 from the section-8 graders and 3.83 from this grader. Thus compare grades only inside one run.

Findings:
- The gap limit removes the damage to correctness: all gap arms get 19 to 21 of 32 (L0 20). Without the gap limit L10 got 13.
- The NLL of the drafter-only tokens falls from 7.1 nats (no limit) to 2.1 (gap 4) and 3.2 (gap 8).
- The gap limit also limits the supply: the 20 % cap gives only 9.7 % (gap 4) and 12.3 % (gap 8).
- Blind grade, inside this run: L0 3.83; G4-10 and G8-10 3.67 (-0.17); G4-20 3.50; G8-20 3.33 (-0.50).
- By the rule fixed in section 5 (mean grade 4.0 or more, 10 % or fewer graded 1-2) no arm passes, and L0 also does not
  pass with this grader. The absolute grade rule depends on the grader. Relative to L0, the gap arms at about 8 % are
  close to the target text; G8-20 (12.3 %) is lower by 0.5 grade points.
- Limits: 12 graded prompts per arm and one grader; 32 reference rows. A difference of 1 to 2 correct answers is noise.

Not decided: the arm for the full 40K run. 20 % is not reached with a gap limit of 8 nats or less.

## 10. Full run with G8-20 on friday (25 Nov 2026, IST)

User (25 Nov): "run the full run with G8-20 on friday". Arm G8-20: rule configs/vd-v1/ladder-g8-p20.json (sha256
2ae962f7..., the same file as in section 9), greedy DSpark drafts, gap 8 nats, ledger cap 20 % (+2), loop guard 8.
Prompts: dflash5-v1 (40,000 train rows; the 48 dev rows are copied from co-align-v1). Cap 2,048 new tokens.
Machine: friday (RTX 3090 24 GB), 2 GPU processes, no Slurm. Collector scripts/dr_v1_collect.py --drafter-kind dspark
(the same dspark_speculation.dspark_generate decoder as the ladder; a new admission ledger for each prompt).
Launch file: results/dspark-rollouts/full-g8-p20-friday.sh (it calls results/dflash10-rollouts/chain-praj.sh; the
new option CHAIN_LOGS puts the logs in logs/dspark-g8-p20; without CHAIN_LOGS the chain is the same as before).
Runs: data/target-drift/dspark-g8-p20-smoke (2 prompts per process), data/target-drift/dspark-g8-p20 (full).

- Preflight (17:58 IST): source sha256 OK, dev rows OK, unit tests OK, free disk 489 GB, GPU free about 22 GiB.
- Launch: 17:58:56 IST. Smoke 17:59-18:00 IST: OK (4 train rows, all completed, 0 at cap, mean 918 output tokens,
  6.50 tokens per round, 11.2 admissions per 100 tokens; layout check OK: rule, DSpark sha256, block 8, 48 dev rows).
- Collect start 18:00 IST. Peak GPU memory 9.8 GiB per process; GPU 22.0 of 24.0 GiB used, 100 % busy.
- First progress (18:06-18:08 IST): 6.95 and 8.38 s per prompt per process, mean 834 / 924 output tokens.
  Estimate: 38 to 46 h, thus the end is about 27 Nov 08:30 to 16:30 IST. Timeout 72 h; a stop can resume.
- Rows so far (26 Nov 01:04 IST, 6,615 rows): drafter-only share 11.6 %, loops 8.2 % (32-gram rule), completed
  85.7 %, at the 2,048 cap 14.3 %, mean 921 output tokens. Loops are 2x the gap-ladder value (4.0 %); other prompts.
- PAUSED 26 Nov 01:13 IST (user: "pause the rollout and run the sweep"): 6,744 of 40,000 rows in
  data/target-drift/dspark-g8-p20/shards (3,359 + 3,385; both files end with a full line). Resume: launch
  results/dspark-rollouts/full-g8-p20-friday.sh again (SHARDS=2); each process skips the prompts that it wrote.
  Reason: 8 nats and 20 % came from earlier rules (line 13 gap 8, delta-4 gap 4) and the deck goal, not from a search.
  A gap sweep (section 11) comes first.

## 11. Gap sweep on friday (26 Nov 2026, IST)

User (26 Nov 01:12 IST): "pause the rollout and run the sweep". Arms: L0 + gap 2, 4, 6, 8, 12, 16 nats, greedy DSpark,
cap 30 % (with a gap of 8 or less the 20 % cap was not reached, so the gap sets the share). Prompts: the same 128 pilot
train rows + 48 dev rows as sections 8 and 9, plus 150 new reference rows with answers (50 GSM8K, 50 MATH, 50 MBPP;
train splits, not the final eval sets), thus 182 rows with a known answer (was 32). Correct answers are compared with
L0 row by row (paired). Blind grade: the same 12 prompts as sections 8 and 9.
Estimate (01:15 IST): code about 1 h, GPU about 2 h (2,282 rows, 2 processes), scoring and grading about 30 min.

Code (subagent, checked): scripts/gap_sweep_prompts.py (source run data/target-drift/dspark-gapsweep-v1: the 304 pilot
rows byte for byte + 150 reference rows: 50 GSM8K train, 50 MATH train (fresh-pools), 50 MBPP from sanitized
train/validation/prompt and full validation; no test split, MATH-500 or HumanEval row; no overlap with any other data
run, also not with dflash5-v1; the builder rebuilds the 32 old dev rows exactly), dspark_ladder.py arm set `sweep`
(L0, S2 ... S16) and a source-run check, configs/vd-v1/sweep-g{2,4,6,8,12,16}-p30.json, ladder_quality.py (paired
comparison with L0; reference rows not in the blind-grade pick: the same 12 prompts as section 9),
results/dspark-ladder/run-friday.sh (friday runner, 2 processes under the GPU lock). Tests: 47 ladder + rollouts
pass; full suite 615 passed, 1 skipped.
- Smoke (01:20-01:21 IST, RUN=dspark-gapsweep-smoke, 2 rows per process): all steps OK.
- Run start 01:22 IST, 7 arms x 326 rows = 2,282 rows, about 9.5 s per row per process at the start (L0 rows).
  Log estimate: run step ends about 04:20 IST; score and quality after it. Logs: logs/dspark-gapsweep.
- Run end 03:00 IST (faster than the estimate), merge 2,282 rows (missing 0), score 03:05, quality 03:06 IST, failed 0.

### 11.1 Results

Share, loops and completed on the 128 train prompts (the training-data mix). Correct on the 182 reference rows,
paired with L0 (L0 correct and arm wrong = lost; arm correct and L0 wrong = gained; two-sided sign test on lost vs
gained). Tables: results/dspark-ladder/gapsweep/quality.md; samples: results/dspark-ladder/gapsweep/samples.html.

| Arm | Gap | Share | Loops | Completed | Correct /182 | Lost | Gained | Net | p | NLL drafter-only | Rare |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L0 | - | 0 % | 2.3 % | 93.8 % | 135 | - | - | - | - | - | 0 % |
| S2 | 2 | 6.9 % | 5.5 % | 92.2 % | 138 | 5 | 8 | +3 | 0.58 | 1.42 | 0 % |
| S4 | 4 | 9.9 % | 6.2 % | 93.0 % | 135 | 5 | 5 | 0 | 1.00 | 1.91 | 0 % |
| S6 | 6 | 11.9 % | 7.8 % | 89.8 % | 129 | 9 | 3 | -6 | 0.15 | 2.36 | 0.01 % |
| S8 | 8 | 12.7 % | 10.2 % | 88.3 % | 124 | 13 | 2 | -11 | 0.007 | 2.81 | 0.77 % |
| S12 | 12 | 12.5 % | 16.4 % | 79.7 % | 133 | 11 | 9 | -2 | 0.82 | 3.49 | 1.97 % |
| S16 | 16 | 12.4 % | 24.2 % | 68.8 % | 122 | 18 | 5 | -13 | 0.011 | 4.11 | 2.81 % |

Lost / gained by kind (gsm8k 58, math 58, mbpp 66 rows): S8 gsm8k 1/0, math 6/0, mbpp 6/2; S16 gsm8k 2/0, math 7/1,
mbpp 9/4; S4 gsm8k 1/0, math 2/2, mbpp 2/3.
On the old 176 prompts S8 has share 12.3 %, the same as G8-20 of section 9 (the 20 % cap did not act), thus S8 is
in practice the rule of the paused full run.

Findings:
- The share stops at about 12.5 % at gap 8. Gaps of 12 and 16 give no more share; they give only more loops
  (16 % and 24 %) and fewer completed answers.
- Gap 8 (the paused full run) loses correct answers: 13 lost, 2 gained (net -11 of 182, p = 0.007), mostly math and
  code. With 32 reference rows (section 9) this was not visible.
- Gap 4 keeps correctness (5 lost, 5 gained) at 9.9 % share, loops 6.2 %. Gap 2 also keeps it (+3) at 6.9 %.
  Gap 6 is between: 11.9 %, net -6 (p = 0.15, not certain).
- S12 (net -2) is better than S8 and S16 in correct answers, but it has 16 % loops; the order of S8 and S12 is in
  the noise of 182 rows. The trend from gap 4 to gap 16 is down.
- L0 here gets 21 of the 32 old dev rows (section 9: 20). friday (RTX 3090) and praj give slightly different greedy
  text; compare only inside one run.

Blind grade (one subagent grader, 84 answers = the same 12 prompts as sections 8 and 9 x 7 arms, arm names hidden;
grades.json in results/dspark-ladder/gapsweep/grading/; quality step run again 26 Nov ~03:20 IST):

| Arm | L0 | S2 | S4 | S6 | S8 | S12 | S16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean grade | 3.67 | 3.42 | 3.17 | 3.33 | 2.92 | 2.83 | 2.00 |
| Graded 1-2 | 25 % | 33 % | 33 % | 42 % | 50 % | 50 % | 75 % |
| Prompts better / worse than L0 | - | 2 / 4 | 1 / 6 | 2 / 4 | 0 / 6 | 0 / 6 | 0 / 9 |

- The grade goes down as the gap goes up. Gaps 2 to 6: -0.25 to -0.5 (not certain with 12 prompts; S4 1 better,
  6 worse, p about 0.13). Gaps 8 and 12: -0.75 to -0.83, never better than L0 on a prompt. Gap 16: -1.67.
- The losses are on open answers (chat, code explanations): garbled words ("Blended by lust", "courses de
  Groceries"), repeated sections. The short reference answers (GSM8K, multiple choice) stay the same.
- The absolute rule of section 5 (mean grade 4.0 or more) fails also for L0 (3.67) with this grader, as in section 9.

Verdict (26 Nov ~03:25 IST):
- Gap 8 (the paused full run) is not safe: -11 correct of 182 (p = 0.007), loops 10.2 %, grade -0.75.
- Gap 4 is the best trade: 9.9 % share on the train prompts, correct answers equal to L0 (5 lost, 5 gained),
  loops 6.2 %, completed 93 %, drafter-only NLL 1.9 nats, grade -0.5 (not certain).
- Gap 2 is the safe choice with less share: 6.9 %, correct +3, grade -0.25.
- More than about 12.5 % is not possible with greedy DSpark drafts at any gap.
Not decided: restart the full 40K run with gap 4 (rule configs/vd-v1/sweep-g4-p30.json) or resume G8-20.

## 12. Full run with gap 4 on friday (26 Nov 2026, IST)

User (26 Nov ~03:20 IST): "start gap 4 rollout on friday and we will give more weigh to drafter-only tokens".
Rule configs/vd-v1/sweep-g4-p30.json (S4 of section 11). Same prompts (dflash5-v1, 40,000 train), cap 2,048, 2 GPU
processes and the same shard split as the paused G8-20 run, thus the first rows of each shard are the same prompts in
both runs. Launch file results/dspark-rollouts/full-g4-p30-friday.sh; logs logs/dspark-g4-p30; runs
data/target-drift/dspark-g4-p30-smoke and data/target-drift/dspark-g4-p30. The G8-20 rows (6,744) stay in
data/target-drift/dspark-g8-p20 and are not used for training.

- Preflight 03:22 IST OK (source sha256, dev rows, unit tests, free disk 488 GB, GPU free about 22 GiB).
- Smoke 03:22-03:23 IST OK: 4 rows, all completed, 0 at cap, mean 805 output tokens, 5.97 tokens per round,
  8.8 admissions per 100 tokens.
- Collect start 03:23:41 IST. First progress (03:29-03:31 IST): 6.61 and 8.85 s per prompt per process.
  Estimate: 37 to 49 h, thus the end is about 27 Nov 16:30 IST to 28 Nov 04:30 IST. Timeout 72 h; a stop can resume.

Training decision (user, same message): the target finetune on this data gives more weight to the drafter-only tokens
than to the other tokens (weighted loss on all output tokens). Weight value, recipe and a plain-SFT control are not
decided; the loss code is not written. Background: plain SFT already gets most of its signal from the drafter-only
tokens; a loss only on near-tie deviations (line 6b flip-and-protect, catalog section 9.6) failed on new prompts.

### 12.2 Gap-4 full run: result (27 Nov 2026, IST)

Collect 26 Nov 03:23 IST to 27 Nov 23:23 IST (44 h, 7.9 s per prompt per process). Merge 23:24 IST: 40,000 train
rows + 48 dev rows, failed 0, chain end failed=0. Peak GPU memory 9.8 GiB per process.
Merged stats: 35,191 completed, 4,813 at the 2,048 cap, mean 883 output tokens, 6.03 tokens per round,
9.42 admissions per 100 tokens.

| Domain | Rows | Drafter-only share | Loops | Completed | Kept for training | Share in kept rows |
|---|---:|---:|---:|---:|---:|---:|
| all | 40,000 | 9.4 % | 5.8 % | 88.0 % | 35,039 (87.6 %) | 10.7 % |
| chat | 17,613 | 11.7 % | 4.0 % | 93.7 % | 16,360 | 12.9 % |
| stem | 9,984 | 10.9 % | 0.7 % | 98.5 % | 9,837 | 11.1 % |
| math | 6,844 | 6.1 % | 8.5 % | 65.5 % | 4,474 | 6.9 % |
| code | 4,992 | 8.3 % | 19.5 % | 76.2 % | 3,802 | 9.0 % |
| codealpaca | 567 | 6.5 % | 0.2 % | 99.8 % | 566 | 6.6 % |

"Kept" = completed and not a loop (the --drop-cut --drop-loops filter of 12.1). Kept rows hold 25.3 M output tokens.
The share (9.4 %) agrees with the gap sweep (9.9 %). Math and code lose the most rows to the filter, thus the
training data has less math and code than the prompts.

### 12.3 Weighted-loss training W = 3 (friday, launched 28 Nov 2026 01:15 IST)

User (28 Nov ~01:10 IST): "dspark rollout is done, start training the target model with higher weightage for drafter
only tokens". Launched on friday (GPU idle, 23 GiB free) with the runner as written: `bash results/dspark-g4-sft/run-friday.sh`
(DRAFTER_WEIGHT 3, the line-13 recipe, run dspark-g4-sft-w3, pid 1267143).
- Out: models/target-drift/dspark-g4-sft/w3; logs logs/dspark-g4-sft (train.out, training-log.jsonl); wandb project
  target-drift, group dspark-g4-sft.
- Checks before the launch: tests/test_d5_target_stream_sft.py 27 pass. Dry run on all rows: 40,000 train rows read,
  377 held out (eval = first 64), 4,769 cut rows and 148 loop rows dropped, 34,706 trainable rows,
  25,086,692 response tokens, 2,692,752 drafter-only tokens (10.7 %), 5,301 drafter-only tokens in the eval rows.
- Steps: the schedule is set for 9,900 steps (from 40,000 expected rows, as in line 13); 2 epochs of 34,706 rows end
  near step 8,680. Speed 1.75 s per step (all rows are on disk, no wait for a rollout), eval every 250 steps (24 s),
  thus about 4.5 h, end about 28 Nov 05:45 IST. (The 12-13 h of 12.1 came from line 13, which waited for the praj
  rollout in epoch 1.) Peak GPU memory 9.1 GiB.
- Step-0 check (01:16:40 IST, 64 eval rows, 5,301 drafter-only tokens): base argmax = drafter token at 1.7 % of the
  drafter-only positions and = the rollout token at 99.6 % of the other positions; eval ce 0.348, token match 0.887.
  Thus the positions from the record are correct on the real data. wandb run 19c31d1a5d4b.
- W = 1 control QUEUED 01:39 IST (user "Queue W=1 after"): results/dspark-g4-sft/queue-w1-after-w3.sh (pid 1288686,
  log logs/dspark-g4-sft-w1/queue.log). It waits for the W = 3 trainer to stop; if w3/training-record.json exists it
  waits for >= 16 GiB free GPU memory and starts the same runner with DRAFTER_WEIGHT=1 (run dspark-g4-sft-w1, out
  models/target-drift/dspark-g4-sft/w1, logs logs/dspark-g4-sft-w1); if W = 3 did not finish, it does not start.
  Same data, recipe, seed and eval rows; only the weight differs. Expected W = 1 run about 05:45-10:30 IST.
- User 28 Nov: "queue the 3090 eval after both runs finish" (eval plan: section 12.4).

**Result (both runs DONE, failed 0).** W = 3: 01:15-05:59 IST; W = 1 (queue started it 06:00:57 IST): 06:01-10:44 IST.
Each 8,677 optimizer steps, 2 epochs, 34,706 rows, 4.7 h, peak 9.1 GiB. Adapters: models/target-drift/dspark-g4-sft/w3
and w1 (ckpt-2500/5000/7500). Eval on the 64 held-out rollout rows (47,603 tokens, 5,301 drafter-only), teacher forced:

| Run | eval ce | token match | KL to base | argmax = drafter token (drafter-only positions) | argmax = rollout token (other positions) |
|---|---:|---:|---:|---:|---:|
| base (step 0) | 0.348 | 0.887 | 0 | 1.7 % | 99.6 % |
| W = 1 (plain) | 0.289 | 0.893 | 0.076 | 26.6 % | 97.1 % |
| W = 3 (weighted) | 0.308 | 0.887 | 0.102 | 35.0 % | 95.4 % |

- Both targets learn the drafter tokens; W = 3 learns more of them (35.0 % against 26.6 %).
- The cost: at the other positions (89 % of the tokens; the base target's own greedy choice) the target changes its
  argmax at 4.6 % (W = 3) and 2.9 % (W = 1) of the positions, and the KL to the base is higher (0.102 against 0.076;
  INT8 reference 0.0057, line 13 0.093). Under strict verification a changed argmax changes the output, so this is
  the accuracy risk.
- Most of the change comes in the first 2,500 steps (W = 3 drafter match 31.7 % at step 2,500).
- These are teacher-forced numbers on rollout text. Acceptance, speed and accuracy need the 3090 eval (12.4).

Token count (user asked 28 Nov "lora finetune on 44m tokens which we got from dspark rollout"): the rollout has
44.50 M tokens = 35.32 M output + 9.18 M prompt (40,000 train rows). The loss used 25.09 M output tokens (34,706 rows).
Not trained: the 4,769 rows cut at 2,048 (9.8 M output tokens; most do not finish or loop), 148 loop rows and the
377 held-out rows. Prompt tokens are context only (no loss). Line 13 used the same filter on its 44.8 M tokens.

### 12.4 3090 eval with the DSpark drafter (28 Nov 2026, IST; in preparation)

User (28 Nov): "queue the 3090 eval after both runs finish". Both runs had finished (10:44 IST). The line-13 3090
harness (results/d5g8k0-3090) runs only the DFlash drafter; these targets learned DSpark drafter tokens, so the eval
uses the official DSpark drafter (models/dspark_qwen3_4b_block7) with the strict (lossless) rule.
Plan: --drafter-kind dspark in vd_v1_fullset.py and a dspark spec-arm kind in ov_b2_speed.py (code by a subagent,
CPU tests and a GPU smoke). Full sets (2,240 prompts): dspark-base-strict, dspark-w3-strict, dspark-w1-strict.
Speed (exclusive, 3 passes): process A ar, strict (DFlash), dspark-base, dspark-w3; process B strict, dspark-base,
dspark-w1 (three targets do not fit in 24 GiB). Files: results/dspark-g4-3090.

Code (subagent, checked here): vd_v1_fullset.py --drafter-kind dspark (load_dspark_models: target + merged LoRA, then
the DSpark drafter with that target's embedding and lm_head; decoder dspark_generate, verify block 8;
the dflash path and manifests unchanged, byte-identical on 4 argument sets) and --identity-max-mismatches;
ov_b2_speed.py spec arms with "drafter_kind": "dspark"; scripts/dspark_eval_3090_report.py,
scripts/dspark_near_tie_check.py; tests/test_dspark_eval_3090.py (12). Full suite 638 passed, 1 skipped.

GPU smoke (15:05-15:28 IST, 1 pass, 8-10 prompts, not a result):
- Adapter merge checks OK (W3 and W1: 7,340,032 LoRA parameters, only layers 34-35 change).
- dspark-base outputs vs the 28 Oct DFlash strict records: only 1 of 8 identical. All 7 differences are near-ties
  (float32 check on CPU: the two tokens are the target's best two, 0.03 to 0.45 logit apart at logits 32-43; one BF16
  step there is 0.25). Cause: BF16 rounding with another verify width (8 against 16); after the first different
  token the text goes another way. The 13 Nov 2240/2240 identity used width 16 for both. Thus the identity limit is
  set to 8 (SMOKE_IDENTITY_MAX=8); the near-tie check stays a hard stop (exit 4 if a difference is not a near-tie).
  Consequence: compare the adapters only with dspark-base (same decoder, same width), not with the DFlash records.
- Tokens per round (8 prompts): dspark-base 5.85, W3 5.68, W1 5.85 (DFlash strict 6.47). Throughput (speed smoke):
  DSpark about x0.85 of DFlash strict on the 3090 (163 vs 191 tok/s).
- Memory: full-set process 10.65 GiB; speed process A 20.6 GiB; SHARDS=1 chosen (SHARDS=2 leaves only 1-2 GiB).

LAUNCHED 28 Nov 15:35 IST (user: "queue the 3090 eval after both runs finish"; both had finished):
`SHARDS=1 GATE_HOURS=24 SMOKE_IDENTITY_MAX=8 setsid nohup bash results/dspark-g4-3090/wait-then-chain.sh`
(log results/dspark-g4-3090/logs/chain.log, chain.out). Steps: wait 10 min for free memory, smoke, full sets
(dspark-base, W3, W1; about 1.5 h each), exclusive gate, speed A (about 2.5 h), speed B (about 1.9 h), post step
(report.md, summary.json). Estimate 9-9.5 h, end about 29 Nov 01:00 IST.

**Result (chain end 29 Nov 00:25 IST, failed 0; results/dspark-g4-3090/report.md).** Smoke OK 15:49 IST; full sets
15:50-20:29 IST; speed A 20:32-22:46 IST, speed B 22:48-00:24 IST (0 contaminated calls, 160/160 clean prompts).
Numbers checked here from the raw records (accuracy counts, tokens per round, lengths, identical outputs).

| Pair (strict, DSpark drafter) | Accuracy (points) | Tokens per round, all | Tokens per round, length matched | Output length | Throughput (speed set) | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| W3 / base | -2.05 [-3.26, -0.89], p 0.0008 | x1.000 [0.995, 1.006] | x0.981 | x1.054 | x1.039 [1.006, 1.076] | x0.978 |
| W1 / base | -1.43 [-2.50, -0.36], p 0.013 | x1.015 [1.010, 1.020] | x0.999 | x1.020 | x1.054 [1.027, 1.084] | x1.003 |
| W3 / W1 | -0.62 [-1.70, +0.45], p 0.28 | x0.986 [0.981, 0.991] | x0.979 | x1.033 | x0.986 (indirect) | - |

Accuracy: base 85.67 % (1919/2240), W3 83.62 % (1873), W1 84.24 % (1887). W3 math500 -5.0 points (p 0.0013); W1
humaneval -6.1 points (p 0.041). Cap hits base 57, W3 98, W1 71. Identical outputs vs base: W3 4, W1 38.
Base with DSpark vs the 28 Oct DFlash strict records: identical 975/2240 (near-tie divergence, 12.4 smoke), accuracy
+0.49 (p 0.2), tokens per round x0.914, throughput x0.972 (p 0.21, n.s.).

Verdict: **FAIL.** Neither target accepts more DSpark drafts in a real way: the small W1 gain (x1.015) is gone on
length-matched prompts (x0.999); W3 gives x1.000 (length matched x0.981). The higher speed-set throughput comes with
longer outputs; the wall time does not go down (x0.978, x1.003). Both targets lose accuracy (-2.05 and -1.43 points).
The extra weight (W3) is worse than plain SFT (W1): fewer tokens per round (x0.986) and longer answers.
Why (from 12.3): the target learns the drafter tokens (W3 35 % match in the teacher-forced eval), but it also changes
its own greedy choice at 4.2 points of the other positions (99.6 % to 95.4 %), where the drafter agreed with it
before; in strict decoding the gains and the losses cancel. Same pattern as line 13 (DFlash: x1.035 tokens per round,
-1.34 points).
Gain and loss balance (added 29 Nov 2026, IST; from the final teacher-forced eval in the two training records:
64 held-out rows, 47,603 tokens, 5,301 = 11.1 % drafter-only). Gain = drafter-only share x (match - base match);
loss = other share x (base match - match), both as a share of all tokens:

| Target | Match at drafter-only positions | Match at other positions | Gain | Loss | Net | Measured tokens per round |
|---|---:|---:|---:|---:|---:|---:|
| base | 1.7 % | 99.6 % | - | - | - | 6.190 |
| W1 | 26.6 % | 97.1 % | +2.8 % | -2.2 % | +0.6 % | x1.015 (length matched x0.999) |
| W3 | 35.0 % | 95.4 % | +3.7 % | -3.7 % | 0.0 % | x1.000 (length matched x0.981) |

The extra weight moves along the same line: W3 learns 8.4 points more drafter tokens but breaks 1.7 points more own
tokens. This is a first-order count; in strict decoding a new miss also cuts the rest of the block.
Ceiling (gap sweep, section 11, same DSpark drafter): if the target agreed with every gap-4 drafter token, the strict
decode would equal the S4 arm: 5.60 against 3.93 tokens per round on the 128 train prompts (x1.43), 6.19 against
4.66 on all 326 rows (x1.33). Thus the data holds a large gain; the LoRA gets about one third of the drafter tokens and
pays for them with the same number of lost own tokens. Not tested: the gap-4 rule as the verifier at decode time with
DSpark on the 3090 eval sets (no training, thus no drift at the other positions).
The best result stays AUF drafter + delta-4 (x1.163 speed vs strict, -0.22 points).

Against the DFlash strict baseline (28 Oct records, paired McNemar from dspark-g4-fullset-correctness.json "main";
speed from the same process as strict): W3 accuracy -1.56 points [-2.68, -0.45], p 0.0087, throughput x1.011
[0.948, 1.076], wall time x1.025; W1 -0.94 points [-2.01, +0.13], p 0.10, throughput x1.025 [0.969, 1.082], wall
time x1.051; DSpark base +0.49 (p 0.2), x0.972, wall x1.048. Tokens per round vs DFlash strict: base x0.914,
W3 x0.914, W1 x0.927 (DSpark verifies at most 8 tokens per round, DFlash 16).

### 12.1 Weighted-loss trainer (code, 26 Nov 2026 03:35-03:50 IST; NOT RUN)

User: "Yes, write it". Code by a subagent, checked here. Base: scripts/d5_target_stream_sft.py (line-13 recipe:
preset sld_narrow64_lora = LoRA r64 in layers 34-35, AdamW 1e-4, 2 epochs, 8 rows per step, streaming from shards).
Without the new options the old code path runs unchanged (the 17 old tests pass).
- `--drafter-weight W`: loss per step = sum(w * CE) / sum(w) over all response tokens; w = W at drafter-only
  tokens, else 1. W = 1 gives the plain loss and gradients bit for bit (test). W = 3 matches a hand computation.
- Drafter-only positions from the rollout record: output index = start + 1 + t - prompt length (start = position of
  block slot 0; admission t = draft in slot t + 1); positions at or after the end of the output are dropped.
  Proof: on a tiny model pair, the positions from the record equal dspark_generate stats.drafter_only_positions
  exactly (3 rules x 2 seeds x 6 stop variants). Real data: the count equals admission.admissions in every checked
  row (4 smoke + 247 full-run rows); 27 positions after the end of the output were dropped.
- Eval adds the argmax match at drafter-only positions and at the other positions, base and adapted model (shows if
  the target moves toward the drafter). Check at step 0: match at drafter-only positions near 0 for the base model.
- `--drop-loops` (32-gram rule of dflash_free_budget.is_loop) with `--drop-cut` (rows cut at 2,048 left out).
- Runner results/dspark-g4-sft/run-friday.sh (+ README.md): data dspark-g4-p30 shards, DRAFTER_WEIGHT default 3,
  out models/target-drift/dspark-g4-sft/w3, logs logs/dspark-g4-sft; needs 16 GiB free GPU memory (not while the
  rollout runs). The plain control is the same runner with DRAFTER_WEIGHT=1 and another RUN_NAME, OUT and LOG_DIR.
- Tests: tests/test_d5_target_stream_sft.py 27 pass (10 new); full suite 626 passed, 1 skipped.
- Dry run (03:47 IST, first 378 rows of the live run): 335 trainable rows (37 cut, 1 loop, 5 held out),
  235,851 response tokens, 24,566 drafter-only (10.4 %).
- Time (from line 13: 34,106 rows, 8,527 steps, about 12.5 h on friday): about 12-13 h per training run.
Not decided: weight value (3 is the default of the code), a plain W = 1 control, and where to train.

## 13. DSpark with a relaxed rule at decode time on the 3090 (prepared 29 Nov 2026, IST; launched 23:10 IST)

User (29 Nov): "Prepare it" (the offer: a 3090 eval of DSpark with the gap-4 rule at decode time, no training).

Why: section 12.4 shows that the gap-4 drafter tokens hold a large gain (S4 against L0: x1.43 tokens per round on
the train prompts), but a target LoRA gets only about one third of these tokens and loses the same share of its own
tokens. The relaxed rule at decode time takes the drafter tokens directly and does not change the target anywhere
else. Not tested before on the eval sets: the gap sweep used rollout prompts (44 % chat, where the drafter-only share
is highest); math and code have lower shares (6.1 % and 8.3 % in the gap-4 run). DSpark with the strict rule is
x0.914 tokens per round of DFlash strict (verify width 8 against 16), thus the relaxed rule must first close that gap.

Arms (base target Qwen3-4B, no adapter):

| Label | Drafter | Rule | Status |
|---|---|---|---|
| dspark-g4 | DSpark (official, block 8) | sweep-g4-p30 (gap 4, no per-block limit, k_min 0, budget 30 %, loop guard 8) | new full set + speed |
| dspark-d4 | DSpark | delta-4-k1-m2-ledger (gap 4, 2 per round, k_min 1, ledger 2.8 %) | new full set + speed |
| dspark-base-strict | DSpark | strict | full set reused (29 Nov); speed again |
| strict | DFlash | strict | full set reused (28 Oct); speed again |
| delta-4 | DFlash | delta-4-k1-m2-ledger | full set reused (28 Oct); speed again |
| auf-delta4 | AUF drafter | delta-4-k1-m2-ledger | full set reused (13 Nov); speed again (the bar: x1.163, -0.22 pt) |

All six speed arms run in one process (one target), so all speed ratios are direct. dspark-g4 is the rule that made
the training data; dspark-d4 uses the same rule as the current best stack, so dspark-d4 against delta-4 shows the
drafter effect under the same rule.

Decision rule (fixed before the run), PASS for an arm when all three are true:
- (a) speed against auf-delta4: throughput CI lower end above x1.00 AND wall time below x1.00 (not from longer
  answers);
- (b) accuracy against DFlash strict: -1.0 point or better, CI lower end -2.0 points or better;
- (c) no set below -3.0 points against DFlash strict.

Files: results/dspark-relax-3090/ (README, spec.json, chain, wait-then-chain, post step), report script
scripts/dspark_relax_3090_report.py, tests tests/test_dspark_relax_3090.py (written by a subagent; check below).
Note on (c): the bar itself does not meet (c): auf-delta4 has humaneval -4.88 points (132/164 against 140/164,
13 Nov). The report prints this as a reference line under the verdict; the rule stays as written.

Checks (29 Nov 2026 ~22:00 IST, main thread): no change to tracked code (only new files, plus the reference line in
the new report script); bash -n of the three scripts OK; DRY_RUN=1 of the chain exit 0 (full set 4,480 calls with
the rule sweep-g4-p30 incl. loop_guard 8 for dspark-g4 and delta-4-k1-m2-ledger for dspark-d4; speed 3,456 timed
calls, 6 arms, 3 passes); new tests 13 pass; full suite 651 passed, 1 skipped. CPU mock of the post step on old
records (W3/W1 strict as stand-ins, 13 Nov stack speed run): check, grade and report run end to end; the auf-delta4
lines give the 13 Nov numbers again (x1.163 [1.126, 1.200], -0.22 points).
Time (from the old 3090 logs): smoke 5-8 min; full sets, both arms in one process, about 2.8-3.2 h (28 Nov DSpark
arms 1.5-1.6 h each); speed about 3.0-3.1 h (57-61 min per pass for 6 arms); post about 2 min. Total about
6.1-6.6 h with SHARDS=1, plus any wait for a quiet GPU. Speed GPU memory not measured; estimate about 11 GiB.
Launch: results/dspark-relax-3090/README.md, "Launch". Status: prepared, NOT RUN (waits for the user's yes).
Launch: user "Launch now" (29 Nov). Started 29 Nov 2026 23:10:55 IST: SHARDS=1 GATE_HOURS=24, detached
wait-then-chain.sh (10 checks of free memory, then the chain). GPU idle at launch (only the stale context).
Logs: results/dspark-relax-3090/logs/chain.log.
- Wait end 23:19:50 IST (free 23,260 MiB). Preflight OK. Smoke 23:20-23:26 IST OK: admissions dspark-g4 5.03 % of
  2,786 output tokens (8 prompts; rollout prompts had 9.9 %), dspark-d4 2.50 % (ledger at its limit, 0 records
  above it); speed smoke 72/72 calls, contaminated 0, peak 10.78 GiB. Full sets started 23:26:14 IST.
  Estimate: full sets end about 30 Nov 02:15-02:40 IST, speed end about 05:15-05:45 IST.

### 13.1 Result (30 Nov 2026, IST)

Chain: full sets 29 Nov 23:26 to 30 Nov 02:05 IST (2.65 h, both arms 2,240 lines); speed 02:08 to 04:56 IST (2.80 h,
3,456/3,456 calls, 0 contaminated, FINAL); post 04:57 IST; chain end failed=0. Report results/dspark-relax-3090/report.md.
Numbers checked here from the raw records (speed records.jsonl: tokens / median wall per prompt; grade files: pass
counts). The bar auf-delta4 gives x1.163 [1.126, 1.200] against strict again in this process.

| Arm | Accuracy (full sets) | vs DFlash strict | Speed vs strict (all 160) | Speed vs auf-delta4 (all 160) | vs auf-delta4, 4 graded sets (128) | vs auf-delta4, MT-Bench (32) |
|---|---:|---:|---:|---:|---:|---:|
| strict (DFlash) | 85.18 % (1908) | - | x1.000 | x0.860 | - | - |
| auf-delta4 (bar) | 84.96 % (1903) | -0.22 pt | x1.163 | x1.000 | x1.000 | x1.000 |
| dspark-g4 | 85.27 % (1910) | +0.09 pt [-1.03, +1.25] | **x1.236** [1.152, 1.320], wall x0.792 | x1.063 [0.991, 1.135], wall x0.928 | x0.867 (wall x1.142) | **x1.387** (wall x0.705) |
| dspark-d4 | 85.18 % (1908) | +0.00 pt [-1.07, +1.12] | x1.063 [1.012, 1.115] | x0.914 [0.869, 0.959] | x0.798 | x1.062 |

Verdict (pre-registered rule): **FAIL for both arms**, on (a) only. dspark-g4: throughput lower end x0.991 (must be
above x1.00); its accuracy parts (b) and (c) pass (no set below -0.23 pt; humaneval 140/164 = strict). dspark-d4: slower
than the bar (x0.914).

Findings:
- dspark-g4 is the fastest arm so far on the full speed set (x1.236 against DFlash strict, the bar x1.163), with no
  accuracy loss on the graded sets. But the whole gain comes from MT-Bench (chat): x1.387 against auf-delta4 there.
  On the four graded sets it is slower than the bar (x0.867; math500 x0.797, humaneval x0.860) and only x1.031 against
  strict. The chat share of gap-4 admissions is the highest (rollouts: chat 11.7 %), and DSpark verifies at most 8 tokens
  per round, which limits the long predictable runs of math and code (DFlash verifies 16).
- MT-Bench answers have no grade. The gap sweep blind grade (section 11.1) showed lower grades for gap 4 on open
  answers (3.17 against 3.67, 12 prompts, not certain). Thus the chat gain is not checked for quality.
- dspark-d4 against DFlash delta-4 (same rule): x0.970 (p 0.24, n.s.); DSpark is not a better drafter than DFlash
  under the same rule. The gap-4 rule against delta-4, same DSpark drafter: x1.162 throughput.
- Admitted mismatches per output token (full sets): dspark-g4 4.83 %, dspark-d4 2.16 %, auf-delta4 2.27 %.
- The best result for math and code stays AUF drafter + delta-4 (x1.163, -0.22 pt).
