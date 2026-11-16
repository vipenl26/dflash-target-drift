# Agent C notes: drafter relaxed line (Q3), overnight 2026-10-29

Written by agent C, 2026-10-28 22:00 UTC / 2026-10-29 03:30 IST. Updated at the end of this file.

## 1. What this line does

Q3 asks: does a drafter that is trained for the relaxed rule delta-4-k1-m2-ledger
increase acceptance under that rule? Two arms use the drafter-auf recipe:
co-align-v1 stage-1 data (8,374 sequences), seed 17, LR 1e-4, 6,280 steps,
LoRA r64 on all projections plus `fc`, start from the pinned drafter.

- R1-relaxcut: the AUF support stops at the first mismatch that the rule cannot
  admit. Labels stay the target tokens.
- R2-relaxset: R1 plus a set loss at each admitted mismatch.

## 2. Trainer options (scripts/train_drafter.py)

All options are off by default. Without them, the trainer is the same as before.

| Option | Meaning |
|---|---|
| `--auf-cut relaxed` | Relaxed cut. Needs `--support auf`. |
| `--relax-gap 4.0` | A mismatch is admissible when the target gap of the drafter's argmax is at most this value (nats). |
| `--relax-max-admit 2` | Admissions per block (m). The third mismatch stops the support. |
| `--relax-k-min 1` | The position after an admitted mismatch must match (omega >= k_min). |
| `--relax-set-loss-weight W` | Set loss weight at admitted mismatches (0 = off). |
| `--experiment-id ID` | Output folder name. The overnight runs use `overnight-1029`. |
| `--eval-interval N` | Evaluation and checkpoint interval (smoke runs only). |

How the cut works:

1. The target forward that gives the drafter features also gives the target
   log-probabilities (target `lm_head` on the last hidden state, no gradient).
2. For each block position: match = (drafter argmax = label). Gap = target top-1
   log-probability minus the target log-probability of the drafter argmax.
3. `relaxed_walk` applies the walk of `admission.walk_block` (no judge, no
   ledger). The support is every position up to and including the first
   mismatch that the rule cannot admit.
4. Loss = (label CE over the support + W x set loss over the admitted positions)
   / support size. Set loss = -log (drafter probability mass on the tokens
   within 4 nats of the target top-1).

Simplifications (against the real decoder):

- Teacher forcing: the target is conditioned on the label prefix. In decoding,
  after an admission, the target is conditioned on the admitted draft token.
- The per-request ledger (2.8 admissions per 100 tokens + 2) is not modelled.
- k_min is applied as written in the rule.

## 3. Files

| File | Purpose |
|---|---|
| `scripts/train_drafter.py` | New options above. Functions `relaxed_walk`, `target_block_logp`, `set_nll`, `relaxed_auf_block_loss`. |
| `scripts/ov_d_support_stats.py` | AUF support against relaxed support on the same training blocks (no training). |
| `scripts/ov_d_summary.py` | Gate G-R: decisions/G-R-<arm>.json. |
| `scripts/ov_d_tools.py` | `complete`, `to-grade`, `smoke-check` for the queue steps. |
| `scripts/ov_d_lib.sh`, `scripts/ov_d_train_step.sh` | Shared bash of queue steps 40-45. |
| `tests/test_ov_d_relaxed.py` | CPU tests (walk = `admission.walk_block` on random blocks, loss by hand, target alignment, summary helpers). |
| `$O/agent-C/ref/grades-delta-4-k1-m2-ledger.json` | Copy of the local grades of the pinned delta-4 full set (code grades for the accuracy criterion). |

## 4. Queue steps (praj $O/queue, local mirror results/overnight-1029/queue)

Each step sources `scripts/ov_d_lib.sh`. Every GPU process goes through
`$R/run703-locked.sh` (or one `flock $O/gpu.lock` group for the full-set shards).
Exit 0 = OK, 3 = SKIP (input missing), other = FAIL.

| Step | Timeout | Expected | What it does |
|---|---:|---|---|
| 40-ov-d-smoke | 45 min | about 5 min GPU | CPU tests; 10 trainer steps of R1 and R2; support statistics; harness smoke with drafter-auf (strict + delta-4, 8 prompts) and with the R1 smoke checkpoint |
| 41-ov-d-train-R1-relaxcut | 100 min | about 30 min GPU | Train R1. Reuses a complete checkpoint-006280. Checks the recipe (6,280 steps, 8,374 sequences, seed 17, LR 1e-4). |
| 42-ov-d-train-R2-relaxset | 100 min | about 30 min GPU | Train R2 (set-loss weight 1.0). Same checks. |
| 43-ov-d-fullset-delta4 | 240 min | 60 to 110 min GPU | Support statistics of the trained drafters, then full sets under delta-4: auf-delta4, R1-relaxcut-delta4, R2-relaxset-delta4 (2 shards each, 6 processes at the same time). Writes to-grade/<arm>.jsonl. |
| 44-ov-d-fullset-strict | 240 min | 50 to 100 min GPU | Full sets under strict: auf-strict (reused when complete), R1-relaxcut-strict, R2-relaxset-strict. |
| 45-ov-d-summary-G-R | 30 min | about 2 min CPU | decisions/G-R-R1-relaxcut.json, decisions/G-R-R2-relaxset.json, agent-C/ov_d-summary.json. If code grades are missing, a background job (CPU, no GPU) waits at most 60 min and writes the decisions again. The queue does not wait. |

Bridge format of `to-grade/<arm>.jsonl` (the same keys as `ov_t_data.py submit`):
`key` = `<arm>|<set>|<index>`, `grader` = `humaneval` or `mbpp`, `row` = the pinned HF row,
`text` = the decoded output (cut at the first stop id). Extra keys: dataset, index, arm, rule,
input_hash, complete. The summary reads `graded/<arm>.jsonl` lines with `key` and `passed`.
A local check graded 43 of the pinned delta-4 code outputs from this format with
`code_grading`: 43 of 43 agree with the pinned grades.

Gate G-R as the summary applies it (plan section 4, not changed):

- rounds ratio (arm-delta4 / auf-delta4) <= 0.97 and upper 95 % bound < 1.00;
- accuracy: pooled difference against the pinned delta-4 full set >= -1.0 point (an improvement does
  not fail; the record also gives |difference| <= 1.0 point). Math only when code grades are missing
  (verdict PASS-MATH-ONLY, code pending);
- strict tokens per round (arm-strict / auf-strict) >= 0.98.

A check of the summary on the old vd-v1 full sets (delta-4 against strict) gives the published values:
rounds x0.866 [0.854, 0.878], tokens per round x1.128, accuracy -0.4 points [-1.6, +0.7].

## 5. Smoke results (praj, 2026-10-28 21:41 to 22:04 UTC / 2026-10-29 03:11 to 03:34 IST)

All by hand through the GPU lock. Step 40 exit 0. Steps 41 to 45 in smoke mode
(`OV_D_SMOKE=1`: 10 steps, 1 prompt per set, outputs in $O/smoke-C) exit 0.

Relaxed cut against plain AUF cut, same blocks (1,974 training blocks from 255 sequences):

| Drafter | AUF support / block | Relaxed support / block | Ratio | Admitted / block | Blocks with a longer support |
|---|---:|---:|---:|---:|---:|
| pinned | 7.35 | 7.74 | x1.052 | 0.107 | 10.3 % |
| drafter-auf | 7.95 | 8.32 | x1.046 | 0.100 | 9.7 % |

The relaxed cut changes the supervision of about 10 % of the blocks and adds
about 0.4 positions per block. Thus R1 is a small change to drafter-auf.

Harness smoke, drafter-auf, 8 prompts (2 per set):

- strict outputs equal the pinned strict full set: 8 of 8;
- strict outputs equal the earlier praj drafter-auf output (first 512 tokens): 1 of 1 (mbpp 1;
  the other 7 prompts are not in the 32-prompt sets);
- strict rounds: 465 (pinned drafter: 494);
- delta-4: 403 rounds, 79 admissions.

The R1 smoke checkpoint loads and decodes in the harness (1 prompt per set).

## 6. Not done

- No full training and no full set ran by hand (they are the queue steps).
- No 5 x 32 official-evaluator screen is queued. The in-training evaluation (every 500 steps)
  and the strict full sets give the same signal.
- The runner was not running at 22:04 UTC / 03:34 IST. The steps wait in the queue.
