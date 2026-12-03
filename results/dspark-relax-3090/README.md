# dspark-relax-3090: the DSpark drafter with a relaxed accept rule on the RTX 3090

Status: **DONE 2026-11-30 04:57 IST, failed 0; verdict FAIL for both arms on (a) (see report.md and plan doc 13.1). LAUNCHED 2026-11-29 23:10:55 IST (user "Launch now"); prepared; start only after the user approves.**
Written 2026-11-29 (IST). Templates: `results/dspark-g4-3090/` (28 Nov, DSpark strict) and `results/stack-3090/`
(13 Nov, the AUF arm). Plan: `docs/dspark-ladder-plan-2026-11-24.md` section 13.

## Question

Use the official DSpark drafter (`models/dspark_qwen3_4b_block7`, verify block 8) with a RELAXED accept rule at decode
time, on the BASE target Qwen3-4B (no adapter). Is it faster than the current best stack "AUF drafter + delta-4 rule"
(auf-delta4: x1.163 speed against DFlash strict, -0.22 points; `results/stack-3090/final-report.md`)? Is its accuracy
not more than 1.0 point below DFlash strict?

## Why

`docs/dspark-ladder-plan-2026-11-24.md` section 12.4: if the target agreed with every gap-4 drafter token, strict
decoding would equal the S4 arm of the gap sweep: 5.60 against 3.93 tokens per round on the 128 train prompts
(S4 against L0, x1.43). The target LoRA (dspark-g4-sft) got only about one third of these drafter tokens, and it lost
the same share of its own tokens (W3: tokens per round x1.000, -2.05 points). The relaxed rule at decode time takes
the drafter tokens directly and does not change the target anywhere else. This was not tested on the eval sets before.
Two limits: the gap sweep used rollout prompts (many chat prompts); math and code have lower drafter-only shares. And
DSpark with the strict rule gives x0.914 tokens per round of DFlash strict (verify width 8 against 16), so the relaxed
rule must first close that gap.

## Arms

All arms use the base target Qwen3-4B (BF16, sdpa, cap 2048, greedy).

| Label (full set) | Speed name | Drafter | Rule | Full set | Speed |
|---|---|---|---|---|---|
| dspark-g4 | dspark-g4 | DSpark (official, block 8) | `sweep-g4-p30`: gap 4 nats, per_block 16, k_min 0, budget 30 %, loop guard 8 (the rule of the DSpark gap-4 rollouts) | NEW: `results/dspark-relax-3090-fullset/dspark-g4` | yes |
| dspark-d4 | dspark-d4 | DSpark | `delta-4-k1-m2-ledger`: gap 4 nats, 2 per block, k_min 1, ledger 2.8 % (the rule of the best stack) | NEW: `results/dspark-relax-3090-fullset/dspark-d4` | yes |
| dspark-base-strict | dspark-base | DSpark | strict | reused: `results/dspark-g4-3090-fullset` (28 Nov) | yes |
| strict | strict | DFlash (pinned) | strict | reused: `results/vd-v1-3090-fullset` (28 Oct) | yes |
| delta-4-k1-m2-ledger | delta-4 | DFlash (pinned) | delta-4-k1-m2-ledger | reused: `results/vd-v1-3090-fullset` (28 Oct) | yes |
| auf-delta4 | auf-delta4 | AUF (`co-align-v1/drafter-auf/checkpoint-006280`) | delta-4-k1-m2-ledger | reused: `results/stack-3090-fullset` (13 Nov) | yes |

- New full sets: 2240 prompts (gsm8k 1319, math500 500, humaneval 164, mbpp 257). ONE process runs both new arms
  (prompt-major, so the arms are paired; same target): `scripts/vd_v1_fullset.py --drafter-kind dspark --arms
  sweep-g4-p30 delta-4-k1-m2-ledger --arm-labels dspark-g4 dspark-d4`.
- Speed: official 5 sets x 32 prompts (with MT-Bench), 3 passes, cap 2048, no ar, exclusive gate and watcher. ONE
  process for all six arms (`spec.json` holds the four spec arms), so all speed ratios are direct.
- Code check (29 Nov, no code change was necessary):
  - `vd_v1_fullset.py` accepts two relaxed arms with `--drafter-kind dspark` in one process.
    `AdmissionConfig.from_file` reads every key of the rule file, `loop_guard` included. `make_hooks` gives each label
    its own `AdmissionHook(rule)`. `run_loop` calls `dspark_generate` with block 8 and that hook. The CPU dry run
    shows `dspark-g4 ... loop_guard 8` and `dspark-d4 ... loop_guard 0`. `tests/test_dspark_relax_3090.py` runs both
    labels on a tiny model pair.
  - `ov_b2_speed.py` loads the pinned target ONCE (`vd_v1_speed.main` -> `F.load_models()`). The AUF arm changes only
    the drafter, so the pinned target serves it (`models_for`). The DSpark arms have no adapter, so `target_for` gives
    them the pinned target, and the three DSpark arms share one DSpark drafter (key = target, directory). Thus the
    process holds one target, the DFlash, AUF and DSpark drafters (on 28 Nov two targets fit; three did not). A test
    checks this with mocks: no second target, one DSpark drafter, the AUF drafter once.
- Speed schedule: 6 arms in 3 passes. Each prompt has each arm in 3 of the 6 positions (counts differ by at most 1;
  all 30 ordered arm pairs occur 80 times). Full position balance needs 6 passes (the 13 Nov run had the same limit).

## Decision rule (pre-registered; written before the run)

For each new arm (dspark-g4, dspark-d4):

**PASS** when all three hold:
- (a) Speed against auf-delta4 (same process): the lower end of the 95 % throughput interval is **above x1.00**, AND
  the wall-time ratio is **below x1.00**.
- (b) Accuracy against DFlash strict (paired, 2240 prompts): the change is **-1.0 points or more**, AND the lower end
  of its 95 % interval is **-2.0 points or more**.
- (c) No set is **below -3.0 points** against DFlash strict.

Note on (c) (added 29 Nov, IST): the bar itself does not meet (c). The 13 Nov stack run has humaneval -4.88 points
(auf-delta4 132/164 against strict 140/164; one HumanEval prompt = 0.61 points). The report prints this as a
reference line under the verdict (`bar_reference_lines`); it is not a verdict and does not change the rule.

Else **FAIL**, with the reason. NO VERDICT only when a number is missing and no part has failed. The report
(`scripts/dspark_relax_3090_report.py`, constant `DECISION_RULE`) applies this rule as written here.

Note (BF16 near-ties): DSpark and DFlash verify different widths (8 against 16), thus the BF16 rounding differs and
the greedy outputs can go another way at a near-tie of the two best target tokens. dspark-base-strict and DFlash
strict give identical outputs on only 975 of 2240 prompts (accuracy +0.49 points, p 0.2). Thus accuracy pairs across
drafters are paired by prompt, not by token.

## What the chain does (`chain-dspark-relax-3090.sh`)

0. Preflight: python, `spec.json`, the rule configs, the DSpark and AUF files, the MT-Bench reference files, and the
   four reused full-set arms with 2240 lines each. Exit 1 if one is missing.
1. Smoke (skipped on a resume when `logs/smoke.ok` exists; `FORCE_SMOKE=1` runs it again):
   - full-set smoke: dspark-g4 and dspark-d4 in one process, 2 prompts per set -> `results/dspark-relax-3090-fullset-smoke`;
   - admission check (`scripts/dspark_relax_3090_report.py smoke`, CPU). The chain log gets the admission share per
     arm. Stop (exit 4) when dspark-g4 has no admission, or when a record has more admissions than its ledger allows
     (dspark-d4: floor(0.028 x committed tokens + 2));
   - speed smoke: 2 prompts per set, 1 pass, all 6 arms, exclusive gate -> `results/dspark-relax-3090-speed-smoke`.
     The chain log gets the peak memory. Stop (exit 6) first if less than SPEED_MIB (default 14000) MiB is free.
   - `ONLY_SMOKE=1` stops after this step.
2. Full sets: one process with both arms, SHARDS processes (1 or 2). Stop (exit 6) if less than SHARDS x 11000 MiB is
   free. Skipped when both labels hold 2240 lines.
3. Gate: 3 quiet polls (no foreign GPU compute process, utilization <= 5 %, load <= 16), up to GATE_HOURS.
4. Speed main: 3 passes, cap 2048, its own exclusive gate and watcher. Skipped when its summary.json says complete.
5. Post step, CPU only: `post-dspark-relax-3090.sh` (check, grade, report). The chain log gets the two verdict lines.
   A post failure does not make the GPU part fail.

The chain sets `SPEED_IGNORE_STALE_PIDS=3331875` (the stale nameless GPU context, 638 MiB; still listed on 29 Nov).
Exit codes: 0 done, 1 bad setting / input missing / another chain runs, 3 gate did not open, 4 smoke admission check
failed, 6 not sufficient free GPU memory, other codes from a failed step (see its log).

`DRY_RUN=1 bash results/dspark-relax-3090/chain-dspark-relax-3090.sh` does the preflight and the CPU dry runs of the
full-set and speed commands (no model, no GPU; log `logs/dry-run.log`). Done 2026-11-29 21:34 IST: exit 0 (plan 2240
prompts x 2 arms = 4480 calls; speed 3456 timed calls, prompt selection equals the reference).

## Memory

- Full-set process (target + DSpark drafter): 10.65 GiB in nvidia-smi on 28 Nov (same models as here). SHARDS=1 is
  the safe default. SHARDS=2 needs about 2 x 10.65 + 0.87 = 22.2 GiB of 24 GiB; the margin at cap 2048 is small.
- Speed process (one target, DFlash, AUF and DSpark drafters): the 13 Nov process (target, DFlash and AUF drafters)
  had a peak of 9.68 GiB allocated. The DSpark drafter adds about 1.2 GiB (28 Nov: 8.70 GiB allocated after the load of
  target + DSpark; the target alone is 8.05 GB = 7.5 GiB). Estimate: about 11 GiB allocated, NOT measured. The speed
  smoke writes the measured peak into the chain log.

## Time estimate (from the old logs)

Basis:
- Full sets, DSpark, one arm per process, SHARDS=1 (`results/dspark-g4-3090/logs/chain.log`, 28 Nov):
  dspark-base-strict 1 h 34 min, dspark-w3-strict 1 h 36 min, dspark-w1-strict 1 h 30 min.
  Two arms in one process (`results/stack-3090/logs/chain.log`, 13 Nov, DFlash and AUF): auf-strict + auf-delta4 in
  2 h 20 min.
- Speed, decode minutes per arm per pass (sum of `wall_seconds` in the records):

| Arm | 13 Nov (`stack-3090-speed`) | 28 Nov A | 28 Nov B |
|---|---|---|---|
| strict | 10.0 | 10.1 | 10.4 |
| delta-4 | 9.3 | - | - |
| auf-delta4 | 8.5 | - | - |
| dspark-base | - | 10.6 | 10.9 |
| dspark-g4, dspark-d4 | no earlier number; assumed 9 to 11 each | | |

  Load, warm-up and gate before the timed calls: 2.3 min (28 Nov A, 4 arms) and 2.9 min (13 Nov, 6 arms).

| Step | Time |
|---|---|
| wait-then-chain (10 checks on an idle GPU) | about 10 min |
| 1. smoke (2 full-set smokes in one process, admission check, speed smoke with 72 calls) | about 5 to 8 min |
| 2. full sets, SHARDS=1, both arms in one process | about 2.8 to 3.2 h (the sum of two DSpark arms, 1.5 to 1.6 h each; the relaxed rules need fewer rounds, so the low end is possible) |
| 3. gate | about 1 min when the GPU is quiet |
| 4. speed main | about 3.0 to 3.1 h (per pass 10.2 + 9.3 + 8.5 + 10.8 + 2 x (9 to 11) = 57 to 61 min; 3 passes; plus 3 min load and warm-up) |
| 5. post (CPU) | about 1.5 min (the mock took 82 s) |
| Total | about 6.1 to 6.6 h with SHARDS=1, plus any wait for a free or quiet GPU |

The `ov_b2_speed.py --dry-run` estimate (1.05 to 2.15 h) uses the old praj A6000 rates; do not use it for the 3090.

## Launch (ONLY after the user approves)

One line (detached; waits about 10 min for free memory, then runs the chain):

```bash
cd /home/vipen/Documents/viplol/target-drift && mkdir -p results/dspark-relax-3090/logs && SHARDS=1 GATE_HOURS=24 setsid nohup bash results/dspark-relax-3090/wait-then-chain.sh > results/dspark-relax-3090/logs/chain.out 2>&1 < /dev/null &
```

Smoke only (about 5 to 8 min; a later full launch skips the smoke because of `logs/smoke.ok`):

```bash
cd /home/vipen/Documents/viplol/target-drift && mkdir -p results/dspark-relax-3090/logs && ONLY_SMOKE=1 GATE_HOURS=24 setsid nohup bash results/dspark-relax-3090/chain-dspark-relax-3090.sh > results/dspark-relax-3090/logs/chain.out 2>&1 < /dev/null &
```

## Watch

```bash
tail -f results/dspark-relax-3090/logs/chain.log         # one line per step, IST (admission shares, verdict lines)
tail -f results/dspark-relax-3090/logs/smoke.log         # full-set smoke and admission check
tail -f results/dspark-relax-3090/logs/fullset-shard0.log # full-set progress
tail -f results/dspark-relax-3090/logs/speed-main.log    # speed progress
tail -f results/dspark-relax-3090/logs/post.log          # post step
nvidia-smi
```

The chain log ends with `chain end failed=0 post_exit=0` when all is done.

## Stop

`wait-then-chain.sh` replaces itself with the chain (`exec`). Stop the shell scripts first, then the Python steps:

```bash
pkill -f 'dspark-relax-3090/wait-then-chain.sh'; pkill -f chain-dspark-relax-3090.sh
pkill -f 'scripts/vd_v1_fullset.py .*dspark-relax-3090'; pkill -f 'scripts/vd_v1_speed.py --gate-only'
pkill -f 'scripts/ov_b2_speed.py .*dspark-relax-3090'; pkill -f post-dspark-relax-3090.sh
```

Resume: start `wait-then-chain.sh` again with the same SHARDS. The smoke is skipped when `logs/smoke.ok` exists; the
full sets skip the lines that exist (and the step is skipped when both labels hold 2240 lines); the speed run skips
the calls that exist (and is skipped when its summary.json says complete); the post step skips grading when its
output is newer than its inputs.

## Post step (CPU only)

`post-dspark-relax-3090.sh` (log `logs/post.log`; run again by hand with
`bash results/dspark-relax-3090/post-dspark-relax-3090.sh`; FORCE=1 grades again):

1. `scripts/dspark_relax_3090_report.py check`: the six arms with 2240 prompts each and the same input hash per prompt;
   each manifest maps the label to its rule and holds that rule config (loop_guard included); DSpark labels: drafter
   kind, block 8, DSpark sha256, no override; auf-delta4: the AUF sha256; the new labels agree with dspark-base-strict
   and (block size excepted) with the 28 Oct DFlash manifest; no label is a smoke run.
2. `scripts/vd_v1_fullset_grade.py` on the six arms in one call. strict and delta-4 come from
   `results/vd-v1-3090-fullset`; the four other arms come through `grade-input/` (symbolic links), because the grader
   reads two run folders only. Output `dspark-relax-fullset-correctness.{md,json}` and per-record grades.
3. `scripts/dspark_relax_3090_report.py report` -> `report.md`, `report.json`, `summary.json`.

Mock on real old records (29 Nov, CPU, scratch folder; nothing written into results/): dspark-g4 and dspark-d4 were
copies of the 28 Nov W3 and W1 strict records (labels changed; manifests from `vd_v1_fullset.build_manifest` with the
real arguments). Check, grade and report ran end to end in 82 s. With the 13 Nov speed run as the stand-in, the report
gives auf-delta4 / strict x1.163 [1.126, 1.200], wall time x0.853, accuracy -0.22 points: the 13 Nov result again.

## What the report gives (number first)

- The verdict of each new arm under the decision rule, with each part (a), (b), (c) and the reason.
- Headline pairs: dspark-g4 / auf-delta4 and dspark-d4 / auf-delta4 (the main question), dspark-g4 / strict,
  dspark-d4 / strict, auf-delta4 / strict (must give about x1.163 and -0.22 points again), dspark-g4 / dspark-base-strict
  and dspark-d4 / dspark-base-strict (rule effect), dspark-d4 / delta-4 (drafter effect), dspark-g4 / dspark-d4.
  For each: speed (throughput, wall time, tokens per round; same process), paired accuracy (95 % bootstrap interval,
  exact McNemar p), tokens per round, rounds, output length, length-matched subset, identical outputs, loops and cap
  hits, drafter-only (admitted) token share.
- Per arm and set: accuracy, tokens per round, rounds, output length, cap hits, loops, drafter-only share.
- Per-set tables of each pair; throughput per set; speed outputs against the full-set outputs (determinism, every arm).
- Notes: dspark-base-strict / strict and delta-4 / strict; the smoke admission shares; the grader state.

## Files that the run writes

- `results/dspark-relax-3090-fullset-smoke/{dspark-g4,dspark-d4}/` and `results/dspark-relax-3090-fullset/{dspark-g4,dspark-d4}/`
  (`<set>.shard<K>of<N>.jsonl`, `manifest.json`).
- `results/dspark-relax-3090-speed-smoke/` and `results/dspark-relax-3090-speed/` (`records.jsonl`, `events.jsonl`,
  `schedule.json`, `manifest.json`, `summary.json`).
- `results/dspark-relax-3090/logs/`: `chain.log`, `chain.out`, `chain.lock`, `smoke.ok`, one log per step, `post.log`.
- `results/dspark-relax-3090/`: `grade-input/` (links), `dspark-relax-fullset-correctness.{md,json}` and
  `dspark-relax-fullset-correctness/grades-<arm>.json`, `report.md`, `report.json`, `summary.json`.

## Files of this preparation

- `spec.json`: the four spec arms (auf-delta4 copied from `results/stack-3090/spec.json`; dspark-base, dspark-g4,
  dspark-d4 with `"drafter_kind": "dspark"` and `"drafter": null` = the official checkpoint).
- `chain-dspark-relax-3090.sh`, `wait-then-chain.sh`, `post-dspark-relax-3090.sh`.
- `scripts/dspark_relax_3090_report.py` (smoke, check, report; imports `dspark_eval_3090_report.py` and
  `target_eval_3090_report.py` without changes) and `tests/test_dspark_relax_3090.py`.
