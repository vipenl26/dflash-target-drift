# stack-3090: final 3090 evaluation of the stack (AUF drafter + delta-4 rule)

Status: prepared, NOT RUN. Start it only after the user approves (the RTX 3090 on friday is shared).
Written 2026-11-13 09:30 UTC (15:00 IST).

## What the run does

The stack is the AUF drafter (co-align-v1 `drafter-auf/checkpoint-006280`, sha256 `ff7ca834...1495`) with the
delta-4 rule (`configs/vd-v1/delta-4-k1-m2-ledger.json`). This run gives the 3090 baseline of the stack: accuracy on
the full sets and speed over 3 passes. The drafter-rollouts pilot must beat it
(`docs/drafter-rollouts-v1-plan-2026-11-11.md`).

`chain-stack-3090.sh` has six steps. A failed GPU step stops the chain.

1. Full-set smoke: 2 prompts per set x 2 arms (16 calls), `results/stack-3090-fullset-smoke`.
2. Full sets: arms `auf-strict` (AUF drafter, strict rule) and `auf-delta4` (AUF drafter, delta-4 rule), 2240 prompts
   (gsm8k 1319, math500 500, humaneval 164, mbpp 257), cap 2048, one process for both arms (paired).
   The strict and delta-4 full sets are not run again: they come from `results/vd-v1-3090-fullset` (28 Oct, same GPU).
   This step does not need a quiet GPU. It stops (exit 6) if the free GPU memory is less than 11000 MiB per shard.
3. Gate: wait for 3 quiet polls in a row (no GPU compute process of ANY user, utilization <= 5 %, load <= 16),
   up to GATE_HOURS (24). Thus the speed part starts only when no other user has a process on the GPU.
4. Speed smoke: 2 prompts per set, 1 pass, all arms. hook-strict must give the same outputs as strict (else exit 4).
5. Speed main: arms ar (pass 0 only), strict, hook-strict, delta-4, auf-strict, auf-delta4; official 5 sets x 32
   prompts; 3 passes; exclusive gate and watcher (each timed call that overlaps another process is marked
   contaminated). One process, so all ratios are within one run.
6. Post step, CPU only: `post-stack-3090.sh` (see below). A failure here does not make the GPU part fail.

## Time estimate

- Full sets: about 2.5 to 3.5 h with SHARDS=1 (28 Oct 3090: strict 1.9 h + delta-4 1.7 h of call time over 2 shards).
- Speed: about 3.2 h (28 Oct: ar 39 min, each other arm about 9.5 min per pass; now 5 arms x 3 passes + ar).
- Smokes: about 15 min. Post step: about 3 min (CPU).
- Total: about 6 to 7 h, plus the wait for 12000 MiB free before the start, and the wait for a GPU with no other
  user's process before the speed part.

## Launch (ONLY after the user approves)

`wait-then-chain.sh` waits until the GPU has at least 12000 MiB free in 3 polls in a row (60 s apart, up to 24 h).
Then it starts the chain with `SHARDS=1 GATE_HOURS=24`. Start it detached:

```bash
cd /home/vipen/Documents/viplol/target-drift && mkdir -p results/stack-3090/logs && \
  setsid nohup bash results/stack-3090/wait-then-chain.sh > results/stack-3090/logs/chain.out 2>&1 < /dev/null &
```

## Watch

```bash
tail -f results/stack-3090/logs/chain.log        # one line per step, UTC and IST
tail -f results/stack-3090/logs/fullset-shard0.log  # full-set progress
tail -f results/stack-3090/logs/gate.log          # waiting for a quiet GPU
tail -f results/stack-3090/logs/speed-main.log    # speed progress
tail -f results/stack-3090/logs/post.log          # post step (grading, speed summary, report)
nvidia-smi
```

The chain log ends with `chain end failed=0 post_exit=0` when all is done. `failed=1` means a GPU step failed
(the exit code and the step log tell which). `post_exit` not 0 means only the CPU post step failed.

## Stop

`wait-then-chain.sh` replaces itself with the chain (`exec`), so the process name is `chain-stack-3090.sh` after the
wait. Stop the shell scripts first, then the Python steps:

```bash
pkill -f wait-then-chain.sh; pkill -f chain-stack-3090.sh
pkill -f 'scripts/vd_v1_fullset.py .*stack-3090'; pkill -f 'scripts/vd_v1_speed.py --gate-only'
pkill -f 'scripts/ov_b2_speed.py .*stack-3090'; pkill -f post-stack-3090.sh
```

Resume: start `wait-then-chain.sh` again. The full sets skip the lines that exist; the speed run skips the calls
that exist; the post step skips grading and the speed summary when their outputs are newer than their inputs.

## Post step (CPU only)

`post-stack-3090.sh` exports an empty `CUDA_VISIBLE_DEVICES` and logs to `logs/post.log`. Run it again by hand with
`bash results/stack-3090/post-stack-3090.sh` (FORCE=1 grades again). Its steps:

1. `scripts/stack_3090_report.py check`: the four arms exist and hold 2240 prompts each; the auf label manifests agree
   with the 28 Oct manifest (decoding settings, models, decoder, dataset revisions) and record the AUF drafter sha256.
2. Grade:
   `scripts/vd_v1_fullset_grade.py --run-dir results/stack-3090-fullset --base-run-dir results/vd-v1-3090-fullset
   --base-arms strict delta-4-k1-m2-ledger --strict strict --rules delta-4-k1-m2-ledger auf-strict auf-delta4
   --reference delta-4-k1-m2-ledger --allow-partial --skip-consistency --output-dir results/stack-3090
   --output-name stack-3090-fullset-correctness`.
   `--allow-partial` is necessary because the run directory has no top-level `manifest.json` (one per label
   folder). It also turns off the manifest comparison and accepts missing arms; step 1 does those checks.
3. Speed summary:
   `scripts/ov_b2_speed_plan.py summary --input-dir results/stack-3090-speed --spec results/stack-3090/spec.json
   --fullset-dir results/vd-v1-3090-fullset results/stack-3090-fullset --reference-dir results/dflash-baseline-vipen-3090
   --output results/stack-3090/speed.json --report-json results/stack-3090/speed-report.json`.
4. `scripts/stack_3090_report.py report` -> `final-report.md` and `final-report.json`.

The settings FULLSET_DIR, BASE_FULLSET_DIR, SPEED_DIR, OUT_DIR, SPEC, REFERENCE_DIR, ALLOW_INCOMPLETE and FORCE
change the paths (the test on 2026-11-13 used mock inputs in a scratch directory).

## Files that the run writes

- `results/stack-3090-fullset-smoke/` (step 1) and `results/stack-3090-fullset/{auf-strict,auf-delta4}/`
  (`<set>.shard0of1.jsonl`, `manifest.json`).
- `results/stack-3090-speed-smoke/` and `results/stack-3090-speed/` (`records.jsonl`, `events.jsonl`, `schedule.json`,
  `manifest.json`, `summary.json`).
- `results/stack-3090/logs/`: `chain.log`, `chain.out`, `chain.lock`, one log per step, `post.log`, `post.out`.
- `results/stack-3090/`: `stack-3090-fullset-correctness.{md,json}`, `stack-3090-fullset-correctness/grades-<arm>.json`,
  `speed.json`, `speed-report.json`, `final-report.md`, `final-report.json`.

## What the final report gives (number first)

- Speed (only prompts with no contaminated call): auf-delta4 / strict (headline), auf-delta4 / ar, auf-delta4 /
  delta-4, auf-strict / strict; throughput and wall-time ratios with 95 % intervals; per-set table; contaminated
  calls; hook-strict identity.
- Accuracy per arm and set (strict, delta-4, auf-strict, auf-delta4); auf-delta4 - strict in points with a paired
  bootstrap interval, stratified by set.
- Lossless check (G4): how many auf-strict outputs are identical to strict outputs, and the accuracy difference.
- Tokens per round and rounds per arm; rounds ratio against strict.
- Earlier results: praj overnight stack (x1.141 throughput, -0.58 points) and the 3090 quick check (x1.16, 1 pass).
