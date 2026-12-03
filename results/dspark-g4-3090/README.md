# dspark-g4-3090: finetuned targets W3 and W1 with the DSpark drafter on the RTX 3090 (strict rule)

Status: DONE. Launched 2026-11-28 15:35 IST (user: "queue the 3090 eval after both runs finish"), chain end
2026-11-29 00:25 IST, failed 0. Result in report.md (FAIL: no real acceptance gain; accuracy W3 -2.05, W1 -1.43 points).
Written 2026-11-28 (IST). Template: `results/d5g8k0-3090/` (20 Nov, DFlash drafter; catalog "Line 9").

## Question

The target Qwen3-4B got two LoRA adapters, trained on gap-4 rollouts of the target + the official DSpark drafter
(`results/dspark-g4-sft/`). W3: the drafter-only tokens had loss weight 3. W1: plain control (weight 1). With STRICT
(lossless) verification and the DSpark drafter:

1. Does each adapter accept more DSpark drafts per verifier round (tokens per round up, rounds down)?
2. How fast is it (tokens per second, same process as the base target)?
3. Does accuracy drop?

Each adapter is compared with the base target (the same DSpark drafter), and W3 with W1.

## Models

- Base target: Qwen3-4B (`common.BASE`), BF16, sdpa.
- W3: `/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft/w3`, W1: `.../dspark-g4-sft/w1`. Both preset
  `sld_narrow64_lora` (r 64, alpha 128, layers 34-35, 7 module types, 7,340,032 LoRA parameters). The run merges each
  into the BF16 target in memory with PEFT `merge_and_unload(safe_merge=True)` (`vd_v1_fullset.load_target`).
- Drafter: the official DSpark checkpoint `deepseek-ai/dspark_qwen3_4b_block7` (revision 3457dff1...,
  `/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7`). It shares the embedding and lm_head of the target that
  it serves (`dspark_model.load_dspark_shared`, checked bit for bit). Decoder: `dspark_speculation.dspark_generate` (the
  official DFlash loop with DSpark proposals). A round verifies the current token + 7 drafts: verify block 8 (DFlash: 16).
- Rule: strict (`configs/vd-v1/strict.json`): the output is the greedy output of the target that is used.

## Arms

| Part | Arm | What | Output |
|---|---|---|---|
| Full sets (accuracy, rounds; 2240 prompts, cap 2048) | dspark-base-strict | base target + DSpark | `results/dspark-g4-3090-fullset/dspark-base-strict` |
| Full sets | dspark-w3-strict | W3 target + DSpark | `results/dspark-g4-3090-fullset/dspark-w3-strict` |
| Full sets | dspark-w1-strict | W1 target + DSpark | `results/dspark-g4-3090-fullset/dspark-w1-strict` |
| Full sets (reused) | strict | base target + pinned DFlash, 28 Oct | `results/vd-v1-3090-fullset/strict` |
| Speed process A (`spec-a.json`) | ar (pass 0), strict (DFlash), dspark-base, dspark-w3 | 3 passes, 160 prompts | `results/dspark-g4-3090-speed-a` |
| Speed process B (`spec-b.json`) | strict (DFlash), dspark-base, dspark-w1 | 3 passes, no ar | `results/dspark-g4-3090-speed-b` |

Why two speed processes: three targets (8.05 GB each) plus the drafters do not fit in 24 GiB. Each adapter is timed
against dspark-base in its own process (same exclusive window). W3 against W1 speed has no same-process pair; the report
gives the indirect ratio (W3 / base in A) / (W1 / base in B) on the prompts that are clean in both runs, labelled
indirect. Two spec files are necessary: `ov_b2_speed.py` loads every spec arm and wants all of them in `--arms`.

The DSpark speed arms use the plain DSpark loop (strict rule, no hook), as the strict arm uses the plain official
DFlash decoder; the full sets use the strict hook for all arms (`vd_v1_fullset.generate_one` needs it; same outputs).

## Code changes for this run (2026-11-28)

- `scripts/vd_v1_fullset.py`: `--drafter-kind {dflash,dspark}` (default dflash: the same manifest as before, byte for
  byte, checked against the HEAD version for 4 argument sets); dspark loads the target (`load_target`, split out of
  `load_models` with the same steps) and the shared DSpark drafter (`load_dspark_models`), decodes with `dspark_generate`,
  block 8. The manifest records `settings.drafter_kind`, `settings.block_size` 8, `models.drafter` (DSpark repo and
  revision) and `dspark_drafter` (path, sha256, source): a resume with the other drafter kind stops.
  `--identity-max-mismatches N` (default 0, as before) and `identity_passes`.
- `scripts/ov_b2_speed.py`: spec arms with `"drafter_kind": "dspark"` (`drafter` = DSpark directory, null = official).
  Each distinct target is loaded once (pinned target for a no-adapter arm), one DSpark drafter per (target, directory);
  the call is `dspark_generate` with block 8; the manifest arm entry records decoder, block 8, hook and the DSpark
  identity. DFlash spec arms are as before. `vd_v1_speed.py` needed no change: the warm-up and the records do not use the
  block size; the manifest entry of a DSpark arm is corrected in `ov_b2_speed.build_manifest` (the dry-run memory
  estimate still counts the DFlash drafter only).
- New: `scripts/dspark_eval_3090_report.py` (check and report; reuses `target_eval_3090_report.py`),
  `scripts/dspark_near_tie_check.py` (smoke identity diagnosis, CPU), `tests/test_dspark_eval_3090.py`.

## What the chain does (`chain-dspark-g4-3090.sh`)

1. Smoke (skipped on a resume when `logs/smoke.ok` exists; `FORCE_SMOKE=1` runs it again):
   adapter merge check of W3 and W1 (`adapter-check-w3.json`, `-w1.json`); dspark-base-strict on 2 prompts per set with
   the identity count against 28 Oct (exit 4 when more than `SMOKE_IDENTITY_MAX` of 8 differ; default 2) and the
   near-tie check (`smoke-near-tie.json`; exit 4 when a difference is not a near-tie); dspark-w3-strict and
   dspark-w1-strict on 2 prompts per set; speed smoke A and B (2 prompts per set, 1 pass, exclusive gate).
   `ONLY_SMOKE=1` stops after this step.
2. Full sets: dspark-base-strict, dspark-w3-strict, dspark-w1-strict one after the other (one target per process),
   SHARDS processes each. Stop (exit 6) if the free GPU memory is less than SHARDS x 11000 MiB. A complete arm is skipped.
3. Gate: 3 quiet polls (no foreign GPU compute process, utilization <= 5 %, load <= 16), up to GATE_HOURS.
4. Speed main A, then 5. speed main B: 3 passes, cap 2048, exclusive gate and watcher each; at least 20000 MiB free.
6. Post step, CPU only: `post-dspark-g4-3090.sh` -> `summary.json`, `report.md`, `report.json`,
   `dspark-g4-fullset-correctness.{md,json}`.

The chain sets `SPEED_IGNORE_STALE_PIDS=3331875` (the stale nameless context, 638 MiB; still listed on 28 Nov).

## Smoke (2026-11-28, done; NOT the full run)

Two chain runs with `ONLY_SMOKE=1` (log `logs/chain.log`, `logs/smoke.log`, `logs/speed-smoke-{a,b}.log`). The GPU was
idle before both (only the stale nameless pid 3331875).

1. 15:10:58 IST, the rule of the request (`SMOKE_IDENTITY_MAX=2`): adapter checks good, then the identity count STOPPED
   the chain (exit 4): only **1 of 8** dspark-base-strict outputs equal the 28 Oct DFlash strict outputs.
2. Diagnosis (`scripts/dspark_near_tie_check.py`, float32 target on the CPU, `smoke-near-tie.json`): all 7 differences
   are near-ties. At the first differing token, the two tokens are the two best tokens of the target, with logit margins
   0.03 to 0.45 (logits 32 to 43; the BF16 step there is 0.25). Examples: gsm8k 1 token 53 'The' 32.41 against '-' 32.24;
   humaneval 1 token 221 '\n\n' 40.11 against '\n' 40.14. The DFlash output has the float32 argmax in 6 of 7 cases,
   DSpark in 1. Thus the difference is BF16 rounding (verify shape 8 against 16), not a decoder fault: the earlier
   "2240 of 2240 identical" (13 Nov) was for another drafter with the SAME verify width 16.
3. 15:15:16 IST, `SMOKE_IDENTITY_MAX=8` (near-tie check only), all smoke steps: exit 0 (`smoke ok` 15:28:01 IST).
   The marker was then renamed (`logs/smoke.ok.2026-11-28-identity-max-8`), so the real launch runs the smoke again
   with the rule that the user picks. The outputs of the smoke stay; a new smoke reuses them (about 10 min).

| Check | Result |
|---|---|
| Adapter merge check W3 / W1 | ok: 14 LoRA modules, 7,340,032 parameters (= training record), only layers 34-35 change, min cosine 0.9996 / 0.9994, no LoRA layer left |
| dspark-base-strict identity against 28 Oct DFlash strict | 1 of 8 identical; 7 near-ties, 0 problems (largest margin 0.446) |
| Full-set smoke, tokens per round (8 prompts) | dspark-base 5.853, W3 5.679, W1 5.849; DFlash strict (28 Oct, same prompts) 6.472 |
| Full-set smoke, rounds / output tokens | dspark-base 490 / 2861, W3 579 / 3284, W1 537 / 3133 |
| Full-set smoke, seconds per prompt (call time, alone) | dspark-base 2.19 s (163 tok/s), W3 2.58 s (159 tok/s), W1 2.39 s (163 tok/s); 20 Nov DFlash on the same 8 prompts 179 tok/s |
| Full-set process memory | 10.65 GiB in nvidia-smi per process; 8.70 GiB allocated after the load; peak allocated 9.88 GiB (at the load: the DSpark weights are first made in float32, then cast; the freed blocks stay in the PyTorch cache) |
| Speed smoke A (10 prompts, 1 pass; 15:17:28 to 15:24:28 IST) | 48/48 calls, 0 contaminated; strict 191.4, dspark-base 162.8, dspark-w3 164.9, ar 37.3 tok/s; peak allocated 18.79 GiB; process 20.6 GiB in nvidia-smi, GPU total 21.5 of 24 GiB |
| Speed smoke B (15:24:28 to 15:28:01 IST) | 36/36 calls, 0 contaminated; strict 190.2, dspark-base 163.7, dspark-w1 166.5 tok/s |
| Speed outputs of strict against the 28 Oct full sets | 8/8 exact (first turns found in the full sets) |
| Post step on the smoke outputs (`ALLOW_INCOMPLETE=1`, CPU) | check, grade, report exit 0 in 11 s; copy in `prep-smoke-post/` |

The smoke numbers are 8 or 10 prompts and 1 pass: they are NOT a result. Two signs to watch in the full run: DSpark
gives fewer tokens per round than DFlash on the base target (5.85 against 6.47 on the 8 prompts) and about x0.85 of the
DFlash throughput on the 10 speed prompts.

Memory and SHARDS: one speed process (two targets, the DFlash drafter, two DSpark drafters) holds about 20.6 GiB with
3 GiB free; on 20 Nov the main run peak was 0.54 GiB above its smoke peak, so A and B fit. Full sets: SHARDS=1 is the
safe default. SHARDS=2 means 2 x 10.65 GiB + 0.87 GiB (other) = 22.2 GiB of 24 GiB at short outputs; it probably fits
(the chain stops with exit 6 below 22000 MiB free), but the margin at cap 2048 is only 1 to 2 GiB.

## Time estimate (from the smoke and the 20 Nov logs)

| Step | Time |
|---|---|
| 1. smoke (outputs exist; models load, warm-ups and gates again) | about 10 min |
| 2. full sets, SHARDS=1 | about 4.5 to 5 h: per arm about 1.5 h (20 Nov DFlash LoRA arm: 80 min at 199 tok/s; DSpark runs at 0.91 of the DFlash rate on the same 8 prompts), W3 up to 1.7 h (15 % longer outputs in the smoke) |
| 3. gate | about 1 min when the GPU is quiet |
| 4. speed main A | about 2.5 h (call time: ar 41 min, strict 31 min, dspark-base about 38 min, dspark-w3 about 36 min; plus gate, load, warm-up) |
| 5. speed main B | about 1.9 h (strict 31, dspark-base 38, dspark-w1 about 37 min) |
| 6. post | about 4 min (CPU) |
| Total | about 9 to 9.5 h with SHARDS=1 (about 1.5 h less with SHARDS=2), plus the waits for a free GPU |

## Launch (ONLY after the user approves)

The rule of the request (`SMOKE_IDENTITY_MAX=2`, the default) stops the chain at the smoke again (7 of 8 differ). To
run with the near-tie check as the smoke gate, set `SMOKE_IDENTITY_MAX=8`. `wait-then-chain.sh` first waits for at
least 12000 MiB free (SHARDS=1) in 10 checks 60 s apart (about 10 min on an idle GPU). One line:

```bash
cd /home/vipen/Documents/viplol/target-drift && mkdir -p results/dspark-g4-3090/logs && SHARDS=1 GATE_HOURS=24 SMOKE_IDENTITY_MAX=8 setsid nohup bash results/dspark-g4-3090/wait-then-chain.sh > results/dspark-g4-3090/logs/chain.out 2>&1 < /dev/null &
```

## Watch

```bash
tail -f results/dspark-g4-3090/logs/chain.log                           # one line per step, IST
tail -f results/dspark-g4-3090/logs/smoke.log                           # merge checks, full-set smokes, near-tie check
tail -f results/dspark-g4-3090/logs/fullset-dspark-w3-strict-shard0.log # full-set progress (one log per label and shard)
tail -f results/dspark-g4-3090/logs/speed-main-a.log                    # speed progress (A, then speed-main-b.log)
tail -f results/dspark-g4-3090/logs/post.log                            # post step
nvidia-smi
```

The chain log ends with `chain end failed=0 post_exit=0` when all is done.

## Stop

`wait-then-chain.sh` replaces itself with the chain (`exec`). Stop the shell scripts first, then the Python steps:

```bash
pkill -f 'dspark-g4-3090/wait-then-chain.sh'; pkill -f chain-dspark-g4-3090.sh
pkill -f 'scripts/adapter_merge_check.py'; pkill -f 'scripts/vd_v1_fullset.py .*dspark-g4-3090'; pkill -f dspark_near_tie_check.py
pkill -f 'scripts/vd_v1_speed.py --gate-only'; pkill -f 'scripts/ov_b2_speed.py .*dspark-g4-3090'; pkill -f post-dspark-g4-3090.sh
```

Resume: start `wait-then-chain.sh` again with the same SHARDS. The smoke is skipped when `logs/smoke.ok` exists, a
complete full-set arm (2240 lines) is skipped, an incomplete arm skips the lines that exist, a speed run skips the calls
that exist (and is skipped when its summary.json says complete), the post step skips grading when its output is newer
than its inputs.

## Post step (CPU only)

`post-dspark-g4-3090.sh` (log `logs/post.log`; run again by hand with `bash results/dspark-g4-3090/post-dspark-g4-3090.sh`,
FORCE=1 grades again):

1. `scripts/dspark_eval_3090_report.py check` (manifests: strict rule, drafter_kind dspark, block 8, DSpark sha256,
   adapter sha256, base without override, agreement with each other and with the 28 Oct manifest; 2240 prompts each).
2. `scripts/vd_v1_fullset_grade.py --run-dir results/dspark-g4-3090-fullset --base-run-dir results/vd-v1-3090-fullset
   --base-arms strict --strict strict --rules dspark-base-strict dspark-w3-strict dspark-w1-strict --allow-partial
   --skip-consistency` -> `dspark-g4-fullset-correctness.{md,json}` and per-record grades.
3. `scripts/dspark_eval_3090_report.py report` -> `report.md`, `report.json`, `summary.json`.

## What the report gives (number first)

- For W3 / base, W1 / base and W3 / W1: accuracy change in points (paired bootstrap interval stratified by set, exact
  McNemar p), per set and pooled; tokens per round ratio, rounds ratio (= answer length x acceptance) and output length
  ratio, each with a 95 % paired bootstrap interval and a bootstrap p; the same on the length-matched subset; identical
  outputs; throughput ratio (same process, uncontaminated prompts, bootstrap interval and p). W3 / W1 throughput is the
  indirect ratio through dspark-base in each process.
- Per arm and set: accuracy, tokens per round, mean rounds, mean output tokens, cap hits.
- dspark-base against the 28 Oct DFlash strict records: identity rate (with the first differing position), accuracy,
  tokens per round, and the same-process throughput dspark-base / strict (DFlash).
- Checks: adapter merge checks, smoke identity and near-tie check, speed outputs against the full-set outputs.

## Files that the run writes

- `results/dspark-g4-3090-fullset-smoke/<label>/` and `results/dspark-g4-3090-fullset/<label>/`
  (`<set>.shard<K>of<N>.jsonl`, `manifest.json`).
- `results/dspark-g4-3090-speed-{a,b}-smoke/` and `results/dspark-g4-3090-speed-{a,b}/` (`records.jsonl`,
  `events.jsonl`, `schedule.json`, `manifest.json`, `summary.json`).
- `results/dspark-g4-3090/logs/`: `chain.log`, `chain.out`, `chain.lock`, `smoke.ok`, one log per step, `post.log`.
- `results/dspark-g4-3090/`: `adapter-check-w3.json`, `adapter-check-w1.json`, `smoke-near-tie.json`,
  `dspark-g4-fullset-correctness.{md,json}` and `dspark-g4-fullset-correctness/grades-<arm>.json`, `report.md`,
  `report.json`, `summary.json`.
