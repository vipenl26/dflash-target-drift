# e8-g8k0: E8 check of the fine-tuned target g8k0 on praj

Status: DONE. Smoke 2026-11-20 02:05 IST; full run 12:10 to 13:28 IST, failed 0; pulled and graded on friday 16:40 IST.
Result: tokens per round x1.034 [1.023, 1.045], accuracy -1.8 points [-2.9, -0.8]. Report: `docs/e8-praj-and-opening-probe-2026-11-20.md`.

## 1. Purpose

The adapter g8k0 (`models/target-drift/d5-target-sft/g8k0`) is a LoRA on the target Qwen3-4B. Preset
`sld_narrow64_lora`: r 64, alpha 128, all linear modules of layers 34 and 35. It trained on the `dflash5-g8k0`
drafter-led rollouts (written with the ORIGINAL pinned DFlash drafter, rule g8-k0). E8 asks two questions:

1. Does the adapted target accept more draft tokens of the pinned drafter? (Block replay and tokens per round.)
2. Does the adapted target keep its accuracy on the four full sets? (Full-set grading.)

The drafter is the pinned `z-lab/Qwen3-4B-DFlash-b16` in all steps. The rule is strict
(`configs/vd-v1/strict.json`): lossless with respect to the target that is used.

## 2. Steps of the chain (`chain-praj.sh`)

0. Preflight (praj login node, CPU): chain lock; Slurm job 1526 RUNNING; sha256 of the code (`SHA256SUMS`) and of the
   models and data (`INPUTS.SHA256`: g8k0, zero adapter, eval prompt caches, dataset manifest, target weights, pinned
   drafter); CPU unit tests (`tests.test_block_replay`, `tests.test_vd_v1_fullset`); dry run of both full-set arms
   (vendored decoder revision, cache revisions, input hashes 32/32 against `results/dflash-baseline-praj`); free GPU
   memory.
1. Smoke (GPU): block replay `--limit 2` (2 prompts per group) and full set `--limit 2` (2 prompts per set, both
   arms). Outputs `block-replay-smoke/`, `fullset-smoke/`, `praj-rounds-smoke.{md,json}`. Layout check.
2. Block replay (GPU, 2 processes, one for each cache): `scripts/block_replay.py --cache <cache> --adapter g8k0
   zero-l3435`. Caches: `results/levers-v1/block-replay/cache-dflash-32.json` (32 prompts x 5 official sets, 10,218
   blocks) and `cache-dev-x.json` (96 dev prompts, 4,666 blocks). Outputs `block-replay/<adapter>--<cache>.json` and
   `block-replay/summary.md`.
3. Full sets (GPU, 2 arms x `SHARDS` processes in one group, default 2 x 2 = 4): `scripts/vd_v1_fullset.py --arms
   strict` on gsm8k (1,319), math500 (500), humaneval (164), mbpp (257) = 2,240 prompts, cap 2048 new tokens.
   - `base-strict`: the pinned target, no adapter.
   - `g8k0-strict`: `--target-adapter <g8k0>`, merged in BF16 (safe_merge), as the deployment.
   One output dir `fullset/` with one folder and one `manifest.json` for each label. The script takes one target in
   one call, so each arm has its own processes. Both arms run on the same GPU at the same time: the comparison is
   paired on the same hardware.
4. Rounds (CPU): `praj-rounds.{md,json}`: tokens per round (output tokens / rounds) per set of both arms and the
   ratio g8k0 / base. No grading here.

Grading is on friday after the pull (`pull-from-praj.sh`; the code sets need the bwrap sandbox): the same grader as
`results/stack-3090` (`scripts/vd_v1_fullset_grade.py --strict base-strict --rules g8k0-strict --allow-partial
--skip-consistency`). Output `e8-fullset-correctness.{md,json}`: accuracy per set of both arms (exact McNemar,
paired bootstrap) and the tokens per round, rounds and length ratios g8k0 / base per set.

### Control of the block replay

The caches were built on friday (RTX 3090). praj has an RTX PRO 6000 Blackwell. A different GPU can change some
argmax decisions at near ties. Thus the chain also replays `zero-l3435`: a LoRA on layers 34/35 with B = 0. Its merged
weights are the original target. Its result is the GPU-only difference. Read g8k0 against this control (g8k0 ratio /
zero ratio, and gained/lost blocks of g8k0 against those of the control).

## 3. Smoke result (2026-11-20)

Run with `E8_ONLY=smoke PROBE_ONLY=smoke` through `run-both-praj.sh`, 2026-11-20 02:05 to 02:08 IST. Exit 0.
(A first try at 02:02 IST stopped with exit 5: `run-gpu-locked.sh` had no execute bit. Fixed; the wrapper then ran
the probe smoke, as designed.) These numbers have 2 prompts per group or set. They only show that the steps work.

| Step | Time | GPU memory |
|---|---|---|
| Preflight (CPU) | 20 s | GPU empty at start (0 of 97,887 MiB) |
| Block replay smoke (2 processes, 2 adapters each) | 42 s | 8.8 GiB (whole GPU, highest 15 s sample) |
| Full-set smoke (4 processes, 8 prompts per arm) | 80 s | 8.65 to 8.70 GiB peak allocated per process |
| Whole chain | 2 min 23 s | |

The smoke processes started 20 s apart and ended in about 20 s each, so they did not run at the same time. The
full run has 4 processes at the same time: about 4 x 9 GiB = 36 GiB.

Block replay smoke (ratio = tokens per round new / original on the cached blocks; 95 % interval):

| Adapter | Cache | Blocks | Ratio | Gained / lost blocks |
|---|---|---:|---:|---:|
| g8k0 | cache-dflash-32 | 536 | 1.032 (1.018-1.047) | 52 / 23 |
| zero-l3435 (control) | cache-dflash-32 | 536 | 1.002 (0.999-1.005) | 7 / 2 |
| g8k0 | cache-dev-x | 561 | 1.024 (0.994-1.047) | 58 / 20 |
| zero-l3435 (control) | cache-dev-x | 561 | 1.003 (0.992-1.010) | 6 / 6 |

The control shows a small GPU-only difference (about 0.2 to 0.3 %, 8 to 12 changed blocks of about 550).

Full-set smoke (8 prompts per arm): tokens per round base 6.393, g8k0 6.486 (x1.015). Accuracy 7/8 in both arms (one
mbpp fail in both). g8k0 changes all 8 outputs (0 of 8 equal), as a fine-tuned target must. The grading on friday
(`SMOKE=1 bash results/e8-g8k0/pull-from-praj.sh`) wrote `e8-fullset-smoke-correctness.md`; 16 input hashes equal
the rebuilt prompts.

## 4. Commands

Push (friday; file copy only; checks sha256 on praj):

```
DRY=1 bash results/e8-g8k0/push-to-praj.sh   # shows what changes; copies nothing
bash results/e8-g8k0/push-to-praj.sh
bash results/gp2-opening-probe/push-to-praj.sh
```

Launch (only after approval): the wrapper `run-both-praj.sh` runs this chain first, then the gp2 opening probe
chain. The probe runs also when E8 fails. Each chain has its own log.

```
ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/e8-g8k0 && \
  setsid nohup bash results/e8-g8k0/run-both-praj.sh > ../logs/e8-g8k0/run-both.out 2>&1 < /dev/null &'
```

Options (before `setsid`): `DF_JOB=<Slurm job id>`, `E8_ONLY` / `PROBE_ONLY` (the `ONLY` of each chain; unset = full
run), `E8_SHARDS` (processes per arm, default 2), `PROBE_SHARDS` (default 4). The smoke outputs exist, so both chains
skip their smoke step after a check of its layout.

Watch:

```
ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/run-both.log
ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/chain.log
ssh praj 'tail -n 1 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/fullset.*.log'
ssh praj tail -n 3 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/gpu-mem.log
ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/gp2-opening-probe/chain.log
```

Stop (safe; a new launch resumes both chains; keep the shard counts the same):

```
ssh praj "pkill -f e8-g8k0/run-both-praj.sh; pkill -f e8-g8k0/chain-praj.sh; pkill -f gp2-opening-probe/chain-praj.sh"
ssh praj "pkill -f 'output-dir results/e8-g8k0'; pkill -f gp2_opening_probe.py; pkill -f 'query-gpu=timestamp'"
```

Pull back and grade (friday; friday holds the master copy):

```
bash results/e8-g8k0/pull-from-praj.sh               # full set (stops if not complete; ALLOW_INCOMPLETE=1 grades anyway)
SMOKE=1 bash results/e8-g8k0/pull-from-praj.sh       # the smoke outputs
bash results/gp2-opening-probe/pull-from-praj.sh
```

## 5. Expected time

Basis: the 3090 strict full set of 28 Oct (`results/vd-v1-3090-fullset/strict`): 2,240 prompts, 952,845 output
tokens, 141,017 rounds for each arm. The smoke on praj gave 20 ms per round for one process alone; the probe smoke gave
26 ms per round with some overlap of 4 processes. Estimate 26 to 40 ms per round with 4 processes at the same time.

- Preflight: under 1 min.
- Block replay: 2 processes, 2 adapters each. On the 3090 one adapter took 8 min (cache-dflash-32) and 5 min
  (cache-dev-x). Estimate 5 to 15 min.
- Full sets: 141,017 rounds / 2 shards = about 70,500 rounds per process x 26 to 40 ms = about 30 to 50 min.
- Rounds table: under 1 min.
- E8 total: about 0.7 to 1.2 h. Timeouts: replay 2 h, full set 12 h.
- Then the probe (see `results/gp2-opening-probe/README.md`): about 1.3 to 2 h. Both: about 2 to 3.2 h.
- Disk on praj: under 0.1 GB (the full-set records are about 6 MB per arm).
- Grading on friday after the pull: about 10 to 20 min (CPU, code sandbox).

## 6. Limits

- Block replay is a one-step measurement on the original target's path (see the docstring of
  `scripts/block_replay.py`). The full-set tokens per round is the real decode.
- The full sets measure accuracy and rounds, not speed. `seconds` is wall time on a GPU with other processes.
  Speed runs stay on the 3090 (user rule 2026-11-12).
- base-strict on praj is not the 3090 strict run of 28 Oct. Compare g8k0 only with base-strict of this run.

## 7. Files

- `chain-praj.sh`, `run-gpu-locked.sh` (copy of the probe version, R = flowday), `run-both-praj.sh`,
  `push-to-praj.sh`, `pull-from-praj.sh`, `SHA256SUMS`, `INPUTS.SHA256` (written by the push), this README.
- `scripts/block_replay.py`: `--limit` now also works in pass 2 (the first L cached prompts of each group);
  test `tests/test_block_replay.py::test_limit_per_group_keeps_the_first_prompts_of_each_group`.
- On praj: `flowday/models/target-drift/d5-target-sft/g8k0/` (adapter_config.json, adapter_model.safetensors,
  training-record.json, README.md) and `flowday/models/target-drift/e8-g8k0/zero-l3435/` (copy of
  `models/target-drift/mdpd-v1-full-s17-r01/base-zero-adapter`, LoRA B = 0 checked on friday).
- Logs on praj: `flowday/logs/e8-g8k0/` (pulled to `results/e8-g8k0/praj-logs/`).
