# d5g8k0-3090: finetuned target (d5-target-sft g8k0) on the RTX 3090, strict DFlash

Status: prepared, NOT RUN. Start it only after the user approves (the RTX 3090 on friday is shared).
Written 2026-11-20 (IST). Template: `results/stack-3090/` (13 Nov final 3090 evaluation; catalog section 20, "Line 12").

## Question

The target Qwen3-4B got a LoRA adapter (plain SFT on 40K drafter-led rollouts of the pinned DFlash drafter with about
10 % drafter-only tokens). The goal of the finetune: the target agrees more with the drafter, so more drafts are
accepted. With STRICT (lossless) DFlash verification:

1. Does the finetuned target accept more drafter tokens per verifier round (fewer rounds)?
2. How fast is it (tokens per second, same run as the original target)?
3. Does accuracy drop?

## Models

- Target: Qwen3-4B (`common.BASE`) + PEFT LoRA `/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0`
  (`adapter_model.safetensors` sha256 `e9201eb985b5...`, preset `sld_narrow64_lora`, r 64, alpha 128, layers 34-35,
  7 module types, 7,340,032 LoRA parameters). The run merges it into the BF16 target in memory with PEFT
  `merge_and_unload(safe_merge=True)` (`vd_v1_fullset.load_models`).
- Drafter: the pinned DFlash drafter Qwen3-4B-DFlash-b16 (`common.DRAFT`), NOT drafter-auf.
- Rule: strict (`configs/vd-v1/strict.json`): the output is the greedy output of the target that is used.

## Arms

| Part | Arm | What | Source |
|---|---|---|---|
| Full sets (accuracy, rounds) | strict | pinned target + pinned drafter | REUSED: `results/vd-v1-3090-fullset/strict` (28 Oct) |
| Full sets | d5g8k0-strict | finetuned target + pinned drafter | NEW: `results/d5g8k0-3090-fullset/d5g8k0-strict` |
| Speed | ar | pinned target, block size 1, pass 0 only | NEW (this run) |
| Speed | strict | pinned target, official decoder | NEW (this run) |
| Speed | hook-strict | pinned target, admission hook with the strict config | NEW (this run) |
| Speed | d5g8k0-strict | finetuned target, admission hook with the strict config | NEW (this run) |

Why the baseline full set is reused and not run again: the 13 Nov stack-3090 report used the same records as its
strict baseline. They come from the same script (`scripts/vd_v1_fullset.py`), the same 2240 prompts (gsm8k 1319,
math500 500, humaneval 164, mbpp 257), cap 2048, block 16, sdpa, BF16, the same vendored decoder (94e4abc5), the same
model revisions and the same torch 2.6.0+cu124 / transformers 4.57.6 / tokenizers 0.22.2 on this GPU. On 13 Nov another
drafter under the strict rule gave 2240 of 2240 outputs identical to these records (lossless check G4). The adapter
arm runs through the same code path (admission hook with the strict config). The post step checks that the adapter
manifest agrees with the 28 Oct manifest. The chain smoke runs the pinned target again on 8 prompts and stops (exit 4)
if one output is different. On 2026-11-20 01:55 IST this check gave 8 of 8 identical (prep smoke below).

Speed is NOT reused: both targets are timed in the same process, in the same exclusive window.

The speed run has no AR pass of the finetuned target. The merged LoRA has the same shapes and the same work per
token as the pinned target, so the AR speed per token is the same; an AR pass costs about 40 min and needs a code
change in the schedule. The ar arm (pinned target) gives the AR reference.

## What the chain does (`chain-d5g8k0-3090.sh`)

1. Smoke (about 2 min): adapter merge check (`scripts/adapter_merge_check.py` -> `adapter-check.json`); the pinned
   target on 2 prompts per set with the identity check against 28 Oct (exit 4 if different); the adapter arm on 2
   prompts per set. Output: `results/d5g8k0-3090-fullset-smoke`.
2. Full set: d5g8k0-strict, 2240 prompts, cap 2048, SHARDS processes (1 or 2). Stops (exit 6) if the free GPU memory
   is less than SHARDS x 11000 MiB. This step does not need a quiet GPU.
3. Gate: 3 quiet polls in a row (no foreign GPU compute process, utilization <= 5 %, load <= 16), up to GATE_HOURS.
   Then a memory check: at least 20000 MiB free (the speed process holds two targets and two drafters, about 18.5 GiB).
4. Speed smoke: 2 prompts per set, 1 pass, all arms; hook-strict must equal strict (else exit 4).
5. Speed main: ar (pass 0), strict, hook-strict, d5g8k0-strict; official 5 sets x 32 prompts (160 prompts); 3 passes;
   cap 2048; exclusive gate and watcher. One process.
6. Post step, CPU only: `post-d5g8k0-3090.sh` -> `summary.json`, `report.md`, `report.json`,
   `d5g8k0-fullset-correctness.{md,json}`.

The stale GPU context pid 3331875 (`[Not Found]`, 638 MiB, since 13 Nov) is still on the GPU (2026-11-20). The chain
sets `SPEED_IGNORE_STALE_PIDS=3331875` so that the gate and the watcher ignore it (only while it has no name and holds
<= 1024 MiB).

## Time estimate

From the 13 Nov logs (`results/stack-3090/logs`) and the 20 Nov prep smoke:

| Step | Time |
|---|---|
| 1. smoke | about 2 min (prep smoke: merge check 8 s, two 8-prompt runs of 24 s each, plus model loads) |
| 2. full set, SHARDS=1 | about 1.1 to 1.4 h (13 Nov: 2 arms x 2240 prompts in 2.33 h; auf-strict 1.25 h of call time; the pinned drafter is about 4 % slower; the adapter outputs can be longer) |
| 3. gate | about 1 min when the GPU is quiet |
| 4. speed smoke | about 6 to 8 min (prep smoke: see below) |
| 5. speed main | about 2.2 to 2.5 h (13 Nov call time: strict 30 min, hook-strict 30 min, ar 40 min; d5g8k0-strict about 30 min; dry-run estimate 2.29 h) |
| 6. post | about 3 min (CPU) |
| Total | about 3.6 to 4.2 h, plus the waits for a free GPU |

## Launch (ONLY after the user approves)

`wait-then-chain.sh` waits until the GPU has at least 12000 MiB free (SHARDS=1; 23000 MiB with SHARDS=2) in 10 checks
in a row (60 s apart, up to 72 h). Then it starts the chain. Start it detached (one line):

```bash
cd /home/vipen/Documents/viplol/target-drift && mkdir -p results/d5g8k0-3090/logs && SHARDS=1 GATE_HOURS=24 setsid nohup bash results/d5g8k0-3090/wait-then-chain.sh > results/d5g8k0-3090/logs/chain.out 2>&1 < /dev/null &
```

## Watch

```bash
tail -f results/d5g8k0-3090/logs/chain.log          # one line per step, IST
tail -f results/d5g8k0-3090/logs/smoke.log          # merge check and full-set smokes
tail -f results/d5g8k0-3090/logs/fullset-shard0.log # full-set progress
tail -f results/d5g8k0-3090/logs/gate.log           # waiting for a quiet GPU
tail -f results/d5g8k0-3090/logs/speed-main.log     # speed progress
tail -f results/d5g8k0-3090/logs/post.log           # post step
nvidia-smi
```

The chain log ends with `chain end failed=0 post_exit=0` when all is done.

## Stop

`wait-then-chain.sh` replaces itself with the chain (`exec`). Stop the shell scripts first, then the Python steps:

```bash
pkill -f 'd5g8k0-3090/wait-then-chain.sh'; pkill -f chain-d5g8k0-3090.sh
pkill -f 'scripts/adapter_merge_check.py'; pkill -f 'scripts/vd_v1_fullset.py .*d5g8k0-3090'
pkill -f 'scripts/vd_v1_speed.py --gate-only'; pkill -f 'scripts/ov_b2_speed.py .*d5g8k0-3090'; pkill -f post-d5g8k0-3090.sh
```

Resume: start `wait-then-chain.sh` again. The full set skips the lines that exist; the speed run skips the calls that
exist; the post step skips grading when its output is newer than its inputs.

## Post step (CPU only)

`post-d5g8k0-3090.sh` (log `logs/post.log`; run again by hand with `bash results/d5g8k0-3090/post-d5g8k0-3090.sh`,
FORCE=1 grades again):

1. `scripts/target_eval_3090_report.py check`: both arms hold 2240 prompts; the adapter manifest maps the label to the
   strict rule, records the adapter sha256, has no drafter override and agrees with the 28 Oct manifest.
2. `scripts/vd_v1_fullset_grade.py --run-dir results/d5g8k0-3090-fullset --base-run-dir results/vd-v1-3090-fullset
   --base-arms strict --strict strict --rules d5g8k0-strict --allow-partial --skip-consistency
   --output-dir results/d5g8k0-3090 --output-name d5g8k0-fullset-correctness`.
3. `scripts/target_eval_3090_report.py report` -> `report.md`, `report.json`, `summary.json`.

## What the report gives (number first)

- Tokens per round (accepted tokens per verifier round), finetuned / original, full sets, with a 95 % paired
  bootstrap interval. Above x1 = more drafter tokens accepted.
- Rounds ratio, split exactly into answer length (committed-token ratio) x acceptance (1 / tokens-per-round ratio),
  and the output length ratio. The same split on three subsets that remove the length effect: both outputs
  completed, length within 10 %, identical outputs (on identical outputs only the target-drafter agreement changes).
  This separates "more accepted tokens per round" from "shorter answers" (F1 on 29 Oct cut rounds only by shorter
  answers).
- Throughput, wall time, length and tokens-per-round ratios: d5g8k0-strict / hook-strict (same decoder path),
  d5g8k0-strict / strict, against ar; per set; only uncontaminated prompts; 95 % paired bootstrap intervals.
- Accuracy per set and pooled for both arms; change in points with a paired bootstrap interval (stratified by set)
  and exact McNemar p; also on the prompts where both outputs completed.
- Checks: adapter merge, the pinned-target identity smoke, hook-strict identity, speed outputs against full-set
  outputs, cap hits.

## Prep smoke (2026-11-20, done; NOT the full run)

Output in `results/d5g8k0-3090/prep-smoke/` (separate from the chain directories, so the chain does its own smoke):

- Adapter merge check (`prep-smoke/adapter-check.json`, 01:54 IST): GOOD. 14 LoRA modules, 7,340,032 LoRA parameters
  (= training record), only layers 34 and 35 change (14 of 398 weights), min cosine of the weight change to
  B @ A x scale 0.9995, mean relative weight change 0.108, no LoRA layer left after the merge.
- Full-set smoke (`prep-smoke/fullset`): pinned target 8 prompts, 8 of 8 outputs identical to 28 Oct; adapter arm 8
  prompts written, all 8 outputs differ from the pinned target.
- Speed smoke (`prep-smoke/speed`, `prep-smoke/speed.log`, 01:56 to 02:02 IST, 6.7 min with the gate and the
  warm-up): 48 of 48 calls, 0 contaminated, hook-strict = strict on 12 of 12, peak 17.15 GiB (two targets),
  no warning. 1 pass x 10 prompts only, so the numbers are NOT a result.
- Post step on the prep-smoke data (`prep-smoke/post/`, ALLOW_INCOMPLETE=1): check, grade and report exit 0 in 10 s.

## Files that the run writes

- `results/d5g8k0-3090-fullset-smoke/{base-strict,d5g8k0-strict}/` and `results/d5g8k0-3090-fullset/d5g8k0-strict/`
  (`<set>.shard<K>of<N>.jsonl`, `manifest.json`).
- `results/d5g8k0-3090-speed-smoke/` and `results/d5g8k0-3090-speed/` (`records.jsonl`, `events.jsonl`,
  `schedule.json`, `manifest.json`, `summary.json`).
- `results/d5g8k0-3090/logs/`: `chain.log`, `chain.out`, `chain.lock`, `smoke.log`, one log per step, `post.log`, `post.out`.
- `results/d5g8k0-3090/`: `adapter-check.json`, `d5g8k0-fullset-correctness.{md,json}` and
  `d5g8k0-fullset-correctness/grades-<arm>.json`, `report.md`, `report.json`, `summary.json`.
