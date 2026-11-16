# Full-set harness: command lines for the overnight arms (2026-10-29)

Written by agent B, 2026-10-28 21:50 UTC / 2026-10-29 03:20 IST.

## New options of scripts/vd_v1_fullset.py

All options are optional. Without them, the run is the same as before.

- `--drafter-checkpoint DIR`: a trained drafter (config.json and model.safetensors) instead of the pinned drafter.
- `--target-adapter DIR`: a PEFT LoRA adapter. The script merges it into the BF16 target in memory (safe_merge).
- `--target-checkpoint DIR`: a full target checkpoint. The tokenizer stays the pinned one.
- `--arm-labels L ...`: one output arm folder per `--arms` entry (same order).
  - Records go to `<output-dir>/<L>/<set>.shard<K>of<N>.jsonl`.
  - In each record, `"arm"` is the label and `"rule"` is the config name.
  - Each label folder gets its own `manifest.json`. The manifest has `target_override`, `drafter_override`
    and `arm_labels` (with sha256 of the weight files). Thus arms with different models can share
    `--output-dir $O/fullset`.
  - With labels, `--identity-arms` names rules. The script compares the label folder with `<identity-dir>/<rule>`.

## Checked on praj (GPU lock held)

- No override, `--arms strict --arm-labels smoke-strict --limit 2`, identity against `results/vd-v1-fullset`
  strict: 8 of 8 outputs equal. Rounds and acceptance lengths are also equal for all 8 prompts.
- `--drafter-checkpoint .../drafter-auf/checkpoint-006280` with two labels: see the end of this file.

## Command: one full-set arm, trained drafter, one rule, 3 shards under one GPU lock

```bash
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
O=$R/target-drift/results/overnight-1029
D=$R/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
RULE=delta-4-k1-m2-ledger      # or: strict
ARM=auf-delta4                 # or: auf-strict (the fixed arm names of the plan)
cd $R/target-drift
flock $O/gpu.lock env OV_GPU_LOCK_HELD=1 bash -c "
  for k in 0 1 2; do
    $R/run703-locked.sh $O/logs/fullset-$ARM.shard\$k.log scripts/vd_v1_fullset.py \
      --arms $RULE --arm-labels $ARM --drafter-checkpoint $D \
      --output-dir $O/fullset --shard \$k --num-shards 3 &
  done
  wait"
```

- Output: `$O/fullset/$ARM/manifest.json` and `$O/fullset/$ARM/<set>.shard<k>of3.jsonl`
  (gsm8k, math500, humaneval, mbpp; 2240 prompts; cap 2048 by default).
- The runs resume: a second start skips the lines that exist.
- `OV_GPU_LOCK_HELD=1` is only for processes inside the `flock` group. A single process uses
  `$R/run703-locked.sh <log> scripts/vd_v1_fullset.py ...` directly (it takes the lock itself).
- Two rules with one drafter in one process (prompt-major, paired):
  `--arms strict delta-4-k1-m2-ledger --arm-labels auf-strict auf-delta4`.
- Check the plan first: `... --dry-run` (CPU, loads no model).

## Grading with scripts/vd_v1_fullset_grade.py

The manifest is in each label folder, not in `$O/fullset/`. Thus use `--allow-partial` for
`--run-dir $O/fullset`, or read the manifest from `$O/fullset/<arm>/manifest.json` yourself.
The strict reference of the original pair is `results/vd-v1-fullset/strict` (and
`results/vd-v1-fullset/delta-4-k1-m2-ledger` for the pinned delta-4 run).

## Drafter checkpoint smoke (praj, 2026-10-28 21:45 UTC / 03:15 IST)

`--arms strict delta-4-k1-m2-ledger --arm-labels smoke-auf-strict smoke-auf-delta4 --limit 1
--drafter-checkpoint .../drafter-auf/checkpoint-006280` (4 prompts, 1 per set):

| Set | auf strict rounds | pinned strict rounds | auf strict output = pinned strict output | auf delta-4 rounds | admissions |
|---|---:|---:|---|---:|---:|
| gsm8k 0 | 39 | 43 | yes | 29 | 7 |
| humaneval 0 | 73 | 73 | yes | 66 | 12 |
| math500 0 | 51 | 52 | yes | 42 | 10 |
| mbpp 0 | 76 | 81 | yes | 49 | 11 |

The manifest records the drafter path and its sha256 (ff7ca83407ff...).
Smoke outputs: `$O/smoke-B/harness/`. They are not arm folders of the plan.

## Full fine-tune of the target on any JSONL file (the T3 recipe; for F1)

Added 2026-10-28 22:20 UTC / 2026-10-29 03:50 IST by agent B.

Input JSONL: one line per example with `input_ids` (the prompt, chat template applied, as the full-set
harness builds it) and `output_ids` (the response, stop token included). The loss is cross-entropy on
`output_ids` only (token mean per optimizer step). Rows longer than `--max-context` (default 1536 tokens)
are dropped and counted.

```bash
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
O=$R/target-drift/results/overnight-1029
M=$R/models/target-drift/overnight-1029
NAME=F1-oldfull                      # the output folder name
DATA=/path/to/train.jsonl
cd $R/target-drift
$R/run703-locked.sh $O/logs/train-$NAME.log scripts/ov_t_train.py --data $DATA --mode full \
    --lr 1e-5 --epochs 2 --accum 8 --out $M/$NAME --log-dir $O/train/$NAME
```

- Recipe: all 36 decoder layers train; embeddings, final norm and lm_head stay frozen; FP32 master
  weights with fused AdamW (betas 0.9/0.99, no weight decay); BF16 compute; gradient checkpointing;
  8 sequences per optimizer step; 10 warmup steps, then cosine to 10 % of the peak; clip 1.0; seed 17.
- Output: a full BF16 HF checkpoint in `$M/$NAME` (about 8 GB) and `training-record.json` (written last;
  a finished run is not trained again). Log: `$O/train/$NAME/training-log.jsonl`.
- Smoke on praj: 3 steps on 12 rows, peak 61.8 GiB, about 1.1 s per step of 8 sequences. It needs the
  GPU alone (the lock gives that).
- Full-set evaluation of the result: `scripts/vd_v1_fullset.py --arms strict --arm-labels $NAME
  --target-checkpoint $M/$NAME --output-dir $O/fullset` (3 shards as above).
