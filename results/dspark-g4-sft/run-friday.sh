#!/bin/bash
# Prepared 2026-11-26 (IST). W = 3 run started 2026-11-28 01:15 IST (user yes).
#
# What: weighted-loss LoRA SFT of the target (Qwen3-4B, preset sld_narrow64_lora: r64, layers 34-35, the line-13
#   recipe) on the gap-4 DSpark rollouts (run dspark-g4-p30, rule configs/vd-v1/sweep-g4-p30.json). The drafter-only
#   tokens (admitted draft tokens that are not the target argmax) have loss weight DRAFTER_WEIGHT (default 3); the
#   other response tokens have weight 1. User 2026-11-26: "we will give more weigh to drafter-only tokens".
#   Rows cut at the 2,048 cap (--drop-cut) and loop rows (--drop-loops) are not trained.
#   Script: scripts/d5_target_stream_sft.py (docstring: recipe and the weighted loss). README.md in this folder.
# Launch:  bash results/dspark-g4-sft/run-friday.sh           (from the target-drift folder; GPU 0 needs >= 16 GiB free)
#   Plain control: DRAFTER_WEIGHT=1 RUN_NAME=dspark-g4-sft-w1 OUT=$L/models/target-drift/dspark-g4-sft/w1 \
#                  LOG_DIR=$L/logs/dspark-g4-sft-w1 bash results/dspark-g4-sft/run-friday.sh
#   DRY=1: CPU dry run of the data (no GPU check, no model). PRINT=1: print the command, start nothing.
#   Extra arguments go to the script (for example --expected-rows N or --max-steps N).
# Watch:   tail -f $LOG_DIR/train.out ; tail -n 1 $LOG_DIR/training-log.jsonl
# Stop:    kill -TERM $(cat $LOG_DIR/train.pid)        (the script writes ckpt-latest, then stops)
# Resume:  run this script again with the same settings; the trainer continues from $OUT/ckpt-latest.
# Epoch 1 reads the shards while the rollout still writes them; it ends after the "chain end" line of the gap-4 collect
# chain (CHAIN_AFTER: after the preflight-only chain end of 03:22:37 IST, before the collect chain start 03:22:41 IST).
L=/home/vipen/Documents/viplol
TD=$L/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python   # conda env viplol
DRAFTER_WEIGHT=${DRAFTER_WEIGHT:-3}
RUN_NAME=${RUN_NAME:-dspark-g4-sft-w3}
OUT=${OUT:-$L/models/target-drift/dspark-g4-sft/w3}
LOG_DIR=${LOG_DIR:-$L/logs/dspark-g4-sft}
SHARDS="$L/data/target-drift/dspark-g4-p30/shards/rollouts.shard*of2.jsonl"
PROMPTS=$L/data/target-drift/dflash5-v1/prompts.jsonl
CHAIN_LOG=$L/logs/dspark-g4-p30/chain.log
CHAIN_AFTER='[2026-11-25 21:52:40'   # the chain log stamps are UTC first: 21:52:40 UTC = 26 Nov 03:22:40 IST
NEED_MIB=16384
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }

ARGS=(--shards "$SHARDS" --prompts "$PROMPTS" --chain-log "$CHAIN_LOG" --chain-after "$CHAIN_AFTER" --pull-log ''
      --drop-cut --drop-loops --drafter-weight "$DRAFTER_WEIGHT" --wandb-group dspark-g4-sft)
export PYTHONPATH=$TD/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "${PRINT:-0}" = 1 ]; then
  printf '%q ' "$PY" scripts/d5_target_stream_sft.py --run-name "$RUN_NAME" --out "$OUT" --log-dir "$LOG_DIR" \
      "${ARGS[@]}" "$@"; echo; exit 0
fi
if [ "${DRY:-0}" = 1 ]; then
  cd "$TD" || exit 1
  exec env CUDA_VISIBLE_DEVICES= "$PY" scripts/d5_target_stream_sft.py --dry-run "${ARGS[@]}" "$@"
fi
if [ -f "$OUT/training-record.json" ]; then
  echo "[$(stamp)] REFUSED: $OUT is complete (training-record.json exists)"; exit 1
fi
if [ -f "$LOG_DIR/train.pid" ] && kill -0 "$(cat "$LOG_DIR/train.pid")" 2>/dev/null; then
  echo "[$(stamp)] REFUSED: the trainer runs already (pid $(cat "$LOG_DIR/train.pid"))"; exit 1
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null | head -1)
if [ -z "$free" ] || [ "$free" -lt $NEED_MIB ]; then
  echo "[$(stamp)] REFUSED: GPU 0 has ${free:-unknown} MiB free; the trainer needs >= $NEED_MIB MiB (16 GB)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null
  exit 1
fi

mkdir -p "$LOG_DIR"
cd "$TD" || exit 1
echo "[$(stamp)] start run=$RUN_NAME out=$OUT drafter_weight=$DRAFTER_WEIGHT gpu_free=${free}MiB args=$*" \
    >> "$LOG_DIR/train.out"
setsid nohup "$PY" scripts/d5_target_stream_sft.py --run-name "$RUN_NAME" --out "$OUT" --log-dir "$LOG_DIR" \
    "${ARGS[@]}" "$@" >> "$LOG_DIR/train.out" 2>&1 < /dev/null &
echo $! > "$LOG_DIR/train.pid"
echo "[$(stamp)] started pid $(cat "$LOG_DIR/train.pid"); log $LOG_DIR/train.out"
