#!/bin/bash
# d5 target SFT (streaming) on friday (RTX 3090 24 GB). Prepared 2026-11-18 IST. Do not start it without the
# approval of the user.
#
# What: LoRA SFT of the target (Qwen3-4B, preset sld_narrow64_lora: r64, layers 34-35) on the delta-4 rollouts of
#   run dflash5-pinned-delta4. Epoch 1 trains on the rows while praj still writes them (the friday copy loop
#   logs/dflash10/pull-praj-pinned.sh brings them every 15 min); epoch 2 is a shuffle of all rows of epoch 1.
#   Script: scripts/d5_target_stream_sft.py (the docstring gives the full recipe).
# Launch:  bash results/d5-target-sft/run-friday.sh            (from the target-drift folder)
#   Extra arguments go to the script, for example --drop-cut. RUN_NAME, OUT and LOG_DIR change the defaults.
# Watch:   tail -f /home/vipen/Documents/viplol/logs/d5-target-sft/train.out
#          tail -1 /home/vipen/Documents/viplol/logs/d5-target-sft/training-log.jsonl
# Stop:    kill -TERM $(cat /home/vipen/Documents/viplol/logs/d5-target-sft/train.pid)
#          (the script writes ckpt-latest, then stops)
# Resume:  run this script again with the same arguments; the trainer continues from <out>/ckpt-latest.
L=/home/vipen/Documents/viplol
TD=$L/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python   # conda env viplol
RUN_NAME=${RUN_NAME:-d5-target-sft-stream}
OUT=${OUT:-$L/models/target-drift/d5-target-sft/stream}
LOG_DIR=${LOG_DIR:-$L/logs/d5-target-sft}
NEED_MIB=16384
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }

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
export PYTHONPATH=$TD/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(stamp)] start run=$RUN_NAME out=$OUT gpu_free=${free}MiB args=$*" >> "$LOG_DIR/train.out"
setsid nohup "$PY" scripts/d5_target_stream_sft.py --run-name "$RUN_NAME" --out "$OUT" --log-dir "$LOG_DIR" "$@" \
    >> "$LOG_DIR/train.out" 2>&1 < /dev/null &
echo $! > "$LOG_DIR/train.pid"
echo "[$(stamp)] started pid $(cat "$LOG_DIR/train.pid"); log $LOG_DIR/train.out"
