#!/bin/bash
# guarded-rl-v1 (line 16) on friday (RTX 3090 24 GB, SHARED GPU). Prepared 2026-11-30 (IST). NOT RUN.
# Launch only after the user approves. Method and files: results/guarded-rl-v1/README.md.
#
# What: on-policy RL (group baseline) of a LoRA on the target Qwen3-4B, start adapter d5-target-sft/g8k0.
#   Reward r = correct * (1 + lam * ln(tpr)); a wrong or cut answer scores 0. Script: scripts/guarded_rl.py.
#
# Launch (from any folder; the script detaches itself with setsid nohup and returns):
#   SMOKE=1 bash results/guarded-rl-v1/run-friday.sh     smoke: 2 steps, P 2, G 4, max_new 256, 8 dev prompts
#   bash results/guarded-rl-v1/run-friday.sh             full run (configs/guarded-rl-v1.json, 300 steps)
#   Settings: RUN (folder name; default smoke / main), WANDB (0/1; default 0 for the smoke, 1 for the full run),
#   NEED_MIB (free GPU memory before start; default 12000 smoke, 18000 full = config min_free_mib),
#   WAIT_HOURS (wait for free memory at most this long, default 24), OOM_RETRIES (default 3).
#   Extra arguments go to the trainer, for example --set sampler_batch=8 or --init-adapter none.
#   PRINT=1: print the trainer command and stop. DRY=1: CPU dry run of the data and the plan (no GPU, no model).
# Outputs: adapter /home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/$RUN
#          logs    /home/vipen/Documents/viplol/logs/guarded-rl-v1/$RUN (run.out, training-log.jsonl, dev/)
# Watch:   tail -f $LOG_DIR/run.out ; tail -n 1 $LOG_DIR/training-log.jsonl
# Stop:    touch results/guarded-rl-v1/STOP      (clean: the trainer ends after the current step, writes ckpt-latest
#                                                and removes the STOP file)
#          kill -TERM $(cat $LOG_DIR/train.pid)  (the same, by signal)
#          kill $(cat $LOG_DIR/run.pid)          (only the wrapper, while it waits for free memory)
# Resume:  run this file again with the same settings; the trainer continues from $OUT/ckpt-latest.
# Exit codes of the trainer: 0 done or stopped, 2 config differs from the checkpoint, 3 low free GPU memory at start,
#   75 CUDA out of memory (ckpt-latest has the last finished step). On 3 or 75 this wrapper waits for free memory
#   again and starts the trainer again, at most OOM_RETRIES times. It never acts on other processes.
L=/home/vipen/Documents/viplol
TD=$L/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python   # conda env viplol
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
  RUN=${RUN:-smoke}
  NEED_MIB=${NEED_MIB:-12000}
  WANDB=${WANDB:-0}
  SETS=(prompts_per_step=2 samples_per_prompt=4 max_new=256 dev_limit=8 dev_max_new=256 steps=2 dev_every=2
        ckpt_every=1 min_free_mib=$NEED_MIB)
else
  RUN=${RUN:-main}
  NEED_MIB=${NEED_MIB:-18000}
  WANDB=${WANDB:-1}
  SETS=(min_free_mib=$NEED_MIB)
fi
OUT=$L/models/target-drift/guarded-rl-v1/$RUN
LOG_DIR=$L/logs/guarded-rl-v1/$RUN
STOP_FILE=$TD/results/guarded-rl-v1/STOP
WAIT_HOURS=${WAIT_HOURS:-24}
OOM_RETRIES=${OOM_RETRIES:-3}
POLL_SECONDS=60
ARGS=(train --run "$RUN" --out "$OUT" --log-dir "$LOG_DIR" --set "${SETS[@]}")
[ "$WANDB" = 1 ] && ARGS+=(--wandb)
export PYTHONPATH=$TD/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null | head -1 | tr -d ' '; }

if [ "${PRINT:-0}" = 1 ]; then
  printf '%q ' "$PY" scripts/guarded_rl.py "${ARGS[@]}" "$@"; echo; exit 0
fi
if [ "${DRY:-0}" = 1 ]; then
  cd "$TD" || exit 1
  exec env CUDA_VISIBLE_DEVICES= "$PY" scripts/guarded_rl.py dry-run --set "${SETS[@]}"
fi

if [ "${GRL_INNER:-0}" != 1 ]; then
  # Outer part: checks, then start the inner part detached.
  if [ -f "$OUT/training-record.json" ]; then
    echo "[$(stamp)] REFUSED: $OUT is complete (training-record.json exists)"; exit 1
  fi
  for F in "$PY" "$L/data/target-drift/guarded-rl-v1/train.jsonl" "$L/data/target-drift/guarded-rl-v1/dev.jsonl" \
           "$L/models/Qwen3-4B/config.json" "$L/models/Qwen3-4B-DFlash-b16/model.safetensors" \
           "$L/models/target-drift/d5-target-sft/g8k0/adapter_model.safetensors" /usr/bin/bwrap; do
    if [ ! -e "$F" ]; then echo "[$(stamp)] REFUSED: input missing: $F"; exit 1; fi
  done
  mkdir -p "$LOG_DIR"
  if [ -f "$LOG_DIR/run.pid" ] && kill -0 "$(cat "$LOG_DIR/run.pid")" 2>/dev/null; then
    echo "[$(stamp)] REFUSED: the wrapper of run $RUN runs already (pid $(cat "$LOG_DIR/run.pid"))"; exit 1
  fi
  if [ -f "$STOP_FILE" ]; then
    rm -f "$STOP_FILE"
    echo "[$(stamp)] removed an old STOP file ($STOP_FILE)" | tee -a "$LOG_DIR/run.out"
  fi
  echo "[$(stamp)] launch run=$RUN smoke=$SMOKE need=${NEED_MIB}MiB wandb=$WANDB out=$OUT args=$*" >> "$LOG_DIR/run.out"
  GRL_INNER=1 setsid nohup bash "$0" "$@" >> "$LOG_DIR/run.out" 2>&1 < /dev/null &
  echo $! > "$LOG_DIR/run.pid"
  echo "[$(stamp)] started the wrapper, pid $(cat "$LOG_DIR/run.pid"); log $LOG_DIR/run.out"
  exit 0
fi

# Inner part (detached): one GPU job of this line at a time; wait for free memory; start; retry on 3 / 75.
exec 9> "$L/logs/guarded-rl-v1/gpu.lock"
if ! flock -n 9; then echo "[$(stamp)] another guarded-rl-v1 run holds the GPU lock; stop"; exit 1; fi
cd "$TD" || exit 1
retries=0
while true; do
  waited=0
  while true; do
    free=$(free_mib)
    if [[ "$free" =~ ^[0-9]+$ ]] && [ "$free" -ge "$NEED_MIB" ]; then break; fi
    if [ $((waited % 600)) -eq 0 ]; then
      echo "[$(stamp)] waiting: GPU 0 has ${free:-unknown} MiB free, need $NEED_MIB MiB (waited ${waited} s)"
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null
    fi
    if [ "$waited" -ge $((WAIT_HOURS * 3600)) ]; then
      echo "[$(stamp)] GPU memory did not become free in $WAIT_HOURS h; stop (run this file again later)"; exit 6
    fi
    if [ -f "$STOP_FILE" ]; then
      rm -f "$STOP_FILE"; echo "[$(stamp)] STOP file found while waiting; removed it; stop"; exit 0
    fi
    sleep $POLL_SECONDS
    waited=$((waited + POLL_SECONDS))
  done
  echo "[$(stamp)] start trainer: free ${free} MiB; $PY scripts/guarded_rl.py ${ARGS[*]} $*"
  "$PY" scripts/guarded_rl.py "${ARGS[@]}" "$@" &
  echo $! > "$LOG_DIR/train.pid"
  wait $!
  code=$?
  echo "[$(stamp)] trainer exit $code"
  if [ $code -eq 0 ]; then
    if [ -f "$OUT/training-record.json" ]; then echo "[$(stamp)] run $RUN complete: $OUT"
    else echo "[$(stamp)] run $RUN stopped before the end; run this file again to continue"; fi
    exit 0
  fi
  if [ $code -eq 3 ] || [ $code -eq 75 ]; then
    retries=$((retries + 1))
    if [ $retries -gt "$OOM_RETRIES" ]; then
      echo "[$(stamp)] exit $code for the $retries. time (limit $OOM_RETRIES); stop. Run this file again later."
      exit $code
    fi
    echo "[$(stamp)] exit $code (3 = low free memory, 75 = CUDA out of memory); retry $retries of $OOM_RETRIES after a wait"
    sleep 300
    continue
  fi
  echo "[$(stamp)] trainer failed (exit $code); stop. See the log above."
  exit $code
done
