#!/bin/bash
# guarded-rl-v1 (line 16) on praj (RTX PRO 6000 Blackwell 96 GB, inside Slurm job $DF_JOB). Prepared 2026-11-30 IST.
# Launch only after the user approves. Method: results/guarded-rl-v1/README.md, docs/guarded-rl-plan-2026-11-30.md.
# Run ON praj (after results/guarded-rl-v1/push-to-praj.sh on friday):
#   SMOKE=1 bash $R/target-drift/results/guarded-rl-v1/run-praj.sh   smoke: 2 steps, P 3 (math, gsm8k, mbpp), G 4,
#                                                                    max_new 256, 8 dev prompts
#   bash $R/target-drift/results/guarded-rl-v1/run-praj.sh           full run (configs/guarded-rl-v1.json)
# The script detaches itself (setsid nohup) and returns.
#
# MBPP: praj has no bwrap, and the kernel does not allow unprivileged user namespaces, so the MBPP sandbox cannot run
# here. Model code never runs outside the sandbox. Two modes:
#   MBPP=bridge (default): the full domain mix of the config (math 0.40, gsm8k 0.35, mbpp 0.25). The trainer writes
#     the MBPP answers to $LOG_DIR/bridge/to-grade/; the bridge on friday grades them in bwrap and writes
#     $LOG_DIR/bridge/graded/ (README.md, section "MBPP grading bridge"). START THE BRIDGE ON FRIDAY FIRST, with the
#     same SMOKE / RUN:  SMOKE=1 bash results/guarded-rl-v1/bridge-friday.sh   (or: bash ...bridge-friday.sh)
#     The trainer stops with exit 4 when the bridge does not answer the handshake (30 min) or 3 files in a row
#     (15 min each); then this wrapper stops too.
#   MBPP=none: no MBPP in training (math 0.55, gsm8k 0.45, mbpp 0); the dev MBPP rows show as grader errors (score 0).
#
# Settings: RUN (default: smoke-bridge for SMOKE=1 MBPP=bridge, smoke for SMOKE=1 MBPP=none, else main; the old
#   "smoke" run on praj is complete), DF_JOB (default 1526), MBPP (bridge or none; default bridge), WANDB (default 0),
#   NEED_MIB (free GPU memory before start; default 12000 smoke, 45000 full), SAMPLER_BATCH (full run, default 64),
#   WAIT_HOURS (default 24),
#   OOM_RETRIES (default 3). Extra arguments go to the trainer, for example --set sampler_batch=32.
#   PRINT=1: print the trainer command and stop.
# GPU: one process, srun --overlap into job $DF_JOB, under the shared praj GPU lock
#   ($R/target-drift/results/overnight-1029/gpu.lock, the same lock as results/dflash10-rollouts/run-gpu-locked.sh).
# Outputs: adapter $R/models/target-drift/guarded-rl-v1/$RUN; logs $R/logs/guarded-rl-v1/$RUN (run.out, train.log,
#   training-log.jsonl, dev/). Copy back to friday with results/guarded-rl-v1/pull-from-praj.sh; friday keeps the
#   master copy.
# Stop: touch $R/target-drift/results/guarded-rl-v1/STOP (the trainer ends after the current step and saves).
# Resume: run this file again with the same settings.
R=/data/group_ravi/users/pratyush.jena/misc/flowday
TD=$R/target-drift
PY=${DR_PY:-/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python}
JOB=${DF_JOB:-1526}
LOCK=$TD/results/overnight-1029/gpu.lock
SMOKE=${SMOKE:-0}
MBPP=${MBPP:-bridge}
case "$MBPP" in bridge|none) ;; *) echo "MBPP must be bridge or none, not '$MBPP'"; exit 1;; esac
if [ "$SMOKE" = 1 ]; then
  if [ "$MBPP" = bridge ]; then
    RUN=${RUN:-smoke-bridge}
    P=3   # the deficit rule draws math, gsm8k, mbpp in each step (dry-run.txt shows the domains of the steps)
  else
    RUN=${RUN:-smoke}
    P=2
  fi
  NEED_MIB=${NEED_MIB:-12000}
  WANDB=${WANDB:-0}
  SETS=(prompts_per_step=$P samples_per_prompt=4 max_new=256 dev_limit=8 dev_max_new=256 steps=2 dev_every=2
        ckpt_every=1 min_free_mib=$NEED_MIB)
else
  RUN=${RUN:-main}
  NEED_MIB=${NEED_MIB:-45000}
  WANDB=${WANDB:-0}   # praj compute node: no wandb by default; training-log.jsonl keeps every value
  # 96 GB card: all 64 samples of a step in one sampler batch (estimate: peak about 36 GiB).
  SETS=(min_free_mib=$NEED_MIB sampler_batch=${SAMPLER_BATCH:-64})
fi
if [ "$MBPP" = bridge ]; then
  SETS+=(mbpp_grader=bridge)   # bridge folder: config bridge_dir = null -> $LOG_DIR/bridge
else
  SETS+=('domain_mix={"math":0.55,"gsm8k":0.45,"mbpp":0}')
fi
OUT=$R/models/target-drift/guarded-rl-v1/$RUN
LOG_DIR=$R/logs/guarded-rl-v1/$RUN
STOP_FILE=$TD/results/guarded-rl-v1/STOP
WAIT_HOURS=${WAIT_HOURS:-24}
OOM_RETRIES=${OOM_RETRIES:-3}
ARGS=(train --run "$RUN" --out "$OUT" --log-dir "$LOG_DIR" --set "${SETS[@]}")
[ "$WANDB" = 1 ] && ARGS+=(--wandb)
export PYTHONPATH=$R/pylibs:$TD/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }
gpu_free() { srun --jobid=$JOB --overlap --gres=gpu:96g:1 -N1 -n1 \
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
if [ "${PRINT:-0}" = 1 ]; then
  printf '%q ' srun --jobid=$JOB --overlap --gres=gpu:96g:1 -N1 -n1 "$PY" scripts/guarded_rl.py "${ARGS[@]}" "$@"; echo
  exit 0
fi
if [ "${GRL_INNER:-0}" != 1 ]; then
  # Outer part: checks, then start the inner part detached.
  st=$(squeue -j $JOB -h -o %T 2>/dev/null)
  [ "$st" = RUNNING ] || { echo "[$(stamp)] REFUSED: Slurm job $JOB is not RUNNING ($st)"; exit 1; }
  if [ -f "$OUT/training-record.json" ]; then
    echo "[$(stamp)] REFUSED: $OUT is complete (training-record.json exists)"; exit 1
  fi
  for F in "$PY" "$TD/scripts/guarded_rl.py" "$TD/configs/guarded-rl-v1.json" \
           "$R/data/target-drift/guarded-rl-v1/train.jsonl" "$R/data/target-drift/guarded-rl-v1/dev.jsonl" \
           "$R/models/Qwen3-4B/config.json" "$R/models/Qwen3-4B-DFlash-b16/model.safetensors" \
           "$R/models/target-drift/d5-target-sft/g8k0/adapter_model.safetensors"; do
    [ -e "$F" ] || { echo "[$(stamp)] REFUSED: input missing: $F"; exit 1; }
  done
  mkdir -p "$LOG_DIR" "$(dirname "$LOCK")"
  if [ -f "$LOG_DIR/run.pid" ] && kill -0 "$(cat "$LOG_DIR/run.pid")" 2>/dev/null; then
    echo "[$(stamp)] REFUSED: the wrapper of run $RUN runs already (pid $(cat "$LOG_DIR/run.pid"))"; exit 1
  fi
  # CPU check of the data and the plan (no GPU, no model).
  ( cd "$TD" && CUDA_VISIBLE_DEVICES= "$PY" scripts/guarded_rl.py dry-run --set "${SETS[@]}" ) > "$LOG_DIR/dry-run.txt" 2>&1 \
    || { echo "[$(stamp)] REFUSED: dry-run failed, see $LOG_DIR/dry-run.txt"; exit 1; }
  if [ -f "$STOP_FILE" ]; then
    rm -f "$STOP_FILE"; echo "[$(stamp)] removed an old STOP file ($STOP_FILE)" | tee -a "$LOG_DIR/run.out"
  fi
  echo "[$(stamp)] launch run=$RUN smoke=$SMOKE mbpp=$MBPP job=$JOB need=${NEED_MIB}MiB wandb=$WANDB out=$OUT args=$*" \
    >> "$LOG_DIR/run.out"
  GRL_INNER=1 SMOKE=$SMOKE RUN=$RUN MBPP=$MBPP WANDB=$WANDB NEED_MIB=$NEED_MIB setsid nohup bash "$0" "$@" \
    >> "$LOG_DIR/run.out" 2>&1 < /dev/null &
  echo $! > "$LOG_DIR/run.pid"
  echo "[$(stamp)] started the wrapper, pid $(cat "$LOG_DIR/run.pid"); log $LOG_DIR/run.out"
  if [ "$MBPP" = bridge ]; then
    echo "[$(stamp)] MBPP=bridge: the bridge on friday must run for RUN=$RUN (remote folder $LOG_DIR/bridge):"
    echo "    on friday: SMOKE=$SMOKE RUN=$RUN bash /home/vipen/Documents/viplol/target-drift/results/guarded-rl-v1/bridge-friday.sh"
  fi
  exit 0
fi
# Inner part (detached): take the praj GPU lock, wait for free memory, start the trainer, retry on exit 3 / 75.
cd "$TD" || exit 1
exec 9> "$LOCK"
echo "[$(stamp)] waiting for the praj GPU lock ($LOCK)"
flock 9
echo "[$(stamp)] GPU lock held"
retries=0
while true; do
  waited=0
  while true; do
    free=$(gpu_free)
    if [[ "$free" =~ ^[0-9]+$ ]] && [ "$free" -ge "$NEED_MIB" ]; then break; fi
    if [ $((waited % 600)) -eq 0 ]; then
      echo "[$(stamp)] waiting: GPU has ${free:-unknown} MiB free, need $NEED_MIB MiB (waited ${waited} s)"
    fi
    if [ "$waited" -ge $((WAIT_HOURS * 3600)) ]; then
      echo "[$(stamp)] GPU memory did not become free in $WAIT_HOURS h; stop (run this file again later)"; exit 6
    fi
    if [ -f "$STOP_FILE" ]; then rm -f "$STOP_FILE"; echo "[$(stamp)] STOP file found while waiting; stop"; exit 0; fi
    sleep 60
    waited=$((waited + 60))
  done
  echo "[$(stamp)] start trainer: free ${free} MiB"
  srun --jobid=$JOB --overlap --gres=gpu:96g:1 -N1 -n1 "$PY" scripts/guarded_rl.py "${ARGS[@]}" "$@" \
    >> "$LOG_DIR/train.log" 2>&1
  code=$?
  echo "[$(stamp)] trainer exit $code"
  if [ $code -eq 0 ]; then
    if [ -f "$OUT/training-record.json" ]; then echo "[$(stamp)] run $RUN complete: $OUT"
    else echo "[$(stamp)] run $RUN stopped before the end; run this file again to continue"; fi
    exit 0
  fi
  if [ $code -eq 3 ] || [ $code -eq 75 ]; then
    retries=$((retries + 1))
    if [ $retries -gt "$OOM_RETRIES" ]; then echo "[$(stamp)] exit $code, retry limit reached; stop"; exit $code; fi
    echo "[$(stamp)] exit $code (3 = low free memory, 75 = CUDA out of memory); retry $retries of $OOM_RETRIES in 5 min"
    sleep 300
    continue
  fi
  if [ $code -eq 4 ]; then
    echo "[$(stamp)] exit 4: the MBPP bridge did not answer (handshake, or 3 files in a row). ckpt-latest has the last"
    echo "    finished step. Check the bridge on friday ($LOG_DIR/bridge, bridge-friday.sh), then run this file again."
    exit 4
  fi
  echo "[$(stamp)] trainer failed (exit $code); stop. See $LOG_DIR/train.log"
  exit $code
done
