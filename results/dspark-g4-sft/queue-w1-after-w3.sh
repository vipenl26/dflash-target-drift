#!/bin/bash
# Queue the plain control (DRAFTER_WEIGHT=1) after the W = 3 run. User 2026-11-28 ~01:25 IST: "Queue W=1 after".
#
# What: wait until the W = 3 trainer (pid in logs/dspark-g4-sft/train.pid) stops. If the W = 3 run is complete
#   (models/target-drift/dspark-g4-sft/w3/training-record.json exists), wait for >= 16 GiB free GPU memory, then start
#   run-friday.sh with DRAFTER_WEIGHT=1 (same data, recipe, seed and eval rows; only the weight changes).
#   If the W = 3 run stopped without its training record (crash or manual stop), do NOT start W = 1 (the W = 3 resume
#   must have the GPU); write the reason in the log and stop.
# Launch:  setsid nohup bash results/dspark-g4-sft/queue-w1-after-w3.sh > /dev/null 2>&1 < /dev/null &
# Log:     /home/vipen/Documents/viplol/logs/dspark-g4-sft-w1/queue.log   (pid in queue.pid)
# Cancel:  kill $(cat /home/vipen/Documents/viplol/logs/dspark-g4-sft-w1/queue.pid)
# PRINT=1: print what it would do and stop.
L=/home/vipen/Documents/viplol
TD=$L/target-drift
W3_PID_FILE=$L/logs/dspark-g4-sft/train.pid
W3_RECORD=$L/models/target-drift/dspark-g4-sft/w3/training-record.json
W1_LOG_DIR=$L/logs/dspark-g4-sft-w1
NEED_MIB=16384
GPU_WAIT_HOURS=${GPU_WAIT_HOURS:-24}
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }
W1_ENV=(DRAFTER_WEIGHT=1 RUN_NAME=dspark-g4-sft-w1 OUT=$L/models/target-drift/dspark-g4-sft/w1 LOG_DIR=$W1_LOG_DIR)

mkdir -p "$W1_LOG_DIR"
log() { echo "[$(stamp)] $*" >> "$W1_LOG_DIR/queue.log"; [ "${PRINT:-0}" = 1 ] && echo "[$(stamp)] $*"; }

w3_pid=$(cat "$W3_PID_FILE" 2>/dev/null)
if [ "${PRINT:-0}" = 1 ]; then
  echo "W = 3 pid: ${w3_pid:-none} (running: $(kill -0 "$w3_pid" 2>/dev/null && echo yes || echo no))"
  echo "W = 3 record: $W3_RECORD (exists: $([ -f "$W3_RECORD" ] && echo yes || echo no))"
  echo "Then: cd $TD && env ${W1_ENV[*]} bash results/dspark-g4-sft/run-friday.sh"
  cd "$TD" && env "${W1_ENV[@]}" PRINT=1 bash results/dspark-g4-sft/run-friday.sh
  exit 0
fi

echo $$ > "$W1_LOG_DIR/queue.pid"
log "queue start (pid $$); waiting for the W = 3 trainer pid ${w3_pid:-none} to stop"
while [ -n "$w3_pid" ] && kill -0 "$w3_pid" 2>/dev/null; do sleep 60; done
log "W = 3 trainer stopped"
if [ ! -f "$W3_RECORD" ]; then
  log "NOT STARTED: $W3_RECORD is missing (W = 3 did not finish); W = 1 waits for a new decision"
  rm -f "$W1_LOG_DIR/queue.pid"; exit 1
fi
log "W = 3 complete ($W3_RECORD); waiting for >= $NEED_MIB MiB free GPU memory (at most $GPU_WAIT_HOURS h)"
deadline=$(( $(date +%s) + GPU_WAIT_HOURS * 3600 ))
while :; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null | head -1)
  [ -n "$free" ] && [ "$free" -ge $NEED_MIB ] && break
  if [ "$(date +%s)" -ge "$deadline" ]; then
    log "NOT STARTED: GPU 0 had < $NEED_MIB MiB free for $GPU_WAIT_HOURS h (last ${free:-unknown} MiB)"
    rm -f "$W1_LOG_DIR/queue.pid"; exit 1
  fi
  sleep 120
done
sleep 30   # let the W = 3 process release the GPU and the files fully
cd "$TD" || exit 1
log "starting W = 1: env ${W1_ENV[*]} bash results/dspark-g4-sft/run-friday.sh (GPU free ${free} MiB)"
env "${W1_ENV[@]}" bash results/dspark-g4-sft/run-friday.sh >> "$W1_LOG_DIR/queue.log" 2>&1
log "run-friday.sh exit $?"
rm -f "$W1_LOG_DIR/queue.pid"
