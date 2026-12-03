#!/bin/bash
# guarded-rl-v1 (line 16): start the MBPP grading bridge ON FRIDAY for a run on praj (MBPP=bridge). Prepared
# 2026-11-30 IST. Method: README.md, section "MBPP grading bridge"; code: scripts/grl_bridge.py.
#
# Start this BEFORE run-praj.sh on praj, with the same SMOKE / RUN:
#   SMOKE=1 bash results/guarded-rl-v1/bridge-friday.sh    bridge for the smoke run (RUN smoke-bridge)
#   bash results/guarded-rl-v1/bridge-friday.sh            bridge for the full run (RUN main)
# The script detaches the bridge (setsid nohup) and returns.
#
# What the bridge does (every POLL s, default 3): rsync praj:$REMOTE/to-grade/ and DONE to $LOCAL, grade each new or
# changed file in the bwrap sandbox (WORKERS sandboxes, default 8), write $LOCAL/graded/<name>.jsonl, rsync it to
# praj:$REMOTE/graded/. One ssh connection (ControlMaster). A network error is logged; the bridge tries again.
# It stops when the trainer writes $REMOTE/DONE (end of the run, or STOP file), when $LOCAL/STOP exists, or after
# MAX_IDLE_HOURS (default 12) without a new file (also while the run waits for the praj GPU: start it again then).
#
# Settings: SMOKE (0/1), RUN (default smoke-bridge for SMOKE=1, else main), POLL (3), WORKERS (8), MAX_IDLE_HOURS (12).
#   PRINT=1: print the bridge command and stop.
# Files:   $LOCAL = /home/vipen/Documents/viplol/logs/guarded-rl-v1/$RUN-praj-bridge
#          bridge.log (log, IST times), bridge.pid, to-grade/ (copy of praj), graded/ (results).
# Watch:   tail -f $LOCAL/bridge.log
# Stop:    touch $LOCAL/STOP      (the bridge ends after the current cycle)
#          kill $(cat $LOCAL/bridge.pid)
R=/data/group_ravi/users/pratyush.jena/misc/flowday
V=/home/vipen/Documents/viplol
TD=$V/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python   # conda env viplol
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then RUN=${RUN:-smoke-bridge}; else RUN=${RUN:-main}; fi
REMOTE=$R/logs/guarded-rl-v1/$RUN/bridge
LOCAL=$V/logs/guarded-rl-v1/$RUN-praj-bridge
LOGF=$LOCAL/bridge.log
PIDF=$LOCAL/bridge.pid
STOPF=$LOCAL/STOP
ARGS=(scripts/grl_bridge.py --remote-dir "$REMOTE" --local-dir "$LOCAL" --host praj --poll "${POLL:-3}"
      --workers "${WORKERS:-8}" --stop-file "$STOPF" --max-idle-hours "${MAX_IDLE_HOURS:-12}")
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }

if [ "${PRINT:-0}" = 1 ]; then
  printf '%q ' nice -n 5 "$PY" "${ARGS[@]}"; echo; exit 0
fi
[ -x /usr/bin/bwrap ] || { echo "[$(stamp)] REFUSED: /usr/bin/bwrap is missing; MBPP cannot be graded here"; exit 1; }
[ -x "$PY" ] || { echo "[$(stamp)] REFUSED: $PY is missing"; exit 1; }
mkdir -p "$LOCAL"
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "[$(stamp)] REFUSED: the bridge for run $RUN runs already (pid $(cat "$PIDF")); log $LOGF"; exit 1
fi
if ! ssh -o BatchMode=yes -o ConnectTimeout=30 praj true 2>/dev/null; then
  echo "[$(stamp)] REFUSED: ssh praj does not work from here; try again later"; exit 1
fi
if [ -f "$STOPF" ]; then rm -f "$STOPF"; echo "[$(stamp)] removed an old stop file ($STOPF)" | tee -a "$LOGF"; fi
cd "$TD" || exit 1
echo "[$(stamp)] launch bridge run=$RUN remote=praj:$REMOTE local=$LOCAL" >> "$LOGF"
setsid nohup nice -n 5 "$PY" "${ARGS[@]}" >> "$LOGF" 2>&1 < /dev/null &
echo $! > "$PIDF"
echo "[$(stamp)] started the MBPP bridge for run $RUN, pid $(cat "$PIDF"); log $LOGF"
echo "    now on praj: SMOKE=$SMOKE RUN=$RUN bash $R/target-drift/results/guarded-rl-v1/run-praj.sh"
