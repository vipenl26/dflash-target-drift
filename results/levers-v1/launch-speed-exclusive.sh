#!/bin/bash
# Speed evaluations in an exclusive window. Usage: launch-speed-exclusive.sh [WAIT_PID] [MAX_LOAD] [GATE_HOURS]
# Each job starts only after three consecutive polls with no other GPU compute process, GPU utilization <= 5%,
# <= 1.5 GiB used, and 1-minute load average <= MAX_LOAD (default 4). Any tenant that appears during a job is
# recorded in that job's end event as contaminated=true (results/levers-v1/speed-exclusive.out).
set -euo pipefail
WAIT=${1:-0}; MAXLOAD=${2:-4}; HOURS=${3:-48}
ROOT=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
nohup bash -c "while [ $WAIT -gt 0 ] && kill -0 $WAIT 2>/dev/null; do sleep 30; done; exec $PY $ROOT/scripts/run_jobs.py --exclusive --max-load $MAXLOAD --hours $HOURS --jobs $ROOT/results/levers-v1/jobs-speed-exclusive.json" > $ROOT/results/levers-v1/speed-exclusive.out 2>&1 &
echo "speed-exclusive chain pid $! (waits for pid $WAIT, then for an exclusive GPU; gate open for $HOURS h)"
