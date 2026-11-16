#!/bin/bash
# Rank-64 simple-drift rerun (25 October 2026). The first attempt failed on a config key ("note") that LoraConfig rejects.
# Usage: launch-r64.sh WAIT_PID [GATE_HOURS=24]. Waits for WAIT_PID, then runs jobs-r64.json behind the shared-GPU memory gate.
set -euo pipefail
WAIT=$1; HOURS=${2:-24}
ROOT=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
nohup bash -c "while kill -0 $WAIT 2>/dev/null; do sleep 30; done; exec $PY $ROOT/scripts/run_jobs.py --jobs $ROOT/results/levers-v1/jobs-r64.json --hours $HOURS" >> $ROOT/results/levers-v1/r64.out 2>&1 &
echo $!
