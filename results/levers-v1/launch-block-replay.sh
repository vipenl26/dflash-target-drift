#!/bin/bash
# Block replay chain (24 October 2026). Usage: launch-block-replay.sh WAIT_PID [GATE_HOURS]
# Builds the two block caches (96 development prompts; 32 prompts x 5 official benchmark sets, first turns)
# with the original target, replays every feature-invariant adapter against them, and writes
# results/levers-v1/block-replay/summary.md. Waits for WAIT_PID, then for the shared-GPU memory gate.
set -euo pipefail
WAIT=${1:?pid to wait for}; HOURS=${2:-72}
ROOT=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
nohup bash -c "while kill -0 $WAIT 2>/dev/null; do sleep 30; done; exec $PY $ROOT/scripts/run_jobs.py --jobs $ROOT/results/levers-v1/jobs-block-replay.json --hours $HOURS" >> $ROOT/results/levers-v1/block-replay.out 2>&1 &
echo $!
