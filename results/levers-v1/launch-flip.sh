#!/bin/bash
# Flip and protect (25 October 2026): three runs on the 100% simple-drift data, layer-34/35 rank 16.
# g2-l1: gap <= 2 nats, KL weight 1; g2-l4: gap <= 2, KL weight 4; all-l1: every deviation, KL weight 1.
# Each run: train, paired eval on 96 dev prompts, then block replay on both caches and the summary table.
# Usage: launch-flip.sh WAIT_PID [GATE_HOURS=36]. Waits for WAIT_PID, then runs jobs-flip.json behind the shared-GPU memory gate.
set -euo pipefail
WAIT=$1; HOURS=${2:-36}
ROOT=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
nohup bash -c "while kill -0 $WAIT 2>/dev/null; do sleep 30; done; exec $PY $ROOT/scripts/run_jobs.py --jobs $ROOT/results/levers-v1/jobs-flip.json --hours $HOURS" >> $ROOT/results/levers-v1/flip.out 2>&1 &
echo $!
