#!/bin/bash
# Simple-drift learning curve (24 October 2026), queued behind the shared-GPU memory gate.
# Order: reference pass on 96 dev prompts -> train/eval 25%, 50%, 100% of the pooled checked trajectories
# (plain cross-entropy, no KL anchor, general rollouts as extra CE examples) -> rank-64 variant at 100%.
# Then the armed final chain (jobs-final.json), then the exclusive speed chain.
# Each job starts only when >= 11.5 GiB of GPU memory is free; the allocator is capped and the watchdog
# kills our own job before another tenant is starved. Usage: launch-simple-drift.sh [GATE_HOURS]
set -euo pipefail
HOURS=${1:-96}
ROOT=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
cd $ROOT
nohup $PY scripts/run_jobs.py --jobs results/levers-v1/jobs-simple-drift.json --hours $HOURS >> results/levers-v1/simple-drift.out 2>&1 &
P1=$!
echo "simple-drift chain pid $P1 (log results/levers-v1/simple-drift.out, gate open $HOURS h)"
nohup bash -c "while kill -0 $P1 2>/dev/null; do sleep 30; done; exec $PY $ROOT/scripts/run_jobs.py --jobs $ROOT/results/levers-v1/jobs-final.json --hours 30" >> results/levers-v1/final.out 2>&1 &
P2=$!
echo "final chain pid $P2 waits for $P1 (log results/levers-v1/final.out)"
bash results/levers-v1/launch-speed-exclusive.sh $P2 4 48
echo "$P1 $P2" > results/levers-v1/simple-drift.pids
