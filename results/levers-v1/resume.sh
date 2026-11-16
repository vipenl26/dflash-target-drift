#!/bin/bash
# Resume the levers-v1 round-3 chains after the user-requested stop of 2026-10-21.
# Usage: resume.sh            -> overnight chain now (completed jobs are skipped by their done markers;
#                                the official-format collection resumes by prompt id), then the exclusive
#                                speed chain behind it.
#        resume.sh speed-only -> only the exclusive speed chain (needs results/levers-v1/final-selection.json).
set -euo pipefail
ROOT=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
MODE=${1:-all}
if [ "$MODE" = "all" ]; then
  nohup $PY $ROOT/scripts/run_jobs.py --jobs $ROOT/results/levers-v1/jobs-final.json --hours 30 >> $ROOT/results/levers-v1/final.out 2>&1 &
  FINAL=$!
  echo "overnight chain resumed, pid $FINAL (log results/levers-v1/final.out)"
  bash $ROOT/results/levers-v1/launch-speed-exclusive.sh $FINAL 4 48
else
  bash $ROOT/results/levers-v1/launch-speed-exclusive.sh 0 4 48
fi
