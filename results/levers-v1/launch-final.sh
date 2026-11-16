#!/bin/bash
# Usage: launch-final.sh WAIT_PID
# Final fresh-data round: two recipes (sft/narrow, pref/mid) on round-1 + fresh selections, paired evals,
# rule-based selection, official DFlash evaluator and full quality suites on the selection.
set -euo pipefail
WAIT=$1
ROOT=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
M=/home/vipen/Documents/viplol/models/target-drift/levers-v1
SEL1=results/levers-v1/sld-v1-collect-r1/selected.jsonl
SEL2=results/levers-v1/sld-v1-collect-fresh/selected.jsonl
REF=results/levers-v1/reference-dev.json
C='"--config", "configs/levers-v1.json"'
JOBS=$ROOT/results/levers-v1/jobs-final.json
{
echo '['
for spec in "sft narrow" "pref mid"; do
  set -- $spec; OBJ=$1; PRESET=$2; NAME=sld-v1-fresh-$OBJ-$PRESET
  cat <<JSON
 {"name": "train-$NAME", "args": ["scripts/train_sld.py", $C, "--run-name", "$NAME", "--selected", "$SEL1", "$SEL2",
   "--objective", "$OBJ", "--lora-preset", "$PRESET", "--skip-baseline-eval"],
  "done_marker": "$M/$NAME/best-checkpoint.json", "timeout_hours": 4.0, "memory_cap_gib": 14},
 {"name": "eval-$NAME", "args": ["scripts/eval_levers.py", $C, "--adapter", "$M/$NAME/adapter", "--reference-file", "$REF",
   "--output", "results/levers-v1/$NAME/paired-eval.json"],
  "done_marker": "results/levers-v1/$NAME/paired-eval.json", "timeout_hours": 1.5, "memory_cap_gib": 12},
JSON
done
cat <<JSON
 {"name": "report-final", "args": ["scripts/report_levers.py", $C], "timeout_hours": 0.2},
 {"name": "select-final", "args": ["scripts/select_final.py", "--candidates",
   "results/levers-v1/sld-v1-fresh-sft-narrow/paired-eval.json", "results/levers-v1/sld-v1-fresh-pref-mid/paired-eval.json",
   "results/levers-v1/sld-v1-r1/paired-eval.json", "results/levers-v1/sld-v1-pref-mid/paired-eval.json",
   "--output", "results/levers-v1/final-selection.json"], "timeout_hours": 0.1},
 {"name": "dflash-official-selected", "args": ["scripts/with_selected.py", "--selection", "results/levers-v1/final-selection.json", "--",
   "scripts/run_dflash_baseline.py", "--samples", "32", "--max-new-tokens", "512", "--adapter", "{adapter}",
   "--reference-dir", "results/dflash-baseline-vipen-3090", "--output-dir", "results/dflash-levers-{name}"],
  "timeout_hours": 1.5, "memory_cap_gib": 12},
 {"name": "dflash-official-compare-selected", "args": ["scripts/with_selected.py", "--selection", "results/levers-v1/final-selection.json", "--",
   "scripts/compare_dflash_runs.py", "--baseline-dir", "results/dflash-baseline-vipen-3090", "--adapted-dir", "results/dflash-levers-{name}"],
  "timeout_hours": 0.2},
 {"name": "quality-base-full", "args": ["scripts/evaluate_quality.py", "--output", "results/levers-v1/quality/base-full.json"],
  "done_marker": "results/levers-v1/quality/base-full.json", "timeout_hours": 6.0, "memory_cap_gib": 14},
 {"name": "quality-selected-full", "args": ["scripts/with_selected.py", "--selection", "results/levers-v1/final-selection.json", "--",
   "scripts/evaluate_quality.py", "--adapter", "{adapter}", "--merge-adapter", "--output", "results/levers-v1/quality/{name}-merged-full.json"],
  "timeout_hours": 6.0, "memory_cap_gib": 14},
 {"name": "report-last", "args": ["scripts/report_levers.py", $C], "timeout_hours": 0.2}
]
JSON
} > $JOBS
$PY -c "import json,sys; j=json.load(open(sys.argv[1])); print(len(j), 'jobs:', [x['name'] for x in j])" $JOBS
nohup bash -c "while kill -0 $WAIT 2>/dev/null; do sleep 30; done; exec $PY $ROOT/scripts/run_jobs.py --jobs $JOBS --hours 30" > $ROOT/results/levers-v1/final.out 2>&1 &
echo "final chain pid $! waits for $WAIT"
