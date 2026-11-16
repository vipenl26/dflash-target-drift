#!/bin/bash
# Post step of the stack-3090 chain: grade the full sets, summarize the speed run, write the final report.
# CPU only: CUDA_VISIBLE_DEVICES is empty, no model goes on a GPU. Written 2026-11-13; tested on mock inputs.
#
# Steps (one line per step in the log, UTC and IST; a failed step stops the script with its exit code):
#   1. check   scripts/stack_3090_report.py check: the four arms exist, each holds 2240 prompts, the auf label
#              manifests agree with the base manifest and record the AUF drafter sha256. Exit 1 if not.
#   2. grade   scripts/vd_v1_fullset_grade.py (about 2 min; code in the bwrap sandbox, at most 8 workers).
#              --allow-partial is necessary: the run directory has no top-level manifest.json (one manifest per
#              label folder). Step 1 does the checks that --allow-partial turns off. Exit 2 if it fails.
#   3. speed   scripts/ov_b2_speed_plan.py summary (about 15 s). Exit 3 if it fails.
#   4. report  scripts/stack_3090_report.py report -> $OUT_DIR/final-report.md and final-report.json. Exit 5.
# Resume: start the script again. Steps 2 and 3 skip when their output is newer than all their inputs
# (FORCE=1 runs them again). Step 4 always runs (about 15 s).
#
# Settings (environment; the defaults are the real paths):
#   FULLSET_DIR=results/stack-3090-fullset  BASE_FULLSET_DIR=results/vd-v1-3090-fullset
#   SPEED_DIR=results/stack-3090-speed      OUT_DIR=results/stack-3090   SPEC=results/stack-3090/spec.json
#   REFERENCE_DIR=results/dflash-baseline-vipen-3090 (MT-Bench turn-2 check of the speed summary)
#   ALLOW_INCOMPLETE=0 (1 = grade arms with fewer than 2240 prompts; the report then says "not complete")
#   FORCE=0  PY=/home/vipen/.conda/envs/viplol/bin/python
# Outputs in $OUT_DIR: stack-3090-fullset-correctness.{md,json} and stack-3090-fullset-correctness/grades-<arm>.json,
# speed.json, speed-report.json, final-report.{md,json}. Log: $OUT_DIR/logs/post.log.
# Run by hand: cd /home/vipen/Documents/viplol/target-drift && bash results/stack-3090/post-stack-3090.sh
export CUDA_VISIBLE_DEVICES=
PY=${PY:-/home/vipen/.conda/envs/viplol/bin/python}
cd /home/vipen/Documents/viplol/target-drift || exit 1
FULLSET_DIR=${FULLSET_DIR:-results/stack-3090-fullset}
BASE_FULLSET_DIR=${BASE_FULLSET_DIR:-results/vd-v1-3090-fullset}
SPEED_DIR=${SPEED_DIR:-results/stack-3090-speed}
OUT_DIR=${OUT_DIR:-results/stack-3090}
SPEC=${SPEC:-results/stack-3090/spec.json}
REFERENCE_DIR=${REFERENCE_DIR:-results/dflash-baseline-vipen-3090}
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}
FORCE=${FORCE:-0}
NAME=stack-3090-fullset-correctness
L=$OUT_DIR/logs
mkdir -p "$L" || exit 1
LOG=$L/post.log
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
say() { echo "$* $(stamp)" | tee -a "$LOG"; }
fail() { say "post FAILED exit $1: $2"; echo "post FAILED exit $1: $2" >&2; exit "$1"; }
run() {
  echo "=== start $(stamp): $PY -u $*" >> "$LOG"
  "$PY" -u "$@" >> "$LOG" 2>&1
  local s=$?
  echo "=== exit $s $(stamp)" >> "$LOG"
  return $s
}
# fresh OUT INPUT...: OUT exists and no INPUT file is newer than OUT.
fresh() {
  local out=$1; shift
  [ "$FORCE" != 1 ] && [ -f "$out" ] && [ -z "$(find "$@" -type f -newer "$out" -print -quit 2>/dev/null)" ]
}
exec 8> "$L/post.lock"
flock -n 8 || fail 1 "another post step runs (lock $L/post.lock)"
say "post start fullset=$FULLSET_DIR base=$BASE_FULLSET_DIR speed=$SPEED_DIR out=$OUT_DIR allow_incomplete=$ALLOW_INCOMPLETE force=$FORCE"
for F in "$PY" "$SPEC" "$SPEED_DIR/records.jsonl" "$SPEED_DIR/schedule.json" "$SPEED_DIR/manifest.json" \
         "$SPEED_DIR/events.jsonl" "$REFERENCE_DIR"; do
  [ -e "$F" ] || fail 1 "input missing: $F"
done

# 1. Check the full-set inputs.
CHECK_OPTS=()
[ "$ALLOW_INCOMPLETE" = 1 ] && CHECK_OPTS+=(--allow-incomplete)
run scripts/stack_3090_report.py check --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" "${CHECK_OPTS[@]}"
S=$?; say "check exit $S"
[ $S -ne 0 ] && fail 1 "full-set inputs are not good (see $LOG)"

# 2. Grade (strict and delta-4 from the 28 Oct 3090 run; auf-strict and auf-delta4 from this run).
if fresh "$OUT_DIR/$NAME.json" "$FULLSET_DIR"/auf-strict "$FULLSET_DIR"/auf-delta4 "$BASE_FULLSET_DIR"; then
  say "grade skipped: $OUT_DIR/$NAME.json is newer than its inputs"
else
  run scripts/vd_v1_fullset_grade.py --run-dir "$FULLSET_DIR" \
      --base-run-dir "$BASE_FULLSET_DIR" --base-arms strict delta-4-k1-m2-ledger --strict strict \
      --rules delta-4-k1-m2-ledger auf-strict auf-delta4 --reference delta-4-k1-m2-ledger \
      --allow-partial --skip-consistency --output-dir "$OUT_DIR" --output-name $NAME
  S=$?; say "grade exit $S"
  [ $S -ne 0 ] && fail 2 "grader failed (see $LOG)"
fi

# 3. Speed summary.
if fresh "$OUT_DIR/speed-report.json" "$SPEED_DIR" "$SPEC" && fresh "$OUT_DIR/speed.json" "$SPEED_DIR" "$SPEC"; then
  say "speed summary skipped: $OUT_DIR/speed.json is newer than its inputs"
else
  run scripts/ov_b2_speed_plan.py summary --input-dir "$SPEED_DIR" --spec "$SPEC" \
      --fullset-dir "$BASE_FULLSET_DIR" "$FULLSET_DIR" --reference-dir "$REFERENCE_DIR" \
      --output "$OUT_DIR/speed.json" --report-json "$OUT_DIR/speed-report.json"
  S=$?; say "speed summary exit $S"
  [ $S -ne 0 ] && fail 3 "speed summary failed (see $LOG)"
fi

# 4. Final report.
run scripts/stack_3090_report.py report --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" \
    --grades-json "$OUT_DIR/$NAME.json" --speed-dir "$SPEED_DIR" --speed-report-json "$OUT_DIR/speed-report.json" \
    --md "$OUT_DIR/final-report.md" --json "$OUT_DIR/final-report.json"
S=$?; say "report exit $S"
[ $S -ne 0 ] && fail 5 "report failed (see $LOG)"
say "post end ok: $OUT_DIR/final-report.md"
exit 0
