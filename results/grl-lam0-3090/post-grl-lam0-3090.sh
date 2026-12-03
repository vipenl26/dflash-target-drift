#!/bin/bash
# Post step of the grl-lam0-3090 chain: check the full-set inputs, grade, write summary.json and report.md.
# CPU only: CUDA_VISIBLE_DEVICES is empty, no model goes on a GPU. Copied 2026-11-30 (IST) from
# results/d5g8k0-3090/post-d5g8k0-3090.sh (written 2026-11-20); only the paths, the label and the output name differ.
#
# Steps (one line per step in the log, IST; a failed step stops the script with its exit code):
#   1. check   scripts/target_eval_3090_report.py check: strict (28 Oct, BASE_FULLSET_DIR) and grl-lam0-strict
#              (FULLSET_DIR) exist with 2240 prompts each; the label manifest maps to the strict rule, records the
#              adapter sha256, has no drafter override and agrees with the 28 Oct manifest. Exit 1 if not.
#   2. grade   scripts/vd_v1_fullset_grade.py (about 2 min; code in the bwrap sandbox, at most 8 workers).
#              --allow-partial is necessary: the run directory has no top-level manifest.json (one manifest per
#              label folder). Step 1 does the checks that --allow-partial turns off. Exit 2 if it fails.
#   3. report  scripts/target_eval_3090_report.py report -> $OUT_DIR/report.md, report.json, summary.json. Exit 5.
# Resume: start the script again. Step 2 skips when its output is newer than all its inputs (FORCE=1 grades again).
#
# Settings (environment; the defaults are the real paths):
#   FULLSET_DIR=results/grl-lam0-3090-fullset  BASE_FULLSET_DIR=results/vd-v1-3090-fullset
#   SPEED_DIR=results/grl-lam0-3090-speed ('-' = no speed part)  OUT_DIR=results/grl-lam0-3090
#   SMOKE_DIR=results/grl-lam0-3090-fullset-smoke  ADAPTER_CHECK=$OUT_DIR/adapter-check.json
#   ADAPTER=/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/lam0-praj  LABEL=grl-lam0-strict
#   ALLOW_INCOMPLETE=0 (1 = grade arms with fewer than 2240 prompts; the report then says "not complete")
#   FORCE=0  PY=/home/vipen/.conda/envs/viplol/bin/python
# Run by hand: cd /home/vipen/Documents/viplol/target-drift && bash results/grl-lam0-3090/post-grl-lam0-3090.sh
export CUDA_VISIBLE_DEVICES=
PY=${PY:-/home/vipen/.conda/envs/viplol/bin/python}
cd /home/vipen/Documents/viplol/target-drift || exit 1
FULLSET_DIR=${FULLSET_DIR:-results/grl-lam0-3090-fullset}
BASE_FULLSET_DIR=${BASE_FULLSET_DIR:-results/vd-v1-3090-fullset}
SPEED_DIR=${SPEED_DIR:-results/grl-lam0-3090-speed}
OUT_DIR=${OUT_DIR:-results/grl-lam0-3090}
SMOKE_DIR=${SMOKE_DIR:-results/grl-lam0-3090-fullset-smoke}
ADAPTER_CHECK=${ADAPTER_CHECK:-$OUT_DIR/adapter-check.json}
ADAPTER=${ADAPTER:-/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/lam0-praj}
LABEL=${LABEL:-grl-lam0-strict}
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}
FORCE=${FORCE:-0}
NAME=grl-lam0-fullset-correctness
L=$OUT_DIR/logs
mkdir -p "$L" || exit 1
LOG=$L/post.log
stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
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
say "post start fullset=$FULLSET_DIR base=$BASE_FULLSET_DIR speed=$SPEED_DIR out=$OUT_DIR label=$LABEL allow_incomplete=$ALLOW_INCOMPLETE force=$FORCE"
for F in "$PY" "$ADAPTER/adapter_model.safetensors"; do
  [ -e "$F" ] || fail 1 "input missing: $F"
done
if [ "$SPEED_DIR" != - ]; then
  for F in "$SPEED_DIR/records.jsonl" "$SPEED_DIR/schedule.json" "$SPEED_DIR/manifest.json" "$SPEED_DIR/events.jsonl"; do
    [ -e "$F" ] || fail 1 "input missing: $F"
  done
fi

# 1. Check the full-set inputs.
CHECK_OPTS=()
[ "$ALLOW_INCOMPLETE" = 1 ] && CHECK_OPTS+=(--allow-incomplete)
run scripts/target_eval_3090_report.py check --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" \
    --label "$LABEL" --adapter "$ADAPTER" "${CHECK_OPTS[@]}"
S=$?; say "check exit $S"
[ $S -ne 0 ] && fail 1 "full-set inputs are not good (see $LOG)"

# 2. Grade (strict from the 28 Oct 3090 run; the adapter arm from this run).
if fresh "$OUT_DIR/$NAME.json" "$FULLSET_DIR/$LABEL" "$BASE_FULLSET_DIR/strict"; then
  say "grade skipped: $OUT_DIR/$NAME.json is newer than its inputs"
else
  run scripts/vd_v1_fullset_grade.py --run-dir "$FULLSET_DIR" --base-run-dir "$BASE_FULLSET_DIR" --base-arms strict \
      --strict strict --rules "$LABEL" --allow-partial --skip-consistency --output-dir "$OUT_DIR" --output-name $NAME
  S=$?; say "grade exit $S"
  [ $S -ne 0 ] && fail 2 "grader failed (see $LOG)"
fi

# 3. Report.
run scripts/target_eval_3090_report.py report --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" \
    --grades-json "$OUT_DIR/$NAME.json" --speed-dir "$SPEED_DIR" --adapter-check "$ADAPTER_CHECK" \
    --smoke-dir "$SMOKE_DIR" --label "$LABEL" --adapter "$ADAPTER" \
    --md "$OUT_DIR/report.md" --json "$OUT_DIR/report.json" --summary "$OUT_DIR/summary.json"
S=$?; say "report exit $S"
[ $S -ne 0 ] && fail 5 "report failed (see $LOG)"
say "post end ok: $OUT_DIR/report.md $OUT_DIR/summary.json"
exit 0
