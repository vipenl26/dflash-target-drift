#!/bin/bash
# Post step of the dspark-relax-3090 chain: check the full-set inputs, grade, write report.md, report.json and
# summary.json. CPU only: CUDA_VISIBLE_DEVICES is empty, no model goes on a GPU. Written 2026-11-29 (IST); template
# results/dspark-g4-3090/post-dspark-g4-3090.sh and results/d5g8k0-relax-3090/post-d5g8k0-relax-3090.sh (grade-input).
#
# The question: the official DSpark drafter with a relaxed rule at decode time (dspark-g4: sweep-g4-p30; dspark-d4:
# delta-4-k1-m2-ledger), base target, against "AUF drafter + delta-4" (auf-delta4). Faster, with accuracy not more
# than 1.0 point below DFlash strict? The pre-registered rule is in README.md ("Decision rule") and in
# scripts/dspark_relax_3090_report.py (DECISION_RULE); the report gives the verdict.
#
# Steps (one line per step in the log, IST; a failed step stops the script with its exit code):
#   1. check   scripts/dspark_relax_3090_report.py check: the six arms exist with 2240 prompts each and the same input
#              hash per prompt: strict and delta-4-k1-m2-ledger (DFLASH_FULLSET_DIR, 28 Oct), auf-delta4
#              (STACK_FULLSET_DIR, 13 Nov), dspark-base-strict (DSPARK_FULLSET_DIR, 28 Nov), dspark-g4 and dspark-d4
#              (FULLSET_DIR, this run). Each manifest maps the label to its rule and holds that rule config
#              (configs/vd-v1/<rule>.json, loop_guard included); the DSpark labels record drafter_kind dspark, block 8,
#              the DSpark source and the sha256 of DSPARK/model.safetensors, and no override; auf-delta4 records the
#              sha256 of AUF/model.safetensors; the new labels agree with dspark-base-strict and (block size excepted)
#              with the 28 Oct DFlash manifest; no label is a smoke run. Exit 1.
#   2. grade   scripts/vd_v1_fullset_grade.py on the six arms in one call (about 1 to 5 min; code in the bwrap sandbox,
#              at most WORKERS workers). The grader reads two run directories only: strict and delta-4 come from
#              DFLASH_FULLSET_DIR; the four other arms come from $OUT_DIR/grade-input (symbolic links to their label
#              folders). --allow-partial is necessary: grade-input has no top-level manifest.json. Step 1 does the
#              checks that --allow-partial turns off. Output $OUT_DIR/$NAME.json and $OUT_DIR/$NAME/grades-<arm>.json.
#              Exit 2.
#   3. report  scripts/dspark_relax_3090_report.py report -> $OUT_DIR/report.md, report.json, summary.json. Exit 5.
# Resume: start the script again. Step 2 skips when its output is newer than all its inputs (FORCE=1 grades again).
#
# Settings (environment; the defaults are the real paths):
#   FULLSET_DIR=results/dspark-relax-3090-fullset  DSPARK_FULLSET_DIR=results/dspark-g4-3090-fullset
#   STACK_FULLSET_DIR=results/stack-3090-fullset   DFLASH_FULLSET_DIR=results/vd-v1-3090-fullset
#   SPEED_DIR=results/dspark-relax-3090-speed ('-' = no speed part)
#   SPEED_ALIASES="strict=strict delta-4=delta-4-k1-m2-ledger auf-delta4=auf-delta4 dspark-base=dspark-base-strict
#     dspark-g4=dspark-g4 dspark-d4=dspark-d4" (speed arm = full-set label)
#   OUT_DIR=results/dspark-relax-3090  SMOKE_DIR=results/dspark-relax-3090-fullset-smoke ('-' = none)
#   DSPARK=/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7
#   AUF=/home/vipen/Documents/viplol/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
#   ALLOW_INCOMPLETE=0 (1 = accept arms with fewer than 2240 prompts, smoke manifests and a missing speed run; for a
#   check while the chain runs; the report then says "NOT complete" and the verdict "NOT final")  FORCE=0  WORKERS=8
#   PY=/home/vipen/.conda/envs/viplol/bin/python
# Run by hand: cd /home/vipen/Documents/viplol/target-drift && bash results/dspark-relax-3090/post-dspark-relax-3090.sh
# Check while the chain runs (writes to a scratch folder, not to the results):
#   ALLOW_INCOMPLETE=1 OUT_DIR=/tmp/somewhere bash results/dspark-relax-3090/post-dspark-relax-3090.sh
export CUDA_VISIBLE_DEVICES=
PY=${PY:-/home/vipen/.conda/envs/viplol/bin/python}
ROOT=/home/vipen/Documents/viplol/target-drift
cd $ROOT || exit 1
FULLSET_DIR=${FULLSET_DIR:-results/dspark-relax-3090-fullset}
DSPARK_FULLSET_DIR=${DSPARK_FULLSET_DIR:-results/dspark-g4-3090-fullset}
STACK_FULLSET_DIR=${STACK_FULLSET_DIR:-results/stack-3090-fullset}
DFLASH_FULLSET_DIR=${DFLASH_FULLSET_DIR:-results/vd-v1-3090-fullset}
SPEED_DIR=${SPEED_DIR:-results/dspark-relax-3090-speed}
SPEED_ALIASES=${SPEED_ALIASES:-strict=strict delta-4=delta-4-k1-m2-ledger auf-delta4=auf-delta4 dspark-base=dspark-base-strict dspark-g4=dspark-g4 dspark-d4=dspark-d4}
OUT_DIR=${OUT_DIR:-results/dspark-relax-3090}
SMOKE_DIR=${SMOKE_DIR:-results/dspark-relax-3090-fullset-smoke}
DSPARK=${DSPARK:-/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7}
AUF=${AUF:-/home/vipen/Documents/viplol/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280}
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}
FORCE=${FORCE:-0}
WORKERS=${WORKERS:-8}
NAME=dspark-relax-fullset-correctness
D4=delta-4-k1-m2-ledger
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
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$ROOT/$1" ;; esac; }
# fresh OUT INPUT...: OUT exists and no INPUT file is newer than OUT (find -L: the inputs can be symbolic links).
fresh() {
  local out=$1; shift
  [ "$FORCE" != 1 ] && [ -f "$out" ] && [ -z "$(find -L "$@" -type f -newer "$out" -print -quit 2>/dev/null)" ]
}
exec 8> "$L/post.lock"
flock -n 8 || fail 1 "another post step runs (lock $L/post.lock)"
say "post start fullset=$FULLSET_DIR dspark=$DSPARK_FULLSET_DIR stack=$STACK_FULLSET_DIR dflash=$DFLASH_FULLSET_DIR speed=$SPEED_DIR out=$OUT_DIR allow_incomplete=$ALLOW_INCOMPLETE force=$FORCE"
for F in "$PY" "$DSPARK/model.safetensors" "$AUF/model.safetensors"; do
  [ -e "$F" ] || fail 1 "input missing: $F"
done
if [ "$SPEED_DIR" != - ]; then
  for F in "$SPEED_DIR/records.jsonl" "$SPEED_DIR/schedule.json" "$SPEED_DIR/manifest.json" "$SPEED_DIR/events.jsonl"; do
    if [ ! -e "$F" ]; then
      [ "$ALLOW_INCOMPLETE" = 1 ] || fail 1 "input missing: $F"
      say "speed input missing ($F); ALLOW_INCOMPLETE=1, so the report has no speed part"
      SPEED_DIR=-
      break
    fi
  done
fi
ARMS=(--arm "strict=$DFLASH_FULLSET_DIR" --arm "$D4=$DFLASH_FULLSET_DIR" --arm "auf-delta4=$STACK_FULLSET_DIR"
      --arm "dspark-base-strict=$DSPARK_FULLSET_DIR" --arm "dspark-g4=$FULLSET_DIR" --arm "dspark-d4=$FULLSET_DIR")
ALIASES=()
for A in $SPEED_ALIASES; do ALIASES+=(--speed-alias "$A"); done

# 1. Check the full-set inputs.
CHECK_OPTS=()
[ "$ALLOW_INCOMPLETE" = 1 ] && CHECK_OPTS+=(--allow-incomplete)
run scripts/dspark_relax_3090_report.py check "${ARMS[@]}" --dspark-dir "$DSPARK" --auf-dir "$AUF" "${CHECK_OPTS[@]}"
S=$?; say "check exit $S"
[ $S -ne 0 ] && fail 1 "full-set inputs are not good (see $LOG)"

# 2. Grade: strict and delta-4 from the 28 Oct 3090 run; the other four arms through grade-input (symbolic links).
G_IN=$OUT_DIR/grade-input
mkdir -p "$G_IN" || fail 2 "cannot make $G_IN"
find "$G_IN" -mindepth 1 -maxdepth 1 -type l -delete
INPUTS=("$DFLASH_FULLSET_DIR/strict" "$DFLASH_FULLSET_DIR/$D4")
for PAIR in "auf-delta4=$STACK_FULLSET_DIR" "dspark-base-strict=$DSPARK_FULLSET_DIR" "dspark-g4=$FULLSET_DIR" \
            "dspark-d4=$FULLSET_DIR"; do
  LABEL=${PAIR%%=*}; DIR=${PAIR#*=}
  ln -sfn "$(abspath "$DIR")/$LABEL" "$G_IN/$LABEL" || fail 2 "cannot link $LABEL"
  INPUTS+=("$DIR/$LABEL")
done
if fresh "$OUT_DIR/$NAME.json" "${INPUTS[@]}"; then
  say "grade skipped: $OUT_DIR/$NAME.json is newer than its inputs"
else
  run scripts/vd_v1_fullset_grade.py --run-dir "$G_IN" --base-run-dir "$DFLASH_FULLSET_DIR" --base-arms strict "$D4" \
      --strict strict --rules "$D4" auf-delta4 dspark-base-strict dspark-g4 dspark-d4 --allow-partial \
      --skip-consistency --workers "$WORKERS" --output-dir "$OUT_DIR" --output-name $NAME
  S=$?; say "grade exit $S"
  [ $S -ne 0 ] && fail 2 "grader failed (see $LOG)"
fi

# 3. Report.
QUESTION="The official DSpark drafter (verify block 8) with a relaxed accept rule at decode time, base target Qwen3-4B: is dspark-g4 (gap-4 rule sweep-g4-p30) or dspark-d4 (delta-4 rule) faster than the best stack auf-delta4 (AUF drafter + delta-4; x1.163 speed against DFlash strict, -0.22 points), with accuracy not more than 1.0 point below DFlash strict?"
run scripts/dspark_relax_3090_report.py report "${ARMS[@]}" --grades-json "$OUT_DIR/$NAME.json" \
    --speed-dir "$SPEED_DIR" "${ALIASES[@]}" --smoke-dir "$SMOKE_DIR" --question "$QUESTION" \
    --md "$OUT_DIR/report.md" --json "$OUT_DIR/report.json" --summary "$OUT_DIR/summary.json"
S=$?; say "report exit $S"
[ $S -ne 0 ] && fail 5 "report failed (see $LOG)"
grep -E '^dspark-(g4|d4): ' "$LOG" | tail -2 | while read -r line; do say "verdict $line"; done
say "post end ok: $OUT_DIR/report.md $OUT_DIR/summary.json"
exit 0
