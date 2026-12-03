#!/bin/bash
# Post step of the grl-relax-3090 chain: check the full-set inputs, grade, write report.md, report.json and
# summary.json. CPU only: CUDA_VISIBLE_DEVICES is empty, no model goes on a GPU. Written 2026-11-20 (IST); template
# results/d5g8k0-3090/post-d5g8k0-3090.sh. Copied 2026-12-02 IST from results/d5g8k0-relax-3090 for the guarded-RL
# adapter (main-praj); only paths, labels and folders differ.
#
# The question: with the relaxed rule delta-4-k1-m2-ledger, what does the finetuned target (grl-delta4) change?
#   main   grl-delta4 against the pinned target with the same rule (base delta-4, 28 Oct 3090 full sets);
#   also   grl-delta4 against strict (the full stack against the lossless baseline), grl-delta4 against
#          grl-strict (what the relaxed rule adds on the finetuned target), grl-strict against strict and
#          delta-4 against strict (the two reference results), the drafter-only token share, and the speed ratios.
#
# Steps (one line per step in the log, IST; a failed step stops the script with its exit code):
#   1. check   scripts/target_eval_3090_report.py check --rule delta-4-k1-m2-ledger: strict and delta-4 (28 Oct,
#              BASE_FULLSET_DIR), grl-strict (this morning, LORA_STRICT_DIR) and grl-delta4 (FULLSET_DIR)
#              exist with 2240 prompts each; the label manifest maps the label to the delta-4 rule, records the
#              adapter sha256, has no drafter override and agrees with the 28 Oct manifest. Exit 1 if not.
#   2. grade   scripts/vd_v1_fullset_grade.py on all four arms in one call (about 1 to 3 min; code in the bwrap
#              sandbox, at most WORKERS workers). The grader reads two run directories only, so the two LoRA arms
#              come from $OUT_DIR/grade-input (symbolic links to FULLSET_DIR/LABEL and LORA_STRICT_DIR/LORA_STRICT).
#              --allow-partial is necessary: grade-input has no top-level manifest.json. Step 1 does the checks that
#              --allow-partial turns off. Output $OUT_DIR/$NAME.json and $OUT_DIR/$NAME/grades-<arm>.json. Exit 2.
#   3. report  scripts/target_eval_3090_report.py report -> $OUT_DIR/report.md, report.json, summary.json. Exit 5.
# Resume: start the script again. Step 2 skips when its output is newer than all its inputs (FORCE=1 grades again).
#
# Settings (environment; the defaults are the real paths):
#   FULLSET_DIR=results/grl-relax-3090-fullset  BASE_FULLSET_DIR=results/vd-v1-3090-fullset
#   LORA_STRICT_DIR=results/grl-3090-fullset ('-' = no grl-strict arm)  LORA_STRICT=grl-strict
#   SPEED_DIR=results/grl-relax-3090-speed ('-' = no speed part)  OUT_DIR=results/grl-relax-3090
#   SMOKE_DIR=results/grl-relax-3090-fullset-smoke  SMOKE_ARM=base-delta4  ADAPTER_CHECK=$OUT_DIR/adapter-check.json
#   ADAPTER=/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/main-praj  LABEL=grl-delta4
#   RULE=delta-4-k1-m2-ledger  BASE_ARM=delta-4-k1-m2-ledger  SPEED_BASE=delta-4 (speed-run name of the base arm)
#   ALLOW_INCOMPLETE=0 (1 = accept arms with fewer than 2240 prompts and a missing speed run; for a check while the
#   chain runs; the report then says "not complete")  FORCE=0  WORKERS=8  PY=/home/vipen/.conda/envs/viplol/bin/python
# Run by hand: cd /home/vipen/Documents/viplol/target-drift && bash results/grl-relax-3090/post-grl-relax-3090.sh
# Check while the chain runs (writes to a scratch folder, not to the results):
#   ALLOW_INCOMPLETE=1 OUT_DIR=/tmp/somewhere ADAPTER_CHECK=results/grl-relax-3090/adapter-check.json \
#     bash results/grl-relax-3090/post-grl-relax-3090.sh
export CUDA_VISIBLE_DEVICES=
PY=${PY:-/home/vipen/.conda/envs/viplol/bin/python}
ROOT=/home/vipen/Documents/viplol/target-drift
cd $ROOT || exit 1
FULLSET_DIR=${FULLSET_DIR:-results/grl-relax-3090-fullset}
BASE_FULLSET_DIR=${BASE_FULLSET_DIR:-results/vd-v1-3090-fullset}
LORA_STRICT_DIR=${LORA_STRICT_DIR:-results/grl-3090-fullset}
LORA_STRICT=${LORA_STRICT:-grl-strict}
SPEED_DIR=${SPEED_DIR:-results/grl-relax-3090-speed}
OUT_DIR=${OUT_DIR:-results/grl-relax-3090}
SMOKE_DIR=${SMOKE_DIR:-results/grl-relax-3090-fullset-smoke}
SMOKE_ARM=${SMOKE_ARM:-base-delta4}
ADAPTER_CHECK=${ADAPTER_CHECK:-$OUT_DIR/adapter-check.json}
ADAPTER=${ADAPTER:-/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/main-praj}
LABEL=${LABEL:-grl-delta4}
RULE=${RULE:-delta-4-k1-m2-ledger}
BASE_ARM=${BASE_ARM:-delta-4-k1-m2-ledger}
SPEED_BASE=${SPEED_BASE:-delta-4}
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}
FORCE=${FORCE:-0}
WORKERS=${WORKERS:-8}
NAME=grl-relax-fullset-correctness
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
# fresh OUT INPUT...: OUT exists and no INPUT file is newer than OUT.
fresh() {
  local out=$1; shift
  [ "$FORCE" != 1 ] && [ -f "$out" ] && [ -z "$(find "$@" -type f -newer "$out" -print -quit 2>/dev/null)" ]
}
exec 8> "$L/post.lock"
flock -n 8 || fail 1 "another post step runs (lock $L/post.lock)"
say "post start fullset=$FULLSET_DIR base=$BASE_FULLSET_DIR lora_strict=$LORA_STRICT_DIR/$LORA_STRICT speed=$SPEED_DIR out=$OUT_DIR label=$LABEL rule=$RULE base_arm=$BASE_ARM allow_incomplete=$ALLOW_INCOMPLETE force=$FORCE"
for F in "$PY" "$ADAPTER/adapter_model.safetensors"; do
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

# Arms and comparisons. Without the LoRA strict arm (LORA_STRICT_DIR=-), the comparisons with it are left out.
EXTRA=()
RULES=("$BASE_ARM")
COMPARE=(--compare "$LABEL/strict:the full stack against the lossless baseline")
if [ "$LORA_STRICT_DIR" != - ]; then
  EXTRA=(--extra-arm "$LORA_STRICT=$LORA_STRICT_DIR")
  RULES+=("$LORA_STRICT")
  COMPARE+=(--compare "$LABEL/$LORA_STRICT:what the relaxed rule adds on the finetuned target"
            --compare "$LORA_STRICT/strict:the finetuned target with the strict rule, 30 Nov")
fi
RULES+=("$LABEL")
COMPARE+=(--compare "$BASE_ARM/strict:what the relaxed rule adds on the original target")
QUESTION="Same relaxed rule ($RULE), finetuned target ($LABEL) against the original target ($BASE_ARM): does the finetuned target accept more draft tokens per round, is it faster, and does accuracy drop?"
# Speed comparisons: the first three go in the headline.
SPEED_PAIRS=("$LABEL/$SPEED_BASE" "$LABEL/strict" "$LORA_STRICT/strict" "$LABEL/$LORA_STRICT" "$SPEED_BASE/strict"
             "$LORA_STRICT/hook-strict" "hook-strict/strict")

# 1. Check the full-set inputs.
CHECK_OPTS=()
[ "$ALLOW_INCOMPLETE" = 1 ] && CHECK_OPTS+=(--allow-incomplete)
run scripts/target_eval_3090_report.py check --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" \
    --label "$LABEL" --adapter "$ADAPTER" --rule "$RULE" --base-arm "$BASE_ARM" "${EXTRA[@]}" "${CHECK_OPTS[@]}"
S=$?; say "check exit $S"
[ $S -ne 0 ] && fail 1 "full-set inputs are not good (see $LOG)"

# 2. Grade: strict and the base arm from the 28 Oct 3090 run; the LoRA arms through grade-input (symbolic links).
G_IN=$OUT_DIR/grade-input
mkdir -p "$G_IN" || fail 2 "cannot make $G_IN"
find "$G_IN" -mindepth 1 -maxdepth 1 -type l -delete
ln -sfn "$(abspath "$FULLSET_DIR")/$LABEL" "$G_IN/$LABEL" || fail 2 "cannot link $LABEL"
INPUTS=("$FULLSET_DIR/$LABEL" "$BASE_FULLSET_DIR/strict" "$BASE_FULLSET_DIR/$BASE_ARM")
if [ "$LORA_STRICT_DIR" != - ]; then
  ln -sfn "$(abspath "$LORA_STRICT_DIR")/$LORA_STRICT" "$G_IN/$LORA_STRICT" || fail 2 "cannot link $LORA_STRICT"
  INPUTS+=("$LORA_STRICT_DIR/$LORA_STRICT")
fi
if fresh "$OUT_DIR/$NAME.json" "${INPUTS[@]}"; then
  say "grade skipped: $OUT_DIR/$NAME.json is newer than its inputs"
else
  run scripts/vd_v1_fullset_grade.py --run-dir "$G_IN" --base-run-dir "$BASE_FULLSET_DIR" --base-arms strict "$BASE_ARM" \
      --strict strict --rules "${RULES[@]}" --allow-partial --skip-consistency --workers "$WORKERS" \
      --output-dir "$OUT_DIR" --output-name $NAME
  S=$?; say "grade exit $S"
  [ $S -ne 0 ] && fail 2 "grader failed (see $LOG)"
fi

# 3. Report.
run scripts/target_eval_3090_report.py report --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" \
    --grades-json "$OUT_DIR/$NAME.json" --speed-dir "$SPEED_DIR" --adapter-check "$ADAPTER_CHECK" \
    --smoke-dir "$SMOKE_DIR" --smoke-arm "$SMOKE_ARM" --label "$LABEL" --adapter "$ADAPTER" \
    --rule "$RULE" --base-arm "$BASE_ARM" "${EXTRA[@]}" "${COMPARE[@]}" \
    --speed-pairs "${SPEED_PAIRS[@]}" --speed-alias "$SPEED_BASE=$BASE_ARM" --question "$QUESTION" \
    --md "$OUT_DIR/report.md" --json "$OUT_DIR/report.json" --summary "$OUT_DIR/summary.json"
S=$?; say "report exit $S"
[ $S -ne 0 ] && fail 5 "report failed (see $LOG)"
say "post end ok: $OUT_DIR/report.md $OUT_DIR/summary.json"
exit 0
