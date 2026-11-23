#!/bin/bash
# Post step of the f1-3090 chain: check the full-set inputs, grade, write report.md, report.json and summary.json.
# CPU only: CUDA_VISIBLE_DEVICES is empty, no model goes on a GPU. Written 2026-11-20 (IST); template
# results/d5g8k0-relax-3090/post-d5g8k0-relax-3090.sh (the LoRA target with the same two rules).
#
# The target is F1-oldfull, a FULL FINETUNE CHECKPOINT of Qwen3-4B (all 36 decoder layers; trained on praj 29 Oct),
# not a LoRA adapter. So there is no adapter and no adapter check: step 1 computes the sha256 of the checkpoint files
# again and compares them with the identity that the full-set manifests record (target_override kind full-checkpoint).
#
# The question: does the finetuned target change speed and accuracy, with each rule?
#   main 1 f1-delta4 against the pinned target with the same rule (base delta-4, 28 Oct 3090 full sets);
#   main 2 f1-strict against the pinned target with strict (base strict, 28 Oct 3090 full sets);
#   also   f1-delta4 against strict (the full stack against the lossless baseline), f1-delta4 against f1-strict
#          (what the relaxed rule adds on the finetuned target), delta-4 against strict (what the relaxed rule adds on
#          the original target), the drafter-only token share, the speed ratios, and reference lines (praj 29 Oct F1
#          strict, the LoRA target of today with strict and with delta-4, the 13 Nov stack AUF drafter + delta-4).
#
# Steps (one line per step in the log, IST; a failed step stops the script with its exit code):
#   1. check   scripts/target_eval_3090_report.py check --target-checkpoint: strict and delta-4 (28 Oct,
#              BASE_FULLSET_DIR), f1-strict and f1-delta4 (FULLSET_DIR) exist with 2240 prompts each; f1-delta4 maps to
#              the delta-4 rule and f1-strict to strict; both manifests record kind full-checkpoint with the path and
#              the sha256 of each TARGET_CHECKPOINT/*.safetensors file (about 8 GB to read, less than 1 min), have no
#              drafter override and agree with the 28 Oct manifest. Exit 1 if not.
#   2. grade   scripts/vd_v1_fullset_grade.py on all four arms in one call (about 1 to 3 min; code in the bwrap
#              sandbox, at most WORKERS workers). The two F1 arms are in FULLSET_DIR, which has no top-level
#              manifest.json (one manifest per label folder), so --allow-partial is necessary; step 1 does the checks
#              that --allow-partial turns off. Output $OUT_DIR/$NAME.json and $OUT_DIR/$NAME/grades-<arm>.json. Exit 2.
#   3. report  scripts/target_eval_3090_report.py report -> $OUT_DIR/report.md, report.json, summary.json. Exit 5.
# Resume: start the script again. Step 2 skips when its output is newer than all its inputs (FORCE=1 grades again).
#
# Settings (environment; the defaults are the real paths):
#   FULLSET_DIR=results/f1-3090-fullset  BASE_FULLSET_DIR=results/vd-v1-3090-fullset  LABEL=f1-delta4
#   F1_STRICT=f1-strict ('-' = no f1-strict arm; then main 2 and the comparisons with it are left out)
#   SPEED_DIR=results/f1-3090-speed ('-' = no speed part)  OUT_DIR=results/f1-3090
#   SMOKE_DIR=results/f1-3090-fullset-smoke  SMOKE_ARM=base-delta4
#   TARGET_CHECKPOINT=/home/vipen/Documents/viplol/models/target-drift/overnight-1029/F1-oldfull
#   RULE=delta-4-k1-m2-ledger  BASE_ARM=delta-4-k1-m2-ledger  SPEED_BASE=delta-4 (speed-run name of the base arm)
#   LORA_STRICT_SUMMARY=results/d5g8k0-3090/summary.json  LORA_RELAX_SUMMARY=results/d5g8k0-relax-3090/summary.json
#   EARLIER=results/stack-3090/final-report.json
#   ALLOW_INCOMPLETE=0 (1 = accept arms with fewer than 2240 prompts and a missing speed run; for a check while the
#   chain runs; the report then says "not complete")  FORCE=0  WORKERS=8  PY=/home/vipen/.conda/envs/viplol/bin/python
# Run by hand: cd /home/vipen/Documents/viplol/target-drift && bash results/f1-3090/post-f1-3090.sh
# Check while the chain runs (writes to a scratch folder, not to the results):
#   ALLOW_INCOMPLETE=1 OUT_DIR=/tmp/somewhere bash results/f1-3090/post-f1-3090.sh
export CUDA_VISIBLE_DEVICES=
PY=${PY:-/home/vipen/.conda/envs/viplol/bin/python}
ROOT=/home/vipen/Documents/viplol/target-drift
cd $ROOT || exit 1
FULLSET_DIR=${FULLSET_DIR:-results/f1-3090-fullset}
BASE_FULLSET_DIR=${BASE_FULLSET_DIR:-results/vd-v1-3090-fullset}
LABEL=${LABEL:-f1-delta4}
F1_STRICT=${F1_STRICT:-f1-strict}
SPEED_DIR=${SPEED_DIR:-results/f1-3090-speed}
OUT_DIR=${OUT_DIR:-results/f1-3090}
SMOKE_DIR=${SMOKE_DIR:-results/f1-3090-fullset-smoke}
SMOKE_ARM=${SMOKE_ARM:-base-delta4}
TARGET_CHECKPOINT=${TARGET_CHECKPOINT:-/home/vipen/Documents/viplol/models/target-drift/overnight-1029/F1-oldfull}
RULE=${RULE:-delta-4-k1-m2-ledger}
BASE_ARM=${BASE_ARM:-delta-4-k1-m2-ledger}
SPEED_BASE=${SPEED_BASE:-delta-4}
LORA_STRICT_SUMMARY=${LORA_STRICT_SUMMARY:-results/d5g8k0-3090/summary.json}
LORA_RELAX_SUMMARY=${LORA_RELAX_SUMMARY:-results/d5g8k0-relax-3090/summary.json}
EARLIER=${EARLIER:-results/stack-3090/final-report.json}
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}
FORCE=${FORCE:-0}
WORKERS=${WORKERS:-8}
NAME=f1-fullset-correctness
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
say "post start fullset=$FULLSET_DIR base=$BASE_FULLSET_DIR f1_strict=$F1_STRICT speed=$SPEED_DIR out=$OUT_DIR label=$LABEL rule=$RULE base_arm=$BASE_ARM checkpoint=$TARGET_CHECKPOINT allow_incomplete=$ALLOW_INCOMPLETE force=$FORCE"
for F in "$PY" "$TARGET_CHECKPOINT/config.json"; do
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

# Arms and comparisons. Without the F1 strict arm (F1_STRICT=-), main 2 and the comparisons with it are left out.
EXTRA=()
CHECK_EXTRA=()
RULES=("$BASE_ARM")
MAIN=()
COMPARE=(--compare "$LABEL/strict:the full stack against the lossless baseline")
SPEED_PAIRS=("$LABEL/$SPEED_BASE")
if [ "$F1_STRICT" != - ]; then
  EXTRA=(--extra-arm "$F1_STRICT=$FULLSET_DIR")
  CHECK_EXTRA=(--extra-rule "$F1_STRICT=strict")
  RULES+=("$F1_STRICT")
  MAIN=(--main-compare "$F1_STRICT/strict:finetuned target against the original target, both with the strict rule")
  COMPARE+=(--compare "$LABEL/$F1_STRICT:what the relaxed rule adds on the finetuned target")
  SPEED_PAIRS+=("$F1_STRICT/strict")
fi
RULES+=("$LABEL")
COMPARE+=(--compare "$BASE_ARM/strict:what the relaxed rule adds on the original target")
# Speed comparisons: the first three go in the headline.
SPEED_PAIRS+=("$LABEL/strict")
[ "$F1_STRICT" != - ] && SPEED_PAIRS+=("$LABEL/$F1_STRICT")
SPEED_PAIRS+=("$SPEED_BASE/strict")
[ "$F1_STRICT" != - ] && SPEED_PAIRS+=("$F1_STRICT/hook-strict")
SPEED_PAIRS+=("hook-strict/strict")
QUESTION="F1-oldfull is a full finetune of the target (all weights; no adapter). With each rule (strict and $RULE), the finetuned target against the original target: does it accept more draft tokens per round, is it faster, and does accuracy drop?"
MAIN_TEXT="finetuned target against the original target, both with the relaxed rule $RULE"
# Reference lines: earlier results, for comparison only (other runs; not paired with this run).
REFS=(--reference-text "F1-oldfull with strict against the original target with strict, praj (96 GB GPU, 29 Oct; F1 training peak 61.75 GiB): accuracy **-4.15 points** [-5.58, -2.72] (1,827 against 1,920 of 2,240 pass); tokens per round x1.026 [1.016, 1.036], rounds x0.906 [0.891, 0.922], output length x0.930 [0.911, 0.948]: most of the round cut came from shorter answers. Another GPU and no speed run, so only the full-set numbers compare (docs/overnight-2026-10-29-report.md section 3.2)."
      --reference "$LORA_STRICT_SUMMARY|d5g8k0-strict/strict|LoRA target (d5g8k0, layers 34-35) with strict against the original target with strict (3090, today)"
      --reference "$LORA_RELAX_SUMMARY|d5g8k0-delta4/delta-4-k1-m2-ledger|LoRA target with delta-4 against the original target with delta-4 (3090, today)|d5g8k0-delta4/delta-4"
      --reference "$LORA_RELAX_SUMMARY|d5g8k0-delta4/strict|LoRA target with delta-4 against the original target with strict (3090, today)")

# 1. Check the full-set inputs and the checkpoint identity.
CHECK_OPTS=()
[ "$ALLOW_INCOMPLETE" = 1 ] && CHECK_OPTS+=(--allow-incomplete)
run scripts/target_eval_3090_report.py check --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" \
    --label "$LABEL" --target-checkpoint "$TARGET_CHECKPOINT" --rule "$RULE" --base-arm "$BASE_ARM" \
    "${EXTRA[@]}" "${CHECK_EXTRA[@]}" "${CHECK_OPTS[@]}"
S=$?; say "check exit $S"
[ $S -ne 0 ] && fail 1 "full-set inputs are not good (see $LOG)"

# 2. Grade: strict and the base arm from the 28 Oct 3090 run; the F1 arms from FULLSET_DIR.
INPUTS=("$FULLSET_DIR/$LABEL" "$BASE_FULLSET_DIR/strict" "$BASE_FULLSET_DIR/$BASE_ARM")
[ "$F1_STRICT" != - ] && INPUTS+=("$FULLSET_DIR/$F1_STRICT")
if fresh "$OUT_DIR/$NAME.json" "${INPUTS[@]}"; then
  say "grade skipped: $OUT_DIR/$NAME.json is newer than its inputs"
else
  run scripts/vd_v1_fullset_grade.py --run-dir "$FULLSET_DIR" --base-run-dir "$BASE_FULLSET_DIR" \
      --base-arms strict "$BASE_ARM" --strict strict --rules "${RULES[@]}" --allow-partial --skip-consistency \
      --workers "$WORKERS" --output-dir "$OUT_DIR" --output-name $NAME
  S=$?; say "grade exit $S"
  [ $S -ne 0 ] && fail 2 "grader failed (see $LOG)"
fi

# 3. Report.
run scripts/target_eval_3090_report.py report --fullset-dir "$FULLSET_DIR" --base-fullset-dir "$BASE_FULLSET_DIR" \
    --grades-json "$OUT_DIR/$NAME.json" --speed-dir "$SPEED_DIR" --adapter-check - --earlier "$EARLIER" \
    --smoke-dir "$SMOKE_DIR" --smoke-arm "$SMOKE_ARM" --label "$LABEL" --target-checkpoint "$TARGET_CHECKPOINT" \
    --rule "$RULE" --base-arm "$BASE_ARM" "${EXTRA[@]}" "${MAIN[@]}" --main-text "$MAIN_TEXT" "${COMPARE[@]}" \
    --speed-pairs "${SPEED_PAIRS[@]}" --speed-alias "$SPEED_BASE=$BASE_ARM" --question "$QUESTION" "${REFS[@]}" \
    --md "$OUT_DIR/report.md" --json "$OUT_DIR/report.json" --summary "$OUT_DIR/summary.json"
S=$?; say "report exit $S"
[ $S -ne 0 ] && fail 5 "report failed (see $LOG)"
say "post end ok: $OUT_DIR/report.md $OUT_DIR/summary.json"
exit 0
