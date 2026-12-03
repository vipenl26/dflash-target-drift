#!/bin/bash
# Post step of the dspark-g4-3090 chain: check the full-set inputs, grade, write report.md, report.json and summary.json.
# CPU only: CUDA_VISIBLE_DEVICES is empty, no model goes on a GPU. Written 2026-11-28 (IST); template
# results/d5g8k0-relax-3090/post-d5g8k0-relax-3090.sh.
#
# The question: with strict verification and the DSpark drafter, what does each adapter (W3, W1) change against the base
# target (same DSpark drafter), and W3 against W1? Also: is the base target with DSpark identical to the 28 Oct DFlash
# strict records (both are the greedy target output)?
#
# Steps (one line per step in the log, IST; a failed step stops the script with its exit code):
#   1. check   scripts/dspark_eval_3090_report.py check: the three DSpark label folders (FULLSET_DIR) and the 28 Oct
#              DFlash strict arm (BASE_FULLSET_DIR) exist with 2240 prompts each; each label manifest maps the label to
#              the strict rule, records drafter_kind dspark, block 8, the DSpark source and the sha256 of DSPARK/
#              model.safetensors; the base label has no target override; W3 and W1 record the sha256 of their adapters;
#              the manifests agree with each other and (block size excepted) with the 28 Oct DFlash manifest. Exit 1.
#   2. grade   scripts/vd_v1_fullset_grade.py on the four arms in one call (strict from BASE_FULLSET_DIR, the three
#              DSpark labels from FULLSET_DIR; about 2 to 4 min; code in the bwrap sandbox, at most WORKERS workers).
#              --allow-partial is necessary: FULLSET_DIR has no top-level manifest.json (one manifest per label folder).
#              Step 1 does the checks that --allow-partial turns off. Output $OUT_DIR/$NAME.json and
#              $OUT_DIR/$NAME/grades-<arm>.json. Exit 2.
#   3. report  scripts/dspark_eval_3090_report.py report -> $OUT_DIR/report.md, report.json, summary.json. Exit 5.
# Resume: start the script again. Step 2 skips when its output is newer than all its inputs (FORCE=1 grades again).
#
# Settings (environment; the defaults are the real paths):
#   FULLSET_DIR=results/dspark-g4-3090-fullset  BASE_FULLSET_DIR=results/vd-v1-3090-fullset
#   SPEED_A=results/dspark-g4-3090-speed-a  SPEED_B=results/dspark-g4-3090-speed-b ('-' = leave that run out)
#   OUT_DIR=results/dspark-g4-3090  SMOKE_DIR=results/dspark-g4-3090-fullset-smoke
#   CHECK_DIR=$OUT_DIR (adapter-check-w3.json, adapter-check-w1.json and smoke-near-tie.json)
#   W3=/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft/w3  W1=.../w1
#   DSPARK=/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7
#   ALLOW_INCOMPLETE=0 (1 = accept arms with fewer than 2240 prompts and a missing speed run; for a check while the
#   chain runs or on the smoke outputs; the report then says "NOT complete")  FORCE=0  WORKERS=8
#   PY=/home/vipen/.conda/envs/viplol/bin/python
# Run by hand: cd /home/vipen/Documents/viplol/target-drift && bash results/dspark-g4-3090/post-dspark-g4-3090.sh
# Check on the smoke outputs (writes to another folder, not to the results):
#   ALLOW_INCOMPLETE=1 FULLSET_DIR=results/dspark-g4-3090-fullset-smoke SPEED_A=results/dspark-g4-3090-speed-a-smoke \
#     SPEED_B=results/dspark-g4-3090-speed-b-smoke OUT_DIR=/tmp/somewhere CHECK_DIR=results/dspark-g4-3090 \
#     bash results/dspark-g4-3090/post-dspark-g4-3090.sh
export CUDA_VISIBLE_DEVICES=
PY=${PY:-/home/vipen/.conda/envs/viplol/bin/python}
ROOT=/home/vipen/Documents/viplol/target-drift
cd $ROOT || exit 1
FULLSET_DIR=${FULLSET_DIR:-results/dspark-g4-3090-fullset}
BASE_FULLSET_DIR=${BASE_FULLSET_DIR:-results/vd-v1-3090-fullset}
SPEED_A=${SPEED_A:-results/dspark-g4-3090-speed-a}
SPEED_B=${SPEED_B:-results/dspark-g4-3090-speed-b}
OUT_DIR=${OUT_DIR:-results/dspark-g4-3090}
SMOKE_DIR=${SMOKE_DIR:-results/dspark-g4-3090-fullset-smoke}
CHECK_DIR=${CHECK_DIR:-$OUT_DIR}
W3=${W3:-/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft/w3}
W1=${W1:-/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft/w1}
DSPARK=${DSPARK:-/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7}
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}
FORCE=${FORCE:-0}
WORKERS=${WORKERS:-8}
NAME=dspark-g4-fullset-correctness
BASE=dspark-base-strict
LW3=dspark-w3-strict
LW1=dspark-w1-strict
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
say "post start fullset=$FULLSET_DIR base=$BASE_FULLSET_DIR speed=$SPEED_A,$SPEED_B out=$OUT_DIR allow_incomplete=$ALLOW_INCOMPLETE force=$FORCE"
for F in "$PY" "$W3/adapter_model.safetensors" "$W1/adapter_model.safetensors" "$DSPARK/model.safetensors"; do
  [ -e "$F" ] || fail 1 "input missing: $F"
done
SPEED_OPTS=()
for S_DIR in "$SPEED_A" "$SPEED_B"; do
  [ "$S_DIR" = - ] && continue
  ok=1
  for F in "$S_DIR/records.jsonl" "$S_DIR/schedule.json" "$S_DIR/manifest.json" "$S_DIR/events.jsonl"; do
    if [ ! -e "$F" ]; then
      [ "$ALLOW_INCOMPLETE" = 1 ] || fail 1 "input missing: $F"
      say "speed input missing ($F); ALLOW_INCOMPLETE=1, so the report leaves out $S_DIR"
      ok=0
      break
    fi
  done
  [ $ok = 1 ] && SPEED_OPTS+=(--speed-dir "$S_DIR")
done
[ ${#SPEED_OPTS[@]} = 0 ] && SPEED_OPTS=(--speed-dir -)
ARMS=(--base-label $BASE --adapter-arm "$LW3=$W3" --adapter-arm "$LW1=$W1")

# 1. Check the full-set inputs.
CHECK_OPTS=()
[ "$ALLOW_INCOMPLETE" = 1 ] && CHECK_OPTS+=(--allow-incomplete)
run scripts/dspark_eval_3090_report.py check --fullset-dir "$FULLSET_DIR" --dflash-dir "$BASE_FULLSET_DIR" \
    "${ARMS[@]}" --dspark-dir "$DSPARK" "${CHECK_OPTS[@]}"
S=$?; say "check exit $S"
[ $S -ne 0 ] && fail 1 "full-set inputs are not good (see $LOG)"

# 2. Grade: strict from the 28 Oct 3090 run; the three DSpark labels from this run.
INPUTS=("$FULLSET_DIR/$BASE" "$FULLSET_DIR/$LW3" "$FULLSET_DIR/$LW1" "$BASE_FULLSET_DIR/strict")
if fresh "$OUT_DIR/$NAME.json" "${INPUTS[@]}"; then
  say "grade skipped: $OUT_DIR/$NAME.json is newer than its inputs"
else
  run scripts/vd_v1_fullset_grade.py --run-dir "$FULLSET_DIR" --base-run-dir "$BASE_FULLSET_DIR" --base-arms strict \
      --strict strict --rules $BASE $LW3 $LW1 --allow-partial --skip-consistency --workers "$WORKERS" \
      --output-dir "$OUT_DIR" --output-name $NAME
  S=$?; say "grade exit $S"
  [ $S -ne 0 ] && fail 2 "grader failed (see $LOG)"
fi

# 3. Report.
QUESTION="Strict (lossless) verification with the official DSpark drafter: does each finetuned target (W3: drafter-only tokens with loss weight 3; W1: plain control) accept more drafts per verifier round than the base target, how fast is it, and does accuracy drop?"
run scripts/dspark_eval_3090_report.py report --fullset-dir "$FULLSET_DIR" --dflash-dir "$BASE_FULLSET_DIR" "${ARMS[@]}" \
    --grades-json "$OUT_DIR/$NAME.json" "${SPEED_OPTS[@]}" --smoke-dir "$SMOKE_DIR" \
    --adapter-check "$LW3=$CHECK_DIR/adapter-check-w3.json" --adapter-check "$LW1=$CHECK_DIR/adapter-check-w1.json" \
    --near-tie "$CHECK_DIR/smoke-near-tie.json" \
    --question "$QUESTION" --md "$OUT_DIR/report.md" --json "$OUT_DIR/report.json" --summary "$OUT_DIR/summary.json"
S=$?; say "report exit $S"
[ $S -ne 0 ] && fail 5 "report failed (see $LOG)"
say "post end ok: $OUT_DIR/report.md $OUT_DIR/summary.json"
exit 0
