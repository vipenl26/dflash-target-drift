#!/bin/bash
# dspark-g4-3090 on friday (one RTX 3090): two finetuned targets (Qwen3-4B + dspark-g4-sft LoRA W3 and W1) against
# the base target, all with the official DSpark drafter and the strict (lossless) rule. Full sets and 3-pass speed.
# Prepared 2026-11-28 (IST). Launch only after the user approves (see results/dspark-g4-3090/README.md).
# Template: results/d5g8k0-3090/chain-d5g8k0-3090.sh (20 Nov, DFlash drafter).
#
# Question: with strict verification and the DSpark drafter, does each adapter accept more drafts per verifier round
# (tokens per round, rounds), how fast is it, and does accuracy drop? Each adapter against the base target (same
# DSpark drafter), and W3 against W1.
#
# Arms (all strict rule, configs/vd-v1/strict.json, DSpark drafter dspark_qwen3_4b_block7, verify block 8):
#   full sets (2240 prompts each, cap 2048): dspark-base-strict (pinned target), dspark-w3-strict, dspark-w1-strict
#     -> results/dspark-g4-3090-fullset/<label>/. One target per process, so the three arms run one after the other.
#   speed (official 5 sets x 32 prompts, 3 passes, exclusive gate and watcher). Three targets do not fit in 24 GiB,
#     so two processes: A = ar (pass 0 only), strict (pinned DFlash, the old reference), dspark-base, dspark-w3
#     (spec-a.json) -> results/dspark-g4-3090-speed-a; B = strict, dspark-base, dspark-w1 (spec-b.json, no ar)
#     -> results/dspark-g4-3090-speed-b.
#   reused (not run again): the 28 Oct DFlash strict full sets, results/vd-v1-3090-fullset/strict (identity reference).
#
# Steps (a failed step stops the chain; one line per step in the chain log, IST):
#   1. smoke (skipped on a resume when logs/smoke.ok exists; FORCE_SMOKE=1 runs it again):
#      (a) adapter merge check of W3 and W1 (scripts/adapter_merge_check.py -> adapter-check-w3.json, -w1.json);
#      (b) dspark-base-strict, 2 prompts per set, identity against the 28 Oct DFlash strict outputs: exit 4 when more
#          than SMOKE_IDENTITY_MAX of 8 outputs differ (default 2, the rule of the request). Then the near-tie check
#          (scripts/dspark_near_tie_check.py, CPU, float32 target, -> smoke-near-tie.json): each differing output must
#          first differ at a token where the two tokens are the two best tokens of the target, with a logit margin of
#          at most 1.0; else exit 4. The near-tie check also runs when the count rule fails (for the log).
#          28 Nov smoke: 7 of 8 differ, all 7 near-ties (margins 0.03 to 0.45). Thus the default count rule stops the
#          chain; SMOKE_IDENTITY_MAX=8 leaves only the near-tie check (see README, "Smoke").
#      (c) dspark-w3-strict and dspark-w1-strict, 2 prompts per set. Output: results/dspark-g4-3090-fullset-smoke.
#      (d) speed smoke A and B: 2 prompts per set, 1 pass, all arms, exclusive gate. Output: results/dspark-g4-3090-
#          speed-a-smoke, -speed-b-smoke. Stop (exit 6) first if the free GPU memory is less than SPEED_MIB.
#      ONLY_SMOKE=1: stop after step 1 (exit 0).
#   2. full sets: dspark-base-strict, dspark-w3-strict, dspark-w1-strict, one after the other; SHARDS processes each
#      (1 or 2). Stop (exit 6) if the free GPU memory is less than SHARDS x MIB_PER_SHARD. An arm with 2240 lines is
#      skipped. A resume must use the same SHARDS (the manifest records num_shards; another value stops the run).
#   3. gate: wait for 3 quiet polls (no foreign GPU compute process, util <= 5 %, load <= 16), up to GATE_HOURS.
#   4. speed main A: 3 passes, cap 2048. 5. speed main B: 3 passes, cap 2048. Each has its own exclusive gate; a run
#      whose summary.json says complete is skipped. Stop (exit 6) first if the free GPU memory is less than SPEED_MIB.
#   6. post step (CPU only): results/dspark-g4-3090/post-dspark-g4-3090.sh -> summary.json, report.md. A post failure
#      does not make the GPU part fail: the chain log gets its own line, the exit stays 0.
#
# Logs: results/dspark-g4-3090/logs/ (chain.log, one log per step, chain.out). Lock: logs/chain.lock.
# Exit codes: 0 done, 1 bad setting / input missing / another chain runs / adapter check failed, 3 gate did not open,
# 4 the smoke identity check failed, 6 not sufficient free GPU memory, other codes come from a failed step (see its
# log). The post step does not change the exit code; see the 'post step exit' line.
#
# Stale GPU context: the gate and the watcher ignore pid 3331875 ('[Not Found]', 638 MiB, seen since 13 Nov) only
# through SPEED_IGNORE_STALE_PIDS (default here: 3331875; it must stay nameless and <= 1024 MiB).
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
D=results/dspark-g4-3090
L=$D/logs
mkdir -p $L
LOG=$L/chain.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
ONLY_SMOKE=${ONLY_SMOKE:-0}
FORCE_SMOKE=${FORCE_SMOKE:-0}
SMOKE_IDENTITY_MAX=${SMOKE_IDENTITY_MAX:-2}
export SPEED_IGNORE_STALE_PIDS=${SPEED_IGNORE_STALE_PIDS:-3331875}
MODELS=/home/vipen/Documents/viplol/models
W3=$MODELS/target-drift/dspark-g4-sft/w3
W1=$MODELS/target-drift/dspark-g4-sft/w1
DSPARK=$MODELS/dspark_qwen3_4b_block7
BASE_FULLSET=results/vd-v1-3090-fullset
FULLSET=results/dspark-g4-3090-fullset
SMOKE=results/dspark-g4-3090-fullset-smoke
SPEED_A=results/dspark-g4-3090-speed-a
SPEED_B=results/dspark-g4-3090-speed-b
ARMS_A="strict dspark-base dspark-w3"
ARMS_B="strict dspark-base dspark-w1"
MIB_PER_SHARD=${MIB_PER_SHARD:-11000}
SPEED_MIB=${SPEED_MIB:-20000}
TOTAL_LINES=2240
stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
stop() { echo "chain end failed=1 $(stamp)" >> $LOG; exit $1; }
run() {
  local out=$1; shift
  echo "=== start $(stamp): $PY -u $*" >> $out
  $PY -u "$@" >> $out 2>&1
  local s=$?
  echo "=== exit $s $(stamp)" >> $out
  return $s
}
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
need_free() {  # need_free MIB WHAT: stop (exit 6) when the free GPU memory is less than MIB
  local free; free=$(free_mib)
  if ! [[ "$free" =~ ^[0-9]+$ ]] || [ "$free" -lt "$1" ]; then
    echo "$2: free GPU memory '$free' MiB is less than $1 MiB; stop $(stamp)" >> $LOG
    stop 6
  fi
  echo "$2: free GPU memory $free MiB, need $1 MiB $(stamp)" >> $LOG
}
adapter_args() {  # the adapter options of a full-set label
  case $1 in
    dspark-base-strict) ;;
    dspark-w3-strict) echo "--target-adapter $W3" ;;
    dspark-w1-strict) echo "--target-adapter $W1" ;;
  esac
}
speed_done() {  # speed_done DIR: the run wrote summary.json with complete true
  [ -f "$1/summary.json" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('complete') else 1)" "$1/summary.json"
}
exec 9> $L/chain.lock
if ! flock -n 9; then echo "another dspark-g4-3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
if [ "$SHARDS" != 1 ] && [ "$SHARDS" != 2 ]; then echo "SHARDS must be 1 or 2, not '$SHARDS' $(stamp)" >> $LOG; exit 1; fi
if ! [[ "$GATE_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "GATE_HOURS must be a number, not '$GATE_HOURS' $(stamp)" >> $LOG; exit 1; fi
if ! [[ "$SMOKE_IDENTITY_MAX" =~ ^[0-8]$ ]]; then echo "SMOKE_IDENTITY_MAX must be 0 to 8, not '$SMOKE_IDENTITY_MAX' $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) shards=$SHARDS gate_hours=$GATE_HOURS only_smoke=$ONLY_SMOKE smoke_identity_max=$SMOKE_IDENTITY_MAX ignore_stale=$SPEED_IGNORE_STALE_PIDS $(stamp)" >> $LOG
for F in $PY $D/spec-a.json $D/spec-b.json $W3/adapter_config.json $W3/adapter_model.safetensors \
         $W1/adapter_config.json $W1/adapter_model.safetensors $DSPARK/config.json $DSPARK/model.safetensors \
         configs/vd-v1/strict.json $BASE_FULLSET/manifest.json $BASE_FULLSET/strict/mbpp.shard1of2.jsonl \
         $BASE_FULLSET/strict/gsm8k.shard0of2.jsonl results/dflash-baseline-praj/mt-bench-prompts.json \
         results/dflash-baseline-praj/mt-bench.json; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done

# 1. Smoke.
if [ -f $L/smoke.ok ] && [ "$FORCE_SMOKE" != 1 ]; then
  echo "smoke skipped: $L/smoke.ok exists ($(cat $L/smoke.ok)); FORCE_SMOKE=1 runs it again $(stamp)" >> $LOG
else
  rm -f $L/smoke.ok
  for W in w3 w1; do
    A=$W3; [ $W = w1 ] && A=$W1
    run $L/smoke.log scripts/adapter_merge_check.py --adapter $A --output $D/adapter-check-$W.json
    S=$?; echo "smoke adapter merge check $W exit $S $(stamp)" >> $LOG
    [ $S -ne 0 ] && stop 1
  done
  run $L/smoke.log scripts/vd_v1_fullset.py --drafter-kind dspark --limit 2 --arms strict --arm-labels dspark-base-strict \
      --identity-dir $BASE_FULLSET --identity-arms strict --identity-max-mismatches $SMOKE_IDENTITY_MAX --output-dir $SMOKE
  S=$?
  echo "smoke dspark-base-strict exit $S | $(grep 'identity against' $L/smoke.log | tail -1 | sed 's/^\[[^]]*\] //' | cut -c1-110) $(stamp)" >> $LOG
  [ $S -ne 0 ] && [ $S -ne 4 ] && stop $S
  CUDA_VISIBLE_DEVICES= run $L/smoke.log scripts/dspark_near_tie_check.py --run-dir $SMOKE --arm dspark-base-strict \
      --reference-dir $BASE_FULLSET --reference-arm strict --limit 2 --output $D/smoke-near-tie.json
  T=$?
  echo "smoke near-tie check exit $T | $(grep '^near-tie check:' $L/smoke.log | tail -1 | cut -c1-160) $(stamp)" >> $LOG
  if [ $S -eq 4 ]; then
    echo "smoke identity: more than SMOKE_IDENTITY_MAX=$SMOKE_IDENTITY_MAX of 8 outputs differ from 28 Oct; stop (SMOKE_IDENTITY_MAX=8 keeps only the near-tie check) $(stamp)" >> $LOG
    stop 4
  fi
  [ $T -ne 0 ] && stop 4
  for LABEL in dspark-w3-strict dspark-w1-strict; do
    run $L/smoke.log scripts/vd_v1_fullset.py --drafter-kind dspark --limit 2 --arms strict --arm-labels $LABEL \
        $(adapter_args $LABEL) --output-dir $SMOKE
    S=$?; echo "smoke $LABEL exit $S $(stamp)" >> $LOG
    [ $S -ne 0 ] && stop $S
  done
  need_free $SPEED_MIB "speed smoke A (two targets)"
  run $L/speed-smoke-a.log scripts/ov_b2_speed.py --spec $D/spec-a.json --exclusive --gate-hours $GATE_HOURS \
      --arms $ARMS_A --ar-passes 1 --limit 2 --passes 1 --output-dir $SPEED_A-smoke
  S=$?; echo "speed smoke A exit $S | $(grep '^\[.*done:' $L/speed-smoke-a.log | tail -1 | sed 's/^\[[^]]*\] //' | cut -c1-200) $(stamp)" >> $LOG
  [ $S -ne 0 ] && stop $S
  need_free $SPEED_MIB "speed smoke B (two targets)"
  run $L/speed-smoke-b.log scripts/ov_b2_speed.py --spec $D/spec-b.json --exclusive --gate-hours $GATE_HOURS \
      --arms $ARMS_B --ar-passes 0 --limit 2 --passes 1 --output-dir $SPEED_B-smoke
  S=$?; echo "speed smoke B exit $S | $(grep '^\[.*done:' $L/speed-smoke-b.log | tail -1 | sed 's/^\[[^]]*\] //' | cut -c1-200) $(stamp)" >> $LOG
  [ $S -ne 0 ] && stop $S
  echo "$(stamp) smoke_identity_max=$SMOKE_IDENTITY_MAX" > $L/smoke.ok
  echo "smoke ok $(stamp)" >> $LOG
fi
if [ "$ONLY_SMOKE" = 1 ]; then
  echo "chain end smoke-only failed=0 $(stamp)" >> $LOG
  exit 0
fi

# 2. Full sets: one label after the other, SHARDS processes each.
for LABEL in dspark-base-strict dspark-w3-strict dspark-w1-strict; do
  LINES=$(cat $FULLSET/$LABEL/*.jsonl 2>/dev/null | wc -l)
  if [ "$LINES" -ge $TOTAL_LINES ]; then
    echo "full set $LABEL: $LINES lines; skip $(stamp)" >> $LOG
    continue
  fi
  need_free $((SHARDS * MIB_PER_SHARD)) "full set $LABEL ($SHARDS shards, $LINES lines before)"
  PIDS=()
  for K in $(seq 0 $((SHARDS - 1))); do
    run $L/fullset-$LABEL-shard$K.log scripts/vd_v1_fullset.py --drafter-kind dspark --arms strict --arm-labels $LABEL \
        $(adapter_args $LABEL) --output-dir $FULLSET --shard $K --num-shards $SHARDS &
    PIDS+=($!)
    echo "full set $LABEL shard $K started (pid $!) $(stamp)" >> $LOG
  done
  FAIL=0
  for K in $(seq 0 $((SHARDS - 1))); do
    wait ${PIDS[$K]}; S=$?
    echo "full set $LABEL shard $K exit $S $(stamp)" >> $LOG
    [ $S -ne 0 ] && FAIL=$((FAIL + 1))
  done
  [ $FAIL -ne 0 ] && { echo "chain end failed=$FAIL $(stamp)" >> $LOG; exit 1; }
done

# 3. Gate before the speed steps.
run $L/gate.log scripts/vd_v1_speed.py --gate-only --gate-hours $GATE_HOURS
S=$?; echo "gate exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S

# 4. and 5. Speed main A and B: 3 passes each, one process each.
for P in a b; do
  if [ $P = a ]; then OUT=$SPEED_A; ARMS=$ARMS_A; AR=1; else OUT=$SPEED_B; ARMS=$ARMS_B; AR=0; fi
  if speed_done $OUT; then
    echo "speed main ${P^^}: $OUT/summary.json says complete; skip $(stamp)" >> $LOG
    continue
  fi
  need_free $SPEED_MIB "speed main ${P^^} (two targets)"
  run $L/speed-main-$P.log scripts/ov_b2_speed.py --spec $D/spec-$P.json --exclusive --gate-hours $GATE_HOURS \
      --arms $ARMS --ar-passes $AR --passes 3 --max-new-tokens 2048 --output-dir $OUT
  S=$?; echo "speed main ${P^^} exit $S | $(grep '^\[.*done:' $L/speed-main-$P.log | tail -1 | sed 's/^\[[^]]*\] //' | cut -c1-200) $(stamp)" >> $LOG
  [ $S -ne 0 ] && stop $S
done
echo "gpu part end failed=0 $(stamp)" >> $LOG

# 6. Post step (CPU only; no GPU). A failure here does not make the GPU part fail.
echo "post step start (CPU only; log $L/post.log) $(stamp)" >> $LOG
CUDA_VISIBLE_DEVICES= bash $D/post-dspark-g4-3090.sh >> $L/post.out 2>&1 < /dev/null
S=$?
if [ $S -eq 0 ]; then
  echo "post step exit 0: $D/report.md, $D/summary.json $(stamp)" >> $LOG
else
  echo "post step FAILED exit $S (the GPU part is done; see $L/post.log; run again: bash $D/post-dspark-g4-3090.sh) $(stamp)" >> $LOG
fi
echo "chain end failed=0 post_exit=$S $(stamp)" >> $LOG
exit 0
