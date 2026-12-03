#!/bin/bash
# grl-relax-3090 on friday (one RTX 3090, SHARED): the guarded-RL target (Qwen3-4B + guarded-rl-v1 LoRA, run main,
# final adapter step 300, models/target-drift/guarded-rl-v1/main-praj) with the RELAXED rule delta-4-k1-m2-ledger and
# the pinned (frozen) DFlash drafter. Prepared and started 2026-12-02 IST (user: "Yes, prepare it", then "run it
# overnight"). Copy of results/d5g8k0-relax-3090/chain-d5g8k0-relax-3090.sh (line 13 adapter, 20 Nov); only the
# adapter path, the labels (grl-strict, grl-delta4) and the folders differ.
#
# Steps (a failed step stops the chain; one line per step in logs/chain.log, IST):
#   1. smoke: adapter merge check; pinned target with delta-4 on 2 prompts per set, identity against the 28 Oct records
#      (results/vd-v1-3090-fullset; exit 4 if different); grl-delta4 on 2 prompts per set.
#   2. full set: grl-delta4, 2240 prompts, cap 2048, SHARDS processes. Reused: 28 Oct strict and delta-4 records of the
#      pinned target; grl-strict from results/grl-3090-fullset (30 Nov).
#   3. gate: quiet GPU up to GATE_HOURS. 4. speed smoke (hook-strict must equal strict). 5. speed main: strict,
#      hook-strict, delta-4, grl-strict, grl-delta4; official 5 sets x 32 prompts, 3 passes, no ar arm.
#   6. post step (CPU only): results/grl-relax-3090/post-grl-relax-3090.sh -> report.md, summary.json.
# Decision rule: docs/guarded-rl-plan-2026-11-30.md section 10. Resume: start again (each step skips finished work).
# Stale GPU context pid 3331875 (638 MiB, nameless) is ignored through SPEED_IGNORE_STALE_PIDS.
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
D=results/grl-relax-3090
L=$D/logs
mkdir -p $L
LOG=$L/chain.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
export SPEED_IGNORE_STALE_PIDS=${SPEED_IGNORE_STALE_PIDS:-3331875}
ADAPTER=/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/main-praj
LABEL=grl-delta4
RULE=delta-4-k1-m2-ledger
SPEC=$D/spec.json
BASE_FULLSET=results/vd-v1-3090-fullset
SPEED_ARMS="strict hook-strict delta-4 grl-strict $LABEL"
MIB_PER_SHARD=11000
SPEED_MIB=20000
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
exec 9> $L/chain.lock
if ! flock -n 9; then echo "another grl-relax-3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
if [ "$SHARDS" != 1 ] && [ "$SHARDS" != 2 ]; then echo "SHARDS must be 1 or 2, not '$SHARDS' $(stamp)" >> $LOG; exit 1; fi
if ! [[ "$GATE_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "GATE_HOURS must be a number, not '$GATE_HOURS' $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) shards=$SHARDS gate_hours=$GATE_HOURS ignore_stale=$SPEED_IGNORE_STALE_PIDS $(stamp)" >> $LOG
for F in $PY $SPEC $ADAPTER/adapter_config.json $ADAPTER/adapter_model.safetensors configs/vd-v1/delta-4-k1-m2-ledger.json \
         $BASE_FULLSET/manifest.json $BASE_FULLSET/delta-4-k1-m2-ledger/mbpp.shard1of2.jsonl $BASE_FULLSET/strict/gsm8k.shard0of2.jsonl \
         results/dflash-baseline-praj/mt-bench-prompts.json results/dflash-baseline-praj/mt-bench.json \
         results/stack-3090/final-report.json; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Smoke. (a) adapter merge check, (b) pinned target identity against 28 Oct, (c) adapter arm.
run $L/smoke.log scripts/adapter_merge_check.py --adapter $ADAPTER --output $D/adapter-check.json
S=$?; echo "smoke adapter merge check exit $S $(stamp)" >> $L/smoke.log; echo "smoke adapter merge check exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop 1
run $L/smoke.log scripts/vd_v1_fullset.py --limit 2 --arms $RULE --arm-labels base-delta4 \
    --identity-dir $BASE_FULLSET --identity-arms $RULE --output-dir results/grl-relax-3090-fullset-smoke
S=$?; echo "smoke pinned-target identity exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
run $L/smoke.log scripts/vd_v1_fullset.py --limit 2 --arms $RULE --arm-labels $LABEL --target-adapter $ADAPTER \
    --output-dir results/grl-relax-3090-fullset-smoke
S=$?; echo "smoke adapter arm exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Full set: SHARDS processes at the same time.
FREE=$(free_mib)
NEED=$((SHARDS * MIB_PER_SHARD))
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $NEED ]; then
  echo "full set: free GPU memory '$FREE' MiB is less than $NEED MiB for $SHARDS shards; stop $(stamp)" >> $LOG
  stop 6
fi
echo "full set: free GPU memory $FREE MiB, need $NEED MiB $(stamp)" >> $LOG
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  run $L/fullset-shard$K.log scripts/vd_v1_fullset.py --arms $RULE --arm-labels $LABEL --target-adapter $ADAPTER \
      --output-dir results/grl-relax-3090-fullset --shard $K --num-shards $SHARDS &
  PIDS+=($!)
  echo "full-set shard $K started (pid $!) $(stamp)" >> $LOG
done
FAIL=0
for K in $(seq 0 $((SHARDS - 1))); do
  wait ${PIDS[$K]}; S=$?
  echo "full-set shard $K exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && FAIL=$((FAIL + 1))
done
[ $FAIL -ne 0 ] && { echo "chain end failed=$FAIL $(stamp)" >> $LOG; exit 1; }
# 3. Gate before the speed steps.
run $L/gate.log scripts/vd_v1_speed.py --gate-only --gate-hours $GATE_HOURS
S=$?; echo "gate exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
FREE=$(free_mib)
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $SPEED_MIB ]; then
  echo "speed: free GPU memory '$FREE' MiB is less than $SPEED_MIB MiB (two targets); stop $(stamp)" >> $LOG
  stop 6
fi
# 4. Speed smoke: hook-strict must equal strict.
run $L/speed-smoke.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 0 --limit 2 --passes 1 --require-identity \
    --output-dir results/grl-relax-3090-speed-smoke
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 5. Speed main: 3 passes, one process.
run $L/speed-main.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 0 --passes 3 --max-new-tokens 2048 --output-dir results/grl-relax-3090-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "gpu part end failed=0 $(stamp)" >> $LOG
# 6. Post step (CPU only; no GPU). A failure here does not make the GPU part fail.
echo "post step start (CPU only; log $L/post.log) $(stamp)" >> $LOG
CUDA_VISIBLE_DEVICES= bash $D/post-grl-relax-3090.sh >> $L/post.out 2>&1 < /dev/null
S=$?
if [ $S -eq 0 ]; then
  echo "post step exit 0: $D/report.md, $D/summary.json $(stamp)" >> $LOG
else
  echo "post step FAILED exit $S (the GPU part is done; see $L/post.log; run again: bash $D/post-grl-relax-3090.sh) $(stamp)" >> $LOG
fi
echo "chain end failed=0 post_exit=$S $(stamp)" >> $LOG
exit 0
