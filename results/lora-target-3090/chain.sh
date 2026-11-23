#!/usr/bin/env bash
# Eval of the target LoRA d5-target-sft-g8k0 + original frozen DFlash-b16 drafter + strict rule, on friday (RTX 3090).
# Steps: 1. block replay on the 160-prompt DFlash benchmark cache (tokens per check, same blocks)
#        2. full sets, 2,240 problems, cap 2048, 2 shards (accuracy, rounds, tokens per check)
#        3. speed: strict vs lora-strict, 160 prompts, 3 passes, exclusive GPU (smoke first)
# Grading is done after the chain (CPU) against results/vd-v1-3090-fullset/strict.
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
A=/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0
OUT=results/lora-target-3090
L=$OUT/logs
mkdir -p $L
LOG=$L/chain.log
SPEC=$OUT/spec.json
SHARDS=${SHARDS:-2}
MIB_PER_SHARD=11000
GATE_HOURS=${GATE_HOURS:-24}
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
stop() { echo "chain end failed=1 $(stamp)" >> $LOG; exit $1; }
run() {
  local out=$1; shift
  echo "=== start $(stamp): $PY -u $*" >> $out
  $PY -u "$@" >> $out 2>&1
  local s=$?
  echo "=== exit $s $(stamp)" >> $out
  return $s
}
exec 9> $L/chain.lock
if ! flock -n 9; then echo "another lora-target chain runs; stop $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) adapter=$A shards=$SHARDS $(stamp)" >> $LOG
for F in $PY $SPEC $A/adapter_model.safetensors $A/adapter_config.json configs/vd-v1/strict.json \
         results/levers-v1/block-replay/cache-dflash-32.json results/vd-v1-3090-fullset/manifest.json \
         results/dflash-baseline-praj/mt-bench-prompts.json results/dflash-baseline-praj/mt-bench.json; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Block replay.
run $L/block-replay.log scripts/block_replay.py --config configs/levers-v1.json \
    --cache results/levers-v1/block-replay/cache-dflash-32.json --adapter $A --output-dir $OUT/block-replay
S=$?; echo "block replay exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Full sets: smoke, then SHARDS processes.
run $L/fullset-smoke.log scripts/vd_v1_fullset.py --limit 2 --arms strict --arm-labels lora-strict \
    --target-adapter $A --output-dir results/lora-target-3090-fullset-smoke
S=$?; echo "full-set smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
NEED=$((SHARDS * MIB_PER_SHARD))
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $NEED ]; then
  echo "full sets: free GPU memory '$FREE' MiB < $NEED MiB; stop $(stamp)" >> $LOG; stop 6
fi
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  run $L/fullset-shard$K.log scripts/vd_v1_fullset.py --arms strict --arm-labels lora-strict \
      --target-adapter $A --output-dir results/lora-target-3090-fullset --shard $K --num-shards $SHARDS &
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
# 3. Speed: smoke, then 3 passes (exclusive GPU only).
run $L/speed-smoke.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms strict lora-strict --ar-passes 0 --limit 2 --passes 1 --output-dir results/lora-target-3090-speed-smoke
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
run $L/speed-main.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms strict lora-strict --ar-passes 0 --passes 3 --max-new-tokens 2048 --output-dir results/lora-target-3090-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "chain end failed=0 $(stamp)" >> $LOG
exit 0
