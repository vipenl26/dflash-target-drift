#!/bin/bash
# f1-3090 (2026-11-20 IST, user: "run the full finetune eval on friday", "strict and delta-4").
# Target: F1-oldfull = full finetune of Qwen3-4B (all 36 decoder layers, LR 1e-5, 2 epochs, simple-drift p100 data,
# trained on praj 29 Oct 08:04-08:11 IST; copied from praj flowdrift to friday on 20 Nov, sha256 checked).
# Drafter: the pinned (frozen) DFlash drafter Qwen3-4B-DFlash-b16. Rules: strict (lossless) and delta-4-k1-m2-ledger.
# On praj (29 Oct) F1 had strict only: rounds x0.906, accuracy -4.15 pt. This is the first 3090 run and the first delta-4 run.
#
# Steps (a failed step stops the chain; one line per step in logs/chain.log, IST):
#   1. smoke: the pinned target with strict and with delta-4 on 2 prompts per set, identity against the 28 Oct 3090
#      records (results/vd-v1-3090-fullset; exit 4 if different); then F1 with both rules on 2 prompts per set.
#   2. full set: F1, arms strict + delta-4 (labels f1-strict, f1-delta4), 2240 prompts, cap 2048, SHARDS processes.
#      Baselines REUSED: 28 Oct 3090 strict and delta-4 records of the pinned target.
#   3. gate: quiet GPU (no foreign compute process) up to GATE_HOURS, then >= 20000 MiB free.
#   4. speed smoke (hook-strict must equal strict), 5. speed main: strict hook-strict delta-4 f1-strict f1-delta4,
#      official 5 sets x 32 prompts, 3 passes, cap 2048, exclusive gate and watcher, no ar arm.
#   6. post step (CPU only): results/f1-3090/post-f1-3090.sh -> report.md, summary.json (failure here keeps exit 0).
# Resume: start again; the full set and speed steps skip the work they wrote before.
# Start (detached): SHARDS=1 GATE_HOURS=24 setsid nohup bash results/f1-3090/chain-f1-3090.sh > results/f1-3090/logs/chain.out 2>&1 < /dev/null &
# Cancel: pkill -f "[c]hain-f1-3090.sh"; pkill -f "[v]d_v1_fullset.py.*F1-oldfull"; pkill -f "[o]v_b2_speed.py --spec results/f1-3090"
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
D=results/f1-3090
L=$D/logs
mkdir -p $L
LOG=$L/chain.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
export SPEED_IGNORE_STALE_PIDS=${SPEED_IGNORE_STALE_PIDS:-3331875}
CK=/home/vipen/Documents/viplol/models/target-drift/overnight-1029/F1-oldfull
RULE=delta-4-k1-m2-ledger
SPEC=$D/spec.json
BASE_FULLSET=results/vd-v1-3090-fullset
SPEED_ARMS="strict hook-strict delta-4 f1-strict f1-delta4"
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
if ! flock -n 9; then echo "another f1-3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
if [ "$SHARDS" != 1 ] && [ "$SHARDS" != 2 ]; then echo "SHARDS must be 1 or 2, not '$SHARDS' $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) shards=$SHARDS gate_hours=$GATE_HOURS ignore_stale=$SPEED_IGNORE_STALE_PIDS $(stamp)" >> $LOG
for F in $PY $SPEC $CK/config.json $CK/model-00001-of-00002.safetensors $CK/model-00002-of-00002.safetensors \
         configs/vd-v1/strict.json configs/vd-v1/$RULE.json $BASE_FULLSET/manifest.json \
         $BASE_FULLSET/strict/mbpp.shard1of2.jsonl $BASE_FULLSET/$RULE/mbpp.shard1of2.jsonl; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Smoke.
run $L/smoke.log scripts/vd_v1_fullset.py --limit 2 --arms strict $RULE --arm-labels base-strict base-delta4 \
    --identity-dir $BASE_FULLSET --identity-arms strict $RULE --output-dir results/f1-3090-fullset-smoke
S=$?; echo "smoke pinned-target identity (strict, delta-4) exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
run $L/smoke.log scripts/vd_v1_fullset.py --limit 2 --arms strict $RULE --arm-labels f1-strict f1-delta4 \
    --target-checkpoint $CK --output-dir results/f1-3090-fullset-smoke
S=$?; echo "smoke F1 arms exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Full set.
FREE=$(free_mib)
NEED=$((SHARDS * MIB_PER_SHARD))
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $NEED ]; then
  echo "full set: free GPU memory '$FREE' MiB is less than $NEED MiB for $SHARDS shards; stop $(stamp)" >> $LOG
  stop 6
fi
echo "full set: free GPU memory $FREE MiB, need $NEED MiB $(stamp)" >> $LOG
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  run $L/fullset-shard$K.log scripts/vd_v1_fullset.py --arms strict $RULE --arm-labels f1-strict f1-delta4 \
      --target-checkpoint $CK --output-dir results/f1-3090-fullset --shard $K --num-shards $SHARDS &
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
# 3. Gate.
run $L/gate.log scripts/vd_v1_speed.py --gate-only --gate-hours $GATE_HOURS
S=$?; echo "gate exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
FREE=$(free_mib)
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $SPEED_MIB ]; then
  echo "speed: free GPU memory '$FREE' MiB is less than $SPEED_MIB MiB (two targets); stop $(stamp)" >> $LOG
  stop 6
fi
# 4. Speed smoke.
run $L/speed-smoke.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 0 --limit 2 --passes 1 --require-identity \
    --output-dir results/f1-3090-speed-smoke
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 5. Speed main.
run $L/speed-main.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 0 --passes 3 --max-new-tokens 2048 --output-dir results/f1-3090-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "gpu part end failed=0 $(stamp)" >> $LOG
# 6. Post step (CPU only).
echo "post step start (CPU only; log $L/post.log) $(stamp)" >> $LOG
if [ -f $D/post-f1-3090.sh ]; then
  CUDA_VISIBLE_DEVICES= bash $D/post-f1-3090.sh >> $L/post.out 2>&1 < /dev/null
  S=$?
else
  S=127
fi
if [ $S -eq 0 ]; then
  echo "post step exit 0: $D/report.md, $D/summary.json $(stamp)" >> $LOG
else
  echo "post step FAILED exit $S (the GPU part is done; run again: bash $D/post-f1-3090.sh) $(stamp)" >> $LOG
fi
echo "chain end failed=0 post_exit=$S $(stamp)" >> $LOG
exit 0
