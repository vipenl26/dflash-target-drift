#!/bin/bash
# 3090 evaluation on friday of the OLD rollout finetune (D5-drafterled, best dev checkpoint step 7500; trained on
# harshajarvis on dflash5-delta4, 2026-11-17/18). User request 2026-11-18 07:40 UTC: "run the eval on friday".
#
# Same protocol as results/stack-3090 (the AUF + delta-4 stack baseline, x1.163 vs strict, -0.22 pt):
#   1. speed smoke: 2 prompts per set, 1 pass, all arms + hook-strict; hook-strict must equal strict (else exit 4).
#   2. speed main: arms strict, auf-strict, auf-delta4, d5old-strict, d5old-delta4; official 5 sets x 32 prompts;
#      3 passes; no ar; exclusive gate and watcher; ONE process (all ratios within one run). results/d5-3090-speed.
#      The speed part goes FIRST because the GPU is quiet now (the full sets do not need a quiet GPU).
#   3. full set: d5old-delta4 (D5 drafter, delta-4 rule), 2240 prompts (gsm8k, math500, humaneval, mbpp), cap 2048,
#      results/d5-3090-fullset/d5old-delta4. strict/delta-4 come from results/vd-v1-3090-fullset (28 Oct) and
#      auf-delta4 from results/stack-3090-fullset (13 Nov): not run again.
#   Grading and the report are CPU steps after the chain (by hand).
# Time: speed about 2.4 h (5 arms x 3 passes x about 9.5 min) + smoke 10 min; full set about 1.7-2 h. Total about 4.5 h.
# Launch: cd /home/vipen/Documents/viplol/target-drift && setsid nohup bash results/d5-3090/chain-d5-3090.sh \
#           > results/d5-3090/logs/chain.out 2>&1 < /dev/null &
# Watch: tail -f results/d5-3090/logs/chain.log   Stop: pkill -f chain-d5-3090.sh; pkill -f 'd5-3090'
# Resume: start again; the speed run skips calls that exist, the full set skips lines that exist.
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
L=results/d5-3090/logs
mkdir -p $L
LOG=$L/chain.log
GATE_HOURS=${GATE_HOURS:-24}
D5=/home/vipen/Documents/viplol/models/target-drift/dflash5-v1/D5-drafterled/checkpoint-007500
SPEC=results/d5-3090/spec.json
SPEED_ARMS="strict auf-strict auf-delta4 d5old-strict d5old-delta4"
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
if ! flock -n 9; then echo "another d5-3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) gate_hours=$GATE_HOURS drafter=$D5 $(stamp)" >> $LOG
for F in $PY $SPEC $D5/config.json $D5/model.safetensors configs/vd-v1/strict.json configs/vd-v1/delta-4-k1-m2-ledger.json \
         results/vd-v1-3090-fullset/manifest.json results/stack-3090-fullset/auf-delta4 \
         results/dflash-baseline-praj/mt-bench-prompts.json results/dflash-baseline-praj/mt-bench.json; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Speed smoke (hook-strict only here, for the identity check).
run $L/speed-smoke.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms strict hook-strict auf-strict auf-delta4 d5old-strict d5old-delta4 --ar-passes 0 --limit 2 --passes 1 \
    --require-identity --output-dir results/d5-3090-speed-smoke
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Speed main.
run $L/speed-main.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 0 --passes 3 --max-new-tokens 2048 --output-dir results/d5-3090-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 3. Full set of d5old-delta4.
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt 11000 ]; then
  echo "full set: free GPU memory '$FREE' MiB < 11000 MiB; stop $(stamp)" >> $LOG; stop 6
fi
run $L/fullset.log scripts/vd_v1_fullset.py --arms delta-4-k1-m2-ledger --arm-labels d5old-delta4 \
    --drafter-checkpoint $D5 --output-dir results/d5-3090-fullset
S=$?; echo "full set exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "chain end failed=0 $(stamp)" >> $LOG
exit 0
