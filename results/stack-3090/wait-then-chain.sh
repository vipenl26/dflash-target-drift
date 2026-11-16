#!/bin/bash
# Wait until the shared 3090 is IDLE, then start the stack-3090 chain.
# Idle = no GPU compute process of any user and GPU utilization <= 5 %, in 3 polls in a row (60 s apart).
# Up to WAIT_HOURS (default 72). User request 2026-11-13: "queue the run -- run it when the 3090 gpu is idle".
# (Before 2026-11-13 this script waited only for >= 12000 MiB free memory.)
cd /home/vipen/Documents/viplol/target-drift || exit 1
mkdir -p results/stack-3090/logs
LOG=results/stack-3090/logs/chain.log
WAIT_HOURS=${WAIT_HOURS:-72}
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
echo "wait start: need an idle GPU (no compute process, util <= 5 %) x3, up to $WAIT_HOURS h $(stamp)" >> $LOG
ok=0
last=""
for i in $(seq 1 $((WAIT_HOURS * 60))); do
  APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [ "$APPS" = 0 ] && [[ "$UTIL" =~ ^[0-9]+$ ]] && [ "$UTIL" -le 5 ]; then ok=$((ok+1)); else ok=0; fi
  # One log line per hour while waiting.
  if [ $((i % 60)) = 1 ]; then echo "waiting: $APPS compute processes, util ${UTIL}% $(stamp)" >> $LOG; fi
  if [ $ok -ge 3 ]; then
    echo "wait end: GPU idle; start chain $(stamp)" >> $LOG
    SHARDS=1 GATE_HOURS=24 exec bash results/stack-3090/chain-stack-3090.sh
  fi
  sleep 60
done
echo "wait timeout after $WAIT_HOURS h; chain not started $(stamp)" >> $LOG
exit 3
