#!/bin/bash
# Queue the DSpark + Qwen3-4B smoke check (correctness and rounds, no timing) behind the
# running d5g8k0-relax-3090 chain. Start only when, in CHECKS checks in a row 60 s apart:
#   * no process holds results/d5g8k0-relax-3090/logs/chain.lock open (read-only check, fuser),
#   * no GPU compute process runs except the known stale pid 3331875,
#   * at least NEED_MIB MiB GPU memory is free.
cd /home/vipen/Documents/viplol/target-drift || exit 1
PY=/home/vipen/.conda/envs/viplol/bin/python
D=results/dspark-smoke
LOG=$D/wait.log
CHECKS=${CHECKS:-10}
NEED_MIB=${NEED_MIB:-16000}
WAIT_HOURS=${WAIT_HOURS:-48}
STALE=3331875
CHAIN_LOCK=results/d5g8k0-relax-3090/logs/chain.lock
stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
exec 8> $D/smoke.lock
if ! flock -n 8; then echo "another dspark smoke waiter runs; stop $(stamp)" >> $LOG; exit 1; fi
echo "wait start: chain lock free + no other GPU process + >= $NEED_MIB MiB free, $CHECKS checks in a row $(stamp)" >> $LOG
ok=0
for i in $(seq 1 $((WAIT_HOURS * 60))); do
  idle=1
  if [ -e $CHAIN_LOCK ] && fuser -s $CHAIN_LOCK 2>/dev/null; then idle=0; fi  # read-only: a process holds the chain lock
  OTHERS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -v "^$STALE$" | grep -c .)
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [ "$OTHERS" != 0 ]; then idle=0; fi
  if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt "$NEED_MIB" ]; then idle=0; fi
  if [ $idle = 1 ]; then ok=$((ok + 1)); else ok=0; fi
  if [ $((i % 30)) = 1 ]; then echo "waiting: others=$OTHERS free=${FREE} MiB good=$ok/$CHECKS $(stamp)" >> $LOG; fi
  if [ $ok -ge "$CHECKS" ]; then
    echo "=== start smoke $(stamp)" >> $LOG
    $PY -u scripts/dspark_smoke.py --output $D/smoke.json >> $D/smoke.log 2>&1
    s=$?
    echo "=== smoke exit $s $(stamp)" >> $LOG
    exit $s
  fi
  sleep 60
done
echo "wait timeout after $WAIT_HOURS h; smoke not started $(stamp)" >> $LOG
exit 3
