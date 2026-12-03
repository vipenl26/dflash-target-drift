#!/bin/bash
# Wait until the RTX 3090 has room for the dspark-relax-3090 chain, then start it (prepared 2026-11-29 IST).
# Template: results/dspark-g4-3090/wait-then-chain.sh. Room = at least NEED_MIB free GPU memory (default SHARDS x 11000 +
# 1000 MiB) in CHECKS checks in a row (default 10, one check per minute). A short gap between the jobs of other users
# thus does not start the chain. The chain itself waits for a quiet GPU (no foreign compute process) before each speed
# process (exclusive gate), so the full sets can start while the GPU is shared but the speed parts cannot.
# Up to WAIT_HOURS (default 72). Then 'exec' replaces this script with the chain (same SHARDS, GATE_HOURS, ONLY_SMOKE,
# FORCE_SMOKE, SPEED_MIB).
# Log: results/dspark-relax-3090/logs/chain.log (IST). Cancel while waiting: pkill -f 'dspark-relax-3090/wait-then-chain.sh'
cd /home/vipen/Documents/viplol/target-drift || exit 1
mkdir -p results/dspark-relax-3090/logs
LOG=results/dspark-relax-3090/logs/chain.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
ONLY_SMOKE=${ONLY_SMOKE:-0}
FORCE_SMOKE=${FORCE_SMOKE:-0}
SPEED_MIB=${SPEED_MIB:-14000}
WAIT_HOURS=${WAIT_HOURS:-72}
CHECKS=${CHECKS:-10}
NEED_MIB=${NEED_MIB:-$((SHARDS * 11000 + 1000))}
stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
echo "wait start: need >= $NEED_MIB MiB free GPU memory in $CHECKS checks in a row (60 s apart), up to $WAIT_HOURS h $(stamp)" >> $LOG
ok=0
for i in $(seq 1 $((WAIT_HOURS * 60))); do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [[ "$FREE" =~ ^[0-9]+$ ]] && [ "$FREE" -ge "$NEED_MIB" ]; then ok=$((ok + 1)); else ok=0; fi
  # One log line per hour while waiting.
  if [ $((i % 60)) = 1 ]; then echo "waiting: free ${FREE} MiB, good checks in a row $ok/$CHECKS $(stamp)" >> $LOG; fi
  if [ $ok -ge "$CHECKS" ]; then
    echo "wait end: free ${FREE} MiB in $CHECKS checks; start chain (shards=$SHARDS gate_hours=$GATE_HOURS only_smoke=$ONLY_SMOKE) $(stamp)" >> $LOG
    SHARDS=$SHARDS GATE_HOURS=$GATE_HOURS ONLY_SMOKE=$ONLY_SMOKE FORCE_SMOKE=$FORCE_SMOKE SPEED_MIB=$SPEED_MIB \
      exec bash results/dspark-relax-3090/chain-dspark-relax-3090.sh
  fi
  sleep 60
done
echo "wait timeout after $WAIT_HOURS h; chain not started $(stamp)" >> $LOG
exit 3
