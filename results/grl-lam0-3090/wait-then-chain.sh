#!/bin/bash
# Queue for the grl-lam0-3090 chain (prepared 2026-12-01 IST; user: "lam = 0 control"; copy of results/grl-3090).
# 1. Wait for the guarded-rl-v1 run "lam0" on praj to end (poll every 5 min, up to TRAIN_WAIT_HOURS, default 14).
#    - praj run.out says "run lam0 complete": pull the run to friday (results/guarded-rl-v1/pull-from-praj.sh, RUN=lam0),
#      then check that the local adapter_model.safetensors has the same sha256 as on praj and that
#      training-record.json is there. Then go to step 2.
#    - praj run.out says the run stopped before the end, failed, hit the retry limit or exit 4 (MBPP bridge): no eval;
#      exit 2. (A stopped run is not the pre-registered final adapter.)
#    - ssh errors are logged; the queue tries again at the next poll.
# 2. Wait until the shared 3090 has room: at least NEED_MIB free in CHECKS checks in a row (one per minute), up to
#    WAIT_HOURS (default 72), as results/d5g8k0-3090/wait-then-chain.sh. Then exec the chain (same SHARDS, GATE_HOURS).
# Log: results/grl-lam0-3090/logs/chain.log (IST). Cancel while waiting: pkill -f 'grl-lam0-3090/wait-then-chain.sh'
# Start (detached): setsid nohup bash results/grl-lam0-3090/wait-then-chain.sh > results/grl-lam0-3090/logs/queue.out 2>&1 < /dev/null &
cd /home/vipen/Documents/viplol/target-drift || exit 1
mkdir -p results/grl-lam0-3090/logs
LOG=results/grl-lam0-3090/logs/chain.log
R=/data/group_ravi/users/pratyush.jena/misc/flowday
RUN_OUT=$R/logs/guarded-rl-v1/lam0/run.out
REMOTE_ADAPTER=$R/models/target-drift/guarded-rl-v1/lam0
ADAPTER=/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/lam0-praj
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
WAIT_HOURS=${WAIT_HOURS:-72}
TRAIN_WAIT_HOURS=${TRAIN_WAIT_HOURS:-14}
CHECKS=${CHECKS:-10}
NEED_MIB=${NEED_MIB:-$((SHARDS * 11000 + 1000))}
stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
exec 7> results/grl-lam0-3090/logs/queue.lock
if ! flock -n 7; then echo "another grl-lam0-3090 queue runs; stop $(stamp)" >> $LOG; exit 1; fi
echo "queue start: wait for praj run lam0 (up to $TRAIN_WAIT_HOURS h), then $NEED_MIB MiB free in $CHECKS checks $(stamp)" >> $LOG
pulled=0
for i in $(seq 1 $((TRAIN_WAIT_HOURS * 12))); do
  if [ -f "$ADAPTER/training-record.json" ] && [ -f "$ADAPTER/adapter_model.safetensors" ]; then
    a=$(sha256sum "$ADAPTER/adapter_model.safetensors" | cut -d' ' -f1)
    b=$(ssh -o BatchMode=yes -o ConnectTimeout=30 praj "sha256sum $REMOTE_ADAPTER/adapter_model.safetensors" 2>/dev/null | cut -d' ' -f1)
    if [ -n "$b" ] && [ "$a" = "$b" ]; then
      echo "adapter on friday matches praj (sha256 $a); training-record.json present $(stamp)" >> $LOG
      pulled=1; break
    fi
    echo "adapter check: friday $a, praj '${b:-ssh error}'; pull again $(stamp)" >> $LOG
  fi
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=30 praj "tail -5 $RUN_OUT" 2>/dev/null)
  if [ $? -ne 0 ]; then
    echo "ssh praj failed; try again in 5 min $(stamp)" >> $LOG
  elif echo "$out" | grep -q "run lam0 complete"; then
    pulls=$((${pulls:-0} + 1))
    if [ $pulls -gt 5 ]; then echo "5 pulls did not give a matching adapter; chain not started $(stamp)" >> $LOG; exit 4; fi
    echo "praj run lam0 complete; pull $pulls of 5 $(stamp)" >> $LOG
    if RUN=lam0 bash results/guarded-rl-v1/pull-from-praj.sh >> $LOG 2>&1; then sleep 10; continue; fi
    echo "pull failed; try again in 5 min $(stamp)" >> $LOG
  elif echo "$out" | grep -q "stopped before the end\|trainer failed\|retry limit reached\|exit 4: the MBPP bridge\|did not become free"; then
    echo "praj run lam0 did not complete; NO eval. Last lines: $(echo "$out" | tr '\n' ' ' | cut -c1-600) $(stamp)" >> $LOG
    exit 2
  elif [ $((i % 12)) = 1 ]; then
    echo "waiting for praj run lam0: $(echo "$out" | tail -1 | cut -c1-200) $(stamp)" >> $LOG
  fi
  sleep 300
done
if [ $pulled != 1 ]; then echo "praj run lam0 did not end in $TRAIN_WAIT_HOURS h; chain not started $(stamp)" >> $LOG; exit 3; fi
echo "gpu wait start: need >= $NEED_MIB MiB free GPU memory in $CHECKS checks in a row (60 s apart), up to $WAIT_HOURS h $(stamp)" >> $LOG
ok=0
for i in $(seq 1 $((WAIT_HOURS * 60))); do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [[ "$FREE" =~ ^[0-9]+$ ]] && [ "$FREE" -ge "$NEED_MIB" ]; then ok=$((ok + 1)); else ok=0; fi
  if [ $((i % 60)) = 1 ]; then echo "waiting: free ${FREE} MiB, good checks in a row $ok/$CHECKS $(stamp)" >> $LOG; fi
  if [ $ok -ge "$CHECKS" ]; then
    echo "wait end: free ${FREE} MiB in $CHECKS checks; start chain (shards=$SHARDS gate_hours=$GATE_HOURS) $(stamp)" >> $LOG
    SHARDS=$SHARDS GATE_HOURS=$GATE_HOURS exec bash results/grl-lam0-3090/chain-grl-lam0-3090.sh
  fi
  sleep 60
done
echo "gpu wait timeout after $WAIT_HOURS h; chain not started $(stamp)" >> $LOG
exit 3
