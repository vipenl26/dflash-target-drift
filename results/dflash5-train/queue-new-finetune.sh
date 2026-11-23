#!/bin/bash
# Queue (runs on friday): when the OLD rollout finetune on harshajarvis ends, start a FRESH finetune on the NEW rollout.
# User request 2026-11-17 ~20:20 UTC: "after this finetune we are getting new rollout every 2 hours, we will start a
# fresh fine tune on that queue this after this is done"; "we will call them old rollout and new rollout"; "new
# rollout is running on praj, and every 2 hours chunks will be copied to friday".
#
# Names:
#   old rollout = dflash5-delta4 (40,000 train rows, cap 512). Old run = D5-drafterled (running on harshajarvis).
#   new rollout = the cap-2048 regen of the 25,539 cut rows: dflash5-cut2048-delta4 (friday, stopped),
#     dflash5-cut2048-rest-delta4 (praj, stopped), dflash5-cut2048-rest2-delta4 (praj, running; pulled to friday every
#     2 h by /home/vipen/Documents/viplol/logs/dflash10/pull-praj.sh).
#   New run = D5-new on the snapshot dflash5-delta4-new<UTC stamp>: the old rollout with each cut row that has a new
#     rollout row put in its place (scripts/dflash_replace_capped.py --partial). Cut rows with no new row stay (cap 512).
#
# Steps (one line per event in $QLOG; a failed step stops the queue, nothing is launched after it):
#   1. wait: poll harshajarvis every 5 min until train.out of the old run has "end exit". Exit != 0 -> stop.
#   2. pull the old run to friday (friday is main): results, logs, best-checkpoint.json, run-config.json, the best and
#      the last checkpoint (about 1.1 GB each). A failed pull is logged; the queue goes on (copy again by hand).
#   3. snapshot (friday CPU): dflash_replace_capped.py --partial with the new rollout rows that are on friday now.
#   4. push the snapshot + code to harshajarvis; md5 check of rollouts.jsonl.
#   5. wait for a free GPU on harshajarvis (< 2,000 MiB used, 3 checks 1 min apart; up to 12 h).
#   6. smoke (2 steps, longest rows, context up to 3,072) with mem cap 20 GiB; on a failure once more with 22.5 GiB.
#   7. launch the full new run detached (3 epochs, eval/checkpoint every 2,500 steps); check it runs after 2 min.
# Start (friday): setsid nohup bash results/dflash5-train/queue-new-finetune.sh > $L/logs/dflash5-train/queue.out 2>&1 < /dev/null &
# Stop the queue: pkill -f queue-new-finetune.sh  (a launched run on harshajarvis keeps going)
L=/home/vipen/Documents/viplol
H=harshajarvis
HR=/home/harsha/viplol/friday-run
PY=/home/vipen/.conda/envs/viplol/bin/python
TD=$L/target-drift
QLOG=$L/logs/dflash5-train/queue.log
EXP=dflash5-v1
OLD=D5-drafterled
NEW=${NEW_RUN:-D5-new}
REGEN="dflash5-cut2048-delta4 dflash5-cut2048-rest-delta4 dflash5-cut2048-rest2-delta4"
POLL=${POLL:-300}
mkdir -p $L/logs/dflash5-train $L/logs/dflash5-train-harshajarvis
cd $TD || exit 1
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
say() { echo "[$(stamp)] $*" >> $QLOG; echo "[$(stamp)] $*"; }
stop() { say "queue end failed (exit $1): $2"; exit $1; }
hs() { ssh -o ConnectTimeout=30 -o BatchMode=yes $H "$@"; }

exec 9> $L/logs/dflash5-train/queue.lock
flock -n 9 || { echo "another queue runs"; exit 1; }
say "queue start: wait for $OLD on $H, then $NEW on the new rollout ($REGEN)"

# ------------------------------------------------------------------ 1. wait for the old run
while true; do
  line=$(hs "grep 'end exit' $HR/logs/dflash5-train/train.out | tail -1" 2>/dev/null)
  if [ -n "$line" ]; then break; fi
  alive=$(hs "pgrep -f 'train_drafter.py.*--run-name $OLD ' >/dev/null && echo yes || echo no" 2>/dev/null)
  if [ "$alive" = no ]; then
    sleep 60   # the end line may come a moment after the process exits
    line=$(hs "grep 'end exit' $HR/logs/dflash5-train/train.out | tail -1" 2>/dev/null)
    [ -n "$line" ] && break
    stop 2 "$OLD is not running on $H and train.out has no end line (killed?). Last line: $(hs "tail -c 300 $HR/logs/dflash5-train/train.out" 2>/dev/null)"
  fi
  sleep $POLL
done
say "old run ended: $line"
[[ "$line" == *"end exit 0"* ]] || stop 3 "$OLD did not end with exit 0"

# ------------------------------------------------------------------ 2. pull the old run to friday
pull_ok=1
mkdir -p $TD/results/$EXP $L/models/target-drift/$EXP/$OLD
rsync -a --timeout=600 $H:$HR/target-drift/results/$EXP/$OLD $TD/results/$EXP/ || pull_ok=0
rsync -a --timeout=600 $H:$HR/logs/dflash5-train/ $L/logs/dflash5-train-harshajarvis/ || pull_ok=0
rsync -a --timeout=600 $H:$HR/models/target-drift/$EXP/$OLD/{best-checkpoint.json,run-config.json} \
  $L/models/target-drift/$EXP/$OLD/ || pull_ok=0
best=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['path'] or '')" \
  $L/models/target-drift/$EXP/$OLD/best-checkpoint.json 2>/dev/null)
last=$(hs "ls -d $HR/models/target-drift/$EXP/$OLD/checkpoint-* | sort | tail -1" 2>/dev/null)
for c in $best $last; do
  [ -n "$c" ] || continue
  rsync -a --timeout=1200 $H:$c $L/models/target-drift/$EXP/$OLD/ || pull_ok=0
  b=$(basename $c)
  a=$(hs "cd $(dirname $c) && find $b -type f -exec md5sum {} + | sort" 2>/dev/null)
  z=$(cd $L/models/target-drift/$EXP/$OLD && find $b -type f -exec md5sum {} + | sort)
  [ -n "$a" ] && [ "$a" = "$z" ] || { pull_ok=0; say "pull: md5 of $b differs"; }
done
if [ $pull_ok = 1 ]; then
  say "pull: $OLD results, logs, best ($(basename "${best:-none}")) and last ($(basename "${last:-none}")) checkpoints on friday, md5 OK"
else
  say "pull: WARNING: some copies failed; copy $OLD by hand later (the queue goes on)"
fi

# ------------------------------------------------------------------ 3. snapshot of the new rollout (friday, CPU)
DST=dflash5-delta4-new$(date -u +%Y%m%dT%H%MZ)
say "snapshot: rows on friday per run: $(for r in $REGEN; do echo -n "$r=$(cat $L/data/target-drift/$r/shards/rollouts.shard*.jsonl 2>/dev/null | wc -l) "; done)"
CUDA_VISIBLE_DEVICES= PYTHONPATH=$TD/scripts $PY scripts/dflash_replace_capped.py --partial --base dflash5-delta4 \
  --regen $REGEN --dst $DST >> $L/logs/dflash5-train/snapshot.log 2>&1 || stop 4 "snapshot failed (see $L/logs/dflash5-train/snapshot.log)"
say "snapshot $DST: $(tail -1 $L/logs/dflash5-train/snapshot.log | cut -c1-600)"

# ------------------------------------------------------------------ 4. push snapshot + code
hs "mkdir -p $HR/data/target-drift/$DST" || stop 5 "ssh $H failed"
rsync -a --timeout=1200 $L/data/target-drift/$DST/ $H:$HR/data/target-drift/$DST/ || stop 5 "push of $DST failed"
rsync -a --timeout=600 $TD/scripts $TD/configs $H:$HR/target-drift/ --exclude __pycache__ || stop 5 "push of code failed"
rsync -a --timeout=600 $TD/results/dflash5-train/run-harshajarvis.sh $H:$HR/target-drift/results/dflash5-train/ || stop 5 "push of run script failed"
a=$(md5sum < $L/data/target-drift/$DST/rollouts.jsonl); z=$(hs "md5sum < $HR/data/target-drift/$DST/rollouts.jsonl")
[ "$a" = "$z" ] || stop 5 "md5 of $DST/rollouts.jsonl differs on $H"
say "push: $DST and code on $H, md5 OK; disk free on $H: $(hs "df -h / | tail -1 | awk '{print \$4}'")"

# ------------------------------------------------------------------ 5. free GPU on harshajarvis
deadline=$(( $(date +%s) + 12 * 3600 )); ok=0
while [ $(date +%s) -lt $deadline ]; do
  n=0
  for i in 1 2 3; do
    used=$(hs "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1" 2>/dev/null | tr -dc 0-9)
    [ -n "$used" ] && [ "$used" -lt 2000 ] && n=$((n + 1))
    sleep 60
  done
  [ $n = 3 ] && { ok=1; break; }
  sleep $POLL
done
[ $ok = 1 ] || stop 6 "the $H GPU was not free for 12 h"
say "gpu: $H GPU free (used ${used} MiB)"

# ------------------------------------------------------------------ 6. smoke
cap=""
for c in 20 22.5; do
  hs "cd $HR/target-drift && SMOKE=1 RUN_NAME=$NEW SRC=$DST LEVERS_MEM_CAP_GIB=$c bash results/dflash5-train/run-harshajarvis.sh \
      > ../logs/dflash5-train/smoke-$NEW-cap$c.out 2>&1 < /dev/null"
  rc=$?
  peak=$(hs "grep -o '\"peak_gib\": [0-9.]*' $HR/logs/dflash5-train/smoke-$NEW-cap$c.out | tail -1" 2>/dev/null)
  say "smoke cap $c GiB: exit $rc ${peak}"
  [ $rc = 0 ] && { cap=$c; break; }
done
[ -n "$cap" ] || stop 7 "smoke failed at both memory caps (see $HR/logs/dflash5-train/smoke-$NEW-cap*.out on $H)"
hs "rm -rf $HR/models/target-drift/$EXP/$NEW-smoke"

# ------------------------------------------------------------------ 7. launch the new run
# cd first, then ONLY the nohup command in the background (a backgrounded "cd && ..." list keeps the ssh session open)
hs "cd $HR/target-drift || exit 1; RUN_NAME=$NEW SRC=$DST LEVERS_MEM_CAP_GIB=$cap setsid nohup bash results/dflash5-train/run-harshajarvis.sh \
    > $HR/logs/dflash5-train/train-$NEW.out 2>&1 < /dev/null & exit 0" < /dev/null
sleep 120
hs "pgrep -f 'train_drafter.py.*--run-name $NEW ' >/dev/null" || stop 8 "$NEW is not running 2 min after the launch: $(hs "tail -c 400 $HR/logs/dflash5-train/train-$NEW.out")"
steps=$(hs "grep -o '\"steps\": [0-9]*' $HR/models/target-drift/$EXP/$NEW/run-config.json" 2>/dev/null)
seqs=$(hs "grep -o '\"training_sequences\": [0-9]*' $HR/models/target-drift/$EXP/$NEW/run-config.json" 2>/dev/null)
say "launch: $NEW RUNNING on $H (src $DST, mem cap $cap GiB; $steps; $seqs). Log $HR/logs/dflash5-train/train-$NEW.out"
say "queue end failed=0"
exit 0
