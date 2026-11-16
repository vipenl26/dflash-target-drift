#!/bin/bash
# vd-v1 stage D4 speed run on praj: delta-4-k1-m2-ledger against strict DFlash in one exclusive GPU window.
# Arms ar (pass 0 only), strict, hook-strict, delta-4; official 5 sets x 32 prompts; 2048 new tokens; 3 passes.
# Steps (each through run703.sh, one srun step of job 703 at a time; nothing else of ours on the GPU):
#   1. gate:  wait for 3 quiet polls 20 s apart (no GPU compute process, GPU util <= 5 %, load <= 16); exit 3 after 6 h
#   2. smoke: 2 prompts per set, 1 pass, results/vd-v1-speed-smoke; it must show hook-strict == strict (else exit 4)
#   3. main:  ONE process (no shards), results/vd-v1-speed (records.jsonl, manifest.json, schedule.json, events.jsonl)
# Steps 2 and 3 run the same gate again before their model load. A failed step stops the chain.
# A second start resumes: each step skips the calls in its records.jsonl.
# Usage on praj (detached):
#   cd $R/target-drift && nohup bash results/vd-v1/chain-speed-praj.sh > $R/logs/vd-v1-speed-chain.out 2>&1 < /dev/null &
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
cd $R/target-drift
LOG=$R/logs/vd-v1-speed-chain.log
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
exec 9> $R/logs/vd-v1-speed-chain.lock
if ! flock -n 9; then echo "another vd-v1 speed chain runs; stop $(stamp)" >> $LOG; exit 1; fi
echo "chain start $(stamp)" >> $LOG
# 1. Exclusive gate.
$R/run703.sh $R/logs/vd-v1-speed-gate.log scripts/vd_v1_speed.py --gate-only
S=$?
if [ $S -ne 0 ]; then echo "gate exit $S $(stamp)" >> $LOG; echo "chain end failed=1 $(stamp)" >> $LOG; exit $S; fi
echo "gate open $(stamp)" >> $LOG
# 2. Smoke (about 48 timed calls + 12 warm-up calls). Stops the chain on failure.
$R/run703.sh $R/logs/vd-v1-speed-smoke.log scripts/vd_v1_speed.py --exclusive --limit 2 --passes 1 \
    --output-dir results/vd-v1-speed-smoke --require-identity
S=$?; echo "smoke exit $S $(stamp)" >> $LOG
if [ $S -ne 0 ]; then echo "chain end failed=1 $(stamp)" >> $LOG; exit $S; fi
# 3. Main run: one process.
$R/run703.sh $R/logs/vd-v1-speed-main.log scripts/vd_v1_speed.py --exclusive
S=$?; echo "main exit $S $(stamp)" >> $LOG
FAIL=0; [ $S -ne 0 ] && FAIL=1
echo "chain end failed=$FAIL $(stamp)" >> $LOG
exit $S
