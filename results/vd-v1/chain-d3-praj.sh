#!/bin/bash
# vd-v1 stage D3 on praj: the judge arms online (full sets, then speed in an exclusive window).
# Arms: judge-A_v, judge-B_v (D2 GO-value) and the post-hoc control omega-rank-k1-m2-ledger (rank by omega, then by
# the lower gap; not pre-registered). strict and delta-4-k1-m2-ledger are NOT run again for the full sets: they come
# from results/vd-v1-fullset (27 October 2026). Cap 2048, block 16, greedy, the pinned official decoder.
# Steps (each through run703.sh; a failed step stops the chain):
#   1. smoke:  2 prompts per set, strict + the 3 new arms, results/vd-v1-d3-smoke. The strict outputs must equal the
#              27 October outputs in results/vd-v1-fullset (else exit 4: the numerics changed).
#   2. parity: the 48 D1 dev prompts, cap 256, results/vd-v1-d3-parity. The online judge score of every candidate on
#              the strict path (shadow calls with theta = +inf, and the real calls up to the first admission) must
#              equal the offline score from the D1 features within 1e-3, with equal token classes (else exit 5).
#   3. full:   SHARDS processes (default 3) at the same time on the one 96 GB GPU, results/vd-v1-d3-fullset.
#   4. gate:   wait for 3 quiet polls 20 s apart (no GPU compute process, util <= 5 %, load <= 16); exit 3 after 6 h.
#   5. speed smoke: 2 prompts per set, 1 pass, 6 arms, no ar, results/vd-v1-d3-speed-smoke; hook-strict == strict
#              (else exit 4).
#   6. speed main: ONE process, 6 arms (strict hook-strict delta-4 judge-A_v judge-B_v omega-rank), official 5 sets
#              x 32 prompts, 3 passes, no ar, results/vd-v1-d3-speed. Steps 5 and 6 run the gate again before
#              their model load.
# Logs: $R/logs/vd-v1-d3-*.log; this chain: $R/logs/vd-v1-d3-chain.log (one exit line per step, then
# "chain end failed=N"). A second start resumes: each step skips the work in its output directory.
# Keep SHARDS the same on a resume.
# Usage on praj (detached):
#   cd $R/target-drift && nohup bash results/vd-v1/chain-d3-praj.sh > $R/logs/vd-v1-d3-chain.out 2>&1 < /dev/null &
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
cd $R/target-drift
LOG=$R/logs/vd-v1-d3-chain.log
SHARDS=${SHARDS:-3}
PROMPTS=$R/data/target-drift/vd-v1-d1/prompts.jsonl
JUDGE_ARMS="judge-A_v judge-B_v omega-rank-k1-m2-ledger"
SPEED_ARMS="strict hook-strict delta-4 judge-A_v judge-B_v omega-rank"
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
stop() { echo "chain end failed=1 $(stamp)" >> $LOG; exit $1; }
exec 9> $R/logs/vd-v1-d3-chain.lock
if ! flock -n 9; then echo "another vd-v1 D3 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
echo "chain start shards=$SHARDS $(stamp)" >> $LOG
for F in $PROMPTS results/vd-v1-fullset/manifest.json results/vd-v1-d1/manifest.json \
         configs/vd-v1/judge-A_v.spec.json configs/vd-v1/judge-B_v.spec.json \
         configs/vd-v1/omega-rank-k1-m2-ledger.spec.json; do
  if [ ! -f $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Smoke: 8 prompts x 4 arms; strict must equal the 27 October outputs.
$R/run703.sh $R/logs/vd-v1-d3-smoke.log scripts/vd_v1_fullset.py --limit 2 --arms strict $JUDGE_ARMS \
    --output-dir results/vd-v1-d3-smoke --identity-dir results/vd-v1-fullset --identity-arms strict
S=$?; echo "smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Judge parity on the D1 dev prompts: 3 arms x 2 calls x 48 prompts, cap 256.
$R/run703.sh $R/logs/vd-v1-d3-parity.log scripts/vd_v1_d3_parity.py --prompts $PROMPTS --arms $JUDGE_ARMS \
    --output-dir results/vd-v1-d3-parity
S=$?; echo "parity exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 3. Full sets: SHARDS processes at the same time.
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  $R/run703.sh $R/logs/vd-v1-d3-fullset-shard$K.log scripts/vd_v1_fullset.py --arms $JUDGE_ARMS \
      --output-dir results/vd-v1-d3-fullset --shard $K --num-shards $SHARDS &
  PIDS+=($!)
  echo "shard $K started (pid $!) $(stamp)" >> $LOG
done
FAIL=0
for K in $(seq 0 $((SHARDS - 1))); do
  wait ${PIDS[$K]}; S=$?
  echo "shard $K exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && FAIL=$((FAIL + 1))
done
[ $FAIL -ne 0 ] && { echo "chain end failed=$FAIL $(stamp)" >> $LOG; exit 1; }
# 4. Exclusive gate for the speed steps.
$R/run703.sh $R/logs/vd-v1-d3-speed-gate.log scripts/vd_v1_speed.py --gate-only
S=$?; echo "gate exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 5. Speed smoke (72 timed calls: 12 turns x 6 arms, + 18 warm-up calls); hook-strict must equal strict.
$R/run703.sh $R/logs/vd-v1-d3-speed-smoke.log scripts/vd_v1_speed.py --exclusive --arms $SPEED_ARMS --ar-passes 0 \
    --limit 2 --passes 1 --output-dir results/vd-v1-d3-speed-smoke --require-identity
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 6. Speed main run: one process.
$R/run703.sh $R/logs/vd-v1-d3-speed-main.log scripts/vd_v1_speed.py --exclusive --arms $SPEED_ARMS --ar-passes 0 \
    --output-dir results/vd-v1-d3-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "chain end failed=0 $(stamp)" >> $LOG
exit 0
