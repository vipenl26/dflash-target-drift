#!/bin/bash
# Stack baseline on friday (one RTX 3090, SHARED): AUF drafter + delta-4 rule, full sets and 3-pass speed.
# Prepared 2026-11-11 (post step 6 added 2026-11-13). NOT RUN. Launch only after the user approves.
# Launch with results/stack-3090/wait-then-chain.sh (see results/stack-3090/README.md).
#
# Why: the 3090 has a 1-pass speed check of the stack (x1.162 vs strict, 29 Oct) but no accuracy and no 3 passes.
# This run gives the baseline that the drafter-rollouts pilot must beat (docs/drafter-rollouts-v1-plan-2026-11-11.md).
#
# What is new and what is reused:
#   - Reused (not run again): strict and delta-4 full sets on this GPU, results/vd-v1-3090-fullset (28 Oct).
#   - New full sets: auf-strict and auf-delta4 (the AUF drafter under the strict and delta-4 rules), 2240 prompts
#     (gsm8k, math500, humaneval, mbpp), cap 2048. One process runs both arms prompt-major (paired).
#   - New speed run: ar, strict, hook-strict, delta-4, auf-strict, auf-delta4 on the official 5 sets x 32 prompts,
#     3 passes, ar in pass 0 only, exclusive gate and watcher (the D4 protocol). All arms in one process, so the
#     ratios are within one run.
# Drafter: co-align-v1 drafter-auf checkpoint-006280 (sha256 ff7ca834...1495; the manifest records it again).
#
# Steps (a failed step stops the chain; one line per step in the chain log, UTC and IST):
#   1. full-set smoke: 2 prompts per set x 2 arms (16 calls), results/stack-3090-fullset-smoke.
#   2. full sets: 2240 prompts x 2 arms (4480 calls), results/stack-3090-fullset/{auf-strict,auf-delta4}.
#      SHARDS processes (1 or 2). Stop (exit 6) if the free GPU memory is less than SHARDS x 11000 MiB.
#      The full sets do not need a quiet GPU (correctness and rounds only).
#   3. gate: wait for 3 quiet polls (no GPU compute process of any user, util <= 5 %, load <= 16), up to GATE_HOURS.
#   4. speed smoke: 2 prompts per set, 1 pass, all arms; hook-strict must equal strict (else exit 4).
#   5. speed main: 3 passes, results/stack-3090-speed. ONE process.
#   6. post step (CPU only): results/stack-3090/post-stack-3090.sh grades the full sets, summarizes the speed run
#      and writes results/stack-3090/final-report.md. Its log: results/stack-3090/logs/post.log (and post.out).
#      A post failure does not make the GPU part fail: the chain log gets its own line, the exit stays 0.
#
# Expected time (from the 28 Oct 3090 chain): full sets about 2.5 to 3.5 h with SHARDS=1 (28 Oct 3090: strict
# 1.9 h + delta-4 1.7 h of call time over 2 shards), speed about 3.2 h (28 Oct: ar 39 min, each other arm about
# 9.5 min per pass; now 5 arms x 3 passes + ar; 3072 timed calls), smokes about 15 min, post step about 3 min (CPU).
# Total about 6 to 7 h, plus waits for a free GPU before the speed part.
#
# Logs: results/stack-3090/logs/ (chain.log, one log per step, chain.out). Lock: results/stack-3090/logs/chain.lock.
# Resume: start the chain again; each step skips the lines (full sets) or the calls (speed) that it wrote before.
# Exit codes: 0 done, 1 bad setting / input missing / another chain runs, 3 gate did not open, 4 hook-strict differs,
# 6 not sufficient free GPU memory, other codes come from a failed step (see its log). The post step (6) does not
# change the exit code; its result is the 'post step exit' line of the chain log.
#
# Launch (detached; ONLY after approval):
#   cd /home/vipen/Documents/viplol/target-drift && mkdir -p results/stack-3090/logs && \
#     SHARDS=1 GATE_HOURS=24 setsid nohup bash results/stack-3090/chain-stack-3090.sh \
#     > results/stack-3090/logs/chain.out 2>&1 < /dev/null &
# Watch: tail -f results/stack-3090/logs/chain.log    Stop: pkill -f chain-stack-3090.sh, then the python steps.
#
# After the chain: step 6 runs results/stack-3090/post-stack-3090.sh (CPU only). To run it again by hand:
#   cd /home/vipen/Documents/viplol/target-drift && bash results/stack-3090/post-stack-3090.sh
# The options of the grader and of the speed summary are in that script (tested on mock inputs, 2026-11-13).
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
L=results/stack-3090/logs
mkdir -p $L
LOG=$L/chain.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
AUF=/home/vipen/Documents/viplol/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
SPEC=results/stack-3090/spec.json
RULES="strict delta-4-k1-m2-ledger"
LABELS="auf-strict auf-delta4"
SPEED_ARMS="strict hook-strict delta-4 auf-strict auf-delta4"
MIB_PER_SHARD=11000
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
if ! flock -n 9; then echo "another stack-3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
if [ "$SHARDS" != 1 ] && [ "$SHARDS" != 2 ]; then echo "SHARDS must be 1 or 2, not '$SHARDS' $(stamp)" >> $LOG; exit 1; fi
if ! [[ "$GATE_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "GATE_HOURS must be a number, not '$GATE_HOURS' $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) shards=$SHARDS gate_hours=$GATE_HOURS $(stamp)" >> $LOG
for F in $PY $SPEC $AUF/config.json $AUF/model.safetensors configs/vd-v1/strict.json \
         configs/vd-v1/delta-4-k1-m2-ledger.json results/vd-v1-3090-fullset/manifest.json results/vd-v1-3090-fullset/strict/mbpp.shard1of2.jsonl \
         results/dflash-baseline-praj/mt-bench-prompts.json results/dflash-baseline-praj/mt-bench.json; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Full-set smoke: 16 calls.
run $L/fullset-smoke.log scripts/vd_v1_fullset.py --limit 2 --arms $RULES --arm-labels $LABELS \
    --drafter-checkpoint $AUF --output-dir results/stack-3090-fullset-smoke
S=$?; echo "full-set smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Full sets: SHARDS processes at the same time.
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
NEED=$((SHARDS * MIB_PER_SHARD))
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $NEED ]; then
  echo "full sets: free GPU memory '$FREE' MiB is less than $NEED MiB for $SHARDS shards; stop $(stamp)" >> $LOG
  stop 6
fi
echo "full sets: free GPU memory $FREE MiB, need $NEED MiB $(stamp)" >> $LOG
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  run $L/fullset-shard$K.log scripts/vd_v1_fullset.py --arms $RULES --arm-labels $LABELS \
      --drafter-checkpoint $AUF --output-dir results/stack-3090-fullset --shard $K --num-shards $SHARDS &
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
# 3. Gate before the speed steps.
run $L/gate.log scripts/vd_v1_speed.py --gate-only --gate-hours $GATE_HOURS
S=$?; echo "gate exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 4. Speed smoke: hook-strict must equal strict.
run $L/speed-smoke.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 1 --limit 2 --passes 1 --require-identity \
    --output-dir results/stack-3090-speed-smoke
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 5. Speed main: 3 passes, one process.
run $L/speed-main.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 1 --passes 3 --max-new-tokens 2048 --output-dir results/stack-3090-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "gpu part end failed=0 $(stamp)" >> $LOG
# 6. Post step (CPU only; no GPU). A failure here does not make the GPU part fail.
echo "post step start (CPU only; log $L/post.log) $(stamp)" >> $LOG
CUDA_VISIBLE_DEVICES= bash results/stack-3090/post-stack-3090.sh >> $L/post.out 2>&1 < /dev/null
S=$?
if [ $S -eq 0 ]; then
  echo "post step exit 0: results/stack-3090/final-report.md $(stamp)" >> $LOG
else
  echo "post step FAILED exit $S (the GPU part is done; see $L/post.log; run again: bash results/stack-3090/post-stack-3090.sh) $(stamp)" >> $LOG
fi
echo "chain end failed=0 post_exit=$S $(stamp)" >> $LOG
exit 0
