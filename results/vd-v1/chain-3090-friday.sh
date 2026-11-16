#!/bin/bash
# vd-v1 on friday (one RTX 3090, 24 GB, SHARED with other users): the rule delta-4-k1-m2-ledger against strict DFlash.
# This chain adapts chain-fullset-praj.sh and chain-speed-praj.sh. The bf16 numerics of the 3090 are not the same as
# on praj. Thus both arms run again here. There is no identity check against the praj outputs.
# Cap 2048, block 16, greedy, the pinned official decoder (third_party/dflash, revision 94e4abc5).
#
# Steps (a failed step stops the chain; the chain writes one line per step in the chain log):
#   1. gate 1:  wait for 3 quiet polls 20 s apart (no GPU compute process of any user, GPU util <= 5 %,
#               1-minute load <= 16). Wait up to GATE_HOURS (default 24). If the gate does not open: exit 3.
#   2. full-set smoke: 2 prompts per set x 2 arms (16 calls), results/vd-v1-3090-fullset-smoke.
#   3. full sets: gsm8k, math500, humaneval, mbpp (2240 prompts) x 2 arms (4480 calls), results/vd-v1-3090-fullset.
#               SHARDS processes (default 1; 1 or 2 only). Before the start, the chain reads the free GPU memory.
#               It stops (exit 6) if the free memory is less than SHARDS x 11000 MiB. One process needs about
#               10.3-10.9 GiB (praj: peak allocated 9.0 GiB, nvidia-smi footprint up to 1.5 GiB more).
#               2 shards fit only when no other user is on the GPU. Keep SHARDS the same on a resume.
#   4. gate 2:  the same gate as step 1 (the full sets do not need a quiet GPU, the speed steps do).
#   5. speed smoke: arms ar (pass 0 only), strict, hook-strict, delta-4; 2 prompts per set, 1 pass,
#               results/vd-v1-3090-speed-smoke. hook-strict must equal strict, else exit 4.
#   6. speed main: the same arms; official 5 sets x 32 prompts, 3 passes, ar in pass 0 only,
#               results/vd-v1-3090-speed. ONE process.
#   Steps 5 and 6 run the gate again (--exclusive) before their model load. During steps 5 and 6 a watcher marks
#   each call that overlaps a compute process of another user (or a load > 16) as contaminated.
#
# Logs: results/vd-v1/friday-logs/ (chain.log: one line per step, UTC and IST; one log per step; chain.out: the
# output of the chain itself). Lock: results/vd-v1/friday-logs/chain.lock (a second chain does not start).
# Resume: start the chain again. Each step skips the lines (full set) or the calls (speed) that it wrote before.
# Exit codes: 0 done, 1 bad setting or another chain runs, 3 gate did not open, 4 hook-strict differs from strict,
# 6 not sufficient free GPU memory for SHARDS, other codes come from a failed step (see its log).
#
# Launch (detached; it continues after the session ends):
#   cd /home/vipen/Documents/viplol/target-drift && mkdir -p results/vd-v1/friday-logs && \
#     SHARDS=1 GATE_HOURS=24 setsid nohup bash results/vd-v1/chain-3090-friday.sh \
#     > results/vd-v1/friday-logs/chain.out 2>&1 < /dev/null &
# Watch:  tail -f results/vd-v1/friday-logs/chain.log    Stop:  pkill -f chain-3090-friday.sh, then the python steps.
#
# After the chain (local CPU work; no GPU):
#   /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_fullset_grade.py --run-dir results/vd-v1-3090-fullset \
#       --rules delta-4-k1-m2-ledger --earlier-strict results/dflash-baseline-vipen-3090 \
#       --output-name 3090-fullset-correctness
#     (writes results/vd-v1/3090-fullset-correctness.md, .json and 3090-fullset-correctness/grades-<arm>.json.
#      --earlier-strict: the strict consistency check uses the 3090 cap-512 baseline (same GPU and torch 2.6.0).
#      The delta-4 consistency row compares with the praj cap-512 run: differences there are numerics only.)
#   /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_speed_report.py --input-dir results/vd-v1-3090-speed \
#       --fullset-dir results/vd-v1-3090-fullset --reference-dir results/dflash-baseline-vipen-3090 \
#       --md results/vd-v1/3090-speed.md --json results/vd-v1/3090-speed.json
#     (--fullset-dir and --reference-dir: compare the speed outputs with the 3090 outputs, not with the praj outputs.)
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
L=results/vd-v1/friday-logs
mkdir -p $L
LOG=$L/chain.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
ARMS="strict delta-4-k1-m2-ledger"
SPEED_ARMS="strict hook-strict delta-4"
MIB_PER_SHARD=11000
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
stop() { echo "chain end failed=1 $(stamp)" >> $LOG; exit $1; }
# run LOGFILE ARGS...: one python step; all its output goes to LOGFILE (appended).
run() {
  local out=$1; shift
  echo "=== start $(stamp): $PY -u $*" >> $out
  $PY -u "$@" >> $out 2>&1
  local s=$?
  echo "=== exit $s $(stamp)" >> $out
  return $s
}
exec 9> $L/chain.lock
if ! flock -n 9; then echo "another 3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
if [ "$SHARDS" != 1 ] && [ "$SHARDS" != 2 ]; then echo "SHARDS must be 1 or 2, not '$SHARDS' $(stamp)" >> $LOG; exit 1; fi
if ! [[ "$GATE_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "GATE_HOURS must be a number, not '$GATE_HOURS' $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) shards=$SHARDS gate_hours=$GATE_HOURS $(stamp)" >> $LOG
for F in $PY configs/vd-v1/strict.json configs/vd-v1/delta-4-k1-m2-ledger.json \
         results/dflash-baseline-praj/mt-bench-prompts.json results/dflash-baseline-praj/mt-bench.json; do
  if [ ! -f $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Gate 1.
run $L/gate1.log scripts/vd_v1_speed.py --gate-only --gate-hours $GATE_HOURS
S=$?; echo "gate 1 exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Full-set smoke: 16 calls.
run $L/fullset-smoke.log scripts/vd_v1_fullset.py --limit 2 --arms $ARMS --output-dir results/vd-v1-3090-fullset-smoke
S=$?; echo "full-set smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 3. Full sets: SHARDS processes at the same time.
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
NEED=$((SHARDS * MIB_PER_SHARD))
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $NEED ]; then
  echo "full sets: free GPU memory '$FREE' MiB is less than $NEED MiB for $SHARDS shards; stop $(stamp)" >> $LOG
  stop 6
fi
echo "full sets: free GPU memory $FREE MiB, need $NEED MiB $(stamp)" >> $LOG
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  run $L/fullset-shard$K.log scripts/vd_v1_fullset.py --arms $ARMS --output-dir results/vd-v1-3090-fullset \
      --shard $K --num-shards $SHARDS &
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
# 4. Gate 2.
run $L/gate2.log scripts/vd_v1_speed.py --gate-only --gate-hours $GATE_HOURS
S=$?; echo "gate 2 exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 5. Speed smoke: 48 timed calls (12 turns x 4 arms) + 12 warm-up calls; hook-strict must equal strict.
run $L/speed-smoke.log scripts/vd_v1_speed.py --exclusive --gate-hours $GATE_HOURS --arms $SPEED_ARMS --ar-passes 1 \
    --limit 2 --passes 1 --require-identity --output-dir results/vd-v1-3090-speed-smoke
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 6. Speed main: 1920 timed calls (576 per DFlash arm, 192 ar) + 12 warm-up calls; one process.
run $L/speed-main.log scripts/vd_v1_speed.py --exclusive --gate-hours $GATE_HOURS --arms $SPEED_ARMS --ar-passes 1 \
    --passes 3 --max-new-tokens 2048 --output-dir results/vd-v1-3090-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "chain end failed=0 $(stamp)" >> $LOG
exit 0
