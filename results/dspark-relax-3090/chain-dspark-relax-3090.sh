#!/bin/bash
# dspark-relax-3090 on friday (one RTX 3090): the official DSpark drafter with a RELAXED accept rule at decode time, on
# the base target Qwen3-4B (no adapter), against the best stack "AUF drafter + delta-4 rule" (auf-delta4: x1.163 speed
# against DFlash strict, -0.22 points; results/stack-3090/final-report.md). Full sets and 3-pass speed.
# Prepared 2026-11-29 (IST). Launch only after the user approves (see results/dspark-relax-3090/README.md).
# Templates: results/dspark-g4-3090/chain-dspark-g4-3090.sh (28 Nov, DSpark strict) and results/stack-3090/ (AUF arm).
#
# Question: is DSpark + a relaxed rule faster than auf-delta4 (same speed process), with accuracy not more than 1.0
# point below DFlash strict? The decision rule is in README.md ("Decision rule"), written before the run.
#
# Arms (base target, no adapter; DSpark = models/dspark_qwen3_4b_block7, verify block 8):
#   new full sets (2240 prompts each, cap 2048), ONE process for both arms (prompt-major, thus paired; same target):
#     dspark-g4 = DSpark + configs/vd-v1/sweep-g4-p30.json (gap 4, per_block 16, k_min 0, budget 30 %, loop guard 8)
#     dspark-d4 = DSpark + configs/vd-v1/delta-4-k1-m2-ledger.json (gap 4, 2 per block, k_min 1, ledger 2.8 %)
#     -> results/dspark-relax-3090-fullset/<label>/ (one manifest per label folder).
#   reused full sets (not run again): strict and delta-4-k1-m2-ledger (results/vd-v1-3090-fullset, 28 Oct, DFlash),
#     auf-delta4 (results/stack-3090-fullset, 13 Nov), dspark-base-strict (results/dspark-g4-3090-fullset, 28 Nov).
#   speed (official 5 sets x 32 prompts, 3 passes, cap 2048, no ar, exclusive gate and watcher), ONE process: strict and
#     delta-4 (built-in arms, pinned DFlash drafter), auf-delta4, dspark-base, dspark-g4, dspark-d4 (spec.json)
#     -> results/dspark-relax-3090-speed. ov_b2_speed.py loads the pinned target once: the AUF arm changes only the
#     drafter (the pinned target serves it), the three DSpark arms have no adapter (the pinned target, one shared DSpark
#     drafter). Thus all speed ratios are direct (same process, same exclusive window).
#
# Steps (a failed step stops the chain; one line per step in the chain log, IST):
#   0. preflight: python, spec.json, the rule configs, the DSpark and AUF files, the MT-Bench reference files and the
#      four reused full-set arms with 2240 lines each. Exit 1 if one is missing.
#   1. smoke (skipped on a resume when logs/smoke.ok exists; FORCE_SMOKE=1 runs it again):
#      (a) full-set smoke: dspark-g4 and dspark-d4 in one process, 2 prompts per set ->
#          results/dspark-relax-3090-fullset-smoke.
#      (b) admission check (scripts/dspark_relax_3090_report.py smoke, CPU): the admission share of each arm goes into
#          the chain log. Stop (exit 4) when dspark-g4 has no admission or when a record has more admissions than its
#          ledger allows (dspark-d4: floor(0.028 x committed + 2)).
#      (c) speed smoke: 2 prompts per set, 1 pass, all 6 arms, exclusive gate -> results/dspark-relax-3090-speed-smoke.
#          Stop (exit 6) first if the free GPU memory is less than SPEED_MIB.
#      ONLY_SMOKE=1: stop after step 1 (exit 0).
#   2. full sets: one process with both arms, SHARDS processes (1 or 2). Stop (exit 6) if the free GPU memory is less
#      than SHARDS x MIB_PER_SHARD. Skipped when both labels hold 2240 lines. A resume skips the lines that exist; it
#      must use the same SHARDS (the manifest records num_shards; another value stops the run).
#   3. gate: wait for 3 quiet polls (no foreign GPU compute process, util <= 5 %, load <= 16), up to GATE_HOURS.
#   4. speed main: 3 passes, cap 2048, its own exclusive gate. Skipped when summary.json says complete. Stop (exit 6)
#      first if the free GPU memory is less than SPEED_MIB.
#   5. post step (CPU only): results/dspark-relax-3090/post-dspark-relax-3090.sh -> report.md, summary.json (with the
#      verdict). A post failure does not make the GPU part fail: the chain log gets its own line, the exit stays 0.
#
# DRY_RUN=1: preflight, then the CPU dry runs of the full-set and speed commands (no model, no GPU, nothing written in
# the output folders), then exit 0. The lines go to logs/dry-run.log (not chain.log); no lock.
#
# Logs: results/dspark-relax-3090/logs/ (chain.log, one log per step, chain.out). Lock: logs/chain.lock.
# Exit codes: 0 done, 1 bad setting / input missing / another chain runs, 3 gate did not open, 4 the smoke admission
# check failed, 6 not sufficient free GPU memory, other codes come from a failed step (see its log). The post step does
# not change the exit code; see the 'post step exit' line.
#
# Stale GPU context: the gate and the watcher ignore pid 3331875 ('[Not Found]', 638 MiB, seen since 13 Nov, still
# listed on 29 Nov) only through SPEED_IGNORE_STALE_PIDS (default here: 3331875; it must stay nameless and <= 1024 MiB).
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
D=results/dspark-relax-3090
L=$D/logs
mkdir -p $L
DRY_RUN=${DRY_RUN:-0}
LOG=$L/chain.log
[ "$DRY_RUN" = 1 ] && LOG=$L/dry-run.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
ONLY_SMOKE=${ONLY_SMOKE:-0}
FORCE_SMOKE=${FORCE_SMOKE:-0}
export SPEED_IGNORE_STALE_PIDS=${SPEED_IGNORE_STALE_PIDS:-3331875}
MODELS=/home/vipen/Documents/viplol/models
DSPARK=$MODELS/dspark_qwen3_4b_block7
AUF=$MODELS/target-drift/co-align-v1/drafter-auf/checkpoint-006280
SPEC=$D/spec.json
FULLSET=results/dspark-relax-3090-fullset
SMOKE=results/dspark-relax-3090-fullset-smoke
SPEED=results/dspark-relax-3090-speed
RULES="sweep-g4-p30 delta-4-k1-m2-ledger"
LABELS="dspark-g4 dspark-d4"
SPEED_ARMS="strict delta-4 auf-delta4 dspark-base dspark-g4 dspark-d4"
# The reused full-set arms: <run folder>/<arm folder>.
REUSED="results/vd-v1-3090-fullset/strict results/vd-v1-3090-fullset/delta-4-k1-m2-ledger
        results/stack-3090-fullset/auf-delta4 results/dspark-g4-3090-fullset/dspark-base-strict"
MIB_PER_SHARD=${MIB_PER_SHARD:-11000}
SPEED_MIB=${SPEED_MIB:-14000}
TOTAL_LINES=2240
stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
stop() { echo "chain end failed=1 $(stamp)" >> $LOG; exit $1; }
run() {
  local out=$1; shift
  echo "=== start $(stamp): $PY -u $*" >> $out
  $PY -u "$@" >> $out 2>&1
  local s=$?
  echo "=== exit $s $(stamp)" >> $out
  return $s
}
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
need_free() {  # need_free MIB WHAT: stop (exit 6) when the free GPU memory is less than MIB
  local free; free=$(free_mib)
  if ! [[ "$free" =~ ^[0-9]+$ ]] || [ "$free" -lt "$1" ]; then
    echo "$2: free GPU memory '$free' MiB is less than $1 MiB; stop $(stamp)" >> $LOG
    stop 6
  fi
  echo "$2: free GPU memory $free MiB, need $1 MiB $(stamp)" >> $LOG
}
lines_of() { cat "$1"/*.jsonl 2>/dev/null | wc -l; }
speed_done() {  # speed_done DIR: the run wrote summary.json with complete true
  [ -f "$1/summary.json" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('complete') else 1)" "$1/summary.json"
}
if [ "$DRY_RUN" != 1 ]; then
  exec 9> $L/chain.lock
  if ! flock -n 9; then echo "another dspark-relax-3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
fi
if [ "$SHARDS" != 1 ] && [ "$SHARDS" != 2 ]; then echo "SHARDS must be 1 or 2, not '$SHARDS' $(stamp)" >> $LOG; exit 1; fi
if ! [[ "$GATE_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "GATE_HOURS must be a number, not '$GATE_HOURS' $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) dry_run=$DRY_RUN shards=$SHARDS gate_hours=$GATE_HOURS only_smoke=$ONLY_SMOKE speed_mib=$SPEED_MIB ignore_stale=$SPEED_IGNORE_STALE_PIDS $(stamp)" >> $LOG

# 0. Preflight.
for F in $PY $SPEC configs/vd-v1/strict.json configs/vd-v1/sweep-g4-p30.json configs/vd-v1/delta-4-k1-m2-ledger.json \
         $DSPARK/config.json $DSPARK/model.safetensors $AUF/config.json $AUF/model.safetensors \
         results/vd-v1-3090-fullset/manifest.json results/stack-3090-fullset/auf-delta4/manifest.json \
         results/dspark-g4-3090-fullset/dspark-base-strict/manifest.json \
         results/dflash-baseline-praj/mt-bench-prompts.json results/dflash-baseline-praj/mt-bench.json; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
for A in $REUSED; do
  N=$(lines_of $A)
  if [ "$N" != $TOTAL_LINES ]; then echo "reused full set $A: $N lines, not $TOTAL_LINES $(stamp)" >> $LOG; stop 1; fi
done
echo "preflight ok: inputs exist; reused full sets have $TOTAL_LINES lines each ($(echo $REUSED | tr ' ' ',')) $(stamp)" >> $LOG

if [ "$DRY_RUN" = 1 ]; then
  echo "dry run: full-set command (CPU, --dry-run): $PY -u scripts/vd_v1_fullset.py --drafter-kind dspark --arms $RULES --arm-labels $LABELS --output-dir $FULLSET --shard K --num-shards $SHARDS" >> $LOG
  CUDA_VISIBLE_DEVICES= run $LOG scripts/vd_v1_fullset.py --drafter-kind dspark --arms $RULES --arm-labels $LABELS \
      --output-dir $FULLSET --shard 0 --num-shards $SHARDS --dry-run
  S=$?; echo "dry run full set exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && exit $S
  echo "dry run: speed command (CPU, --dry-run): $PY -u scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS --arms $SPEED_ARMS --ar-passes 0 --passes 3 --max-new-tokens 2048 --output-dir $SPEED" >> $LOG
  CUDA_VISIBLE_DEVICES= run $LOG scripts/ov_b2_speed.py --spec $SPEC --arms $SPEED_ARMS --ar-passes 0 --passes 3 \
      --max-new-tokens 2048 --output-dir $SPEED --dry-run
  S=$?; echo "dry run speed exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && exit $S
  echo "dry run end: no model loaded, no GPU used $(stamp)" >> $LOG
  exit 0
fi

# 1. Smoke.
if [ -f $L/smoke.ok ] && [ "$FORCE_SMOKE" != 1 ]; then
  echo "smoke skipped: $L/smoke.ok exists ($(cat $L/smoke.ok)); FORCE_SMOKE=1 runs it again $(stamp)" >> $LOG
else
  rm -f $L/smoke.ok
  run $L/smoke.log scripts/vd_v1_fullset.py --drafter-kind dspark --limit 2 --arms $RULES --arm-labels $LABELS \
      --output-dir $SMOKE
  S=$?; echo "smoke full sets (dspark-g4, dspark-d4; 2 prompts per set) exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && stop $S
  OUT=$(CUDA_VISIBLE_DEVICES= $PY -u scripts/dspark_relax_3090_report.py smoke --run-dir $SMOKE \
        --rule dspark-g4=sweep-g4-p30 --rule dspark-d4=delta-4-k1-m2-ledger --require-admissions dspark-g4 2>&1)
  S=$?
  echo "$OUT" >> $L/smoke.log
  echo "$OUT" | while IFS= read -r line; do echo "$line $(stamp)" >> $LOG; done
  echo "smoke admission check exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && stop 4
  need_free $SPEED_MIB "speed smoke (one target, DFlash + AUF + DSpark drafters)"
  run $L/speed-smoke.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
      --arms $SPEED_ARMS --ar-passes 0 --limit 2 --passes 1 --output-dir $SPEED-smoke
  S=$?; echo "speed smoke exit $S | $(grep '^\[.*done:' $L/speed-smoke.log | tail -1 | sed 's/^\[[^]]*\] //' | cut -c1-220) $(stamp)" >> $LOG
  [ $S -ne 0 ] && stop $S
  PEAK=$($PY -c "import json,sys; print(f\"{json.load(open(sys.argv[1]))['peak_allocated_gib']:.2f}\")" \
         $SPEED-smoke/summary.json 2>/dev/null)
  echo "speed smoke memory: peak allocated ${PEAK:-?} GiB (summary.json); free now $(free_mib) MiB $(stamp)" >> $LOG
  echo "$(stamp)" > $L/smoke.ok
  echo "smoke ok $(stamp)" >> $LOG
fi
if [ "$ONLY_SMOKE" = 1 ]; then
  echo "chain end smoke-only failed=0 $(stamp)" >> $LOG
  exit 0
fi

# 2. Full sets: one process with both arms, SHARDS processes.
NG4=$(lines_of $FULLSET/dspark-g4); ND4=$(lines_of $FULLSET/dspark-d4)
if [ "$NG4" -ge $TOTAL_LINES ] && [ "$ND4" -ge $TOTAL_LINES ]; then
  echo "full sets: dspark-g4 $NG4 lines, dspark-d4 $ND4 lines; skip $(stamp)" >> $LOG
else
  need_free $((SHARDS * MIB_PER_SHARD)) "full sets ($SHARDS shards; dspark-g4 $NG4, dspark-d4 $ND4 lines before)"
  PIDS=()
  for K in $(seq 0 $((SHARDS - 1))); do
    run $L/fullset-shard$K.log scripts/vd_v1_fullset.py --drafter-kind dspark --arms $RULES --arm-labels $LABELS \
        --output-dir $FULLSET --shard $K --num-shards $SHARDS &
    PIDS+=($!)
    echo "full sets shard $K started (pid $!) $(stamp)" >> $LOG
  done
  FAIL=0
  for K in $(seq 0 $((SHARDS - 1))); do
    wait ${PIDS[$K]}; S=$?
    echo "full sets shard $K exit $S $(stamp)" >> $LOG
    [ $S -ne 0 ] && FAIL=$((FAIL + 1))
  done
  [ $FAIL -ne 0 ] && { echo "chain end failed=$FAIL $(stamp)" >> $LOG; exit 1; }
  echo "full sets: dspark-g4 $(lines_of $FULLSET/dspark-g4) lines, dspark-d4 $(lines_of $FULLSET/dspark-d4) lines $(stamp)" >> $LOG
fi

# 3. Gate before the speed step.
run $L/gate.log scripts/vd_v1_speed.py --gate-only --gate-hours $GATE_HOURS
S=$?; echo "gate exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S

# 4. Speed main: 3 passes, one process, six arms.
if speed_done $SPEED; then
  echo "speed main: $SPEED/summary.json says complete; skip $(stamp)" >> $LOG
else
  need_free $SPEED_MIB "speed main (one target, DFlash + AUF + DSpark drafters)"
  run $L/speed-main.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
      --arms $SPEED_ARMS --ar-passes 0 --passes 3 --max-new-tokens 2048 --output-dir $SPEED
  S=$?; echo "speed main exit $S | $(grep '^\[.*done:' $L/speed-main.log | tail -1 | sed 's/^\[[^]]*\] //' | cut -c1-220) $(stamp)" >> $LOG
  [ $S -ne 0 ] && stop $S
fi
echo "gpu part end failed=0 $(stamp)" >> $LOG

# 5. Post step (CPU only; no GPU). A failure here does not make the GPU part fail.
echo "post step start (CPU only; log $L/post.log) $(stamp)" >> $LOG
CUDA_VISIBLE_DEVICES= bash $D/post-dspark-relax-3090.sh >> $L/post.out 2>&1 < /dev/null
S=$?
if [ $S -eq 0 ]; then
  echo "post step exit 0: $D/report.md, $D/summary.json $(stamp)" >> $LOG
  grep -h '^verdict ' $L/post.log 2>/dev/null | tail -2 | while IFS= read -r line; do echo "$line" >> $LOG; done
else
  echo "post step FAILED exit $S (the GPU part is done; see $L/post.log; run again: bash $D/post-dspark-relax-3090.sh) $(stamp)" >> $LOG
fi
echo "chain end failed=0 post_exit=$S $(stamp)" >> $LOG
exit 0
