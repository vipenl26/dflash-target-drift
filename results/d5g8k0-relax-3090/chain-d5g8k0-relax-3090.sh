#!/bin/bash
# d5g8k0-relax-3090 (2026-11-20 IST, user: "run relaxed acceptance eval on friday for lora finetune").
# The same chain as results/d5g8k0-3090/chain-d5g8k0-3090.sh (strict, done 05:58 IST), but with the RELAXED rule
# delta-4-k1-m2-ledger. Full set: d5g8k0-delta4 (LoRA target + pinned drafter + delta-4), 2240 prompts; baseline =
# REUSED 28 Oct base-target delta-4 records (results/vd-v1-3090-fullset/delta-4-k1-m2-ledger); step 1b checks the
# base target + delta-4 on 8 prompts against them (exit 4 if different). Speed: strict, hook-strict, delta-4,
# d5g8k0-strict, d5g8k0-delta4; 3 passes, 160 prompts, exclusive window; no ar arm (ar-passes 0).
# The comments below come from the strict chain; read "strict" in them as "delta-4" for the adapter arm.
# d5g8k0 on friday (one RTX 3090, SHARED): the finetuned target (Qwen3-4B + d5-target-sft g8k0 LoRA) against the
# pinned target, both with the pinned DFlash drafter and the strict (lossless) rule. Full sets and 3-pass speed.
# Prepared 2026-11-20 (IST). NOT RUN. Launch only after the user approves (see results/d5g8k0-3090/README.md).
# Template: results/stack-3090/chain-stack-3090.sh (13 Nov final 3090 evaluation).
#
# Question: with strict DFlash verification, does the finetuned target accept more drafter tokens (fewer rounds,
# more tokens per round), how fast is it, and does accuracy drop?
#
# What is new and what is reused:
#   - Reused (not run again): the strict full sets of the pinned target on this GPU, results/vd-v1-3090-fullset
#     (28 Oct; the same records as the 13 Nov baseline). Same script (vd_v1_fullset.py), same 2240 prompts, cap
#     2048, same decoder, models, torch / transformers / tokenizers versions. Step 1b runs the pinned target again on
#     8 prompts and stops (exit 4) if one output differs from the 28 Oct output.
#   - New full set: d5g8k0-strict (adapter merged with PEFT safe_merge, pinned drafter, strict), 2240 prompts.
#   - New speed run: ar (pass 0 only), strict, hook-strict, d5g8k0-strict on the official 5 sets x 32 prompts,
#     3 passes, exclusive gate and watcher. One process: the speed of both targets comes from the same run.
#     d5g8k0-strict uses the admission-hook path with the strict config, the same path as hook-strict.
#
# Steps (a failed step stops the chain; one line per step in the chain log, IST):
#   1. smoke: (a) adapter merge check (scripts/adapter_merge_check.py; LoRA merged, only layers 34-35 change);
#      (b) pinned target, 2 prompts per set, identity against the 28 Oct strict outputs (exit 4 if different);
#      (c) d5g8k0-strict, 2 prompts per set. Output: results/d5g8k0-3090-fullset-smoke, results/d5g8k0-3090/adapter-check.json.
#   2. full set: d5g8k0-strict, 2240 prompts, SHARDS processes (1 or 2), results/d5g8k0-3090-fullset/d5g8k0-strict.
#      Stop (exit 6) if the free GPU memory is less than SHARDS x 11000 MiB. No quiet GPU necessary.
#   3. gate: wait for 3 quiet polls (no foreign GPU compute process, util <= 5 %, load <= 16), up to GATE_HOURS.
#   4. speed smoke: 2 prompts per set, 1 pass, all arms; hook-strict must equal strict (else exit 4).
#      Stop (exit 6) first if the free GPU memory is less than SPEED_MIB (two targets and two drafters, ~18.5 GiB).
#   5. speed main: 3 passes, results/d5g8k0-3090-speed. ONE process.
#   6. post step (CPU only): results/d5g8k0-3090/post-d5g8k0-relax-3090.sh -> summary.json, report.md. A post failure
#      does not make the GPU part fail: the chain log gets its own line, the exit stays 0.
#
# Expected time (13 Nov 3090 logs and the 20 Nov smoke): smoke about 2 min; full set about 1.1 to 1.4 h with SHARDS=1
# (13 Nov: 2 arms x 2240 prompts in 2.33 h, one shard; the pinned-drafter strict arm is about 4 % slower than
# auf-strict); speed smoke about 8 min; speed main about 2.2 to 2.5 h (13 Nov: strict 30 min, hook-strict 30 min,
# ar 40 min of call time; d5g8k0-strict about 30 min); post step about 3 min. Total about 3.6 to 4.2 h, plus the
# waits for a free GPU.
#
# Logs: results/d5g8k0-3090/logs/ (chain.log, one log per step, chain.out). Lock: results/d5g8k0-3090/logs/chain.lock.
# Resume: start the chain again; each step skips the lines (full set) or the calls (speed) that it wrote before.
# Exit codes: 0 done, 1 bad setting / input missing / another chain runs / adapter check failed, 3 gate did not open,
# 4 the pinned target or hook-strict output differs, 6 not sufficient free GPU memory, other codes come from a
# failed step (see its log). The post step does not change the exit code; see the 'post step exit' line.
#
# Stale GPU context: nvidia-smi lists pid 3331875 ('[Not Found]', 638 MiB, since 13 Nov). The gate and the watcher
# ignore it only through SPEED_IGNORE_STALE_PIDS (default here: 3331875; it must stay nameless and <= 1024 MiB).
#
# Launch (detached; ONLY after approval): see results/d5g8k0-3090/README.md (wait-then-chain.sh).
PY=/home/vipen/.conda/envs/viplol/bin/python
cd /home/vipen/Documents/viplol/target-drift || exit 1
D=results/d5g8k0-relax-3090
L=$D/logs
mkdir -p $L
LOG=$L/chain.log
SHARDS=${SHARDS:-1}
GATE_HOURS=${GATE_HOURS:-24}
export SPEED_IGNORE_STALE_PIDS=${SPEED_IGNORE_STALE_PIDS:-3331875}
ADAPTER=/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/g8k0
LABEL=d5g8k0-delta4
RULE=delta-4-k1-m2-ledger
SPEC=$D/spec.json
BASE_FULLSET=results/vd-v1-3090-fullset
SPEED_ARMS="strict hook-strict delta-4 d5g8k0-strict $LABEL"
MIB_PER_SHARD=11000
SPEED_MIB=20000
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
exec 9> $L/chain.lock
if ! flock -n 9; then echo "another d5g8k0-relax-3090 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
if [ "$SHARDS" != 1 ] && [ "$SHARDS" != 2 ]; then echo "SHARDS must be 1 or 2, not '$SHARDS' $(stamp)" >> $LOG; exit 1; fi
if ! [[ "$GATE_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "GATE_HOURS must be a number, not '$GATE_HOURS' $(stamp)" >> $LOG; exit 1; fi
echo "chain start host=$(hostname) shards=$SHARDS gate_hours=$GATE_HOURS ignore_stale=$SPEED_IGNORE_STALE_PIDS $(stamp)" >> $LOG
for F in $PY $SPEC $ADAPTER/adapter_config.json $ADAPTER/adapter_model.safetensors configs/vd-v1/delta-4-k1-m2-ledger.json \
         $BASE_FULLSET/manifest.json $BASE_FULLSET/delta-4-k1-m2-ledger/mbpp.shard1of2.jsonl $BASE_FULLSET/strict/gsm8k.shard0of2.jsonl \
         results/dflash-baseline-praj/mt-bench-prompts.json results/dflash-baseline-praj/mt-bench.json \
         results/stack-3090/final-report.json; do
  if [ ! -e $F ]; then echo "input missing: $F $(stamp)" >> $LOG; stop 1; fi
done
# 1. Smoke. (a) adapter merge check, (b) pinned target identity against 28 Oct, (c) adapter arm.
run $L/smoke.log scripts/adapter_merge_check.py --adapter $ADAPTER --output $D/adapter-check.json
S=$?; echo "smoke adapter merge check exit $S $(stamp)" >> $L/smoke.log; echo "smoke adapter merge check exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop 1
run $L/smoke.log scripts/vd_v1_fullset.py --limit 2 --arms $RULE --arm-labels base-delta4 \
    --identity-dir $BASE_FULLSET --identity-arms $RULE --output-dir results/d5g8k0-relax-3090-fullset-smoke
S=$?; echo "smoke pinned-target identity exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
run $L/smoke.log scripts/vd_v1_fullset.py --limit 2 --arms $RULE --arm-labels $LABEL --target-adapter $ADAPTER \
    --output-dir results/d5g8k0-relax-3090-fullset-smoke
S=$?; echo "smoke adapter arm exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 2. Full set: SHARDS processes at the same time.
FREE=$(free_mib)
NEED=$((SHARDS * MIB_PER_SHARD))
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $NEED ]; then
  echo "full set: free GPU memory '$FREE' MiB is less than $NEED MiB for $SHARDS shards; stop $(stamp)" >> $LOG
  stop 6
fi
echo "full set: free GPU memory $FREE MiB, need $NEED MiB $(stamp)" >> $LOG
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  run $L/fullset-shard$K.log scripts/vd_v1_fullset.py --arms $RULE --arm-labels $LABEL --target-adapter $ADAPTER \
      --output-dir results/d5g8k0-relax-3090-fullset --shard $K --num-shards $SHARDS &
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
FREE=$(free_mib)
if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt $SPEED_MIB ]; then
  echo "speed: free GPU memory '$FREE' MiB is less than $SPEED_MIB MiB (two targets); stop $(stamp)" >> $LOG
  stop 6
fi
# 4. Speed smoke: hook-strict must equal strict.
run $L/speed-smoke.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 0 --limit 2 --passes 1 --require-identity \
    --output-dir results/d5g8k0-relax-3090-speed-smoke
S=$?; echo "speed smoke exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
# 5. Speed main: 3 passes, one process.
run $L/speed-main.log scripts/ov_b2_speed.py --spec $SPEC --exclusive --gate-hours $GATE_HOURS \
    --arms $SPEED_ARMS --ar-passes 0 --passes 3 --max-new-tokens 2048 --output-dir results/d5g8k0-relax-3090-speed
S=$?; echo "speed main exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && stop $S
echo "gpu part end failed=0 $(stamp)" >> $LOG
# 6. Post step (CPU only; no GPU). A failure here does not make the GPU part fail.
echo "post step start (CPU only; log $L/post.log) $(stamp)" >> $LOG
CUDA_VISIBLE_DEVICES= bash $D/post-d5g8k0-relax-3090.sh >> $L/post.out 2>&1 < /dev/null
S=$?
if [ $S -eq 0 ]; then
  echo "post step exit 0: $D/report.md, $D/summary.json $(stamp)" >> $LOG
else
  echo "post step FAILED exit $S (the GPU part is done; see $L/post.log; run again: bash $D/post-d5g8k0-relax-3090.sh) $(stamp)" >> $LOG
fi
echo "chain end failed=0 post_exit=$S $(stamp)" >> $LOG
exit 0
