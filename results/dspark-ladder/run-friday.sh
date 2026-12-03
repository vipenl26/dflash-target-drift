#!/bin/bash
# DSpark gap sweep on friday (RTX 3090 24 GB, no Slurm). Made 2026-11-26 IST (user: "pause the rollout and run the sweep").
# Plan: docs/dspark-ladder-plan-2026-11-24.md. Arms: dspark_ladder.py --arm-set sweep = L0 + S2/S4/S6/S8/S12/S16
# (greedy DSpark drafts, gap 2-16 nats, ledger cap 30 %, loop guard 8). Prompts: source run dspark-gapsweep-v1
# (scripts/gap_sweep_prompts.py: 128 pilot train rows + 48 dev rows + 150 new reference rows) = 326 per arm.
# Steps (ONLY="..." picks some; default all, in this order):
#   preflight  files, DSpark sha256, source-run sha256, CPU unit tests, no other GPU job of ours, free GPU memory
#   plan       (CPU) arms.json
#   run        SHARDS GPU processes of dspark_ladder.py run (20 s apart), all under ONE flock of the GPU lock
#   merge      (CPU) arms/<arm>.jsonl + summary.json
#   score      one GPU process of scripts/ladder_score.py (target NLL, rare-token rate) -> scores.jsonl
#   quality    (CPU) scripts/ladder_quality.py -> $OUT/quality.md, quality.json, samples.html, grading/packet.jsonl
# Options: RUN (default dspark-gapsweep), SRC (default dspark-gapsweep-v1), ARM_SET (default sweep), SHARDS (default 2),
#   LIMIT=<n> (smoke: n work items per process; merge uses --partial), HOURS (time limit of the run step, default 8),
#   OUT (default results/dspark-ladder/<RUN without "dspark-">), MIN_FREE_MIB (default 20480).
# Smoke:  RUN=dspark-gapsweep-smoke LIMIT=2 bash results/dspark-ladder/run-friday.sh
# Launch: mkdir -p ../logs/dspark-gapsweep && setsid nohup bash results/dspark-ladder/run-friday.sh \
#           > ../logs/dspark-gapsweep/run.out 2>&1 < /dev/null &
# Watch:  tail -f ../logs/dspark-gapsweep/run.log ; tail -n 2 ../logs/dspark-gapsweep/run.shard*.log
# Stop:   kill the PIDs of "scripts/dspark_ladder.py run" (ps -eo pid,cmd | grep "[d]spark_ladder.py run") and of this
#         script. A stop is safe: a new launch resumes (each process skips the rows in its shard file). Keep SHARDS.
# Data: data/target-drift/$RUN. Logs: logs/dspark-gapsweep/ (run.log, run.shard<K>.log, cpu.log, score.log).
R=/home/vipen/Documents/viplol
cd $R/target-drift || exit 1
L=${LOGS:-$R/logs/dspark-gapsweep}
mkdir -p $L
PY=/home/vipen/.conda/envs/viplol/bin/python
export PYTHONPATH=$R/target-drift/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    TD_SKIP_CODE_TESTS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
GPU_LOCK=$R/target-drift/results/overnight-1029/gpu.lock
RUN=${RUN:-dspark-gapsweep}
SRC=${SRC:-dspark-gapsweep-v1}
ARM_SET=${ARM_SET:-sweep}
SHARDS=${SHARDS:-2}
OUT=${OUT:-results/dspark-ladder/${RUN#dspark-}}
ONLY=${ONLY:-"preflight plan run merge score quality"}
MIN_FREE_MIB=${MIN_FREE_MIB:-20480}
EXTRA="--run $RUN --source-run $SRC${LIMIT:+ --limit $LIMIT}"
PARTIAL=${LIMIT:+--partial}
DSPARK=$R/models/dspark_qwen3_4b_block7
DSPARK_SHA=f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7
ist() { TZ=Asia/Kolkata date '+%F %T IST'; }
say() { echo "[$(ist)] $*" | tee -a $L/run.log; }
stop() { say "sweep end failed: $*"; exit 1; }
want() { [[ " $ONLY " == *" $1 "* ]]; }
cpu() { CUDA_VISIBLE_DEVICES= $PY "$@" >> $L/cpu.log 2>&1; }
# Python processes on the GPU (the desktop processes are not python). Prints "pid name" lines.
gpu_python() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    c=$(ps -p "$p" -o comm= 2>/dev/null); [[ "$c" == python* ]] && echo "$p $c"
  done
}
say "sweep start run=$RUN src=$SRC arm_set=$ARM_SET shards=$SHARDS only=[$ONLY] limit=${LIMIT:-none} out=$OUT"
if want preflight; then
  for f in $PY scripts/dspark_ladder.py scripts/ladder_score.py scripts/ladder_quality.py \
           $R/data/target-drift/$SRC/prompts.jsonl $R/data/target-drift/$SRC/manifest.json \
           $R/models/Qwen3-4B/config.json $DSPARK/model.safetensors; do
    [ -e $f ] || stop "missing $f"
  done
  b=$(sha256sum $DSPARK/model.safetensors | cut -d' ' -f1)
  [ "$b" = "$DSPARK_SHA" ] || stop "DSpark sha256 $b, expected $DSPARK_SHA"
  want_sha=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['outputs']['prompts_sha256'])" \
             $R/data/target-drift/$SRC/manifest.json)
  got_sha=$(sha256sum $R/data/target-drift/$SRC/prompts.jsonl | cut -d' ' -f1)
  [ "$want_sha" = "$got_sha" ] || stop "source prompts sha256 $got_sha, manifest $want_sha"
  cpu -m unittest tests.test_dspark_ladder tests.test_dspark_rollouts || stop "unit tests failed (see $L/cpu.log)"
  busy=$(gpu_python)
  [ -z "$busy" ] || stop "python processes on the GPU: $(echo $busy | tr '\n' ' ')"
  used_mib=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1)
  free_mib=$(echo "$used_mib" | awk -F', *' '{print $2 - $1}')
  [ "${free_mib:-0}" -ge $MIN_FREE_MIB ] || stop "free GPU memory ${free_mib} MiB < $MIN_FREE_MIB MiB"
  say "preflight OK: DSpark sha256, source sha256 ${got_sha:0:12}, unit tests, GPU free ${free_mib} MiB"
fi
if want plan; then
  cpu scripts/dspark_ladder.py plan --run $RUN --source-run $SRC --arm-set $ARM_SET || stop "plan (see $L/cpu.log)"
  say "plan: $(tail -n 7 $L/cpu.log | tr '\n' ' ')"
fi
if want run; then
  say "run start"
  timeout --kill-after=120 ${HOURS:-8}h flock "$GPU_LOCK" env PY=$PY L=$L SHARDS=$SHARDS EXTRA="$EXTRA" bash -c '
    pids=()
    for K in $(seq 0 $((SHARDS - 1))); do
      $PY scripts/dspark_ladder.py run --shard $K --num-shards $SHARDS $EXTRA >> $L/run.shard$K.log 2>&1 < /dev/null &
      pids+=($!)
      sleep ${DR_GAP:-20}
    done
    rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    exit $rc'
  rc=$?; say "run exit $rc"
  [ $rc = 0 ] || stop "run (see $L/run.shard*.log)"
fi
if want merge; then
  cpu scripts/dspark_ladder.py merge --run $RUN --source-run $SRC $PARTIAL || stop "merge (see $L/cpu.log)"
  say "merge: $(tail -n 1 $L/cpu.log)"
fi
if want score; then
  flock "$GPU_LOCK" $PY scripts/ladder_score.py --run $RUN --source-run $SRC >> $L/score.log 2>&1 || \
    stop "score (see $L/score.log)"
  say "score: $(tail -n 1 $L/score.log)"
fi
if want quality; then
  cpu scripts/ladder_quality.py --run $RUN --source-run $SRC --out $OUT || stop "quality (see $L/cpu.log)"
  say "quality: $OUT/quality.md"
fi
say "sweep end failed=0"
