#!/bin/bash
# DSpark drafter-only ladder on praj (prepared 2026-11-24 IST; NOT RUN; launch only on the user's yes).
# Plan: docs/dspark-ladder-plan-2026-11-24.md. Steps (ONLY="..." picks some; default all, in this order):
#   preflight  Slurm job RUNNING, files present, DSpark sha256, CPU unit tests (tests.test_dspark_ladder, test_dspark_rollouts)
#   calibrate  SHARDS GPU processes of scripts/dspark_ladder.py calibrate under ONE GPU lock (32 prompts x T 1.0/1.5/2.0)
#   plan       (CPU) calib-merge -> calib.json, then plan -> arms.json (the temperature of each sampled arm)
#   run        SHARDS GPU processes of dspark_ladder.py run under ONE GPU lock (8 arms x 176 prompts)
#   merge      (CPU) arms/<arm>.jsonl + summary.json
#   score      one GPU process of scripts/ladder_score.py (target NLL, rare-token rate) -> scores.jsonl
# Options: SHARDS (default 6), DF_JOB (default 1526), RUN (default dspark-ladder), LIMIT=<n> (smoke: n work items per
# process; merges use --partial), HOURS (time limit of each GPU group, default 6).
# Smoke: RUN=dspark-ladder-smoke LIMIT=2 SHARDS=2 bash results/dspark-ladder/run-praj.sh
# Data: $R/data/target-drift/$RUN. Logs: $R/logs/dspark-ladder/ (run.log, <step>.shard<K>.log, cpu.log, score.log).
# A stop is safe; a new launch resumes (each process skips the rows in its shard file). Keep SHARDS the same.
R=/data/group_ravi/users/pratyush.jena/misc/flowday
cd $R/target-drift || exit 1
L=$R/logs/dspark-ladder
mkdir -p $L
PY=${DR_PY:-/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python}
export DR_R=$R DF_JOB=${DF_JOB:-1526} DR_PY=$PY
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
export LOCKED=$R/target-drift/results/dflash10-rollouts/run-gpu-locked.sh
GPU_LOCK=$R/target-drift/results/overnight-1029/gpu.lock
export L SHARDS=${SHARDS:-6} RUN=${RUN:-dspark-ladder}
export EXTRA="--run $RUN${LIMIT:+ --limit $LIMIT}"
PARTIAL=${LIMIT:+--partial}
# ARM_SET=gap (2026-11-24): L0 + the 4 gap-limited greedy arms; no calibration (greedy arms need no temperature).
ARM_SET=${ARM_SET:-ladder}
if [ "$ARM_SET" = gap ]; then ONLY=${ONLY:-"preflight plan run merge score"}; fi
ONLY=${ONLY:-"preflight calibrate plan run merge score"}
DSPARK=$R/models/dspark_qwen3_4b_block7
DSPARK_SHA=f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7
ist() { TZ=Asia/Kolkata date '+%F %T IST'; }
say() { echo "[$(ist)] $*" | tee -a $L/run.log; }
stop() { say "ladder end failed: $*"; exit 1; }
want() { [[ " $ONLY " == *" $1 "* ]]; }
cpu() { CUDA_VISIBLE_DEVICES= $PY "$@" >> $L/cpu.log 2>&1; }
# group MODE: SHARDS processes of dspark_ladder.py MODE, started 20 s apart, all under ONE GPU lock.
group() {
  timeout --kill-after=120 ${HOURS:-6}h flock "$GPU_LOCK" env OV_GPU_LOCK_HELD=1 MODE=$1 bash -c '
    pids=()
    for K in $(seq 0 $((SHARDS - 1))); do
      bash $LOCKED $L/$MODE.shard$K.log scripts/dspark_ladder.py $MODE --shard $K --num-shards $SHARDS $EXTRA < /dev/null &
      pids+=($!)
      sleep ${DR_GAP:-20}
    done
    rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    exit $rc'
}
say "ladder start arm_set=$ARM_SET run=$RUN shards=$SHARDS only=[$ONLY] limit=${LIMIT:-none} job=$DF_JOB"
if want preflight; then
  st=$(squeue -j $DF_JOB -h -o %T 2>/dev/null)
  [ "$st" = RUNNING ] || stop "Slurm job $DF_JOB is not RUNNING ($st)"
  for f in $PY $LOCKED scripts/dspark_ladder.py scripts/ladder_score.py configs/vd-v1/ladder-p80.json \
           configs/vd-v1/relax-ginf-k0-lg8.json $R/data/target-drift/dflash5-free-pilot-v1/prompts.jsonl \
           $R/models/Qwen3-4B/config.json $DSPARK/model.safetensors; do
    [ -e $f ] || stop "missing $f"
  done
  b=$(sha256sum $DSPARK/model.safetensors | cut -d' ' -f1)
  [ "$b" = "$DSPARK_SHA" ] || stop "DSpark sha256 $b, expected $DSPARK_SHA"
  cpu -m unittest tests.test_dspark_ladder tests.test_dspark_rollouts || stop "unit tests failed (see $L/cpu.log)"
  say "preflight OK"
fi
if want calibrate; then
  say "calibrate start"; group calibrate; rc=$?; say "calibrate exit $rc"
  [ $rc = 0 ] || stop "calibrate (see $L/calibrate.shard*.log)"
fi
if want plan; then
  if [ "$ARM_SET" != gap ]; then
    cpu scripts/dspark_ladder.py calib-merge --run $RUN $PARTIAL || stop "calib-merge (see $L/cpu.log)"
  fi
  cpu scripts/dspark_ladder.py plan --run $RUN --arm-set $ARM_SET || stop "plan (see $L/cpu.log)"
  say "plan: $(tail -8 $L/cpu.log | tr '\n' ' ')"
fi
if want run; then
  say "run start"; group run; rc=$?; say "run exit $rc"
  [ $rc = 0 ] || stop "run (see $L/run.shard*.log)"
fi
if want merge; then
  cpu scripts/dspark_ladder.py merge --run $RUN $PARTIAL || stop "merge (see $L/cpu.log)"
  say "merge: $(tail -1 $L/cpu.log)"
fi
if want score; then
  bash $LOCKED $L/score.log scripts/ladder_score.py --run $RUN || stop "score (see $L/score.log)"
  say "score: $(tail -1 $L/score.log)"
fi
say "ladder end failed=0"
