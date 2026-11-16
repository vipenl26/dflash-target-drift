#!/bin/bash
# =====================================================================================================================
# NOT RUN. Launch only after the user approves. (Prepared 2026-11-12; the user said "don't run anything" on 2026-11-11.)
#
# Before the launch (from this machine):
#   1. DRY=1 bash results/drafter-rollouts-v1/push-to-praj.sh   (shows what changes on praj; nothing is copied)
#   2. bash results/drafter-rollouts-v1/push-to-praj.sh           (copies code only)
#   3. ssh praj squeue -u pratyush.jena                           (job 703 must be RUNNING; nothing else of ours)
# Launch command (on praj, detached; ONLY after approval):
#   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift && mkdir -p ../logs/dr-v1 && \
#     setsid nohup bash results/drafter-rollouts-v1/chain-praj.sh > ../logs/dr-v1/chain.out 2>&1 < /dev/null &'
# Watch: ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowdrift/logs/dr-v1/chain.log
# Stop:  ssh praj pkill -f chain-praj.sh   (then the python steps: pkill -f dr_v1_collect.py etc.)
# =====================================================================================================================
#
# drafter-rollouts-v1, step B on praj (docs/drafter-rollouts-v1-plan-2026-11-11.md sections 3 and 5).
# Everything stays inside R=/data/group_ravi/users/pratyush.jena/misc/flowdrift. Conda env specrnn. Every GPU
# process goes through $R/run703-locked.sh (flock on the overnight GPU lock, then run703.sh = slurm job 703).
# No code grading here (no sandbox on praj): code is graded on the local machine after the pull.
#
# Steps (each step skips the work that exists; a failed step stops the chain; one line per event in the chain log,
# UTC and IST). ONLY="..." runs a subset of: preflight smoke collect train fullset mtbench (preflight always runs).
#   0. preflight (login node, CPU): lock, squeue (job 703 RUNNING), inputs, drafter-auf sha256, free disk,
#      train_drafter.py has --labels, CPU unit tests of the collector and the summary, collector dry runs.
#   1. smoke (GPU, about 10 min):
#      a. 2 train prompts per mode (sample, delta4, free) -> data dr-v1-<mode>-smoke, merged; check the layout.
#      b. 2-step train smoke on dr-v1-delta4-smoke with --labels target-argmax (AUF cut and relaxed cut).
#      c. full-set harness, drafter-auf, delta-4, 2 prompts per set; identity against the overnight auf-delta4
#         outputs (decides if that control is reused); the D3 smoke checkpoint decodes 1 prompt per set.
#      d. MT-Bench route: run_dflash_baseline.py, 2 conversations, cap 64, drafter-auf + delta-4.
#   2. collect (GPU): sample (2 shards), delta4 (4 shards), free (4 shards); merge each on the login node.
#   3. train (GPU, serial): D2-sampled, D3-drafterled, D4-free, R3-relaxcut. Recipe of drafter-auf: AUF loss, LoRA
#      r64 on all drafter projections + fc (configs/co-align-v1.json), LR 1e-4, seed 17, 6,280 steps, init = the
#      pinned drafter, --labels target-argmax. R3-relaxcut: D3 data, --auf-cut relaxed (gap 4, 2 per block, k_min 1).
#   4. fullset (GPU): GSM8K, MATH-500, HumanEval, MBPP (2,240 prompts, cap 2048), rule delta-4-k1-m2-ledger, one
#      arm folder per drafter in results/drafter-rollouts-v1-fullset/<label> (3 shards per arm, 2 arms at a time).
#      Control: results/overnight-1029/fullset/auf-delta4 (praj, 2026-10-29: drafter-auf sha256 ff7ca834...1495,
#      cap 2048, stop id 151645, all 2,240 cache prompts, same GPU) when the control check AND the smoke identity
#      pass; else auf-delta4 runs again here.
#   5. mtbench (GPU): run_dflash_baseline.py --datasets mt-bench --samples 32 --max-new-tokens 512 under delta-4
#      for drafter-auf and the 4 new drafters (the route of results/co-align-v1/drafter-auf-acceptance.json).
#      Rounds and tokens per round only; praj is not exclusive, so the times are not a speed result.
#
# Cost (praj RTX PRO 6000 96 GB; from the plan, the overnight batch and the co-align runs):
#   preflight 2-5 min (CPU) | smoke 10-15 min | collect: sample 0.3-0.5 h, delta4 1-2 h, free 1-1.5 h |
#   train 4 x ~30 min = 2 h | fullset 2 groups x 1-1.5 h = 2-3 h (+1 h if auf-delta4 must run again) |
#   mtbench 5 x 10-15 min staggered = 0.5-1 h | total about 7-10 h. Disk: about 60 GB (13 checkpoints of 1.07 GB per
#   trained drafter at EVAL_INTERVAL=500, the drafter-auf setting); data about 0.2 GB; full sets about 1 GB.
#
# Exit codes: 0 done, 1 input missing / bad setting / another chain runs, 2 job 703 not running, 5 a smoke check
# failed, 6 not sufficient free disk, other: a failed step (see its log in $LOGS).
#
# After the chain, on the local machine (CPU; code graded in the bwrap sandbox):
#   bash results/drafter-rollouts-v1/pull-from-praj.sh
#   then the grading and summary commands that the pull script prints (also in results/drafter-rollouts-v1/README.md).
# DR_R, DR_PY, DR_GAP and DR_MT_GAP exist only for the local test of this file (a stub tree in a scratch folder).
R=${DR_R:-/data/group_ravi/users/pratyush.jena/misc/flowdrift}
cd $R/target-drift || exit 1
PY=${DR_PY:-/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python}
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
LOCKED=$R/run703-locked.sh
GPU_LOCK=$R/target-drift/results/overnight-1029/gpu.lock   # the lock that run703-locked.sh takes
LOGS=$R/logs/dr-v1
LOG=$LOGS/chain.log
O=results/drafter-rollouts-v1                 # decisions and the training logs (train_drafter.py writes here)
FS=results/drafter-rollouts-v1-fullset
MT=results/drafter-rollouts-v1-mtbench
SM=results/drafter-rollouts-v1-smoke
DATA=$R/data/target-drift
EXP=drafter-rollouts-v1
M=$R/models/target-drift/$EXP
AUF=$R/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
AUF_SHA=ff7ca83407ff3a7d16ba12b22cbe7456125da27ddd2d95f117bd1be059001495
OV_CONTROL=results/overnight-1029/fullset/auf-delta4
DELTA4=delta-4-k1-m2-ledger
RULE_FILE=configs/vd-v1/$DELTA4.json
STEPS_TRAIN=6280
EVAL_INTERVAL=${EVAL_INTERVAL:-500}
ONLY=${ONLY-"smoke collect train fullset mtbench"}  # ONLY=none: preflight and the control decision only
MIN_FREE_GB=${MIN_FREE_GB:-80}
# name | data run | extra trainer options
TRAINS=("D2-sampled|dr-v1-sample|" "D3-drafterled|dr-v1-delta4|" "D4-free|dr-v1-free|"
        "R3-relaxcut|dr-v1-delta4|--auf-cut relaxed --relax-gap 4.0 --relax-max-admit 2 --relax-k-min 1")
mkdir -p $LOGS $O/decisions

stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
say() { echo "[$(stamp)] $*" >> $LOG; echo "[$(stamp)] $*"; }
stop() { say "chain end failed (exit $1): $2"; exit $1; }
want() { [[ " $ONLY " == *" $1 "* ]]; }
cpu() { CUDA_VISIBLE_DEVICES= $PY "$@"; }                 # login node, CPU only
gpu() { local log=$1; shift; $LOCKED $LOGS/$log.log "$@"; }  # one GPU process under the lock
# gpu_group NAME CMDFILE: every line of CMDFILE is one GPU command; all start (20 s apart) under ONE lock.
gpu_group() {
  local name=$1 file=$2
  say "group $name: $(wc -l < $file) processes"
  flock "$GPU_LOCK" env OV_GPU_LOCK_HELD=1 bash -c '
    pids=()
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      eval "$line" < /dev/null & pids+=($!)  # stdin: srun must not read the command list
      sleep ${DR_GAP:-20}
    done < "$1"
    rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    exit $rc' _ "$file"
}
complete_dir() { cpu -c "import sys, dr_v1_summary as S; sys.exit(0 if S.complete(S.read_arm(sys.argv[1])) else 1)" "$1"; }
merged() { [ -s $DATA/$1/manifest.json ] && [ -s $DATA/$1/rollouts.jsonl ]; }
ckpt_done() { [ -f $1/model.safetensors ] && [ -f $1/training-record.json ]; }

# ------------------------------------------------------------------------------------------------- 0. preflight
exec 9> $LOGS/chain.lock
if ! flock -n 9; then echo "[$(stamp)] another dr-v1 chain runs; stop" >> $LOG; exit 1; fi
say "chain start host=$(hostname) only=[$ONLY] eval_interval=$EVAL_INTERVAL"
state=$(squeue -h -j 703 -o %T 2>/dev/null)
[ "$state" = RUNNING ] || stop 2 "slurm job 703 is not RUNNING (state '$state')"
for F in $PY $LOCKED $AUF/config.json $AUF/model.safetensors $DATA/co-align-v1/prompts.jsonl \
         $DATA/co-align-v1/rollouts.jsonl $RULE_FILE configs/co-align-v1.json results/vd-v1-fullset/manifest.json results/vd-v1-fullset/strict/mbpp.shard2of3.jsonl \
         results/dflash-baseline-praj/mt-bench-prompts.json scripts/dr_v1_collect.py scripts/dr_v1_summary.py \
         scripts/train_drafter.py scripts/ov_t_sampler.py scripts/run_dflash_baseline.py; do
  [ -e $F ] || stop 1 "input missing: $F"
done
sha=$(sha256sum $AUF/model.safetensors | cut -d' ' -f1)
[ "$sha" = "$AUF_SHA" ] || stop 1 "drafter-auf sha256 $sha differs from $AUF_SHA"
free_gb=$(df -BG --output=avail $R | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge $MIN_FREE_GB ] || stop 6 "free disk ${free_gb} GB < $MIN_FREE_GB GB"
cpu scripts/train_drafter.py --help 2>/dev/null | grep -q -- '--labels' || stop 1 "train_drafter.py has no --labels option"
cpu -m unittest tests.test_dr_v1_collect tests.test_dr_v1_summary > $LOGS/unittest.log 2>&1 || \
  stop 1 "CPU unit tests failed (see $LOGS/unittest.log)"
say "preflight: unit tests $(tail -1 $LOGS/unittest.log); free disk ${free_gb} GB"
for MODE in sample delta4 free; do
  cpu scripts/dr_v1_collect.py --mode $MODE --drafter $AUF --dry-run >> $LOGS/dry-run.log 2>&1 || stop 1 "dry run $MODE failed"
done
say "preflight: dry runs OK ($LOGS/dry-run.log)"

# ------------------------------------------------------------------------------------------------- 1. smoke
if want smoke; then
  say "smoke start"
  rm -rf $DATA/dr-v1-sample-smoke $DATA/dr-v1-delta4-smoke $DATA/dr-v1-free-smoke $SM
  rm -rf $M/D3-drafterled-smoke $M/R3-relaxcut-smoke $O/D3-drafterled-smoke $O/R3-relaxcut-smoke
  mkdir -p $SM
  # a. collector, 2 train prompts per mode
  for MODE in sample delta4 free; do
    gpu smoke-collect-$MODE scripts/dr_v1_collect.py --mode $MODE --drafter $AUF --limit 2 --run dr-v1-$MODE-smoke \
      || stop 5 "smoke collect $MODE failed"
    cpu scripts/dr_v1_collect.py --mode $MODE --limit 2 --run dr-v1-$MODE-smoke --merge >> $LOGS/smoke-merge.log 2>&1 \
      || stop 5 "smoke merge $MODE failed"
  done
  cpu - $DATA <<'PYEOF' >> $LOGS/smoke-layout.log 2>&1 || stop 5 "smoke layout check failed ($LOGS/smoke-layout.log)"
import json, sys
from pathlib import Path
import common, levers_train as T
common.DATA = Path(sys.argv[1])
dev0 = T.load_rollouts('co-align-v1', ('validation', 'monitor'), 0)
ok = True
for mode in ('sample', 'delta4', 'free'):
    run = f'dr-v1-{mode}-smoke'
    m = json.loads((common.DATA / run / 'manifest.json').read_text())
    train = T.load_rollouts(run, ('train',), 0)
    dev = T.load_rollouts(run, ('validation', 'monitor'), 0)
    good = (len(train) == 2 and dev == dev0 and m['mode'] == mode and m['dev_rows_copied'] == len(dev0)
            and all(len(r['output_ids']) <= 512 for r in train))
    if mode == 'delta4':
        good = good and m['rule']['config']['max_gap'] == 4.0 and m['drafter']['sha256'].startswith('ff7ca834')
    print(json.dumps(dict(run=run, ok=good, train=len(train), dev=len(dev), stats=m['stats'])))
    ok = ok and good
sys.exit(0 if ok else 1)
PYEOF
  say "smoke a: collector layout OK"
  # b. trainer, 2 steps, target-argmax labels (AUF cut, relaxed cut)
  for V in "D3-drafterled|" "R3-relaxcut|--auf-cut relaxed --relax-gap 4.0 --relax-max-admit 2 --relax-k-min 1"; do
    NAME=${V%%|*}; EXTRA=${V#*|}
    gpu smoke-train-$NAME scripts/train_drafter.py --config configs/co-align-v1.json --run-name $NAME \
      --experiment-id $EXP --support auf --seed 17 --lr 1e-4 --source-run dr-v1-delta4-smoke --labels target-argmax \
      $EXTRA --smoke --steps 2 --eval-interval 2 || stop 5 "smoke train $NAME failed"
    ckpt_done $M/$NAME-smoke/checkpoint-000002 || stop 5 "smoke train $NAME: no checkpoint"
    cpu - $M/$NAME-smoke/run-config.json $O/$NAME-smoke/training-log.jsonl <<'PYEOF' >> $LOGS/smoke-train.log 2>&1 \
      || stop 5 "smoke train $NAME: labels not target-argmax"
import json, sys
rc = json.load(open(sys.argv[1]))
log = [json.loads(l) for l in open(sys.argv[2])]
ok = rc.get('labels') == 'target-argmax' and rc['config'].get('labels') == 'target-argmax' and len(log) == 2
print(json.dumps(dict(labels=rc.get('labels'), steps=len(log), last=log[-1], ok=ok)))
sys.exit(0 if ok else 1)
PYEOF
  done
  say "smoke b: trainer OK"
  # c. full-set harness: drafter-auf delta-4 identity against the overnight control; the smoke checkpoint decodes
  gpu smoke-fullset-auf scripts/vd_v1_fullset.py --arms $DELTA4 --arm-labels auf-delta4 --drafter-checkpoint $AUF \
    --output-dir $SM/fullset --limit 2 || stop 5 "smoke full set auf-delta4 failed"
  if cpu scripts/dr_v1_summary.py identity --a $SM/fullset/auf-delta4 --b $OV_CONTROL --min-compared 8 \
       > $O/decisions/smoke-identity.json 2>> $LOGS/smoke-identity.log; then
    say "smoke c: auf-delta4 outputs equal the overnight control (8 prompts)"
  else
    say "smoke c: auf-delta4 outputs DIFFER from the overnight control: the control runs again ($O/decisions/smoke-identity.json)"
  fi
  gpu smoke-fullset-d3 scripts/vd_v1_fullset.py --arms $DELTA4 --arm-labels D3-smoke-delta4 \
    --drafter-checkpoint $M/D3-drafterled-smoke/checkpoint-000002 --output-dir $SM/fullset --limit 1 \
    || stop 5 "smoke full set of the smoke checkpoint failed"
  # d. MT-Bench route
  gpu smoke-mtbench scripts/run_dflash_baseline.py --datasets mt-bench --samples 2 --max-new-tokens 64 \
    --draft $AUF --admission $RULE_FILE --output-dir $SM/mtbench-auf-delta4 || stop 5 "smoke MT-Bench failed"
  [ -s $SM/mtbench-auf-delta4/summary.json ] || stop 5 "smoke MT-Bench wrote no summary.json"
  say "smoke end: OK"
fi

# ------------------------------------------------------------------------------------------------- control decision
cpu scripts/dr_v1_summary.py control --dir $OV_CONTROL --drafter-sha256 $AUF_SHA --output $O/decisions/control-check.json \
  >> $LOGS/control.log 2>&1
CHECK=$?
IDENT=1
if [ -s $O/decisions/smoke-identity.json ]; then
  cpu -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['compared']>=8 and not d['mismatches'] else 1)" \
    $O/decisions/smoke-identity.json && IDENT=0
fi
if [ $CHECK -eq 0 ] && [ $IDENT -eq 0 ]; then
  CONTROL=$OV_CONTROL
  echo "reuse $OV_CONTROL" > $O/decisions/control-choice.txt
else
  CONTROL=$FS/auf-delta4
  echo "rerun $FS/auf-delta4 (control check exit $CHECK, smoke identity $IDENT)" > $O/decisions/control-choice.txt
fi
say "control: $(cat $O/decisions/control-choice.txt)"

# ------------------------------------------------------------------------------------------------- 2. collect
if want collect; then
  for SPEC in "sample 2 120" "delta4 4 240" "free 4 240"; do
    set -- $SPEC; MODE=$1; N=$2; TMIN=$3; RUN=dr-v1-$MODE
    if merged $RUN; then say "collect $MODE: $DATA/$RUN is merged; skip"; continue; fi
    CMDS=$LOGS/cmds-collect-$MODE.txt; : > $CMDS
    for K in $(seq 0 $((N - 1))); do
      echo "$LOCKED $LOGS/collect-$MODE.shard$K.log scripts/dr_v1_collect.py --mode $MODE --drafter $AUF --run $RUN --shard $K --num-shards $N" >> $CMDS
    done
    timeout --kill-after=120 ${TMIN}m bash -c "$(declare -f gpu_group say stamp); LOG=$LOG GPU_LOCK=$GPU_LOCK gpu_group collect-$MODE $CMDS"
    S=$?
    say "collect $MODE group exit $S"
    cpu scripts/dr_v1_collect.py --mode $MODE --run $RUN --num-shards $N --merge >> $LOGS/collect-merge.log 2>&1 \
      || stop 1 "collect $MODE: merge failed (group exit $S; see $LOGS/collect-$MODE.shard*.log and $LOGS/collect-merge.log)"
    say "collect $MODE merged: $(cpu -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['stats']))" $DATA/$RUN/manifest.json)"
  done
fi

# ------------------------------------------------------------------------------------------------- 3. train
if want train; then
  for T in "${TRAINS[@]}"; do
    IFS='|' read -r NAME RUN EXTRA <<< "$T"
    CK=$M/$NAME/checkpoint-$(printf %06d $STEPS_TRAIN)
    if ckpt_done $CK; then say "train $NAME: $CK exists; skip"; continue; fi
    merged $RUN || stop 1 "train $NAME: data $RUN is not merged"
    ts=$(date -u +%Y%m%dT%H%M%SZ)
    [ -d $M/$NAME ] && mv $M/$NAME $M/$NAME.partial-$ts && say "train $NAME: moved incomplete $M/$NAME aside"
    [ -d $O/$NAME ] && mv $O/$NAME $O/$NAME.partial-$ts
    say "train $NAME start (data $RUN; $EXTRA)"
    timeout --kill-after=120 150m $LOCKED $LOGS/train-$NAME.log scripts/train_drafter.py --config configs/co-align-v1.json \
      --run-name $NAME --experiment-id $EXP --support auf --seed 17 --lr 1e-4 --steps $STEPS_TRAIN \
      --eval-interval $EVAL_INTERVAL --source-run $RUN --labels target-argmax $EXTRA
    S=$?
    ckpt_done $CK || stop 1 "train $NAME: exit $S, $CK missing (log $LOGS/train-$NAME.log)"
    cpu - $M/$NAME/run-config.json $O/$NAME/training-log.jsonl $STEPS_TRAIN $RUN "$EXTRA" <<'PYEOF' >> $LOGS/train-check.log 2>&1 \
      || stop 1 "train $NAME: run-config does not match the drafter-auf recipe (see $LOGS/train-check.log)"
import json, sys
rc = json.load(open(sys.argv[1]))
log = [json.loads(l) for l in open(sys.argv[2])]
steps, run, extra = int(sys.argv[3]), sys.argv[4], sys.argv[5]
c = rc['config']
ok = (rc['steps'] == steps and rc['seed'] == 17 and c['support'] == 'auf' and c['learning_rate'] == 1e-4
      and rc['init'].endswith('Qwen3-4B-DFlash-b16') and c['lora']['r'] == 64 and c.get('train_fc') is True
      and rc['source_run'] == run and rc.get('labels') == 'target-argmax' and not rc.get('target_adapter')
      and len(log) == steps and (('relaxed' in extra) == (c.get('auf_cut') == 'relaxed')))
def mean(k, part):
    v = [r[k] for r in part if k in r]
    return sum(v) / len(v) if v else None
print(json.dumps(dict(run=run, steps=rc['steps'], sequences=rc['training_sequences'], labels=rc.get('labels'),
                      auf_cut=c.get('auf_cut'), recipe_ok=ok, loss_first300=mean('block_loss', log[:300]),
                      loss_last300=mean('block_loss', log[-300:]), label_mismatch_last300=mean('label_mismatch', log[-300:]))))
sys.exit(0 if ok else 1)
PYEOF
    say "train $NAME OK: $(tail -1 $LOGS/train-check.log)"
  done
fi

# ------------------------------------------------------------------------------------------------- 4. fullset
if want fullset; then
  LABELS=()
  [ "$CONTROL" = "$FS/auf-delta4" ] && LABELS+=("auf-delta4|$AUF")
  for T in "${TRAINS[@]}"; do
    NAME=${T%%|*}
    LABELS+=("$NAME-delta4|$M/$NAME/checkpoint-$(printf %06d $STEPS_TRAIN)")
  done
  # Two arms per group (3 shards each: 6 processes of about 10 GiB, as the overnight step 43).
  for ATTEMPT in 1 2; do
    TODO=()
    for P in "${LABELS[@]}"; do
      L=${P%%|*}; D=${P#*|}
      complete_dir $FS/$L && continue
      [ -f $D/model.safetensors ] || stop 1 "fullset $L: drafter $D missing"
      TODO+=("$P")
    done
    [ ${#TODO[@]} -eq 0 ] && break
    for ((g = 0; g < ${#TODO[@]}; g += 2)); do
      CMDS=$LOGS/cmds-fullset-$ATTEMPT-$g.txt; : > $CMDS
      for P in "${TODO[@]:g:2}"; do
        L=${P%%|*}; D=${P#*|}
        N=3
        [ -f $FS/$L/manifest.json ] && N=$(cpu -c "import json,sys; print(json.load(open(sys.argv[1]))['settings']['num_shards'])" $FS/$L/manifest.json)
        for K in $(seq 0 $((N - 1))); do
          echo "$LOCKED $LOGS/fullset-$L.shard$K.log scripts/vd_v1_fullset.py --arms $DELTA4 --arm-labels $L --drafter-checkpoint $D --output-dir $FS --shard $K --num-shards $N" >> $CMDS
        done
      done
      timeout --kill-after=120 240m bash -c "$(declare -f gpu_group say stamp); LOG=$LOG GPU_LOCK=$GPU_LOCK gpu_group fullset-$ATTEMPT-$g $CMDS"
      say "fullset attempt $ATTEMPT group $g exit $?"
    done
  done
  for P in "${LABELS[@]}"; do
    L=${P%%|*}
    complete_dir $FS/$L || stop 1 "fullset $L is not complete after 2 attempts"
  done
  complete_dir $CONTROL || stop 1 "control $CONTROL is not complete"
  say "fullset: all arms complete (control $CONTROL)"
fi

# ------------------------------------------------------------------------------------------------- 5. mtbench
if want mtbench; then
  CMDS=$LOGS/cmds-mtbench.txt; : > $CMDS
  IDX=0
  for P in "auf-delta4|$AUF" "D2-sampled-delta4|$M/D2-sampled/checkpoint-006280" "D3-drafterled-delta4|$M/D3-drafterled/checkpoint-006280" \
           "D4-free-delta4|$M/D4-free/checkpoint-006280" "R3-relaxcut-delta4|$M/R3-relaxcut/checkpoint-006280"; do
    L=${P%%|*}; D=${P#*|}
    [ -s $MT/$L/summary.json ] && { say "mtbench $L exists; skip"; continue; }
    [ -f $D/model.safetensors ] || stop 1 "mtbench $L: drafter $D missing"
    # run_dflash_baseline.py refuses a folder with results; keep an incomplete one aside.
    [ -d $MT/$L ] && mv $MT/$L $MT/$L.partial-$(date -u +%Y%m%dT%H%M%SZ)
    echo "sleep $((IDX * ${DR_MT_GAP:-90})); $LOCKED $LOGS/mtbench-$L.log scripts/run_dflash_baseline.py --datasets mt-bench --samples 32 --max-new-tokens 512 --draft $D --admission $RULE_FILE --reference-dir results/dflash-baseline-praj --output-dir $MT/$L" >> $CMDS
    IDX=$((IDX + 1))
  done
  # The processes start about 110 s apart (20 s group spacing + 90 s per line): each one rewrites the shared MT-Bench
  # cache sidecar at its start, and a reader that sees a half-written sidecar would delete the cache.
  if [ -s $CMDS ]; then
    timeout --kill-after=120 180m bash -c "$(declare -f gpu_group say stamp); LOG=$LOG GPU_LOCK=$GPU_LOCK gpu_group mtbench $CMDS"
    say "mtbench group exit $?"
  fi
  for L in auf-delta4 D2-sampled-delta4 D3-drafterled-delta4 D4-free-delta4 R3-relaxcut-delta4; do
    [ -s $MT/$L/summary.json ] || stop 1 "mtbench $L has no summary.json (log $LOGS/mtbench-$L.log)"
  done
  say "mtbench: all 5 runs complete"
fi

[ "$ONLY" = "smoke collect train fullset mtbench" ] && echo "$(stamp)" > $O/CHAIN-DONE
say "chain end failed=0"
exit 0
