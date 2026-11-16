# Overnight 2026-10-29, Q3 (agent C): shared settings and functions of queue steps 40-45. Sourced, not run.
# The runner runs each step as `bash queue/NN-name.sh` in $R/target-drift with R and O exported.
# OV_D_SMOKE=1 (manual tests only): smoke checkpoints (10 steps), --limit 1, outputs under $O/smoke-C.
R=${R:-/data/group_ravi/users/pratyush.jena/misc/flowdrift}
O=${O:-$R/target-drift/results/overnight-1029}
PY=/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SMOKE=${OV_D_SMOKE:-0}
MODELS_EXP=$R/models/target-drift/overnight-1029
AUF=$R/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
DELTA4=delta-4-k1-m2-ledger
PINNED_GRADES=$O/agent-C/ref/grades-delta-4-k1-m2-ledger.json
if [ "$SMOKE" = 1 ]; then
    BASE=$O/smoke-C; CKNAME=checkpoint-000010; SUFFIX=-smoke; LIMIT_ARGS="--limit 1"; PERSET="--per-set 1"
    TRAIN_ARGS="--smoke --steps 10 --eval-interval 10"; EXPECT_STEPS=10; EXPECT_SEQ=10; WAIT_MIN=${OV_D_WAIT_MIN:-0}
else
    BASE=$O; CKNAME=checkpoint-006280; SUFFIX=; LIMIT_ARGS=; PERSET=
    TRAIN_ARGS=; EXPECT_STEPS=6280; EXPECT_SEQ=8374; WAIT_MIN=${OV_D_WAIT_MIN:-60}
fi
TOGRADE=$BASE/to-grade
GRADED=$BASE/graded
DECISIONS=$BASE/decisions
LOGS=$BASE/logs
mkdir -p $LOGS $DECISIONS $TOGRADE
cd $R/target-drift || exit 1

stamp() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') UTC | $(TZ=Asia/Kolkata date '+%H:%M:%S') IST"; }
say() { echo "[$(stamp)] $*"; }
lpy() { $PY "$@"; }  # login-node Python: CPU work only, never model-generated code
drafter_dir() {
    case $1 in
        auf) echo $AUF ;;
        *) echo $MODELS_EXP/$1$SUFFIX/$CKNAME ;;
    esac
}
is_complete() { lpy scripts/ov_d_tools.py complete $BASE/fullset/$1 $PERSET; }

# Shards of an existing label folder (its manifest), else the default.
label_shards() {
    local m=$BASE/fullset/$1/manifest.json
    if [ -f $m ]; then lpy -c "import json,sys; print(json.load(open(sys.argv[1]))['settings']['num_shards'])" $m; else echo $2; fi
}

# fullset_group RULE NS LABEL=DRAFTER_DIR ...
# Runs every label that is not complete, NS shards each (or the shards of an existing folder), all labels at
# the same time under one GPU lock. The harness resumes from the lines that exist. One retry for a label that
# is still incomplete. Returns 0 when every label with a drafter is complete.
fullset_group() {
    local rule=$1 ns=$2; shift 2
    local attempt pair label dir k n cmds todo bad
    for attempt in 1 2; do
        cmds=""; todo=""
        for pair in "$@"; do
            label=${pair%%=*}; dir=${pair#*=}
            if is_complete $label > /dev/null; then say "complete: $BASE/fullset/$label"; continue; fi
            if [ ! -f $dir/model.safetensors ]; then say "no drafter for $label: $dir"; continue; fi
            n=$(label_shards $label $ns)
            todo="$todo $label"
            for k in $(seq 0 $((n - 1))); do
                cmds="$cmds $R/run703-locked.sh $LOGS/fullset-$label.shard$k.log scripts/vd_v1_fullset.py --arms $rule --arm-labels $label --drafter-checkpoint $dir --output-dir $BASE/fullset --shard $k --num-shards $n $LIMIT_ARGS &"
            done
        done
        [ -z "$todo" ] && break
        say "attempt $attempt: rule $rule, labels$todo"
        flock $O/gpu.lock env OV_GPU_LOCK_HELD=1 bash -c "$cmds wait"
        say "attempt $attempt ended"
    done
    bad=0
    for pair in "$@"; do
        label=${pair%%=*}; dir=${pair#*=}
        [ -f $dir/model.safetensors ] || continue
        is_complete $label || bad=1
    done
    return $bad
}
