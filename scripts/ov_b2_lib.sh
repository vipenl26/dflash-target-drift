# Overnight 2026-10-29, agent B2: shared bash of queue steps 50-99 (drafter refit, F1-oldfull, PA-delta4, speed).
# Source it from a step. The runner runs each step as `bash queue/NN-name.sh` in $R/target-drift with R and O set.
# OV_B2_SMOKE=1 (manual tests only): short versions; every output goes under $O/smoke-B2 (BASE), never into the
# arm folders, decisions or to-grade files of the plan.
R=${R:-/data/group_ravi/users/pratyush.jena/misc/flowdrift}
O=${O:-$R/target-drift/results/overnight-1029}
PY=/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false
M=$R/models/target-drift/overnight-1029
STEP=${STEP:-$(basename "${BASH_SOURCE[1]:-step}" .sh)}
SMOKE=${OV_B2_SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
    BASE=$O/smoke-B2
    LIMIT_ARGS="--limit ${OV_B2_LIMIT:-1}"
else
    BASE=$O
    LIMIT_ARGS=
fi
LOG=$BASE/logs/$STEP.log
cd "$R/target-drift" || exit 1
mkdir -p "$BASE/decisions" "$BASE/logs" "$BASE/fullset" "$BASE/to-grade" "$BASE/graded" "$BASE/train" "$BASE/b2" "$M"
stamp() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') UTC | $(TZ=Asia/Kolkata date '+%H:%M:%S') IST"; }
say() { echo "[$(stamp)] $STEP: $*"; }
skip() { echo "SKIP: $*"; exit 3; }
fail() { echo "FAIL: $*"; exit 1; }
# CPU python on the login node (no GPU; model-generated code never runs here).
cpu() { "$PY" "$@"; }
# One GPU process under the GPU lock; its output goes to the step log ($LOG).
gpu() { "$R/run703-locked.sh" "$LOG" "$@"; }
# N GPU processes at the same time under one lock: gpu_shards N script.py args...  (adds --shard k --num-shards N)
gpu_shards() {
    local n=$1; shift
    local pids=() k rc=0
    flock "$O/gpu.lock" env OV_GPU_LOCK_HELD=1 bash -c '
        prefix=$1; n=$2; shift 2
        pids=()
        for k in $(seq 0 $((n - 1))); do
            "'"$R"'/run703-locked.sh" "$prefix.shard$k.log" "$@" --shard "$k" --num-shards "$n" &
            pids+=($!)
            sleep 20
        done
        rc=0
        for p in "${pids[@]}"; do wait "$p" || rc=1; done
        exit $rc' _ "$BASE/logs/$STEP" "$n" "$@"
}
# The value of a JSON key (dotted path) in a file, or empty.
jget() { "$PY" -c "import json,sys
try:
    d=json.load(open(sys.argv[1]))
    for k in sys.argv[2].split('.'): d=d[k]
    print(d)
except Exception: pass" "$1" "$2"; }
gp_go() { [ "$(jget "$O/decisions/G-P.json" verdict)" = GO ]; }
identity_pass() { [ "$(jget "$O/decisions/identity.json" verdict)" = PASS ]; }
# Complete arm folder (all 2240 prompts, or the --limit count per set in smoke mode)?
is_complete() {
    if [ "$SMOKE" = 1 ]; then
        cpu scripts/ov_d_tools.py complete "$1" --per-set "${OV_B2_LIMIT:-1}" > /dev/null
    else
        cpu scripts/ov_d_tools.py complete "$1" > /dev/null
    fi
}
# The strict reference of the original pair (as agent B's ref_args): the praj strict full set when the identity
# smoke passed, else the fresh reference $O/fullset/orig-strict.
ref_args() {
    if identity_pass; then
        echo "--ref-dir results/vd-v1-fullset/strict --ref-name orig-strict-pinned --ref-grades $O/ref/strict-grades.json"
    else
        echo "--ref-dir $O/fullset/orig-strict --ref-name orig-strict"
    fi
}
