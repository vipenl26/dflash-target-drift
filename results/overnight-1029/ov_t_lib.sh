# Shared bash of the target-line queue steps 00-39 (agent B, overnight 2026-10-29). Source it from a step.
R=${R:-/data/group_ravi/users/pratyush.jena/misc/flowdrift}
O=${O:-$R/target-drift/results/overnight-1029}
PY=/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
M=$R/models/target-drift/overnight-1029
D=$O/data
STEP=${STEP:-$(basename "${BASH_SOURCE[1]:-step}" .sh)}
LOG=$O/logs/$STEP.log
cd "$R/target-drift" || exit 1
mkdir -p "$O/decisions" "$O/logs" "$O/fullset" "$O/to-grade" "$O/graded" "$O/train" "$M"
stamp() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') UTC | $(TZ=Asia/Kolkata date '+%H:%M:%S') IST"; }
say() { echo "[$(stamp)] $STEP: $*"; }
skip() { echo "SKIP: $*"; exit 3; }
# CPU python on the login node (no GPU; no model code ever runs here).
cpu() { "$PY" "$@"; }
# One GPU process under the GPU lock; its output is appended to the step log.
gpu() { "$R/run703-locked.sh" "$LOG" "$@"; }
# N GPU processes at the same time under one lock: gpu_shards N script.py args...  (adds --shard k --num-shards N)
gpu_shards() {
    local n=$1; shift
    flock "$O/gpu.lock" env OV_GPU_LOCK_HELD=1 bash "$O/ov_t_shards.sh" "$O/logs/$STEP" "$n" "$@"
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
# The strict reference for the target arms: the existing praj strict full set if the identity smoke passed,
# else the fresh reference of step 30.
ref_args() {
    if identity_pass; then
        echo "--ref-dir results/vd-v1-fullset/strict --ref-name orig-strict-pinned --ref-grades $O/ref/strict-grades.json"
    else
        echo "--ref-dir $O/fullset/orig-strict --ref-name orig-strict"
    fi
}
