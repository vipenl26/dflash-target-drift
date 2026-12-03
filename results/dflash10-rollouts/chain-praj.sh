#!/bin/bash
# =====================================================================================================================
# NOT RUN. Launch only after the user approves. (Prepared 2026-11-15 08:45 UTC / 14:15 IST.)
#
# Before the launch (from this machine):
#   1. DRY=1 bash results/dflash10-rollouts/push-to-praj.sh   (shows what changes on praj; nothing is copied)
#   2. bash results/dflash10-rollouts/push-to-praj.sh           (copies the code and the built dflash10-v1 source run)
#   3. ssh praj squeue -u pratyush.jena                         (job $DF_JOB, default 1526, must be RUNNING)
# Launch command (on praj, detached; ONLY after approval):
#   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift && mkdir -p ../logs/dflash10 && \
#     setsid nohup bash results/dflash10-rollouts/chain-praj.sh > ../logs/dflash10/chain.out 2>&1 < /dev/null &'
#   Options (put them before "setsid"): DF_JOB=<slurm job id> SHARDS=<processes> COLLECT_HOURS=<timeout> ONLY="smoke"
# Watch:  ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowdrift/logs/dflash10/chain.log
#         ssh praj 'tail -2 /data/group_ravi/users/pratyush.jena/misc/flowdrift/logs/dflash10/collect.shard*.log'
#         ssh praj 'wc -l /data/group_ravi/users/pratyush.jena/misc/flowdrift/data/target-drift/dflash10-delta4/shards/*.jsonl'
# Stop:   ssh praj pkill -f dflash10-rollouts/chain-praj.sh   (then the GPU processes: ssh praj pkill -f dr_v1_collect.py)
#         A stop is safe: a new launch resumes (each shard skips the prompts that it wrote; a cut last line is dropped).
# =====================================================================================================================
#
# dflash10-rollouts on praj: drafter-led rollouts (mode delta4 of scripts/dr_v1_collect.py) on the 80,000 new prompts
# of the dflash10-v1 source run (scripts/dflash10_prompts.py; 10% of the DFlash data mix). Drafter: co-align-v1
# drafter-auf checkpoint-006280. Target: Qwen3-4B with the relaxed rule configs/vd-v1/delta-4-k1-m2-ledger.json.
# Greedy, block 16, cap 512 new tokens, stop ids 151645 151643. Training is NOT part of this chain.
# Everything stays inside R=/data/group_ravi/users/pratyush.jena/misc/flowdrift. Conda env specrnn. Every GPU process
# goes through results/dflash10-rollouts/run-gpu-locked.sh (flock on the overnight GPU lock, then srun into the Slurm
# job $DF_JOB). Job 703 of the earlier chains does not exist any more; the job is 1526 on 2026-11-15.
#
# Steps (each step skips the work that exists; a failed step stops the chain; one line per event in the chain log,
# UTC and IST). ONLY="..." runs a subset of: smoke collect (preflight always runs; ONLY=none: preflight only).
#   0. preflight (login node, CPU): chain lock, squeue (job $DF_JOB RUNNING), inputs, sha256 of the dflash10-v1 files
#      against its manifest, dev rows byte-equal to co-align-v1, drafter-auf sha256, rule sha256, free disk, CPU unit
#      tests, collector dry run, free GPU memory (nvidia-smi through srun; a failed query only gives a warning).
#   1. smoke (GPU, about 5 min): 2 train prompts per shard ($SHARDS processes) -> dflash10-delta4-smoke, merge, check
#      the layout (levers_train.load_rollouts reads it; dev rows equal co-align-v1; rule, drafter, cap).
#      Skip: the smoke run is merged and its layout check passes.
#   2. collect (GPU): $SHARDS processes (default 4, about 8.7 GiB peak each), one group under one lock, timeout
#      $COLLECT_HOURS h (default 30). Then the merge (CPU) and one stats line. Skip: dflash10-delta4 is merged with
#      80,000 train rollouts. After a timeout or a failed shard the chain stops with exit 3; launch it again to resume.
#
# Cost (praj RTX PRO 6000 96 GB; from the drafter-rollouts-v1 delta4 pilot: 8,443 prompts, 4 shards, 96 min,
# 2.71 s per prompt per shard, mean 310 output tokens):
#   preflight 2-4 min (CPU) | smoke about 5 min | collect 80,000 / 4 x 2.71 s = about 15 h at the pilot output length;
#   up to about 22 h if the new prompts give longer answers (more rows at the 512 cap). Timeout 30 h.
# Disk: prompts.jsonl about 0.3 GB (pushed) + rollouts about 0.25 GB + shard files about 0.25 GB + logs: < 1 GB.
#
# Exit codes: 0 done, 1 input missing / bad setting / another chain runs, 2 Slurm job not running, 3 collect not complete
# (timeout or a failed shard; launch again to resume), 5 a smoke check failed, 6 not sufficient free disk,
# 7 not sufficient free GPU memory.
#
# After the chain: copy the result back with the commands in results/dflash10-rollouts/README.md (section "Pull back").
# Keep SHARDS the same on a resume: the collector refuses shard files of another shard count.
# harshajarvis (RTX 3090 24 GB, no Slurm; user request 2026-11-15): root /home/harsha/viplol/friday-run, env viplol.
#   ssh harshajarvis 'cd /home/harsha/viplol/friday-run/target-drift && mkdir -p ../logs/dflash10 && \
#     DR_R=/home/harsha/viplol/friday-run DR_PY=/home/harsha/miniconda3/envs/viplol/bin/python DF_JOB=none DF_SRUN=none \
#     SHARDS=2 COLLECT_HOURS=60 setsid nohup bash results/dflash10-rollouts/chain-praj.sh > ../logs/dflash10/chain.out 2>&1 < /dev/null &'
# 5% run (user 2026-11-15): add SRC=dflash5-v1 RUN=dflash5-delta4 EXPECT_TRAIN=40000 ONLY=collect (smoke already passed on
#   dflash10; the 685 rollouts of the stopped dflash10 run were copied into dflash5-delta4/shards, meta files not copied).
# Cap (2026-11-17): MAX_NEW=<new tokens> (default 512, the old commands byte for byte). The smoke check and the collector
#   meta use the same value; a resume of a run with another cap stops (dr_v1_collect META_KEYS has max_new_tokens).
#   Memory: prompts are at most 1,024 tokens; 1,024 + 2,048 tokens of KV cache is about 0.45 GiB for Qwen3-4B, thus
#   GIB_PER_SHARD 10 (peak 8.7 GiB at cap 512) stays. Time per prompt goes up with the answer length.
# Regen of the cut rows of dflash5-delta4 (cap 2048): source run from scripts/dflash_prefix_subset.py --ids-file, then
#   SRC=<that run> RUN=<new run> SMOKE=<new smoke run> EXPECT_TRAIN=<ids> MAX_NEW=2048 ..., then
#   scripts/dflash_replace_capped.py --base dflash5-delta4 --regen <new run> --dst <merged run>.
# Free run dflash5-free (2026-11-18, user: "rollout 42m tokens from dflash drafter"): MODE=free (default delta4, the
#   old commands byte for byte) runs dr_v1_collect.py --mode free WITHOUT --rule: every drafter token is accepted; the
#   target gives the features and 1 bonus token per 16-token round. DRAFTER=<drafter directory> (default drafter-auf,
#   $AUF); for dflash5-free use the ORIGINAL pinned drafter $R/models/Qwen3-4B-DFlash-b16 (its sha256 is known here;
#   for another directory set DRAFTER_SHA). With MODE=free, RUN defaults to dflash5-free and SMOKE to $RUN-smoke, and a
#   run name with "delta4" stops the chain. The smoke check then wants mode free, no rule, the free stats and the
#   drafter sha256. Source runs: scripts/dflash_prefix_subset.py (the first K dflash5-v1 train rows); K from
#   scripts/dflash_free_budget.py size (budget 42,000,000 prompt + output tokens). Example (full run, K from size):
#   R=/data/group_ravi/users/pratyush.jena/misc/flowday; ssh praj "cd $R/target-drift && mkdir -p ../logs/dflash10 && \
#     DR_R=$R SRC=dflash5-free-v1 RUN=dflash5-free MODE=free DRAFTER=$R/models/Qwen3-4B-DFlash-b16 MAX_NEW=2048 \
#     EXPECT_TRAIN=<K> setsid nohup bash results/dflash10-rollouts/chain-praj.sh > ../logs/dflash10/chain.out 2>&1 < /dev/null &"
# DSpark drafter (2026-11-23, plan docs/dspark-rollouts-plan-2026-11-23.md): DRAFTER_KIND=dspark (default dflash: the
#   old commands byte for byte) adds --drafter-kind dspark to every collector command. The official DSpark drafter
#   (deepseek-ai/dspark_qwen3_4b_block7, 7 drafts per round, verify block 8) proposes; the target checks with $RULE
#   (MODE=delta4) or keeps every draft (MODE=free). Set DRAFTER=$R/models/dspark_qwen3_4b_block7 (its sha256 is known
#   here) and DR_R=<flowday root>: without DR_R the chain stops before it writes (the default root is the old flowdrift
#   folder). RUN defaults to dspark-$MODE and SMOKE to $RUN-smoke; a run name with "dflash" stops the chain. The smoke
#   check wants drafter_kind dspark and block_size 8. The preflight also checks the DSpark code files and runs
#   tests/test_dspark_rollouts.py. Memory: target about 8 GiB + DSpark about 1.3 GiB (embeddings shared with the
#   target), thus GIB_PER_SHARD 10 stays. Wrappers and launch commands: results/dspark-rollouts (README.md).
# DR_R, DR_PY, DR_SQUEUE, DF_SRUN and DR_GAP exist only for the local test of this file (a stub tree in a scratch folder).
R=${DR_R:-/data/group_ravi/users/pratyush.jena/misc/flowdrift}
if [ "${DRAFTER_KIND:-dflash}" = dspark ] && [ -z "$DR_R" ]; then
  echo "DRAFTER_KIND=dspark needs DR_R=<root> (flowday); the default root is the old flowdrift folder; stop" >&2; exit 1
fi
cd $R/target-drift || exit 1
PY=${DR_PY:-/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python}
SQUEUE=${DR_SQUEUE:-squeue}
SRUN=${DF_SRUN:-srun}
export DF_JOB=${DF_JOB:-1526}
export DR_R DR_PY DF_SRUN
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
O=results/dflash10-rollouts
LOCKED=$R/target-drift/$O/run-gpu-locked.sh
GPU_LOCK=$R/target-drift/results/overnight-1029/gpu.lock   # the lock that run-gpu-locked.sh (and run703-locked.sh) take
LOGS=${CHAIN_LOGS:-$R/logs/dflash10}   # CHAIN_LOGS (2026-11-25): another log folder (DSpark G8-20 full run on friday)
LOG=$LOGS/chain.log
DATA=$R/data/target-drift
SRC=${SRC:-dflash10-v1}            # dflash5-v1: the 40,000-row prefix (user 2026-11-15, 5% of DFlash)
MODE=${MODE:-delta4}               # delta4 (default, the old commands) or free (dflash5-free, 2026-11-18)
DRAFTER_KIND=${DRAFTER_KIND:-dflash}  # dflash (default, the old commands) or dspark (2026-11-23)
if [ "$DRAFTER_KIND" = dspark ]; then  # dspark: other run names, so the dflash runs (and their smoke runs) stay as they are
  RUN=${RUN:-dspark-$MODE}
  SMOKE=${SMOKE:-$RUN-smoke}
fi
if [ "$MODE" = free ]; then         # free: other run names, so the delta4 runs (and their smoke run) stay as they are
  RUN=${RUN:-dflash5-free}
  SMOKE=${SMOKE:-$RUN-smoke}
fi
RUN=${RUN:-dflash10-delta4}
SMOKE=${SMOKE:-dflash10-delta4-smoke}
EXP=dflash10-rollouts
EXPECT_TRAIN=${EXPECT_TRAIN:-80000}
SHARDS=${SHARDS:-4}
COLLECT_HOURS=${COLLECT_HOURS:-30}
AUF=$R/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
AUF_SHA=ff7ca83407ff3a7d16ba12b22cbe7456125da27ddd2d95f117bd1be059001495
# RULE=<rule json> (2026-11-18, user: "only 3% is drafter token, that is very low"): another admission rule (e.g.
#   configs/vd-v1/relax-*.json, more admissions). Default: delta-4 (old commands byte for byte). With RULE set, the
#   expected sha256 is the sha256 of that file at chain start (logged); the smoke check compares the manifest rule
#   config with the file.
RULE_FILE=${RULE:-configs/vd-v1/delta-4-k1-m2-ledger.json}
RULE_SHA=5edc6d9d3abe84a93a49cfe726713f9ee1da227b989ebc7abc5e931b699a2bb1
[ -n "$RULE" ] && [ -f "$RULE_FILE" ] && RULE_SHA=$(sha256sum $RULE_FILE | cut -d' ' -f1)
export CHAIN_RULE_FILE=$RULE_FILE
# The original pinned DFlash drafter (z-lab/Qwen3-4B-DFlash-b16, revision b74e3a32; common.DRAFT). sha256 of its
# model.safetensors on friday (2026-11-18).
PINNED_SHA=a21d0ffe5970c84e9a0710ccb12087d1a4bcbedf979e623476c92c9d005a9cd4
# The official DSpark drafter (deepseek-ai/dspark_qwen3_4b_block7, revision 3457dff1). sha256 of its model.safetensors
# on friday (2026-11-23).
DSPARK_SHA=f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7
DRAFTER=${DRAFTER:-$AUF}           # drafter directory (default drafter-auf: the old commands byte for byte)
case "${DRAFTER%/}" in             # the expected sha256 of $DRAFTER/model.safetensors; DRAFTER_SHA=<sha256> sets another
  "${AUF%/}") sha_default=$AUF_SHA ;;
  */Qwen3-4B-DFlash-b16) sha_default=$PINNED_SHA ;;
  */dspark_qwen3_4b_block7) sha_default=$DSPARK_SHA ;;
  *) sha_default= ;;
esac
DRAFTER_SHA=${DRAFTER_SHA:-$sha_default}
export CHAIN_MODE=$MODE CHAIN_DRAFTER_SHA=$DRAFTER_SHA CHAIN_DRAFTER_KIND=$DRAFTER_KIND   # for the smoke layout check
ONLY=${ONLY-"smoke collect"}
MIN_FREE_GB=${MIN_FREE_GB:-20}
GIB_PER_SHARD=${GIB_PER_SHARD:-10}
MAX_NEW=${MAX_NEW:-512}            # answer cap (new tokens); 2048 for the regen of the cut rows (2026-11-17)
# The defaults are also in this line (tests evaluate only this line). free: no --rule (dr_v1_collect uses no rule in free).
# dspark (2026-11-23): " --drafter-kind dspark" at the end; dflash (default): nothing is added.
COLLECT="scripts/dr_v1_collect.py --mode ${MODE:-delta4} --source-run $SRC --drafter ${DRAFTER:-$AUF}$([ "${MODE:-delta4}" = free ] || echo " --rule $RULE_FILE") --max-new-tokens $MAX_NEW --experiment-id $EXP$([ "${DRAFTER_KIND:-dflash}" != dspark ] || echo " --drafter-kind dspark")"
mkdir -p $LOGS "$(dirname $GPU_LOCK)"

stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
say() { echo "[$(stamp)] $*" >> $LOG; echo "[$(stamp)] $*"; }
stop() { say "chain end failed (exit $1): $2"; exit $1; }
want() { [[ " $ONLY " == *" $1 "* ]]; }
cpu() { CUDA_VISIBLE_DEVICES= $PY "$@"; }                 # login node, CPU only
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
# merged RUN TRAIN_ROWS: the run has a manifest and rollouts, and the manifest counts TRAIN_ROWS train rollouts.
merged() {
  [ -s $DATA/$1/manifest.json ] && [ -s $DATA/$1/rollouts.jsonl ] && \
    cpu -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(0 if m['stats']['train_rollouts']==int(sys.argv[2]) else 1)" \
      $DATA/$1/manifest.json $2
}
# collect_group NAME RUN HOURS [extra collector options]: one process per shard, then the merge.
collect_group() {
  local name=$1 run=$2 hours=$3; shift 3
  local cmds=$LOGS/cmds-$name.txt
  : > $cmds
  for K in $(seq 0 $((SHARDS - 1))); do
    echo "$LOCKED $LOGS/$name.shard$K.log $COLLECT --run $run --shard $K --num-shards $SHARDS $*" >> $cmds
  done
  timeout --kill-after=120 ${hours}h bash -c "$(declare -f gpu_group say stamp); LOG=$LOG GPU_LOCK=$GPU_LOCK gpu_group $name $cmds"
  local s=$?
  say "$name group exit $s"
  cpu $COLLECT --run $run --num-shards $SHARDS $* --merge >> $LOGS/merge.log 2>&1
}
# smoke_check: the layout of the merged smoke run (CPU).
smoke_check() {
  cpu - $DATA $SMOKE $SHARDS $SRC $MAX_NEW <<'PYEOF' >> $LOGS/smoke-layout.log 2>&1
import json, os, sys
from pathlib import Path
import common, levers_train as T
common.DATA = Path(sys.argv[1])
run, shards, cap = sys.argv[2], int(sys.argv[3]), int(sys.argv[5])
mode = os.environ.get('CHAIN_MODE') or 'delta4'                  # free: no rule; the free stats must exist
dsha = (os.environ.get('CHAIN_DRAFTER_SHA') or 'ff7ca834')[:8]   # default: drafter-auf (the old check)
kind = os.environ.get('CHAIN_DRAFTER_KIND') or 'dflash'          # dspark (2026-11-23): verify block 8, drafter_kind set
dev0 = T.load_rollouts('co-align-v1', ('validation', 'monitor'), 0)
m = json.loads((common.DATA / run / 'manifest.json').read_text())
train = T.load_rollouts(run, ('train',), 0)
dev = T.load_rollouts(run, ('validation', 'monitor'), 0)
ok = (len(train) == 2 * shards and dev == dev0 and m['mode'] == mode and m['source_run'] == sys.argv[4]
      and m['experiment_id'] == 'dflash10-rollouts' and m['dev_rows_copied'] == len(dev0) == 48
      and all(len(r['output_ids']) <= cap for r in train) and ((all(m['rule']['config'].get(k) == v for k, v in json.loads(Path(os.environ['CHAIN_RULE_FILE']).read_text()).items())
            if os.environ.get('CHAIN_RULE_FILE') else m['rule']['config']['max_gap'] == 4.0) if mode == 'delta4' else
           m['rule'] is None and m['stats'].get('target_agreement') is not None)
      and m['drafter']['sha256'].startswith(dsha) and m['settings']['max_new_tokens'] == cap
      and m['settings']['stop_ids'] == [151645, 151643] and m['settings']['block_size'] == (8 if kind == 'dspark' else 16)
      and m['settings'].get('drafter_kind', 'dflash') == kind)
print(json.dumps(dict(run=run, ok=ok, train=len(train), dev=len(dev), stats=m['stats'])))
sys.exit(0 if ok else 1)
PYEOF
}

# ------------------------------------------------------------------------------------------------- 0. preflight
exec 9> $LOGS/chain.lock
if ! flock -n 9; then echo "[$(stamp)] another dflash10 chain runs; stop" >> $LOG; exit 1; fi
say "chain start host=$(hostname) only=[$ONLY] job=$DF_JOB shards=$SHARDS collect_hours=$COLLECT_HOURS max_new=$MAX_NEW \
mode=$MODE run=$RUN smoke=$SMOKE drafter=$DRAFTER drafter_kind=$DRAFTER_KIND"
[[ "$MODE" =~ ^(delta4|free)$ ]] || stop 1 "MODE must be delta4 or free (got '$MODE')"
[[ "$DRAFTER_KIND" =~ ^(dflash|dspark)$ ]] || stop 1 "DRAFTER_KIND must be dflash or dspark (got '$DRAFTER_KIND')"
if [ "$DRAFTER_KIND" = dspark ]; then
  [[ "$RUN $SMOKE" == *dflash* ]] && stop 1 "DRAFTER_KIND=dspark with a dflash run name ($RUN, $SMOKE); set RUN and SMOKE"
fi
[ "$MODE" = free ] && [[ "$RUN $SMOKE" == *delta4* ]] && stop 1 "MODE=free with a delta4 run name ($RUN, $SMOKE); set RUN"
[ -n "$DRAFTER_SHA" ] || stop 1 "no known sha256 for DRAFTER=$DRAFTER; set DRAFTER_SHA=<sha256 of its model.safetensors>"
[[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || stop 1 "SHARDS must be a positive integer (got '$SHARDS')"
[[ "$MAX_NEW" =~ ^[1-9][0-9]*$ ]] || stop 1 "MAX_NEW must be a positive integer (got '$MAX_NEW')"
if [ "$DF_JOB" = none ]; then
  say "preflight: no Slurm job (DF_JOB=none, local GPU host)"
else
  state=$($SQUEUE -h -j $DF_JOB -o %T 2>/dev/null)
  [ "$state" = RUNNING ] || stop 2 "slurm job $DF_JOB is not RUNNING (state '$state'); set DF_JOB"
fi
EXTRA_INPUTS=                      # dspark (2026-11-23): the DSpark code and its test; dflash: none
[ "$DRAFTER_KIND" = dspark ] && \
  EXTRA_INPUTS="scripts/dspark_model.py scripts/dspark_speculation.py tests/test_dspark.py tests/test_dspark_rollouts.py"
for F in $PY $LOCKED $DRAFTER/config.json $DRAFTER/model.safetensors $DATA/co-align-v1/prompts.jsonl \
         $DATA/co-align-v1/rollouts.jsonl $DATA/$SRC/prompts.jsonl $DATA/$SRC/rollouts.jsonl $DATA/$SRC/manifest.json \
         $RULE_FILE scripts/dr_v1_collect.py scripts/dflash10_prompts.py scripts/admission.py scripts/vd_v1_fullset.py \
         tests/test_dr_v1_collect.py tests/test_dflash10_prompts.py $EXTRA_INPUTS; do
  [ -e $F ] || stop 1 "input missing: $F"
done
cpu - $DATA $SRC $EXPECT_TRAIN <<'PYEOF' >> $LOGS/preflight.log 2>&1 || stop 1 "source run check failed (see $LOGS/preflight.log)"
import hashlib, json, sys
from pathlib import Path
data, src, expect = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
m = json.loads((data / src / 'manifest.json').read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
ok_sha = (sha(data / src / 'prompts.jsonl') == m['outputs']['prompts_sha256']
          and sha(data / src / 'rollouts.jsonl') == m['outputs']['rollouts_sha256'])
def dev(path, key):
    return [x for x in path.read_bytes().split(b'\n') if x.strip() and json.loads(x)[key] != 'train']
p_new = [x for x in (data / src / 'prompts.jsonl').read_bytes().split(b'\n') if x.strip()]
train = sum(1 for x in p_new if json.loads(x)['partition'] == 'train')
ok_dev = (dev(data / src / 'prompts.jsonl', 'partition') == dev(data / 'co-align-v1' / 'prompts.jsonl', 'partition')
          and dev(data / src / 'rollouts.jsonl', 'partition') == dev(data / 'co-align-v1' / 'rollouts.jsonl', 'partition')
          and len(dev(data / src / 'rollouts.jsonl', 'partition')) == 48)
ok = ok_sha and ok_dev and train == expect == m['outputs']['train_rows']
print(json.dumps(dict(sha_ok=ok_sha, dev_ok=ok_dev, train_rows=train, expect=expect, chosen=m['counts']['chosen'], ok=ok)))
sys.exit(0 if ok else 1)
PYEOF
say "preflight: $SRC files match its manifest; dev rows equal co-align-v1; $(tail -1 $LOGS/preflight.log)"
sha=$(sha256sum $DRAFTER/model.safetensors | cut -d' ' -f1)
[ "$sha" = "$DRAFTER_SHA" ] || stop 1 "drafter sha256 $sha differs from $DRAFTER_SHA ($DRAFTER)"
if [ "$MODE" = delta4 ]; then
  sha=$(sha256sum $RULE_FILE | cut -d' ' -f1)
  [ "$sha" = "$RULE_SHA" ] || stop 1 "rule sha256 $sha differs from $RULE_SHA"
else
  say "preflight: mode free: no rule (every draft position is accepted); drafter $DRAFTER sha256 ${DRAFTER_SHA:0:12}"
fi
free_gb=$(df -BG --output=avail $R | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge $MIN_FREE_GB ] || stop 6 "free disk ${free_gb} GB < $MIN_FREE_GB GB"
UNITS="tests.test_dr_v1_collect tests.test_dflash10_prompts"   # dspark (2026-11-23): + tests.test_dspark_rollouts
[ "$DRAFTER_KIND" = dspark ] && UNITS="$UNITS tests.test_dspark_rollouts"
cpu -m unittest $UNITS > $LOGS/unittest.log 2>&1 || \
  stop 1 "CPU unit tests failed (see $LOGS/unittest.log)"
say "preflight: unit tests $(tail -1 $LOGS/unittest.log); free disk ${free_gb} GB"
cpu $COLLECT --run $RUN --num-shards $SHARDS --shard 0 --dry-run >> $LOGS/dry-run.log 2>&1 || stop 1 "dry run failed"
say "preflight: dry run OK: $(grep 'shard 0/' $LOGS/dry-run.log | tail -n 1 | sed 's/^\[[^]]*\] //')"   # last match: the log only grows
if [ "$DF_JOB" = none ]; then
  gpu_mem=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>> $LOGS/preflight.log | head -1)
else
  gpu_mem=$(timeout 120 $SRUN --jobid=$DF_JOB --overlap --gres=gpu:96g:1 -N1 -n1 nvidia-smi --query-gpu=memory.used,memory.total \
            --format=csv,noheader,nounits < /dev/null 2>> $LOGS/preflight.log | head -1)
fi
if [[ "$gpu_mem" =~ ^[[:space:]]*([0-9]+),[[:space:]]*([0-9]+) ]]; then
  free_gib=$(( (${BASH_REMATCH[2]} - ${BASH_REMATCH[1]}) / 1024 ))
  need=$((SHARDS * GIB_PER_SHARD))
  say "preflight: GPU memory used ${BASH_REMATCH[1]} MiB of ${BASH_REMATCH[2]} MiB (free about $free_gib GiB, need $need GiB)"
  [ $free_gib -ge $need ] || stop 7 "free GPU memory $free_gib GiB < $need GiB for $SHARDS shards"
else
  say "preflight: WARNING: no GPU memory reading (nvidia-smi gave '$gpu_mem'); the chain goes on"
fi

# ------------------------------------------------------------------------------------------------- 1. smoke
if want smoke; then
  if merged $SMOKE $((2 * SHARDS)) && smoke_check; then
    say "smoke: $DATA/$SMOKE is merged and its layout is OK; skip"
  else
    say "smoke start"
    rm -rf $DATA/$SMOKE
    collect_group smoke $SMOKE 1 --limit 2 || stop 5 "smoke merge failed (see $LOGS/smoke.shard*.log and $LOGS/merge.log)"
    smoke_check || stop 5 "smoke layout check failed ($LOGS/smoke-layout.log)"
    say "smoke end: OK $(tail -1 $LOGS/smoke-layout.log)"
  fi
fi

# ------------------------------------------------------------------------------------------------- 2. collect
if want collect; then
  if merged $RUN $EXPECT_TRAIN; then
    say "collect: $DATA/$RUN is merged; skip"
  else
    collect_group collect $RUN $COLLECT_HOURS || stop 3 "collect is not complete (timeout or a failed shard; see \
$LOGS/collect.shard*.log and $LOGS/merge.log). Launch the chain again: it resumes."
  fi
  merged $RUN $EXPECT_TRAIN || stop 1 "collect: $RUN manifest does not count $EXPECT_TRAIN train rollouts"
  say "collect merged: $(cpu -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['stats']))" $DATA/$RUN/manifest.json)"
fi

[ "$ONLY" = "smoke collect" ] && echo "$(stamp)" > $O/CHAIN-DONE
say "chain end failed=0"
exit 0
