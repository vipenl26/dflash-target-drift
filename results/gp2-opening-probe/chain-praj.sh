#!/bin/bash
# =====================================================================================================================
# NOT RUN. Launch only after the user approves. (Prepared 2026-11-17; moved from flowdrift to flowday 2026-11-20.)
#
# Before the launch (from friday):
#   1. DRY=1 bash results/gp2-opening-probe/push-to-praj.sh   (shows what changes on praj; nothing is copied)
#   2. bash results/gp2-opening-probe/push-to-praj.sh           (copies the code and the built prompts; checks sha256)
#   3. ssh praj squeue -u pratyush.jena                         (job $DF_JOB, default 1526, must be RUNNING)
# Launch command (on praj, detached; ONLY after approval):
#   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/gp2-opening-probe && \
#     setsid nohup bash results/gp2-opening-probe/chain-praj.sh > ../logs/gp2-opening-probe/chain.out 2>&1 < /dev/null &'
#   Options (put them before "setsid"): DF_JOB=<slurm job id> SHARDS=<processes> ONLY="smoke" OPENINGS_MIN=<timeout>
#   DECODE_HOURS=<timeout>
# Watch:  ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/gp2-opening-probe/chain.log
#         ssh praj 'tail -2 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/gp2-opening-probe/decode.shard*.log'
# Stop:   ssh praj pkill -f gp2-opening-probe/chain-praj.sh   (then the GPU processes: ssh praj pkill -f gp2_opening_probe.py)
#         A stop is safe: a new launch resumes (done prompts and arms are skipped; a cut last line is dropped).
# After the chain (from friday): bash results/gp2-opening-probe/pull-from-praj.sh
# =====================================================================================================================
#
# gp2-opening-probe on praj (scripts/gp2_opening_probe.py). 600 prompts x 9 arms. Arm 0: greedy opening (32 tokens).
# Arms 1 to 8: sampled openings (temperature 0.8, top-p 0.95, seed 17). Then the original target continues greedy
# with the strict DFlash decoder (configs/vd-v1/strict.json, drafter-auf checkpoint-006280, block 16, at most 480 new
# tokens, stop ids 151645 151643). No training. Everything stays inside
# R=/data/group_ravi/users/pratyush.jena/misc/flowday. Conda env specrnn. Each GPU process goes through
# results/gp2-opening-probe/run-gpu-locked.sh (flock on the overnight GPU lock, then srun into the Slurm job $DF_JOB).
#
# Steps (each step skips the work that exists; a failed step stops the chain; one line per event in the chain log,
# UTC and IST). ONLY="..." runs a subset of: smoke openings decode summarize (preflight always runs; ONLY=none:
# preflight only).
#   0. preflight (login node, CPU): chain lock, squeue (job $DF_JOB RUNNING), inputs, sha256 of the pushed code
#      (results/gp2-opening-probe/SHA256SUMS), of the prompts, of the drafter and of the strict rule, free disk, CPU
#      unit tests, dry run, free GPU memory (nvidia-smi through srun; a failed query only gives a warning).
#   1. smoke (GPU, about 5 min): --limit 2 = 2 prompts per shard. Openings (1 process), decode ($SHARDS processes),
#      summarize, layout check. Run gp2-opening-probe-smoke. Skip: the smoke summary exists and the check passes.
#   2. openings (GPU, 1 process): greedy + 8 sampled openings for the 600 prompts. Skip: all prompts have openings.
#   3. decode (GPU): $SHARDS processes (default 4), one group under one lock. Skip: all arms have a line.
#   4. summarize (login node, CPU): results/gp2-opening-probe/summary.json and summary.md.
#
# Time (estimate; see README.md section 6): preflight 2-4 min | smoke about 5 min | openings 10-25 min | decode 1.2 to
# 2.1 h with 4 shards | summarize under 1 min. Disk: under 0.2 GB.
#
# Exit codes: 0 done, 1 input missing / bad setting / another chain runs, 2 Slurm job not running, 3 a GPU step is not
# complete (timeout or a failed process; launch again to resume), 5 a smoke check failed, 6 not sufficient free disk,
# 7 not sufficient free GPU memory.
#
# Keep SHARDS the same on a resume: the decode step refuses shard files of another shard count.
# DR_R, DR_PY, DR_SQUEUE, DF_SRUN and DR_GAP exist only for the local test of this file (a stub tree in a scratch folder).
R=${DR_R:-/data/group_ravi/users/pratyush.jena/misc/flowday}
cd $R/target-drift || exit 1
PY=${DR_PY:-/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python}
SQUEUE=${DR_SQUEUE:-squeue}
SRUN=${DF_SRUN:-srun}
export DF_JOB=${DF_JOB:-1526}
export DR_R DR_PY DF_SRUN
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
O=results/gp2-opening-probe
LOCKED=$R/target-drift/$O/run-gpu-locked.sh
GPU_LOCK=$R/target-drift/results/overnight-1029/gpu.lock   # the lock that run-gpu-locked.sh takes
LOGS=$R/logs/gp2-opening-probe
LOG=$LOGS/chain.log
DATA=$R/data/target-drift
RUN=gp2-opening-probe
SMOKE=gp2-opening-probe-smoke
PROMPTS=$DATA/$RUN/prompts.jsonl
PROMPTS_SHA=${PROMPTS_SHA:-e5674c27a2e37090f4a61caf03fb60f05297fa6d1c76161769c9b85471cab0f9}
EXPECT_PROMPTS=${EXPECT_PROMPTS:-600}
SHARDS=${SHARDS:-4}
OPENINGS_MIN=${OPENINGS_MIN:-90}
DECODE_HOURS=${DECODE_HOURS:-6}
TARGET=$R/models/Qwen3-4B
AUF=$R/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
AUF_SHA=ff7ca83407ff3a7d16ba12b22cbe7456125da27ddd2d95f117bd1be059001495
RULE_FILE=configs/vd-v1/strict.json
RULE_SHA=4b453c4d391bfeefcf0aba21ac60a28e8fa269eab716837c804bef4755599976
ONLY=${ONLY-"smoke openings decode summarize"}
MIN_FREE_GB=${MIN_FREE_GB:-5}
GIB_PER_SHARD=${GIB_PER_SHARD:-10}
PROBE="scripts/gp2_opening_probe.py --data-root $DATA --drafter $AUF --rule $RULE_FILE"
mkdir -p $LOGS "$(dirname $GPU_LOCK)"

stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
say() { echo "[$(stamp)] $*" >> $LOG; echo "[$(stamp)] $*"; }
stop() { say "chain end failed (exit $1): $2"; exit $1; }
want() { [[ " $ONLY " == *" $1 "* ]]; }
cpu() { CUDA_VISIBLE_DEVICES= $PY "$@"; }                 # login node, CPU only
# gpu_group NAME CMDFILE: every line of CMDFILE is one GPU command; all start ($DR_GAP s apart) under ONE lock.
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
# openings_step NAME RUN MINUTES [probe options]: one GPU process (it takes the GPU lock itself).
openings_step() {
  local name=$1 run=$2 minutes=$3; shift 3
  timeout --kill-after=120 ${minutes}m $LOCKED $LOGS/$name.log $PROBE --openings --run $run --num-shards $SHARDS "$@"
}
# decode_group NAME RUN TIMEOUT [probe options]: one process per shard, all under one lock.
decode_group() {
  local name=$1 run=$2 tmo=$3; shift 3
  local cmds=$LOGS/cmds-$name.txt
  : > $cmds
  for K in $(seq 0 $((SHARDS - 1))); do
    echo "$LOCKED $LOGS/$name.shard$K.log $PROBE --decode --run $run --shard $K --num-shards $SHARDS $*" >> $cmds
  done
  timeout --kill-after=120 $tmo bash -c "$(declare -f gpu_group say stamp); LOG=$LOG GPU_LOCK=$GPU_LOCK gpu_group $name $cmds"
}
# run_state RUN PROMPTS: prints "openings=<n> lines=<n> want=<n>" for the first PROMPTS prompts (CPU; reads only).
run_state() {
  cpu - $DATA $1 $2 $PROMPTS <<'PYEOF'
import json, sys
from pathlib import Path
import gp2_opening_probe as G
data, run, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
rows = G.load_prompts(sys.argv[4])[0][:n]
quiet = lambda m: None
openings = G.read_openings(G.openings_path(data, run), log=quiet)
done = {}
for f in sorted((data / run / 'shards').glob('decode.shard*of*.jsonl')):
    done.update(G.read_decoded(f, log=quiet))
have = sum(r['id'] in openings for r in rows)
want = sum(len(openings[r['id']]['arms']) for r in rows if r['id'] in openings)
lines = sum((r['id'], e['arm']) in done for r in rows if r['id'] in openings for e in openings[r['id']]['arms'])
print(f'openings={have} lines={lines} want={want}')
PYEOF
}
# smoke_check: the layout of the smoke run and its summary (CPU).
smoke_check() {
  cpu - $DATA $SMOKE $SHARDS $O/runs/$SMOKE/summary.json $PROMPTS <<'PYEOF' >> $LOGS/smoke-layout.log 2>&1
import json, sys
from pathlib import Path
import gp2_opening_probe as G
data, run, shards = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
rows = G.load_prompts(sys.argv[5])[0][:2 * shards]
openings = G.read_openings(G.openings_path(data, run))
done = {}
for k in range(shards):
    done.update(G.read_decoded(G.decode_path(data, run, k, shards)))
meta = json.loads(G.decode_meta_path(data, run, 0, shards).read_text())['settings']
s = json.loads(Path(sys.argv[4]).read_text())
live = [r for r in done.values() if not r['short']]
ok = dict(
    openings=all(r['id'] in openings and len(openings[r['id']]['arms']) == 9 for r in rows),
    opening_length=all(len(e['ids']) == 32 or e['short'] for o in openings.values() for e in o['arms']),
    sampling=any(len({tuple(e['ids']) for e in openings[r['id']]['arms']}) > 2 for r in rows),
    lines=len(done) == 9 * len(rows) and set(done) == {(r['id'], a) for r in rows for a in range(9)},
    opening_ids=all(done[(r['id'], e['arm'])]['opening_ids'] == e['ids'] for r in rows for e in openings[r['id']]['arms']),
    decoded=bool(live) and all(0 < len(r['output_ids']) <= 480 and r['rounds'] == len(r['trace']) > 0
                               and sum(r['trace']) >= len(r['output_ids']) - 1 for r in live),
    drafting=any(max(r['trace']) > 1 for r in live),
    rule=meta['rule']['config']['enabled'] is False and meta['block_size'] == 16 and meta['max_total'] == 512
    and meta['stop_ids'] == [151645, 151643] and meta['drafter']['sha256'].startswith('ff7ca834'),
    summary=s['prompts_in_tables'] == len(rows) and s['decision'] in ('GO', 'NO-GO', 'UNCLEAR', 'NO-DATA'))
tokens, rounds = sum(len(r['output_ids']) for r in live), sum(r['rounds'] for r in live)
print(json.dumps(dict(run=run, ok=all(ok.values()), checks=ok, prompts=len(rows), lines=len(done),
                      short=len(done) - len(live), tokens_per_round=round(tokens / max(rounds, 1), 2),
                      mean_continuation=round(tokens / max(len(live), 1), 1))))
sys.exit(0 if all(ok.values()) else 1)
PYEOF
}

# ------------------------------------------------------------------------------------------------- 0. preflight
exec 9> $LOGS/chain.lock
if ! flock -n 9; then echo "[$(stamp)] another gp2-opening-probe chain runs; stop" >> $LOG; exit 1; fi
say "chain start host=$(hostname) only=[$ONLY] job=$DF_JOB shards=$SHARDS openings_min=$OPENINGS_MIN decode_hours=$DECODE_HOURS"
[[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || stop 1 "SHARDS must be a positive integer (got '$SHARDS')"
if [ "$DF_JOB" = none ]; then
  say "preflight: no Slurm job (DF_JOB=none, local GPU host)"
else
  state=$($SQUEUE -h -j $DF_JOB -o %T 2>/dev/null)
  [ "$state" = RUNNING ] || stop 2 "slurm job $DF_JOB is not RUNNING (state '$state'); set DF_JOB"
fi
for F in $PY $LOCKED $TARGET/config.json $AUF/config.json $AUF/model.safetensors $PROMPTS $DATA/$RUN/manifest.json \
         $RULE_FILE $O/SHA256SUMS scripts/gp2_opening_probe.py scripts/dr_v1_collect.py scripts/admission.py \
         scripts/vd_v1_fullset.py scripts/answer_grading.py tests/test_gp2_opening_probe.py tests/test_dr_v1_collect.py; do
  [ -e $F ] || stop 1 "input missing: $F"
done
ls $TARGET/*.safetensors > /dev/null 2>&1 || stop 1 "target weights missing: $TARGET/*.safetensors"
sha256sum --quiet -c $O/SHA256SUMS > $LOGS/sha256.log 2>&1 || stop 1 "pushed code differs from $O/SHA256SUMS (see $LOGS/sha256.log)"
say "preflight: $(wc -l < $O/SHA256SUMS) code files match $O/SHA256SUMS"
sha=$(sha256sum $PROMPTS | cut -d' ' -f1)
[ "$sha" = "$PROMPTS_SHA" ] || stop 1 "prompts sha256 $sha differs from $PROMPTS_SHA"
cpu -c "import json,sys; m=json.load(open(sys.argv[1])); n=sum(1 for l in open(sys.argv[2]) if l.strip()); \
sys.exit(0 if m['prompts_sha256']==sys.argv[3] and n==int(sys.argv[4])==m['total'] else 1)" \
  $DATA/$RUN/manifest.json $PROMPTS $PROMPTS_SHA $EXPECT_PROMPTS || stop 1 "prompts do not agree with the manifest or $EXPECT_PROMPTS rows"
sha=$(sha256sum $AUF/model.safetensors | cut -d' ' -f1)
[ "$sha" = "$AUF_SHA" ] || stop 1 "drafter-auf sha256 $sha differs from $AUF_SHA"
sha=$(sha256sum $RULE_FILE | cut -d' ' -f1)
[ "$sha" = "$RULE_SHA" ] || stop 1 "rule sha256 $sha differs from $RULE_SHA"
say "preflight: prompts ($EXPECT_PROMPTS rows), drafter-auf and the strict rule have the expected sha256"
free_gb=$(df -BG --output=avail $R | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge $MIN_FREE_GB ] || stop 6 "free disk ${free_gb} GB < $MIN_FREE_GB GB"
cpu -m unittest tests.test_gp2_opening_probe tests.test_dr_v1_collect > $LOGS/unittest.log 2>&1 || \
  stop 1 "CPU unit tests failed (see $LOGS/unittest.log)"
say "preflight: unit tests $(grep -m1 '^Ran ' $LOGS/unittest.log) $(tail -1 $LOGS/unittest.log); free disk ${free_gb} GB"
cpu $PROBE --dry-run --num-shards $SHARDS > $LOGS/dry-run.log 2>&1 || stop 1 "dry run failed (see $LOGS/dry-run.log)"
grep -q 'model.safetensors found' $LOGS/dry-run.log || stop 1 "dry run: the drafter weights are missing"
say "preflight: dry run OK: $(grep -m1 'plan |' $LOGS/dry-run.log | sed 's/^\[[^]]*\] //')"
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
  if [ -s $O/runs/$SMOKE/summary.json ] && smoke_check; then
    say "smoke: $O/runs/$SMOKE/summary.json exists and the layout is OK; skip"
  else
    say "smoke start"
    rm -rf $DATA/$SMOKE $O/runs/$SMOKE
    openings_step smoke-openings $SMOKE 20 --limit 2 || stop 5 "smoke openings failed (see $LOGS/smoke-openings.log)"
    decode_group smoke-decode $SMOKE 30m --limit 2 || stop 5 "smoke decode failed (see $LOGS/smoke-decode.shard*.log)"
    cpu $PROBE --summarize --run $SMOKE >> $LOGS/smoke-summarize.log 2>&1 || stop 5 "smoke summarize failed (see $LOGS/smoke-summarize.log)"
    smoke_check || stop 5 "smoke layout check failed ($LOGS/smoke-layout.log)"
    say "smoke end: OK $(tail -1 $LOGS/smoke-layout.log)"
  fi
fi

# ------------------------------------------------------------------------------------------------- 2. openings
if want openings; then
  st=$(run_state $RUN $EXPECT_PROMPTS) || stop 1 "state check failed"
  if [[ "$st" == "openings=$EXPECT_PROMPTS "* ]]; then
    say "openings: all $EXPECT_PROMPTS prompts have openings; skip"
  else
    say "openings start ($st)"
    openings_step openings $RUN $OPENINGS_MIN
    s=$?
    st=$(run_state $RUN $EXPECT_PROMPTS)
    [[ $s -eq 0 && "$st" == "openings=$EXPECT_PROMPTS "* ]] || stop 3 "openings are not complete (exit $s, $st; see \
$LOGS/openings.log). Launch the chain again: it resumes."
    say "openings end: $st | $(grep 'openings: ' $LOGS/openings.log | tail -1 | sed 's/^\[[^]]*\] //')"
  fi
fi

# ------------------------------------------------------------------------------------------------- 3. decode
if want decode; then
  st=$(run_state $RUN $EXPECT_PROMPTS) || stop 1 "state check failed"
  [[ "$st" == "openings=$EXPECT_PROMPTS "* ]] || stop 1 "decode needs the openings of all $EXPECT_PROMPTS prompts ($st)"
  lines=${st#*lines=}; lines=${lines%% *}; wanted=${st#*want=}
  if [ "$lines" = "$wanted" ]; then
    say "decode: all $wanted arms have a line; skip"
  else
    say "decode start ($st)"
    decode_group decode $RUN ${DECODE_HOURS}h
    s=$?
    st=$(run_state $RUN $EXPECT_PROMPTS)
    lines=${st#*lines=}; lines=${lines%% *}; wanted=${st#*want=}
    [[ $s -eq 0 && "$lines" = "$wanted" ]] || stop 3 "decode is not complete (group exit $s, $st; see \
$LOGS/decode.shard*.log). Launch the chain again: it resumes."
    say "decode end: $st"
    for K in $(seq 0 $((SHARDS - 1))); do
      say "decode shard $K: $(grep 'decode: ' $LOGS/decode.shard$K.log | tail -1 | sed 's/^\[[^]]*\] //')"
    done
  fi
fi

# ------------------------------------------------------------------------------------------------- 4. summarize
if want summarize; then
  cpu $PROBE --summarize --run $RUN >> $LOGS/summarize.log 2>&1 || stop 1 "summarize failed (see $LOGS/summarize.log)"
  say "summarize: $(tail -1 $LOGS/summarize.log | sed 's/^\[[^]]*\] //')"
fi

[ "$ONLY" = "smoke openings decode summarize" ] && echo "$(stamp)" > $O/CHAIN-DONE
say "chain end failed=0"
exit 0
