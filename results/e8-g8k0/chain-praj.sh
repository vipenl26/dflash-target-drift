#!/bin/bash
# =====================================================================================================================
# NOT RUN (full). Launch only after the user approves. (Prepared 2026-11-20 IST.) The smoke ran on 2026-11-20.
#
# Before the launch (from friday):
#   1. DRY=1 bash results/e8-g8k0/push-to-praj.sh   (shows what changes on praj; nothing is copied)
#   2. bash results/e8-g8k0/push-to-praj.sh           (copies code, inputs and the adapters; checks sha256 on praj)
#   3. ssh praj squeue -u pratyush.jena               (job $DF_JOB, default 1526, must be RUNNING)
# Launch: use results/e8-g8k0/run-both-praj.sh (this chain first, then the gp2 opening probe). This chain alone:
#   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/e8-g8k0 && \
#     setsid nohup bash results/e8-g8k0/chain-praj.sh > ../logs/e8-g8k0/chain.out 2>&1 < /dev/null &'
#   Options (put them before "setsid"): DF_JOB=<slurm job id> SHARDS=<processes per arm> ONLY="smoke"
#   REPLAY_HOURS=<timeout> FULLSET_HOURS=<timeout>
# Watch:  ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/chain.log
#         ssh praj 'tail -n 2 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/fullset.*.log'
# Stop:   ssh praj pkill -f e8-g8k0/chain-praj.sh   (then the GPU processes:
#         ssh praj "pkill -f 'output-dir results/e8-g8k0'")
#         A stop is safe: a new launch resumes (block replay skips outputs that exist; the full set skips lines that
#         exist and drops a cut last line).
# After the chain (from friday): bash results/e8-g8k0/pull-from-praj.sh   (copies back and grades on friday, CPU)
# =====================================================================================================================
#
# E8 check of the fine-tuned target g8k0 (LoRA "sld_narrow64_lora", r64, layers 34 and 35 of Qwen3-4B; trained on
# friday on the dflash5-g8k0 drafter-led rollouts, 2026-11-19/20). Two measurements on praj, both with the ORIGINAL
# pinned DFlash drafter (z-lab/Qwen3-4B-DFlash-b16, the drafter that wrote the g8k0 training text):
#   A. Block replay (scripts/block_replay.py, pass 2): the adapted target verifies each cached draft block of the
#      original target. Caches: results/levers-v1/block-replay/cache-dflash-32.json (32 prompts x 5 official sets)
#      and cache-dev-x.json (96 dev prompts). The caches were built on friday (RTX 3090) with the original target and
#      the pinned drafter. A layer 34/35 adapter does not change the drafter inputs (taps 1, 9, 17, 25, 33), so the
#      caches stay valid. CONTROL: the zero adapter zero-l3435 (LoRA B = 0 on layers 34/35; merged weights = the
#      original target) replays the same caches on praj. Its result is the GPU-only difference (praj against the
#      3090 that built the caches). Read g8k0 against this control.
#   B. Full sets (scripts/vd_v1_fullset.py): gsm8k, math500, humaneval, mbpp, all 2,240 prompts, cap 2048, rule strict
#      (configs/vd-v1/strict.json). Two arms, the same GPU, the same time: base-strict (no adapter) and g8k0-strict
#      (--target-adapter, merged in BF16). One output dir results/e8-g8k0/fullset with one folder (and one manifest)
#      per label. Grading (accuracy) is on friday after the pull (code sandbox), see pull-from-praj.sh.
# Everything stays inside R=/data/group_ravi/users/pratyush.jena/misc/flowday. Conda env specrnn. Each GPU process
# goes through results/e8-g8k0/run-gpu-locked.sh (flock on the overnight GPU lock, then srun into the Slurm job
# $DF_JOB). A group of processes starts under ONE lock.
#
# Steps (each step skips the work that exists; a failed step stops the chain; one line per event in the chain log,
# IST). ONLY="..." runs a subset of: smoke replay fullset rounds (preflight always runs; ONLY=none: preflight
# only).
#   0. preflight (login node, CPU): chain lock, squeue, inputs, sha256 of the pushed code (SHA256SUMS) and of the
#      models and data (INPUTS.SHA256), free disk, CPU unit tests, dry run of both full-set arms (vendored decoder,
#      cache revisions, input hashes against results/dflash-baseline-praj), free GPU memory (nvidia-smi via srun).
#   1. smoke (GPU): block replay --limit 2 (2 prompts per group) of g8k0 and zero-l3435 on both caches; full set
#      --limit 2 (2 prompts per set) of both arms with $SHARDS shards each; summary table; layout check.
#      Outputs: results/e8-g8k0/block-replay-smoke, results/e8-g8k0/fullset-smoke. Skip: the check passes.
#   2. replay (GPU, 2 processes: one per cache): results/e8-g8k0/block-replay/<adapter>--<cache>.json and summary.md.
#   3. fullset (GPU, 2 x $SHARDS processes, one group): results/e8-g8k0/fullset/{base-strict,g8k0-strict}/.
#   4. rounds (login node, CPU): tokens per round per set of both arms and the ratio (no grading):
#      results/e8-g8k0/praj-rounds.md and .json.
# A GPU memory log (whole GPU, every 15 s, nvidia-smi via srun) runs during the GPU steps: $LOGS/gpu-mem.log.
#
# Exit codes: 0 done, 1 input missing / bad setting / another chain runs, 2 Slurm job not running, 3 a GPU step is not
# complete (timeout or a failed process; launch again to resume), 5 a smoke check failed, 6 not sufficient free disk,
# 7 not sufficient free GPU memory.
# Keep SHARDS the same on a resume: vd_v1_fullset.py writes <set>.shard<K>of<N>.jsonl and resumes per file.
# DR_R, DR_PY, DR_SQUEUE, DF_SRUN and DR_GAP exist only for a local stub test of this file.
R=${DR_R:-/data/group_ravi/users/pratyush.jena/misc/flowday}
cd $R/target-drift || exit 1
PY=${DR_PY:-/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python}
SQUEUE=${DR_SQUEUE:-squeue}
SRUN=${DF_SRUN:-srun}
export DF_JOB=${DF_JOB:-1526}
export DR_R DR_PY DF_SRUN
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
O=results/e8-g8k0
LOCKED=$R/target-drift/$O/run-gpu-locked.sh
GPU_LOCK=$R/target-drift/results/overnight-1029/gpu.lock   # the lock that run-gpu-locked.sh takes
LOGS=$R/logs/e8-g8k0
LOG=$LOGS/chain.log
DATA=$R/data/target-drift
ADAPTER=$R/models/target-drift/d5-target-sft/g8k0
ZERO=$R/models/target-drift/e8-g8k0/zero-l3435
CACHES="results/levers-v1/block-replay/cache-dflash-32.json results/levers-v1/block-replay/cache-dev-x.json"
SETS="gsm8k math500 humaneval mbpp"
SHARDS=${SHARDS:-2}
LIMIT=2                                   # smoke: prompts per set (full set) and per group (block replay)
ONLY=${ONLY-"smoke replay fullset rounds"}
REPLAY_HOURS=${REPLAY_HOURS:-2}
FULLSET_HOURS=${FULLSET_HOURS:-12}
MIN_FREE_GB=${MIN_FREE_GB:-5}
GIB_PER_PROC=${GIB_PER_PROC:-12}
REPLAY="scripts/block_replay.py --adapter $ADAPTER $ZERO"
FULL="scripts/vd_v1_fullset.py --arms strict"
BASE_ARM="--arm-labels base-strict"
G8_ARM="--arm-labels g8k0-strict --target-adapter $ADAPTER"
mkdir -p $LOGS "$(dirname $GPU_LOCK)"

stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
say() { echo "[$(stamp)] $*" >> $LOG; echo "[$(stamp)] $*"; }
stop() { say "chain end failed (exit $1): $2"; exit $1; }
want() { [[ " $ONLY " == *" $1 "* ]]; }
cpu() { CUDA_VISIBLE_DEVICES= $PY "$@"; }                 # login node, CPU only
mins() { echo "$(( ($SECONDS - $1) / 60 )) min $(( ($SECONDS - $1) % 60 )) s"; }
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
# run_group NAME TIMEOUT CMDFILE: gpu_group with a timeout.
run_group() {
  timeout --kill-after=120 $2 bash -c "$(declare -f gpu_group say stamp); LOG=$LOG GPU_LOCK=$GPU_LOCK gpu_group $1 $3"
}
# GPU memory log (whole GPU) while the GPU steps run; stopped at the chain end.
WATCH_PID=
gpu_watch_start() {
  [ -n "$WATCH_PID" ] && return
  if [ "$DF_JOB" = none ]; then
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 15 \
      >> $LOGS/gpu-mem.log 2>/dev/null < /dev/null &
  else
    $SRUN --jobid=$DF_JOB --overlap --gres=gpu:96g:1 -N1 -n1 nvidia-smi \
      --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 15 \
      >> $LOGS/gpu-mem.log 2>/dev/null < /dev/null &
  fi
  WATCH_PID=$!
}
gpu_watch_stop() { [ -n "$WATCH_PID" ] && kill $WATCH_PID 2>/dev/null; WATCH_PID=; }
trap gpu_watch_stop EXIT
# gpu_peak FROM_LINE: the highest memory.used (MiB) in gpu-mem.log after line FROM_LINE.
gpu_peak() { tail -n +$(( $1 + 1 )) $LOGS/gpu-mem.log 2>/dev/null | awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END {print m+0}'; }
gpu_lines() { cat $LOGS/gpu-mem.log 2>/dev/null | wc -l; }
# replay_cmds OUTDIR CMDFILE [extra]: one block replay process per cache.
replay_cmds() {
  local out=$1 file=$2; shift 2
  : > $file
  for C in $CACHES; do
    echo "$LOCKED $LOGS/$(basename $out).$(basename $C .json).log $REPLAY --cache $C --output-dir $out $*" >> $file
  done
}
# fullset_cmds OUTDIR NAME CMDFILE [extra]: $SHARDS processes per arm (base-strict and g8k0-strict).
fullset_cmds() {
  local out=$1 name=$2 file=$3; shift 3
  : > $file
  for K in $(seq 0 $((SHARDS - 1))); do
    echo "$LOCKED $LOGS/$name.base.shard$K.log $FULL $BASE_ARM --output-dir $out --shard $K --num-shards $SHARDS $*" >> $file
    echo "$LOCKED $LOGS/$name.g8k0.shard$K.log $FULL $G8_ARM --output-dir $out --shard $K --num-shards $SHARDS $*" >> $file
  done
}
# fullset_state OUTDIR [LIMIT]: "base-strict=<lines> g8k0-strict=<lines> want=<lines per arm>" (complete lines only).
fullset_state() {
  cpu - $DATA $1 "$SETS" ${2:-0} <<'PYEOF'
import json, sys
from pathlib import Path
data, out, sets, limit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(), int(sys.argv[4])
want = 0
for s in sets:
    n = sum(1 for l in (data / 'dflash-cache' / f'{s}.jsonl').read_text().splitlines() if l.strip())
    want += min(n, limit) if limit else n
have = {}
for arm in ('base-strict', 'g8k0-strict'):
    idx = set()
    for s in sets:
        for f in sorted((out / arm).glob(f'{s}.shard*of*.jsonl')):
            b = f.read_bytes()
            idx |= {(s, json.loads(x)['index']) for x in b[:b.rfind(b'\n') + 1].split(b'\n')[:-1]}
    have[arm] = len(idx)
print(f"base-strict={have['base-strict']} g8k0-strict={have['g8k0-strict']} want={want}")
PYEOF
}
# rounds_table OUTDIR STEM: tokens per round per set of both arms and the ratio (CPU; no grading) -> $O/STEM.{md,json}.
rounds_table() {
  cpu - $1 $O/$2 "$SETS" <<'PYEOF'
import json, sys
from pathlib import Path
out, stem, sets = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split()
def recs(arm, s):
    r = {}
    for f in sorted((out / arm).glob(f'{s}.shard*of*.jsonl')):
        b = f.read_bytes()
        for x in b[:b.rfind(b'\n') + 1].split(b'\n')[:-1]:
            d = json.loads(x); r[d['index']] = d
    return r
rows, res = [], {}
for s in sets + ['all']:
    if s == 'all':
        a = {(t, i): v for t in sets for i, v in recs('base-strict', t).items()}
        g = {(t, i): v for t in sets for i, v in recs('g8k0-strict', t).items()}
    else:
        a, g = recs('base-strict', s), recs('g8k0-strict', s)
    both = sorted(set(a) & set(g), key=str)
    if not both:
        continue
    ta, ra = sum(a[k]['output_tokens'] for k in both), sum(a[k]['rounds'] for k in both)
    tg, rg = sum(g[k]['output_tokens'] for k in both), sum(g[k]['rounds'] for k in both)
    same = sum(a[k]['output_ids'] == g[k]['output_ids'] for k in both)
    ca, cg = sum(a[k]['completed'] for k in both), sum(g[k]['completed'] for k in both)
    res[s] = dict(prompts=len(both), base_tpr=ta / ra, g8k0_tpr=tg / rg, ratio=(tg / rg) / (ta / ra),
                  base_tokens=ta, g8k0_tokens=tg, base_rounds=ra, g8k0_rounds=rg, identical_outputs=same,
                  base_completed=ca, g8k0_completed=cg)
    rows.append(f"| {s} | {len(both)} | {ta / ra:.3f} | {tg / rg:.3f} | {(tg / rg) / (ta / ra):.3f} | {ra} -> {rg} | "
                f"{ta / len(both):.0f} -> {tg / len(both):.0f} | {same} | {ca} / {cg} |")
md = ['Tokens per round = output tokens / rounds, pooled over the prompts that both arms hold (no grading).', '',
      '| Set | Prompts | base tok/round | g8k0 tok/round | Ratio | Rounds base -> g8k0 | Mean tokens | Same output | Completed base / g8k0 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'] + rows
stem.with_suffix('.md').write_text('\n'.join(md) + '\n')
stem.with_suffix('.json').write_text(json.dumps(res, indent=2) + '\n')
a = res.get('all')
print(f"all: prompts {a['prompts']} tok/round base {a['base_tpr']:.3f} g8k0 {a['g8k0_tpr']:.3f} ratio {a['ratio']:.4f}" if a else 'no prompts')
PYEOF
}
# smoke_check: layout of the smoke outputs (CPU).
smoke_check() {
  cpu - $O $(sha256sum $ADAPTER/adapter_model.safetensors | cut -d' ' -f1) $LIMIT "$SETS" <<'PYEOF' >> $LOGS/smoke-layout.log 2>&1
import json, sys
from pathlib import Path
o, asha, limit, sets = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4].split()
br = o / 'block-replay-smoke'
ok, info = {}, {}
for cache, groups in (('cache-dflash-32', 5), ('cache-dev-x', 5)):
    for name in ('g8k0', 'zero-l3435'):
        f = br / f'{name}--{cache}.json'
        d = json.loads(f.read_text()) if f.is_file() else None
        ok[f'replay {name} {cache}'] = bool(d) and len(d['records']) == limit * groups and d['summary']['all']['blocks'] > 0 \
            and d['merged'] is True
        if d:
            s = d['summary']['all']
            info[f'{name}--{cache}'] = dict(blocks=s['blocks'], ratio=round(s['ratio'], 4), gained=s['blocks_gained'],
                                           lost=s['blocks_lost'], seconds=round(d['elapsed_seconds']))
fs = o / 'fullset-smoke'
for arm in ('base-strict', 'g8k0-strict'):
    m = json.loads((fs / arm / 'manifest.json').read_text())
    lines = {}
    for s in sets:
        for f in sorted((fs / arm).glob(f'{s}.shard*of*.jsonl')):
            for x in f.read_text().splitlines():
                r = json.loads(x)
                lines[(s, r['index'])] = r
    t = m.get('target_override')
    ok[f'fullset {arm} lines'] = len(lines) == limit * len(sets) and all(r['arm'] == arm and r['rule'] == 'strict'
                                                                         for r in lines.values())
    ok[f'fullset {arm} manifest'] = m['arms'][arm]['enabled'] is False and m['settings']['max_new_tokens'] == 2048 \
        and m['settings']['limit'] == limit and m.get('drafter_override') is None and (
            t is None if arm == 'base-strict' else t['sha256']['adapter_model.safetensors'] == asha)
    info[arm] = dict(lines=len(lines), tokens=sum(r['output_tokens'] for r in lines.values()),
                     rounds=sum(r['rounds'] for r in lines.values()),
                     seconds=round(sum(r['seconds'] for r in lines.values()), 1))
print(json.dumps(dict(ok=all(ok.values()), checks=ok, info=info)))
sys.exit(0 if all(ok.values()) else 1)
PYEOF
}

# ------------------------------------------------------------------------------------------------- 0. preflight
exec 9> $LOGS/chain.lock
if ! flock -n 9; then echo "[$(stamp)] another e8-g8k0 chain runs; stop" >> $LOG; exit 1; fi
T0=$SECONDS
say "chain start host=$(hostname) only=[$ONLY] job=$DF_JOB shards_per_arm=$SHARDS replay_hours=$REPLAY_HOURS \
fullset_hours=$FULLSET_HOURS"
[[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || stop 1 "SHARDS must be a positive integer (got '$SHARDS')"
if [ "$DF_JOB" = none ]; then
  say "preflight: no Slurm job (DF_JOB=none, local GPU host)"
else
  state=$($SQUEUE -h -j $DF_JOB -o %T 2>/dev/null)
  [ "$state" = RUNNING ] || stop 2 "slurm job $DF_JOB is not RUNNING (state '$state'); set DF_JOB"
fi
for F in $PY $LOCKED $O/SHA256SUMS $O/INPUTS.SHA256 $R/models/Qwen3-4B/config.json $R/models/Qwen3-4B-DFlash-b16/config.json \
         $ADAPTER/adapter_config.json $ADAPTER/adapter_model.safetensors $ZERO/adapter_config.json \
         $ZERO/adapter_model.safetensors $CACHES configs/vd-v1/strict.json scripts/block_replay.py scripts/vd_v1_fullset.py \
         tests/test_block_replay.py tests/test_vd_v1_fullset.py $DATA/dataset-manifest.json; do
  [ -e $F ] || stop 1 "input missing: $F"
done
for S in $SETS; do
  [ -s $DATA/dflash-cache/$S.jsonl ] && [ -s $DATA/dflash-cache/$S.revision ] || stop 1 "input missing: $DATA/dflash-cache/$S.*"
done
sha256sum --quiet -c $O/SHA256SUMS > $LOGS/sha256.log 2>&1 || stop 1 "pushed code differs from $O/SHA256SUMS (see $LOGS/sha256.log)"
(cd $R && sha256sum --quiet -c target-drift/$O/INPUTS.SHA256) >> $LOGS/sha256.log 2>&1 || \
  stop 1 "models or data differ from $O/INPUTS.SHA256 (see $LOGS/sha256.log)"
say "preflight: $(wc -l < $O/SHA256SUMS) code files and $(wc -l < $O/INPUTS.SHA256) model/data files have the expected sha256"
free_gb=$(df -BG --output=avail $R | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge $MIN_FREE_GB ] || stop 6 "free disk ${free_gb} GB < $MIN_FREE_GB GB"
cpu -m unittest tests.test_block_replay tests.test_vd_v1_fullset > $LOGS/unittest.log 2>&1 || \
  stop 1 "CPU unit tests failed (see $LOGS/unittest.log)"
say "preflight: unit tests $(grep -m1 '^Ran ' $LOGS/unittest.log) $(tail -1 $LOGS/unittest.log); free disk ${free_gb} GB"
: > $LOGS/dry-run.log
cpu $FULL $BASE_ARM --output-dir $O/fullset --dry-run >> $LOGS/dry-run.log 2>&1 || stop 1 "dry run (base) failed (see $LOGS/dry-run.log)"
cpu $FULL $G8_ARM --output-dir $O/fullset --dry-run >> $LOGS/dry-run.log 2>&1 || stop 1 "dry run (g8k0) failed (see $LOGS/dry-run.log)"
bad=$(grep -o 'found by input_hash: [^|]*' $LOGS/dry-run.log | awk -F'[ /]' '$4 != $5' | head -1)
[ $(grep -c 'found by input_hash: ' $LOGS/dry-run.log) -eq 8 ] && [ -z "$bad" ] || \
  stop 1 "dry run: input hashes do not match results/dflash-baseline-praj ($bad; see $LOGS/dry-run.log)"
say "preflight: dry runs OK (vendored decoder, cache revisions, input hashes): $(grep -m1 'plan:' $LOGS/dry-run.log | sed 's/^\[[^]]*\] //')"
if [ "$DF_JOB" = none ]; then
  gpu_mem=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>> $LOGS/preflight.log | head -1)
else
  gpu_mem=$(timeout 120 $SRUN --jobid=$DF_JOB --overlap --gres=gpu:96g:1 -N1 -n1 nvidia-smi --query-gpu=memory.used,memory.total \
            --format=csv,noheader,nounits < /dev/null 2>> $LOGS/preflight.log | head -1)
fi
if [[ "$gpu_mem" =~ ^[[:space:]]*([0-9]+),[[:space:]]*([0-9]+) ]]; then
  free_gib=$(( (${BASH_REMATCH[2]} - ${BASH_REMATCH[1]}) / 1024 ))
  need=$((2 * SHARDS * GIB_PER_PROC))
  say "preflight: GPU memory used ${BASH_REMATCH[1]} MiB of ${BASH_REMATCH[2]} MiB (free about $free_gib GiB, need $need GiB)"
  [ $free_gib -ge $need ] || stop 7 "free GPU memory $free_gib GiB < $need GiB for 2 x $SHARDS processes"
else
  say "preflight: WARNING: no GPU memory reading (nvidia-smi gave '$gpu_mem'); the chain goes on"
fi
say "preflight end ($(mins $T0))"

# ------------------------------------------------------------------------------------------------- 1. smoke
if want smoke; then
  if [ -s $LOGS/smoke-layout.log ] && smoke_check; then
    say "smoke: the smoke outputs exist and the layout is OK; skip"
  else
    say "smoke start"
    rm -rf $O/block-replay-smoke $O/fullset-smoke
    gpu_watch_start
    t=$SECONDS; g=$(gpu_lines)
    replay_cmds $O/block-replay-smoke $LOGS/cmds-smoke-replay.txt --limit $LIMIT
    run_group smoke-replay 30m $LOGS/cmds-smoke-replay.txt || stop 5 "smoke block replay failed (see $LOGS/block-replay-smoke.*.log)"
    say "smoke replay end ($(mins $t)); GPU memory peak (whole GPU) $(gpu_peak $g) MiB"
    cpu scripts/block_replay.py --summarize $O/block-replay-smoke --summary-output $O/block-replay-smoke/summary.md \
      > $LOGS/smoke-summary.log 2>&1 || stop 5 "smoke block replay summary failed (see $LOGS/smoke-summary.log)"
    [ $(grep -c '^| g8k0 \|^| zero-l3435 ' $O/block-replay-smoke/summary.md) -eq 24 ] || \
      stop 5 "smoke summary table does not have 24 rows (2 adapters x 2 caches x 6 groups)"
    t=$SECONDS; g=$(gpu_lines)
    fullset_cmds $O/fullset-smoke smoke-fullset $LOGS/cmds-smoke-fullset.txt --limit $LIMIT
    run_group smoke-fullset 40m $LOGS/cmds-smoke-fullset.txt || stop 5 "smoke full set failed (see $LOGS/smoke-fullset.*.log)"
    say "smoke fullset end ($(mins $t)); GPU memory peak (whole GPU) $(gpu_peak $g) MiB; \
$(grep -h 'peak allocated' $LOGS/smoke-fullset.*.log | sed 's/.*peak allocated/peak/' | tr '\n' ' ')"
    rounds_table $O/fullset-smoke praj-rounds-smoke >> $LOGS/smoke-rounds.log 2>&1 || stop 5 "smoke rounds table failed"
    smoke_check || stop 5 "smoke layout check failed ($LOGS/smoke-layout.log)"
    say "smoke end: OK $(tail -1 $LOGS/smoke-layout.log) | $(tail -1 $LOGS/smoke-rounds.log)"
  fi
fi

# ------------------------------------------------------------------------------------------------- 2. replay
if want replay; then
  n=$(ls $O/block-replay/{g8k0,zero-l3435}--cache-{dflash-32,dev-x}.json 2>/dev/null | wc -l)
  if [ "$n" -eq 4 ]; then
    say "replay: the 4 outputs exist; skip"
  else
    say "replay start ($n of 4 outputs exist)"
    gpu_watch_start
    t=$SECONDS; g=$(gpu_lines)
    replay_cmds $O/block-replay $LOGS/cmds-replay.txt --skip-existing
    run_group replay ${REPLAY_HOURS}h $LOGS/cmds-replay.txt
    s=$?
    n=$(ls $O/block-replay/{g8k0,zero-l3435}--cache-{dflash-32,dev-x}.json 2>/dev/null | wc -l)
    [[ $s -eq 0 && $n -eq 4 ]] || stop 3 "block replay is not complete (exit $s, $n of 4 outputs; see \
$LOGS/block-replay.*.log). Launch the chain again: it resumes."
    say "replay end ($(mins $t)); GPU memory peak (whole GPU) $(gpu_peak $g) MiB"
  fi
  cpu scripts/block_replay.py --summarize $O/block-replay --summary-output $O/block-replay/summary.md \
    > $LOGS/replay-summary.log 2>&1 || stop 1 "block replay summary failed (see $LOGS/replay-summary.log)"
  say "replay summary: $O/block-replay/summary.md | $(grep '| all |' $O/block-replay/summary.md | cut -d'|' -f2,3,7 | tr -s ' ' | tr '\n' ';')"
fi

# ------------------------------------------------------------------------------------------------- 3. fullset
if want fullset; then
  st=$(fullset_state $O/fullset) || stop 1 "state check failed"
  want_n=${st#*want=}
  if [ "$st" = "base-strict=$want_n g8k0-strict=$want_n want=$want_n" ]; then
    say "fullset: all $want_n prompts of both arms have a line; skip"
  else
    say "fullset start ($st)"
    gpu_watch_start
    t=$SECONDS; g=$(gpu_lines)
    fullset_cmds $O/fullset fullset $LOGS/cmds-fullset.txt
    run_group fullset ${FULLSET_HOURS}h $LOGS/cmds-fullset.txt
    s=$?
    st=$(fullset_state $O/fullset)
    [[ $s -eq 0 && "$st" = "base-strict=$want_n g8k0-strict=$want_n want=$want_n" ]] || stop 3 "full set is not \
complete (group exit $s, $st; see $LOGS/fullset.*.log). Launch the chain again: it resumes."
    say "fullset end ($(mins $t)): $st; GPU memory peak (whole GPU) $(gpu_peak $g) MiB; \
$(grep -h 'peak allocated' $LOGS/fullset.*.log | sed 's/.*peak allocated/peak/' | tr '\n' ' ')"
  fi
fi
gpu_watch_stop

# ------------------------------------------------------------------------------------------------- 4. rounds
if want rounds; then
  rounds_table $O/fullset praj-rounds >> $LOGS/rounds.log 2>&1 || stop 1 "rounds table failed (see $LOGS/rounds.log)"
  say "rounds: $O/praj-rounds.md | $(tail -1 $LOGS/rounds.log)"
fi

[ "$ONLY" = "smoke replay fullset rounds" ] && echo "$(stamp)" > $O/CHAIN-DONE
say "chain end failed=0 ($(mins $T0))"
exit 0
