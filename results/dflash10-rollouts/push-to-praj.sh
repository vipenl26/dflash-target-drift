#!/bin/bash
# dflash10-rollouts: copy the code and the built dflash10-v1 source run to praj (never results, models or the raw data).
# The pattern of results/drafter-rollouts-v1/push-to-praj.sh. Code goes into $R/target-drift, data into
# $R/data/target-drift/dflash10-v1.
#   DRY=1 bash results/dflash10-rollouts/push-to-praj.sh   -> lists the files that would change (checksums); copies nothing
#   bash results/dflash10-rollouts/push-to-praj.sh         -> copies
# The local files are the source of truth. The source run is built here (scripts/dflash10_prompts.py, CPU); praj
# does not need the raw Nemotron/CodeAlpaca files for the chain.
# Safety: when praj already has collect shards of dflash10-delta4 and its dflash10-v1 prompts differ from the local
# ones, the script stops (new prompts under old shards would mix two prompt sets). FORCE=1 skips this check.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
T=$R/target-drift
D=$R/data/target-drift
LOCAL_DATA=/home/vipen/Documents/viplol/data/target-drift
cd /home/vipen/Documents/viplol/target-drift
OPT="-a -i --checksum"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
# The collector, the builder and their local imports (dr_v1_collect -> admission, vd_v1_fullset, levers, common; the
# chain's layout check -> levers_train -> mdpd_checks, speculation).
rsync $OPT \
    scripts/dr_v1_collect.py scripts/dflash10_prompts.py scripts/admission.py scripts/vd_v1_fullset.py \
    scripts/levers.py scripts/levers_train.py scripts/speculation.py scripts/mdpd_checks.py scripts/common.py \
    scripts/workspace_paths.py scripts/ov_t_sampler.py \
    praj:$T/scripts/
# Tests that the chain preflight runs on the login node (CPU).
rsync $OPT tests/test_dr_v1_collect.py tests/test_dflash10_prompts.py tests/test_levers.py praj:$T/tests/
rsync $OPT configs/vd-v1/delta-4-k1-m2-ledger.json praj:$T/configs/vd-v1/
[ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $T/results/dflash10-rollouts"
rsync $OPT results/dflash10-rollouts/chain-praj.sh results/dflash10-rollouts/run-gpu-locked.sh \
    results/dflash10-rollouts/README.md praj:$T/results/dflash10-rollouts/
# The source run (about 0.3 GB), when it is built here.
if [ -s $LOCAL_DATA/dflash10-v1/manifest.json ]; then
  local_sha=$(sha256sum $LOCAL_DATA/dflash10-v1/prompts.jsonl | cut -d' ' -f1)
  remote_sha=$(ssh praj "test -f $D/dflash10-v1/prompts.jsonl && sha256sum $D/dflash10-v1/prompts.jsonl | cut -d' ' -f1" || true)
  if [ -n "$remote_sha" ] && [ "$remote_sha" != "$local_sha" ] && ssh praj "test -d $D/dflash10-delta4/shards" \
     && [ "${FORCE:-0}" != 1 ]; then
    echo "STOP: praj has dflash10-delta4 shards and other dflash10-v1 prompts (remote $remote_sha, local $local_sha)"
    exit 1
  fi
  [ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $D/dflash10-v1"
  rsync $OPT $LOCAL_DATA/dflash10-v1/prompts.jsonl $LOCAL_DATA/dflash10-v1/rollouts.jsonl \
      $LOCAL_DATA/dflash10-v1/manifest.json praj:$D/dflash10-v1/
else
  echo "no local $LOCAL_DATA/dflash10-v1 (build it first with scripts/dflash10_prompts.py); data not pushed"
fi
echo "pushed $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
