#!/bin/bash
# gp2-opening-probe: copy the code and the built prompts to praj (never results, models or raw data).
# The pattern of results/dflash10-rollouts/push-to-praj.sh. Code goes into $R/target-drift, the prompts into
# $R/data/target-drift/gp2-opening-probe.
#   DRY=1 bash results/gp2-opening-probe/push-to-praj.sh   -> lists the files that would change (checksums); copies nothing
#   bash results/gp2-opening-probe/push-to-praj.sh         -> copies, then checks the sha256 of each copied file on praj
# The local files are the source of truth. The prompts are built here (scripts/gp2_opening_probe.py --build, CPU).
# The script writes results/gp2-opening-probe/SHA256SUMS (sha256 of each code file of the list below). The chain
# preflight on praj checks the code against it.
# Safety: when praj already has openings of this run and its prompts differ from the local ones, the script stops
# (new prompts under old openings would mix two prompt sets). FORCE=1 skips this check.
# GP2_DEST=<local folder> copies into that folder instead of praj (only for the local stub test of the chain).
set -e
R=${GP2_DEST:-/data/group_ravi/users/pratyush.jena/misc/flowday}
if [ -n "${GP2_DEST:-}" ]; then PRE=""; remote() { bash -c "$*"; }; else PRE="praj:"; remote() { ssh praj "$*"; }; fi
T=$R/target-drift
D=$R/data/target-drift
RUN=gp2-opening-probe
LOCAL_DATA=/home/vipen/Documents/viplol/data/target-drift
cd /home/vipen/Documents/viplol/target-drift
OPT="-a -i --checksum"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
# The probe and its local imports (gp2_opening_probe -> common, workspace_paths, admission, vd_v1_fullset,
# dr_v1_collect, answer_grading), and the imports of the two test files that the chain preflight runs
# (test_dr_v1_collect -> levers_train -> levers, mdpd_checks, speculation; test_levers; test_ov_t_sampler -> ov_t_sampler).
SCRIPTS="scripts/gp2_opening_probe.py scripts/dr_v1_collect.py scripts/admission.py scripts/vd_v1_fullset.py
  scripts/answer_grading.py scripts/common.py scripts/workspace_paths.py scripts/levers.py scripts/levers_train.py
  scripts/speculation.py scripts/mdpd_checks.py scripts/ov_t_sampler.py"
TESTS="tests/test_gp2_opening_probe.py tests/test_dr_v1_collect.py tests/test_levers.py tests/test_ov_t_sampler.py"
RULES="configs/vd-v1/strict.json configs/vd-v1/delta-4-k1-m2-ledger.json"
CONFIGS="configs/dflash-source.json configs/model-sources.json"
CHAIN="results/$RUN/chain-praj.sh results/$RUN/run-gpu-locked.sh results/$RUN/README.md"
sha256sum $SCRIPTS $TESTS $RULES $CONFIGS results/$RUN/chain-praj.sh results/$RUN/run-gpu-locked.sh > results/$RUN/SHA256SUMS
[ "${DRY:-0}" = 1 ] || remote "mkdir -p $T/scripts $T/tests $T/configs/vd-v1 $T/results/$RUN $D/$RUN"
rsync $OPT $SCRIPTS $PRE$T/scripts/
rsync $OPT $TESTS $PRE$T/tests/
rsync $OPT $RULES $PRE$T/configs/vd-v1/
rsync $OPT $CONFIGS $PRE$T/configs/
rsync $OPT $CHAIN results/$RUN/SHA256SUMS $PRE$T/results/$RUN/
# The prompts (about 1.5 MB), when they are built here.
if [ -s $LOCAL_DATA/$RUN/manifest.json ]; then
  local_sha=$(sha256sum $LOCAL_DATA/$RUN/prompts.jsonl | cut -d' ' -f1)
  remote_sha=$(remote "test -f $D/$RUN/prompts.jsonl && sha256sum $D/$RUN/prompts.jsonl | cut -d' ' -f1" || true)
  if [ -n "$remote_sha" ] && [ "$remote_sha" != "$local_sha" ] && remote "test -f $D/$RUN/openings.jsonl" \
     && [ "${FORCE:-0}" != 1 ]; then
    echo "STOP: praj has openings of $RUN and other prompts (remote $remote_sha, local $local_sha)"
    exit 1
  fi
  rsync $OPT $LOCAL_DATA/$RUN/prompts.jsonl $LOCAL_DATA/$RUN/manifest.json $PRE$D/$RUN/
else
  echo "no local $LOCAL_DATA/$RUN (build it first: scripts/gp2_opening_probe.py --build); prompts not pushed"
  exit 1
fi
if [ "${DRY:-0}" != 1 ]; then
  # Check the copies (read only on praj).
  remote "cd $T && sha256sum --quiet -c results/$RUN/SHA256SUMS" && echo "code: $(wc -l < results/$RUN/SHA256SUMS) files match SHA256SUMS on the destination"
  for F in prompts.jsonl manifest.json; do
    a=$(sha256sum $LOCAL_DATA/$RUN/$F | cut -d' ' -f1)
    b=$(remote "sha256sum $D/$RUN/$F | cut -d' ' -f1")
    [ "$a" = "$b" ] || { echo "STOP: $F differs on the destination ($b, local $a)"; exit 1; }
    echo "data: $F $a matches"
  done
fi
echo "pushed $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
