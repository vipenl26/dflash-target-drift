#!/bin/bash
# drafter-rollouts-v1: copy the code of step B to praj (code and configs only; never results, models or data).
# The pattern of results/vd-v1/sync-to-praj.sh. Everything goes into $R/target-drift on praj.
#   DRY=1 bash results/drafter-rollouts-v1/push-to-praj.sh   -> lists the files that would change (checksums); copies nothing
#   bash results/drafter-rollouts-v1/push-to-praj.sh         -> copies
# The local files are the source of truth. The chain needs scripts/train_drafter.py with --labels (written by
# another agent on 2026-11-12); its preflight stops when the option is missing.
# Data: the chain reads $R/data/target-drift/co-align-v1/{prompts,rollouts}.jsonl, which are on praj since
# co-align-v1 (the rollouts exist only there). Nothing of the data root is pushed.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift
cd /home/vipen/Documents/viplol/target-drift
OPT="-a -i --checksum"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
# The chain scripts and their local imports (the import closure of dr_v1_collect, dr_v1_summary, train_drafter,
# run_dflash_baseline, compare_acceptance and vd_v1_fullset).
rsync $OPT \
    scripts/dr_v1_collect.py scripts/dr_v1_summary.py scripts/train_drafter.py \
    scripts/admission.py scripts/vd_v1_fullset.py scripts/ov_t_sampler.py scripts/levers.py scripts/levers_train.py \
    scripts/speculation.py scripts/mdpd_checks.py scripts/common.py scripts/workspace_paths.py \
    scripts/vd_v1_fullset_grade.py scripts/vd_v1_correctness.py scripts/answer_grading.py scripts/code_grading.py \
    scripts/vd_v1_admission_position.py scripts/run_dflash_baseline.py scripts/compare_acceptance.py \
    praj:$R/scripts/
# Tests that the chain preflight runs on the login node (CPU), and their fixtures.
rsync $OPT tests/test_dr_v1_collect.py tests/test_dr_v1_summary.py tests/test_levers.py tests/test_ov_t_sampler.py \
    praj:$R/tests/
rsync $OPT configs/vd-v1/delta-4-k1-m2-ledger.json configs/vd-v1/strict.json praj:$R/configs/vd-v1/
rsync $OPT configs/co-align-v1.json praj:$R/configs/
[ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $R/results/drafter-rollouts-v1"
rsync $OPT results/drafter-rollouts-v1/chain-praj.sh results/drafter-rollouts-v1/README.md praj:$R/results/drafter-rollouts-v1/
echo "pushed $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
