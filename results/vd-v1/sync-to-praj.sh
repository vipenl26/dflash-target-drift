#!/bin/bash
# Copy the vd-v1 code to praj (code only; never results, models or data).
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift
cd /home/vipen/Documents/viplol/target-drift
rsync -av --exclude __pycache__ --exclude .pytest_cache \
    scripts/admission.py scripts/d0_omega.py scripts/run_dflash_baseline.py scripts/compare_acceptance.py \
    scripts/vd_v1_fullset.py scripts/vd_v1_speed.py scripts/vd_v1_speed_report.py \
    praj:$R/scripts/
rsync -av tests/test_admission.py tests/test_levers.py tests/test_vd_v1_fullset.py tests/test_vd_v1_speed.py praj:$R/tests/
rsync -av configs/vd-v1/ praj:$R/configs/vd-v1/
rsync -av results/vd-v1/chain-d0-online-praj.sh results/vd-v1/chain-fullset-praj.sh results/vd-v1/chain-speed-praj.sh \
    praj:$R/results/vd-v1/
# vd-v1 D1 (branch labels): scripts, tests and the chain.
rsync -av scripts/vd_v1_d1_labels.py scripts/vd_v1_d1_prompts.py praj:$R/scripts/
rsync -av tests/test_vd_v1_d1_labels.py praj:$R/tests/
rsync -av results/vd-v1/chain-d1-praj.sh praj:$R/results/vd-v1/
# One exception to "code only": the D1 prompt file is the input of the labeller. On praj the project data is
# $R/../data/target-drift (the default workspace: storage = the parent of the code directory, the same root as
# the models in $R/../models). chain-d1-praj.sh reads the file from there with --prompts.
D=/data/group_ravi/users/pratyush.jena/misc/flowdrift/data/target-drift/vd-v1-d1
ssh praj "mkdir -p $D"
rsync -av /home/vipen/Documents/viplol/data/target-drift/vd-v1-d1/prompts.jsonl \
    /home/vipen/Documents/viplol/data/target-drift/vd-v1-d1/manifest.json praj:$D/
# vd-v1 D3 (judge arms online): the changed scripts (admission.py, vd_v1_fullset.py, vd_v1_speed.py and
# vd_v1_speed_report.py are in the first rsync above), the parity script, the tests and the chain. configs/vd-v1/
# (the rsync above) carries judge-A_v/B_v (.json, .spec.json, .npz) and omega-rank-k1-m2-ledger (.json, .spec.json).
rsync -av scripts/vd_v1_d3_parity.py praj:$R/scripts/
rsync -av tests/test_vd_v1_d3.py praj:$R/tests/
rsync -av results/vd-v1/chain-d3-praj.sh praj:$R/results/vd-v1/
