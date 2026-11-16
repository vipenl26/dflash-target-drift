#!/bin/bash
# drafter-rollouts-v1: copy the step-B results and logs from praj to this machine (results only; nothing goes to praj).
# A pull during a run can catch a half-written last line; the readers drop a truncated last line.
# Then, here (CPU; code is graded in the bwrap sandbox, never on praj): see the commands at the end.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
L=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
AUF_SHA=ff7ca83407ff3a7d16ba12b22cbe7456125da27ddd2d95f117bd1be059001495
cd $L
mkdir -p results/drafter-rollouts-v1/praj-logs results/drafter-rollouts-v1/data-manifests
for D in drafter-rollouts-v1-smoke drafter-rollouts-v1-fullset drafter-rollouts-v1-mtbench; do
  if ssh praj "test -d $R/target-drift/results/$D"; then
    mkdir -p results/$D
    rsync -a --exclude '.*.tmp' praj:$R/target-drift/results/$D/ results/$D/
  else
    echo "no results/$D on praj yet"
  fi
done
# Decisions, training logs and in-training evaluations (not the chain or the README of this folder).
rsync -a --exclude '*.sh' --exclude 'README.md' praj:$R/target-drift/results/drafter-rollouts-v1/ results/drafter-rollouts-v1/
rsync -a "praj:$R/logs/dr-v1/" results/drafter-rollouts-v1/praj-logs/
for RUN in dr-v1-sample dr-v1-delta4 dr-v1-free; do
  if ssh praj "test -f $R/data/target-drift/$RUN/manifest.json"; then
    rsync -a praj:$R/data/target-drift/$RUN/manifest.json results/drafter-rollouts-v1/data-manifests/$RUN.json
  else
    echo "no manifest of $RUN yet"
  fi
done
# The control: when the chain reused the overnight drafter-auf delta-4 full set, copy it next to the new arms, so that
# one --run-dir holds every arm for the grader. Check it again here.
choice=$(cat results/drafter-rollouts-v1/decisions/control-choice.txt 2>/dev/null || true)
if [[ "$choice" == reuse* ]]; then
  mkdir -p results/drafter-rollouts-v1-fullset/auf-delta4
  rsync -a praj:$R/target-drift/results/overnight-1029/fullset/auf-delta4/ results/drafter-rollouts-v1-fullset/auf-delta4/
  CUDA_VISIBLE_DEVICES= $PY scripts/dr_v1_summary.py control --dir results/drafter-rollouts-v1-fullset/auf-delta4 \
      --drafter-sha256 $AUF_SHA || echo "WARNING: the copied control does not pass the control check"
fi
echo "control: ${choice:-no decision yet}"
echo "pulled $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
cat <<'EOF'
Next (local, CPU only; about 20-40 min, code in bwrap):
  CUDA_VISIBLE_DEVICES= /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_fullset_grade.py \
      --run-dir results/drafter-rollouts-v1-fullset --base-run-dir results/vd-v1-fullset --base-arms strict \
      --strict strict --rules auf-delta4 D2-sampled-delta4 D3-drafterled-delta4 D4-free-delta4 R3-relaxcut-delta4 \
      --reference auf-delta4 --allow-partial --skip-consistency \
      --output-dir results/drafter-rollouts-v1 --output-name fullset-correctness
  CUDA_VISIBLE_DEVICES= /home/vipen/.conda/envs/viplol/bin/python scripts/dr_v1_summary.py summary \
      --arm D2-sampled=results/drafter-rollouts-v1-fullset/D2-sampled-delta4 \
      --arm D3-drafterled=results/drafter-rollouts-v1-fullset/D3-drafterled-delta4 \
      --arm D4-free=results/drafter-rollouts-v1-fullset/D4-free-delta4 \
      --arm R3-relaxcut=results/drafter-rollouts-v1-fullset/R3-relaxcut-delta4 \
      --control auf-delta4=results/drafter-rollouts-v1-fullset/auf-delta4 --strict strict=results/vd-v1-fullset/strict \
      --grades-dir results/drafter-rollouts-v1/fullset-correctness --mtbench-dir results/drafter-rollouts-v1-mtbench \
      --md results/drafter-rollouts-v1/summary.md --json results/drafter-rollouts-v1/summary.json
EOF
