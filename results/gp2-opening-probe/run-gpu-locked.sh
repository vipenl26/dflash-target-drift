#!/bin/bash
# usage: run-gpu-locked.sh <logfile> <script.py> [args...]
# gp2-opening-probe: one GPU process inside the Slurm job $DF_JOB, under the overnight GPU lock.
# This file is a copy of results/dflash10-rollouts/run-gpu-locked.sh (the friday version of 2026-11-15). The copy on
# praj of that file is older (it has no DF_SRUN=none branch), and this chain does not change files of another chain.
# The lock is the same file as in run703-locked.sh and in the dflash10 wrapper, so the wrappers never overlap on the GPU.
# With OV_GPU_LOCK_HELD=1 (set only inside a gpu_group of the chain, which holds the lock) the lock is not taken again.
# The Slurm job (salloc -p rk --gres=gpu:96g:1 -c 48 --mem=300G --no-shell) is 1526 on 2026-11-17. Set DF_JOB when the
# job id changes. DR_R, DR_PY and DF_SRUN exist only for the local stub test of the chain.
R=${DR_R:-/data/group_ravi/users/pratyush.jena/misc/flowday}
PY=${DR_PY:-/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python}
JOB=${DF_JOB:-1526}
SRUN=${DF_SRUN:-srun}
LOCK=$R/target-drift/results/overnight-1029/gpu.lock
LOG=$1; shift
cd $R/target-drift || exit 1
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    TD_SKIP_CODE_TESTS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# DF_SRUN=none: a host without Slurm. The process starts directly on the local GPU.
if [ "$SRUN" = none ]; then CMD=("$PY" "$@"); else CMD=($SRUN --jobid=$JOB --overlap --gres=gpu:96g:1 -N1 -n1 $PY "$@"); fi
mkdir -p "$(dirname "$LOCK")"
if [ "${OV_GPU_LOCK_HELD:-0}" = 1 ]; then
    exec "${CMD[@]}" >> $LOG 2>&1
fi
exec flock "$LOCK" "${CMD[@]}" >> $LOG 2>&1
