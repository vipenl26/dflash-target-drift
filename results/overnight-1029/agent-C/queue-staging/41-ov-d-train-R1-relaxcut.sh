#!/bin/bash
# TIMEOUT_MIN=100
# Overnight 2026-10-29, Q3 (agent C): train R1-relaxcut = the drafter-auf recipe (co-align-v1 stage-1 data,
# seed 17, LR 1e-4, 6,280 steps, LoRA r64 on all projections + fc, from the pinned drafter) with the relaxed AUF
# cut: supervision stops at the first mismatch that delta-4-k1-m2-ledger cannot admit (gap > 4 nats, third
# mismatch in the block, or no verified token after it; no ledger). Labels stay the target tokens.
# Expected: about 30 min on the GPU (drafter-auf: 28 min). Exit 0 OK, 3 SKIP, other FAIL.
NAME=R1-relaxcut
SETW=0
source scripts/ov_d_train_step.sh
