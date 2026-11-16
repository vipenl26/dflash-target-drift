#!/bin/bash
# TIMEOUT_MIN=100
# Overnight 2026-10-29, Q3 (agent C): train R2-relaxset = R1-relaxcut plus the set loss at the admitted
# mismatches inside the kept prefix: -log of the drafter's total probability over the tokens within 4 nats of
# the target top-1, weight 1.0 (same denominator as the CE).
# Expected: about 30 min on the GPU. Exit 0 OK, 3 SKIP, other FAIL.
NAME=R2-relaxset
SETW=1.0
source scripts/ov_d_train_step.sh
