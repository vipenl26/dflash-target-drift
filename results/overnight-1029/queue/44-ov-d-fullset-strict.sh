#!/bin/bash
# TIMEOUT_MIN=240
# Overnight 2026-10-29, Q3 (agent C): full sets under strict verification for drafter-auf, R1-relaxcut and
# R2-relaxset: arm folders auf-strict (reused when complete, for example from the refit line), R1-relaxcut-strict,
# R2-relaxset-strict. 2 shards per new arm (an existing folder keeps its shard count), all at the same time
# under one GPU lock. Expected: 50 to 100 min on the GPU (less when auf-strict exists).
# Exit 0 OK, 3 SKIP (a drafter is missing), other FAIL.
source scripts/ov_d_lib.sh
[ -e $R/run703-locked.sh ] || { echo "SKIP: missing $R/run703-locked.sh"; exit 3; }
R1=$(drafter_dir R1-relaxcut); R2=$(drafter_dir R2-relaxset)
missing=""
[ -f $R1/model.safetensors ] || missing="$missing R1-relaxcut"
[ -f $R2/model.safetensors ] || missing="$missing R2-relaxset"
if [ ! -f $R1/model.safetensors ] && [ ! -f $R2/model.safetensors ]; then
    echo "SKIP: no trained drafter ($missing)"; exit 3
fi
fullset_group strict 2 auf-strict=$AUF R1-relaxcut-strict=$R1 R2-relaxset-strict=$R2
rc=$?
[ $rc -eq 0 ] || { say "FAIL: an arm folder is incomplete after the retry"; exit 1; }
[ -z "$missing" ] || { echo "SKIP: drafter missing:$missing (the other arms ran)"; exit 3; }
say "OK: strict full sets complete"
exit 0
