#!/bin/bash
# TIMEOUT_MIN=240
# Overnight 2026-10-29, Q3 (agent C): full sets (GSM8K, MATH-500, HumanEval, MBPP; 2240 prompts; cap 2048)
# under delta-4-k1-m2-ledger for drafter-auf, R1-relaxcut and R2-relaxset: arm folders auf-delta4,
# R1-relaxcut-delta4, R2-relaxset-delta4 (a complete folder is reused). 2 shards per arm, all arms at the same
# time under one GPU lock (6 processes, about 10 GiB each). Before that: support statistics of the trained
# drafters on 256 training sequences (under 1 min). After: to-grade/<arm>.jsonl for the code bridge.
# Expected: 60 to 110 min on the GPU. Exit 0 OK, 3 SKIP (a drafter is missing), other FAIL.
source scripts/ov_d_lib.sh
[ -e $R/run703-locked.sh ] || { echo "SKIP: missing $R/run703-locked.sh"; exit 3; }
R1=$(drafter_dir R1-relaxcut); R2=$(drafter_dir R2-relaxset)
missing=""
[ -f $R1/model.safetensors ] || missing="$missing R1-relaxcut"
[ -f $R2/model.safetensors ] || missing="$missing R2-relaxset"
if [ ! -f $R1/model.safetensors ] && [ ! -f $R2/model.safetensors ]; then
    echo "SKIP: no trained drafter ($missing)"; exit 3
fi
specs="--drafter pinned --drafter auf=$AUF"
[ -f $R1/model.safetensors ] && specs="$specs --drafter R1-relaxcut=$R1"
[ -f $R2/model.safetensors ] && specs="$specs --drafter R2-relaxset=$R2"
mkdir -p $BASE/agent-C
if [ ! -f $BASE/agent-C/support-stats-trained.json ]; then
    say "support statistics: $specs"
    $R/run703-locked.sh $LOGS/ov_d-support-stats-trained.log scripts/ov_d_support_stats.py $specs --sequences 256 \
        --output $BASE/agent-C/support-stats-trained.json || say "support statistics failed (not a gate input)"
    grep '^{' $LOGS/ov_d-support-stats-trained.log | tail -4
fi
fullset_group $DELTA4 2 auf-delta4=$AUF R1-relaxcut-delta4=$R1 R2-relaxset-delta4=$R2
rc=$?
for label in auf-delta4 R1-relaxcut-delta4 R2-relaxset-delta4; do
    if is_complete $label > /dev/null; then
        [ -f $TOGRADE/$label.jsonl ] || lpy scripts/ov_d_tools.py to-grade $BASE/fullset/$label $TOGRADE/$label.jsonl
    fi
done
[ $rc -eq 0 ] || { say "FAIL: an arm folder is incomplete after the retry"; exit 1; }
[ -z "$missing" ] || { echo "SKIP: drafter missing:$missing (the other arms ran)"; exit 3; }
say "OK: delta-4 full sets complete"
exit 0
