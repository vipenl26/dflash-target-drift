# TIMEOUT_MIN=20
# Smoke: draftability replay of the target's own strict outputs (64 per set of results/vd-v1-fullset/strict)
# against the real decoder's rounds. Tolerance: pooled tokens per round within 1 %.
source "$O/ov_t_lib.sh"
gpu scripts/ov_t_draftability.py --check-fullset --per-set 64 --output "$O/decisions/draftability-check.json"
