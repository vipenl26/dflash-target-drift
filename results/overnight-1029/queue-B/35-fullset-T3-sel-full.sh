# TIMEOUT_MIN=120
# Full sets (GSM8K, MATH-500, HumanEval, MBPP: 2240 prompts, cap 2048), strict decoding, pinned drafter,
# target arm T3-sel-full -> $O/fullset/T3-sel-full (3 shards at the same time under one GPU lock).
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
[ -f "$M/T3-sel-full/training-record.json" ] && [ -f "$M/T3-sel-full/config.json" ] || skip "model $M/T3-sel-full is not complete"
gpu_shards 3 scripts/vd_v1_fullset.py --arms strict --arm-labels T3-sel-full --target-checkpoint $M/T3-sel-full --output-dir "$O/fullset"
