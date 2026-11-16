# TIMEOUT_MIN=120
# Full sets (GSM8K, MATH-500, HumanEval, MBPP: 2240 prompts, cap 2048), strict decoding, pinned drafter,
# target arm T2-rand-lora -> $O/fullset/T2-rand-lora (3 shards at the same time under one GPU lock).
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
[ -f "$M/T2-rand-lora/training-record.json" ] && [ -f "$M/T2-rand-lora/adapter_model.safetensors" ] || skip "model $M/T2-rand-lora is not complete"
gpu_shards 3 scripts/vd_v1_fullset.py --arms strict --arm-labels T2-rand-lora --target-adapter $M/T2-rand-lora --output-dir "$O/fullset"
