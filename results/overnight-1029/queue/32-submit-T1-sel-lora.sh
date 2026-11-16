# TIMEOUT_MIN=20
# Math grades of T1-sel-lora (and of the reference) on praj; code outputs to $O/to-grade/fullset-T1-sel-lora.jsonl.
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_fullset_summary.py submit --arm T1-sel-lora --arm-dir "$O/fullset/T1-sel-lora" $(ref_args) --o "$O"
