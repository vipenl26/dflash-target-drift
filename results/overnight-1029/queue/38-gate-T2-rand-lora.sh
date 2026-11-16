# TIMEOUT_MIN=75
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_fullset_summary.py collect --arm T2-rand-lora --arm-dir "$O/fullset/T2-rand-lora" $(ref_args) \
    --o "$O" --wait-min 60
