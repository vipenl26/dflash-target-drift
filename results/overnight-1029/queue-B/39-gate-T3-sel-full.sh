# TIMEOUT_MIN=75
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_fullset_summary.py collect --arm T3-sel-full --arm-dir "$O/fullset/T3-sel-full" $(ref_args) \
    --o "$O" --wait-min 60
