# TIMEOUT_MIN=20
# Math grades of T3-sel-full (and of the reference) on praj; code outputs to $O/to-grade/fullset-T3-sel-full.jsonl.
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_fullset_summary.py submit --arm T3-sel-full --arm-dir "$O/fullset/T3-sel-full" $(ref_args) --o "$O"
