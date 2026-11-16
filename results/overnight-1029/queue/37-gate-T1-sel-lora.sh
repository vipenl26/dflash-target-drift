# TIMEOUT_MIN=75
# Gate G-T for T1 (S1-S3) and the attribution S4 against T2 -> decisions/G-T-T1-sel-lora.json.
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_fullset_summary.py collect --arm T1-sel-lora --arm-dir "$O/fullset/T1-sel-lora" $(ref_args) \
    --compare-arm T2-rand-lora --compare-dir "$O/fullset/T2-rand-lora" --o "$O" --wait-min 60
