# TIMEOUT_MIN=120
# Fresh strict reference (original target, pinned drafter) into $O/fullset/orig-strict, ONLY if the identity
# smoke (step 00) failed. Else the existing praj strict full set is the reference.
source "$O/ov_t_lib.sh"
identity_pass && skip "identity smoke passed: the reference is results/vd-v1-fullset/strict"
gp_go || skip "G-P is not GO: no target arm to compare"
gpu_shards 3 scripts/vd_v1_fullset.py --arms strict --arm-labels orig-strict --output-dir "$O/fullset"
