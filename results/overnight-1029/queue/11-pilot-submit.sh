# TIMEOUT_MIN=15
# Pilot: math grades on praj; code outputs to $O/to-grade/pilot-code.jsonl for the local bridge.
source "$O/ov_t_lib.sh"
ls "$D"/pilot/samples.*.jsonl > /dev/null 2>&1 || skip "no pilot samples"
cpu scripts/ov_t_data.py submit --root "$D/pilot" --o "$O"
