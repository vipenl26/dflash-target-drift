# TIMEOUT_MIN=75
# Pilot: wait at most 60 min for $O/graded/pilot-code.jsonl, then merge the grades.
source "$O/ov_t_lib.sh"
[ -s "$D/pilot/grades-math.jsonl" ] || skip "no pilot math grades"
cpu scripts/ov_t_data.py collect --root "$D/pilot" --o "$O" --wait-min 60
