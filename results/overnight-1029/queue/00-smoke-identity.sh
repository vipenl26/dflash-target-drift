# TIMEOUT_MIN=20
# Smoke: the full-set harness without overrides, 8 prompts (2 per set), must give outputs identical to the
# existing praj strict full set (results/vd-v1-fullset/strict). Writes decisions/identity.json.
# If it fails, step 30 runs a fresh strict reference and the target arms are compared with it.
source "$O/ov_t_lib.sh"
out=$O/smoke-B/q00
rm -rf "$out"
gpu scripts/vd_v1_fullset.py --arms strict --arm-labels smoke-strict --limit 2 --output-dir "$out" \
    --identity-dir results/vd-v1-fullset --identity-arms strict
rc=$?
verdict=FAIL; [ $rc = 0 ] && verdict=PASS
cpu - "$out" "$verdict" "$rc" <<'PYEOF'
import json, sys, glob, datetime as dt
out, verdict, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
ref = {}
for f in glob.glob('results/vd-v1-fullset/strict/*.jsonl'):
    for l in open(f):
        r = json.loads(l); ref[(r['dataset'], r['index'])] = r
rows = []
for f in sorted(glob.glob(out + '/smoke-strict/*.jsonl')):
    for l in open(f):
        r = json.loads(l); q = ref.get((r['dataset'], r['index']))
        rows.append(dict(dataset=r['dataset'], index=r['index'], rounds=r['rounds'], ref_rounds=q and q['rounds'],
                         tokens_per_round=sum(r['acceptance_lengths']) / r['rounds'], length=r['output_tokens'],
                         ref_length=q and q['output_tokens'], equal=bool(q and q['output_ids'] == r['output_ids'])))
now = dt.datetime.now(dt.timezone.utc); ist = now.astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30)))
d = dict(gate='identity', verdict=verdict, harness_exit=rc, compared=len(rows), equal=sum(x['equal'] for x in rows),
         reference='results/vd-v1-fullset/strict', rows=rows,
         time_utc=now.strftime('%Y-%m-%d %H:%M:%S UTC'), time_ist=ist.strftime('%Y-%m-%d %H:%M:%S IST'))
json.dump(d, open(sys.argv[1].rsplit('/smoke-B', 1)[0] + '/decisions/identity.json', 'w'), indent=2)
print(f"identity {verdict}: {d['equal']}/{d['compared']} equal")
PYEOF
[ $verdict = PASS ] || exit 1
