#!/bin/bash
# gp2-opening-probe: copy the results and the logs from praj to friday (friday holds the master copy; nothing goes
# to praj). A pull during a run can catch a half-written last line; the readers drop a truncated last line.
#   bash results/gp2-opening-probe/pull-from-praj.sh
# Copies:
#   praj:$R/logs/gp2-opening-probe/                      -> results/gp2-opening-probe/praj-logs/
#   praj:$R/data/target-drift/gp2-opening-probe{,-smoke}  -> <local data root>/ (openings, shard files, meta files;
#                                                           not prompts.jsonl and manifest.json: the local ones are the source)
#   praj:$T/results/gp2-opening-probe/{summary.json,summary.md,CHAIN-DONE,runs/} -> results/gp2-opening-probe/praj-summary/
# Then (CPU, here): the summary is made again from the pulled data -> results/gp2-opening-probe/summary.json and
# summary.md, and compared with the summary that praj made. CHECK=0 skips this step.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
T=$R/target-drift
L=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
LOCAL_DATA=/home/vipen/Documents/viplol/data/target-drift
RUN=gp2-opening-probe
cd $L
mkdir -p results/$RUN/praj-logs results/$RUN/praj-summary
rsync -a praj:$R/logs/$RUN/ results/$RUN/praj-logs/
for D in $RUN $RUN-smoke; do
  if ssh praj "test -d $R/data/target-drift/$D"; then
    mkdir -p $LOCAL_DATA/$D
    rsync -a --exclude '.*.tmp' --exclude prompts.jsonl --exclude manifest.json praj:$R/data/target-drift/$D/ $LOCAL_DATA/$D/
  else
    echo "no data of $D on praj yet"
  fi
done
rsync -a --exclude '*.sh' --exclude README.md --exclude SHA256SUMS praj:$T/results/$RUN/ results/$RUN/praj-summary/
remote_sha=$(ssh praj "sha256sum $R/data/target-drift/$RUN/prompts.jsonl | cut -d' ' -f1")
local_sha=$(sha256sum $LOCAL_DATA/$RUN/prompts.jsonl | cut -d' ' -f1)
[ "$remote_sha" = "$local_sha" ] || echo "WARNING: the prompts on praj ($remote_sha) differ from the local prompts ($local_sha)"
echo "pulled $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
if [ "${CHECK:-1}" = 1 ] && [ -s $LOCAL_DATA/$RUN/openings.jsonl ]; then
  CUDA_VISIBLE_DEVICES= $PY scripts/gp2_opening_probe.py --summarize ${ALLOW_PARTIAL:+--allow-partial}
  if [ -s results/$RUN/praj-summary/summary.json ]; then
    CUDA_VISIBLE_DEVICES= $PY - results/$RUN/summary.json results/$RUN/praj-summary/summary.json <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
def close(x, y):
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(close(u, v) for u, v in zip(x, y))
    if isinstance(x, float) and isinstance(y, float):
        return abs(x - y) <= 1e-9
    return x == y
same = close(a['sets'], b['sets']) and a['decision'] == b['decision']
print(f"local summary decision {a['decision']} | praj summary decision {b['decision']} | tables "
      f"{'equal' if same else 'DIFFERENT'}")
sys.exit(0 if same else 1)
PYEOF
  else
    echo "no summary from praj yet; the local summary is in results/$RUN/summary.md"
  fi
fi
