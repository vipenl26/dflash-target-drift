#!/bin/bash
# e8-g8k0: copy the results and the logs from praj to friday (friday holds the master copy; nothing goes to praj),
# then grade the full sets on friday (CPU; code sets in the bwrap sandbox).
#   bash results/e8-g8k0/pull-from-praj.sh            -> pull + grade results/e8-g8k0/fullset (when complete)
#   SMOKE=1 bash results/e8-g8k0/pull-from-praj.sh    -> pull + grade results/e8-g8k0/fullset-smoke (2 prompts per set)
#   GRADE=0 ...                                       -> pull only
#   ALLOW_INCOMPLETE=1 ...                            -> grade a full set that is not complete (a pull during the run)
# Copies:
#   praj:$R/logs/e8-g8k0/                        -> results/e8-g8k0/praj-logs/
#   praj:$T/results/e8-g8k0/ (outputs only)      -> results/e8-g8k0/ (block-replay*, fullset*, praj-rounds*, CHAIN-DONE)
# Grading (scripts/vd_v1_fullset_grade.py, the same grader as results/stack-3090; --allow-partial because each label
# folder has its own manifest.json and the run dir has none; --skip-consistency because the 32-prompt runs are of
# other GPUs):
#   -> results/e8-g8k0/e8-<dir>-correctness.{md,json} and e8-<dir>-correctness/grades-<arm>.json
#   The report has the accuracy per set of base-strict and g8k0-strict (McNemar, paired bootstrap) and the tokens per
#   round, rounds and length ratios g8k0-strict / base-strict per set.
# A pull during a run can catch a half-written last line; the readers drop a truncated last line.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
T=$R/target-drift
L=/home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
O=results/e8-g8k0
cd $L
mkdir -p $O/praj-logs
rsync -a praj:$R/logs/e8-g8k0/ $O/praj-logs/
rsync -a --exclude '*.sh' --exclude README.md --exclude SHA256SUMS --exclude INPUTS.SHA256 --exclude 'praj-logs' \
  --exclude '.*.tmp' praj:$T/$O/ $O/
echo "pulled $(TZ=Asia/Kolkata date '+%F %T IST')"
[ "${GRADE:-1}" = 1 ] || exit 0
DIR=fullset; [ "${SMOKE:-0}" = 1 ] && DIR=fullset-smoke
[ -d $O/$DIR ] || { echo "no $O/$DIR yet; nothing to grade"; exit 0; }
# Completeness: every prompt of the 4 sets (or 2 per set for the smoke) for both arms.
CUDA_VISIBLE_DEVICES= $PY - $O/$DIR /home/vipen/Documents/viplol/data/target-drift/dflash-cache $([ "$DIR" = fullset-smoke ] && echo 2 || echo 0) <<'PYEOF' || \
  { [ "${ALLOW_INCOMPLETE:-0}" = 1 ] || { echo "not complete; set ALLOW_INCOMPLETE=1 to grade anyway"; exit 1; }; }
import json, sys
from pathlib import Path
out, cache, limit = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
ok = True
for s in ('gsm8k', 'math500', 'humaneval', 'mbpp'):
    n = sum(1 for l in (cache / f'{s}.jsonl').read_text().splitlines() if l.strip())
    want = min(n, limit) if limit else n
    for arm in ('base-strict', 'g8k0-strict'):
        idx = set()
        for f in (out / arm).glob(f'{s}.shard*of*.jsonl'):
            b = f.read_bytes()
            idx |= {json.loads(x)['index'] for x in b[:b.rfind(b'\n') + 1].split(b'\n')[:-1]}
        print(f'{arm} {s}: {len(idx)}/{want}')
        ok &= len(idx) == want
sys.exit(0 if ok else 1)
PYEOF
CUDA_VISIBLE_DEVICES= $PY scripts/vd_v1_fullset_grade.py --run-dir $O/$DIR --strict base-strict --rules g8k0-strict \
  --allow-partial --skip-consistency --output-dir $O --output-name e8-$DIR-correctness
for B in block-replay block-replay-smoke; do
  if [ -d $O/$B ]; then CUDA_VISIBLE_DEVICES= $PY scripts/block_replay.py --summarize $O/$B --summary-output $O/$B/summary.md > /dev/null; fi
done
echo "graded: $O/e8-$DIR-correctness.md | block replay: $O/block-replay*/summary.md | praj rounds: $O/praj-rounds*.md"
