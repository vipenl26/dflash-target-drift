"""Compare matching task scores; do not certify small smoke runs as quality-safe."""
import common
import argparse
import json
import math

p=argparse.ArgumentParser()
p.add_argument('baseline')
p.add_argument('adapted')
p.add_argument('--budget-pp',type=float,default=1.0)
p.add_argument('--output')
a=p.parse_args()
b=json.loads(open(a.baseline).read())
c=json.loads(open(a.adapted).read())
for result in (b,c):
    if result.get('target_drift',{}).get('smoke_limit') is not None:
        p.error('Cannot apply quality budget to a smoke run. Run both suites without --limit.')
if any(b['target_drift'][k] != c['target_drift'][k] for k in ('config','dataset_revisions','versions')):
    p.error('Evaluation settings differ')
if set(b['results'])!=set(c['results']):
    p.error('Evaluated task sets differ')
rows=[]
for task,bm in b['results'].items():
    cm=c['results'][task]
    # Only bounded accuracy metrics are subject to a percentage-point budget.
    for key,score in bm.items():
        metric=key.split(',')[0]
        if metric not in ('acc','acc_norm','exact_match','pass@1') or key not in cm:
            continue
        drop=100*(score-cm[key])
        rows.append(dict(task=task,metric=key,baseline=score,adapted=cm[key],
                         drop_pp=drop,within_point_estimate_budget=drop<=a.budget_pp))
if not rows:
    p.error('No supported accuracy metrics found')
report=dict(budget_pp=a.budget_pp,metrics=rows,
            all_point_estimates_within_budget=all(r['within_point_estimate_budget'] for r in rows),
            note='Point estimates only; inspect saved paired samples and uncertainty before checkpoint selection.')
if a.output: common.write_json(a.output,report)
print(json.dumps(report,indent=2))
