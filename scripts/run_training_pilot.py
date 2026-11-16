"""Enforce baseline-before-training, then validate the initial pilot."""
import common
import argparse
import json
import os
import subprocess
import sys
import time

p=argparse.ArgumentParser()
p.add_argument('--baseline-pid',type=int,required=True)
a=p.parse_args()
status=common.ROOT/'artifacts/pilot-status.json'
def update(stage,**kw):
    common.write_json(status,dict(stage=stage,**kw));print(stage,kw,flush=True)
update('waiting-for-baseline',baseline_pid=a.baseline_pid)
while True:
    try:os.kill(a.baseline_pid,0)
    except ProcessLookupError:break
    time.sleep(10)
try:
    baseline=json.loads((common.ROOT/'results/dflash-baseline/summary.json').read_text())
    assert len(baseline['datasets'])==5 and baseline['metadata']['settings']['samples']==32
    jobs=[
        ('baseline-report',['scripts/report_baseline.py']),
        ('baseline-quality-diagnostic',['scripts/evaluate_quality.py','--limit','32','--output','results/pilot/base-quality-32.json']),
        ('collecting-near-misses',['scripts/collect_near_misses.py']),
        ('training',['scripts/train_lora.py']),
        ('heldout-drift',['scripts/evaluate_drift.py','--adapter','checkpoints/margin-kl-pilot','--output','results/pilot/adapter-drift.json']),
        ('adapted-quality-diagnostic',['scripts/evaluate_quality.py','--adapter','checkpoints/margin-kl-pilot','--limit','32','--output','results/pilot/adapter-quality-32.json']),
        ('pilot-report',['scripts/report_pilot.py']),
    ]
    for stage,args in jobs:
        update(stage)
        with (common.ROOT/'artifacts'/f'pilot-{stage}.log').open('w') as log:
            subprocess.run([sys.executable,*args],cwd=common.ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    update('complete',checkpoint=str(common.ROOT/'checkpoints/margin-kl-pilot'),
           note='Initial pilot and diagnostics only; the 1 pp full-benchmark quality budget remains unverified.')
except Exception as exc:
    update('failed',error=str(exc));raise
