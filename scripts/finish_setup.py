"""Wait for the active download, verify all weights, then run GPU smoke checks.

Writes a status artifact so a running setup job is distinguishable from a
completed and validated setup. It exits immediately on download/test failure.
"""
import common
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from huggingface_hub import HfApi

p=argparse.ArgumentParser()
p.add_argument('--download-pid',type=int,required=True)
a=p.parse_args()
status=common.ROOT/'artifacts/setup-status.json'
def update(stage,**kw):
    common.write_json(status,dict(stage=stage,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
    print(stage,kw,flush=True)
update('downloading',download_pid=a.download_pid)
while True:
    try: os.kill(a.download_pid,0)
    except ProcessLookupError: break
    time.sleep(10)
try:
    update('verifying-models')
    weights=[]
    api=HfApi()
    for name in ['Qwen3-4B','Qwen3-4B-DFlash-b16']:
        manifest=common.model_source(name)
        info=api.model_info(manifest['repo_id'],revision=manifest['revision'],files_metadata=True)
        for item in info.siblings:
            if not item.rfilename.endswith('.safetensors'): continue
            file=Path(manifest['local_dir'])/item.rfilename
            if not file.exists() or file.stat().st_size!=item.size:
                raise RuntimeError(f'Missing or incomplete weights: {file}')
            digest=hashlib.sha256()
            with file.open('rb') as stream:
                for data in iter(lambda:stream.read(8*1024*1024),b''): digest.update(data)
            actual=digest.hexdigest()
            expected=item.lfs.sha256 if item.lfs else None
            if expected and actual!=expected: raise RuntimeError(f'Checksum mismatch: {file}')
            weights.append(dict(path=str(file),bytes=file.stat().st_size,sha256=actual))
    common.write_json(common.ROOT/'artifacts/verified-weights.json',weights)
    commands=[
        ('lora-scope',['scripts/check_lora.py','--save','checkpoints/zero-adapter']),
        ('base-drift',['scripts/evaluate_drift.py','--limit','4','--generation-limit','2','--output','results/base-drift-smoke.json']),
        ('zero-adapter-drift',['scripts/evaluate_drift.py','--adapter','checkpoints/zero-adapter','--limit','4','--generation-limit','2','--output','results/zero-adapter-drift-smoke.json']),
        ('quality',['scripts/evaluate_quality.py','--limit','1','--output','results/base-quality-smoke.json']),
        ('speculation',['scripts/benchmark_speculation.py','--limit','1','--repeats','1','--max-new-tokens','32','--output','results/base-spec-smoke.json']),
    ]
    for stage,args in commands:
        update('smoke-testing',test=stage)
        with (common.ROOT/'artifacts'/f'smoke-{stage}.log').open('w') as log:
            subprocess.run([sys.executable,*args],cwd=common.ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        if stage=='zero-adapter-drift':
            result=json.loads((common.ROOT/'results/zero-adapter-drift-smoke.json').read_text())
            assert abs(result['summary']['all']['forward_kl_nats'])<1e-7
            assert result['summary']['all']['argmax_flip_rate']==0
            assert all(r['identical'] for r in result['generations'])
    update('ready',verified_weight_files=len(weights),smoke_tests=[s for s,_ in commands],
           note='Smoke results verify plumbing only; no fine-tuning or full benchmark suite has run.')
except Exception as exc:
    update('failed',error=str(exc))
    raise
