"""Complete bounded final checks after the overnight runner exits."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path('/home/vipen/Documents/viplol/target-drift')
OUT = ROOT / 'results/mdpd-v1-full-s17-r03/followup'
ADAPTER = '/home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r03/cycle-01'
jobs = [
    ('adapted-functional-complete', 600, ['scripts/mdpd_functional_eval.py',
        '--adapter', ADAPTER, '--limit', '64', '--max-new-tokens', '2048',
        '--resume-from', 'results/mdpd-v1-full-s17-r03/adapted-functional.json']),
    ('base-full-winogrande', 900, ['scripts/evaluate_quality.py', '--tasks', 'winogrande']),
    ('adapted-full-winogrande', 900, ['scripts/evaluate_quality.py', '--tasks', 'winogrande',
        '--adapter', ADAPTER, '--merge-adapter']),
    ('adapted-merged-quality-64', 1200, ['scripts/evaluate_quality.py', '--limit', '64',
        '--adapter', ADAPTER, '--merge-adapter']),
]
state = dict(started_utc=datetime.now(timezone.utc).isoformat(),
             scope='Post-window completion checks; no further training', jobs=[])
env = os.environ.copy()
env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
           HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', CUDA_VISIBLE_DEVICES='0')


def save():
    tmp = OUT/'status.tmp'
    tmp.write_text(json.dumps(state, indent=2)+'\n')
    tmp.replace(OUT/'status.json')


for name, seconds, args in jobs:
    # Refuse to share the GPU with another compute job.
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
        '--format=csv,noheader,nounits'], text=True).strip()
    if active:
        state['error'] = 'GPU has a compute job: '+active
        save()
        sys.exit(1)
    output = OUT/(name+'.json')
    if output.exists():
        raise RuntimeError('Preserve existing results: '+str(output))
    command = [sys.executable, '-u', *args, '--output', str(output)]
    entry = dict(name=name, command=command, status='running',
                 started_utc=datetime.now(timezone.utc).isoformat())
    state['jobs'].append(entry)
    with (OUT/(name+'.log')).open('w') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        entry['pid'] = child.pid
        save()
        try:
            code = child.wait(timeout=seconds)
            entry.update(status='complete' if code == 0 else 'failed', returncode=code)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            entry.update(status='timed-out', returncode=child.returncode)
    entry['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save()
state['finished_utc'] = datetime.now(timezone.utc).isoformat()
save()
