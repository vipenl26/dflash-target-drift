"""Run a short list of scripts through the levers runner's guarded job launcher.

Each job inherits the shared-GPU protections of run_levers.run(): memory-aware
start, allocator cap, and the free-memory watchdog that kills our own job before
the other tenant is starved. Jobs are given as JSON: [{"name": ..., "args": [...],
"timeout_hours": ..., "memory_cap_gib": ...}, ...].
"""
import argparse
import json
import time
from pathlib import Path

import common
import run_levers as R


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--jobs', required=True, help='JSON file with the job list')
    p.add_argument('--hours', type=float, default=4.0)
    p.add_argument('--stop-on-failure', action='store_true')
    p.add_argument('--exclusive', action='store_true',
                   help='Start each job only when no other GPU tenant is present and the host is quiet; record any tenant that appears')
    p.add_argument('--max-load', type=float, default=4.0, help='Exclusive mode: highest 1-minute load average allowed at start')
    a = p.parse_args()
    cfg = json.loads((common.ROOT / a.config).read_text())
    R.GPU.update(cfg['gpu'])
    if a.exclusive:
        R.GPU.update(share_gpu=False, max_load=a.max_load)
    R.RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(a.jobs).read_text())
    deadline = time.time() + a.hours * 3600
    R.status('jobs-started', jobs=[j['name'] for j in jobs], deadline_unix=deadline, exclusive=a.exclusive)
    for job in jobs:
        cap = job.get('memory_cap_gib')
        previous = R.GPU.get('memory_cap_gib')
        if cap:
            R.GPU['memory_cap_gib'] = cap
        code = R.run(job['name'], job['args'], deadline, job.get('done_marker'), job.get('timeout_hours', 1.0),
                     job.get('needed_mib'))
        R.GPU['memory_cap_gib'] = previous
        if code != 0 and code != 'skipped' and a.stop_on_failure:
            R.status('jobs-abort', job=job['name'], returncode=code)
            return
    R.status('jobs-complete')


if __name__ == '__main__':
    main()
