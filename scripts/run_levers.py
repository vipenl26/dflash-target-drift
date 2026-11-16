"""Orchestrate the levers-v1 experiments on one GPU, alone or beside another tenant.

Stages run as separate processes: smoke, E0 headroom, KL calibration, the
reference evaluation pass, then SLD or FSD first depending on E0's oracle
ratio, with paired evaluations and a report. A finished stage is skipped on
restart. In shared mode the runner starts a stage only when enough GPU memory
is free, caps each stage's allocator, and kills its own stage when free GPU
memory falls below a floor, so the other tenant is never starved by this run.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import common

PY = sys.executable
ROOT = common.ROOT
RESULTS = ROOT / 'results' / 'levers-v1'
STATUS = ROOT / 'artifacts' / 'levers-v1-status.json'
LOGS = RESULTS / 'logs'
GPU = {}


def nvsmi(args):
    return subprocess.run(['nvidia-smi', '--id=0', *args], capture_output=True, text=True, timeout=60).stdout.strip()


def gpu_snapshot():
    procs = [l for l in nvsmi(['--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader']).splitlines() if l.strip()]
    util, used, free, total = [int(x) for x in nvsmi(['--query-gpu=utilization.gpu,memory.used,memory.free,memory.total', '--format=csv,noheader,nounits']).split(',')]
    return dict(compute_processes=procs, utilization_percent=util, used_mib=used, free_mib=free, total_mib=total)


def gpu_is_free(snapshot, cfg):
    return (not snapshot['compute_processes'] and snapshot['utilization_percent'] <= cfg['max_utilization']
            and snapshot['used_mib'] <= cfg['max_used_mib'])


def status(stage, **fields):
    rec = dict(stage=stage, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
    common.write_json(STATUS, rec)
    with (RESULTS / 'runner-events.jsonl').open('a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)


def host_is_quiet():
    """Exclusive mode also needs idle host CPUs: the batch-1 decode loops are host-bound."""
    limit = GPU.get('max_load')
    return limit is None or os.getloadavg()[0] <= limit


def wait_for_memory(name, deadline, needed_mib):
    waited = time.time()
    last = 0
    streak = 0
    while time.time() < deadline:
        snap = gpu_snapshot()
        if GPU.get('share_gpu'):
            if snap['free_mib'] >= needed_mib:
                return True
        else:
            # Exclusive: no other compute process and a quiet host for several consecutive polls.
            streak = streak + 1 if gpu_is_free(snap, GPU) and host_is_quiet() else 0
            if streak >= GPU.get('idle_checks', 3):
                return True
        if time.time() - last > 300:
            status('waiting-gpu-before-stage', job=name, snapshot=snap, needed_free_mib=needed_mib, load=os.getloadavg()[0],
                   exclusive=not GPU.get('share_gpu'), waited_seconds=time.time() - waited)
            last = time.time()
        time.sleep(GPU.get('poll_seconds', 30))
    return False


def tenant_watch(proc, period, events):
    """Exclusive mode: record any other GPU tenant that appears while our stage runs (no kill)."""
    while proc.poll() is None:
        try:
            snap = gpu_snapshot()
            foreign = [l for l in snap['compute_processes'] if not l.startswith(f'{proc.pid},')]
            if foreign:
                if not events or events[-1].get('reason') != 'foreign-tenant':
                    events.append(dict(reason='foreign-tenant', first_seen_utc=datetime.now(timezone.utc).isoformat(), tenants=foreign,
                                       load=os.getloadavg()[0]))
                else:
                    events[-1]['last_seen_utc'] = datetime.now(timezone.utc).isoformat()
                    events[-1]['tenants'] = sorted(set(events[-1]['tenants']) | set(foreign))
        except Exception as error:
            events.append(dict(reason='watch-error', error=str(error)))
        time.sleep(period)


def watchdog(proc, name, floor_mib, period, events):
    """Kill our own stage before the other tenant runs out of memory."""
    while proc.poll() is None:
        try:
            snap = gpu_snapshot()
            if snap['free_mib'] < floor_mib and len(snap['compute_processes']) > 1:
                events.append(dict(reason='free-memory-floor', snapshot=snap))
                proc.send_signal(signal.SIGKILL)
                return
        except Exception as error:  # keep watching through transient nvidia-smi failures
            events.append(dict(reason='watchdog-error', error=str(error)))
        time.sleep(period)


def run(name, args, deadline, done_marker=None, timeout_hours=None, needed_mib=None):
    if done_marker and Path(done_marker).exists():
        status('skip', job=name, reason='done-marker-exists', marker=str(done_marker))
        return 'skipped'
    needed = needed_mib or GPU.get('min_free_mib_to_start', 11500)
    retries = GPU.get('stage_retries', 0)
    for attempt in range(retries + 1):
        if not wait_for_memory(name, deadline, needed):
            status('skip', job=name, reason='gpu-busy-until-deadline')
            return 'deadline'
        remaining = deadline - time.time()
        if remaining < 600:
            status('skip', job=name, reason='deadline')
            return 'deadline'
        LOGS.mkdir(parents=True, exist_ok=True)
        log = LOGS / f'{name}.log'
        status('start', job=name, attempt=attempt, command=' '.join(str(x) for x in args), log=str(log), gpu=gpu_snapshot())
        limit = min(remaining, (timeout_hours or 1e9) * 3600)
        env = dict(os.environ)
        if GPU.get('share_gpu'):
            env['LEVERS_MEM_CAP_GIB'] = str(GPU['memory_cap_gib'])
            env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
        events = []
        t = time.time()
        with log.open('a') as f:
            f.write(f'\n===== {datetime.now(timezone.utc).isoformat()} attempt {attempt} {" ".join(str(x) for x in args)}\n')
            f.flush()
            proc = subprocess.Popen([PY, *[str(x) for x in args]], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
            guard = None
            if GPU.get('share_gpu'):
                guard = threading.Thread(target=watchdog, args=(proc, name, GPU['kill_when_free_below_mib'], GPU.get('watchdog_seconds', 3), events), daemon=True)
            else:
                guard = threading.Thread(target=tenant_watch, args=(proc, 10, events), daemon=True)
            guard.start()
            try:
                code = proc.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = 'timeout'
        killed = any(e.get('reason') == 'free-memory-floor' for e in events)
        foreign = [e for e in events if e.get('reason') == 'foreign-tenant']
        status('end', job=name, attempt=attempt, returncode=code, seconds=time.time() - t,
               killed_for_memory=killed, exclusive=not GPU.get('share_gpu'), contaminated=bool(foreign),
               foreign_tenants=foreign[:3], watchdog_events=events[-3:])
        if killed and attempt < retries:
            time.sleep(120)
            continue
        return code
    return code


def oracle_ratio(cfg):
    head = RESULTS / 'e0' / 'headroom.json'
    if not head.exists():
        return None
    h = json.loads(head.read_text())['headroom']
    vals = [h[d]['oracle_ratio'] for d in cfg['order_rule']['domains'] if d in h and h[d].get('oracle_ratio')]
    return sum(vals) / len(vals) if vals else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--hours', type=float, default=10.0)
    p.add_argument('--stages', nargs='+', default=['smoke', 'e0', 'calibration', 'reference', 'train', 'report'])
    p.add_argument('--order', choices=['auto', 'sld-first', 'fsd-first'], default='auto')
    p.add_argument('--sld-preset', choices=['narrow', 'wide'], default='narrow')
    p.add_argument('--sld-suffix', default='', help='Run-name suffix for a second SLD variant, e.g. -wide')
    p.add_argument('--sld-start-round', type=int, default=1)
    p.add_argument('--sld-init-adapter', help='Adapter to collect with and continue from when starting at a later round')
    p.add_argument('--sld-prior-selected', nargs='*', default=[], help='selected.jsonl files from earlier rounds to keep in training')
    p.add_argument('--sld-extra-gsm8k', type=int, default=0, help='Fresh GSM8K prompts added in rounds after the first')
    p.add_argument('--sld-epochs', type=int)
    p.add_argument('--sld-lr', type=float)
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    GPU.update(cfg['gpu'])
    RESULTS.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.hours * 3600
    status('started', deadline_unix=deadline, stages=a.stages, share_gpu=GPU.get('share_gpu'), gpu=gpu_snapshot())
    S = 'scripts'
    models = common.MODELS / 'target-drift' / 'levers-v1'
    ref_file = 'results/levers-v1/reference-dev.json'
    if 'smoke' in a.stages:
        smoke_dir = RESULTS / 'smoke'
        jobs = [
            ('smoke-fsd', [f'{S}/train_fsd.py', '--config', a.config, '--smoke']),
            ('smoke-collect', [f'{S}/sld_collect.py', '--config', a.config, '--section', 'sld', '--partitions', 'validation',
                               '--domains', 'math', 'code', '--per-domain', '{"math": 1, "code": 1}',
                               '--generators', 'greedy', 'relaxed', '--output-dir', str((smoke_dir / 'collect').relative_to(ROOT))]),
            ('smoke-sld', [f'{S}/train_sld.py', '--config', a.config, '--smoke', '--run-name', 'sld-v1-smoke',
                           '--selected', str((smoke_dir / 'collect' / 'selected.jsonl').relative_to(ROOT))]),
            ('smoke-reference', [f'{S}/eval_levers.py', '--config', a.config, '--reference', '--limit-per-domain', '1',
                                 '--max-new-tokens', '48', '--reference-file', str((smoke_dir / 'reference.json').relative_to(ROOT)),
                                 '--output', str((smoke_dir / 'reference.json').relative_to(ROOT))]),
            ('smoke-eval', [f'{S}/eval_levers.py', '--config', a.config, '--limit-per-domain', '1', '--max-new-tokens', '48',
                            '--adapter', str(models / 'sld-v1-smoke' / 'adapter'), '--reference-file', str((smoke_dir / 'reference.json').relative_to(ROOT)),
                            '--output', str((smoke_dir / 'eval.json').relative_to(ROOT))]),
        ]
        for name, args in jobs:
            code = run(name, args, deadline, None, 0.5)
            if code != 0:
                status('abort', reason=f'{name} failed', returncode=code)
                return
        status('smoke-passed')
    if 'e0' in a.stages:
        run('e0-headroom', [f'{S}/e0_headroom.py', '--config', a.config], deadline, RESULTS / 'e0' / 'headroom.json', 4.0)
    if 'probe' in a.stages:
        run('e0-probe', [f'{S}/e0_headroom.py', '--config', a.config, '--skip-collection'], deadline, None, 1.0)
    if 'calibration' in a.stages:
        run('e0-calibration', [f'{S}/e0_kl_calibration.py', '--config', a.config], deadline, RESULTS / 'e0' / 'calibration.json', 1.0)
    if 'reference' in a.stages:
        run('reference-eval', [f'{S}/eval_levers.py', '--config', a.config, '--reference', '--reference-file', ref_file,
                               '--output', ref_file], deadline, ROOT / ref_file, 1.5)
    fsd_name = cfg['fsd']['run_name']
    sld = cfg['sld']

    def fsd_stage():
        run('fsd-train', [f'{S}/train_fsd.py', '--config', a.config], deadline, RESULTS / fsd_name / 'summary.json', 5.0)
        best = models / fsd_name / 'best-checkpoint.json'
        if best.exists():
            path = json.loads(best.read_text())['best'].get('path')
            if path:
                run('fsd-eval', [f'{S}/eval_levers.py', '--config', a.config, '--adapter', path, '--reference-file', ref_file,
                                 '--output', f'results/levers-v1/{fsd_name}/paired-eval.json'], deadline, RESULTS / fsd_name / 'paired-eval.json', 1.5)
            else:
                status('skip', job='fsd-eval', reason='no-improved-checkpoint')

    def sld_stage():
        selected, adapter = list(a.sld_prior_selected), a.sld_init_adapter
        base_name = sld['run_name'] + a.sld_suffix
        for r in range(a.sld_start_round, sld['rounds'] + 1):
            cdir = RESULTS / f"{base_name}-collect-r{r}"
            args = [f'{S}/sld_collect.py', '--config', a.config, '--section', 'sld', '--partitions', 'train',
                    '--domains', 'math', 'code', '--generators', 'greedy', 'relaxed', '--output-dir', str(cdir.relative_to(ROOT))]
            if adapter:
                args += ['--adapter', adapter]
            if r > 1 and a.sld_extra_gsm8k:
                args += ['--extra-gsm8k', str(a.sld_extra_gsm8k)]
            run(f'sld-collect-r{r}', args, deadline, cdir / 'manifest.json', 3.0)
            if not (cdir / 'selected.jsonl').exists():
                status('abort-stage', reason=f'no selections in SLD round {r}')
                return
            selected.append(str((cdir / 'selected.jsonl').relative_to(ROOT)))
            name = f"{base_name}-r{r}"
            args = [f'{S}/train_sld.py', '--config', a.config, '--run-name', name, '--selected', *selected,
                    '--lora-preset', a.sld_preset]
            if a.sld_epochs:
                args += ['--epochs', str(a.sld_epochs)]
            if a.sld_lr:
                args += ['--lr', str(a.sld_lr)]
            if adapter:
                args += ['--init-adapter', adapter]
            run(f'sld-train-r{r}', args, deadline, models / name / 'best-checkpoint.json', 2.0)
            if not (models / name / 'best-checkpoint.json').exists():
                status('abort-stage', reason=f'SLD training round {r} produced no adapter')
                return
            adapter = json.loads((models / name / 'best-checkpoint.json').read_text())['best']['path']
            run(f'sld-eval-r{r}', [f'{S}/eval_levers.py', '--config', a.config, '--adapter', adapter, '--reference-file', ref_file,
                                   '--output', f'results/levers-v1/{name}/paired-eval.json'], deadline, RESULTS / name / 'paired-eval.json', 1.5)

    if 'train' in a.stages:
        ratio = oracle_ratio(cfg)
        order = a.order
        if order == 'auto':
            order = 'sld-first' if (ratio or 0) >= cfg['order_rule']['sld_first_if_oracle_ratio_at_least'] else 'fsd-first'
        status('training-order', order=order, oracle_ratio=ratio)
        for stage in ([sld_stage, fsd_stage] if order == 'sld-first' else [fsd_stage, sld_stage]):
            stage()
    if 'report' in a.stages:
        run('report', [f'{S}/report_levers.py', '--config', a.config], deadline, None, 0.2, needed_mib=0)
    status('complete')


if __name__ == '__main__':
    main()
