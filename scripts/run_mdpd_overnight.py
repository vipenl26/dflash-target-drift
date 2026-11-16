"""Wait for an unused GPU, then run a bounded MDPD experiment and diagnostics."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import common


def now():
    return datetime.now(timezone.utc).isoformat()


def gpu_snapshot(index):
    gpu = subprocess.run(['nvidia-smi', f'--id={index}',
        '--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True).stdout.strip().split(', ')
    processes = subprocess.run(['nvidia-smi', f'--id={index}',
        '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True).stdout.strip().splitlines()
    return dict(uuid=gpu[0], name=gpu[1], total_mib=int(gpu[2]), used_mib=int(gpu[3]),
                utilization_percent=int(gpu[4]), compute_processes=processes)


def gpu_is_free(snapshot):
    return not snapshot['compute_processes'] and snapshot['utilization_percent'] < 5 and snapshot['used_mib'] < 1500


def preflight():
    import torch
    from importlib.metadata import version
    report = dict(python=sys.executable, models=str(common.MODELS), data=str(common.DATA),
                  cuda_available=torch.cuda.is_available(), packages={})
    errors = []
    for name in ['torch', 'transformers', 'peft', 'datasets', 'lm_eval']:
        try:
            report['packages'][name] = version(name)
        except Exception:
            errors.append('Missing package: '+name)
    for directory in [common.BASE, common.DRAFT]:
        if not (directory/'config.json').exists() or not list(directory.glob('*.safetensors')):
            errors.append('Missing model snapshot: '+str(directory))
    if not (common.DATA/'dataset-manifest.json').exists():
        errors.append('Missing pinned dataset manifest')
    if not report['cuda_available']:
        errors.append('CUDA is unavailable')
    from mdpd_checks import sandbox_command
    try:
        probe = subprocess.run(sandbox_command('print("ready")'), capture_output=True, timeout=10)
        if probe.returncode != 0:
            errors.append('Isolated code runner failed: '+probe.stderr.decode()[-400:])
    except Exception as error:
        errors.append('Isolated code runner unavailable: '+repr(error))
    report['errors'] = errors
    return report


class Overnight:
    def __init__(self, config, resume_wait=False):
        self.config_path = str(Path(config).resolve())
        self.cfg = json.loads(Path(config).read_text())
        self.name = self.cfg['run_name']
        self.results = common.ROOT/'results'/self.name
        self.results.mkdir(parents=True, exist_ok=True)
        self.status_path = common.ROOT/'artifacts'/f'{self.name}-status.json'
        self.lock = (self.results/'runner.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(self.status_path.read_text()) if self.status_path.exists() else None
        if previous is not None and not (resume_wait and previous['stage'] in
                ['waiting-for-free-gpu', 'stopped-before-start'] and
                previous['started_unix'] is None and not previous['jobs']):
            raise RuntimeError('Run ID already exists; use a new run name')
        self.created = previous['created_utc'] if previous else now()
        self.started, self.deadline = None, None
        self.jobs, self.selected = [], None
        self.child = None
        self.stop_requested = False
        for sig in [signal.SIGINT, signal.SIGTERM]:
            signal.signal(sig, self.stop)
        if previous and (self.results/'config.json').exists():
            common.write_json(self.results/'config-before-queue-restart.json',
                              json.loads((self.results/'config.json').read_text()))
        common.write_json(self.results/'config.json', self.cfg)
        self.stage('preflight', resumed_wait=bool(previous), previous_pid=previous['pid'] if previous else None)

    def stop(self, signum, frame):
        self.stop_requested = True
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)

    def stage(self, stage, **fields):
        record = dict(stage=stage, run_name=self.name, pid=os.getpid(), created_utc=self.created,
            started_unix=self.started, deadline_unix=self.deadline, updated_utc=now(),
            results=str(self.results), selected_checkpoint=self.selected, jobs=self.jobs, **fields)
        temp = self.status_path.with_suffix('.tmp')
        common.write_json(temp, record); temp.replace(self.status_path)
        with (self.results/'runner-events.jsonl').open('a') as file:
            file.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)

    def wait_gpu(self):
        until = time.monotonic()+3600*self.cfg['gpu_wait_hours']
        clean = 0
        while time.monotonic() < until and not self.stop_requested:
            snapshot = gpu_snapshot(self.cfg['gpu_index'])
            clean = clean+1 if gpu_is_free(snapshot) else 0
            self.stage('waiting-for-free-gpu', gpu=snapshot, consecutive_idle_checks=clean)
            if clean >= self.cfg['gpu_idle_checks']:
                return True
            time.sleep(self.cfg['gpu_poll_seconds'])
        self.stage('stopped-before-start', reason='stop-requested' if self.stop_requested else 'gpu-wait-deadline')
        return False

    def command(self, label, args, seconds):
        remaining = self.deadline-time.time()
        if remaining < 30 or self.stop_requested:
            self.jobs.append(dict(name=label, status='skipped-deadline-or-stop'))
            return False
        entry = dict(name=label, status='running', started_utc=now(),
            command=[sys.executable, '-u', *args], log=str(self.results/f'{label}.log'))
        self.jobs.append(entry)
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES=str(self.cfg['gpu_index']), OMP_NUM_THREADS='4',
            MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
            TD_MODELS=str(common.MODELS), TD_DATA=str(common.DATA))
        with Path(entry['log']).open('w') as log:
            self.child = subprocess.Popen(entry['command'], cwd=common.ROOT, stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment, start_new_session=True)
            entry['pid'] = self.child.pid
            self.stage(label)
            try:
                code = self.child.wait(timeout=min(remaining, seconds))
                entry.update(status='complete' if code == 0 else 'failed', returncode=code)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGTERM)
                try:
                    self.child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(self.child.pid, signal.SIGKILL); self.child.wait()
                entry.update(status='timed-out', returncode=self.child.returncode)
            finally:
                self.child = None
        entry['finished_utc'] = now()
        self.stage(label+'-finished')
        return entry['status'] == 'complete'

    def report(self):
        training_path = common.ROOT/'artifacts'/f'{self.name}-training-status.json'
        training = json.loads(training_path.read_text()) if training_path.exists() else {}
        comparisons = self.comparisons()
        record = dict(run_name=self.name, selected_checkpoint=self.selected, jobs=self.jobs,
            training=training, quality_budget_certified=False,
            comparisons=comparisons,
            note='An overnight pilot. Measured drift and small quality checks do not establish a one-percentage-point quality bound.')
        common.write_json(self.results/'report.json', record)
        lines = [f'# MDPD overnight run: {self.name}', '',
            f'Created (UTC): {self.created}.',
            f'Training status: {training.get("stage", "not started")}.',
            f'Stop reason: {training.get("stop_reason", "not recorded")}.',
            f'Selected adapter: {self.selected or "none"}.', '',
            ('Data continuation from '+self.cfg['bootstrap_from_run']+
             '. Token counters include inherited collection; those tokens were not generated again.'
             if self.cfg.get('bootstrap_from_run') else 'Fresh data collection for this attempt.'), '',
            'The target has rank-8 LoRA on layers 34 and 35. The original target and DFlash drafter stay fixed.',
            'Edits need completed math-answer checks or isolated code tests. General-language examples supply preservation anchors.',
            'The fitting test compares hinge, cross-entropy, and projected teachers at two learning rates.',
            'A larger collection starts only if projected teachers pass the fitting test.', '',
            '## Token counts', '', '```json', json.dumps(training.get('counters', {}), indent=2), '```', '',
            '## Jobs', '', '| Job | Status | Log |', '|---|---|---|']
        lines += [f'| {j["name"]} | {j["status"]} | {Path(j.get("log", ".")).name} |' for j in self.jobs]
        lines += ['', '## Comparisons', '', '```json', json.dumps(comparisons, indent=2), '```']
        lines += ['', 'See the JSON/JSONL records for prompts, proposals, answer checks, projection costs, gradients, rollbacks, and development results.',
            'Final quality checks are diagnostics. They do not certify the proposed one-percentage-point budget.',
            'Any zero-step selection must be reported as a fallback, with no trained-model speed or quality claim.']
        (self.results/'report.md').write_text('\n'.join(lines)+'\n')

    def comparisons(self):
        result = {}
        fitting = self.results/'fitting-comparison.json'
        if fitting.exists():
            fit = json.loads(fitting.read_text())
            result['fitting_passed'] = fit['passed']
            result['fitting'] = [dict(variant=r['variant'], learning_rate=r['learning_rate'],
                gain=r['gain'], merged_accepted=r['merged']['mean_accepted_draft_tokens'],
                monitor_feasible=r['monitor']['meets_measured_drift_budgets']) for r in fit['results']]
        baseline = self.results/'base-functional.json'
        adapted = self.results/'adapted-functional.json'
        if baseline.exists() and adapted.exists():
            original = json.loads(baseline.read_text()); changed = json.loads(adapted.read_text())
            by_id = {r['id']: r for r in original['records']}
            quality = {}
            for domain in ['math', 'code']:
                pairs = [(by_id[r['id']], r) for r in changed['records']
                         if r['domain'] == domain and r['id'] in by_id]
                if not pairs:
                    continue
                delta = [int(new['check']['passed'])-int(old['check']['passed']) for old, new in pairs]
                rng = random.Random(17)
                boot = sorted(sum(rng.choices(delta, k=len(delta)))/len(delta)*100 for _ in range(2000))
                quality[domain] = dict(paired_examples=len(pairs),
                    base_accuracy=sum(old['check']['passed'] for old, new in pairs)/len(pairs),
                    adapted_accuracy=sum(new['check']['passed'] for old, new in pairs)/len(pairs),
                    delta_pp=sum(delta)/len(delta)*100, paired_bootstrap_95_interval_pp=[boot[49], boot[1949]],
                    regressions=sum(old['check']['passed'] and not new['check']['passed'] for old, new in pairs),
                    base_complete=len(original['records']) == 2*self.cfg['quality_samples'],
                    adapted_complete=len(changed['records']) == 2*self.cfg['quality_samples'])
            result['functional_quality_diagnostic'] = quality
        speed = {}
        for mode in ['base', 'adapted']:
            files = sorted(self.results.glob(f'{mode}-speed-r*.json'))
            records = [r for path in files for r in json.loads(path.read_text())['records']]
            if records:
                seconds = sum(r['spec_seconds'] for r in records)
                speed[mode] = dict(spec_tokens_per_second=sum(r['spec_tokens'] for r in records)/seconds,
                    timed_runs=len(records), repeats_completed=len(files),
                    exact_ar_spec_matches=sum(r['identical'] for r in records),
                    spec_output_tokens=sum(r['spec_tokens'] for r in records),
                    workload_ids=sorted({r['id'] for r in records}))
        if len(speed) == 2:
            speed['adapted_over_base_throughput_ratio'] = speed['adapted']['spec_tokens_per_second']/speed['base']['spec_tokens_per_second']
            speed['same_workload_ids'] = speed['base']['workload_ids'] == speed['adapted']['workload_ids']
        result['speed'] = speed
        return result

    def run(self):
        checks = preflight()
        common.write_json(self.results/'preflight.json', checks)
        if checks['errors']:
            self.stage('failed-preflight', errors=checks['errors']); self.report()
            return 1
        if not self.wait_gpu():
            self.report(); return 1
        self.started = time.time()
        self.deadline = min(self.started + self.cfg['maximum_total_hours']*3600,
                            self.cfg.get('absolute_deadline_unix', float('inf')))
        training_deadline = self.deadline-self.cfg['final_evaluation_reserve_minutes']*60
        self.stage('starting-experiment')
        if not self.command('gpu-smoke', ['scripts/mdpd_training.py', '--config', self.config_path,
                     '--smoke', '--deadline-unix', str(min(training_deadline, time.time()+600))], 650):
            self.stage('failed-gpu-smoke'); self.report(); return 1
        self.command('training', ['scripts/mdpd_training.py', '--config', self.config_path,
                     '--deadline-unix', str(training_deadline)], training_deadline-time.time()+30)
        choice = common.MODELS/'target-drift'/self.name/'best-checkpoint.json'
        if not choice.exists():
            self.stage('failed-no-checkpoint'); self.report(); return 1
        selected = json.loads(choice.read_text()); self.selected = selected['path']
        common.write_json(self.results/'selected-checkpoint.json', selected)
        # Always identify whether diagnostics use trained weights or the zero-step fallback.
        samples = str(self.cfg['quality_samples'])
        self.command('distribution-drift', ['scripts/evaluate_drift.py', '--adapter', self.selected,
            '--limit', samples, '--generation-limit', '12', '--output', str(self.results/'distribution-drift.json')], 1200)
        workload = self.prepare_speed_workload()
        # Alternate entire base/adapted timing jobs and retain every repetition.
        for repeat in range(self.cfg['benchmark_repeats']):
            for mode in (['base', 'adapted'] if repeat % 2 == 0 else ['adapted', 'base']):
                adapter = ['--adapter', self.selected] if mode == 'adapted' else []
                self.command(f'{mode}-speed-r{repeat}', ['scripts/benchmark_speculation.py', *adapter,
                    '--limit', str(self.cfg['benchmark_prompts']), '--repeats', '1',
                    '--max-new-tokens', str(self.cfg['benchmark_max_new_tokens']),
                    '--prompts-file', str(workload),
                    '--output', str(self.results/f'{mode}-speed-r{repeat}.json')], 900)
        for mode in ['base', 'adapted']:
            adapter = ['--adapter', self.selected] if mode == 'adapted' else []
            self.command(mode+'-functional', ['scripts/mdpd_functional_eval.py', *adapter,
                '--limit', samples, '--max-new-tokens', '2048',
                '--output', str(self.results/f'{mode}-functional.json')], 1200)
        for mode in ['base', 'adapted']:
            adapter = ['--adapter', self.selected] if mode == 'adapted' else []
            self.command(mode+'-quality', ['scripts/evaluate_quality.py', *adapter, '--limit', samples,
                         '--output', str(self.results/f'{mode}-quality.json')], 1200)
        self.report()
        self.stage('complete' if all(j['status'] == 'complete' for j in self.jobs) else 'complete-with-failed-or-skipped-jobs',
                   report=str(self.results/'report.md'), quality_budget_certified=False)
        return 0

    def prepare_speed_workload(self):
        # Spread the small timing workload across math, code, and general language.
        from datasets import Dataset
        rows = [json.loads(line) for line in (common.DATA/'drift-prompts.jsonl').read_text().splitlines() if line]
        groups = {domain:[r for r in rows if r['domain'] == domain] for domain in ['math', 'code']}
        manifest = json.loads((common.DATA/'dataset-manifest.json').read_text())
        revision = manifest['mt-bench']['revision']
        files = [p for p in (common.DATA/'hf/datasets').rglob('mt_bench_prompts-train.arrow') if revision in p.parts]
        if len(files) != 1:
            raise RuntimeError('Pinned MT-Bench cache is unavailable for final timing')
        dataset = Dataset.from_file(str(files[0]))
        groups['general'] = [dict(id=f'mt-bench:{i}:turn1', domain='general', prompt=row['prompt'][0])
                             for i, row in enumerate(dataset)]
        balanced = []
        for i in range(self.cfg['benchmark_prompts']):
            domain = ['math', 'code', 'general'][i % 3]
            balanced.append(groups[domain][i//3])
        path = self.results/'speed-prompts.jsonl'
        path.write_text(''.join(json.dumps(row)+'\n' for row in balanced))
        return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/mdpd-overnight.json')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--resume-wait', action='store_true', help='Resume only a queue that never started GPU work')
    args = parser.parse_args()
    if args.preflight_only:
        checks = preflight(); print(json.dumps(checks, indent=2))
        return int(bool(checks['errors']))
    run = Overnight(args.config, args.resume_wait)
    try:
        return run.run()
    except BaseException as error:
        run.stage('failed', error=repr(error)); run.report()
        raise


if __name__ == '__main__':
    sys.exit(main())
