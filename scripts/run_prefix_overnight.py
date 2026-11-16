"""Durable, bounded training followed by quality, drift, and DFlash diagnostics."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import common


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


class OvernightRun:
    def __init__(self, config_path):
        self.config_path = str(Path(config_path).resolve())
        self.cfg = json.loads(Path(self.config_path).read_text())
        self.name = self.cfg['run_name']
        self.results = common.ROOT/'results'/self.name
        if self.results.exists():
            raise RuntimeError(f'Refusing to overwrite results: {self.results}')
        self.results.mkdir(parents=True)
        self.started = time.time()
        self.deadline = self.started+self.cfg['maximum_total_hours']*3600
        self.status_path = common.ROOT/'artifacts'/f'{self.name}-status.json'
        self.jobs = []
        self.selected = None
        self.stage('starting')

    def stage(self, stage, **extra):
        record = dict(stage=stage,pid=os.getpid(),run_name=self.name,
            started_utc=utc(self.started),deadline_utc=utc(self.deadline),
            updated_utc=utc(time.time()),config=self.config_path,results=str(self.results),
            selected_checkpoint=self.selected,jobs=self.jobs,**extra)
        temporary=self.status_path.with_suffix('.tmp')
        common.write_json(temporary,record)
        temporary.replace(self.status_path)
        print(json.dumps(record),flush=True)

    def command(self, name, arguments, timeout=None):
        remaining=self.deadline-time.time()
        if remaining<=30:
            self.jobs.append(dict(name=name,status='skipped-deadline'))
            return False
        entry=dict(name=name,status='running',started_utc=utc(time.time()),
            log=str(self.results/f'{name}.log'),command=[sys.executable,*arguments])
        self.jobs.append(entry)
        with Path(entry['log']).open('w') as log:
            process=subprocess.Popen(entry['command'],cwd=common.ROOT,stdout=log,
                stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            entry['pid']=process.pid
            self.stage(name,child_pid=process.pid)
            try:
                code=process.wait(timeout=min(remaining,timeout or remaining))
                entry.update(status='complete' if code==0 else 'failed',returncode=code)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
                entry.update(status='timed-out',returncode=process.returncode)
        entry['finished_utc']=utc(time.time())
        self.stage(name+'-finished')
        return entry['status']=='complete'

    def quality_diagnostic(self):
        baseline=json.loads((self.results/'base-quality-64.json').read_text())
        adapted=json.loads((self.results/'adapted-quality-64.json').read_text())
        for key in ['config','dataset_revisions','versions','smoke_limit']:
            if baseline['target_drift'][key]!=adapted['target_drift'][key]:
                raise ValueError('Quality evaluation settings differ: '+key)
        if baseline['results'].keys()!=adapted['results'].keys():
            raise ValueError('Quality evaluation task sets differ')
        scores=[]
        for task,metrics in baseline['results'].items():
            for metric,value in metrics.items():
                if metric.split(',')[0] in ['acc','acc_norm','exact_match','pass@1']:
                    new=adapted['results'][task][metric]
                    scores.append(dict(task=task,metric=metric,baseline=value,adapted=new,
                        drop_pp=100*(value-new)))
        common.write_json(self.results/'quality-diagnostic.json',dict(metrics=scores,
            samples_per_task=self.cfg['post_quality_samples'],quality_budget_pp=1,
            certifies_quality_budget=False,
            note='Limited paired diagnostic. A 64-example accuracy score changes by 1.5625 percentage points per example. No checkpoint is approved against the one-point budget by this run. Coding pass@1 and MT-Bench judging are not included.'))

    def report(self):
        model=common.MODELS/'target-drift'/self.name
        training_path=common.ROOT/'artifacts'/f'{self.name}-training-status.json'
        training=json.loads(training_path.read_text()) if training_path.exists() else {}
        lines=[f'# Overnight prefix-loss experiment: {self.name}','',
            f'Started: {utc(self.started)}. Deadline: {utc(self.deadline)}.',
            f'Training stage: {training.get("stage","unknown")}; steps: {training.get("step",0)}; stop reason: {training.get("stop_reason","not recorded")}.',
            f'Selected adapter: `{self.selected}`.','',
            'Fresh original Qwen3-4B initialization; frozen DFlash; rank-8 target LoRA in layers 34–35. Full-block prefix alignment plus per-domain mean and upper-tail KL constraints. Train-only prompts are disjoint from fixed validation prompt groups and prior pilot prompts.','',
            'Checkpoint selection uses fixed-block heldout acceptance within measured KL budgets. It does not certify task quality, deployment readiness, or speed improvement.','']
        before=model/'validation-before.json'
        selected=Path(self.selected)/'validation.json' if self.selected else None
        if before.exists() and selected and selected.exists():
            old=json.loads(before.read_text());new=json.loads(selected.read_text())
            lines.append(f'Fixed-block heldout mean accepted draft tokens: {old["mean_accepted_draft_tokens"]:.4f} → {new["mean_accepted_draft_tokens"]:.4f}.')
        lines.extend(['','| Job | Status | Log |','|---|---|---|'])
        lines.extend(f'| {j["name"]} | {j["status"]} | {Path(j.get("log",".")).name} |' for j in self.jobs)
        lines.extend(['','See `quality-diagnostic.json`, `distribution-drift.json`, and `dflash/comparison.md` when those jobs completed. Limited quality samples cannot establish the ≤1 percentage-point budget. All checkpoints remain experimental.'])
        (self.results/'report.md').write_text('\n'.join(lines)+'\n')

    def run(self):
        trained=self.command('training',['scripts/prefix_training.py','--config',self.config_path,
            '--deadline-unix',str(self.deadline)],timeout=
            self.cfg['maximum_total_hours']*3600-self.cfg['final_evaluation_reserve_minutes']*60+300)
        if not trained:
            self.report();self.stage('failed-training');return 1
        best=json.loads((common.MODELS/'target-drift'/self.name/'best-checkpoint.json').read_text())
        self.selected=best['path']
        common.write_json(self.results/'selected-checkpoint.json',best)
        self.command('distribution-drift',['scripts/evaluate_drift.py','--adapter',self.selected,
            '--limit','64','--generation-limit','12','--output',str(self.results/'distribution-drift.json')],timeout=1200)
        limit=str(self.cfg['post_quality_samples'])
        baseline=self.command('base-quality',['scripts/evaluate_quality.py','--limit',limit,
            '--output',str(self.results/'base-quality-64.json')],timeout=1800)
        changed=self.command('adapted-quality',['scripts/evaluate_quality.py','--limit',limit,
            '--adapter',self.selected,'--output',str(self.results/'adapted-quality-64.json')],timeout=1800)
        if baseline and changed: self.quality_diagnostic()
        speed=self.results/'dflash'
        measured=self.command('dflash-speed',['scripts/run_dflash_baseline.py','--adapter',self.selected,
            '--samples','32','--max-new-tokens','512','--reference-dir','results/dflash-baseline',
            '--output-dir',str(speed)],timeout=2400)
        if measured:
            self.command('dflash-report',['scripts/report_baseline.py','--input-dir',str(speed)],timeout=120)
            self.command('dflash-comparison',['scripts/compare_dflash_runs.py',
                '--adapted-dir',str(speed),'--baseline-dir','results/dflash-baseline'],timeout=120)
        self.report()
        self.stage('complete' if all(j['status']=='complete' for j in self.jobs) else 'complete-with-incomplete-diagnostics',
            report=str(self.results/'report.md'),quality_budget_certified=False)
        return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/prefix-overnight.json')
    args=parser.parse_args()
    run=OvernightRun(args.config)
    try: return run.run()
    except BaseException as error:
        run.report();run.stage('failed',error=repr(error));raise


if __name__=='__main__': sys.exit(main())
