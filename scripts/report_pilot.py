"""Summarize a completed pilot without certifying the full quality budget."""
import common
import json

root = common.ROOT / 'results/pilot'
base = json.loads((root / 'base-quality-32.json').read_text())
adapted = json.loads((root / 'adapter-quality-32.json').read_text())
for key in ('config', 'dataset_revisions', 'versions', 'smoke_limit'):
    if base['target_drift'][key] != adapted['target_drift'][key]:
        raise ValueError(f'Evaluation settings differ: {key}')
if set(base['results']) != set(adapted['results']):
    raise ValueError('Task sets differ')
for task in base['samples']:
    def identities(result):
        return sorted((r['doc_id'], r['filter'], r['doc_hash'],
                       r['prompt_hash'], r['target_hash'])
                      for r in result['samples'][task])
    if identities(base) != identities(adapted):
        raise ValueError(f'Evaluation samples differ: {task}')

metrics = []
for task, values in base['results'].items():
    for key, value in values.items():
        if key.split(',')[0] in ('acc', 'acc_norm', 'exact_match'):
            changed = adapted['results'][task][key]
            metrics.append(dict(task=task, metric=key, baseline=value,
                                adapted=changed, change_pp=100*(changed-value)))
checkpoint = (common.ROOT / 'checkpoints/margin-kl-pilot').resolve()
load = lambda path: json.loads(path.read_text())
drift = load(root / 'adapter-drift.json')
report = dict(
    checkpoint=str(checkpoint),
    training=load(checkpoint / 'training-config.json'),
    collection=load(common.DATA / 'training/collection-summary.json'),
    validation_before=load(checkpoint / 'validation-before.json'),
    validation_after=load(checkpoint / 'validation-after.json'),
    quality_metrics=metrics,
    drift=drift['summary'],
    generation_checks=dict(examples=len(drift['generations']),
                           identical=sum(r['identical'] for r in drift['generations'])),
    quality_budget_verified=False,
    note='Matched 32-example diagnostics only. A single changed correct answer '
         'is 3.125 percentage points. These runs cannot establish the 1 pp '
         'full-benchmark budget. Adapted-model speed has not been measured.')
common.write_json(root / 'summary.json', report)
lines = ['# Initial margin + KL LoRA pilot', '',
         f"Checkpoint: `{checkpoint}`", '',
         '| Task | Metric | Original (%) | Adapted (%) | Change (pp) |',
         '|---|---|---:|---:|---:|']
for row in metrics:
    lines.append(f"| {row['task']} | {row['metric']} | "
                 f"{100*row['baseline']:.2f} | {100*row['adapted']:.2f} | "
                 f"{row['change_pp']:+.2f} |")
lines.extend(['', report['note'], '',
              'Rejection validation and per-domain distribution drift are '
              'in summary.json; per-example outputs remain in the source JSONs.'])
(root / 'report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(report, indent=2))
