"""Compare acceptance length (tokens per round) of two official DFlash runs on one GPU.

vd-v1 addition: verifier rounds per prompt and output length are compared too
(rounds ratio < 1 is fewer rounds for the same prompts; a relaxed verifier can
raise tokens per round and lengthen completions at the same time).

Speed is not compared. Prompts are paired by index and resampled together.
The gate statistic is pooled tokens per round: sum of accepted tokens over
sum of rounds, taken over all prompts of all datasets.
"""
import common
import argparse
import json
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--baseline-dir', required=True)
p.add_argument('--adapted-dir', required=True)
p.add_argument('--output')
p.add_argument('--resamples', type=int, default=2000)
a = p.parse_args()
base, adapted = common.ROOT / a.baseline_dir, common.ROOT / a.adapted_dir
b = json.loads((base / 'summary.json').read_text())
c = json.loads((adapted / 'summary.json').read_text())
for key in ('upstream_revision', 'temperature', 'enable_thinking', 'block_size', 'gpu', 'versions', 'dataset_revisions'):
    if b['metadata'][key] != c['metadata'][key]:
        raise ValueError(f'Benchmark metadata differ: {key}')
for key in ('datasets', 'samples', 'max_new_tokens'):
    if b['metadata']['settings'][key] != c['metadata']['settings'][key]:
        raise ValueError(f'Benchmark settings differ: {key}')
rng = np.random.default_rng(42)
per_dataset, groups_all = {}, []
for name in b['metadata']['settings']['datasets']:
    runs = [[r for r in json.loads((root / f'{name}.json').read_text())['records'] if r['mode'] == 'dflash'] for root in (base, adapted)]
    prompts = [json.loads((root / f'{name}-prompts.json').read_text()) for root in (base, adapted)]
    if prompts[0] != prompts[1] or len(runs[0]) != len(runs[1]):
        raise ValueError(f'Prompt or turn counts differ: {name}')
    rows, offset = [], 0
    for prompt in prompts[0]:
        turns = len(prompt['turns'])
        rows.append([sum(sum(r['acceptance_lengths']) for r in runs[0][offset:offset + turns]),
                     sum(len(r['acceptance_lengths']) for r in runs[0][offset:offset + turns]),
                     sum(sum(r['acceptance_lengths']) for r in runs[1][offset:offset + turns]),
                     sum(len(r['acceptance_lengths']) for r in runs[1][offset:offset + turns]),
                     sum(r['output_tokens'] for r in runs[0][offset:offset + turns]),
                     sum(r['output_tokens'] for r in runs[1][offset:offset + turns])])
        offset += turns
    rows = np.asarray(rows, dtype=float)
    groups_all.append(rows)

    def ratio(x):
        return (x[:, 2].sum() / x[:, 3].sum()) / (x[:, 0].sum() / x[:, 1].sum())
    def rounds_ratio(x):
        return x[:, 3].sum() / x[:, 1].sum()

    def length_ratio(x):
        return x[:, 5].sum() / x[:, 4].sum()
    idx = rng.integers(0, len(rows), size=(a.resamples, len(rows)))
    boot = np.array([ratio(rows[i]) for i in idx])
    boot_rounds = np.array([rounds_ratio(rows[i]) for i in idx])
    boot_len = np.array([length_ratio(rows[i]) for i in idx])
    per_dataset[name] = dict(prompts=len(rows), baseline_tokens_per_round=rows[:, 0].sum() / rows[:, 1].sum(),
                             adapted_tokens_per_round=rows[:, 2].sum() / rows[:, 3].sum(), ratio=ratio(rows),
                             ci95=np.quantile(boot, [.025, .975]).tolist(),
                             baseline_rounds=int(rows[:, 1].sum()), adapted_rounds=int(rows[:, 3].sum()),
                             rounds_ratio=rounds_ratio(rows), rounds_ci95=np.quantile(boot_rounds, [.025, .975]).tolist(),
                             baseline_output_tokens=int(rows[:, 4].sum()), adapted_output_tokens=int(rows[:, 5].sum()),
                             length_ratio=length_ratio(rows), length_ci95=np.quantile(boot_len, [.025, .975]).tolist())
pooled = np.concatenate(groups_all)
idx = rng.integers(0, len(pooled), size=(a.resamples, len(pooled)))
boot = np.array([(pooled[i][:, 2].sum() / pooled[i][:, 3].sum()) / (pooled[i][:, 0].sum() / pooled[i][:, 1].sum()) for i in idx])
boot_rounds = np.array([pooled[i][:, 3].sum() / pooled[i][:, 1].sum() for i in idx])
boot_len = np.array([pooled[i][:, 5].sum() / pooled[i][:, 4].sum() for i in idx])
result = dict(baseline=str(base), adapted=str(adapted), per_dataset=per_dataset,
              pooled=dict(prompts=len(pooled), baseline_tokens_per_round=pooled[:, 0].sum() / pooled[:, 1].sum(),
                          adapted_tokens_per_round=pooled[:, 2].sum() / pooled[:, 3].sum(),
                          ratio=(pooled[:, 2].sum() / pooled[:, 3].sum()) / (pooled[:, 0].sum() / pooled[:, 1].sum()),
                          ci95=np.quantile(boot, [.025, .975]).tolist(),
                          rounds_ratio=pooled[:, 3].sum() / pooled[:, 1].sum(),
                          rounds_ci95=np.quantile(boot_rounds, [.025, .975]).tolist(),
                          length_ratio=pooled[:, 5].sum() / pooled[:, 4].sum(),
                          length_ci95=np.quantile(boot_len, [.025, .975]).tolist()),
              note='Tokens per round include the target-provided token. Bootstrap resamples prompts; conversations stay whole.')
if a.output:
    common.write_json(common.ROOT / a.output, result)
print(json.dumps(result, indent=2))
