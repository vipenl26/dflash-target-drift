"""Compare matched original and adapted DFlash throughput measurements."""
import common
import argparse
import csv
import json
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--baseline-dir',default='results/dflash-baseline')
p.add_argument('--adapted-dir',default='results/dflash-continued-256')
a=p.parse_args()
base=common.ROOT/a.baseline_dir
adapted=common.ROOT/a.adapted_dir
b=json.loads((base/'summary.json').read_text())
c=json.loads((adapted/'summary.json').read_text())
for key in ('upstream_revision','target','drafter','temperature','enable_thinking',
            'block_size','gpu','versions','dataset_revisions'):
    if b['metadata'][key]!=c['metadata'][key]:
        raise ValueError(f'Benchmark metadata differ: {key}')
for key in ('datasets','samples','max_new_tokens'):
    if b['metadata']['settings'][key]!=c['metadata']['settings'][key]:
        raise ValueError(f'Benchmark settings differ: {key}')
if not c['metadata'].get('adapter'):
    raise ValueError('Adapted run has no recorded adapter')
base_summaries={s['dataset']:s for s in b['datasets']}
rows=[]
totals=np.zeros(6)
pooled_samples=np.zeros((2000,6))
rng=np.random.default_rng(42)
for changed in c['datasets']:
    name=changed['dataset']
    original=base_summaries[name]
    records=[json.loads((root/f'{name}.json').read_text())['records'] for root in (base,adapted)]
    prompts=[json.loads((root/f'{name}-prompts.json').read_text()) for root in (base,adapted)]
    if prompts[0]!=prompts[1] or len(records[0])!=len(records[1]):
        raise ValueError(f'Prompt/turn counts differ: {name}')
    df=[[r for r in run if r['mode']=='dflash'] for run in records]
    ar=[[r for r in run if r['mode']=='ar'] for run in records]
    same=[x['input_hash']==y['input_hash'] for x,y in zip(df[0],df[1])]
    if name!='mt-bench' and not all(same):
        raise ValueError(f'Static input prefixes differ: {name}')
    if any(x['input_hash']!=y['input_hash'] for xs,ys in zip(ar,df) for x,y in zip(xs,ys)):
        raise ValueError(f'AR/DFlash input prefixes differ within a run: {name}')
    groups=[]
    offset=0
    for prompt in prompts[0]:
        turns=len(prompt['turns'])
        old=df[0][offset:offset+turns];new=df[1][offset:offset+turns]
        if not same[offset]:
            raise ValueError(f'First-turn input differs: {name}')
        groups.append([sum(x['official_tpot_seconds'] for x in old),
                       sum(x['official_tpot_seconds'] for x in new),
                       sum(x['full_seconds'] for x in old),
                       sum(x['full_seconds'] for x in new),
                       sum(x['output_tokens'] for x in old),
                       sum(x['output_tokens'] for x in new)])
        offset+=turns
    if offset!=len(df[0]):
        raise ValueError(f'Conversation grouping differs: {name}')
    groups=np.asarray(groups)
    sampled=groups[rng.integers(0,len(groups),size=(2000,len(groups)))].sum(axis=1)
    totals+=groups.sum(axis=0)
    pooled_samples+=sampled
    decode=sampled[:,0]/sampled[:,1]
    full=(sampled[:,5]/sampled[:,3])/(sampled[:,4]/sampled[:,2])
    decode_ci=np.quantile(decode,[.025,.975]).tolist()
    full_ci=np.quantile(full,[.025,.975]).tolist()
    ratio=changed['dflash_full_tokens_per_second']/original['dflash_full_tokens_per_second']
    row=dict(dataset=name,prompts=len(prompts[0]),turns=len(df[0]),
             original_dflash_decode_tok_s=original['dflash_decode_tokens_per_second'],
             adapted_dflash_decode_tok_s=changed['dflash_decode_tokens_per_second'],
             decode_change_percent=100*(changed['dflash_decode_tokens_per_second']/original['dflash_decode_tokens_per_second']-1),
             original_dflash_full_tok_s=original['dflash_full_tokens_per_second'],
             adapted_dflash_full_tok_s=changed['dflash_full_tokens_per_second'],
             full_throughput_change_percent=100*(ratio-1),
             full_throughput_ratio_ci_low=full_ci[0],full_throughput_ratio_ci_high=full_ci[1],
             decode_ratio_ci_low=decode_ci[0],decode_ratio_ci_high=decode_ci[1],
             original_speedup_vs_ar=original['decode_speedup'],
             adapted_speedup_vs_ar=changed['decode_speedup'],
             original_mean_committed_tokens=original['official_mean_acceptance_length'],
             adapted_mean_committed_tokens=changed['official_mean_acceptance_length'],
             original_interior_accepted_draft_tokens=original['interior_mean_accepted_draft_tokens'],
             adapted_interior_accepted_draft_tokens=changed['interior_mean_accepted_draft_tokens'],
             same_input_turns=sum(same),
             identical_ar_outputs_on_same_inputs=sum(eq and x['output_ids']==y['output_ids'] for eq,x,y in zip(same,ar[0],ar[1])),
             identical_dflash_outputs_on_same_inputs=sum(eq and x['output_ids']==y['output_ids'] for eq,x,y in zip(same,df[0],df[1])))
    rows.append(row)
aggregate_old=totals[4]/totals[2]
aggregate_new=totals[5]/totals[3]
aggregate_samples=(pooled_samples[:,5]/pooled_samples[:,3])/(pooled_samples[:,4]/pooled_samples[:,2])
aggregate_ci=np.quantile(aggregate_samples,[.025,.975]).tolist()
report=dict(baseline=str(base),adapted=str(adapted),adapter=c['metadata']['adapter'],datasets=rows,
            aggregate=dict(original_dflash_full_tok_s=aggregate_old,adapted_dflash_full_tok_s=aggregate_new,
                           full_throughput_change_percent=100*(aggregate_new/aggregate_old-1),
                           full_throughput_ratio_ci_low=aggregate_ci[0],full_throughput_ratio_ci_high=aggregate_ci[1],
                           note='Tokens divided by total generation wall time across this sampled five-dataset mix. Bootstrap is stratified by dataset.'),
            note='Changes compare original DFlash against adapted DFlash, not AR against DFlash. '
                 'One timed run per prompt: intervals bootstrap workload conversations, '
                 'not repeated-timing noise. Small differences need repeated timings. '
                 'MT-Bench second turns use each run\'s speculative first-turn history; '
                 'same-input counts disclose differences. Merging into BF16 weights can '
                 'differ numerically from unmerged PEFT inference. These are speed checks, '
                 'not quality certification.')
common.write_json(adapted/'comparison.json',report)
with (adapted/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
lines=['# Original versus continued LoRA DFlash speed','',
       '| Dataset | Original full tok/s | Adapted full tok/s | Change | Original committed/block | Adapted committed/block |',
       '|---|---:|---:|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['dataset']} | {row['original_dflash_full_tok_s']:.2f} | "
                 f"{row['adapted_dflash_full_tok_s']:.2f} | {row['full_throughput_change_percent']:+.2f}% | "
                 f"{row['original_mean_committed_tokens']:.2f} | {row['adapted_mean_committed_tokens']:.2f} |")
lines.extend(['',f"Across this sampled workload mix: {aggregate_old:.2f} → {aggregate_new:.2f} full tok/s "
              f"({report['aggregate']['full_throughput_change_percent']:+.2f}%).",'',report['note']])
if c['metadata'].get('process_note'):
    report['process_note']=c['metadata']['process_note']
    common.write_json(adapted/'comparison.json',report)
    lines.extend(['',report['process_note']])
(adapted/'comparison.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
