import common
import argparse
import csv
import json
import numpy as np
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--input-dir',default='results/dflash-baseline')
a=p.parse_args()
root=common.ROOT/a.input_dir
run=json.loads((root/'summary.json').read_text())
columns=['dataset','prompts','evaluated_turns','baseline_decode_tokens_per_second','dflash_decode_tokens_per_second',
         'decode_speedup','baseline_decode_ms_per_token','dflash_decode_ms_per_token',
         'baseline_full_tokens_per_second','dflash_full_tokens_per_second','full_throughput_speedup',
         'official_mean_acceptance_length','interior_mean_accepted_draft_tokens','interior_draft_prefix_acceptance_rate',
         'interior_full_block_acceptance_rate','equivalent_turns','equivalence_checked_turns','max_peak_allocated_gib',
         'baseline_mean_ttft_ms','dflash_mean_ttft_ms','decode_speedup_ci_low','decode_speedup_ci_high','full_speedup_ci_low','full_speedup_ci_high']
rows=[]
for summary in run['datasets']:
    record=json.loads((root/(summary['dataset']+'.json')).read_text())
    summary['full_throughput_speedup']=summary['dflash_full_tokens_per_second']/summary['baseline_full_tokens_per_second']
    for mode,name in [('ar','baseline'),('dflash','dflash')]:
        turns=[r for r in record['records'] if r['mode']==mode]
        summary[name+'_mean_ttft_ms']=1000*sum(r['time_to_first_token_seconds'] for r in turns)/len(turns)
    prompts=json.loads((root/(summary['dataset']+'-prompts.json')).read_text())
    pairs=list(zip(record['records'][::2],record['records'][1::2]))
    groups=[];offset=0
    for prompt in prompts:
        turns=len(prompt['turns']);chunk=pairs[offset:offset+turns];offset+=turns
        groups.append([sum(ar['official_tpot_seconds'] for ar,df in chunk),
                       sum(df['official_tpot_seconds'] for ar,df in chunk),
                       sum(ar['full_seconds'] for ar,df in chunk),
                       sum(df['full_seconds'] for ar,df in chunk),
                       sum(ar['output_tokens'] for ar,df in chunk),
                       sum(df['output_tokens'] for ar,df in chunk)])
    groups=np.asarray(groups)
    rng=np.random.default_rng(42)
    sampled=groups[rng.integers(0,len(groups),size=(2000,len(groups)))].sum(axis=1)
    decode=sampled[:,0]/sampled[:,1]
    full=(sampled[:,5]/sampled[:,3])/(sampled[:,4]/sampled[:,2])
    summary['decode_speedup_ci_low'],summary['decode_speedup_ci_high']=np.quantile(decode,[.025,.975]).tolist()
    summary['full_speedup_ci_low'],summary['full_speedup_ci_high']=np.quantile(full,[.025,.975]).tolist()
    summary['bootstrap_note']='95% paired bootstrap across sampled conversations (2,000 replicates), not repeated-timing uncertainty.'
    rows.append(summary)
common.write_json(root/'summary.json',run)
with (root/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
settings=run['metadata']['settings']
title='# Adapted Qwen3-4B + DFlash speed check' if run['metadata'].get('adapter') else '# Original Qwen3-4B + DFlash baseline'
text=[title,'',
      'Official upstream evaluator at commit `'+run['metadata']['upstream_revision']+'`.',
      run['metadata']['gpu']+f", BF16, SDPA, batch size 1, greedy, thinking disabled; {settings['samples']} seeded prompts per dataset, {settings['max_new_tokens']}-token output cap.",
      '', '| Dataset | AR decode tok/s | DFlash decode tok/s | Decode speedup | Full throughput speedup | Mean committed tokens / verification | Exact matching turns |',
      '|---|---:|---:|---:|---:|---:|---:|']
for s in rows:
    text.append(f"| {s['dataset']} | {s['baseline_decode_tokens_per_second']:.2f} | {s['dflash_decode_tokens_per_second']:.2f} | {s['decode_speedup']:.2f}× | {s['full_throughput_speedup']:.2f}× | {s['official_mean_acceptance_length']:.2f} | {s['equivalent_turns']}/{s['equivalence_checked_turns']} |")
text+=['','The official decode timer excludes target prefill and the first draft prefill. Full throughput includes the complete generation call. Acceptance length includes one target-provided token, and the upstream terminal block may extend beyond the output cap. Interior acceptance statistics exclude the last block of every response.',
       '', 'MT-Bench uses both turns of each of its 32 selected conversations. Second turns use speculative first-turn responses, following the upstream evaluator.',
       '', 'These are speed/acceptance measurements, not task accuracy or coding pass@1. Exact output mismatches are retained. A preflight diagnostic found BF16 score quantization changing a punctuation-token tie between one-token and block verification.',
       '', 'Per-turn outputs, token counts, timings, peak memory and histograms are in each dataset JSON. Additional metrics are in metrics.csv.']
if run['metadata'].get('adapter'):
    text+=['', 'Adapter: `'+run['metadata']['adapter']['path']+'`.',run['metadata']['adapter']['merge']+'.']
if run['metadata'].get('process_note'):
    text+=['',run['metadata']['process_note']]
(root/'report.md').write_text('\n'.join(text)+'\n')
print((root/'report.md').read_text())
