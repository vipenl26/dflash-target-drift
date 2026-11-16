"""Run the unmodified official DFlash evaluator with durable metric capture.

The upstream source is pinned; hooks redirect its dataset cache and save metrics
without changing its decoder or reported decoding speedup calculation.
"""
import common
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version

UPSTREAM=common.ROOT/'third_party/dflash'
sys.path.insert(0,str(UPSTREAM))
from dflash import benchmark as official
from dflash import model as official_model
import numpy as np
import torch
import admission as ADM

p=argparse.ArgumentParser()
p.add_argument('--datasets',nargs='+',default=['gsm8k','math500','humaneval','mbpp','mt-bench'])
p.add_argument('--samples',type=int,default=32)
p.add_argument('--max-new-tokens',type=int,default=512)
p.add_argument('--output-dir',default='results/dflash-baseline')
p.add_argument('--adapter',help='Merge this local LoRA adapter into the target before timing')
p.add_argument('--reference-dir',help='Require the same selected prompts as this saved baseline')
p.add_argument('--draft',help='Trained drafter directory (co-align stages) instead of the pinned drafter')
p.add_argument('--admission',help='vd-v1 admission config JSON (verifier drift); omit for strict verification')
p.add_argument('--judge',help='vd-v1 judge spec JSON used by the admission rule')
a=p.parse_args()
if min(a.samples,a.max_new_tokens)<1:p.error('counts must be positive')
output=common.ROOT/a.output_dir
if any(output.glob('*.json')):
    p.error(f'Refusing to overwrite an existing benchmark: {output}')
output.mkdir(parents=True,exist_ok=True)
adapter=(common.ROOT/a.adapter).resolve() if a.adapter else None
if adapter and not (adapter/'adapter_model.safetensors').exists():
    p.error(f'Adapter weights missing: {adapter}')
reference=(common.ROOT/a.reference_dir).resolve() if a.reference_dir else None
draft_dir=(common.ROOT/a.draft).resolve() if a.draft else common.DRAFT
if a.draft and not (draft_dir/'model.safetensors').exists():
    p.error(f'Drafter weights missing: {draft_dir}')
hook=None
if a.admission:
    admission_cfg=ADM.AdmissionConfig.from_file(common.ROOT/a.admission)
    judge=ADM.judge_from_spec(str(common.ROOT/a.judge)) if a.judge else None
    token_class=None
    if judge is not None:
        from transformers import AutoTokenizer
        token_class=ADM.token_class_fn(AutoTokenizer.from_pretrained(str(common.BASE)))
    hook=ADM.AdmissionHook(admission_cfg,judge,token_class)
elif a.judge:
    p.error('--judge needs --admission')
manifest=json.loads((common.DATA/'dataset-manifest.json').read_text())
revision=common.vendor_revision()
metadata=dict(upstream_repo='https://github.com/z-lab/dflash',upstream_revision=revision,
    target=common.model_source('Qwen3-4B'),
    drafter=common.model_source('Qwen3-4B-DFlash-b16'),
    settings=vars(a),temperature=0,enable_thinking=False,block_size=16,
    gpu=torch.cuda.get_device_name(0),versions={x:version(x) for x in ['torch','transformers','datasets']},
    timing_note='Official decode timing excludes target prefill and first draft prefill; full wall time is also captured. Acceptance length includes one target-provided token. Final blocks may extend beyond the output cap.',
    dataset_revisions={name:manifest[name]['revision'] for name in a.datasets})
metadata['adapter']=dict(path=str(adapter),sha256=hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest(),
    merge='PEFT safe_merge into BF16 target weights in memory before timing; no PEFT layers during decoding') if adapter else None
metadata['trained_drafter']=dict(path=str(draft_dir),sha256=hashlib.sha256((draft_dir/'model.safetensors').read_bytes()).hexdigest(),
    record=json.loads((draft_dir/'training-record.json').read_text()) if (draft_dir/'training-record.json').exists() else None) if a.draft else None
metadata['attention_implementation']='sdpa'
metadata['admission']=dict(config=admission_cfg.to_dict(),config_file=a.admission,judge_file=a.judge,
    note='vd-v1 verifier drift: the official decoder admits draft tokens by this rule; outputs are not the strict outputs') if hook else None
common.write_json(output/'manifest.json',metadata)
official._get_transformers_attn_impl=lambda: 'sdpa'
if adapter:
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    original_loader=AutoModelForCausalLM.from_pretrained
    def load_merged_target(*args,**kwargs):
        target=original_loader(*args,**kwargs)
        adapted=PeftModel.from_pretrained(target,adapter,is_trainable=False)
        names=[name for name,_ in adapted.named_parameters() if '.lora_' in name]
        # Every LoRA parameter must sit in a layer and module the adapter configuration declares.
        cfg=json.loads((adapter/'adapter_config.json').read_text())
        layers=cfg.get('layers_to_transform') or list(range(len(target.model.layers)))
        modules=list(cfg['target_modules'])
        assert names and len(names)==2*len(layers)*len(modules) and all(any(f'.layers.{i}.' in name for i in layers) and
            any(f'.{module}.' in name for module in modules) for name in names), (len(names), layers, modules)
        metadata['adapter']['lora_scope']=dict(layers=layers,modules=modules,parameters=len(names))
        common.write_json(output/'manifest.json',metadata)
        merged=adapted.merge_and_unload(safe_merge=True).eval()
        assert not any('.lora_' in name for name,_ in merged.named_parameters())
        return merged
    AutoModelForCausalLM.from_pretrained=staticmethod(load_merged_target)
official.CACHE_DIR=common.DATA/'dflash-cache'
official.CACHE_DIR.mkdir(parents=True,exist_ok=True)
for name in a.datasets:
    official.DATASETS[name]['load_kwargs'].update(revision=manifest[name]['revision'],cache_dir=str(common.DATA/'hf/datasets'))
    # A cache is valid only for its recorded pinned revision.
    sidecar=official.CACHE_DIR/f'{name}.revision'
    cached=official.CACHE_DIR/f'{name}.jsonl'
    if cached.exists() and (not sidecar.exists() or sidecar.read_text().strip()!=manifest[name]['revision']):
        cached.unlink()
    official.load_and_process_dataset(name)
    sidecar.write_text(manifest[name]['revision'])

original_generate=official_model.dflash_generate
original_summary=official._print_decode_summary
original_limit=official._limit_dataset
records=[]
context={}
last_baseline=None

def capture_generate(*args,**kwargs):
    global last_baseline
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    generate=original_generate
    if hook is not None and kwargs.get('return_stats') and kwargs.get('block_size',16)>1:
        hook.reset()
        kwargs=dict(kwargs,admission=hook)
        generate=ADM.generate_with_admission  # the pinned decoder plus the admission rule (vendored source untouched)
    result=generate(*args,**kwargs)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    if kwargs.get('return_stats'):
        bs=kwargs.get('block_size',16)
        ids=result.output_ids[0,result.num_input_tokens:].tolist()
        record=dict(mode='ar' if bs==1 else 'dflash',input_tokens=result.num_input_tokens,
            output_tokens=result.num_output_tokens,output_ids=ids,
            input_hash=hashlib.sha256(kwargs['input_ids'].cpu().numpy().tobytes()).hexdigest(),
            full_seconds=elapsed,time_to_first_token_seconds=result.time_to_first_token,
            official_tpot_seconds=result.time_per_output_token,
            full_tokens_per_second=result.num_output_tokens/elapsed,
            acceptance_lengths=result.acceptance_lengths,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        if hook is not None and bs>1:
            record['admission']=ADM.admission_summary(hook.rounds,result.num_output_tokens)
            record['admissions']=[dict(start=r['start'],admissions=r['admissions']) for r in hook.rounds if r['admissions']]
        if bs==1:last_baseline=ids
        else:
            record['matches_ar']=ids==last_baseline
            diffs=[i for i,(x,y) in enumerate(zip(ids,last_baseline)) if x!=y]
            record['first_difference']=diffs[0] if diffs else (min(len(ids),len(last_baseline)) if len(ids)!=len(last_baseline) else None)
        records.append(record)
        common.write_json(output/f"{context['dataset']}-progress.json",dict(stage='running',completed_turns=len(records)//2,dataset=context['dataset'],settings=vars(a)))
    return result

def capture_limit(dataset,count):
    selected=original_limit(dataset,count)
    if reference:
        expected=json.loads((reference/f"{context['dataset']}-prompts.json").read_text())
        if selected!=expected:
            raise ValueError(f"Selected prompts differ from the reference: {context['dataset']}")
    common.write_json(output/f"{context['dataset']}-prompts.json",selected)
    return selected

def capture_summary(responses,block_size):
    original_summary(responses,block_size)
    ar_tpot=float(np.mean([r[1].time_per_output_token for r in responses]))
    df_tpot=float(np.mean([r[block_size].time_per_output_token for r in responses]))
    all_lengths=[x for r in responses for x in r[block_size].acceptance_lengths]
    interior=[x for r in responses for x in r[block_size].acceptance_lengths[:-1]]
    ar=[r for r in records if r['mode']=='ar']
    df=[r for r in records if r['mode']=='dflash']
    ar_full=sum(r['full_seconds'] for r in ar)
    df_full=sum(r['full_seconds'] for r in df)
    adm=[r['admission'] for r in df if r.get('admission')]
    adm_committed=sum(x['committed_tokens'] for x in adm)
    summary=dict(dataset=context['dataset'],prompts=min(a.samples,len(official.load_and_process_dataset(context['dataset']))),
        evaluated_turns=len(responses),baseline_decode_tokens_per_second=1/ar_tpot,
        dflash_decode_tokens_per_second=1/df_tpot,decode_speedup=ar_tpot/df_tpot,
        baseline_decode_ms_per_token=1000*ar_tpot,dflash_decode_ms_per_token=1000*df_tpot,
        baseline_full_tokens_per_second=sum(r['output_tokens'] for r in ar)/ar_full,
        dflash_full_tokens_per_second=sum(r['output_tokens'] for r in df)/df_full,
        full_wall_time_speedup=ar_full/df_full,
        official_mean_acceptance_length=float(np.mean([np.mean(r[block_size].acceptance_lengths) for r in responses])),
        acceptance_histogram={str(i):all_lengths.count(i)/len(all_lengths) for i in range(block_size+1)},
        interior_mean_accepted_draft_tokens=float(np.mean(interior))-1 if interior else None,
        interior_draft_prefix_acceptance_rate=(float(np.mean(interior))-1)/15 if interior else None,
        interior_full_block_acceptance_rate=interior.count(16)/len(interior) if interior else None,
        equivalent_turns=sum(r['matches_ar'] for r in df),equivalence_checked_turns=len(df),
        baseline_output_tokens=sum(r['output_tokens'] for r in ar),dflash_output_tokens=sum(r['output_tokens'] for r in df),
        dflash_verifier_rounds=sum(len(r['acceptance_lengths']) for r in df),
        output_length_ratio_vs_ar=(sum(r['output_tokens'] for r in df)/sum(r['output_tokens'] for r in ar)) if ar else None,
        admissions_per_100=(100*sum(x['admissions'] for x in adm)/adm_committed) if adm_committed else None,
        kl_eq_per_token=(sum(x['kl_eq_per_token']*x['committed_tokens'] for x in adm)/adm_committed) if adm_committed else None,
        max_peak_allocated_gib=max(r['peak_allocated_gib'] for r in records))
    common.write_json(output/f"{context['dataset']}.json",dict(metadata=metadata,summary=summary,records=records))
    common.write_json(output/f"{context['dataset']}-progress.json",dict(stage='complete',summary=summary))
    print(json.dumps(summary,indent=2),flush=True)

official_model.dflash_generate=capture_generate
official._print_decode_summary=capture_summary
official._limit_dataset=capture_limit
# Warm both paths before each dataset to exclude first-use initialization.
# The hook delegates to the same official decoder and does not capture warmups.
# Upstream imports loaders inside its function: warmup inside the first timed hook
# would pollute timing, so invoke original_generate once per mode before timing.
warmed=set()
def warm_then_capture(*args,**kwargs):
    if kwargs.get('return_stats'):
        key=(context['dataset'],kwargs.get('block_size',16))
        if key not in warmed:
            warm=dict(kwargs,max_new_tokens=min(64,a.max_new_tokens),return_stats=False)
            original_generate(*args,**warm)
            warmed.add(key)
    return capture_generate(*args,**kwargs)
official_model.dflash_generate=warm_then_capture

for name in a.datasets:
    context['dataset']=name
    records.clear()
    last_baseline=None
    print(f'\nDATASET {name}',flush=True)
    args=argparse.Namespace(model=str(common.BASE),draft_model=str(draft_dir),dataset=name,
        block_size=16,max_samples=a.samples,max_new_tokens=a.max_new_tokens,
        temperature=0.,enable_thinking=False,backend='transformers')
    official._run_transformers(args)
    gc.collect()
    torch.cuda.empty_cache()
    print('GPU bytes still allocated after dataset cleanup:',torch.cuda.memory_allocated(),flush=True)

summaries=[json.loads((output/f'{name}.json').read_text())['summary'] for name in a.datasets]
common.write_json(output/'summary.json',dict(metadata=metadata,datasets=summaries))
print('Benchmark complete:',output/'summary.json',flush=True)
