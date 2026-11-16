"""Cache evaluation datasets; create deterministic held-out drift contexts.

Never use these benchmark test/validation examples to train LoRA or select
rejection examples. Use separate training prompts for rollouts and replay.
"""
import common
import json
from datasets import load_dataset
from huggingface_hub import HfApi

SPECS = {
    'gsm8k': ('openai/gsm8k', 'main', 'test'),
    'arc': ('allenai/ai2_arc', 'ARC-Challenge', 'test'),
    'hellaswag': ('Rowan/hellaswag', 'default', 'validation'),
    'winogrande': ('allenai/winogrande', 'winogrande_xl', 'validation'),
    'mbpp': ('google-research-datasets/mbpp', 'sanitized', 'test'),
    'wikitext': ('Salesforce/wikitext', 'wikitext-2-raw-v1', 'test'),
}
common.DATA.mkdir(parents=True, exist_ok=True)
manifest_path = common.DATA / 'dataset-manifest.json'
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
loaded = {}
api = HfApi()
for name, (repo, config, split) in SPECS.items():
    revision = manifest.get(name, {}).get('revision') or api.dataset_info(repo).sha
    print(f'Preparing {name} @ {revision}', flush=True)
    ds = load_dataset(repo, config, revision=revision, cache_dir=str(common.DATA / 'hf/datasets'))[split]
    destination = common.DATA / name
    if not destination.exists():
        ds.save_to_disk(str(destination))
    manifest[name] = dict(repo=repo, config=config, split=split, revision=revision, rows=len(ds), fingerprint=ds._fingerprint)
    common.write_json(manifest_path, manifest)
    loaded[name] = ds

contexts, prompts = [], []
for i, row in enumerate(loaded['wikitext']):
    text = row['text'].strip()
    if len(text) >= 300:
        contexts.append(dict(id=f'wikitext:{i}', domain='language', text=text))
        if sum(c['domain']=='language' for c in contexts) == 64:
            break
for i, row in enumerate(loaded['gsm8k'].select(range(32))):
    contexts.append(dict(id=f'gsm8k:{i}', domain='math', text=row['question']+'\n'+row['answer']))
    prompts.append(dict(id=f'gsm8k:{i}', domain='math', prompt=row['question']))
for i, row in enumerate(loaded['mbpp'].select(range(32))):
    contexts.append(dict(id=f'mbpp:{i}', domain='code', text=row['prompt']+'\n'+row['code']))
    prompts.append(dict(id=f'mbpp:{i}', domain='code', prompt='Write Python code for this task:\n'+row['prompt']))
for name, rows in [('contexts',contexts),('prompts',prompts)]:
    (common.DATA / f'drift-{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
print(f'Ready: {len(contexts)} contexts and {len(prompts)} prompts in {common.DATA}', flush=True)
