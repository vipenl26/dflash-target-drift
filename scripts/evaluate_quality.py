"""Run identical quality evaluations for the base target and a PEFT adapter."""
import common
import argparse
import json
import hashlib
from pathlib import Path
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from importlib.metadata import version

p = argparse.ArgumentParser()
p.add_argument('--adapter', help='Local PEFT adapter directory; omit for the original target')
p.add_argument('--merge-adapter', action='store_true', help='Evaluate merged BF16 inference for this adapter')
p.add_argument('--tasks', nargs='+')
p.add_argument('--limit', type=int, help='Smoke test only; omit for benchmark scores')
p.add_argument('--output', required=True)
a = p.parse_args()
if a.merge_adapter and not a.adapter:
    p.error('--merge-adapter requires --adapter')
cfg = json.loads((common.ROOT / 'configs/evaluation.json').read_text())
kwargs = dict(pretrained=str(common.BASE), tokenizer=str(common.BASE), dtype='bfloat16',
              device='cuda:0', batch_size=1, max_length=cfg['max_length'],
              attn_implementation='sdpa', enable_thinking=False,
              think_end_token='</think>')
if a.adapter:
    kwargs['peft'] = a.adapter
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml
manager = TaskManager()
manifest = json.loads((common.DATA / 'dataset-manifest.json').read_text())
revisions = {v['repo']: v['revision'] for v in manifest.values()}
tasks = []
for name in a.tasks or cfg['tasks']:
    task_config = load_yaml(manager.task_index[name].yaml_path)
    repo = task_config['dataset_path']
    if repo not in revisions:
        raise ValueError(f'Dataset not prepared: {repo}')
    task_config['dataset_kwargs'] = dict(task_config.get('dataset_kwargs') or {},
        revision=revisions[repo], cache_dir=str(common.DATA / 'hf/datasets'))
    tasks.append(task_config)
lm = HFLM(**kwargs)
if a.merge_adapter:
    # HFLM 0.4.13 stores its generation model in _model; the public property
    # unwraps it through Accelerate. Keep all tokenizer/task settings unchanged.
    lm._model = lm.model.merge_and_unload(safe_merge=True).eval()
results = simple_evaluate(model=lm, tasks=tasks, batch_size=1,
    limit=a.limit, apply_chat_template=True, log_samples=True,
    gen_kwargs=dict(do_sample=False, max_gen_toks=cfg['max_gen_toks']),
    random_seed=cfg['seed'], numpy_random_seed=cfg['seed'], torch_random_seed=cfg['seed'],
    fewshot_random_seed=cfg['seed'], bootstrap_iters=1000)
# Retain samples for paired analysis; JSON serialize tuples/NumPy values as needed.
results['target_drift'] = dict(adapter=a.adapter, smoke_limit=a.limit,
    inference='merged_bf16' if a.merge_adapter else 'unmerged_peft' if a.adapter else 'original_bf16',
    evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    config=cfg, dataset_revisions=revisions, versions={m:version(m) for m in ['lm_eval','transformers','peft']})
from lm_eval.utils import handle_non_serializable
out = common.ROOT / a.output
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2, default=handle_non_serializable))
print(make_table(results))
