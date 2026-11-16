"""Finish two remaining datasets in isolated processes and consolidate results."""
import common
import json
import shutil
import subprocess
import sys

root=common.ROOT/'results/dflash-continued-256'
metadata=json.loads((root/'manifest.json').read_text())
for name in ['gsm8k','math500','humaneval']:
    progress=json.loads((root/f'{name}-progress.json').read_text())
    assert progress['stage']=='complete'
for name in ['mbpp','mt-bench']:
    folder=root/'isolated'/name
    common.write_json(root/'run-status.json',dict(stage='running',dataset=name))
    with (common.ROOT/'artifacts'/f'dflash-continued-256-{name}.log').open('w') as log:
        subprocess.run([sys.executable,'-u','scripts/run_dflash_baseline.py',
            '--adapter','checkpoints/margin-kl-continued-256',
            '--reference-dir','results/dflash-baseline','--datasets',name,
            '--samples','32','--max-new-tokens','512','--output-dir',str(folder)],
            cwd=common.ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((folder/f'{name}.json').read_text())
    for key in ['upstream_revision','target','drafter','adapter','temperature',
                'enable_thinking','block_size','gpu','versions']:
        assert result['metadata'][key]==metadata[key],key
    for suffix in ['.json','-prompts.json','-progress.json']:
        shutil.copyfile(folder/f'{name}{suffix}',root/f'{name}{suffix}')
metadata['process_note']='The first process completed GSM8K, MATH-500 and HumanEval, then ran out of memory while loading MBPP before timing it. MBPP and MT-Bench were run in fresh isolated processes with identical warmup and decoder settings. Raw peak allocated memory can include resident models from earlier datasets; it must not be interpreted as a per-model memory comparison.'
summaries=[json.loads((root/f'{name}.json').read_text())['summary'] for name in metadata['settings']['datasets']]
common.write_json(root/'manifest.json',metadata)
common.write_json(root/'summary.json',dict(metadata=metadata,datasets=summaries))
subprocess.run([sys.executable,'scripts/report_baseline.py','--input-dir',str(root)],cwd=common.ROOT,check=True)
subprocess.run([sys.executable,'scripts/compare_dflash_runs.py'],cwd=common.ROOT,check=True)
common.write_json(root/'run-status.json',dict(stage='complete',datasets=metadata['settings']['datasets']))
