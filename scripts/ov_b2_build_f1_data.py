"""Overnight 2026-10-29, agent B2, arm F1-oldfull: build the training file from the simple-drift p100 data (CPU).

The selection is the same as the sd-v1-p100 run (scripts/train_sld.py with --selected
results/levers-v1/simple-drift/data/p100.jsonl --general-ce 196, config configs/levers-v1.json):

1. Prompt table: data/<source_run>/prompts.jsonl (source_run of the config) plus
   results/levers-v1/simple-drift/data/extra-prompts.jsonl (table.setdefault, as train_sld.py does).
2. Trajectories of p100.jsonl: skip domain 'general' and rows with chosen_correct false; skip rows longer than
   the config sld.max_context_tokens (prompt + output).
3. General rollouts: random.Random(seed 17).sample of 196 original-target greedy general rollouts of the source
   run (train partition, step 0, not longer than the context limit). This is the first use of that generator in
   train_sld.py, so the sample is the same.

Output: one JSONL line per training sequence (prompt_id, domain, reason, input_ids, output_ids), the format of
scripts/ov_t_train.py --data, and a manifest with counts, token totals and sha256 values.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import common
import levers_train as T

GENERAL_CE = 196


def build(config='configs/levers-v1.json', selected='results/levers-v1/simple-drift/data/p100.jsonl',
          general_ce=GENERAL_CE):
    full = json.loads((common.ROOT / config).read_text())
    cfg = full['sld']
    limit = cfg['max_context_tokens']
    rng = random.Random(full['seed'])
    table = T.load_prompt_table(full['source_run'])
    extra = (common.ROOT / selected).parent / 'extra-prompts.jsonl'
    for line in extra.read_text().splitlines():
        r = json.loads(line)
        table.setdefault(r['id'], r)
    rows, skipped = [], Counter()
    for line in (common.ROOT / selected).read_text().splitlines():
        s = json.loads(line)
        if s['domain'] == 'general':
            skipped['general'] += 1
            continue
        if not s.get('chosen_correct'):
            skipped['not chosen_correct'] += 1
            continue
        row = table[s['prompt_id']]
        if len(row['input_ids']) + len(s['output_ids']) > limit:
            skipped['too long'] += 1
            continue
        rows.append(dict(prompt_id=s['prompt_id'], domain=s['domain'], reason=s['reason'],
                         input_ids=list(row['input_ids']), output_ids=list(s['output_ids'])))
    anchors = [r for r in T.load_rollouts(full['source_run'], ('train',), 0, ('general',))
               if len(r['input_ids']) + len(r['output_ids']) <= limit]
    for r in rng.sample(anchors, min(general_ce, len(anchors))):
        rows.append(dict(prompt_id=r['prompt_id'], domain='general', reason='general-greedy',
                         input_ids=list(r['input_ids']), output_ids=list(r['output_ids'])))
    info = dict(config=config, selected=selected, source_run=full['source_run'], seed=full['seed'],
                max_context_tokens=limit, general_ce=general_ce, rows=len(rows), skipped=dict(skipped),
                counts=dict(Counter(f"{r['domain']}:{r['reason']}" for r in rows)),
                response_tokens=sum(len(r['output_ids']) for r in rows),
                selected_sha256=hashlib.sha256((common.ROOT / selected).read_bytes()).hexdigest(),
                extra_prompts_sha256=hashlib.sha256(extra.read_bytes()).hexdigest(),
                same_as='sd-v1-p100 (train_sld.py --selected p100.jsonl --general-ce 196)')
    return rows, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', required=True, help='output JSONL (the manifest goes next to it)')
    a = p.parse_args(argv)
    rows, info = build()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = ''.join(json.dumps(r) + '\n' for r in rows)
    out.write_text(text)
    info['file'] = out.name
    info['file_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    common.write_json(out.with_name(out.stem + '-manifest.json'), info)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
