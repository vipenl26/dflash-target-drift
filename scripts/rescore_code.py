"""Rescore the code rows of saved eval_levers outputs in the bwrap sandbox.

Hosts without bwrap (praj) save code outputs unscored (correct=None). This
script decodes the saved greedy outputs, runs the tests through
mdpd_checks.check_answer (isolated), and pairs each adapted file with its
reference file by prompt id. The input files are not changed.
"""
import common
import argparse
import json
import os
import shutil

from transformers import AutoTokenizer

import levers_train as T
from mdpd_checks import check_answer

p = argparse.ArgumentParser()
p.add_argument('--source-run', default='co-align-v1')
p.add_argument('--extra-dev', default='../data/target-drift/fresh-pools/dev-official.jsonl')
p.add_argument('--pair', nargs=2, action='append', metavar=('REFERENCE', 'ADAPTED'), required=True,
               help='Reference-pass file and adapted file (both relative to the code folder)')
p.add_argument('--output', required=True)
a = p.parse_args()
if not shutil.which('bwrap'):
    raise SystemExit('bwrap is required: this script exists to score code in isolation')
os.environ.pop('TD_SKIP_CODE_TESTS', None)
tok = AutoTokenizer.from_pretrained(common.BASE)
table = T.load_prompt_table(a.source_run)
for line in (common.ROOT / a.extra_dev).read_text().splitlines():
    if line.strip():
        row = json.loads(line)
        table[row['id']] = row
cache = {}


def score(path):
    if path in cache:
        return cache[path]
    out = {}
    for r in json.loads((common.ROOT / path).read_text())['records']:
        if r['check_domain'] != 'code':
            continue
        text = tok.decode(r['ar_output_ids'], skip_special_tokens=True)
        res = check_answer(table[r['prompt_id']], text, r['completed'])
        out[r['prompt_id']] = dict(group=r['domain'], passed=res['passed'], status=res['status'], completed=r['completed'],
                                   saved=r['correct'])
    cache[path] = out
    return out


result = dict(note='Code rows rescored locally in bwrap from saved greedy outputs; math rows are unchanged.', pairs=[])
for ref_path, ad_path in a.pair:
    ref, ad = score(ref_path), score(ad_path)
    if set(ref) != set(ad):
        raise ValueError(f'Prompt ids differ: {ref_path} vs {ad_path}')
    groups = {}
    for pid in ref:
        g = groups.setdefault(ad[pid]['group'], dict(prompts=0, reference_passed=0, adapted_passed=0, regressions=[], improvements=[]))
        g['prompts'] += 1
        g['reference_passed'] += bool(ref[pid]['passed'])
        g['adapted_passed'] += bool(ad[pid]['passed'])
        if ref[pid]['passed'] and not ad[pid]['passed']:
            g['regressions'].append(pid)
        if ad[pid]['passed'] and not ref[pid]['passed']:
            g['improvements'].append(pid)
    total = dict(prompts=sum(g['prompts'] for g in groups.values()),
                 reference_passed=sum(g['reference_passed'] for g in groups.values()),
                 adapted_passed=sum(g['adapted_passed'] for g in groups.values()),
                 regressions=sum(len(g['regressions']) for g in groups.values()),
                 improvements=sum(len(g['improvements']) for g in groups.values()))
    result['pairs'].append(dict(reference=ref_path, adapted=ad_path, groups=groups, code_total=total,
                                reference_records=ref, adapted_records=ad))
    print(ad_path, json.dumps(total), {k: (v['reference_passed'], v['adapted_passed'], v['prompts']) for k, v in groups.items()})
common.write_json(common.ROOT / a.output, result)
