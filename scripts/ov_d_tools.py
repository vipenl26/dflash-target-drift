"""Overnight 2026-10-29, Q3 (agent C): small tools for the queue steps 40-45.

    ov_d_tools.py complete FOLDER [--per-set N]       exit 0 when every set has all prompts (or N each)
    ov_d_tools.py to-grade FOLDER OUT.jsonl            code-set records with decoded text, for the bridge
    ov_d_tools.py smoke-check --strict F --delta F     strict = pinned strict and earlier praj outputs; delta admits

Folders are full-set arm folders (<set>.shard<K>of<N>.jsonl, scripts/vd_v1_fullset.py).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import common
import vd_v1_correctness as C
from ov_d_summary import read_folder, DATASETS, SET_SIZES, CODE_SETS


def cmd_complete(a):
    recs = read_folder(a.folder)
    need = {n: (a.per_set if a.per_set else SET_SIZES[n]) for n in DATASETS}
    got = {n: len(recs[n]) for n in DATASETS}
    ok = all(got[n] >= need[n] for n in DATASETS) and (Path(a.folder) / 'manifest.json').is_file()
    print(json.dumps(dict(folder=str(a.folder), counts=got, need=need, complete=ok)))
    return 0 if ok else 1


def decoder():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
    return lambda ids: tok.decode(C.cut_at_stop(ids)[0], skip_special_tokens=True)


def grade_key(label, name, index):
    """Bridge key of one output: <arm label>|<set>|<index>."""
    return f'{label}|{name}|{index}'


def cmd_to_grade(a):
    """Bridge format (as ov_t_data.py submit): key, grader, row (the pinned HF row), text; plus set, index, hash."""
    recs = read_folder(a.folder)
    label = Path(a.folder).name
    decode = decoder()
    rows = {name: C.load_rows(name)[0] for name in CODE_SETS}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'.{out.name}.{os.getpid()}.tmp')
    n = 0
    with tmp.open('w') as f:
        for name in CODE_SETS:
            for i, r in sorted(recs[name].items()):
                _, completed = C.cut_at_stop(r['output_ids'])
                f.write(json.dumps(dict(key=grade_key(label, name, i), grader=name, row=rows[name][i],
                                        text=decode(r['output_ids']), dataset=name, index=i, arm=label,
                                        rule=r.get('rule'), input_hash=r['input_hash'], complete=completed)) + '\n')
                n += 1
    tmp.replace(out)  # one rename: the bridge never sees a half-written file
    print(json.dumps(dict(to_grade=str(out), records=n)))
    return 0 if n else 1


def earlier_outputs(folder):
    """{input_hash: (output_ids, cap)} of an earlier run_dflash_baseline.py run (dflash records)."""
    out = {}
    for name in DATASETS:
        f = Path(folder) / f'{name}.json'
        if not f.is_file():
            continue
        data = json.loads(f.read_text())
        cap = ((data.get('metadata') or {}).get('settings') or {}).get('max_new_tokens', 512)
        for r in data['records']:
            if r.get('mode') == 'dflash':
                out[r['input_hash']] = (r['output_ids'], cap)
    return out


def cmd_smoke_check(a):
    strict, delta = read_folder(a.strict), read_folder(a.delta)
    pinned = read_folder(common.ROOT / a.pinned_strict)
    earlier = earlier_outputs(common.ROOT / a.earlier) if a.earlier else {}
    rows, problems = [], []
    same_pinned = same_earlier = n_earlier = adm_total = 0
    for name in DATASETS:
        for i, r in sorted(strict[name].items()):
            p = pinned[name].get(i)
            eq_p = p is not None and p['output_ids'] == r['output_ids']
            same_pinned += eq_p
            if p is None or not eq_p:
                problems.append(f'{name}[{i}]: strict output differs from the pinned strict output')
            e = earlier.get(r['input_hash'])
            eq_e = None
            if e is not None:
                n_earlier += 1
                cap = e[1]
                eq_e = r['output_ids'][:cap] == e[0][:cap]
                same_earlier += eq_e
                if not eq_e:
                    problems.append(f'{name}[{i}]: strict output differs from the earlier praj drafter-auf output')
            d = delta[name].get(i)
            adm = (d or {}).get('admission', {}).get('admissions', 0)
            adm_total += adm
            rows.append(dict(set=name, index=i, strict_rounds=r['rounds'], pinned_strict_rounds=p['rounds'] if p else None,
                             equal_pinned=eq_p, equal_earlier_auf=eq_e,
                             delta_rounds=d['rounds'] if d else None, admissions=adm,
                             delta_tokens=d['output_tokens'] if d else None))
    if not rows:
        problems.append('no strict records')
    if sum(len(delta[n]) for n in DATASETS) != len(rows):
        problems.append('delta folder does not hold the same prompts')
    if adm_total == 0:
        problems.append('the delta-4 hook admitted no token')
    for r in rows:
        print(json.dumps(r))
    res = dict(prompts=len(rows), strict_equal_pinned=same_pinned, strict_equal_earlier_auf=f'{same_earlier}/{n_earlier}',
               admissions=adm_total, strict_rounds=sum(r['strict_rounds'] for r in rows),
               delta_rounds=sum(r['delta_rounds'] or 0 for r in rows), problems=problems)
    print(json.dumps(res))
    if a.output:
        common.write_json(a.output, dict(rows=rows, **res))
    return 1 if problems else 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('complete')
    c.add_argument('folder')
    c.add_argument('--per-set', type=int)
    t = sub.add_parser('to-grade')
    t.add_argument('folder')
    t.add_argument('out')
    s = sub.add_parser('smoke-check')
    s.add_argument('--strict', required=True)
    s.add_argument('--delta', required=True)
    s.add_argument('--pinned-strict', default='results/vd-v1-fullset/strict')
    s.add_argument('--earlier', default='results/dflash-co-align-drafter-auf')
    s.add_argument('--output')
    a = p.parse_args()
    return dict(complete=cmd_complete, **{'to-grade': cmd_to_grade, 'smoke-check': cmd_smoke_check})[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
