"""Overnight 2026-10-29: grade one to-grade file of code outputs in the bwrap sandbox (local machine only).

Input: a JSONL file from praj ($O/to-grade/<name>.jsonl). Each line: key, grader ('mbpp' or 'humaneval'),
row (the reference row in the form code_grading takes), text (the decoded output). Output: a JSONL file with
one line per input line: key, passed, status (and error, aliased when the grader gives them).

code_grading runs every program in bwrap (no network, CPU and time limits); without bwrap it raises and this
script stops. At most --workers sandboxes run at the same time (the machine is shared). Identical
(grader, row, text) items are graded once. The output is written in one step (temporary file, then rename).
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_grading  # noqa: E402

GRADERS = {'mbpp': code_grading.grade_mbpp, 'humaneval': code_grading.grade_humaneval}


def grade(item):
    try:
        g = dict(GRADERS[item['grader']](item['row'], item['text']))
    except Exception as exc:  # noqa: BLE001 - one bad item must not stop the file
        g = dict(passed=False, status='grader-error', error=f'{type(exc).__name__}: {exc}'[:300])
    out = dict(passed=bool(g.get('passed')), status=g.get('status'))
    for k in ('error', 'aliased'):
        if k in g and g[k] is not None:
            out[k] = str(g[k])[:300]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args(argv)
    items = [json.loads(l) for l in Path(a.input).read_text().splitlines() if l.strip()]
    unique = {}
    for it in items:
        h = hashlib.sha256(json.dumps([it['grader'], it['row'], it['text']], sort_keys=True).encode()).hexdigest()
        it['_h'] = h
        unique.setdefault(h, it)
    keys = list(unique)
    with ThreadPoolExecutor(max_workers=max(1, min(a.workers, 8))) as pool:
        results = dict(zip(keys, pool.map(lambda h: grade(unique[h]), keys)))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'.{out.name}.{os.getpid()}.tmp')
    tmp.write_text(''.join(json.dumps(dict(key=it['key'], **results[it['_h']])) + '\n' for it in items))
    tmp.replace(out)
    print(json.dumps(dict(input=a.input, items=len(items), unique=len(unique),
                          passed=sum(results[it['_h']]['passed'] for it in items))), flush=True)


if __name__ == '__main__':
    main()
