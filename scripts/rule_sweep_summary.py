"""Rule sweep summary (2026-11-18): drafter-led rollouts with looser admission rules on the 256 pilot prompts.

For each run (shard files or a merged rollouts.jsonl under the data root), only the train rows whose prompt id is in
the pilot source run (dflash5-free-pilot-v1) count. Per run:

* drafter-written share = (committed tokens - rounds) / committed tokens. Each round commits the accepted draft
  tokens plus 1 target token. Draft tokens that match the target count as drafter-written.
* drafter-only share = admissions / output tokens: admitted draft tokens that differ from the target argmax.
* target match = 1 - drafter-only share (the user limit: at least 80 %).
* loop share: dflash_free_budget.is_loop (last 512 tokens, distinct 32-gram ratio < 0.5).

Usage: python scripts/rule_sweep_summary.py --runs dflash5-pinned-delta4 dflash5-sweep-relax-g4-m4-r05 ...
       [--pilot dflash5-free-pilot-v1] [--samples 3] [--out results/dflash5-free/rule-sweep.md]
"""
import argparse
import json
from pathlib import Path

import common
from dflash_free_budget import is_loop


def load_rows(run, ids):
    d = common.DATA / run
    files = sorted((d / 'shards').glob('rollouts.shard*.jsonl')) or [d / 'rollouts.jsonl']
    rows = {}
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a cut last line of a running shard
            if r.get('partition') == 'train' and r['prompt_id'] in ids:
                rows[r['prompt_id']] = r
    return rows


def summarize(rows):
    out = sum(len(r['output_ids']) for r in rows)
    committed = sum(r['admission']['committed_tokens'] for r in rows)
    rounds = sum(r['rounds'] for r in rows)
    adm = sum(r['admission']['admissions'] for r in rows)
    n = len(rows)
    return dict(rows=n, mean_output=out / n, completed=sum(r['completed'] for r in rows) / n,
                at_cap=sum(len(r['output_ids']) >= 2048 for r in rows) / n,
                loops=sum(is_loop(r['output_ids']) for r in rows) / n,
                tokens_per_round=committed / rounds, drafter_written=(committed - rounds) / committed,
                drafter_only=adm / out, target_match=1 - adm / out,
                sec_per_prompt=sum(r.get('seconds', 0) for r in rows) / n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--pilot', default='dflash5-free-pilot-v1')
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--out', default='results/dflash5-free/rule-sweep.md')
    a = p.parse_args()
    ids = [json.loads(l)['id'] for l in (common.DATA / a.pilot / 'prompts.jsonl').read_text().splitlines()
           if json.loads(l).get('partition') == 'train']
    idset = set(ids)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    runs = {run: load_rows(run, idset) for run in a.runs}
    common_ids = [i for i in ids if all(i in rows for rows in runs.values())]
    lines = [f'# Rule sweep: drafter-led rollouts, pilot prompts ({len(common_ids)} prompts in every run)', '',
             '| run | rows | mean output | completed | at cap | loops | tokens/round | drafter-written | '
             'drafter-only | target match | s/prompt |', '|---|---|---|---|---|---|---|---|---|---|---|']
    table = {}
    for run, rows in runs.items():
        s = summarize([rows[i] for i in common_ids])
        table[run] = s
        lines.append(f"| {run} | {s['rows']} | {s['mean_output']:.0f} | {s['completed']:.1%} | {s['at_cap']:.1%} | "
                     f"{s['loops']:.1%} | {s['tokens_per_round']:.2f} | {s['drafter_written']:.1%} | "
                     f"{s['drafter_only']:.1%} | {s['target_match']:.1%} | {s['sec_per_prompt']:.1f} |")
    lines += ['', '## Sample answers (first 600 characters)', '']
    for i in common_ids[:a.samples]:
        lines.append(f'### {i}')
        for run, rows in runs.items():
            text = tok.decode(rows[i]['output_ids'][:400]).replace('\n', ' ')[:600]
            lines.append(f'- **{run}**: {text}')
        lines.append('')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text('\n'.join(lines) + '\n')
    Path(a.out).with_suffix('.json').write_text(json.dumps(table, indent=1))
    print('\n'.join(lines[:4 + len(runs)]))


if __name__ == '__main__':
    main()
