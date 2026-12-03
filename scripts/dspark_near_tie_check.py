"""Near-tie check of greedy outputs that differ between two full-set runs of the same target (CPU, float32).

Written 2026-11-28 for results/dspark-g4-3090. Both runs are the greedy output of the same target, but the DSpark run
verifies 8 tokens per round and the 28 Oct DFlash run 16. The verify width changes the BF16 matrix shapes, thus the
rounding: when the two best tokens of the target are nearly equal, the argmax can differ, and from that token on the
outputs differ. A real decoder fault (a committed token that is not the target argmax) gives other signs.

For each prompt (the first --limit prompts of each set) where the outputs of --arm (in --run-dir) and --reference-arm
(in --reference-dir) differ, the script finds the first differing token j, runs the target in float32 on the CPU on
prompt + the common prefix, and reads the logits at position j. The difference is a NEAR-TIE when the two tokens are
the two best tokens of the float32 target and their logit margin is at most --max-margin (default 1.0 logit; the BF16
step is 0.25 for logits from 32 to 64). Every other case is a PROBLEM (also: one output is a prefix of the other).

Output: --output JSON (per prompt: set, index, first difference, the two tokens, their logits, the margin, the top 3;
summary counts; time in IST). Exit 0 = no problem, 4 = at least one problem, 1 = input missing.
CPU only (CUDA_VISIBLE_DEVICES is set empty): about 16 GB RAM and 1 to 3 min for 8 prompts with 8 threads.

Use (the chain smoke):
  python scripts/dspark_near_tie_check.py --run-dir results/dspark-g4-3090-fullset-smoke --arm dspark-base-strict \
      --reference-dir results/vd-v1-3090-fullset --reference-arm strict --limit 2 \
      --output results/dspark-g4-3090/smoke-near-tie.json
"""
import os

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
EXIT_PROBLEM = 4


def ist_now():
    return dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def first_difference(a, b):
    """Index of the first differing token, or None when one list is a prefix of the other (or both are equal)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def classify(logits, token_a, token_b, max_margin):
    """dict(kind, margin, logit_a, logit_b, top) for the logits (1-D float tensor) at the first difference."""
    import torch
    top = torch.topk(logits, 3)
    best2 = {int(t) for t in top.indices[:2]}
    la, lb = float(logits[token_a]), float(logits[token_b])
    margin = abs(la - lb)
    near = {int(token_a), int(token_b)} == best2 and margin <= max_margin
    return dict(kind='near-tie' if near else 'problem', margin=margin, logit_a=la, logit_b=lb,
                top=[[int(t), float(v)] for v, t in zip(top.values, top.indices)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run-dir', required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--reference-dir', required=True)
    p.add_argument('--reference-arm', default='strict')
    p.add_argument('--datasets', nargs='+', default=['gsm8k', 'math500', 'humaneval', 'mbpp'])
    p.add_argument('--limit', type=int, default=2, help='first L prompts of each set')
    p.add_argument('--max-margin', type=float, default=1.0)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--output', required=True)
    a = p.parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # CPU only (read at the first CUDA call)
    import torch
    import vd_v1_fullset as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    cases, compared, identical, missing = [], 0, 0, []
    for name in a.datasets:
        turns, _ = F.load_turns(name)
        ours = F.read_outputs(common.ROOT / a.run_dir, a.arm, name)
        theirs = F.read_outputs(common.ROOT / a.reference_dir, a.reference_arm, name)
        for prompt in F.build_prompts(tok, name, turns, a.limit):
            x, y = ours.get(prompt['index']), theirs.get(prompt['index'])
            if x is None or y is None or x[0] != prompt['input_hash'] or y[0] != prompt['input_hash']:
                missing.append([name, prompt['index']])
                continue
            compared += 1
            if x[1] == y[1]:
                identical += 1
                continue
            cases.append(dict(dataset=name, index=prompt['index'], ids=prompt['input_ids'], ours=x[1], theirs=y[1]))
    model = None
    rows = []
    for c in cases:
        j = first_difference(c['ours'], c['theirs'])
        row = dict(dataset=c['dataset'], index=c['index'], tokens_ours=len(c['ours']), tokens_reference=len(c['theirs']),
                   first_difference=j)
        if j is None:
            row.update(kind='problem', reason='one output is a prefix of the other')
            rows.append(row)
            continue
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(str(common.BASE), dtype=torch.float32).eval()
        ids = torch.cat([c['ids'], torch.tensor([c['ours'][:j]], dtype=torch.long)], 1)
        with torch.no_grad():
            logits = model(ids).logits[0, -1].float()
        row.update(classify(logits, c['ours'][j], c['theirs'][j], a.max_margin), token_ours=c['ours'][j],
                   token_reference=c['theirs'][j], text_ours=tok.decode([c['ours'][j]]),
                   text_reference=tok.decode([c['theirs'][j]]))
        row['top'] = [[t, v, tok.decode([t])] for t, v in row['top']]
        rows.append(row)
        print(f"{c['dataset']} {c['index']}: first difference at token {j}: {row['text_ours']!r} {row['logit_a']:.3f} "
              f"against {row['text_reference']!r} {row['logit_b']:.3f}, margin {row['margin']:.3f} -> {row['kind']}",
              flush=True)
    problems = [r for r in rows if r['kind'] != 'near-tie']
    out = dict(time=ist_now(), run=f'{a.run_dir}/{a.arm}', reference=f'{a.reference_dir}/{a.reference_arm}',
               limit=a.limit, max_margin=a.max_margin, dtype='float32', device='cpu', compared=compared,
               identical=identical, differ=len(rows), near_tie=len(rows) - len(problems), problems=len(problems),
               missing=missing, max_margin_seen=max((r['margin'] for r in rows if 'margin' in r), default=None),
               cases=rows, ok=not problems and not missing and compared > 0)
    common.write_json(common.ROOT / a.output if not Path(a.output).is_absolute() else a.output, out)
    print(f"near-tie check: {identical}/{compared} identical, {out['near_tie']} near-ties, {len(problems)} problems, "
          f"{len(missing)} missing, largest margin {out['max_margin_seen']} (limit {a.max_margin}) -> {a.output}",
          flush=True)
    if missing or compared == 0:
        return 1
    return EXIT_PROBLEM if problems else 0


if __name__ == '__main__':
    sys.exit(main())
