"""Text pairs for the meaning check of the D1 branches (CPU only, saved data only).

D1 (vd-v1 proposal section 20, 27 Oct 2026) forced ONE drafter token into the strict DFlash decode at a mismatch
(gap at most 8 nats, omega >= 1) and decoded again from the prompt start. results/vd-v1-d1 keeps the strict output
(record/train) and the branch output (branch/) of each of the 10,212 branches; results/vd-v1/d1-labels.jsonl keeps the
graded outcome (d_correct, value_k8, d_rounds_total).

For each branch this script writes one row: the text before the change (from the start of the line, at most 48
tokens), the strict continuation A and the branch continuation B (to the end of the line, at most 32 tokens), and two
text measures: `rejoin_now` (the 8 tokens after the changed token are the same in both outputs) and `rejoin_16` (a run
of 6 strict tokens from the first 16 after the change appears in the first 16 branch tokens after the change).

Output: results/meaning-check/pairs.jsonl. Run: python scripts/meaning_pairs.py
"""
import json
from pathlib import Path

from transformers import AutoTokenizer

D1 = Path('results/vd-v1-d1')
LABELS = Path('results/vd-v1/d1-labels.jsonl')
OUT = Path('results/meaning-check/pairs.jsonl')
TOK = '/home/vipen/Documents/viplol/models/Qwen3-4B'
LEFT_MAX, RIGHT_MAX = 48, 32


def line_left(tok, ids, off):
    left = ids[max(0, off - LEFT_MAX):off]
    text = tok.decode(left)
    cut = text.rfind('\n')
    # keep at least some context when the line starts just before the change
    return text[cut + 1:] if cut >= 0 and len(text) - cut > 20 else text


def line_right(tok, ids, off):
    out = []
    for i in range(off, min(len(ids), off + RIGHT_MAX)):
        out.append(ids[i])
        piece = tok.decode([ids[i]])
        if '\n' in piece and i > off:
            break
    return tok.decode(out).rstrip('\n')


def rejoin(strict, branch, off):
    now = strict[off + 1:off + 9] == branch[off + 1:off + 9] and len(strict) > off + 1
    s, b = strict[off + 1:off + 17], branch[off + 1:off + 17]
    grams = {tuple(s[i:i + 6]) for i in range(max(0, len(s) - 5))}
    later = any(tuple(b[j:j + 6]) in grams for j in range(max(0, len(b) - 5)))
    return bool(now), bool(later)


def main():
    tok = AutoTokenizer.from_pretrained(TOK)
    strict = {}
    for f in sorted((D1 / 'record' / 'train').glob('*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            strict[r['prompt_id']] = r['output_ids']
    branch = {}
    for f in sorted((D1 / 'branch').glob('*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            branch[r['prompt_id'], r['cid']] = r
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT, 'w') as fh:
        for line in open(LABELS):
            lab = json.loads(line)
            key = (lab['prompt_id'], lab['cid'])
            s, b = strict[lab['prompt_id']], branch[key]['output_ids']
            off = lab['offset']
            assert s[:off] == b[:off], key  # branch is prefix-identical up to the change
            assert s[off] == lab['token_r'] and b[off] == lab['token_c'], key
            now, later = rejoin(s, b, off)
            row = {k: lab[k] for k in ('prompt_id', 'domain', 'cid', 'tier', 'incl_prob', 'gap', 'omega', 'offset',
                                       'strict_pass', 'branch_pass', 'd_correct', 'value_k8', 'd_rounds_total', 'd_len')}
            row.update(token_r=tok.decode([lab['token_r']]), token_c=tok.decode([lab['token_c']]),
                       left=line_left(tok, s, off), a=line_right(tok, s, off), b=line_right(tok, b, off),
                       rejoin_now=now, rejoin_16=later)
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            n += 1
    print('rows', n, '->', OUT)


if __name__ == '__main__':
    main()
