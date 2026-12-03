"""Types of drafter misses in the block-replay benchmark cache (CPU only, saved data only).

Input: results/levers-v1/block-replay/cache-dflash-32.json (strict DFlash, original drafter, 5 sets x 32 prompts,
10,218 rounds, built 24 Oct 2026). A miss is the first wrong guess of a round.

Output: results/miss-types/summary.json. It also reads results/miss-types/hand-labels.json (120 word-vs-word misses
labelled by hand) and counts the labels. With --resample it draws a new 60 + 60 sample to label (seed 0) and writes it
to --sample-out.

Run: python scripts/miss_types.py
"""
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

CACHE = Path('results/levers-v1/block-replay/cache-dflash-32.json')
OUT = Path('results/miss-types')
TOK = '/home/vipen/Documents/viplol/models/Qwen3-4B'
NUM = re.compile(r'^[\d.,]+$')
ALPHA = re.compile(r'^[A-Za-z]+$')
ALNUM = re.compile(r'[A-Za-z0-9]')


def token_pair_class(a, b):
    sa, sb = a.strip(), b.strip()
    if sa.lower() == sb.lower():
        return 'same text, space/case only'
    if sa and sb and (sa.startswith(sb) or sb.startswith(sa)):
        return 'same word, split differently'
    if not sa or not sb:
        return 'space/newline vs text'
    if NUM.match(sa) or NUM.match(sb):
        return 'number involved'
    if ALPHA.match(sa) and ALPHA.match(sb):
        if a[0] in ' \n' and b[0] in ' \n':
            return 'word vs word (both word starts)'
        return 'word piece vs word piece'
    if not ALNUM.search(sa) and not ALNUM.search(sb):
        return 'punct/symbol vs punct/symbol'
    return 'mixed (word vs punct/symbol/code)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resample', action='store_true')
    ap.add_argument('--sample-out', default=str(OUT / 'sample-raw.json'))
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOK)
    dec = lambda i: tok.decode([i])
    d = json.loads(CACHE.read_text())

    rows, rounds, committed = [], 0, 0
    shift = {'skip': [0, 0], 'repeat': [0, 0]}  # [misses, extra tokens]
    per_set = defaultdict(lambda: [0, 0])  # committed, extra tokens
    for p in d['prompts']:
        ids, s = p['ids'], p['group']
        for b in p['blocks']:
            k, D = b['forced_accepted'], b['drafts']
            rounds += 1
            c = min(k, b['available']) + 1
            committed += c
            per_set[s][0] += c
            if k >= b['available'] or D[k] == b['orig_argmax'][k]:
                continue
            pos = b['start'] + 1 + k  # index of the missed token in ids
            slip = None
            # skip: the guess is the target's NEXT token. Bound: insert the target token, keep the drafter tail.
            if pos + 1 < len(ids) and D[k] == ids[pos + 1]:
                slip, L = 'skip', 0
                while k + L < len(D) and pos + 1 + L < len(ids) and D[k + L] == ids[pos + 1 + L]:
                    L += 1
            # repeat: the guess is the previous token. Fix: drop it, keep the drafter tail (needs no guess).
            elif D[k] == ids[pos - 1]:
                slip, L = 'repeat', 0
                while k + 1 + L < len(D) and pos + L < len(ids) and D[k + 1 + L] == ids[pos + L]:
                    L += 1
            if slip:
                shift[slip][0] += 1
                shift[slip][1] += L
                per_set[s][1] += L
            rows.append(dict(set=s, pid=p['prompt_id'], pos=pos, k=k, gap=b['orig_gap'][k], slip=slip,
                             draft=dec(D[k]), target=dec(b['orig_argmax'][k]),
                             cls=token_pair_class(dec(D[k]), dec(b['orig_argmax'][k])),
                             left=tok.decode(ids[max(p['n_prompt'], pos - 25):pos]),
                             right=tok.decode(ids[pos:pos + 8])))

    n = len(rows)
    by = Counter(r['cls'] for r in rows)
    small = Counter(r['cls'] for r in rows if r['gap'] <= 4)
    sets = defaultdict(Counter)
    for r in rows:
        sets[r['set']][r['cls']] += 1
    ww = Counter((r['draft'].strip(), r['target'].strip()) for r in rows if r['cls'].startswith('word vs word'))
    summary = dict(
        source=str(CACHE), rounds=rounds, committed=committed, tokens_per_round=committed / rounds, misses=n,
        misses_gap_le4=sum(small.values()),
        classes={c: dict(count=m, share=m / n, share_gap_le4=small[c] / m) for c, m in by.most_common()},
        word_vs_word_share_per_set={s: c['word vs word (both word starts)'] / sum(c.values()) for s, c in sets.items()},
        top_word_pairs=[[a, b, m] for (a, b), m in ww.most_common(40)],
        slips={t: dict(misses=v[0], share=v[0] / n, extra_tokens=v[1]) for t, v in shift.items()},
        shift_repair_bound=dict(
            all=1 + sum(v[1] for v in shift.values()) / committed,
            repeat_only=1 + shift['repeat'][1] / committed,
            per_set={s: 1 + v[1] / v[0] for s, v in per_set.items()},
            note='tokens per round if every slip were repaired; skip needs the missing token guessed before the '
                 'check, so it is an upper bound; repeat needs no guess'),
    )
    labels_path = OUT / 'hand-labels.json'
    if labels_path.exists():
        lab = json.loads(labels_path.read_text())['rows']
        tab = {}
        for name, keep in (('gap_le4', lambda g: g <= 4), ('gap_gt4', lambda g: g > 4)):
            c = Counter(r['label'] for r in lab if keep(r['gap']))
            t = sum(c.values())
            tab[name] = dict(n=t, **{k: v / t for k, v in c.items()})
        ww_n = by['word vs word (both word starts)']
        ww_big = sum(1 for r in rows if r['cls'].startswith('word vs word') and r['gap'] > 4)
        tab['same_meaning_refused_by_delta4_share_of_all_misses'] = ww_big / n * tab['gap_gt4']['same-meaning']
        tab['word_vs_word_gap_gt4'] = ww_big
        tab['word_vs_word'] = ww_n
        summary['hand_labels'] = tab
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != 'top_word_pairs'}, indent=1, ensure_ascii=False))

    if args.resample:
        random.seed(0)
        ww_rows = [r for r in rows if r['cls'].startswith('word vs word')]
        sample = random.sample([r for r in ww_rows if r['gap'] <= 4], 60) + \
            random.sample([r for r in ww_rows if r['gap'] > 4], 60)
        Path(args.sample_out).write_text(json.dumps(dict(sample=sample), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
