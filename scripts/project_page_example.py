"""Project page example (CPU only, tokenizer only): one GSM8K prompt, split into verifier rounds for both targets.

Arms (strict rule, pinned DFlash drafter, cap 2048, RTX 3090 friday):
  original    results/vd-v1-3090-fullset/strict        (28 Oct run; base_fullset_dir of results/grl-3090/report.md)
  guarded_rl  results/grl-3090-fullset/grl-strict
Grades: results/grl-3090/grl-fullset-correctness/grades-<arm>.json. Question and gold answer: pinned HF openai/gsm8k
test split (vd_v1_correctness.load_rows), mapped by index and checked against each record's input_hash.

Round layout (official loop: third_party/dflash/dflash/model.py dflash_generate; admission.generate_with_admission only
changes the accept count). output_ids[0] is the target's own first token from the prefill. Round r then commits
acceptance_lengths[r] tokens: the accepted drafter guesses, and last, one token that the target writes itself. The
loop stops after the round that holds the stop token (or reaches the cap), then cuts the output after the first stop
token. So len(output_ids) = 1 + sum(acceptance_lengths) - cut, and the cut removes tokens only from the end of the
last round. verify_alignment() checks this on every record and stops the script if one record does not fit.

Output: site/assets/example-rounds.json.
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # CPU only

import ast
import datetime as dt
import json
from collections import Counter

import numpy as np

import common
import vd_v1_correctness as C

ROOT = common.ROOT
ARMS = {'original': ('strict', ROOT / 'results/vd-v1-3090-fullset/strict'),
        'guarded_rl': ('grl-strict', ROOT / 'results/grl-3090-fullset/grl-strict')}
GRADES = ROOT / 'results/grl-3090/grl-fullset-correctness'
OUT = ROOT / 'site/assets/example-rounds.json'
SET, CAP, STOP = 'gsm8k', 2048, 151645  # stop id = manifest stop_token_ids (<|im_end|>)
MIN_TOKENS, MAX_TOKENS, LENGTH_TOL = 100, 260, 0.10
SELECTION_RULE = (
    'Candidates: GSM8K prompts where both arms completed (stop token reached), both are graded correct, both outputs '
    f'have {MIN_TOKENS} to {MAX_TOKENS} tokens, |guarded_rl tokens / original tokens - 1| <= {LENGTH_TOL:.2f}, and '
    'guarded_rl has more tokens per round (output tokens / verifier rounds). ratio = tokens per round of guarded_rl / '
    'tokens per round of original. Pick: the candidate whose ratio is closest to the 75th percentile of the candidate '
    'ratios (numpy.percentile, linear); ties go to the lowest index. Deterministic, no random numbers.')


def split_rounds(n_ids, lengths):
    """(first, last) output positions of each round; position 0 is the prefill token. Raise if it does not fit."""
    if not lengths or min(lengths) < 1:
        raise ValueError('every round must commit at least one token')
    ends = np.cumsum(lengths).tolist()
    starts = [1] + [e + 1 for e in ends[:-1]]
    if not starts[-1] <= n_ids - 1 <= ends[-1]:  # earlier rounds kept whole, last round keeps >= 1 token
        raise ValueError(f'{n_ids} output tokens do not fit rounds {lengths} (last round = positions '
                         f'{starts[-1]}-{ends[-1]})')
    return list(zip(starts, ends))


def token_texts(ids, decode):
    """Text of each token from decoded prefixes. A token that ends inside a multi-byte character gets '' and its
    bytes show on the token that completes the character."""
    texts, done = [], ''
    for k in range(len(ids)):
        text = decode(ids[:k + 1])
        if text.endswith('�'):
            texts.append('')
            continue
        if not text.startswith(done):
            raise ValueError(f'decoded prefix {k + 1} does not extend the text of prefix {k}')
        texts.append(text[len(done):])
        done = text
    if done != decode(ids):
        raise ValueError('token texts do not join to the full decoded text')
    return texts


def round_tokens(ids, lengths, decode, stop=STOP):
    """(prefill token, rounds). Each round is a list of {t, own}; own marks the target's own token (last of the round,
    only if the stop cut did not remove it); the stop token also gets end=True."""
    texts = token_texts(ids, decode)

    def tok(i, own):
        return dict(t=texts[i], own=own, **({'end': True} if ids[i] == stop else {}))
    rounds = [[tok(i, i == e) for i in range(s, min(e, len(ids) - 1) + 1)] for s, e in split_rounds(len(ids), lengths)]
    return tok(0, True), rounds


def load_records(arm, arm_dir):
    recs = {}
    for path in sorted(arm_dir.glob(f'{SET}.shard*of*.jsonl')):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if isinstance(r['output_ids'], str):
                r['output_ids'] = ast.literal_eval(r['output_ids'])
            if r['arm'] != arm or r['dataset'] != SET or r['index'] in recs:
                raise SystemExit(f'{path.name}: unexpected or duplicate record {r["arm"]}/{r["index"]}')
            recs[r['index']] = r
    return recs


def verify_alignment(name, recs):
    """Check the round layout on every record; return Counter of tokens cut from the last round."""
    cuts = Counter()
    for i, r in recs.items():
        ids, acc = r['output_ids'], r['acceptance_lengths']
        try:
            if r['output_tokens'] != len(ids) or r['rounds'] != len(acc):
                raise ValueError('output_tokens or rounds field differs from the lists')
            split_rounds(len(ids), acc)
            if r['completed'] and (ids[-1] != STOP or ids.count(STOP) != 1):
                raise ValueError('completed output does not end at its only stop token')
            if not r['completed'] and (len(ids) != CAP or STOP in ids):
                raise ValueError('output without stop token is not at the cap')
        except ValueError as exc:
            raise SystemExit(f'ALIGNMENT FAILED, {name} index {i}: {exc}')
        cuts[1 + sum(acc) - len(ids)] += 1
    return cuts


def tpr(r):
    return r['output_tokens'] / r['rounds']


def main():
    recs, passed = {}, {}
    for name, (arm, arm_dir) in ARMS.items():
        recs[name] = load_records(arm, arm_dir)
        grades = json.loads((GRADES / f'grades-{arm}.json').read_text())['records']
        passed[name] = {g['index']: g['passed'] for g in grades if g['dataset'] == SET}
        if len(recs[name]) != 1319 or set(passed[name]) != set(recs[name]):
            raise SystemExit(f'{name}: {len(recs[name])} records, {len(passed[name])} grades (expected 1319 each)')
        cuts = verify_alignment(name, recs[name])
        print(f'alignment {name}: all {len(recs[name])} records fit len(output_ids) = 1 + sum(acceptance_lengths) - cut;'
              f' cut (tokens after the stop token or the cap, last round only): {dict(sorted(cuts.items()))}')

    base, rl = recs['original'], recs['guarded_rl']
    cands = {}
    for i in sorted(base):
        b, g = base[i], rl[i]
        if (b['completed'] and g['completed'] and passed['original'][i] and passed['guarded_rl'][i]
                and all(MIN_TOKENS <= r['output_tokens'] <= MAX_TOKENS for r in (b, g))
                and abs(g['output_tokens'] / b['output_tokens'] - 1) <= LENGTH_TOL and tpr(g) > tpr(b)):
            cands[i] = tpr(g) / tpr(b)
    if not cands:
        raise SystemExit('no candidate prompt')
    ratios = np.array(list(cands.values()))
    p75 = float(np.percentile(ratios, 75))
    index = min(cands, key=lambda i: (abs(cands[i] - p75), i))

    def pooled(count):  # ratio of sums over all prompts
        def arm_tpr(rs):
            return sum(map(count, rs)) / sum(r['rounds'] for r in rs)
        return arm_tpr(list(rl.values())) / arm_tpr(list(base.values()))
    stats = dict(candidates=len(cands), median_ratio=float(np.median(ratios)), p75_ratio=p75,
                 chosen_ratio=cands[index], pooled_gsm8k_ratio=pooled(lambda r: r['output_tokens']),
                 pooled_gsm8k_ratio_committed=pooled(lambda r: sum(r['acceptance_lengths'])),
                 pooled_prompts=len(base))

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
    row = C.load_rows(SET)[0][index]
    for r in (base[index], rl[index]):
        if C.input_hash(tokenizer, C.FORMATS[SET](row)) != r['input_hash']:
            raise SystemExit(f'index {index}: HF row does not match the record input_hash')

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)
    arms = {}
    for name, r in (('original', base[index]), ('guarded_rl', rl[index])):
        if r['admission']['admissions']:
            raise SystemExit(f'{name}: strict record has admissions')
        first, rounds = round_tokens(r['output_ids'], r['acceptance_lengths'], decode)
        arms[name] = dict(output_tokens=r['output_tokens'], n_rounds=r['rounds'], tokens_per_round=tpr(r),
                          correct=passed[name][index], prefill_token=first, rounds=rounds)
        text = first['t'] + ''.join(t['t'] for rd in rounds for t in rd)
        assert text == decode(r['output_ids'])
        print(f'{name}: {r["output_tokens"]} tokens / {r["rounds"]} rounds = {tpr(r):.3f} tokens per round, '
              f'correct={passed[name][index]}\n  first 200 chars: {text[:200]!r}')

    now = dt.datetime.now(C.IST)
    out = dict(generated=f'{now:%Y-%m-%d %H:%M} IST', dataset=SET, index=index, selection_rule=SELECTION_RULE,
               stats=stats, question=row['question'], gold_answer=row['answer'].split('####')[-1].strip(),
               layout=('prefill_token = the target\'s own first token (from the prefill, before round 1). rounds[r] = '
                       'the tokens that verifier round r committed: accepted drafter guesses, then one token the '
                       'target wrote itself (own=true). The final round can lose its own token to the stop cut. '
                       'end=true marks the stop token (<|im_end|>, empty text). tokens_per_round = output_tokens / '
                       'n_rounds (output_tokens includes the prefill token and the stop token).'),
               arms=arms)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    print(f'selection: {len(cands)} candidates, median ratio {stats["median_ratio"]:.4f}, p75 {p75:.4f}, '
          f'chosen index {index} ratio {cands[index]:.4f}; pooled GSM8K ratio (1319 prompts) '
          f'{stats["pooled_gsm8k_ratio"]:.4f} (output tokens), {stats["pooled_gsm8k_ratio_committed"]:.4f} '
          f'(committed tokens)\nwrote {OUT}')


if __name__ == '__main__':
    main()
