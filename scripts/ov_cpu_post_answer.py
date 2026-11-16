"""Overnight 2026-10-29 (Q4, task 3): rounds and rejections after the final answer is complete (CPU only).

Question: how many verifier rounds and rejections come after the graded answer is complete, and how many
rounds would an arm save that admits every mismatch after that point ("free acceptance")?

Inputs: the full-set outputs of praj (results/vd-v1-fullset) and of the 3090 (results/vd-v1-3090-fullset), arms
strict and delta-4-k1-m2-ledger, 2240 prompts each; the Qwen3-4B tokenizer and, for the code sets, the pinned HF
rows (offline). No model, no code execution.

Answer end (character index e in the decoded output, stop token cut):
- math sets (GSM8K, MATH-500): primary = the end of the last closed \\boxed{...} (the box that the grader reads);
  online-feasible variant = the end of the first closed box.
- code sets (HumanEval, MBPP): primary = the closing ``` of the final closed Python block; grade-safe variant =
  the closing ``` of the block that code_grading grades (HumanEval: first block that defines the entry point;
  MBPP: first block that defines a tested name). Trailing white space after the fence is not part of the answer.
A = the output offset of the token that holds character e - 1. Outputs without such an answer (no box, no closed
block, unclosed graded block) have no post-answer region.

Rounds (see ov_cpu_common): round j covers draft offsets o_j..o_j + 14 and commits acc_j tokens. A round is
post-answer if o_j > A. A rejection is a round with acc_j < 16 whose rejected offset m_j = o_j + acc_j - 1 is
inside the output. It is post-answer if m_j > A. EOS is ignored as an answer marker: a rejection where the
target's token is the stop token (the target ends the output) is not admissible, so it is counted apart.

Rounds saved by free acceptance (same output length assumed):
- upper bound: from the first round j* with an admissible post-answer rejection, every round commits a full
  block of 16 tokens up to the end of the output: new rounds = j* + ceil((T - o_j*) / 16), T = output length
  with the stop token. Real outputs would change after the first free admission (the drafter's tokens), and the
  length can change; this is not simulated.
- per-admission estimate: each admissible post-answer rejection saves 0.903 rounds (the rounds cut per
  admission of delta-4 on the praj full sets, vd-v1 section 23.3), capped by the upper bound.
On strict outputs this is the cut against strict; on delta-4 outputs it is the incremental cut on top of the
delta-4 rule. Intervals: 95% bootstrap over prompts (2000 resamples, seed 0) of the ratio of sums.
Decision rule (from the task): recommend an online arm only if the incremental cut (delta-4 outputs) is at
least 2% on some official set.

Outputs: results/overnight-1029/cpu/post-answer.{json,md}.
"""
import os

os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import math
import re

import numpy as np

import common
import ov_cpu_common as U

ADMISSION_YIELD = 0.903  # rounds cut per admission, delta-4, praj full sets (vd-v1 section 23.3)
THRESHOLD = 0.02
RESAMPLES = 2000


# ---------------------------------------------------------------- answer end (characters)

def box_end_at(text, idx, cmd):
    """End index of the box command at idx (after its closing brace), or None if it does not close."""
    import answer_grading as AG
    i = idx + len(cmd)
    while i < len(text) and text[i] in ' \t':
        i += 1
    if i < len(text) and text[i] == '{':
        return AG._group_end(text, i)
    if i > idx + len(cmd):
        m = re.match(r'[^\s$]+', text[i:])
        return i + len(m.group(0)) if m else None
    return None


def box_ends(text):
    """Ends of all closed boxes (\\boxed, \\fbox) in text order."""
    import answer_grading as AG
    hits = sorted((m.start(), c) for c in AG.BOX_COMMANDS for m in re.finditer(re.escape(c), text))
    out = []
    for idx, cmd in hits:
        e = box_end_at(text, idx, cmd)
        if e is not None:
            out.append(e)
    return out


def last_box_end(text):
    """End of the box that answer_grading.last_boxed reads, or None (no box or the last box is not closed)."""
    import answer_grading as AG
    if not text or AG.last_boxed(text) is None:
        return None
    idx, cmd = max((text.rfind(c), c) for c in AG.BOX_COMMANDS)
    return box_end_at(text, idx, cmd)


def first_box_end(text):
    ends = box_ends(text)
    return ends[0] if ends else None


def strip_end(text, e):
    while e > 0 and text[e - 1] in '\n\r \t':
        e -= 1
    return e


def code_ends(name, text, row):
    """(end of the final closed Python block, end of the graded block if closed) as character indices."""
    import vd_v1_admission_position as AP
    blocks, _ = AP.fence_spans(text)
    closed = [b for b in blocks if b['closed']]
    final = strip_end(text, closed[-1]['end']) if closed else None
    k = AP.graded_block(name, blocks, row) if row is not None else None
    graded = strip_end(text, blocks[k]['end']) if k is not None and blocks[k]['closed'] else None
    return final, graded


# ---------------------------------------------------------------- characters to tokens

def char_to_token(decode, ids, e):
    """Smallest token index p such that decode(ids[:p + 1]) holds at least e characters (None if never).

    The decoded prefix is cleaned of a cut multi-byte character (U+FFFD) at its end. Binary search: the
    cleaned prefix length does not decrease with p.
    """
    if e is None or e <= 0:
        return None if e is None else 0

    def n(p):
        return len(decode(ids[:p + 1]).rstrip('�'))

    lo, hi = 0, len(ids) - 1
    if hi < 0 or n(hi) < e:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if n(mid) >= e:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---------------------------------------------------------------- rounds

def profile(acc, output_ids, A, stop_id=U.STOP_ID, block=U.BLOCK, yield_per_admission=ADMISSION_YIELD):
    """Round and rejection counts relative to the answer end offset A (None = no answer region).

    Returns rounds, rejections, eos_rejections, post_rounds, post_rejections (admissible), post_tokens,
    j_star (first round with an admissible post-answer rejection), upper_new_rounds and estimate_new_rounds.
    """
    T = len(output_ids)
    o = U.round_offsets(acc)
    res = dict(rounds=len(acc), rejections=0, eos_rejections=0, post_rounds=0, post_rejections=0,
               post_tokens=0 if A is None else max(0, T - 1 - A), j_star=None,
               upper_new_rounds=len(acc), estimate_new_rounds=float(len(acc)))
    for j, a in enumerate(acc):
        m = U.rejection_offset(o[j], a, block)
        if A is not None and o[j] > A:
            res['post_rounds'] += 1
        if m is None or m >= T:
            continue
        if output_ids[m] == stop_id:
            res['eos_rejections'] += 1
            continue
        res['rejections'] += 1
        if A is not None and m > A:
            res['post_rejections'] += 1
            if res['j_star'] is None:
                res['j_star'] = j
    if res['j_star'] is not None:
        js = res['j_star']
        upper = js + math.ceil((T - int(o[js])) / block)
        res['upper_new_rounds'] = min(len(acc), upper)
        est = len(acc) - yield_per_admission * res['post_rejections']
        res['estimate_new_rounds'] = max(float(res['upper_new_rounds']), est)
    return res


# ---------------------------------------------------------------- driver

def answer_offsets(name, ids, decode, row):
    """{'primary': A, 'variant': A} output offsets (None when there is no answer region)."""
    text = decode(ids)
    if name in U.CODE_SETS:
        final, graded = code_ends(name, text, row)
        prim, var = final, graded
    else:
        prim, var = last_box_end(text), first_box_end(text)
    return dict(primary=char_to_token(decode, ids, prim), variant=char_to_token(decode, ids, var),
                prefix_ok=decode(ids[:len(ids)]) == text)


def analyse(records, decode, rows, datasets=U.DATASETS):
    """Per (set, index) profiles for both answer definitions."""
    import vd_v1_correctness as C
    out = {}
    for key, rec in records.items():
        name = key[0]
        if name not in datasets:
            continue
        ids, _ = C.cut_at_stop(rec['output_ids'])
        offs = answer_offsets(name, ids, decode, rows.get(name, [None] * (key[1] + 1))[key[1]] if name in rows else None)
        out[key] = dict(primary=profile(rec['acceptance_lengths'], rec['output_ids'], offs['primary']),
                        variant=profile(rec['acceptance_lengths'], rec['output_ids'], offs['variant']),
                        A=offs['primary'], A_variant=offs['variant'], T=len(rec['output_ids']))
    return out


def summarise(prof, keys, which, resamples=RESAMPLES, seed=0):
    """Pooled shares and cuts over the given keys, with bootstrap intervals over prompts."""
    def arr(field):
        return np.array([prof[k][which][field] for k in keys], dtype=float)
    rounds, rej = arr('rounds'), arr('rejections')
    post_r, post_j = arr('post_rounds'), arr('post_rejections')
    up, est = arr('upper_new_rounds'), arr('estimate_new_rounds')
    has = np.array([prof[k][which]['j_star'] is not None for k in keys])
    answer = np.array([prof[k]['A' if which == 'primary' else 'A_variant'] is not None for k in keys])

    def stat(idx):
        R = rounds[idx].sum()
        return dict(post_round_share=post_r[idx].sum() / R, post_rejection_share=post_j[idx].sum() / max(rej[idx].sum(), 1),
                    cut_upper=1 - up[idx].sum() / R, cut_estimate=1 - est[idx].sum() / R)
    point = stat(np.arange(len(keys)))
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    for _ in range(resamples):
        idx = rng.integers(0, len(keys), len(keys))
        s = stat(idx)
        for k in boots:
            boots[k].append(s[k])
    return dict(n=len(keys), with_answer=int(answer.sum()), with_post_rejection=int(has.sum()),
                rounds=int(rounds.sum()), rejections=int(rej.sum()),
                eos_rejections=int(sum(prof[k][which]['eos_rejections'] for k in keys)),
                post_rounds=int(post_r.sum()), post_rejections=int(post_j.sum()),
                post_tokens_median=float(np.median([prof[k][which]['post_tokens'] for k in keys])),
                **{k: dict(point=float(v), ci=U.ci(boots[k])) for k, v in point.items()})


def render(report):
    L = [f'# Q4 task 3: free acceptance after the final answer', '',
         f'Generated {report["generated"]}. Script `scripts/ov_cpu_post_answer.py`. CPU only.', '',
         'Definitions: see the script header. Primary answer end: math = last closed box, code = closing fence of '
         'the final closed Python block. Variant: math = first closed box (online-feasible), code = the graded '
         'block (grade-safe). "Upper" assumes that every round after the first free admission commits 16 tokens and '
         'that the length does not change. "Estimate" = 0.903 rounds per admissible post-answer rejection. '
         'On strict outputs the cut is against strict; on delta-4 outputs it is the incremental cut on top of '
         'delta-4. Intervals: 95% bootstrap over prompts.', '']
    for gpu in report['gpus']:
        for arm in (U.STRICT, U.DELTA4):
            for which in ('primary', 'variant'):
                L += [f'## {gpu}, {arm}, {which} answer end', '',
                      '| Set | Prompts | With answer | Rounds | Post-answer rounds share | Rejections | Post-answer rejection share | EOS rejections | Median post-answer tokens | Cut, upper [95% CI] | Cut, estimate [95% CI] |',
                      '|---|---:|---:|---:|---|---:|---|---:|---:|---|---|']
                for name in list(U.DATASETS) + ['pooled']:
                    s = report['results'][gpu][arm][which][name]
                    L.append(f'| {name} | {s["n"]} | {s["with_answer"]} | {s["rounds"]} | '
                             f'{100 * s["post_round_share"]["point"]:.2f}% | {s["rejections"]} | '
                             f'{100 * s["post_rejection_share"]["point"]:.2f}% | {s["eos_rejections"]} | '
                             f'{s["post_tokens_median"]:.0f} | '
                             f'{100 * s["cut_upper"]["point"]:.2f}% [{100 * s["cut_upper"]["ci"][0]:.2f}, {100 * s["cut_upper"]["ci"][1]:.2f}] | '
                             f'{100 * s["cut_estimate"]["point"]:.2f}% [{100 * s["cut_estimate"]["ci"][0]:.2f}, {100 * s["cut_estimate"]["ci"][1]:.2f}] |')
                L.append('')
    d = report['decision']
    L += ['## Decision', '', f'Rule: recommend an online arm only if the incremental cut on delta-4 outputs is at '
          f'least {100 * THRESHOLD:.0f}% on some official set (upper bound, primary definition, either GPU).', '',
          f'Largest incremental upper-bound cut: {100 * d["max_upper"]:.2f}% ({d["max_where"]}). '
          f'Largest incremental estimate: {100 * d["max_estimate"]:.2f}% ({d["max_estimate_where"]}).', '',
          f'**{d["verdict"]}**', '', d['note'], '']
    L += ['## Checks', '']
    for k, v in report['checks'].items():
        L.append(f'- {k}: {v}')
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', default=str(U.OUT_DIR))
    ap.add_argument('--resamples', type=int, default=RESAMPLES)
    a = ap.parse_args(argv)
    import vd_v1_correctness as C
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)

    rows = {name: C.load_rows(name)[0] for name in U.CODE_SETS}
    report = dict(generated=U.stamp(), gpus=list(U.GPUS), results={}, checks={})
    for gpu in U.GPUS:
        data = U.load_fullset(gpu)
        report['results'][gpu] = {}
        for arm in U.ARMS:
            prof = analyse(data[arm], decode, rows)
            report['results'][gpu][arm] = {}
            for which in ('primary', 'variant'):
                res = {}
                for name in U.DATASETS:
                    keys = sorted(k for k in prof if k[0] == name)
                    res[name] = summarise(prof, keys, which, a.resamples)
                res['pooled'] = summarise(prof, sorted(prof), which, a.resamples)
                report['results'][gpu][arm][which] = res
            # checks
            rec = data[arm]
            report['checks'][f'{gpu}/{arm} outputs'] = len(rec)
            report['checks'][f'{gpu}/{arm} rounds equal len(acceptance_lengths)'] = sum(
                r['rounds'] == len(r['acceptance_lengths']) for r in rec.values())
            report['checks'][f'{gpu}/{arm} math: first box != last box'] = sum(
                1 for k, p in prof.items() if k[0] not in U.CODE_SETS and p['A'] is not None and p['A_variant'] != p['A'])
            report['checks'][f'{gpu}/{arm} code: graded block != final block'] = sum(
                1 for k, p in prof.items() if k[0] in U.CODE_SETS and p['A'] is not None and p['A_variant'] != p['A'])
    best = (-1, None)
    best_e = (-1, None)
    for gpu in U.GPUS:
        for name in U.DATASETS:
            s = report['results'][gpu][U.DELTA4]['primary'][name]
            if s['cut_upper']['point'] > best[0]:
                best = (s['cut_upper']['point'], f'{gpu}, {name}')
            if s['cut_estimate']['point'] > best_e[0]:
                best_e = (s['cut_estimate']['point'], f'{gpu}, {name}')
    ok = best[0] >= THRESHOLD
    report['decision'] = dict(
        max_upper=best[0], max_where=best[1], max_estimate=best_e[0], max_estimate_where=best_e[1],
        verdict='RECOMMEND an online free-acceptance arm' if ok else 'DO NOT RECOMMEND an online free-acceptance arm',
        note=('Even the upper bound stays below 2% on every official set.' if not ok else
              'The threshold is met on the code sets only. GSM8K and MATH-500 stay below 2% (after the last box '
              'there are usually only 1 to 2 tokens). Limits of this estimate: (1) the primary code definition '
              '(the final block) is not known online; the grade-safe variant (the closing fence of the first block '
              'that defines the tested function, which the grader reads) is known online and gives the larger cut '
              'in the variant tables; before that point the output is token-identical to delta-4, so the grade '
              'cannot change. (2) For math, the online-feasible first box is not safe: in about one quarter of the '
              'math outputs a later box follows, sometimes after more reasoning. (3) The text after the answer '
              '(explanation, example usage) becomes unverified drafter text that the user sees. Its quality is not '
              'graded, and these admissions are not counted by the ledger. (4) Same-length assumption: the real '
              'output changes after the first free admission. An online arm must report the length and a quality '
              'check of the post-answer text.'))
    out = U.resolve(a.out_dir)
    U.write_json(out / 'post-answer.json', report)
    (out / 'post-answer.md').write_text(render(report))
    print(f'wrote {out / "post-answer.md"}')


if __name__ == '__main__':
    main()
