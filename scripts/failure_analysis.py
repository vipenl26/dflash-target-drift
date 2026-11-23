#!/usr/bin/env python
"""Failure-case analysis of the trained models, from saved full-set outputs. CPU only.

Reads the per-prompt output files and grade files of the full-set runs (2,240 prompts: GSM8K, MATH-500,
HumanEval, MBPP) and writes two files into results/failure-analysis:

  summary.json  all counts (accuracy flips, failure types, drafter misses by token type, fragile prompts)
  cases.json    the lost prompts of each system, with the text near the first difference

Parts:
  A  accuracy flips of each system against strict decoding on the same GPU
  B  misses of the trained drafter against the original drafter on identical text (strict rule, 3090)
  C  the full fine-tune of the target (F1-oldfull): math is graded here again, code is graded in the sandbox
  D  gained and lost blocks of the target LoRA runs (read from the block-replay summary)

No model runs. The tokenizer is used only to decode token ids.
"""
import argparse
import collections
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import answer_grading as AG  # noqa: E402

R = ROOT / 'results'
STOP_IDS = {151645, 151643}
SETS = ['gsm8k', 'math500', 'humaneval', 'mbpp']
CODE_SETS = {'humaneval', 'mbpp'}
BLOCK = 16

GRADES_3090 = R / 'stack-3090/stack-3090-fullset-correctness'
GRADES_ROLL = R / 'drafter-rollouts-v1/fullset-correctness'
GRADES_VD = R / 'vd-v1/fullset-correctness'

# id, label, machine, grades of the system, grades of the strict reference, output folder, reference output folder
SYSTEMS = [
    dict(id='stack-3090', label='Trained drafter + relaxed rule', machine='3090', trained='drafter', final=True,
         grades=GRADES_3090 / 'grades-auf-delta4.json', ref=GRADES_3090 / 'grades-strict.json',
         out=R / 'stack-3090-fullset/auf-delta4'),
    dict(id='rule-3090', label='Relaxed rule only (original drafter)', machine='3090', trained='none',
         grades=GRADES_3090 / 'grades-delta-4-k1-m2-ledger.json', ref=GRADES_3090 / 'grades-strict.json',
         out=R / 'vd-v1-3090-fullset/delta-4-k1-m2-ledger'),
    dict(id='auf-strict-3090', label='Trained drafter, strict rule', machine='3090', trained='drafter',
         grades=GRADES_3090 / 'grades-auf-strict.json', ref=GRADES_3090 / 'grades-strict.json',
         out=R / 'stack-3090-fullset/auf-strict'),
    dict(id='rule-praj', label='Relaxed rule only (original drafter)', machine='praj', trained='none',
         grades=GRADES_VD / 'grades-delta-4-k1-m2-ledger.json', ref=GRADES_VD / 'grades-strict.json',
         out=R / 'vd-v1-fullset/delta-4-k1-m2-ledger'),
    dict(id='auf-praj', label='Trained drafter + relaxed rule', machine='praj', trained='drafter',
         grades=GRADES_ROLL / 'grades-auf-delta4.json', ref=GRADES_ROLL / 'grades-strict.json',
         out=R / 'drafter-rollouts-v1-fullset/auf-delta4'),
    dict(id='D2-sampled', label='Drafter on sampled target text', machine='praj', trained='drafter',
         grades=GRADES_ROLL / 'grades-D2-sampled-delta4.json', ref=GRADES_ROLL / 'grades-strict.json',
         out=R / 'drafter-rollouts-v1-fullset/D2-sampled-delta4'),
    dict(id='D3-drafterled', label='Drafter on drafter-led text', machine='praj', trained='drafter',
         grades=GRADES_ROLL / 'grades-D3-drafterled-delta4.json', ref=GRADES_ROLL / 'grades-strict.json',
         out=R / 'drafter-rollouts-v1-fullset/D3-drafterled-delta4'),
    dict(id='D4-free', label='Drafter on its own free text', machine='praj', trained='drafter',
         grades=GRADES_ROLL / 'grades-D4-free-delta4.json', ref=GRADES_ROLL / 'grades-strict.json',
         out=R / 'drafter-rollouts-v1-fullset/D4-free-delta4'),
    dict(id='R3-relaxcut', label='Drafter-led text + relaxed loss cut', machine='praj', trained='drafter',
         grades=GRADES_ROLL / 'grades-R3-relaxcut-delta4.json', ref=GRADES_ROLL / 'grades-strict.json',
         out=R / 'drafter-rollouts-v1-fullset/R3-relaxcut-delta4'),
]
F1 = dict(id='F1-fullft', label='Full fine-tune of the target', machine='praj', trained='target',
          out=R / 'overnight-1029/pulled/fullset/F1-oldfull', ref=GRADES_VD / 'grades-strict.json',
          to_grade=R / 'overnight-1029/bridge/to-grade/fullset-F1-oldfull.jsonl',
          bridge=R / 'overnight-1029/bridge/graded/fullset-F1-oldfull.jsonl')
FRAGILE_ARMS = ['rule-praj', 'auf-praj', 'D2-sampled', 'D3-drafterled', 'D4-free', 'R3-relaxcut']
CASE_SYSTEMS = ['stack-3090', 'rule-3090', 'D2-sampled', 'D3-drafterled', 'D4-free', 'R3-relaxcut', 'F1-fullft']


# ---------------------------------------------------------------- input

def load_grades(path):
    return {(r['dataset'], r['index']): r for r in json.loads(Path(path).read_text())['records']}


def load_outputs(folder):
    out = {}
    for name in SETS:
        for path in sorted(Path(folder).glob(f'{name}.shard*of*.jsonl')):
            for line in path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    out[(rec['dataset'], rec['index'])] = rec
    return out


def load_prompts(data_dir):
    prompts = {}
    for name in SETS:
        lines = (Path(data_dir) / 'dflash-cache' / f'{name}.jsonl').read_text().splitlines()
        for index, line in enumerate(lines):
            prompts[(name, index)] = json.loads(line)['turns'][0]
    return prompts


def cut(ids):
    """(ids before the first stop id, completed). The same rule as scripts/vd_v1_correctness.py."""
    for k, t in enumerate(ids):
        if t in STOP_IDS:
            return list(ids[:k]), True
    return list(ids), False


# ---------------------------------------------------------------- part A: accuracy flips

def code_error(grade):
    tail = ((grade or {}).get('stderr_tail') or '').strip()
    if not tail:
        return None
    last = tail.splitlines()[-1]
    return last.split(':')[0].strip()[:40]


def failure_type(rec):
    """Plain failure class of a graded record that did not pass."""
    name, status = rec['dataset'], rec['status']
    if name in CODE_SETS:
        if status == 'no-code':
            return 'no code block found'
        if status == 'timeout':
            return 'code ran too long'
        err = code_error(rec.get('grade'))
        if err == 'AssertionError':
            return 'code runs, wrong result'
        if err in ('SyntaxError', 'IndentationError'):
            return 'code does not parse'
        if err:
            return 'code crashes (' + err + ')'
        return 'code fails (no message)'
    if status == 'wrong':
        return 'wrong final answer'
    if status == 'no-answer':
        return 'no final answer, text finished' if rec.get('completed') else 'no final answer, cut at the length cap'
    if status == 'unparsed':
        return 'final answer not readable'
    return str(status)


def common_prefix(a, b):
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return k


def first_admission(rec, input_tokens):
    """(output position, entry) of the first admitted token of a relaxed-rule record."""
    best = None
    for block in rec.get('admissions') or []:
        for adm in block.get('admissions') or []:
            pos = block['start'] + adm['t'] + 1 - input_tokens  # t counts draft tokens after the known token
            if best is None or pos < best[0]:
                best = (pos, adm)
    return best


def flips(arm, ref):
    lost, gained, both, neither = [], [], 0, 0
    for key, r in ref.items():
        a = arm[key]
        if r['passed'] and not a['passed']:
            lost.append(key)
        elif a['passed'] and not r['passed']:
            gained.append(key)
        elif a['passed']:
            both += 1
        else:
            neither += 1
    return lost, gained, both, neither


def per_set(keys):
    c = collections.Counter(k[0] for k in keys)
    return {name: c.get(name, 0) for name in SETS}


def system_summary(sysdef, arm, ref, arm_out, ref_out):
    lost, gained, both, neither = flips(arm, ref)
    n = len(ref)
    types = collections.Counter(failure_type(arm[k]) for k in lost)
    types_by_set = {name: dict(collections.Counter(failure_type(arm[k]) for k in lost if k[0] == name)) for name in SETS}
    identical = sum(1 for k in ref if arm_out[k]['output_ids'] == ref_out[k]['output_ids']) if ref_out else None
    div_rel, div_match, gaps_lost = [], 0, []
    for k in lost:
        if not ref_out:
            break
        a_ids, _ = cut(arm_out[k]['output_ids'])
        r_ids, _ = cut(ref_out[k]['output_ids'])
        d = common_prefix(a_ids, r_ids)
        div_rel.append(d / max(1, len(r_ids)))
        fa = first_admission(arm_out[k], arm_out[k]['input_tokens'])
        if fa:
            div_match += int(fa[0] == d)
            gaps_lost.append(fa[1]['gap'])
    # do the lost prompts look different from the other prompts? first admitted token and admission rate
    gaps_all, adm_lost, adm_all = [], [0, 0], [0, 0]
    lost_set = set(lost)
    for k, rec in arm_out.items():
        if not rec.get('admissions'):
            continue
        fa = first_admission(rec, rec['input_tokens'])
        gaps_all.append(fa[1]['gap'])
        count = sum(len(b['admissions']) for b in rec['admissions'])
        for acc_, flag in ((adm_all, True), (adm_lost, k in lost_set)):
            if flag:
                acc_[0] += count
                acc_[1] += rec['output_tokens']
    buckets = [0, 0, 0, 0]  # first difference in the first 10 %, 10-50 %, 50-90 %, last 10 % of the strict text
    for x in div_rel:
        buckets[0 if x < 0.1 else 1 if x < 0.5 else 2 if x < 0.9 else 3] += 1
    acc = lambda g, name=None: sum(1 for k, r in g.items() if r['passed'] and (name is None or k[0] == name))  # noqa: E731
    size = lambda name: sum(1 for k in ref if k[0] == name)  # noqa: E731
    out = dict(
        id=sysdef['id'], label=sysdef['label'], machine=sysdef['machine'], trained=sysdef['trained'], n=n,
        correct_ref=acc(ref), correct_arm=acc(arm), diff_points=round(100 * (acc(arm) - acc(ref)) / n, 3),
        lost=len(lost), gained=len(gained), both_pass=both, both_fail=neither,
        lost_by_set=per_set(lost), gained_by_set=per_set(gained),
        set_sizes={name: size(name) for name in SETS},
        acc_by_set={name: dict(ref=acc(ref, name), arm=acc(arm, name)) for name in SETS},
        failure_types=dict(types.most_common()), failure_types_by_set=types_by_set,
        identical_outputs=identical,
        first_difference_buckets=buckets if div_rel else None,
        first_difference_is_first_admission=dict(match=div_match, of=len(gaps_lost)) if gaps_lost else None,
        mean_gap_first_admission_lost=round(sum(gaps_lost) / len(gaps_lost), 3) if gaps_lost else None,
        mean_gap_first_admission_all=round(sum(gaps_all) / len(gaps_all), 3) if gaps_all else None,
        admissions_per_100_lost=round(100 * adm_lost[0] / adm_lost[1], 3) if adm_lost[1] else None,
        admissions_per_100_all=round(100 * adm_all[0] / adm_all[1], 3) if adm_all[1] else None,
        rounds=dict(arm=sum(r['rounds'] for r in arm_out.values()), ref=sum(r['rounds'] for r in ref_out.values()))
        if ref_out else None,
        length=dict(arm=sum(r['output_tokens'] for r in arm_out.values()),
                    ref=sum(r['output_tokens'] for r in ref_out.values())) if ref_out else None,
    )
    if out['rounds']:
        out['rounds_ratio'] = round(out['rounds']['arm'] / out['rounds']['ref'], 4)
        out['length_ratio'] = round(out['length']['arm'] / out['length']['ref'], 4)
    return out, lost, gained


def clip(text, n, tail=False):
    if text is None:
        return ''
    if len(text) <= n:
        return text
    return ('…' + text[-n:]) if tail else (text[:n] + '…')


def make_case(key, sysid, arm, ref, arm_out, ref_out, prompts):
    a, r = arm[key], ref[key]
    ta, tr = a.get('text') or '', r.get('text') or ''
    d = common_prefix(ta, tr)
    case = dict(
        sys=sysid, set=key[0], index=key[1], task=a.get('task_id'), prompt=clip(prompts.get(key, ''), 900),
        type=failure_type(a), expected=clip(str(a.get('expected')), 120) if a.get('expected') is not None else None,
        ref_answer=clip(str(r.get('predicted')), 120) if r.get('predicted') is not None else None,
        arm_answer=clip(str(a.get('predicted')), 120) if a.get('predicted') is not None else None,
        ref_tokens=r['output_tokens'], arm_tokens=a['output_tokens'], arm_completed=bool(a.get('completed')),
        ref_rounds=ref_out[key]['rounds'] if ref_out else None, arm_rounds=arm_out[key]['rounds'],
        diff_char=d, diff_rel=round(d / max(1, len(tr)), 3),
        before=clip(tr[:d], 260, tail=True),
    )
    # the text after the first difference: all of it if short, else its start and its end (no overlap)
    for name, text in (('ref', tr[d:]), ('arm', ta[d:])):
        short = len(text) <= 760
        case[name + '_after'] = text if short else text[:440] + '…'
        case[name + '_end'] = '' if short else '…' + text[-280:]
    err = (a.get('grade') or {}).get('stderr_tail')
    if err:
        case['error'] = clip(err.strip(), 420, tail=True)
    fa = first_admission(arm_out[key], arm_out[key]['input_tokens']) if arm_out[key].get('admissions') else None
    if fa:
        case['admission'] = dict(pos=fa[0], gap=round(fa[1]['gap'], 2), p_top=round(fa[1].get('p_argmax', 0), 3))
        case['admissions_total'] = sum(len(b['admissions']) for b in arm_out[key]['admissions'])
    return case


# ---------------------------------------------------------------- part B: drafter misses on identical text

WORD = re.compile(r"[^\W\d_]", re.UNICODE)


def token_class(piece, prev_piece):
    """Plain class of one token string."""
    if piece.strip() == '':
        return 'line break or spacing'
    t = piece.strip()
    if re.fullmatch(r'[0-9][0-9.,]*', t):
        return 'number'
    if t.startswith('\\'):
        return 'symbol or markup'
    if not any(ch.isalnum() for ch in t):
        if all(ch in '.,;:!?\'"()' for ch in t):
            return 'punctuation'
        return 'symbol or markup'
    starts = piece[0].isspace() or prev_piece is None or not prev_piece[-1:].isalnum()
    if WORD.search(t):
        return 'start of a word' if starts else 'inside a word'
    return 'other'


def trace(rec):
    """Per output position: 'a' accepted draft token, 'r' rejected (target corrected it), 'b' not drafted
    (first token, or the token after a full block). Positions are over output_ids of a strict-rule record."""
    n = len(rec['output_ids'])
    state = ['a'] * n
    block_offset = [0] * n
    pos = 0
    if n:
        state[0] = 'b'
    for length in rec['acceptance_lengths']:
        for k in range(1, length):
            if pos + k < n:
                block_offset[pos + k] = k
        nxt = pos + length
        if nxt < n:
            if length < BLOCK:
                state[nxt] = 'r'
                block_offset[nxt] = length
            else:
                state[nxt] = 'b'
        pos = nxt
    return state, block_offset


def drafter_misses(pin_out, auf_out, tok, examples=14):
    pieces = {}

    def piece(i):
        if i not in pieces:
            pieces[i] = tok.decode([i])
        return pieces[i]

    cls_stats = collections.defaultdict(lambda: collections.Counter())
    set_stats = collections.defaultdict(lambda: collections.Counter())
    pos_stats = collections.defaultdict(lambda: collections.Counter())
    off_stats = {'pin': collections.Counter(), 'auf': collections.Counter()}
    off_trials = {'pin': collections.Counter(), 'auf': collections.Counter()}
    tok_stats = collections.defaultdict(lambda: collections.Counter())
    overlap = collections.Counter()
    prompt_rows, identical = [], 0
    pos_edges = [(0, 16, 'tokens 1-16'), (16, 64, '17-64'), (64, 256, '65-256'), (256, 1024, '257-1024'),
                 (1024, 10 ** 9, 'after 1024')]

    def pos_name(p):
        for lo, hi, name in pos_edges:
            if lo <= p < hi:
                return name

    for key in sorted(pin_out):
        p_rec, a_rec = pin_out[key], auf_out[key]
        if p_rec['output_ids'] != a_rec['output_ids']:
            continue
        identical += 1
        ids = p_rec['output_ids']
        stop = next((k for k, t in enumerate(ids) if t in STOP_IDS), len(ids) - 1)
        sp, op = trace(p_rec)
        sa, oa = trace(a_rec)
        prev = None
        miss_p = miss_a = 0
        for k in range(stop + 1):
            s = piece(ids[k])
            c = 'end of answer' if ids[k] in STOP_IDS else token_class(s, prev)
            prev = s
            for who, st, off in (('pin', sp[k], op[k]), ('auf', sa[k], oa[k])):
                if st == 'b':
                    continue
                miss = int(st == 'r')
                for table, name in ((cls_stats, c), (set_stats, key[0]), (pos_stats, pos_name(k))):
                    table[name][who + '_n'] += 1
                    table[name][who + '_miss'] += miss
                off_trials[who][off] += 1
                off_stats[who][off] += miss
                tok_stats[s][who + '_n'] += 1
                tok_stats[s][who + '_miss'] += miss
            if sp[k] == 'r' and sa[k] == 'r':
                overlap['both'] += 1
            elif sp[k] == 'r':
                overlap['fixed' if sa[k] == 'a' else 'pin_only_other'] += 1
            elif sa[k] == 'r':
                overlap['new' if sp[k] == 'a' else 'auf_only_other'] += 1
            miss_p += int(sp[k] == 'r')
            miss_a += int(sa[k] == 'r')
        prompt_rows.append(dict(set=key[0], index=key[1], tokens=stop + 1, rounds_pin=p_rec['rounds'],
                                rounds_auf=a_rec['rounds'], miss_pin=miss_p, miss_auf=miss_a))

    def table(stats, order=None):
        rows = []
        for name in (order or sorted(stats, key=lambda x: -stats[x]['auf_miss'])):
            s = stats[name]
            rows.append(dict(name=name, n_pin=s['pin_n'], miss_pin=s['pin_miss'], n_auf=s['auf_n'],
                             miss_auf=s['auf_miss'],
                             rate_pin=round(s['pin_miss'] / max(1, s['pin_n']), 4),
                             rate_auf=round(s['auf_miss'] / max(1, s['auf_n']), 4)))
        return rows

    worse = sum(1 for r in prompt_rows if r['rounds_auf'] > r['rounds_pin'])
    same = sum(1 for r in prompt_rows if r['rounds_auf'] == r['rounds_pin'])
    by_set_prompt = {}
    for name in SETS:
        rows = [r for r in prompt_rows if r['set'] == name]
        by_set_prompt[name] = dict(
            prompts=len(rows), worse=sum(1 for r in rows if r['rounds_auf'] > r['rounds_pin']),
            same=sum(1 for r in rows if r['rounds_auf'] == r['rounds_pin']),
            better=sum(1 for r in rows if r['rounds_auf'] < r['rounds_pin']),
            rounds_pin=sum(r['rounds_pin'] for r in rows), rounds_auf=sum(r['rounds_auf'] for r in rows))
    ratios = sorted(r['rounds_auf'] / r['rounds_pin'] for r in prompt_rows if r['rounds_pin'] >= 5)
    hist_edges = [0.0, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 9.9]
    hist = [sum(1 for x in ratios if lo <= x < hi) for lo, hi in zip(hist_edges, hist_edges[1:])]
    exact_one = sum(1 for x in ratios if x == 1.0)
    top = sorted(((s, v) for s, v in tok_stats.items() if v['auf_n'] >= 300), key=lambda x: -x[1]['auf_miss'])[:examples]
    hardest = sorted(((s, v) for s, v in tok_stats.items() if v['auf_n'] >= 300),
                     key=lambda x: -x[1]['auf_miss'] / x[1]['auf_n'])[:examples]
    fmt = lambda items: [dict(token=s, n=v['auf_n'], miss_auf=v['auf_miss'], miss_pin=v['pin_miss'],  # noqa: E731
                              rate_auf=round(v['auf_miss'] / v['auf_n'], 4),
                              rate_pin=round(v['pin_miss'] / max(1, v['pin_n']), 4)) for s, v in items]
    worst = sorted((r for r in prompt_rows if r['rounds_pin'] >= 20), key=lambda r: -r['rounds_auf'] / r['rounds_pin'])[:12]
    return dict(
        prompts=len(prompt_rows), identical_outputs=identical, total_prompts=len(pin_out),
        rounds_pin=sum(r['rounds_pin'] for r in prompt_rows), rounds_auf=sum(r['rounds_auf'] for r in prompt_rows),
        misses_pin=sum(r['miss_pin'] for r in prompt_rows), misses_auf=sum(r['miss_auf'] for r in prompt_rows),
        overlap=dict(overlap), prompts_worse=worse, prompts_same=same, prompts_better=len(prompt_rows) - worse - same,
        by_set_prompts=by_set_prompt,
        by_class=table(cls_stats), by_set=table(set_stats, SETS), by_position=table(pos_stats, [e[2] for e in pos_edges]),
        by_block_offset=[dict(offset=k, trials_pin=off_trials['pin'][k], miss_pin=off_stats['pin'][k],
                              trials_auf=off_trials['auf'][k], miss_auf=off_stats['auf'][k],
                              rate_pin=round(off_stats['pin'][k] / max(1, off_trials['pin'][k]), 4),
                              rate_auf=round(off_stats['auf'][k] / max(1, off_trials['auf'][k]), 4))
                         for k in range(1, BLOCK)],
        ratio_hist=dict(edges=hist_edges, counts=hist, exactly_one=exact_one, prompts=len(ratios)),
        most_missed_tokens=fmt(top), hardest_tokens=fmt(hardest), worst_prompts=worst)


# ---------------------------------------------------------------- part C: full fine-tune of the target

def grade_math(name, text, expected):
    boxed = AG.last_boxed(text)
    if name == 'gsm8k':
        value = AG.gsm8k_number(boxed)
        if boxed is None:
            status = 'no-answer'
        elif value is None:
            status = 'unparsed'
        else:
            status = 'correct' if AG._fraction_text(value) == expected else 'wrong'
        return dict(passed=status == 'correct', status=status, predicted=boxed, expected=expected)
    kind = AG.math_equiv(boxed, expected) if boxed is not None else None
    status = 'no-answer' if boxed is None else ('correct' if kind else 'wrong')
    return dict(passed=bool(kind), status=status, predicted=boxed, expected=expected)


def grade_f1(out, ref, tok, sandbox=True):
    """Grade records of the F1 arm. Math: this script. Code: the sandbox (to get the error text); the pass flag
    is checked against the grades of the overnight run."""
    graded, check = {}, dict(math_ref_agree=0, math_ref_total=0, code_agree=0, code_total=0)
    for key, rec in out.items():
        ids, completed = cut(rec['output_ids'])
        text = tok.decode(ids)
        base = dict(dataset=key[0], index=key[1], task_id=ref[key].get('task_id'), output_tokens=rec['output_tokens'],
                    completed=completed, text=text)
        if key[0] in CODE_SETS:
            graded[key] = base
            continue
        g = grade_math(key[0], text, ref[key]['expected'])
        graded[key] = dict(base, **g, grade={})
        again = grade_math(key[0], ref[key]['text'], ref[key]['expected'])
        check['math_ref_total'] += 1
        check['math_ref_agree'] += int(again['passed'] == ref[key]['passed'])
    bridge = {}
    for line in F1['bridge'].read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            name, index = row['key'].split('|')[-2:]
            bridge[(name, int(index))] = row
    jobs = []
    for line in F1['to_grade'].read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            name, index = row['key'].split('|')[-2:]
            jobs.append(((name, int(index)), row))
    results = {}
    if sandbox:
        import code_grading as CG
        graders = dict(humaneval=CG.grade_humaneval, mbpp=CG.grade_mbpp)

        def run(job):
            key, row = job
            try:
                return key, graders[key[0]](row['row'], graded[key]['text'])
            except Exception as exc:  # noqa: BLE001
                return key, dict(passed=False, status='grader-error', stderr_tail=f'{type(exc).__name__}: {exc}')
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = dict(pool.map(run, jobs))
    for key, row in jobs:
        b = bridge[key]
        g = results.get(key)
        check['code_total'] += 1
        if g is not None:
            check['code_agree'] += int(bool(g['passed']) == bool(b['passed']))
        # The pass flag of the overnight run is the record. The sandbox run here gives the error text only.
        graded[key].update(passed=bool(b['passed']), status=b['status'], predicted=None, expected=None,
                           grade=dict(stderr_tail=(g or {}).get('stderr_tail', '')) if not b['passed'] else {})
        if g is not None and not b['passed'] and g.get('status') in ('no-code', 'timeout'):
            graded[key]['status'] = g['status']
    return graded, check


# ---------------------------------------------------------------- part D: block replay of the target LoRA runs

def replay_rows():
    rows = []
    path = R / 'levers-v1/block-replay/summary.md'
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) < 12 or cells[1] != 'cache-dflash-32' or cells[2] != 'all':
            continue
        ratio = re.match(r'([0-9.]+) \(([0-9.]+)-([0-9.]+)\)', cells[5])
        gained = int(cells[7].split('(')[0])
        r1 = cells[9].split('/')
        rows.append(dict(adapter=cells[0], blocks=int(cells[3]), ratio=float(ratio.group(1)),
                         lo=float(ratio.group(2)), hi=float(ratio.group(3)), gained=gained, lost=int(cells[8]),
                         recall_1nat=round(int(r1[0]) / int(r1[1]), 4)))
    return rows


# ---------------------------------------------------------------- web page

WRAP_HEAD = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
             '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
             '<style>body{margin:0}[hidden]{display:none!important}img{max-width:100%}</style>\n</head>\n<body>\n')


def build_site(out_dir):
    """Put summary.json and cases.json into page.template.html. Writes index.html (opens from disk) and
    page.html (the same page without the document wrapper)."""
    template = out_dir / 'page.template.html'
    if not template.is_file():
        return None
    safe = lambda text: text.replace('</', '<\\/').replace('<!--', '<\\!--')  # noqa: E731
    summary = json.dumps(json.loads((out_dir / 'summary.json').read_text()), separators=(',', ':'))
    cases = (out_dir / 'cases.json').read_text()
    page = template.read_text().replace('__SUMMARY__', safe(summary)).replace('__CASES__', safe(cases))
    (out_dir / 'page.html').write_text(page)
    (out_dir / 'index.html').write_text(WRAP_HEAD + page + '\n</body>\n</html>\n')
    return out_dir / 'index.html'


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='/home/vipen/Documents/viplol/data/target-drift')
    p.add_argument('--tokenizer', default='/home/vipen/Documents/viplol/models/Qwen3-4B')
    p.add_argument('--out', default=str(R / 'failure-analysis'))
    p.add_argument('--no-sandbox', action='store_true', help='do not run the F1 code again (no error text)')
    p.add_argument('--site-only', action='store_true', help='only build the web page from the saved JSON files')
    a = p.parse_args(argv)
    if a.site_only:
        print('page', build_site(Path(a.out)))
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(a.data)

    grades, outputs = {}, {}

    def G(path):
        if path not in grades:
            grades[path] = load_grades(path)
        return grades[path]

    def O(path):
        if path not in outputs:
            outputs[path] = load_outputs(path)
        return outputs[path]

    ref_out = {'3090': R / 'vd-v1-3090-fullset/strict', 'praj': R / 'vd-v1-fullset/strict'}
    summary = dict(systems=[], notes={})
    cases, lost_sets = [], {}
    for s in SYSTEMS:
        arm, ref = G(s['grades']), G(s['ref'])
        arm_out, r_out = O(s['out']), O(ref_out[s['machine']])
        row, lost, gained = system_summary(s, arm, ref, arm_out, r_out)
        summary['systems'].append(row)
        lost_sets[s['id']] = set(lost)
        if s['id'] in CASE_SYSTEMS:
            cases += [make_case(k, s['id'], arm, ref, arm_out, r_out, prompts) for k in sorted(lost)]
        print(f"{s['id']:16s} {row['correct_arm']}/{row['n']} vs {row['correct_ref']}  lost {row['lost']} gained "
              f"{row['gained']}  rounds x{row.get('rounds_ratio')}", flush=True)

    # C: the full fine-tune of the target
    ref = G(F1['ref'])
    f1_out, r_out = O(F1['out']), O(ref_out['praj'])
    f1, check = grade_f1(f1_out, ref, tok, sandbox=not a.no_sandbox)
    row, lost, gained = system_summary(F1, f1, ref, f1_out, r_out)
    row['grading_check'] = check
    lens = lambda keys: round(sum(f1_out[k]['output_tokens'] for k in keys) /  # noqa: E731
                              max(1, sum(r_out[k]['output_tokens'] for k in keys)), 4)
    row['length_ratio_lost'] = lens(lost)
    row['length_ratio_kept'] = lens([k for k in ref if ref[k]['passed'] and f1[k]['passed']])
    summary['systems'].append(row)
    lost_sets[F1['id']] = set(lost)
    cases += [make_case(k, F1['id'], f1, ref, f1_out, r_out, prompts) for k in sorted(lost)]
    print(f"{F1['id']:16s} {row['correct_arm']}/{row['n']} vs {row['correct_ref']}  lost {row['lost']} gained "
          f"{row['gained']}  check {check}", flush=True)

    # GPU noise floor: strict on praj against strict on the 3090 (same method, other GPU)
    a_ref, b_ref = G(GRADES_VD / 'grades-strict.json'), G(GRADES_3090 / 'grades-strict.json')
    lost, gained, both, neither = flips(b_ref, a_ref)
    a_o, b_o = O(ref_out['praj']), O(ref_out['3090'])
    summary['gpu_noise'] = dict(
        lost=len(lost), gained=len(gained), lost_by_set=per_set(lost), gained_by_set=per_set(gained),
        correct_praj=sum(r['passed'] for r in a_ref.values()), correct_3090=sum(r['passed'] for r in b_ref.values()),
        identical_outputs=sum(1 for k in a_o if a_o[k]['output_ids'] == b_o[k]['output_ids']), n=len(a_ref))

    # fragile prompts: how many of the six relaxed-rule systems on praj lose the same prompt
    count = collections.Counter()
    for sid in FRAGILE_ARMS:
        for k in lost_sets[sid]:
            count[k] += 1
    hist = collections.Counter(count.values())
    strict_pass = [k for k, r in G(GRADES_VD / 'grades-strict.json').items() if r['passed']]
    rates = [len(lost_sets[sid]) / len(strict_pass) for sid in FRAGILE_ARMS]
    # expected number of prompts lost by exactly m of the systems if the losses were independent across prompts
    dist = [1.0]
    for q in rates:
        dist = [(dist[i] * (1 - q) if i < len(dist) else 0) + (dist[i - 1] * q if i > 0 else 0)
                for i in range(len(dist) + 1)]
    summary['fragile'] = dict(
        systems=FRAGILE_ARMS, strict_pass=len(strict_pass),
        hist={str(m): hist.get(m, 0) for m in range(1, len(FRAGILE_ARMS) + 1)},
        expected_if_independent={str(m): round(dist[m] * len(strict_pass), 2) for m in range(1, len(FRAGILE_ARMS) + 1)},
        lost_any=len(count), by_set_4plus=per_set([k for k, v in count.items() if v >= 4]),
        top=[dict(set=k[0], index=k[1], systems=v, prompt=clip(prompts.get(k, ''), 200))
             for k, v in sorted(count.items(), key=lambda x: (-x[1], x[0]))[:30]])
    fragile_keys = {f'{k[0]}|{k[1]}': v for k, v in count.items()}
    for c in cases:
        c['fragile'] = fragile_keys.get(f"{c['set']}|{c['index']}", 0)

    # B: trained drafter against the original drafter on identical text (strict rule, 3090)
    summary['drafter'] = drafter_misses(O(R / 'vd-v1-3090-fullset/strict'), O(R / 'stack-3090-fullset/auf-strict'), tok)
    d = summary['drafter']
    print(f"drafter: identical {d['identical_outputs']}/{d['total_prompts']} rounds {d['rounds_pin']} -> "
          f"{d['rounds_auf']} misses {d['misses_pin']} -> {d['misses_auf']} overlap {d['overlap']}", flush=True)

    summary['replay'] = replay_rows()
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1))
    (out_dir / 'cases.json').write_text(json.dumps(cases))
    print('cases', len(cases), 'bytes', (out_dir / 'cases.json').stat().st_size)
    print('page', build_site(out_dir))


if __name__ == '__main__':
    main()
