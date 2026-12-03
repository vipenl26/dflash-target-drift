"""Quality checks of the DSpark ladder (2026-11-24, docs/dspark-ladder-plan-2026-11-24.md, section 5). CPU, friday.

Reads <data root>/<run>/arms.json, arms/<arm>.jsonl and (when it is there) scores.jsonl (scripts/ladder_score.py).
Writes into --out (default results/dspark-ladder):
  quality.md, quality.json   one row per arm: measured share, loops, completed, mean length, correct answers on the
                             32 dev rows with references (8 GSM8K, 8 MATH, 16 MBPP), boxed-answer agreement with L0 on
                             the train math rows, target NLL and rare-token rate, blind grade, pass or fail
  grading/packet.jsonl       12 prompts x 8 arms, shuffled, arm names hidden (for the blind grader)
  grading/key.json           item -> (arm, prompt id). Do not give this file to the grader.
  (2026-11-26, gap sweep) also: 'dev rows' = correct on the 32 old dev rows (comparable with the ladder runs), and
  'vs L0' = paired count on the reference rows (both correct / L0 only / arm only). Rows of partition 'reference'
  are not used for the 12 blind-grade prompts, so these stay the same 12 as in the ladder runs.
  grading/grades.json        written by the grader: {"<item>": 1..5}. Read back when it is there.
  samples.html               the same 12 prompts at each level; drafter-only tokens marked

Graders: answer_grading.grade_gsm8k and grade_math500 (reference = last box of the MATH solution) and
code_grading.grade_mbpp (bwrap sandbox, 10 s limit), the graders of the 3090 full-set evals.

Pass rule (fixed before the run, plan section 5). An arm passes when all are true:
  1. loops <= 10 % and completed >= 85 %;
  2. blind grade: mean >= 4.0 and at most 10 % of the answers graded 1 or 2;
  3. correct answers on the 32 reference rows >= L0 correct - 3.
The highest level with a passing arm is the level for the full run.
"""
import argparse
import html
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from dspark_ladder import read_jsonl, write_json, stamp, RUN, SOURCE_RUN  # noqa: E402

GRADE_SEED = 20261124
GRADE_PICK = (('train', 'chat', 3), ('train', 'stem', 2), ('train', 'math', 2), ('train', 'code', 2),
              ('mbpp', None, 1), ('gsm8k', None, 1), ('alpaca', None, 1))
LOOPS_MAX, COMPLETED_MIN, GRADE_MEAN_MIN, GRADE_LOW_MAX, CORRECT_SLACK = 0.10, 0.85, 4.0, 0.10, 3
PACKET_CHARS = 8000


# ---------------------------------------------------------------- correctness

def ref_kind(row):
    """'gsm8k', 'math' or 'mbpp' for a dev row with a reference, else None."""
    if row.get('partition') == 'train':
        return None
    head = row['id'].split(':')[0]
    if head == 'gsm8k':
        return 'gsm8k'
    if head == 'math' and row.get('answer'):
        return 'math'
    if head == 'mbpp' and row.get('test_list'):
        return 'mbpp'
    return None


def grade_row(row, text):
    """dict(kind, passed, status) for a reference row, else None."""
    import answer_grading as AG
    kind = ref_kind(row)
    if kind == 'gsm8k':
        g = AG.grade_gsm8k(row, text)
    elif kind == 'math':
        g = AG.grade_math500(dict(answer=AG.last_boxed(row['answer'])), text)
    elif kind == 'mbpp':
        import code_grading as CG
        r = dict(row)
        r.setdefault('test_imports', [row['test_setup_code']] if row.get('test_setup_code') else [])
        r.setdefault('code', row.get('answer') or '')  # the pilot rows keep the MBPP reference code in 'answer'
        g = CG.grade_mbpp(r, text)
    else:
        return None
    return dict(kind=kind, passed=bool(g['passed']), status=g['status'])


def boxed_agree(text_a, text_b):
    """True when both texts have a final box and the boxes are equal (answer_grading.math_equiv); None when a box
    is missing."""
    import answer_grading as AG
    a, b = AG.last_boxed(text_a), AG.last_boxed(text_b)
    if a is None or b is None:
        return None
    return bool(AG.math_equiv(a, b))


# ---------------------------------------------------------------- blind grading

def grading_prompts(prompts, seed=GRADE_SEED):
    """12 prompt ids spread over the domains (GRADE_PICK), fixed by the seed."""
    rng = random.Random(seed)
    out = []
    for part, dom, k in GRADE_PICK:
        if part == 'train':
            pool = [p['id'] for p in prompts if p.get('partition') == 'train' and p.get('domain') == dom]
        else:  # 2026-11-26: the gap sweep adds partition 'reference' rows; they stay out, so the 12 ids do not change
            pool = [p['id'] for p in prompts if p.get('partition') not in ('train', 'reference')
                    and p['id'].split(':')[0] == part]
        out.extend(rng.sample(pool, min(k, len(pool))))
    return out


def grading_packet(ids, arms, by_arm, prompts_by_id, seed=GRADE_SEED):
    """(packet items, key). Items shuffled with the seed; item names g001, g002, ..."""
    pairs = [(a, i) for i in ids for a in arms if i in by_arm.get(a, {})]
    random.Random(seed + 1).shuffle(pairs)
    packet, key = [], {}
    for n, (a, i) in enumerate(pairs, 1):
        item = f'g{n:03d}'
        text = by_arm[a][i]['text']
        packet.append(dict(item=item, prompt=prompts_by_id[i]['prompt'], answer=text[:PACKET_CHARS],
                           answer_cut=len(text) > PACKET_CHARS))
        key[item] = dict(arm=a, id=i)
    return packet, key


def grade_stats(grades, key):
    """{arm: dict(n, mean, low)} from {item: 1..5}; low = share of grades 1 or 2."""
    out = {}
    for item, g in grades.items():
        if item not in key:
            continue
        out.setdefault(key[item]['arm'], []).append(int(g))
    return {a: dict(n=len(v), mean=round(sum(v) / len(v), 3), low=round(sum(1 for x in v if x <= 2) / len(v), 3))
            for a, v in out.items()}


# ---------------------------------------------------------------- pass rule

def passes(stats, l0_correct):
    """(passed, reasons). stats: loops, completed, correct, grade_mean, grade_low (None = not known yet)."""
    why = []
    if stats['loops'] > LOOPS_MAX:
        why.append(f"loops {stats['loops']:.3f} > {LOOPS_MAX}")
    if stats['completed'] < COMPLETED_MIN:
        why.append(f"completed {stats['completed']:.3f} < {COMPLETED_MIN}")
    if stats.get('grade_mean') is None:
        why.append('no blind grade')
    else:
        if stats['grade_mean'] < GRADE_MEAN_MIN:
            why.append(f"grade mean {stats['grade_mean']} < {GRADE_MEAN_MIN}")
        if stats['grade_low'] > GRADE_LOW_MAX:
            why.append(f"graded 1-2 {stats['grade_low']} > {GRADE_LOW_MAX}")
    if l0_correct is not None and stats['correct'] < l0_correct - CORRECT_SLACK:
        why.append(f"correct {stats['correct']} < L0 {l0_correct} - {CORRECT_SLACK}")
    return not why, why


def best_level(table):
    """The highest level with a passing arm, and the passing arms. table: {arm: dict(level, passed)}."""
    ok = [(v['level'], a) for a, v in table.items() if v['passed'] and v['level'] is not None]
    if not ok:
        return None, []
    top = max(lv for lv, _ in ok)
    return top, sorted(a for lv, a in ok if lv == top)


# ---------------------------------------------------------------- samples page

def marked_html(ids, positions, decode_one):
    pos = set(positions)
    parts = []
    for i, t in enumerate(ids):
        s = html.escape(decode_one(t))
        parts.append(f'<mark>{s}</mark>' if i in pos else s)
    return ''.join(parts)


def samples_page(ids, arms, by_arm, prompts_by_id, summary, decode_one):
    css = ('body{font-family:system-ui,sans-serif;margin:16px;max-width:1100px;background:#fff;color:#111}'
           'pre{white-space:pre-wrap;word-wrap:break-word;font-size:13px;background:#f6f6f6;padding:8px;'
           'border-radius:4px}mark{background:#ffd27a}h2{border-top:2px solid #999;padding-top:12px}'
           'details{margin:6px 0}summary{cursor:pointer;font-weight:600}')
    out = ['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" '
           'content="width=device-width,initial-scale=1"><title>DSpark ladder samples</title>'
           f'<style>{css}</style></head><body><h1>DSpark ladder samples</h1>'
           f'<p>Made {html.escape(stamp())}. Marked tokens: drafter-only (admitted, not the target argmax).</p>']
    for i in ids:
        out.append(f'<h2>{html.escape(i)}</h2><pre>{html.escape(prompts_by_id[i]["prompt"])}</pre>')
        for a in arms:
            r = by_arm.get(a, {}).get(i)
            if r is None:
                continue
            s = summary.get(a, {})
            head = (f"{a} (T {r['temperature']:g}, row share {r['share']:.3f}, {r['output_tokens']} tokens, "
                    f"loop {r['loop']}, completed {r['completed']}; arm share {s.get('share', 0):.3f})")
            body = marked_html(r['output_ids'], r['drafter_only_positions'], decode_one)
            out.append(f'<details><summary>{html.escape(head)}</summary><pre>{body}</pre></details>')
    out.append('</body></html>')
    return '\n'.join(out)


# ---------------------------------------------------------------- table

def paired_vs_l0(arm_grades, l0_grades):
    """Paired count on the reference rows that both arms have: both correct, L0 only, arm only, neither."""
    ids = [i for i in arm_grades if i in l0_grades]
    out = dict(n=len(ids), both=0, l0_only=0, arm_only=0, neither=0)
    for i in ids:
        a, b = arm_grades[i]['passed'], l0_grades[i]['passed']
        out['both' if a and b else 'l0_only' if b else 'arm_only' if a else 'neither'] += 1
    return out


def arm_table(arms_plan, by_arm, prompts_by_id, scores, grades_by_arm, grade=grade_row):
    l0 = by_arm.get('L0', {})
    graded = {}
    for x in arms_plan:
        rows = by_arm.get(x['arm'], {}).values()
        gr = {r['id']: grade(prompts_by_id[r['id']], r['text']) for r in rows}
        graded[x['arm']] = {i: v for i, v in gr.items() if v is not None}
    table = {}
    for x in arms_plan:
        a = x['arm']
        rs = list(by_arm.get(a, {}).values())
        if not rs:
            continue
        tok = sum(r['output_tokens'] for r in rs)
        g = list(graded[a].values())
        old = [v for i, v in graded[a].items() if prompts_by_id[i].get('partition') != 'reference']
        math_train = [r for r in rs if r['partition'] == 'train' and r['domain'] == 'math' and r['id'] in l0]
        agree = [boxed_agree(r['text'], l0[r['id']]['text']) for r in math_train] if a != 'L0' else []
        sc = [scores[(a, r['id'])] for r in rs if (a, r['id']) in scores]
        do = [s['nll_drafter_only'] for s in sc if s['nll_drafter_only'] is not None]
        gs = grades_by_arm.get(a, {})
        table[a] = dict(level=x['level'], temperature=x['temperature'], rows=len(rs),
                        share=round(sum(r['drafter_only'] for r in rs) / tok, 4) if tok else 0.0,
                        loops=round(sum(r['loop'] for r in rs) / len(rs), 4),
                        completed=round(sum(r['completed'] for r in rs) / len(rs), 4),
                        mean_output_tokens=round(tok / len(rs), 1),
                        correct=sum(v['passed'] for v in g), graded_rows=len(g),
                        correct_dev=f"{sum(v['passed'] for v in old)}/{len(old)}",
                        paired_l0=paired_vs_l0(graded[a], graded.get('L0', {})) if a != 'L0' else None,
                        correct_by_kind={k: f"{sum(v['passed'] for v in g if v['kind'] == k)}/"
                                            f"{sum(1 for v in g if v['kind'] == k)}" for k in ('gsm8k', 'math', 'mbpp')},
                        math_agree_l0=(f"{sum(1 for v in agree if v)}/{sum(1 for v in agree if v is not None)}"
                                       if a != 'L0' else None),
                        nll_mean=round(sum(s['nll_mean'] for s in sc if s['nll_mean'] is not None) / len(sc), 4)
                        if sc else None,
                        nll_drafter_only=round(sum(do) / len(do), 4) if do else None,
                        rare_rate=round(sum(s['rare_rate'] for s in sc if s['rare_rate'] is not None) / len(sc), 5)
                        if sc else None,
                        grade_mean=gs.get('mean'), grade_low=gs.get('low'), grade_n=gs.get('n'))
    l0c = table.get('L0', {}).get('correct')
    for a, v in table.items():
        v['passed'], v['fail_reasons'] = passes(v, l0c)
    return table


def table_md(table, top, top_arms):
    cols = ('arm', 'T', 'share', 'loops', 'completed', 'mean len', 'correct (gsm8k/math/mbpp)', 'dev rows',
            'vs L0: both/L0 only/arm only', 'math = L0',
            'NLL', 'NLL drafter-only', 'rare', 'grade', 'graded 1-2', 'pass')
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    f = lambda v, d=3: '-' if v is None else (f'{v:.{d}f}' if isinstance(v, float) else str(v))  # noqa: E731
    for a, v in table.items():
        cb = v['correct_by_kind']
        lines.append('| ' + ' | '.join([
            a, f(v['temperature'], 1), f(v['share']), f(v['loops']), f(v['completed']), f(v['mean_output_tokens'], 0),
            f"{v['correct']}/{v['graded_rows']} ({cb['gsm8k']}, {cb['math']}, {cb['mbpp']})",
            v.get('correct_dev') or '-',
            ('-' if not v.get('paired_l0') else
             f"{v['paired_l0']['both']}/{v['paired_l0']['l0_only']}/{v['paired_l0']['arm_only']}"),
            f(v['math_agree_l0']), f(v['nll_mean']), f(v['nll_drafter_only']), f(v['rare_rate'], 4),
            f(v['grade_mean'], 2), f(v['grade_low'], 2),
            'yes' if v['passed'] else 'no: ' + '; '.join(v['fail_reasons'])]) + ' |')
    pick = (f'Highest passing level: {top:.0%} ({", ".join(top_arms)}).' if top is not None
            else 'No arm passes yet.')
    return '\n'.join(lines) + '\n\n' + pick + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data-root', default=str(common.DATA))
    p.add_argument('--run', default=RUN)
    p.add_argument('--source-run', default=SOURCE_RUN)
    p.add_argument('--out', default=str(common.ROOT / 'results' / 'dspark-ladder'))
    p.add_argument('--no-html', action='store_true')
    a = p.parse_args(argv)
    run, out = Path(a.data_root) / a.run, Path(a.out)
    plan = json.loads((run / 'arms.json').read_text())
    prompts = read_jsonl(Path(a.data_root) / a.source_run / 'prompts.jsonl')
    prompts_by_id = {r['id']: r for r in prompts}
    by_arm = {x['arm']: {r['id']: r for r in read_jsonl(run / 'arms' / f"{x['arm']}.jsonl")} for x in plan['arms']}
    scores = {(r['arm'], r['id']): r for r in read_jsonl(run / 'scores.jsonl')}
    arms = [x['arm'] for x in plan['arms'] if by_arm.get(x['arm'])]
    used = [prompts_by_id[i] for i in by_arm.get('L0', {})] or [prompts_by_id[i] for a_ in arms for i in by_arm[a_]]
    gids = grading_prompts(used)
    gdir = out / 'grading'
    packet, key = grading_packet(gids, arms, by_arm, prompts_by_id)
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / 'packet.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in packet))
    write_json(gdir / 'key.json', dict(made=stamp(), seed=GRADE_SEED, prompts=gids, key=key))
    grades = json.loads((gdir / 'grades.json').read_text()) if (gdir / 'grades.json').is_file() else {}
    gstats = grade_stats(grades, key)
    table = arm_table(plan['arms'], by_arm, prompts_by_id, scores, gstats)
    top, top_arms = best_level(table)
    write_json(out / 'quality.json', dict(made=stamp(), run=str(run), calib_shares=plan.get('calib_shares'),
                                          arms=table, best_level=top, best_arms=top_arms,
                                          rule=dict(loops_max=LOOPS_MAX, completed_min=COMPLETED_MIN,
                                                    grade_mean_min=GRADE_MEAN_MIN, grade_low_max=GRADE_LOW_MAX,
                                                    correct_slack=CORRECT_SLACK)))
    (out / 'quality.md').write_text(f'# DSpark ladder quality ({stamp()})\n\n' + table_md(table, top, top_arms))
    if not a.no_html:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(common.BASE))
        summ = json.loads((run / 'summary.json').read_text())['arms'] if (run / 'summary.json').is_file() else {}
        page = samples_page(gids, arms, by_arm, prompts_by_id, summ, lambda t: tok.decode([t]))
        (out / 'samples.html').write_text(page)
    print(table_md(table, top, top_arms))
    return 0


if __name__ == '__main__':
    sys.exit(main())
