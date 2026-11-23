"""Checks for section 8 of docs/failure-analysis-2026-11-17.md: what can be fixed. CPU only, saved outputs only.

Run: nice /home/vipen/.conda/envs/viplol/bin/python scripts/failure_fix_checks.py
"""
import collections
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import failure_analysis as fa
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/home/vipen/Documents/viplol/models/Qwen3-4B')
S = {s['id']: s for s in fa.SYSTEMS}
G = {i: (fa.load_grades(s['grades']), fa.load_grades(s['ref'])) for i, s in S.items()}
print('== 1. per-set lost/gained')
for i, (arm, ref) in G.items():
    lost, gained, _, _ = fa.flips(arm, ref)
    print(f'{i:16s}', ' '.join(f"{n}:{fa.per_set(lost)[n]}/{fa.per_set(gained)[n]}" for n in fa.SETS))
# pooled humaneval over the 6 praj systems + distinct
praj = fa.FRAGILE_ARMS
for name in fa.SETS:
    lc, gc = collections.Counter(), collections.Counter()
    for i in praj:
        lost, gained, _, _ = fa.flips(*G[i])
        for k in lost:
            if k[0] == name: lc[k] += 1
        for k in gained:
            if k[0] == name: gc[k] += 1
    print(name, 'lost by 4+ of 6:', sum(1 for v in lc.values() if v >= 4), 'gained by 4+ of 6:', sum(1 for v in gc.values() if v >= 4),
          'distinct lost', len(lc), 'distinct gained', len(gc))
print('== 2. hybrid on 3090: strict (trained drafter) on one set, stack on the others')
O = {i: fa.load_outputs(S[i]['out']) for i in ['stack-3090', 'auf-strict-3090', 'rule-3090']}
strict_out = fa.load_outputs(fa.R / 'vd-v1-3090-fullset/strict')
arm, ref = G['stack-3090']; aufs, _ = G['auf-strict-3090']
tot_ref = sum(r['rounds'] for r in strict_out.values())
def hyb(off):
    corr = sum((aufs if k[0] in off else arm)[k]['passed'] for k in ref)
    rounds = sum((O['auf-strict-3090'] if k[0] in off else O['stack-3090'])[k]['rounds'] for k in ref)
    return corr, rounds / tot_ref
base = sum(r['passed'] for r in ref.values())
for off in [set(), {'humaneval'}, {'humaneval', 'mbpp'}, {'gsm8k'}, {'math500'}, {'mbpp'}]:
    c, rr = hyb(off)
    print(sorted(off), 'correct', c, 'vs', base, f'({100*(c-base)/2240:+.2f} pt)', f'rounds x{rr:.4f}')
for name in fa.SETS:
    a = sum(O['stack-3090'][k]['rounds'] for k in ref if k[0] == name); s = sum(strict_out[k]['rounds'] for k in ref if k[0] == name)
    u = sum(O['auf-strict-3090'][k]['rounds'] for k in ref if k[0] == name)
    print(name, f'stack rounds x{a/s:.3f}  auf-strict x{u/s:.3f}  share of strict rounds {s/tot_ref:.3f}')
print('== 3. fragile vs GPU noise')
vd_strict = fa.load_grades(fa.GRADES_VD / 'grades-strict.json'); s3090 = fa.load_grades(fa.GRADES_3090 / 'grades-strict.json')
lc = collections.Counter(); gc = collections.Counter()
for i in praj:
    lost, gained, _, _ = fa.flips(*G[i])
    lc.update(lost); gc.update(gained)
gpu_lost = {k for k in vd_strict if vd_strict[k]['passed'] and not s3090[k]['passed']}
gpu_gain = {k for k in vd_strict if not vd_strict[k]['passed'] and s3090[k]['passed']}
npass = sum(r['passed'] for r in vd_strict.values()); nfail = 2240 - npass
for lo, hi in [(1, 1), (2, 3), (4, 6)]:
    ks = [k for k, v in lc.items() if lo <= v <= hi]
    print(f'lost by {lo}-{hi}: {len(ks)} prompts, also lost by GPU change alone: {sum(k in gpu_lost for k in ks)}')
never = [k for k in vd_strict if vd_strict[k]['passed'] and k not in lc]
print('never lost:', len(never), 'lost by GPU alone:', sum(k in gpu_lost for k in never), ' base rate', len(gpu_lost) / npass)
for lo, hi in [(1, 1), (2, 3), (4, 6)]:
    ks = [k for k, v in gc.items() if lo <= v <= hi]
    print(f'gained by {lo}-{hi}: {len(ks)} prompts, also gained by GPU change alone: {sum(k in gpu_gain for k in ks)}')
print('strict-fail prompts', nfail, 'gained by 4+', sum(1 for v in gc.values() if v >= 4), 'distinct gained', len(gc), 'gpu gain base', len(gpu_gain) / nfail)
print('== 4. where is the first let-through token (all 8 relaxed systems pooled; and stack-3090)')
def region(rec):
    f = fa.first_admission(rec, rec['input_tokens'])
    if not f: return None
    pos = f[0]
    text = tok.decode(rec['output_ids'][:pos])
    return ('in code' if text.count('```') % 2 == 1 else 'prose'), pos, len(fa.cut(rec['output_ids'])[0])
tab = collections.defaultdict(lambda: collections.Counter())
for i in S:
    if i == 'auf-strict-3090': continue
    out = O.get(i) or fa.load_outputs(S[i]['out'])
    arm, ref = G[i]
    for k, rec in out.items():
        r = region(rec)
        if r is None: continue
        reg, pos, n = r
        st = 'lost' if ref[k]['passed'] and not arm[k]['passed'] else 'gained' if arm[k]['passed'] and not ref[k]['passed'] else 'same'
        kind = 'code' if k[0] in fa.CODE_SETS else 'math'
        early = 'first 32' if pos < 32 else 'later'
        for scope in ('pooled', i):
            tab[(scope, kind, reg)][st] += 1
            tab[(scope, k[0], early)][st] += 1
for key in sorted(tab):
    if key[0] in ('pooled', 'stack-3090'):
        c = tab[key]; n = sum(c.values())
        print(key, dict(c), f"lost {100*c['lost']/n:.1f}% gained {100*c['gained']/n:.1f}%")
print('== 5. drafter: rough size of a second guess at word starts')
s = json.load(open(fa.R / 'failure-analysis/summary.json'))['drafter']
print({c['name']: (c['miss_auf'], c['n_auf']) for c in s['by_class']})
print('block offsets', [(b['offset'], b['trials_auf'], b['miss_auf']) for b in s['by_block_offset']])
print('== 6. let-through tokens before, inside and after the code block (code sets)')
for sid in ['stack-3090', 'auf-praj']:
    out = fa.load_outputs(S[sid]['out'])
    cnt = collections.Counter(); first = collections.Counter(); nofence = collections.Counter()
    for k, rec in out.items():
        if k[0] not in fa.CODE_SETS: continue
        ids = rec['output_ids']; inp = rec['input_tokens']
        # fence state before each output position
        pieces = [tok.decode([t]) for t in ids]
        state = []; n = 0; acc = ''
        text = ''
        for p in pieces:
            state.append(text.count('```') % 2 == 1)
            text += p
        if '```' not in text: nofence[k[0]] += 1
        poss = sorted(b['start'] + a['t'] + 1 - inp for b in rec.get('admissions') or [] for a in b['admissions'])
        for j, pos in enumerate(poss):
            if pos < len(state):
                reg = 'in code' if state[pos] else ('before code' if '```' not in text[:len(''.join(pieces[:pos]))] else 'after code')
                cnt[(k[0], reg)] += 1
                if j == 0: first[(k[0], reg)] += 1
    print(sid, 'all let-through tokens:', dict(sorted(cnt.items())))
    print(sid, 'first let-through token:', dict(sorted(first.items())), 'answers with no fence:', dict(nofence))
tot = sum(len(b['admissions']) for r in O['stack-3090'].values() for b in r.get('admissions') or [])
print('stack-3090 let-through tokens, all sets:', tot)
