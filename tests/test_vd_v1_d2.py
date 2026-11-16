"""vd-v1 D1/D2 CPU side: grading and labels, judge training and evaluation, the 'mlp' judge type (synthetic, CPU)."""
from pathlib import Path
import json
import math
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import admission as A
import vd_v1_d1_grade as G
import vd_v1_d2_judge as J

HAS_BWRAP = shutil.which('bwrap') is not None
PASS, FAIL, STOP = 1, 2, 151645
DOMAINS = ('gsm8k', 'math', 'mbpp')
SMALL_MLP = dict(proj=8, hidden=16, layers=2, dropout=0.1, lr=3e-3, weight_decay=1e-4, batch=64, max_epochs=25,
                 patience=4)


def decode(ids):
    """Stub decoder: PASS and FAIL markers, other ids as words."""
    return ' '.join('PASS' if t == PASS else 'FAIL' if t == FAIL else f'w{t}' for t in ids)


def stub_grade(row, text):
    words = text.split()
    return dict(passed=bool(words) and words[-1] == 'PASS', status='stub')


STUB_GRADERS = {d: stub_grade for d in DOMAINS}


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def write_jsonl(path, rows, tail=''):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows) + tail)


def synth_d1(root, n_per_domain=40, n_dev=8, H=16, seed=5, harm_signal=2.5):
    """Write a synthetic D1 run (schema of the brief) with a planted harm direction u in h_t.

    Strict pass depends on a prompt latent. For a strict pass, P(d = -1) = sigmoid(-2 + harm_signal * h_t . u);
    for a strict fail, P(d = +1) = 0.2. value_k8 grows with omega. Returns the paths and the planted direction.
    """
    rng = np.random.default_rng(seed)
    root = Path(root)
    d1, prompts_path = root / 'd1', root / 'prompts.jsonl'
    u = rng.normal(size=H)
    u /= np.linalg.norm(u)
    prompts, records, branches = [], {'train': [], 'dev': []}, []
    for split, n in (('train', n_per_domain), ('dev', n_dev)):
        for dom in DOMAINS:
            for i in range(n):
                pid = f'{dom}:{split}/{i}'
                prompts.append(dict(prompt_id=pid, id=pid, pool='synthetic', domain=dom, split=split, source=pid,
                                    prompt='p', input_ids=[5, 6, 7], answer='1', test_list=[],
                                    test_setup_code='' if dom == 'mbpp' else None, alias_function=dom == 'mbpp',
                                    order=i))
                strict_pass = bool(rng.random() < sigmoid(1.0 + rng.normal()))
                n_rounds = int(rng.integers(10, 20))
                acc = rng.integers(1, 9, size=n_rounds).tolist()
                cum = np.concatenate([[0], np.cumsum(acc)])
                L = int(cum[-1])
                out_ids = rng.integers(10, 60, size=L - 2).tolist() + [PASS if strict_pass else FAIL, STOP]
                cands, hts, has = [], [], []
                for r in range(n_rounds - 1):
                    if rng.random() > 0.7:
                        continue
                    t = int(min(acc[r] - 1, 14))
                    gap = float(rng.uniform(0, 8))
                    best = float(-rng.uniform(0.05, 2.0))
                    omega = int(rng.integers(1, 6))
                    cid = len(cands)
                    cands.append(dict(cid=cid, round=r, start=3 + int(cum[r]), t=t, offset=int(cum[r]) + t + 1,
                                      token_c=int(rng.integers(10, 60)), token_r=int(rng.integers(10, 60)), gap=gap,
                                      best_logp=best, logp_c=best - gap, entropy=float(rng.uniform(0, 3)),
                                      rank_log=float(math.log(rng.integers(2, 10))), position=t, omega=omega,
                                      class_c=int(rng.integers(0, 6)), class_r=int(rng.integers(0, 6)),
                                      p_argmax=math.exp(best), kl_eq=1e-3))
                    hts.append(rng.normal(size=H))
                    has.append(rng.normal(size=H))
                rounds = [dict(start=3 + int(cum[r]), strict_accepted=acc[r] - 1, first_mismatch=acc[r] - 1,
                               gap_first=1.0, omega_first=1, exact=[1] * 15, gaps=[0.0] * 15) for r in range(n_rounds)]
                records[split].append(dict(prompt_id=pid, domain=dom, split=split, input_hash='h', input_tokens=3,
                                           output_ids=out_ids, output_tokens=L, completed=True,
                                           acceptance_lengths=acc, rounds=rounds, candidates=cands, seconds=0.1))
                fdir = d1 / 'features' / split
                fdir.mkdir(parents=True, exist_ok=True)
                np.savez(fdir / f'{G.sanitize_id(pid)}.npz',
                         h_t=np.asarray(hts, dtype=np.float16).reshape(len(cands), H),
                         h_after=np.asarray(has, dtype=np.float16).reshape(len(cands), H),
                         cid=np.arange(len(cands), dtype=np.int32))
                if split != 'train':
                    continue
                for c, ht in zip(cands, hts):
                    tier = G.tier_of(c['gap'], G.TIERS)
                    incl = 0.5 if tier == 0 else 1.0
                    if rng.random() > incl:
                        continue
                    z = float(np.dot(np.asarray(ht, dtype=np.float16).astype(np.float32), u))
                    if strict_pass:
                        d = -1 if rng.random() < sigmoid(-2.0 + harm_signal * z) else 0
                    else:
                        d = 1 if rng.random() < 0.2 else 0
                    branch_pass = int(strict_pass) + d
                    j = c['round']
                    tail = rng.integers(1, 9, size=int(rng.integers(3, 12))).tolist()
                    acc_b = acc[:j] + [acc[j] + c['omega'] + 1] + tail
                    Lb = int(sum(acc_b))
                    head = out_ids[:int(cum[j])]
                    ids_b = head + rng.integers(10, 60, size=Lb - len(head) - 2).tolist() + \
                        [PASS if branch_pass else FAIL, STOP]
                    branches.append(dict(prompt_id=pid, domain=dom, cid=c['cid'], round=j, start=c['start'], t=c['t'],
                                         offset=c['offset'], gap=c['gap'], omega=c['omega'], tier=tier,
                                         incl_prob=incl, output_ids=ids_b, output_tokens=Lb, completed=True,
                                         acceptance_lengths=acc_b, admitted=True, prefix_identical=True, seconds=0.2))
    # Bad branches that the grader must exclude, a duplicate record line and a broken last line.
    bad = dict(branches[0])
    branches.append(dict(bad, cid=900, admitted=False))
    branches.append(dict(bad, cid=901, prefix_identical=False))
    write_jsonl(prompts_path, prompts)
    for split, recs in records.items():
        half = len(recs) // 2
        write_jsonl(d1 / 'record' / split / 'shard0of2.jsonl', recs[:half])
        write_jsonl(d1 / 'record' / split / 'shard1of2.jsonl', recs[half:] + recs[-1:])
    half = len(branches) // 2
    write_jsonl(d1 / 'branch' / 'shard0of2.jsonl', branches[:half])
    write_jsonl(d1 / 'branch' / 'shard1of2.jsonl', branches[half:], tail='{"prompt_id": "broken')
    # Smoke runs also write identity/<split>/; the graders must ignore it.
    write_jsonl(d1 / 'identity' / 'train' / 'shard0of1.jsonl', [dict(prompt_id='x', note='ignored')])
    G.common.write_json(d1 / 'manifest.json', dict(decoder=dict(name='official'),
                                                   settings=dict(max_new_tokens=2048, block_size=16, label_max_gap=8.0,
                                                                 k_min=1, branches=dict(gsm8k=8, math=8, mbpp=16),
                                                                 tiers=[0, 1, 2, 4, 8], seed=17)))
    return dict(d1=d1, prompts=prompts_path, u=u, n_branches=len(branches) - 2)


def synth_arrays(n_prompts=60, per_prompt=6, H=16, seed=3):
    """In-memory judge data (the arrays of J.arrays_from_rows) with a harm direction in h_t and value ~ omega."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=H)
    u /= np.linalg.norm(u)
    rows, hts, has = [], [], []
    for p in range(n_prompts):
        sp = rng.random() < 0.6
        for k in range(per_prompt):
            ht = rng.normal(size=H)
            z = float(ht @ u)
            d = (-1 if rng.random() < sigmoid(-1.0 + 2.0 * z) else 0) if sp else (1 if rng.random() < 0.3 else 0)
            omega = int(rng.integers(1, 6))
            gap = float(rng.uniform(0, 8))
            rows.append(dict(prompt_id=f'p{p}', domain=DOMAINS[p % 3], cid=k, gap=gap, best_logp=-0.5,
                             logp_c=-0.5 - gap, entropy=float(rng.uniform(0, 3)), rank_log=0.7, position=k,
                             omega=omega, class_c=int(rng.integers(0, 6)), class_r=int(rng.integers(0, 6)),
                             d_correct=d, value_k8=float(omega + 1 + rng.normal()), d_len=0, incl_prob=1.0,
                             tier=G.tier_of(gap, G.TIERS), strict_pass=int(sp)))
            hts.append(ht)
            has.append(rng.normal(size=H))
    return J.arrays_from_rows(rows, np.asarray(hts, dtype=np.float32), np.asarray(has, dtype=np.float32))


# ---------------------------------------------------------------- D1 grading and labels

class LabelArithmetic(unittest.TestCase):
    def test_value_k8_and_rounds(self):
        strict, branch = [3, 2, 5, 1, 4], [3, 5, 4, 6]
        self.assertEqual(G.value_k(strict, 15, branch, 18, 1), 3)      # 15 - 12
        self.assertEqual(G.value_k(strict, 13, branch, 16, 1), 3)      # each side cut at its own end: 13 - 10
        self.assertEqual(G.committed_in(strict, 13, 1, 9), 10)
        self.assertEqual(G.committed_in(strict, 15, 4, 12), 4)         # window past the last round
        # Window of 8 rounds: rounds 2..9 only.
        strict2, branch2 = [2] * 12, [2, 2, 5] + [3] * 9
        self.assertEqual(G.value_k(strict2, 24, branch2, 36, 2), (5 + 3 * 7) - 2 * 8)

    def labels_for(self, strict_pass, branch_pass, strict_acc, branch_acc, j, omega, cut=None):
        strict_ids = list(range(10, 10 + sum(strict_acc)))
        head = strict_ids[:sum(strict_acc[:j])]
        branch_ids = head + list(range(500, 500 + sum(branch_acc) - len(head)))
        if cut:
            strict_ids = strict_ids[:cut]
        prompts = {'q': dict(prompt_id='q', domain='gsm8k')}
        cand = dict(cid=0, round=j, gap=1.5, best_logp=-0.1, logp_c=-1.6, entropy=1.0, rank_log=0.7, position=2,
                    omega=omega, class_c=4, class_r=0, p_argmax=0.9, kl_eq=0.01, t=2, token_c=1, token_r=2, offset=7)
        records = {'q': dict(prompt_id='q', domain='gsm8k', output_ids=strict_ids, acceptance_lengths=strict_acc,
                             candidates=[cand], completed=True)}
        branches = {('q', 0): dict(prompt_id='q', domain='gsm8k', cid=0, round=j, gap=1.5, omega=omega, tier=1,
                                   incl_prob=0.25, output_ids=branch_ids, acceptance_lengths=branch_acc,
                                   admitted=True, prefix_identical=True, completed=True, offset=7)}
        grades = {('q', 'strict'): dict(passed=strict_pass, status='s'), ('q', '0'): dict(passed=branch_pass, status='b')}
        rows, excluded, diag = G.build_labels(prompts, records, branches, grades)
        self.assertEqual(sum(excluded.values()), 0)
        self.assertEqual(diag['prefix_mismatch'], 0)
        return rows[0], diag

    def test_label_row(self):
        row, diag = self.labels_for(True, False, [3, 2, 5, 1, 4], [3, 5, 4, 6], 1, 2)
        self.assertEqual(diag['admission_round_mismatch'], 0)          # 5 - 2 == omega + 1
        self.assertEqual((row['strict_pass'], row['branch_pass'], row['d_correct']), (1, 0, -1))
        self.assertEqual(row['d_rounds_total'], 1)
        self.assertEqual(row['d_len'], 3)
        self.assertEqual(row['value_k8'], 3)
        self.assertEqual(row['downstream_k8'], 0)
        self.assertEqual(row['y_prereg'], 0)
        self.assertEqual(row['tier'], 1)
        self.assertAlmostEqual(row['incl_prob'], 0.25)
        # Gain, but slower: y_prereg stays 0.
        row, _ = self.labels_for(False, True, [3, 2, 5], [3, 5, 1, 1, 1], 1, 2)
        self.assertEqual((row['d_correct'], row['d_rounds_total'], row['y_prereg']), (1, -2, 0))
        # Pass on both sides, same rounds: y_prereg 1, d_correct 0.
        row, _ = self.labels_for(True, True, [3, 2, 5], [3, 5, 2], 1, 2)
        self.assertEqual((row['d_correct'], row['d_rounds_total'], row['y_prereg']), (0, 0, 1))
        # Strict output cut before the end of its last round (stop inside the round): value uses the cut.
        row, _ = self.labels_for(True, True, [3, 2, 5, 1, 4], [3, 5, 4, 6], 1, 2, cut=13)
        self.assertEqual(row['value_k8'], 18 - 3 - (13 - 3))

    def test_exclusions_and_diagnostics(self):
        prompts = {'q': dict(prompt_id='q', domain='math')}
        cand = dict(cid=0, round=0, gap=0.5, omega=1)
        rec = dict(prompt_id='q', domain='math', output_ids=[1, 2, 3, 4], acceptance_lengths=[2, 2],
                   candidates=[cand, dict(cand, cid=4)])
        base = dict(prompt_id='q', domain='math', round=0, gap=0.5, omega=1, tier=0, incl_prob=0.5,
                    output_ids=[1, 2, 9, 9, 9], acceptance_lengths=[4, 1], admitted=True, prefix_identical=True)
        branches = {('q', 0): dict(base, cid=0), ('q', 1): dict(base, cid=1, admitted=False),
                    ('q', 2): dict(base, cid=2, prefix_identical=False), ('q', 3): dict(base, cid=3),
                    ('q', 4): dict(base, cid=4, incl_prob=0.0), ('x', 0): dict(base, prompt_id='x', cid=0),
                    ('y', 0): dict(base, prompt_id='y', cid=0)}
        prompts['y'] = dict(prompt_id='y', domain='math')
        grades = {('q', 'strict'): dict(passed=True), ('q', '0'): dict(passed=True), ('q', '3'): dict(passed=True)}
        rows, excluded, diag = G.build_labels(prompts, {'q': rec}, branches, grades)
        self.assertEqual(len(rows), 1)
        self.assertEqual(excluded, dict(no_prompt=1, no_record=1, not_admitted=1, prefix_not_identical=1,
                                        no_candidate=1, bad_incl_prob=1))
        self.assertEqual(diag['admission_round_mismatch'], 0)          # 4 - 2 == omega + 1
        # A branch whose first rounds differ from strict is counted (not excluded).
        branches = {('q', 0): dict(base, cid=0, round=1, output_ids=[1, 7, 9, 9, 9], acceptance_lengths=[2, 3])}
        rows, _, diag = G.build_labels(prompts, {'q': rec}, branches, grades)
        self.assertEqual((len(rows), diag['prefix_mismatch']), (1, 1))

    def test_tiers(self):
        self.assertEqual([G.tier_of(g, G.TIERS) for g in (0.0, 0.99, 1.0, 3.99, 4.0, 8.0)], [0, 0, 1, 2, 3, 3])
        self.assertEqual(G.tier_labels(G.TIERS), ['[0,1)', '[1,2)', '[2,4)', '[4,8]'])

    def test_ipw_rates_and_means(self):
        # Two prompts. IPW weight 1/incl_prob. Harm rate over strict-pass rows.
        def row(pid, sp, d, incl, value):
            return dict(prompt_id=pid, domain='gsm8k', tier=0, incl_prob=incl, strict_pass=sp, d_correct=d,
                        d_rounds_total=1, value_k8=value, downstream_k8=0, d_len=0, y_prereg=0)
        rows = [row('a', 1, -1, 0.5, 4.0), row('a', 1, 0, 1.0, 1.0), row('b', 0, 1, 0.25, 2.0), row('b', 0, 0, 1.0, 0.0)]
        s = G.summarize(rows, G.TIERS, resamples=50)
        ipw, raw = s['weights']['ipw']['pooled'], s['weights']['unweighted']['pooled']
        self.assertAlmostEqual(ipw['harm_rate']['mean'], 100 * 2 / 3)
        self.assertAlmostEqual(raw['harm_rate']['mean'], 50.0)
        self.assertAlmostEqual(ipw['help_rate']['mean'], 100 * 4 / 5)
        self.assertAlmostEqual(ipw['d_correct']['mean'], 100 * (-2 + 4) / (2 + 1 + 4 + 1))
        self.assertAlmostEqual(ipw['value_k8']['mean'], (8 + 1 + 8 + 0) / 8)
        self.assertAlmostEqual(raw['value_k8']['mean'], 7 / 4)
        self.assertEqual(len(ipw['value_k8']['ci']), 2)


class Grading(unittest.TestCase):
    def test_grader_rows(self):
        self.assertEqual(G.grader_row(dict(prompt_id='g', domain='gsm8k', answer='18'))['answer'], '#### 18')
        self.assertEqual(G.grader_row(dict(prompt_id='g', domain='gsm8k', answer='x #### 18'))['answer'], 'x #### 18')
        self.assertEqual(G.grader_row(dict(prompt_id='m', domain='math', answer='so \\boxed{\\frac{1}{2}}.'))['answer'],
                         '\\frac{1}{2}')
        self.assertEqual(G.grader_row(dict(prompt_id='m', domain='math', answer='\\frac{1}{2}'))['answer'], '\\frac{1}{2}')
        row = G.grader_row(dict(prompt_id='c', domain='mbpp', answer='def f(a):\n    return a\n', test_list=['assert f(1) == 1'],
                                test_setup_code='import math\r\nimport re'))
        self.assertEqual('\n'.join(row['test_imports']), 'import math\r\nimport re')   # the setup string as it is
        self.assertEqual(row['code'], 'def f(a):\n    return a\n')
        self.assertEqual(G.grader_row(dict(prompt_id='c', domain='mbpp', answer='', test_setup_code=''))['test_imports'], [])
        self.assertEqual(G.grader_row(dict(prompt_id='c', domain='mbpp', answer='', test_setup_code=None))['test_imports'], [])

    @unittest.skipUnless((G.common.DATA / 'vd-v1-d1' / 'prompts.jsonl').is_file(), 'no D1 prompt file')
    def test_real_prompt_file_self_check(self):
        """The reference answers of the real D1 prompts pass their own graders (read-only use of the file)."""
        prompts = G.load_prompts(G.common.DATA / 'vd-v1-d1' / 'prompts.jsonl')
        jobs = []
        for pid, p in prompts.items():
            if p['domain'] == 'gsm8k':
                self.assertEqual(G.grader_row(p)['answer'], p['answer'])
                jobs.append((pid, 'strict', 'So \\boxed{' + p['answer'].rsplit('####', 1)[1].strip() + '}.'))
            elif p['domain'] == 'math':
                self.assertEqual(G.grader_row(p)['answer'], p['answer'])
                jobs.append((pid, 'strict', 'Thus \\boxed{' + p['answer'] + '}'))
        mbpp = sorted(pid for pid, p in prompts.items() if p['domain'] == 'mbpp')[:16] if HAS_BWRAP else []
        jobs += [(pid, 'strict', '```python\n' + prompts[pid]['answer'].replace('\r\n', '\n') + '\n```') for pid in mbpp]
        with tempfile.TemporaryDirectory() as tmp:
            grades, _ = G.grade_outputs(jobs, prompts, G.default_graders(), Path(tmp) / 'g.jsonl', workers=4)
        failed = [pid for pid, _, _ in jobs if not grades[(pid, 'strict')]['passed']]
        # mbpp task 927: its setup code uses the class Node before the code defines it; it fails for every output.
        self.assertEqual([pid for pid in failed if pid != 'mbpp-official:train:927'], [])

    def test_real_math_graders_and_cache(self):
        prompts = {'g': dict(prompt_id='g', domain='gsm8k', answer='18'),
                   'm': dict(prompt_id='m', domain='math', answer='\\frac{1}{2}')}
        calls = []

        def counting(fn):
            def f(row, text):
                calls.append(text)
                return fn(row, text)
            return f
        graders = {k: counting(v) for k, v in G.default_graders().items()}
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'grades.jsonl'
            jobs = [('g', 'strict', 'So \\boxed{18}.'), ('g', 0, 'So \\boxed{17}.'), ('g', 1, 'So \\boxed{17}.'),
                    ('m', 'strict', 'Thus \\boxed{0.5}'), ('m', 3, 'Thus \\boxed{\\dfrac{1}{2}}')]
            grades, counts = G.grade_outputs(jobs, prompts, graders, cache)
            self.assertEqual(counts['distinct_texts'], 4)                 # two equal texts of 'g' graded once
            self.assertEqual(len(calls), 4)
            self.assertTrue(grades[('g', 'strict')]['passed'])
            self.assertFalse(grades[('g', '0')]['passed'])
            self.assertFalse(grades[('g', '1')]['passed'])
            self.assertTrue(grades[('m', 'strict')]['passed'])
            self.assertTrue(grades[('m', '3')]['passed'])
            # A rerun reads the cache; a changed text is graded again.
            calls.clear()
            jobs[1] = ('g', 0, 'So \\boxed{18}.')
            grades, counts = G.grade_outputs(jobs, prompts, graders, cache)
            self.assertEqual((counts['cached'], counts['graded_keys'], len(calls)), (4, 1, 1))
            self.assertTrue(grades[('g', '0')]['passed'])
            self.assertEqual(len(G.load_grade_cache(cache)), 5)

    @unittest.skipUnless(HAS_BWRAP, 'bwrap is not installed: code is not run outside the sandbox')
    def test_mbpp_in_sandbox_with_alias_and_setup(self):
        prompts = {'c': dict(prompt_id='c', domain='mbpp', answer='def add_nums(a, b):\n    return a + b\n',
                             test_list=['assert add_nums(1, 2) == 3', 'assert math.floor(add_nums(0.5, 1)) == 1'],
                             test_setup_code='import math', alias_function=True)}
        good = 'Here:\n```python\ndef plus(a, b):\n    return a + b\n```'
        bad = 'Here:\n```python\ndef plus(a, b):\n    return a - b\n```'
        with tempfile.TemporaryDirectory() as tmp:
            grades, _ = G.grade_outputs([('c', 'strict', good), ('c', 0, bad)], prompts, G.default_graders(),
                                        Path(tmp) / 'g.jsonl', workers=2)
        self.assertTrue(grades[('c', 'strict')]['passed'], grades[('c', 'strict')])
        self.assertTrue(grades[('c', 'strict')]['aliased'])
        self.assertFalse(grades[('c', '0')]['passed'])


# ---------------------------------------------------------------- D2 statistics

class Statistics(unittest.TestCase):
    def test_auc_parts_matches_sklearn(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(0)
        s = np.round(rng.normal(size=200), 1)  # ties on purpose
        y = rng.random(200) < 0.3
        num, den = J.auc_parts(s, y, np.ones((1, 200)))
        self.assertAlmostEqual(num[0] / den[0], roc_auc_score(y, s))
        # Integer weights equal copies of rows.
        w = rng.integers(0, 3, size=200)
        rep = np.repeat(np.arange(200), w)
        num, den = J.auc_parts(s, y, w[None].astype(float))
        self.assertAlmostEqual(num[0] / den[0], roc_auc_score(y[rep], s[rep]))

    def test_within_prompt_auc_counts_only_pairs_inside_a_prompt(self):
        score = np.array([0.9, 0.8, 0.2, 0.1])
        label = np.array([False, True, False, True])
        rp = np.array([0, 0, 1, 1])
        counts = np.ones((5, 2), dtype=np.int32)
        within = J.within_auc(score, label, np.ones(4, dtype=bool), rp, counts)
        self.assertEqual((within['auc'], within['prompts'], within['pairs']), (0.0, 2, 2))
        pooled = J.fold_auc(score, label, np.ones(4, dtype=bool), np.zeros(4, dtype=int), rp, counts)
        self.assertAlmostEqual(pooled['auc'], 0.25)
        # Fold pooling: pairs across folds do not count.
        split = J.fold_auc(score, label, np.ones(4, dtype=bool), np.array([0, 0, 1, 1]), rp, counts)
        self.assertEqual(split['auc'], 0.0)

    def test_weighted_spearman_equals_copies(self):
        from scipy.stats import spearmanr
        rng = np.random.default_rng(1)
        x, y = np.round(rng.normal(size=50), 1), rng.normal(size=50)
        w = rng.integers(0, 3, size=50).astype(float)
        rep = np.repeat(np.arange(50), w.astype(int))
        W = w[None]
        rho = J.weighted_corr(J.weighted_midranks(x, W), J.weighted_midranks(y, W), W)[0]
        self.assertAlmostEqual(rho, spearmanr(x[rep], y[rep]).correlation)

    def test_top_share_ipw_and_ties(self):
        sel = J.top_share(np.array([1.0, 1.0, 0.0]), np.ones((1, 3)), np.array([0.5]))
        np.testing.assert_allclose(sel[0], [0.75, 0.75, 0.0])
        W = np.array([[2.5, 1.0, 1.0, 1.0, 1.0, 1.5]])
        sel = J.top_share(np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]), W, np.array([3 / 8]))
        np.testing.assert_allclose(sel[0], [1.0, 0.5, 0, 0, 0, 0])

    def policy_data(self, ipw, d):
        n = len(d)
        return dict(d=np.asarray(d), value=np.arange(n, dtype=float), omega=np.ones(n), d_len=np.zeros(n),
                    gap=np.array([5.0, 1.0, 6.0, 2.0, 3.0, 7.0]), ipw=np.asarray(ipw, dtype=float),
                    fold=np.zeros(n, dtype=int))

    def test_policy_check_known_answer(self):
        score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        # Equal weights: r4 = 3/6, judge = rows 0-2, gap<=4 = rows 1, 3, 4.
        D = self.policy_data([1] * 6, [0, 0, 0, -1, -1, 0])
        p = J.policy_check(D, score, np.zeros(6, dtype=int), np.ones((4, 1), dtype=np.int32))
        self.assertAlmostEqual(p['r4']['value'], 0.5)
        self.assertAlmostEqual(p['sets']['judge']['d_correct']['value'], 0.0)
        self.assertAlmostEqual(p['sets']['gap4']['d_correct']['value'], -200 / 3)
        self.assertAlmostEqual(p['diff_gap4']['d_correct']['value'], 200 / 3)
        self.assertAlmostEqual(p['sets']['judge']['value_k8']['value'], 1.0)    # rows 0, 1, 2
        self.assertAlmostEqual(p['sets']['gap4']['value_k8']['value'], 8 / 3)   # rows 1, 3, 4
        self.assertAlmostEqual(p['ratio_value']['value'], 3 / 8)
        self.assertAlmostEqual(p['sets']['judge']['gap_gt4']['value'], 2 / 3)
        # IPW weights and a fractional boundary row: r4 = 3/8, judge = row 0 (2.5) + half of row 1.
        D = self.policy_data([2.5, 1, 1, 1, 1, 1.5], [0, 1, 0, -1, -1, 0])
        p = J.policy_check(D, score, np.zeros(6, dtype=int), np.ones((4, 1), dtype=np.int32))
        self.assertAlmostEqual(p['r4']['value'], 3 / 8)
        self.assertAlmostEqual(p['sets']['judge']['d_correct']['value'], 100 / 6)
        self.assertAlmostEqual(p['sets']['gap4']['d_correct']['value'], -100 / 3)
        self.assertAlmostEqual(p['sets']['random']['d_correct']['value'], -12.5)
        self.assertAlmostEqual(p['diff_random']['d_correct']['value'], 100 / 6 + 12.5)

    def test_policy_selects_inside_each_fold(self):
        # Fold 1 scores are all larger than fold 0 scores. A global threshold at r4 = 2/8 would take rows 6 and 7
        # (mean d_correct -50). Inside each fold, r4 = 1/4 takes the top row of each fold: rows 3 and 7.
        score = np.array([0.1, 0.2, 0.3, 0.4, 5.1, 5.2, 5.3, 5.4])
        D = dict(d=np.array([0, 0, 0, -1, 0, 0, 0, -1]), value=np.zeros(8), omega=np.zeros(8), d_len=np.zeros(8),
                 gap=np.array([1.0, 6, 6, 6, 1, 6, 6, 6]), ipw=np.ones(8), fold=np.array([0] * 4 + [1] * 4))
        p = J.policy_check(D, score, np.arange(8), np.ones((3, 8), dtype=np.int32))
        self.assertAlmostEqual(p['sets']['judge']['d_correct']['value'], -100.0)
        self.assertAlmostEqual(p['sets']['gap4']['d_correct']['value'], 0.0)

    def ev(self, within_low, diff975_low, ratio=1.0, ratio_low=0.9, vdiff_low=-1.0):
        cell = dict(within_harm=dict(auc=0.6, ci=[within_low, 0.7]))
        pol_s = dict(diff_gap4=dict(d_correct=dict(value=1.0, ci975=[diff975_low, 3.0])))
        pol_v = dict(diff_gap4=dict(d_correct=dict(value=0.0, ci975=[vdiff_low, 1.0])),
                     ratio_value=dict(value=ratio, ci975=[ratio_low, ratio + 0.1]))
        return dict(safety={'A': dict(pooled=cell), 'B': dict(pooled=dict(within_harm=dict(auc=0.5, ci=[0.45, 0.55])))},
                    value={'A_v': {}}, policy={'A': pol_s, 'B': dict(diff_gap4=dict(d_correct=dict(value=0, ci975=[-1, 1]))),
                                              'A_v': pol_v})

    def test_decision_rule(self):
        self.assertEqual(J.decide(self.ev(0.51, 0.1))['outcome'], 'GO-safety (A)')
        self.assertEqual(J.decide(self.ev(0.50, 0.1))['outcome'], 'NO-GO')        # (i) needs > 0.5
        self.assertEqual(J.decide(self.ev(0.55, 0.0))['outcome'], 'NO-GO')        # (ii) needs > 0
        self.assertEqual(J.decide(self.ev(0.4, -1, ratio=1.03, ratio_low=1.001, vdiff_low=-0.5))['outcome'],
                         'GO-value (A_v)')
        self.assertEqual(J.decide(self.ev(0.4, -1, ratio=1.029, ratio_low=1.01, vdiff_low=0))['outcome'], 'NO-GO')
        self.assertEqual(J.decide(self.ev(0.4, -1, ratio=1.1, ratio_low=1.0, vdiff_low=0))['outcome'], 'NO-GO')
        self.assertEqual(J.decide(self.ev(0.4, -1, ratio=1.1, ratio_low=1.05, vdiff_low=-0.51))['outcome'], 'NO-GO')
        both = J.decide(self.ev(0.6, 0.2, ratio=1.1, ratio_low=1.05, vdiff_low=0.0))
        self.assertEqual(both['outcome'], 'GO-safety (A) and GO-value (A_v)')

    def test_theta_selection(self):
        t = J.theta_at_matched_count([0.9, 0.5, 0.7, 0.1], [5, 1, 3, 2])
        self.assertEqual((t['theta'], t['n_gap4'], t['n_at_theta']), (0.5, 3, 3))
        t = J.theta_at_matched_count([0.9, 0.5, 0.5, 0.1], [1, 1, 5, 6])  # a tie at theta admits one more
        self.assertEqual((t['theta'], t['n_gap4'], t['n_at_theta']), (0.5, 2, 3))
        t = J.theta_at_matched_count([0.9, 0.5], [5, 6])
        self.assertEqual((t['theta'], t['n_at_theta']), (J.THETA_NONE, 0))

    def test_folds_are_stable(self):
        self.assertEqual(J.fold_of('gsm8k:train:1'), J.fold_of('gsm8k:train:1'))
        folds = [J.fold_of(f'p{i}') for i in range(1000)]
        self.assertEqual(sorted(set(folds)), [0, 1, 2, 3, 4])
        self.assertTrue(all(150 < folds.count(k) < 250 for k in range(5)))


# ---------------------------------------------------------------- models, specs and the 'mlp' judge

def feats_of(D, i, device='cpu'):
    f = {k: float(D['scalars'][i, j]) for j, k in enumerate(J.SCALARS)}
    f.update(class_c=int(D['class_c'][i]), class_r=int(D['class_r'][i]),
             h_t=torch.from_numpy(D['h_t'][i]).to(torch.bfloat16).to(device),
             h_after=torch.from_numpy(D['h_after'][i]).to(torch.bfloat16).to(device))
    return f


class SpecRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.D = synth_arrays()
        cls.idx = np.arange(len(cls.D['d']))

    def test_linear_models_match_sklearn_after_export(self):
        arrays, raw, stats, cw = J.fit_linear(self.D, self.idx, 'A', 1.0)
        X = J.linear_inputs(self.D, self.idx, stats)
        p = raw.predict_proba(X) / np.asarray([cw[int(c)] for c in raw.classes_])
        p /= p.sum(axis=1, keepdims=True)
        expected = p[:, list(raw.classes_).index(1)] - p[:, list(raw.classes_).index(-1)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = J.write_judge(tmp, 'A', arrays, 0.0)
            judge = A.judge_from_spec(Path(tmp) / 'judge-A.spec.json')
            cfg = A.AdmissionConfig.from_file(Path(tmp) / 'judge-A.json')
        self.assertTrue(paths['spec'].endswith('judge-A.spec.json'))
        self.assertEqual((cfg.max_gap, cfg.per_block, cfg.k_min, cfg.budget_rate, cfg.budget_base, cfg.name),
                         (8.0, 2, 1, 0.028, 2, 'judge-A'))
        np.testing.assert_allclose(J.score_rows(judge, self.D), expected, atol=1e-5)
        one = [judge(feats_of(self.D, i)) for i in range(20)]
        np.testing.assert_allclose(one, expected[:20], atol=1e-5)
        arrays, raw, stats, _ = J.fit_linear(self.D, self.idx, 'A_v', 10.0)
        judge = J.judge_of('A_v', arrays)
        np.testing.assert_allclose(J.score_rows(judge, self.D), raw.predict(J.linear_inputs(self.D, self.idx, stats)),
                                   atol=1e-4)

    def test_mlp_models_round_trip(self):
        torch.manual_seed(0)
        for model in ('B', 'B_v'):
            net, stats, aux, _, _ = J.train_mlp(self.D, self.idx, None, model, SMALL_MLP, epochs=3)
            arrays = J.mlp_arrays(net, stats, aux, model)
            x, ht, ha = J.mlp_tensors(self.D, self.idx, stats)
            with torch.no_grad():
                out = net(x, ht, ha).double()
            if model == 'B':
                logw = torch.tensor([math.log(aux['class_weights'][c]) for c in J.CLASSES], dtype=torch.float64)
                prob = torch.softmax(out - logw, dim=1)
                expected = (prob[:, 2] - prob[:, 0]).numpy()
            else:
                expected = (out[:, 0] * aux['y_std'] + aux['y_mean']).numpy()
            with tempfile.TemporaryDirectory() as tmp:
                J.write_judge(tmp, model, arrays, 0.1)
                judge = A.judge_from_spec(str(Path(tmp) / f'judge-{model}.spec.json'))
                cfg = A.AdmissionConfig.from_file(Path(tmp) / f'judge-{model}.json')
            self.assertEqual(cfg.theta, 0.1)
            self.assertTrue(judge.use_hidden)
            np.testing.assert_allclose(J.score_rows(judge, self.D), expected, atol=1e-4)
            # The single call uses bfloat16 hidden states as on the GPU; allow the rounding.
            single = np.array([judge(feats_of(self.D, i)) for i in range(30)])
            f32 = np.array([judge(dict(feats_of(self.D, i), h_t=torch.from_numpy(self.D['h_t'][i]),
                                       h_after=torch.from_numpy(self.D['h_after'][i]))) for i in range(30)])
            np.testing.assert_allclose(f32, expected[:30], atol=1e-4)
            self.assertLess(np.abs(single - expected[:30]).max(), 0.05 if model == 'B' else 0.5)

    def test_mlp_spec_errors(self):
        with self.assertRaises(ValueError):
            A.MlpJudge(dict(type='mlp', scalars=['gap'], output='value'),
                       dict(scalar_mean=np.zeros(1), scalar_std=np.ones(1), w0=np.ones((1, 2)), b0=np.zeros(1)))
        with self.assertRaises(ValueError):
            A.MlpJudge(dict(type='mlp', scalars=['gap'], output='other'),
                       dict(scalar_mean=np.zeros(1), scalar_std=np.ones(1), w0=np.ones((1, 1)), b0=np.zeros(1)))


class MlpJudgeInDecoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.block, self.V, self.H = 16, 50, 8
        self.logits = torch.randn(1, self.block, self.V)
        self.posterior = self.logits.argmax(-1)
        cand = self.posterior.clone()
        cand[0, 1:] = self.posterior[0, :-1]          # every draft token equals the argmax ...
        for t in (2, 6, 11):                           # ... except three mismatches
            cand[0, t + 1] = (self.posterior[0, t] + 1) % self.V
        self.cand = cand
        self.hidden = (torch.randn(1, self.block, self.H),)

    def omega_judge(self):
        """Linear 'value' judge with score = omega."""
        return A.MlpJudge(dict(type='mlp', scalars=['omega'], class_onehot=False, use_hidden=False, output='value'),
                          dict(scalar_mean=np.zeros(1), scalar_std=np.ones(1), w0=np.ones((1, 1)), b0=np.zeros(1)))

    def test_walk_block_with_mlp_score_fn(self):
        judge = self.omega_judge()
        logp = self.logits[0].log_softmax(-1)
        exact = self.cand[0, 1:].eq(self.posterior[0, :-1]).tolist()
        gap = [0.0 if e else 0.5 for e in exact]
        seen = []

        def score_fn(t, omega):
            s = judge(A.block_features(logp, self.cand[0], self.hidden[0][0], t, omega))
            seen.append((t, omega, s))
            return s
        for theta, expected in ((3.0, [2, 6]), (4.0, [])):
            seen.clear()
            cfg = A.AdmissionConfig(max_gap=8.0, per_block=2, k_min=1, theta=theta, budget_base=100)
            walk = A.walk_block(exact, gap, cfg, score_fn=score_fn)
            self.assertEqual([a['t'] for a in walk['admissions']], expected)
            for t, omega, s in seen:
                self.assertEqual(s, float(omega))
        # omega at t=2 is 3 (positions 3-5 match), at t=6 it is 4 (7-10): theta 3 admits both.

    def test_hook_with_hidden_mlp_judge(self):
        rng = np.random.default_rng(0)
        P = 4
        arrays = dict(scalar_mean=np.zeros(len(J.SCALARS)), scalar_std=np.ones(len(J.SCALARS)),
                      h_t_mean=np.zeros(self.H), h_t_std=np.ones(self.H), h_a_mean=np.zeros(self.H),
                      h_a_std=np.ones(self.H), proj_t_w=rng.normal(size=(P, self.H)), proj_t_b=np.zeros(P),
                      proj_a_w=rng.normal(size=(P, self.H)), proj_a_b=np.zeros(P),
                      w0=rng.normal(size=(5, len(J.SCALARS) + 12 + 2 * P)), b0=np.zeros(5),
                      w1=rng.normal(size=(3, 5)), b1=np.zeros(3))
        judge = A.MlpJudge(dict(J.spec_for('B'), weights='unused'), arrays)
        scores = []

        def recording(feats):
            s = judge(feats)
            scores.append(s)
            return s
        hook = A.AdmissionHook(A.AdmissionConfig(max_gap=float('inf'), per_block=2, k_min=1, theta=-1.0,
                                                 budget_base=100), judge=recording,
                               token_class=lambda tok: int(tok) % 6)
        accepted = hook(self.logits, self.cand, self.posterior, self.hidden)
        self.assertEqual(len(scores), 2)
        self.assertTrue(all(-1.0 <= s <= 1.0 for s in scores))
        self.assertEqual(accepted, 11)                 # admits t=2 and t=6, stops at the third mismatch
        hook = A.AdmissionHook(A.AdmissionConfig(max_gap=float('inf'), per_block=2, k_min=1, theta=1.01,
                                                 budget_base=100), judge=judge)
        self.assertEqual(hook(self.logits, self.cand, self.posterior, self.hidden), 2)

    def test_cpu_latency_of_one_judge_call(self):
        """Report the CPU time of one judge call at the real hidden size (no assert on speed)."""
        H, rng = 2560, np.random.default_rng(0)
        S = len(J.SCALARS)
        arrays = dict(scalar_mean=np.zeros(S), scalar_std=np.ones(S), h_t_mean=np.zeros(H), h_t_std=np.ones(H),
                      h_a_mean=np.zeros(H), h_a_std=np.ones(H), proj_t_w=rng.normal(size=(256, H)) * 0.02,
                      proj_t_b=np.zeros(256), proj_a_w=rng.normal(size=(256, H)) * 0.02, proj_a_b=np.zeros(256),
                      w0=rng.normal(size=(256, S + 12 + 512)) * 0.05, b0=np.zeros(256),
                      w1=rng.normal(size=(256, 256)) * 0.05, b1=np.zeros(256), w2=rng.normal(size=(3, 256)) * 0.05,
                      b2=np.zeros(3))
        judge_b = A.MlpJudge(dict(J.spec_for('B'), weights='unused'), arrays)
        lin = {k: arrays[k] for k in ('scalar_mean', 'scalar_std')}
        judge_a = A.MlpJudge(dict(J.spec_for('A'), weights='unused'),
                             dict(lin, w0=rng.normal(size=(3, S + 12)), b0=np.zeros(3)))
        logits = torch.randn(16, 151936)
        logp = logits.log_softmax(-1)
        cand = torch.randint(0, 151936, (16,))
        hidden = torch.randn(16, H, dtype=torch.bfloat16)
        feats = A.block_features(logp, cand, hidden, 3, 2, token_class=lambda tok: int(tok) % 6)
        out = {}
        for name, judge in (('A', judge_a), ('B', judge_b)):
            for _ in range(20):
                judge(feats)
            times = []
            for _ in range(200):
                t0 = time.perf_counter()
                judge(feats)
                times.append(time.perf_counter() - t0)
            out[name] = 1e6 * float(np.median(times))
        t0 = time.perf_counter()
        for _ in range(20):
            A.block_features(logp, cand, hidden, 3, 2, token_class=lambda tok: int(tok) % 6)
        feat_us = 1e6 * (time.perf_counter() - t0) / 20
        print(f'\n[judge CPU latency, torch threads {torch.get_num_threads()}] model A: {out["A"]:.0f} us per call; '
              f'model B (H 2560): {out["B"]:.0f} us per call; block_features (V 151936, CPU): {feat_us:.0f} us',
              flush=True)


# ---------------------------------------------------------------- end to end

class EndToEnd(unittest.TestCase):
    def test_grade_then_judge_on_a_synthetic_d1_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            paths = synth_d1(tmp)
            out, configs = tmp / 'results', tmp / 'configs'
            rep1 = G.run(paths['d1'], paths['prompts'], out, decode=decode, graders=STUB_GRADERS, resamples=300)
            self.assertEqual(rep1['excluded']['not_admitted'], 1)
            self.assertEqual(rep1['excluded']['prefix_not_identical'], 1)
            self.assertEqual(rep1['merge']['branches']['broken'], 1)
            self.assertEqual(rep1['merge']['records']['duplicates'], 1)
            self.assertEqual(rep1['diagnostics']['prefix_mismatch'], 0)
            self.assertEqual(rep1['diagnostics']['admission_round_mismatch'], 0)
            self.assertEqual(rep1['summary']['n'], paths['n_branches'])
            rows = [json.loads(line) for line in (out / 'd1-labels.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['d_correct'] == r['branch_pass'] - r['strict_pass'] for r in rows))
            self.assertTrue((out / 'd1-labels.md').is_file() and (out / 'd1-labels.json').is_file())
            # A rerun grades nothing again.
            rep1b = G.run(paths['d1'], paths['prompts'], out, decode=decode, graders=STUB_GRADERS, resamples=50)
            self.assertEqual(rep1b['grading']['graded_keys'], 0)
            t0 = time.time()
            rep2 = J.run(out / 'd1-labels.jsonl', paths['d1'], out, configs, resamples=300, mlp_cfg=SMALL_MLP,
                         log=lambda *a: None)
            seconds = time.time() - t0
            self.assertTrue((out / 'd2-judge.md').is_file())
            dec = rep2['decision']
            self.assertIn(dec['outcome'].split(' ')[0], ('GO-safety', 'GO-value', 'NO-GO'))
            for m in J.MODELS:
                th = rep2['thresholds'][m]
                self.assertGreaterEqual(th['n_at_theta'], th['n_gap4'])
                judge = A.judge_from_spec(configs / f'judge-{m}.spec.json')
                cfg = A.AdmissionConfig.from_file(configs / f'judge-{m}.json')
                self.assertAlmostEqual(cfg.theta, th['theta'])
                self.assertEqual(judge.use_hidden, m in J.HIDDEN_MODELS)
            main = rep2['main']
            self.assertEqual(main['n'], paths['n_branches'])
            md = (out / 'd2-judge.md').read_text()
            self.assertIn('Pre-registered decision', md)
            self.assertIn('Cross-fitting rule', md)
            lines = [line for line in md.splitlines() if line.startswith('**Decision')]
            wb, pb = main['safety']['B']['pooled']['within_harm'], main['policy']['B']
            wa = main['safety']['A']['pooled']['within_harm']
            print(f'\n[synthetic end to end, {seconds:.1f} s for D2] {lines[0]}\n'
                  f'  within-prompt harm AUC: A {wa["auc"]:.3f} {wa["ci"]}, B {wb["auc"]:.3f} {wb["ci"]}\n'
                  f'  B policy: r4 {pb["r4"]["value"]:.3f}, d_correct judge {pb["sets"]["judge"]["d_correct"]["value"]:+.2f} '
                  f'vs gap<=4 {pb["sets"]["gap4"]["d_correct"]["value"]:+.2f} pts, diff 97.5% CI '
                  f'{pb["diff_gap4"]["d_correct"]["ci975"]}\n'
                  f'  A_v value ratio {main["policy"]["A_v"]["ratio_value"]["value"]:.3f} '
                  f'{main["policy"]["A_v"]["ratio_value"]["ci975"]}; fold 4: {rep2["decision_fold4"]["outcome"]}; '
                  f'theta B {rep2["thresholds"]["B"]["theta"]:.4f} ({rep2["thresholds"]["B"]["n_gap4"]} of '
                  f'{rep2["thresholds"]["B"]["n_dev"]} dev candidates)', flush=True)
            # The planted harm direction is in h_t: model B must find signal inside prompts.
            self.assertGreater(wb['auc'], 0.6)


if __name__ == '__main__':
    unittest.main()
