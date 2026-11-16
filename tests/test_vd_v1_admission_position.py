"""vd-v1 admission position: offset mapping, first difference, bins, regions, trend test, Wilson CI (CPU, no torch)."""
from pathlib import Path
import datetime as dt
import math
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import vd_v1_admission_position as A

STOP = 151645
NOW = dt.datetime(2026, 10, 27, 9, 5, tzinfo=dt.timezone.utc)


def record(arm, name, index, ids, rounds=(), input_tokens=10, input_hash='h'):
    """A full-set record. rounds = [(start, [(t, omega), ...]), ...] with start as an absolute position."""
    adm = [dict(start=start, admissions=[dict(t=t, gap=0.5, omega=o, score=1.0) for t, o in items])
           for start, items in rounds]
    return dict(dataset=name, index=index, arm=arm, input_hash=f'{input_hash}-{name}-{index}', input_tokens=input_tokens,
                output_ids=list(ids), output_tokens=len(ids), completed=bool(ids) and ids[-1] == STOP,
                acceptance_lengths=[1] * len(ids), rounds=len(ids), admission={}, admissions=adm)


class OffsetMapping(unittest.TestCase):
    def test_example_from_humaneval_0(self):
        # start 166, t 3, 150 input tokens: the admitted token is output offset 20.
        self.assertEqual(A.output_offset(166, 3, 150), 20)

    def test_events_in_commit_order(self):
        rec = record('r', 'gsm8k', 0, [1, 2, 3, 4, 5, 6, 7, 8, 9], rounds=[(12, [(1, 2), (5, 0)]), (20, [(0, 1)])])
        self.assertEqual(A.admission_events(rec), [(4, 2), (8, 0), (11, 1)])
        self.assertEqual(A.first_admission(rec), 4)

    def test_no_admission(self):
        self.assertIsNone(A.first_admission(record('r', 'gsm8k', 0, [1, 2, 3])))
        self.assertEqual(A.admission_events(record('r', 'gsm8k', 0, [1, 2, 3])), [])


class FirstDifference(unittest.TestCase):
    def test_differ(self):
        self.assertEqual(A.first_difference([1, 2, 3, 4], [1, 2, 9, 4]), 2)
        self.assertEqual(A.first_difference([5], [6]), 0)

    def test_prefix_gives_shorter_length(self):
        self.assertEqual(A.first_difference([1, 2, 3], [1, 2, 3, 4, 5]), 3)
        self.assertEqual(A.first_difference([1, 2], [1, 2]), 2)

    def test_validity_counts(self):
        strict = {0: record('s', 'gsm8k', 0, [1, 2, 3, 4, STOP]), 1: record('s', 'gsm8k', 1, [7, 8, STOP]),
                  2: record('s', 'gsm8k', 2, [5, 5, STOP])}
        rule = {
            # first admission at offset 2 (start 11, t 0, 10 input tokens); the output differs at 2: a match.
            0: record('r', 'gsm8k', 0, [1, 2, 9, 4, STOP], rounds=[(11, [(0, 1)])]),
            # no admission and identical
            1: record('r', 'gsm8k', 1, [7, 8, STOP]),
            # mapped offset 0, but the output differs only at 1: a mismatch
            2: record('r', 'gsm8k', 2, [5, 6, STOP], rounds=[(9, [(0, 1)])]),
        }
        outputs = {'s': {'gsm8k': strict}, 'r': {'gsm8k': rule}}
        grades = {arm: {('gsm8k', i): dict(passed=True, output_tokens=rec['output_tokens'], input_hash=rec['input_hash'])
                        for i, rec in outputs[arm]['gsm8k'].items()} for arm in outputs}
        v = A.validity(outputs, grades, 's', ['r'], ['gsm8k'], {'gsm8k': 3})
        c = v['p1']['r']
        self.assertEqual((c['with_admission'], c['p1_matches'], c['p1_mismatch']), (2, 1, 1))
        self.assertEqual((c['zero_admission'], c['zero_identical'], c['zero_differ']), (1, 1, 0))
        self.assertEqual(c['mismatch_examples'][0], dict(set='gsm8k', index=2, p1=0, first_difference=1))
        self.assertEqual(v['grade_alignment']['r']['field_mismatch'], 0)
        self.assertEqual(v['presence']['r']['gsm8k']['outputs'], 3)

    def test_zero_admission_that_differs_is_counted(self):
        outputs = {'s': {'gsm8k': {0: record('s', 'gsm8k', 0, [1, 2, STOP])}},
                   'r': {'gsm8k': {0: record('r', 'gsm8k', 0, [1, 3, STOP])}}}
        grades = {arm: {('gsm8k', 0): dict(passed=True, output_tokens=3, input_hash='h-gsm8k-0')} for arm in outputs}
        c = A.validity(outputs, grades, 's', ['r'], ['gsm8k'], {'gsm8k': 1})['p1']['r']
        self.assertEqual((c['zero_differ'], c['zero_differ_examples']), (1, ['gsm8k[0]']))


class Binning(unittest.TestCase):
    def test_p1_bins(self):
        cases = {0: 0, 7: 0, 8: 1, 15: 1, 16: 2, 31: 2, 32: 3, 63: 3, 64: 4, 127: 4, 128: 5, 255: 5, 256: 6, 5000: 6}
        for p, k in cases.items():
            self.assertEqual(A.p1_bin(p), k, p)
        self.assertIsNone(A.p1_bin(None))
        self.assertEqual(A.bin_labels(), ['[0,8)', '[8,16)', '[16,32)', '[32,64)', '[64,128)', '[128,256)', '[256,inf)'])

    def test_quartile_bins(self):
        cuts = A.quartile_cuts([0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertEqual(cuts, [0.2, 0.3, 0.4])
        self.assertEqual([A.quartile_bin(r, cuts) for r in (0.0, 0.2, 0.29, 0.35, 0.4, 0.99)], [0, 1, 1, 2, 3, 3])
        self.assertIsNone(A.quartile_bin(None, cuts))
        self.assertEqual(len(A.quartile_labels(cuts)), 4)

    def test_flip_type(self):
        self.assertEqual(A.flip_type(False, True), 'gain')
        self.assertEqual(A.flip_type(True, False), 'loss')
        self.assertEqual(A.flip_type(True, True), 'none')
        self.assertEqual(A.flip_type(False, False), 'none')


class Regions(unittest.TestCase):
    TEXT = ('Here is the plan.\n'                 # preamble
            '```python\n'
            'def helper(x):\n    return x\n'
            '```\n'
            'Now the answer:\n'
            '```python\n'
            'def solve(a):\n    return helper(a)\n'
            '```\n'
            'It works.\n')

    def test_fence_spans_match_the_grader(self):
        blocks, first = A.fence_spans(self.TEXT)
        self.assertEqual(first, self.TEXT.index('```python'))
        self.assertEqual([(b['code'], b['closed']) for b in blocks], A.code_grading.python_blocks(self.TEXT))
        second = self.TEXT.index('```python', first + 1)
        self.assertEqual(blocks[1]['open'], second)
        self.assertEqual(self.TEXT[blocks[1]['end']:], 'It works.\n')

    def test_humaneval_graded_block_and_regions(self):
        lay = A.code_layout('humaneval', self.TEXT, dict(entry_point='solve'))
        self.assertEqual(lay['graded_index'], 1)
        self.assertTrue(lay['same_as_grader'])
        t = self.TEXT
        self.assertEqual(A.code_region(0, lay), 'preamble')
        self.assertEqual(A.code_region(t.index('def helper'), lay), 'other')
        self.assertEqual(A.code_region(t.index('Now the'), lay), 'other')
        self.assertEqual(A.code_region(t.index('def solve'), lay), 'graded code')
        self.assertEqual(A.code_region(t.index('```python', 20), lay), 'graded code')  # fence line belongs to the block
        self.assertEqual(A.code_region(t.index('It works'), lay), 'after graded code')
        self.assertEqual(A.code_region(len(t), lay), 'after graded code')

    def test_humaneval_without_entry_uses_first_block(self):
        lay = A.code_layout('humaneval', self.TEXT, dict(entry_point='missing'))
        self.assertEqual(lay['graded_index'], 0)
        self.assertEqual(A.code_region(self.TEXT.index('def helper'), lay), 'graded code')
        self.assertEqual(A.code_region(self.TEXT.index('def solve'), lay), 'after graded code')

    def test_mbpp_selects_block_with_tested_name(self):
        row = dict(code='def solve(a):\n    return a\n', test_list=['assert solve(1) == 1'], test_imports=[])
        lay = A.code_layout('mbpp', self.TEXT, row)
        self.assertEqual(lay['graded_index'], 1)

    def test_no_fence_and_unclosed_block(self):
        lay = A.code_layout('humaneval', 'def solve(a):\n    return a\n', dict(entry_point='solve'))
        self.assertEqual(A.code_region(0, lay), 'no fenced block')
        cut = 'Plan.\n```python\ndef solve(a):\n    return'
        lay = A.code_layout('humaneval', cut, dict(entry_point='solve'))
        self.assertEqual(lay['graded']['end'], len(cut))
        self.assertEqual(A.code_region(cut.index('return'), lay), 'graded code')
        self.assertEqual(A.code_region(len(cut), lay), 'after graded code')

    def test_math_regions(self):
        text = 'We add. First \\boxed{2} is wrong. So the answer is \\boxed{\\frac{1}{2}}. Done.'
        lay = A.math_layout(text)
        last = text.rindex('\\boxed')
        self.assertEqual(lay['box']['open'], last)
        self.assertEqual(A.math_region(text.index('First'), lay), ('before final box', None))
        self.assertEqual(A.math_region(text.index('\\boxed{2}'), lay), ('before final box', None))
        self.assertEqual(A.math_region(last, lay), ('final box onward', 'inside final box'))
        self.assertEqual(A.math_region(text.index('\\frac'), lay), ('final box onward', 'inside final box'))
        self.assertEqual(A.math_region(text.index('. Done'), lay), ('final box onward', 'after final box'))

    def test_math_without_answer(self):
        self.assertEqual(A.math_region(0, A.math_layout('no answer here')), ('no box', None))
        # The last box does not close (a cut output): the grader finds no answer.
        self.assertEqual(A.math_region(0, A.math_layout('so \\boxed{1} and \\boxed{2')), ('no box', None))

    def test_char_offset(self):
        vocab = {1: 'ab', 2: 'c', 3: '\n```', 4: 'xyz'}

        def decode(ids):
            return ''.join(vocab[i] for i in ids)
        self.assertEqual(A.char_offset(decode, [1, 2, 3, 4], 0), (0, True))
        self.assertEqual(A.char_offset(decode, [1, 2, 3, 4], 2), (3, True))
        self.assertEqual(A.char_offset(decode, [1, 2, 3, 4], 4), (len('abc\n```xyz'), True))
        self.assertEqual(A.char_offset(decode, [1, 2, 3, 4], 9), (len('abc\n```xyz'), True))

    def test_char_offset_cut_multibyte(self):
        def decode(ids):
            # id 9 is the first half of a two-byte character: alone it decodes to U+FFFD.
            text = ''.join({1: 'a', 9: '�', 10: ''}[i] for i in ids)
            return text.replace('�', 'é') if ids[-1:] == [10] else text
        self.assertEqual(A.char_offset(decode, [1, 9, 10], 2), (1, True))


class TrendTest(unittest.TestCase):
    def setUp(self):
        self.keys = [('gsm8k', i) for i in range(60)] + [('mbpp', i) for i in range(40)]
        self.slices = A.set_slices(self.keys)
        self.weights = A.bootstrap_weights(self.keys, ['gsm8k', 'mbpp'], resamples=300, seed=0)

    def arrays(self, flip_fn):
        rng = np.random.default_rng(1)
        x = rng.uniform(0, 8, size=len(self.keys))
        y = np.array([flip_fn(k, xi) for k, xi in zip(self.keys, x)], dtype=float)
        return x[:, None], y[:, None], np.ones((len(self.keys), 1), dtype=bool)

    def test_early_flips_give_negative_slope(self):
        X, Y, M = self.arrays(lambda k, x: x < 2.5)
        t = A.trend_test(X, Y, M, self.slices, self.weights, permutations=400, seed=0)
        self.assertLess(t['slope'], 0)
        self.assertLess(t['corr'], 0)
        self.assertLess(t['p'], 0.01)
        self.assertLess(t['slope_ci'][1], 0)

    def test_late_flips_give_positive_slope(self):
        X, Y, M = self.arrays(lambda k, x: x > 5.5)
        t = A.trend_test(X, Y, M, self.slices, self.weights, permutations=400, seed=0)
        self.assertGreater(t['slope'], 0)
        self.assertLess(t['p'], 0.01)

    def test_slope_equals_least_squares_in_one_set(self):
        keys = [('gsm8k', i) for i in range(30)]
        sl = A.set_slices(keys)
        rng = np.random.default_rng(3)
        x = rng.uniform(0, 8, 30)
        y = (rng.uniform(size=30) < 0.3).astype(float)
        pt = A.trend_point(x[:, None], y[:, None], np.ones((30, 1), dtype=bool), sl)
        self.assertAlmostEqual(pt['slope'], np.polyfit(x, y, 1)[0], places=10)
        self.assertAlmostEqual(pt['corr'], np.corrcoef(x, y)[0, 1], places=10)

    def test_stratification_removes_a_between_set_trend(self):
        # Set A: small x, all flip. Set B: large x, none flip. Within each set there is no trend.
        keys = [('gsm8k', i) for i in range(20)] + [('mbpp', i) for i in range(20)]
        sl = A.set_slices(keys)
        x = np.r_[np.linspace(0, 2, 20), np.linspace(6, 8, 20)][:, None]
        y = np.r_[np.ones(20), np.zeros(20)][:, None]
        pt = A.trend_point(x, y, np.ones_like(x, dtype=bool), sl)
        self.assertEqual(pt['sxy'], 0.0)
        self.assertIsNone(pt['corr'])  # no variation of y within any set
        self.assertLess(np.corrcoef(x[:, 0], y[:, 0])[0, 1], -0.9)  # the unstratified correlation is strong

    def test_block_permutation_keeps_columns_together(self):
        X, Y, _ = self.arrays(lambda k, x: x < 2.5)
        X2, Y2 = np.hstack([X, X]), np.hstack([Y, Y])
        one = A.permutation_p(X, Y, self.slices, permutations=200, seed=0)
        two = A.permutation_p(X2, Y2, self.slices, permutations=200, seed=0)
        # Two identical columns that move together: the statistic doubles, the p-value stays the same.
        self.assertAlmostEqual(two['observed'], 2 * one['observed'])
        self.assertAlmostEqual(two['p'], one['p'])

    def test_permutation_p_is_valid_under_no_trend(self):
        X, _, M = self.arrays(lambda k, x: False)
        Y = (np.random.default_rng(7).uniform(size=X.shape) < 0.3).astype(float)
        t = A.permutation_p(X, Y, self.slices, permutations=300, seed=0)
        self.assertGreater(t['p'], 0.0)
        self.assertLessEqual(t['p'], 1.0)


class Wilson(unittest.TestCase):
    def test_known_values(self):
        lo, hi = A.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.236593, places=5)
        self.assertAlmostEqual(hi, 0.763407, places=5)
        lo, hi = A.wilson(0, 10)
        self.assertAlmostEqual(lo, 0.0, places=12)
        self.assertAlmostEqual(hi, 0.277533, places=5)
        lo, hi = A.wilson(10, 10)
        self.assertAlmostEqual(lo, 0.722467, places=5)
        self.assertAlmostEqual(hi, 1.0, places=12)
        self.assertEqual(A.wilson(0, 0), (None, None))


class WithinPromptAndCost(unittest.TestCase):
    def rows(self):
        def r(rule, index, p1, flip):
            return dict(rule=rule, dataset='gsm8k', index=index, p1=p1, flip=flip)
        return [r('a', 0, 2, 'loss'), r('b', 0, 10, 'none'),      # earlier flips alone
                r('a', 1, 20, 'none'), r('b', 1, 5, 'gain'),      # earlier flips alone
                r('a', 2, 3, 'none'), r('b', 2, 9, 'loss'),       # later flips alone
                r('a', 3, 4, 'loss'), r('b', 3, 4, 'none'),       # tie: not compared
                r('a', 4, 1, 'loss'), r('b', 4, 8, 'loss')]       # concordant

    def test_earlier_later_counts(self):
        w = A.earlier_later(self.rows(), ['a', 'b'])
        c = w['pairs']['a vs b']
        self.assertEqual((c['compared'], c['ties'], c['discordant'], c['earlier_only'], c['later_only']), (4, 1, 3, 2, 1))
        self.assertEqual((c['a_earlier'], c['b_earlier']), (3, 1))
        self.assertEqual((c['a_earlier_a_only'], c['a_earlier_b_only'], c['b_earlier_b_only']), (1, 1, 1))
        self.assertEqual(w['prompt_level']['prompts'], 3)
        self.assertAlmostEqual(c['p'], 1.0)

    def test_cost_side(self):
        s = {0: record('s', 'gsm8k', 0, list(range(100))), 1: record('s', 'gsm8k', 1, list(range(50)))}
        r = {0: record('r', 'gsm8k', 0, list(range(100)), rounds=[(14, [(1, 3)]), (40, [(0, 1)]), (80, [(2, 0)])]),
             1: record('r', 'gsm8k', 1, list(range(50)))}
        cost = A.cost_side({'s': {'gsm8k': s}, 'r': {'gsm8k': r}}, 's', ['r'], ['gsm8k'])['r']['gsm8k']
        # offsets 6 (omega 3), 31 (omega 1), 73 (omega 0); value 4 + 2 + 1 = 7
        self.assertEqual((cost['prompts'], cost['with_admission'], cost['admissions'], cost['value']), (2, 1, 3, 7))
        self.assertEqual(cost['by_n'][16]['prompt_share'], 0.5)
        self.assertAlmostEqual(cost['by_n'][16]['admission_share'], 1 / 3)
        self.assertAlmostEqual(cost['by_n'][16]['value_share'], 4 / 7)
        self.assertAlmostEqual(cost['by_n'][32]['value_share'], 6 / 7)
        self.assertAlmostEqual(cost['by_n'][64]['admission_share'], 2 / 3)

    def test_corrections(self):
        passed = {'strict': {('math500', 255): False}, 'delta-1-k0': {('math500', 296): False}}
        out = A.corrected(passed)
        self.assertTrue(out['strict'][('math500', 255)])
        self.assertTrue(out['delta-1-k0'][('math500', 296)])
        self.assertFalse(passed['strict'][('math500', 255)])  # the input stays unchanged


class EndToEnd(unittest.TestCase):
    """A small synthetic run through evaluate() and render() with a stub tokenizer."""

    VOCAB = {1: 'Sure', 2: '!', 3: ' Here', 4: ' Let', 5: '\n```python\n', 6: 'def f(x):\n', 7: '    return x\n',
             8: '```\n', 9: 'Done.', 10: ' So', 11: ' \\boxed{', 12: '4', 13: '}', 14: ' the', 15: ' answer',
             16: ' is', 17: '5', STOP: ''}

    def decode(self, ids):
        return ''.join(self.VOCAB[i] for i in ids)

    def build(self):
        code_s = [1, 2, 4, 5, 6, 7, 8, 9, STOP]
        math_s = [10, 14, 15, 16, 11, 12, 13, STOP]
        outputs = {'strict': {'gsm8k': {}, 'mbpp': {}}, 'r1': {'gsm8k': {}, 'mbpp': {}}, 'r2': {'gsm8k': {}, 'mbpp': {}}}
        passed = {}
        for i in range(8):
            outputs['strict']['gsm8k'][i] = record('strict', 'gsm8k', i, math_s)
            outputs['strict']['mbpp'][i] = record('strict', 'mbpp', i, code_s)
            passed[('strict', 'gsm8k', i)] = True
            passed[('strict', 'mbpp', i)] = i % 2 == 0
            for rule, shift in (('r1', 0), ('r2', 1)):
                p_math = 1 + (i + shift) % 5            # offsets 1-5 in the math output
                ids = math_s[:p_math] + [17] + math_s[p_math + 1:]
                outputs[rule]['gsm8k'][i] = record(rule, 'gsm8k', i, ids, rounds=[(10 + p_math - 1, [(0, 1)])])
                passed[(rule, 'gsm8k', i)] = not (p_math <= 2)  # early admissions lose
                p_code = 2 if (i + shift) % 2 else 6
                ids = code_s[:p_code] + [3] + code_s[p_code + 1:]
                outputs[rule]['mbpp'][i] = record(rule, 'mbpp', i, ids, rounds=[(10 + p_code - 1, [(0, 2)])])
                passed[(rule, 'mbpp', i)] = passed[('strict', 'mbpp', i)] if p_code == 6 else not passed[('strict', 'mbpp', i)]
        grades = {arm: {} for arm in outputs}
        for (arm, name, i), ok in passed.items():
            rec = outputs[arm][name][i]
            grades[arm][(name, i)] = dict(passed=ok, output_tokens=rec['output_tokens'], input_hash=rec['input_hash'])
        rows = {'mbpp': [dict(code='def f(x):\n    return x\n', test_list=['assert f(1) == 1'], test_imports=[])] * 8}
        return outputs, grades, rows

    def test_evaluate_and_render(self):
        outputs, grades, rows = self.build()
        report = A.evaluate(outputs, grades, 'strict', ['r1', 'r2'], ['gsm8k', 'mbpp'], self.decode, rows,
                            {'gsm8k': 8, 'mbpp': 8}, permutations=200, resamples=200, seed=0, now=NOW, corrections=())
        for rule in ('r1', 'r2'):
            c = report['validity']['p1'][rule]
            self.assertEqual((c['with_admission'], c['p1_mismatch']), (16, 0))
        self.assertEqual(report['validity']['text']['block_parse_differs'], 0)
        regions = {(x['dataset'], x['p1']): x['region'] for x in report['rows']}
        self.assertEqual(regions[('mbpp', 2)], 'preamble')
        self.assertEqual(regions[('mbpp', 6)], 'graded code')
        self.assertEqual(regions[('gsm8k', 1)], 'before final box')
        self.assertEqual(regions[('gsm8k', 5)], 'final box onward')
        q1 = report['primary']['q1']
        self.assertLess(q1['trend']['pooled']['slope'], 0)
        self.assertEqual(q1['per_rule']['r1']['[0,8)']['n'], 16)
        self.assertEqual(report['n_tests'], 8)  # (2 rules + pooled) x 2 trend families + 2 sign tests
        text = A.render(report)
        self.assertIn('Generated 2026-10-27 09:05 UTC / 2026-10-27 14:35 IST', text)
        self.assertIn('## How to read', text)
        self.assertIn('## 9. Limits', text)


if __name__ == '__main__':
    unittest.main()
