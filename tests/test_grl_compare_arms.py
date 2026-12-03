"""CPU tests for scripts/grl_compare_arms.py (paired full-set comparison of two arms)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import grl_compare_arms as G  # noqa: E402


def rec(ds, i, passed, rounds, committed, h=None):
    return dict(dataset=ds, index=i, input_hash=h or f'{ds}-{i}', passed=passed, rounds=rounds,
                committed_tokens=committed)


class CompareTest(unittest.TestCase):
    def write(self, d, name, recs):
        p = Path(d) / name
        p.write_text(json.dumps({'records': recs}))
        return p

    def test_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            a = [rec('gsm8k', 0, True, 10, 60), rec('gsm8k', 1, True, 10, 60), rec('mbpp', 0, False, 5, 30),
                 rec('mbpp', 1, True, 5, 30)]
            b = [rec('gsm8k', 0, True, 10, 50), rec('gsm8k', 1, False, 10, 50), rec('mbpp', 0, False, 5, 25),
                 rec('mbpp', 1, False, 5, 25)]
            res = G.compare(self.write(d, 'a.json', a), self.write(d, 'b.json', b), draws=200, seed=0)
            p = res['pooled']
            self.assertEqual(res['paired_prompts'], 4)
            self.assertEqual((p['only_a'], p['only_b']), (2, 0))
            self.assertAlmostEqual(p['diff_pt'], 50.0)
            self.assertAlmostEqual(p['tpr_ratio'], (180 / 30) / (150 / 30))
            self.assertAlmostEqual(p['mcnemar_p'], 0.5)
            self.assertLessEqual(p['ratio_lo'], p['tpr_ratio'])
            self.assertGreaterEqual(p['ratio_hi'], p['tpr_ratio'])
            self.assertEqual(set(res['sets']), {'gsm8k', 'mbpp'})

    def test_identical_arms(self):
        with tempfile.TemporaryDirectory() as d:
            a = [rec('math500', i, i % 2 == 0, 7, 40 + i) for i in range(10)]
            res = G.compare(self.write(d, 'a.json', a), self.write(d, 'b.json', a), draws=100)
            p = res['pooled']
            self.assertEqual((p['diff_pt'], p['diff_lo'], p['diff_hi']), (0.0, 0.0, 0.0))
            self.assertAlmostEqual(p['tpr_ratio'], 1.0)
            self.assertEqual(p['mcnemar_p'], 1.0)

    def test_hash_mismatch_stops(self):
        with tempfile.TemporaryDirectory() as d:
            a = [rec('gsm8k', 0, True, 10, 60, h='x')]
            b = [rec('gsm8k', 0, True, 10, 60, h='y')]
            with self.assertRaises(SystemExit):
                G.compare(self.write(d, 'a.json', a), self.write(d, 'b.json', b), draws=10)

    def test_mcnemar(self):
        self.assertEqual(G.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(G.mcnemar_p(5, 0), 2 / 32)
        self.assertAlmostEqual(G.mcnemar_p(3, 3), 1.0)


if __name__ == '__main__':
    unittest.main()
