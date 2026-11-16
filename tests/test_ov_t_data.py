"""Gate G-P helpers of ov_t_data (overnight 2026-10-29): selection, median, pooling, bootstrap (CPU)."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import ov_t_data as T


def text(committed, rounds, index=0, tokens=None):
    return dict(index=index, committed=committed, rounds=rounds, output_tokens=tokens or committed,
                tpr=committed / rounds, output_ids=[1] * (tokens or committed))


class Gate(unittest.TestCase):
    def test_best_and_upper_median(self):
        c = [text(60, 10, 0), text(80, 10, 1), text(70, 10, 2), text(50, 10, 3)]
        self.assertEqual(T.best(c)['index'], 1)
        self.assertEqual(T.median_sample(c)['index'], 2)  # sorted 5,6,7,8 -> index k//2 = 2 -> tpr 7
        self.assertEqual(T.median_sample(c[:1])['index'], 0)
        # ties: the lower sample index wins for best
        self.assertEqual(T.best([text(60, 10, 3), text(60, 10, 1)])['index'], 1)

    def test_comparisons_pool_by_sums(self):
        data = {
            'a': dict(domain='gsm8k', correct=[text(60, 10, 0), text(90, 10, 1)], greedy=text(70, 10)),
            'b': dict(domain='math', correct=[text(100, 20, 0)], greedy=text(100, 25)),
            'c': dict(domain='mbpp', correct=[], greedy=text(10, 2)),
        }
        out = T.comparisons(data)
        self.assertEqual(out['prompts'], 2)
        self.assertAlmostEqual(out['tpr_selected'], (90 + 100) / (10 + 20))
        self.assertAlmostEqual(out['tpr_greedy'], (70 + 100) / (10 + 25))
        self.assertAlmostEqual(out['tpr_median'], (90 + 100) / (10 + 20))  # upper median of 2 = the best
        self.assertAlmostEqual(out['ratio_vs_greedy'], out['tpr_selected'] / out['tpr_greedy'])
        lo, hi = out['ratio_vs_greedy_ci']
        self.assertLessEqual(lo, hi)
        self.assertIsNone(T.comparisons(data, ('mbpp',)))
        data['a']['greedy'] = None
        self.assertEqual(T.comparisons(data)['prompts'], 1)
        self.assertNotIn('ratio_vs_greedy', T.comparisons(data, need_greedy=False))

    def test_cut_at_stop_keeps_stop(self):
        self.assertEqual(T.cut_at_stop([5, 6, 151645, 9]), ([5, 6, 151645], True))
        self.assertEqual(T.cut_at_stop([5, 6]), ([5, 6], False))


if __name__ == '__main__':
    unittest.main()
