"""Loop guard (2026-11-18): an admission may not make a tandem repeat (admission.makes_repeat, walk_block veto,
AdmissionHook history). CPU only."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import admission as A


class MakesRepeat(unittest.TestCase):
    def test_period_one_needs_three_copies(self):
        self.assertFalse(A.makes_repeat([5, 7, 7], 4))
        self.assertTrue(A.makes_repeat([5, 7, 7, 7], 4))

    def test_period_two_needs_three_copies(self):
        self.assertFalse(A.makes_repeat([1, 2, 1, 2], 4))
        self.assertTrue(A.makes_repeat([1, 2, 1, 2, 1, 2], 4))

    def test_longer_period_needs_two_copies(self):
        self.assertTrue(A.makes_repeat([9, 1, 2, 3, 1, 2, 3], 4))
        self.assertFalse(A.makes_repeat([9, 1, 2, 3, 1, 2, 3], 2))
        self.assertFalse(A.makes_repeat([1, 2, 3, 4, 5, 6], 8))

    def test_short_sequence(self):
        self.assertFalse(A.makes_repeat([], 8))
        self.assertFalse(A.makes_repeat([3], 8))


class WalkVeto(unittest.TestCase):
    cfg = A.AdmissionConfig(enabled=True, max_gap=16.0, per_block=16, k_min=0, theta=0.0,
                            budget_rate=1.0, budget_base=10 ** 9, loop_guard=8)

    def test_no_veto_is_unchanged(self):
        exact, gap = [True, False, True, False], [0, 1.0, 0, 2.0]
        w0 = A.walk_block(exact, gap, self.cfg)
        w1 = A.walk_block(exact, gap, self.cfg, veto=lambda t: False)
        self.assertEqual(w0['accepted'], 4)
        self.assertEqual(w1['accepted'], 4)
        self.assertEqual(w1['vetoed'], 0)
        self.assertNotIn('vetoed', w0)

    def test_veto_stops_the_walk(self):
        exact, gap = [True, False, True, False], [0, 1.0, 0, 2.0]
        w = A.walk_block(exact, gap, self.cfg, veto=lambda t: t == 3)
        self.assertEqual(w['accepted'], 3)
        self.assertEqual(len(w['admissions']), 1)
        self.assertEqual(w['vetoed'], 1)

    def test_veto_only_on_mismatch(self):
        w = A.walk_block([True, True], [0, 0], self.cfg, veto=lambda t: True)
        self.assertEqual(w['accepted'], 2)
        self.assertEqual(w['vetoed'], 0)


def hook_inputs(cand, post, V=50):
    """Logits where post is the argmax and every other token is 1 nat below it."""
    n = len(cand)
    logits = torch.zeros(1, n, V)
    for i, p in enumerate(post):
        logits[0, i, p] = 1.0
    return logits, torch.tensor([cand]), torch.tensor([post])


class HookHistory(unittest.TestCase):
    cfg = A.AdmissionConfig(enabled=True, max_gap=16.0, per_block=16, k_min=0, theta=0.0,
                            budget_rate=1.0, budget_base=10 ** 9, loop_guard=8)

    def test_guard_vetoes_a_repeat_the_target_did_not_pick(self):
        hook = A.AdmissionHook(self.cfg)
        # block: slot 0 = 10 (last committed); drafts 7, 7, 7 (all mismatch: target says 20, 21, 22, 23)
        logits, cand, post = hook_inputs([10, 7, 7, 7], [20, 21, 22, 23])
        acc = hook(logits, cand, post, None)
        self.assertEqual(acc, 2)  # 10 7 7 is fine; 10 7 7 7 is a period-1 repeat
        self.assertEqual(hook.rounds[-1]['vetoed'], 1)
        self.assertEqual(hook.history, [10, 7, 7, 22])

    def test_history_crosses_blocks(self):
        hook = A.AdmissionHook(self.cfg)
        logits, cand, post = hook_inputs([10, 1, 2, 3], [1, 2, 3, 4])  # all exact
        self.assertEqual(hook(logits, cand, post, None), 3)
        self.assertEqual(hook.history, [10, 1, 2, 3, 4])
        # next block starts at 4; drafting 1 2 3 4 again after "1 2 3 4" is a period-4 repeat at the last one
        logits, cand, post = hook_inputs([4, 1, 2, 3, 4], [30, 31, 32, 33, 34])
        self.assertEqual(hook(logits, cand, post, None), 3)
        self.assertEqual(hook.rounds[-1]['vetoed'], 1)

    def test_no_guard_keeps_old_behaviour(self):
        cfg = A.AdmissionConfig(enabled=True, max_gap=16.0, per_block=16, k_min=0, theta=0.0,
                                budget_rate=1.0, budget_base=10 ** 9)
        hook = A.AdmissionHook(cfg)
        logits, cand, post = hook_inputs([10, 7, 7, 7], [20, 21, 22, 23])
        self.assertEqual(hook(logits, cand, post, None), 3)
        self.assertNotIn('vetoed', hook.rounds[-1])

    def test_reset_clears_history(self):
        hook = A.AdmissionHook(self.cfg)
        logits, cand, post = hook_inputs([10, 1, 2, 3], [1, 2, 3, 4])
        hook(logits, cand, post, None)
        hook.reset()
        self.assertEqual(hook.history, [])


if __name__ == '__main__':
    unittest.main()
