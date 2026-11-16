"""Overnight 2026-10-29 Q4 CPU analyses: round offsets, answer ends, post-answer profile, AUC helpers,
next-round features and the policy arithmetic (CPU only, no model, no data files)."""
from pathlib import Path
import itertools
import math
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import ov_cpu_common as U
import ov_cpu_post_answer as PA
import ov_cpu_fragility as FR
import ov_cpu_rollback as RB

STOP = 151645


def chars(ids):
    """A decode where token id k is the character chr(k)."""
    return ''.join(chr(i) for i in ids)


class Rounds(unittest.TestCase):
    def test_offsets_and_rejections(self):
        acc = [4, 1, 16, 3]
        self.assertEqual(U.round_offsets(acc).tolist(), [1, 5, 6, 22])
        self.assertEqual(U.round_starts(acc, 100), [100, 104, 105, 121, 124])
        self.assertEqual(U.rejection_offset(1, 4), 4)
        self.assertEqual(U.rejection_offset(5, 1), 5)
        self.assertIsNone(U.rejection_offset(6, 16))
        self.assertEqual(U.known_after(acc, 0), 1)
        self.assertEqual(U.known_after(acc, 2), 6)

    def test_first_admission(self):
        rec = dict(input_tokens=100, acceptance_lengths=[4, 3, 7],
                   admissions=[dict(start=104, admissions=[dict(t=1, gap=2.0, omega=3)])])
        j, a, p1 = U.first_admission(rec)
        self.assertEqual((j, p1), (1, 6))  # 104 + 1 + 1 - 100
        self.assertEqual(a['omega'], 3)
        self.assertIsNone(U.first_admission(dict(input_tokens=1, acceptance_lengths=[2], admissions=[])))
        with self.assertRaises(ValueError):
            U.first_admission(dict(input_tokens=100, acceptance_lengths=[4],
                                   admissions=[dict(start=103, admissions=[dict(t=0)])]))


class Statistics(unittest.TestCase):
    def brute(self, y, s, w=None):
        w = np.ones(len(y)) if w is None else w
        num = den = 0.0
        for i, j in itertools.product(range(len(y)), repeat=2):
            if y[i] and not y[j]:
                num += w[i] * w[j] * ((s[i] > s[j]) + 0.5 * (s[i] == s[j]))
                den += w[i] * w[j]
        return num / den

    def test_auc_matches_brute_force(self):
        rng = np.random.default_rng(3)
        y = rng.random(40) < 0.3
        s = rng.integers(0, 5, 40).astype(float)
        w = rng.random(40) + 0.5
        self.assertAlmostEqual(U.auc(y, s), self.brute(y, s), places=10)
        self.assertAlmostEqual(U.auc(y, s, w), self.brute(y, s, w), places=10)
        self.assertAlmostEqual(FR.auc(y, s), self.brute(y, s), places=10)
        self.assertTrue(math.isnan(U.auc(np.zeros(3, bool), [1, 2, 3])))

    def test_within_group_auc(self):
        y = np.array([1, 0, 0, 1, 0, 0, 0])
        s = np.array([5, 1, 6, 0, 2, 9, 9])
        g = np.array(['a', 'a', 'a', 'b', 'b', 'c', 'c'])
        # pairs: a: (5>1)=1, (5<6)=0; b: (0<2)=0 -> 1/3; c has no positive
        self.assertAlmostEqual(U.within_group_auc(y, s, g), 1 / 3)

    def test_cluster_resamples_keep_clusters(self):
        groups = np.array(['a', 'a', 'b', 'c', 'c', 'c'])
        strata = np.array(['x', 'x', 'x', 'y', 'y', 'y'])
        for idx, copy in U.cluster_resamples(groups, strata, 20, 1, copies=True):
            # stratum y has one cluster of 3 rows: it is always drawn exactly once
            self.assertEqual(sum(groups[idx] == 'c'), 3)
            for c in np.unique(copy):
                self.assertEqual(len(set(groups[idx][copy == c])), 1)


class AnswerEnds(unittest.TestCase):
    def test_boxes(self):
        t = r'a \boxed{1} b \boxed{\frac{1}{2}} c'
        ends = PA.box_ends(t)
        self.assertEqual([t[:e] for e in ends], [r'a \boxed{1}', r'a \boxed{1} b \boxed{\frac{1}{2}}'])
        self.assertEqual(PA.first_box_end(t), ends[0])
        self.assertEqual(PA.last_box_end(t), ends[1])
        self.assertIsNone(PA.last_box_end(r'x \boxed{1} y \boxed{2'))  # last box not closed: no answer
        self.assertIsNone(PA.last_box_end('no box'))

    def test_code_ends(self):
        text = ('Intro\n```python\ndef f(x):\n    return x\n```\n\nExample:\n```python\nprint(f(1))\n```\n'
                'Explanation text\n')
        final, graded = PA.code_ends('humaneval', text, dict(entry_point='f'))
        self.assertEqual(text[:graded].rstrip().splitlines()[-1], '```')
        self.assertTrue(text[:graded].endswith('return x\n```'))
        self.assertTrue(text[:final].endswith('print(f(1))\n```'))
        self.assertGreater(final, graded)
        final2, graded2 = PA.code_ends('humaneval', 'Intro\n```python\ndef f(x):\n    return x\n', dict(entry_point='f'))
        self.assertIsNone(final2)
        self.assertIsNone(graded2)  # unclosed graded block: no post-answer region

    def test_char_to_token(self):
        ids = [ord(c) for c in 'abc}xyz']
        self.assertEqual(PA.char_to_token(chars, ids, 4), 3)  # 'abc}' ends at token 3
        self.assertEqual(PA.char_to_token(chars, ids, 1), 0)
        self.assertIsNone(PA.char_to_token(chars, ids, 99))
        self.assertIsNone(PA.char_to_token(chars, ids, None))

        def multi(ids):  # token 9 decodes to two characters
            return ''.join('##' if i == 9 else chr(i) for i in ids)
        self.assertEqual(PA.char_to_token(multi, [97, 9, 98], 2), 1)
        self.assertEqual(PA.char_to_token(multi, [97, 9, 98], 3), 1)
        self.assertEqual(PA.char_to_token(multi, [97, 9, 98], 4), 2)


class PostAnswerProfile(unittest.TestCase):
    def test_counts_and_upper_bound(self):
        # 40 output tokens + stop. Rounds: offsets 1, 4, 20, 22, 30 (acc 3, 16, 2, 8, 11).
        acc = [3, 16, 2, 8, 11]
        out = list(range(1000, 1040)) + [STOP]
        # sum(acc) = 40 -> committed offsets 1..40, stop at offset 40
        p = PA.profile(acc, out, A=10, stop_id=STOP)
        # rejections at 3 (round 0), 21 (round 2), 29 (round 3), 40 (round 4: the stop token)
        self.assertEqual(p['rejections'], 3)
        self.assertEqual(p['eos_rejections'], 1)
        self.assertEqual(p['post_rejections'], 2)
        self.assertEqual(p['post_rounds'], 3)  # rounds starting at 20, 22, 30
        self.assertEqual(p['j_star'], 2)
        # from round 2 (offset 20) to the end (T = 41): ceil(21 / 16) = 2 rounds -> 2 + 2 = 4
        self.assertEqual(p['upper_new_rounds'], 4)
        self.assertEqual(p['post_tokens'], 30)
        self.assertGreaterEqual(p['estimate_new_rounds'], p['upper_new_rounds'])

    def test_no_answer_and_no_post_rejection(self):
        acc = [3, 16]
        out = list(range(1000, 1018)) + [STOP]
        p = PA.profile(acc, out, A=None, stop_id=STOP)
        self.assertEqual((p['post_rounds'], p['post_rejections'], p['upper_new_rounds']), (0, 0, 2))
        p = PA.profile(acc, out, A=2, stop_id=STOP)  # the only rejection (offset 3) is after A
        self.assertEqual(p['j_star'], 0)
        self.assertEqual(p['upper_new_rounds'], 2)  # never more than the real rounds


class Fragility(unittest.TestCase):
    def test_strict_k_features(self):
        stats = dict(entropy=[0.1, 0.2, 0.3, 0.4, 0.5], margin=[0.5, 30.0, 3.0, 5.0, 0.2])
        f = FR.strict_k_features([1, 3, 16], 2, stats, 1, 'k2_')
        self.assertAlmostEqual(f['k2_acc_mean'], 2.0)
        self.assertEqual(f['k2_balk'], 0.5)
        # known offsets after 2 rounds: 1 + 1 + 3 = 5
        self.assertAlmostEqual(f['k2_ent_mean'], 0.3)
        self.assertAlmostEqual(f['k2_margin_min'], 0.2)
        self.assertAlmostEqual(f['k2_near1'], 0.4)
        self.assertEqual(f['k2_cand_seen'], 1.0)
        self.assertEqual(f['k2_rounds_to_cand'], 1.0)
        f0 = FR.strict_k_features([1, 3], 0, stats, None, 'h_')
        self.assertTrue(math.isnan(f0['h_acc_mean']))
        self.assertAlmostEqual(f0['h_ent_mean'], 0.1)  # the prefill token only

    def test_policy_metrics(self):
        sp = np.array([1, 1, 0, 1], bool)
        dp = np.array([0, 1, 1, 0], bool)
        rs = np.array([10, 10, 10, 10.0])
        rd = np.array([8, 8, 8, 8.0])
        m = FR.policy_metrics(sp, dp, rs, rd, np.array([1, 0, 0, 0], bool))
        # policy passes: 1, 1, 1, 0 -> 0.75; strict 0.75; delta-4 0.5
        self.assertAlmostEqual(m['acc_vs_strict_pts'], 0.0)
        self.assertAlmostEqual(m['acc_vs_d4_pts'], 25.0)
        self.assertAlmostEqual(m['loss_recovered'], 1.0)
        self.assertAlmostEqual(m['cut_kept'], 0.75)
        self.assertEqual((m['harm_avoided'], m['gain_lost']), (1, 0))


class Transfer(unittest.TestCase):
    def test_domain_features_and_columns(self):
        f = FR.prompt_features('humaneval', 100, None, U.DATASETS)
        self.assertEqual((f['dom_code'], f['dom_math'], f['ds_humaneval']), (1.0, 0.0, 1.0))
        g = FR.prompt_features('math', 100, dict(prompt_nll=2.0), FR.D1_DOMAINS)
        self.assertEqual((g['dom_math'], g['prompt_nll']), (1.0, 2.0))
        cols = ['k2_acc_mean', 'k2_gapfirst_min', 'k4_acc_mean', 'h2_acc_mean', 'adm_gap', 'ds_math']
        self.assertEqual(FR.transfer_columns('strict-K', 2, cols)[-1:], ['k2_acc_mean'])
        self.assertNotIn('ds_math', FR.transfer_columns('prompt', None, cols))
        self.assertEqual(FR.transfer_columns('first-admission', 2, cols)[-2:], ['h2_acc_mean', 'adm_gap'])


class Rollback(unittest.TestCase):
    def test_next_round_features(self):
        # input 100; branch rounds acc [4, 3, 1, 5]; admission in round 1 (start 104), t = 0 -> offset 5
        branch = dict(prompt_id='p', cid=0, round=1, acceptance_lengths=[4, 3, 1, 5])
        o_next = 1 + 4 + 3  # 8
        line = dict(o_next=o_next, first_stat_offset=6, entropy=[0.0, 0.0, 0.7, 0.9, 0.1], margin=[9, 9, 0.5, 2.0, 3.0])
        f, info = RB.next_round_features(branch, line, 100)
        self.assertEqual(f['next_acc'], 1.0)
        self.assertEqual(f['next_balk'], 1.0)
        self.assertEqual(f['next2_acc_mean'], 3.0)
        self.assertAlmostEqual(f['next_first_entropy'], 0.7)  # index 8 - 6 = 2
        self.assertAlmostEqual(f['next_round_entropy_mean'], 0.7)  # one committed token
        self.assertAlmostEqual(f['next_round_margin_min'], 0.5)
        self.assertTrue(info['next_exists'])
        with self.assertRaises(ValueError):
            RB.next_round_features(branch, dict(line, o_next=9), 100)
        f2, info2 = RB.next_round_features(dict(branch, round=3), None, 100)
        self.assertFalse(info2['next_exists'])
        self.assertTrue(math.isnan(f2['next_acc']))


if __name__ == '__main__':
    unittest.main()
