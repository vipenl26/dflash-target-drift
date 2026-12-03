"""scripts/meaning_judge.py: the pure parts (CPU only, no model).

1. build_prompt fills the three fields and keeps the «» quotes; braces in the values do not break it.
2. load_done and pending_rows: a restart skips the rows in the output file; a truncated last line is removed.
3. scores_from_logits: score = logit_same - logit_diff, p_same = softmax over the two.
4. first_token_ids: the two first tokens must differ.
5. speed_stage_started: the chain.log check.
6. batches_by_length: longest first, every row once.
"""
from pathlib import Path
import json
import math
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import meaning_judge as M


class FakeTok:
    def __init__(self, table):
        self.table = table

    def encode(self, text, add_special_tokens=False):
        return self.table[text]


class TestPrompt(unittest.TestCase):
    def test_fill(self):
        p = M.build_prompt({'left': 'x = {1}', 'a': ' plus 2', 'b': ' minus 2'})
        self.assertIn('Text before: «x = {1}»\n', p)
        self.assertIn('Version A continues: « plus 2»\n', p)
        self.assertIn('Version B continues: « minus 2»\n\n', p)
        self.assertTrue(p.startswith('Two versions of the same text differ from one point on.\n\n'))
        self.assertTrue(p.endswith('Answer with one word: Same or Different.'))
        self.assertNotIn('{left}', p)


class TestResume(unittest.TestCase):
    def test_skip_and_truncated_line(self):
        rows = [{'prompt_id': 'p', 'cid': i} for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'judge.jsonl'
            self.assertEqual(M.load_done(out), set())
            out.write_text(json.dumps({'prompt_id': 'p', 'cid': 0, 'score': 1.0, 'p_same': 0.7}) + '\n'
                           + json.dumps({'prompt_id': 'p', 'cid': 2, 'score': -1.0, 'p_same': 0.3}) + '\n'
                           + '{"prompt_id": "p", "cid": 3, "sc')
            done = M.load_done(out)
            self.assertEqual(done, {('p', 0), ('p', 2)})
            self.assertTrue(out.read_text().endswith('\n'))
            self.assertEqual(len(out.read_text().splitlines()), 2)
            self.assertEqual([r['cid'] for r in M.pending_rows(rows, done)], [1, 3])

    def test_only_truncated_line(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'judge.jsonl'
            out.write_text('{"prompt_id": "p"')
            self.assertEqual(M.load_done(out), set())
            self.assertEqual(out.read_text(), '')


class TestScore(unittest.TestCase):
    def test_math(self):
        res = M.scores_from_logits([3.0, 1.0, -800.0], [1.0, 3.0, 0.0])
        self.assertAlmostEqual(res[0][0], 2.0)
        self.assertAlmostEqual(res[0][1], math.exp(3) / (math.exp(3) + math.exp(1)))
        self.assertAlmostEqual(res[1][0], -2.0)
        self.assertAlmostEqual(res[0][1] + res[1][1], 1.0)
        self.assertEqual(res[2][1], 0.0)  # no overflow for a large negative score

    def test_equal_logits(self):
        self.assertEqual(M.scores_from_logits([5.0], [5.0]), [(0.0, 0.5)])


class TestFirstTokens(unittest.TestCase):
    def test_differ(self):
        same, diff, _, _ = M.first_token_ids(FakeTok({'Same': [7], 'Different': [8, 9]}))
        self.assertEqual((same, diff), (7, 8))

    def test_same_first_token_stops(self):
        with self.assertRaises(SystemExit):
            M.first_token_ids(FakeTok({'Same': [7, 1], 'Different': [7, 2]}))


class TestSpeedCheck(unittest.TestCase):
    def test_full_set_stage_is_fine(self):
        lines = ['smoke ok 2026-11-29 23:26:14 IST',
                 'speed smoke exit 0 | done: 72/72 calls 2026-11-29 23:26:14 IST',
                 'full sets shard 0 started (pid 3637525) 2026-11-29 23:26:14 IST']
        self.assertFalse(M.speed_stage_started(lines))

    def test_speed_stage_blocks(self):
        base = ['full sets shard 0 started (pid 1)']
        for extra in ['full sets shard 0 exit 0', 'gate exit 0',
                      'speed main (one target): free GPU memory 23000 MiB, need 14000 MiB', 'speed: pass 1']:
            self.assertTrue(M.speed_stage_started(base + [extra]), extra)

    def test_chain_end_frees_gpu(self):
        lines = ['speed main exit 0 | done', 'gpu part end failed=0']
        self.assertFalse(M.speed_stage_started(lines))
        self.assertTrue(M.speed_stage_started(lines + ['speed main (again): free']))

    def test_only_last_20_lines(self):
        lines = ['gate exit 0'] + ['x'] * 20
        self.assertFalse(M.speed_stage_started(lines))


class TestBatches(unittest.TestCase):
    def test_longest_first(self):
        lengths = [3, 9, 1, 7, 5]
        plan = M.batches_by_length(list(range(5)), lengths, 2)
        self.assertEqual(plan, [[1, 3], [4, 0], [2]])
        self.assertEqual(sorted(i for b in plan for i in b), list(range(5)))


if __name__ == '__main__':
    unittest.main()
