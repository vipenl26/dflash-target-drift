"""drafter-rollouts-v1 summary (scripts/dr_v1_summary.py): limits G1-G3, ranking, control check, identity (CPU)."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import dr_v1_summary as S

N = 30
SIZES = {n: N for n in S.DATASETS}
SHA = 'ab' * 32


def rec(arm, name, i, rounds, tokens=40):
    acc = [tokens // rounds + (1 if k < tokens % rounds else 0) for k in range(rounds)]
    ids = list(range(tokens - 1)) + [151645]
    return dict(dataset=name, index=i, arm=arm, input_hash=f'h-{name}-{i}', input_tokens=10, output_ids=ids,
                output_tokens=len(ids), completed=True, acceptance_lengths=acc, rounds=rounds,
                admission=dict(rounds=rounds, committed_tokens=tokens, admissions=1, mean_omega=2.0, kl_eq_per_token=0.0),
                admissions=[], seconds=0.1)


def write_arm(root, label, rounds_fn, passed_fn, sets=S.DATASETS, grades=True, shards=2, manifest=None):
    folder = Path(root) / 'fullset' / label
    folder.mkdir(parents=True)
    graded = []
    for name in sets:
        for k in range(shards):
            recs = [rec(label, name, i, rounds_fn(name, i)) for i in range(N) if i % shards == k]
            (folder / f'{name}.shard{k}of{shards}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
        graded += [dict(dataset=name, index=i, input_hash=f'h-{name}-{i}', passed=passed_fn(name, i)) for i in range(N)]
    if grades:
        g = Path(root) / 'grades'
        g.mkdir(exist_ok=True)
        (g / f'grades-{label}.json').write_text(json.dumps(dict(arm=label, records=graded)))
    if manifest is not None:
        (folder / 'manifest.json').write_text(json.dumps(manifest))
    return str(folder)


def base_pass(name, i):
    return i < 27


class Limits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(S, 'SET_SIZES', SIZES)
        self.patch.start()
        r = self.root
        self.strict = write_arm(r, 'strict', lambda n, i: 10, base_pass)
        self.control = write_arm(r, 'auf-delta4', lambda n, i: 8, base_pass)
        self.arms = dict(
            good=write_arm(r, 'good-delta4', lambda n, i: 7, base_pass),
            # loses 3 humaneval prompts: 10 points on that set, -2.5 points pooled
            lossy=write_arm(r, 'lossy-delta4', lambda n, i: 6, lambda n, i: base_pass(n, i) and not (n == 'humaneval' and i < 3)),
            flat=write_arm(r, 'flat-delta4', lambda n, i: 8, base_pass),
            part=write_arm(r, 'part-delta4', lambda n, i: 6, base_pass, sets=S.DATASETS[1:]),
            ungraded=write_arm(r, 'ungraded-delta4', lambda n, i: 7, base_pass, grades=False))

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def summarize(self, **kw):
        return S.summarize(self.arms, ('auf-delta4', self.control), ('strict', self.strict), [str(self.root / 'grades')], **kw)

    def test_verdicts_and_ranking(self):
        s = self.summarize()
        a = s['arms']
        self.assertEqual(a['good']['verdict'], 'PASS')
        self.assertAlmostEqual(a['good']['limits']['G1']['ratio'], 7 / 8)
        self.assertEqual(a['good']['limits']['G2']['diff_points'], 0.0)
        self.assertEqual(a['lossy']['verdict'], 'FAIL')
        self.assertTrue(a['lossy']['limits']['G1']['met'])
        self.assertFalse(a['lossy']['limits']['G2']['met'])
        self.assertAlmostEqual(a['lossy']['limits']['G2']['diff_points'], -2.5)
        self.assertFalse(a['lossy']['limits']['G3']['met'])
        self.assertEqual(a['lossy']['limits']['G3']['worst_set'], 'humaneval')
        self.assertAlmostEqual(a['lossy']['limits']['G3']['per_set_points']['humaneval'], -10.0)
        self.assertEqual(a['flat']['verdict'], 'FAIL')
        self.assertFalse(a['flat']['limits']['G1']['met'])
        self.assertEqual(a['part']['verdict'], 'INCOMPLETE')  # no gsm8k outputs
        self.assertEqual(a['ungraded']['verdict'], 'INCOMPLETE')  # rounds pass, no grades
        self.assertIsNone(a['ungraded']['limits']['G2']['met'])
        self.assertEqual(s['ranking'], ['good'])
        self.assertEqual(s['winner'], 'good')
        self.assertAlmostEqual(s['control_vs_strict']['rounds']['pooled']['rounds_ratio'], 0.8)
        md = S.render(s)
        self.assertIn('| good | 0.8750', md)
        self.assertIn('winner good', md)

    def test_null_result_when_no_arm_meets_g1(self):
        s = S.summarize({'flat': self.arms['flat']}, ('auf-delta4', self.control), ('strict', self.strict),
                        [str(self.root / 'grades')])
        self.assertIsNone(s['winner'])
        self.assertTrue(s['decision'].startswith('null result'))

    def test_grade_hash_mismatch_stops(self):
        path = self.root / 'grades' / 'grades-good-delta4.json'
        data = json.loads(path.read_text())
        data['records'][0]['input_hash'] = 'other'
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.summarize()

    def test_mtbench_ratio(self):
        mt = self.root / 'mt'
        prompts = [dict(turns=['a', 'b']), dict(turns=['c', 'd'])]
        for label, per_round in (('auf-delta4', 4), ('good-delta4', 5)):
            d = mt / label
            d.mkdir(parents=True)
            recs = [dict(mode='ar', acceptance_lengths=[1], output_tokens=20)] + \
                [dict(mode='dflash', acceptance_lengths=[per_round] * 5, output_tokens=5 * per_round) for _ in range(4)]
            (d / 'mt-bench.json').write_text(json.dumps(dict(metadata=dict(settings=dict(max_new_tokens=512)), records=recs)))
            (d / 'mt-bench-prompts.json').write_text(json.dumps(prompts))
        s = self.summarize(mtbench_dir=str(mt))
        m = s['arms']['good']['mtbench_vs_control']
        self.assertEqual(m['conversations'], 2)
        self.assertAlmostEqual(m['tokens_per_round_ratio'], 5 / 4)
        self.assertIsNone(s['arms']['flat']['mtbench_vs_control'])
        self.assertIn('MT-Bench', S.render(s))

    def test_main_writes_md_and_json(self):
        md, js = self.root / 'out.md', self.root / 'out.json'
        args = ['summary', '--control', f'auf-delta4={self.control}', '--strict', f'strict={self.strict}',
                '--grades-dir', str(self.root / 'grades'), '--md', str(md), '--json', str(js)]
        for k, v in self.arms.items():
            args += ['--arm', f'{k}={v}']
        self.assertEqual(S.main(args), 0)
        self.assertEqual(json.loads(js.read_text())['winner'], 'good')
        self.assertTrue(md.read_text().startswith('# drafter-rollouts-v1'))


class ControlAndIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(S, 'SET_SIZES', SIZES)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def manifest(self, **kw):
        m = dict(settings=dict(max_new_tokens=2048, stop_token_ids=[151645], limit=None),
                 arm_labels={'auf-delta4': S.DELTA4},
                 drafter_override=dict(kind='drafter-checkpoint', path='/x', sha256={'model.safetensors': SHA}))
        m.update(kw)
        return m

    def test_control_check(self):
        good = write_arm(self.root, 'auf-delta4', lambda n, i: 8, base_pass, manifest=self.manifest(), grades=False)
        ok, reasons = S.control_check(good, SHA)
        self.assertTrue(ok, reasons)
        self.assertEqual(S.main(['control', '--dir', good, '--drafter-sha256', SHA]), 0)
        ok, reasons = S.control_check(good, 'cd' * 32)
        self.assertFalse(ok)
        self.assertEqual(S.main(['control', '--dir', good, '--drafter-sha256', 'cd' * 32]), S.EXIT_NOT_USABLE)
        bad = self.manifest(settings=dict(max_new_tokens=512, stop_token_ids=[151645], limit=None))
        other = write_arm(self.root / 'b', 'auf-delta4', lambda n, i: 8, base_pass, manifest=bad, grades=False)
        self.assertFalse(S.control_check(other, SHA)[0])
        part = write_arm(self.root / 'c', 'auf-delta4', lambda n, i: 8, base_pass, sets=S.DATASETS[:2],
                         manifest=self.manifest(), grades=False)
        ok, reasons = S.control_check(part, SHA)
        self.assertFalse(ok)
        self.assertTrue(any('incomplete' in r for r in reasons))

    def test_identity(self):
        a = write_arm(self.root / 'a', 'x', lambda n, i: 8, base_pass, grades=False)
        b = write_arm(self.root / 'b', 'x', lambda n, i: 8, base_pass, sets=S.DATASETS[:1], grades=False)
        self.assertEqual(S.main(['identity', '--a', a, '--b', b, '--min-compared', str(N)]), 0)
        self.assertEqual(S.main(['identity', '--a', a, '--b', b, '--min-compared', str(N + 1)]), S.EXIT_DIFFER)
        c = write_arm(self.root / 'c', 'x', lambda n, i: 9 if i == 3 else 8, base_pass, grades=False)
        f = Path(c) / 'gsm8k.shard1of2.jsonl'
        lines = [json.loads(x) for x in f.read_text().splitlines()]
        lines[0]['output_ids'] = [5] + lines[0]['output_ids'][1:]
        f.write_text(''.join(json.dumps(x) + '\n' for x in lines))
        res = S.identity(a, c)
        self.assertEqual(res['compared'], 4 * N)
        self.assertEqual(len(res['mismatches']), 1)
        self.assertEqual(S.main(['identity', '--a', a, '--b', c]), S.EXIT_DIFFER)


if __name__ == '__main__':
    unittest.main()
