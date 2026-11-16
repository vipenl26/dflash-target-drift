"""vd-v1 correctness driver: record order, alignment, decoding, paired statistics, report (CPU, no torch, stub graders)."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import vd_v1_correctness as C

STOP = C.STOP_IDS[1]
SETS = ['gsm8k', 'mbpp']
STRICT, RULE = 'strict-run', 'rule-run'


def decode(ids):
    return ' '.join(str(t) for t in ids)


def make_rows():
    """Four HF-like rows per set. A stub grader passes an output whose text equals row['good']."""
    return {'gsm8k': [dict(question=f'question {i}', answer=f'#### {i}', good=str(100 + i)) for i in range(4)],
            'mbpp': [dict(prompt=f'task {i}', task_id=600 + i, good=str(200 + i)) for i in range(4)]}


def record(mode, ids, prompt_hash, admissions=None):
    rec = dict(mode=mode, output_ids=ids, output_tokens=len(ids), input_hash=prompt_hash)
    if admissions is not None:
        rec['admission'] = dict(admissions=admissions)
    return rec


def write_run(root, run, outputs, prompts_by_set, rule=False):
    """outputs[set] = list of (ar ids, dflash ids) per prompt."""
    run_dir = Path(root) / run
    run_dir.mkdir(parents=True)
    for name, pairs in outputs.items():
        prompts = prompts_by_set[name]
        records = []
        for k, (ar, df) in enumerate(pairs):
            h = hashlib.sha256(prompts[k]['turns'][0].encode()).hexdigest()
            records += [record('ar', ar, h), record('dflash', df, h, admissions=k if rule else None)]
        (run_dir / f'{name}.json').write_text(json.dumps(dict(metadata={}, summary={}, records=records)))
        (run_dir / f'{name}-prompts.json').write_text(json.dumps(prompts))
    return run_dir


def stub_graders(calls):
    def grade(row, text):
        calls.append(text)
        if text == 'boom':
            raise RuntimeError('grader crashed')
        return dict(passed=text == row['good'], status='correct' if text == row['good'] else 'wrong',
                    predicted=text, expected=row['good'])
    return {name: grade for name in SETS}


class Fixture(unittest.TestCase):
    """Two runs, two sets, three selected prompts per set (rows 2, 0, 3)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = make_rows()
        self.selected = [2, 0, 3]
        self.prompts = {name: [{'turns': [C.FORMATS[name](self.rows[name][i])]} for i in self.selected] for name in SETS}
        g = lambda name, k: int(self.rows[name][self.selected[k]]['good'])  # noqa: E731 - the passing token
        # strict: ar passes 0,1,2 on gsm8k; dflash fails prompt 2 (truncated, no stop).
        self.strict = {'gsm8k': [([g('gsm8k', 0), STOP], [g('gsm8k', 0), STOP]),
                                 ([g('gsm8k', 1), STOP], [g('gsm8k', 1), STOP]),
                                 ([g('gsm8k', 2), STOP], [7])],
                       'mbpp': [([g('mbpp', 0), STOP], [g('mbpp', 0), STOP]),
                                ([5, STOP], [5, STOP]),
                                ([g('mbpp', 2), STOP], [g('mbpp', 2), STOP])]}
        # rule: same ar except gsm8k prompt 1 (one token differs); dflash wins gsm8k 2, loses mbpp 0 and 2.
        self.rule = {'gsm8k': [([g('gsm8k', 0), STOP], [g('gsm8k', 0), STOP]),
                               ([g('gsm8k', 1), 9, STOP], [g('gsm8k', 1), STOP]),
                               ([g('gsm8k', 2), STOP], [g('gsm8k', 2), STOP])],
                     'mbpp': [([g('mbpp', 0), STOP], [4]),
                              ([5, STOP], [5, STOP]),
                              ([g('mbpp', 2), STOP], [6, STOP])]}
        write_run(self.root, STRICT, self.strict, self.prompts)
        write_run(self.root, RULE, self.rule, self.prompts, rule=True)
        self.row_ids = {name: C.align(name, self.prompts[name], C.build_index(name, self.rows[name])) for name in SETS}

    def tearDown(self):
        self.tmp.cleanup()

    def evaluate(self, graders=None, calls=None):
        calls = [] if calls is None else calls
        return C.evaluate(self.root, [STRICT, RULE], STRICT, SETS, decode, graders or stub_graders(calls),
                          self.rows, self.row_ids, workers=2,
                          now=dt.datetime(2026, 10, 27, 9, 5, tzinfo=dt.timezone.utc))


class Alignment(Fixture):
    def test_rows_found(self):
        self.assertEqual(self.row_ids, {'gsm8k': self.selected, 'mbpp': self.selected})

    def test_cache_lines_checked(self):
        lines = [{'turns': [C.FORMATS['gsm8k'](r)]} for r in self.rows['gsm8k']]
        C.build_index('gsm8k', self.rows['gsm8k'], lines)
        lines[1] = {'turns': ['something else']}
        with self.assertRaises(ValueError):
            C.build_index('gsm8k', self.rows['gsm8k'], lines)

    def test_missing_or_duplicate_row_fails(self):
        index = C.build_index('gsm8k', self.rows['gsm8k'] + [self.rows['gsm8k'][2]])
        with self.assertRaises(ValueError):
            C.align('gsm8k', self.prompts['gsm8k'], index)  # row 2 now appears twice
        with self.assertRaises(ValueError):
            C.align('gsm8k', [{'turns': ['not a benchmark prompt']}], C.build_index('gsm8k', self.rows['gsm8k']))

    def test_official_templates(self):
        self.assertEqual(C.FORMATS['gsm8k'](dict(question='Q?')),
                         'Q?\nPlease reason step by step, and put your final answer within \\boxed{}.')
        self.assertEqual(C.FORMATS['humaneval'](dict(prompt='def f():')),
                         'Write a solution to the following problem and make sure that it passes the tests:\n'
                         '```python\ndef f():\n```')


class RecordOrder(Fixture):
    def rewrite(self, run, name, change):
        path = self.root / run / f'{name}.json'
        data = json.loads(path.read_text())
        change(data['records'])
        path.write_text(json.dumps(data))

    def test_mode_order_checked(self):
        self.rewrite(STRICT, 'gsm8k', lambda recs: recs.__setitem__(0, dict(recs[0], mode='dflash')))
        with self.assertRaises(ValueError):
            C.load_run(self.root / STRICT, 'gsm8k')

    def test_pair_hash_checked(self):
        self.rewrite(STRICT, 'gsm8k', lambda recs: recs.__setitem__(1, dict(recs[1], input_hash='x')))
        with self.assertRaises(ValueError):
            C.load_run(self.root / STRICT, 'gsm8k')

    def test_prompts_must_match_across_runs(self):
        path = self.root / RULE / 'mbpp-prompts.json'
        prompts = json.loads(path.read_text())
        prompts[0], prompts[1] = prompts[1], prompts[0]
        path.write_text(json.dumps(prompts))
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_strict_must_be_a_run(self):
        with self.assertRaises(ValueError):
            C.evaluate(self.root, [RULE], STRICT, SETS, decode, stub_graders([]), self.rows, self.row_ids)

    def test_cut_at_stop(self):
        self.assertEqual(C.cut_at_stop([1, 2, 151643, 3]), ([1, 2], True))
        self.assertEqual(C.cut_at_stop([1, 2]), ([1, 2], False))

    def test_input_hash_matches_saved_format(self):
        class Tok:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
                assert (tokenize, add_generation_prompt, enable_thinking) == (False, True, False)
                return '<u>' + messages[0]['content']

            def encode(self, text):
                return [ord(c) for c in text]

        ids = [ord(c) for c in '<u>hi']
        expected = hashlib.sha256(np.asarray([ids], dtype=np.int64).tobytes()).hexdigest()
        self.assertEqual(C.input_hash(Tok(), 'hi'), expected)


class Statistics(unittest.TestCase):
    def test_mcnemar_known_cases(self):
        self.assertAlmostEqual(C.mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(C.mcnemar_exact(5, 0), 0.0625)
        self.assertAlmostEqual(C.mcnemar_exact(0, 6), 0.03125)
        self.assertAlmostEqual(C.mcnemar_exact(1, 9), 2 * 11 / 1024)
        self.assertEqual(C.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(C.mcnemar_exact(3, 3), 1.0)

    def test_paired_counts(self):
        x = [True, True, False, False, True, False]
        y = [True, False, True, False, False, False]
        s = C.paired({'a': x}, {'a': y})
        self.assertEqual((s['n'], s['both'], s['x_only'], s['y_only'], s['neither']), (6, 1, 2, 1, 2))
        self.assertAlmostEqual(s['diff'], 1 / 6)
        self.assertAlmostEqual(s['mcnemar_p'], 1.0)

    def test_bootstrap_is_deterministic(self):
        d = [[1, 0, -1, 0, 1, 1, 0, 0]]
        self.assertEqual(C.bootstrap_ci(d), C.bootstrap_ci(d))
        low, high = C.bootstrap_ci(d)
        self.assertLessEqual(low, 2 / 8)
        self.assertGreaterEqual(high, 2 / 8)

    def test_bootstrap_stratified(self):
        # Constant differences inside each stratum: every stratified resample gives 3/5.
        low, high = C.bootstrap_ci([[1, 1, 1], [0, 0]])
        self.assertAlmostEqual(low, 0.6)
        self.assertAlmostEqual(high, 0.6)
        self.assertEqual(C.bootstrap_ci([[], []]), (None, None))

    def test_completed_filter(self):
        s = C.paired({'a': [True, False, True]}, {'a': [False, False, True]}, {'a': [True, True, False]})
        self.assertEqual((s['n'], s['x_only'], s['both']), (2, 1, 0))


class EndToEnd(Fixture):
    def test_grades_and_report(self):
        calls = []
        report, graded = self.evaluate(calls=calls)
        # 2 runs x 2 sets x 3 prompts x 2 modes outputs; identical outputs per prompt are graded once.
        self.assertEqual(report['graded_outputs'], 24)
        self.assertEqual((len(calls), report['unique_gradings']), (10, 10))
        rec = next(r for r in graded[RULE] if r['dataset'] == 'mbpp' and r['prompt_index'] == 0 and r['mode'] == 'dflash')
        self.assertEqual((rec['row_index'], rec['task_id'], rec['completed'], rec['passed'], rec['admissions'], rec['text']),
                         (2, 602, False, False, 0, '4'))
        strict_df = next(r for r in graded[STRICT] if r['dataset'] == 'gsm8k' and r['prompt_index'] == 0 and r['mode'] == 'dflash')
        self.assertIsNone(strict_df['admissions'])
        self.assertEqual(strict_df['text'], self.rows['gsm8k'][2]['good'])  # the stop token is cut before decoding

        acc = report['accuracy']
        self.assertEqual((acc[f'{STRICT}|ar']['gsm8k']['passed'], acc[f'{STRICT}|dflash']['gsm8k']['passed']), (3, 2))
        self.assertEqual(acc[f'{STRICT}|dflash']['gsm8k']['completed'], 2)
        self.assertEqual(acc[f'{RULE}|dflash']['pooled'], dict(n=6, passed=3, completed=5))

        det = report['determinism'][RULE]
        self.assertEqual((det['gsm8k']['differ'], det['gsm8k']['grade_differs'], det['mbpp']['differ']), (1, 1, 0))

        noise = report['noise_floor']
        self.assertEqual((noise['gsm8k']['both'], noise['gsm8k']['y_only']), (2, 1))
        self.assertEqual((noise['pooled']['n'], noise['pooled']['x_only'], noise['pooled']['y_only']), (6, 0, 1))

        main = report['main'][RULE]
        self.assertEqual((main['all']['gsm8k']['x_only'], main['all']['mbpp']['y_only']), (1, 2))
        self.assertEqual((main['all']['pooled']['x_only'], main['all']['pooled']['y_only']), (1, 2))
        self.assertAlmostEqual(main['all']['pooled']['diff'], -1 / 6)
        # Both completed: gsm8k prompt 2 (strict cut) and mbpp prompt 0 (rule cut) drop out.
        self.assertEqual(main['both_completed']['pooled']['n'], 4)
        self.assertEqual((main['both_completed']['pooled']['x_only'], main['both_completed']['pooled']['y_only']), (0, 1))

        self.assertEqual(report['identical_to_ar'][STRICT]['gsm8k'], dict(n=3, identical=2))
        self.assertEqual(report['identical_to_ar'][RULE]['mbpp'], dict(n=3, identical=1))
        vs_target = report['vs_target'][RULE]['pooled']
        self.assertEqual((vs_target['x_only'], vs_target['y_only']), (0, 2))
        self.assertEqual(sorted((d['dataset'], d['prompt_index']) for d in report['discordant'][RULE]),
                         [('gsm8k', 2), ('mbpp', 0), ('mbpp', 2)])
        self.assertEqual(report['alignment']['mbpp']['task_id'], [602, 600, 603])

        md = C.render(report)
        self.assertIn('2026-10-27 09:05 UTC / 2026-10-27 14:35 IST', md)
        self.assertIn('McNemar p', md)
        self.assertIn('rule-run', md)

    def test_repeat_is_identical(self):
        a, _ = self.evaluate()
        b, _ = self.evaluate()
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_grader_error_is_counted(self):
        graders = stub_graders([])
        bad = dict(graders)
        bad['mbpp'] = lambda row, text: (_ for _ in ()).throw(RuntimeError('crash'))
        report, graded = self.evaluate(graders=bad)
        self.assertEqual(report['grader_errors'], 12)
        self.assertTrue(all(r['status'] == 'grader-error' and not r['passed'] for v in graded.values()
                            for r in v if r['dataset'] == 'mbpp'))


class Cli(unittest.TestCase):
    def test_workers_capped(self):
        with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            C.main(['--workers', '9'])

    def test_missing_code_module_message(self):
        with mock.patch.dict(sys.modules, {'code_grading': None}):
            with self.assertRaises(SystemExit) as ctx:
                C.code_graders()
        self.assertIn('--datasets gsm8k math500', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
