"""vd-v1 full-set grading: shard merging, pairing, accuracy, statistics, efficiency, consistency (CPU, no torch, stub graders)."""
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

import vd_v1_fullset_grade as G

STOP = 151645
SETS = ['gsm8k', 'mbpp']
STRICT, RULE = 'strict', 'rule-a'
NOW = dt.datetime(2026, 10, 27, 9, 5, tzinfo=dt.timezone.utc)


def decode(ids):
    return ' '.join(str(t) for t in ids)


def make_rows():
    """Six HF-like rows per set. The stub grader passes an output whose text equals row['good']."""
    return {'gsm8k': [dict(question=f'question {i}', answer=f'#### {i}', good=str(100 + i)) for i in range(6)],
            'mbpp': [dict(prompt=f'task {i}', task_id=600 + i, good=str(200 + i)) for i in range(6)]}


def turn_hash(name, rows, index):
    return hashlib.sha256(G.C.FORMATS[name](rows[name][index]).encode()).hexdigest()


def good(rows, name, index):
    return int(rows[name][index]['good'])


def record(arm, name, index, ids, rows, rounds=4, committed=None, admissions=0, omega=None, kl=0.0):
    committed = len(ids) + 1 if committed is None else committed
    # Spread the committed tokens over the rounds so that sum(acceptance_lengths) == committed.
    acc = [committed // rounds + (1 if k < committed % rounds else 0) for k in range(rounds)]
    adm = dict(rounds=rounds, output_tokens=len(ids), committed_tokens=committed, tokens_per_round=committed / rounds,
               strict_tokens_first_mismatch=1.0, admissions=admissions,
               admissions_per_100=100.0 * admissions / committed, mean_omega=omega, kl_eq_per_token=kl)
    return dict(dataset=name, index=index, arm=arm, input_hash=turn_hash(name, rows, index), input_tokens=10,
                output_ids=ids, output_tokens=len(ids), completed=bool(ids) and ids[-1] == STOP,
                acceptance_lengths=acc, rounds=rounds, admission=adm, admissions=[], seconds=0.1)


def write_shard(run_dir, arm, name, k, n, recs, tail=''):
    path = Path(run_dir) / arm / f'{name}.shard{k}of{n}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in recs) + tail)
    return path


def stub_graders(calls):
    def grade(row, text):
        calls.append(text)
        ok = text == row['good']
        return dict(passed=ok, status='correct' if ok else 'wrong', predicted=text, expected=row['good'])
    return {name: grade for name in SETS}


class Fixture(unittest.TestCase):
    """Two arms, two sets.

    gsm8k: strict holds 0-4 (two shards; the last line of shard 1 is cut), rule holds 0-3 and 5.
           Paired 0-3; strict passes all, the rule fails 2 (cut output, no stop token).
    mbpp:  both hold 0-5. Strict passes 0-4; the rule fails 0-5. Rule index 1 occurs twice:
           the first copy passes, the last copy (kept) fails. So mbpp has 5 strict-only prompts and 0 rule-only.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = self.root / 'run'
        self.rows = rows = make_rows()
        g = lambda name, i: [good(rows, name, i), STOP]  # noqa: E731 - a passing output
        # Efficiency fields: strict rounds 5 per prompt; rule rounds 2 (gsm8k) or 4 (mbpp).
        strict_g = [record(STRICT, 'gsm8k', i, g('gsm8k', i), rows, rounds=5, committed=10 + i) for i in range(5)]
        rule_g = [record(RULE, 'gsm8k', i, g('gsm8k', i) if i != 2 else [7, 7, 7], rows, rounds=2, committed=12 + i,
                         admissions=1, omega=1.0, kl=0.01) for i in (0, 1, 2, 3, 5)]
        strict_m = [record(STRICT, 'mbpp', i, g('mbpp', i) if i < 5 else [9, STOP], rows, rounds=5, committed=40)
                    for i in range(6)]
        rule_m = [record(RULE, 'mbpp', i, [8, STOP], rows, rounds=4, committed=50, admissions=3, omega=3.0, kl=0.02)
                  for i in range(6)]
        first_copy = record(RULE, 'mbpp', 1, g('mbpp', 1), rows, rounds=4, committed=50, admissions=3, omega=3.0, kl=0.02)
        write_shard(self.run, STRICT, 'gsm8k', 0, 2, strict_g[:3])
        write_shard(self.run, STRICT, 'gsm8k', 1, 2, strict_g[3:], tail=json.dumps(strict_g[0])[:40])
        write_shard(self.run, RULE, 'gsm8k', 0, 1, rule_g)
        write_shard(self.run, STRICT, 'mbpp', 0, 1, strict_m)
        write_shard(self.run, RULE, 'mbpp', 0, 2, [first_copy] + rule_m[:3])
        write_shard(self.run, RULE, 'mbpp', 1, 2, rule_m[3:] + [rule_m[1]])
        (self.run / 'manifest.json').write_text(json.dumps(dict(settings=dict(max_new_tokens=512, arms=[STRICT, RULE]))))
        self.records = dict(strict_g=strict_g, rule_g=rule_g, strict_m=strict_m, rule_m=rule_m)

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, **kw):
        return G.load_arms(self.run, [STRICT, RULE], SETS, **kw)

    def evaluate(self, calls=None, earlier=None):
        loaded, missing = self.load()
        calls = [] if calls is None else calls
        manifest = G.load_manifest(self.run)
        return G.evaluate(loaded, STRICT, [RULE], SETS, decode, stub_graders(calls), self.rows, manifest=manifest,
                          earlier=earlier, missing=missing, workers=2, now=NOW, run_dir=self.run)


class Merging(Fixture):
    def test_counts_and_last_duplicate(self):
        loaded, missing = self.load()
        self.assertEqual(missing, [])
        sg, rm = loaded[STRICT]['gsm8k'], loaded[RULE]['mbpp']
        self.assertEqual((list(sg['records']), sg['lines'], sg['broken'], sg['duplicates']), ([0, 1, 2, 3, 4], 6, 1, 0))
        self.assertEqual(sg['files'], ['gsm8k.shard0of2.jsonl', 'gsm8k.shard1of2.jsonl'])
        self.assertEqual((len(rm['records']), rm['lines'], rm['broken'], rm['duplicates'], rm['duplicates_differ']),
                         (6, 8, 0, 2, 1))
        self.assertEqual(rm['records'][1]['output_ids'], [8, STOP])  # the last copy wins
        self.assertEqual(list(loaded[RULE]['gsm8k']['records']), [0, 1, 2, 3, 5])

    def test_shard_order_is_numeric(self):
        arm_dir = self.root / 'x'
        for k in (10, 2, 0):
            write_shard(self.root, 'x', 'mbpp', k, 12, [])
        write_shard(self.root, 'x', 'mt-bench', 0, 1, [])
        self.assertEqual([p.name for p in G.shard_files(arm_dir, 'mbpp')],
                         ['mbpp.shard0of12.jsonl', 'mbpp.shard2of12.jsonl', 'mbpp.shard10of12.jsonl'])

    def test_broken_lines(self):
        self.assertIsNone(G.parse_line('{"dataset": "gsm8k", "ind'))
        self.assertIsNone(G.parse_line('[1, 2]'))
        self.assertIsNone(G.parse_line(json.dumps(dict(dataset='gsm8k', index=0))))  # fields missing
        rec = self.records['strict_g'][0]
        self.assertIsNone(G.parse_line(json.dumps(dict(rec, index='0'))))
        self.assertEqual(G.parse_line(json.dumps(rec)), rec)

    def test_wrong_arm_or_index_fails(self):
        write_shard(self.run, STRICT, 'mbpp', 0, 1, [dict(self.records['strict_m'][0], arm=RULE)])
        with self.assertRaises(ValueError):
            self.load()
        write_shard(self.run, STRICT, 'mbpp', 0, 1, [dict(self.records['strict_m'][0], index=6)])
        with self.assertRaises(ValueError):
            G.load_arms(self.run, [STRICT], ['mbpp'], set_sizes={'mbpp': 6})

    def test_hash_must_agree_across_arms(self):
        write_shard(self.run, RULE, 'mbpp', 1, 2, [dict(self.records['rule_m'][3], input_hash='other')])
        loaded, _ = self.load()
        with self.assertRaises(ValueError):
            G.check_hashes_across_arms(loaded, SETS)

    def test_missing_inputs(self):
        with self.assertRaises(G.MissingInput):
            G.load_arms(self.root / 'nothing', [STRICT], SETS)
        with self.assertRaises(G.MissingInput):
            G.load_arms(self.run, [STRICT, RULE, 'rule-b'], SETS)
        loaded, missing = G.load_arms(self.run, [STRICT, RULE, 'rule-b'], SETS + ['math500'], allow_partial=True)
        self.assertEqual(set(loaded), {STRICT, RULE})
        self.assertIn('rule-b/ (no directory)', missing)
        self.assertIn('strict/math500.shard*of*.jsonl', missing)
        self.assertEqual(loaded[STRICT]['math500']['records'], {})
        (self.run / 'manifest.json').unlink()
        with self.assertRaises(G.MissingInput):
            G.load_manifest(self.run)
        self.assertEqual(G.load_manifest(self.run, allow_partial=True), {})


class Alignment(unittest.TestCase):
    def test_cache_lines_checked(self):
        rows = make_rows()['gsm8k']
        lines = [{'turns': [G.C.FORMATS['gsm8k'](r)]} for r in rows]
        self.assertEqual(G.check_alignment('gsm8k', rows, lines)[2], G.C.FORMATS['gsm8k'](rows[2]))
        lines[3] = {'turns': ['something else']}
        with self.assertRaises(ValueError):
            G.check_alignment('gsm8k', rows, lines)
        with self.assertRaises(ValueError):
            G.check_alignment('gsm8k', rows, lines[:-1])

    def test_input_hashes_checked(self):
        rows = make_rows()
        turns = {n: [G.C.FORMATS[n](r) for r in rows[n]] for n in SETS}
        loaded = {STRICT: {'gsm8k': dict(records={1: record(STRICT, 'gsm8k', 1, [STOP], rows)}), 'mbpp': dict(records={})}}
        sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
        self.assertEqual(G.check_input_hashes(loaded, turns, sha), 1)
        loaded[STRICT]['gsm8k']['records'][1]['input_hash'] = 'x'
        with self.assertRaises(ValueError):
            G.check_input_hashes(loaded, turns, sha)


class Statistics(unittest.TestCase):
    def test_mcnemar_known_case(self):
        self.assertAlmostEqual(G.C.mcnemar_exact(0, 5), 0.0625)

    def test_noninferiority_flags(self):
        self.assertEqual(G.noninferiority(dict(ci_low=-0.015)), {'-1': False, '-2': True, '-3': True})
        self.assertEqual(G.noninferiority(dict(ci_low=0.0)), {'-1': True, '-2': True, '-3': True})
        self.assertEqual(G.noninferiority(dict(ci_low=-0.02)), {'-1': False, '-2': False, '-3': True})  # strictly above
        self.assertEqual(G.noninferiority(dict(ci_low=-0.05)), {'-1': False, '-2': False, '-3': False})
        self.assertEqual(G.noninferiority(dict(ci_low=None)), {'-1': None, '-2': None, '-3': None})

    def test_ratio_bootstrap(self):
        # Every row has the same ratios, so every resample gives them: tokens/round x2, rounds x1, length x3.
        rows = np.asarray([[4, 2, 2, 2, 3, 1]] * 5 + [[8, 4, 4, 4, 6, 2]] * 3, dtype=float)
        ci = G.ratio_bootstrap([rows[:5], rows[5:]])
        for key, value in (('tokens_per_round', 2.0), ('rounds', 1.0), ('length', 3.0)):
            self.assertAlmostEqual(ci[key][0], value)
            self.assertAlmostEqual(ci[key][1], value)
        self.assertEqual(G.ratio_bootstrap([np.zeros((0, 6))])['rounds'], (None, None))
        varied = np.asarray([[4, 2, 2, 2, 3, 1], [9, 3, 2, 2, 1, 1], [2, 2, 2, 2, 2, 1]], dtype=float)
        self.assertEqual(G.ratio_bootstrap([varied]), G.ratio_bootstrap([varied]))  # fixed seed

    def test_record_metrics(self):
        rows = make_rows()
        m = G.record_metrics(record(RULE, 'gsm8k', 0, [1, 2, STOP], rows, rounds=3, committed=7, admissions=2,
                                    omega=1.5, kl=0.1))
        self.assertEqual((m['rounds'], m['committed_tokens'], m['admissions'], m['metrics_mismatch']), (3, 7, 2, False))
        self.assertAlmostEqual(m['omega_sum'], 3.0)
        self.assertAlmostEqual(m['kl_sum'], 0.7)
        # No admission summary (an earlier strict record): committed = sum of acceptance lengths.
        bare = dict(acceptance_lengths=[3, 2], rounds=2, admissions=[])
        self.assertEqual(G.record_metrics(bare)['committed_tokens'], 5)
        self.assertEqual(G.record_metrics(bare)['admissions'], 0)
        events = [dict(start=1, admissions=[dict(omega=1), dict(omega=2)])]
        self.assertEqual(G.record_metrics(dict(bare, admissions=events))['admissions'], 2)
        self.assertTrue(G.record_metrics(dict(bare, rounds=3))['metrics_mismatch'])


class EndToEnd(Fixture):
    def test_grading_pairing_and_accuracy(self):
        calls = []
        report, graded = self.evaluate(calls=calls)
        # 5 + 5 gsm8k + 6 + 6 mbpp outputs; the rule mbpp outputs share one text per prompt, as do passing outputs.
        self.assertEqual(report['graded_outputs'], 22)
        self.assertEqual(len(calls), report['unique_gradings'])
        self.assertEqual(report['unique_gradings'], 5 + 1 + 1 + 6 + 6)
        rec = graded[RULE]['gsm8k'][2]
        self.assertEqual((rec['completed'], rec['passed'], rec['text']), (False, False, '7 7 7'))
        self.assertEqual(graded[STRICT]['mbpp'][0]['text'], '200')  # the stop token is cut before decoding
        self.assertEqual(graded[STRICT]['mbpp'][3]['task_id'], 603)

        cov = report['coverage']
        self.assertEqual((cov[STRICT]['gsm8k']['prompts'], cov[STRICT]['gsm8k']['broken']), (5, 1))
        self.assertEqual((cov[RULE]['mbpp']['duplicates'], cov[RULE]['gsm8k']['completed']), (2, 4))
        self.assertEqual(cov[STRICT]['pooled']['set_size'], 12)
        self.assertEqual(sum(c[n]['completed_flag_differs'] + c[n]['metrics_mismatch'] for c in cov.values()
                             for n in SETS), 0)
        self.assertEqual(report['max_new_tokens'], 512)

        pairing = report['pairing'][RULE]
        self.assertEqual(pairing['gsm8k'], dict(paired=4, x_only=1, y_only=1, both_completed=3))
        self.assertEqual(pairing['pooled'], dict(paired=10, x_only=1, y_only=1, both_completed=9))

        acc = report['accuracy']
        self.assertEqual((acc[STRICT]['gsm8k']['passed'], acc[STRICT]['gsm8k']['n']), (5, 5))
        self.assertEqual((acc[RULE]['gsm8k']['passed'], acc[RULE]['gsm8k']['n']), (4, 5))
        self.assertEqual((acc[STRICT]['mbpp']['passed'], acc[RULE]['mbpp']['passed']), (5, 0))
        self.assertEqual(acc[RULE]['pooled'], dict(n=11, passed=4, completed=10, accuracy=4 / 11))

    def test_paired_statistics(self):
        report, _ = self.evaluate()
        main = report['main'][RULE]
        mbpp = main['all']['mbpp']
        self.assertEqual((mbpp['n'], mbpp['both'], mbpp['x_only'], mbpp['y_only'], mbpp['neither']), (6, 0, 0, 5, 1))
        self.assertAlmostEqual(mbpp['mcnemar_p'], 0.0625)
        g = main['all']['gsm8k']
        self.assertEqual((g['n'], g['both'], g['y_only']), (4, 3, 1))  # index 4 (strict only) and 5 (rule only) drop out
        pooled = main['all']['pooled']
        self.assertEqual((pooled['n'], pooled['x_only'], pooled['y_only']), (10, 0, 6))
        self.assertAlmostEqual(pooled['diff'], -0.6)
        self.assertAlmostEqual(pooled['mcnemar_p'], 2 / 64)
        self.assertAlmostEqual(pooled['mde80'], 2.8 * (0.6 / 10) ** 0.5)
        # Both completed: rule gsm8k 2 has no stop token.
        self.assertEqual((main['both_completed']['gsm8k']['n'], main['both_completed']['pooled']['y_only']), (3, 5))
        self.assertEqual(report['noninferiority'][RULE]['all'], {'-1': False, '-2': False, '-3': False})
        disc = report['discordant'][RULE]
        self.assertEqual([(d['dataset'], d['index']) for d in disc], [('gsm8k', 2)] + [('mbpp', i) for i in range(5)])
        self.assertEqual((disc[0]['strict_status'], disc[0]['rule_status'], disc[0]['rule_completed'],
                          disc[0]['rule_admissions'], disc[0]['strict_tokens'], disc[0]['rule_tokens']),
                         ('correct', 'wrong', False, 1, 2, 3))

    def test_efficiency_pools_by_sums(self):
        report, _ = self.evaluate()
        eff = report['efficiency'][RULE]
        sg = [r for r in self.records['strict_g'] if r['index'] in (0, 1, 2, 3)]
        rg = [r for r in self.records['rule_g'] if r['index'] in (0, 1, 2, 3)]
        sm, rm = self.records['strict_m'], self.records['rule_m']
        tpr = lambda recs: sum(r['admission']['committed_tokens'] for r in recs) / sum(r['rounds'] for r in recs)  # noqa: E731
        self.assertAlmostEqual(eff['gsm8k']['tokens_per_round_ratio'], tpr(rg) / tpr(sg))
        pooled = tpr(rg + rm) / tpr(sg + sm)
        self.assertAlmostEqual(eff['pooled']['tokens_per_round_ratio'], pooled)
        mean_of_means = (eff['gsm8k']['tokens_per_round_ratio'] + eff['mbpp']['tokens_per_round_ratio']) / 2
        self.assertGreater(abs(pooled - mean_of_means), 0.1)
        self.assertAlmostEqual(eff['pooled']['rounds_ratio'], (2 * 4 + 4 * 6) / (5 * 4 + 5 * 6))
        out = lambda recs: sum(r['output_tokens'] for r in recs)  # noqa: E731
        self.assertAlmostEqual(eff['pooled']['length_ratio'], out(rg + rm) / out(sg + sm))
        low, high = eff['pooled']['tokens_per_round_ci']
        self.assertLessEqual(low, pooled + 1e-9)
        self.assertGreaterEqual(high, pooled - 1e-9)
        rule = eff['pooled']['rule']
        committed = sum(r['admission']['committed_tokens'] for r in rg + rm)
        self.assertEqual((rule['admissions'], rule['committed_tokens']), (4 + 18, committed))
        self.assertAlmostEqual(rule['admissions_per_100'], 100 * 22 / committed)
        self.assertAlmostEqual(rule['mean_omega'], (4 * 1.0 + 18 * 3.0) / 22)  # weighted by admissions
        kl = (0.01 * sum(r['admission']['committed_tokens'] for r in rg) + 0.02 * sum(r['admission']['committed_tokens'] for r in rm))
        self.assertAlmostEqual(rule['kl_eq_per_token'], kl / committed)  # weighted by committed tokens
        self.assertEqual(eff['pooled']['strict']['admissions'], 0)
        self.assertEqual(eff['pooled']['n'], 10)

    def test_consistency_with_earlier_run(self):
        rows = self.rows
        h = lambda i: turn_hash('gsm8k', rows, i)  # noqa: E731
        earlier_dir = self.root / 'earlier'
        earlier_dir.mkdir()
        records = [dict(mode='ar', input_hash=h(0), output_ids=[1]),
                   dict(mode='dflash', input_hash=h(0), output_ids=[good(rows, 'gsm8k', 0), STOP]),  # equal
                   dict(mode='dflash', input_hash=h(1), output_ids=[5, 5]),  # differs at token 0
                   dict(mode='dflash', input_hash=h(3), output_ids=[good(rows, 'gsm8k', 3)]),  # cut at cap 1: prefix equal
                   dict(mode='dflash', input_hash='not-in-full-set', output_ids=[1, 2])]
        (earlier_dir / 'gsm8k.json').write_text(json.dumps(dict(metadata=dict(settings=dict(max_new_tokens=1)),
                                                                records=records)))
        earlier = {STRICT: {name: G.load_earlier(earlier_dir, name) for name in SETS}}
        self.assertIsNone(earlier[STRICT]['mbpp'])
        report, _ = self.evaluate(earlier=earlier)
        cell = report['consistency'][STRICT]['gsm8k']
        self.assertEqual((cell['earlier_prompts'], cell['compared'], cell['matches'], cell['mismatch_count']), (4, 3, 2, 1))
        self.assertEqual(cell['mismatches'][0]['index'], 1)
        self.assertEqual(cell['mismatches'][0]['first_difference'], 0)
        self.assertEqual(report['consistency'][STRICT]['mbpp'], dict(available=False))
        md = G.render(report)
        self.assertIn('| strict | earlier | 2/3 (4) | no file |', md)

    def test_report_renders_and_repeats(self):
        a, _ = self.evaluate()
        b, _ = self.evaluate()
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        md = G.render(a)
        self.assertIn('2026-10-27 09:05 UTC / 2026-10-27 14:35 IST', md)
        for heading in ('## 1. Coverage', '## 2. Accuracy', '## 3. Main comparison', '## 4. Non-inferiority',
                        '## 5. Efficiency', '## 6. Consistency', '## 7. Discordant', '## How to read'):
            self.assertIn(heading, md)
        self.assertIn('| rule-a | all paired | 10 | -60.0 |', md)

    def test_partial_run_without_strict(self):
        loaded, missing = G.load_arms(self.run, [STRICT, RULE], SETS, allow_partial=True)
        del loaded[STRICT]
        report, _ = G.evaluate(loaded, STRICT, [RULE], SETS, decode, stub_graders([]), self.rows, now=NOW)
        self.assertEqual(report['compared_rules'], [])
        self.assertIn('## 2. Accuracy', G.render(report))


class Cli(unittest.TestCase):
    def test_missing_run_dir_is_a_clear_error(self):
        with self.assertRaises(SystemExit) as ctx:
            G.main(['--run-dir', '/nonexistent/vd-v1-fullset'])
        self.assertIn('does not exist', str(ctx.exception))

    def test_workers_capped_and_rules_checked(self):
        with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            G.main(['--workers', '9'])
        with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            G.main(['--rules', 'strict'])


if __name__ == '__main__':
    unittest.main()
