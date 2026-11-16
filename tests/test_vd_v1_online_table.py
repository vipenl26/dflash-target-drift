"""vd-v1 online table: token-weighted pooling, admission-weighted omega, gain per unit, D0 cells, on a synthetic layout (CPU, no torch)."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import common
import vd_v1_online_table as T

DATASETS = ['alpha', 'beta']
RULES = ['rule-a', 'rule-b']


def record(mode, acceptance, admission=None):
    rec = dict(mode=mode, output_tokens=sum(acceptance), acceptance_lengths=acceptance)
    if admission is not None:
        rec['admission'] = admission
        rec['admissions'] = []
    return rec


def summary(rounds, committed, admissions, mean_omega, kl_total, strict_first=None):
    """Mirror of admission.admission_summary for hand-chosen totals."""
    return dict(rounds=rounds, output_tokens=committed, committed_tokens=committed, tokens_per_round=committed / rounds,
                strict_tokens_first_mismatch=(strict_first if strict_first is not None else committed) / rounds,
                admissions=admissions, admissions_per_100=100.0 * admissions / committed,
                mean_omega=mean_omega, kl_eq_per_token=kl_total / committed)


def run_file(path, records):
    common.write_json(path, dict(metadata=dict(), summary=dict(), records=records))


# Strict baseline: acceptance lengths per prompt. alpha: 20 tokens / 5 rounds; beta: 15 tokens / 6 rounds.
STRICT = dict(alpha=[[4, 4, 2], [5, 5]], beta=[[2, 2, 2], [3, 3, 3]])
# rule-a: (acceptance lengths, admission summary) per prompt. Admission summaries carry the hand-chosen sums.
RULE_A = dict(alpha=[([6, 5], summary(2, 11, 1, 2.0, 0.11, strict_first=9)),
                     ([5, 5], summary(2, 10, 0, None, 0.0))],
              beta=[([4, 4], summary(2, 8, 2, 1.5, 0.16, strict_first=5)),
                    ([4, 4], summary(2, 8, 2, 3.0, 0.08, strict_first=4))])
# rule-b: no admissions anywhere; same rounds as strict.
RULE_B = dict(alpha=[([4, 4, 2], summary(3, 10, 0, None, 0.0)), ([5, 5], summary(2, 10, 0, None, 0.0))],
              beta=[([2, 2, 2], summary(3, 6, 0, None, 0.0)), ([3, 3, 3], summary(3, 9, 0, None, 0.0))])


def compare_entry(prompts, b_tokens, b_rounds, a_tokens, a_rounds, b_out, a_out, spread=0.05):
    ratio = (a_tokens / a_rounds) / (b_tokens / b_rounds)
    rr, lr = a_rounds / b_rounds, a_out / b_out
    return dict(prompts=prompts, baseline_tokens_per_round=b_tokens / b_rounds, adapted_tokens_per_round=a_tokens / a_rounds,
                ratio=ratio, ci95=[ratio - spread, ratio + spread], baseline_rounds=b_rounds, adapted_rounds=a_rounds,
                rounds_ratio=rr, rounds_ci95=[rr - spread, rr + spread], baseline_output_tokens=b_out, adapted_output_tokens=a_out,
                length_ratio=lr, length_ci95=[lr - spread, lr + spread])


def build_layout(root):
    results = root / 'results'
    for name in DATASETS:
        run_file(results / 'dflash-baseline-praj' / f'{name}.json',
                 [r for acc in STRICT[name] for r in (record('ar', [1] * sum(acc)), record('dflash', acc))])
    for rule, spec in (('rule-a', RULE_A), ('rule-b', RULE_B)):
        per_dataset, pooled = {}, [0] * 6
        for name in DATASETS:
            run_file(results / f'dflash-vd-v1-{rule}' / f'{name}.json',
                     [r for acc, adm in spec[name] for r in (record('ar', [1] * sum(acc)), record('dflash', acc, adm))])
            b_tokens, b_rounds = sum(map(sum, STRICT[name])), sum(map(len, STRICT[name]))
            a_tokens, a_rounds = sum(sum(acc) for acc, _ in spec[name]), sum(len(acc) for acc, _ in spec[name])
            per_dataset[name] = compare_entry(2, b_tokens, b_rounds, a_tokens, a_rounds, b_tokens, a_tokens)
            pooled = [x + y for x, y in zip(pooled, (b_tokens, b_rounds, a_tokens, a_rounds, b_tokens, a_tokens))]
        common.write_json(results / 'vd-v1' / f'compare-{rule}-vs-strict.json',
                          dict(baseline='b', adapted='a', per_dataset=per_dataset, pooled=compare_entry(4, *pooled)))
    groups = dict(alpha=dict(ratio=1.2, admissions_per_100=3.0), beta=dict(ratio=1.3, admissions_per_100=6.0),
                  all=dict(ratio=1.25, admissions_per_100=4.0))
    common.write_json(results / 'vd-v1' / 'd0-omega.json',
                      dict(caches={'cache-dflash-32': dict(rules={'rule-a': dict(groups=groups), 'strict': dict(groups={})})}))
    return results


class OnlineTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.results = build_layout(cls.root)
        cls.out = cls.root / 'out'
        cls.result = T.main(['--results-root', str(cls.results), '--output-dir', str(cls.out), '--rules', *RULES,
                             '--datasets', *DATASETS])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_exist_and_json_mirrors_result(self):
        self.assertTrue((self.out / 'online-d0.md').exists())
        self.assertTrue((self.out / 'online-d0.json').exists())
        on_disk = json.loads((self.out / 'online-d0.json').read_text())
        self.assertEqual(list(on_disk['rules']), RULES)
        self.assertEqual(on_disk['summary']['pooled']['rule-a'], self.result['rules']['rule-a']['pooled'])
        self.assertEqual(list(on_disk['summary']['rounds_ratio']), DATASETS + ['pooled'])

    def test_per_dataset_admission_numbers(self):
        a = self.result['rules']['rule-a']['per_dataset']
        self.assertEqual((a['alpha']['committed_tokens'], a['alpha']['admissions'], a['alpha']['rounds']), (21, 1, 4))
        self.assertAlmostEqual(a['alpha']['admissions_per_100'], 100.0 / 21)
        self.assertAlmostEqual(a['alpha']['mean_omega'], 2.0)
        self.assertAlmostEqual(a['alpha']['kl_eq_per_token'], 0.11 / 21)
        self.assertAlmostEqual(a['alpha']['strict_first_mismatch_tokens_per_round'], (9 + 10) / 4)
        self.assertEqual((a['beta']['committed_tokens'], a['beta']['admissions']), (16, 4))
        self.assertAlmostEqual(a['beta']['admissions_per_100'], 25.0)
        self.assertAlmostEqual(a['beta']['mean_omega'], (2 * 1.5 + 2 * 3.0) / 4)
        self.assertAlmostEqual(a['beta']['kl_eq_per_token'], 0.24 / 16)
        # Ratios come from the compare file; strict counts from the baseline records.
        self.assertAlmostEqual(a['alpha']['strict_tokens_per_round'], 4.0)
        self.assertAlmostEqual(a['alpha']['rule_tokens_per_round'], 21 / 4)
        self.assertAlmostEqual(a['alpha']['ratio'], (21 / 4) / 4.0)
        self.assertEqual((a['alpha']['strict_rounds'], a['alpha']['strict_committed_tokens']), (5, 20))
        self.assertAlmostEqual(a['alpha']['rounds_ratio'], 4 / 5)
        self.assertAlmostEqual(a['beta']['rounds_ratio'], 4 / 6)

    def test_pooled_is_token_weighted_not_mean_of_means(self):
        pooled = self.result['rules']['rule-a']['pooled']
        self.assertEqual((pooled['committed_tokens'], pooled['admissions'], pooled['rounds'], pooled['strict_rounds']), (37, 5, 8, 11))
        self.assertAlmostEqual(pooled['admissions_per_100'], 500.0 / 37)
        self.assertAlmostEqual(pooled['mean_omega'], (2.0 + 9.0) / 5)  # admission-weighted; the mean of means is 2.125
        self.assertNotAlmostEqual(pooled['mean_omega'], (2.0 + 2.25) / 2)
        self.assertAlmostEqual(pooled['kl_eq_per_token'], 0.35 / 37)
        self.assertAlmostEqual(pooled['strict_tokens_per_round'], 35 / 11)
        self.assertAlmostEqual(pooled['rule_tokens_per_round'], 37 / 8)
        self.assertAlmostEqual(pooled['ratio'], (37 / 8) / (35 / 11))
        self.assertAlmostEqual(pooled['rounds_ratio'], 8 / 11)
        self.assertEqual(pooled['prompts'], 4)

    def test_gain_per_unit_of_budget(self):
        a = self.result['rules']['rule-a']
        self.assertAlmostEqual(a['per_dataset']['alpha']['gain_per_unit'], (1.3125 - 1) / (100.0 / 21))
        self.assertAlmostEqual(a['per_dataset']['beta']['gain_per_unit'], 0.6 / 25.0)
        self.assertAlmostEqual(a['pooled']['gain_per_unit'], (a['pooled']['ratio'] - 1) / (500.0 / 37))
        b = self.result['rules']['rule-b']['pooled']
        self.assertEqual((b['admissions'], b['admissions_per_100'], b['mean_omega'], b['gain_per_unit']), (0, 0.0, None, None))
        self.assertAlmostEqual(b['ratio'], 1.0)

    def test_d0_prediction_cells(self):
        a = self.result['rules']['rule-a']
        self.assertEqual((a['per_dataset']['alpha']['d0_ratio'], a['per_dataset']['beta']['d0_admissions_per_100']), (1.2, 6.0))
        self.assertEqual((a['pooled']['d0_ratio'], a['pooled']['d0_admissions_per_100']), (1.25, 4.0))
        self.assertAlmostEqual(a['pooled']['d0_gain_per_unit'], 0.25 / 4.0)
        b = self.result['rules']['rule-b']['pooled']
        self.assertIsNone(b['d0_ratio'])
        self.assertEqual(self.result['d0']['rules_missing'], ['rule-b'])
        text = (self.out / 'online-d0.md').read_text()
        self.assertIn('D0 prediction not available for: `rule-b`', text)
        self.assertIn('## Rule `rule-a`', text)
        self.assertIn('| **pooled** | 4 |', text)
        self.assertIn('## Rounds ratio by dataset', text)

    def test_missing_inputs_and_stale_compare_file(self):
        args = ['--results-root', str(self.results), '--output-dir', str(self.root / 'out2'), '--datasets', *DATASETS]
        with self.assertRaises(FileNotFoundError):
            T.main(args + ['--rules', 'rule-a', 'rule-c'])
        partial = T.main(args + ['--rules', 'rule-a', 'rule-c', '--allow-missing'])
        self.assertEqual((list(partial['rules']), list(partial['skipped'])), (['rule-a'], ['rule-c']))
        path = self.results / 'vd-v1' / 'compare-rule-b-vs-strict.json'
        cmp = json.loads(path.read_text())
        cmp['per_dataset']['alpha']['baseline_rounds'] += 1
        path.write_text(json.dumps(cmp))
        try:
            with self.assertRaises(ValueError):
                T.main(args + ['--rules', 'rule-b'])
        finally:
            cmp['per_dataset']['alpha']['baseline_rounds'] -= 1
            path.write_text(json.dumps(cmp))


if __name__ == '__main__':
    unittest.main()
