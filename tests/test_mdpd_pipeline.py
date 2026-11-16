"""Test selection checks and conservative GPU admission without loading a model."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mdpd_checks import check_answer, code_prompt, code_source, math_answer
from run_mdpd_overnight import gpu_is_free
from mdpd_training import MDPD
import common


class PipelineContracts(unittest.TestCase):
    def test_waits_for_compute_process_even_when_gpu_utilization_is_zero(self):
        snapshot = dict(compute_processes=['123, python, 4134'], utilization_percent=0, used_mib=4300)
        self.assertFalse(gpu_is_free(snapshot))
        snapshot.update(compute_processes=[], used_mib=200)
        self.assertTrue(gpu_is_free(snapshot))
        snapshot['utilization_percent'] = 10
        self.assertFalse(gpu_is_free(snapshot))

    def test_incomplete_answer_never_passes_even_if_it_contains_correct_number(self):
        row = dict(domain='math', answer='Steps.\n#### 42')
        self.assertFalse(check_answer(row, r'\boxed{42}', False)['passed'])
        self.assertTrue(check_answer(row, r'\boxed{42}', True)['passed'])
        self.assertFalse(check_answer(row, r'\boxed{41}', True)['passed'])

    def test_math_parser_requires_explicit_final_answer_and_rejects_nonfinite_values(self):
        self.assertIsNone(math_answer('We used 42 in the calculation.'))
        self.assertIsNone(math_answer(r'\boxed{NaN}'))
        self.assertEqual(math_answer(r'\boxed{1,200}'), 1200)
        self.assertEqual(math_answer(r'\boxed{3} then \boxed{4}'), 4)

    def test_code_extraction_does_not_execute_prose(self):
        self.assertEqual(code_source('Explanation.\n```python\ndef f():\n    return 1\n```'),
                         'def f():\n    return 1\n')

    def test_code_prompt_supplies_interface_without_solution(self):
        prompt = code_prompt(dict(prompt='Count digits.',
                                  code='def number_ctr(text):\n    return sum(c.isdigit() for c in text)\n'))
        self.assertIn('def number_ctr(text):', prompt)
        self.assertNotIn('isdigit', prompt)
        self.assertNotIn('return sum', prompt)

    def test_general_language_edits_need_a_judge(self):
        self.assertFalse(check_answer(dict(domain='general'), 'An answer.', True)['passed'])

    def test_bootstrap_preserves_partitions_and_refuses_trained_parent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, models = root/'data', root/'models'
            old = data/'parent'; old.mkdir(parents=True)
            (root/'artifacts').mkdir()
            (models/'target-drift/parent').mkdir(parents=True)
            cfg = dict(run_name='parent', seed=17, margin=.1)
            (models/'target-drift/parent/run-config.json').write_text(json.dumps(dict(config=cfg)))
            prompts = [dict(id='math:train:1', domain='math', partition='train', source_split='train'),
                       dict(id='math:train:2', domain='math', partition='validation', source_split='train')]
            (old/'prompts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in prompts))
            (old/'anchors.jsonl').write_text(json.dumps(dict(prompt_id='math:train:1', input_ids=[1, 2]))+'\n')
            (old/'manifest.json').write_text(json.dumps(dict(validation_prompt_ids=['math:train:2'])))
            status_path = root/'artifacts/parent-training-status.json'
            status = dict(step=0, stop_reason='insufficient-checked-blocks', counters=dict(rollout_output_tokens=5))
            status_path.write_text(json.dumps(status))
            trainer = MDPD.__new__(MDPD)
            trainer.cfg = dict(cfg, run_name='child', bootstrap_from_run='parent')
            trainer.data = data/'child'; trainer.data.mkdir()
            trainer.rows, trainer.anchors, trainer.counters = {}, {}, defaultdict(int)
            with patch.object(common, 'ROOT', root), patch.object(common, 'DATA', data), patch.object(common, 'MODELS', models):
                trainer.prepare()
                self.assertEqual(trainer.groups['validation']['math'][0]['id'], 'math:train:2')
                self.assertEqual(trainer.groups['train']['math'][0]['id'], 'math:train:1')
                self.assertEqual(trainer.counters['rollout_output_tokens'], 5)
                self.assertEqual(trainer.anchors, {'math:train:1': [1, 2]})
                status['step'] = 1; status_path.write_text(json.dumps(status))
                with self.assertRaisesRegex(RuntimeError, 'before fitting'):
                    trainer.prepare()


if __name__ == '__main__':
    unittest.main()
