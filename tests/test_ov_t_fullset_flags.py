"""Overnight 2026-10-29 options of the full-set generator: arm labels, rule field, identity mapping, flag checks (CPU)."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
import vd_v1_fullset as F
from test_levers import tiny_models, VOCAB, BLOCK
from test_vd_v1_fullset import cpu_generate, read_records, without_seconds, MAX_NEW, STOP


class LabelledArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(31)
        cls.target, cls.draft = tiny_models()
        cls.generate = staticmethod(cpu_generate())
        g = torch.Generator().manual_seed(5)
        cls.prompts = []
        for i in range(4):
            ids = torch.randint(0, VOCAB - 2, (1, 5 + i % 3), generator=g)
            cls.prompts.append(dict(dataset='seta', index=i, input_ids=ids, input_hash=F.input_hash(ids),
                                    input_tokens=ids.shape[1]))
        cls.tmp = Path(tempfile.mkdtemp(prefix='ov-fullset-'))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_loop(self, out, arms, rules=None):
        return F.run_loop(self.target, self.draft, self.prompts, arms, out, max_new_tokens=MAX_NEW, stop_token_ids=STOP,
                          block_size=BLOCK, generate=self.generate, log=lambda m: None, rules=rules)

    def test_labels_write_label_folders_with_rule_field(self):
        plain = self.tmp / 'plain'
        self.run_loop(plain, {'strict': A.AdmissionConfig.strict()})
        labelled = self.tmp / 'labelled'
        self.run_loop(labelled, {'T9-test': A.AdmissionConfig.strict()}, rules={'T9-test': 'strict'})
        recs = read_records(labelled)
        self.assertEqual({k[0] for k in recs}, {'T9-test'})
        for (arm, name, index), rec in recs.items():
            self.assertEqual(rec['rule'], 'strict')
            self.assertEqual(list(rec)[:len(F.RECORD_KEYS)], list(F.RECORD_KEYS))
            ref = read_records(plain)[('strict', name, index)]
            self.assertEqual(rec['output_ids'], ref['output_ids'])
            self.assertEqual(rec['acceptance_lengths'], ref['acceptance_lengths'])
        # Without labels the records have no rule field (default unchanged).
        self.assertTrue(all('rule' not in r for r in read_records(plain).values()))
        # The identity check maps the label folder to the rule folder of the reference directory.
        res = F.identity_check(labelled, plain, ['T9-test'], self.prompts, reference_arms={'T9-test': 'strict'})
        self.assertEqual((res['compared'], res['equal'], res['missing'], res['mismatches']), (4, 4, [], []))
        # Resume with labels: nothing is generated again.
        written = self.run_loop(labelled, {'T9-test': A.AdmissionConfig.strict()}, rules={'T9-test': 'strict'})
        self.assertEqual(sum(written.values()), 0)

    def test_parse_args_new_flags(self):
        a = F.parse_args([])
        self.assertEqual((a.target_adapter, a.target_checkpoint, a.drafter_checkpoint, a.arm_labels),
                         (None, None, None, None))
        with self.assertRaises(SystemExit):
            F.parse_args(['--arms', 'strict', 'delta-4-k1-m2-ledger', '--arm-labels', 'only-one'])
        with self.assertRaises(SystemExit):
            F.parse_args(['--arms', 'strict', '--arm-labels', 'a/b'])
        with self.assertRaises(SystemExit):
            F.parse_args(['--target-adapter', str(self.tmp / 'no-such-adapter')])
        with self.assertRaises(SystemExit):
            F.parse_args(['--drafter-checkpoint', str(self.tmp / 'no-such-drafter')])
        d = self.tmp / 'fake-adapter'
        d.mkdir(exist_ok=True)
        (d / 'adapter_model.safetensors').write_bytes(b'x')
        c = self.tmp / 'fake-ckpt'
        c.mkdir(exist_ok=True)
        (c / 'config.json').write_text('{}')
        with self.assertRaises(SystemExit):
            F.parse_args(['--target-adapter', str(d), '--target-checkpoint', str(c)])
        a = F.parse_args(['--arms', 'strict', 'delta-4-k1-m2-ledger', '--arm-labels', 'x-strict', 'x-delta4',
                          '--target-adapter', str(d)])
        self.assertEqual(a.arm_labels, ['x-strict', 'x-delta4'])
        tgt, drf = F.model_overrides(a)
        self.assertEqual(tgt['kind'], 'lora-adapter')
        self.assertIn('adapter_model.safetensors', tgt['sha256'])
        self.assertIsNone(drf)

    def test_manifest_keys_stay_compatible(self):
        # A manifest written before the new keys existed still matches a default run's manifest.
        path = self.tmp / 'm' / 'manifest.json'
        m = dict(settings=dict(max_new_tokens=MAX_NEW), arms={'strict': A.AdmissionConfig.strict().to_dict()},
                 datasets={}, models={}, vendor_revision='v', versions={}, gpu='cpu')
        F.ensure_manifest(path, m)
        F.ensure_manifest(path, dict(m))
        with self.assertRaises(F.ManifestMismatch):
            F.ensure_manifest(path, dict(m, target_override=dict(kind='lora-adapter')))


if __name__ == '__main__':
    unittest.main()
