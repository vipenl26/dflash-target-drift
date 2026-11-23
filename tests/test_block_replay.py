"""Paired block replay on tiny CPU models: block placement, feature invariance, identity and perturbed adapters, arithmetic."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))
from peft import LoraConfig, get_peft_model

import levers
import block_replay as BR
from speculation import speculative
from test_levers import tiny_models, VOCAB, BLOCK

torch.manual_seed(23)


def lora_after_taps(target, seed=0, noise=0.0):
    """LoRA on the two layers after the drafter's taps (layers 4 and 5 of 6); B is zero unless `noise` > 0."""
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=['o_proj', 'down_proj'],
                     layers_to_transform=[4, 5], layers_pattern='layers')
    model = get_peft_model(target, cfg).eval()
    if noise:
        g = torch.Generator().manual_seed(seed)
        for name, p in model.named_parameters():
            if 'lora_B' in name:
                p.data = torch.randn(p.shape, generator=g) * noise
    model.requires_grad_(False)
    return model


class BlockReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.draft = tiny_models()
        cls.meta = levers.draft_meta(cls.draft)
        cls.eos = torch.tensor([VOCAB - 1])
        cls.prompt = torch.randint(0, VOCAB - 1, (1, 7))
        with torch.no_grad():
            cls.ids, cls.trace = speculative(cls.target, cls.draft, cls.prompt, 24, cls.eos)
        cls.n = cls.prompt.shape[1]

    def test_blocks_are_placed_like_forced_acceptance(self):
        blocks = BR.trajectory_blocks(self.target, self.draft, self.ids, self.n, self.meta, self.eos)
        rounds = levers.forced_acceptance(self.target, self.draft, self.ids, self.n, meta=self.meta, eos=self.eos)
        self.assertGreater(len(blocks), 1)
        self.assertEqual([b['start'] for b in blocks], [r['start'] for r in rounds])
        self.assertEqual([b['forced_accepted'] for b in blocks], [r['accepted'] for r in rounds])
        self.assertEqual([b['available'] for b in blocks], [r['available'] for r in rounds])
        self.assertTrue(all(len(b['drafts']) == BLOCK - 1 for b in blocks))

    def test_original_replay_reproduces_forced_acceptance(self):
        blocks = BR.trajectory_blocks(self.target, self.draft, self.ids, self.n, self.meta, self.eos)
        verified = BR.verify_blocks(self.target, self.ids, blocks, BLOCK)
        for b, v in zip(blocks, verified):
            self.assertEqual(len(v['argmax']), BLOCK)
            self.assertEqual(len(v['gap']), BLOCK - 1)
            self.assertTrue(all(g >= 0 for g in v['gap']))
            replay = BR.accepted_count(d == x for d, x in zip(b['drafts'][:b['available']], v['argmax']))
            self.assertEqual(replay, b['forced_accepted'])
            # a draft token equal to the argmax has zero gap; a rejected one has a positive gap
            for i in range(b['available']):
                if b['drafts'][i] == v['argmax'][i]:
                    self.assertEqual(v['gap'][i], 0.0)
                else:
                    self.assertGreater(v['gap'][i], 0.0)

    def test_identity_adapter_changes_no_decision_and_no_draft(self):
        blocks = BR.trajectory_blocks(self.target, self.draft, self.ids, self.n, self.meta, self.eos)
        orig = BR.verify_blocks(self.target, self.ids, blocks, BLOCK)
        model = lora_after_taps(self.target)
        try:
            same_blocks = BR.trajectory_blocks(model, self.draft, self.ids, self.n, self.meta, self.eos)
            self.assertEqual([b['drafts'] for b in same_blocks], [b['drafts'] for b in blocks])
            new = BR.verify_blocks(model, self.ids, blocks, BLOCK)
        finally:
            model.unload()
            if hasattr(self.target, 'peft_config'):
                del self.target.peft_config
        self.assertEqual([v['argmax'] for v in new], [v['argmax'] for v in orig])
        outcomes = [BR.block_outcome(b, o, v) for b, o, v in zip(blocks, orig, new)]
        summary = BR.aggregate([dict(prompt_id='p', group='g', outcomes=outcomes)])['all']
        self.assertEqual(summary['ratio'], 1.0)
        self.assertEqual(summary['blocks_gained'] + summary['blocks_lost'], 0)
        self.assertEqual(summary['hazard_orig'], summary['hazard_new'])
        self.assertEqual(summary['matches_kept']['rate'], 1.0)
        self.assertTrue(all(r['hit'] == 0 for r in summary['mismatch_recall_by_tier'].values()))

    def test_perturbed_adapter_keeps_drafts_and_respects_the_invariants(self):
        blocks = BR.trajectory_blocks(self.target, self.draft, self.ids, self.n, self.meta, self.eos)
        orig = BR.verify_blocks(self.target, self.ids, blocks, BLOCK)
        model = lora_after_taps(self.target, seed=5, noise=0.5)
        try:
            same_blocks = BR.trajectory_blocks(model, self.draft, self.ids, self.n, self.meta, self.eos)
            self.assertEqual([b['drafts'] for b in same_blocks], [b['drafts'] for b in blocks])  # taps are below the adapter
            new = BR.verify_blocks(model, self.ids, blocks, BLOCK)
        finally:
            model.unload()
            if hasattr(self.target, 'peft_config'):
                del self.target.peft_config
        self.assertNotEqual([v['argmax'] for v in new], [v['argmax'] for v in orig])
        outcomes = [BR.block_outcome(b, o, v) for b, o, v in zip(blocks, orig, new)]
        for o, b in zip(outcomes, blocks):
            self.assertLessEqual(o['acc_new'], b['available'])
            self.assertEqual(o['gained'] > 0, o['acc_new'] > o['acc_orig'])
            self.assertEqual(o['gain_tier'] is not None, o['gained'] > 0)
        s = BR.aggregate([dict(prompt_id='p', group='g', outcomes=outcomes)])['all']
        self.assertEqual(s['blocks'], len(blocks))
        self.assertEqual(sum(s['gained_by_tier'].values()), s['blocks_gained'])
        self.assertLessEqual(s['blocks_gained'] + s['blocks_lost'], s['blocks'])
        self.assertAlmostEqual(s['ratio'], s['tokens_per_round_new'] / s['tokens_per_round_orig'])
        self.assertLessEqual(s['ratio_ci'][0], s['ratio_ci'][1])
        for r in s['mismatch_recall_by_tier'].values():
            self.assertLessEqual(r['hit'], r['total'])
        self.assertLessEqual(s['matches_kept']['kept'], s['matches_kept']['total'])

    def test_arithmetic_on_synthetic_blocks(self):
        pad = [0] * (BLOCK - 1 - 5)
        b1 = dict(available=5, drafts=[1, 2, 3, 4, 5] + pad)
        o1 = dict(argmax=[1, 2, 9, 4, 5] + [0] * (BLOCK - 5), gap=[0, 0, 0.7, 0, 0] + pad)
        n1 = dict(argmax=[1, 2, 3, 4, 8] + [0] * (BLOCK - 5))
        b2 = dict(available=5, drafts=[1, 2, 3, 4, 5] + pad)
        o2 = dict(argmax=[1, 2, 3, 9, 5] + [0] * (BLOCK - 5), gap=[0, 0, 0, 3.0, 0] + pad)
        n2 = dict(argmax=[1, 8, 3, 9, 5] + [0] * (BLOCK - 5))
        x1, x2 = BR.block_outcome(b1, o1, n1), BR.block_outcome(b2, o2, n2)
        self.assertEqual((x1['acc_orig'], x1['acc_new'], x1['gained'], x1['lost'], x1['gain_tier']), (2, 4, 2, 0, '<=1'))
        self.assertEqual((x2['acc_orig'], x2['acc_new'], x2['gained'], x2['lost'], x2['gain_tier']), (3, 1, 0, 2, None))
        s = BR.aggregate([dict(prompt_id='p', group='math', outcomes=[x1, x2])])
        self.assertEqual(set(s), {'math', 'all'})
        m = s['all']
        self.assertEqual((m['blocks'], m['positions'], m['tokens_gained'], m['tokens_lost']), (2, 10, 2, 2))
        self.assertEqual((m['blocks_gained'], m['blocks_lost']), (1, 1))
        self.assertAlmostEqual(m['ratio'], 1.0)
        self.assertAlmostEqual(m['hazard_orig'], 2 / 7)
        self.assertAlmostEqual(m['hazard_new'], 2 / 7)
        self.assertEqual(m['gained_by_tier'], {'<=0.5': 0, '<=1': 1, '<=2': 0, '<=4': 0, '>4': 0})
        self.assertEqual(m['mismatch_recall_by_tier']['<=1'], dict(hit=1, total=1, rate=1.0))
        self.assertEqual(m['mismatch_recall_by_tier']['<=4'], dict(hit=0, total=1, rate=0.0))
        self.assertEqual(m['matches_kept'], dict(kept=6, total=8, rate=0.75))
        self.assertAlmostEqual(BR.implied_tau(0.15), 6.17, places=2)
        self.assertEqual(BR.implied_tau(0.0), 16.0)

    def test_summary_table_lists_each_output(self):
        pad = [0] * (BLOCK - 1 - 3)
        b = dict(available=3, drafts=[1, 2, 3] + pad)
        o = dict(argmax=[1, 9, 3] + [0] * (BLOCK - 3), gap=[0, 0.3, 0] + pad)
        n = dict(argmax=[1, 2, 3] + [0] * (BLOCK - 3))
        rec = dict(prompt_id='p', group='code', outcomes=[BR.block_outcome(b, o, n)])
        import json, tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x--cache.json'
            path.write_text(json.dumps(dict(adapter_name='x', cache_name='cache', summary=BR.aggregate([rec]))))
            table = BR.summarize([str(path)])
        self.assertIn('| x | cache | all |', table)
        self.assertIn('| x | cache | code |', table)
        self.assertIn('1 (1 / 0 / 0 / 0)', table)

    def test_limit_per_group_keeps_the_first_prompts_of_each_group(self):
        prompts = [dict(prompt_id=i, group=g) for i, g in enumerate('aabbbac')]
        kept = BR.limit_per_group(prompts, 2)
        self.assertEqual([p['prompt_id'] for p in kept], [0, 1, 2, 3, 6])
        self.assertEqual(BR.limit_per_group(prompts, 10), prompts)


if __name__ == '__main__':
    unittest.main()
