"""drafter-rollouts-v1: --labels {text,target-argmax} of train_drafter.py (CPU, tiny fake models)."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import levers
import train_drafter as TD
from test_levers import tiny_models, VOCAB, BLOCK

torch.manual_seed(53)
IGNORE = -100


class FakeHead(torch.nn.Module):
    """lm_head stand-in: logits[v] = -(v - hidden[1]) ** 2, so the top-1 is round(hidden[1])."""

    def __init__(self, vocab):
        super().__init__()
        self.register_buffer('v', torch.arange(vocab, dtype=torch.float32))

    def forward(self, h):
        return -(self.v - h[..., 1:2]) ** 2


class SelectLabels(unittest.TestCase):
    def test_text_mode_returns_the_old_labels_unchanged(self):
        labels = torch.tensor([[5, 6, IGNORE], [7, IGNORE, IGNORE]])
        top1 = torch.tensor([[1, 2, 3], [4, 5, 6]])
        out = TD.select_labels(labels, top1, 'text')
        self.assertIs(out, labels)
        self.assertTrue(torch.equal(out, torch.tensor([[5, 6, IGNORE], [7, IGNORE, IGNORE]])))
        # text mode does not need target ids at all
        self.assertIs(TD.select_labels(labels, None, 'text'), labels)

    def test_target_argmax_replaces_only_valid_labels(self):
        labels = torch.tensor([[5, 6, IGNORE], [7, IGNORE, IGNORE], [IGNORE, IGNORE, IGNORE]])
        top1 = torch.tensor([[1, 6, 3], [4, 5, 6], [8, 9, 10]])
        out = TD.select_labels(labels, top1, 'target-argmax')
        self.assertTrue(torch.equal(out, torch.tensor([[1, 6, IGNORE], [4, IGNORE, IGNORE], [IGNORE, IGNORE, IGNORE]])))
        self.assertEqual(out.dtype, labels.dtype)
        self.assertTrue(torch.equal(labels, torch.tensor([[5, 6, IGNORE], [7, IGNORE, IGNORE], [IGNORE, IGNORE, IGNORE]])))

    def test_bad_mode_and_bad_shape_raise(self):
        labels = torch.tensor([[5, 6]])
        with self.assertRaises(ValueError):
            TD.select_labels(labels, labels, 'greedy')
        with self.assertRaises(ValueError):
            TD.select_labels(labels, torch.tensor([[1, 2, 3]]), 'target-argmax')

    def test_mismatch_counts_by_hand(self):
        labels = torch.tensor([[5, 6, IGNORE], [7, 8, 9]])
        top1 = torch.tensor([[5, 0, 0], [1, 8, 2]])
        miss, count = TD.label_mismatch(labels, top1)
        self.assertEqual((miss, count), (3, 5))  # (0,1), (1,0), (1,2); the padded row (0,2) is not counted
        self.assertEqual(TD.label_mismatch(labels, labels.clamp_min(0)), (0, 5))
        self.assertEqual(TD.label_mismatch(torch.full((2, 3), IGNORE), top1), (0, 0))


class TargetArgmaxPositions(unittest.TestCase):
    def test_fake_head_rows_and_end_clamp(self):
        # hidden[t, 1] = 10 + t, so the top-1 at position t is token 10 + t.
        length, width = 12, 3
        hidden = torch.zeros(1, length, 2)
        hidden[0, :, 1] = 10 + torch.arange(length, dtype=torch.float32)
        top1 = TD.target_block_argmax(hidden, FakeHead(40), [2, 7, 10], width)
        self.assertEqual(top1.dtype, torch.long)
        # Row (b, j) is position starts[b] + j; rows past the end repeat the last position (11).
        self.assertEqual(top1.tolist(), [[12, 13, 14], [17, 18, 19], [20, 21, 21]])
        ids = torch.arange(100, 100 + length)[None]
        labels = levers.block_labels(ids, [2, 7, 10], width + 1)
        self.assertEqual(labels.tolist(), [[103, 104, 105], [108, 109, 110], [111, IGNORE, IGNORE]])
        out = TD.select_labels(labels, top1, 'target-argmax')
        self.assertEqual(out.tolist(), [[12, 13, 14], [17, 18, 19], [20, IGNORE, IGNORE]])

    def test_tiny_target_matches_the_full_forward_argmax(self):
        target, _ = tiny_models()
        ids = torch.randint(0, VOCAB - 1, (1, 28))
        starts = levers.block_starts(9, ids.shape[1], BLOCK, 1)
        self.assertGreater(starts[-1] + BLOCK - 1, ids.shape[1] - 1)  # the last block runs past the end
        with torch.no_grad():
            out = target.model(ids, use_cache=False, output_hidden_states=True)
            top1 = TD.target_block_argmax(out.last_hidden_state, target.lm_head, starts, BLOCK - 1)
            tlogp = TD.target_block_logp(out.last_hidden_state, target.lm_head, starts, BLOCK - 1)
            full = target(ids).logits[0].argmax(-1)
        self.assertTrue(torch.equal(top1, tlogp.argmax(-1)))
        text = levers.block_labels(ids, starts, BLOCK)
        labels = TD.select_labels(text, top1, 'target-argmax')
        padded = 0
        for b, s in enumerate(starts):
            for j in range(BLOCK - 1):
                if text[b, j] == IGNORE:
                    padded += 1
                    self.assertEqual(int(labels[b, j]), IGNORE)
                    continue
                # Row (b, j): text label ids[s + j + 1]; new label = target top-1 after position s + j.
                self.assertEqual(int(text[b, j]), int(ids[0, s + j + 1]))
                self.assertEqual(int(labels[b, j]), int(full[s + j]))
        self.assertGreater(padded, 0)
        miss, count = TD.label_mismatch(text, top1)
        self.assertEqual(count, int(text.ne(IGNORE).sum()))
        self.assertGreater(miss, 0)  # random text is not target greedy

    def test_greedy_text_has_zero_mismatch(self):
        target, _ = tiny_models()
        ids = torch.randint(0, VOCAB - 1, (1, 6))
        with torch.no_grad():
            for _ in range(24):
                nxt = target(ids).logits[0, -1].argmax()
                ids = torch.cat([ids, nxt.view(1, 1)], dim=1)
            starts = levers.block_starts(6, ids.shape[1], BLOCK, 0)
            out = target.model(ids, use_cache=False, output_hidden_states=True)
            top1 = TD.target_block_argmax(out.last_hidden_state, target.lm_head, starts, BLOCK - 1)
        text = levers.block_labels(ids, starts, BLOCK)
        miss, count = TD.label_mismatch(text, top1)
        self.assertGreater(count, 0)
        self.assertEqual(miss, 0)
        self.assertTrue(torch.equal(TD.select_labels(text, top1, 'target-argmax'), text))


class LossesWithTargetLabels(unittest.TestCase):
    def setUp(self):
        self.target, self.draft = tiny_models()
        self.draft.requires_grad_(True)
        self.meta = levers.draft_meta(self.draft)
        self.ids = torch.randint(0, VOCAB - 1, (1, 40))
        self.starts = levers.block_starts(8, self.ids.shape[1], self.meta['block'], 2)
        width = self.meta['block'] - 1
        with torch.no_grad():
            out = self.target.model(self.ids, use_cache=False, output_hidden_states=True)
            self.feats = levers.features_from_hidden(out.hidden_states, self.meta['taps'])
            self.tlogp = TD.target_block_logp(out.last_hidden_state, self.target.lm_head, self.starts, width)
            self.top1 = TD.target_block_argmax(out.last_hidden_state, self.target.lm_head, self.starts, width)
        text = levers.block_labels(self.ids, self.starts, self.meta['block'])
        self.labels = TD.select_labels(text, self.top1, 'target-argmax')

    def logits(self):
        return levers.draft_blocks(self.draft, self.target.lm_head, self.target.model.embed_tokens, self.feats,
                                   self.ids, self.starts, self.meta['block'], self.meta['mask'])

    def check_grad(self, loss):
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [q.grad for q in self.draft.parameters() if q.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_decay_support(self):
        loss, _, valid = levers.decayed_block_loss(self.logits(), self.labels, 0.9)
        self.check_grad(loss)
        self.assertTrue(torch.equal(valid.bool(), self.labels.ne(IGNORE)))

    def test_auf_support(self):
        loss, _, _ = TD.auf_block_loss(self.logits(), self.labels)
        self.check_grad(loss)

    def test_relaxed_cut_label_gap_is_zero(self):
        # The label is the top-1 of the same log-probabilities, so its gap is 0.
        valid = self.labels.ne(IGNORE)
        lab = self.labels.clamp_min(0)
        gap = self.tlogp.max(-1).values - self.tlogp.gather(-1, lab[..., None])[..., 0]
        self.assertTrue(torch.all(gap[valid] == 0))
        loss, _, _, info = TD.relaxed_auf_block_loss(self.logits(), self.labels, self.tlogp, 1e9, 2, 0, 1.0)
        self.check_grad(loss)
        self.assertFalse((info['keep'] & ~valid).any())


class Cli(unittest.TestCase):
    def run_main(self, *args):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sys, 'argv', ['train_drafter.py', '--config', str(ROOT / 'configs' / 'co-align-v1.json'),
                                                *args]), \
                mock.patch.object(TD.common, 'ROOT', Path(tmp)), mock.patch.object(TD.common, 'MODELS', Path(tmp)), \
                mock.patch.object(TD.levers, 'apply_memory_cap', side_effect=RuntimeError('model load reached')):
            TD.main()

    def test_default_and_values_are_accepted(self):
        for extra in ([], ['--labels', 'text'], ['--labels', 'target-argmax'], ['--labels', 'target-argmax', '--smoke'],
                      ['--labels', 'target-argmax', '--support', 'auf', '--auf-cut', 'relaxed'],
                      ['--labels', 'target-argmax', '--support', 'decay']):
            with self.subTest(extra=extra), self.assertRaisesRegex(RuntimeError, 'model load reached'):
                self.run_main(*extra)

    def test_unknown_value_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.run_main('--labels', 'greedy')

    def test_default_is_text(self):
        parser = TD.build_parser()
        self.assertEqual(parser.parse_args([]).labels, 'text')
        self.assertEqual(parser.parse_args(['--labels', 'target-argmax', '--smoke']).labels, 'target-argmax')
        self.assertEqual(TD.LABEL_MODES, ('text', 'target-argmax'))


if __name__ == '__main__':
    unittest.main()
