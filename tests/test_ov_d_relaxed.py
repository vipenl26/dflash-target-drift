"""Overnight 2026-10-29, Q3 (agent C): relaxed AUF cut and set loss of train_drafter.py (CPU)."""
from pathlib import Path
import math
import random
import sys
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
import levers
import train_drafter as TD
import ov_d_summary as S
import ov_d_tools as TOOLS
from test_levers import tiny_models, VOCAB, BLOCK, MASK

torch.manual_seed(31)


def walk_reference(match, gap, n, max_gap, max_admit, k_min):
    """admission.walk_block (no judge, no ledger) on the first n positions: (support size, admitted positions)."""
    cfg = A.AdmissionConfig(enabled=True, max_gap=max_gap, per_block=max_admit, k_min=k_min, theta=0.0)
    w = A.walk_block(list(match[:n]), list(gap[:n]), cfg)
    return min(w['accepted'] + 1, n), [a['t'] for a in w['admissions']]


def tensors(rows, width):
    """rows: list of (match list, gap list, n valid) -> (match, gap, valid) tensors of shape (B, width)."""
    match = torch.zeros(len(rows), width, dtype=torch.bool)
    gap = torch.zeros(len(rows), width)
    valid = torch.zeros(len(rows), width, dtype=torch.bool)
    for b, (m, g, n) in enumerate(rows):
        match[b, :len(m)] = torch.tensor(m)
        gap[b, :len(g)] = torch.tensor(g, dtype=torch.float32)
        valid[b, :n] = True
    return match, gap, valid


class RelaxedWalk(unittest.TestCase):
    def test_equals_admission_walk_block_on_random_blocks(self):
        rng = random.Random(7)
        width = 15
        for max_gap, max_admit, k_min in [(4.0, 2, 1), (4.0, 2, 0), (2.0, 1, 1), (4.0, 64, 0), (4.0, 0, 1), (1.0, 3, 2)]:
            rows = []
            for _ in range(400):
                n = rng.choice([width] * 3 + list(range(1, width + 1)))
                m = [rng.random() < 0.7 for _ in range(width)]
                g = [0.0 if x else rng.choice([0.1, 1.0, 3.9, 4.0, 4.01, 7.0]) for x in m]
                rows.append((m, g, n))
            match, gap, valid = tensors(rows, width)
            keep, admitted = TD.relaxed_walk(match, gap, valid, max_gap, max_admit, k_min)
            for b, (m, g, n) in enumerate(rows):
                size, adm = walk_reference(m, g, n, max_gap, max_admit, k_min)
                with self.subTest(cfg=(max_gap, max_admit, k_min), block=b):
                    self.assertEqual(keep[b].nonzero().flatten().tolist(), list(range(size)))
                    self.assertEqual(admitted[b].nonzero().flatten().tolist(), adm)
                    self.assertFalse((admitted[b] & match[b]).any())
                    self.assertTrue(set(adm) <= set(range(size)))

    def test_hand_examples(self):
        T, F = True, False
        cases = [
            # (match, gap, expected support, expected admitted) under gap 4, two admissions, k_min 1
            ([T, F, T, T, F, T], [0, 1, 0, 0, 5, 0], 5, [1]),          # stop at a gap above 4 nats
            ([F, T, F, T, F, T], [1, 0, 1, 0, 1, 0], 5, [0, 2]),       # stop at the third mismatch
            ([T, F, F, T], [0, 1, 1, 0], 2, []),                       # k_min: no verified token after position 1
            ([T, T, T, T], [0, 0, 0, 0], 4, []),                       # no mismatch: the whole block
            ([T, F, T, T], [0, 4.0, 0, 0], 4, [1]),                    # gap exactly 4 is admissible (walk_block: > max_gap stops)
            ([T, T, F], [0, 0, 1], 3, []),                             # last position: omega 0, stop there
        ]
        for m, g, size, adm in cases:
            match, gap, valid = tensors([(m, g, len(m))], len(m))
            keep, admitted = TD.relaxed_walk(match, gap, valid, 4.0, 2, 1)
            with self.subTest(m=m, g=g):
                self.assertEqual(int(keep.sum()), size)
                self.assertEqual(admitted[0].nonzero().flatten().tolist(), adm)
                self.assertEqual(walk_reference(m, g, len(m), 4.0, 2, 1), (size, adm))

    def test_zero_admissions_is_the_plain_auf_support(self):
        logits = torch.randn(6, 15, 11)
        labels = logits.argmax(-1).clone()
        flip = torch.rand(6, 15) < 0.25
        labels[flip] = (labels[flip] + 1) % 11
        labels[4, 9:] = -100
        labels[5, 2:] = -100
        valid = labels.ne(-100)
        match = logits.argmax(-1).eq(labels) & valid
        gap = torch.rand(6, 15) * 3
        keep, admitted = TD.relaxed_walk(match, gap, valid, 4.0, 0, 1)
        before = torch.cat([torch.ones(6, 1), match[:, :-1].float()], 1).cumprod(1) * valid.float()
        self.assertTrue(torch.equal(keep.float(), before))
        self.assertFalse(admitted.any())

    def test_relaxed_support_contains_the_auf_support(self):
        match = torch.rand(50, 15) < 0.6
        gap = torch.rand(50, 15) * 8
        valid = torch.ones(50, 15, dtype=torch.bool)
        keep, _ = TD.relaxed_walk(match, gap, valid, 4.0, 2, 1)
        keep_auf, _ = TD.relaxed_walk(match, gap, valid, 4.0, 0, 1)
        self.assertTrue(torch.all(keep | ~keep_auf))
        self.assertGreater(int(keep.sum()), int(keep_auf.sum()))


class Losses(unittest.TestCase):
    def test_set_nll_by_hand(self):
        draft = torch.zeros(1, 4)                                    # uniform drafter
        target = torch.tensor([[0.0, -3.5, -4.5, -9.0]])             # tokens 0 and 1 within 4 nats of the top-1
        self.assertAlmostEqual(float(TD.set_nll(draft, target, 4.0)[0]), math.log(2.0), places=6)
        self.assertAlmostEqual(float(TD.set_nll(draft, target, 100.0)[0]), 0.0, places=6)
        draft = torch.tensor([[2.0, 0.0, 5.0, 1.0]])
        p = draft.softmax(-1)[0]
        self.assertAlmostEqual(float(TD.set_nll(draft, target, 4.0)[0]), -math.log(float(p[0] + p[1])), places=5)

    def make_batch(self, vocab=13, n=5, width=15):
        logits = torch.randn(n, width, vocab, requires_grad=True)
        labels = logits.detach().argmax(-1).clone()
        flip = torch.rand(n, width) < 0.3
        labels[flip] = (labels[flip] + 3) % vocab
        labels[n - 1, 10:] = -100
        target_logp = (torch.randn(n, width, vocab) * 3).log_softmax(-1)
        return logits, labels, target_logp

    def test_no_admission_equals_auf_block_loss(self):
        logits, labels, target_logp = self.make_batch()
        loss, ce, valid, info = TD.relaxed_auf_block_loss(logits, labels, target_logp, 4.0, 0, 1, 0.0)
        ref, ce_ref, valid_ref = TD.auf_block_loss(logits, labels)
        self.assertAlmostEqual(float(loss), float(ref), places=6)
        self.assertTrue(torch.equal(valid, valid_ref) and torch.equal(ce, ce_ref))
        self.assertTrue(torch.equal(info['keep'], info['keep_auf']))

    def test_loss_by_hand_with_the_set_term(self):
        torch.manual_seed(3)
        for weight in (0.0, 1.0, 0.5):
            logits, labels, target_logp = self.make_batch()
            loss, ce, valid, info = TD.relaxed_auf_block_loss(logits, labels, target_logp, 4.0, 2, 1, weight)
            vocab = logits.shape[-1]
            # Recompute the gap and the walk from scratch.
            argmax = logits.detach().argmax(-1)
            gap = target_logp.max(-1).values - target_logp.gather(-1, argmax[..., None])[..., 0]
            keep, admitted = TD.relaxed_walk(argmax.eq(labels) & labels.ne(-100), gap, labels.ne(-100), 4.0, 2, 1)
            self.assertTrue(torch.equal(keep, info['keep']) and torch.equal(admitted, info['admitted']))
            total = 0.0
            for b, j in keep.nonzero().tolist():
                total += float(torch.nn.functional.cross_entropy(logits[b, j][None].detach(), labels[b, j][None]))
            for b, j in admitted.nonzero().tolist():
                allowed = target_logp[b, j] >= target_logp[b, j].max() - 4.0
                p = logits[b, j].detach().softmax(-1)
                total += weight * -math.log(float(p[allowed].sum()))
            self.assertAlmostEqual(float(loss), total / int(keep.sum()), places=4)
            self.assertTrue(info['keep'].sum() >= info['keep_auf'].sum())
            loss.backward()
            grad_rows = logits.grad.abs().sum(-1) > 0
            self.assertTrue(torch.equal(grad_rows, keep))              # gradient only on the support
            if weight == 0.0:
                self.assertIsNone(info['set_nll'])

    def test_set_term_changes_only_admitted_rows(self):
        torch.manual_seed(5)
        logits, labels, target_logp = self.make_batch()
        a, _, _, info = TD.relaxed_auf_block_loss(logits, labels, target_logp, 4.0, 2, 1, 0.0)
        ga = torch.autograd.grad(a, logits)[0]
        b, _, _, _ = TD.relaxed_auf_block_loss(logits, labels, target_logp, 4.0, 2, 1, 1.0)
        gb = torch.autograd.grad(b, logits)[0]
        changed = (ga - gb).abs().sum(-1) > 1e-9
        self.assertTrue(info['admitted'].any())
        self.assertTrue(torch.equal(changed, info['admitted']))


class TargetAlignment(unittest.TestCase):
    def test_target_block_logp_matches_the_full_forward(self):
        target, draft = tiny_models()
        ids = torch.randint(0, VOCAB - 1, (1, 30))
        starts = levers.block_starts(9, ids.shape[1], BLOCK, 1)
        with torch.no_grad():
            out = target.model(ids, use_cache=False, output_hidden_states=True)
            got = TD.target_block_logp(out.last_hidden_state, target.lm_head, starts, BLOCK - 1)
            full = target(ids).logits[0].float().log_softmax(-1)
        labels = levers.block_labels(ids, starts, BLOCK)
        for b, s in enumerate(starts):
            for j in range(BLOCK - 1):
                if labels[b, j] == -100:
                    continue
                # Row (b, j) predicts label ids[s + j + 1] from position s + j.
                self.assertEqual(int(labels[b, j]), int(ids[0, s + j + 1]))
                self.assertTrue(torch.allclose(got[b, j], full[s + j], atol=1e-5))

    def test_end_to_end_tiny_step_has_finite_loss_and_grad(self):
        target, draft = tiny_models()
        draft.requires_grad_(True)
        meta = levers.draft_meta(draft)
        ids = torch.randint(0, VOCAB - 1, (1, 40))
        starts = levers.block_starts(8, ids.shape[1], meta['block'], 2)
        with torch.no_grad():
            out = target.model(ids, use_cache=False, output_hidden_states=True)
            feats = levers.features_from_hidden(out.hidden_states, meta['taps'])
            tlogp = TD.target_block_logp(out.last_hidden_state, target.lm_head, starts, meta['block'] - 1)
        logits = levers.draft_blocks(draft, target.lm_head, target.model.embed_tokens, feats, ids, starts,
                                     meta['block'], meta['mask'])
        labels = levers.block_labels(ids, starts, meta['block'])
        # A large gap admits every mismatch with a verified successor; the set term then has rows.
        loss, _, _, info = TD.relaxed_auf_block_loss(logits, labels, tlogp, 1e9, 2, 0, 1.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [q.grad for q in draft.parameters() if q.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(info['admitted'].any())


class Cli(unittest.TestCase):
    def run_main(self, *args):
        with mock.patch.object(sys, 'argv', ['train_drafter.py', *args]), \
                mock.patch.object(TD.levers, 'apply_memory_cap', side_effect=RuntimeError('model load reached')):
            TD.main()

    def test_set_weight_needs_the_relaxed_cut(self):
        with self.assertRaises(SystemExit):
            self.run_main('--support', 'auf', '--relax-set-loss-weight', '1')

    def test_relaxed_cut_needs_auf_support(self):
        with self.assertRaises(SystemExit):
            self.run_main('--auf-cut', 'relaxed')


class SummaryHelpers(unittest.TestCase):
    """ov_d_summary / ov_d_tools on synthetic arm folders (no model, no grader)."""

    def write_arm(self, folder, rounds_scale, n_per_set=3, shards=2, admissions=0):
        import json
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'manifest.json').write_text('{}')
        for name in S.DATASETS:
            for k in range(shards):
                with (folder / f'{name}.shard{k}of{shards}.jsonl').open('w') as f:
                    for i in range(n_per_set):
                        if i % shards != k:
                            continue
                        rounds = int(10 * rounds_scale) + i
                        f.write(json.dumps(dict(dataset=name, index=i, arm=folder.name, input_hash=f'{name}-{i}',
                                                output_ids=[1, 2, 3], output_tokens=60, completed=True,
                                                acceptance_lengths=[6] * rounds, rounds=rounds,
                                                admission=dict(rounds=rounds, committed_tokens=6 * rounds,
                                                               admissions=admissions, mean_omega=2.0 if admissions else None,
                                                               kl_eq_per_token=0.001 if admissions else 0.0))) + '\n')
                    f.write('{"dataset": "trunc')  # a truncated last line is ignored

    def test_read_folder_complete_and_efficiency(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.write_arm(tmp / 'x', 0.9, admissions=1)
            self.write_arm(tmp / 'y', 1.0)
            x, y = S.read_folder(tmp / 'x'), S.read_folder(tmp / 'y')
            self.assertEqual(S.counts(x), {n: 3 for n in S.DATASETS})
            self.assertFalse(S.complete(x))
            self.assertEqual(S.check_hashes(dict(x=x, y=y)), [])
            m = {k: S.metric_records(v) for k, v in dict(x=x, y=y).items()}
            e = S.eff(m, 'x', 'y')['pooled']
            # rounds: x has 9, 10, 11 per set; y has 10, 11, 12 per set -> 30 / 33
            self.assertAlmostEqual(e['rounds_ratio'], 30 / 33, places=6)
            self.assertAlmostEqual(e['tokens_per_round_ratio'], 1.0, places=6)
            self.assertEqual(e['length_ratio'], 1.0)
            self.assertAlmostEqual(e['x_admissions_per_100'], 100 * 12 / (6 * 120), places=6)
            argv = ['ov_d_tools.py', 'complete', str(tmp / 'x'), '--per-set', '3']
            with mock.patch.object(sys, 'argv', argv):
                self.assertEqual(TOOLS.main(), 0)
            with mock.patch.object(sys, 'argv', argv[:-1] + ['4']):
                self.assertEqual(TOOLS.main(), 1)

    def test_read_graded_and_accuracy(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.write_arm(tmp / 'x', 1.0)
            x = S.read_folder(tmp / 'x')
            path = tmp / 'graded.jsonl'
            path.write_text(''.join(json.dumps(dict(dataset=n, index=i, input_hash=f'{n}-{i}', passed=i != 1)) + '\n'
                                    for n in S.CODE_SETS for i in range(3)))
            g = S.read_graded(path, x)
            self.assertEqual(g, {n: {0: True, 1: False, 2: True} for n in S.CODE_SETS})
            self.assertIsNone(S.read_graded(tmp / 'missing.jsonl', x))
            path.write_text(json.dumps(dict(dataset='mbpp', index=0, input_hash='other', passed=True)) + '\n')
            with self.assertRaises(ValueError):
                S.read_graded(path, x)
            # The bridge may return only key, passed and status.
            path.write_text(''.join(json.dumps(dict(key=TOOLS.grade_key('x', n, i), passed=i == 2, status='s')) + '\n'
                                    for n in S.CODE_SETS for i in range(3)))
            self.assertEqual(S.read_graded(path, x), {n: {0: False, 1: False, 2: True} for n in S.CODE_SETS})
            xa = {n: {0: True, 1: True} for n in S.DATASETS}
            ya = {n: {0: True, 1: False} for n in S.DATASETS}
            res = S.acc_compare(xa, ya, S.MATH_SETS)
            self.assertEqual(res['pooled']['n'], 4)
            self.assertAlmostEqual(res['pooled']['diff'], 0.5)


if __name__ == '__main__':
    unittest.main()
