"""CPU mathematical checks for the experimental target-only loss.

These tests establish gradient/constraint behavior, not model quality or speed.
"""
import sys
from dataclasses import asdict
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prefix_loss import DriftBudget, minimum_pair_kl, prefix_acceptance_loss, preservation_costs


class PrefixLossTests(unittest.TestCase):
    def block(self):
        return torch.tensor([[[0., -.2, -2.], [0., .4, -2.], [0., .3, -2.]]],
                            dtype=torch.float64)

    def test_gradient_matches_negative_prefix_utility(self):
        z = self.block().requires_grad_()
        reference = z.detach().clone().requires_grad_()
        ids = torch.ones((1, 3), dtype=torch.long)
        loss, _ = prefix_acceptance_loss(z, reference, ids, first_rejection_weight=0)
        gradient = torch.autograd.grad(loss, z)[0]
        # Independent finite difference of the underlying utility, NOT of the
        # detached-weight loss value, whose weights are recomputed each call.
        def objective(x):
            margins = x[..., 1] - torch.maximum(x[..., 0], x[..., 2])
            gates = torch.exp(-torch.relu(.1 - margins) / .5)
            return -gates.cumprod(-1).sum() / 3
        numerical = torch.zeros_like(z)
        step = 1e-6
        for i in range(z.numel()):
            plus, minus = z.detach().clone(), z.detach().clone()
            plus.view(-1)[i] += step
            minus.view(-1)[i] -= step
            numerical.view(-1)[i] = (objective(plus) - objective(minus)) / (2*step)
        torch.testing.assert_close(gradient, numerical, atol=1e-8, rtol=1e-6)
        self.assertIsNone(reference.grad)

    def test_compatible_suffix_increases_correction_weight(self):
        ids = torch.ones((1, 3), dtype=torch.long)
        good = self.block()
        # Same initial near miss; the second block has a hard reference rejection.
        bad = good.clone(); bad[0, 1, 1] = -2
        _, good_metrics = prefix_acceptance_loss(good, good, ids)
        _, bad_metrics = prefix_acceptance_loss(bad, bad, ids)
        self.assertGreater(good_metrics['weights'][0, 0], bad_metrics['weights'][0, 0])
        self.assertEqual(bad_metrics['weights'][0, 1:].sum(), 0)

    def test_no_acceptance_gradient_through_or_beyond_hard_rejection(self):
        z = self.block(); z[0, 1, 1] = -2; z.requires_grad_()
        loss, _ = prefix_acceptance_loss(z, z.detach(), torch.ones((1, 3), dtype=torch.long))
        loss.backward()
        self.assertLess(z.grad[0, 0, 1], 0)  # descent raises candidate
        self.assertGreater(z.grad[0, 0, 0], 0)  # descent lowers competitor
        self.assertTrue(torch.equal(z.grad[0, 1:], torch.zeros_like(z.grad[0, 1:])))

    def test_margin_saturation_stops_alignment(self):
        z = self.block(); z[0, 0, 1] = .4; z.requires_grad_()
        loss, metrics = prefix_acceptance_loss(z, z.detach(), torch.ones((1, 3), dtype=torch.long))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(metrics['soft_prefix_length'].item(), 3)
        self.assertEqual(metrics['hard_prefix_length'].item(), 3)
        self.assertEqual(z.grad.abs().sum().item(), 0)

    def test_rescue_gradient_survives_product_underflow(self):
        reference = self.block()
        z = reference.clone(); z[0, 0, 1] = -1000; z.requires_grad_()
        loss, metrics = prefix_acceptance_loss(z, reference, torch.ones((1, 3), dtype=torch.long))
        loss.backward()
        self.assertEqual(metrics['soft_prefix_length'].item(), 0)
        self.assertLess(z.grad[0, 0, 1], 0)
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_rescue_cannot_bypass_reference_barrier(self):
        reference = torch.tensor([[[0., -2., -8.], [0., -.2, -8.]]])
        z = reference.clone(); z[0, 0, 1] = .4; z.requires_grad_()
        loss, metrics = prefix_acceptance_loss(z, reference, torch.ones((1, 2), dtype=torch.long))
        loss.backward()
        self.assertEqual(metrics['hard_prefix_length'].item(), 1)
        self.assertEqual(loss.item(), 0)
        self.assertEqual(z.grad.abs().sum().item(), 0)

    def test_greedy_ties_use_token_id(self):
        z = torch.tensor([[[1., 1., -2.]]], requires_grad=True)
        ids = torch.tensor([[1]])
        _, metrics = prefix_acceptance_loss(z, z.detach(), ids, top_k=1)
        self.assertEqual(metrics['eligible_tokens'].item(), 0)
        self.assertEqual(metrics['hard_prefix_length'].item(), 0)
        _, metrics = prefix_acceptance_loss(z, z.detach(), ids, top_k=2)
        self.assertEqual(metrics['first_rejections_eligible'].item(), 1)

    def test_padding_and_empty_rows_do_not_change_loss(self):
        z = self.block(); ids = torch.ones((1, 3), dtype=torch.long)
        expected, _ = prefix_acceptance_loss(z, z, ids)
        padded = torch.zeros((2, 5, 3), dtype=z.dtype); padded[0, :3] = z[0]
        mask = torch.zeros((2, 5), dtype=torch.bool); mask[0, :3] = True
        actual, _ = prefix_acceptance_loss(padded, padded, torch.ones((2, 5), dtype=torch.long), mask)
        torch.testing.assert_close(expected, actual)
        empty = padded.requires_grad_()
        loss, _ = prefix_acceptance_loss(empty, empty.detach(), torch.ones((2, 5), dtype=torch.long),
                                         torch.zeros_like(mask))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(empty.grad.abs().sum().item(), 0)

    def test_one_position_reduces_to_weighted_capped_margin(self):
        z = self.block()[:, :1].requires_grad_()
        loss, _ = prefix_acceptance_loss(z, z.detach(), torch.ones((1, 1), dtype=torch.long),
                                         first_rejection_weight=1)
        torch.testing.assert_close(loss, torch.tensor(.6, dtype=z.dtype))

    def test_shift_invariance_and_low_precision(self):
        z = self.block().float(); ids = torch.ones((1, 3), dtype=torch.long)
        loss, _ = prefix_acceptance_loss(z, z, ids)
        shifted, _ = prefix_acceptance_loss(z+10, z+10, ids)
        torch.testing.assert_close(loss, shifted, atol=1e-6, rtol=1e-5)
        low = z.to(torch.bfloat16).requires_grad_()
        loss, _ = prefix_acceptance_loss(low, low.detach(), ids)
        loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(low.grad).all())

    def test_reject_invalid_masks_and_hyperparameters(self):
        z = self.block(); ids = torch.ones((1, 3), dtype=torch.long)
        with self.assertRaises(ValueError):
            prefix_acceptance_loss(z, z, ids, torch.tensor([[True, False, True]]))
        for kwargs in ({'temperature': 0}, {'margin': 0}, {'top_k': 0},
                       {'first_rejection_weight': 2}, {'max_reference_gap': -1}):
            with self.assertRaises(ValueError): prefix_acceptance_loss(z, z, ids, **kwargs)


class MinimumCostTests(unittest.TestCase):
    def test_matches_exact_two_token_projection(self):
        p = torch.tensor([[[.6, .4]]], dtype=torch.float64)
        ids = torch.tensor([[1]])
        cost = minimum_pair_kl(p.log(), ids, margin=.1)
        draft_probability = torch.sigmoid(torch.tensor(.1, dtype=p.dtype))
        q = torch.stack((1-draft_probability, draft_probability)).reshape(1, 1, 2)
        expected = (p*(p.log()-q.log())).sum(-1)
        torch.testing.assert_close(cost, expected)
        self.assertFalse(cost.requires_grad)

    def test_lower_mass_pair_has_lower_edit_cost(self):
        # Both candidates rank second with identical winner/candidate ratio.
        concentrated = torch.tensor([[[.5994, .3996, .001]]], dtype=torch.float64)
        diffuse = torch.tensor([[[.3, .2, .18, .17, .15]]], dtype=torch.float64)
        ids = torch.tensor([[1]])
        high = minimum_pair_kl(concentrated.log(), ids)
        low = minimum_pair_kl(diffuse.log(), ids)
        self.assertLess(low.item(), high.item())
        self.assertEqual(minimum_pair_kl(concentrated.log(), torch.tensor([[0]])).item(), 0)

    def test_pair_bound_does_not_guarantee_global_winner(self):
        p = torch.tensor([[[.6, .05, .35]]], dtype=torch.float64)
        ids = torch.tensor([[1]])
        pair_share = torch.sigmoid(torch.tensor(.1, dtype=p.dtype))
        pair_projection = torch.tensor([.65*(1-pair_share), .65*pair_share, .35], dtype=p.dtype)
        self.assertEqual(pair_projection.argmax().item(), 2)
        # Meeting both competitor constraints here pools all three tokens.
        all_projection = torch.tensor([0., .1, 0.], dtype=p.dtype).softmax(-1)
        full_cost = (p*(p.log()-all_projection.log())).sum()
        self.assertLess(minimum_pair_kl(p.log(), ids).item(), full_cost.item())

    def test_cost_gate_blocks_an_expensive_near_miss(self):
        z = torch.tensor([[[0., -.4, -8.]]], requires_grad=True)
        ids = torch.tensor([[1]])
        loss, metrics = prefix_acceptance_loss(z, z.detach(), ids)
        self.assertEqual(metrics['eligible_tokens'].item(), 0)
        loss.backward()
        self.assertEqual(z.grad.abs().sum().item(), 0)
        _, metrics = prefix_acceptance_loss(z, z.detach(), ids, max_reference_cost=None)
        self.assertEqual(metrics['eligible_tokens'].item(), 1)


class PreservationTests(unittest.TestCase):
    def test_mean_kl_gradient_and_reference_detach(self):
        z = torch.tensor([[.5, .2, -.5], [.1, .6, -.8]], dtype=torch.float64, requires_grad=True)
        ref = torch.tensor([[1., 0., -1.], [0., 1., -1.]], dtype=z.dtype).log_softmax(-1).requires_grad_()
        costs = preservation_costs(z, ref)
        costs['mean_kl'].backward()
        expected = (z.detach().softmax(-1)-ref.detach().exp())/2
        torch.testing.assert_close(z.grad, expected)
        self.assertIsNone(ref.grad)

    def test_tail_detects_rare_drift_and_selects_its_gradient(self):
        reference = torch.zeros((10, 2), dtype=torch.float64).log_softmax(-1)
        z = torch.zeros((10, 2), dtype=torch.float64); z[-1, 0] = 4; z.requires_grad_()
        costs = preservation_costs(z, reference, tail_fraction=.1)
        torch.testing.assert_close(costs['tail_kl'], 10*costs['mean_kl'])
        costs['tail_kl'].backward()
        self.assertEqual(z.grad[:-1].abs().sum().item(), 0)
        self.assertGreater(z.grad[-1].abs().sum().item(), 0)

    def test_reference_zero_mass_and_empty_mask(self):
        z = torch.tensor([[0., 1.]])
        costs = preservation_costs(z, torch.tensor([[0., -torch.inf]]))
        torch.testing.assert_close(costs['mean_kl'], -z.log_softmax(-1)[0, 0])
        with self.assertRaises(ValueError):
            preservation_costs(z, z.log_softmax(-1), torch.tensor([False]))

    def test_dual_direction_bounds_and_restore(self):
        controller = DriftBudget(.001, multiplier=1, dual_lr=.1, maximum=2, ema_decay=0)
        self.assertAlmostEqual(controller.update(.002), 1.1)
        self.assertAlmostEqual(controller.update(0), 1.0)
        self.assertEqual(controller.update(1), 2)
        for _ in range(30): controller.update(0)
        self.assertEqual(controller.multiplier, 0)
        restored = DriftBudget(**asdict(controller))
        self.assertEqual(restored.update(.003), controller.update(.003))
        with self.assertRaises(ValueError): controller.update(float('nan'))
        with self.assertRaises(ValueError): DriftBudget(0)


if __name__ == '__main__':
    unittest.main()
