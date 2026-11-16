"""Independent projection, gradient, and prefix-selection contracts."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mdpd import project_teacher, forward_kl, select_prefix, teacher_table


class ProjectionTests(unittest.TestCase):
    def test_projection_matches_independent_constrained_optimizer(self):
        rng = np.random.default_rng(17)
        for size in [3, 6, 12]:
            for _ in range(6):
                p = rng.dirichlet(np.ones(size))
                d = int(rng.integers(size)); margin = float(rng.uniform(.01, .5))
                logq, cost = project_teacher(torch.tensor(p).log(), torch.tensor(d), margin)
                constraints = [{'type': 'eq', 'fun': lambda q: q.sum()-1,
                                'jac': lambda q: np.ones(size)}]
                matrix = np.zeros((size-1, size))
                for index, v in enumerate(v for v in range(size) if v != d):
                    matrix[index, d] = 1
                    matrix[index, v] = -np.exp(margin)
                constraints += [{'type': 'ineq', 'fun': lambda q: matrix @ q,
                                 'jac': lambda q: matrix}]
                objective = lambda q: np.sum(p*(np.log(p)-np.log(q)))
                initial = np.ones(size); initial[d] = np.exp(margin+.1); initial /= initial.sum()
                result = minimize(objective, initial, jac=lambda q: -p/q, method='SLSQP',
                                  bounds=[(1e-12, 1)]*size, constraints=constraints,
                                  options={'ftol': 1e-12, 'maxiter': 500})
                self.assertTrue(result.success, result.message)
                np.testing.assert_allclose(logq.exp().numpy(), result.x, atol=2e-6)
                self.assertAlmostEqual(cost.item(), result.fun, places=9)

    def test_gradient_is_student_minus_teacher_and_reference_is_detached(self):
        ref = torch.tensor([.4, .39, .21], dtype=torch.float64).log().requires_grad_()
        logq, _ = project_teacher(ref, torch.tensor(1), .05)
        student = ref.detach().clone().requires_grad_()
        forward_kl(logq, student).backward()
        torch.testing.assert_close(student.grad, student.detach().softmax(-1)-logq.exp())
        self.assertIsNone(ref.grad)
        student = logq.clone().requires_grad_()
        forward_kl(logq, student).backward()
        self.assertLess(student.grad.abs().max().item(), 1e-12)

    def test_extreme_logits_batch_margin_and_low_precision(self):
        logits = torch.tensor([[0., -10000., -1.], [10., 0., -10.]], dtype=torch.bfloat16)
        ids = torch.tensor([1, 0])
        logq, cost = project_teacher(logits, ids, .1)
        self.assertEqual(logq.dtype, torch.float32)
        self.assertTrue(torch.isfinite(logq).all())
        torch.testing.assert_close(logq.exp().sum(-1), torch.ones(2))
        for i in range(2):
            competitors = torch.cat((logq[i, :ids[i]], logq[i, ids[i]+1:]))
            self.assertGreaterEqual((logq[i, ids[i]]-competitors.max()).item(), .1-1e-6)
        self.assertEqual(cost[1].item(), 0)

    def test_prefix_requires_all_prior_edits_and_can_choose_no_edit(self):
        logits = torch.tensor([[0., .3], [0., -.1], [0., .4], [0., .4], [0., -4.]])
        ids = torch.ones(5, dtype=torch.long)
        plan = select_prefix(logits, logits, ids, margin=.05, cost_cap=.02, cost_weight=10)
        self.assertEqual(plan['endpoint'], 4)
        self.assertEqual(plan['gain'], 3)
        self.assertIsNone(select_prefix(logits, logits, ids, margin=.05,
                                      cost_cap=1e-8, cost_weight=10))

    def test_conflicting_contexts_reject_entire_lower_value_plan(self):
        rows = [dict(prefix_ids=[1], proposal_ids=[2, 3], plan=dict(endpoint=2, score=3)),
                dict(prefix_ids=[1], proposal_ids=[4, 5], plan=dict(endpoint=2, score=2))]
        table, kept, conflicts = teacher_table(rows)
        self.assertEqual(table, {(1,): 2, (1, 2): 3})
        self.assertEqual(kept, rows[:1])
        self.assertEqual(conflicts, 1)


if __name__ == '__main__':
    unittest.main()
