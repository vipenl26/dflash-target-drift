"""Flip and protect: cross-entropy on near-tie deviating positions, KL on the rest (25 October 2026)."""
import sys
import unittest
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_levers import tiny_models, mixed_trajectory  # noqa: E402

import levers_train as T  # noqa: E402


def adapted(seed=0):
    torch.manual_seed(seed)
    target, _ = tiny_models()
    return get_peft_model(target, LoraConfig(task_type='CAUSAL_LM', r=4, lora_alpha=8,
                                             target_modules=['o_proj', 'down_proj'],
                                             layers_to_transform=[4, 5], layers_pattern='layers',
                                             init_lora_weights=False))


def reference_terms(model, ids, n, max_gap):
    with torch.no_grad():
        with model.disable_adapter():
            ref_logp = model(ids, use_cache=False).logits[0, n - 1:-1].float().log_softmax(-1)
        logp = model(ids, use_cache=False).logits[0, n - 1:-1].float().log_softmax(-1)
    labels = ids[0, n:]
    rejected = ref_logp.argmax(-1)
    idx = torch.arange(labels.numel())
    dev = rejected.ne(labels)
    gap = (ref_logp[idx, rejected] - ref_logp[idx, labels]).clamp_min(0)
    learn = dev & gap.le(max_gap)
    ce = -logp[idx, labels][learn].mean() if learn.any() else torch.tensor(0.0)
    kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1)[~dev].mean()
    return dev, gap, learn, ce, kl


class FlipAndProtect(unittest.TestCase):

    def test_matches_an_unchunked_computation_with_a_gap_limit(self):
        model = adapted()
        ids, n = mixed_trajectory(model)
        with torch.no_grad():
            with model.disable_adapter():
                ref = model(ids, use_cache=False).logits[0, n - 1:-1].float()
        labels = ids[0, n:]
        idx = torch.arange(labels.numel())
        dev = ref.argmax(-1).ne(labels)
        gaps = (ref.max(-1).values - ref[idx, labels])[dev].sort().values
        self.assertGreaterEqual(gaps.numel(), 2)
        limit = float((gaps[0] + gaps[-1]) / 2)
        dev, gap, learn, want_ce, want_kl = reference_terms(model, ids, n, limit)
        # The limit splits the deviating positions: some are learned and some are skipped.
        self.assertGreater(int(learn.sum()), 0)
        self.assertLess(int(learn.sum()), int(dev.sum()))
        _, ce, kl, stats = T.pref_loss_chunked(model, ids, n, chunk=4, max_gap=limit)
        torch.testing.assert_close(ce.detach(), want_ce, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(kl.detach(), want_kl, atol=1e-5, rtol=1e-5)
        self.assertEqual(stats['learned'], int(learn.sum()))
        self.assertEqual(stats['deviating'], int(dev.sum()))

    def test_no_limit_learns_every_deviating_position(self):
        model = adapted(1)
        ids, n = mixed_trajectory(model)
        _, ce_none, kl_none, st_none = T.pref_loss_chunked(model, ids, n, chunk=4)
        _, ce_inf, kl_inf, st_inf = T.pref_loss_chunked(model, ids, n, chunk=4, max_gap=float('inf'))
        self.assertEqual(st_none['learned'], st_none['deviating'])
        self.assertEqual(st_inf['learned'], st_none['deviating'])
        torch.testing.assert_close(ce_none, ce_inf)
        torch.testing.assert_close(kl_none, kl_inf)

    def test_skipped_positions_carry_no_loss_and_the_kl_does_not_depend_on_the_limit(self):
        model = adapted(2)
        ids, n = mixed_trajectory(model)
        pref, ce, kl, stats = T.pref_loss_chunked(model, ids, n, chunk=4, max_gap=-1.0)
        self.assertEqual(stats['learned'], 0)
        self.assertEqual(float(ce), 0.0)
        self.assertEqual(float(pref), 0.0)
        _, _, kl_all, _ = T.pref_loss_chunked(model, ids, n, chunk=4)
        torch.testing.assert_close(kl, kl_all)
        # With nothing learned, the gradient comes from the KL only, and it is not zero for a nonzero adapter.
        (ce + kl).backward()
        grads = [p.grad for name, p in model.named_parameters() if 'lora_' in name]
        self.assertTrue(grads and all(g is not None for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)

    def test_protection_only_on_an_original_rollout(self):
        # A rollout of the original target has no deviating positions: only the KL term remains,
        # and with a zero adapter it is zero.
        torch.manual_seed(3)
        target, _ = tiny_models()
        model = get_peft_model(target, LoraConfig(task_type='CAUSAL_LM', r=4, lora_alpha=8,
                                                  target_modules=['o_proj', 'down_proj'],
                                                  layers_to_transform=[4, 5], layers_pattern='layers'))
        ids = torch.randint(0, 90, (1, 6))
        with torch.no_grad(), model.disable_adapter():
            for _ in range(10):
                nxt = model(ids, use_cache=False).logits[0, -1].argmax()
                ids = torch.cat([ids, nxt.view(1, 1)], dim=1)
        _, ce, kl, stats = T.pref_loss_chunked(model, ids, 6, chunk=4, max_gap=2.0)
        self.assertEqual(stats['deviating'], 0)
        self.assertEqual(float(ce), 0.0)
        self.assertLess(float(kl), 1e-6)


if __name__ == '__main__':
    unittest.main()
