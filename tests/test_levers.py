"""Exact block mechanics for the drift levers, checked on tiny CPU models."""
from pathlib import Path
import math
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))
from transformers import Qwen3Config, Qwen3ForCausalLM
from dflash.model import DFlashDraftModel
from peft import LoraConfig, get_peft_model

import levers
from speculation import speculative

torch.manual_seed(17)
VOCAB, HIDDEN, LAYERS, BLOCK, MASK = 97, 32, 6, 4, 96


def tiny_models():
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                      tie_word_embeddings=True, attn_implementation='sdpa')
    target = Qwen3ForCausalLM(cfg).eval()
    dcfg = Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                       num_target_layers=LAYERS, block_size=BLOCK,
                       dflash_config={'mask_token_id': MASK, 'target_layer_ids': [1, 3]},
                       attn_implementation='sdpa')
    draft = DFlashDraftModel(dcfg).eval()
    draft.requires_grad_(False)
    return target, draft


class BlockMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.draft = tiny_models()
        cls.meta = levers.draft_meta(cls.draft)
        cls.ids = torch.randint(0, VOCAB - 1, (1, 7))
        cls.eos = torch.tensor([VOCAB - 1])

    def test_meta_matches_pinned_decoder_conventions(self):
        self.assertEqual(self.meta, dict(taps=[1, 3], block=BLOCK, mask=MASK))

    def test_batched_block_drafting_equals_single_block_proposal(self):
        ids = torch.randint(0, VOCAB - 1, (1, 23))
        with torch.no_grad():
            out = self.target.model(ids, output_hidden_states=True, use_cache=False)
            feats = levers.features_from_hidden(out.hidden_states, self.meta['taps'])
            starts = [5, 9, 16]
            batched = levers.draft_blocks(self.draft, self.target.lm_head, self.target.model.embed_tokens,
                                          feats, ids, starts, BLOCK, MASK)
            for b, s in enumerate(starts):
                single = levers.draft_propose(self.draft, self.target.lm_head, self.target.model.embed_tokens,
                                              feats, ids[0, s], s, BLOCK, MASK)
                cand = torch.full((1, BLOCK), MASK); cand[0, 0] = ids[0, s]
                hidden = self.draft(target_hidden=feats[:, :s], noise_embedding=self.target.model.embed_tokens(cand),
                                    position_ids=torch.arange(s + BLOCK)[None], past_key_values=None,
                                    use_cache=False, is_causal=False)
                logits = self.target.lm_head(hidden[:, 1:])[0]
                torch.testing.assert_close(batched[b], logits, atol=1e-4, rtol=1e-4)
                self.assertTrue(torch.equal(batched[b].argmax(-1), single))

    def test_forced_acceptance_reproduces_the_strict_decoder_trace(self):
        with torch.no_grad():
            result, trace = speculative(self.target, self.draft, self.ids, 24, self.eos)
            n = self.ids.shape[1]
            rounds = levers.forced_acceptance(self.target, self.draft, result, n, meta=self.meta, eos=self.eos)
        self.assertGreater(len(trace), 1)
        decoder = [b['accepted_draft_tokens'] for b in trace]
        replay = [r['accepted'] for r in rounds]
        # The decoder's final round may count proposals beyond the returned sequence.
        self.assertEqual(replay[:-1], decoder[:len(replay) - 1])
        self.assertLessEqual(replay[-1], decoder[len(replay) - 1])
        self.assertEqual(len(replay), len(decoder))
        summary = levers.rounds_summary(rounds, result.shape[1] - n)
        self.assertEqual(summary['rounds'], len(rounds))

    def test_relaxed_decoder_with_zero_delta_equals_strict_decoder(self):
        with torch.no_grad():
            strict, trace = speculative(self.target, self.draft, self.ids, 24, self.eos)
            relaxed, rounds = levers.relaxed_speculative(self.target, self.draft, self.ids, 24, self.eos, delta=0.0)
        self.assertTrue(torch.equal(strict, relaxed))
        self.assertEqual([b['accepted_draft_tokens'] for b in trace], [r['accepted'] for r in rounds])
        self.assertTrue(all(r['deviations'] == 0 for r in rounds))

    def test_relaxed_decoder_with_infinite_delta_accepts_every_proposal(self):
        with torch.no_grad():
            _, rounds = levers.relaxed_speculative(self.target, self.draft, self.ids, 24, self.eos, delta=float('inf'))
        self.assertTrue(all(r['accepted'] == BLOCK - 1 for r in rounds))
        self.assertTrue(any(r['deviations'] > 0 for r in rounds))
        self.assertTrue(all(r['deviation_cost'] >= 0 for r in rounds))

    def test_feature_gradient_reaches_lora_below_taps_but_not_the_frozen_drafter_or_late_layers(self):
        ids = torch.randint(0, VOCAB - 1, (1, 19))
        for layers, expect_signal in [([0, 1, 2, 3], True), ([4, 5], False)]:
            target, _ = tiny_models()
            model = get_peft_model(target, LoraConfig(r=4, lora_alpha=8, target_modules=['o_proj', 'down_proj'],
                                                      layers_to_transform=layers, layers_pattern='layers',
                                                      init_lora_weights=False))
            base = levers.base_of(model)
            out = model(ids, output_hidden_states=True, use_cache=False)
            feats = levers.features_from_hidden(out.hidden_states, self.meta['taps'])
            starts = levers.block_starts(6, ids.shape[1], BLOCK)
            logits = levers.draft_blocks(self.draft, base.lm_head, base.model.embed_tokens, feats, ids, starts, BLOCK, MASK)
            labels = levers.block_labels(ids, starts, BLOCK)
            loss, ce, valid = levers.decayed_block_loss(logits, labels)
            # LoRA after every tap leaves the drafter input with no gradient path at all.
            self.assertEqual(loss.requires_grad, expect_signal, f'layers {layers}')
            if expect_signal:
                loss.backward()
                grads = [p.grad for n, p in model.named_parameters() if 'lora_' in n]
                self.assertTrue(grads and all(g is not None for g in grads))
                self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
            self.assertTrue(all(p.grad is None for p in self.draft.parameters()))
            self.assertEqual(labels.shape, (len(starts), BLOCK - 1))
            self.assertEqual(int(valid.sum()), int(labels.ne(-100).sum()))

    def test_reference_kl_is_zero_with_adapters_disabled(self):
        ids = torch.randint(0, VOCAB - 1, (1, 11))
        target, _ = tiny_models()
        model = get_peft_model(target, LoraConfig(r=4, lora_alpha=8, target_modules=['o_proj', 'down_proj'],
                                                  layers_to_transform=[0, 1], layers_pattern='layers',
                                                  init_lora_weights=False))
        keep = torch.tensor([3, 5, 8])
        with torch.no_grad():
            with model.disable_adapter():
                ref = model(ids, logits_to_keep=keep, use_cache=False).logits[0]
                again = model(ids, logits_to_keep=keep, use_cache=False).logits[0]
            cur = model(ids, logits_to_keep=keep, use_cache=False).logits[0]
        self.assertEqual(ref.shape, (3, VOCAB))
        self.assertLess(float(levers.kl_rows(ref, again).max()), 1e-9)
        self.assertGreater(float(levers.kl_rows(ref, cur).mean()), 0)

    def test_block_starts_and_labels_cover_the_response_once(self):
        ids = torch.arange(1, 21)[None]
        starts = levers.block_starts(5, ids.shape[1], BLOCK)
        self.assertEqual(starts, [5, 9, 13, 17])
        labels = levers.block_labels(ids, starts, BLOCK)
        self.assertEqual(labels[-1].tolist(), [19, 20, -100])
        self.assertEqual(labels[0].tolist(), ids[0, 6:9].tolist())


def mixed_trajectory(model, n_prompt=4, greedy=6, random_tail=5):
    """Prompt + greedy reference tokens (non-deviating) + random tokens (mostly deviating)."""
    ids = torch.randint(0, VOCAB - 1, (1, n_prompt))
    with torch.no_grad():
        with model.disable_adapter():
            for _ in range(greedy):
                nxt = model(ids, use_cache=False).logits[0, -1].argmax(-1)
                ids = torch.cat([ids, nxt.view(1, 1)], dim=1)
    ids = torch.cat([ids, torch.randint(0, VOCAB - 1, (1, random_tail))], dim=1)
    return ids, n_prompt


class PreferenceObjective(unittest.TestCase):
    """Token-level preference on deviating decisions with a KL anchor on the rest."""

    def test_zero_adapter_gives_log2_preference_zero_anchor_and_a_gradient(self):
        import levers_train as T
        target, _ = tiny_models()
        model = get_peft_model(target, LoraConfig(task_type='CAUSAL_LM', r=4, lora_alpha=8,
                                                  target_modules=['o_proj', 'down_proj'],
                                                  layers_to_transform=[4, 5], layers_pattern='layers'))
        ids, n = mixed_trajectory(model)
        with torch.no_grad():
            ref = model(ids, use_cache=False).logits[0, n - 1:-1]
        deviating = int(ref.argmax(-1).ne(ids[0, n:]).sum())
        self.assertGreater(deviating, 0)
        self.assertLess(deviating, ids.shape[1] - n)
        pref, ce, kl, stats = T.pref_loss_chunked(model, ids, n, beta=1.0, chunk=5)
        self.assertEqual(stats['deviating'], deviating)
        self.assertEqual(stats['positions'], ids.shape[1] - n)
        # A zero adapter equals the reference: the margin is zero at every deviating position.
        self.assertAlmostEqual(float(pref), math.log(2), places=5)
        self.assertAlmostEqual(stats['mean_margin'], 0.0, places=5)
        self.assertLess(float(kl), 1e-6)
        self.assertEqual(stats['flip_rate'], 0.0)
        self.assertGreater(float(ce), 0.0)
        (pref + kl).backward()
        grads = [p.grad for name, p in model.named_parameters() if 'lora_B' in name]
        self.assertTrue(grads and all(g is not None for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)

    def test_preference_matches_an_unchunked_computation(self):
        import levers_train as T
        import torch.nn.functional as F
        target, _ = tiny_models()
        model = get_peft_model(target, LoraConfig(task_type='CAUSAL_LM', r=4, lora_alpha=8,
                                                  target_modules=['o_proj', 'down_proj'],
                                                  layers_to_transform=[2, 3], layers_pattern='layers',
                                                  init_lora_weights=False))
        ids, n = mixed_trajectory(model)
        beta = 0.7
        with torch.no_grad():
            with model.disable_adapter():
                ref_logp = model(ids, use_cache=False).logits[0, n - 1:-1].float().log_softmax(-1)
            logp = model(ids, use_cache=False).logits[0, n - 1:-1].float().log_softmax(-1)
        labels = ids[0, n:]
        rejected = ref_logp.argmax(-1)
        dev = rejected.ne(labels)
        idx = torch.arange(labels.numel())
        margin = (logp[idx, labels] - ref_logp[idx, labels]) - (logp[idx, rejected] - ref_logp[idx, rejected])
        want_pref = -F.logsigmoid(beta * margin)[dev].mean()
        want_kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1)[~dev].mean()
        self.assertGreater(int(dev.sum()), 0)
        self.assertGreater(int((~dev).sum()), 0)
        pref, ce, kl, stats = T.pref_loss_chunked(model, ids, n, beta=beta, chunk=4)
        torch.testing.assert_close(pref.detach(), want_pref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(kl.detach(), want_kl, atol=1e-5, rtol=1e-5)
        self.assertEqual(stats['deviating'], int(dev.sum()))


if __name__ == '__main__':
    unittest.main()
