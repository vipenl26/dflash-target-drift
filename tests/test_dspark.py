"""DSpark port (CPU): scripts/dspark_model.py and scripts/dspark_speculation.py.

1. The released config loads into a transformers 4.57 Qwen3Config with
   rope_theta 1e6 (4.57 would otherwise use 10000).
2. Parity with upstream DeepSpec (third_party/deepspec, pinned): on a tiny
   random model, the port gives the same draft tokens, logits path and
   confidence over three rounds with a growing draft cache.
3. Lossless greedy decoding: with an oracle drafter that is right for a random
   number of tokens per block, speculative_dspark returns the same tokens as
   plain greedy decoding of the target, and the block records add up.
4. Optional (slow, needs the checkpoint): the released weights load strictly.
"""
from pathlib import Path
import os
import sys
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
MODEL_DIR = Path('/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7')

import dspark_model as D
from dspark_speculation import speculative_dspark

torch.set_num_threads(2)


def tiny_config(**over):
    from transformers import Qwen3Config
    c = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1e6,
                    max_position_embeddings=512, layer_types=['full_attention'] * 2)
    extra = dict(block_size=7, mask_token_id=96, target_layer_ids=[0, 2, 3], num_anchors=8, markov_rank=8,
                 markov_head_type='vanilla', enable_confidence_head=True, confidence_head_with_markov=True,
                 num_target_layers=4)
    extra.update(over)
    for k, v in extra.items():
        setattr(c, k, v)
    c._attn_implementation = 'sdpa'
    return c


def import_upstream():
    """Import upstream qwen3 DSpark modeling without running package __init__ files (they need Gemma 4)."""
    base = ROOT / 'third_party' / 'deepspec' / 'deepspec'
    for name, path in [('deepspec', base), ('deepspec.modeling', base / 'modeling'),
                       ('deepspec.modeling.dspark', base / 'modeling' / 'dspark'),
                       ('deepspec.modeling.dspark.qwen3', base / 'modeling' / 'dspark' / 'qwen3'),
                       ('deepspec.utils', base / 'utils')]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    import importlib
    return importlib.import_module('deepspec.modeling.dspark.qwen3.modeling').Qwen3DSparkModel


class ConfigTest(unittest.TestCase):
    @unittest.skipUnless((MODEL_DIR / 'config.json').is_file(), 'checkpoint not downloaded')
    def test_released_config_rope(self):
        c = D.dspark_config(MODEL_DIR)
        self.assertEqual(float(c.rope_theta), 1e6)
        self.assertEqual(c.block_size, 7)
        self.assertEqual(c.target_layer_ids, [1, 9, 17, 25, 33])
        self.assertEqual(c.mask_token_id, 151669)
        self.assertEqual(c.num_hidden_layers, 5)
        self.assertFalse(c.tie_word_embeddings)


class ParityTest(unittest.TestCase):
    def test_matches_upstream_over_rounds(self):
        try:
            Upstream = import_upstream()
        except Exception as e:  # pragma: no cover
            self.fail(f'upstream import failed: {e!r}')
        from transformers import DynamicCache
        torch.manual_seed(0)
        config = tiny_config()
        up = Upstream(config).eval()
        with torch.no_grad():
            for p in up.parameters():
                p.normal_(0, 0.5)
        mine = D.DSparkDraft(config).eval()
        missing = mine.load_state_dict(up.state_dict(), strict=True)
        self.assertFalse(missing.missing_keys or missing.unexpected_keys)
        width = len(config.target_layer_ids) * config.hidden_size
        positions = torch.arange(200)[None]
        c_up, c_me = DynamicCache(), DynamicCache()
        start, ctx_len = 11, 11
        bs = config.block_size
        with torch.no_grad():
            for round_ in range(3):
                ctx = torch.randn(1, ctx_len, width)
                current = torch.randint(0, 96, (1,))
                # upstream eval path (forward_dspark_draft_block + build_dspark_proposal, temperature 0)
                block = torch.full((1, bs), config.mask_token_id, dtype=torch.long)
                block[:, 0] = current
                hid = up._forward_backbone(target_hidden_states=ctx, noise_embedding=up.embed_tokens(block),
                                           position_ids=positions[:, c_up.get_seq_length():start + bs],
                                           attention_mask=None, past_key_values=c_up, use_cache=True,
                                           is_causal=False)
                c_up.crop(start)
                toks_up, _ = up.sample_draft_tokens(up.compute_logits(hid[:, :bs]), first_prev_token_ids=block[:, 0],
                                                    temperature=0.0, hidden_states=hid[:, :bs])
                prev = torch.cat([block[:, :1], toks_up[:, :-1]], 1)
                conf_up = up.predict_confidence_step(hid[:, :bs], prev_token_ids=prev).sigmoid()[0]
                toks_me, conf_me = mine.propose(ctx, current, start, positions, c_me)
                self.assertTrue(torch.equal(toks_up, toks_me), f'round {round_}')
                self.assertTrue(torch.allclose(conf_up, conf_me, atol=1e-5), f'round {round_}')
                self.assertEqual(c_up.get_seq_length(), c_me.get_seq_length())
                accepted = round_ * 2  # pretend some tokens were accepted
                ctx_len = accepted + 1
                start += accepted + 1


class OracleDraft:
    """Right for a random prefix of each block, then wrong; bypasses the network."""

    def __init__(self, greedy, n_prompt, block_size, vocab, seed=0):
        self.greedy, self.n, self.block_size, self.vocab = greedy, n_prompt, block_size, vocab
        self.mask_token_id = vocab - 1
        self.target_layer_ids = [0]
        self.g = torch.Generator().manual_seed(seed)
        self.right = []

    def target_features(self, hidden_states):
        return hidden_states[1]

    def propose(self, context, current, start, positions, cache):
        truth = self.greedy[0, start + 1:start + 1 + self.block_size]
        truth = torch.cat([truth, torch.zeros(self.block_size - len(truth), dtype=torch.long)])
        j = int(torch.randint(0, self.block_size + 1, (1,), generator=self.g))
        self.right.append(j)
        out = truth.clone()
        out[j:] = (truth[j:] + 1) % (self.vocab - 1)
        return out[None], torch.linspace(0.9, 0.1, self.block_size)


class LosslessTest(unittest.TestCase):
    def test_greedy_equal_and_records(self):
        from transformers import Qwen3ForCausalLM
        torch.manual_seed(1)
        cfg = tiny_config()
        cfg.num_hidden_layers = 4
        cfg.layer_types = ['full_attention'] * 4
        target = Qwen3ForCausalLM(cfg).eval()
        ids = torch.randint(0, 90, (1, 9))
        new = 60
        eos = torch.tensor([10**6])  # never produced
        with torch.no_grad():
            # 10 extra tokens so the oracle never needs tokens past the reference
            greedy = target.generate(ids, max_new_tokens=new + 10, do_sample=False, min_new_tokens=new + 10,
                                     pad_token_id=0, eos_token_id=None)
        draft = OracleDraft(greedy, ids.shape[1], 7, cfg.vocab_size)
        out, blocks = speculative_dspark(target, draft, ids, new, eos, keep_confidence=True)
        self.assertTrue(torch.equal(out, greedy[:, :out.shape[1]]))
        self.assertEqual(out.shape[1], ids.shape[1] + new)
        self.assertGreaterEqual(sum(b['committed_tokens'] for b in blocks) + 1, new)
        for b, j in zip(blocks, draft.right):
            self.assertEqual(b['accepted_draft_tokens'], j)
            self.assertEqual(b['proposed_draft_tokens'], 7)
            self.assertEqual(len(b['confidence']), 7)
        self.assertTrue(any(b['accepted_draft_tokens'] == 7 for b in blocks))

    def test_stops_at_eos(self):
        from transformers import Qwen3ForCausalLM
        torch.manual_seed(2)
        cfg = tiny_config()
        cfg.num_hidden_layers = 4
        cfg.layer_types = ['full_attention'] * 4
        target = Qwen3ForCausalLM(cfg).eval()
        ids = torch.randint(0, 90, (1, 9))
        with torch.no_grad():
            greedy = target.generate(ids, max_new_tokens=40, do_sample=False, min_new_tokens=40,
                                     pad_token_id=0, eos_token_id=None)
        stop = int(greedy[0, ids.shape[1] + 17])
        first = int((greedy[0, ids.shape[1]:] == stop).nonzero()[0])
        draft = OracleDraft(greedy, ids.shape[1], 7, cfg.vocab_size, seed=3)
        out, blocks = speculative_dspark(target, draft, ids, 40, torch.tensor([stop]))
        self.assertTrue(torch.equal(out, greedy[:, :ids.shape[1] + first + 1]))


@unittest.skipUnless(os.environ.get('DSPARK_LOAD_TEST') == '1' and (MODEL_DIR / 'model.safetensors').is_file(),
                     'set DSPARK_LOAD_TEST=1 to load the 2.8 GB checkpoint on CPU')
class LoadTest(unittest.TestCase):
    def test_strict_load_cpu(self):
        m = D.load_dspark(MODEL_DIR, device='cpu')
        self.assertEqual(m.rotary_emb.inv_freq.dtype, torch.float32)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 1393133569)
        self.assertEqual(m.lm_head.weight.dtype, torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
