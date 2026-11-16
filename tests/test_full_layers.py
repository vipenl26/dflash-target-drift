"""Full-layer training mode: the reference switch, the gradient scope and the save/load roundtrip, on a tiny CPU model."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from transformers import Qwen3Config, Qwen3ForCausalLM

import common
import levers_train as T

torch.manual_seed(17)
VOCAB, HIDDEN, LAYERS = 97, 32, 6


def tiny_target():
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                      tie_word_embeddings=True, attn_implementation='sdpa')
    return Qwen3ForCausalLM(cfg).eval()


class FullLayers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.target = tiny_target()
        self.original = copy.deepcopy(self.target)
        self.ids = torch.randint(0, VOCAB, (1, 12))

    def logits(self, model):
        with torch.no_grad():
            return model(self.ids, use_cache=False).logits

    def test_switch_restores_original_weights(self):
        model = self.target
        common.full_layer_switch(model, [4, 5])
        with torch.no_grad():
            for p in model.model.layers[5].parameters():
                p.add_(0.5)
        changed = self.logits(model)
        self.assertFalse(torch.allclose(changed, self.logits(self.original)))
        with model.disable_adapter():
            self.assertTrue(torch.allclose(self.logits(model), self.logits(self.original)))
        self.assertTrue(torch.allclose(self.logits(model), changed))
        self.assertIs(model.merge_and_unload(safe_merge=True), model)

    def test_gradients_stay_in_the_listed_layers(self):
        model, params, names = T.make_full_layers(self.target, [4, 5])
        self.assertTrue(all(n.startswith(('model.layers.4.', 'model.layers.5.')) for n in names))
        self.assertEqual(len(params), sum(1 for _ in model.model.layers[4].parameters()) * 2)
        model.train()
        loss = model(self.ids, use_cache=False, labels=self.ids).loss
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in params))
        self.assertTrue(all(p.grad is None for p in model.model.layers[3].parameters()))
        self.assertIsNone(model.model.embed_tokens.weight.grad)
        # Reference under the switch is the original model, also after the layers moved.
        with torch.no_grad():
            for p in params:
                p.add_(0.1 * torch.randn_like(p))
        model.eval()
        with model.disable_adapter():
            self.assertTrue(torch.allclose(self.logits(model), self.logits(self.original), atol=1e-5))

    def test_save_and_load_roundtrip(self):
        model = self.target
        common.full_layer_switch(model, [4, 5])
        with torch.no_grad():
            for p in model.model.layers[4].parameters():
                p.add_(0.3)
        trained = self.logits(model)
        with tempfile.TemporaryDirectory() as d:
            common.save_full_layers(model, d, dict(step=1))
            self.assertTrue((Path(d) / common.FULL_LAYERS_FILE).exists())
            fresh = copy.deepcopy(self.original)
            common.load_full_layers(fresh, d)
            self.assertTrue(torch.allclose(self.logits(fresh), trained))
            with fresh.disable_adapter():
                self.assertTrue(torch.allclose(self.logits(fresh), self.logits(self.original)))
            self.assertTrue(torch.allclose(self.logits(fresh), trained))


if __name__ == '__main__':
    unittest.main()
