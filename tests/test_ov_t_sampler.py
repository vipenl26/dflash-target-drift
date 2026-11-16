"""Fast Qwen3 sampler (overnight 2026-10-29): greedy tokens equal HF generate with left padding (CPU, tiny model)."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from transformers import Qwen3Config, Qwen3ForCausalLM, GenerationConfig

import ov_t_sampler as S

VOCAB, PAD, STOP = 101, 100, 7


def tiny():
    torch.manual_seed(5)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                      num_attention_heads=8, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=True, attn_implementation='sdpa')
    return Qwen3ForCausalLM(cfg).eval()


class Sampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny()
        g = torch.Generator().manual_seed(9)
        cls.prompts = [torch.randint(10, VOCAB - 1, (n,), generator=g).tolist() for n in (3, 9, 5, 12, 7, 4)]

    def hf_greedy(self, prompt, max_new, stops):
        cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new, eos_token_id=list(stops), pad_token_id=PAD)
        out = self.model.generate(input_ids=torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
                                  generation_config=cfg, use_model_defaults=False)
        seq = out[0, len(prompt):].tolist()
        for k, t in enumerate(seq):
            if t in stops:
                return seq[:k + 1], True
        return seq, False

    def test_greedy_equals_hf_generate_without_stops(self):
        got = S.sample(self.model, self.prompts, temperature=0.0, max_new=20, stop_ids=(STOP,) if False else (VOCAB + 5,),
                       pad_id=PAD)
        for p, (seq, complete) in zip(self.prompts, got):
            ref, ref_complete = self.hf_greedy(p, 20, (VOCAB + 5,))
            self.assertEqual(seq, ref)
            self.assertFalse(complete)
            self.assertEqual(len(seq), 20)

    def test_greedy_equals_hf_with_stops_and_compaction(self):
        # Pick as stop ids tokens that the greedy outputs reach at different steps, so rows finish at different times.
        free = S.sample(self.model, self.prompts, temperature=0.0, max_new=25, stop_ids=(VOCAB + 5,), pad_id=PAD)
        stops = tuple(sorted({seq[k] for (seq, _), k in zip(free, (3, 6, 10))}))
        got = S.sample(self.model, self.prompts, temperature=0.0, max_new=25, stop_ids=stops, pad_id=PAD,
                       compact_frac=0.01)
        n_complete = 0
        for p, (seq, complete) in zip(self.prompts, got):
            ref, ref_complete = self.hf_greedy(p, 25, stops)
            self.assertEqual(seq, ref)
            self.assertEqual(complete, ref_complete)
            n_complete += complete
        self.assertGreaterEqual(n_complete, 2)

    def test_sampling_is_seeded_and_varies(self):
        a = S.sample(self.model, [self.prompts[0]] * 4, temperature=1.0, max_new=12, stop_ids=(VOCAB + 5,), pad_id=PAD, seed=3)
        b = S.sample(self.model, [self.prompts[0]] * 4, temperature=1.0, max_new=12, stop_ids=(VOCAB + 5,), pad_id=PAD, seed=3)
        self.assertEqual(a, b)
        self.assertGreater(len({tuple(s) for s, _ in a}), 1)


if __name__ == '__main__':
    unittest.main()
