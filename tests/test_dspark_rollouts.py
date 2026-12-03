"""DSpark drafter-led rollouts (2026-11-23, docs/dspark-rollouts-plan-2026-11-23.md), CPU only.

1. dspark_generate without a hook is lossless: the output equals plain greedy decoding of the target
   (oracle drafter that is right for a random prefix of each block, and a real tiny DSparkDraft).
2. dspark_generate and speculative_dspark make the same rounds (same drafts, same accept counts).
3. A strict AdmissionHook gives the same output and rounds as no hook.
4. FreeHook through dspark_generate equals free_rollout_compare.free_decode (the 26c free-run decoder).
5. An open rule that admits every gap (no loop guard) equals FreeHook.
6. The loop guard on a 7-draft block: hand-made logits, the veto stops the walk at the repeat.
7. vd_v1_fullset.generate_one (the collector's call and checks) runs with dspark_generate and both hooks.
8. dr_v1_collect: --drafter-kind dspark settings, sample mode refused, dflash settings unchanged, dry run.
"""
from pathlib import Path
import argparse
import io
import sys
import unittest
from contextlib import redirect_stdout

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
MODEL_DIR = Path('/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7')

import admission as ADM
import dr_v1_collect as C
import dspark_model as D
from dspark_speculation import dspark_generate, speculative_dspark

torch.set_num_threads(2)
NEVER = 10 ** 6  # a stop id that the tiny models never produce


def tiny_config(layers=2, **over):
    from transformers import Qwen3Config
    c = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1e6,
                    max_position_embeddings=512, layer_types=['full_attention'] * layers)
    extra = dict(block_size=7, mask_token_id=96, target_layer_ids=[0, 2, 3], num_anchors=8, markov_rank=8,
                 markov_head_type='vanilla', enable_confidence_head=True, confidence_head_with_markov=True,
                 num_target_layers=4)
    extra.update(over)
    for k, v in extra.items():
        setattr(c, k, v)
    c._attn_implementation = 'sdpa'
    return c


def tiny_pair(seed=0, scale=0.5):
    """A 4-layer tiny Qwen3 target and a tiny DSparkDraft that reads its layers 0, 2, 3."""
    from transformers import Qwen3ForCausalLM
    torch.manual_seed(seed)
    target = Qwen3ForCausalLM(tiny_config(layers=4)).eval()
    draft = D.DSparkDraft(tiny_config()).eval()
    with torch.no_grad():
        for p in draft.parameters():
            p.normal_(0, scale)
    return target, draft


def greedy(target, ids, new):
    with torch.no_grad():
        return target.generate(ids, max_new_tokens=new, do_sample=False, min_new_tokens=new,
                               pad_token_id=0, eos_token_id=None)


class OracleDraft:
    """Right for a random prefix of each block, then wrong; bypasses the network (as tests/test_dspark.py)."""

    def __init__(self, reference, block_size, vocab, seed=0):
        self.reference, self.block_size, self.vocab = reference, block_size, vocab
        self.mask_token_id = vocab - 1
        self.g = torch.Generator().manual_seed(seed)
        self.right = []

    def target_features(self, hidden_states):
        return hidden_states[1]

    def propose(self, context, current, start, positions, cache):
        truth = self.reference[0, start + 1:start + 1 + self.block_size]
        truth = torch.cat([truth, torch.zeros(self.block_size - len(truth), dtype=torch.long)])
        j = int(torch.randint(0, self.block_size + 1, (1,), generator=self.g))
        self.right.append(j)
        out = truth.clone()
        out[j:] = (truth[j:] + 1) % (self.vocab - 1)
        return out[None], None


def run(target, draft, ids, new, hook=None, stops=(NEVER,)):
    return dspark_generate(draft, target, ids, new, list(stops), 0.0, return_stats=True, admission=hook)


class LosslessTest(unittest.TestCase):
    def test_oracle_drafter_equals_greedy(self):
        from transformers import Qwen3ForCausalLM
        torch.manual_seed(1)
        target = Qwen3ForCausalLM(tiny_config(layers=4)).eval()
        ids = torch.randint(0, 90, (1, 9))
        new = 60
        ref = greedy(target, ids, new + 10)
        draft = OracleDraft(ref, 7, 97)
        res = run(target, draft, ids, new)
        self.assertTrue(torch.equal(res.output_ids, ref[:, :ids.shape[1] + new]))
        self.assertEqual(res.num_output_tokens, new)
        self.assertEqual(res.acceptance_lengths, [j + 1 for j in draft.right[:len(res.acceptance_lengths)]])
        self.assertTrue(any(n == 8 for n in res.acceptance_lengths))
        self.assertTrue(any(n == 1 for n in res.acceptance_lengths))

    def test_real_tiny_drafter_equals_greedy_and_speculative_dspark(self):
        target, draft = tiny_pair(seed=3)
        ids = torch.randint(0, 90, (1, 11))
        new = 50
        res = run(target, draft, ids, new)
        self.assertTrue(torch.equal(res.output_ids, greedy(target, ids, new)))
        # the 20 Nov decoder: the same propose calls, so the same accept counts; it leaves out the last bonus token
        out_spec, blocks = speculative_dspark(target, draft, ids, new, torch.tensor([NEVER]))
        self.assertEqual([b['committed_tokens'] for b in blocks], res.acceptance_lengths)
        self.assertTrue(torch.equal(out_spec, res.output_ids[:, :out_spec.shape[1]]))

    def test_stop_id_cuts_output(self):
        target, draft = tiny_pair(seed=4)
        ids = torch.randint(0, 90, (1, 9))
        ref = greedy(target, ids, 40)
        n = ids.shape[1]
        stop = int(ref[0, n + 13])
        first = int((ref[0, n:] == stop).nonzero()[0])
        res = run(target, draft, ids, 40, stops=(stop,))
        self.assertTrue(torch.equal(res.output_ids, ref[:, :n + first + 1]))

    def test_refuses_sampling_and_wrong_block(self):
        target, draft = tiny_pair()
        ids = torch.randint(0, 90, (1, 5))
        with self.assertRaises(ValueError):
            dspark_generate(draft, target, ids, 8, [NEVER], 0.7)
        with self.assertRaises(ValueError):
            dspark_generate(draft, target, ids, 8, [NEVER], 0.0, block_size=16)
        with self.assertRaises(ValueError):
            dspark_generate(draft, target, ids, 8, [96], 0.0)  # the mask id


class HookTest(unittest.TestCase):
    def test_strict_hook_equals_no_hook(self):
        target, draft = tiny_pair(seed=5)
        ids = torch.randint(0, 90, (1, 10))
        plain = run(target, draft, ids, 48)
        hook = ADM.AdmissionHook(ADM.AdmissionConfig.strict())
        strict = run(target, draft, ids, 48, hook)
        self.assertTrue(torch.equal(plain.output_ids, strict.output_ids))
        self.assertEqual(plain.acceptance_lengths, strict.acceptance_lengths)
        self.assertEqual([r['accepted'] + 1 for r in hook.rounds], strict.acceptance_lengths)

    def test_free_hook_equals_free_decode(self):
        import free_rollout_compare as FR
        target, draft = tiny_pair(seed=6)
        ids = torch.randint(0, 90, (1, 10))
        new = 60
        hook = C.FreeHook()
        res = run(target, draft, ids, new, hook)

        def propose(hidden, tokens, start, positions, dc):
            return draft.propose(hidden, tokens[:, start], start, positions, dc)[0]
        out, rounds, drafted, matches = FR.free_decode(target, propose, draft.target_features, 7, ids, new,
                                                       torch.tensor([NEVER]), draft.mask_token_id)
        self.assertEqual(res.output_ids[0, ids.shape[1]:].tolist(), out)
        self.assertEqual(len(res.acceptance_lengths), rounds)
        self.assertTrue(all(n == 8 for n in res.acceptance_lengths))
        self.assertTrue(all(r['accepted'] == 7 for r in hook.rounds))

    def test_open_rule_without_guard_equals_free(self):
        target, draft = tiny_pair(seed=7)
        ids = torch.randint(0, 90, (1, 10))
        free = run(target, draft, ids, 40, C.FreeHook())
        cfg = ADM.AdmissionConfig.from_file(ROOT / 'configs/vd-v1/relax-ginf-k0-lg8.json')
        cfg.loop_guard = 0
        hook = ADM.AdmissionHook(cfg)
        opened = run(target, draft, ids, 40, hook)
        self.assertTrue(torch.equal(free.output_ids, opened.output_ids))
        self.assertGreater(sum(len(r['admissions']) for r in hook.rounds), 0)

    def test_new_rule_file(self):
        cfg = ADM.AdmissionConfig.from_file(ROOT / 'configs/vd-v1/relax-ginf-k0-lg8.json')
        self.assertEqual((cfg.max_gap, cfg.k_min, cfg.loop_guard, cfg.per_block), (1000.0, 0, 8, 16))
        self.assertEqual(cfg.name, 'relax-ginf-k0-lg8')
        self.assertGreaterEqual(cfg.budget_base, 10 ** 9)

    def test_loop_guard_on_a_7_draft_block(self):
        V = 20
        block = torch.tensor([[3, 5, 5, 5, 5, 5, 5, 5]])
        logits = torch.zeros(1, 8, V)
        logits[0, :, 7] = 5.0  # the target argmax is 7 everywhere, so each draft 5 is a mismatch (gap 5 nats)
        posterior = logits.argmax(-1)
        cfg = ADM.AdmissionConfig.from_file(ROOT / 'configs/vd-v1/relax-ginf-k0-lg8.json')
        hook = ADM.AdmissionHook(cfg)
        # history [3]: admitting t=0 gives [3,5], t=1 [3,5,5]; t=2 makes 5,5,5 (period 1, 3 copies): veto
        self.assertEqual(hook(logits, block, posterior, None, start=0), 2)
        self.assertEqual(hook.rounds[-1]['vetoed'], 1)
        cfg.loop_guard = 0
        self.assertEqual(ADM.AdmissionHook(cfg)(logits, block, posterior, None, start=0), 7)
        cfg.max_gap = 4.0  # the gap 5 is above the limit: nothing admitted
        self.assertEqual(ADM.AdmissionHook(cfg)(logits, block, posterior, None, start=0), 0)


class CollectorDecodeTest(unittest.TestCase):
    def _decode(self, mode, cfg=None):
        target, draft = tiny_pair(seed=8)
        decode = C.make_dflash_decode(mode, target, draft, cfg=cfg, generate=dspark_generate, max_new_tokens=40,
                                      stop_ids=(NEVER,), block_size=8)
        row = dict(input_ids=torch.randint(0, 90, (12,)).tolist())
        return decode(row)

    def test_delta4_record(self):
        cfg = ADM.AdmissionConfig.from_file(ROOT / 'configs/vd-v1/relax-g8-k0-open.json')
        out = self._decode('delta4', cfg)
        self.assertEqual(len(out['output_ids']), 40)
        self.assertEqual(sum(out['trace']), out['admission']['committed_tokens'])
        self.assertTrue(all(1 <= n <= 8 for n in out['trace']))
        self.assertEqual(out['rounds'], len(out['trace']))

    def test_free_record(self):
        out = self._decode('free')
        self.assertEqual(len(out['output_ids']), 40)
        self.assertTrue(all(n == 8 for n in out['trace']))
        self.assertEqual(out['free']['drafted'], 7 * out['rounds'])
        self.assertIsNotNone(out['free']['target_agreement'])


class CollectorArgsTest(unittest.TestCase):
    def args(self, *extra):
        return C.parse_args(['--mode', 'delta4', '--source-run', 'dflash5-free-pilot-v1', '--run', 'x', *extra])

    def test_dspark_settings(self):
        a = self.args('--drafter-kind', 'dspark', '--drafter', str(MODEL_DIR))
        s = C.settings(a, dict(path='p', sha256='s'), dict(file='f'))
        self.assertEqual((s['drafter_kind'], s['block_size'], s['temperature']), ('dspark', 8, 0.0))
        self.assertIn('dspark_generate', s['decoder'])

    def test_dflash_settings_unchanged(self):
        a = self.args()
        self.assertEqual(a.drafter_kind, 'dflash')
        s = C.settings(a, dict(path='p', sha256='s'), dict(file='f'))
        self.assertNotIn('drafter_kind', s)
        self.assertEqual(s['block_size'], 16)
        self.assertEqual(s['decoder'], 'admission.generate_with_admission (pinned official DFlash decoder + admission hook)')
        self.assertEqual(sorted(s), sorted(['mode', 'source_run', 'max_new_tokens', 'stop_ids', 'num_shards', 'limit',
                                            'block_size', 'temperature', 'top_p', 'seed', 'batch_prompts', 'drafter',
                                            'rule', 'experiment_id', 'decoder', 'hook']))

    def test_sample_mode_refused(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            import contextlib
            with contextlib.redirect_stderr(io.StringIO()):
                C.parse_args(['--mode', 'sample', '--drafter-kind', 'dspark'])

    def test_old_meta_still_matches(self):
        """A dflash shard meta written before 2026-11-23 (no drafter_kind key) matches the new settings."""
        import json
        import tempfile
        a = self.args()
        meta = dict(settings=C.settings(a, dict(path='p', sha256='s'), dict(file='f')), starts=[dict(t=0)])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'meta.json'
            p.write_text(json.dumps(meta))
            C.ensure_meta(p, dict(meta, starts=[dict(t=1)]))
            self.assertEqual(len(json.loads(p.read_text())['starts']), 2)
            dspark = self.args('--drafter-kind', 'dspark')
            with self.assertRaises(SystemExit):
                C.ensure_meta(p, dict(settings=C.settings(dspark, dict(path='p', sha256='s'), dict(file='f')),
                                      starts=[dict(t=2)]))

    @unittest.skipUnless((C.common.DATA / 'dflash5-free-pilot-v1' / 'prompts.jsonl').is_file(), 'pilot prompts missing')
    def test_dry_run(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = C.main(['--mode', 'delta4', '--drafter-kind', 'dspark', '--drafter', str(MODEL_DIR),
                         '--rule', 'configs/vd-v1/relax-ginf-k0-lg8.json', '--source-run', 'dflash5-free-pilot-v1',
                         '--run', 'dspark-dry-run-test', '--num-shards', '6', '--max-new-tokens', '2048', '--dry-run'])
        self.assertEqual(rc, 0)
        self.assertIn('drafter dspark', buf.getvalue())
        self.assertFalse((C.common.DATA / 'dspark-dry-run-test').exists())

    def test_drafter_info_source(self):
        info = C.drafter_info(MODEL_DIR, with_hash=False, kind='dspark')
        self.assertEqual(info['source']['repo_id'], 'deepseek-ai/dspark_qwen3_4b_block7')
        self.assertNotIn('local_dir', info['source'])
        self.assertNotIn('source', C.drafter_info(MODEL_DIR, with_hash=False))


if __name__ == '__main__':
    unittest.main()
