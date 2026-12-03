"""guarded-rl-v1 (line 16): sampler through PEFT, reward math, loss pieces, graders, data prep, checkpoints, train loop.

CPU only: tiny random Qwen3 target (6 layers, float32) with a tiny LoRA on its last two layers (as layers 34-35 of
Qwen3-4B) and the tiny DFlash drafter of tests/test_levers.py (taps 1 and 3, block 4). The graders of the train-loop
tests are stubs; the grader tests use the real graders (MBPP needs bwrap).
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))
from transformers import GenerationConfig
from peft import LoraConfig, PeftModel, get_peft_model

import common
import grl_data as GD
import grl_reward as R
import guarded_rl as G
import levers
import ov_t_sampler
from test_levers import tiny_models, VOCAB

STOP, PAD = 48, 0
STOPS = list(range(40, 60))   # train-loop tests: 20 stop ids, so most tiny-model samples end within max_new
MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
LORA_LAYERS = [4, 5]
HAS_BWRAP = shutil.which('bwrap') is not None
DATA_OUT = common.DATA / 'guarded-rl-v1'


def tiny_base(seed=7):
    torch.manual_seed(seed)
    target, draft = tiny_models()
    target.requires_grad_(False)
    return target, draft


def tiny_peft(target, b_scale=0.5, seed=11):
    model = get_peft_model(target, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=MODULES,
                                              layers_to_transform=LORA_LAYERS, layers_pattern='layers'))
    if b_scale:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if 'lora_B' in n:
                    p.copy_(torch.randn(p.shape, generator=g) * b_scale)
    return model.eval()


def stub_pass(row, text):
    """Deterministic stub grader: about half of the texts pass."""
    return dict(passed=sum(map(ord, text)) % 2 == 0, status='stub')


STUBS = {d: stub_pass for d in R.DOMAINS}


def decode(ids):
    return ' '.join(str(int(t)) for t in ids)


def tiny_builder(graders=STUBS):
    def build(cfg, adapter, trainable=True):
        target, draft = tiny_base()
        model = tiny_peft(target)
        params = [p for p in model.parameters() if p.requires_grad]
        lora_cfg = G.lora_config_of(model)
        G.check_lora_only(model, params, lora_cfg)
        return G.Env(model, draft, levers.draft_meta(draft), decode, cfg['pad_id'], params, lora_cfg,
                     graders=graders)
    return build


def write_tiny_data(folder, n_train=(5, 4, 3), n_dev=2, seed=3):
    g = torch.Generator().manual_seed(seed)
    folder.mkdir(parents=True, exist_ok=True)
    train, dev = [], []
    for d, n in zip(R.DOMAINS, n_train):
        for i in range(n + n_dev):
            ids = torch.randint(1, VOCAB - 2, (3 + i % 4,), generator=g).tolist()
            ids = [t if t != STOP else STOP + 1 for t in ids]
            row = dict(id=f'{d}:{i}', domain=d, turn=f'{d} {i}', input_ids=ids, prompt_tokens=len(ids),
                       grader=dict(answer='1'), source={})
            (dev if i < n_dev else train).append(row)
    (folder / 'train.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in train))
    (folder / 'dev.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in dev))
    (folder / 'manifest.json').write_text(json.dumps(dict(generated='test')))
    return train, dev


def tiny_cfg(tmp, **kw):
    cfg = G.load_config()
    cfg.update(data_dir=str(tmp / 'data'), train_stop_ids=STOPS, dev_stop_ids=STOPS, pad_id=PAD,
               prompts_per_step=3, samples_per_prompt=4, max_new=12, dev_max_new=10, sampler_batch=5,
               micro_tokens=40, logprob_chunk=7, score_max_tokens=200, score_max_texts=6, code_workers=2,
               stop_file=str(tmp / 'STOP'), steps=2, dev_every=2, ckpt_every=1, lr=5e-3, warmup_steps=1,
               init_adapter='none', beta=0.05)
    cfg.update(kw)
    G.check_config(cfg)
    return cfg


def read_log(log_dir):
    return [json.loads(l) for l in (Path(log_dir) / 'training-log.jsonl').read_text().splitlines() if l.strip()]


def lora_state(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if 'lora_' in n}


# ---------------------------------------------------------------- (a) sampler through the PEFT model

class SamplerThroughPeft(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target, _ = tiny_base()
        cls.model = tiny_peft(target, b_scale=0.5)
        g = torch.Generator().manual_seed(9)
        cls.prompts = [torch.randint(1, VOCAB - 2, (n,), generator=g).tolist() for n in (3, 9, 5, 12)]

    def hf_greedy(self, prompt, max_new):
        cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new, eos_token_id=[VOCAB + 5], pad_token_id=PAD)
        out = self.model.generate(input_ids=torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt),
                                  dtype=torch.long), generation_config=cfg, use_model_defaults=False)
        return out[0, len(prompt):].tolist()

    def test_greedy_sampler_on_inner_model_equals_peft_generate(self):
        inner = levers.base_of(self.model)
        self.assertTrue(any('lora_' in n for n, _ in inner.named_parameters()))
        got = ov_t_sampler.sample(inner, self.prompts, temperature=0.0, max_new=15, stop_ids=(VOCAB + 5,),
                                  pad_id=PAD)
        for p, (seq, complete) in zip(self.prompts, got):
            self.assertEqual(seq, self.hf_greedy(p, 15))
            self.assertFalse(complete)

    def test_nonzero_lora_changes_the_output(self):
        inner = levers.base_of(self.model)
        on = ov_t_sampler.sample(inner, self.prompts, temperature=0.0, max_new=15, stop_ids=(VOCAB + 5,), pad_id=PAD)
        with self.model.disable_adapter():
            off = ov_t_sampler.sample(inner, self.prompts, temperature=0.0, max_new=15, stop_ids=(VOCAB + 5,),
                                      pad_id=PAD)
            ref = [self.hf_greedy(p, 15) for p in self.prompts]
        self.assertEqual([s for s, _ in off], ref)   # adapter disabled = the base model
        self.assertNotEqual([s for s, _ in on], [s for s, _ in off])


# ---------------------------------------------------------------- (b) reward and advantage

class RewardMath(unittest.TestCase):
    def test_reward_values(self):
        self.assertEqual(R.reward(0, 3.0, 1.0), 0.0)
        self.assertEqual(R.reward(1, 1.0, 1.0), 1.0)
        self.assertAlmostEqual(R.reward(1, 2.0, 1.0), 1 + 0.6931471805599453)
        self.assertAlmostEqual(R.reward(1, 1.1, 0.5), 1 + 0.5 * 0.09531017980432493)
        self.assertEqual(R.reward(1, None, 1.0), 1.0)
        with self.assertRaises(ValueError):
            R.reward(1, 0.5, 1.0)

    def test_cut_sample_scores_zero_and_is_not_graded(self):
        calls = []
        graders = {'math': lambda row, text: calls.append(text) or dict(passed=True, status='correct')}
        text, complete = R.cut_text([5, 6, 7], [STOP], decode)
        self.assertEqual((text, complete), ('5 6 7', False))
        self.assertEqual(R.grade_sample('math', {}, text, complete, graders=graders), (0, 'cut'))
        self.assertEqual(calls, [])
        self.assertEqual(R.reward(0, 4.0, 1.0), 0.0)
        text, complete = R.cut_text([5, STOP, 7], [STOP], decode)
        self.assertEqual((text, complete), ('5', True))
        self.assertEqual(R.grade_sample('math', {}, text, complete, graders=graders), (1, 'correct'))

    def test_group_advantages(self):
        self.assertEqual(R.group_advantages([0.0] * 4), [0.0] * 4)
        self.assertEqual(R.group_advantages([1.3] * 3), [0.0] * 3)   # equal group: exact zeros
        r = [1 + 0.5, 0.0, 0.0, 1.0]
        A = R.group_advantages(r)
        self.assertEqual(A, [0.875, -0.625, -0.625, 0.375])
        self.assertAlmostEqual(sum(A), 0.0)
        flat = R.advantages([1.0, 0.0, 2.0, 2.0], 2)
        self.assertEqual(flat, [0.5, -0.5, 0.0, 0.0])
        with self.assertRaises(ValueError):
            R.advantages([1.0, 0.0, 1.0], 2)

    def test_scale_correctness_difference_is_one(self):
        # one correct sample (tpr 1) and one wrong: A = +-0.5, difference 1; 10 % tpr gives about 0.1 * lam.
        self.assertEqual(R.group_advantages([R.reward(1, 1.0, 1.0), R.reward(0, 1.0, 1.0)]), [0.5, -0.5])
        a = R.group_advantages([R.reward(1, 1.1, 2.0), R.reward(1, 1.0, 2.0)])
        self.assertAlmostEqual(a[0] - a[1], 2.0 * 0.09531017980432493)


# ---------------------------------------------------------------- (c) loss pieces

class LossPieces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target, _ = tiny_base()
        cls.model = tiny_peft(target, b_scale=0.5)
        g = torch.Generator().manual_seed(4)
        cls.seqs = [torch.randint(1, VOCAB - 2, (n,), generator=g).tolist() for n in (9, 17, 12)]
        cls.n_prompts = [3, 6, 11]

    def full_logprobs(self, model, T):
        out = []
        with torch.no_grad():
            for s, p in zip(self.seqs, self.n_prompts):
                logits = model(input_ids=torch.tensor([s])).logits[0].float() / T
                lp = logits.log_softmax(-1)[p - 1:len(s) - 1]
                out.append(lp.gather(1, torch.tensor(s[p:])[:, None])[:, 0])
        return out

    def test_chunked_logprob_equals_full_log_softmax(self):
        for T in (1.0, 0.7):
            with torch.no_grad():
                got = G.token_logprobs(self.model, self.seqs, self.n_prompts, temperature=T, chunk=5, pad_id=PAD,
                                       grad=False)
            for a, b, s, p in zip(got, self.full_logprobs(self.model, T), self.seqs, self.n_prompts):
                self.assertEqual(a.shape[0], len(s) - p)
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
        # With grad (chunk checkpointing) the values are the same.
        got = G.token_logprobs(self.model, self.seqs, self.n_prompts, temperature=1.0, chunk=4, pad_id=PAD)
        self.assertTrue(all(x.requires_grad for x in got))
        for a, b in zip(got, self.full_logprobs(self.model, 1.0)):
            torch.testing.assert_close(a.detach(), b, rtol=1e-5, atol=1e-5)

    def test_k3_is_zero_with_zero_lora_and_positive_otherwise(self):
        target, _ = tiny_base()
        zero = tiny_peft(target, b_scale=0.0)       # PEFT init: lora_B = 0
        for model, positive in ((zero, False), (self.model, True)):
            pol = G.token_logprobs(model, self.seqs, self.n_prompts, chunk=5, pad_id=PAD, grad=False)
            with torch.no_grad(), G.adapter_off(model):
                ref = G.token_logprobs(model, self.seqs, self.n_prompts, chunk=5, pad_id=PAD, grad=False)
            kl = torch.cat([G.k3(r, p) for r, p in zip(ref, pol)])
            self.assertTrue(bool((kl >= -1e-7).all()))
            if positive:
                self.assertGreater(float(kl.mean()), 1e-4)
            else:
                self.assertLess(float(kl.abs().max()), 1e-6)

    def test_gradients_reach_only_lora_params_and_lower_layers_are_not_recorded(self):
        model = self.model
        recorded = {}
        hooks = [layer.register_forward_hook(lambda m, i, o, k=k: recorded.__setitem__(
            k, (o[0] if isinstance(o, tuple) else o).requires_grad))
            for k, layer in enumerate(levers.base_of(model).model.layers)]
        try:
            model.zero_grad(set_to_none=True)
            model.train()
            with torch.no_grad(), G.adapter_off(model):
                ref = G.token_logprobs(model, self.seqs, self.n_prompts, chunk=5, pad_id=PAD, grad=False)
            pol = G.token_logprobs(model, self.seqs, self.n_prompts, chunk=5, pad_id=PAD)  # the hooks see this pass
            loss, _, _, n = G.micro_loss(pol, ref, [0.7, -0.2, 0.0], 0.05, 100)
            loss.backward()
        finally:
            for h in hooks:
                h.remove()
            model.eval()
        self.assertEqual(n, sum(len(s) - p for s, p in zip(self.seqs, self.n_prompts)))
        self.assertEqual(recorded, {0: False, 1: False, 2: False, 3: False, 4: True, 5: True})
        with_grad = [n for n, p in model.named_parameters() if p.grad is not None]
        self.assertTrue(with_grad)
        self.assertTrue(all('lora_' in n and any(f'.layers.{i}.' in n for i in LORA_LAYERS) for n in with_grad))
        self.assertGreater(sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if p.grad is not None),
                           0.0)
        model.zero_grad(set_to_none=True)

    def test_loss_is_zero_when_advantages_are_zero_and_beta_is_zero(self):
        pol = G.token_logprobs(self.model, self.seqs, self.n_prompts, chunk=5, pad_id=PAD)
        loss, pg, kl, _ = G.micro_loss(pol, None, [0.0, 0.0, 0.0], 0.0, 50)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(loss.requires_grad)
        self.assertEqual((pg, kl), (0.0, 0.0))

    def test_loss_formula(self):
        pol = [torch.tensor([-1.0, -2.0]), torch.tensor([-0.5])]
        ref = [torch.tensor([-1.5, -2.0]), torch.tensor([-0.25])]
        kl = sum(float((torch.exp(r - p) - (r - p) - 1).sum()) for r, p in zip(ref, pol))
        loss, pg, kl_sum, n = G.micro_loss(pol, ref, [2.0, -1.0], 0.1, 8)
        self.assertAlmostEqual(pg, -(2.0 * -3.0) - (-1.0 * -0.5))
        self.assertAlmostEqual(kl_sum, kl, places=6)
        self.assertAlmostEqual(float(loss), (pg + 0.1 * kl) / 8, places=6)
        self.assertEqual(n, 3)

    def test_train_on_skips_the_update_without_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = tiny_builder()(tiny_cfg(Path(tmp)), None)
        before = lora_state(env.model)
        opt = torch.optim.AdamW(env.params, lr=1e-2)
        rows = [dict(input_ids=[3, 4, 5])]
        samples = [dict(k=0, output_ids=[7, 8, STOP], adv=0.0) for _ in range(2)]
        stats = G.train_on(env, opt, rows, samples, dict(G.load_config(), kl_ref='none', temperature=1.0,
                                                          logprob_chunk=4, micro_tokens=16), 64)
        self.assertFalse(stats['updated'])
        self.assertEqual(stats['trained_sequences'], 0)
        for n, p in lora_state(env.model).items():
            self.assertTrue(torch.equal(p, before[n]))

    def test_pack_micro_and_lr(self):
        lengths = [10, 3, 7, 12, 5, 30]
        packs = G.pack_micro(lengths, 24)
        self.assertEqual(sorted(i for p in packs for i in p), list(range(6)))
        for p in packs:
            self.assertTrue(len(p) == 1 or max(lengths[i] for i in p) * len(p) <= 24)
        for got, want in zip([G.lr_at(s, 2e-5, 5) for s in (1, 2, 5, 6, 300)], [4e-6, 8e-6, 2e-5, 2e-5, 2e-5]):
            self.assertAlmostEqual(got, want, places=15)


# ---------------------------------------------------------------- (d) graders on known rows

GSM_Q = ('Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. '
         'How many clips did Natalia sell altogether in April and May?')
GSM_A = ('Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether in '
         'April and May.\n#### 72')
MBPP_ROW = dict(task_id=817, test_setup_code='', answer=(
    'def div_of_nums(nums,m,n):\r\n result = list(filter(lambda x: (x % m == 0 or x % n == 0), nums)) \r\n'
    ' return result'), test_list=[
    'assert div_of_nums([19, 65, 57, 39, 152, 639, 121, 44, 90, 190],19,13)==[19, 65, 57, 39, 152, 190]',
    'assert div_of_nums([1, 2, 3, 5, 7, 8, 10],2,5)==[2, 5, 8, 10]',
    'assert div_of_nums([10,15,14,13,18,12,20],10,5)==[10, 15, 20]'])


class Graders(unittest.TestCase):
    def test_gsm8k(self):
        row = GD.gsm8k_grader(GSM_Q, GSM_A)
        self.assertEqual(R.grade('gsm8k', row, 'She sold 24 in May, so 48 + 24 = 72.\n\\boxed{72}')[0], 1)
        self.assertEqual(R.grade('gsm8k', row, 'The answer is \\boxed{70}.')[0], 0)
        self.assertEqual(R.grade('gsm8k', row, 'The answer is 72.'), (0, 'no-answer'))
        self.assertIsNone(GD.gsm8k_grader('q', 'no hash answer'))

    def test_math(self):
        row = GD.math_grader('So $p+a=24+28=\\boxed{52}$.')
        self.assertEqual(row, dict(answer='52'))
        self.assertEqual(R.grade('math', row, 'Thus the sum is $\\boxed{52}$.')[0], 1)
        self.assertEqual(R.grade('math', row, 'Thus the sum is $\\boxed{51}$.')[0], 0)
        frac = GD.math_grader('$\\boxed{\\frac{1}{2}}$')
        self.assertEqual(R.grade('math', frac, 'We get \\boxed{\\dfrac12}.')[0], 1)

    def test_grader_error_and_timeout_give_zero(self):
        def boom(row, text):
            raise KeyError('x')

        def slow(row, text):
            time.sleep(5)
            return dict(passed=True)
        self.assertEqual(R.grade('math', {}, 't', graders={'math': boom}), (0, 'grader-error'))
        t0 = time.time()
        self.assertEqual(R.grade('gsm8k', {}, 't', timeout_s=0.2, graders={'gsm8k': slow}), (0, 'grader-timeout'))
        self.assertLess(time.time() - t0, 2.0)
        res = R.grade_many([('math', {}, 'a', True), ('mbpp', {}, 'b', True), ('gsm8k', {}, 'c', False)],
                           graders={'math': boom, 'mbpp': boom, 'gsm8k': boom})
        self.assertEqual(res, [(0, 'grader-error'), (0, 'grader-error'), (0, 'cut')])

    @unittest.skipUnless(HAS_BWRAP, 'bwrap is not installed')
    def test_mbpp_reference_passes_and_broken_code_fails(self):
        row = GD.mbpp_grader(MBPP_ROW)
        good = 'Here is the code:\n```python\n' + MBPP_ROW['answer'].replace('\r', '') + '\n```'
        bad = '```python\ndef div_of_nums(nums, m, n):\n    return [x for x in nums if x % m == 0]\n```'
        broken = '```python\ndef div_of_nums(nums, m, n)\n    return nums\n```'
        res = R.grade_many([('mbpp', row, good, True), ('mbpp', row, bad, True), ('mbpp', row, broken, True)],
                           workers=3)
        self.assertEqual([c for c, _ in res], [1, 0, 0])
        self.assertEqual(res[2][1], 'syntax-error')


# ---------------------------------------------------------------- (e) data preparation

class DataSelection(unittest.TestCase):
    def cand(self, d, i, raw, task_id=None):
        grader = dict(task_id=task_id) if d == 'mbpp' else {}
        return dict(id=f'{d}:{i}', raw=raw, turn=raw, grader=grader, source={})

    def test_select_removes_eval_dev_and_duplicates(self):
        cands = {'math': [self.cand('math', 1, 'What is 2+2?'), self.cand('math', 2, 'Find  x, if x^2 = 4.'),
                          self.cand('math', 3, 'A new problem.'), self.cand('math', 4, 'a NEW problem!')],
                 'gsm8k': [self.cand('gsm8k', 1, 'Tom has 3 apples.'), self.cand('gsm8k', 2, 'Unique question')],
                 'mbpp': [self.cand('mbpp', 1, 'Write f.', task_id=11), self.cand('mbpp', 2, 'Write g.', task_id=700),
                          self.cand('mbpp', 3, 'write G', task_id=701)]}
        eval_texts = {'math500': {GD.norm_text('what is 2 + 2')}, 'gsm8k': {GD.norm_text('Tom has 3 apples')}}
        ids = {}
        kept, removed = GD.select(cands, eval_texts, {11}, {'math:2'}, set(), ids)
        self.assertEqual([c['id'] for c in kept['math']], ['math:3'])
        self.assertEqual(dict(removed['math']), {'eval-text': 1, 'dev-official': 1, 'duplicate': 1})
        self.assertEqual([c['id'] for c in kept['gsm8k']], ['gsm8k:2'])
        self.assertEqual([c['id'] for c in kept['mbpp']], ['mbpp:2'])
        self.assertEqual(dict(removed['mbpp']), {'eval-id': 1, 'duplicate': 1})
        self.assertEqual(ids['math']['eval-text'], ['math:1'])

    def test_split_dev_is_disjoint_and_seeded(self):
        rows = {d: [dict(id=f'{d}:{i:03d}', domain=d) for i in range(50)] for d in GD.DOMAINS}
        train, dev = GD.split_dev(rows, per_domain=8, seed=17)
        train2, dev2 = GD.split_dev(rows, per_domain=8, seed=17)
        self.assertEqual(dev, dev2)
        self.assertEqual(len(dev), 24)
        self.assertFalse({r['id'] for r in train} & {r['id'] for r in dev})
        self.assertEqual(len(train) + len(dev), 150)

    def test_formats_equal_the_official_benchmark_formats(self):
        import vd_v1_fullset as F
        D = F.official().DATASETS
        self.assertEqual(GD.gsm8k_turn(GSM_Q), D['gsm8k']['format']({'question': GSM_Q, 'answer': GSM_A}))
        self.assertEqual(GD.math_turn('Find $x$.'), D['math500']['format']({'problem': 'Find $x$.'}))
        self.assertEqual(GD.mbpp_turn('Write a function.'), D['mbpp']['format']({'prompt': 'Write a function.'}))


@unittest.skipUnless((DATA_OUT / 'train.jsonl').is_file() and (DATA_OUT / 'dev.jsonl').is_file(),
                     'run scripts/grl_data.py prepare first')
class PreparedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = G.read_jsonl(DATA_OUT / 'train.jsonl')
        cls.dev = G.read_jsonl(DATA_OUT / 'dev.jsonl')
        cls.manifest = json.loads((DATA_OUT / 'manifest.json').read_text())

    def test_train_and_dev_disjoint_and_dev_balanced(self):
        self.assertFalse({r['id'] for r in self.train} & {r['id'] for r in self.dev})
        norm = lambda r: GD.norm_text(r['turn'])  # noqa: E731
        self.assertFalse({norm(r) for r in self.train} & {norm(r) for r in self.dev})
        for d in GD.DOMAINS:
            self.assertEqual(sum(r['domain'] == d for r in self.dev), 32)
        self.assertTrue(all(r['prompt_tokens'] == len(r['input_ids']) <= 400 for r in self.train + self.dev))
        for name in ('train.jsonl', 'dev.jsonl'):
            self.assertEqual(hashlib.sha256((DATA_OUT / name).read_bytes()).hexdigest(),
                             self.manifest['outputs'][name]['sha256'])

    def test_no_overlap_with_eval_sets(self):
        texts, mbpp_ids, _ = GD.eval_references()
        all_eval = set().union(*texts.values())
        dev_ids, dev_texts, n = GD.dev_official(common.DATA / 'fresh-pools')
        self.assertEqual(n, 48)
        for r in self.train + self.dev:
            raw = r['turn'][:-len(GD.SUFFIX)] if r['domain'] != 'mbpp' else r['turn']
            self.assertNotIn(GD.norm_text(raw), all_eval, r['id'])
            self.assertNotIn(GD.norm_text(raw), dev_texts, r['id'])
            self.assertNotIn(r['id'], dev_ids)
            if r['domain'] == 'mbpp':
                self.assertNotIn(r['grader']['task_id'], mbpp_ids)

    def test_prompt_ids_equal_the_eval_prompt_builder(self):
        import vd_v1_correctness as C
        import vd_v1_fullset as F
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
        B = F.official()
        for d in GD.DOMAINS:
            r = next(x for x in self.train if x['domain'] == d)
            p = F.build_prompts(tok, d, [r['turn']])[0]
            self.assertEqual(r['input_ids'], p['input_ids'][0].tolist())
            # The hash that the 3090 full-set harness records and checks for an eval prompt.
            self.assertEqual(C.input_hash(tok, r['turn']), p['input_hash'])
            text = B._apply_chat_template(tok, [{'role': 'user', 'content': r['turn']}], False)
            self.assertTrue(text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'))
            self.assertEqual(r['input_ids'], tok.encode(text))
        math_row = next(x for x in self.train if x['domain'] == 'math')
        self.assertTrue(math_row['turn'].endswith(GD.SUFFIX))


# ---------------------------------------------------------------- (f, g) the train loop, checkpoints, resume

class TrainLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='grl-test-'))
        write_tiny_data(self.tmp / 'data')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_train(self, cfg, name, builder=None):
        out, log_dir = self.tmp / name / 'out', self.tmp / name / 'logs'
        code = G.train(cfg, out, log_dir, name, builder=builder or tiny_builder(), check_memory=False)
        return code, out, log_dir

    def test_one_step_end_to_end(self):
        cfg = tiny_cfg(self.tmp, steps=1, dev_every=1, ckpt_every=1)
        start = lora_state(tiny_builder()(cfg, None).model)
        code, out, log_dir = self.run_train(cfg, 'one')
        self.assertEqual(code, 0)
        recs = read_log(log_dir)
        train = [r for r in recs if r['kind'] == 'train']
        dev = [(r['step'], r['tag']) for r in recs if r['kind'] == 'dev']
        self.assertEqual(len(train), 1)
        self.assertEqual(dev, [(0, 'base'), (0, 'policy'), (1, 'policy')])
        t = train[0]
        for key in ('reward_mean', 'pass_math', 'pass_gsm8k', 'pass_mbpp', 'tpr_mean', 'tpr_mean_correct',
                    'len_mean', 'cut_rate', 'grader_errors', 'kl_mean', 'grad_norm', 'seconds_sample',
                    'seconds_grade', 'seconds_score', 'seconds_train', 'lr', 'time'):
            self.assertIn(key, t)
        self.assertTrue(t['time'].endswith('IST'))
        self.assertEqual(t['n_math'] + t['n_gsm8k'] + t['n_mbpp'], 12)
        self.assertTrue(t['updated'])
        self.assertGreater(t['grad_norm'], 0.0)
        self.assertGreater(t['kl_mean'], 0.0)
        # The policy-gradient path runs: complete samples, mixed correctness, non-zero advantages.
        self.assertLess(t['cut_rate'], 0.5)
        self.assertGreater(t['pass_all'], 0.0)
        self.assertLess(t['pass_all'], 1.0)
        self.assertGreater(t['adv_abs_mean'], 0.0)
        self.assertNotEqual(t['pg_term'], 0.0)
        self.assertIsNotNone(t['tpr_mean_correct'])
        for name in ('adapter_config.json', 'adapter_model.safetensors', 'training-record.json'):
            self.assertTrue((out / name).is_file(), name)
        for sub in ('dev-0', 'dev-1', 'ckpt-latest'):
            self.assertTrue((out / sub / 'adapter_model.safetensors').is_file(), sub)
        self.assertTrue((log_dir / 'dev' / 'dev-0-base.jsonl').is_file())
        record = json.loads((out / 'training-record.json').read_text())
        self.assertEqual(record['optimizer_steps'], 1)
        self.assertEqual(record['trainable_parameters'], sum(v.numel() for v in start.values()))
        # The adapter changed, and a completed run is not written again.
        target, _ = tiny_base()
        loaded = PeftModel.from_pretrained(target, str(out))
        after = lora_state(loaded)
        self.assertEqual(set(after), set(start))
        self.assertTrue(any(not torch.equal(after[n], start[n]) for n in start))
        self.assertEqual(self.run_train(cfg, 'one')[0], 0)
        self.assertEqual(len([r for r in read_log(log_dir) if r['kind'] == 'train']), 1)

    def test_stop_file_resume_equals_an_uninterrupted_run(self):
        cfg = tiny_cfg(self.tmp, steps=4, dev_every=2, ckpt_every=1)
        stop = Path(cfg['stop_file'])
        real = G.rollout_step

        def stop_in_step_2(env, rows, cfg_, step):
            out = real(env, rows, cfg_, step)
            if step == 2:
                stop.write_text('stop\n')   # the run ends after this step
            return out
        with mock.patch.object(G, 'rollout_step', stop_in_step_2):
            code, out, log_dir = self.run_train(cfg, 'resumed')
        self.assertEqual(code, 0)
        self.assertFalse(stop.exists())
        state = torch.load(out / 'ckpt-latest' / 'state.pt', weights_only=False)
        self.assertEqual(state['step'], 2)
        self.assertEqual(state['dev_steps'], [0, 2])
        self.assertFalse((out / 'training-record.json').exists())
        self.assertEqual(sum(state['cursor']['drawn'].values()), 6)
        code, out, log_dir = self.run_train(cfg, 'resumed')
        self.assertEqual(code, 0)
        code2, out2, log_dir2 = self.run_train(cfg, 'straight')
        self.assertEqual(code2, 0)
        a = [r for r in read_log(log_dir) if r['kind'] == 'train']
        b = [r for r in read_log(log_dir2) if r['kind'] == 'train']
        self.assertEqual([r['step'] for r in a], [1, 2, 3, 4])
        self.assertEqual([r['prompt_ids'] for r in a], [r['prompt_ids'] for r in b])
        self.assertEqual([r['drawn'] for r in a], [r['drawn'] for r in b])
        self.assertEqual([r['reward_mean'] for r in a], [r['reward_mean'] for r in b])
        dev_a = [(r['step'], r['tag']) for r in read_log(log_dir) if r['kind'] == 'dev']
        self.assertEqual(dev_a, [(0, 'base'), (0, 'policy'), (2, 'policy'), (4, 'policy')])
        target, _ = tiny_base()
        wa = lora_state(PeftModel.from_pretrained(target, str(out)))
        target, _ = tiny_base()
        wb = lora_state(PeftModel.from_pretrained(target, str(out2)))
        for n in wa:
            torch.testing.assert_close(wa[n], wb[n], rtol=1e-5, atol=1e-6)

    def test_resume_refuses_a_changed_method(self):
        cfg = tiny_cfg(self.tmp, steps=1, ckpt_every=1, dev_every=0)
        stop = Path(cfg['stop_file'])

        def stopping(row, text):
            stop.write_text('stop\n')
            return stub_pass(row, text)
        code, out, _ = self.run_train(cfg, 'changed', tiny_builder({d: stopping for d in R.DOMAINS}))
        self.assertEqual(code, 0)
        self.assertTrue((out / 'ckpt-latest' / 'state.pt').is_file())
        if stop.exists():
            stop.unlink()
        self.assertEqual(self.run_train(dict(cfg, lam=2.0), 'changed')[0], G.EXIT_BAD_CONFIG)

    def test_oom_saves_the_last_finished_step_and_exits_75(self):
        cfg = tiny_cfg(self.tmp, steps=3, dev_every=0, ckpt_every=0)
        real = G.train_on
        n = {'calls': 0}

        def flaky(*args, **kw):
            n['calls'] += 1
            if n['calls'] == 2:
                raise torch.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB')
            return real(*args, **kw)
        with mock.patch.object(G, 'train_on', flaky):
            code, out, log_dir = self.run_train(cfg, 'oom')
        self.assertEqual(code, G.EXIT_OOM)
        state = torch.load(out / 'ckpt-latest' / 'state.pt', weights_only=False)
        self.assertEqual(state['step'], 1)
        self.assertEqual(sum(state['cursor']['drawn'].values()), 3)
        code, out, log_dir = self.run_train(cfg, 'oom')
        self.assertEqual(code, 0)
        self.assertEqual([r['step'] for r in read_log(log_dir) if r['kind'] == 'train'], [1, 2, 3])

    def test_saved_adapter_loads_with_the_eval_loader(self):
        import numpy as np
        import random
        import vd_v1_fullset as F
        cfg = tiny_cfg(self.tmp, steps=1, dev_every=0, ckpt_every=0)
        code, out, _ = self.run_train(cfg, 'evalload')
        self.assertEqual(code, 0)
        target, _ = tiny_base()
        trained = PeftModel.from_pretrained(target, str(out)).eval()
        ids = torch.tensor([[5, 9, 22, 31, 7, 60, 2]])

        def fake_from_pretrained(*args, **kw):
            base, _ = tiny_base()
            base.to = lambda *a, **k: base
            return base
        flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        try:
            with mock.patch('transformers.AutoModelForCausalLM.from_pretrained', fake_from_pretrained), \
                    mock.patch('torch.cuda.set_device', lambda *a: None):
                merged = F.load_target(target_adapter=out)
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.set_rng_state(rng[2])
        self.assertFalse(any('lora_' in n for n, _ in merged.named_parameters()))
        with torch.no_grad():
            torch.testing.assert_close(merged(input_ids=ids).logits, trained(input_ids=ids).logits,
                                       rtol=1e-4, atol=1e-5)
        cfg_file = json.loads((out / 'adapter_config.json').read_text())
        self.assertEqual(cfg_file['layers_to_transform'], LORA_LAYERS)
        self.assertEqual(cfg_file['r'], 4)

    def test_stop_file_before_start_does_nothing(self):
        cfg = tiny_cfg(self.tmp)
        Path(cfg['stop_file']).write_text('stop\n')
        code, out, log_dir = self.run_train(cfg, 'pre-stop')
        self.assertEqual(code, 0)
        self.assertFalse(out.exists())


# ---------------------------------------------------------------- cursor, config, estimate, dry run

class CursorAndCommands(unittest.TestCase):
    def rows(self, n=(7, 5, 3)):
        return [dict(id=f'{d}:{i:02d}', domain=d) for d, k in zip(R.DOMAINS, n) for i in range(k)]

    def test_mix_epochs_and_state(self):
        mix = {'math': 0.4, 'gsm8k': 0.35, 'mbpp': 0.25}
        c = G.Cursor(self.rows(), mix, 17)
        drawn = c.draw(8 * 25)
        for d in R.DOMAINS:
            self.assertLessEqual(abs(c.drawn[d] - mix[d] * 200), 1.0)
        mbpp = [r['id'] for r in drawn if r['domain'] == 'mbpp']
        self.assertEqual(sorted(mbpp[:3]), ['mbpp:00', 'mbpp:01', 'mbpp:02'])   # one epoch = each row once
        self.assertEqual(sorted(mbpp[3:6]), ['mbpp:00', 'mbpp:01', 'mbpp:02'])
        self.assertGreater(len({tuple(mbpp[i:i + 3]) for i in range(0, 30, 3)}), 1)   # a new shuffle per epoch
        a = G.Cursor(self.rows(), mix, 17)
        a.draw(13)
        b = G.Cursor(self.rows(), mix, 17)
        b.load_state_dict(json.loads(json.dumps(a.state_dict())))
        self.assertEqual([r['id'] for r in a.draw(20)], [r['id'] for r in b.draw(20)])

    def test_dev_subset_round_robin(self):
        rows = [dict(id=f'{d}{i}', domain=d) for d in R.DOMAINS for i in range(4)]
        self.assertEqual([r['id'] for r in G.dev_subset(rows, 8)],
                         ['math0', 'gsm8k0', 'mbpp0', 'math1', 'gsm8k1', 'mbpp1', 'math2', 'gsm8k2'])
        self.assertEqual(len(G.dev_subset(rows, None)), 12)

    def test_config_defaults_and_set(self):
        cfg = G.load_config()
        self.assertEqual((cfg['prompts_per_step'], cfg['samples_per_prompt'], cfg['temperature'], cfg['max_new']),
                         (8, 8, 1.0, 2048))
        self.assertEqual((cfg['lam'], cfg['beta'], cfg['lr'], cfg['warmup_steps'], cfg['adam_betas']),
                         (1.0, 0.02, 2e-5, 5, [0.9, 0.99]))
        self.assertEqual((cfg['steps'], cfg['dev_every'], cfg['ckpt_every'], cfg['sampler_batch']), (300, 25, 25, 16))
        self.assertEqual(cfg['domain_mix'], {'math': 0.4, 'gsm8k': 0.35, 'mbpp': 0.25})
        cfg = G.load_config(overrides=['max_new=256', 'kl_ref="none"', 'dev_limit=8'])
        self.assertEqual((cfg['max_new'], cfg['kl_ref'], cfg['dev_limit']), (256, 'none', 8))
        with self.assertRaises(SystemExit):
            G.load_config(overrides=['no_such_key=1'])

    def test_estimate_numbers(self):
        e = G.memory_estimate(G.load_config(), [16, 32])
        self.assertEqual(e['kv_per_token_kib'], 144.0)          # 36 layers x K,V x 8 heads x 128 x 2 bytes
        self.assertEqual(e['lora_params'], 7_340_032)           # r64 on all linear modules of 2 layers
        self.assertAlmostEqual(e['rows'][0]['kv_buffer_gib'], 16 * 2448 * 144 * 1024 / 2**30)
        self.assertLess(e['rows'][0]['peak_gib'], e['rows'][1]['peak_gib'])

    def test_dry_run_prints_the_plan(self):
        tmp = Path(tempfile.mkdtemp(prefix='grl-dry-'))
        try:
            write_tiny_data(tmp / 'data')
            cfg = tiny_cfg(tmp)
            import io
            from contextlib import redirect_stdout
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(G.cmd_dry_run(None, cfg), 0)
            text = buf.getvalue()
            self.assertIn('step 1 prompts (P 3)', text)
            self.assertIn('C = P*G*max_new = 144', text)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
