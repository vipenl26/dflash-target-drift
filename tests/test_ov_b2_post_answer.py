"""Overnight 2026-10-29, agent B2, arm PA-delta4: free acceptance after the graded code answer (CPU tests).

Covers admission.walk_block(free=...), admission.graded_answer_end (against scripts/ov_cpu_post_answer.py),
admission.PostAnswerHook in the official decoder (tiny models), and the harness wrapper ov_b2_pa_fullset.
"""
from pathlib import Path
import json
import random
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
from test_levers import tiny_models, VOCAB

DELTA4 = A.AdmissionConfig.delta(4, k_min=1, per_block=2, ledger=True)


def cpu_generate():
    """The official decoder with admission and the CUDA timer replaced (no GPU needed; as test_vd_v1_fullset)."""
    import time
    gen = A._build_generate_with_admission()
    getattr(gen, '__wrapped__', gen).__globals__['_cuda_time'] = time.perf_counter
    return gen


class FreeWalk(unittest.TestCase):
    def blocks(self, seed=3, count=400, n=15):
        rng = random.Random(seed)
        for _ in range(count):
            exact = [rng.random() < 0.7 for _ in range(n)]
            gap = [0.0 if e else rng.choice([0.3, 1.0, 3.5, 4.5, 9.0]) for e in exact]
            yield exact, gap

    def test_without_free_nothing_changes(self):
        for exact, gap in self.blocks():
            ledger = A.Ledger(DELTA4)
            ledger.commit(100, 1)
            a = A.walk_block(exact, gap, DELTA4, ledger=ledger)
            b = A.walk_block(exact, gap, DELTA4, ledger=ledger, free=None)
            self.assertEqual(a, b)
            self.assertNotIn('free', a)
            c = A.walk_block(exact, gap, DELTA4, ledger=ledger, free=[False] * len(exact))
            self.assertEqual(c.pop('free'), [])
            self.assertEqual(a, c)

    def test_all_free_accepts_the_whole_block(self):
        for exact, gap in self.blocks():
            w = A.walk_block(exact, gap, DELTA4, ledger=A.Ledger(DELTA4), free=[True] * len(exact))
            self.assertEqual(w['accepted'], len(exact))
            self.assertEqual(w['admissions'], [])
            self.assertEqual([f['t'] for f in w['free']], [i for i, e in enumerate(exact) if not e])

    def test_non_free_mismatch_uses_the_rule(self):
        # positions: 0 ok, 1 free mismatch (gap 9), 2 ok, 3 EOS mismatch (gap 1, omega 1), 4 ok, 5 EOS mismatch gap 6
        exact = [True, False, True, False, True, False, True]
        gap = [0, 9.0, 0, 1.0, 0, 6.0, 0]
        free = [True, True, True, False, True, False, True]
        w = A.walk_block(exact, gap, DELTA4, ledger=A.Ledger(DELTA4), free=free)
        self.assertEqual([f['t'] for f in w['free']], [1])
        self.assertEqual([a['t'] for a in w['admissions']], [3])  # paid admission (gap 1 <= 4, omega 1)
        self.assertEqual(w['accepted'], 5)                       # stops at position 5 (gap 6 > 4)
        # free admissions use no ledger room and no per-block count
        ledger = A.Ledger(DELTA4)
        self.assertEqual(ledger.room(), 2)
        exact = [False, False, False, False, True, False, True]
        gap = [9.0, 9.0, 9.0, 1.0, 0, 1.0, 0]
        free = [True, True, True, False, True, False, True]
        w = A.walk_block(exact, gap, DELTA4, ledger=ledger, free=free)
        self.assertEqual(len(w['free']), 3)
        self.assertEqual([a['t'] for a in w['admissions']], [3, 5])
        self.assertEqual(w['accepted'], 7)


HE_ROW = dict(entry_point='foo', prompt='def foo(x):\n    """doc"""\n', test='def check(f):\n    assert f(1) == 1\n')
MBPP_ROW = dict(code='def bar(x):\n    return x + 1\n', test_list=['assert bar(1) == 2', 'assert bar(2) == 3'],
                test_imports=[])


class GradedEnd(unittest.TestCase):
    def test_humaneval_block_and_its_line_break(self):
        head = 'Here is the code:\n\n```python\ndef foo(x):\n    return x\n```'
        text = head + '\n\nExample:\n```python\nprint(foo(1))\n```\n'
        e = A.graded_answer_end('humaneval', text, HE_ROW)
        self.assertEqual(e, len(head) + 1)
        self.assertIsNone(A.graded_answer_end('humaneval', head, HE_ROW))       # no line break yet
        self.assertIsNone(A.graded_answer_end('humaneval', head[:-1], HE_ROW))  # not closed
        # every prefix: None before the line break, then the same value (monotone)
        for k in range(len(text) + 1):
            got = A.graded_answer_end('humaneval', text[:k], HE_ROW)
            self.assertEqual(got, e if k >= e else None, k)

    def test_first_defining_block_and_other_tags(self):
        a = '```python\nprint(1)\n```\n'
        b = '```text\ndef foo():\n    pass\n```\n'
        c = '```py\ndef foo():\n    return 2\n```\n'
        text = a + b + c + 'tail'
        self.assertEqual(A.graded_answer_end('humaneval', text, HE_ROW), len(a + b + c))
        self.assertIsNone(A.graded_answer_end('humaneval', a + b + '```py\ndef foo():\n', HE_ROW))
        # no block defines the tested name: the fallback is not known online
        self.assertIsNone(A.graded_answer_end('humaneval', a + 'end', HE_ROW))
        # the closing line could still become an opening fence
        self.assertIsNone(A.graded_answer_end('humaneval', c[:-1], HE_ROW))
        self.assertIsNone(A.graded_answer_end('humaneval', c[:-1] + 'python', HE_ROW))

    def test_mbpp_and_math(self):
        text = 'Sure.\n```python\ndef helper(y):\n    return y\n\ndef bar(x):\n    return helper(x) + 1\n```\nDone'
        self.assertEqual(A.graded_answer_end('mbpp', text, MBPP_ROW), len(text) - len('Done'))
        self.assertIsNone(A.graded_answer_end('gsm8k', text, MBPP_ROW))
        self.assertIsNone(A.graded_answer_end('mbpp', text, None))

    def test_mbpp_fallback_is_the_graders_block(self):
        # the model names the function freely; the grader binds the first block with a def to the tested name
        a = 'Note:\n```python\nx = 3\n```\n'
        b = '```python\ndef add_one(x):\n    return x + 1\n```\n'
        text = a + b + 'Example:\n```python\nprint(add_one(1))\n```\n'
        self.assertEqual(A.graded_answer_end('mbpp', text, MBPP_ROW), len(a + b))
        self.assertIsNone(A.graded_answer_end('mbpp', text, MBPP_ROW, mbpp_fallback=False))
        self.assertIsNone(A.graded_answer_end('humaneval', text, HE_ROW))  # no HumanEval fallback online
        import ov_cpu_post_answer as P
        self.assertEqual(P.code_ends('mbpp', text, MBPP_ROW)[1], P.strip_end(text, len(a + b)))

    def test_agrees_with_the_cpu_definition(self):
        import ov_cpu_post_answer as P
        texts = [
            'Text\n```python\ndef foo(x):\n    return x\n```\n\nMore text\n```python\nfoo(2)\n```\n',
            '```python\nimport math\n```\nthen\n```python\ndef foo(x):\n    return math.sqrt(x)\n```\n  \nok',
            'No fence at all',
            '```python\nprint(3)\n```\n',
            '```python\ndef foo(x):\n    return x\n```\r\nwindows line end',
        ]
        for name, row in (('humaneval', HE_ROW), ('mbpp', MBPP_ROW)):
            for text in texts + [t.replace('foo', 'bar') for t in texts]:
                online = A.graded_answer_end(name, text, row)
                _, graded = P.code_ends(name, text, row)
                if online is not None:
                    self.assertEqual(P.strip_end(text, online), graded, text)
                    self.assertEqual(text[graded:online].strip(), '')


def line_decode(ids):
    """A fake tokenizer: token ids that are multiples of 5 are line breaks."""
    return ''.join('\n' if int(i) % 5 == 0 else 'x' for i in ids)


def first_break(name, text, row):
    k = text.find('\n')
    return None if k < 0 else k + 1


def third_break(name, text, row):
    """A monotone fake trigger: the answer ends after the third line break."""
    count = 0
    for k, ch in enumerate(text):
        if ch == '\n':
            count += 1
            if count == 3:
                return k + 1
    return None


class HookInOfficialDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(11)
        cls.target, cls.draft = tiny_models()
        cls.stop = [VOCAB - 2]
        cls.prompts = [torch.randint(0, VOCAB - 2, (1, 6)) for _ in range(6)]

    def run_hook(self, ids, hook, max_new=60):
        with torch.no_grad():
            return A.generate_with_admission(self.draft, self.target, ids, max_new, self.stop, 0.0, admission=hook)

    def test_math_and_no_row_equal_the_plain_rule(self):
        for ids in self.prompts[:3]:
            plain = A.AdmissionHook(DELTA4)
            out_plain = self.run_hook(ids, plain)
            for name, row in (('gsm8k', HE_ROW), ('humaneval', None)):
                hook = A.PostAnswerHook(DELTA4, line_decode, self.stop, trigger=third_break)
                hook.set_prompt(name, row)
                out = self.run_hook(ids, hook)
                self.assertTrue(torch.equal(out, out_plain))
                self.assertEqual([r['accepted'] for r in hook.rounds], [r['accepted'] for r in plain.rounds])
                self.assertIsNone(hook.free_from)
                self.assertEqual(hook.trigger_checks, 0)

    def test_prefix_before_free_mode_equals_the_plain_rule(self):
        triggered = 0
        for ids in self.prompts:
            n = ids.shape[1]
            plain = A.AdmissionHook(DELTA4)
            out_plain = self.run_hook(ids, plain)[0, n:].tolist()
            hook = A.PostAnswerHook(DELTA4, line_decode, self.stop, trigger=third_break)
            hook.set_prompt('humaneval', HE_ROW)
            out = self.run_hook(ids, hook)[0, n:].tolist()
            # the hook's view of the committed tokens is the decoder output
            self.assertEqual(hook.out_ids[:len(out)], out[:len(hook.out_ids)])
            # free admissions are not in the ledger
            self.assertEqual(hook.ledger.admitted, sum(len(r['admissions']) for r in hook.rounds))
            if hook.free_from is None:
                self.assertEqual(out, out_plain)
                continue
            triggered += 1
            f = hook.free_from
            self.assertEqual(out[:f], out_plain[:f])
            # online: the trigger holds on the tokens known at the first free round, not at the round before
            self.assertIsNotNone(third_break(None, line_decode(out[:f]), None))
            bounds, k = [], 0
            for r in hook.rounds:
                bounds.append(k + 1)
                k += r['accepted'] + 1
            first = bounds.index(f)
            if first > 0:
                self.assertIsNone(third_break(None, line_decode(out[:bounds[first - 1]]), None))
            # rounds before free mode are the plain rounds; free rounds stop only at an EOS draft
            self.assertEqual([r['accepted'] for r in hook.rounds[:first]], [r['accepted'] for r in plain.rounds[:first]])
            for r in hook.rounds[first:]:
                self.assertIn('free', r)
            self.assertEqual(hook.free_rounds, len(hook.rounds) - first)
            self.assertEqual(hook.free_admissions, sum(len(r['free']) for r in hook.rounds[first:]))
        self.assertGreater(triggered, 0)

    def test_eos_is_never_free(self):
        # every token is an "EOS" for the free rule: free mode admits nothing for free
        for ids in self.prompts[:3]:
            plain = A.AdmissionHook(DELTA4)
            out_plain = self.run_hook(ids, plain)
            hook = A.PostAnswerHook(DELTA4, line_decode, range(VOCAB), trigger=third_break)
            hook.set_prompt('humaneval', HE_ROW)
            out = self.run_hook(ids, hook)
            self.assertEqual(hook.free_admissions, 0)
            self.assertTrue(torch.equal(out, out_plain))


class HookFreeRule(unittest.TestCase):
    """One synthetic round in free mode: which mismatches are free."""

    def round(self, draft, target, eos, gaps):
        V, n = 12, len(draft)
        logits = torch.full((1, n + 1, V), -30.0)
        for t in range(n + 1):
            logits[0, t, target[t]] = 0.0
        for t in range(n):
            if draft[t] != target[t]:
                logits[0, t, draft[t]] = -gaps[t]
        block = torch.tensor([[1] + draft])
        posterior = logits.argmax(-1)
        hook = A.PostAnswerHook(DELTA4, lambda ids: '', eos, trigger=lambda *a: None)
        hook.set_prompt('humaneval', HE_ROW)
        hook.free_from = 1  # free mode on
        accepted = hook(logits, block, posterior, [torch.zeros(1, n + 1, 4)], start=10)
        return accepted, hook

    def test_target_eos_and_draft_eos_are_not_free(self):
        EOS = 11
        # mismatches at 1 (free), 3 (target wants EOS, gap 9: not free, rule stops), later ones not reached
        draft = [2, 3, 4, 5, 6, 7]
        target = [2, 9, 4, EOS, 6, 8, 2]
        accepted, hook = self.round(draft, target, [EOS], [0, 9.0, 0, 9.0, 0, 9.0])
        self.assertEqual(accepted, 3)
        self.assertEqual([f['t'] for f in hook.rounds[0]['free']], [1])
        self.assertEqual(hook.eos_blocked, 1)
        # a draft EOS at a mismatch is not free either
        draft = [2, 3, EOS, 5]
        target = [2, 9, 4, 5, 2]
        accepted, hook = self.round(draft, target, [EOS], [0, 9.0, 9.0, 0])
        self.assertEqual(accepted, 2)
        # without EOS every mismatch is free
        draft = [2, 3, 4, 5]
        target = [7, 9, 8, 6, 2]
        accepted, hook = self.round(draft, target, [EOS], [9.0, 9.0, 9.0, 9.0])
        self.assertEqual(accepted, 4)
        self.assertEqual(hook.ledger.admitted, 0)


class HarnessWrapper(unittest.TestCase):
    def test_run_loop_records_and_manifest(self):
        import ov_b2_pa_fullset as W
        import vd_v1_fullset as VF
        torch.manual_seed(5)
        target, draft = tiny_models()
        saved = dict(W.CONTEXT), VF.make_hooks, VF.generate_one, VF.build_manifest
        W.CONTEXT.update(decode=lambda ids: '\n' * len(ids), eos_ids=[VOCAB - 2], rows={'humaneval': [HE_ROW] * 3})
        try:
            W.install()
            prompts = []
            for name in ('gsm8k', 'humaneval'):
                for i in range(3):
                    ids = torch.randint(0, VOCAB - 2, (1, 6))
                    prompts.append(dict(dataset=name, index=i, input_ids=ids, input_hash=VF.input_hash(ids),
                                        input_tokens=6))
            hooks = VF.make_hooks({'PA-delta4': DELTA4})
            self.assertIsInstance(hooks['PA-delta4'], A.PostAnswerHook)
            with tempfile.TemporaryDirectory() as tmp:
                # the real trigger never fires on this fake text, so use the fake one through the hook class
                orig_init = A.PostAnswerHook.__init__

                def init(self, cfg, decode, eos_ids, judge=None, token_class=None, trigger=None):
                    orig_init(self, cfg, decode, eos_ids, judge, token_class, trigger=first_break)
                A.PostAnswerHook.__init__ = init
                try:
                    VF.run_loop(target, draft, prompts, {'PA-delta4': DELTA4}, tmp, max_new_tokens=60,
                                stop_token_ids=[VOCAB - 2], block_size=4, rules={'PA-delta4': 'delta-4-k1-m2-ledger'},
                                log=lambda m: None, generate=cpu_generate())
                finally:
                    A.PostAnswerHook.__init__ = orig_init
                recs = [json.loads(l) for f in sorted(Path(tmp, 'PA-delta4').glob('*.jsonl'))
                        for l in f.read_text().splitlines()]
            self.assertEqual(len(recs), 6)
            for r in recs:
                self.assertEqual(r['rule'], 'delta-4-k1-m2-ledger')
                pa = r['post_answer']
                self.assertEqual(pa['watched'], r['dataset'] == 'humaneval')
                if r['dataset'] == 'gsm8k':
                    self.assertIsNone(pa['free_from'])
            self.assertTrue(any(r['post_answer']['free_from'] is not None for r in recs))
        finally:
            W.CONTEXT.clear()
            W.CONTEXT.update(saved[0])
            VF.make_hooks, VF.generate_one, VF.build_manifest = saved[1:]


if __name__ == '__main__':
    unittest.main()
