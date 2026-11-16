"""vd-v1 admission rule: pure block walk, ledger, decoder equivalences, official-decoder hook, D0 arithmetic (CPU)."""
from pathlib import Path
import json
import math
import random
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import levers
import admission as A
import d0_omega as D0
from dflash.model import dflash_generate
from speculation import speculative
from test_levers import tiny_models, VOCAB, BLOCK

torch.manual_seed(29)


def relaxed_cumprod(exact, gap, delta):
    ok = [e or (g <= delta) for e, g in zip(exact, gap)]
    k = 0
    for x in ok:
        if not x:
            break
        k += 1
    return k


class BlockWalk(unittest.TestCase):
    def random_block(self, rng, n=15):
        exact = [rng.random() < 0.8 for _ in range(n)]
        gap = [0.0 if e else rng.choice([0.2, 0.7, 1.5, 3.0, 6.0]) for e in exact]
        return exact, gap

    def test_disabled_rule_is_strict(self):
        rng = random.Random(1)
        for _ in range(200):
            exact, gap = self.random_block(rng)
            w = A.walk_block(exact, gap, A.AdmissionConfig.strict())
            self.assertEqual(w['accepted'], w['strict_accepted'])
            self.assertEqual(w['accepted'], relaxed_cumprod(exact, gap, 0.0))
            self.assertEqual(w['admissions'], [])

    def test_open_delta_rule_equals_relaxed_cumprod(self):
        rng = random.Random(2)
        for delta in (0.5, 1.0, 2.0, 4.0, float('inf')):
            for _ in range(200):
                exact, gap = self.random_block(rng)
                w = A.walk_block(exact, gap, A.AdmissionConfig.delta(delta))
                self.assertEqual(w['accepted'], relaxed_cumprod(exact, gap, delta), (exact, gap, delta))
                for a in w['admissions']:
                    self.assertFalse(exact[a['t']])
                    self.assertLessEqual(a['gap'], delta)

    def test_value_gate_and_suffix(self):
        exact = [True, True, False, True, True, False, False, True]
        gap = [0, 0, 0.5, 0, 0, 0.5, 0.5, 0]
        self.assertEqual(A.verified_suffix(exact, 2), 2)
        self.assertEqual(A.verified_suffix(exact, 5), 0)
        w = A.walk_block(exact, gap, A.AdmissionConfig.delta(1.0, k_min=1, per_block=1))
        self.assertEqual((w['accepted'], len(w['admissions'])), (5, 1))
        self.assertEqual(w['admissions'][0]['omega'], 2)
        w = A.walk_block(exact, gap, A.AdmissionConfig.delta(1.0, k_min=3, per_block=1))
        self.assertEqual((w['accepted'], len(w['admissions'])), (2, 0))
        w = A.walk_block(exact, gap, A.AdmissionConfig.delta(1.0, k_min=0, per_block=2))
        self.assertEqual((w['accepted'], len(w['admissions'])), (6, 2))
        w = A.walk_block(exact, gap, A.AdmissionConfig.delta(1.0, k_min=0, per_block=3))
        self.assertEqual((w['accepted'], len(w['admissions'])), (8, 3))
        w = A.walk_block(exact, gap, A.AdmissionConfig.delta(1.0, k_min=0, per_block=3), available=4)
        self.assertEqual((w['accepted'], len(w['admissions'])), (4, 1))

    def test_judge_threshold_and_gap_limit(self):
        exact = [True, False, True, True]
        gap = [0, 2.5, 0, 0]
        cfg = A.AdmissionConfig(max_gap=2.0, per_block=2, k_min=0, theta=0.5, budget_base=10 ** 6)
        self.assertEqual(A.walk_block(exact, gap, cfg, score_fn=lambda t, o: 1.0)['accepted'], 1)
        cfg.max_gap = 3.0
        self.assertEqual(A.walk_block(exact, gap, cfg, score_fn=lambda t, o: 0.4)['accepted'], 1)
        w = A.walk_block(exact, gap, cfg, score_fn=lambda t, o: 0.6)
        self.assertEqual(w['accepted'], 4)
        self.assertEqual(w['admissions'][0]['score'], 0.6)

    def test_ledger_bounds_admissions_per_request(self):
        cfg = A.AdmissionConfig(max_gap=9.0, per_block=4, k_min=0, theta=0.0, budget_rate=0.0, budget_base=1)
        ledger = A.Ledger(cfg)
        exact, gap = [False, False, True], [0.1, 0.1, 0.0]
        w = A.walk_block(exact, gap, cfg, ledger=ledger)
        self.assertEqual(len(w['admissions']), 1)
        ledger.commit(w['accepted'] + 1, len(w['admissions']))
        w = A.walk_block(exact, gap, cfg, ledger=ledger)
        self.assertEqual(len(w['admissions']), 0)
        rate = A.AdmissionConfig(budget_rate=0.028, budget_base=2)
        l2 = A.Ledger(rate)
        l2.commit(100, 0)
        self.assertEqual(l2.allowed(), 4)

    def test_min_flip_kl_matches_design_note_table(self):
        for m, expected in ((0.25, 0.008), (0.5, 0.029), (1.0, 0.091), (2.0, 0.223), (4.0, 0.368)):
            self.assertAlmostEqual(A.min_flip_kl(0.6, m), expected, places=3)
        self.assertEqual(A.min_flip_kl(0.6, 0.0), 0.0)


class Decoders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.draft = tiny_models()
        cls.meta = levers.draft_meta(cls.draft)
        cls.eos = torch.tensor([VOCAB - 1])
        cls.ids = torch.randint(0, VOCAB - 1, (1, 7))

    def test_strict_config_equals_strict_decoder(self):
        with torch.no_grad():
            strict, _ = speculative(self.target, self.draft, self.ids, 24, self.eos)
            out, rounds = A.admitted_speculative(self.target, self.draft, self.ids, 24, self.eos, A.AdmissionConfig.strict())
        self.assertTrue(torch.equal(strict, out))
        self.assertEqual(sum(len(r['admissions']) for r in rounds), 0)
        s = A.admission_summary(rounds, out.shape[1] - self.ids.shape[1])
        self.assertEqual(s['admissions_per_100'], 0.0)
        self.assertEqual(s['rounds'], len(rounds))

    def test_open_delta_config_equals_relaxed_decoder(self):
        for delta in (0.5, 1.0, 3.0, float('inf')):
            with torch.no_grad():
                relaxed, rr = levers.relaxed_speculative(self.target, self.draft, self.ids, 24, self.eos, delta=delta)
                out, rounds = A.admitted_speculative(self.target, self.draft, self.ids, 24, self.eos, A.AdmissionConfig.delta(delta))
            self.assertTrue(torch.equal(relaxed, out), delta)
            self.assertEqual([r['accepted'] for r in rr], [r['accepted'] for r in rounds])
            self.assertEqual(sum(r['deviations'] for r in rr), sum(len(r['admissions']) for r in rounds))

    def test_judge_sees_target_anchored_features(self):
        seen = []

        def judge(feats):
            seen.append(feats)
            return 1.0
        cfg = A.AdmissionConfig(max_gap=float('inf'), per_block=64, k_min=0, theta=0.5, budget_base=10 ** 6)
        with torch.no_grad():
            out, rounds = A.admitted_speculative(self.target, self.draft, self.ids, 24, self.eos, cfg, judge=judge)
            relaxed, _ = levers.relaxed_speculative(self.target, self.draft, self.ids, 24, self.eos, delta=float('inf'))
        self.assertTrue(torch.equal(relaxed, out))
        self.assertEqual(len(seen), sum(len(r['admissions']) for r in rounds))
        for f in seen:
            self.assertGreaterEqual(f['gap'], 0.0)
            self.assertGreaterEqual(f['entropy'], 0.0)
            self.assertGreaterEqual(f['rank_log'], math.log(2) - 1e-9)
            self.assertEqual(tuple(f['h_t'].shape), tuple(f['h_after'].shape))
        for r in rounds:
            for a in r['admissions']:
                self.assertAlmostEqual(a['kl_eq'], A.min_flip_kl(a['p_argmax'], a['gap']))

    def test_official_decoder_hook_equals_admitted_decoder(self):
        # The stop id must differ from the mask id (VOCAB - 1): the official decoder stops
        # when a block holds the stop id, so a mask-valued stop ends it after one round.
        stop = [VOCAB - 2]
        eos = torch.tensor(stop)
        with torch.no_grad():
            plain = dflash_generate(self.draft, self.target, self.ids, 24, stop, 0.0)
            hook_strict = A.AdmissionHook(A.AdmissionConfig.strict())
            strict = A.generate_with_admission(self.draft, self.target, self.ids, 24, stop, 0.0, admission=hook_strict)
            no_hook = A.generate_with_admission(self.draft, self.target, self.ids, 24, stop, 0.0)
        self.assertTrue(torch.equal(plain, no_hook))
        self.assertTrue(torch.equal(plain, strict))
        self.assertGreater(len(hook_strict.rounds), 2)  # the check must cover several verify rounds
        for delta in (1.0, float('inf')):
            cfg = A.AdmissionConfig.delta(delta, k_min=1, per_block=2)
            hook = A.AdmissionHook(cfg)
            with torch.no_grad():
                official = A.generate_with_admission(self.draft, self.target, self.ids, 24, stop, 0.0, admission=hook)
                ours, rounds = A.admitted_speculative(self.target, self.draft, self.ids, 24, eos, cfg)
            self.assertTrue(torch.equal(official, ours), delta)
            self.assertEqual([r['accepted'] for r in hook.rounds], [r['accepted'] for r in rounds])
            self.assertGreater(len(hook.rounds), 1)

    def test_builder_reads_the_vendored_file_not_the_patched_attribute(self):
        # run_dflash_baseline.py replaces dflash.model.dflash_generate with a capturing wrapper at
        # startup; the builder must still compile the upstream decoder (the first praj smoke run broke here).
        from dflash import model as M
        stop = [VOCAB - 2]  # not the mask id, so the decoder runs several rounds
        src = A._upstream_generate_source(M)
        self.assertTrue(src.startswith('@torch.inference_mode()\ndef dflash_generate('), src[:60])
        original = M.dflash_generate

        def wrapper(*args, **kwargs):  # stands in for the evaluator's warm_then_capture
            return original(*args, **kwargs)
        M.dflash_generate = wrapper
        A._GENERATE = None
        try:
            with torch.no_grad():
                plain = original(self.draft, self.target, self.ids, 24, stop, 0.0)
                hook = A.AdmissionHook(A.AdmissionConfig.strict())
                out = A.generate_with_admission(self.draft, self.target, self.ids, 24, stop, 0.0, admission=hook)
            self.assertTrue(torch.equal(plain, out))
        finally:
            M.dflash_generate = original
            A._GENERATE = None

    def test_vendored_decoder_is_untouched(self):
        import common
        self.assertTrue(common.vendor_revision())

    def test_logistic_judge_spec(self):
        judge = A.judge_from_spec(dict(type='logistic', bias=0.0, weights=dict(gap=-1.0), class_weights=dict(c=[0, 0, 2.0, 0, 0, 0])))
        self.assertAlmostEqual(judge(dict(gap=0.0, class_c=-1)), 0.5)
        self.assertGreater(judge(dict(gap=0.0, class_c=2)), 0.8)
        self.assertLess(judge(dict(gap=3.0, class_c=-1)), 0.1)
        self.assertEqual(A.judge_from_spec(dict(type='constant', score=0.3))({}), 0.3)


class D0Arithmetic(unittest.TestCase):
    def test_omega_and_rules_on_a_synthetic_cache(self):
        # block 1: drafts match at 0, mismatch at 1 (gap 0.8) then two verified tokens; block 2: all accepted.
        b1 = dict(start=5, drafts=[1, 2, 3, 4], available=4, orig_argmax=[1, 9, 3, 4, 7], orig_gap=[0, 0.8, 0, 0])
        b2 = dict(start=10, drafts=[5, 6, 7, 8], available=4, orig_argmax=[5, 6, 7, 8, 1], orig_gap=[0, 0, 0, 0])
        b3 = dict(start=15, drafts=[5, 6, 7, 8], available=2, orig_argmax=[9, 6, 7, 8, 1], orig_gap=[5.0, 0, 0, 0])
        cache = dict(prompts=[dict(prompt_id='p', group='g', blocks=[b1, b2, b3])])
        rows = D0.first_mismatch_stats(cache)
        self.assertEqual([r['tier'] for r in rows], ['<=1', None, '>4'])
        self.assertEqual([r['omega'] for r in rows], [2, None, 1])
        omega = D0.omega_table(rows)
        self.assertEqual(omega['all']['first_mismatches'], 2)
        self.assertEqual(omega['all']['by_tier']['<=1']['mean_unlocked'], 3.0)
        rules = [A.AdmissionConfig.strict(), A.AdmissionConfig.delta(1.0, k_min=1, per_block=1)]
        rules[1].name = 'delta-1-k1-m1'
        out = D0.apply_rules(cache, rules, 0.6)
        s = out['strict']['groups']['all']
        self.assertAlmostEqual(s['tokens_per_round'], (1 + 4 + 0 + 3) / 3)
        r = out['delta-1-k1-m1']['groups']['all']
        # committed tokens per block: 1 + 2 + 2 (admission, its verified suffix, bonus) = 5, 5, 1
        self.assertAlmostEqual(r['tokens_per_round'], (5 + 5 + 1) / 3)
        self.assertEqual(r['admissions'], 1)
        self.assertAlmostEqual(r['admissions_per_100'], 100.0 / 11)
        self.assertAlmostEqual(r['kl_eq_per_token_nominal'], A.min_flip_kl(0.6, 0.8) / 11)
        text = D0.markdown('synthetic', omega, out)
        self.assertIn('delta-1-k1-m1', text)


if __name__ == '__main__':
    unittest.main()
