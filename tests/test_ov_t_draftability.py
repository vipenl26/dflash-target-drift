"""Draftability scorer (overnight 2026-10-29): equal to levers.forced_acceptance on tiny CPU models."""
from pathlib import Path
import random
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import levers
import ov_t_draftability as D
from test_levers import tiny_models, VOCAB, BLOCK, MASK

STOP = 48


def planted_text(target, draft, meta, prompt, plan, rng, end_with_stop):
    """A text whose replay accepts plan[r] draft tokens in round r (the next token is a non-proposal token)."""
    ids = list(prompt)
    start = len(ids)
    ids.append(rng.randrange(0, VOCAB - 2))
    while ids[-1] == STOP:
        ids[-1] = rng.randrange(0, VOCAB - 2)
    for k in plan:
        x = torch.tensor([ids])
        with torch.no_grad():
            out = target.model(x, output_hidden_states=True, use_cache=False)
            feats = levers.features_from_hidden(out.hidden_states, meta['taps'])
            prop = levers.draft_propose(draft, target.lm_head, target.model.embed_tokens, feats, ids[start], start,
                                        meta['block'], meta['mask']).tolist()
        if any(t == STOP for t in prop[:k]):
            k = prop.index(STOP)
        ids.extend(prop[:k])
        bonus = rng.randrange(0, VOCAB - 2)
        while (k < len(prop) and bonus == prop[k]) or bonus == STOP:
            bonus = rng.randrange(0, VOCAB - 2)
        ids.append(bonus)
        start = start + k + 1
    if end_with_stop:
        ids.append(STOP)
    return dict(input_ids=list(prompt), output_ids=ids[len(prompt):])


class Draftability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.target, cls.draft = tiny_models()
        cls.meta = levers.draft_meta(cls.draft)
        rng = random.Random(3)
        cls.items = []
        for i in range(7):
            prompt = [rng.randrange(0, VOCAB - 2) for _ in range(4 + i % 3)]
            plan = [rng.choice([0, 1, 2, 3, BLOCK - 1]) for _ in range(3 + i)]
            cls.items.append(planted_text(cls.target, cls.draft, cls.meta, prompt, plan, rng, end_with_stop=i % 2 == 0))
        # A plain random text too (mostly zero acceptance).
        cls.items.append(dict(input_ids=[1, 2, 3], output_ids=[rng.randrange(0, VOCAB - 2) for _ in range(11)]))

    def reference(self, item):
        ids = torch.tensor([item['input_ids'] + item['output_ids']])
        with torch.no_grad():
            return levers.forced_acceptance(self.target, self.draft, ids, len(item['input_ids']), meta=self.meta,
                                            eos=torch.tensor([STOP]))

    def test_equal_to_forced_acceptance_round_by_round(self):
        res = D.score_texts(self.target, self.draft, self.items, self.meta, max_tokens=10_000, max_texts=3,
                            stop_ids=(STOP,))
        nonzero = 0
        for item, r in zip(self.items, res):
            ref = self.reference(item)
            self.assertEqual(r['accepted'], [x['accepted'] for x in ref])
            self.assertEqual(r['rounds'], len(ref))
            self.assertEqual(r['committed'], sum(x['accepted'] + 1 for x in ref))
            self.assertEqual(r['ended'], item['output_ids'][-1] == STOP)
            nonzero += sum(x['accepted'] > 0 for x in ref)
        self.assertGreater(nonzero, 5)  # the planted texts give real acceptance

    def test_batching_does_not_change_results(self):
        one = [D.score_batch(self.target, self.draft, [it], self.meta, (STOP,))[0] for it in self.items]
        many = D.score_batch(self.target, self.draft, self.items, self.meta, (STOP,))
        self.assertEqual([r['accepted'] for r in one], [r['accepted'] for r in many])

    def test_planted_acceptance_and_pooling(self):
        rng = random.Random(11)
        prompt = [5, 6, 7, 8]
        plan = [BLOCK - 1, 0, 2, BLOCK - 1]
        item = planted_text(self.target, self.draft, self.meta, prompt, plan, rng, end_with_stop=True)
        r = D.score_batch(self.target, self.draft, [item], self.meta, (STOP,))[0]
        self.assertEqual(r['accepted'][:len(plan)], plan)
        self.assertEqual(D.pooled([r]), r['committed'] / r['rounds'])
        # The stop token at the end gets no round of its own when the previous round's bonus is the stop token.
        self.assertTrue(r['ended'])

    def test_batches_respect_limits(self):
        items = [dict(input_ids=[0] * 3, output_ids=[1] * n) for n in (5, 50, 7, 30, 2)]
        got = list(D.batches(items, max_tokens=60, max_texts=2))
        self.assertEqual(sorted(i for b in got for i in b), list(range(5)))
        for b in got:
            longest = max(len(items[i]['input_ids']) + len(items[i]['output_ids']) for i in b)
            self.assertLessEqual(len(b), 2)
            self.assertTrue(len(b) == 1 or longest * len(b) <= 60)


if __name__ == '__main__':
    unittest.main()
