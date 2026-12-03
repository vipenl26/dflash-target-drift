"""draft-start-v1 collector (scripts/draft_start_collect.py): CPU checks with tiny float32 models."""
from pathlib import Path
import json
import random
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import levers
import ov_t_draftability as OVT
import draft_start_collect as C
from dflash import model as DM
from test_levers import tiny_models, VOCAB, BLOCK, MASK
from test_ov_t_draftability import planted_text

NPZ_KEYS = {'text_ids', 'resp_offsets', 'resp_tokens', 'ended', 'proposals', 'draft_p1', 'target_gap',
            'target_agree', 'block_size', 'mask_id'}


def biased_pair(zero_drafter_norm=False, scale=4.5):
    """Tiny target with its own random lm_head (row 0 scaled up, so the target often says 0) and a tiny drafter.

    The drafter uses the target lm_head, so it also proposes 0 often: some drafts get accepted. With
    zero_drafter_norm the drafter always proposes 0 (longer acceptance)."""
    torch.manual_seed(5)
    target, draft = tiny_models()
    g = torch.Generator().manual_seed(3)
    target.lm_head.weight = torch.nn.Parameter(torch.randn(VOCAB, target.config.hidden_size, generator=g))
    with torch.no_grad():
        target.lm_head.weight[0] *= scale
        if zero_drafter_norm:
            draft.norm.weight.zero_()
    target.requires_grad_(False)
    return target, draft


def vendored(draft, target, ids, n, stops):
    """The vendored dflash_generate (greedy), with a CPU clock instead of the CUDA clock."""
    with mock.patch.object(DM, '_cuda_time', time.perf_counter):
        r = DM.dflash_generate(draft, target, ids, n, stops, 0.0, return_stats=True)
    return r.output_ids, [int(x) for x in r.acceptance_lengths]


def prompt_dict(pid, ids):
    return dict(id=pid, set='smoke', split='smoke', domain='math', source='math', input_ids=list(ids),
                input_hash=C.ids_hash(ids))


class DecoderRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = [biased_pair(False), biased_pair(True)]
        rng = random.Random(1)
        cls.prompts = [[rng.randrange(1, VOCAB - 2) for _ in range(n)] for n in (3, 5, 8, 4)]
        cls.cap = 30

    def cases(self):
        """(pair, prompt ids, stop ids) with cap cases, a stop given by the target and a stop accepted as a draft."""
        out = []
        for target, draft in self.pairs:
            for p in self.prompts:
                ids = torch.tensor([p])
                free, _ = vendored(draft, target, ids, self.cap, None)
                resp = free[0, len(p):].tolist()
                absent = next(t for t in range(1, VOCAB - 2) if t not in resp)
                out.append((target, draft, ids, [absent]))  # cap case
                late = [t for k, t in enumerate(resp) if k >= 3 and t not in resp[:k] and t != 0]
                if late:
                    out.append((target, draft, ids, [late[0]]))  # stop given by the target
                if 0 in resp[1:]:
                    out.append((target, draft, ids, [0, absent]))  # stop 0, often accepted as a draft token
        return out

    def test_recording_decoder_equals_vendored(self):
        kinds = set()
        for target, draft, ids, stops in self.cases():
            ref_ids, ref_acc = vendored(draft, target, ids, self.cap, stops)
            got = C.record_generate(draft, target, ids, self.cap, stops)
            self.assertTrue(torch.equal(got.output_ids, ref_ids))
            self.assertEqual(got.acceptance_lengths, ref_acc)
            resp = got.output_ids[0, ids.shape[1]:].tolist()
            kinds.add('stop' if resp[-1] in stops else 'cap')
            if resp[-1] not in stops:
                self.assertEqual(len(resp), self.cap)
        self.assertEqual(kinds, {'stop', 'cap'})

    def test_recorded_drafts_match_committed_tokens(self):
        accepted_drafts = 0
        for n, (target, draft, ids, stops) in enumerate(self.cases()):
            p = prompt_dict(f't{n}', ids[0].tolist())
            rec = C.generate_record(target, draft, p, cap=self.cap, stop_ids=tuple(stops), ar_check=True)
            C.check_record(rec, BLOCK)  # starts follow the acceptance lengths; cache lengths match
            resp, L = rec['output_ids'], rec['output_tokens']
            for k, (s, A) in enumerate(zip(rec['round_starts'], rec['acceptance_lengths'])):
                d = rec['drafts'][k]
                self.assertEqual(len(d), BLOCK - 1)
                for j in range(A - 1):  # the accepted draft prefix is the committed output
                    if s + 1 + j < L:
                        self.assertEqual(d[j], resp[s + 1 + j])
                if A - 1 < BLOCK - 1 and s + A < L:  # the correction token differs from the rejected draft
                    self.assertNotEqual(d[A - 1], resp[s + A])
                accepted_drafts += A - 1
            self.assertEqual(rec['ended'], resp[-1] in stops)
            self.assertEqual(rec['cap_hit'], (not rec['ended']) and L == self.cap)
            self.assertTrue(rec['ar_equal'], p['id'])  # float32: the plain greedy decoding gives the same output
            self.assertIsNone(rec['ar_first_divergence'])
        self.assertGreater(accepted_drafts, 10)

    def test_ar_generate_is_greedy_even_with_sampling_model_defaults(self):
        target, _ = self.pairs[0]
        cfg = target.generation_config
        old = (cfg.do_sample, cfg.temperature, cfg.top_k, cfg.transformers_version)
        cfg.do_sample, cfg.temperature, cfg.top_k, cfg.transformers_version = True, 0.6, 20, '4.51.0'
        try:
            ids = torch.tensor([self.prompts[1]])
            stop = VOCAB - 2
            got = C.ar_generate(target, ids, 12, [stop])
            x = ids
            with torch.no_grad():
                for _ in range(12):
                    nxt = target(x).logits[0, -1].argmax()
                    x = torch.cat([x, nxt.view(1, 1)], dim=1)
                    if int(nxt) == stop:
                        break
            self.assertEqual(got, x[0, ids.shape[1]:].tolist())
        finally:
            cfg.do_sample, cfg.temperature, cfg.top_k, cfg.transformers_version = old

    def test_stop_id_equal_to_mask_id_is_refused(self):
        target, draft = self.pairs[0]
        with self.assertRaises(ValueError):
            C.generate_record(target, draft, prompt_dict('m', self.prompts[0]), cap=8, stop_ids=(MASK,))

    def test_first_divergence(self):
        self.assertIsNone(C.first_divergence([1, 2, 3], [1, 2, 3]))
        self.assertEqual(C.first_divergence([1, 2, 3], [1, 5, 3]), 1)
        self.assertEqual(C.first_divergence([1, 2], [1, 2, 3]), 2)


class Table(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.target, cls.draft = tiny_models()
        cls.meta = levers.draft_meta(cls.draft)
        rng = random.Random(3)
        cls.items = []
        for i in range(5):
            prompt = [rng.randrange(0, VOCAB - 2) for _ in range(4 + i % 3)]
            plan = [rng.choice([0, 1, 2, BLOCK - 1]) for _ in range(3 + i)]
            cls.items.append(planted_text(cls.target, cls.draft, cls.meta, prompt, plan, rng, end_with_stop=i % 2 == 0))
        cls.items.append(dict(input_ids=[1, 2, 3], output_ids=[rng.randrange(0, VOCAB - 2) for _ in range(9)]))

    def table(self, item, chunk=128):
        return C.text_table(self.target, self.draft, self.meta, item['input_ids'], item['output_ids'], chunk=chunk)

    def test_proposals_equal_propose_one_anchor_at_a_time_and_chunk_size_does_not_matter(self):
        base = levers.base_of(self.target)
        for item in self.items[:3]:
            P, L = len(item['input_ids']), len(item['output_ids'])
            ids = torch.tensor(item['input_ids'] + item['output_ids'])
            full = self.table(item)
            for chunk in (1, 7):
                other = self.table(item, chunk=chunk)
                np.testing.assert_array_equal(other['proposals'], full['proposals'])
                np.testing.assert_allclose(other['draft_p1'].astype(np.float32), full['draft_p1'].astype(np.float32),
                                           atol=1e-3)
            with torch.no_grad():
                feats = OVT.tapped_features(self.target, [ids], self.meta['taps'])
                kv = OVT.context_kv(self.draft, feats, ids.numel())
                positions = torch.arange(ids.numel())
                for a in range(L):
                    s = torch.tensor([P + a])
                    one = OVT.propose(self.draft, base.lm_head, base.model.embed_tokens, kv, ids[s], s,
                                      positions[None] < s[:, None], BLOCK, MASK)
                    self.assertEqual(one[0].tolist(), full['proposals'][a].tolist())
                    # The drafter's own forward (the decoder path): same argmax, p1 = its softmax probability.
                    cand = torch.full((1, BLOCK), MASK)
                    cand[0, 0] = ids[P + a]
                    hidden = self.draft(target_hidden=feats[:, :P + a], noise_embedding=base.model.embed_tokens(cand),
                                        position_ids=torch.arange(P + a + BLOCK)[None], past_key_values=None,
                                        use_cache=False, is_causal=False)
                    probs = torch.softmax(base.lm_head(hidden[:, 1:])[0], -1)
                    self.assertEqual(probs.argmax(-1).tolist(), full['proposals'][a].tolist())
                    np.testing.assert_allclose(full['draft_p1'][a].astype(np.float32), probs.max(-1).values.numpy(),
                                               rtol=2e-3, atol=1e-4)

    def test_normal_schedule_from_table_equals_score_batch(self):
        ref = OVT.score_batch(self.target, self.draft, self.items, self.meta, stop_ids=(48,))
        nonzero = 0
        for item, r in zip(self.items, ref):
            tab = self.table(item)
            ended = item['output_ids'][-1] == 48
            starts, matched = C.normal_schedule(tab['proposals'], item['output_ids'], ended)
            self.assertEqual(matched, r['accepted'])
            self.assertEqual(starts[0] if starts else 0, 0)
            nonzero += sum(m > 0 for m in matched)
        self.assertGreater(nonzero, 5)

    def test_causal_isolation(self):
        item = self.items[4]
        P, L = len(item['input_ids']), len(item['output_ids'])
        a = L // 2
        tab = self.table(item)
        rng = random.Random(5)
        tail = [(t + 1 + rng.randrange(VOCAB - 3)) % (VOCAB - 2) for t in item['output_ids'][a + 1:]]
        variants = [item['output_ids'][:a + 1] + tail,                           # same length, other tokens
                    item['output_ids'][:a + 1] + tail[:2],                       # shorter
                    item['output_ids'][:a + 1] + tail + [5, 6, 7, 8, 9]]         # longer
        for resp in variants:
            other = C.text_table(self.target, self.draft, self.meta, item['input_ids'], resp)
            np.testing.assert_array_equal(other['proposals'][:a + 1], tab['proposals'][:a + 1])
            np.testing.assert_allclose(other['draft_p1'][:a + 1].astype(np.float32),
                                       tab['draft_p1'][:a + 1].astype(np.float32), atol=1e-3)
            np.testing.assert_allclose(other['target_gap'][:a + 1].astype(np.float32),
                                       tab['target_gap'][:a + 1].astype(np.float32), atol=1e-2)
            np.testing.assert_array_equal(other['target_agree'][:a], tab['target_agree'][:a])

    def test_final_hidden_state_gives_model_logits_and_own_greedy_text_agrees(self):
        target, draft = biased_pair(False)
        meta = levers.draft_meta(draft)
        prompt = [11, 22, 33, 44]
        resp = C.ar_generate(target, torch.tensor([prompt]), 20, [VOCAB - 2])
        ids = torch.tensor(prompt + resp)
        with torch.no_grad():
            _, last = C.text_forward(target, ids, meta['taps'])
            torch.testing.assert_close(levers.base_of(target).lm_head(last), target(ids[None]).logits[0],
                                       atol=1e-5, rtol=1e-5)
            logits = target(ids[None]).logits[0, len(prompt):]
        tab = C.text_table(target, draft, meta, prompt, resp)
        L = len(resp)
        self.assertTrue(tab['target_agree'][:L - 1].all())
        self.assertFalse(tab['target_agree'][L - 1])
        top2 = logits.topk(2, -1).values
        np.testing.assert_allclose(tab['target_gap'].astype(np.float32), (top2[:, 0] - top2[:, 1]).numpy(),
                                   rtol=2e-3, atol=2e-3)

    def test_table_at_real_round_starts_equals_recorded_drafts(self):
        """Stage 0 on the CPU: the replay table reproduces the recorded decoder (float32, no BF16 near-ties)."""
        recs, tabs = [], []
        stop = VOCAB - 2  # not the mask id (VOCAB - 1)
        rng = random.Random(1)
        prompts = [[rng.randrange(1, VOCAB - 2) for _ in range(n)] for n in (3, 5, 8, 4)] + [[5, 1, 4, 1, 5]]
        n = 0
        for zero in (False, True):
            target, draft = biased_pair(zero)
            for prompt in prompts:
                for stops in ([stop], [0, stop]):
                    rec = C.generate_record(target, draft, prompt_dict(f'r{n}', prompt), cap=25,
                                            stop_ids=tuple(stops))
                    rec.update(domain='math', split='pilot')
                    recs.append(rec)
                    tabs.append(C.text_table(target, draft, levers.draft_meta(draft), prompt, rec['output_ids']))
                    n += 1
        table = C.assemble_table([r['id'] for r in recs], [r['output_ids'] for r in recs], [r['ended'] for r in recs],
                                 tabs, BLOCK, MASK)
        rep = C.parity_report(recs, table)
        pooled = rep['a_normal_schedule']['pooled']
        first_stop = [r['id'] for r in recs if r['ended'] and r['output_tokens'] == 1]
        self.assertTrue(first_stop)  # the case [5, 1, 4, 1, 5] with stop 0: the first token is a stop id
        self.assertEqual(pooled['texts_with_real_round_at_terminal'], len(first_stop))
        for row in rep['per_text']:
            if row['id'] in first_stop:
                self.assertEqual((row['replay_rounds'], row['real_rounds'], row['real_rounds_at_terminal']), (0, 1, 1))
            else:
                self.assertEqual(row['replay_rounds'], row['real_rounds'], row['id'])
                self.assertTrue(row['accepted_equal'], row['id'])
        self.assertGreater(sum(sum(a - 1 for a in r['acceptance_lengths']) for r in recs if r['id'] not in first_stop),
                           5)
        self.assertEqual(rep['b_drafts_at_real_starts']['full_block_equal_rate'], 1.0)
        self.assertEqual(rep['b_drafts_at_real_starts']['matched_prefix_equal_rate'], 1.0)
        self.assertEqual(rep['d_teacher_forced']['rate'], 1.0)
        self.assertEqual(rep['e_coverage']['cache_record_mismatches'], 0)
        self.assertGreaterEqual(rep['e_coverage']['ended'], 2)
        self.assertGreaterEqual(rep['e_coverage']['cap_hit'], 2)

    def test_npz_round_trip_has_the_agreed_arrays(self):
        tabs = [self.table(it) for it in self.items[:2]]
        arrays = C.assemble_table(['x:1', 'y:22'], [it['output_ids'] for it in self.items[:2]], [True, False], tabs,
                                  BLOCK, MASK)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'table-smoke.npz'
            C.save_npz(path, arrays)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ['table-smoke.npz'])
            with np.load(path) as z:
                self.assertEqual(set(z.files), NPZ_KEYS)
                self.assertEqual(z['text_ids'].tolist(), ['x:1', 'y:22'])
                self.assertEqual(z['resp_offsets'].dtype, np.int64)
                self.assertEqual(z['resp_tokens'].dtype, np.int32)
                self.assertEqual(z['proposals'].dtype, np.int32)
                self.assertEqual(z['draft_p1'].dtype, np.float16)
                self.assertEqual(z['target_gap'].dtype, np.float16)
                self.assertEqual(z['target_agree'].dtype, bool)
                self.assertEqual(z['ended'].tolist(), [True, False])
                self.assertEqual(int(z['block_size']), BLOCK)
                self.assertEqual(int(z['mask_id']), MASK)
                n = sum(len(it['output_ids']) for it in self.items[:2])
                self.assertEqual(z['proposals'].shape, (n, BLOCK - 1))
                self.assertEqual(int(z['resp_offsets'][-1]), n)
                off = z['resp_offsets']
                self.assertEqual(z['resp_tokens'][off[1]:off[2]].tolist(), self.items[1]['output_ids'])


class Parity(unittest.TestCase):
    """A hand-made responses + table pair (block 4: 3 proposals per anchor)."""

    def make(self, real_b=(2, 3)):
        def tab(props, agree):
            props = np.asarray(props, np.int32)
            return dict(proposals=props, draft_p1=np.full(props.shape, 0.5, np.float16),
                        target_gap=np.ones(len(props), np.float16), target_agree=np.asarray(agree, bool))
        a_resp, b_resp = [10, 11, 12, 13, 14, 2], [20, 21, 22, 23]
        z = [0, 0, 0]
        tabs = [tab([[11, 12, 99], z, z, [14, 2, 7], z, z], [1, 1, 0, 1, 1, 0]),
                tab([[21, 50, 51], z, [23, 60, 61], z], [1, 1, 1, 0])]
        recs = [dict(id='A', domain='math', split='pilot', prompt_tokens=4, output_ids=a_resp, ended=True,
                     cap_hit=False, acceptance_lengths=[3, 3], round_starts=[0, 3], drafts=[[11, 12, 99], [14, 2, 7]],
                     target_cache=[7, 10], draft_cache=[4, 7], ar_output_ids=list(a_resp)),
                dict(id='B', domain='code', split='pilot', prompt_tokens=5, output_ids=b_resp, ended=False,
                     cap_hit=True, acceptance_lengths=list(real_b), round_starts=[0, 2],
                     drafts=[[21, 50, 51], [23, 60, 62]], target_cache=[7, 5 + 2 + real_b[1]], draft_cache=[5, 7],
                     ar_output_ids=[20, 21, 99, 23])]
        table = C.assemble_table(['A', 'B'], [a_resp, b_resp], [True, False], tabs, 4, 96)
        return recs, table

    def test_expected_numbers(self):
        recs, table = self.make()
        rep = C.parity_report(recs, table)
        a = rep['a_normal_schedule']
        p = a['pooled']
        self.assertEqual((p['replay_rounds'], p['real_rounds'], p['rounds_equal'], p['rounds_sequence_equal']),
                         (4, 4, 2, 2))
        self.assertAlmostEqual(p['tokens_per_round_replay'], 2.5)
        self.assertAlmostEqual(p['tokens_per_round_real'], 2.75)
        self.assertAlmostEqual(p['tokens_per_round_ratio'], 2.5 / 2.75)
        self.assertAlmostEqual(p['rounds_ratio'], 1.0)
        self.assertAlmostEqual(p['length_per_round_ratio'], 1.0)
        self.assertFalse(a['passed'])
        self.assertEqual(set(a['per_domain']), {'math', 'code'})
        b = rep['b_drafts_at_real_starts']
        self.assertEqual(b['rounds'], 4)
        self.assertAlmostEqual(b['token_agreement'], 11 / 12)
        self.assertAlmostEqual(b['full_block_equal_rate'], 0.75)
        self.assertAlmostEqual(b['matched_prefix_equal_rate'], 1.0)
        self.assertAlmostEqual(b['real_draft_prefix_equals_real_acceptance_rate'], 0.75)
        c = rep['c_ar_identity']
        self.assertEqual((c['texts_with_ar'], c['equal']), (2, 1))
        self.assertEqual([x['first_divergence'] for x in c['per_text']], [None, 2])
        d = rep['d_teacher_forced']
        self.assertEqual((d['positions'], d['agree'], d['texts_all_agree']), (8, 7, 1))
        self.assertAlmostEqual(d['rate'], 0.875)
        self.assertEqual([x['teacher_forced_first_disagreement'] for x in rep['per_text']], [2, None])
        e = rep['e_coverage']
        self.assertEqual((e['ended'], e['cap_hit'], e['cache_record_mismatches']), (1, 1, 0))
        self.assertEqual((e['output_length']['min'], e['output_length']['median'], e['output_length']['max']),
                         (4.0, 5.0, 6.0))

    def test_pass_when_the_real_rounds_match(self):
        recs, table = self.make(real_b=(2, 2))
        rep = C.parity_report(recs, table)
        self.assertTrue(rep['a_normal_schedule']['passed'])
        self.assertAlmostEqual(rep['a_normal_schedule']['pooled']['tokens_per_round_ratio'], 1.0)

    def test_order_or_token_mismatch_stops(self):
        recs, table = self.make()
        with self.assertRaises(SystemExit):
            C.parity_report(recs[::-1], table)
        recs[0] = dict(recs[0], output_ids=[10, 11, 12, 13, 15, 2])
        with self.assertRaises(SystemExit):
            C.parity_report(recs, table)

    def test_normal_schedule_terminal_convention(self):
        z = [[0, 0, 0]] * 5
        # Ended text: no round at the stop position (N = L-1).
        self.assertEqual(C.normal_schedule(z, [5, 6, 7, 8, 2], True), ([0, 1, 2, 3], [0, 0, 0, 0]))
        # Cap text: a round at the last position too (N = L).
        self.assertEqual(C.normal_schedule(z, [5, 6, 7, 8, 9], False), ([0, 1, 2, 3, 4], [0, 0, 0, 0, 0]))
        # Only known positions count: the last anchor can not match beyond the response.
        self.assertEqual(C.match_len([9, 9, 9], [1, 2, 9], 1), 1)
        self.assertEqual(C.match_len([9, 9, 9], [1, 2, 9], 2), 0)


class CommandLine(unittest.TestCase):
    """generate -> table -> parity through main() on the CPU: tiny models stand in for the GPU loader."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.data, self.results = d / 'data', d / 'results'
        self.data.mkdir()
        rows = []
        for i, (ids, source) in enumerate([([3, 9, 27], 'math'), ([5, 1, 4, 1, 5], 'mbpp'), ([8, 6, 7, 2], 'chat')]):
            rows.append(dict(prompt_dict(f'p{i}', ids), source=source, domain=C.DOMAIN_OF[source]))
        rows.append(dict(prompt_dict('m0', [4, 4, 4]), set='main', split='pilot'))
        (self.data / 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (self.data / 'prompt-manifest.json').write_text(json.dumps(dict(seed=17)))
        target, draft = biased_pair(True)
        self.loader = lambda manifest, root: (target, draft, levers.draft_meta(draft))

    def tearDown(self):
        self.tmp.cleanup()

    def main(self, *argv):
        args = list(argv) + ['--set', 'smoke', '--data-root', str(self.data), '--results-dir', str(self.results)]
        with mock.patch.object(C, 'load_run_models', self.loader), mock.patch.object(C, 'CAP', 20), \
                mock.patch.object(C, 'STOP_IDS', (0, VOCAB - 2)):
            return C.main(args)

    def test_generate_resume_table_parity(self):
        self.assertEqual(self.main('generate', '--limit', '2'), 0)
        out = self.data / 'responses-smoke.jsonl'
        man = json.loads((self.results / 'run-manifest-generate-smoke.json').read_text())
        self.assertEqual(man['status'], 'partial')
        self.assertTrue(man['started'].endswith(' IST') and man['ended'].endswith(' IST'))
        with open(out, 'a') as f:
            f.write('{"id": "p2", "trunc')  # a crash mid-write
        self.assertEqual(self.main('generate'), 0)
        recs = [json.loads(l) for l in out.read_text().splitlines()]
        self.assertEqual([r['id'] for r in recs], ['p0', 'p1', 'p2'])
        self.assertTrue(all('ar_output_ids' in r for r in recs))  # smoke: AR check on by default
        man = json.loads((self.results / 'run-manifest-generate-smoke.json').read_text())
        self.assertEqual(man['status'], 'completed')
        self.assertEqual(len(man['previous_runs']), 1)
        self.assertEqual(man['settings']['ar_check'], True)
        self.assertEqual(self.main('table', '--anchor-chunk', '5'), 0)
        with np.load(self.data / 'table-smoke.npz') as z:
            self.assertEqual(set(z.files), NPZ_KEYS)
            self.assertEqual(z['text_ids'].tolist(), ['p0', 'p1', 'p2'])
            self.assertEqual(int(z['resp_offsets'][-1]), sum(r['output_tokens'] for r in recs))
        side = json.loads((self.data / 'table-smoke.json').read_text())
        self.assertEqual([t['L'] for t in side['texts']], [r['output_tokens'] for r in recs])
        self.assertIn(self.main('parity'), (0, 4))
        rep = json.loads((self.results / 'parity-smoke.json').read_text())
        self.assertEqual(rep['b_drafts_at_real_starts']['full_block_equal_rate'], 1.0)
        self.assertEqual(rep['c_ar_identity']['equal'], 3)
        self.assertEqual(rep['e_coverage']['texts'], 3)

    def test_failed_run_writes_the_reason(self):
        def broken(manifest, root):
            raise RuntimeError('no GPU here')
        self.loader = broken
        with self.assertRaises(RuntimeError):
            self.main('generate')
        man = json.loads((self.results / 'run-manifest-generate-smoke.json').read_text())
        self.assertEqual(man['status'], 'failed')
        self.assertIn('no GPU here', man['failure_reason'])

    def test_table_needs_every_response(self):
        with self.assertRaises(SystemExit):
            self.main('table')


# The 18 chat prompts of the first draw (2026-12-02, before the English rule), cut to their first 160 characters.
NON_ENGLISH = [
    'exemple demande nous sommes une entreprise natuonele  spécialisé dans le forage nous voulons formés des '
    'formateurs atex niv 3',
    'Was war der größte asteroideneinschlag und wo',
    'was bedeutet guten morgen liebe leute auf englisch',
    "Выдает ошибку при запуске АТ на SQuish 6.6.2\nDetail ModuleNotFoundError: No module named '_sqlite3'  "
    '/home/mishq/squish-mt/squish_ide/python3/lib/python3.8/sqli',
    '森の英語で書いて下記のjsonの形で全40章作ってください。\n夏のcoloring bookの英語で書いて下記のjsonの形で全40章作ってください。'
    '\n{\n“chapterNumber”: 0,\n“title”: “”,\n“englishtitle”: “”,\n“7ofdescriptionkeyword”: [“”]',
]
ENGLISH = [
    'Can you rewrite the Spice Girls music video Wannabe which features the Spice Girls who are then seen running '
    'across the road and then jump in unison with Melani',
    'Scenario: In 2024 Trump was fined in a civil case. The judge told Trump that he will be fined 10% of whatever '
    'Trump tells the judge that his net worth is. What ',
    'Plastics impact on the inviroment',
    'Write dialogue from a scene from the animated teen series “Jane”, where Jane, her 12 year old friend and '
    'neighbour Molly-Rose Ling, and Molly-Rose’s 14 year old',
    '(In the main Azur Lane base...)\n\nNew Jersey: "Huh...what a strange-looking device. I wonder what it does..."',
    'Please write the first chapter of the novel in the style of Japanese light novels. The genre of the novel: fur, '
    'drama, action, fantasy, school, romance. In 2225',
    'A patient ckd on hemodialysis with s.iron in normal range 5.5 but high s.ferritiin 660',
    'Prepare recognition letter for professionals for their profession contribution',
    'equity/market risk premium(Rm- Rf) data of BOMBAY SUPER HYBRID SEEDS LTD company of past 5 years',
    'Am I somehow making it only accepting one of each items with the exact same name here?\n\n    def '
    'get_general_stats(self, categorys):\n        try:\n            cat',
    'Paraphrase this passage：Complicated scientific data are easier to comprehend when presented using a visual '
    'format. This module describes a new kind of visualiza',
    'create a python function that gives 1 with 50% chance 2 with 30% chance and 3 with 20% chance',
    'Freedom planet characters (Lilac the Dragon Girl, Carol the Wildcat, Carol the Wildcat and Neera Li) + Hank the '
    'Human react to Hank (very handsome). Girls blush',
]


class EnglishRule(unittest.TestCase):
    def test_first_draw_non_english_rejected_and_english_kept(self):
        self.assertEqual([C.english_verdict(t) for t in NON_ENGLISH],
                         ['non-ascii-letter', 'non-ascii-letter', 'no-english-function-word', 'non-ascii-letter',
                          'non-ascii-letter'])
        for t in ENGLISH:
            self.assertIsNone(C.english_verdict(t), t)

    def test_rule_details(self):
        # Non-letter Unicode is allowed; a non-ASCII letter is not.
        self.assertIsNone(C.english_verdict('Write a story about the sea — “calm” … ok'))
        self.assertEqual(C.english_verdict('Write a story about the café'), 'non-ascii-letter')
        # ASCII Spanish, Italian, German, French: no English function word, or too many foreign ones.
        self.assertEqual(C.english_verdict('Dime una receta de pasta con tomate'), 'no-english-function-word')
        self.assertEqual(C.english_verdict('Scrivi un racconto in italiano'), 'no-english-function-word')
        self.assertEqual(C.english_verdict('Was ist das und wie geht es'), 'no-english-function-word')
        self.assertEqual(C.english_verdict('peux tu me montrer les tests de la fonction for the game'),
                         'foreign-function-words')
        # One foreign word next to more English words is kept ("as per", Python "del").
        self.assertIsNone(C.english_verdict('Make a risk assessment as per the rules for the site'))
        self.assertIsNone(C.english_verdict('Why does del x not free the memory of the list?'))
        kept, rejected = C.english_only([dict(text=t) for t in NON_ENGLISH + ENGLISH])
        self.assertEqual(len(kept), len(ENGLISH))
        self.assertEqual(rejected, {'no-english-function-word': 1, 'non-ascii-letter': 4})


SUFFIX = C.G.SUFFIX


def enc(text):
    return [ord(c) % 997 for c in text]


class Prepare(unittest.TestCase):
    """prepare on small synthetic source files (fake encoders: one id per character)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        words = ['apple', 'river', 'cloud', 'stone', 'flame', 'grass', 'light', 'ocean', 'pearl', 'tiger']
        grl = []
        for i in range(20):
            t = f'Math problem {i}: find the value of {words[i % 10]} {i * 7}.' + SUFFIX
            grl.append(dict(id=f'math:train:algebra:{i}', domain='math', turn=t, input_ids=enc(t)))
            t = f'Gsm question {i}: {words[(i + 3) % 10]} costs {i} dollars.' + SUFFIX
            grl.append(dict(id=f'gsm8k:train:{i}', domain='gsm8k', turn=t, input_ids=enc(t)))
        for i in range(35):
            t = f'Write a function number {i} that returns {words[(i + 5) % 10]} times {i}.'
            grl.append(dict(id=f'mbpp-official:train:{600 + i}', domain='mbpp', turn=t, input_ids=enc(t)))
        # Rows that must never be picked.
        dev_text = 'Math problem dev: a dev question.' + SUFFIX
        eval_text = 'Gsm question eval: an eval question.' + SUFFIX
        long_text = 'Math problem long: ' + 'x' * 500 + SUFFIX
        self.bad_ids = {'math:train:algebra:dev-copy', 'gsm8k:train:eval-copy', 'math:train:algebra:long'}
        grl += [dict(id='math:train:algebra:dev-copy', domain='math', turn=dev_text, input_ids=enc(dev_text)),
                dict(id='gsm8k:train:eval-copy', domain='gsm8k', turn=eval_text, input_ids=enc(eval_text)),
                dict(id='math:train:algebra:long', domain='math', turn=long_text, input_ids=enc(long_text))]
        dev = [dict(id='math:train:algebra:900', domain='math', turn=dev_text, input_ids=enc(dev_text))]
        devoff = [dict(id='mbpp-official:validation:1', source_id=None, prompt='A dev official task.'),
                  dict(id='dev-math:train:algebra:3', source_id='math:train:algebra:3', prompt='Other text.' + SUFFIX)]
        d10 = []
        for i in range(25):
            t = f'Tell me a short story about {words[i % 10]} number {i}.'
            d10.append(dict(id=f'nemotron-chat:{i:04d}', domain='chat', prompt=t, input_ids=[7] + enc(t),
                            partition='train', origin=dict(row=i)))
        d10.append(dict(id='nemotron-chat:dup', domain='chat', prompt=grl[-4]['turn'], input_ids=[7] + enc(grl[-4]['turn']),
                        partition='train'))
        self.non_english = []
        for i in range(12):  # chat rows that the English rule rejects
            t = [f'was bedeutet guten morgen liebe leute auf englisch {i}', f'Dime una receta de pasta con tomate {i}',
                 f'Écris une histoire numéro {i}', f'Напиши рассказ номер {i}'][i % 4]
            self.non_english.append(f'nemotron-chat:x{i:02d}')
            d10.append(dict(id=self.non_english[-1], domain='chat', prompt=t, input_ids=[7] + enc(t), partition='train'))
        d10 += [dict(id=f'nemotron-code:{i}', domain='code', prompt=f'code {i}', input_ids=[1], partition='train')
                for i in range(5)]
        d10 += [dict(id=f'alpaca:{i}', domain='general', prompt=f'Tell me a short story about apple number {i}.',
                     input_ids=[1], partition='validation') for i in range(3)]
        self.paths = {}
        for name, rows in (('grl_train', grl), ('grl_dev', dev), ('dev_official', devoff), ('dflash10', d10)):
            self.paths[name] = d / f'{name}.jsonl'
            self.paths[name].write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.eval_texts = {C.G.norm_text('Gsm question eval: an eval question.')}
        self.encoders = dict(grl=lambda source, text: enc(text), chat=lambda text: [7] + enc(text))
        self.dir = d

    def tearDown(self):
        self.tmp.cleanup()

    def run_prepare(self, out, seed=17, encoders=None, force=False, any_language=False):
        argv = ['prepare', '--out', str(out), '--seed', str(seed), '--grl-train', str(self.paths['grl_train']),
                '--grl-dev', str(self.paths['grl_dev']), '--dev-official', str(self.paths['dev_official']),
                '--dflash10', str(self.paths['dflash10'])] + (['--force'] if force else []) + \
               (['--chat-any-language'] if any_language else [])
        a = C.parse_args(argv)
        return C.cmd_prepare(a, encoders=encoders or self.encoders,
                             eval_refs=(self.eval_texts, dict(available=True, note='test')))

    def rows(self, out):
        return [json.loads(l) for l in (Path(out) / 'prompts.jsonl').read_text().splitlines()]

    def test_counts_splits_disjoint_and_deterministic(self):
        out = self.dir / 'out'
        self.assertEqual(self.run_prepare(out), 0)
        rows = self.rows(out)
        self.assertEqual(len(rows), 72)
        count = lambda **kw: sum(all(r[k] == v for k, v in kw.items()) for r in rows)
        self.assertEqual(count(set='main'), 64)
        self.assertEqual(count(set='smoke'), 8)
        self.assertEqual((count(split='calibration'), count(split='pilot')), (32, 32))
        for split in ('calibration', 'pilot'):
            self.assertEqual([count(split=split, source=s) for s in C.SOURCES], [6, 6, 12, 8])
            self.assertEqual([count(split=split, domain=d) for d in ('math', 'code', 'general')], [12, 12, 8])
        self.assertEqual([count(set='smoke', source=s) for s in C.SOURCES], [2, 1, 3, 2])
        ids = [r['id'] for r in rows]
        self.assertEqual(len(set(ids)), 72)
        self.assertFalse({r['id'] for r in rows if r['set'] == 'smoke'} & {r['id'] for r in rows if r['set'] == 'main'})
        self.assertFalse(set(ids) & self.bad_ids)
        self.assertNotIn('math:train:algebra:3', ids)  # source_id of a dev-official row
        self.assertFalse(any(i.startswith(('nemotron-code', 'alpaca')) for i in ids))
        norms = [C.G.norm_text(r['prompt']) for r in rows]
        self.assertEqual(len(set(norms)), 72)
        for r in rows:
            self.assertEqual(r['input_hash'], C.ids_hash(r['input_ids']))
            self.assertEqual(r['prompt_sha256'], C.sha256_text(r['prompt']))
            self.assertEqual(r['domain'], C.DOMAIN_OF[r['source']])
        m = json.loads((out / 'prompt-manifest.json').read_text())
        self.assertTrue(m['checks']['passed'])
        self.assertEqual(m['checks']['eval_overlap'], 0)
        self.assertEqual(m['checks']['retokenize_mismatches'], 0)
        self.assertEqual(m['seed'], 17)
        self.assertTrue(m['created'].endswith(' IST'))
        self.assertEqual(m['outputs']['prompts.jsonl']['rows'], 72)
        # English rule on chat, before the sampling: all 12 non-English rows rejected, none picked.
        self.assertFalse(set(ids) & set(self.non_english))
        lang = m['language_filter']
        self.assertTrue(lang['applied'])
        self.assertEqual((lang['pool_before'], lang['pool_after'], lang['rejected']), (38, 26, 12))
        self.assertEqual(lang['rejected_by_reason'], {'no-english-function-word': 6, 'non-ascii-letter': 6})
        self.assertEqual(m['skipped_before_sampling'], {'chat': {'non-english': 12}})
        self.assertEqual(m['checks']['chat_non_english'], 0)
        # Same seed: the same bytes. Other seed: another selection.
        first = (out / 'prompts.jsonl').read_bytes()
        out2 = self.dir / 'out2'
        self.run_prepare(out2)
        self.assertEqual((out2 / 'prompts.jsonl').read_bytes(), first)
        out3 = self.dir / 'out3'
        self.run_prepare(out3, seed=18)
        self.assertNotEqual([r['id'] for r in self.rows(out3)], ids)

    def test_chat_any_language_turns_the_rule_off(self):
        out = self.dir / 'out'
        self.assertEqual(self.run_prepare(out, any_language=True), 0)
        ids = {r['id'] for r in self.rows(out)}
        self.assertTrue(ids & set(self.non_english))  # 18 of 38 chat rows drawn without the rule
        m = json.loads((out / 'prompt-manifest.json').read_text())
        self.assertFalse(m['language_filter']['applied'])
        self.assertEqual(m['skipped_before_sampling'], {'chat': {'non-english': 0}})
        self.assertTrue(m['checks']['passed'])

    def test_existing_file_with_other_content_needs_force(self):
        out = self.dir / 'out'
        self.run_prepare(out)
        with self.assertRaises(SystemExit):
            self.run_prepare(out, seed=18)
        self.assertEqual(self.run_prepare(out, seed=18, force=True), 0)

    def test_retokenize_mismatch_stops(self):
        bad = dict(self.encoders, chat=lambda text: [8] + enc(text))
        with self.assertRaises(SystemExit):
            self.run_prepare(self.dir / 'out', encoders=bad)
        self.assertFalse((self.dir / 'out' / 'prompts.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
