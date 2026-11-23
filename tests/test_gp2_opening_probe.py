"""gp2-opening-probe (scripts/gp2_opening_probe.py): build selection, openings, decode resume, summary math (CPU).

The model-dependent functions are injected: fake sample and decode functions for the layout and resume tests; the
tiny CPU models of tests/test_levers.py and tests/test_ov_t_sampler.py for the real HF sampler and the real decoder.
The summary tests use a hand-made example; each expected value is worked out in the comments.
"""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
import gp2_opening_probe as G

STOP = G.STOP_IDS[0]
QUIET = lambda m: None


# ---------------------------------------------------------------- build

def source_rows(n_train=400):
    """A fake dflash10-like source: 5 dev rows first, then train rows of five id kinds in a fixed cycle."""
    kinds = (('chat', 'nemotron-chat'), ('stem', 'nemotron-stem'), ('math', 'nemotron-math'), ('code', 'nemotron-code'),
             ('code', 'codealpaca'))
    rows = [dict(id=f'dev{j}', domain='code', prompt=f'd{j}', input_ids=[1, 2], partition='validation') for j in range(5)]
    for j in range(n_train):
        domain, prefix = kinds[j % 5]
        rows.append(dict(id=f'{prefix}:{j}', domain=domain, prompt=f'q{j}', input_ids=list(range(3 + j % 7)),
                         partition='train', origin=dict(row=j)))
    return rows


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'prompts.jsonl'
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in source_rows()))
        self.counts = dict(chat=12, stem=8, math=6, code=5)

    def tearDown(self):
        self.tmp.cleanup()

    def select(self, seed=17, min_index=200):
        cands, info = G.dflash_candidates(G.iter_train_rows(self.path), min_index)
        return G.select_prompts(cands, self.counts, seed), cands, info

    def test_train_index_counts_only_train_rows(self):
        got = list(G.iter_train_rows(self.path))
        self.assertEqual([i for i, _ in got], list(range(400)))
        self.assertEqual(got[0][1]['id'], 'nemotron-chat:0')  # the 5 dev rows have no train index

    def test_only_rows_from_the_min_index_and_no_codealpaca(self):
        rows, cands, info = self.select()
        self.assertEqual(info, dict(train_rows=400, below_min_index=200, ignored=40))  # 40 CodeAlpaca rows >= 200
        self.assertEqual({d: len(c) for d, c in cands.items()}, dict(chat=40, stem=40, math=40, code=40))
        self.assertEqual(len(rows), 31)
        for r in rows:
            self.assertGreaterEqual(r['train_index'], 200)
            self.assertEqual(int(r['id'].split(':')[1]), r['train_index'])
            self.assertTrue(r['id'].startswith(G.ID_PREFIX[r['domain']]))
            self.assertIsNone(r['answer'])
        self.assertEqual({d: sum(r['domain'] == d for r in rows) for d in self.counts}, self.counts)
        self.assertEqual(len({r['id'] for r in rows}), 31)

    def test_selection_is_fixed_by_the_seed(self):
        a, b = self.select()[0], self.select()[0]
        self.assertEqual(a, b)
        self.assertNotEqual([r['id'] for r in a], [r['id'] for r in self.select(seed=18)[0]])

    def test_too_few_candidates_stop_the_build(self):
        with self.assertRaises(SystemExit):
            self.select(min_index=380)  # 4 chat candidates, 12 needed

    def test_order_spreads_each_domain(self):
        rows = self.select()[0]
        # Each quarter of the file holds chat rows; the order of a domain is its sample order.
        for q in range(4):
            self.assertIn('chat', [r['domain'] for r in rows[q * 8:(q + 1) * 8]])
        cands = G.dflash_candidates(G.iter_train_rows(self.path), 200)[0]
        import random
        want = random.Random('17:stem').sample(cands['stem'], 8)
        self.assertEqual([r['id'] for r in rows if r['domain'] == 'stem'], [r['id'] for r in want])

    def test_gsm8k_candidates_drop_test_prompts_and_rows_without_gold(self):
        fmt = lambda r: r['question'] + G.GSM8K_SUFFIX
        hf = [dict(question='A  test Question?', answer='x #### 4'), dict(question='new one', answer='y #### 1,200'),
              dict(question='no gold', answer='no number'), dict(question='other', answer='z #### 7')]
        cache = Path(self.tmp.name) / 'gsm8k.jsonl'
        cache.write_text(json.dumps(dict(turns=['a test question?' + G.GSM8K_SUFFIX])) + '\n')
        cands, info = G.gsm8k_candidates(hf, G.gsm8k_eval_texts(cache), fmt)
        self.assertEqual([c['id'] for c in cands], ['gsm8k:train:1', 'gsm8k:train:3'])
        self.assertEqual(info, dict(pool=4, eval_overlap=1, no_gold=1))
        self.assertEqual(cands[0]['prompt'], 'new one' + G.GSM8K_SUFFIX)
        self.assertEqual(cands[0]['answer'], 'y #### 1,200')

    def test_selection_and_shards(self):
        rows = [dict(id=f'p{j}') for j in range(10)]
        self.assertEqual([r['id'] for r in G.selected(rows, 4, 2)], [f'p{j}' for j in range(8)])
        self.assertEqual([r['id'] for r in G.shard_rows(rows, 1, 4, 2)], ['p1', 'p5'])
        ids = [r['id'] for k in range(3) for r in G.shard_rows(rows, k, 3)]
        self.assertEqual(sorted(ids), sorted(r['id'] for r in rows))

    def test_prompt_seed_rule(self):
        import hashlib
        self.assertEqual(G.prompt_seed(17, 'abc'), 17 * 1000003 + int(hashlib.sha256(b'abc').hexdigest()[:8], 16))
        import dr_v1_collect as D
        self.assertEqual(G.prompt_seed(17, 'abc'), D.batch_seed(17, 'abc'))


# ---------------------------------------------------------------- openings and decode with fakes

def fake_rows(n=6):
    return [dict(id=f'p{j}', domain=('chat', 'stem', 'math')[j % 3], prompt=f'q{j}', answer=None,
                 input_ids=list(range(4 + j))) for j in range(n)]


def fake_sample(input_ids, seed, k=4, samples=3):
    """Greedy: k tokens. Sample 2 of the prompt with 5 tokens ends with a stop id after 2 tokens (short)."""
    n = len(input_ids)
    sampled = [[200 + n + s] * k for s in range(samples)]
    if n == 5:
        sampled[1] = [9, STOP, G.STOP_IDS[1], G.STOP_IDS[1]]  # HF pads after the stop id
    return [100 + n] * k, sampled


def fake_decode(input_ids, max_new_tokens):
    """Deterministic: the continuation depends on the input only."""
    n = 5 + sum(input_ids) % 4
    out = [sum(input_ids) % 50 + 1] * n + [STOP]
    return dict(output_ids=out, completed=True, trace=[3, len(out) - 3], rounds=2, seconds=0.01)


class OpeningsAndDecode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = fake_rows()
        self.o_path = G.openings_path(self.root, 'run')

    def tearDown(self):
        self.tmp.cleanup()

    def openings(self, rows=None, sample=fake_sample):
        done = G.read_openings(self.o_path, repair=True, log=QUIET)
        todo = [r for r in (rows or self.rows) if r['id'] not in done]
        G.run_openings(todo, sample, self.o_path, 17, 4, 3, G.STOP_IDS, log=QUIET)
        return G.read_openings(self.o_path, log=QUIET)

    def test_cut_opening(self):
        self.assertEqual(G.cut_opening([1, 2, 3, 4, 5], 4), ([1, 2, 3, 4], False))
        self.assertEqual(G.cut_opening([1, STOP, 7, 7], 4), ([1, STOP], True))
        self.assertEqual(G.cut_opening([1, 2, 3, G.STOP_IDS[1]], 4), ([1, 2, 3, G.STOP_IDS[1]], True))
        self.assertEqual(G.cut_opening([1, 2, 3, 4, STOP], 4), ([1, 2, 3, 4], False))  # a stop id after K does not count
        with self.assertRaises(ValueError):
            G.cut_opening([1, 2], 4)

    def test_opening_records_and_short_arm(self):
        got = self.openings()
        self.assertEqual(set(got), {r['id'] for r in self.rows})
        rec = got['p1']  # 5 prompt tokens: sample 2 is short
        self.assertEqual(rec['seed'], G.prompt_seed(17, 'p1'))
        self.assertEqual([e['arm'] for e in rec['arms']], [0, 1, 2, 3])
        self.assertEqual([e['short'] for e in rec['arms']], [False, False, True, False])
        self.assertEqual(rec['arms'][0]['ids'], [105] * 4)
        self.assertEqual(rec['arms'][2]['ids'], [9, STOP])

    def test_openings_resume_skips_done_prompts_and_repairs_a_truncated_line(self):
        calls = []

        def counting(input_ids, seed):
            calls.append(len(input_ids))
            return fake_sample(input_ids, seed)
        self.openings(self.rows[:2], counting)
        with self.o_path.open('a') as f:
            f.write('{"prompt_id": "p2", "arm')  # a crash in the middle of a line
        calls.clear()
        got = self.openings(sample=counting)
        self.assertEqual(calls, [len(r['input_ids']) for r in self.rows[2:]])
        self.assertEqual(len(self.o_path.read_text().splitlines()), 6)
        self.assertEqual(set(got), {r['id'] for r in self.rows})

    def test_sampler_with_a_wrong_count_stops(self):
        with self.assertRaises(RuntimeError):
            G.run_openings(self.rows[:1], lambda i, s: ([1] * 4, [[2] * 4]), self.o_path, 17, 4, 3, G.STOP_IDS, log=QUIET)

    def decode(self, shard, num_shards, decode=fake_decode, limit=None):
        openings = G.read_openings(self.o_path, log=QUIET)
        out = G.decode_path(self.root, 'run', shard, num_shards)
        done = G.read_decoded(out, repair=True, log=QUIET)
        plan = G.decode_plan(G.shard_rows(self.rows, shard, num_shards, limit), openings, done)
        G.run_decode(plan, decode, out, max_total=20, log=QUIET)
        return G.read_decoded(out, log=QUIET)

    def test_decode_records_and_short_arm_is_not_decoded(self):
        self.openings()
        calls = []

        def counting(input_ids, max_new_tokens):
            calls.append((tuple(input_ids), max_new_tokens))
            return fake_decode(input_ids, max_new_tokens)
        got = {}
        for k in range(2):
            got.update(self.decode(k, 2, counting))
        self.assertEqual(len(got), 6 * 4)
        self.assertEqual(len(calls), 6 * 4 - 1)  # the short arm has a line and no decode call
        short = got[('p1', 2)]
        self.assertEqual((short['short'], short['output_ids'], short['trace'], short['rounds'], short['opening_ids']),
                         (True, [], [], 0, [9, STOP]))
        rec = got[('p3', 1)]
        self.assertEqual(sorted(rec), sorted(['prompt_id', 'domain', 'arm', 'short', 'opening_ids', 'output_ids',
                                              'completed', 'trace', 'rounds', 'seconds']))
        # The decoder gets prompt + opening and the cap minus the opening length.
        row = self.rows[3]
        self.assertIn((tuple(row['input_ids'] + rec['opening_ids']), 20 - 4), calls)
        self.assertEqual(rec['output_ids'], fake_decode(row['input_ids'] + rec['opening_ids'], 16)['output_ids'])
        self.assertEqual(rec['domain'], row['domain'])

    def test_decode_resume_skips_done_arms_and_repairs_a_truncated_line(self):
        self.openings()
        calls = []

        def counting(input_ids, max_new_tokens):
            calls.append(tuple(input_ids))
            return fake_decode(input_ids, max_new_tokens)

        def crash_after_5(input_ids, max_new_tokens):
            if len(calls) == 5:
                raise KeyboardInterrupt
            return counting(input_ids, max_new_tokens)
        with self.assertRaises(KeyboardInterrupt):
            self.decode(0, 1, crash_after_5)
        out = G.decode_path(self.root, 'run', 0, 1)
        self.assertEqual(len(out.read_text().splitlines()), 5)
        with out.open('a') as f:
            f.write('{"prompt_id": "p1", "arm": 1, "sho')
        first = list(calls)
        calls.clear()
        got = self.decode(0, 1, counting)
        self.assertTrue(out.read_bytes().endswith(b'\n'))
        self.assertEqual(len(got), 24)
        self.assertEqual(len(out.read_text().splitlines()), 24)  # no line two times
        self.assertEqual(len(calls), 23 - 5)
        self.assertFalse(set(calls) & set(first))
        calls.clear()
        self.decode(0, 1, counting)
        self.assertEqual(calls, [])  # all done: no call

    def test_decode_stops_on_missing_or_changed_openings_and_other_shards(self):
        self.openings(self.rows[:4])
        with self.assertRaises(SystemExit):  # p4, p5 have no opening
            self.decode(0, 1)
        self.openings()
        self.decode(0, 2)
        with self.assertRaises(SystemExit):  # the shard file of 2 shards read as shard 0 of 3
            out3 = G.decode_path(self.root, 'run', 0, 3)
            out3.write_bytes(G.decode_path(self.root, 'run', 0, 2).read_bytes())
            self.decode(0, 3)
        # New openings under old decode lines stop the run.
        self.o_path.unlink()
        self.openings(sample=lambda i, s: ([1] * 4, [[2] * 4, [3] * 4, [4] * 4]))
        with self.assertRaises(SystemExit):
            self.decode(0, 2)

    def test_bad_decode_result_stops(self):
        self.openings()
        with self.assertRaises(RuntimeError):
            self.decode(0, 1, lambda i, m: dict(output_ids=[1] * (m + 1), completed=False, trace=[m + 1], rounds=1,
                                                seconds=0.0))

    def test_meta_with_other_settings_stops(self):
        path = self.root / 'run' / 'meta.json'
        meta = lambda **kw: dict(settings=dict(dict(k=32, seed=17), **kw), starts=[dict(n=0)])
        G.ensure_meta(path, meta(), ('k', 'seed'))
        got = G.ensure_meta(path, meta(), ('k', 'seed'))
        self.assertEqual(len(got['starts']), 2)
        with self.assertRaises(SystemExit):
            G.ensure_meta(path, meta(seed=18), ('k', 'seed'))


class MainFlow(unittest.TestCase):
    """main() with the model loaders replaced by fakes: openings -> decode in 2 shards -> summarize; dry run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rows = fake_rows(8)
        folder = self.root / G.EXPERIMENT
        folder.mkdir(parents=True)
        (folder / 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        drafter = self.root / 'drafter'
        drafter.mkdir()
        (drafter / 'model.safetensors').write_bytes(b'fake weights')
        self.base = ['--data-root', str(self.root), '--drafter', str(drafter), '--k', '4', '--max-total', '200']
        sample = lambda ids, seed: fake_sample(ids, seed, 4, G.SAMPLES)

        def decode(input_ids, max_new_tokens):  # 70 to 100 tokens, rounds of 5 (the last one shorter)
            n = 70 + sum(input_ids) % 31
            return dict(output_ids=[3] * (n - 1) + [STOP], completed=True, trace=[5] * (n // 5) + ([n % 5] if n % 5 else []),
                        rounds=-(-n // 5), seconds=0.0)
        self.patches = [mock.patch.object(G, 'load_sampler', lambda a: sample),
                        mock.patch.object(G, 'load_decoder', lambda a, cfg: decode),
                        mock.patch.object(G, 'require_cuda', lambda: 'fake gpu'),
                        mock.patch.object(G, 'log', QUIET)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_dry_run_writes_nothing(self):
        before = sorted(self.root.rglob('*'))
        for step in ([], ['--openings'], ['--decode', '--num-shards', '2', '--shard', '1'], ['--summarize']):
            self.assertEqual(G.main(self.base + step + ['--dry-run']), 0)
        self.assertEqual(sorted(self.root.rglob('*')), before)

    def test_openings_decode_summarize(self):
        self.assertEqual(G.main(self.base + ['--openings']), 0)
        for k in range(2):
            self.assertEqual(G.main(self.base + ['--decode', '--shard', str(k), '--num-shards', '2']), 0)
        run = self.root / G.EXPERIMENT
        self.assertEqual(len((run / 'openings.jsonl').read_text().splitlines()), 8)
        lines = [json.loads(x) for k in range(2) for x in G.decode_path(self.root, G.EXPERIMENT, k, 2).read_text().splitlines()]
        self.assertEqual(len(lines), 8 * 9)
        meta = json.loads(G.decode_meta_path(self.root, G.EXPERIMENT, 0, 2).read_text())
        self.assertEqual(meta['settings']['rule']['config']['enabled'], False)
        self.assertEqual(meta['settings']['openings']['seed'], 17)
        # A decode with other settings than the openings stops.
        with self.assertRaises(SystemExit):
            G.main(self.base + ['--decode', '--shard', '0', '--num-shards', '2', '--seed', '18'])
        with self.assertRaises(SystemExit):
            G.main(self.base[:4] + ['--k', '4', '--max-total', '100', '--decode', '--shard', '0', '--num-shards', '2'])
        out = self.root / 'out'
        self.assertEqual(G.main(self.base + ['--summarize', '--out-dir', str(out)]), 0)
        s = json.loads((out / 'summary.json').read_text())
        self.assertIn(s['decision'], ('GO', 'NO-GO', 'UNCLEAR'))
        self.assertEqual(s['prompts_in_tables'], 8)
        self.assertEqual(s['sets']['all']['unguarded']['counts']['arms_short'], 1)
        self.assertIn('Selection noise inflates', (out / 'summary.md').read_text())
        self.assertIn(f'**Decision: {s["decision"]}**', (out / 'summary.md').read_text())

    def test_smoke_limit_and_missing_shard(self):
        args = self.base + ['--limit', '1', '--num-shards', '2']
        self.assertEqual(G.main(args + ['--openings']), 0)
        smoke = self.root / (G.EXPERIMENT + '-smoke')
        self.assertEqual(len((smoke / 'openings.jsonl').read_text().splitlines()), 2)
        self.assertEqual(G.main(args + ['--decode', '--shard', '0']), 0)
        with self.assertRaises(SystemExit):  # shard 1 is missing
            G.main(self.base + ['--summarize', '--run', G.EXPERIMENT + '-smoke', '--out-dir', str(self.root / 'o')])
        self.assertEqual(G.main(self.base + ['--summarize', '--run', G.EXPERIMENT + '-smoke', '--out-dir',
                                             str(self.root / 'o'), '--allow-partial']), 0)
        s = json.loads((self.root / 'o' / 'summary.json').read_text())
        self.assertEqual((s['prompts_in_tables'], s['partial_prompts']), (1, 1))


# ---------------------------------------------------------------- summary math on a hand-made example

def arm(number, n, trace, completed=True, opening=None, short=False, correct=None):
    """One decode line. The continuation has n tokens; token 777 marks a correct gsm8k answer."""
    out = [5] * n
    if correct:
        out[0] = 777
    return dict(arm=number, short=short, opening_ids=opening or [number] * 4, output_ids=[] if short else out,
                completed=completed, trace=[] if short else list(trace), rounds=0 if short else len(trace))


EXAMPLE = {
    # chat. Arm 0: 64 tokens, 16 rounds of 4: score 4; half A 32/8 = 4, half B 32/8 = 4.
    'P1': ('chat', [
        arm(0, 64, [4] * 16),
        arm(1, 64, [8] * 4 + [2] * 16),      # full 64/20 = 3.2; A 32/4 = 8; B 32/16 = 2
        arm(2, 64, [4] * 8 + [8] * 4),       # full 64/12 = 5.33; A 32/8 = 4; B 32/4 = 8
        arm(3, 40, [16, 8, 8, 8]),           # length 0.625 of arm 0: guard (b). Full 40/4 = 10; A 24/2 = 12; B 16/2 = 8
        arm(4, 0, [], short=True, opening=[9, STOP]),
    ]),
    # stem. Arm 0: 96 tokens, 12 rounds of 8: score 8; A 48/6; B 48/6.
    'P2': ('stem', [
        arm(0, 96, [8] * 12),
        arm(1, 96, [16] * 6, completed=False),   # guard (a). Full 16
        arm(2, 96, [4] * 24),                    # full 4
        arm(3, 96, [8] * 12, opening=[0] * 4),   # the same opening as arm 0; full 8
        arm(4, 96, [4] * 24, opening=[2] * 4),   # the same opening as arm 2; full 4
    ]),
    # gsm8k, arm 0 correct. Arm 0: 64 tokens, 8 rounds of 8: score 8; A 32/4; B 32/4.
    'P3': ('gsm8k', [
        arm(0, 64, [8] * 8, correct=True),
        arm(1, 64, [16] * 4),                          # wrong: guard (c). Full 16
        arm(2, 64, [16, 16, 8, 8, 8, 8], correct=True),  # full 64/6; A 32/2 = 16; B 32/4 = 8
        arm(3, 64, [4] * 16, correct=True),            # full 4
        arm(4, 0, [], short=True, opening=[9, STOP]),
    ]),
    # gsm8k, arm 0 wrong: the prompt is not used with the guards.
    'P4': ('gsm8k', [arm(0, 64, [8] * 8), arm(1, 64, [16] * 4, correct=True), arm(2, 64, [8] * 8, correct=True),
                     arm(3, 64, [8] * 8), arm(4, 64, [8] * 8)]),
    # chat, the arm 0 continuation has fewer than 64 tokens: never used.
    'P5': ('chat', [arm(0, 40, [8] * 5), arm(1, 64, [16] * 4), arm(2, 64, [16] * 4), arm(3, 64, [16] * 4),
                    arm(4, 64, [16] * 4)]),
    # math, arm 0 is short: never used.
    'P6': ('math', [arm(0, 0, [], short=True, opening=[STOP]), arm(1, 64, [16] * 4), arm(2, 64, [16] * 4),
                    arm(3, 64, [16] * 4), arm(4, 64, [16] * 4)]),
}


def example_table():
    prompts = [dict(id=p, domain=d, answer='#### 1') for p, (d, _) in EXAMPLE.items()]
    openings = {p: dict(prompt_id=p, arms=[dict(arm=a['arm'], ids=a['opening_ids'], short=a['short']) for a in arms])
                for p, (_, arms) in EXAMPLE.items()}
    decoded = {(p, a['arm']): dict(a, prompt_id=p) for p, (_, arms) in EXAMPLE.items() for a in arms}
    grade = lambda row, ids: 777 in ids
    return prompts, openings, decoded, grade


class SummaryMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prompts, openings, decoded, grade = example_table()
        cls.entries, cls.partial = G.prompt_table(prompts, openings, decoded, grade)
        cls.s = G.summarize(cls.entries, boot=200, seed=0)

    def get(self, name, mode, key):
        return self.s['sets'][name][mode][key]

    def value(self, name, mode, key):
        return self.get(name, mode, key)['value']

    def test_arm_stats_cut_the_last_round_at_the_continuation_end(self):
        st = G.arm_stats(dict(output_ids=[1] * 10, trace=[4, 4, 6]))  # the last round goes 4 tokens past the end
        self.assertEqual((st['n'], st['tokens'], st['rounds'], st['raw_tokens']), (10, 10, 3, 14))
        self.assertEqual((st['a_tokens'], st['a_rounds'], st['b_tokens'], st['b_rounds']), (8, 2, 2, 1))
        st = G.arm_stats(dict(output_ids=[1] * 9, trace=[4, 4]))  # the stop id is the token after the last round
        self.assertEqual((st['tokens'], st['rounds'], st['a_rounds'], st['b_rounds']), (8, 2, 2, 0))  # 2 x 4 < 9: half A
        st = G.arm_stats(dict(output_ids=[1] * 8, trace=[4, 4]))
        self.assertEqual((st['tokens'], st['a_rounds'], st['b_rounds']), (8, 1, 1))  # a round at the middle is half B
        st = G.arm_stats(dict(output_ids=[1] * 40, trace=[16, 8, 8, 8]))
        self.assertEqual((st['a_tokens'], st['a_rounds'], st['b_tokens'], st['b_rounds']), (24, 2, 16, 2))

    def test_table_flags(self):
        by = {e['prompt_id']: e for e in self.entries}
        self.assertEqual(self.partial, [])
        self.assertEqual([by[p]['duplicates'] for p in EXAMPLE], [0, 2, 0, 0, 0, 0])
        self.assertEqual([a['correct'] for a in by['P3']['arms']], [True, False, True, True, None])
        self.assertEqual([a['correct'] for a in by['P1']['arms']], [None] * 5)
        self.assertFalse(by['P1']['arms'][4]['usable'])

    def test_chat_guarded(self):
        # Used: P1. Candidates: arms 1 and 2 (arm 3 fails the length guard, arm 4 is short).
        self.assertEqual(self.get('chat', 'guarded', 'prompts_used'), 1)
        self.assertAlmostEqual(self.get('chat', 'guarded', 'arm0_tokens_per_round'), 4.0)
        # mean: tokens (64 + 64) / 2 = 64, rounds (20 + 12) / 2 = 16 -> 4.0; arm 0 is 4.0.
        self.assertAlmostEqual(self.value('chat', 'guarded', 'mean_vs_arm0'), 1.0)
        # oracle: arm 2 (5.33 > 3.2) -> (64 / 12) / 4.
        self.assertAlmostEqual(self.value('chat', 'guarded', 'oracle_vs_arm0'), 4 / 3)
        # held-out: best half A is arm 1 (8 > 4): its half B is 32 tokens / 16 rounds. Best half B is arm 2 (8 > 2):
        # its half A is 32 tokens / 8 rounds. (32 + 32) / (16 + 8) = 2.67; arm 0 is 4.0.
        self.assertAlmostEqual(self.value('chat', 'guarded', 'heldout_vs_arm0'), 2 / 3)
        self.assertAlmostEqual(self.value('chat', 'guarded', 'heldout_with_arm0_vs_arm0'), 2 / 3)  # arm 0 never wins
        self.assertAlmostEqual(self.value('chat', 'guarded', 'oracle_rounds_ratio'), 12 / 16)
        self.assertAlmostEqual(self.value('chat', 'guarded', 'oracle_length_ratio'), 1.0)
        self.assertAlmostEqual(self.value('chat', 'guarded', 'heldout_rounds_ratio'), (20 + 12) / 32)
        self.assertAlmostEqual(self.value('chat', 'guarded', 'heldout_length_ratio'), 1.0)
        self.assertEqual(self.get('chat', 'guarded', 'share_arm0_at_least_best'), 0.0)
        c = self.get('chat', 'guarded', 'counts')
        self.assertEqual((c['prompts'], c['prompts_used'], c['drop_arm0_under_min_tokens'], c['arms_short'],
                          c['reject_length'], c['candidates'], c['sampled_arms']), (2, 1, 1, 1, 1, 2, 8))
        # One prompt: each bootstrap resample is that prompt, so the interval is the value.
        e = self.get('chat', 'guarded', 'oracle_vs_arm0')
        self.assertAlmostEqual(e['lo'], e['value'])
        self.assertAlmostEqual(e['hi'], e['value'])

    def test_chat_unguarded(self):
        # Candidates: arms 1, 2 and 3.
        # mean: tokens (64 + 64 + 40) / 3 = 56, rounds (20 + 12 + 4) / 3 = 12 -> 4.67 / 4.
        self.assertAlmostEqual(self.value('chat', 'unguarded', 'mean_vs_arm0'), (56 / 12) / 4)
        self.assertAlmostEqual(self.value('chat', 'unguarded', 'oracle_vs_arm0'), 10 / 4)  # arm 3
        # held-out: best half A is arm 3 (12): its half B is 16 / 2. Best half B: arms 2 and 3 have 8; the lowest arm
        # number wins: arm 2, half A 32 / 8. (16 + 32) / (2 + 8) = 4.8.
        self.assertAlmostEqual(self.value('chat', 'unguarded', 'heldout_vs_arm0'), 4.8 / 4)
        self.assertAlmostEqual(self.value('chat', 'unguarded', 'oracle_length_ratio'), 40 / 64)
        self.assertAlmostEqual(self.value('chat', 'unguarded', 'oracle_rounds_ratio'), 4 / 16)
        self.assertNotIn('reject_length', self.get('chat', 'unguarded', 'counts'))

    def test_stem_guarded_and_duplicates(self):
        # Used: P2. Candidates: arms 2, 3, 4 (arm 1 fails the completed guard).
        # mean: tokens 96, rounds (24 + 12 + 24) / 3 = 20 -> 4.8 / 8.
        self.assertAlmostEqual(self.value('stem', 'guarded', 'mean_vs_arm0'), 0.6)
        self.assertAlmostEqual(self.value('stem', 'guarded', 'oracle_vs_arm0'), 1.0)  # arm 3 = arm 0's opening
        self.assertAlmostEqual(self.value('stem', 'guarded', 'heldout_vs_arm0'), 1.0)
        self.assertEqual(self.get('stem', 'guarded', 'share_arm0_at_least_best'), 1.0)
        self.assertEqual(self.get('stem', 'guarded', 'counts')['reject_completed'], 1)
        self.assertEqual(self.get('stem', 'guarded', 'counts')['duplicate_openings'], 2)
        self.assertEqual(self.get('stem', 'guarded', 'duplicate_openings_per_prompt'), 2.0)
        self.assertAlmostEqual(self.value('stem', 'unguarded', 'oracle_vs_arm0'), 2.0)  # arm 1: 16 / 8

    def test_primary_set_is_pooled_over_prompts(self):
        # P1 and P2. Arm 0: (64 + 96) / (16 + 12) = 5.714.
        base = 160 / 28
        self.assertAlmostEqual(self.get(G.PRIMARY, 'guarded', 'arm0_tokens_per_round'), base)
        self.assertAlmostEqual(self.value(G.PRIMARY, 'guarded', 'mean_vs_arm0'), (160 / (16 + 20)) / base)
        self.assertAlmostEqual(self.value(G.PRIMARY, 'guarded', 'oracle_vs_arm0'), (160 / (12 + 12)) / base)
        # held-out: P1 gives 64 tokens / 24 rounds, P2 gives 96 / 12 (arm 3, the two directions).
        self.assertAlmostEqual(self.value(G.PRIMARY, 'guarded', 'heldout_vs_arm0'), (160 / 36) / base)
        self.assertAlmostEqual(self.value(G.PRIMARY, 'guarded', 'heldout_with_arm0_vs_arm0'), (160 / 36) / base)
        self.assertAlmostEqual(self.value(G.PRIMARY, 'guarded', 'oracle_rounds_ratio'), 24 / 28)
        self.assertEqual(self.get(G.PRIMARY, 'guarded', 'share_arm0_at_least_best'), 0.5)
        # Unguarded oracle: P1 arm 3 (40 tokens, 4 rounds), P2 arm 1 (96 tokens, 6 rounds).
        self.assertAlmostEqual(self.value(G.PRIMARY, 'unguarded', 'oracle_vs_arm0'), (136 / 10) / base)
        e = self.get(G.PRIMARY, 'guarded', 'oracle_vs_arm0')
        self.assertLessEqual(e['lo'], e['value'])
        self.assertGreaterEqual(e['hi'], e['value'])
        self.assertEqual(e['prompts'], 2)
        # The resamples hold P1 two times (4/3), P2 two times (1.0) or the two prompts.
        self.assertAlmostEqual(e['lo'], 1.0)
        self.assertAlmostEqual(e['hi'], 4 / 3)

    def test_gsm8k_correctness_guard(self):
        # Guarded: only P3 (arm 0 of P4 is wrong). Candidates: arms 2 and 3 (arm 1 is wrong, arm 4 is short).
        c = self.get('gsm8k', 'guarded', 'counts')
        self.assertEqual((c['prompts_used'], c['drop_arm0_wrong'], c['reject_wrong']), (1, 1, 1))
        # mean: tokens 64, rounds (6 + 16) / 2 = 11 -> (64 / 11) / 8.
        self.assertAlmostEqual(self.value('gsm8k', 'guarded', 'mean_vs_arm0'), (64 / 11) / 8)
        self.assertAlmostEqual(self.value('gsm8k', 'guarded', 'oracle_vs_arm0'), (64 / 6) / 8)
        # held-out: arm 2 has the best half A (16) and the best half B (8 > 4): 64 tokens / 6 rounds.
        self.assertAlmostEqual(self.value('gsm8k', 'guarded', 'heldout_vs_arm0'), (64 / 6) / 8)
        # With arm 0: half A selects arm 2 (16 > 8), measured on B: 32 / 4. Half B: arm 0 and arm 2 have 8; the lowest
        # arm number wins: arm 0, measured on A: 32 / 4. (32 + 32) / (4 + 4) = 8 = arm 0.
        self.assertAlmostEqual(self.value('gsm8k', 'guarded', 'heldout_with_arm0_vs_arm0'), 1.0)
        # Unguarded: P3 (arm 1: 64 / 4) and P4 (arm 1: 64 / 4); arm 0: 128 / 16.
        self.assertEqual(self.get('gsm8k', 'unguarded', 'prompts_used'), 2)
        self.assertAlmostEqual(self.value('gsm8k', 'unguarded', 'oracle_vs_arm0'), 2.0)

    def test_all_set_and_dropped_prompts(self):
        c = self.get('all', 'guarded', 'counts')
        self.assertEqual((c['prompts'], c['prompts_used'], c['drop_arm0_short'], c['drop_arm0_under_min_tokens'],
                          c['drop_arm0_wrong']), (6, 3, 1, 1, 1))
        # P1, P2, P3: oracle (64 + 96 + 64) / (12 + 12 + 6) against arm 0 (64 + 96 + 64) / (16 + 12 + 8).
        self.assertAlmostEqual(self.value('all', 'guarded', 'oracle_vs_arm0'), (224 / 30) / (224 / 36))
        self.assertEqual(self.get('math', 'guarded', 'prompts_used'), 0)
        self.assertIsNone(self.value('math', 'guarded', 'oracle_vs_arm0'))

    def test_persistence_is_the_within_prompt_correlation(self):
        # chat guarded: arm 0 and arms 1, 2 of P1. Half A scores (4, 8, 4), half B scores (4, 2, 8).
        a, b = np.array([4.0, 8.0, 4.0]), np.array([4.0, 2.0, 8.0])
        want = np.corrcoef(a, b)[0, 1]  # one prompt: centering per prompt = plain correlation
        self.assertAlmostEqual(self.value('chat', 'guarded', 'persistence'), want)
        self.assertEqual(self.get('chat', 'guarded', 'persistence')['pairs'], 3)
        # Two prompts: center each prompt, then pool. P2 guarded: arms 0, 2, 3, 4 with A = B = (8, 4, 8, 4).
        a2 = np.array([8.0, 4.0, 8.0, 4.0])
        da, db = np.concatenate([a - a.mean(), a2 - a2.mean()]), np.concatenate([b - b.mean(), a2 - a2.mean()])
        want = (da * db).sum() / np.sqrt((da ** 2).sum() * (db ** 2).sum())
        self.assertAlmostEqual(self.value(G.PRIMARY, 'guarded', 'persistence'), want)

    def test_uncut_trace_value_is_reported(self):
        # No trace of the example goes past the end, so the uncut value equals the main value.
        self.assertAlmostEqual(self.get('chat', 'guarded', 'mean_vs_arm0_uncut_trace'),
                               self.value('chat', 'guarded', 'mean_vs_arm0'))

    def test_bootstrap_is_reproducible(self):
        again = G.summarize(self.entries, boot=200, seed=0)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.s, sort_keys=True))

    def test_partial_prompts(self):
        prompts, openings, decoded, grade = example_table()
        del decoded[('P2', 3)]
        with self.assertRaises(SystemExit):
            G.prompt_table(prompts, openings, decoded, grade)
        entries, partial = G.prompt_table(prompts, openings, decoded, grade, allow_partial=True)
        self.assertEqual((len(entries), partial), (5, ['P2']))
        decoded[('P2', 3)] = dict(EXAMPLE['P2'][1][3], prompt_id='P2', opening_ids=[1, 1, 1, 1])
        with self.assertRaises(SystemExit):  # the decoded opening is not the one of openings.jsonl
            G.prompt_table(prompts, openings, decoded, grade)

    def test_decision_limits(self):
        e = lambda v, lo=None, hi=None: dict(value=v, lo=v if lo is None else lo, hi=v if hi is None else hi)
        d = lambda held, oracle: G.decide(dict(heldout_vs_arm0=held, oracle_vs_arm0=oracle, prompts_used=10))[0]
        self.assertEqual(d(e(1.06, 1.01, 1.10), e(1.12)), 'GO')
        self.assertEqual(d(e(1.05, 1.001, 1.10), e(1.10)), 'GO')
        self.assertEqual(d(e(1.06, 1.00, 1.10), e(1.12)), 'UNCLEAR')      # lower end not above 1.00
        self.assertEqual(d(e(1.06, 1.01, 1.10), e(1.09)), 'UNCLEAR')      # oracle below 1.10 and not below 1.05
        self.assertEqual(d(e(1.04, 1.01, 1.07), e(1.20)), 'UNCLEAR')      # held-out below 1.05
        self.assertEqual(d(e(1.06, 1.01, 1.10), e(1.04)), 'NO-GO')        # oracle below 1.05
        self.assertEqual(d(e(1.00, 0.98, 1.02), e(1.20)), 'NO-GO')        # held-out upper end below 1.03
        self.assertEqual(d(e(1.00, 0.98, 1.03), e(1.20)), 'UNCLEAR')
        self.assertEqual(d(e(None), e(None)), 'NO-DATA')
        self.assertEqual(self.s['decision'], 'NO-GO')  # the example: held-out upper end below 1.03
        self.assertEqual(self.s['decision_detail']['set'], G.PRIMARY)


# ---------------------------------------------------------------- real sampler and decoder on tiny CPU models

class TinySampler(unittest.TestCase):
    def test_hf_opening_sampler_on_a_tiny_model(self):
        from test_ov_t_sampler import tiny, PAD, VOCAB
        model = tiny()
        sample = G.make_opening_sampler(model, PAD, k=6, samples=5, temperature=0.8, top_p=0.95, stop_ids=(VOCAB + 5,))
        prompt = [11, 12, 13, 14, 15]
        greedy, sampled = sample(prompt, 123)
        self.assertEqual(len(greedy), 6)
        self.assertEqual([len(s) for s in sampled], [6] * 5)
        # Greedy = the argmax path of the model.
        ids = list(prompt)
        with torch.no_grad():
            for _ in range(6):
                ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
        self.assertEqual(greedy, ids[5:])
        again = sample(prompt, 123)
        self.assertEqual(again, (greedy, sampled))  # the seed fixes the samples
        other = sample(prompt, 124)
        self.assertEqual(other[0], greedy)
        self.assertNotEqual(other[1], sampled)
        self.assertGreater(len({tuple(s) for s in sampled}), 1)  # the samples differ
        rec = G.opening_record(dict(id='p', domain='chat'), 123, greedy, sampled, 6, (VOCAB + 5,))
        self.assertEqual([e['short'] for e in rec['arms']], [False] * 6)


class TinyDecoder(unittest.TestCase):
    """make_decode with the real admission.generate_with_admission on the tiny models of tests/test_levers.py."""

    @classmethod
    def setUpClass(cls):
        from test_levers import tiny_models, VOCAB, BLOCK
        torch.manual_seed(3)
        cls.target, cls.draft = tiny_models()
        with torch.no_grad():  # the plain tiny drafter proposes only the mask token; noise gives varied blocks
            for q in cls.draft.parameters():
                q.add_(torch.randn_like(q) * 0.5)
        cls.vocab, cls.block = VOCAB, BLOCK
        cls.prompt = torch.randint(0, VOCAB - 2, (7,)).tolist()
        cls.patch = mock.patch('torch.cuda.synchronize', lambda *a, **k: None)
        cls.patch.start()
        cls.cfg = A.AdmissionConfig.from_file(ROOT / G.RULE)
        cls.decode = staticmethod(G.make_decode(cls.target, cls.draft, cls.cfg, stop_ids=(VOCAB + 5,), block_size=BLOCK))

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()

    def test_rule_file_is_the_strict_rule(self):
        self.assertEqual(self.cfg.to_dict(), A.AdmissionConfig.strict().to_dict())
        with self.assertRaises(ValueError):
            G.make_decode(self.target, self.draft, A.AdmissionConfig.delta(4.0))

    def test_strict_continuation_is_the_target_greedy_text_and_the_trace_convention_holds(self):
        full = self.decode(self.prompt, 40)
        self.assertEqual(len(full['output_ids']), 40)
        self.assertFalse(full['completed'])
        # Strict DFlash is lossless: the text is the target's greedy text.
        ids = list(self.prompt)
        with torch.no_grad():
            for _ in range(40):
                ids.append(int(self.target(torch.tensor([ids])).logits[0, -1].argmax()))
        self.assertEqual(full['output_ids'], ids[7:])
        # Arm 0: greedy opening (K = 8), then the decoder continues with the same text.
        cont = self.decode(self.prompt + full['output_ids'][:8], 32)
        self.assertEqual(cont['output_ids'], full['output_ids'][8:])
        for got in (full, cont):
            n = len(got['output_ids'])
            self.assertEqual(got['rounds'], len(got['trace']))
            self.assertTrue(all(1 <= t <= self.block for t in got['trace']))
            self.assertGreaterEqual(sum(got['trace']), n)             # the last round can go past the cap
            self.assertLess(sum(got['trace'][:-1]), n)                # each round starts inside the continuation
            st = G.arm_stats(got)
            self.assertEqual(st['tokens'], n)
            self.assertEqual(st['a_rounds'] + st['b_rounds'], got['rounds'])

    def test_stop_id_ends_the_continuation(self):
        full = self.decode(self.prompt, 40)['output_ids']
        decode = G.make_decode(self.target, self.draft, self.cfg, stop_ids=(full[0],), block_size=self.block)
        got = decode(self.prompt, 40)
        self.assertEqual(got['output_ids'], full[:1])
        self.assertTrue(got['completed'])
        self.assertEqual(G.arm_stats(got)['tokens'], 1)

    def test_a_trace_with_accepted_blocks_is_cut_at_the_cap_and_at_the_stop_id(self):
        # The tiny drafter does not predict the tiny target, so the strict trace is all ones. The free mode of
        # dr_v1_collect accepts each block on the same decoder: its trace has full blocks.
        import dr_v1_collect as D
        row = dict(id='p0', partition='train', input_ids=self.prompt)
        free = D.make_dflash_decode('free', self.target, self.draft, max_new_tokens=22, stop_ids=(self.vocab + 5,),
                                    block_size=self.block)
        with torch.no_grad():
            got = free(row)
        self.assertEqual(got['trace'], [self.block] * 6)  # 24 tokens in 6 rounds; the cap is 22
        st = G.arm_stats(got)
        self.assertEqual((st['n'], st['tokens'], st['raw_tokens'], st['rounds']), (22, 22, 24, 6))
        self.assertEqual((st['a_tokens'], st['a_rounds'], st['b_tokens'], st['b_rounds']), (12, 3, 10, 3))
        full = got['output_ids']
        k = next(i for i in range(5, len(full)) if full[i] not in full[:i])
        free = D.make_dflash_decode('free', self.target, self.draft, max_new_tokens=22, stop_ids=(full[k],),
                                    block_size=self.block)
        with torch.no_grad():
            got = free(row)
        self.assertEqual(got['output_ids'], full[:k + 1])
        st = G.arm_stats(got)
        self.assertGreaterEqual(st['raw_tokens'], st['tokens'])
        self.assertIn(st['tokens'], (k, k + 1))  # k: the stop id is the token after the last round


if __name__ == '__main__':
    unittest.main()
