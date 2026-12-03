"""CPU tests for scripts/draft_start_oracle.py (draft-start-v1 stage 2 oracle and rule analysis)."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import draft_start_oracle as D  # noqa: E402

B = 4


def rand_text(rng, L, ended, p=0.6, vocab=5, block=B, index=0, tid=None):
    """Random response and proposal table. A proposal equals the true token with probability p."""
    x = rng.integers(0, vocab, size=L)
    props = rng.integers(0, vocab, size=(L, block - 1))
    for a in range(L):
        for k in range(block - 1):
            pos = a + 1 + k
            if pos < L and rng.random() < p:
                props[a, k] = x[pos]
    p1 = rng.random((L, block - 1)).astype(np.float16).astype(np.float64)
    gap = rng.random(L)
    tagree = rng.random(L) < 0.5
    return D.Text(tid or f't{index}', x, ended, props, block, p1=p1, gap=gap, tagree=tagree, index=index)


def copy_text(t, **kw):
    args = dict(x=t.x.copy(), props=t.props.copy(), p1=t.p1.copy(), gap=t.gap.copy(), tagree=t.tagree.copy())
    args.update(kw)
    return D.Text(t.id, args['x'], t.ended, args['props'], t.B, p1=args['p1'], gap=args['gap'],
                  tagree=args['tagree'], meta=t.meta, index=t.index)


# --- independent brute force (plain Python, no shared helpers) ---

def brute_m(x, props, block, i, a):
    L = len(x)
    m = 0
    for p in range(i + 1, min(a + block - 1, L - 1) + 1):
        if props[a][p - a - 1] == x[p]:
            m += 1
        else:
            break
    return m


def brute_terminal(L, ended):
    return L - 1 if ended else L


def brute_retained(x, props, block, ended, offsets):
    L = len(x)
    N = brute_terminal(L, ended)
    best = [math.inf]

    def rec(i, r):
        if i >= N:
            best[0] = min(best[0], r)
            return
        for d in offsets:
            if d <= i:
                rec(min(N, i + brute_m(x, props, block, i, i - d) + 1), r + 1)
    rec(0, 0)
    return best[0]


def brute_restart(x, props, block, ended, mode):
    L = len(x)
    N = brute_terminal(L, ended)
    best = [math.inf]

    def rec(i, r):
        if i >= N:
            best[0] = min(best[0], r)
            return
        A = min(N - i, 1 + brute_m(x, props, block, i, i))
        if mode == 'full':
            us = range(1, A + 1)
        elif mode == 'restricted':
            us = {A, max(1, A - 1), max(1, A - 2)}
        else:
            us = [A]
        for u in us:
            rec(i + u, r + 1)
    rec(0, 0)
    return best[0]


def ovt_loop(prompt_len, resp, ended, props, block):
    """Re-implementation of the round loop of ov_t_draftability.score_batch for one text.

    Proposals come from the table row of the response-relative anchor instead of the drafter.
    """
    ids = list(range(1000, 1000 + prompt_len)) + [int(v) for v in resp]
    n = len(ids)
    padded = ids + [0] * block  # ids = zeros(T, S + block)
    limit = n - 1 if ended else n
    start = prompt_len
    accepted = []
    while start < limit:
        safe = min(start, n - 1)
        proposals = props[safe - prompt_len]
        truth = padded[safe + 1:safe + block]
        avail = max(0, min(n - 1 - safe, block - 1))
        match = 0
        for k in range(block - 1):
            if k < avail and int(proposals[k]) == truth[k]:
                match += 1
            else:
                break
        accepted.append(match)
        start += match + 1
    return accepted


def hand_text(L, ended, wrong, block=B):
    """x[p] = 10 + p; every proposal correct except the (row, col) pairs in wrong (set to -5)."""
    x = np.arange(10, 10 + L)
    props = np.full((L, block - 1), -1)
    for a in range(L):
        for k in range(block - 1):
            if a + 1 + k < L:
                props[a, k] = x[a + 1 + k]
    for a, k in wrong:
        props[a, k] = -5
    return D.Text('hand', x, ended, props, block)


class DPTest(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        for seed in range(160):
            rng = np.random.default_rng(seed)
            L = int(rng.integers(1, 10))
            ended = bool(rng.random() < 0.5)
            t = rand_text(rng, L, ended, p=float(rng.uniform(0.3, 0.95)))
            xs, ps = t.x.tolist(), t.props.tolist()
            for offs in ([0], [0, 1], [0, 1, 2]):
                V, _ = D.dp_retained(t, offs)
                self.assertEqual(V[0], brute_retained(xs, ps, B, ended, offs), (seed, offs))
                self.assertEqual(D.oracle_retained(t, offs)['rounds'], V[0])
            for mode in ('normal', 'restricted', 'full'):
                R, _ = D.dp_restart(t, mode)
                self.assertEqual(R[0], brute_restart(xs, ps, B, ended, mode), (seed, mode))
                self.assertEqual(D.oracle_restart(t, mode)['rounds'], R[0])

    def test_m_matches_brute_force(self):
        for seed in range(40):
            rng = np.random.default_rng(100 + seed)
            L = int(rng.integers(1, 12))
            t = rand_text(rng, L, bool(seed % 2))
            for i in range(L):
                for a in range(i + 1):
                    self.assertEqual(t.m(i, a), brute_m(t.x.tolist(), t.props.tolist(), B, i, a))

    def test_order_of_oracles(self):
        for seed in range(60):
            rng = np.random.default_rng(300 + seed)
            t = rand_text(rng, int(rng.integers(1, 40)), bool(seed % 2), p=0.7, block=6)
            normal = D.simulate(t, D.FixedOffset(0))['rounds']
            d01 = D.oracle_retained(t, [0, 1])['rounds']
            small = D.oracle_retained(t, [0, 1, 2])['rounds']
            full = D.oracle_retained(t, list(range(5)))['rounds']
            self.assertLessEqual(full, small)
            self.assertLessEqual(small, d01)
            self.assertLessEqual(d01, normal)
            rf, rr = D.oracle_restart(t, 'full')['rounds'], D.oracle_restart(t, 'restricted')['rounds']
            self.assertLessEqual(rf, rr)
            self.assertLessEqual(rr, normal)
            union = D.simulate(t, D.TreeUnion((0, 1, 2)))['rounds']
            self.assertEqual(union, D.oracle_myopic(t, [0, 1, 2])['rounds'])
            self.assertLessEqual(small, union)
            for pol in (D.FixedOffset(1), D.FixedOffset(2), D.RecentAcceptance(1, 2), D.OverlapAgreement('v1'),
                        D.OverlapAgreement('v3'), D.DraftConfidence(2), D.RandomOffset(3)):
                self.assertLessEqual(small, D.simulate(t, pol)['rounds'])


class HandTableTest(unittest.TestCase):
    def test_longest_advance_optimal(self):
        t = hand_text(9, False, [])  # every proposal right: 0 -> 4 -> 8 -> 9
        self.assertEqual(t.N, 9)
        self.assertEqual(D.simulate(t, D.FixedOffset(0))['rounds'], 3)
        for mode in ('full', 'restricted'):
            R, choice = D.dp_restart(t, mode)
            self.assertEqual(R[0], 3)
            self.assertEqual(choice[0], 4)  # u = A(0)
        V, ch = D.dp_retained(t, [0, 1, 2])
        self.assertEqual(V[0], 3)
        self.assertEqual(ch[0], 0)

    def test_earlier_start_wins(self):
        # ell(0) = 2 (position 3 wrong in row 0); rows 3, 4, 5 all wrong; row 2 right.
        wrong = [(0, 2)] + [(a, k) for a in (3, 4, 5) for k in range(3)]
        t = hand_text(9, False, wrong)
        self.assertEqual(D.simulate(t, D.FixedOffset(0))['rounds'], 5)  # 0 3 4 5 6 -> 9
        R, choice = D.dp_restart(t, 'full')
        self.assertEqual(R[0], 3)  # 0 -> 2 -> 6 -> 9
        self.assertEqual(choice[0], 2)  # restart one position early
        self.assertEqual(D.dp_restart(t, 'restricted')[0][0], 3)
        V, ch = D.dp_retained(t, [0, 1, 2])
        self.assertEqual(V[0], 3)  # 0 -> 3 -> (anchor 2) 6 -> 9
        self.assertEqual(ch[3], 1)
        self.assertEqual(t.j(3, 2), 6)
        self.assertEqual(D.oracle_myopic(t, [0, 1, 2])['rounds'], 3)


class NormalEquivalenceTest(unittest.TestCase):
    def test_offset_zero_equals_normal_and_restart(self):
        for seed in range(80):
            rng = np.random.default_rng(500 + seed)
            t = rand_text(rng, int(rng.integers(0, 30)) + (1 if seed % 2 else 0), bool(seed % 2), p=0.7, block=5)
            normal = D.simulate(t, D.FixedOffset(0))
            V, ch = D.dp_retained(t, [0])
            R, _ = D.dp_restart(t, 'normal')
            self.assertEqual(normal['rounds'], V[0] if t.N else 0)
            self.assertEqual(normal['rounds'], R[0] if t.N else 0)
            self.assertTrue(all(c == 0 for c in ch))

    def test_normal_equals_ov_t_loop(self):
        cases = 0
        for seed in range(120):
            rng = np.random.default_rng(700 + seed)
            block = int(rng.choice([4, 6, 16]))
            L = int(rng.integers(1, 60))
            ended = bool(rng.random() < 0.5)
            t = rand_text(rng, L, ended, p=float(rng.uniform(0.5, 0.98)), vocab=3, block=block)
            # Put token 0 past the end: the zero padding of ov_t must not count as a match.
            for a in range(L):
                for k in range(block - 1):
                    if a + 1 + k >= L:
                        t.props[a, k] = 0
            t = copy_text(t)
            sim = D.simulate(t, D.FixedOffset(0))
            ref = ovt_loop(int(rng.integers(1, 7)), t.x, ended, t.props, block)
            self.assertEqual(sim['accepted'], ref, seed)
            self.assertEqual(sim['rounds'], len(ref))
            cases += 1
        self.assertEqual(cases, 120)

    def test_terminal_cases_against_ov_t(self):
        # EOS text whose last round accepts the stop token: frontier passes N, rounds still match.
        t = hand_text(6, True, [])
        self.assertEqual(t.N, 5)
        sim = D.simulate(t, D.FixedOffset(0))
        self.assertEqual(sim['accepted'], ovt_loop(3, t.x, True, t.props, B))
        self.assertEqual(sim['accepted'], [3, 1])  # 0 -> 4, then 4: position 5 (stop) matches
        # Cap text with a final partial block.
        t = hand_text(6, False, [])
        sim = D.simulate(t, D.FixedOffset(0))
        self.assertEqual(sim['accepted'], ovt_loop(3, t.x, False, t.props, B))
        self.assertEqual(sim['accepted'], [3, 1])  # 0 -> 4 -> 6 (= N)


class OverlapTest(unittest.TestCase):
    def test_overlap_disagreement_counts_only_future(self):
        L = 10
        t = hand_text(L, False, [(2, 0)])  # row 2: position 3 wrong, positions 4 and 5 right
        self.assertEqual(t.m(3, 2), 2)  # positions 4, 5 only
        self.assertEqual(t.j(3, 2), 6)
        self.assertEqual(t.m(2, 2), 0)  # as a normal start, the miss at position 3 counts
        view = D.View(t, 3, [], (0, 1))
        self.assertFalse(view.overlap_agrees(1))
        # Overlap right, future wrong: agreement but no future match.
        t2 = hand_text(L, False, [(1, 2)])  # row 1: positions 2, 3 right, position 4 wrong
        self.assertEqual(t2.m(3, 1), 0)
        self.assertTrue(D.View(t2, 3, [], (0, 2)).overlap_agrees(2))

    def test_overlap_rule_uses_agreement(self):
        t = hand_text(10, False, [(2, 0)])
        pol = D.OverlapAgreement('v1')
        hist = [D.Round(0, 0, B - 1)]
        drafted = pol.plan(D.View(t, 3, hist))
        self.assertEqual(drafted, (0, 1, 2))
        self.assertEqual(pol.choose(D.View(t, 3, hist, drafted)), [(2, B - 1 - 2)])  # d=1 disagrees, d=2 agrees
        self.assertEqual(D.OverlapAgreement('v3').choose(D.View(t, 3, hist, drafted)), [(2, 1)])
        v2 = D.OverlapAgreement('v2')
        self.assertEqual(v2.plan(D.View(t, 3, [D.Round(0, B - 1, B - 1)])), (0,))  # no miss: one call
        self.assertEqual(v2.plan(D.View(t, 3, hist)), (0, 1, 2))


class EdgeTest(unittest.TestCase):
    def test_first_states_and_terminal(self):
        self.assertEqual(D.available(0, (0, 1, 2)), (0,))
        self.assertEqual(D.available(1, (0, 1, 2)), (0, 1))
        t = hand_text(12, True, [(0, 0)])
        tr = D.simulate(t, D.FixedOffset(2), trace=True)['steps']
        self.assertEqual(tr[0]['i'], 0)
        self.assertEqual(tr[0]['d'], 0)
        self.assertEqual(tr[1]['i'], 1)
        self.assertEqual(tr[1]['d'], 1)
        self.assertEqual(tr[1]['verified'], ((1, B - 2),))
        w = D.simulate(t, D.WidthControl(2), trace=True)['steps']
        self.assertEqual(w[1]['verified'], ((0, B - 2),))  # width matched to min(2, i) = 1
        # Empty and one-token texts.
        one_eos = hand_text(1, True, [])
        self.assertEqual(one_eos.N, 0)
        for run in (lambda x: D.simulate(x, D.FixedOffset(0)), lambda x: D.oracle_retained(x, [0, 1, 2]),
                    lambda x: D.oracle_restart(x, 'full'), lambda x: D.oracle_myopic(x, [0, 1, 2])):
            self.assertEqual(run(one_eos)['rounds'], 0)
        one_cap = hand_text(1, False, [])
        self.assertEqual(one_cap.N, 1)
        self.assertEqual(D.simulate(one_cap, D.FixedOffset(0))['rounds'], 1)
        self.assertEqual(one_cap.j(0, 0), 1)
        empty = D.Text('e', [], False, np.zeros((0, B - 1)), B)
        self.assertEqual(empty.N, 0)
        self.assertEqual(D.oracle_retained(empty, [0, 1, 2])['rounds'], 0)
        with self.assertRaises(ValueError):
            t.m(2, 3)

    def test_j_never_exceeds_terminal(self):
        for seed in range(40):
            rng = np.random.default_rng(900 + seed)
            t = rand_text(rng, int(rng.integers(1, 25)), bool(seed % 2), p=0.95)
            for i in range(t.N):
                for a in range(i + 1):
                    j = t.j(i, a)
                    self.assertGreater(j, i)
                    self.assertLessEqual(j, t.N)

    def test_plan_checks(self):
        t = hand_text(8, False, [])

        class Bad(D.Policy):
            def plan(self, view):
                return (view.i + 1,)

            def choose(self, view):
                return [(view.drafted[0], 0)]
        with self.assertRaises(ValueError):
            D.simulate(t, Bad())


class NoFutureInfoTest(unittest.TestCase):
    """Deployable rules must give the same decision when unseen information changes."""

    def perturb(self, t, i, rng, rows_from):
        x = t.x.copy()
        x[i + 1:] = (x[i + 1:] + rng.integers(1, 4, size=x[i + 1:].shape)) % 7
        props = t.props.copy()
        props[rows_from:] = rng.integers(0, 7, size=props[rows_from:].shape)
        p1 = t.p1.copy()
        p1[rows_from:] = rng.random(p1[rows_from:].shape)
        gap = t.gap.copy()
        gap[i:] = rng.random(gap[i:].shape) * 9
        tagree = t.tagree.copy()
        tagree[i:] = ~tagree[i:]
        return copy_text(t, x=x, props=props, p1=p1, gap=gap, tagree=tagree)

    def check(self, make, before_drafting):
        changed_oracle = 0
        for seed in range(25):
            rng = np.random.default_rng(1100 + seed)
            t = rand_text(rng, 40, bool(seed % 2), p=0.75, vocab=7, block=6)
            steps = D.simulate(t, make(), trace=True)['steps']
            for s_idx, step in enumerate(steps):
                i = step['i']
                t2 = self.perturb(t, i, rng, i if before_drafting else i + 1)
                steps2 = D.simulate(t2, make(), trace=True)['steps']
                for a, b in zip(steps[:s_idx], steps2[:s_idx]):
                    self.assertEqual(a, b)
                got = steps2[s_idx]
                self.assertEqual((got['i'], got['drafted'], got['verified']),
                                 (step['i'], step['drafted'], step['verified']), (seed, i))
                # The perturbation must matter for a rule that reads the future.
                best = lambda tt: max(D.available(i, (0, 1, 2)), key=lambda d: (tt.j(i, i - d), -d))
                changed_oracle += best(t) != best(t2)
        self.assertGreater(changed_oracle, 0)

    def test_recent_acceptance(self):
        for ds, k in ((1, 0), (2, 3), (1, 5)):
            self.check(lambda ds=ds, k=k: D.RecentAcceptance(ds, k), before_drafting=True)

    def test_overlap_rules(self):
        for v in ('v1', 'v2', 'v3'):
            self.check(lambda v=v: D.OverlapAgreement(v), before_drafting=False)

    def test_confidence_rules(self):
        for h in (1, 2, 4):
            self.check(lambda h=h: D.DraftConfidence(h), before_drafting=False)

    def test_view_hides_undrafted_rows(self):
        t = hand_text(8, False, [])
        v = D.View(t, 4, [], (0,))
        with self.assertRaises(KeyError):
            v.proposals(1)
        self.assertEqual(len(v.known), 5)
        self.assertEqual(len(v.gap), 4)
        with self.assertRaises(ValueError):
            v.known[0] = 3


def synth_texts(seed, n_cal=8, n_pilot=8, block=B):
    rng = np.random.default_rng(seed)
    texts = []
    doms = D.DOMAINS
    for k in range(n_cal + n_pilot):
        t = rand_text(rng, int(rng.integers(5, 40)), bool(k % 3), p=float(rng.uniform(0.5, 0.9)), block=block,
                      index=k, tid=f'p{k}')
        t.meta = dict(split='calibration' if k < n_cal else 'pilot', domain=doms[k % 3], source='synth')
        texts.append(t)
    return texts


class StatsTest(unittest.TestCase):
    def test_bootstrap_is_deterministic(self):
        rng = np.random.default_rng(0)
        a, b = rng.integers(5, 50, 30), rng.integers(5, 50, 30)
        c1 = D.ratio_ci(a, b, D.boot_indices(30))
        c2 = D.ratio_ci(a, b, D.boot_indices(30))
        self.assertEqual(c1, c2)
        self.assertNotEqual(c1, D.ratio_ci(a, b, D.boot_indices(30, seed=18)))
        self.assertTrue(np.array_equal(D.boot_indices(5), np.random.default_rng(17).integers(0, 5, (2000, 5))))

    def test_select_setting_reads_calibration_only(self):
        names = ['a', 'b', 'c']
        splits = ['calibration', 'calibration', 'pilot', 'pilot']
        rounds = {'a': [10, 10, 1, 1], 'b': [9, 10, 50, 50], 'c': [9, 10, 0, 0]}
        chosen, totals = D.select_setting(names, rounds, splits)
        self.assertEqual(chosen, 'b')  # tie with c on calibration: first in grid order
        self.assertEqual(totals, {'a': 20.0, 'b': 19.0, 'c': 19.0})
        rounds['b'][2:] = [999, 999]
        self.assertEqual(D.select_setting(names, rounds, splits)[0], 'b')
        with self.assertRaises(ValueError):
            D.select_setting(names, rounds, ['pilot'] * 4)

    def test_grid_choice_ignores_pilot_texts(self):
        texts = synth_texts(5)
        r1 = D.analyze(texts, B, 'main', draws=50)
        other = synth_texts(99)
        mixed = texts[:8] + other[8:]
        for k, t in enumerate(mixed):
            t.index = k
        r2 = D.analyze(mixed, B, 'main', draws=50)
        for fam in r1['grid_selection']:
            self.assertEqual(r1['grid_selection'][fam]['chosen'], r2['grid_selection'][fam]['chosen'])
            self.assertEqual(r1['grid_selection'][fam]['calibration_rounds'],
                             r2['grid_selection'][fam]['calibration_rounds'])
        self.assertEqual(set(r1['grid_selection']), {'P4', 'P5', 'P6'})

    def test_modeled_cost_and_gate(self):
        self.assertEqual(list(D.modeled_cost([10], [30], 0.2)), [14.0])
        self.assertEqual(D.gate_label(0.04, 2.0), 'stop')
        self.assertEqual(D.gate_label(0.07, 2.0), 'small selector test only')
        self.assertEqual(D.gate_label(0.12, 1.05), 'online pilot')
        self.assertTrue(D.gate_label(0.12, 0.95).startswith('small selector test only'))

    def test_group_metrics_counts(self):
        texts = synth_texts(7)
        res = D.analyze(texts, B, 'main', draws=50)
        G = res['results']['pilot']
        sum_n = sum(t.N for t in texts[8:])
        self.assertEqual(G['sum_N'], sum_n)
        normal = G['methods']['normal']
        self.assertAlmostEqual(normal['speed_factor'], 1.0)
        self.assertAlmostEqual(normal['tokens_per_round'], sum_n / normal['rounds'])
        tree = G['methods']['tree_union_small']
        self.assertGreater(tree['calls_per_round'], 1.0)
        self.assertLess(tree['modeled']['0.2']['factor'], tree['speed_factor'])
        self.assertIn('pilot/math', res['results'])
        self.assertEqual(res['diagnostics']['all']['normal_first']['by_offset']['1']['n'], 0)


class EndToEndTest(unittest.TestCase):
    def write_set(self, d, set_name, texts):
        off = np.zeros(len(texts) + 1, dtype=np.int64)
        for k, t in enumerate(texts):
            off[k + 1] = off[k] + t.L
        np.savez(Path(d) / f'table-{set_name}.npz',
                 text_ids=np.array([t.id for t in texts]), resp_offsets=off,
                 resp_tokens=np.concatenate([t.x for t in texts]).astype(np.int32),
                 ended=np.array([t.ended for t in texts]),
                 proposals=np.concatenate([t.props for t in texts]).astype(np.int32),
                 draft_p1=np.concatenate([t.p1 for t in texts]).astype(np.float16),
                 target_gap=np.concatenate([t.gap for t in texts]).astype(np.float16),
                 target_agree=np.concatenate([t.tagree for t in texts]),
                 block_size=np.int64(B), mask_id=np.int64(151669))
        return [dict(id=t.id, set=set_name, split=t.meta['split'], domain=t.meta['domain'], source='synth')
                for t in texts]

    def test_main_and_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            main_texts = synth_texts(11)
            smoke_texts = synth_texts(12, n_cal=0, n_pilot=4)
            for k, t in enumerate(smoke_texts):
                t.id = f's{k}'
                t.meta['split'] = 'smoke'
            rows = self.write_set(d, 'main', main_texts) + self.write_set(d, 'smoke', smoke_texts)
            Path(d, 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            out = Path(d) / 'out'
            self.assertEqual(D.main(['--set', 'main', '--data-root', d, '--out-dir', str(out), '--block', '4']), 0)
            self.assertEqual(D.main(['--set', 'smoke', '--data-root', d, '--out-dir', str(out)]), 0)
            for s in ('main', 'smoke'):
                doc = json.loads((out / f'oracle-{s}.json').read_text())
                md = (out / f'oracle-{s}.md').read_text()
                self.assertTrue(doc['created_ist'].endswith(' IST'))
                self.assertNotIn('UTC', md + json.dumps(doc))
                self.assertEqual(len(doc['inputs']['table_sha256']), 64)
                self.assertIn('oracle (not deployable)', md)
                self.assertIn('deployable rule', md)
                self.assertEqual(doc['grids'], json.loads(json.dumps(D.GRIDS)))
                self.assertEqual(len(doc['per_prompt']), 16 if s == 'main' else 4)
            main_doc = json.loads((out / 'oracle-main.json').read_text())
            self.assertEqual(set(main_doc['results']) >= {'all', 'calibration', 'pilot'}, True)
            self.assertTrue(all(e['chosen'] for e in main_doc['grid_selection'].values()))
            self.assertIn('oracle_retained_small', main_doc['gates'])
            smoke_doc = json.loads((out / 'oracle-smoke.json').read_text())
            self.assertEqual(list(smoke_doc['results']), ['all'])
            self.assertTrue(all(e['chosen'] is None for e in smoke_doc['grid_selection'].values()))
            self.assertEqual(smoke_doc['gates'], {})
            # Same input, same numbers (apart from the time stamps).
            D.main(['--set', 'main', '--data-root', d, '--out-dir', str(out / 'again')])
            again = json.loads((out / 'again' / 'oracle-main.json').read_text())
            self.assertEqual(again['results'], main_doc['results'])


if __name__ == '__main__':
    unittest.main()
