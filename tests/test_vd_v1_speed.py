"""vd-v1 D4 speed run: schedule balance, resume, gate and watcher decisions, contamination, ratios, identity (CPU)."""
from pathlib import Path
import itertools
import json
import os
import random
import shutil
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
import vd_v1_speed as S
import vd_v1_speed_report as R
from dflash import model as M
from test_levers import tiny_models, VOCAB, BLOCK, MASK
from test_vd_v1_fullset import cpu_generate

STOP = [48]


def make_prompts(sizes=(('gsm8k', 4), ('mt-bench', 2)), seed=5):
    g = torch.Generator().manual_seed(seed)
    prompts = []
    for name, n in sizes:
        for i in range(n):
            ids = torch.randint(0, VOCAB - 2, (1, 5 + len(prompts) % 3), generator=g)
            turns = ['first', 'second'] if name == 'mt-bench' else ['only']
            prompts.append(dict(set=name, index=i, line=100 + i, gid=len(prompts), turns=turns, input_ids=ids,
                                input_hash=S.F.input_hash(ids), input_tokens=int(ids.shape[1])))
    return prompts


def follow_up(prompt, answers, turn):
    """Turn-2 ids for tests: the first-turn ids, the answer (mapped below the mask id) and a fixed tail."""
    answer = [int(x) % (VOCAB - 2) for x in answers[0][:6]]
    return torch.cat([prompt['input_ids'], torch.tensor([answer + [7, 8]])], dim=1)


def fake_arms(fail_after=None, offsets=None, counter=None):
    """Deterministic fake decoders (no model): output depends on the input ids and an arm offset."""
    offsets = offsets or {'ar': 0, 'strict': 0, 'hook-strict': 0, 'delta-4': 3}
    counter = counter if counter is not None else []

    def make(name):
        def call(ids, n):
            if fail_after is not None and len(counter) >= fail_after:
                raise RuntimeError('simulated crash')
            counter.append(name)
            s = int(ids.sum())
            k = min(n, 3 + s % 5)
            out = torch.tensor([[(s + j + offsets[name]) % 40 for j in range(k)]])
            return SimpleNamespace(output_ids=torch.cat([ids, out], dim=1), num_input_tokens=ids.shape[1],
                                   num_output_tokens=k, time_to_first_token=0.001, time_per_output_token=0.002,
                                   acceptance_lengths=[1] * k if name == 'ar' else [k])
        return S.Arm(name, call, 1 if name == 'ar' else BLOCK)
    return {name: make(name) for name in S.ARMS}, counter


def strip_timing(rec):
    return {k: v for k, v in rec.items() if k not in ('wall_seconds', 't_start_unix', 't_end_unix', 'load1_start',
                                                      'watch', 'peak_allocated_gib')}


def quiet_log(*args, **kwargs):
    pass


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

class Schedule(unittest.TestCase):
    def setUp(self):
        self.prompts = make_prompts((('gsm8k', 10), ('mt-bench', 2)))
        self.schedule = S.build_schedule(self.prompts, 3, 1, 0)

    def test_each_prompt_has_each_arm_once_per_position_over_three_passes(self):
        counts, latin = S.balance(self.schedule)
        self.assertTrue(latin)
        for p in self.prompts:
            for arm in S.DFLASH_ARMS:
                for turn in range(1, len(p['turns']) + 1):
                    pos = sorted(c['position'] for c in self.schedule
                                 if c['gid'] == p['gid'] and c['arm'] == arm and c['turn'] == turn)
                    self.assertEqual(pos, [0, 1, 2])

    def test_six_consecutive_prompt_ids_use_all_six_orders(self):
        for k in range(3):
            for start in (0, 6):
                orders = {S.arm_order(g, k) for g in range(start, start + 6)}
                self.assertEqual(orders, set(itertools.permutations(S.DFLASH_ARMS)))

    def test_positions_are_equal_within_a_pass(self):
        for k in range(3):
            counts = {}
            for c in self.schedule:
                if c['pass'] == k and c['turn'] == 1 and c['arm'] != 'ar':
                    counts[(c['arm'], c['position'])] = counts.get((c['arm'], c['position']), 0) + 1
            self.assertEqual(set(counts.values()), {4})  # 12 prompts / 3 positions

    def test_ar_runs_last_and_only_in_the_ar_passes(self):
        ar = [c for c in self.schedule if c['arm'] == 'ar']
        self.assertEqual({c['pass'] for c in ar}, {0})
        self.assertEqual({c['position'] for c in ar}, {3})
        self.assertEqual(len(ar), sum(len(p['turns']) for p in self.prompts))
        none = S.build_schedule(self.prompts, 3, 0, 0)
        self.assertFalse(any(c['arm'] == 'ar' for c in none))
        two = S.build_schedule(self.prompts, 3, 2, 0)
        self.assertEqual({c['pass'] for c in two if c['arm'] == 'ar'}, {0, 1})

    def test_calls_of_a_prompt_are_back_to_back_and_turn_one_comes_first(self):
        for k in range(3):
            calls = [c for c in self.schedule if c['pass'] == k]
            runs = [c['gid'] for c in calls]
            blocks = [g for g, _ in itertools.groupby(runs)]
            self.assertEqual(len(blocks), len(set(blocks)))  # each prompt is one contiguous block
            for g in set(runs):
                turns = [c['turn'] for c in calls if c['gid'] == g]
                self.assertEqual(turns, sorted(turns))

    def test_schedule_is_deterministic_with_unique_keys(self):
        self.assertEqual(self.schedule, S.build_schedule(self.prompts, 3, 1, 0))
        self.assertEqual([c['seq'] for c in self.schedule], list(range(len(self.schedule))))
        self.assertEqual(len({S.call_key(c) for c in self.schedule}), len(self.schedule))
        orders = [[c['gid'] for c in self.schedule if c['pass'] == k and c['position'] == 0 and c['turn'] == 1]
                  for k in range(3)]
        self.assertNotEqual(orders[0], orders[1])
        self.assertNotEqual(orders[0], [c['gid'] for c in S.build_schedule(self.prompts, 3, 1, 1)
                                        if c['pass'] == 0 and c['position'] == 0 and c['turn'] == 1])
        self.assertEqual(sorted(orders[0]), sorted(p['gid'] for p in self.prompts))


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt and enable_thinking is False
        return '|'.join(f"{m['role']}:{m['content']}" for m in messages)

    def encode(self, text, return_tensors):
        return torch.tensor([[ord(ch) % 50 for ch in text]])

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return ''.join(chr(97 + int(i) % 26) for i in ids)


class Prompts(unittest.TestCase):
    def test_selection_is_the_official_seeded_shuffle_and_keeps_the_global_state(self):
        rows = [{'turns': [f'q{i}']} for i in range(50)]
        S.F.official()  # the upstream module calls random.seed(42) when it is first imported
        random.seed(123)
        before = random.random()
        random.seed(123)
        chosen = S.select_rows(rows, 32)
        self.assertEqual(random.random(), before)
        random.seed(0)
        expected = list(rows)
        random.shuffle(expected)
        self.assertEqual([r for _, r in chosen], expected[:32])
        self.assertEqual([rows[i] for i, _ in chosen], expected[:32])
        self.assertEqual(S.select_rows(rows[:10], 32), list(enumerate(rows[:10])))

    def test_turn_two_reads_the_answer_as_an_assistant_message(self):
        tok = FakeTokenizer()
        one = S.encode_turns(tok, ['hi'], [])
        two = S.make_follow_up(tok)(dict(turns=['hi', 'more']), [[0, 1, 2]], 2)
        self.assertEqual(one.tolist()[0], [ord(c) % 50 for c in 'user:hi'])
        self.assertEqual(two.tolist()[0], [ord(c) % 50 for c in 'user:hi|assistant:abc|user:more'])

    def test_reference_check_needs_equal_rows_and_hashes(self):
        tmp = Path(tempfile.mkdtemp(prefix='vd-speed-ref-'))
        try:
            rows = [{'turns': ['a']}, {'turns': ['b', 'c']}]
            prompts = [dict(index=0, input_hash='h0'), dict(index=1, input_hash='h1')]
            recs = [dict(mode='ar', input_hash='h0'), dict(mode='dflash', input_hash='h0', output_tokens=5),
                    dict(mode='ar', input_hash='h1'), dict(mode='dflash', input_hash='h1', output_tokens=512),
                    dict(mode='ar', input_hash='x'), dict(mode='dflash', input_hash='h1b', output_tokens=9)]
            (tmp / 's-prompts.json').write_text(json.dumps(rows))
            (tmp / 's.json').write_text(json.dumps(dict(metadata=dict(settings=dict(max_new_tokens=512)), records=recs)))
            ok = S.reference_check(tmp, 's', rows, prompts)
            self.assertTrue(ok['ok'])
            self.assertEqual((ok['hashes_match'], ok['hashes_checked']), (2, 2))
            self.assertFalse(S.reference_check(tmp, 's', rows[::-1], prompts)['ok'])
            self.assertFalse(S.reference_check(tmp, 's', rows, [dict(index=0, input_hash='zz')])['ok'])
            self.assertFalse(S.reference_check(tmp / 'missing', 's', rows, prompts)['ok'])
            ref = S.reference_turn_records(tmp, 's')
            self.assertEqual([[r['input_hash'] for r in p] for p in ref['prompts']], [['h0'], ['h1', 'h1b']])
            self.assertEqual(ref['cap'], 512)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Timed loop and resume (fake decoders)
# ---------------------------------------------------------------------------

class Loop(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='vd-speed-loop-'))
        self.prompts = make_prompts()
        self.schedule = S.build_schedule(self.prompts, 3, 1, 0)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_loop(self, out, arms, **kw):
        return S.run_schedule(self.schedule, self.prompts, arms, out, max_new_tokens=16, stop_token_ids=STOP,
                              follow_up=follow_up, log=quiet_log, **kw)

    def records(self, out):
        return S.read_records(Path(out) / 'records.jsonl')

    def test_full_run_writes_one_record_per_call_and_ar_reads_the_strict_answer(self):
        arms, counter = fake_arms()
        result = self.run_loop(self.tmp / 'a', arms)
        recs = self.records(self.tmp / 'a')
        self.assertEqual(set(recs), {S.call_key(c) for c in self.schedule})
        self.assertEqual(len(counter), len(self.schedule))
        self.assertEqual(result['mismatches'], [])
        self.assertEqual(result['compared'], 3 * sum(len(p['turns']) for p in self.prompts))
        for key, r in recs.items():
            if r['turn'] == 2:
                self.assertEqual(r['history_arm'], 'strict' if r['arm'] == 'ar' else r['arm'])
                same = recs[('strict',) + key[1:]]
                if r['arm'] in ('ar', 'hook-strict'):
                    self.assertEqual(r['input_hash'], same['input_hash'])
                if r['arm'] == 'delta-4':
                    self.assertNotEqual(r['input_hash'], same['input_hash'])
            self.assertFalse(r['contaminated'])
            self.assertEqual(r['seq'], next(c['seq'] for c in self.schedule if S.call_key(c) == key))
        lines = (self.tmp / 'a' / 'records.jsonl').read_text().splitlines()
        self.assertEqual([json.loads(x)['seq'] for x in lines], list(range(len(self.schedule))))

    def test_resume_skips_done_calls_redoes_a_truncated_line_and_restores_turn_one_answers(self):
        self.run_loop(self.tmp / 'ref', fake_arms()[0])
        ref = self.records(self.tmp / 'ref')
        # Stop right before the first turn-2 call: its history must come from the file on restart.
        stop = next(c['seq'] for c in self.schedule if c['turn'] == 2)
        arms, counter = fake_arms(fail_after=stop)
        with self.assertRaises(RuntimeError):
            self.run_loop(self.tmp / 'b', arms)
        self.assertEqual(len(self.records(self.tmp / 'b')), stop)
        with open(self.tmp / 'b' / 'records.jsonl', 'a') as f:
            f.write('{"arm": "strict", "pass": 0, "se')  # crash mid-write
        arms, counter = fake_arms()
        result = self.run_loop(self.tmp / 'b', arms)
        self.assertEqual(len(counter), len(self.schedule) - stop)
        self.assertEqual(result['written'], len(self.schedule) - stop)
        got = self.records(self.tmp / 'b')
        self.assertEqual({k: strip_timing(v) for k, v in got.items()}, {k: strip_timing(v) for k, v in ref.items()})
        # A third start runs nothing.
        arms, counter = fake_arms()
        self.assertEqual(self.run_loop(self.tmp / 'b', arms)['written'], 0)
        self.assertEqual(counter, [])

    def test_a_record_outside_the_schedule_stops_the_run(self):
        self.run_loop(self.tmp / 'c', fake_arms()[0])
        path = self.tmp / 'c' / 'records.jsonl'
        lines = path.read_text().splitlines()
        rec = json.loads(lines[0])
        rec['seq'] = 999
        path.write_text('\n'.join([json.dumps(rec)] + lines[1:]) + '\n')
        with self.assertRaises(ValueError):
            self.run_loop(self.tmp / 'c', fake_arms()[0])

    def test_hook_strict_difference_is_reported(self):
        arms, _ = fake_arms(offsets={'ar': 0, 'strict': 0, 'hook-strict': 1, 'delta-4': 3})
        result = self.run_loop(self.tmp / 'd', arms)
        self.assertEqual(len(result['mismatches']), result['compared'])

    def test_write_once_keeps_the_first_schedule(self):
        path = self.tmp / 'schedule.json'
        S.write_once(path, dict(settings=1, calls=[1, 2]), compare_key='calls')
        S.write_once(path, dict(settings=2, calls=[1, 2]), compare_key='calls')
        with self.assertRaises(S.F.ManifestMismatch):
            S.write_once(path, dict(settings=1, calls=[2, 1]), compare_key='calls')
        self.assertEqual(json.loads(path.read_text())['settings'], 1)


# ---------------------------------------------------------------------------
# nvidia-smi, gate and watcher
# ---------------------------------------------------------------------------

GPU_LINE = 'GPU-aaa, 0, 0, 97887, 180, 2430, 24, 32.31'


def snap(processes=(), util=0.0, uuid='GPU-aaa'):
    return dict(uuid=uuid, util=util, mem_used_mib=0.0, mem_total_mib=97887.0, sm_clock_mhz=180.0,
                sm_clock_max_mhz=2430.0, temp_c=24.0, power_w=32.3, gpu_count=1,
                processes=[dict(gpu_uuid=uuid, pid=pid, name='python', used_mib=9000.0) for pid in processes])


class Gate(unittest.TestCase):
    def test_nvidia_smi_parsing(self):
        def run(args):
            if args[0].startswith('--query-gpu'):
                return GPU_LINE + '\nGPU-bbb, 50, 10, 97887, 2000, 2430, 60, [N/A]\n'
            return 'GPU-aaa, 1234, python, 9000\nGPU-bbb, 99, other, 100\n'
        s = S.gpu_snapshot(run, visible='0')
        self.assertEqual((s['uuid'], s['util'], s['sm_clock_mhz'], s['temp_c'], s['gpu_count']), ('GPU-aaa', 0.0, 180.0, 24.0, 2))
        self.assertEqual([p['pid'] for p in s['processes']], [1234])
        b = S.gpu_snapshot(run, visible='GPU-bbb')
        self.assertEqual((b['uuid'], b['power_w'], [p['pid'] for p in b['processes']]), ('GPU-bbb', None, [99]))
        self.assertEqual(S.parse_apps(''), [])
        with self.assertRaises(ValueError):
            S.parse_gpus('1, 2\n')

    def test_gate_reasons(self):
        self.assertEqual(S.gate_reasons(snap(), 3.0, 16, 5), [])
        self.assertEqual(len(S.gate_reasons(snap(processes=[7]), 3.0, 16, 5)), 1)
        self.assertIn('utilization', S.gate_reasons(snap(util=7), 3.0, 16, 5)[0])
        self.assertIn('load', S.gate_reasons(snap(), 16.5, 16, 5)[0])
        self.assertEqual(len(S.gate_reasons(snap(processes=[7], util=90), 30.0, 16, 5)), 3)

    def gate(self, readings, hours=1.0, **kw):
        clock = [0.0]
        sleeps = []
        it = iter(readings)

        def snapshot():
            x = next(it)
            if isinstance(x, Exception):
                raise x
            return x[0]

        def load():
            return self.last_load

        loads = iter([x[1] if not isinstance(x, Exception) else 0 for x in readings])

        def sleep(t):
            sleeps.append(t)
            clock[0] += t

        def snapshot_and_load():
            x = snapshot()
            self.last_load = next(loads)
            return x
        events = []
        ok = S.wait_for_gate(snapshot_and_load, load, max_load=16, max_util=5, polls=3, period=20, hours=hours,
                             sleep=sleep, clock=lambda: clock[0], log=quiet_log,
                             write=lambda kind, **f: events.append(kind), **kw)
        return ok, sleeps, events

    def test_gate_opens_after_three_consecutive_quiet_polls(self):
        q, busy, loaded = (snap(), 2.0), (snap(processes=[5]), 2.0), (snap(), 30.0)
        ok, sleeps, events = self.gate([busy, q, q, loaded, q, q, q])
        self.assertTrue(ok)
        self.assertEqual(sleeps, [20] * 6)
        self.assertEqual(events.count('gate-poll'), 7)
        self.assertEqual(events[-1], 'gate-open')

    def test_gate_gives_up_at_the_deadline(self):
        busy = (snap(util=50), 2.0)
        ok, sleeps, events = self.gate([busy] * 1000, hours=0.1)  # polls at 0, 20, ..., 360 s
        self.assertFalse(ok)
        self.assertEqual(len(sleeps), 18)
        self.assertEqual(events[-1], 'gate-failed')

    def test_gate_gives_up_after_failed_readings(self):
        q = (snap(), 2.0)
        ok, sleeps, events = self.gate([q, q] + [RuntimeError('Failed to initialize NVML')] * 5)
        self.assertFalse(ok)
        self.assertEqual(len(sleeps), 6)

    def test_gate_only_exit_codes(self):
        with mock.patch.object(S, 'wait_for_gate', return_value=False), self.assertRaises(SystemExit) as e:
            S.main(['--gate-only'])
        self.assertEqual(e.exception.code, S.EXIT_GATE)
        with mock.patch.object(S, 'wait_for_gate', return_value=True), self.assertRaises(SystemExit) as e:
            S.main(['--gate-only'])
        self.assertEqual(e.exception.code, 0)

    def test_own_pids(self):
        self.assertIn(os.getpid(), S.own_pids())


class Watching(unittest.TestCase):
    def make(self, readings, own=(100,), period=10):
        it = iter(readings)
        clock = [0.0]
        tmp = Path(tempfile.mkdtemp(prefix='vd-speed-watch-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        events = S.EventLog(tmp / 'events.jsonl')

        def snapshot():
            x = next(it)[0]
            if isinstance(x, Exception):
                raise x
            return x
        loads = iter([r[1] for r in readings])
        w = S.Watcher(snapshot, lambda: next(loads), own, 16, period, write=events.write, clock=lambda: clock[0],
                      log=quiet_log)
        return w, clock, tmp / 'events.jsonl'

    def test_foreign_process_and_high_load_taint_overlapping_calls(self):
        readings = [(snap(processes=[100]), 2.0), (snap(processes=[100]), 2.0), (snap(processes=[100, 555]), 2.0),
                    (snap(processes=[100]), 2.0), (snap(processes=[100]), 25.0), (RuntimeError('timeout'), 2.0),
                    (snap(processes=[100]), 2.0)]
        w, clock, path = self.make(readings)
        for t in (0, 10, 20, 30, 40, 50, 60):
            clock[0] = t
            w.sample_once()
        s = w.snapshot_samples()
        self.assertEqual([x['bad'] for x in s], [[], [], ['foreign-gpu-process'], [], ['high-load'], [], []])
        self.assertTrue(s[0]['own_seen'])
        self.assertEqual(s[2]['foreign'], ['pid 555 python 9000 MiB'])
        self.assertFalse(s[5]['ok'])
        self.assertEqual(w.errors, 1)
        self.assertEqual(w.reasons(0, 9), [])
        self.assertEqual(w.reasons(12, 15), ['foreign-gpu-process'])
        self.assertEqual(w.reasons(29, 31), ['foreign-gpu-process', 'high-load'])
        self.assertEqual(w.reasons(45, 49), ['high-load'])
        self.assertEqual(w.reasons(51, 59), [])
        self.assertEqual(w.reasons(50.5, 70), [])
        summary = w.summary(5, 45)
        self.assertEqual((summary['samples'], summary['sm_clock_min'], summary['temp_max'], summary['load1_max']),
                         (4, 180.0, 24.0, 25.0))
        self.assertEqual(summary['before']['age_seconds'], 5)
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertEqual(len(lines), 7)
        self.assertTrue(lines[0]['utc'].endswith('UTC') and lines[0]['ist'].endswith('IST'))

    def test_windows_at_the_ends_use_one_period(self):
        samples = [dict(t=100, bad=['high-load']), dict(t=110, bad=[]), dict(t=120, bad=['foreign-gpu-process'])]
        self.assertEqual(S.taint_windows(samples, 10), [(90, 110, ('high-load',)), (110, 130, ('foreign-gpu-process',))])
        self.assertEqual(S.overlap_reasons(85, 91, S.taint_windows(samples, 10)), ['high-load'])
        self.assertEqual(S.overlap_reasons(130, 140, S.taint_windows(samples, 10)), [])

    def test_report_recomputes_contamination_from_events(self):
        samples = [dict(t=0, bad=[]), dict(t=10, bad=['foreign-gpu-process']), dict(t=20, bad=[])]
        recs = [{'arm': 'strict', 'pass': 0, 'set': 's', 'index': 0, 'turn': 1, 't_start_unix': 1, 't_end_unix': 2},
                {'arm': 'strict', 'pass': 0, 'set': 's', 'index': 1, 'turn': 1, 't_start_unix': 21, 't_end_unix': 22},
                {'arm': 'strict', 'pass': 0, 'set': 's', 'index': 2, 'turn': 1, 't_start_unix': 30, 't_end_unix': 31,
                 'contaminated': True, 'contamination': ['high-load']}]
        flags = R.contamination(recs, samples, 10)
        self.assertEqual(flags[('strict', 0, 's', 0, 1)], ['foreign-gpu-process'])
        self.assertEqual(flags[('strict', 0, 's', 1, 1)], [])
        self.assertEqual(flags[('strict', 0, 's', 2, 1)], ['high-load'])


# ---------------------------------------------------------------------------
# Ratios, bootstrap and checks (synthetic records)
# ---------------------------------------------------------------------------

def synthetic_records(speed=None, sets=(('gsm8k', 4), ('mbpp', 4), ('mt-bench', 2)), passes=3, t0=1000.0, jitter=None):
    """Records where arm time = tokens / speed[arm]; MT-Bench has two turns; ar only in pass 0."""
    speed = speed or {'ar': 100.0, 'strict': 400.0, 'hook-strict': 380.0, 'delta-4': 440.0}
    recs, t = [], t0
    for k in range(passes):
        for name, n in sets:
            for i in range(n):
                for turn in ((1, 2) if name == 'mt-bench' else (1,)):
                    for arm in S.ARMS:
                        if arm == 'ar' and k > 0:
                            continue
                        tokens = 50 + 10 * i + 5 * turn - (3 if arm == 'delta-4' else 0)
                        sec = tokens / speed[arm] * (jitter(k, name, i, arm) if jitter else 1.0)
                        out = [(i * 7 + turn + j) % 90 for j in range(tokens)]
                        rounds = tokens if arm == 'ar' else -(-tokens // (5 if arm == 'delta-4' else 4))
                        recs.append({'arm': arm, 'pass': k, 'set': name, 'index': i, 'turn': turn, 'gid': i,
                                     'input_hash': f'{name}-{i}-{turn}', 'output_ids': out, 'output_tokens': tokens,
                                     'wall_seconds': sec, 't_start_unix': t, 't_end_unix': t + sec,
                                     'tpot_seconds': sec / tokens, 'ttft_seconds': 0.01, 'rounds': rounds,
                                     'acceptance_lengths': [1] * rounds if arm == 'ar' else [tokens // rounds] * rounds,
                                     'admission': (dict(committed_tokens=tokens, admissions=2) if arm == 'delta-4' else
                                                   dict(committed_tokens=tokens, admissions=0) if arm == 'hook-strict'
                                                   else None)})
                        t += sec + 0.01
    return recs


def schedule_for(recs):
    return [{'seq': n, 'pass': r['pass'], 'set': r['set'], 'index': r['index'], 'turn': r['turn'], 'arm': r['arm'],
             'gid': r['gid'], 'slot': 0, 'position': 0} for n, r in enumerate(recs)]


class Ratios(unittest.TestCase):
    def test_pooled_ratio_and_degenerate_interval(self):
        recs = synthetic_records()
        units = R.build_units(recs)
        keys = R.complete_keys(units, R.expected_counts(schedule_for(recs)), S.DFLASH_ARMS)
        self.assertEqual(len(keys), 10)
        x = R.ratio_with_ci(units, keys, 'delta-4', 'strict', n=500)
        self.assertAlmostEqual(x['ratio'], 1.1)
        self.assertAlmostEqual(x['ci'][0], 1.1)
        self.assertAlmostEqual(x['ci'][1], 1.1)
        self.assertEqual(list(x['per_set']), ['gsm8k', 'mbpp', 'mt-bench'])
        self.assertAlmostEqual(R.ratio_with_ci(units, keys, 'hook-strict', 'strict', n=200)['ratio'], 0.95)
        w = R.ratio_with_ci(units, keys, 'delta-4', 'strict', 'time', n=200)
        tok = sum(units[k]['delta-4']['tokens'] for k in keys) / sum(units[k]['strict']['tokens'] for k in keys)
        self.assertAlmostEqual(w['ratio'], tok / 1.1)
        self.assertAlmostEqual(R.ratio_with_ci(units, keys, 'delta-4', 'strict', 'tokens', n=200)['ratio'], tok)

    def test_median_over_passes_and_mt_bench_sums_turns(self):
        factor = {0: 1.0, 1: 3.0, 2: 1.5}
        recs = synthetic_records(jitter=lambda k, name, i, arm: factor[k] if arm == 'strict' else 1.0)
        units = R.build_units(recs)
        u = units[('mt-bench', 1)]['strict']
        per_turn = [(50 + 10 + 5 * t) / 400.0 for t in (1, 2)]
        self.assertAlmostEqual(u['time'], 1.5 * sum(per_turn))
        self.assertEqual(u['tokens'], (65 + 70))
        self.assertEqual(u['turns'], 2)
        self.assertFalse(u['tokens_vary'])

    def test_bootstrap_is_stratified_paired_and_seeded(self):
        a = np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 2.0]])
        b = np.array([[5.0, 1.0]])
        lo, hi = R.bootstrap([a, b], lambda s: s[:, 0] / s[:, 1], n=2000, seed=0)
        self.assertEqual((lo, hi), R.bootstrap([a, b], lambda s: s[:, 0] / s[:, 1], n=2000, seed=0))
        counts = R.bootstrap([np.ones((3, 1)), np.ones((1, 1))], lambda s: s[:, 0], n=100)
        self.assertEqual(counts, (4.0, 4.0))  # each resample keeps the stratum sizes
        self.assertTrue(lo <= 11 / 6 <= hi)  # the full-sample ratio (6 + 5) / (5 + 1)
        # Manual check of the first resample against the same generator.
        rng = np.random.default_rng(0)
        ia = rng.integers(0, 3, size=(2000, 3))
        ib = rng.integers(0, 1, size=(2000, 1))
        manual = (a[ia].sum(1) + b[ib].sum(1))
        values = manual[:, 0] / manual[:, 1]
        self.assertAlmostEqual(lo, float(np.percentile(values, 2.5)))

    def test_speedup_against_ar_and_prediction(self):
        recs = synthetic_records()
        units = R.build_units(recs)
        exp = R.expected_counts(schedule_for(recs))
        keys = R.complete_keys(units, exp, S.DFLASH_ARMS)
        ar_keys = R.complete_keys(units, exp, ('ar',))
        res = R.analysis(units, keys, recs, ar_keys, n=200)
        sp = res['speedup_vs_ar']['strict']
        self.assertAlmostEqual(sp['official_decode_speedup'], 4.0)
        self.assertAlmostEqual(sp['throughput_speedup'], 4.0)
        self.assertAlmostEqual(res['speedup_vs_ar']['delta-4']['throughput_speedup'], 4.4)
        pr = res['prediction']
        self.assertAlmostEqual(pr['measured_throughput_ratio'], 1.1)
        self.assertAlmostEqual(pr['measured_over_predicted'], 1.1 / pr['predicted_throughput_ratio'])
        d4 = [r for r in recs if r['arm'] == 'delta-4' and r['pass'] == 0]
        self.assertAlmostEqual(res['arms']['delta-4']['admissions_per_100'],
                               100 * 2 * len(d4) / sum(r['output_tokens'] for r in d4))

    def test_incomplete_prompts_are_left_out(self):
        recs = synthetic_records()
        drop = [r for r in recs if not (r['set'] == 'mt-bench' and r['index'] == 0 and r['arm'] == 'delta-4'
                                        and r['pass'] == 2 and r['turn'] == 2)]
        units = R.build_units(drop)
        keys = R.complete_keys(units, R.expected_counts(schedule_for(recs)), S.DFLASH_ARMS)
        self.assertNotIn(('mt-bench', 0), keys)
        self.assertEqual(len(keys), 9)


class Checks(unittest.TestCase):
    def test_identity_and_determinism(self):
        recs = synthetic_records()
        for r in recs:
            if r['arm'] == 'hook-strict':
                r['output_ids'] = list(next(x for x in recs if x['arm'] == 'strict' and S.call_key(x)[1:] ==
                                            S.call_key(r)[1:])['output_ids'])
        ok = R.identity_check(recs)
        self.assertEqual(ok['equal'], ok['compared'])
        self.assertEqual(ok['compared'], 3 * 12)
        self.assertEqual(R.determinism_check(recs)['differing'], 0)
        bad = next(r for r in recs if r['arm'] == 'hook-strict' and r['pass'] == 1)
        bad['output_ids'] = bad['output_ids'][:-1] + [999]
        ident = R.identity_check(recs)
        self.assertEqual(ident['compared'] - ident['equal'], 1)
        self.assertEqual(ident['mismatches'], [[1, bad['set'], bad['index'], bad['turn']]])
        det = R.determinism_check(recs)
        self.assertEqual(det['differing'], 1)
        self.assertEqual(det['examples'], [['hook-strict', bad['set'], bad['index'], bad['turn']]])

    def test_fullset_agreement_uses_the_common_prefix(self):
        tmp = Path(tempfile.mkdtemp(prefix='vd-speed-full-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        recs = [r for r in synthetic_records(sets=(('gsm8k', 3),), passes=1) if r['arm'] in ('strict', 'delta-4')]
        for arm, arm_dir in S.FULLSET_ARMS.items():
            (tmp / arm_dir).mkdir()
            lines = []
            for r in recs:
                if r['arm'] != arm:
                    continue
                out = list(r['output_ids'])
                if r['index'] == 1:
                    out = out[:10]  # shorter, same prefix
                if r['index'] == 2 and arm == 'delta-4':
                    out[4] = 89  # differs at position 4
                lines.append(json.dumps(dict(input_hash=r['input_hash'], output_ids=out)))
            (tmp / arm_dir / 'gsm8k.shard0of1.jsonl').write_text('\n'.join(lines) + '\n')
        res = R.fullset_check(recs, tmp)
        self.assertEqual(res['strict/gsm8k'], dict(calls=3, found=3, prefix_agree=3, exact=2, first_difference_positions=[]))
        self.assertEqual(res['delta-4/gsm8k'], dict(calls=3, found=3, prefix_agree=2, exact=1, first_difference_positions=[4]))

    def test_report_end_to_end_and_provisional_label(self):
        tmp = Path(tempfile.mkdtemp(prefix='vd-speed-report-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        recs = synthetic_records()
        for r in recs:
            if r['arm'] == 'hook-strict':
                r['output_ids'] = list(next(x for x in recs if x['arm'] == 'strict' and S.call_key(x)[1:] ==
                                            S.call_key(r)[1:])['output_ids'])
        t0, t1 = recs[0]['t_start_unix'], recs[-1]['t_end_unix']
        samples = [dict(kind='sample', t=float(t), ok=True, bad=[], own_seen=True, sm_clock_mhz=2400.0, temp_c=60.0,
                        power_w=300.0, load1=3.0) for t in np.arange(t0 - 0.5, t1 + 1.0, 0.5)]
        events = [dict(kind='start', t=t0 - 100, exclusive=True), dict(kind='gate-open', t=t0 - 60),
                  dict(kind='models-loaded', t=t0 - 30)] + samples
        manifest = dict(gpu='test', host='h', watcher=dict(seconds=0.5),
                        settings=dict(passes=3, ar_passes=1, max_new_tokens=2048, warmup_tokens=2048))
        (tmp / 'manifest.json').write_text(json.dumps(manifest))
        (tmp / 'schedule.json').write_text(json.dumps(dict(calls=schedule_for(recs))))
        (tmp / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
        (tmp / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        res = R.run(tmp, tmp / 'nofull', tmp / 'noref', n=300)
        self.assertEqual(res['status'], 'FINAL')
        self.assertAlmostEqual(res['all_prompts']['primary']['ratio'], 1.1)
        self.assertNotIn('clean_prompts', res)
        md = R.render(res)
        self.assertIn('(FINAL)', md)
        self.assertIn('UTC', md)
        self.assertIn('IST', md)
        # A foreign process seen in the middle of the run taints some calls.
        mid = len(samples) // 2
        samples[mid]['bad'] = ['foreign-gpu-process']
        (tmp / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        res = R.run(tmp, tmp / 'nofull', tmp / 'noref', n=300)
        self.assertEqual(res['status'], 'PROVISIONAL')
        self.assertGreater(res['contamination']['calls'], 0)
        self.assertIsNotNone(res['clean_prompts'])
        self.assertLess(res['clean_prompts']['prompts'], res['all_prompts']['prompts'])
        self.assertAlmostEqual(res['clean_prompts']['primary']['ratio'], 1.1)
        self.assertIn('Without the contaminated prompts', R.render(res))


# ---------------------------------------------------------------------------
# Real decoders on tiny CPU models
# ---------------------------------------------------------------------------

class TinyModels(unittest.TestCase):
    """The arms call the official decoder (strict, ar) and the admission decoder (hook arms) as the run does."""

    @classmethod
    def setUpClass(cls):
        assert STOP[0] != MASK
        cls.cuda_before = torch.cuda.is_initialized()
        torch.manual_seed(31)
        cls.target, cls.draft = tiny_models()
        cls.configs = {'hook-strict': A.AdmissionConfig.strict(),
                       'delta-4': A.AdmissionConfig.delta(8.0, k_min=1, per_block=2, ledger=True)}
        cls.admitted = staticmethod(cpu_generate())
        cls.prompts = make_prompts((('gsm8k', 3), ('mt-bench', 1)), seed=9)
        cls.schedule = S.build_schedule(cls.prompts, 3, 1, 0)
        cls.tmp = Path(tempfile.mkdtemp(prefix='vd-speed-tiny-'))
        with mock.patch.object(M, '_cuda_time', time.perf_counter):
            cls.arms = S.make_arms(cls.target, cls.draft, cls.configs, STOP, block_size=BLOCK,
                                   admitted_generate=cls.admitted)
            cls.result = S.run_schedule(cls.schedule, cls.prompts, cls.arms, cls.tmp, max_new_tokens=24,
                                        stop_token_ids=STOP, follow_up=follow_up, log=quiet_log)
        cls.records = S.read_records(cls.tmp / 'records.jsonl')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_hook_strict_equals_strict_and_passes_agree(self):
        self.assertEqual(self.result['mismatches'], [])
        self.assertEqual(self.result['compared'], 3 * 5)
        self.assertEqual(R.determinism_check(list(self.records.values()))['differing'], 0)

    def test_arms_equal_their_decoders(self):
        p = self.prompts[0]
        with mock.patch.object(M, '_cuda_time', time.perf_counter):
            strict = M.dflash_generate(self.draft, target=self.target, input_ids=p['input_ids'], max_new_tokens=24,
                                       stop_token_ids=STOP, temperature=0.0, block_size=BLOCK, return_stats=True)
            ar = M.dflash_generate(self.draft, target=self.target, input_ids=p['input_ids'], max_new_tokens=24,
                                   stop_token_ids=STOP, temperature=0.0, block_size=1, return_stats=True)
        hook = A.AdmissionHook(self.configs['delta-4'])
        d4 = self.admitted(self.draft, target=self.target, input_ids=p['input_ids'], max_new_tokens=24,
                           stop_token_ids=STOP, temperature=0.0, block_size=BLOCK, return_stats=True, admission=hook)
        for arm, ref in (('strict', strict), ('ar', ar), ('delta-4', d4)):
            rec = self.records[(arm, 0, p['set'], p['index'], 1)]
            self.assertEqual(rec['output_ids'], ref.output_ids[0, ref.num_input_tokens:].tolist())
            self.assertEqual(rec['acceptance_lengths'], [int(x) for x in ref.acceptance_lengths])
        rec = self.records[('delta-4', 0, p['set'], p['index'], 1)]
        self.assertEqual(rec['admission'], A.admission_summary(hook.rounds, d4.num_output_tokens))
        self.assertIsNone(self.records[('strict', 0, p['set'], p['index'], 1)].get('admission'))

    def test_records_follow_the_contract(self):
        self.assertEqual(len(self.records), len(self.schedule))
        for r in self.records.values():
            self.assertGreater(r['wall_seconds'], 0)
            self.assertLessEqual(r['t_start_unix'], r['t_end_unix'])
            self.assertEqual(r['rounds'], len(r['acceptance_lengths']))
            self.assertEqual(r['output_tokens'], len(r['output_ids']))
            self.assertEqual('admission' in r, r['arm'] in S.ARM_CONFIGS)
        two = [r for r in self.records.values() if r['turn'] == 2]
        self.assertEqual(len(two), 3 * 3 + 1)

    def test_no_cuda_use(self):
        if not self.cuda_before:
            self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
