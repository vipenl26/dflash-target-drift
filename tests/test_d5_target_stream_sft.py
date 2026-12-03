"""d5 target streaming SFT (CPU): the pure helpers and the row stream of scripts/d5_target_stream_sft.py.

The tests write fake shards, a fake prompts file and a fake chain log in a temporary folder. No model loads.
"""
from pathlib import Path
import json
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import d5_target_stream_sft as S

QUIET = lambda m: None


def ids_with(holdout, n, start=0):
    """n prompt ids that are (or are not) held out."""
    out, i = [], start
    while len(out) < n:
        pid = f'p{i}'
        if S.is_holdout(pid) == holdout:
            out.append(pid)
        i += 1
    return out


def row(pid, n_out=5, partition='train', completed=True):
    return dict(prompt_id=pid, partition=partition, step=0, output_ids=list(range(10, 10 + n_out)),
                completed=completed, trace=[1, 2])


def write_prompts(path, pids, n_in=4):
    path.write_text(''.join(json.dumps(dict(id=p, input_ids=list(range(1, n_in + 1)), partition='train')) + '\n'
                            for p in pids))


def append(path, rows, partial=None):
    with open(path, 'a') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
        if partial is not None:
            f.write(partial)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(tmp_path, pids, **kw):
    prompts_file = tmp_path / 'prompts.jsonl'
    write_prompts(prompts_file, pids)
    kw.setdefault('accum', 2)
    kw.setdefault('chain_log', str(tmp_path / 'chain.log'))
    kw.setdefault('pull_log', str(tmp_path / 'pull.log'))
    clock = kw.pop('clock', Clock())
    st = S.Stream(str(tmp_path / 'rollouts.shard*of2.jsonl'), S.load_prompts(prompts_file), log=QUIET, clock=clock,
                  **kw)
    return st, clock


def test_read_new_lines_skips_bad_last_line_and_rereads_it(tmp_path):
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row('a'), row('b')], partial='{"prompt_id": "c", "partit')
    rows, off, bad = S.read_new_lines(f, 0)
    assert [r['prompt_id'] for r in rows] == ['a', 'b'] and bad == 0
    assert off == len(f.read_bytes()) - len('{"prompt_id": "c", "partit')
    # the writer finishes the line: the next read starts at the offset and gets it
    f.write_text(f.read_text().rsplit('\n', 1)[0] + '\n' + json.dumps(row('c')) + '\n')
    rows, off2, bad = S.read_new_lines(f, off)
    assert [r['prompt_id'] for r in rows] == ['c'] and off2 == len(f.read_bytes())
    # a complete but broken line in the middle counts as bad and is passed
    append(f, [], partial='not json\n' + json.dumps(row('d')) + '\n')
    rows, _, bad = S.read_new_lines(f, off2)
    assert [r['prompt_id'] for r in rows] == ['d'] and bad == 1
    assert S.read_new_lines(tmp_path / 'missing.jsonl', 0) == ([], 0, 0)


def test_join_on_prompt_id_and_partial_last_line(tmp_path):
    pids = ids_with(False, 4)
    st, _ = make(tmp_path, pids[:3])  # pids[3] has no prompt row
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(pids[0], 3), row(pids[3])], partial=json.dumps(row(pids[1]))[:-5])
    st.poll()
    assert st.queue == [pids[0]]
    inp, out, completed = st.rows[pids[0]]
    assert list(inp) == [1, 2, 3, 4] and list(out) == [10, 11, 12] and completed
    assert st.stats['missing'] == 1 and st.stats['rows_read'] == 2
    f.write_text(f.read_text().rsplit('\n', 1)[0] + '\n' + json.dumps(row(pids[1])) + '\n')
    st.poll()
    assert sorted(st.queue) == sorted([pids[0], pids[1]])


def test_holdout_is_deterministic_and_about_one_percent():
    pids = [f'nemotron-stem:{i}' for i in range(20000)]
    first = [S.is_holdout(p) for p in pids]
    assert first == [S.is_holdout(p) for p in pids]
    assert 140 <= sum(first) <= 260
    import hashlib
    for p in pids[:200]:
        assert S.is_holdout(p) == (int(hashlib.sha1(p.encode()).hexdigest(), 16) % 100 == 0)


def test_holdout_rows_never_train_and_eval_set_freezes(tmp_path):
    held = ids_with(True, 5)
    train = ids_with(False, 6)
    st, _ = make(tmp_path, held + train, eval_size=3)
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(p) for p in held[:2] + train[:3]])
    st.poll()
    assert st.eval_ids == held[:2]
    append(f, [row(p) for p in held[2:] + train[3:]])
    st.poll()
    assert st.eval_ids == held[:3]  # frozen at eval_size, in arrival order
    assert not set(held) & set(st.queue) and sorted(st.queue) == sorted(train)
    assert st.stats['holdout'] == 5


def test_no_double_use_across_polls_and_shards(tmp_path):
    pids = ids_with(False, 12)
    st, _ = make(tmp_path, pids)
    f0, f1 = tmp_path / 'rollouts.shard0of2.jsonl', tmp_path / 'rollouts.shard1of2.jsonl'
    append(f0, [row(p) for p in pids[:4]])
    st.poll()
    group, _ = st.next_group(lambda s: s, lambda: False)
    assert len(group) == 2
    # the same rows again (another shard and a rewrite of the file), plus new rows
    append(f1, [row(p) for p in pids[:2] + pids[4:8]])
    f0.write_text(f0.read_text())
    st.poll()
    st.poll()
    seen = list(st.used) + list(st.queue)
    assert len(seen) == len(set(seen)) == 8
    while st.queue:
        st.next_group(lambda s: s, lambda: False)
    assert sorted(st.used) == sorted(pids[:8]) and len(st.used) == 8


def test_new_rows_of_a_poll_are_shuffled_with_seeded_rng(tmp_path):
    pids = ids_with(False, 30)
    a, _ = make(tmp_path, pids)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids])
    a.poll()
    b, _ = make(tmp_path, pids)
    b.poll()
    assert a.queue == b.queue and a.queue != pids and sorted(a.queue) == sorted(pids)
    q = ['x', 'y']
    S.update_queue(q, ['a', 'b', 'c'], random.Random(1))
    assert q[:2] == ['x', 'y'] and sorted(q[2:]) == ['a', 'b', 'c']


def test_dev_partition_excluded(tmp_path):
    pids = ids_with(False, 4)
    st, _ = make(tmp_path, pids)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(pids[0], partition='dev'), row(pids[1]),
                                                   row(pids[2], partition='validation')])
    st.poll()
    assert st.queue == [pids[1]] and st.stats['dev'] == 2 and st.stats['rows_read'] == 1
    assert S.classify(row(pids[0], partition='dev'), st.prompts, 3072, False) == 'dev'


def test_drop_cut_flag_and_context_limit(tmp_path):
    pids = ids_with(False, 4)
    rows = [row(pids[0]), row(pids[1], completed=False), row(pids[2], n_out=200), row(pids[3], n_out=0)]
    keep, _ = make(tmp_path, pids, max_context=100)
    append(tmp_path / 'rollouts.shard0of2.jsonl', rows)
    keep.poll()
    assert sorted(keep.queue) == sorted(pids[:2])
    assert keep.stats['cut_kept'] == 1 and keep.stats['context'] == 1 and keep.stats['empty'] == 1
    drop, _ = make(tmp_path, pids, max_context=100, drop_cut=True)
    drop.poll()
    assert drop.queue == [pids[0]] and drop.stats['cut'] == 1 and drop.stats['cut_kept'] == 0
    # cut rows used are counted when they train
    keep.accum = 2
    keep.epoch1_done = True
    group, _ = keep.next_group(lambda s: s, lambda: False)
    assert sorted(group) == sorted(pids[:2]) and keep.cut_rows_used == 1


def test_chain_end_rule(tmp_path):
    log = tmp_path / 'chain.log'
    assert not S.chain_ended(log)
    log.write_text('[2026-11-18 11:19:33 UTC (16:49:33 IST)] chain end failed=0\n'
                   '[2026-11-18 11:38:42 UTC (17:08:42 IST)] group collect: 6 processes\n')
    assert not S.chain_ended(log)  # the old chain end is before the collect start
    with open(log, 'a') as f:
        f.write('[2026-11-19 20:01:00 UTC (01:31:00 IST)] chain end failed=0\n')
    assert S.chain_ended(log)
    pull = tmp_path / 'pull.log'
    assert not S.pull_stopped(pull) and not S.pull_stopped(None)
    pull.write_text('[x] praj chain ended: ...; last pull done, watcher stops\n')
    assert S.pull_stopped(pull)
    assert not S.collect_ended(False, True, None, 0, 10)
    assert S.collect_ended(True, True, None, 0, 10)
    assert not S.collect_ended(True, False, 100, 105, 10)
    assert S.collect_ended(True, False, 100, 110, 10)


def test_epoch1_over_rule():
    assert not S.epoch1_over(False, 0, 10, 100)
    assert not S.epoch1_over(True, 3, 10, 100)  # the read after the end still brought rows
    assert S.epoch1_over(True, 0, 10, 100)
    assert S.epoch1_over(False, 5, 100, 100)  # all expected rows came


def test_stream_waits_then_ends_epoch1_and_runs_epoch2(tmp_path):
    pids = ids_with(False, 8)
    st, clock = make(tmp_path, pids, accum=4, epochs=2, settle_seconds=10_000, poll_seconds=60)
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(p) for p in pids[:5]])
    waits = []

    def sleep(s):
        clock.t += s
        waits.append(s)
        if len(waits) == 2:  # rows arrive during the wait
            append(f, [row(p) for p in pids[5:]])
        if len(waits) == 3:  # the collect ends and the copy loop stops
            (tmp_path / 'chain.log').write_text('[2026-11-20 00:00:00 UTC] chain end failed=0\n')
            (tmp_path / 'pull.log').write_text('last pull done, watcher stops\n')
        return s

    g1, w1 = st.next_group(sleep, lambda: False)
    assert len(g1) == 4 and w1 == 0
    g2, w2 = st.next_group(sleep, lambda: False)  # queue 1 < 4: wait, rows come, train
    assert len(g2) == 4 and w2 == 120 and not st.epoch1_done
    g3, w3 = st.next_group(sleep, lambda: False)  # queue 0: wait until the collect ends
    assert st.epoch1_done and st.epoch == 2 and len(g3) == 4
    assert sorted(g1 + g2) == sorted(st.used) and len(set(st.used)) == 8
    rest = []
    while True:
        g, _ = st.next_group(sleep, lambda: False)
        if not g:
            break
        rest += g
    epoch2 = g3 + rest
    assert sorted(epoch2) == sorted(pids) and st.epoch == 2  # every row once in epoch 2, then stop


def test_stream_stops_on_signal_while_waiting(tmp_path):
    pids = ids_with(False, 2)
    st, clock = make(tmp_path, pids, accum=4)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids])
    flag = {'n': 0}

    def sleep(s):
        clock.t += s
        flag['n'] += 1
        return s
    group, waited = st.next_group(sleep, lambda: flag['n'] >= 3)
    assert group is None and waited == 180 and len(st.queue) == 2


def test_expected_rows_end_epoch1(tmp_path):
    pids = ids_with(False, 3)
    st, _ = make(tmp_path, pids, accum=2, expected_rows=3, epochs=1)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids])
    st.poll()
    assert st.epoch1_done
    g1, _ = st.next_group(lambda s: s, lambda: False)
    g2, _ = st.next_group(lambda s: s, lambda: False)
    g3, _ = st.next_group(lambda s: s, lambda: False)
    assert len(g1) == 2 and len(g2) == 1 and g3 == []


def test_state_round_trip_and_resume_rereads_rows(tmp_path):
    pids = ids_with(False, 10) + ids_with(True, 2)
    st, _ = make(tmp_path, pids, accum=3)
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(p) for p in pids[:8] + pids[10:]])
    st.poll()
    st.next_group(lambda s: s, lambda: False)
    state = st.state_dict()
    nxt, _ = st.next_group(lambda s: s, lambda: False)
    # a new process: load the state, read the shards again (plus rows that came after the checkpoint)
    append(f, [row(p) for p in pids[8:10]])
    back, _ = make(tmp_path, pids, accum=3)
    back.load_state_dict(state)
    back.poll()
    back.check_rows()
    assert back.eval_ids == st.eval_ids and len(back.used) == 3
    g, _ = back.next_group(lambda s: s, lambda: False)
    assert g == nxt  # the same next group as without the restart
    assert sorted(back.queue[-2:]) == sorted(pids[8:10])
    all_ids = back.used + back.queue
    assert len(all_ids) == len(set(all_ids)) == 10


def test_schedule_total():
    assert S.expected_trainable(40000) == 39600
    assert S.total_steps(40000, 2, 8) == 9900
    assert S.total_steps(40000, 2, 8, max_steps=30) == 30
    assert S.total_steps(1001, 1, 8) == 124  # ceil(991 / 8)


def test_dry_run_and_args(tmp_path, capsys):
    pids = ids_with(False, 3) + ids_with(True, 1)
    write_prompts(tmp_path / 'prompts.jsonl', pids)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids] + [row(pids[0], partition='dev')],
           partial='{"bad')
    rc = S.main(['--dry-run', '--shards', str(tmp_path / 'rollouts.shard*of2.jsonl'),
                 '--prompts', str(tmp_path / 'prompts.jsonl'), '--chain-log', str(tmp_path / 'none.log'),
                 '--pull-log', ''])
    assert rc == 0
    out = capsys.readouterr().out
    counts = json.loads(out.split('dry run: ', 1)[1])
    assert counts['train_rows_read'] == 4 and counts['held_out'] == 1 and counts['trainable'] == 3
    assert counts['dev_rows'] == 1 and counts['response_tokens'] == 15 and counts['total_steps'] == 9900
    with pytest.raises(SystemExit):
        S.parse_args(['--out', 'x'])  # --log-dir is necessary for a real run


# ---------------------------------------------------------------- weighted loss on drafter-only tokens (2026-11-26)
# User 2026-11-26: "we will give more weigh to drafter-only tokens" (docs/dspark-ladder-plan-2026-11-24.md section 12).

import subprocess

import numpy as np

TINY_VOCAB = 97


def tiny_lora(seed=0):
    """A tiny Qwen3 causal LM with a LoRA on all linear modules (lora_B random, so all LoRA grads are non-zero)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=TINY_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                      layer_types=['full_attention'] * 2)
    cfg._attn_implementation = 'eager'
    model = get_peft_model(Qwen3ForCausalLM(cfg),
                           LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj', 'o_proj', 'down_proj']))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'lora_B' in name:
                p.normal_(0, 0.05)
    return model


def tiny_rows(n_rows=3, n_in=7, lengths=(150, 90, 260), seed=1):
    rng = np.random.default_rng(seed)
    return [(rng.integers(0, TINY_VOCAB, n_in).astype(np.int32), rng.integers(0, TINY_VOCAB, n).astype(np.int32), True)
            for n in lengths[:n_rows]]


def cpu_ids(row):
    import torch
    return torch.from_numpy(np.concatenate([row[0], row[1]]).astype(np.int64))[None]


def lora_grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}



def test_weight_one_gives_the_plain_loss_and_gradients_bit_for_bit():
    import torch
    import levers_train as T
    rows = tiny_rows()
    positions = [np.array([0, 5, 130, 149]), np.array([], dtype=np.int64), np.array([3, 128, 255])]
    model = tiny_lora()
    n_tokens = sum(len(r[1]) for r in rows)
    loss_sum = match = 0.0
    for r in rows:  # the plain path of main(), line for line
        mean, rate = T.sft_loss_chunked(model, cpu_ids(r), len(r[0]))
        n = len(r[1])
        (mean * (n / n_tokens)).backward()
        loss_sum += float(mean.detach()) * n
        match += rate * n
    plain = lora_grads(model)
    model.zero_grad(set_to_none=True)
    w_loss, w_match, extra = S.weighted_step(model, rows, positions, 1.0, cpu_ids)
    weighted = lora_grads(model)
    assert plain.keys() == weighted.keys() and len(plain) > 0
    assert all(torch.equal(plain[k], weighted[k]) for k in plain)
    assert w_loss == loss_sum and w_match == match
    assert extra['drafter_tokens'] == 7 and extra['weight_sum'] == float(n_tokens)
    assert extra['weighted_loss'] == pytest.approx(loss_sum / n_tokens, rel=1e-6)


def test_weight_w_matches_a_hand_computed_weighted_mean():
    import torch
    import torch.nn.functional as F
    rows = tiny_rows()
    positions = [np.array([0, 5, 130, 149]), np.array([], dtype=np.int64), np.array([3, 128, 255])]
    W = 3.0
    model = tiny_lora(seed=2)
    num = torch.zeros(())
    den = 0.0
    for r, q in zip(rows, positions):  # full logits, no chunks: sum(w_i * CE_i) / sum(w_i)
        ids = cpu_ids(r)
        logits = model(ids).logits[0, len(r[0]) - 1:-1].float()
        ce = F.cross_entropy(logits, ids[0, len(r[0]):], reduction='none')
        w = torch.ones(len(r[1]))
        w[torch.as_tensor(q, dtype=torch.long)] = W
        num = num + (w * ce).sum()
        den += float(w.sum())
    hand_loss = num / den
    hand_loss.backward()
    hand = lora_grads(model)
    model.zero_grad(set_to_none=True)
    _, _, extra = S.weighted_step(model, rows, positions, W, cpu_ids)
    got = lora_grads(model)
    assert den == sum(len(r[1]) for r in rows) + (W - 1) * 7 == extra['weight_sum']
    assert extra['weighted_loss'] == pytest.approx(float(hand_loss), rel=1e-5)
    for k in hand:
        assert torch.allclose(hand[k], got[k], rtol=1e-4, atol=1e-7), k
    # weight 3 really moves the gradient (it is not the plain gradient)
    model.zero_grad(set_to_none=True)
    S.weighted_step(model, rows, positions, 1.0, cpu_ids)
    one = lora_grads(model)
    assert any(not torch.allclose(one[k], got[k], rtol=1e-3) for k in one)


def test_weighted_loss_rejects_bad_positions():
    rows = tiny_rows(1)
    model = tiny_lora()
    for bad in (np.array([150]), np.array([-1]), np.array([4, 4])):
        with pytest.raises(ValueError):
            S.weighted_sft_loss_chunked(model, cpu_ids(rows[0]), len(rows[0][0]), bad, 2.0)
    assert S.row_weight_sum(10, 3, 1.0) == 10.0 and S.row_weight_sum(10, 3, 3.0) == 16.0
    assert S.row_weight_sum(10, 0, 3.0) == 10.0


def _collect_decode(seed, rule, stop_ids, n_new=60):
    """dr_v1_collect delta4 decode with dspark_generate on a tiny pair; also returns the decoder's own stats."""
    import torch
    sys.path.insert(0, str(ROOT / 'tests'))
    import test_dspark_rollouts as R
    import admission as ADM
    import dr_v1_collect as C
    from dspark_speculation import dspark_generate
    target, draft = R.tiny_pair(seed=seed)
    store = {}

    def gen(*args, **kw):
        store['res'] = dspark_generate(*args, **kw)
        return store['res']
    torch.manual_seed(100 + seed)
    ids = torch.randint(0, 90, (12,)).tolist()
    cfg = ADM.AdmissionConfig.from_file(ROOT / rule)
    dec = C.make_dflash_decode('delta4', target, draft, cfg=cfg, generate=gen, max_new_tokens=n_new,
                               stop_ids=tuple(stop_ids), block_size=8)
    out = dec(dict(input_ids=ids))
    return out, len(ids), store['res']


def test_drafter_only_positions_equal_the_decoder_stats_exactly():
    """The rule start + 1 + t - n_prompt, applied to the collector record, gives stats.drafter_only_positions."""
    checked = cut = 0
    for rule in ('configs/vd-v1/sweep-g4-p30.json', 'configs/vd-v1/relax-ginf-k0-lg8.json',
                 'configs/vd-v1/relax-g8-k0-open.json'):
        for seed in (0, 1):
            out, n_in, res = _collect_decode(seed, rule, (10 ** 6,))
            derived = S.drafter_only_positions(out, n_in)
            assert derived == res.drafter_only_positions
            raw = sorted(r['start'] + 1 + a['t'] - n_in for r in out['admissions'] for a in r['admissions'])
            assert len(raw) == out['admission']['admissions'] > 0  # the records hold every admission once
            assert derived == [p for p in raw if p < len(out['output_ids'])]  # admissions past the cap are left out
            checked += 1
            # stop ids that appear in the output (not the mask id 96): the output is cut after the first stop id
            for tok in sorted(set(out['output_ids']) - {96})[:6]:
                o2, n2, r2 = _collect_decode(seed, rule, (tok,))
                d2 = S.drafter_only_positions(o2, n2)
                assert d2 == r2.drafter_only_positions
                cut += o2['admission']['admissions'] > len(d2)
                checked += 1
    assert checked >= 20 and cut > 0  # some rows had admissions after the stop id, and they were left out


def test_drafter_only_positions_rules():
    r = dict(output_ids=list(range(20)), admissions=[dict(start=10, admissions=[dict(t=0), dict(t=3)]),
                                                     dict(start=26, admissions=[dict(t=2)])])
    assert S.drafter_only_positions(r, 10) == [1, 4, 19]
    r['output_ids'] = list(range(19))  # cut after a stop id: index 19 is gone
    assert S.drafter_only_positions(r, 10) == [1, 4]
    assert S.drafter_only_positions(dict(output_ids=[1, 2]), 10) == []  # no admissions (mode free)
    with pytest.raises(ValueError):
        S.drafter_only_positions(dict(output_ids=list(range(9)), admissions=[dict(start=10, admissions=[dict(t=1)]),
                                                                            dict(start=11, admissions=[dict(t=0)])]), 10)


def loop_row(pid):
    return dict(prompt_id=pid, partition='train', step=0, output_ids=[5, 6, 7, 8] * 200, completed=True, trace=[1])


def test_drop_loops_flag(tmp_path):
    pids = ids_with(False, 3)
    rows = [row(pids[0]), loop_row(pids[1]), row(pids[2], n_out=600)]
    rows[2]['output_ids'] = list(range(600))  # long but not a loop
    keep, _ = make(tmp_path, pids, max_context=5000)
    append(tmp_path / 'rollouts.shard0of2.jsonl', rows)
    keep.poll()
    assert sorted(keep.queue) == sorted(pids)
    drop, _ = make(tmp_path, pids, max_context=5000, drop_loops=True)
    drop.poll()
    assert sorted(drop.queue) == sorted([pids[0], pids[2]]) and drop.stats['loop'] == 1
    assert S.fits(loop_row('x'), 4, 5000, False, drop_loops=True) == 'loop'
    assert S.fits(loop_row('x'), 4, 5000, False) is None


def test_positions_tracked_in_the_stream_and_dry_run(tmp_path, capsys):
    pids = ids_with(False, 2) + ids_with(True, 1)
    rs = [row(p, n_out=12) for p in pids]
    for r in rs:  # prompt 4 tokens: start 4 + 1 + t - 4 = 1 + t
        r['admissions'] = [dict(start=4, admissions=[dict(t=0), dict(t=2)])]
    rs.append(loop_row(ids_with(False, 1, start=500)[0]))
    append(tmp_path / 'rollouts.shard0of2.jsonl', rs)
    st, _ = make(tmp_path, pids + [rs[-1]['prompt_id']], track_positions=True)  # make() writes the prompts file
    st.poll()
    assert st.positions[pids[0]].tolist() == [1, 3] and st.stats['drafter_tokens'] == 4
    args = ['--dry-run', '--shards', str(tmp_path / 'rollouts.shard*of2.jsonl'), '--prompts',
            str(tmp_path / 'prompts.jsonl'), '--chain-log', str(tmp_path / 'none.log'), '--pull-log', '']
    assert S.main(args) == 0
    old = json.loads(capsys.readouterr().out.split('dry run: ', 1)[1])
    assert 'drafter_tokens' not in old and 'dropped_loop' not in old  # old options: old output
    assert S.main(args + ['--drafter-weight', '3', '--drop-loops']) == 0
    new = json.loads(capsys.readouterr().out.split('dry run: ', 1)[1])
    assert new['dropped_loop'] == 1 and new['drafter_tokens'] == 4 and new['drafter_weight'] == 3.0
    assert new['drafter_share'] == round(4 / 24, 5) and new['eval_drafter_tokens'] == 2


def test_new_args():
    a = S.parse_args(['--dry-run'])
    assert a.drafter_weight is None and not S.weighted(a) and not a.drop_loops and a.wandb_group == 'd5-target-sft'
    assert S.weighted(S.parse_args(['--dry-run', '--drafter-weight', '1']))
    for bad in ('0', '-2', 'nan'):
        with pytest.raises(SystemExit):
            S.parse_args(['--dry-run', '--drafter-weight', bad])


def test_eval_match_at_drafter_and_other_positions(monkeypatch):
    import torch
    rows = tiny_rows(2)
    model = tiny_lora(seed=3)
    monkeypatch.setattr(S, 'ids_tensor', cpu_ids)
    positions = [np.array([0, 7, 140]), np.array([2])]
    old = S.evaluate(model, rows)
    new = S.evaluate(model, rows, positions=positions)
    assert {k: v for k, v in new.items() if k in old and k != 'eval/seconds'} == \
        {k: v for k, v in old.items() if k != 'eval/seconds'}
    assert new['eval/drafter_tokens'] == 4
    dm = om = dmb = omb = 0
    with torch.no_grad():
        for r, q in zip(rows, positions):
            ids = cpu_ids(r)
            lab = ids[0, len(r[0]):]
            hit = model(ids).logits[0, len(r[0]) - 1:-1].argmax(-1).eq(lab)
            with model.disable_adapter():
                hb = model(ids).logits[0, len(r[0]) - 1:-1].argmax(-1).eq(lab)
            m = torch.zeros(len(lab), dtype=torch.bool)
            m[torch.as_tensor(q)] = True
            dm += int(hit[m].sum()); om += int(hit[~m].sum()); dmb += int(hb[m].sum()); omb += int(hb[~m].sum())
    n = sum(len(r[1]) for r in rows)
    assert new['eval/match_drafter'] == dm / 4 and new['eval/match_drafter_base'] == dmb / 4
    assert new['eval/match_other'] == om / (n - 4) and new['eval/match_other_base'] == omb / (n - 4)


def test_runner_arguments():
    runner = ROOT / 'results' / 'dspark-g4-sft' / 'run-friday.sh'
    out = subprocess.run(['bash', str(runner)], env=dict(PRINT='1', PATH='/usr/bin:/bin'), capture_output=True,
                         text=True, check=True).stdout
    for part in ('--drop-cut', '--drop-loops', '--drafter-weight 3', '--pull-log \'\'', '--wandb-group dspark-g4-sft',
                 'dspark-g4-p30/shards/rollouts.shard\\*of2.jsonl', 'dflash5-v1/prompts.jsonl',
                 'logs/dspark-g4-p30/chain.log', '--run-name dspark-g4-sft-w3',
                 'models/target-drift/dspark-g4-sft/w3', '--log-dir /home/vipen/Documents/viplol/logs/dspark-g4-sft'):
        assert part in out, part
    assert "--chain-after \\[2026-11-25\\ 21:52:40" in out
    ctrl = subprocess.run(['bash', str(runner)], env=dict(PRINT='1', PATH='/usr/bin:/bin', DRAFTER_WEIGHT='1',
                          RUN_NAME='dspark-g4-sft-w1', OUT='/x/w1'), capture_output=True, text=True, check=True).stdout
    assert '--drafter-weight 1 ' in ctrl and '--run-name dspark-g4-sft-w1' in ctrl and '--out /x/w1' in ctrl


def test_gap4_chain_after_skips_the_preflight_only_chain_end(tmp_path):
    log = tmp_path / 'chain.log'
    log.write_text('[2026-11-25 21:52:37 UTC (03:22:37 IST)] chain end failed=0\n'
                   '[2026-11-25 21:52:41 UTC (03:22:41 IST)] chain start host=friday only=[smoke collect]\n'
                   '[2026-11-25 21:53:41 UTC (03:23:41 IST)] group collect: 2 processes\n')
    assert not S.chain_ended(log, '[2026-11-25 21:52:40')
    with open(log, 'a') as f:
        f.write('[2026-11-27 18:00:00 UTC (23:30:00 IST)] chain end failed=0\n')
    assert S.chain_ended(log, '[2026-11-25 21:52:40')
