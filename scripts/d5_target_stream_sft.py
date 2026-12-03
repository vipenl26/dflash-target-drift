"""d5 target SFT (streaming): train a LoRA on the target (Qwen3-4B) while praj still writes the rollouts.

Data: the rollouts of run dflash5-pinned-delta4 (40,000 dflash5-v1 train prompts, 6 shards, cap 2048 new tokens).
A loop on friday copies the shards to <data>/dflash5-pinned-delta4/shards/rollouts.shard{K}of6.jsonl every 15 min.
The rollout rows do not hold the prompt token ids. The script joins each row on prompt_id with
<data>/dflash5-v1/prompts.jsonl (field id -> input_ids, chat template applied). Only rows of partition 'train' are
used. A row with completed=False (cut at 2048 tokens) is still a correct prefix of the decode, so it is kept;
--drop-cut removes it.

Held-out rows: a train row with int(sha1(prompt_id), 16) % 100 == 0 is never trained (about 1 %). The eval set is
the first 64 held-out rows by arrival. It is frozen when it has 64 rows; before that it is the rows that are present.

Recipe: preset sld_narrow64_lora of configs/levers-v1.json (LoRA r64, alpha 128, layers 34 and 35, all linear
modules). The drafter reads layers 1, 9, 17, 25 and 33, so its input features do not change. Plain cross-entropy
on the response tokens, token mean per optimizer step (as ov_t_train.py). AdamW lr 1e-4, betas (0.9, 0.99),
weight decay 0, gradient clip 1.0, 8 sequences per optimizer step, warmup 10 steps, cosine to 10 % of the peak
(levers_train.lr_at). Max context 3072 (prompt <= 1024 + response <= 2048). Seed 17.

Step count: the script sets the total number of optimizer steps at the start, because the cosine schedule needs it:
  total = ceil(expected_trainable * epochs / accum), expected_trainable = expected_rows - expected_rows // 100.
The second term is the held-out share (1 %). With 40,000 rows and 2 epochs: 39,600 rows, 9,900 steps. The real
held-out count of the 40,000 dflash5-v1 train prompts is 377, so the estimate is 23 rows (3 steps) low. If fewer
rows arrive (or --drop-cut removes rows), the run stops when the last epoch ends, before the floor of the schedule.

Epoch 1 (streaming): the script reads the shard glob every --poll-seconds. It reads only the new bytes of each
file, skips a last line that does not parse (a partial write), and never uses a prompt_id two times. The new rows
of one read are shuffled with a seeded RNG and put at the end of a queue. Training takes rows from the queue. When
the queue has fewer than --accum rows, the script waits and reads again (it logs the wait).
Epoch 1 ends when (a) the collect has ended and a read after that finds no new rows, or (b) --expected-rows
distinct train rows were read. "The collect has ended" means: the praj chain log has a line with "chain end" that
sorts after --chain-after (the rule of logs/dflash10/pull-praj-pinned.sh), AND the copy loop has done its last
copy: its log has a "watcher stops" line, or --settle-seconds passed after this script first saw the chain end.
Rows that are in the queue at the end of epoch 1 are still trained. Epochs 2..E: a seeded shuffle of all rows
trained in epoch 1. The run stops at the total step count or when the last epoch ends.

Eval (every --eval-every steps, at step 0 when the eval set has >= 8 rows, and at the end): response
cross-entropy (nats/token), argmax token match, and the drift KL(base || adapted) per response token. The base
logits come from the same model inside peft disable_adapter(). The logits are made in chunks of positions.

Checkpoints: every --save-every steps the script writes <out>/ckpt-latest (write to a temporary folder, then
rename): the LoRA adapter, the optimizer state, the step, the epoch, the used prompt_ids in order, the queue, the
RNG states and the wandb run id. On start, the script continues from ckpt-latest if it exists. It also keeps
<out>/ckpt-<step> (adapter only) every --keep-every steps. At the end it writes the adapter to <out> and
training-record.json. A run with training-record.json is complete and is never written again.
SIGTERM (or SIGINT): the script finishes the current step, writes ckpt-latest and stops.

Logs: <log-dir>/training-log.jsonl (one line per step, and one line per eval) and wandb (project target-drift,
group d5-target-sft). WANDB_MODE=disabled or offline in the environment changes the wandb mode.
All times in the logs are IST.

Weighted loss (2026-11-26, user: "we will give more weigh to drafter-only tokens"; docs/dspark-ladder-plan-2026-11-24.md
section 12). Without the new options below, the script works as before (the same code path).
  --drafter-weight W   Response token i has weight W when it is a drafter-only token (an admitted draft token that
                       is not the target argmax), else 1. Loss per optimizer step = sum(w_i * CE_i) / sum(w_i) over
                       all response tokens of the group (weighted_sft_loss_chunked). W = 1 gives the same loss and
                       gradients as the plain loss, bit for bit (a chunk without a weighted token uses the same call as
                       levers_train.sft_loss_chunked). The step log also has drafter_tokens and weighted_loss; 'loss'
                       stays the plain CE token mean. The eval also gives the argmax match of the adapted and the base
                       model at the drafter-only positions (argmax = the drafter token of the rollout) and at the
                       other positions.
                       The positions come from the 'admissions' records of scripts/dr_v1_collect.py (mode delta4,
                       --drafter-kind dspark; drafter_only_positions). A row without 'admissions' has none.
  --drop-loops         Leave out rows whose last 512 output tokens have a distinct 32-gram ratio < 0.5
                       (dflash_free_budget.is_loop: the loop rule of the ladder and sweep scripts). Also for eval rows.
  --wandb-group        wandb group (default d5-target-sft).
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import random
import shutil
import signal
import socket
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

import common
from dflash_free_budget import is_loop

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SEED = 17
LOGS = common.WORKSPACE.storage / 'logs'
RUN = 'dflash5-pinned-delta4'
DEFAULT_SHARDS = str(common.DATA / RUN / 'shards' / 'rollouts.shard*of6.jsonl')
DEFAULT_PROMPTS = str(common.DATA / 'dflash5-v1' / 'prompts.jsonl')
DEFAULT_CHAIN_LOG = str(LOGS / 'dflash10-praj' / 'chain.log')
DEFAULT_PULL_LOG = str(LOGS / 'dflash10' / 'pull-praj-pinned.log')
CHAIN_AFTER = '[2026-11-18 11:38'  # the collect of dflash5-pinned-delta4 started 2026-11-18 17:08:42 IST
HOLDOUT_MOD = 100


def stamp():
    return f'{dt.datetime.now(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


# ---------------------------------------------------------------- pure helpers (CPU tests cover these)

def is_holdout(prompt_id):
    """True for about 1 % of the prompt ids. These rows are never trained."""
    return int(hashlib.sha1(prompt_id.encode('utf-8')).hexdigest(), 16) % HOLDOUT_MOD == 0


def expected_trainable(expected_rows):
    """The expected rows minus the expected held-out share (1 %)."""
    return expected_rows - expected_rows // HOLDOUT_MOD


def total_steps(expected_rows, epochs, accum, max_steps=None):
    total = math.ceil(expected_trainable(expected_rows) * epochs / accum)
    return min(total, max_steps) if max_steps else total


def load_prompts(path):
    """prompt id -> input_ids (int32 array)."""
    table = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                table[r['id']] = np.asarray(r['input_ids'], dtype=np.int32)
    return table


def read_new_lines(path, offset):
    """Parse the lines of a JSONL file from byte offset `offset`.

    Returns (rows, new_offset, bad). The offset moves past each complete line (a line that ends in a newline).
    A complete line that does not parse counts as bad and is skipped. The last piece without a newline is a
    partial write when it does not parse: the script skips it and reads it again at the next poll. When it
    parses, the row is used but the offset does not move, so the next poll reads it again (the caller skips
    prompt_ids that it saw before). If the file is now shorter than the offset, it was replaced: read from 0.
    """
    path = Path(path)
    if not path.is_file():
        return [], 0, 0
    size = path.stat().st_size
    if size < offset:
        offset = 0
    with path.open('rb') as f:
        f.seek(offset)
        data = f.read()
    rows, bad = [], 0
    pieces = data.split(b'\n')
    for piece in pieces[:-1]:
        offset += len(piece) + 1
        if not piece.strip():
            continue
        try:
            rows.append(json.loads(piece))
        except ValueError:
            bad += 1
    tail = pieces[-1]
    if tail.strip():
        try:
            rows.append(json.loads(tail))
        except ValueError:
            pass  # a partial last line: skip it now, read it again next time
    return rows, offset, bad


def classify(row, prompts, max_context, drop_cut, drop_loops=False):
    """One label for a rollout row: dev, missing, holdout, empty, context, cut, loop or train.

    A held-out row gets 'holdout' before the length tests; use fits() to check it for the eval set.
    """
    if row.get('partition') != 'train':
        return 'dev'
    if row['prompt_id'] not in prompts:
        return 'missing'
    if is_holdout(row['prompt_id']):
        return 'holdout'
    return fits(row, len(prompts[row['prompt_id']]), max_context, drop_cut, drop_loops) or 'train'


def fits(row, n_prompt, max_context, drop_cut, drop_loops=False):
    """None when the row can train (or evaluate); else the reason: empty, context, cut or loop."""
    if not row['output_ids']:
        return 'empty'
    if n_prompt + len(row['output_ids']) > max_context:
        return 'context'
    if drop_cut and not row['completed']:
        return 'cut'
    if drop_loops and is_loop(row['output_ids']):
        return 'loop'
    return None


def drafter_only_positions(row, n_prompt):
    """Output indices (sorted) of the drafter-only tokens of a dr_v1_collect delta4 row.

    Decoder: dspark_speculation.dspark_generate with admission.AdmissionHook. Each round record has `start`, the
    absolute position of block slot 0 (the last committed token, prompt included). An admission at walk index t
    (admission.walk_block) is the draft in block slot t + 1, thus at absolute position start + 1 + t and at output
    index start + 1 + t - n_prompt. Every admission is a mismatch with the target argmax, and every accepted mismatch
    is an admission, so these are the drafter-only tokens. The decoder cuts the output after the first stop id;
    admissions at or after len(output_ids) are left out (as stats.drafter_only_positions of dspark_generate).
    A row without 'admissions' (for example mode free) gives no positions.
    """
    n_out = len(row['output_ids'])
    pos = sorted(r['start'] + 1 + a['t'] - n_prompt for r in row.get('admissions') or () for a in r['admissions'])
    if pos and (pos[0] < 1 or len(set(pos)) != len(pos)):
        raise ValueError(f"bad drafter-only positions in row {row.get('prompt_id')}: min {pos[0]}, "
                         f"{len(pos) - len(set(pos))} repeated")
    return [p for p in pos if p < n_out]


def update_queue(queue, new_ids, rng):
    """Shuffle the new ids of one poll with the seeded RNG and put them at the end of the queue."""
    new_ids = list(new_ids)
    rng.shuffle(new_ids)
    queue.extend(new_ids)
    return queue


def chain_ended(chain_log, after=CHAIN_AFTER):
    """True when the chain log has a 'chain end' line that sorts after `after` (as pull-praj-pinned.sh does)."""
    path = Path(chain_log)
    if not path.is_file():
        return False
    return any('chain end' in line and line > after for line in path.read_text(errors='replace').splitlines())


def pull_stopped(pull_log):
    """True when the copy loop wrote its last line ('... last pull done, watcher stops')."""
    if not pull_log:
        return False
    path = Path(pull_log)
    return path.is_file() and 'watcher stops' in path.read_text(errors='replace')


def collect_ended(chain_is_done, pull_is_done, first_seen, now, settle_seconds):
    """The collect has ended and the last copy to friday is done (or the settle time passed)."""
    if not chain_is_done:
        return False
    return pull_is_done or (first_seen is not None and now - first_seen >= settle_seconds)


def epoch1_over(ended_before_read, new_rows, rows_read, expected_rows):
    """Epoch 1 ends when the collect had ended before a read that found no new rows, or all expected rows came."""
    return (ended_before_read and new_rows == 0) or rows_read >= expected_rows


# ---------------------------------------------------------------- the row stream

class Stream:
    """Reads the shards, keeps the queue of epoch 1, and gives groups of `accum` prompt ids."""

    def __init__(self, shard_glob, prompts, max_context=3072, drop_cut=False, expected_rows=40000, epochs=2,
                 accum=8, chain_log=None, chain_after=CHAIN_AFTER, pull_log=None, settle_seconds=1800,
                 poll_seconds=60, eval_size=64, seed=SEED, log=log, clock=time.time, drop_loops=False,
                 track_positions=False):
        self.shard_glob, self.prompts = shard_glob, prompts
        self.max_context, self.drop_cut, self.expected_rows = max_context, drop_cut, expected_rows
        self.drop_loops, self.track_positions = drop_loops, track_positions
        self.positions = {}     # prompt_id -> drafter-only output indices (int32), only with track_positions
        self.epochs, self.accum = epochs, accum
        self.chain_log, self.chain_after, self.pull_log = chain_log, chain_after, pull_log
        self.settle_seconds, self.poll_seconds, self.eval_size = settle_seconds, poll_seconds, eval_size
        self.log, self.clock = log, clock
        self.rng = random.Random(seed)
        # Saved in the checkpoint:
        self.used, self.queue, self.order, self.eval_ids = [], [], [], []
        self.epoch, self.epoch1_done, self.cut_rows_used = 1, False, 0
        # Built again by reading the shards:
        self.rows = {}          # prompt_id -> (input_ids, output_ids, completed) for train and eval rows
        self.offsets = {}
        self.seen = set()       # every train-partition prompt_id read by this process
        self.seen_dev = set()   # every other prompt_id read by this process
        self.taken = set()      # used + queue
        self.stats = Counter()
        self.chain_first_seen = None
        self.last_poll = None

    def paths(self):
        return sorted(glob.glob(self.shard_glob))

    def ended(self):
        if not self.chain_log:
            return False
        done = chain_ended(self.chain_log, self.chain_after)
        now = self.clock()
        if done and self.chain_first_seen is None:
            self.chain_first_seen = now
        return collect_ended(done, pull_stopped(self.pull_log), self.chain_first_seen, now, self.settle_seconds)

    def poll(self):
        """Read the new rows of all shards. Returns the number of new train-partition rows."""
        ended = self.ended()  # test before the read: the read then sees the last copy
        new_train, new_read = [], 0
        for path in self.paths():
            raw, self.offsets[path], bad = read_new_lines(path, self.offsets.get(path, 0))
            self.stats['bad_lines'] += bad
            for r in raw:
                pid = r.get('prompt_id')
                if r.get('partition') != 'train':
                    if pid not in self.seen_dev:
                        self.seen_dev.add(pid)
                        self.stats['dev'] += 1
                    continue
                if pid in self.seen:
                    continue
                self.seen.add(pid)
                new_read += 1
                self.stats['rows_read'] += 1
                kind = classify(r, self.prompts, self.max_context, self.drop_cut, self.drop_loops)
                self.stats[kind] += 1
                if kind == 'holdout':
                    if len(self.eval_ids) < self.eval_size and pid not in self.eval_ids and \
                            fits(r, len(self.prompts[pid]), self.max_context, self.drop_cut, self.drop_loops) is None:
                        self.eval_ids.append(pid)
                    if pid in self.eval_ids:
                        self.rows[pid] = self._row(r)
                    continue
                if kind != 'train':
                    continue
                self.rows[pid] = self._row(r)
                self.stats['response_tokens'] += len(r['output_ids'])
                if self.track_positions:
                    self.stats['drafter_tokens'] += len(self.positions[pid])
                self.stats['cut_kept'] += not r['completed']
                if pid in self.taken:
                    continue
                if self.epoch1_done:
                    self.stats['late'] += 1
                    continue
                new_train.append(pid)
        update_queue(self.queue, new_train, self.rng)
        self.taken.update(new_train)
        if not self.epoch1_done and epoch1_over(ended, new_read, self.stats['rows_read'], self.expected_rows):
            self.epoch1_done = True
            self.log(f'epoch 1 data complete: {self.stats["rows_read"]} train rows read '
                     f'(collect ended: {ended}), {len(self.queue)} rows left in the queue')
        self.last_poll = self.clock()
        return new_read

    def _row(self, r):
        inp = self.prompts[r['prompt_id']]
        if self.track_positions:
            self.positions[r['prompt_id']] = np.asarray(drafter_only_positions(r, len(inp)), dtype=np.int32)
        return (inp, np.asarray(r['output_ids'], dtype=np.int32), bool(r['completed']))

    def available(self):
        return len(self.used) + len(self.queue)

    def next_group(self, sleep, should_stop):
        """Return (prompt ids, seconds waited). An empty list means the last epoch ended; None means stop.

        sleep(seconds) waits and returns the seconds it waited; should_stop() is True after SIGTERM.
        """
        waited = 0.0
        if not self.epoch1_done and (self.last_poll is None or self.clock() - self.last_poll >= self.poll_seconds):
            self.poll()
        if not self.epoch1_done and len(self.queue) < self.accum:
            self.log(f'waiting for rows: queue {len(self.queue)} < {self.accum}, {self.stats["rows_read"]} train '
                     f'rows read, {len(self.used)} used')
        while not self.epoch1_done and len(self.queue) < self.accum:
            if should_stop():
                return None, waited
            waited += sleep(self.poll_seconds)
            if should_stop():
                return None, waited
            if self.poll():
                self.log(f'poll: {self.stats["rows_read"]} train rows read, queue {len(self.queue)}, '
                         f'waited {waited:.0f} s')
        group = []
        while len(group) < self.accum:
            if self.queue:
                pid = self.queue.pop(0)
                self.used.append(pid)
                self.cut_rows_used += not self.rows[pid][2]
                group.append(pid)
            elif not self.epoch1_done:
                break
            elif self.order:
                group.append(self.order.pop())
            elif self.epoch < self.epochs and self.used:
                self.epoch += 1
                self.order = list(self.used)
                self.rng.shuffle(self.order)
                self.log(f'epoch {self.epoch} starts: {len(self.order)} rows')
            else:
                break
        return group, waited

    def state_dict(self):
        return dict(used=list(self.used), queue=list(self.queue), order=list(self.order),
                    eval_ids=list(self.eval_ids), epoch=self.epoch, epoch1_done=self.epoch1_done,
                    cut_rows_used=self.cut_rows_used, rng=self.rng.getstate())

    def load_state_dict(self, s):
        self.used, self.queue, self.order = list(s['used']), list(s['queue']), list(s['order'])
        self.eval_ids = list(s['eval_ids'])
        self.epoch, self.epoch1_done, self.cut_rows_used = s['epoch'], s['epoch1_done'], s['cut_rows_used']
        self.rng.setstate(s['rng'])
        self.taken = set(self.used) | set(self.queue)

    def check_rows(self):
        """After a resume: every used, queued and eval row must be in the shards again."""
        missing = [p for p in list(self.taken) + self.eval_ids if p not in self.rows]
        if missing:
            raise SystemExit(f'{len(missing)} rows of the checkpoint are not in the shards, for example {missing[:3]}')


def interruptible_sleep(flag):
    def sleep(seconds):
        start = time.time()
        while time.time() - start < seconds and not flag['stop']:
            time.sleep(min(1.0, seconds - (time.time() - start)))
        return time.time() - start
    return sleep


# ---------------------------------------------------------------- GPU parts

def ids_tensor(row):
    import torch
    inp, out, _ = row
    return torch.from_numpy(np.concatenate([inp, out]).astype(np.int64))[None].cuda()


def weighted_sft_loss_chunked(model, ids, n_prompt, positions, weight, chunk=128):
    """levers_train.sft_loss_chunked with token weights: weight `weight` at the response indices `positions`, else 1.

    Returns (weighted CE sum: a tensor with grad, weight sum: float, plain CE sum: a detached tensor, argmax matches:
    int). A chunk without a weighted token (all chunks when weight == 1) uses the same piece and the same
    reduction='sum' call as sft_loss_chunked, so weight 1 gives its numbers bit for bit:
    weighted sum / weight sum == sft_loss_chunked(...)[0] with the same autograd graph.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    import levers
    base = levers.base_of(model)
    hidden = base.model(ids, use_cache=False).last_hidden_state[0, n_prompt - 1:-1]
    labels = ids[0, n_prompt:]
    head = base.lm_head
    n = labels.numel()
    pos = np.asarray(positions if positions is not None else (), dtype=np.int64)
    if pos.size and (pos.min() < 0 or pos.max() >= n or np.unique(pos).size != pos.size):
        raise ValueError(f'positions out of range or repeated (n {n}, min {pos.min()}, max {pos.max()})')
    weighted = float(weight) != 1.0 and pos.size > 0
    w = None
    if weighted:
        w = torch.ones(n, dtype=torch.float32, device=labels.device)
        w[torch.from_numpy(pos).to(labels.device)] = float(weight)

    def piece(h, l):
        logits = head(h).float()
        return F.cross_entropy(logits, l, reduction='sum'), logits.argmax(-1).eq(l).sum()

    def wpiece(h, l, wc):
        logits = head(h).float()
        ce = F.cross_entropy(logits, l, reduction='none')
        return (ce * wc).sum(), ce.sum().detach(), logits.argmax(-1).eq(l).sum()

    total = hidden.new_zeros((), dtype=torch.float32)
    plain = hidden.new_zeros((), dtype=torch.float32)
    matches = 0
    for s in range(0, hidden.shape[0], chunk):
        if weighted and bool(((pos >= s) & (pos < s + chunk)).any()):
            loss_c, plain_c, match_c = checkpoint(wpiece, hidden[s:s + chunk], labels[s:s + chunk], w[s:s + chunk],
                                                  use_reentrant=False)
        else:
            loss_c, match_c = checkpoint(piece, hidden[s:s + chunk], labels[s:s + chunk], use_reentrant=False)
            plain_c = loss_c.detach()
        total = total + loss_c
        plain = plain + plain_c
        matches += int(match_c)
    wsum = float(n) + (float(weight) - 1.0) * pos.size if weighted else float(n)
    return total, wsum, plain, matches


def row_weight_sum(n, k, weight):
    """Weight sum of one row: n response tokens, k of them drafter-only (the same formula as the loss function)."""
    return float(n) + (float(weight) - 1.0) * k if float(weight) != 1.0 and k > 0 else float(n)


def weighted_step(model, rows, positions, weight, to_ids):
    """Forward and backward of one optimizer step with the weighted loss (gradients accumulate in the model).

    Loss = sum over the rows of sum_i w_i * CE_i, divided by the sum of all w_i of the group. Each row does
    backward((weighted sum / row weight sum) * (row weight sum / group weight sum)); with weight 1 this is the same
    expression as the plain path, (CE sum / n) * (n / n_tokens), thus the same gradients bit for bit.
    Returns (plain CE sum, argmax matches, log fields: drafter_tokens, weighted_loss).
    """
    wsums = [row_weight_sum(len(r[1]), len(q), weight) for r, q in zip(rows, positions)]
    w_total = sum(wsums)
    loss_sum = match = wloss = 0.0
    for r, q, ws in zip(rows, positions, wsums):
        ids = to_ids(r)
        total, wsum, plain, m = weighted_sft_loss_chunked(model, ids, len(r[0]), q, weight)
        if wsum != ws:
            raise RuntimeError(f'row weight sum {wsum} differs from {ws}')
        n = len(r[1])
        ((total / wsum) * (wsum / w_total)).backward()
        loss_sum += float(plain / n) * n
        match += (m / n) * n
        wloss += float(total.detach())
        del total, plain, ids
    extra = dict(drafter_tokens=int(sum(len(q) for q in positions)), weighted_loss=wloss / w_total,
                 weight_sum=w_total)
    return loss_sum, match, extra


def drafter_mask(n, positions, device):
    import torch
    m = torch.zeros(n, dtype=torch.bool, device=device)
    if positions is not None and len(positions):
        m[torch.as_tensor(np.asarray(positions, dtype=np.int64), device=device)] = True
    return m


def evaluate(model, rows, chunk=128, positions=None):
    """Response CE (nats/token), argmax match and KL(base || adapted) per response token, on the eval rows.

    With `positions` (one list of drafter-only output indices per row), also the argmax match of the adapted and the
    base model at the drafter-only positions and at the other positions.
    """
    import torch
    import levers
    base = levers.base_of(model)
    was_training = model.training
    model.eval()
    ce = kl = 0.0
    match = n = 0
    dm = dm_base = d_n = om = om_base = 0
    started = time.time()
    with torch.no_grad():
        for i, row in enumerate(rows):
            ids = ids_tensor(row)
            p = len(row[0])
            labels = ids[0, p:]
            hidden = base.model(ids, use_cache=False).last_hidden_state[0, p - 1:-1]
            with model.disable_adapter():
                ref_hidden = base.model(ids, use_cache=False).last_hidden_state[0, p - 1:-1]
            mask = drafter_mask(labels.numel(), positions[i], labels.device) if positions is not None else None
            for s in range(0, labels.numel(), chunk):
                lab = labels[s:s + chunk]
                logp = base.lm_head(hidden[s:s + chunk]).float().log_softmax(-1)
                ref = base.lm_head(ref_hidden[s:s + chunk]).float().log_softmax(-1)
                ce -= float(logp.gather(1, lab[:, None]).sum())
                match += int(logp.argmax(-1).eq(lab).sum())
                kl += float((ref.exp() * (ref - logp)).sum())
                if mask is not None:
                    mc = mask[s:s + chunk]
                    hit, hit_base = logp.argmax(-1).eq(lab), ref.argmax(-1).eq(lab)
                    dm += int(hit[mc].sum())
                    dm_base += int(hit_base[mc].sum())
                    d_n += int(mc.sum())
                    om += int(hit[~mc].sum())
                    om_base += int(hit_base[~mc].sum())
                del logp, ref
            n += labels.numel()
            del hidden, ref_hidden, ids
    if was_training:
        model.train()
    res = {'eval/ce': ce / max(n, 1), 'eval/token_match': match / max(n, 1), 'eval/kl': kl / max(n, 1),
           'eval/rows': len(rows), 'eval/tokens': n, 'eval/seconds': round(time.time() - started, 1)}
    if positions is not None:
        res.update({'eval/drafter_tokens': d_n, 'eval/match_drafter': dm / max(d_n, 1),
                    'eval/match_drafter_base': dm_base / max(d_n, 1), 'eval/match_other': om / max(n - d_n, 1),
                    'eval/match_other_base': om_base / max(n - d_n, 1)})
    return res


def find_checkpoint(out):
    for name in ('ckpt-latest', 'ckpt-latest.old'):
        if (out / name / 'state.pt').is_file():
            return out / name
    return None


def save_checkpoint(out, model, optimizer, state, summary):
    """Write ckpt-latest through a temporary folder and renames, so a crash leaves a complete checkpoint."""
    import torch
    tmp, final, old = out / 'ckpt-latest.tmp', out / 'ckpt-latest', out / 'ckpt-latest.old'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp))
    torch.save(optimizer.state_dict(), tmp / 'optimizer.pt')
    torch.save(state, tmp / 'state.pt')
    common.write_json(tmp / 'state.json', summary)
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)


def keep_adapter(out, model, step):
    target = out / f'ckpt-{step}'
    tmp = out / f'ckpt-{step}.tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(str(tmp))
    if target.exists():
        shutil.rmtree(target)
    tmp.rename(target)


def trim_log(path, step):
    """After a resume: keep only the log lines up to the checkpoint step."""
    if not path.is_file():
        return
    keep = [l for l in path.read_text().splitlines() if l.strip() and json.loads(l).get('step', 0) <= step]
    path.write_text(''.join(l + '\n' for l in keep))


def init_wandb(a, config, run_id, log_dir):
    import wandb
    run = wandb.init(project='target-drift', group=a.wandb_group, name=a.run_name, id=run_id, resume='allow',
                     config=config, dir=str(log_dir))
    wandb.define_metric('step')
    wandb.define_metric('*', step_metric='step')
    return run


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--shards', default=DEFAULT_SHARDS, help='glob of the rollout shards')
    p.add_argument('--prompts', default=DEFAULT_PROMPTS)
    p.add_argument('--chain-log', default=DEFAULT_CHAIN_LOG)
    p.add_argument('--chain-after', default=CHAIN_AFTER)
    p.add_argument('--pull-log', default=DEFAULT_PULL_LOG, help="copy-loop log; '' = do not use it")
    p.add_argument('--settle-seconds', type=int, default=1800,
                   help='after the chain end, wait this long for the last copy when the copy-loop log does not say it stopped')
    p.add_argument('--out', help='model output directory (under the models root)')
    p.add_argument('--log-dir')
    p.add_argument('--run-name', default='d5-target-sft-stream')
    p.add_argument('--preset', default='sld_narrow64_lora')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--accum', type=int, default=8, help='sequences per optimizer step')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--max-context', type=int, default=3072)
    p.add_argument('--expected-rows', type=int, default=40000, help='train rows the collect writes')
    p.add_argument('--poll-seconds', type=int, default=60)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--eval-rows', type=int, default=64)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--keep-every', type=int, default=2500)
    p.add_argument('--drop-cut', action='store_true', help='do not train rows with completed=False')
    p.add_argument('--drop-loops', action='store_true',
                   help='do not train (or evaluate) rows whose last 512 tokens have a distinct 32-gram ratio < 0.5')
    p.add_argument('--drafter-weight', type=float,
                   help='loss weight of the drafter-only tokens (others 1); not given = the old plain loss path')
    p.add_argument('--wandb-group', default='d5-target-sft')
    p.add_argument('--max-steps', type=int, help='stop after this many optimizer steps (smoke tests)')
    p.add_argument('--no-save', action='store_true', help='smoke tests: write no checkpoint and no model')
    p.add_argument('--dry-run', action='store_true', help='read the data, print the counts, do not load the model')
    a = p.parse_args(argv)
    if not a.dry_run and (not a.out or not a.log_dir):
        p.error('--out and --log-dir are necessary (not for --dry-run)')
    if a.drafter_weight is not None and not (math.isfinite(a.drafter_weight) and a.drafter_weight > 0):
        p.error('--drafter-weight must be a positive number')
    return a


def weighted(a):
    """True when the run uses the weighted-loss path (--drafter-weight given, also 1.0)."""
    return a.drafter_weight is not None


def make_stream(a, prompts):
    return Stream(a.shards, prompts, max_context=a.max_context, drop_cut=a.drop_cut, expected_rows=a.expected_rows,
                  epochs=a.epochs, accum=a.accum, chain_log=a.chain_log, chain_after=a.chain_after,
                  pull_log=a.pull_log or None, settle_seconds=a.settle_seconds, poll_seconds=a.poll_seconds,
                  eval_size=a.eval_rows, drop_loops=a.drop_loops, track_positions=weighted(a))


def dry_run(a):
    prompts = load_prompts(a.prompts)
    stream = make_stream(a, prompts)
    stream.poll()
    s = stream.stats
    lengths = [len(stream.rows[p][0]) + len(stream.rows[p][1]) for p in stream.queue]
    counts = dict(shards=len(stream.paths()), prompts=len(prompts), train_rows_read=s['rows_read'],
                  dev_rows=s['dev'], bad_lines=s['bad_lines'], held_out=s['holdout'], eval_rows=len(stream.eval_ids),
                  trainable=len(stream.queue), cut_in_trainable=s['cut_kept'], dropped_over_context=s['context'],
                  dropped_cut=s['cut'], dropped_empty=s['empty'], missing_prompt=s['missing'],
                  response_tokens=s['response_tokens'], max_sequence=max(lengths, default=0),
                  mean_sequence=round(sum(lengths) / max(len(lengths), 1), 1),
                  chain_ended=chain_ended(a.chain_log, a.chain_after), pull_stopped=pull_stopped(a.pull_log),
                  epoch1_complete=stream.epoch1_done, expected_trainable=expected_trainable(a.expected_rows),
                  total_steps=total_steps(a.expected_rows, a.epochs, a.accum, a.max_steps))
    if a.drop_loops:
        counts['dropped_loop'] = s['loop']
    if weighted(a):
        counts.update(drafter_weight=a.drafter_weight, drafter_tokens=s['drafter_tokens'],
                      drafter_share=round(s['drafter_tokens'] / max(s['response_tokens'], 1), 5),
                      eval_drafter_tokens=int(sum(len(stream.positions.get(p, ())) for p in stream.eval_ids)))
    log('dry run: ' + json.dumps(counts))
    return 0


def main(argv=None):
    a = parse_args(argv)
    if a.dry_run:
        return dry_run(a)
    out, log_dir = Path(a.out), Path(a.log_dir)
    if (out / 'training-record.json').is_file():
        log(f'{out} is complete (training-record.json exists); nothing to do')
        return 0
    if not out.resolve().is_relative_to(common.MODELS.resolve()):
        raise SystemExit(f'model outputs must be under {common.MODELS}: {out}')

    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import levers_train as T
    import ov_t_train

    flag = {'stop': False}

    def on_signal(signum, _frame):
        log(f'signal {signum}: stop after this step and write ckpt-latest')
        flag['stop'] = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    total = total_steps(a.expected_rows, a.epochs, a.accum, a.max_steps)
    prompts = load_prompts(a.prompts)
    stream = make_stream(a, prompts)
    ckpt = find_checkpoint(out)
    resume = None
    if ckpt is not None:
        resume = torch.load(ckpt / 'state.pt', weights_only=False)
        stream.load_state_dict(resume['stream'])
        log(f'resume from {ckpt}: step {resume["step"]}, epoch {stream.epoch}, {len(stream.used)} rows used, '
            f'queue {len(stream.queue)}')
    stream.poll()
    if resume is not None:
        stream.check_rows()
    log(f'data: {json.dumps(dict(stream.stats))}; queue {len(stream.queue)}, eval rows {len(stream.eval_ids)}')
    log(f'total optimizer steps {total} (expected trainable rows {expected_trainable(a.expected_rows)}, '
        f'{a.epochs} epochs, accum {a.accum}), lr {a.lr}')

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    target, _tok = common.load_target()
    model, params, names, lora_cfg = ov_t_train.make_lora(target, a.preset)
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    n_params = sum(q.numel() for q in params)
    step, elapsed_before, wait_total = 0, 0.0, 0.0
    first_losses, last_losses = [], []
    run_id = None
    id_file = out / 'wandb-run-id.txt'
    if resume is not None:
        result = set_peft_model_state_dict(model, load_file(str(ckpt / 'adapter_model.safetensors')))
        bad = [k for k in getattr(result, 'unexpected_keys', []) if 'lora_' in k]
        if bad:
            raise SystemExit(f'adapter keys do not match: {bad[:3]}')
        optimizer.load_state_dict(torch.load(ckpt / 'optimizer.pt', weights_only=False))
        step, elapsed_before, wait_total = resume['step'], resume['elapsed'], resume['wait_total']
        first_losses, last_losses = resume['first_losses'], resume['last_losses']
        run_id = resume['wandb_id']
        random.setstate(resume['python_rng'])
        torch.set_rng_state(resume['torch_rng'])
        torch.cuda.set_rng_state(resume['cuda_rng'])
    elif id_file.is_file():
        run_id = id_file.read_text().strip()
    run_id = run_id or uuid.uuid4().hex[:12]
    if not a.no_save:
        out.mkdir(parents=True, exist_ok=True)
        id_file.write_text(run_id + '\n')
    log(f'trainable parameters {n_params:,} in {len(names)} tensors | allocated '
        f'{torch.cuda.memory_allocated() / 2**30:.1f} GiB')

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'training-log.jsonl'
    if resume is not None:
        trim_log(log_path, step)
    logf = log_path.open('a' if resume is not None else 'w')
    config = dict(vars(a), total_steps=total, expected_trainable=expected_trainable(a.expected_rows), seed=SEED,
                  lora=lora_cfg, trainable_parameters=n_params, models_root=str(common.MODELS),
                  data_root=str(common.DATA), base=common.model_source('Qwen3-4B'), host=socket.gethostname(),
                  objective='plain token CE on response tokens, token mean per optimizer step')
    if weighted(a):
        config['objective'] = (f'token CE on response tokens, drafter-only tokens weight {a.drafter_weight:g}, others '
                               f'1; weighted token mean per optimizer step (weighted_sft_loss_chunked)')
    wb = init_wandb(a, config, run_id, log_dir)
    log(f'wandb run {wb.name} id {run_id}: {getattr(wb, "url", None)}')

    def write(rec):
        logf.write(json.dumps(rec) + '\n')
        logf.flush()
        wb.log({k: v for k, v in rec.items() if isinstance(v, (int, float))})

    def run_eval():
        rows = [stream.rows[p] for p in stream.eval_ids]
        if not rows:
            return
        if weighted(a):
            res = dict(evaluate(model, rows, positions=[stream.positions[p] for p in stream.eval_ids]), step=step,
                       kind='eval', time=stamp())
        else:
            res = dict(evaluate(model, rows), step=step, kind='eval', time=stamp())
        write(res)
        log('eval ' + json.dumps(res))
        return res

    def save(final_reason=''):
        state = dict(step=step, stream=stream.state_dict(), elapsed=elapsed_before + time.time() - started,
                     wait_total=wait_total, first_losses=first_losses, last_losses=last_losses, wandb_id=run_id,
                     python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(), args=vars(a), total=total)
        summary = dict(step=step, epoch=stream.epoch, rows_used=len(stream.used), queue=len(stream.queue),
                       eval_rows=len(stream.eval_ids), wandb_id=run_id, saved=stamp(), reason=final_reason)
        save_checkpoint(out, model, optimizer, state, summary)
        log(f'saved ckpt-latest at step {step} {final_reason}')

    model.train()
    started = time.time()
    sleep = interruptible_sleep(flag)
    last_eval = None
    if resume is None and len(stream.eval_ids) >= 8:
        last_eval = run_eval()
    while step < total and not flag['stop']:
        group, waited = stream.next_group(sleep, lambda: flag['stop'])
        if group is None or not group:
            break
        wait_total += waited
        step += 1
        lr = T.lr_at(step - 1, total, a.lr, a.warmup)
        for g in optimizer.param_groups:
            g['lr'] = lr
        rows = [stream.rows[p] for p in group]
        n_tokens = sum(len(r[1]) for r in rows)
        loss_sum = match = 0.0
        extra = {}
        if not weighted(a):
            for r in rows:
                ids = ids_tensor(r)
                mean, rate = T.sft_loss_chunked(model, ids, len(r[0]))
                n = len(r[1])
                (mean * (n / n_tokens)).backward()
                loss_sum += float(mean.detach()) * n
                match += rate * n
                del mean, ids
        else:
            loss_sum, match, extra = weighted_step(model, rows, [stream.positions[p] for p in group],
                                                   a.drafter_weight, ids_tensor)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(norm):
            raise RuntimeError(f'non-finite gradient norm at step {step}')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_sum / n_tokens
        rec = dict(step=step, kind='train', epoch=stream.epoch, lr=lr, loss=loss, token_match=match / n_tokens,
                   grad_norm=norm, tokens=n_tokens, rows=len(group), cut_in_step=sum(not r[2] for r in rows),
                   rows_used=len(stream.used), rows_available=stream.available(), queue=len(stream.queue),
                   rows_read=stream.stats['rows_read'], cut_rows_used=stream.cut_rows_used,
                   eval_rows=len(stream.eval_ids), wait_seconds=round(waited, 1), wait_total=round(wait_total, 1),
                   peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   elapsed=round(elapsed_before + time.time() - started, 1), time=stamp())
        rec.update(extra)
        write(rec)
        if step <= 20:
            first_losses.append(loss)
        else:
            last_losses = (last_losses + [loss])[-20:]
        if step == 1 or step % 20 == 0 or step == total:
            log(json.dumps(rec))
        if a.eval_every and step % a.eval_every == 0:
            last_eval = run_eval()
        if not a.no_save and a.save_every and step % a.save_every == 0:
            save()
        if not a.no_save and a.keep_every and step % a.keep_every == 0:
            keep_adapter(out, model, step)

    if flag['stop']:
        if not a.no_save:
            save('(stopped by signal)')
        wb.mark_preempting()
        wb.finish(exit_code=143)
        logf.close()
        log(f'stopped at step {step}; run again with the same command to continue')
        return 0

    if last_eval is None or last_eval['step'] != step:
        last_eval = run_eval()
    record = dict(mode='lora', preset=a.preset, lora=lora_cfg, data=dict(shards=a.shards, prompts=a.prompts),
                  rows_read=stream.stats['rows_read'], held_out=stream.stats['holdout'],
                  rows_used=len(stream.used), cut_rows_used=stream.cut_rows_used,
                  dropped_over_context=stream.stats['context'], dropped_cut=stream.stats['cut'],
                  drop_cut=a.drop_cut, epochs=a.epochs, epoch_reached=stream.epoch, accum=a.accum, lr=a.lr,
                  warmup=a.warmup, max_context=a.max_context, expected_rows=a.expected_rows,
                  schedule='linear warmup, cosine to 10 % (levers_train.lr_at)', total_steps=total,
                  optimizer_steps=step, trainable_parameters=n_params, frozen='all but LoRA', seed=SEED,
                  loss_first_20=sum(first_losses) / max(len(first_losses), 1),
                  loss_last_20=sum(last_losses) / len(last_losses) if last_losses else None,
                  final_eval=last_eval, eval_ids=stream.eval_ids, wait_seconds=round(wait_total),
                  seconds=round(elapsed_before + time.time() - started),
                  peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  base=common.model_source('Qwen3-4B'), wandb_id=run_id, finished=stamp())
    if a.drop_loops:
        record.update(drop_loops=True, dropped_loops=stream.stats['loop'])
    if weighted(a):
        record.update(drafter_weight=a.drafter_weight, objective=config['objective'],
                      drafter_tokens_read=stream.stats['drafter_tokens'],
                      response_tokens_read=stream.stats['response_tokens'])
    log('training done: ' + json.dumps({k: record[k] for k in ('optimizer_steps', 'rows_used', 'loss_first_20',
                                                                 'loss_last_20', 'seconds', 'peak_gib')}))
    wb.summary.update({f'final/{k}': v for k, v in record.items() if isinstance(v, (int, float))})
    wb.finish()
    logf.close()
    common.write_json(log_dir / 'training-record.json', record)
    if a.no_save:
        log('--no-save: model not written')
        return 0
    model.eval()
    model.save_pretrained(str(out))
    common.write_json(out / 'training-record.json', record)  # written last: marks the run complete
    log(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
