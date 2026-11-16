"""vd-v1 stage D4: wall-clock speed of delta-4-k1-m2-ledger against strict DFlash (one process, one exclusive GPU).
Stage D3 uses the same script with more arms (--arms; see below).

Arms (the models load once):
  ar           block size 1, official decoder. Control and speedup reference. Runs in passes 0..--ar-passes-1.
  strict       official DFlash decoder (block 16), no hook.
  hook-strict  admission.generate_with_admission with configs/vd-v1/strict.json. Its outputs must equal strict.
               The time difference to strict is the hook overhead.
  delta-4      admission.generate_with_admission with configs/vd-v1/delta-4-k1-m2-ledger.json.
  other names  (--arms, D3) admission.generate_with_admission with configs/vd-v1/<config>.json, where <config> is
               ARM_CONFIGS[name] or the name itself (omega-rank -> omega-rank-k1-m2-ledger, judge-A_v -> judge-A_v).
               When configs/vd-v1/<config>.spec.json exists, the hook gets that judge and
               token_class=admission.token_class_fn(tokenizer) (vd_v1_fullset.load_judges and make_hooks), and each
               record has "judge": the judge's own time in the call (calls, seconds; see admission.AdmissionHook).
The default --arms is strict hook-strict delta-4 (the D4 run). The run measures the hook as admission.py
implements it. It does not change or optimize the hook.

Prompts: the official 5 sets x 32 prompts. The selection is the one of the official _run_transformers loop
(random.seed(0), then _limit_dataset), the same as results/dflash-baseline-praj. The run checks the selected
rows against <set>-prompts.json and the first-turn input hashes of that run, and stops on a difference.
MT-Bench runs both turns with the official chat logic. Each DFlash arm's second turn reads that arm's own
first-turn answer (decoded with skip_special_tokens=True, as the official loop does). The ar arm reads the
strict answer of the same pass, because the official loop gives the DFlash answer to both decoders.

Schedule: --passes passes. Each pass visits the prompts in a seeded shuffled order (sets mixed). For each
prompt and turn the DFlash arms run back to back, then ar (in the passes where ar runs). With the 3 default
arms the order comes from two 3x3 Latin squares: prompt g uses square g % 2, row (g // 2 + pass) % 3. Over 3
passes every prompt puts each arm once in each position. Every 6 consecutive prompt ids use all 6 orders.
With N arms (latin_squares): N even, one Williams square (each arm once in each position and each ordered
pair of arms adjacent once); prompt g uses row (g + pass * step) % N, step = max(1, N // passes). N odd (not
3), the cyclic square and its mirror; prompt g uses square g % 2, row (g // 2 + pass * step) % N. For N = 6
and 3 passes: in each pass every 6 consecutive prompt ids put each arm once in each position, and each prompt
puts each arm in 3 different positions over the 3 passes. <output-dir>/schedule.json keeps the schedule.

Timing per call: torch.cuda.synchronize(), time.perf_counter(), the decoder call, synchronize,
perf_counter. The hook reset, the record, the checks and the file write are outside this window. Each
record also keeps the decoder's own return_stats times (time_to_first_token, time_per_output_token).

Warm-up: on each start, before timing, every arm decodes 3 prompts that are not in the timed set: the
first cache line outside the 32-prompt selection of gsm8k, mbpp and mt-bench (first turn), with
--warmup-tokens new tokens (default: the cap). With --ar-passes 0 the ar arm has no warm-up. No record keeps
these outputs; events.jsonl keeps their token counts and times.

--exclusive: before the model load, wait until --gate-polls consecutive polls (--gate-seconds apart) show
no GPU compute process, GPU utilization <= --max-util % and a 1-minute load average <= --max-load. Give
up with exit code 3 after --gate-hours. --gate-only runs only this gate and exits 0 when it opens.

Watcher: a thread samples nvidia-smi and the load average every --watch-seconds and appends each sample
to events.jsonl. A sample with a GPU compute process that is not this process, or with a load above
--max-load, taints the time from the previous sample to the next sample. A call that overlaps a tainted
window is contaminated. The record flag uses the samples known when the run writes the record;
vd_v1_speed_report.py computes the flag again from events.jsonl (that result is the authority).

Output (<output-dir>): records.jsonl (one line per timed call; append-only; flushed), manifest.json (written
once with a hard link; a different manifest stops the run), schedule.json, events.jsonl, summary.json. A
restart skips the calls in records.jsonl (key: arm, pass, set, index, turn), drops a truncated last line
and keeps the schedule.

Exit codes: 0 done, 2 prompt selection differs from the reference, 3 exclusive gate did not open,
4 --require-identity and a hook-strict output differs from strict.
"""
import common
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys
import threading
import time

import vd_v1_fullset as F  # adds the vendored decoder to sys.path, sets the offline flags, imports torch
import admission as ADM
import torch

log = F.log
IST = F.IST

SETS = ('gsm8k', 'math500', 'humaneval', 'mbpp', 'mt-bench')
SAMPLES = 32
BLOCK_SIZE = F.BLOCK_SIZE
DFLASH_ARMS = ('strict', 'hook-strict', 'delta-4')  # the default --arms (D4)
ARMS = ('ar',) + DFLASH_ARMS
# configs/vd-v1/<name>.json of an arm; an arm that is not here uses its own name (judge-A_v, judge-B_v).
ARM_CONFIGS = {'hook-strict': 'strict', 'delta-4': 'delta-4-k1-m2-ledger', 'omega-rank': 'omega-rank-k1-m2-ledger'}
D3_ARMS = ('strict', 'hook-strict', 'delta-4', 'judge-A_v', 'judge-B_v', 'omega-rank')
AR_HISTORY_ARM = 'strict'
IDENTITY_PAIR = ('strict', 'hook-strict')
FULLSET_ARMS = {'strict': 'strict', 'delta-4': 'delta-4-k1-m2-ledger'}
WARMUP_SETS = ('gsm8k', 'mbpp', 'mt-bench')
LATIN = (((0, 1, 2), (1, 2, 0), (2, 0, 1)), ((0, 2, 1), (2, 1, 0), (1, 0, 2)))
OUTPUT_DIR = 'results/vd-v1-speed'
REFERENCE_DIR = 'results/dflash-baseline-praj'
D4_REFERENCE_DIR = 'results/dflash-vd-v1-delta-4-k1-m2-ledger'
FULLSET_DIR = 'results/vd-v1-fullset'
D3_FULLSET_DIR = 'results/vd-v1-d3-fullset'
# Earlier praj rates (official evaluator, 32 prompts per set, cap 512) for the dry-run cost estimate.
RATE_AR, RATE_STRICT, D4_ROUND_GAIN = 92.0, 410.0, 1.128
JUDGE_SHARE = 0.02  # planning value for a judge arm: delta-4 rate x (1 - this); gate 5 allows at most 2 %
EXIT_REFERENCE, EXIT_GATE, EXIT_IDENTITY = 2, 3, 4
GPU_QUERY = ('uuid', 'utilization.gpu', 'memory.used', 'memory.total', 'clocks.sm', 'clocks.max.sm',
             'temperature.gpu', 'power.draw')
APP_QUERY = ('gpu_uuid', 'pid', 'process_name', 'used_memory')


def stamps(t=None):
    now = dt.datetime.fromtimestamp(time.time() if t is None else t, dt.timezone.utc)
    return dict(utc=now.strftime('%Y-%m-%d %H:%M:%S UTC'), ist=now.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))


class EventLog:
    """Append-only JSONL event file; each line has kind, unix time t, and UTC and IST strings."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def write(self, kind, **fields):
        t = fields.pop('t', None)
        t = time.time() if t is None else t
        rec = dict(kind=kind, t=t, **stamps(t), **fields)
        line = json.dumps(rec, default=str, allow_nan=False, separators=(',', ':')) + '\n'
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, 'a') as f:
                f.write(line)
        return rec


# ---------------------------------------------------------------------------
# nvidia-smi, load average, gate and watcher
# ---------------------------------------------------------------------------

def run_nvsmi(args, timeout=30):
    out = subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f'nvidia-smi exit {out.returncode}: {(out.stderr or out.stdout).strip()[:200]}')
    return out.stdout


def _num(text):
    try:
        return float(text.strip())
    except ValueError:  # [N/A], [Not Supported]
        return None


def parse_gpus(text):
    gpus = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = [c.strip() for c in line.split(',')]
        if len(cells) != len(GPU_QUERY):
            raise ValueError(f'unexpected nvidia-smi GPU line: {line!r}')
        uuid, util, used, total, sm, sm_max, temp, power = cells
        gpus.append(dict(uuid=uuid, util=_num(util), mem_used_mib=_num(used), mem_total_mib=_num(total),
                         sm_clock_mhz=_num(sm), sm_clock_max_mhz=_num(sm_max), temp_c=_num(temp), power_w=_num(power)))
    if not gpus:
        raise ValueError('nvidia-smi listed no GPU')
    return gpus


def parse_apps(text):
    apps = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith('no running'):
            continue
        cells = [c.strip() for c in line.split(',')]
        if len(cells) < 4:
            raise ValueError(f'unexpected nvidia-smi process line: {line!r}')
        pid = int(cells[1]) if cells[1].isdigit() else None
        apps.append(dict(gpu_uuid=cells[0], pid=pid, name=','.join(cells[2:-1]), used_mib=_num(cells[-1])))
    return apps


def gpu_snapshot(run=run_nvsmi, visible=None):
    """One reading of the GPU this process uses: utilization, memory, SM clock, temperature, power, compute processes.

    Inside a Slurm step nvidia-smi sees only the allocated GPU. When it sees more than one, the GPU named
    by a UUID in CUDA_VISIBLE_DEVICES is used, else the first one (gpu_count tells).
    """
    gpus = parse_gpus(run(['--query-gpu=' + ','.join(GPU_QUERY), '--format=csv,noheader,nounits']))
    apps = parse_apps(run(['--query-compute-apps=' + ','.join(APP_QUERY), '--format=csv,noheader,nounits']))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '') if visible is None else visible
    first = visible.split(',')[0].strip()
    gpu = next((g for g in gpus if first.startswith('GPU-') and g['uuid'] == first), gpus[0])
    procs = [p for p in apps if p['gpu_uuid'] == gpu['uuid']]
    stale = [p for p in procs if is_ignored_stale(p)]
    return dict(gpu, gpu_count=len(gpus), processes=[p for p in procs if p not in stale],
                ignored=[describe_process(p) for p in stale])


def is_ignored_stale(p, env=None):
    """True for a stale GPU context that the user allowed us to ignore (2026-11-13, 3090 pid 3331875).

    Only when ALL hold: the pid is in SPEED_IGNORE_STALE_PIDS (comma list), nvidia-smi gives no process name
    ('[Not Found]': the process does not exist), and it holds <= SPEED_IGNORE_MAX_MIB (default 1024) MiB.
    If its memory grows or it gets a name, it counts as a foreign process again.
    """
    env = os.environ if env is None else env
    pids = {int(x) for x in env.get('SPEED_IGNORE_STALE_PIDS', '').split(',') if x.strip().isdigit()}
    limit = float(env.get('SPEED_IGNORE_MAX_MIB', '1024'))
    return (p['pid'] in pids and p['name'].strip() == '[Not Found]'
            and p['used_mib'] is not None and p['used_mib'] <= limit)


def own_pids():
    """PIDs of this process in every PID namespace it belongs to (nvidia-smi can report any of them)."""
    pids = {os.getpid()}
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('NSpid:'):
                    pids |= {int(x) for x in line.split()[1:]}
    except OSError:
        pass
    return pids


def load1():
    return os.getloadavg()[0]


def describe_process(p):
    return f"pid {p['pid']} {p['name']} {p['used_mib']:g} MiB" if p['used_mib'] is not None else f"pid {p['pid']} {p['name']}"


def gate_reasons(snapshot, load, max_load, max_util):
    """Why the GPU and host are not quiet now (empty list = quiet)."""
    reasons = []
    if snapshot['processes']:
        reasons.append('GPU compute process: ' + '; '.join(describe_process(p) for p in snapshot['processes']))
    if snapshot['util'] is None or snapshot['util'] > max_util:
        reasons.append(f"GPU utilization {snapshot['util']} % > {max_util:g} %")
    if load > max_load:
        reasons.append(f'load average {load:.2f} > {max_load:g}')
    return reasons


def wait_for_gate(snapshot_fn, load_fn, *, max_load, max_util, polls, period, hours, sleep=time.sleep,
                  clock=time.time, log=log, write=None, max_errors=5):
    """Return True after `polls` consecutive quiet polls, False at the deadline or after max_errors failed readings."""
    deadline = clock() + hours * 3600
    streak = errors = n = 0
    while True:
        n += 1
        snap = None
        try:
            snap = snapshot_fn()
            load = load_fn()
            errors = 0
            reasons = gate_reasons(snap, load, max_load, max_util)
        except Exception as e:  # nvidia-smi failed: this poll is not quiet
            errors += 1
            load = None
            reasons = [f'reading failed: {type(e).__name__}: {e}']
        streak = 0 if reasons else streak + 1
        detail = (f"util {snap['util']} % | SM {snap['sm_clock_mhz']} MHz | {len(snap['processes'])} compute processes"
                  if snap else 'no GPU reading')
        state = 'quiet' if not reasons else 'busy: ' + ' | '.join(reasons)
        log(f'gate poll {n}: {state} | {detail} | load {load if load is None else round(load, 2)} '
            f'| quiet streak {streak}/{polls}')
        if write:
            write('gate-poll', poll=n, quiet=not reasons, reasons=reasons, streak=streak, load1=load,
                  snapshot=snap)
        if streak >= polls:
            log(f'gate open after {n} polls')
            if write:
                write('gate-open', polls=n)
            return True
        if errors >= max_errors:
            log(f'gate: {errors} failed readings in a row; give up (run inside an srun step of job 703)')
            if write:
                write('gate-failed', reason='readings failed', polls=n)
            return False
        if clock() + period > deadline:
            log(f'gate: no quiet window within {hours:g} h; give up')
            if write:
                write('gate-failed', reason='deadline', polls=n)
            return False
        sleep(period)


def taint_windows(samples, period):
    """Each bad sample taints the time from the previous sample to the next sample (one period if none)."""
    samples = sorted(samples, key=lambda s: s['t'])
    out = []
    for i, s in enumerate(samples):
        if s.get('bad'):
            lo = samples[i - 1]['t'] if i > 0 else s['t'] - period
            hi = samples[i + 1]['t'] if i + 1 < len(samples) else s['t'] + period
            out.append((lo, hi, tuple(s['bad'])))
    return out


def overlap_reasons(t0, t1, windows):
    """Reasons of the tainted windows that overlap the call [t0, t1]."""
    return sorted({r for lo, hi, reasons in windows if lo < t1 and hi > t0 for r in reasons})


class Watcher:
    """Samples the GPU and the host load in a thread; tells which calls overlap a foreign tenant or a high load."""

    def __init__(self, snapshot_fn, load_fn, own, max_load, period, write=None, clock=time.time, log=log):
        self.snapshot_fn, self.load_fn, self.own = snapshot_fn, load_fn, set(own)
        self.max_load, self.period, self.write, self.clock, self.log = max_load, period, write, clock, log
        self.samples = []
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.errors = 0
        self.bad_now = False

    def sample_once(self):
        s = dict(t=self.clock())
        foreign = []
        try:
            snap = self.snapshot_fn()
            foreign = [p for p in snap['processes'] if p['pid'] not in self.own]
            s.update(ok=True, foreign=[describe_process(p) for p in foreign],
                     own_seen=any(p['pid'] in self.own for p in snap['processes']),
                     processes=len(snap['processes']), ignored=snap.get('ignored', []), util=snap['util'], sm_clock_mhz=snap['sm_clock_mhz'],
                     temp_c=snap['temp_c'], power_w=snap['power_w'], mem_used_mib=snap['mem_used_mib'])
        except Exception as e:
            self.errors += 1
            s.update(ok=False, error=f'{type(e).__name__}: {e}'[:300])
        try:
            s['load1'] = float(self.load_fn())
        except Exception:
            s['load1'] = None
        bad = []
        if foreign:
            bad.append('foreign-gpu-process')
        if s['load1'] is not None and s['load1'] > self.max_load:
            bad.append('high-load')
        s['bad'] = bad
        with self.lock:
            self.samples.append(s)
        if self.write:
            self.write('sample', **s)
        if bad and not self.bad_now:
            self.log(f"watcher: {', '.join(bad)} | {'; '.join(s.get('foreign', []))} | load {s['load1']}")
        elif self.bad_now and not bad:
            self.log('watcher: quiet again')
        self.bad_now = bool(bad)
        return s

    def _loop(self):
        while not self.stop_event.wait(self.period):
            self.sample_once()

    def start(self):
        self.sample_once()
        self.thread = threading.Thread(target=self._loop, name='vd-speed-watcher', daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=120)
        self.sample_once()  # closes the window of the last sample

    def snapshot_samples(self):
        with self.lock:
            return list(self.samples)

    def reasons(self, t0, t1):
        return overlap_reasons(t0, t1, taint_windows(self.snapshot_samples(), self.period))

    def summary(self, t0, t1):
        """SM clock, temperature, power and load of the samples taken during [t0, t1], and the last one before."""
        samples = self.snapshot_samples()
        inside = [s for s in samples if t0 <= s['t'] <= t1 and s.get('ok')]
        before = [s for s in samples if s['t'] < t0 and s.get('ok')]

        def values(key):
            return [s[key] for s in inside if s.get(key) is not None]
        out = dict(samples=len(inside))
        for key, name, fns in (('sm_clock_mhz', 'sm_clock', (min, max)), ('temp_c', 'temp', (max,)),
                               ('power_w', 'power', (max,)), ('load1', 'load1', (max,))):
            v = values(key)
            for fn in fns:
                out[f'{name}_{fn.__name__}'] = fn(v) if v else None
        if before:
            b = before[-1]
            out['before'] = dict(age_seconds=round(t0 - b['t'], 3), sm_clock_mhz=b.get('sm_clock_mhz'),
                                 temp_c=b.get('temp_c'), load1=b.get('load1'))
        return out


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def load_rows(name):
    """All rows of the DFlash cache file of one set (multi-turn allowed) and the set's identity."""
    B = F.official()
    B.CACHE_DIR = common.DATA / 'dflash-cache'
    path = B.CACHE_DIR / f'{name}.jsonl'
    revision = json.loads((common.DATA / 'dataset-manifest.json').read_text())[name]['revision']
    sidecar = B.CACHE_DIR / f'{name}.revision'
    # Do not download here: run_dflash_baseline.py builds the cache for the pinned revision.
    if not path.is_file():
        raise FileNotFoundError(f'DFlash cache missing: {path}')
    if not sidecar.is_file() or sidecar.read_text().strip() != revision:
        raise RuntimeError(f'DFlash cache {path} is not for the pinned revision {revision}')
    rows = B.load_and_process_dataset(name)
    return rows, dict(revision=revision, cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), lines=len(rows))


def select_rows(rows, samples=SAMPLES, limit_fn=None):
    """(cache line, row) of the official selection: random.seed(0) as _run_transformers does, then _limit_dataset."""
    limit_fn = limit_fn or F.official()._limit_dataset
    state = random.getstate()
    try:
        random.seed(0)
        chosen = limit_fn(list(rows), samples)
    finally:
        random.setstate(state)
    line_of = {id(r): i for i, r in enumerate(rows)}
    return [(line_of[id(r)], r) for r in chosen]


def encode_turns(tokenizer, turns, answers):
    """Input ids for the last of `turns`, with `answers` as the assistant turns before it (official chat template)."""
    B = F.official()
    messages = []
    for k, user in enumerate(turns):
        messages.append({'role': 'user', 'content': user})
        if k < len(turns) - 1:
            messages.append({'role': 'assistant', 'content': answers[k]})
    text = B._apply_chat_template(tokenizer, messages, False)
    return tokenizer.encode(text, return_tensors='pt')


def make_follow_up(tokenizer):
    """Turn-t input ids from the prompt's turns and the output ids of turns 1..t-1, as the official loop builds them."""
    def follow_up(prompt, answers, turn):
        texts = [tokenizer.decode(a, skip_special_tokens=True) for a in answers]
        return encode_turns(tokenizer, prompt['turns'][:turn], texts)
    return follow_up


def reference_turn_records(reference_dir, name):
    """DFlash records of an earlier run_dflash_baseline.py run, grouped per prompt (one list of turns each), or None."""
    if reference_dir is None:
        return None
    rp, rf = Path(reference_dir) / f'{name}-prompts.json', Path(reference_dir) / f'{name}.json'
    if not rp.is_file() or not rf.is_file():
        return None
    rows = json.loads(rp.read_text())
    data = json.loads(rf.read_text())
    recs = [r for r in data['records'] if r['mode'] == 'dflash']
    out, k = [], 0
    for row in rows:
        out.append(recs[k:k + len(row['turns'])])
        k += len(row['turns'])
    cap = data.get('metadata', {}).get('settings', {}).get('max_new_tokens')
    return dict(rows=rows, prompts=out, cap=cap)


def reference_check(reference_dir, name, chosen_rows, prompts):
    """Selected rows equal <set>-prompts.json, and first-turn input hashes equal the reference run."""
    out = dict(reference=str(reference_dir), rows_match=None, hashes_checked=0, hashes_match=0, ok=False)
    ref = reference_turn_records(reference_dir, name)
    if ref is None:
        out['problem'] = 'reference files missing'
        return out
    out['rows_match'] = ref['rows'] == chosen_rows
    for p in prompts:
        turns = ref['prompts'][p['index']] if p['index'] < len(ref['prompts']) else []
        out['hashes_checked'] += 1
        out['hashes_match'] += bool(turns) and turns[0]['input_hash'] == p['input_hash']
    out['ok'] = bool(out['rows_match']) and out['hashes_match'] == out['hashes_checked'] == len(prompts) > 0
    return out


def prepare_prompts(tokenizer, limit=None, reference_dir=None):
    """Timed prompts (first --limit of the 32 per set), warm-up prompts, set identities and reference checks."""
    sets, prompts, warm, checks = {}, [], [], {}
    for name in SETS:
        rows, info = load_rows(name)
        chosen = select_rows(rows)
        part = chosen[:limit] if limit else chosen
        mine = []
        for index, (line, row) in enumerate(part):
            ids = encode_turns(tokenizer, row['turns'][:1], [])
            mine.append(dict(set=name, index=index, line=line, gid=len(prompts) + len(mine), turns=list(row['turns']),
                             input_ids=ids, input_hash=F.input_hash(ids), input_tokens=int(ids.shape[1])))
        prompts += mine
        checks[name] = reference_check(reference_dir, name, [r for _, r in chosen], mine)
        info.update(selected_lines=[line for line, _ in chosen], timed_lines=[p['line'] for p in mine],
                    turns=[len(p['turns']) for p in mine], input_hashes=[p['input_hash'] for p in mine])
        sets[name] = info
        if name in WARMUP_SETS:
            selected = {line for line, _ in chosen}
            line = next(i for i in range(len(rows)) if i not in selected)
            ids = encode_turns(tokenizer, rows[line]['turns'][:1], [])
            warm.append(dict(set=name, line=line, input_ids=ids, input_hash=F.input_hash(ids),
                             input_tokens=int(ids.shape[1])))
    return sets, prompts, warm, checks


# ---------------------------------------------------------------------------
# Schedule and records
# ---------------------------------------------------------------------------

def williams_square(n):
    """Williams Latin square for an even n: row r is (r + s_j) % n with s = 0, 1, n-1, 2, n-2, ...

    Each arm is once in each position, and each ordered pair of arms is adjacent once (first-order
    carry-over balance)."""
    seq, lo, hi = [0], 1, n - 1
    while len(seq) < n:
        seq.append(lo)
        lo += 1
        if len(seq) < n:
            seq.append(hi)
            hi -= 1
    return tuple(tuple((r + s) % n for s in seq) for r in range(n))


def latin_squares(n):
    """The squares of arm indices for n DFlash arms: LATIN for 3 (the D4 schedule); one Williams square for an
    even n; the cyclic square and its mirror for another odd n."""
    if n == 3:
        return LATIN
    if n % 2 == 0:
        return (williams_square(n),)
    cyclic = tuple(tuple((r + j) % n for j in range(n)) for r in range(n))
    return cyclic, tuple(tuple(reversed(row)) for row in cyclic)


def arm_order(gid, pass_no, arms=DFLASH_ARMS, passes=3):
    """DFlash arm order of prompt `gid` in pass `pass_no` (see the module text).

    With the 3 default arms: square gid % 2, row (gid // 2 + pass) % 3 (two 3x3 Latin squares). With N arms:
    row (g + pass * step) % N of the square of latin_squares(N), step = max(1, N // passes), where g = gid
    for one square and g = gid // 2 (square gid % 2) for two squares."""
    n = len(arms)
    squares = latin_squares(n)
    step = max(1, n // passes)
    g = gid // len(squares)
    row = squares[gid % len(squares)][(g + pass_no * step) % n]
    return tuple(arms[i] for i in row)


def pass_order(prompts, pass_no, seed):
    order = sorted(prompts, key=lambda p: p['gid'])
    random.Random(seed * 1000 + pass_no).shuffle(order)
    return order


def build_schedule(prompts, passes, ar_passes, seed, arms=DFLASH_ARMS):
    """All timed calls in run order: pass, then the shuffled prompts, then turns, then arms."""
    calls = []
    for k in range(passes):
        for slot, p in enumerate(pass_order(prompts, k, seed)):
            group = list(arm_order(p['gid'], k, arms, passes)) + (['ar'] if k < ar_passes else [])
            for turn in range(1, len(p['turns']) + 1):
                for position, arm in enumerate(group):
                    calls.append({'seq': len(calls), 'pass': k, 'slot': slot, 'set': p['set'], 'index': p['index'],
                                  'gid': p['gid'], 'turn': turn, 'arm': arm, 'position': position})
    return calls


def call_key(c):
    return (c['arm'], c['pass'], c['set'], c['index'], c['turn'])


def schedule_arms(schedule):
    """The DFlash arms of a schedule, in their order of first appearance."""
    return tuple(dict.fromkeys(c['arm'] for c in schedule if c['arm'] != 'ar'))


def first_turn_positions(schedule):
    per_prompt = {}
    for c in schedule:
        if c['arm'] != 'ar' and c['turn'] == 1:
            per_prompt.setdefault(c['gid'], {}).setdefault(c['arm'], []).append(c['position'])
    return per_prompt


def balance(schedule):
    """Counts of (arm, position) over DFlash calls, and whether every prompt has each arm equally often in each
    position over passes (with 3 arms and 3 passes: once per position)."""
    counts = {}
    for c in schedule:
        if c['arm'] == 'ar' or c['turn'] != 1:
            continue
        counts[(c['arm'], c['position'])] = counts.get((c['arm'], c['position']), 0) + 1
    n = len(schedule_arms(schedule))
    latin = all(sorted(pos) == sorted(list(range(n)) * (len(pos) // n)) and len(pos) % n == 0
                for arms in first_turn_positions(schedule).values() for pos in arms.values())
    return counts, latin


def position_spread(schedule):
    """Largest (max - min) over the N positions of the count of one arm in one position, over prompts and arms.

    1 or 0 means that each prompt spreads each arm as evenly as the number of passes allows (for example, 6
    arms and 3 passes: 3 different positions)."""
    n = len(schedule_arms(schedule))
    worst = 0
    for arms in first_turn_positions(schedule).values():
        for pos in arms.values():
            k = [pos.count(j) for j in range(n)]
            worst = max(worst, max(k) - min(k))
    return worst


def adjacency_counts(schedule):
    """{(arm, next arm): count} over first turns: how often one DFlash arm runs right after another."""
    out = {}
    groups = {}
    for c in schedule:
        if c['arm'] != 'ar' and c['turn'] == 1:
            groups.setdefault((c['pass'], c['gid']), []).append((c['position'], c['arm']))
    for calls in groups.values():
        arms = [a for _, a in sorted(calls)]
        for x, y in zip(arms, arms[1:]):
            out[(x, y)] = out.get((x, y), 0) + 1
    return out


def read_records(path, repair=False, log=log):
    """Records already in records.jsonl, by call key. A last line without a newline is a crash mid-write:
    it is dropped (and cut from the file when `repair`). Any other bad line stops the run."""
    path = Path(path)
    if not path.exists():
        return {}
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    if end < len(data):
        log(f'{path}: drop a truncated last line ({len(data) - end} bytes); this start runs that call again')
        if repair:
            with open(path, 'r+b') as f:
                f.truncate(end)
    done = {}
    for number, raw in enumerate(data[:end].split(b'\n')[:-1], 1):
        try:
            rec = json.loads(raw)
        except ValueError as e:
            raise ValueError(f'{path}:{number}: bad JSON line ({e}); repair or remove the file') from None
        key = call_key(rec)
        if key in done:
            raise ValueError(f'{path}:{number}: call {key} occurs two times')
        done[key] = rec
    return done


def write_once(path, value, compare_key=None):
    """Write JSON atomically if the file is new; else require the same value (or the same value[compare_key])."""
    path = Path(path)
    text = json.dumps(value, indent=1, ensure_ascii=False) + '\n'
    if path.exists():
        existing = json.loads(path.read_text())
        a = existing if compare_key is None else existing.get(compare_key)
        b = json.loads(text) if compare_key is None else json.loads(text).get(compare_key)
        if a != b:
            raise F.ManifestMismatch(f'{path} exists with a different {compare_key or "content"}; '
                                     'use another --output-dir or the same settings')
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)
    return value


def write_atomic(path, value):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def identity_mismatches(outputs):
    """(pass, set, index, turn) where hook-strict and strict outputs both exist and differ; and the number compared."""
    a, b = IDENTITY_PAIR
    bad, compared = [], 0
    for key, ids in outputs.items():
        if key[0] != a:
            continue
        other = (b,) + key[1:]
        if other in outputs:
            compared += 1
            if outputs[other] != ids:
                bad.append(key[1:])
    return sorted(bad), compared


# ---------------------------------------------------------------------------
# Arms and the timed loop
# ---------------------------------------------------------------------------

class Arm:
    def __init__(self, name, call, block_size, hook=None):
        self.name, self.call, self.block_size, self.hook = name, call, block_size, hook


def arm_config_name(arm):
    """configs/vd-v1/<name>.json of a hook arm: ARM_CONFIGS[arm], else the arm name itself."""
    return ARM_CONFIGS.get(arm, arm)


def load_configs(arms=DFLASH_ARMS):
    """{arm: AdmissionConfig} of the hook arms (every DFlash arm except strict), in the order of `arms`."""
    return {arm: ADM.AdmissionConfig.from_file(common.ROOT / F.ARM_DIR / f'{arm_config_name(arm)}.json')
            for arm in arms if arm != 'strict'}


def load_judges(configs):
    """({arm: judge or None}, {arm: description}) for the hook arms: vd_v1_fullset.load_judges on the config names."""
    by_name = {arm_config_name(arm): cfg for arm, cfg in configs.items()}
    judges, info = F.load_judges(by_name)
    return ({arm: judges[arm_config_name(arm)] for arm in configs},
            {arm: info[arm_config_name(arm)] for arm in configs if arm_config_name(arm) in info})


def make_arms(target, drafter, configs, stop_token_ids, *, block_size=BLOCK_SIZE, official_generate=None,
              admitted_generate=None, judges=None, token_class=None):
    """ar, strict and one hook arm per config. Each call is the official benchmark call (greedy, return_stats=True)
    plus admission= for hook arms. A hook arm with a judge gets token_class (vd_v1_fullset.make_hooks)."""
    if official_generate is None:
        from dflash.model import dflash_generate as official_generate
    admitted_generate = admitted_generate or ADM.generate_with_admission
    stop = list(stop_token_ids)

    def plain(bs):
        return lambda ids, n: official_generate(drafter, target=target, input_ids=ids, max_new_tokens=n,
                                                stop_token_ids=stop, temperature=0.0, block_size=bs, return_stats=True)

    def hooked(hook):
        return lambda ids, n: admitted_generate(drafter, target=target, input_ids=ids, max_new_tokens=n,
                                                stop_token_ids=stop, temperature=0.0, block_size=block_size,
                                                return_stats=True, admission=hook)
    arms = {'ar': Arm('ar', plain(1), 1), 'strict': Arm('strict', plain(block_size), block_size)}
    for name, hook in F.make_hooks(configs, judges, token_class).items():
        arms[name] = Arm(name, hooked(hook), block_size, hook)
    return arms


def timed_call(arm, ids, max_new_tokens, sync, cuda=False):
    """One decoder call between two synchronize + perf_counter points. Hook reset and load reading come before."""
    if arm.hook is not None:
        arm.hook.reset()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    load = load1()
    sync()
    wall0 = time.time()
    t0 = time.perf_counter()
    result = arm.call(ids, max_new_tokens)
    sync()
    t1 = time.perf_counter()
    wall1 = time.time()
    return result, dict(seconds=t1 - t0, t_start=wall0, t_end=wall1, load1_start=load)


def call_record(call, prompt, arm, result, timing, ids, history_arm, stop_token_ids):
    output_ids = result.output_ids[0, result.num_input_tokens:].tolist()
    lengths = [int(x) for x in result.acceptance_lengths]
    if result.num_input_tokens != ids.shape[1] or result.num_output_tokens != len(output_ids):
        raise RuntimeError('decoder token counts differ from the prompt or the output')
    stops = set(stop_token_ids)
    rec = {'arm': arm.name, 'pass': call['pass'], 'set': call['set'], 'index': call['index'], 'line': prompt['line'],
           'gid': call['gid'], 'turn': call['turn'], 'slot': call['slot'], 'position': call['position'],
           'seq': call['seq'], 'input_hash': F.input_hash(ids), 'input_tokens': int(ids.shape[1]),
           'history_arm': history_arm, 'output_ids': output_ids, 'output_tokens': len(output_ids),
           'completed': any(t in stops for t in output_ids), 'wall_seconds': timing['seconds'],
           't_start_unix': timing['t_start'], 't_end_unix': timing['t_end'],
           'ttft_seconds': float(result.time_to_first_token), 'tpot_seconds': float(result.time_per_output_token),
           'acceptance_lengths': lengths, 'rounds': len(lengths), 'load1_start': timing['load1_start']}
    if arm.hook is not None:
        rounds = arm.hook.rounds
        if len(rounds) != len(lengths) or any(r['accepted'] + 1 != n for r, n in zip(rounds, lengths)):
            raise RuntimeError('admission hook rounds differ from the decoder acceptance lengths')
        rec['admission'] = ADM.admission_summary(rounds, result.num_output_tokens)
        rec['admissions'] = [dict(start=r['start'], admissions=r['admissions']) for r in rounds if r['admissions']]
        if arm.hook.judge is not None:  # the judge's own time inside this timed call (gate 5)
            rec['judge'] = dict(calls=arm.hook.judge_calls, seconds=arm.hook.judge_seconds,
                                scored=sum(len(r.get('scored', [])) for r in rounds))
    return rec


def warm_up(arms, warm, max_new_tokens, sync, device, write=None, log=log, names=ARMS):
    for p in warm:
        for name in names:
            result, timing = timed_call(arms[name], p['input_ids'].to(device), max_new_tokens, sync)
            n = int(result.num_output_tokens)
            log(f"warm-up {name} {p['set']} line {p['line']}: {n} tokens in {timing['seconds']:.2f} s "
                f"({n / timing['seconds']:.1f} tok/s)")
            if write:
                write('warm-up', arm=name, set=p['set'], line=p['line'], input_hash=p['input_hash'], output_tokens=n,
                      seconds=timing['seconds'])


def run_schedule(schedule, prompts, arms, output_dir, *, max_new_tokens, stop_token_ids, follow_up, sync=lambda: None,
                 device='cpu', cuda=False, watcher=None, write=None, log=log, progress_every=48):
    """Run every call of the schedule that records.jsonl does not hold yet; append one line per call.

    Returns dict(written, total, mismatches, compared, contaminated). An exception stops the loop with a
    clear message; the next start resumes after the last complete line.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'records.jsonl'
    done = read_records(path, repair=True, log=log)
    by_prompt = {(p['set'], p['index']): p for p in prompts}
    seq_of = {call_key(c): c['seq'] for c in schedule}
    for key, rec in done.items():
        if seq_of.get(key) != rec.get('seq'):
            raise ValueError(f'records.jsonl call {key} is not in the schedule at seq {rec.get("seq")}')
        if rec['turn'] == 1 and rec['input_hash'] != by_prompt[(rec['set'], rec['index'])]['input_hash']:
            raise ValueError(f'records.jsonl call {key}: input_hash differs from the prompt')
    outputs = {key: rec['output_ids'] for key, rec in done.items()}
    contaminated = sum(bool(rec.get('contaminated')) for rec in done.values())
    todo = [c for c in schedule if call_key(c) not in done]
    log(f'schedule {len(schedule)} calls | {len(done)} done before this start | {len(todo)} to run')
    stats = {}
    started = time.time()
    written = 0
    with open(path, 'a') as f:
        for c in todo:
            key = call_key(c)
            p = by_prompt[(c['set'], c['index'])]
            arm = arms[c['arm']]
            history_arm = None
            if c['turn'] == 1:
                ids = p['input_ids']
            else:
                history_arm = AR_HISTORY_ARM if c['arm'] == 'ar' else c['arm']
                answers = [outputs[(history_arm, c['pass'], c['set'], c['index'], t)] for t in range(1, c['turn'])]
                ids = follow_up(p, answers, c['turn'])
            ids = ids.to(device)
            try:
                result, timing = timed_call(arm, ids, max_new_tokens, sync, cuda)
                rec = call_record(c, p, arm, result, timing, ids, history_arm, stop_token_ids)
            except Exception as e:
                message = (f"STOP: {type(e).__name__} on call {c['seq']} ({c['arm']} pass {c['pass']} {c['set']} "
                           f"index {c['index']} turn {c['turn']}, {ids.shape[1]} input tokens): {e}")
                if cuda and isinstance(e, torch.cuda.OutOfMemoryError):
                    message += f' [allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB]'
                log(message)
                raise RuntimeError(message) from e
            reasons = watcher.reasons(timing['t_start'], timing['t_end']) if watcher else []
            rec['watch'] = watcher.summary(timing['t_start'], timing['t_end']) if watcher else None
            rec['contaminated'] = bool(reasons)
            rec['contamination'] = reasons
            rec['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
            f.write(json.dumps(rec, allow_nan=False, separators=(',', ':')) + '\n')
            f.flush()
            written += 1
            contaminated += rec['contaminated']
            outputs[key] = rec['output_ids']
            s = stats.setdefault(c['arm'], [0, 0.0])
            s[0] += rec['output_tokens']
            s[1] += rec['wall_seconds']
            if c['arm'] in IDENTITY_PAIR:
                other = (IDENTITY_PAIR[1] if c['arm'] == IDENTITY_PAIR[0] else IDENTITY_PAIR[0],) + key[1:]
                if other in outputs and outputs[other] != rec['output_ids']:
                    log(f'WARNING: hook-strict output differs from strict at pass {c["pass"]} {c["set"]} '
                        f'index {c["index"]} turn {c["turn"]}')
                    if write:
                        write('identity-mismatch', call=list(key[1:]))
            if written % progress_every == 0 or c is todo[-1]:
                elapsed = time.time() - started
                rates = ' '.join(f'{a} {v[0] / v[1]:.1f}' for a, v in stats.items() if v[1] > 0)
                eta = dt.timedelta(seconds=int(elapsed / written * (len(todo) - written)))
                peak = f' | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB' if cuda else ''
                log(f"call {c['seq'] + 1}/{len(schedule)} (pass {c['pass']}) | tok/s this start {rates} | "
                    f"contaminated {contaminated} | elapsed {dt.timedelta(seconds=int(elapsed))} | ETA {eta}{peak}")
    mismatches, compared = identity_mismatches(outputs)
    return dict(written=written, total=len(schedule), done=len(outputs), mismatches=mismatches, compared=compared,
                contaminated_at_write=contaminated)


# ---------------------------------------------------------------------------
# Dry-run plan and cost estimate
# ---------------------------------------------------------------------------

def fullset_tokens(fullset_dir, arm_dir, name):
    """Output tokens of the cap-2048 full-set run by input hash (complete lines only)."""
    out = {}
    for path in sorted((Path(fullset_dir) / arm_dir).glob(f'{name}.shard*.jsonl')):
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            out[rec['input_hash']] = rec['output_tokens']
    return out


def expected_turn_tokens(prompts, cap, fullset_dir, reference_dir, d4_reference_dir):
    """Expected output tokens per (set, index, turn) for strict and delta-4 as (low, high), and the source counts.

    gsm8k, math500, humaneval, mbpp: the cap-2048 full-set outputs, matched by input hash (low = high).
    mt-bench: the cap-512 reference outputs (a lower bound); high puts the cap on each turn that hit 512.
    """
    rows, sources = {}, {}
    ref_cache = {}

    def ref(directory, name):
        if (directory, name) not in ref_cache:
            ref_cache[(directory, name)] = reference_turn_records(directory, name)
        return ref_cache[(directory, name)]
    for name in SETS:
        part = [p for p in prompts if p['set'] == name]
        if not part:
            continue
        full = ({arm: fullset_tokens(fullset_dir, d, name) for arm, d in FULLSET_ARMS.items()}
                if name != 'mt-bench' else None)
        base, d4base = ref(reference_dir, name), ref(d4_reference_dir, name)
        for p in part:
            for turn in range(1, len(p['turns']) + 1):
                row = {}
                for arm, r in (('strict', base), ('delta-4', d4base or base)):
                    n = full[arm].get(p['input_hash']) if full and turn == 1 else None
                    if n is not None:
                        row[arm] = (n, n)
                        src = 'fullset-2048'
                    else:
                        rec = r['prompts'][p['index']][turn - 1] if r else None
                        if rec is None:
                            row[arm] = (cap // 4, cap)
                            src = 'none'
                        else:
                            m = rec['output_tokens']
                            capped = r['cap'] is not None and m >= r['cap']
                            row[arm] = (min(m, cap), cap if capped else min(m, cap))
                            src = f"reference-{r['cap']}" + ('-strict' if arm == 'delta-4' and d4base is None else '')
                    sources[(name, arm, src)] = sources.get((name, arm, src), 0) + 1
                rows[(name, p['index'], turn)] = row
    return rows, sources


def estimate_calls(rows, passes, ar_passes, scenario, per_call, arms=ARMS, measured=None, same_schedule=False):
    """GPU seconds per arm for one schedule. scenario: 'point' (measured rates, low tokens) or 'high'.

    Arms other than ar, strict, hook-strict and delta-4 (the judge arms) are planned as delta-4 lengths at the
    delta-4 rate x (1 - JUDGE_SHARE). ``measured`` ({arm: dict(tokens, seconds)} per pass, from measured_rates)
    replaces the rate constants when it has the arm (or delta-4 for a judge arm); 'high' takes 0.8 of it. With
    ``same_schedule`` (the measured run had the same prompts and cap), the measured seconds per pass are used
    directly, so the MT-Bench lengths need no cap-512 lower bound.
    """
    rates = dict(ar=RATE_AR, strict=RATE_STRICT, **{'hook-strict': RATE_STRICT, 'delta-4': RATE_STRICT * D4_ROUND_GAIN})
    if scenario == 'high':
        rates = dict(ar=RATE_AR * 0.8, strict=RATE_STRICT * 0.8, **{'hook-strict': RATE_STRICT * 0.8 * 0.9,
                                                                   'delta-4': RATE_STRICT * 0.8})
    k = 1.0 if scenario == 'point' else 0.8
    measured = {a: v for a, v in (measured or {}).items() if v['seconds']}
    rates.update({a: k * v['tokens'] / v['seconds'] for a, v in measured.items()})
    side = 0 if scenario == 'point' else 1
    out = {}
    for arm in arms:
        n_pass = ar_passes if arm == 'ar' else passes
        base = arm if arm in ('ar', 'strict', 'hook-strict', 'delta-4') else 'delta-4'
        factor = 1.0 if base == arm else 1.0 - JUDGE_SHARE
        rate = rates[base] * factor
        calls = len(rows) * n_pass
        if same_schedule and base in measured:
            tokens = measured[base]['tokens']
            seconds = n_pass * measured[base]['seconds'] / factor / k + calls * per_call[scenario]
        else:
            tokens = sum(r['strict' if base in ('ar', 'strict', 'hook-strict') else 'delta-4'][side]
                         for r in rows.values())
            seconds = n_pass * tokens / rate + calls * per_call[scenario]
        out[arm] = dict(calls=calls, tokens_per_pass=int(tokens), rate=rate, seconds=seconds)
    return out


def measured_rates(speed_dir):
    """{arm: dict(tokens, seconds)} per pass (medians over passes) of an earlier speed run, or None."""
    path = Path(speed_dir) / 'records.jsonl'
    if not path.is_file():
        return None
    per = {}
    for rec in read_records(path).values():
        v = per.setdefault(rec['arm'], {}).setdefault(rec['pass'], [0, 0.0])
        v[0] += rec['output_tokens']
        v[1] += rec['wall_seconds']
    return {arm: dict(tokens=statistics.median(v[0] for v in passes.values()),
                      seconds=statistics.median(v[1] for v in passes.values())) for arm, passes in per.items()}


def warmup_estimate(warm, fullset_dir, cap, warm_tokens, scenario, ar=True, dflash_arms=3):
    tokens = []
    for p in warm:
        n = None
        if p['set'] != 'mt-bench':
            n = fullset_tokens(fullset_dir, FULLSET_ARMS['strict'], p['set']).get(p['input_hash'])
        tokens.append(min(n if n is not None else 512, warm_tokens) if scenario == 'point' else warm_tokens)
    k = 1.0 if scenario == 'point' else 0.8
    per_token = (1 / (RATE_AR * k) if ar else 0.0) + dflash_arms / (RATE_STRICT * k)
    return sum(tokens) * per_token, tokens


def memory_estimate(prompts, cap):
    """Rough peak allocated GiB: bf16 weights + target and drafter KV at the longest context + block temporaries."""
    cfg = json.loads((common.BASE / 'config.json').read_text())
    dcfg = json.loads((common.DRAFT / 'config.json').read_text())
    weights = sum(p.stat().st_size for d in (common.BASE, common.DRAFT) for p in Path(d).glob('*.safetensors'))
    head = cfg.get('head_dim') or cfg['hidden_size'] // cfg['num_attention_heads']
    per_token = 2 * 2 * head * (cfg['num_hidden_layers'] * cfg['num_key_value_heads']
                                + dcfg['num_hidden_layers'] * dcfg['num_key_value_heads'])
    longest = max(p['input_tokens'] + cap * len(p['turns']) + 300 * (len(p['turns']) - 1) for p in prompts)
    temporaries = BLOCK_SIZE * cfg['vocab_size'] * (2 + 4 * 3)  # bf16 logits + float32 log_softmax and copies
    return dict(weights_gib=weights / 2**30, kv_gib=per_token * longest / 2**30, longest_context=longest,
                temporaries_gib=temporaries / 2**30, total_gib=(weights + per_token * longest + temporaries) / 2**30)


def measured_peaks():
    """Peak allocated GiB of earlier runs: the cap-512 baseline summary and the cap-2048 full-set shard logs."""
    out = {}
    summary = common.ROOT / REFERENCE_DIR / 'summary.json'
    if summary.is_file():
        out['baseline cap 512'] = max(d['max_peak_allocated_gib'] for d in json.loads(summary.read_text())['datasets'])
    import re
    peaks = []
    for d in (common.ROOT / 'results/vd-v1/praj-logs', common.ROOT.parent / 'logs'):
        for path in sorted(d.glob('vd-v1-fullset-shard*.log')) if d.is_dir() else []:
            peaks += [float(x) for x in re.findall(r'peak allocated ([0-9.]+) GiB', path.read_text())]
    if peaks:
        out['full set cap 2048'] = max(peaks)
    return out


def fmt_h(seconds):
    return f'{seconds / 3600:.2f} h ({seconds / 60:.0f} min)'


def run_arms(a):
    """('ar',) + the DFlash arms of --arms (ar has no calls when --ar-passes is 0)."""
    return ('ar',) + tuple(a.arms)


def warm_names(a):
    """The arms that warm up: every DFlash arm, and ar when it runs (--ar-passes > 0)."""
    return (('ar',) if a.ar_passes else ()) + tuple(a.arms)


def print_estimate(a, prompts, warm, schedule, log=log):
    cap = a.max_new_tokens
    warm_tokens = a.warmup_tokens or cap
    rows, sources = expected_turn_tokens(prompts, cap, common.ROOT / a.fullset_dir, common.ROOT / a.reference_dir,
                                         common.ROOT / D4_REFERENCE_DIR)
    for (name, arm, src), n in sorted(sources.items()):
        log(f'estimate source: {name} {arm}: {n} turns from {src}')
    measured = measured_rates(common.ROOT / a.rates_from) if a.rates_from else None
    if a.rates_from:
        log(f'measured rates from {a.rates_from}: ' + (', '.join(
            f"{arm} {v['tokens'] / v['seconds']:.1f} tok/s ({v['seconds']:.0f} s per pass)"
            for arm, v in measured.items()) if measured else 'no records.jsonl; the rate constants are used'))
    same = bool(measured) and a.limit is None and a.max_new_tokens == 2048
    per_call = dict(point=0.03, high=0.08)  # prefill, record and file write per call (seconds)
    smoke_rows = {k: v for k, v in rows.items() if k[1] < 2}
    load = dict(point=30.0, high=180.0)
    gate = (a.gate_polls - 1) * a.gate_seconds
    arms, n_dflash = run_arms(a), len(a.arms)
    total = {}
    for scenario in ('point', 'high'):
        main = estimate_calls(rows, a.passes, a.ar_passes, scenario, per_call, arms, measured, same)
        smoke = estimate_calls(smoke_rows, 1, min(1, a.ar_passes), scenario, per_call, arms, measured)
        warm_s, warm_n = warmup_estimate(warm, common.ROOT / a.fullset_dir, cap, warm_tokens, scenario,
                                         ar=a.ar_passes > 0, dflash_arms=n_dflash)
        main_s = sum(v['seconds'] for v in main.values())
        smoke_s = sum(v['seconds'] for v in smoke.values())
        fixed = 3 * gate + 2 * (load[scenario] + warm_s)
        total[scenario] = main_s + smoke_s + fixed
        if measured:
            text = (f' (measured rates and seconds per pass of {a.rates_from}; judge arms: delta-4 x (1 - {JUDGE_SHARE:g}))'
                    if scenario == 'point' else ' (measured rates x 0.8)')
        else:
            text = (' (measured rates AR 92, strict 410, hook-strict 410, delta-4 410 x 1.128 tok/s; MT-Bench at cap-512 '
                    'lengths, a lower bound)' if scenario == 'point' else
                    ' (MT-Bench turns that hit 512 at the cap; all rates x 0.8; hook-strict x 0.9 more; delta-4 no gain)')
        log(f'--- cost estimate, {scenario} ---' + text)
        for arm, v in main.items():
            log(f"main {arm:11s}: {v['calls']:4d} calls | {v['tokens_per_pass']:7d} tokens per pass | "
                f"{v['rate']:6.1f} tok/s | GPU {fmt_h(v['seconds'])}")
        log(f'main decode total: {sum(v["calls"] for v in main.values())} calls, GPU {fmt_h(main_s)}')
        log(f'smoke (2 prompts per set, 1 pass): {sum(v["calls"] for v in smoke.values())} calls, GPU {fmt_h(smoke_s)}')
        log(f'warm-up per start: {len(warm) * len(warm_names(a))} calls (tokens {warm_n} per arm), {warm_s / 60:.1f} min | '
            f'model load {load[scenario]:.0f} s | gate minimum {gate} s x 3 steps')
        log(f'chain total ({scenario}): {fmt_h(total[scenario])}')
    log(f"chain wall time range: {fmt_h(total['point'])} to {fmt_h(total['high'])}, plus any wait for a quiet "
        f'GPU (the gate waits up to {a.gate_hours:g} h per step)')
    mem = memory_estimate(prompts, cap)
    peaks = ', '.join(f'{k} {v:.2f} GiB' for k, v in measured_peaks().items()) or 'no earlier peak found'
    log(f"GPU memory: estimate {mem['total_gib']:.1f} GiB allocated (weights {mem['weights_gib']:.2f} GiB, KV "
        f"{mem['kv_gib']:.2f} GiB at {mem['longest_context']} tokens, block temporaries {mem['temporaries_gib']:.2f} GiB) "
        f'plus about 1 GiB CUDA context, of 96 GB | measured peaks: {peaks}')
    return dict(point_seconds=total['point'], high_seconds=total['high'], memory=mem)


def describe_plan(prompts, schedule, warm, a, log=log):
    by_arm = {}
    for c in schedule:
        by_arm[c['arm']] = by_arm.get(c['arm'], 0) + 1
    turns = sum(len(p['turns']) for p in prompts)
    ar = f'ar in passes 0..{a.ar_passes - 1}' if a.ar_passes else 'no ar'
    log(f'plan: {len(prompts)} prompts ({turns} turns) | {a.passes} passes | {ar} | '
        f'{len(schedule)} timed calls: ' + ', '.join(f'{k} {v}' for k, v in by_arm.items()))
    counts, latin = balance(schedule)
    arms = schedule_arms(schedule)
    for arm in arms:
        log(f'position balance (first turns) {arm}: ' + ' '.join(
            f'pos{i} {counts.get((arm, i), 0)}' for i in range(len(arms))))
    log(f'each prompt has each DFlash arm once per position over passes: {latin}'
        + ('' if latin else f' (needs --passes as a multiple of {len(arms)})'))
    if len(arms) != 3:
        pairs = adjacency_counts(schedule)
        log(f'per prompt over passes, the counts of one arm in one position differ by at most {position_spread(schedule)} '
            f'| adjacent ordered arm pairs (first turns): {len(pairs)} of {len(arms) * (len(arms) - 1)}, counts '
            f'{min(pairs.values()) if pairs else 0} to {max(pairs.values()) if pairs else 0}')
    first = [f"{c['set']}#{c['index']}" for c in schedule if c['pass'] == 0 and c['position'] == 0 and c['turn'] == 1][:6]
    log(f'pass 0 starts with prompts {", ".join(first)} | seed {a.seed}')
    log('warm-up prompts (not timed): ' + ', '.join(
        f"{p['set']} line {p['line']} ({p['input_tokens']} input tokens, {p['input_hash'][:12]})" for p in warm)
        + f' | {a.warmup_tokens or a.max_new_tokens} new tokens, ' + ('every arm' if a.ar_passes else 'every DFlash arm (no ar)'))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_manifest(a, sets, configs, warm, stop_token_ids, vendor_revision, judges_info=None):
    from importlib.metadata import version
    sources = {role: common.model_source(name) for role, name in (('target', 'Qwen3-4B'),
                                                                     ('drafter', 'Qwen3-4B-DFlash-b16'))}
    judges_info = judges_info or {}
    default = tuple(a.arms) == DFLASH_ARMS
    settings = dict(sets=list(SETS), samples=SAMPLES, limit=a.limit, passes=a.passes, ar_passes=a.ar_passes,
                    seed=a.seed, max_new_tokens=a.max_new_tokens, warmup_tokens=a.warmup_tokens or a.max_new_tokens,
                    block_size=BLOCK_SIZE, temperature=0.0, enable_thinking=False, stop_token_ids=list(stop_token_ids),
                    attention_implementation=F.ATTENTION, dtype='bfloat16', arms=list(run_arms(a)),
                    ar_history_arm=AR_HISTORY_ARM,
                    order='pass > shuffled prompts > turn > DFlash arms (Latin) > ar' if default else
                    'pass > shuffled prompts > turn > DFlash arms (latin_squares: Williams or Latin) > ar',
                    selection='random.seed(0) + official _limit_dataset, first --limit',
                    warmup=[dict(set=p['set'], line=p['line'], input_hash=p['input_hash']) for p in warm])
    if judges_info:  # only with a judge arm, so the D4 manifest stays as before
        settings['token_class'] = F.TOKEN_CLASS
    return dict(
        kind='vd-v1-speed',
        settings=settings,
        arms=dict(ar=dict(decoder='dflash.model.dflash_generate', block_size=1),
                  strict=dict(decoder='dflash.model.dflash_generate', block_size=BLOCK_SIZE),
                  **{name: dict(decoder='admission.generate_with_admission', block_size=BLOCK_SIZE,
                                config_file=f'{F.ARM_DIR}/{arm_config_name(name)}.json', config=cfg.to_dict(),
                                **({'judge': judges_info[name]} if name in judges_info else {}))
                     for name, cfg in configs.items()}),
        datasets=sets,
        models={role: dict(repo_id=s['repo_id'], revision=s['revision']) for role, s in sources.items()},
        model_dirs={role: s['local_dir'] for role, s in sources.items()},
        vendor_revision=vendor_revision,
        versions={x: version(x) for x in ('torch', 'transformers', 'tokenizers')},
        gpu=torch.cuda.get_device_name(0),
        started_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        host=socket.gethostname(),
        gate=dict(exclusive=a.exclusive, polls=a.gate_polls, seconds=a.gate_seconds, hours=a.gate_hours,
                  max_load=a.max_load, max_util=a.max_util),
        watcher=dict(seconds=a.watch_seconds, max_load=a.max_load),
        note=('Timing only from this run. wall_seconds: synchronize + perf_counter around one decoder call. '
              'ttft_seconds and tpot_seconds: the decoder return_stats values (TPOT excludes prefill and the first '
              'draft prefill). contaminated: overlap with a tainted watcher window known at write time; '
              'vd_v1_speed_report.py computes it again from events.jsonl.'))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='vd-v1 D4 speed run: delta-4-k1-m2-ledger against strict DFlash '
                                            '(D3: more arms with --arms).')
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    p.add_argument('--arms', nargs='+', default=list(DFLASH_ARMS),
                   help=f'DFlash arms in Latin order (default: {" ".join(DFLASH_ARMS)}; D3: {" ".join(D3_ARMS)}). '
                        'strict is required; other names use configs/vd-v1/<ARM_CONFIGS[name] or name>.json')
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--passes', type=int, default=3)
    p.add_argument('--ar-passes', type=int, default=1, help='ar runs in passes 0..N-1 (0 = no ar)')
    p.add_argument('--limit', type=int, help='First L of the 32 prompts per set (smoke)')
    p.add_argument('--seed', type=int, default=0, help='Seed of the per-pass prompt order')
    p.add_argument('--warmup-tokens', type=int, help='New tokens per warm-up call (default: --max-new-tokens)')
    p.add_argument('--reference-dir', default=REFERENCE_DIR)
    p.add_argument('--fullset-dir', default=FULLSET_DIR, help='Cap-2048 outputs for the dry-run cost estimate')
    p.add_argument('--rates-from', help='Earlier speed run (records.jsonl) whose measured rates the dry-run estimate uses')
    p.add_argument('--exclusive', action='store_true', help='Wait for a quiet GPU and host before the model load')
    p.add_argument('--gate-only', action='store_true', help='Run only the exclusive gate (exit 0 open, 3 not open)')
    p.add_argument('--gate-seconds', type=float, default=20.0)
    p.add_argument('--gate-polls', type=int, default=3)
    p.add_argument('--gate-hours', type=float, default=6.0)
    p.add_argument('--max-load', type=float, default=16.0, help='Highest 1-minute load average (gate and watcher)')
    p.add_argument('--max-util', type=float, default=5.0, help='Highest GPU utilization %% at the gate')
    p.add_argument('--watch-seconds', type=float, default=12.0)
    p.add_argument('--require-identity', action='store_true', help='Exit 4 if a hook-strict output differs from strict')
    p.add_argument('--dry-run', action='store_true', help='CPU only: prompts, checks, schedule, cost; no model, no GPU')
    a = p.parse_args(argv)
    if a.max_new_tokens < 1 or a.passes < 1 or not 0 <= a.ar_passes <= a.passes:
        p.error('--max-new-tokens and --passes must be positive and 0 <= --ar-passes <= --passes')
    if a.limit is not None and not 1 <= a.limit <= SAMPLES:
        p.error(f'--limit must be in [1, {SAMPLES}]')
    if a.warmup_tokens is not None and a.warmup_tokens < 1:
        p.error('--warmup-tokens must be positive')
    if a.gate_polls < 1 or a.gate_seconds <= 0 or a.gate_hours <= 0 or not 1 <= a.watch_seconds <= 60:
        p.error('gate polls, seconds and hours must be positive; --watch-seconds in [1, 60]')
    if len(set(a.arms)) != len(a.arms) or 'strict' not in a.arms or 'ar' in a.arms:
        p.error('--arms must be distinct, must contain strict and must not contain ar')
    if a.require_identity and not set(IDENTITY_PAIR) <= set(a.arms):
        p.error(f'--require-identity needs the arms {" and ".join(IDENTITY_PAIR)}')
    return a


def gate(a, write=None):
    return wait_for_gate(gpu_snapshot, load1, max_load=a.max_load, max_util=a.max_util, polls=a.gate_polls,
                         period=a.gate_seconds, hours=a.gate_hours, write=write)


def main(argv=None):
    a = parse_args(argv)
    if a.gate_only:
        log(f'exclusive gate only | {a.gate_polls} quiet polls {a.gate_seconds:g} s apart | util <= {a.max_util:g} % | '
            f'load <= {a.max_load:g} | up to {a.gate_hours:g} h | host {socket.gethostname()}')
        sys.exit(0 if gate(a) else EXIT_GATE)
    output = common.ROOT / a.output_dir
    vendor_revision = common.vendor_revision()
    configs = load_configs(a.arms)
    judges, judges_info = load_judges(configs)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE))
    stop_token_ids = [tokenizer.eos_token_id]
    token_class = ADM.token_class_fn(tokenizer) if judges_info else None
    log(f'vd-v1 {"D4" if tuple(a.arms) == DFLASH_ARMS else "D3"} speed | vendor {vendor_revision} | cap '
        f'{a.max_new_tokens} | block {BLOCK_SIZE} | stop ids {stop_token_ids} | passes {a.passes} | ar passes '
        f'{a.ar_passes} | limit {a.limit} | DFlash arms {" ".join(a.arms)} | output {output}')
    for name, cfg in configs.items():
        log(f'arm {name}: {json.dumps(cfg.to_dict())}')
        if name in judges_info:
            j = judges_info[name]
            log(f"arm {name}: judge {j['spec_file']} (type {j['type']}, hidden states {j['use_hidden']}, spec sha256 "
                f"{j['spec_sha256'][:12]}" + (f", weights sha256 {j['weights_sha256'][:12]}" if 'weights_sha256' in j
                                              else '') + f') | token_class {F.TOKEN_CLASS}')
    sets, prompts, warm, checks = prepare_prompts(tokenizer, a.limit, common.ROOT / a.reference_dir)
    for name in SETS:
        part = [p for p in prompts if p['set'] == name]
        n = [p['input_tokens'] for p in part]
        c = checks[name]
        log(f"{name}: {sets[name]['lines']} cache lines | {len(part)} timed prompts ({sum(len(p['turns']) for p in part)} "
            f"turns) | lines {[p['line'] for p in part][:6]}... | input tokens min {min(n)} median "
            f"{statistics.median(n):g} max {max(n)} | reference rows match: {c['rows_match']} | first-turn input "
            f"hashes match: {c['hashes_match']}/{c['hashes_checked']}" + (f" | {c['problem']}" if c.get('problem') else ''))
    reference_ok = all(c['ok'] for c in checks.values())
    log(f'prompt selection equals {a.reference_dir}: {reference_ok}')
    schedule = build_schedule(prompts, a.passes, a.ar_passes, a.seed, tuple(a.arms))
    describe_plan(prompts, schedule, warm, a)
    if a.dry_run:
        done = read_records(output / 'records.jsonl', repair=False)
        keys = {call_key(c) for c in schedule}
        log(f'existing records in {output}: {len(done)} ({len(set(done) & keys)} in this schedule)')
        print_estimate(a, prompts, warm, schedule)
        hooks = F.make_hooks(configs, judges, token_class)
        log('hooks: ' + ', '.join(f'{n} judge {type(h.judge).__name__ if h.judge is not None else "none"} token_class '
                                  f'{"set" if h.token_class is not None else "none"}' for n, h in hooks.items()))
        log('dry run: no model load, no GPU, nothing written')
        if not reference_ok:
            sys.exit(EXIT_REFERENCE)
        return
    if not reference_ok:
        log('STOP: the prompt selection differs from the reference run')
        sys.exit(EXIT_REFERENCE)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; use --dry-run on a CPU host')
    output.mkdir(parents=True, exist_ok=True)
    events = EventLog(output / 'events.jsonl')
    events.write('start', pid=os.getpid(), own_pids=sorted(own_pids()), host=socket.gethostname(), argv=sys.argv[1:],
                 exclusive=a.exclusive, gate_polls=a.gate_polls, gate_seconds=a.gate_seconds, max_load=a.max_load,
                 max_util=a.max_util, watch_seconds=a.watch_seconds)
    if a.exclusive:
        if not gate(a, events.write):
            events.write('end', status='gate-not-open')
            sys.exit(EXIT_GATE)
    else:
        log('WARNING: no --exclusive gate; the report labels this timing PROVISIONAL')
    F.ensure_manifest(output / 'manifest.json', build_manifest(a, sets, configs, warm, stop_token_ids, vendor_revision,
                                                               judges_info))
    write_once(output / 'schedule.json', dict(settings=dict(passes=a.passes, ar_passes=a.ar_passes, seed=a.seed,
                                                            limit=a.limit), calls=schedule), compare_key='calls')
    watcher = Watcher(gpu_snapshot, load1, own_pids(), a.max_load, a.watch_seconds, write=events.write)
    watcher.start()
    try:
        log(f'GPU {torch.cuda.get_device_name(0)}; loading models')
        target, drafter = F.load_models()
        log(f'models loaded; allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB')
        s = watcher.sample_once()
        if s.get('ok') and not s.get('own_seen'):
            log('WARNING: nvidia-smi does not list this process; a foreign process would still show, but check the '
                'events (own_seen false)')
        events.write('models-loaded', allocated_gib=torch.cuda.memory_allocated() / 2**30, own_seen=s.get('own_seen'))
        arms = make_arms(target, drafter, configs, stop_token_ids, judges=judges, token_class=token_class)
        sync = torch.cuda.synchronize
        warm_up(arms, warm, a.warmup_tokens or a.max_new_tokens, sync, target.device, events.write,
                names=warm_names(a))
        events.write('timing-start')
        result = run_schedule(schedule, prompts, arms, output, max_new_tokens=a.max_new_tokens,
                              stop_token_ids=stop_token_ids, follow_up=make_follow_up(tokenizer), sync=sync,
                              device=target.device, cuda=True, watcher=watcher, write=events.write)
    finally:
        watcher.stop()
    records = read_records(output / 'records.jsonl')
    windows = taint_windows(watcher.snapshot_samples(), a.watch_seconds)
    final = sum(bool(overlap_reasons(r['t_start_unix'], r['t_end_unix'], windows) or r.get('contaminated'))
                for r in records.values())
    by_arm = {}
    for r in records.values():
        v = by_arm.setdefault(r['arm'], dict(calls=0, tokens=0, seconds=0.0))
        v['calls'] += 1
        v['tokens'] += r['output_tokens']
        v['seconds'] += r['wall_seconds']
        if r.get('judge'):
            v['judge_calls'] = v.get('judge_calls', 0) + r['judge']['calls']
            v['judge_seconds'] = v.get('judge_seconds', 0.0) + r['judge']['seconds']
    for v in by_arm.values():
        v['tokens_per_second'] = v['tokens'] / v['seconds'] if v['seconds'] else None
        if 'judge_seconds' in v:
            v['judge_share_of_time'] = v['judge_seconds'] / v['seconds'] if v['seconds'] else None
    summary = dict(**stamps(), complete=len(records) == len(schedule), calls=len(records), schedule=len(schedule),
                   written_this_start=result['written'], identity_compared=result['compared'],
                   identity_mismatches=result['mismatches'], contaminated_calls=final,
                   watcher_samples=len(watcher.samples), watcher_errors=watcher.errors,
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, arms=by_arm,
                   note='Pooled per-arm sums over all calls; the paired analysis is vd_v1_speed_report.py.')
    write_atomic(output / 'summary.json', summary)
    events.write('end', status='complete' if summary['complete'] else 'incomplete', contaminated_calls=final,
                 identity_mismatches=len(result['mismatches']))
    log(f"done: {len(records)}/{len(schedule)} calls | contaminated {final} | hook-strict == strict on "
        f"{result['compared'] - len(result['mismatches'])}/{result['compared']} | " +
        ' | '.join(f"{arm} {v['tokens_per_second']:.1f} tok/s" for arm, v in by_arm.items() if v['tokens_per_second']))
    for arm, v in by_arm.items():
        if 'judge_seconds' in v:
            log(f"judge time {arm}: {v['judge_calls']} calls, {v['judge_seconds']:.1f} s = "
                f"{100 * v['judge_share_of_time']:.2f} % of the timed decoder time "
                f"({1000 * v['judge_seconds'] / max(v['judge_calls'], 1):.3f} ms per call; gate 5 allows 2 %)")
    if a.require_identity and (result['mismatches'] or result['compared'] == 0):
        log(f"STOP: hook-strict differs from strict on {len(result['mismatches'])} calls "
            f"(compared {result['compared']})")
        sys.exit(EXIT_IDENTITY)


if __name__ == '__main__':
    main()
