"""Overnight 2026-10-29 (Q4): target-side statistics by teacher-forced forward passes (local RTX 3090).

This is the only step of the Q4 analyses that uses a GPU. It runs forward passes of the target (Qwen3-4B, bf16,
sdpa) on token sequences that already exist. It does not decode, train or change any file of an earlier run.
It refuses to start, and it stops, when another compute process is on the GPU (shared machine), and it stops
after --max-minutes (default 50).

Parts (each writes <out>/<part>.jsonl, one line per item; reruns skip the items that exist):
- fullset-praj, fullset-3090: for each of the 2240 prompts, the strict output of that GPU run. Per output
  offset 0..N-1 (N = 64 or the output length): target entropy, top-1 minus top-2 log-probability (margin,
  nats), log-probability of the output token and whether it is the target argmax. Offset o is predicted from
  the logits at absolute position input_tokens + o - 1. Also the mean negative log-likelihood of the prompt
  tokens (positions 1..P-1). The prompt ids are rebuilt with the official chat template and checked against
  the stored input hash.
- d1: the D1 strict records (train and dev): the same statistics for offsets 0..63 and at the offset of every
  branch admission (strict prefix). Then, per branch (D1 branch file), with the KV cache of the strict
  sequence cropped to the admission offset: the statistics on the branch tokens from the admitted offset up to
  the end of the round after the next round (at most 48 offsets). The branch prefix before the admission must
  equal the strict prefix (else the branch is skipped and counted).

Numerics: the praj outputs were decoded on another GPU and torch version, and the online verifier computes the
logits block by block. These statistics come from one prefill (plus short cached continuations) on the 3090,
so they are close to, not equal to, the values that the verifier saw. The check fields compare them with the
values that D1 recorded on praj (entropy and gap at each candidate).
"""
import os

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import common
import ov_cpu_common as U

FIRST_N = 64
BRANCH_SPAN = 32  # offsets after the first draft position of the next round
D1_PROMPTS = common.DATA / 'vd-v1-d1' / 'prompts.jsonl'


def gpu_others():
    """Compute processes on the GPU other than this one (list of 'pid name')."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception as exc:  # noqa: BLE001
        return [f'nvidia-smi failed: {exc}']
    mine = str(os.getpid())
    return [line.strip() for line in out.splitlines() if line.strip() and line.split(',')[0].strip() != mine]


def log(msg):
    print(f'[{U.stamp()}] {msg}', flush=True)


class Budget:
    def __init__(self, minutes):
        self.t0 = time.time()
        self.limit = minutes * 60

    def left(self):
        return self.limit - (time.time() - self.t0)


def done_keys(path):
    keys = set()
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    keys.add(json.loads(line)['key'])
                except json.JSONDecodeError:
                    pass
    return keys


def position_stats(torch, hidden, lm_head, next_tokens):
    """Stats from hidden states (n, H) whose logits predict next_tokens (n,) (-1 = unknown)."""
    out = dict(entropy=[], margin=[], lp_tok=[], is_argmax=[], lp_top1=[])
    for lo in range(0, hidden.shape[0], 128):
        h = hidden[lo:lo + 128]
        logits = lm_head(h).float()
        logp = torch.log_softmax(logits, dim=-1)
        ent = -(logp.exp() * logp).sum(-1)
        top = torch.topk(logp, 2, dim=-1).values
        nt = next_tokens[lo:lo + 128]
        idx = nt.clamp(min=0)
        lp = logp.gather(-1, idx[:, None])[:, 0]
        am = logp.argmax(-1)
        out['entropy'] += ent.tolist()
        out['margin'] += (top[:, 0] - top[:, 1]).tolist()
        out['lp_top1'] += top[:, 0].tolist()
        out['lp_tok'] += [float(v) if int(t) >= 0 else None for v, t in zip(lp.tolist(), nt.tolist())]
        out['is_argmax'] += [int(a == t) if int(t) >= 0 else None for a, t in zip(am.tolist(), nt.tolist())]
    return {k: [None if v is None else round(float(v), 4) for v in vals] for k, vals in out.items()}


def prompt_nll(torch, hidden, lm_head, ids):
    """Mean NLL of prompt tokens 1..P-1 given hidden states of positions 0..P-2."""
    total, n = 0.0, 0
    for lo in range(0, hidden.shape[0], 128):
        h = hidden[lo:lo + 128]
        logp = torch.log_softmax(lm_head(h).float(), dim=-1)
        tgt = ids[lo + 1:lo + 1 + h.shape[0]]
        total += float(-logp.gather(-1, tgt[:, None]).sum())
        n += int(h.shape[0])
    return total / max(n, 1)


def load_model(device):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(common.BASE), local_files_only=True, torch_dtype=torch.bfloat16,
                                                 attn_implementation='sdpa').to(device).eval()
    return model


def fullset_prompts(tokenizer):
    """{(set, index): input_ids list}, built as vd_v1_fullset.build_prompts does."""
    import vd_v1_fullset as F
    out, hashes = {}, {}
    for name in U.DATASETS:
        turns, _ = F.load_turns(name)
        for p in F.build_prompts(tokenizer, name, turns):
            out[(name, p['index'])] = p['input_ids'][0].tolist()
            hashes[(name, p['index'])] = p['input_hash']
    return out, hashes


def run_fullset(gpu, model, tokenizer, out_path, budget, check_every=200):
    import torch
    recs = U.load_fullset(gpu, arms=(U.STRICT,))[U.STRICT]
    prompts, hashes = fullset_prompts(tokenizer)
    done = done_keys(out_path)
    device = next(model.parameters()).device
    lm_head = model.lm_head
    n_new, hash_bad = 0, 0
    with open(out_path, 'a') as f:
        for k, (key, rec) in enumerate(sorted(recs.items())):
            skey = f'{key[0]}:{key[1]}'
            if skey in done:
                continue
            if hashes[key] != rec['input_hash']:
                hash_bad += 1
                continue
            if k % check_every == 0:
                others = gpu_others()
                if others:
                    return dict(stopped='gpu busy: ' + '; '.join(others), new=n_new, hash_bad=hash_bad)
                if budget.left() <= 0:
                    return dict(stopped='time budget', new=n_new, hash_bad=hash_bad)
            p = prompts[key]
            out_ids = rec['output_ids'][:FIRST_N]
            ids = torch.tensor(p + out_ids, device=device)
            with torch.no_grad():
                h = model.model(input_ids=ids[None]).last_hidden_state[0]
                P = len(p)
                n = len(out_ids)
                st = position_stats(torch, h[P - 1:P - 1 + n], lm_head, ids[P:P + n])
                nll = prompt_nll(torch, h[:P - 1], lm_head, ids[:P])
            f.write(json.dumps(dict(key=skey, input_tokens=P, n=n, prompt_nll=round(nll, 5), **st)) + '\n')
            n_new += 1
            if n_new % 500 == 0:
                f.flush()
                log(f'fullset-{gpu}: {n_new} new, budget left {budget.left() / 60:.1f} min')
    return dict(stopped=None, new=n_new, hash_bad=hash_bad)


def run_d1(model, out_path, budget, check_every=50):
    import torch
    from transformers import DynamicCache
    base = U.resolve(U.D1_DIR)
    prompts = {r['prompt_id']: r for r in U.read_jsonl(D1_PROMPTS)}
    records = {}
    for split in ('train', 'dev'):
        for f in sorted((base / 'record' / split).glob('*.jsonl')):
            for r in U.read_jsonl(f):
                records[r['prompt_id']] = r
    branches = {}
    for f in sorted((base / 'branch').glob('*.jsonl')):
        for b in U.read_jsonl(f):
            branches.setdefault(b['prompt_id'], []).append(b)
    done = done_keys(out_path)
    device = next(model.parameters()).device
    lm_head = model.lm_head
    counts = dict(prompts=0, branches=0, prefix_differs=0, ids_differ=0)
    with open(out_path, 'a') as f:
        for k, (pid, rec) in enumerate(sorted(records.items())):
            skey = f'strict|{pid}'
            if skey in done:
                continue
            if k % check_every == 0:
                others = gpu_others()
                if others:
                    return dict(stopped='gpu busy: ' + '; '.join(others), **counts)
                if budget.left() <= 0:
                    return dict(stopped='time budget', **counts)
            p = prompts[pid]['input_ids']
            if len(p) != rec['input_tokens'] or hashlib.sha256(np.asarray([p], dtype=np.int64).tobytes()).hexdigest() != rec['input_hash']:
                counts['ids_differ'] += 1
                continue
            P = len(p)
            out = rec['output_ids']
            brs = sorted(branches.get(pid, []), key=lambda b: -b['offset'])
            adm_offsets = sorted({int(b['offset']) for b in brs})
            need = max([FIRST_N] + [o + 1 for o in adm_offsets])
            need = min(need, len(out))
            ids = torch.tensor(p + out[:need], device=device)
            cache = DynamicCache()
            with torch.no_grad():
                h = model.model(input_ids=ids[None], past_key_values=cache, use_cache=True).last_hidden_state[0]
                n = min(FIRST_N, len(out))
                st = position_stats(torch, h[P - 1:P - 1 + n], lm_head, ids[P:P + n])
                nll = prompt_nll(torch, h[:P - 1], lm_head, ids[:P])
                # strict-prefix statistics at each admitted offset (the distribution the admission was taken from)
                at = {}
                if adm_offsets:
                    sel = torch.tensor([P - 1 + o for o in adm_offsets], device=device)
                    s2 = position_stats(torch, h[sel], lm_head, ids[sel + 1])
                    for i, o in enumerate(adm_offsets):
                        at[o] = {kk: s2[kk][i] for kk in s2}
                line = dict(key=skey, prompt_id=pid, input_tokens=P, n=n, prompt_nll=round(nll, 5), **st,
                            at_admission={str(o): v for o, v in at.items()})
                del h
                blines = []
                for b in brs:
                    o_adm = int(b['offset'])
                    bo = b['output_ids']
                    if bo[:o_adm] != out[:o_adm]:
                        counts['prefix_differs'] += 1
                        continue
                    starts = U.round_starts(b['acceptance_lengths'], P)
                    r = int(b['round'])
                    o_next = starts[r + 1] - P + 1  # first draft offset of round r + 1
                    end = min(len(bo), o_next + BRANCH_SPAN)
                    cont = bo[o_adm:end]
                    if not cont:
                        continue
                    cache.crop(P + o_adm)
                    x = torch.tensor(cont, device=device)[None]
                    hb = model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state[0]
                    nxt = torch.tensor(cont[1:] + [-1], device=device)
                    sb = position_stats(torch, hb, lm_head, nxt)
                    # sb[i] = distribution of offset o_adm + 1 + i
                    blines.append(dict(key=f'branch|{pid}|{b["cid"]}', prompt_id=pid, cid=int(b['cid']),
                                       round=r, offset=o_adm, first_stat_offset=o_adm + 1, o_next=int(o_next),
                                       **{kk: v[:-1] for kk, v in sb.items()}))
                    counts['branches'] += 1
            f.write(json.dumps(line) + '\n')
            for bl in blines:
                f.write(json.dumps(bl) + '\n')
            counts['prompts'] += 1
            del cache
            if counts['prompts'] % 100 == 0:
                f.flush()
                torch.cuda.empty_cache()
                log(f'd1: {counts["prompts"]} prompts, {counts["branches"]} branches, '
                    f'budget left {budget.left() / 60:.1f} min')
    return dict(stopped=None, **counts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--parts', nargs='+', default=['fullset-praj', 'fullset-3090', 'd1'],
                    choices=['fullset-praj', 'fullset-3090', 'd1'])
    ap.add_argument('--out-dir', default=str(U.STATS_DIR))
    ap.add_argument('--max-minutes', type=float, default=50.0)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args(argv)
    others = gpu_others()
    if others:
        log(f'SKIP: other compute processes on the GPU: {others}')
        return 3
    import torch
    from transformers import AutoTokenizer
    budget = Budget(a.max_minutes)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f'start, parts {a.parts}, budget {a.max_minutes} min')
    model = load_model(a.device)
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
    summary = dict(started=U.stamp(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__, parts={})
    t0 = time.time()
    for part in a.parts:
        tp = time.time()
        if part.startswith('fullset-'):
            res = run_fullset(part.split('-', 1)[1], model, tokenizer, out_dir / f'{part}.jsonl', budget)
        else:
            res = run_d1(model, out_dir / 'd1.jsonl', budget)
        res['minutes'] = round((time.time() - tp) / 60, 2)
        summary['parts'][part] = res
        log(f'{part}: {res}')
        if res.get('stopped'):
            break
    summary['finished'] = U.stamp()
    summary['gpu_minutes'] = round((time.time() - t0) / 60, 2)
    summary['peak_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    prev = out_dir / 'summary.json'
    hist = json.loads(prev.read_text()) if prev.is_file() else []
    hist = hist if isinstance(hist, list) else [hist]
    hist.append(summary)
    U.write_json(prev, hist)
    log(f'done: {summary}')
    stopped = [p for p, r in summary['parts'].items() if r.get('stopped')]
    return 3 if stopped else 0


if __name__ == '__main__':
    sys.exit(main())
