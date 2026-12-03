"""LLM judge: do two text continuations mean the same thing? (GPU, Qwen3-4B, one forward pass per row.)

Input: results/meaning-check/pairs.jsonl (scripts/meaning_pairs.py). Each row has `left` (the text before the
change), `a` (the strict continuation) and `b` (the continuation after one token was swapped).

Method:
1. Fill PROMPT with `left`, `a` and `b`. Put it in one user message. Apply the chat template of Qwen3-4B with
   enable_thinking=False and add_generation_prompt=True.
2. Do one forward pass (no generation). At the first assistant position, read the logit of the first token of
   "Same" and the logit of the first token of "Different". The script stops if these two tokens are the same.
3. score = logit_same - logit_diff. p_same = softmax over the two logits = sigmoid(score).

Speed: the rows are sorted by token length (longest first) and batched with left padding. Only the logits of the
last position are computed (logits_to_keep=1).

Output (--output): one JSON line per row with prompt_id, cid, score, p_same. The file is append-only and is
flushed after each batch. A restart skips the rows that are already in the file (key: prompt_id, cid). A truncated
last line is removed before the restart.

GPU rules (the 3090 is shared):
- Before the model load on cuda, the script reads the free GPU memory with nvidia-smi. If the free memory is less
  than --min-free-mib, the script stops with exit code 3.
- The script stops with exit code 4 if the last 20 lines of results/dspark-relax-3090/logs/chain.log show that the
  timed speed stage (or the exclusive gate before it) started. --allow-during-speed skips this check.
- The caching allocator is limited to --max-gib (default 10 GiB) so that the job cannot take memory from other jobs.

Run (full set):
  HF_HUB_OFFLINE=1 /home/vipen/.conda/envs/viplol/bin/python -u scripts/meaning_judge.py
Smoke:
  HF_HUB_OFFLINE=1 /home/vipen/.conda/envs/viplol/bin/python -u scripts/meaning_judge.py --limit 64 \
      --output results/meaning-check/judge-smoke.jsonl
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')

MODEL = '/home/vipen/Documents/viplol/models/Qwen3-4B'
INPUT = Path('results/meaning-check/pairs.jsonl')
OUTPUT = Path('results/meaning-check/judge.jsonl')
CHAIN_LOG = Path('results/dspark-relax-3090/logs/chain.log')

PROMPT = """Two versions of the same text differ from one point on.

Text before: «{left}»
Version A continues: «{a}»
Version B continues: «{b}»

Do Version A and Version B mean the same thing? Differences in wording, word order or style do not matter. A different number, variable, name, fact or logic step counts as different. Broken or ungrammatical text in one version counts as different.
Answer with one word: Same or Different."""

EXIT_LOW_MEMORY = 3
EXIT_SPEED_STAGE = 4


def stamp():
    """Local time; the system clock is IST."""
    return time.strftime('%Y-%m-%d %H:%M:%S IST')


def log(msg):
    print(f'[{stamp()}] {msg}', flush=True)


# ---------------------------------------------------------------------------
# Pure parts (tested in tests/test_meaning_judge.py without a GPU)
# ---------------------------------------------------------------------------

def build_prompt(row):
    """Fill the three fields of PROMPT. The values can contain braces; only the template is parsed."""
    return PROMPT.format(left=row['left'], a=row['a'], b=row['b'])


def row_key(row):
    return (row['prompt_id'], int(row['cid']))


def load_done(path):
    """Return the set of keys in the output file. Remove a truncated last line first (a crash during a write)."""
    path = Path(path)
    if not path.exists():
        return set()
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        cut = data.rfind(b'\n') + 1  # 0 when there is no full line
        with open(path, 'r+b') as f:
            f.truncate(cut)
        data = data[:cut]
    done = set()
    for line in data.decode('utf-8').splitlines():
        if line.strip():
            done.add(row_key(json.loads(line)))
    return done


def pending_rows(rows, done):
    return [r for r in rows if row_key(r) not in done]


def scores_from_logits(logit_same, logit_diff):
    """score = logit_same - logit_diff; p_same = softmax over the two = sigmoid(score). Inputs: float lists."""
    out = []
    for ls, ld in zip(logit_same, logit_diff):
        s = float(ls) - float(ld)
        p = 1.0 / (1.0 + math.exp(-s)) if s >= 0 else math.exp(s) / (1.0 + math.exp(s))
        out.append((s, p))
    return out


def first_token_ids(tok):
    """Return the first token id of "Same" and of "Different". Stop if they are the same token."""
    same = tok.encode('Same', add_special_tokens=False)
    diff = tok.encode('Different', add_special_tokens=False)
    if not same or not diff:
        raise SystemExit('the tokenizer gives no token for "Same" or "Different"')
    if same[0] == diff[0]:
        raise SystemExit(f'"Same" and "Different" start with the same token {same[0]}; the score is not defined')
    return same[0], diff[0], same, diff


SPEED_RE = re.compile(r'speed main|speed:|gate exit|full sets shard \d+ exit')
IDLE_RE = re.compile(r'chain end|gpu part end')


def speed_stage_started(lines):
    """True if the last 20 chain.log lines show the exclusive gate or the timed speed stage.

    A line with "speed main", "speed:", "gate exit" or "full sets shard N exit" means the full-set stage is done and
    the gate or the timed speed stage started. A later line with "chain end" or "gpu part end" means the GPU part
    stopped, so the GPU is free again.
    """
    state = False
    for line in lines[-20:]:
        if IDLE_RE.search(line):
            state = False
        elif SPEED_RE.search(line):
            state = True
    return state


def batches_by_length(rows, lengths, batch_size):
    """Sort the rows by token length (longest first) and cut them into batches. Returns lists of row indexes."""
    order = sorted(range(len(rows)), key=lambda i: -lengths[i])
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


# ---------------------------------------------------------------------------
# GPU checks
# ---------------------------------------------------------------------------

def free_mib(index):
    out = subprocess.run(['nvidia-smi', '-i', str(index), '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise SystemExit(f'nvidia-smi exit {out.returncode}: {(out.stderr or out.stdout).strip()[:200]}')
    return int(out.stdout.strip().splitlines()[0])


def check_chain_log(path):
    path = Path(path)
    if not path.exists():
        return
    lines = path.read_text(errors='replace').splitlines()
    if speed_stage_started(lines):
        log(f'{path}: the last 20 lines show the exclusive gate or the timed speed stage; do not share the GPU. '
            f'Stop (exit {EXIT_SPEED_STAGE}). Use --allow-during-speed to skip this check.')
        for line in lines[-5:]:
            print('  ' + line, flush=True)
        sys.exit(EXIT_SPEED_STAGE)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--input', type=Path, default=INPUT)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--limit', type=int, default=None, help='use only the first N input rows')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--min-free-mib', type=int, default=10000)
    p.add_argument('--max-gib', type=float, default=10.0, help='limit of the CUDA caching allocator (GiB)')
    p.add_argument('--allow-during-speed', action='store_true', help='skip the chain.log speed-stage check')
    p.add_argument('--model', default=MODEL)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rows = [json.loads(line) for line in open(args.input) if line.strip()]
    if args.limit is not None:
        rows = rows[:args.limit]
    done = load_done(args.output)
    todo = pending_rows(rows, done)
    log(f'input {args.input}: {len(rows)} rows; already in {args.output}: {len(rows) - len(todo)}; to do: {len(todo)}')
    if not todo:
        log('nothing to do')
        return 0

    on_cuda = args.device.startswith('cuda')
    if on_cuda:
        if not args.allow_during_speed:
            check_chain_log(CHAIN_LOG)
        index = int(args.device.split(':')[1]) if ':' in args.device else 0
        free = free_mib(index)
        if free < args.min_free_mib:
            log(f'free GPU memory {free} MiB is less than --min-free-mib {args.min_free_mib}; stop (exit {EXIT_LOW_MEMORY})')
            sys.exit(EXIT_LOW_MEMORY)
        log(f'free GPU memory {free} MiB (need {args.min_free_mib} MiB)')

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    same_id, diff_id, same_ids, diff_ids = first_token_ids(tok)
    log(f'"Same" -> {same_ids} first {same_id} {tok.decode([same_id])!r}; '
        f'"Different" -> {diff_ids} first {diff_id} {tok.decode([diff_id])!r}')

    texts = [tok.apply_chat_template([{'role': 'user', 'content': build_prompt(r)}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for r in todo]
    enc = [tok(t, add_special_tokens=False)['input_ids'] for t in texts]
    lengths = [len(e) for e in enc]
    log(f'prompt tokens: min {min(lengths)}, max {max(lengths)}, mean {sum(lengths) / len(lengths):.0f}')

    device = torch.device('cuda', index) if on_cuda else torch.device(args.device)
    if on_cuda:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gib * 2**30 / total), device)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                 local_files_only=True).to(device).eval()
    if on_cuda:
        log(f'model loaded: {torch.cuda.memory_allocated(device) / 2**30:.2f} GiB allocated')

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plan = batches_by_length(todo, lengths, args.batch_size)
    n_done, t0 = 0, time.time()
    with open(args.output, 'a') as out, torch.inference_mode():
        for bi, idx in enumerate(plan):
            width = max(lengths[i] for i in idx)
            ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for j, i in enumerate(idx):  # left padding: the last position is the first assistant position
                ids[j, width - lengths[i]:] = torch.tensor(enc[i])
                mask[j, width - lengths[i]:] = 1
            ids, mask = ids.to(device), mask.to(device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1, :]
            pair = logits[:, [same_id, diff_id]].float().cpu()
            if not torch.isfinite(pair).all():
                raise SystemExit(f'batch {bi}: logits are not finite')
            res = scores_from_logits(pair[:, 0].tolist(), pair[:, 1].tolist())
            for j, i in enumerate(idx):
                r = todo[i]
                out.write(json.dumps({'prompt_id': r['prompt_id'], 'cid': r['cid'],
                                      'score': round(res[j][0], 5), 'p_same': round(res[j][1], 6)}) + '\n')
            out.flush()
            n_done += len(idx)
            if bi % 50 == 0 or bi == len(plan) - 1:
                dt = time.time() - t0
                log(f'batch {bi + 1}/{len(plan)}: {n_done}/{len(todo)} rows, {n_done / dt:.1f} rows/s, width {width}')
    dt = time.time() - t0
    msg = f'done: {n_done} rows in {dt:.1f} s = {n_done / dt:.1f} rows/s (model load not counted)'
    if on_cuda:
        msg += f'; peak allocated {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB'
    log(msg)
    return 0


if __name__ == '__main__':
    sys.exit(main())
