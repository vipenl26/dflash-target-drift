"""Overnight 2026-10-29, agent B2, arm PA-delta4: target NLL of the text after the graded code answer (GPU).

For every HumanEval and MBPP prompt that both folders hold (same index and input hash), and for each of the two
folders (--arm-dir: PA-delta4; --ref-dir: the pinned delta-4 full set):

* ids = output tokens cut at the first stop id (vd_v1_correctness.cut_at_stop);
* answer end A = the token that holds the last character of the graded block (scripts/ov_cpu_post_answer.py
  code_ends "variant", closing fence without trailing white space; char_to_token); no graded block -> no tail;
* tail = ids[A + 1:];
* one forward pass of the ORIGINAL target (pinned Qwen3-4B, BF16, sdpa) on prompt + ids; NLL of each output token
  under the target (nats, float32 log-softmax).

Output JSON: one record per (arm, set, index): A, T (= len(ids)), tail_tokens, tail_nll_sum, output_nll_sum. The
summary (scripts/ov_b2_pa_summary.py) pools them. No code is executed.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import common
import vd_v1_fullset as VF  # sets the dflash path; prompts as the harness builds them
import vd_v1_correctness as C
import ov_cpu_post_answer as P

import torch

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CODE_SETS = ('humaneval', 'mbpp')


def stamp():
    now = dt.datetime.now(dt.timezone.utc)
    return f'{now:%Y-%m-%d %H:%M:%S} UTC / {now.astimezone(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def read_folder(path, name):
    out = {}
    for f in sorted(Path(path).glob(f'{name}.shard*of*.jsonl')):
        data = f.read_bytes()
        for raw in data[:data.rfind(b'\n') + 1].split(b'\n')[:-1]:
            r = json.loads(raw)
            out[r['index']] = r
    return out


def tail_offsets(name, ids, decode, row):
    """(A, graded end char) or (None, None)."""
    text = decode(ids)
    _, graded = P.code_ends(name, text, row)
    if graded is None:
        return None, None
    return P.char_to_token(decode, ids, graded), graded


@torch.no_grad()
def token_nll(model, prompt_ids, out_ids):
    """NLL (nats) of each output token under the model, float32."""
    if not out_ids:
        return []
    x = torch.tensor([list(prompt_ids) + list(out_ids)], device='cuda')
    n, T = len(prompt_ids), len(out_ids)
    h = model.model(x, use_cache=False).last_hidden_state[0, n - 1:n - 1 + T]
    lp = model.lm_head(h).float().log_softmax(-1)
    tgt = torch.tensor(out_ids, device='cuda')[:, None]
    return (-lp.gather(-1, tgt)[:, 0]).double().cpu().tolist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--arm-dir', required=True)
    p.add_argument('--ref-dir', default='results/vd-v1-fullset/delta-4-k1-m2-ledger')
    p.add_argument('--output', required=True)
    p.add_argument('--limit', type=int, help='first L indices per set (smoke)')
    a = p.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)  # noqa: E731  (as ov_cpu_post_answer)
    dirs = dict(arm=Path(a.arm_dir), ref=Path(a.ref_dir) if Path(a.ref_dir).is_absolute() else common.ROOT / a.ref_dir)
    model = AutoModelForCausalLM.from_pretrained(str(common.BASE), attn_implementation='sdpa',
                                                 dtype=torch.bfloat16).to('cuda:0').eval()
    records = []
    for name in CODE_SETS:
        turns, _ = VF.load_turns(name)
        prompts = {p['index']: p for p in VF.build_prompts(tok, name, turns, a.limit)}
        rows = C.load_rows(name)[0]
        recs = {k: read_folder(d, name) for k, d in dirs.items()}
        common_idx = sorted(set(recs['arm']) & set(recs['ref']) & set(prompts))
        log(f'{name}: {len(common_idx)} prompts in both folders')
        for i in common_idx:
            pr = prompts[i]
            for side in ('arm', 'ref'):
                r = recs[side][i]
                if r['input_hash'] != pr['input_hash']:
                    raise SystemExit(f'{name} {i}: input hash of {dirs[side]} differs from the prompt')
                ids, completed = C.cut_at_stop(r['output_ids'])
                A, graded = tail_offsets(name, ids, decode, rows[i])
                nll = token_nll(model, pr['input_ids'][0].tolist(), ids)
                tail = nll[A + 1:] if A is not None else []
                records.append(dict(side=side, folder=str(dirs[side]), dataset=name, index=i, A=A, graded_end_char=graded,
                                    T=len(ids), completed=completed, tail_tokens=len(tail), tail_nll_sum=float(sum(tail)),
                                    output_nll_sum=float(sum(nll))))
        log(f'{name}: done')
    out = dict(kind='ov-b2-pa-tail-nll', time=stamp(), arm_dir=str(dirs['arm']), ref_dir=str(dirs['ref']),
               model=common.model_source('Qwen3-4B'), limit=a.limit,
               definition='tail = output tokens (cut at the first stop id) after the token holding the last character '
                          'of the graded block (ov_cpu_post_answer.code_ends variant); NLL under the original target',
               records=records)
    common.write_json(Path(a.output), out)
    for side in ('arm', 'ref'):
        rs = [r for r in records if r['side'] == side]
        tt = sum(r['tail_tokens'] for r in rs)
        log(f'{side}: {len(rs)} outputs, {tt} tail tokens, mean tail NLL '
            f'{(sum(r["tail_nll_sum"] for r in rs) / tt) if tt else float("nan"):.4f} nats/token')
    return 0


if __name__ == '__main__':
    sys.exit(main())
