"""DSpark + Qwen3-4B smoke check on the 3090 (correctness and rounds only, no timing).

For each prompt: plain greedy decoding of the target (reference), greedy
DSpark speculative decoding, and greedy DFlash-b16 speculative decoding.
Reports: token-identical outputs vs the reference (lossless check), tokens
committed per target round (tau, the speed proxy), DSpark per-position
acceptance, and the mean confidence-head value on accepted vs rejected drafts.

Prompts: DeepSpec's own eval files (third_party/deepspec/eval_datasets), the
first --per-set rows of each set, non-thinking chat template (as DeepSpec eval
and scripts/benchmark_speculation.py). Wall time is not measured: run timing
only in an exclusive GPU window.
"""
import common
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel

from dspark_model import load_dspark
from dspark_speculation import speculative_dspark
from speculation import speculative

p = argparse.ArgumentParser()
p.add_argument('--dspark', default=str(common.MODELS / 'dspark_qwen3_4b_block7'))
p.add_argument('--sets', default='gsm8k,math500,humaneval,mt-bench')
p.add_argument('--per-set', type=int, default=3)
p.add_argument('--max-new-tokens', type=int, default=512)
p.add_argument('--skip-dflash', action='store_true')
p.add_argument('--output', required=True)
a = p.parse_args()

target, tok = common.load_target()
dspark = load_dspark(a.dspark, device='cuda:0')
dflash = None
if not a.skip_dflash:
    dflash = AutoModel.from_pretrained(common.DRAFT, local_files_only=True, trust_remote_code=True,
                                       torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                       device_map={'': 'cuda:0'}).eval().requires_grad_(False)
eot = target.generation_config.eos_token_id
eot = [eot] if isinstance(eot, int) else list(eot)
eos = torch.tensor(eot, device='cuda')
data = common.ROOT / 'third_party' / 'deepspec' / 'eval_datasets'


def first_diff(x, y):
    n = min(x.shape[1], y.shape[1])
    d = (x[0, :n] != y[0, :n]).nonzero()
    return int(d[0]) if len(d) else (None if x.shape[1] == y.shape[1] else n)


def summary(blocks):
    rounds = len(blocks)
    committed = sum(b['committed_tokens'] for b in blocks)
    return dict(rounds=rounds, committed=committed, tau=committed / max(rounds, 1),
                mean_accepted=sum(b['accepted_draft_tokens'] for b in blocks) / max(rounds, 1))


records = []
for name in a.sets.split(','):
    rows = [json.loads(l) for l in (data / f'{name}.jsonl').read_text().splitlines() if l.strip()][:a.per_set]
    for i, row in enumerate(rows):
        ids = tok.apply_chat_template([dict(role='user', content=row['turns'][0])], tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False,
                                      return_tensors='pt').to('cuda')
        n = ids.shape[1]
        with torch.inference_mode():
            ref = target.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new_tokens,
                                  do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=eot)
            out_s, blocks_s = speculative_dspark(target, dspark, ids, a.max_new_tokens, eos, keep_confidence=True)
            rec = dict(set=name, index=i, prompt_tokens=n, ref_new_tokens=ref.shape[1] - n,
                       dspark=dict(identical=torch.equal(ref, out_s), first_diff=first_diff(ref, out_s), **summary(blocks_s)),
                       dspark_blocks=blocks_s)
            if dflash is not None:
                out_f, blocks_f = speculative(target, dflash, ids, a.max_new_tokens, eos)
                rec['dflash'] = dict(identical=torch.equal(ref, out_f), first_diff=first_diff(ref, out_f), **summary(blocks_f))
        records.append(rec)
        msg = f"{name}[{i}] new={rec['ref_new_tokens']} dspark tau={rec['dspark']['tau']:.2f} same={rec['dspark']['identical']}"
        if dflash is not None:
            msg += f" | dflash tau={rec['dflash']['tau']:.2f} same={rec['dflash']['identical']}"
        print(msg, flush=True)


def pooled(key):
    rs = [r[key] for r in records if key in r]
    if not rs:
        return None
    return dict(prompts=len(rs), identical=sum(r['identical'] for r in rs),
                tau=sum(r['committed'] for r in rs) / sum(r['rounds'] for r in rs))


k = dspark.block_size
reach = [0] * k
acc = [0] * k
conf_acc, conf_rej = [], []
for r in records:
    for b in r['dspark_blocks']:
        for j in range(k):
            reach[j] += 1 if j <= b['accepted_draft_tokens'] else 0
            acc[j] += 1 if j < b['accepted_draft_tokens'] else 0
        c = b.get('confidence') or []
        conf_acc += c[:b['accepted_draft_tokens']]
        if b['accepted_draft_tokens'] < k:
            conf_rej.append(c[b['accepted_draft_tokens']])
result = dict(
    note='Correctness and rounds only, no timing. tau = committed tokens per target round (includes the bonus token).',
    dspark_source=common.model_source('dspark_qwen3_4b_block7'),
    deepspec_revision=json.loads((common.ROOT / 'configs/deepspec-source.json').read_text())['revision'],
    args=vars(a),
    dspark=pooled('dspark'), dflash=pooled('dflash'),
    dspark_position_acceptance=[acc[j] / reach[j] if reach[j] else None for j in range(k)],
    dspark_confidence=dict(mean_on_accepted=sum(conf_acc) / max(len(conf_acc), 1), n_accepted=len(conf_acc),
                           mean_on_first_rejected=sum(conf_rej) / max(len(conf_rej), 1), n_rejected=len(conf_rej)),
    records=records,
)
common.write_json(a.output, result)
print(json.dumps({x: result[x] for x in ('dspark', 'dflash', 'dspark_position_acceptance', 'dspark_confidence')}, indent=1))
