"""GPU parity check before the DSpark rollouts (2026-11-23, docs/dspark-rollouts-plan-2026-11-23.md, section 6).

On the first N train prompts of a source run (default dflash5-free-pilot-v1), greedy, cap --max-new-tokens:
  A = speculative_dspark (the 20 Nov decoder of the GPU smoke, section 26 of the catalog);
  B = dspark_generate with no hook (the new decoder of the rollouts);
  C = dspark_generate with a strict AdmissionHook (the hook path of the collector).
Pass when, on every prompt, B == C token for token with the same accept counts, and A is B without the last
bonus token (A leaves it out) with the same accept counts on the common rounds. The models load as the collector
loads them (dr_v1_collect.load_dspark_pair: pinned target, DSpark with the shared embedding).

usage: python scripts/dspark_rollout_parity.py [--prompts 8] [--max-new-tokens 512] --out <json>
Exit code 0 = pass, 1 = a difference (the JSON names the prompt and the first different position).
"""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--source-run', default='dflash5-free-pilot-v1')
    p.add_argument('--drafter', default=str(common.MODELS / 'dspark_qwen3_4b_block7'))
    p.add_argument('--prompts', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    import torch
    import admission as ADM
    import dr_v1_collect as C
    from dspark_speculation import dspark_generate, speculative_dspark

    rows = [json.loads(x) for x in (common.DATA / a.source_run / 'prompts.jsonl').read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r['partition'] == 'train'][:a.prompts]
    target, draft = C.load_dspark_pair(a.drafter)
    stops = list(C.STOP_IDS)
    eos = torch.tensor(stops, device='cuda:0')
    results, ok = [], True
    for r in rows:
        ids = torch.tensor([r['input_ids']], device='cuda:0')
        n = ids.shape[1]
        t = time.perf_counter()
        out_a, blocks = speculative_dspark(target, draft, ids, a.max_new_tokens, eos)
        ta = time.perf_counter() - t
        t = time.perf_counter()
        res_b = dspark_generate(draft, target, ids, a.max_new_tokens, stops, 0.0, return_stats=True)
        tb = time.perf_counter() - t
        hook = ADM.AdmissionHook(ADM.AdmissionConfig.strict())
        res_c = dspark_generate(draft, target, ids, a.max_new_tokens, stops, 0.0, return_stats=True, admission=hook)
        A = out_a[0, n:].tolist()
        B = res_b.output_ids[0, n:].tolist()
        Cc = res_c.output_ids[0, n:].tolist()
        acc_a = [b['committed_tokens'] for b in blocks]
        m = min(len(acc_a), len(res_b.acceptance_lengths))
        checks = dict(b_equals_c=B == Cc and res_b.acceptance_lengths == res_c.acceptance_lengths,
                      a_prefix_of_b=B[:len(A)] == A and len(B) - len(A) in (0, 1),
                      a_rounds_equal=acc_a[:m] == res_b.acceptance_lengths[:m])
        good = all(checks.values())
        ok &= good
        results.append(dict(prompt_id=r['id'], tokens=len(B), rounds=len(res_b.acceptance_lengths),
                            tokens_per_round=round(sum(res_b.acceptance_lengths) / max(len(res_b.acceptance_lengths), 1), 3),
                            seconds_a=round(ta, 2), seconds_b=round(tb, 2), first_diff_b_c=first_diff(B, Cc),
                            first_diff_a_b=first_diff(A, B[:len(A)]), **checks, ok=good))
        print(f"{dt.datetime.now(IST):%H:%M:%S} IST {r['id'][:44]} tokens={len(B)} ok={good} {checks}", flush=True)
    summary = dict(ok=ok, prompts=len(rows), max_new_tokens=a.max_new_tokens, source_run=a.source_run,
                   drafter=a.drafter, host=__import__('socket').gethostname(), gpu=torch.cuda.get_device_name(0),
                   finished_ist=dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'), results=results)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1) + '\n')
    print(f'parity {"PASS" if ok else "FAIL"}: {sum(x["ok"] for x in results)}/{len(results)} prompts -> {a.out}', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
