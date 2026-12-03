"""Score the DSpark ladder text with the original target (2026-11-24, docs/dspark-ladder-plan-2026-11-24.md, step 3).

For each row of <data root>/<run>/arms/<arm>.jsonl: one forward pass of the pinned Qwen3-4B (no adapter) on
prompt + output. Per row:
  nll_mean           mean negative log-likelihood (nats per token) of all output tokens
  nll_drafter_only   mean NLL of the drafter-only tokens (None when the row has none)
  rare_rate          share of output tokens with target probability below 0.001
Output: <data root>/<run>/scores.jsonl (one line per (arm, id)); resume skips the pairs that are in the file.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from dspark_ladder import read_jsonl, log, RUN  # noqa: E402

RARE_P = 1e-3


def row_scores(token_logp, drafter_only_positions):
    """token_logp: list of log p(output token t) under the target. Returns the three numbers of the docstring."""
    n = len(token_logp)
    if not n:
        return dict(nll_mean=None, nll_drafter_only=None, rare_rate=None, n_drafter_only=0)
    pos = [p for p in drafter_only_positions if 0 <= p < n]
    rare = math.log(RARE_P)
    return dict(nll_mean=round(-sum(token_logp) / n, 5),
                nll_drafter_only=round(-sum(token_logp[p] for p in pos) / len(pos), 5) if pos else None,
                rare_rate=round(sum(1 for x in token_logp if x < rare) / n, 5), n_drafter_only=len(pos))


def output_logp(model, prompt_ids, output_ids, chunk=512):
    """log p of each output token given everything before it (one forward pass, the softmax in chunks)."""
    import torch
    device = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids) + list(output_ids)], dtype=torch.long, device=device)
    n, m = len(prompt_ids), len(output_ids)
    with torch.inference_mode():
        hidden = model.model(input_ids=ids).last_hidden_state[0]
        out = []
        for s in range(0, m, chunk):
            h = hidden[n - 1 + s:n - 1 + min(s + chunk, m)]
            logp = model.lm_head(h).float().log_softmax(-1)
            tgt = ids[0, n + s:n + min(s + chunk, m)]
            out.extend(logp.gather(-1, tgt[:, None])[:, 0].tolist())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data-root', default=str(common.DATA))
    p.add_argument('--run', default=RUN)
    p.add_argument('--source-run', default='dflash5-free-pilot-v1')
    a = p.parse_args(argv)
    run = Path(a.data_root) / a.run
    prompts = {r['id']: r for r in read_jsonl(Path(a.data_root) / a.source_run / 'prompts.jsonl')}
    out_path = run / 'scores.jsonl'
    done = {(r['arm'], r['id']) for r in read_jsonl(out_path)}
    files = sorted((run / 'arms').glob('*.jsonl'))
    if not files:
        raise SystemExit(f'no arm files in {run / "arms"} (run the merge first)')
    import dr_v1_collect as C
    model = C.load_target_only()
    n = 0
    with open(out_path, 'a') as f:
        for path in files:
            for r in read_jsonl(path):
                if (r['arm'], r['id']) in done:
                    continue
                lp = output_logp(model, prompts[r['id']]['input_ids'], r['output_ids'])
                rec = dict(arm=r['arm'], id=r['id'], **row_scores(lp, r['drafter_only_positions']))
                f.write(json.dumps(rec) + '\n')
                f.flush()
                n += 1
                if n % 50 == 0:
                    log(f'scored {n} rows')
    log(f'scored {n} new rows -> {out_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
