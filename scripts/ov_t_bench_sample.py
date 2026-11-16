"""Overnight 2026-10-29: micro-benchmark of HF sampling settings (per-step time), for the sampler choice."""
import json, sys, time
import torch
import common
import vd_v1_fullset as F
from transformers import AutoTokenizer, GenerationConfig

rows = [json.loads(l) for l in open(sys.argv[1])]
tok = AutoTokenizer.from_pretrained(str(common.BASE))
target, drafter = F.load_models()
del drafter
torch.cuda.empty_cache()

def run(n_prompts, steps, cache_impl):
    rs = (rows * 10)[:n_prompts]
    width = max(len(r['input_ids']) for r in rs)
    ids = torch.full((len(rs), width), 151643, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, r in enumerate(rs):
        n = len(r['input_ids']); ids[i, width - n:] = torch.tensor(r['input_ids']); att[i, width - n:] = 1
    cfg = GenerationConfig(do_sample=True, temperature=0.8, top_p=1.0, top_k=0, max_new_tokens=steps, min_new_tokens=steps,
                           num_return_sequences=8, eos_token_id=[151645, 151643], pad_token_id=151643)
    if cache_impl:
        cfg.cache_implementation = cache_impl
    torch.cuda.synchronize(); t = time.time()
    with torch.inference_mode():
        out = target.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), generation_config=cfg, use_model_defaults=False)
    torch.cuda.synchronize(); dt_ = time.time() - t
    print(json.dumps(dict(prompts=n_prompts, seqs=n_prompts * 8, steps=steps, cache=cache_impl, seconds=round(dt_, 2),
                          ms_per_step=round(1000 * dt_ / steps, 1), peak=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)

run(16, 32, None)
run(16, 256, None)
run(16, 256, 'static')
run(32, 256, None)
run(32, 256, 'static')
run(4, 256, None)
