"""Small GPU integration check of the real Qwen3/PEFT/DFlash APIs.

Uses random tiny models; validates plumbing, not model quality or speed.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import common
import json
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoConfig, AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from speculation import speculative

torch.manual_seed(42)
cfg=Qwen3Config(hidden_size=32,intermediate_size=64,num_hidden_layers=36,
    num_attention_heads=2,num_key_value_heads=1,head_dim=16,vocab_size=151936,
    max_position_embeddings=2048,eos_token_id=151645,pad_token_id=151645)
cfg._attn_implementation='sdpa'
target=Qwen3ForCausalLM(cfg).to(device='cuda',dtype=torch.bfloat16).eval()
ids=torch.tensor([[42,99,12,65]],device='cuda')
with torch.no_grad(): original=target(ids,output_hidden_states=True)
lora=get_peft_model(target,LoraConfig(**json.loads((common.ROOT/'configs/lora.json').read_text()))).eval()
names=[n for n,p in lora.named_parameters() if p.requires_grad]
assert len(names)==8
assert all(any(f'.layers.{i}.' in n for i in [34,35]) and '.lora_' in n for n in names)
with torch.no_grad():
    zero=lora(ids,output_hidden_states=True)
    assert torch.equal(original.logits,zero.logits)
    for n,p in lora.named_parameters():
        if 'lora_B' in n: p.normal_(std=0.005)
    adapted=lora(ids,output_hidden_states=True)
    for layer in [1,9,17,25,33]:
        assert torch.equal(original.hidden_states[layer+1],adapted.hidden_states[layer+1])
    with lora.disable_adapter(): reference=lora(ids)
    assert torch.equal(reference.logits,original.logits)
    assert not torch.equal(adapted.logits,reference.logits)
    base=reference.logits.float().log_softmax(-1)
    changed=adapted.logits.float().log_softmax(-1)
    kl=(base.exp()*(base-changed)).sum(-1).mean()
    assert torch.isfinite(kl) and kl>=-1e-6
    target=lora.merge_and_unload().float().eval()
# Load the real checkpoint's custom code with a tiny random drafter config.
dcfg=AutoConfig.from_pretrained(common.DRAFT,local_files_only=True)
for key,val in dict(hidden_size=32,intermediate_size=64,num_attention_heads=2,
                    num_key_value_heads=1,head_dim=16,max_position_embeddings=2048).items():
    setattr(dcfg,key,val)
dcfg._attn_implementation='sdpa'
draft=AutoModel.from_config(dcfg,trust_remote_code=True).to(device='cuda',dtype=torch.float32).eval()
for cap in [1,2,17,32]:
    with torch.inference_mode():
        ar=target.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=cap,do_sample=False,pad_token_id=151645,eos_token_id=151645)
        spec,trace=speculative(target,draft,ids,cap,torch.tensor([151645],device='cuda'))
    assert torch.equal(ar,spec), (cap,ar,spec)
# Force EOS as first new token, testing truncation and stop semantics.
with torch.inference_mode():
    stop=target(ids,logits_to_keep=1).logits[0,-1].argmax().item()
    ar=target.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=32,do_sample=False,pad_token_id=151645,eos_token_id=stop)
    spec,trace=speculative(target,draft,ids,32,torch.tensor([stop],device='cuda'))
assert torch.equal(ar,spec) and ar.shape[1]==ids.shape[1]+1
print('PASS: PEFT scope, zero adapter, frozen drafter features, adapter-disabled reference, KL, speculative caps and EOS')
# Exercise actual harness task loading/scoring against the cached revisions.
manager=TaskManager()
manifest=json.loads((common.DATA/'dataset-manifest.json').read_text())
revisions={v['repo']:v['revision'] for v in manifest.values()}
tasks=[]
for name in ['arc_challenge','hellaswag','winogrande','gsm8k']:
    tc=load_yaml(manager.task_index[name].yaml_path)
    tc['dataset_kwargs']=dict(tc.get('dataset_kwargs') or {},revision=revisions[tc['dataset_path']],cache_dir=str(common.DATA/'hf/datasets'))
    tasks.append(tc)
tokenizer=AutoTokenizer.from_pretrained(common.BASE,local_files_only=True)
lm=HFLM(pretrained=target,tokenizer=tokenizer,batch_size=1,max_length=1024,
        enable_thinking=False,think_end_token='</think>')
result=simple_evaluate(model=lm,tasks=tasks,limit=1,apply_chat_template=True,
    gen_kwargs=dict(do_sample=False,max_gen_toks=4),bootstrap_iters=0,log_samples=True,
    random_seed=42,numpy_random_seed=42,torch_random_seed=42,fewshot_random_seed=42)
assert set(result['results'])=={'arc_challenge','hellaswag','winogrande','gsm8k'}
print('PASS: all four harness tasks load and score (random tiny model; scores are not benchmark evidence)')
