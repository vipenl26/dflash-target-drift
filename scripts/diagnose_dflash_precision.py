import common
import sys
sys.path.insert(0,str(common.ROOT/'third_party/dflash'))
from dflash import benchmark as b
from dflash.model import DFlashDraftModel,dflash_generate
import json,random
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

target=AutoModelForCausalLM.from_pretrained(common.BASE,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
draft=DFlashDraftModel.from_pretrained(common.DRAFT,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
tok=AutoTokenizer.from_pretrained(common.BASE)
b.CACHE_DIR=common.DATA/'dflash-cache'
random.seed(0)
row=b._limit_dataset(b.load_and_process_dataset('gsm8k'),1)[0]
ids=tok.encode(b._apply_chat_template(tok,[dict(role='user',content=row['turns'][0])],False),return_tensors='pt').to('cuda')
n=ids.shape[1]
mode='ar';observations={}
def hook(module,args,kwargs,out):
    positions=kwargs['position_ids'][0]
    if positions.numel()==1 and positions.item()<n:return
    for j,pos in enumerate(positions.tolist()):
        index=pos+1-n
        if index==21:
            z=out.logits[0,j].float()
            values,tokens=z.topk(5)
            observations[mode]=dict(tokens=tokens.tolist(),token_texts=[tok.decode([t]) for t in tokens.tolist()],logits=values.tolist(),top_gap=(values[0]-values[1]).item())
h=target.register_forward_hook(hook,with_kwargs=True)
ar=dflash_generate(draft,target,ids,128,[tok.eos_token_id],0.,block_size=1)
mode='dflash'
df=dflash_generate(draft,target,ids,128,[tok.eos_token_id],0.,block_size=16)
h.remove()
print(json.dumps(observations,indent=2))
common.write_json(common.ROOT/'artifacts/dflash-precision-diagnostic.json',observations)
