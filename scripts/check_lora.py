"""Validate the adapter scope without training; optionally save a zero-update adapter."""
import common
import argparse
import json
from peft import LoraConfig, get_peft_model

p=argparse.ArgumentParser()
p.add_argument('--save',help='Save an untrained adapter for evaluation smoke tests')
a=p.parse_args()
model,tokenizer=common.load_target()
config=LoraConfig(**json.loads((common.ROOT/'configs/lora.json').read_text()))
model=get_peft_model(model,config)
trainable=[(n,p.numel()) for n,p in model.named_parameters() if p.requires_grad]
assert len(trainable)==8, trainable
assert all(any(f'.layers.{i}.' in n for i in (34,35)) and
           any(f'.{m}.' in n for m in ('o_proj','down_proj')) and '.lora_' in n
           for n,_ in trainable),trainable
print(json.dumps(dict(trainable_parameters=sum(n for _,n in trainable),parameters=trainable),indent=2))
if a.save:
    model.save_pretrained(a.save)
    print('Saved untrained adapter:',a.save)
