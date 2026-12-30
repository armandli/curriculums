import torch, torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers; print(transformers.__version__)
name = "HuggingFaceTB/SmolLM2-135M"
model = AutoModelForCausalLM.from_pretrained(name).eval()
tok=AutoTokenizer.from_pretrained(name)
from datasets import load_dataset
d=load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="test")
ids=tok("".join(d["text"]),return_tensors="pt").input_ids[0]; ids=ids[:32*256].view(32,256)
def loss():
    with torch.no_grad(): return model(ids,labels=ids,use_cache=False).loss.item()
print("base",loss()); L=list(model.model.layers)
for a,b in ((12,16),(3,29),(0,1),(11,19)):
    model.model.layers=nn.ModuleList(L[:a]+L[a:b]*2+L[b:]); model.config.num_hidden_layers=len(model.model.layers); print(a,b-1,round(loss(),3))
