"""Small teacher-forced diagnostic on fixed completions; no corpus-level quality claim."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from nanovllm.layers.compression import configure_down_projections

CASES = [
    ("def increment(x):\n", "    return x + 1\n"),
    ("for i in range(3):\n", "    print(i)\n"),
    ("A dictionary maps keys", " to values."),
    ("The capital of France is", " Paris."),
    ("One plus one equals", " two."),
    ("The sequence is 1, 2, 3,", " 4, 5, 6."),
    ("缓存可以减少", "重复计算。"),
    ("水在标准大气压下的沸点是", "一百摄氏度。"),
]


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='models/Qwen3-4B')
    p.add_argument('--rank',type=int,default=512)
    a=p.parse_args()
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    prose=[(tok.encode(p,add_special_tokens=False),tok.encode(t,add_special_tokens=False))
           for p,t in CASES]
    code=[]
    for path in ('nanovllm/engine/scheduler.py','nanovllm/models/qwen3.py',
                 'nanovllm/engine/block_manager.py','app/retrieval.py'):
        ids=tok.encode(Path(path).read_text(),add_special_tokens=False)
        for start in range(0,min(len(ids)-128,768),128):
            code.append((ids[start:start+64],ids[start+64:start+128]))
    reference={}
    report={}
    for mode in ('none','int4','int8','svd'):
        model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,
                  attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
        before,after=configure_down_projections(model,mode,a.rank)
        report[mode]=dict(down_projection_bytes=[before,after])
        for name,samples in [('completions',prose),('code',code)]:
            preds=[]
            total_loss=0.
            for context,target in samples:
                ids=torch.tensor([context+target],device='cuda')
                logits=model(ids).logits[0,len(context)-1:-1].float()
                total_loss+=F.cross_entropy(logits,ids[0,len(context):],reduction='sum').item()
                preds.extend(logits.argmax(-1).tolist())
            if mode=='none':
                reference[name]=preds
            report[mode][name]=dict(tokens=len(preds),target_nll=total_loss/len(preds),
                              top1_agreement=sum(x==y for x,y in zip(preds,reference[name])))
        print(mode,report[mode],flush=True)
        del model
        torch.cuda.empty_cache()
    Path('results/compression-quality.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
