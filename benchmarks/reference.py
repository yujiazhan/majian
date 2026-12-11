"""Compare a stream of greedy token IDs to an independent Transformers implementation."""
import argparse
import asyncio
import json
from pathlib import Path
import httpx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmarks.replay import request


async def main(a):
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    phrase=tok.encode('def schedule(request):\n    return request\n',add_special_tokens=False)
    rows=[]
    async with httpx.AsyncClient(timeout=180,trust_env=False) as c:
        for length in (31,255,256,257,513):
            ids=(phrase*(length//len(phrase)+1))[:length]
            got=await request(c,a.url,ids,6)
            actual=got['tokens']
            with torch.inference_mode():
                scores=model(torch.tensor([ids+actual[:-1]],device='cuda')).logits[0,length-1:].float()
                top=scores.topk(2,dim=-1)
            expected=top.indices[:,0].tolist()
            rows.append(dict(length=length,actual=actual,expected=expected,
                             hits=sum(x==y for x,y in zip(expected,actual)),margin=(top.values[:,0]-top.values[:,1]).tolist()))
    Path(a.out).write_text(json.dumps(rows))
    print('matching greedy tokens:',sum(r['hits'] for r in rows),'/',sum(len(r['actual']) for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--url',default='http://127.0.0.1:8765')
    p.add_argument('--model',default='models/Qwen3-4B')
    p.add_argument('--out',required=True)
    asyncio.run(main(p.parse_args()))
