"""Replay identical open-loop arrivals. Records client-observed token times in seconds."""
import argparse
import asyncio
import json
import math
import random
import statistics
import time
from pathlib import Path
import httpx


def p95(xs):
    return sorted(xs)[math.ceil(.95*len(xs))-1]


async def request(client, base, ids, output, engine='majian'):
    start=time.perf_counter()
    ticks=[]
    token_ids=[]
    if engine=='majian':
        url=base+'/replay'
        payload=dict(ids=ids,max_tokens=output)
    else:
        url=base+'/v1/completions'
        payload=dict(model='qwen',prompt=ids,max_tokens=output,temperature=0,ignore_eos=True,stream=True,return_token_ids=True)
    async with client.stream('POST',url,json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if engine=='majian' and line:
                event=json.loads(line)
                if event['type']=='error':
                    raise RuntimeError(event)
                if event['type']=='token':
                    token_ids.append(event['id'])
                    ticks.append(time.perf_counter()-start)
            if engine=='vllm' and line.startswith('data: ') and line!='data: [DONE]':
                entry=json.loads(line[6:])['choices'][0]
                for tok in entry.get('token_ids') or []:
                    token_ids.append(tok)
                    ticks.append(time.perf_counter()-start)
    if len(ticks)!=output:
        raise RuntimeError(f'Expected {output} tokens, got {len(ticks)}')
    return dict(input=len(ids),tokens=token_ids,times=ticks,ttft=ticks[0],
                max_gap=max((b-a for a,b in zip(ticks,ticks[1:])),default=0))


def prompt(rng,n):
    return [rng.randrange(1000,30000) for _ in range(n)]


async def run(a):
    async with httpx.AsyncClient(timeout=180,trust_env=False) as client:
        await request(client,a.url,prompt(random.Random(321),2048),8,a.engine)
        reports=[]
        for repeat in range(a.repeats):
            rng=random.Random(182+repeat)
            jobs=[]
            t0=time.perf_counter()
            for i in range(a.requests):
                await asyncio.sleep(max(0,t0+i*a.interval-time.perf_counter()))
                n=2048 if i%3==1 else 64
                jobs.append(asyncio.create_task(request(client,a.url,prompt(rng,n),a.output,a.engine)))
            rows=await asyncio.gather(*jobs)
            elapsed=time.perf_counter()-t0
            short=[r for r in rows if r['input']==64]
            long=[r for r in rows if r['input']==2048]
            metrics=dict(short_ttft_ms=p95([r['ttft'] for r in short])*1000,
                         long_ttft_ms=p95([r['ttft'] for r in long])*1000,
                         stall_ms=p95([r['max_gap'] for r in rows])*1000,
                         goodput=sum(r['ttft']<=a.first and r['max_gap']<=a.gap for r in rows)/elapsed,
                         output_tps=len(rows)*a.output/elapsed)
            reports.append(dict(metrics=metrics,rows=rows,seconds=elapsed))
        summary={k:round(statistics.median(x['metrics'][k] for x in reports),3) for k in reports[0]['metrics']}
        print(json.dumps(summary))
        Path(a.out).write_text(json.dumps(dict(config=vars(a),summary=summary,runs=reports)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8765')
    p.add_argument('--engine',choices=['majian','vllm'],default='majian')
    p.add_argument('--requests',type=int,default=12)
    p.add_argument('--output',type=int,default=48)
    p.add_argument('--interval',type=float,default=.09)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--first',type=float,default=2)
    p.add_argument('--gap',type=float,default=.15)
    p.add_argument('--out',required=True)
    asyncio.run(run(p.parse_args()))
