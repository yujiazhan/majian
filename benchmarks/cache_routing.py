"""Two-replica open-loop routing comparison. Launch one service per policy."""
import argparse
import asyncio
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
from benchmarks.replay import p95, prompt, request


async def run(args):
    base=f'http://127.0.0.1:{args.port}'
    results=[]
    async with httpx.AsyncClient(timeout=180,trust_env=False) as client:
        async def health():
            response=await client.get(base+'/health')
            response.raise_for_status()
            return response.json()

        # Readiness includes the model on both workers. Independently warm kernels.
        for _ in range(150):
            try:
                state=await health()
                if not all(state['alive']):
                    raise RuntimeError('worker exited')
                if len(state['ready'])==2:
                    break
            except httpx.ConnectError:
                pass
            await asyncio.sleep(2)
        else:
            raise TimeoutError('replicas did not become ready')
        await asyncio.gather(*(request(client,base,prompt(random.Random(j),1024),8) for j in range(4)))
        for repeat in range(args.repeats):
            for scenario in ('independent','shared','burst'):
                rng=random.Random(f'{scenario}-{repeat}')
                prefixes=[prompt(rng,1536) for _ in range(4)]
                def make(i):
                    if scenario=='independent':
                        return prompt(rng,1600)
                    return prefixes[i%4 if scenario=='shared' else 0]+prompt(rng,64)
                # Populate prefix caches through natural routing before each timed run.
                for j in range(4):
                    await request(client,base,make(j),1)
                before=await health()
                arrivals=[make(i) for i in range(12)]
                start=time.perf_counter()
                work=[]
                for i,ids in enumerate(arrivals):
                    due=i*.09 if scenario!='burst' else (i//6)*.14
                    await asyncio.sleep(max(0,start+due-time.perf_counter()))
                    work.append(asyncio.create_task(request(client,base,ids,32)))
                rows=await asyncio.gather(*work)
                elapsed=time.perf_counter()-start
                after=await health()
                delta=lambda key:sum(after[key])-sum(before[key])
                computed,reused=delta('computed'),delta('reused')
                assert computed+reused==len(rows)*1600,(computed,reused)
                results.append(dict(scenario=scenario,repeat=repeat,rows=rows,
                                    computed=computed,reused=reused,ttft_ms=p95([r['ttft'] for r in rows])*1000,
                                    gap_ms=p95([r['max_gap'] for r in rows])*1000,
                                    goodput=sum(r['ttft']<=2 and r['max_gap']<=.15 for r in rows)/elapsed))
    Path(args.out).write_text(json.dumps(dict(policy=args.policy,groups=args.groups,runs=results)))
    for scenario in ('independent','shared','burst'):
        rows=[r for r in results if r['scenario']==scenario]
        print(args.policy,scenario,{k:round(statistics.median(r[k] for r in rows),2)
                                    for k in ('computed','reused','ttft_ms','gap_ms','goodput')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--groups',default='0/1')
    parser.add_argument('--port',type=int,default=8780)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--policy',required=True,choices=['round-robin','tokens','cache','cache-load'])
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    with open(Path(args.out).with_suffix('.log'),'w') as log:
        proc=subprocess.Popen(['./run.sh','--groups',args.groups,'--routing',args.policy,'--port',str(args.port),
                               '--chunk','768','--cuda-graph','--benchmark','--routing-metrics'],stdout=log,stderr=subprocess.STDOUT)
        try:
            asyncio.run(run(args))
        finally:
            proc.terminate()
            proc.wait(timeout=120)
