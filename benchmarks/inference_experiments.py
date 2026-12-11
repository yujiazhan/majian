"""Replay the same greedy workload for each independently selectable optimization."""
import argparse
import asyncio
import json
import statistics
import subprocess
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer
from benchmarks.replay import request, p95

CONFIGS = {
    "dense": [], "int8": ["--compression","int8"], "int4": ["--compression","int4"],
    "svd512": ["--compression","svd","--rank","512"],
    "batch-ipc": ["--batch-ipc"], "batch3ms": ["--batch-wait-ms","3"], "lookup4": ["--spec-tokens","4"],
}
QUESTIONS = [
    "Explain why the sky appears blue in one sentence.",
    "What does a Python dictionary store?",
    "请用一句话说明什么是缓存。",
    "List the first ten positive integers separated by commas.",
    "Repeat this exact sentence twice: The red fox jumps over the blue gate.",
    "Continue this pattern: red blue green red blue green red blue green",
    "Complete the list: one two three one two three one two three",
    "Repeat exactly: def add(x, y): return x + y",
]


async def measure(args, tokenizer):
    base=f'http://127.0.0.1:{args.port}'
    prompts=[]
    for question in QUESTIONS:
        ids=tokenizer.apply_chat_template([dict(role='user',content=question)],tokenize=True,
            add_generation_prompt=True,enable_thinking=False,return_dict=False)
        prompts.append(ids)
    async with httpx.AsyncClient(timeout=180,trust_env=False) as client:
        for _ in range(240):
            try:
                state=(await client.get(base+'/health')).json()
                if not all(state['alive']):
                    raise RuntimeError("worker exited; see service log")
                if state['ready']:
                    break
            except httpx.ConnectError:
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError("worker startup")
        await request(client,base,prompts[0],8)
        # Warm the batched execution paths before timing the repetitions.
        await asyncio.gather(*(request(client,base,p,8) for p in prompts))
        before=(await client.get(base+'/health')).json()['metrics']
        runs=[]
        for _ in range(args.repeats):
            start=time.perf_counter()
            single=[await request(client,base,p,32) for p in prompts]
            single_secs=time.perf_counter()-start
            start=time.perf_counter()
            burst=await asyncio.gather(*(request(client,base,p,32) for p in prompts))
            burst_secs=time.perf_counter()-start
            runs.append(dict(single=[r['tokens'] for r in single],burst=[r['tokens'] for r in burst],
                             single_tps=256/single_secs,burst_tps=256/burst_secs,
                             burst_ttft_ms=1000*p95([r['ttft'] for r in burst])))
        final=(await client.get(base+'/health')).json()
        stats={k:final['metrics'][k]-v for k,v in before.items()}
        summary={k:round(statistics.median(r[k] for r in runs),2)
                 for k in ('single_tps','burst_tps','burst_ttft_ms')}
        return dict(summary=summary,metrics=stats,down_bytes=final['down_projection_bytes']['0'],runs=runs)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--model',default='models/Qwen3-4B')
    parser.add_argument('--port',type=int,default=8791)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--modes',nargs='+',choices=CONFIGS,default=list(CONFIGS))
    args=parser.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    Path('results').mkdir(exist_ok=True)
    for mode in args.modes:
        with open(f'results/inference-{mode}.log','w') as log:
            cmd=['./run.sh','--groups',args.gpu,'--model',args.model,'--port',str(args.port),
                 '--chunk','768','--cuda-graph','--benchmark','--no-batch-ipc',*CONFIGS[mode]]
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            try:
                result=asyncio.run(measure(args,tokenizer))
                Path(f'results/inference-{mode}.json').write_text(json.dumps(result))
                print(mode,result['summary'],result['metrics'],flush=True)
            finally:
                proc.terminate()
                proc.wait(timeout=90)

if __name__=='__main__':
    main()
