"""Replay known greedy sequences concurrently across different graph batch sizes."""
import argparse
import asyncio
import json
from pathlib import Path
import httpx
from transformers import AutoTokenizer
from benchmarks.replay import request


async def main(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    phrase = tokenizer.encode('def schedule(request):\n    return request\n', add_special_tokens=False)
    reference = json.loads(Path(args.reference).read_text())
    results = []
    async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
        for count in [1, 3, 5, 9]:
            cases = [reference[i % len(reference)] for i in range(count)]
            pending = []
            for case in cases:
                length = case['length']
                ids = (phrase * (length // len(phrase) + 1))[:length]
                pending.append(request(client, args.url, ids, len(case['expected'])))
            rows = await asyncio.gather(*pending)
            for case, row in zip(cases, rows):
                results.append(dict(concurrency=count, length=case['length'],
                                    expected=case['expected'], actual=row['tokens']))
    Path(args.out).write_text(json.dumps(results))
    matched=sum(r['expected']==r['actual'] for r in results)
    print(f'{matched}/{len(results)} reference sequences matched')
    if matched!=len(results):
        raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--url',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--reference',default='results/reference.json')
    p.add_argument('--model',default='models/Qwen3-4B')
    asyncio.run(main(p.parse_args()))
