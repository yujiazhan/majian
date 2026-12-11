"""Insert B after A's 16th token; save arrival and token timestamps."""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path
import httpx
from benchmarks.replay import prompt


async def main(a):
    trigger=asyncio.Event()
    start=time.perf_counter()
    async with httpx.AsyncClient(base_url=a.url,timeout=180,trust_env=False) as client:
        async def generate(name,n,length):
            if name=='B':
                await trigger.wait()
            arrival=time.perf_counter()-start
            row=dict(request=name,arrival=arrival,times=[])
            data=dict(ids=prompt(random.Random(2026+n),n),max_tokens=length)
            async with client.stream('POST','/replay',json=data) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if json.loads(line)['type']=='token':
                        row['times'].append(time.perf_counter()-start)
                        if name=='A' and len(row['times'])==16:
                            trigger.set()
            assert len(row['times'])==length
            return row
        rows=await asyncio.gather(generate('A',64,64),generate('B',3968,32))
    Path(a.out).write_text(json.dumps(rows))
    # Standalone SVG for SSH users, all labels in milliseconds.
    scale=820/max(max(r['times']) for r in rows)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="170" viewBox="0 0 950 170">',
         '<rect width="950" height="170" fill="white"/>']
    for i,r in enumerate(rows):
        y=50+60*i
        svg.append(f'<text x="8" y="{y}">{r["request"]}</text>')
        for x in r['times']:
            svg.append(f'<path d="M{45+x*scale:.1f} {y-13}v22" stroke="#12675d"/>')
    x=45+rows[1]['arrival']*scale
    svg.append(f'<path d="M{x:.1f} 18v116" stroke="#ba5b30" stroke-dasharray="4 3"/>')
    svg.append(f'<text x="40" y="155">Each tick = one received token; dashed line = B arrival at {1000*rows[1]["arrival"]:.0f} ms. Total {1000*820/scale:.0f} ms.</text></svg>')
    Path(a.out).with_suffix('.svg').write_text('\n'.join(svg))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--url',default='http://127.0.0.1:8765')
    p.add_argument('--out',required=True)
    asyncio.run(main(p.parse_args()))
