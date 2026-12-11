"""Record an actual streaming answer and render an offline replay with linked evidence."""
import asyncio
import html
import json
import time
from pathlib import Path
import httpx


async def main():
    base='http://localhost:8765'
    q='Scheduler.schedule 在 fair 策略下如何选择 prefill 和 decode？请用两句话回答。'
    async with httpx.AsyncClient(base_url=base,trust_env=False,timeout=180) as client:
        t0=time.perf_counter()
        events=[]
        async with client.stream('POST','/ask',json=dict(question=q,max_tokens=240)) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                e=json.loads(line)
                e['at']=round(1000*(time.perf_counter()-t0))
                events.append(e)
        assert events[-1]['type']=='done'
        refs=[]
        for s in events[0]['sources']:
            r=await client.get(s['url'])
            r.raise_for_status()
            refs.append('<details><summary>'+html.escape(s['label'])+'</summary><pre>'+html.escape(r.text)+'</pre></details>')
    ticks=[(e['at'],e['text']) for e in events if e['type']=='token']
    data=json.dumps(ticks,ensure_ascii=True).replace('<','\\u003c')
    page="""<!doctype html><meta charset="utf-8"><title>码间 · 实测回放</title>
<style>body{font:18px/1.7 system-ui;background:#f6f4ed;color:#20372f;max-width:850px;margin:6vh auto;padding:20px}article,pre{white-space:pre-wrap}button{padding:8px 16px}details{font-size:14px}</style>
<h1>码间 · 实测回放</h1><p>QUESTION</p><button>重播</button><article></article><h3>引用片段</h3>REFS
<script>const events=EVENTS;let timers=[];function replay(){timers.forEach(clearTimeout);document.querySelector('article').textContent='';timers=events.map(([at,t])=>setTimeout(()=>document.querySelector('article').append(document.createTextNode(t)),at))}document.querySelector('button').onclick=replay;replay();</script>"""
    Path('results/demo.html').write_text(page.replace('QUESTION',html.escape(q)).replace('REFS',''.join(refs)).replace('EVENTS',data))
    Path('results/demo.json').write_text(json.dumps(dict(question=q,events=events),ensure_ascii=False))


if __name__=='__main__':
    asyncio.run(main())
