"""Measure exact token-block sharing after repository retrieval and chat templating."""
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer
from app.retrieval import Index
from app.routing import prefix_hashes
from app.serve import build_prompt

QUESTIONS = [
    'Scheduler.schedule 是如何选择 prefill 和 decode 的？',
    'Scheduler.schedule 在哪些条件下安排 prefill？',
    'Scheduler.schedule 如何避免 decode 长时间等待？',
    'BlockManager.allocate 如何复用缓存块？',
    'BlockManager.allocate 怎么处理已经空闲的前缀块？',
    'BlockManager.can_allocate 如何判断显存空间是否足够？',
    'Pool.submit 如何选择副本？',
    'Pool.submit 如何平衡多个副本的负载？',
    'Pool.release 在请求结束时释放哪些状态？',
    'ModelRunner.capture_cudagraph 捕获哪些 batch size？',
    'prepare_prefill 如何处理 slot_mapping？',
    'Index.search 如何给代码片段评分？',
]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',default='.')
    parser.add_argument('--model',default='models/Qwen3-4B')
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    index=Index(args.repo)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    seen=set()
    rows=[]
    for question in QUESTIONS:
        ids,refs=build_prompt(index,tokenizer,question)
        chain=list(prefix_hashes(ids,256))
        matches=next((i for i,h in enumerate(chain) if h not in seen),len(chain))
        rows.append(dict(question=question,prompt_tokens=len(ids),shareable_tokens=256*matches,
                         sources=[r['label'] for r in refs]))
        seen.update(chain)
    Path(args.out).write_text(json.dumps(dict(revision=index.rev,rows=rows),ensure_ascii=False,indent=2))
    print('Prior-prefix ceiling:',sum(r['shareable_tokens'] for r in rows),'/',sum(r['prompt_tokens'] for r in rows))

if __name__=='__main__':
    main()
