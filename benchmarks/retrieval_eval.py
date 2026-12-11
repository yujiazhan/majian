"""Maintainer-authored relevance checks; report hit@3, not answer accuracy."""
from app.retrieval import Index
import json
from pathlib import Path

CASES=[
 ('Scheduler.schedule 怎么优先安排 prefill？','engine/scheduler.py'),
 ('Scheduler.preempt 在什么情况下释放 block？','engine/scheduler.py'),
 ('KV block 如何计算 compute_hash？','engine/block_manager.py'),
 ('can_allocate 如何判断 prefix cache 命中？','engine/block_manager.py'),
 ('SequenceStatus 有哪些状态？','engine/sequence.py'),
 ('num_completion_tokens 的长度怎么算？','engine/sequence.py'),
 ('LLMEngine.generate 如何收集结果？','engine/llm_engine.py'),
 ('CUDA graph 的 capture_cudagraph 在哪里？','engine/model_runner.py'),
 ('prepare_block_tables 是如何补齐的？','engine/model_runner.py'),
 ('KV cache 张量在 allocate_kv_cache 怎么创建？','engine/model_runner.py'),
 ('flash_attn_with_kvcache 在 decode 怎么调用？','layers/attention.py'),
 ('store_kvcache_kernel 把数据写到什么 slot？','layers/attention.py'),
 ('QKVParallelLinear 如何切分权重？','layers/linear.py'),
 ('apply_rotary_emb 怎么旋转 query？','layers/rotary_embedding.py'),
 ('RMSNorm 怎么处理 residual？','layers/layernorm.py'),
 ('Sampler.forward 如何进行采样？','layers/sampler.py'),
 ('load_model 如何加载 safetensors？','utils/loader.py'),
 ('Index.search 怎样检索代码？','app/retrieval.py'),
 ('Pool.submit 如何选择副本？','app/workers.py'),
 ('码间的 /ask 接口如何生成引用？','app/serve.py')]
if __name__=='__main__':
    index=Index('.')
    rows=[]
    for q,path in CASES:
        found=[index.passages[i].path for i in index.search(q)]
        rows.append(dict(question=q,expected=path,found=found,hit=any(p.endswith(path) for p in found)))
    Path('results/retrieval.json').write_text(json.dumps(dict(revision=index.rev,rows=rows),ensure_ascii=False,indent=2))
    print('hit@3:',sum(r['hit'] for r in rows),'/',len(rows))
