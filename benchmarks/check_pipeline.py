"""Same weights, same prompts and same schedule. Compare every greedy token."""
import json
import os
import random
import statistics
from time import perf_counter
import torch
from nanovllm import LLM, SamplingParams
from nanovllm.engine.pipeline import DecodePipeline, MixedSegments, DenseSegments
from app.detokenizer import IncrementalDetokenizer


def run(e, mode, seed):
    rng = random.Random(seed)
    def add(n, out):
        return e.add_request([rng.randrange(1000,30000) for _ in range(n)],
                             SamplingParams(max_tokens=out, ignore_eos=True))
    rows = [add(250, 48), add(120, 35)]
    e.step()
    e.step()
    rows.append(add(980, 18))  # invalidates pending lookahead; repeatedly changes page tables
    times = {"mixed": [], "decode": []}
    while not e.is_finished():
        mixed = bool(e.scheduler.waiting)
        t = perf_counter()
        e.step()
        times["mixed" if mixed else "decode"].append(1000*(perf_counter()-t))
    print(mode, seed, {k:statistics.median(v) for k,v in times.items()}, flush=True)
    return [q.completion_token_ids for q in rows], times


def main():
    attn = os.getenv("ATTN", "flash2")
    e = LLM("models/Qwen3-4B", max_num_seqs=8, max_model_len=2304, chunk_tokens=64,
            gpu_memory_utilization=.70, max_num_batched_tokens=2048,
            attn_backend=attn, kvcache_block_size=256 if attn=="flash2" else 16,
            rendezvous=f"tcp://127.0.0.1:{25000+os.getpid()%19000}")
    tok = e.tokenizer
    rng = random.Random(42)
    ids = tok.encode("中文🚀 \ufffd<|im_end|>") + [rng.randrange(151640) for _ in range(4096)]
    detok = IncrementalDetokenizer(tok)
    assert detok.byte_level
    text = ''.join(detok.push(x, i==len(ids)-1) for i,x in enumerate(ids))
    assert text == tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    r = e.model_runner
    data = {}
    for mode in ("base", "async", "both", "dynamic"):
        r.pipeline = None if mode=="base" else DecodePipeline(r)
        r.mixed_graph = MixedSegments(r) if mode=="both" else None
        if mode=="dynamic":
            r.mixed_graph = DenseSegments(r)
        data[mode] = []
        for seed in range(4):
            from nanovllm.engine.scheduler import Scheduler
            e.scheduler = Scheduler(e.config)
            tokens, times = run(e, mode, seed)
            data[mode].append(dict(tokens=tokens, ms=times))
            assert tokens == data["base"][seed]["tokens"], (mode,seed,"changed tokens")
        if r.mixed_graph:
            data[mode+"_stats"] = dict(replays=r.mixed_graph.hits,segments=len(r.mixed_graph.segments))
        if r.pipeline:
            print("lookahead", r.pipeline.hits, r.pipeline.misses, r.pipeline.drops)
            assert r.pipeline.hits and r.pipeline.drops
    assert r.mixed_graph.hits > 10
    data["stats"] = dict(lookahead=r.pipeline.hits, drops=r.pipeline.drops,
                         replays=r.mixed_graph.hits, segments=len(r.mixed_graph.segments))
    print(data["stats"])
    with open(f"results/verify/pipeline-{attn}.json","w") as f:
        json.dump(data,f)
    if attn == "triton-int8kv":
        # Cross length 2048 and a page boundary in the same request.
        r.mixed_graph = None
        ids = [rng.randrange(1000,30000) for _ in range(2044)]
        answers = []
        for overlap in (False,True):
            e.scheduler = Scheduler(e.config)
            r.pipeline = DecodePipeline(r) if overlap else None
            answers.append(e.generate([ids], SamplingParams(max_tokens=10,ignore_eos=True),
                                      use_tqdm=False)[0]["token_ids"])
        assert answers[0] == answers[1] and "long" in r.graphs
        print("long context crossing matched", answers[0])
    e.exit()


if __name__ == "__main__":
    main()
