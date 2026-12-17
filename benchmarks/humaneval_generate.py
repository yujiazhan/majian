"""Greedy raw completion protocol. Generation never imports or executes samples."""
import argparse
import json
from pathlib import Path
import re
import os
import pyarrow.parquet as pq
from nanovllm import LLM, SamplingParams


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("out", type=Path)
    p.add_argument("--quant", default="none")
    p.add_argument("--attn", default="flash2")
    args = p.parse_args()
    tasks = pq.read_table(args.dataset).to_pylist()
    assert len(tasks)==164
    e = LLM("models/Qwen3-8B", max_model_len=2048, max_num_seqs=8, greedy=True,
            quantization=args.quant, attn_backend=args.attn, overlap_decode=True,
            kvcache_block_size=256 if args.attn=="flash2" else 16,
            max_num_batched_tokens=2048, gpu_memory_utilization=.88,
            rendezvous=f"tcp://127.0.0.1:{25000+os.getpid()%19000}")
    with args.out.open("x") as f:
        for i in range(0,len(tasks),8):
            group = tasks[i:i+8]
            outs = e.generate([t["prompt"] for t in group], SamplingParams(max_tokens=256),
                              use_tqdm=False)
            for t, out in zip(group,outs):
                text = e.tokenizer.decode(out["token_ids"],skip_special_tokens=True)
                body = re.split(r"\n(?:class |def |#|@|print\(|if __name__|\x60\x60\x60)",text)[0]
                print(json.dumps(dict(task_id=t["task_id"], completion=body, raw=text)),file=f)
            f.flush()
            print(i+len(group),flush=True)
    e.exit()


if __name__=="__main__":
    main()
