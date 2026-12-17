"""Cold unique prompts, matched warmup, per-phase latency and teacher-forced PPL."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import torch


def workloads(batch, length, repeat):
    rng = random.Random(547 + batch * 100 + repeat)
    return [[rng.randrange(1000, 30000) for _ in range(length)] for _ in range(batch)]


@torch.inference_mode()
def perplexity(engine, path, limit):
    from nanovllm.engine.sequence import Sequence
    from nanovllm.utils.context import reset_context
    text = Path(path).read_text()
    ids = engine.tokenizer.encode(text, add_special_tokens=False)[:limit]
    runner = engine.model_runner
    bm = engine.scheduler.block_manager
    nll = 0.
    count = 0
    for i in range(0, len(ids)-1, 512):
        part = ids[i:i+513]
        seq = Sequence(part[:-1], block_size=engine.config.kvcache_block_size)
        bm.allocate(seq, 0)
        seq.num_scheduled_tokens = len(seq)
        x, pos, _ = runner.prepare_prefill([seq])
        h = runner.model(x, pos)
        for j in range(0, len(seq), 64):
            logits = torch.nn.functional.linear(h[j:j+64], runner.model.lm_head.weight)
            target = torch.tensor(part[j+1:j+65], device="cuda")
            nll += torch.nn.functional.cross_entropy(logits.float(), target, reduction="sum").item()
            count += target.numel()
        reset_context()
        bm.deallocate(seq)
    return dict(ppl=math.exp(nll/count), nll=nll, targets=count, window=512,
                token_sha256=hashlib.sha256(str(ids).encode()).hexdigest())


def start(args):
    if args.quant == "vllm":
        from vllm import LLM, SamplingParams
        return LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=.88,
                   max_model_len=4096, max_num_seqs=8, enable_prefix_caching=False,
                   enforce_eager=args.eager, seed=0), SamplingParams
    from nanovllm import LLM, SamplingParams
    return LLM(args.model, quantization=args.quant, attn_backend=args.attn,
               kvcache_block_size=256 if args.attn == "flash2" else 16,
               max_model_len=4096, max_num_seqs=8, gpu_memory_utilization=.88,
               max_num_batched_tokens=2048, greedy=True, enforce_eager=args.eager,
               overlap_decode=args.overlap,
               rendezvous=f"tcp://127.0.0.1:{24000+os.getpid()%20000}"), SamplingParams


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3-8B")
    p.add_argument("--quant", default="none")
    p.add_argument("--attn", default="flash2")
    p.add_argument("--length", default=128, type=int)
    p.add_argument("--output", default=64, type=int)
    p.add_argument("--rounds", default=3, type=int)
    p.add_argument("--corpus")
    p.add_argument("--limit", default=32768, type=int)
    p.add_argument("--overlap", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    engine, params = start(args)
    sp = params(max_tokens=args.output, temperature=0., ignore_eos=True)
    vllm = args.quant == "vllm"
    if vllm:
        sp.detokenize = False
    data = dict(args=vars(args), torch=str(torch.__version__), rows=[], summary={},
                gpu=torch.cuda.get_device_name(), git=subprocess.getoutput("git rev-parse HEAD"),
                diff_sha256=hashlib.sha256(subprocess.check_output(["git","diff","HEAD"])).hexdigest())
    root = Path(__file__).resolve().parent.parent
    source = hashlib.sha256()
    for part in ("app", "nanovllm"):
        for path in sorted((root / part).rglob("*")):
            if path.suffix in (".py",".cu"):
                source.update(str(path.relative_to(root)).encode()+b"\0"+path.read_bytes())
    if not vllm:
        data["engine_sha256"] = source.hexdigest()
        data.update(kv_slots=engine.config.num_kvcache_blocks * engine.config.kvcache_block_size,
                    quant_stats=engine.model_runner.quant_stats)
    else:
        import vllm as package
        data["version"] = package.__version__
    for batch in (1, 8):
        for i in range(-1, args.rounds):
            ids = workloads(batch, args.length, i)
            t = time.perf_counter()
            row = dict(batch=batch, repeat=i)
            if vllm:
                outputs = engine.generate([dict(prompt_token_ids=x) for x in ids], sp, use_tqdm=False)
                tokens = [list(x.outputs[0].token_ids) for x in outputs]
            else:
                seqs = [engine.add_request(x, sp) for x in ids]
                hits = engine.scheduler.block_manager.stats["gpu_prefix_hits"]
                engine.step()
                first = time.perf_counter()
                assert all(s.num_completion_tokens == 1 for s in seqs)
                while not engine.is_finished():
                    engine.step()
                end = time.perf_counter()
                tokens = [s.completion_token_ids for s in seqs]
                assert engine.scheduler.block_manager.stats["gpu_prefix_hits"] == hits
                row.update(prefill_first_ms=(first-t)*1000,
                           decode_tps=batch*(args.output-1)/(end-first))
            row["e2e_tps"] = batch*args.output/(time.perf_counter()-t)
            assert all(len(x)==args.output for x in tokens)
            row["tokens"] = tokens
            if i >= 0:
                data["rows"].append(row)
        rows = [r for r in data["rows"] if r["batch"]==batch]
        data["summary"][batch] = {key:statistics.median(r[key] for r in rows)
                                  for key in ("prefill_first_ms","decode_tps","e2e_tps") if key in row}
        print(batch, data["summary"][batch], flush=True)
        Path(args.out).write_text(json.dumps(data, indent=2))
    if args.corpus and not vllm:
        data["quality"] = perplexity(engine, args.corpus, args.limit)
        print(data["quality"])
        Path(args.out).write_text(json.dumps(data, indent=2))
    if not vllm:
        engine.exit()


if __name__ == "__main__":
    main()
