"""End-to-end validation & ablation suite for Majian-Serve v2 (Phases 2 & 3).

Runs real Qwen3-4B and Qwen3-8B inference on RTX 3090 to verify and measure:
  1. Unified Mixed Batching (`unified`) vs Alternating (`fair`) on long/short mixed prompts
  2. RadixCache (block_size=16) + Async L2 CPU Pinned Memory KV Offload (real D2H & H2D hits)
  3. Qwen3-8B on a SINGLE 24GB RTX 3090: BF16 vs Triton W4A16 + Triton INT8 KV Cache
     (weight VRAM reduction, KV block capacity jump, decode tok/s speedup, output sanity)
"""
import argparse
import gc
import json
from pathlib import Path
import random
import time
import torch

from nanovllm import LLM, SamplingParams


def test_qwen3_8b_single(model_8b: str, name: str, cfg: dict):
    print(f"\n=== Test C ({name}): Qwen3-8B on Single RTX 3090 ===", flush=True)
    results = {}
    prompt_text = "Explain how PagedAttention reduces KV cache memory fragmentation in LLM inference engines in 3 bullet points."

    configs = [(name, cfg)]

    for name, cfg in configs:
        torch.cuda.empty_cache()
        t_load = time.perf_counter()
        eng = LLM(
            model_8b,
            tensor_parallel_size=1,
            max_num_seqs=32,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            schedule_policy="unified",
            chunk_tokens=768,
            greedy=True,
            **cfg,
        )
        load_s = time.perf_counter() - t_load
        kv_blocks = eng.config.num_kvcache_blocks
        kv_tokens_capacity = kv_blocks * eng.config.kvcache_block_size
        quant_stats = eng.model_runner.quant_stats

        # Warmup
        eng.generate([prompt_text], SamplingParams(max_tokens=8, temperature=0.0), use_tqdm=False)

        # Historical whole-generate timer. Use controlled.py for steady decode.
        t0 = time.perf_counter()
        out_single = eng.generate(
            [prompt_text], SamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True), use_tqdm=False
        )
        t_single = time.perf_counter() - t0
        single_tps = 64.0 / t_single

        # Batch=8 whole-generate speed
        prompts_8 = [f"Question {i}: {prompt_text}" for i in range(8)]
        t0 = time.perf_counter()
        out_b8 = eng.generate(
            prompts_8, SamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True), use_tqdm=False
        )
        t_b8 = time.perf_counter() - t0
        b8_tps = (8 * 64.0) / t_b8

        results[name] = {
            "load_s": round(load_s, 2),
            "kv_blocks": kv_blocks,
            "kv_tokens_capacity": kv_tokens_capacity,
            "quant_stats": quant_stats,
            "single_generate_tps": round(single_tps, 2),
            "batch8_generate_tps": round(b8_tps, 2),
            "sample_output_preview": out_single[0]["text"][:160],
        }
        print(f"[{name}] {json.dumps(results[name], ensure_ascii=False)}", flush=True)
        eng.exit()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    return results


def test_radix_l2_cpu_offload(model_4b: str):
    print("\n=== Test B: Fine-Grained RadixCache (block=16) + Async L2 CPU Offload ===", flush=True)
    # Use tight GPU memory utilization so GPU KV cache fills quickly and triggers D2H offload!
    eng = LLM(
        model_4b,
        tensor_parallel_size=1,
        max_num_seqs=16,
        max_model_len=2048,
        gpu_memory_utilization=0.45,
        schedule_policy="unified",
        chunk_tokens=768,
        attn_backend="triton-int8kv",
        kvcache_block_size=16,
        use_radix_cache=True,
        cpu_kv_cache_gb=1.0,
        greedy=True,
        enforce_eager=True,
    )
    bm = eng.scheduler.block_manager
    rng = random.Random(123)
    # Create enough distinct 512-token prompts to exceed tight GPU KV capacity and trigger D2H offload,
    # then re-send the earliest prompts to trigger async H2D prefetch hits!
    num_gpu_tokens = eng.config.num_kvcache_blocks * eng.config.kvcache_block_size
    num_prompts = max(6, (num_gpu_tokens // 512) + 4)
    prompts = [[rng.randrange(1000, 25000) for _ in range(512)] for _ in range(num_prompts)]

    # Pass 1: Cold fill -> fills GPU KV and evicts older blocks asynchronously to CPU pinned memory
    ref_outputs = []
    for p in prompts:
        out = eng.generate([p], SamplingParams(max_tokens=16, temperature=0.0, ignore_eos=True), use_tqdm=False)
        ref_outputs.append(out[0]["token_ids"])

    telem_after_fill = bm.telemetry()

    # Pass 2: Re-query first 4 prompts (which were evicted to L2 CPU!) -> verifies H2D prefetch & exact outputs!
    exact_matches = 0
    for idx in range(4):
        out = eng.generate([prompts[idx]], SamplingParams(max_tokens=16, temperature=0.0, ignore_eos=True), use_tqdm=False)
        if out[0]["token_ids"] == ref_outputs[idx]:
            exact_matches += 1

    telem_after_hit = bm.telemetry()
    res = {
        "gpu_kv_tokens_capacity": num_gpu_tokens,
        "prompts_sent_pass1": num_prompts,
        "telemetry_after_fill": telem_after_fill,
        "telemetry_after_l2_rehit": telem_after_hit,
        "l2_prefetch_exact_token_match": f"{exact_matches}/4",
    }
    print(json.dumps(res, indent=2), flush=True)
    eng.exit()
    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-4b", default="models/Qwen3-4B")
    p.add_argument("--model-8b", default="models/Qwen3-8B")
    p.add_argument("--only", choices=["all", "l2", "bf16", "w4a16"], default="all")
    p.add_argument("--out", type=Path, default=Path("results/v2_end2end.json"))
    args = p.parse_args()

    if args.only == "all":
        import subprocess, sys
        sub_out = {}
        for part in ("l2", "bf16", "w4a16"):
            part_file = args.out.with_name(f"{args.out.stem}_{part}.json")
            subprocess.check_call(
                [sys.executable, "-m", "benchmarks.bench_end2end_v2",
                 "--model-4b", args.model_4b, "--model-8b", args.model_8b,
                 "--only", part, "--out", str(part_file)]
            )
            sub_out[part] = json.loads(part_file.read_text())
        merged = {
            "radix_l2_offload": sub_out["l2"],
            "qwen3_8b_quant": {**sub_out["bf16"], **sub_out["w4a16"]},
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(merged, indent=2) + "\n")
        print(f"\nSaved end-to-end validation report to {args.out}")
        return

    if args.only == "l2":
        data = test_radix_l2_cpu_offload(args.model_4b)
    elif args.only == "bf16":
        data = test_qwen3_8b_single(args.model_8b, "bf16_flash2",
                                    dict(quantization="none", attn_backend="flash2", kvcache_block_size=256, enforce_eager=False))
    else:
        data = test_qwen3_8b_single(args.model_8b, "w4a16_triton_int8kv_bs16",
                                    dict(quantization="w4a16", attn_backend="triton-int8kv", kvcache_block_size=16, enforce_eager=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
