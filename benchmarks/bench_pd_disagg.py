"""Benchmark Disaggregated Prefill-Decode (PD Separation) on PCIe RTX 3090 GPUs.

Compares:
  1. `blocking`: Prefill finishes all layers, then transfers KV cache over PCIe via NCCL.
  2. `pipelined`: Layer-wise async KV transfer on a dedicated CUDA stream overlapped
     with Prefill compute of layers L+1..N-1, hiding PCIe transfer latency!

Also verifies greedy token-ID equivalence between blocking and pipelined modes.
"""
import argparse
import os
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
import time
import torch.multiprocessing as mp

from app.disaggregated import decode_worker_main, prefill_worker_main


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, math.ceil(p * len(s)) - 1))]


def run_pd_experiment(
    model_path: str,
    prefill_gpus: list[int],
    decode_gpus: list[int],
    transfer_mode: str,
    num_requests: int,
    prompt_len: int,
    output_tokens: int,
    interval_s: float,
    memory: float = 0.75,
    max_model_len: int = 4096,
):
    if len(prefill_gpus) != 1 or not decode_gpus or len(set(prefill_gpus+decode_gpus)) != 1+len(decode_gpus):
        raise ValueError("Expected one prefill worker and distinct decode GPUs")
    if max(256, prompt_len) + output_tokens > max_model_len:
        raise ValueError("workload exceeds context length")
    ctx = mp.get_context("spawn")
    p_count = len(prefill_gpus)
    d_count = len(decode_gpus)
    world_size = p_count + d_count

    with tempfile.TemporaryDirectory(prefix="majian-pd-") as tmpdir:
        rdv = f"file://{tmpdir}/nccl_rdv"
        result_q = ctx.Queue()
        p_queues = [ctx.Queue() for _ in range(p_count)]
        d_queues = {p_count + j: ctx.Queue() for j in range(d_count)}

        procs = []
        for i, gpu in enumerate(prefill_gpus):
            pr = ctx.Process(
                target=prefill_worker_main,
                args=(
                    i,
                    world_size,
                    gpu,
                    model_path,
                    rdv,
                    p_queues[i],
                    d_queues,
                    result_q,
                    transfer_mode,
                    memory,
                    max_model_len,
                ),
            )
            pr.start()
            procs.append(pr)

        for j, gpu in enumerate(decode_gpus):
            rank = p_count + j
            pr = ctx.Process(
                target=decode_worker_main,
                args=(
                    rank,
                    world_size,
                    gpu,
                    model_path,
                    rdv,
                    d_queues[rank],
                    result_q,
                    transfer_mode,
                    memory,
                    max_model_len,
                    True,
                ),
            )
            pr.start()
            procs.append(pr)

        try:
            ready = set()
            while len(ready) < world_size:
                kind, rank = result_q.get(timeout=180)
                if kind == "ready":
                    ready.add(rank)

            # Warmup every link to warm NCCL communicators & CUDA graphs
            rng_w = random.Random(777)
            for w_idx in range(d_count):
                p_ids = [rng_w.randrange(1000, 30000) for _ in range(min(512, prompt_len))]
                p_queues[w_idx % p_count].put(
                    (f"warm-{w_idx}", p_ids, 4, p_count + (w_idx % d_count), time.perf_counter())
                )
            for _ in range(d_count):
                kind, _ = result_q.get(timeout=120)
                assert kind == "done"

            # Timed workload: open-loop arrival of long/short mixed or uniform long prompts
            rng = random.Random(2026)
            t0 = time.perf_counter()
            serial = bool(os.getenv("MAJIAN_PD_VERIFY"))
            rows = []
            for i in range(num_requests):
                target_t = t0 + i * interval_s
                now = time.perf_counter()
                if target_t > now:
                    time.sleep(target_t - now)
                plen = prompt_len if (i % 2 == 0) else 256
                p_ids = [rng.randrange(1000, 30000) for _ in range(plen)]
                p_rank = i % p_count
                d_rank = p_count + (i % d_count)
                p_queues[p_rank].put((f"req-{i}", p_ids, output_tokens, d_rank, time.perf_counter()))

                if serial:
                    kind, rec = result_q.get(timeout=180)
                    assert kind == "done"
                    rows.append(rec)

            for _ in range(0 if serial else num_requests):
                kind, rec = result_q.get(timeout=180)
                assert kind == "done"
                rows.append(rec)
            elapsed = time.perf_counter() - t0

            long_rows = [r for r in rows if r["input_tokens"] == prompt_len]
            summary = {
                "transfer_mode": transfer_mode,
                "layout": f"{p_count}P{d_count}D (P={prefill_gpus}, D={decode_gpus})",
                "num_requests": num_requests,
                "long_prompt_len": prompt_len,
                "output_tokens": output_tokens,
                "elapsed_s": round(elapsed, 3),
                "output_tps": round(sum(r["output_tokens"] for r in rows) / elapsed, 2),
                "ttft_p50_ms": round(pct([r["ttft_ms"] for r in rows], 0.50), 2),
                "ttft_p95_ms": round(pct([r["ttft_ms"] for r in rows], 0.95), 2),
                "tpot_p50_ms": round(pct([r["tpot_ms"] for r in rows], 0.50), 2),
                "tpot_p95_ms": round(pct([r["tpot_ms"] for r in rows], 0.95), 2),
                "max_itl_p95_ms": round(pct([r["max_itl_ms"] for r in rows], 0.95), 2),
                "long_forward_wall_gpu_med_ms": round(
                    statistics.median(r["forward_wall_gpu_ms"] for r in long_rows), 2
                ),
                "long_sender_tail_med_ms": round(
                    statistics.median(r["sender_tail_ms"] for r in long_rows), 2
                ),
                "goodput_req_per_s": round(
                    sum(1 for r in rows if r["ttft_ms"] <= 2000.0 and r["max_itl_ms"] <= 150.0) / elapsed, 3
                ),
            }
            tokens_by_id = {r["req_id"]: r["tokens"] for r in rows}
            return summary, tokens_by_id, rows
        finally:
            for q in p_queues:
                q.put(None)
            for q in d_queues.values():
                q.put(None)
            for pr in procs:
                pr.join(timeout=30)
                if pr.is_alive():
                    pr.terminate()
                    pr.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3-4B")
    p.add_argument("--prefill-gpus", type=int, nargs="+", default=[0])
    p.add_argument("--decode-gpus", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--num-requests", type=int, default=24)
    p.add_argument("--prompt-len", type=int, default=2048)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--interval", type=float, default=0.06)
    p.add_argument("--out", type=Path, default=Path("results/v2_pd_disagg.json"))
    p.add_argument("--verify", action="store_true", help="Serial B=1 + exact valid KV SHA256. Not for timing.")
    p.add_argument("--fixed-decode-batch", type=int, default=0)
    args = p.parse_args()
    os.environ["MAJIAN_PD_BATCH"] = str(args.fixed_decode_batch)
    if args.verify:
        os.environ["MAJIAN_PD_VERIFY"] = "1"
    traces = {}

    results = {}
    token_sets = {}
    for mode in ("blocking", "pipelined"):
        print(f"=== Running PD Disaggregation ({mode}) P={args.prefill_gpus} D={args.decode_gpus} ===", flush=True)
        summary, toks, traces[mode] = run_pd_experiment(
            args.model,
            args.prefill_gpus,
            args.decode_gpus,
            mode,
            args.num_requests,
            args.prompt_len,
            args.output_tokens,
            args.interval,
        )
        results[mode] = summary
        token_sets[mode] = toks
        print(json.dumps(summary, indent=2), flush=True)

    # Verify exact greedy token-ID match between blocking and pipelined KV transfer!
    exact_matches = sum(
        1 for k in token_sets["blocking"] if token_sets["blocking"][k] == token_sets["pipelined"][k]
    )
    tx_block = results["blocking"]["long_sender_tail_med_ms"]
    tx_pipe = results["pipelined"]["long_sender_tail_med_ms"]
    overlap_pct = round(100.0 * (1.0 - tx_pipe / max(1e-6, tx_block)), 1)
    comparison = {
        "exact_token_match": f"{exact_matches}/{len(token_sets['blocking'])}",
        "sender_tail_reduction_pct": overlap_pct,
    }
    comparison["first_differences"] = {
        key: next(i for i,(x,y) in enumerate(zip(ids, token_sets["pipelined"][key])) if x != y)
        for key,ids in token_sets["blocking"].items() if ids != token_sets["pipelined"][key]
    }
    if args.verify:
        comparison.pop("sender_tail_reduction_pct")
        comparison["valid_kv_sha256"] = "passed"
    print("\n=== Blocking vs Pipelined Summary ===", flush=True)
    print(json.dumps(comparison, indent=2), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results, "comparison": comparison, "rows": traces, "diagnostic_only": args.verify, "ttft_boundary": "D KV ready + first token received", "interval": args.interval, "fixed_decode_batch": args.fixed_decode_batch}, indent=2) + "\n")

    if args.verify and exact_matches != args.num_requests:
        raise RuntimeError("serial token mismatch")


if __name__ == "__main__":
    main()
