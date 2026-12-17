"""Production-grade serving benchmark supporting burst, Poisson arrival, and scaling analysis.

Measures TTFT / TPOT / ITL (P50/P95/P99), output tokens/s, Goodput, and multi-GPU scaling efficiency.
Supports both legacy `/replay` and OpenAI `/v1/completions` endpoints.
"""
import argparse
import asyncio
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = max(0, min(len(s) - 1, math.ceil(p * len(s)) - 1))
    return s[idx]


def make_prompt(rng: random.Random, length: int, prefix: list[int] | None = None) -> list[int]:
    if prefix:
        rem = max(1, length - len(prefix))
        return list(prefix) + [rng.randrange(1000, 30000) for _ in range(rem)]
    return [rng.randrange(1000, 30000) for _ in range(length)]


async def wait_ready(client: httpx.AsyncClient, proc: subprocess.Popen, expected_replicas: int, timeout: int = 300):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            r = await client.get("/health")
            if r.status_code == 200:
                st = r.json()
                if not all(st.get("alive", [])):
                    raise RuntimeError(f"Worker died during startup: {st}")
                if len(st.get("ready", [])) == expected_replicas:
                    return st
        except httpx.ConnectError:
            pass
        await asyncio.sleep(0.5)
    raise TimeoutError("Timed out waiting for replicas to become ready")


async def send_one(
    client: httpx.AsyncClient,
    base: str,
    ids: list[int],
    output_tokens: int,
    endpoint: str = "replay",
    temperature: float = 0.0,
) -> dict:
    start = time.perf_counter()
    ticks: list[float] = []
    tokens: list[int] = []
    if endpoint == "replay":
        url = f"{base}/replay"
        payload = {"ids": ids, "max_tokens": output_tokens}
    else:
        url = f"{base}/v1/completions"
        payload = {
            "model": "majian",
            "prompt": ids,
            "max_tokens": output_tokens,
            "temperature": temperature,
            "ignore_eos": True,
            "stream": True,
            "return_token_ids": True,
        }
    async with client.stream("POST", url, json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line:
                continue
            if endpoint == "replay":
                ev = json.loads(line)
                t = ev.get("type")
                if t == "error":
                    raise RuntimeError(ev)
                if t == "token":
                    tokens.append(ev["id"])
                    ticks.append(time.perf_counter() - start)
            else:
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                choice = chunk["choices"][0]
                tids = choice.get("token_ids")
                if tids:
                    now = time.perf_counter() - start
                    for tid in tids:
                        tokens.append(tid)
                        ticks.append(now)
    if len(ticks) != output_tokens:
        raise RuntimeError(f"Expected {output_tokens} tokens, got {len(ticks)}")
    itls = [b - a for a, b in zip(ticks, ticks[1:])]
    tpot = (ticks[-1] - ticks[0]) / max(1, len(ticks) - 1)
    return {
        "input_tokens": len(ids),
        "output_tokens": len(tokens),
        "ttft_ms": ticks[0] * 1000.0,
        "tpot_ms": tpot * 1000.0,
        "max_itl_ms": (max(itls) * 1000.0) if itls else 0.0,
        "e2e_ms": ticks[-1] * 1000.0,
        "itls_ms": [g * 1000.0 for g in itls],
    }


def summarize_rows(rows: list[dict], elapsed: float, slo_ttft_ms: float = 2000.0, slo_itl_ms: float = 150.0) -> dict:
    ttfts = [r["ttft_ms"] for r in rows]
    tpots = [r["tpot_ms"] for r in rows]
    max_itls = [r["max_itl_ms"] for r in rows]
    e2es = [r["e2e_ms"] for r in rows]
    all_itls = [g for r in rows for g in r["itls_ms"]]
    total_out = sum(r["output_tokens"] for r in rows)
    total_in = sum(r["input_tokens"] for r in rows)
    good = sum(1 for r in rows if r["ttft_ms"] <= slo_ttft_ms and r["max_itl_ms"] <= slo_itl_ms)
    return {
        "num_requests": len(rows),
        "elapsed_s": round(elapsed, 3),
        "req_per_s": round(len(rows) / elapsed, 3),
        "goodput_req_per_s": round(good / elapsed, 3),
        "output_tps": round(total_out / elapsed, 2),
        "total_tps": round((total_in + total_out) / elapsed, 2),
        "ttft_p50_ms": round(percentile(ttfts, 0.50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 0.95), 2),
        "ttft_p99_ms": round(percentile(ttfts, 0.99), 2),
        "tpot_p50_ms": round(percentile(tpots, 0.50), 2),
        "tpot_p95_ms": round(percentile(tpots, 0.95), 2),
        "itl_p95_ms": round(percentile(all_itls, 0.95), 2),
        "itl_p99_ms": round(percentile(all_itls, 0.99), 2),
        "max_itl_p95_ms": round(percentile(max_itls, 0.95), 2),
        "e2e_p95_ms": round(percentile(e2es, 0.95), 2),
    }


def generate_workload(
    workload: str,
    num_requests: int,
    output_tokens: int,
    seed: int,
    shared_prefix_len: int = 0,
    num_prefixes: int = 4,
) -> list[tuple[list[int], int]]:
    rng = random.Random(seed)
    prefixes = [
        [rng.randrange(1000, 30000) for _ in range(shared_prefix_len)]
        for _ in range(max(1, num_prefixes))
    ] if shared_prefix_len > 0 else []
    items = []
    for i in range(num_requests):
        pfx = prefixes[i % len(prefixes)] if prefixes else None
        if workload == "mixed":
            # 3:1 short (64) to long (512)
            plen = 512 if i % 4 == 3 else 64
        elif workload == "long_short":
            # 2:1 short (64) to long (2048) - stresses chunked prefill & mixed batching
            plen = 2048 if i % 3 == 1 else 64
        elif workload == "code_shared":
            # Realistic code Q&A with shared file/repo context (1024-2048 tokens)
            plen = rng.choice([768, 1024, 1536, 2048])
        else:
            # ShareGPT-like lognormal prompt distribution (64..3072)
            plen = int(max(64, min(3072, rng.lognormvariate(5.8, 0.9))))
        items.append((make_prompt(rng, plen, pfx), output_tokens))
    return items


async def run_benchmark(args):
    limits = httpx.Limits(max_connections=1024, max_keepalive_connections=512)
    base = f"http://127.0.0.1:{args.port}"
    proc = None
    log_fh = None
    if args.launch:
        cmd = [
            "./run.sh",
            "--groups", args.groups,
            "--policy", args.policy,
            "--chunk", str(args.chunk),
            "--routing", args.routing,
            "--memory", str(args.memory),
            "--port", str(args.port),
            "--benchmark",
        ]
        if args.cuda_graph:
            cmd.append("--cuda-graph")
        if args.extra_args:
            cmd.extend(args.extra_args.split())
        log_path = args.out.with_suffix(".server.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("w")
        proc = subprocess.Popen(
            cmd,
            env={**os.environ, "PYTHON": sys.executable},
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    try:
        async with httpx.AsyncClient(base_url=base, timeout=300.0, limits=limits, trust_env=False) as client:
            if proc is not None:
                expected = len(args.groups.split("/"))
                health = await wait_ready(client, proc, expected)
            else:
                health = (await client.get("/health")).json()

            # Warmup
            warm_items = generate_workload(args.workload, min(8, max(args.concurrency)), 8, seed=999,
                                           shared_prefix_len=args.shared_prefix)
            await asyncio.gather(*(send_one(client, base, ids, out, args.endpoint) for ids, out in warm_items))

            all_results = {}
            if args.mode == "burst":
                for conc in args.concurrency:
                    rounds = []
                    pyspy_proc = None
                    if args.pyspy_out and proc is not None and conc == max(args.concurrency):
                        pyspy_proc = subprocess.Popen(
                            ["py-spy", "record", "-o", str(args.pyspy_out), "--pid", str(proc.pid),
                             "--duration", "12", "--rate", "100"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    for r_idx in range(args.repeats):
                        items = generate_workload(
                            args.workload, conc, args.output_tokens, seed=1000 * conc + r_idx,
                            shared_prefix_len=args.shared_prefix, num_prefixes=args.num_prefixes,
                        )
                        t0 = time.perf_counter()
                        rows = await asyncio.gather(
                            *(send_one(client, base, ids, out, args.endpoint) for ids, out in items)
                        )
                        elapsed = time.perf_counter() - t0
                        rounds.append(summarize_rows(rows, elapsed, args.slo_ttft_ms, args.slo_itl_ms))
                    if pyspy_proc is not None:
                        pyspy_proc.wait(timeout=20)
                    med = {
                        k: round(statistics.median(r[k] for r in rounds), 3)
                        for k in rounds[0]
                    }
                    all_results[str(conc)] = {"median": med, "rounds": rounds}
                    print(f"[burst c={conc}] {json.dumps(med)}", flush=True)
            else:
                # Poisson open-loop QPS sweep
                for qps in args.qps:
                    rounds = []
                    for r_idx in range(args.repeats):
                        rng = random.Random(5000 + int(qps * 100) + r_idx)
                        items = generate_workload(
                            args.workload, args.num_requests, args.output_tokens,
                            seed=5000 + int(qps * 100) + r_idx,
                            shared_prefix_len=args.shared_prefix, num_prefixes=args.num_prefixes,
                        )
                        tasks = []
                        t0 = time.perf_counter()
                        next_t = t0
                        for ids, out in items:
                            now = time.perf_counter()
                            if next_t > now:
                                await asyncio.sleep(next_t - now)
                            tasks.append(asyncio.create_task(send_one(client, base, ids, out, args.endpoint)))
                            next_t += rng.expovariate(qps)
                        rows = await asyncio.gather(*tasks)
                        elapsed = time.perf_counter() - t0
                        rounds.append(summarize_rows(rows, elapsed, args.slo_ttft_ms, args.slo_itl_ms))
                    med = {
                        k: round(statistics.median(r[k] for r in rounds), 3)
                        for k in rounds[0]
                    }
                    all_results[f"qps_{qps}"] = {"median": med, "rounds": rounds}
                    print(f"[poisson qps={qps}] {json.dumps(med)}", flush=True)

            health_after = (await client.get("/health")).json()
            out_data = {
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "health_before": health,
                "health_after": health_after,
                "results": all_results,
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out_data, indent=2) + "\n")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if log_fh is not None:
            log_fh.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch", action="store_true", help="Launch server automatically")
    p.add_argument("--groups", default="0")
    p.add_argument("--policy", default="fair")
    p.add_argument("--chunk", type=int, default=768)
    p.add_argument("--routing", default="tokens")
    p.add_argument("--memory", type=float, default=0.80)
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--extra-args", default="", help="Extra CLI flags passed to run.sh")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--endpoint", choices=["replay", "openai"], default="replay")
    p.add_argument("--mode", choices=["burst", "poisson"], default="burst")
    p.add_argument("--workload", choices=["mixed", "long_short", "code_shared", "sharegpt"], default="mixed")
    p.add_argument("--concurrency", type=int, nargs="+", default=[16, 64])
    p.add_argument("--qps", type=float, nargs="+", default=[4.0, 8.0, 12.0])
    p.add_argument("--num-requests", type=int, default=48)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--shared-prefix", type=int, default=0)
    p.add_argument("--num-prefixes", type=int, default=4)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    p.add_argument("--slo-itl-ms", type=float, default=150.0)
    p.add_argument("--pyspy-out", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    asyncio.run(run_benchmark(p.parse_args()))


if __name__ == "__main__":
    main()
