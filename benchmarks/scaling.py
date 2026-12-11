"""Compare replica and tensor-parallel layouts using the real streaming HTTP endpoint."""
import argparse
import asyncio
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from app.serve import parse_groups
from benchmarks.replay import p95, prompt, request


async def measure(base, groups, process, concurrency, repeats, output):
    async with httpx.AsyncClient(base_url=base, timeout=180, trust_env=False) as client:
        for _ in range(300):
            if process.poll() is not None:
                raise RuntimeError("service exited during startup")
            try:
                response = await client.get("/health")
                response.raise_for_status()
                state = response.json()
                if state["groups"] != groups.split("/"):
                    raise RuntimeError("benchmark port serves a different layout")
                if not all(state["alive"]):
                    raise RuntimeError("worker failed during startup")
                if len(state["ready"]) == len(state["groups"]):
                    break
            except httpx.ConnectError:
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError("waiting for all replicas")

        async def burst(size, seed, length):
            rng = random.Random(seed)
            inputs = [prompt(rng, 512 if i % 4 == 3 else 64) for i in range(size)]
            start = time.perf_counter()
            rows = await asyncio.gather(*(request(client, base, ids, length) for ids in inputs))
            elapsed = time.perf_counter() - start
            return {
                "output_tps": sum(len(row["tokens"]) for row in rows) / elapsed,
                "ttft_p95_ms": 1000 * p95([row["ttft"] for row in rows]),
                "e2e_p95_ms": 1000 * p95([row["times"][-1] for row in rows]),
            }

        measurements = {}
        for size in concurrency:
            await burst(size, 10000 * size, 8)
            rounds = [await burst(size, 10000 * size + i + 1, output) for i in range(repeats)]
            measurements[str(size)] = {
                "median": {key: round(statistics.median(r[key] for r in rounds), 2) for key in rounds[0]},
                "rounds": rounds,
            }
        # Run one request at a time to compare token IDs with identical batch shapes.
        reference = []
        for length in (64, 512):
            ids = prompt(random.Random(length), length)
            row = await request(client, base, ids, 32)
            reference.append(row["tokens"])
        return measurements, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=parse_groups, required=True,
                        help="e.g. 0/1 for replicas, 0,1 for TP2 or 4x-tp2 for eight GPUs")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[8, 32, 64])
    parser.add_argument("--output-tokens", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--full-vocab-gather", action="store_true", help="baseline TP greedy head")
    parser.add_argument("--port", type=int, default=8797)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not all(1 <= n <= 64 for n in args.concurrency) or args.repeats < 1 or not 1 <= args.output_tokens <= 1024:
        parser.error("concurrency must be 1..64, output tokens 1..1024 and repeats positive")
    groups = "/".join(args.groups)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = ["./run.sh", "--groups", groups, "--policy", "fair", "--chunk", "768",
               "--cuda-graph", "--benchmark", "--port", str(args.port)]
    if args.full_vocab_gather:
        command.append("--full-vocab-gather")
    url = f"http://127.0.0.1:{args.port}"
    with args.out.with_suffix(".log").open("w") as log:
        proc = subprocess.Popen(command, env={**os.environ, "PYTHON": sys.executable},
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            data, reference = asyncio.run(measure(url, groups, proc, args.concurrency, args.repeats, args.output_tokens))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    result = {"groups": groups, "output_tokens": args.output_tokens, "results": data, "reference_tokens": reference,
              "full_vocab_gather": args.full_vocab_gather}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(groups, {size: v["median"] for size, v in data.items()}, flush=True)


if __name__ == "__main__":
    main()
