"""Disaggregated Prefill-Decode (PD Separation) Engine with Layer-wise Async KV Transfer.

Designed for PCIe-interconnected multi-GPU clusters (e.g., 8x RTX 3090 without NVLink):
  - Prefill GPUs execute prompt prefill exclusively (no decode ITL jitter).
  - Decode GPUs execute pure CUDA-Graph decode batches (rock-solid TPOT/ITL).
  - Supports both `blocking` (post-prefill bulk KV copy) and `pipelined` (layer-wise
    async KV transfer on a dedicated CUDA stream overlapped with Prefill compute of
    layers L+1..N-1).
"""
from __future__ import annotations

import hashlib
import os
import queue
import threading
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus


def _digests(layers, ids, length):
    # Diagnostic runs only. Ignore uninitialised bytes in the last partial page.
    result = []
    for mod in layers:
        pair = _gather_layer_kv(mod.k_cache, mod.v_cache, ids)
        raw = pair.flatten(1, 2)[:, :length].contiguous().view(torch.uint8).cpu().numpy()
        result.append(hashlib.sha256(raw).hexdigest())
    return result


def _gather_layer_kv(k_cache: torch.Tensor, v_cache: torch.Tensor, block_ids: list[int]) -> torch.Tensor:
    idx = block_ids
    k_sel = k_cache.index_select(0, idx)
    v_sel = v_cache.index_select(0, idx)
    return torch.stack((k_sel, v_sel), dim=0).contiguous()


def _scatter_layer_kv(
    buf: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_ids: list[int]
):
    idx = block_ids
    k_cache.index_copy_(0, idx, buf[0])
    v_cache.index_copy_(0, idx, buf[1])


def prefill_worker_main(
    rank: int,
    world_size: int,
    gpu_id: int,
    model_path: str,
    rendezvous: str,
    ctrl_in: mp.Queue,
    ctrl_to_decode: dict[int, mp.Queue],
    result_q: mp.Queue,
    transfer_mode: str,
    memory: float,
    max_model_len: int,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.cuda.set_device(0)

    # Single-GPU engine for Prefill (no TP within worker; dedicated NCCL group for cross-GPU KV transfer)
    engine = LLM(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=32,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        gpu_memory_utilization=memory,
        schedule_policy="baseline",
        chunk_tokens=max_model_len,
        rendezvous=f"{rendezvous}_eng_{rank}",
        ipc_name=f"pd_p_{rank}",
        greedy=True,
        enforce_eager=True,
    )

    # Join cluster-wide KV transfer process group (ranks 0..world_size-1 across physical GPUs)
    # Note: because each process set CUDA_VISIBLE_DEVICES to its own single GPU, NCCL uses
    # unique device UUIDs across processes seamlessly.
    # Actually init a dedicated TCPStore-backed process group for KV transfer across workers:
    dist.destroy_process_group()
    dist.init_process_group("nccl", init_method=rendezvous, world_size=world_size, rank=rank)

    attn_modules = [m for m in engine.model_runner.model.modules() if hasattr(m, "k_cache") and m.k_cache.numel() > 0]
    num_layers = len(attn_modules)
    kv_tx_stream = torch.cuda.Stream()

    # Active transfer state populated per prefill request when transfer_mode == "pipelined"
    active_tx = {"enabled": False, "dst_rank": -1, "block_ids": [], "works": [], "bufs": []}

    def make_hook(layer_idx: int):
        def hook(module, inp, out):
            if not active_tx["enabled"]:
                return
            compute_stream = torch.cuda.current_stream()
            ev = torch.cuda.Event()
            ev.record(compute_stream)
            with torch.cuda.stream(kv_tx_stream):
                kv_tx_stream.wait_event(ev)
                buf = _gather_layer_kv(module.k_cache, module.v_cache, active_tx["block_ids"])
                work = dist.isend(buf, dst=active_tx["dst_rank"], tag=1000 + layer_idx)
                active_tx["bufs"].append(buf)
                active_tx["works"].append(work)
        return hook

    hooks = [m.register_forward_hook(make_hook(i)) for i, m in enumerate(attn_modules)]
    result_q.put(("ready", rank))

    try:
        while True:
            item = ctrl_in.get()
            if item is None:
                break
            req_id, prompt_ids, max_tokens, dst_decode_rank, submit_t = item
            t_start = time.perf_counter()

            seq = Sequence(prompt_ids, SamplingParams(max_tokens=max_tokens, ignore_eos=True))
            bm = engine.scheduler.block_manager
            num_cached = bm.can_allocate(seq)
            if num_cached == -1:
                raise RuntimeError("Prefill KV pool exhausted")
            bm.allocate(seq, 0)  # Fresh full-block transfer for clean PD handoff
            seq.num_scheduled_tokens = seq.num_tokens
            seq.is_prefill = True
            block_ids = torch.tensor(seq.block_table, device="cuda", dtype=torch.long)
            num_blocks = len(seq.block_table)

            # Notify target Decode GPU BEFORE starting Prefill so its irecv's are posted concurrently!
            ctrl_to_decode[dst_decode_rank].put(
                ("handoff_start", req_id, rank, prompt_ids, max_tokens, num_blocks, submit_t, t_start)
            )

            if transfer_mode == "pipelined":
                active_tx["enabled"] = True
                active_tx["dst_rank"] = dst_decode_rank
                active_tx["block_ids"] = block_ids
                active_tx["works"] = []
                active_tx["bufs"] = []

            # Both endpoints live on the P GPU. Never drain tx before marking
            # forward completion. The join measures the remaining critical path.
            start, end, joined = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            start.record()
            first_token = engine.model_runner.run([seq], True)[0]
            end.record()
            if transfer_mode == "pipelined":
                active_tx["enabled"] = False
                assert len(active_tx["works"]) == num_layers
                with torch.cuda.stream(kv_tx_stream):
                    for work in active_tx["works"]:
                        work.wait()
                torch.cuda.current_stream().wait_stream(kv_tx_stream)
            else:
                for layer_idx, m in enumerate(attn_modules):
                    buf = _gather_layer_kv(m.k_cache, m.v_cache, block_ids)
                    dist.send(buf, dst=dst_decode_rank, tag=1000 + layer_idx)
            joined.record()
            joined.synchronize()
            active_tx["works"].clear()
            active_tx["bufs"].clear()
            t_tx_end = time.perf_counter()
            hashes = _digests(attn_modules, block_ids, len(prompt_ids)) if os.getenv("MAJIAN_PD_VERIFY") else None

            # Send first token + timing telemetry to Decode worker
            ctrl_to_decode[dst_decode_rank].put(
                (
                    "handoff_done",
                    req_id,
                    first_token,
                    start.elapsed_time(end),
                    end.elapsed_time(joined),
                    t_tx_end, hashes,
                )
            )

            # Free Prefill GPU blocks immediately once transferred
            bm.deallocate(seq)
    finally:
        for h in hooks:
            h.remove()
        dist.destroy_process_group()


def decode_worker_main(
    rank: int,
    world_size: int,
    gpu_id: int,
    model_path: str,
    rendezvous: str,
    ctrl_in: mp.Queue,
    result_q: mp.Queue,
    transfer_mode: str,
    memory: float,
    max_model_len: int,
    cuda_graph: bool,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.cuda.set_device(0)

    engine = LLM(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=128,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        gpu_memory_utilization=memory,
        schedule_policy="baseline",
        chunk_tokens=768,
        rendezvous=f"{rendezvous}_eng_{rank}",
        ipc_name=f"pd_d_{rank}",
        greedy=True,
        enforce_eager=not cuda_graph,
        fixed_decode_batch=int(os.getenv("MAJIAN_PD_BATCH", "0")),
    )

    dist.destroy_process_group()
    dist.init_process_group("nccl", init_method=rendezvous, world_size=world_size, rank=rank)

    attn_modules = [m for m in engine.model_runner.model.modules() if hasattr(m, "k_cache") and m.k_cache.numel() > 0]
    num_layers = len(attn_modules)
    block_size = engine.config.kvcache_block_size
    num_kv_heads = attn_modules[0].k_cache.size(2)
    head_dim = attn_modules[0].k_cache.size(3)
    kv_dtype = attn_modules[0].k_cache.dtype
    kv_rx_stream = torch.cuda.Stream()

    sched = engine.scheduler
    bm = sched.block_manager

    # Track incoming KV transfers & active decode telemetry
    pending_rx: dict[str, dict] = {}
    req_meta: dict[int, dict] = {}  # seq_id -> {req_id, submit_t, ticks, prefill_ms, tx_tail_ms}

    result_q.put(("ready", rank))

    try:
        while True:
            # Drain control messages (non-blocking if decoding active sequences, blocking if idle)
            block_wait = len(sched.running) == 0 and not pending_rx
            while True:
                try:
                    msg = ctrl_in.get(block=block_wait, timeout=0.05 if block_wait else 0.0)
                    block_wait = False
                except queue.Empty:
                    break

                if msg is None:
                    return
                kind = msg[0]
                if kind == "handoff_start":
                    _, req_id, src_rank, prompt_ids, max_tokens, num_blocks, submit_t, t_prefill_start = msg
                    seq = Sequence(prompt_ids, SamplingParams(max_tokens=max_tokens, ignore_eos=True))
                    # Pre-allocate physical GPU blocks on Decode GPU
                    # Reserve decode growth too. Never silently step other rows
                    # outside the telemetry loop or preempt into a decode-only path.
                    pages = lambda q: (q.num_prompt_tokens + q.max_tokens - 2) // block_size + 1
                    reserved = sum(pages(q) for q in sched.running)
                    reserved += sum(pages(e["seq"]) for e in pending_rx.values())
                    if reserved + pages(seq) > bm.num_blocks:
                        raise RuntimeError("PD workload exceeds decode KV reservation")
                    bm.allocate(seq, 0)
                    assert len(seq.block_table) == num_blocks
                    block_ids = torch.tensor(seq.block_table, device="cuda", dtype=torch.long)
                    kv_rx_stream.wait_stream(torch.cuda.current_stream())

                    # Post async NCCL irecv for all layers on dedicated kv_rx_stream!
                    rx_bufs = []
                    rx_works = []
                    with torch.cuda.stream(kv_rx_stream):
                        for layer_idx in range(num_layers):
                            buf = torch.empty(
                                (2, num_blocks, block_size, num_kv_heads, head_dim),
                                dtype=kv_dtype,
                                device="cuda",
                            )
                            w = dist.irecv(buf, src=src_rank, tag=1000 + layer_idx)
                            rx_bufs.append(buf)
                            rx_works.append(w)

                    # Queue the scatter immediately on the rx stream. Retain
                    # storage through completion, even if the host gets ahead.
                    with torch.cuda.stream(kv_rx_stream):
                        for m, work, buf in zip(attn_modules, rx_works, rx_bufs):
                            work.wait()
                            _scatter_layer_kv(buf, m.k_cache, m.v_cache, block_ids)
                        ready = torch.cuda.Event()
                        ready.record()
                    pending_rx[req_id] = dict(seq=seq, block_ids=block_ids, bufs=rx_bufs,
                                              works=rx_works, submit_t=submit_t, ready=ready)
                elif kind == "handoff_done":
                    _, req_id, first_token, prefill_ms, tx_tail_ms, t_handoff, hashes = msg
                    entry = pending_rx.pop(req_id)
                    seq = entry["seq"]
                    entry["ready"].synchronize()
                    if hashes is not None:
                        actual = _digests(attn_modules, entry["block_ids"], seq.num_prompt_tokens)
                        if actual != hashes:
                            raise RuntimeError(f"KV mismatch {req_id}, layers "
                                               f"{[i for i,h in enumerate(actual) if h != hashes[i]]}")
                    now = time.perf_counter()
                    # Admit directly into Decode running queue with 1st token already generated!
                    seq.num_cached_tokens = seq.num_prompt_tokens
                    seq.is_prefill = False
                    seq.status = SequenceStatus.RUNNING
                    seq.append_token(first_token)
                    if seq.num_completion_tokens >= seq.max_tokens:
                        seq.status = SequenceStatus.FINISHED
                        bm.deallocate(seq)
                        result_q.put(
                            (
                                "done",
                                {
                                    "req_id": req_id,
                                    "input_tokens": seq.num_prompt_tokens,
                                    "output_tokens": 1,
                                    "ttft_ms": (now - entry["submit_t"]) * 1000.0,
                                    "tpot_ms": 0.0,
                                    "max_itl_ms": 0.0,
                                    "e2e_ms": (now - entry["submit_t"]) * 1000.0,
                                    "forward_wall_gpu_ms": prefill_ms,
                                    "sender_tail_ms": tx_tail_ms,
                                    "tokens": list(seq.completion_token_ids),
                                },
                            )
                        )
                    else:
                        sched.running.append(seq)
                        req_meta[seq.seq_id] = {
                            "req_id": req_id,
                            "submit_t": entry["submit_t"],
                            "ticks": [now - entry["submit_t"]], "batches": [],
                            "prefill_ms": prefill_ms,
                            "tx_tail_ms": tx_tail_ms,
                        }

            if not sched.running:
                continue

            # Execute pure CUDA-Graph Decode step!
            batch, _ = sched.schedule()
            tids = engine.model_runner.run(batch, False)
            sched.postprocess(batch, tids, False)
            now = time.perf_counter()

            for seq in batch:
                meta = req_meta[seq.seq_id]
                meta["batches"].append(len(batch))
                meta["ticks"].append(now - meta["submit_t"])
                if seq.is_finished:
                    del req_meta[seq.seq_id]
                    ticks = meta["ticks"]
                    itls = [b - a for a, b in zip(ticks, ticks[1:])]
                    tpot = (ticks[-1] - ticks[0]) / max(1, len(ticks) - 1)
                    result_q.put(
                        (
                            "done",
                            {
                                "req_id": meta["req_id"], "batches": meta["batches"],
                                "input_tokens": seq.num_prompt_tokens,
                                "output_tokens": seq.num_completion_tokens,
                                "ttft_ms": ticks[0] * 1000.0,
                                "tpot_ms": tpot * 1000.0,
                                "max_itl_ms": (max(itls) * 1000.0) if itls else 0.0,
                                "e2e_ms": ticks[-1] * 1000.0,
                                "forward_wall_gpu_ms": meta["prefill_ms"],
                                "sender_tail_ms": meta["tx_tail_ms"],
                                "tokens": list(seq.completion_token_ids),
                            },
                        )
                    )
    finally:
        dist.destroy_process_group()
