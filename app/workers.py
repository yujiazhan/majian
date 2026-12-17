"""Multi-replica inference worker pool with step-batched IPC, cache-aware routing, and live telemetry."""
import atexit
import asyncio
from collections import deque
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from time import perf_counter
import uuid

from .routing import ReplicaState, prefix_hashes


def worker(
    conn,
    gpus: str,
    model: str,
    policy: str,
    chunk: int,
    memory: float,
    rendezvous: str,
    ident: str,
    cuda_graph: bool,
    report_cache: bool,
    max_num_seqs: int,
    max_model_len: int,
    block_size: int,
    attn_backend: str,
    quantization: str,
    cpu_kv_cache_gb: float,
    use_radix_cache: bool,
    full_vocab_gather: bool,
    overlap_decode: bool,
    piecewise_graph: bool,
    dynamic_mixed: bool,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from nanovllm import LLM, SamplingParams

    engine = LLM(
        model,
        tensor_parallel_size=len(gpus.split(",")),
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        max_num_batched_tokens=max(max_model_len, chunk),
        gpu_memory_utilization=memory,
        schedule_policy=policy,
        chunk_tokens=chunk,
        kvcache_block_size=block_size,
        attn_backend=attn_backend,
        quantization=quantization,
        cpu_kv_cache_gb=cpu_kv_cache_gb,
        use_radix_cache=use_radix_cache,
        full_vocab_gather=full_vocab_gather,
        overlap_decode=overlap_decode,
        piecewise_graph=piecewise_graph,
        dynamic_mixed=dynamic_mixed,
        rendezvous=rendezvous,
        ipc_name=ident,
        greedy=False,
        enforce_eager=not cuda_graph,
    )
    sched = engine.scheduler
    manager = sched.block_manager
    if report_cache:
        manager.events = []

    seqs = {}
    keys = {}
    new_requests = set()

    def forget(key, seq):
        seqs.pop(key, None)
        keys.pop(seq.seq_id, None)
        new_requests.discard(seq.seq_id)

    conn.send(("ready", engine.config.num_kvcache_blocks, manager.block_size))
    step_counter = 0

    while True:
        if engine.is_finished():
            conn.poll(None)
        while conn.poll():
            msg = conn.recv()
            kind = msg[0]
            if kind == "stop":
                atexit.unregister(engine.exit)
                engine.exit()
                return
            key = msg[1]
            if kind == "cancel":
                seq = seqs.get(key)
                if seq is not None:
                    if seq in sched.running:
                        sched.running.remove(seq)
                    elif seq in sched.waiting:
                        sched.waiting.remove(seq)
                    sched.block_manager.deallocate(seq)
                    forget(key, seq)
            elif kind == "add":
                _, _, ids, output, ignore_eos, temperature, top_p, top_k, rep_penalty = msg
                sp = SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_penalty,
                    max_tokens=output,
                    ignore_eos=ignore_eos,
                )
                seq = engine.add_request(ids, sp)
                seqs[key] = seq
                keys[seq.seq_id] = key
                new_requests.add(seq.seq_id)

        if engine.is_finished():
            continue

        started = perf_counter()
        batch, is_prefill = sched.schedule()
        prefill_n = sum(seq.num_scheduled_tokens for seq in batch if seq.is_prefill)
        decode_n = sum(not seq.is_prefill for seq in batch)
        hits = sum(seq.num_cached_tokens for seq in batch if seq.seq_id in new_requests)
        new_requests.difference_update(seq.seq_id for seq in batch)
        prev_lens = [seq.num_tokens for seq in batch]

        token_ids = engine.model_runner.call("run", batch, is_prefill)
        sched.postprocess(batch, token_ids, is_prefill)
        duration = perf_counter() - started

        # Step-batched IPC: pack all newly produced tokens into a single message per model step.
        emitted = []
        for seq, prev_n in zip(batch, prev_lens):
            if seq.num_tokens > prev_n:
                key = keys[seq.seq_id]
                finished = seq.is_finished
                emitted.append((key, seq.last_token, finished))
                if finished:
                    forget(key, seq)

        events = list(manager.events) if report_cache and manager.events else None
        if report_cache and manager.events:
            manager.events.clear()

        step_counter += 1
        telem = None
        if step_counter % 16 == 0 or not emitted or engine.is_finished():
            telem = manager.telemetry() if hasattr(manager, "telemetry") else {}
            if engine.model_runner.pipeline:
                telem["overlap_hits"] = engine.model_runner.pipeline.hits
                telem["overlap_drops"] = engine.model_runner.pipeline.drops
            if engine.model_runner.mixed_graph:
                telem["mixed_replays"] = engine.model_runner.mixed_graph.hits
            telem["mixed_steps"] = sched.mixed_steps
            telem["pure_decode_steps"] = sched.pure_decode_steps
            telem["pure_prefill_steps"] = sched.pure_prefill_steps
            telem["preemptions"] = sched.total_preemptions
            telem["waiting"] = len(sched.waiting)
            telem["running"] = len(sched.running)

        conn.send(("step_batch", prefill_n, decode_n, duration, hits, events, emitted, telem))


class Pool:
    def __init__(
        self,
        groups: list[str],
        model: str,
        policy: str,
        chunk: int,
        memory: float,
        routing: str,
        cuda_graph: bool = False,
        max_num_seqs: int = 128,
        max_model_len: int = 8192,
        max_inflight: int = 512,
        block_size: int = 256,
        attn_backend: str = "flash2",
        quantization: str = "none",
        cpu_kv_cache_gb: float = 0.0,
        use_radix_cache: bool = True,
        full_vocab_gather: bool = False,
        overlap_decode: bool = False,
        piecewise_graph: bool = False,
        dynamic_mixed: bool = False,
    ):
        self.jobs: dict[str, tuple[int, int, asyncio.Queue]] = {}
        self.load = [0] * len(groups)
        self.order = deque(range(len(groups)))
        self.routing = routing
        self.max_inflight = max_inflight
        self.max_model_len = max_model_len
        self.states = [ReplicaState() for _ in groups]
        self.telemetry: list[dict] = [{} for _ in groups]
        self.block_size: dict[int, int] = {}
        self.remaining: dict[str, list[int]] = {}
        self.procs, self.conns, self.ready = [], [], set()
        self.tmp = tempfile.TemporaryDirectory(prefix="majian-")
        self.loop = asyncio.get_running_loop()
        self.capacity: dict[int, int] = {}

        # Global serving metrics
        self.total_requests = 0
        self.total_tokens_generated = 0

        ctx = mp.get_context("spawn")
        report_cache = routing in ("cache", "cache-load")
        for i, group in enumerate(groups):
            conn, child = ctx.Pipe()
            rdv = Path(self.tmp.name, f"rdv-{i}").as_uri()
            proc = ctx.Process(
                target=worker,
                args=(
                    child,
                    group,
                    model,
                    policy,
                    chunk,
                    memory,
                    rdv,
                    "mj" + uuid.uuid4().hex,
                    cuda_graph,
                    report_cache,
                    max_num_seqs,
                    max_model_len,
                    block_size,
                    attn_backend,
                    quantization,
                    cpu_kv_cache_gb,
                    use_radix_cache,
                    full_vocab_gather,
                    overlap_decode,
                    piecewise_graph,
                    dynamic_mixed,
                ),
            )
            proc.start()
            child.close()
            self.procs.append(proc)
            self.conns.append(conn)
            self.loop.add_reader(conn.fileno(), self.receive, i)

    def receive(self, i: int):
        conn = self.conns[i]
        state = self.states[i]
        try:
            while conn.poll():
                msg = conn.recv()
                kind = msg[0]
                if kind == "ready":
                    self.ready.add(i)
                    self.block_size[i] = msg[2]
                    self.capacity[i] = msg[1] * msg[2]
                elif kind == "step_batch":
                    _, prefill_n, decode_n, duration, reused, events, emitted, telem = msg
                    state.observe_step(prefill_n, decode_n, duration, reused)
                    if events:
                        for added, block in events:
                            if added:
                                state.hashes.add(block)
                            else:
                                state.hashes.discard(block)
                    if telem is not None:
                        self.telemetry[i] = telem
                    for key, token_id, finished in emitted:
                        job = self.jobs.get(key)
                        if job is not None:
                            pending = self.remaining[key]
                            if pending[0] > 0:
                                state.pending_prefill -= pending[0]
                                pending[0] = 0
                            pending[1] -= 1
                            state.pending_decode -= 1
                            self.total_tokens_generated += 1
                            job[2].put_nowait((token_id, finished))
        except (EOFError, OSError):
            self.ready.discard(i)
            state.hashes.clear()
            try:
                self.loop.remove_reader(conn.fileno())
            except Exception:
                pass
            for owner, _, q in self.jobs.values():
                if owner == i:
                    q.put_nowait(None)

    def submit(
        self,
        ids: list[int],
        output: int,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
        repetition_penalty: float = 1.0,
    ):
        cost = len(ids) + output
        eligible = [i for i in self.order if i in self.ready and cost <= self.capacity[i]]
        if not eligible or len(self.jobs) >= self.max_inflight:
            raise ValueError("副本未就绪、上下文过大或队列已满")
        uncached = len(ids)
        if self.routing in ("cache", "cache-load"):
            size = self.block_size[eligible[0]]
            chain = list(prefix_hashes(ids, size))
            misses = {idx: len(ids) - self.states[idx].overlap(chain, size) for idx in eligible}
            if self.routing == "cache":
                i = min(eligible, key=lambda idx: (misses[idx], self.load[idx]))
            else:
                i = min(eligible, key=lambda idx: self.states[idx].cost(misses[idx]))
            uncached = misses[i]
        elif self.routing == "tokens":
            i = min(eligible, key=self.load.__getitem__)
        else:
            i = eligible[0]

        self.order.rotate(-self.order.index(i) - 1)
        key = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self.conns[i].send(("add", key, ids, output, ignore_eos, temperature, top_p, top_k, repetition_penalty))
        self.jobs[key] = (i, cost, q)
        self.load[i] += cost
        self.remaining[key] = [uncached, output]
        self.states[i].pending_prefill += uncached
        self.states[i].pending_decode += output
        self.total_requests += 1
        return key, i, q

    def release(self, key: str, finished: bool):
        job = self.jobs.pop(key, None)
        if job is None:
            return
        i, cost, _ = job
        self.load[i] -= cost
        prefill, decode = self.remaining.pop(key)
        self.states[i].pending_prefill -= prefill
        self.states[i].pending_decode -= decode
        if not finished and i in self.ready:
            try:
                self.conns[i].send(("cancel", key))
            except (EOFError, OSError):
                pass

    def close(self):
        for i, conn in enumerate(self.conns):
            try:
                self.loop.remove_reader(conn.fileno())
            except Exception:
                pass
            if self.procs[i].is_alive():
                try:
                    conn.send(("stop",))
                except (EOFError, OSError):
                    pass
        for proc, conn in zip(self.procs, self.conns):
            proc.join(45)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            conn.close()
        self.tmp.cleanup()
