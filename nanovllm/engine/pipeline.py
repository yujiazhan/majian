"""Bounded single-step lookahead and shape-specialized mixed graph segments."""
from dataclasses import replace
import torch
from nanovllm.utils.context import get_context, set_context


class DecodePipeline:
    """Only speculate writes inside the private, partially filled tail page.

    The scheduler is authoritative. A stale result is discarded; no next slot
    is hashed, counted or emitted until the real schedule accepts its ticket.
    """
    def __init__(self, runner):
        self.runner = runner
        self.stream = torch.cuda.Stream()
        self.host = [torch.empty(runner.graph_bs[-1], device="cpu", dtype=torch.long,
                                 pin_memory=True) for _ in range(2)]
        self.done = [torch.cuda.Event(), torch.cuda.Event()]
        self.pending = None
        self.index = 0
        self.hits = self.misses = self.drops = 0

    def discard(self):
        if self.pending is not None:
            self.drops += 1
            self.pending = None

    def _submit(self, n, length):
        r = self.runner
        r.decode_graph(n, length >= 2048).replay()
        ids = r.model.lm_head.greedy(r.graph_vars["outputs"][:n])
        self.index ^= 1
        i = self.index
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.host[i][:n].copy_(ids, non_blocking=True)
            ids.record_stream(self.stream)
            self.done[i].record()
        return ids, i

    def step(self, seqs):
        r = self.runner
        v = r.graph_vars
        n = len(seqs)
        sig = [(s.seq_id, len(s), s.block_table[-1]) for s in seqs]
        if self.pending is not None and self.pending[0] == sig:
            _, ids, i = self.pending
            self.pending = None
            self.hits += 1
        else:
            self.discard()
            self.misses += 1
            x, pos, _ = r.prepare_decode(seqs)
            r.stage_decode(x, pos)
            ids, i = self._submit(n, len(seqs[0]))
        if all(s.last_block_num_tokens < r.block_size and
               s.num_completion_tokens + 1 < s.max_tokens and
               len(s) < r.config.max_model_len for s in seqs):
            # Keep page table resident; advance the four changing columns on GPU.
            v["input_ids"][:n].copy_(ids)
            for name in ("positions", "context_lens", "slot_mapping"):
                v[name][:n].add_(1)
            nxt = [(key, size+1, block) for key, size, block in sig]
            self.pending = (nxt, *self._submit(n, len(seqs[0])+1))
        # A CPU consumer only waits for *this* ticket. The next forward is
        # already queued while the scheduler handles EOS, cancels and IPC.
        self.done[i].synchronize()
        return self.host[i][:n].tolist()


class MixedSegments:
    """Capture a bounded hot mixed shape in six-layer segments.

    All dynamic page/slot/position data is refreshed on each replay. LM head
    indexing remains eager so a partial prefill can finish without recapture.
    """
    names = ("slot_mapping", "decode_context_lens", "decode_block_tables",
             "prefill_cu_seqlens_q", "prefill_cu_seqlens_k", "prefill_block_tables")

    def __init__(self, runner):
        self.runner = runner
        self.shapes = {}
        self.segments = []
        self.key = None
        self.hits = 0

    def run(self, ids, positions):
        ctx = get_context()
        key = (ctx.num_decode_tokens, ctx.num_prefill_tokens, ctx.prefill_max_seqlen_q,
               ctx.prefill_cu_seqlens_q.numel())
        r = self.runner
        if self.key is None:
            # Only capture recurring full chunks. Keep a single bounded bucket.
            if ids.numel() != r.config.chunk_tokens:
                return r.model(ids, positions)
            self.shapes[key] = self.shapes.get(key, 0) + 1
            if self.shapes[key] < 2:
                return r.model(ids, positions)
            self._capture(ids, positions, ctx, key)
        if self.key != key:
            return r.model(ids, positions)
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        for name in self.names:
            dst, src = getattr(self.ctx, name), getattr(ctx, name)
            if name.endswith("block_tables"):
                dst[:, :src.size(1)].copy_(src)
            else:
                dst.copy_(src)
        for graph in self.segments:
            graph.replay()
        self.hits += 1
        return self.output

    def _capture(self, ids, positions, ctx, key):
        r = self.runner
        model = r.model.model
        self.ids = ids.clone()
        self.positions = positions.clone()
        self.ctx = replace(ctx, logit_indices=None, prefill_max_seqlen_k=r.config.max_model_len)
        width = (r.config.max_model_len+r.block_size-1)//r.block_size
        for name in self.names:
            src = getattr(ctx, name)
            if name.endswith("block_tables"):
                buf = src.new_zeros((src.size(0), width))
                buf[:, :src.size(1)].copy_(src)
            else:
                buf = src.clone()
            setattr(self.ctx, name, buf)
        set_context(**vars(self.ctx))
        try:
            # Warm up the exact padded strides before entering graph capture.
            model(self.ids, self.positions)
            pool = torch.cuda.graph_pool_handle()
            self.buffers = []
            h = residual = None
            for start in range(0, len(model.layers), 6):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    if start == 0:
                        h = model.embed_tokens(self.ids)
                    for layer in model.layers[start:start+6]:
                        h, residual = layer(self.positions, h, residual)
                    if start + 6 >= len(model.layers):
                        h, _ = model.norm(h, residual)
                self.buffers.append((h, residual))
                self.segments.append(graph)
            self.output = h
            self.key = key
        finally:
            set_context(**vars(ctx))


class DenseSegments:
    """Capture the dense regions between attention calls for a full token chunk.

    The batch split and all attention metadata stay dynamic. One graph for the
    embedding through QKV, one per layer for O/MLP and the next layer's QKV.
    No page writes or data-dependent operations during startup capture.
    """
    def __init__(self, runner):
        self.runner = runner
        self.hits = 0
        self.segments = []
        self.qkv = []
        self.size = runner.config.chunk_tokens
        model = runner.model.model
        attn = model.layers[0].self_attn
        self.ids = torch.zeros(self.size, device="cuda", dtype=torch.long)
        self.positions = self.ids.clone()
        self.attn_out = torch.zeros(self.size, attn.q_size, device="cuda",
                                    dtype=model.embed_tokens.weight.dtype)
        self._capture(model)

    @torch.inference_mode()
    def _capture(self, model):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(stream):
            for capture in (False, True):
                h = residual = None
                for i in range(len(model.layers)+1):
                    if capture:
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin(pool=pool)
                    try:
                        if i:
                            prev = model.layers[i-1]
                            h = prev.self_attn.o_proj(self.attn_out)
                            h, residual = prev.post_attention_layernorm(h, residual)
                            h = prev.mlp(h)
                        else:
                            h = model.embed_tokens(self.ids)
                        if i < len(model.layers):
                            layer = model.layers[i]
                            if i == 0:
                                h, residual = layer.input_layernorm(h), h
                            else:
                                h, residual = layer.input_layernorm(h, residual)
                            qkv = layer.self_attn.prepare_qkv(self.positions, h)
                            if capture:
                                self.qkv.append(qkv)
                        else:
                            h, _ = model.norm(h, residual)
                    finally:
                        if capture:
                            graph.capture_end()
                            self.segments.append(graph)
            self.output = h
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, ids, positions):
        if ids.numel() != self.size:
            return self.runner.model(ids, positions)
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        for graph, layer, qkv in zip(self.segments, self.runner.model.model.layers, self.qkv):
            graph.replay()
            out = layer.self_attn.attn(*qkv)
            self.attn_out.copy_(out.flatten(1))
        self.segments[-1].replay()
        self.hits += 1
        return self.output
