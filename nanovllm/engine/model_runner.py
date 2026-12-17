import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.radix_cache import KVOffloadManager
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.offload_manager: KVOffloadManager | None = None

        dist.init_process_group("nccl", config.rendezvous, world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        if config.quantization != "none":
            from nanovllm.kernels.quant_linear import apply_quantization
            self.quant_stats = apply_quantization(self.model, config.quantization)
        else:
            self.quant_stats = None
        self.sampler = Sampler()
        for module in self.model.modules():
            if hasattr(module, "attn_backend"):
                module.attn_backend = config.attn_backend
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        from nanovllm.engine.pipeline import DecodePipeline, MixedSegments, DenseSegments
        self.pipeline = DecodePipeline(self) if config.overlap_decode else None
        self.mixed_graph = MixedSegments(self) if config.piecewise_graph else None
        if config.dynamic_mixed:
            self.mixed_graph = DenseSegments(self)
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name=config.ipc_name, create=True, size=4 * 2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=config.ipc_name)
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager and hasattr(self, "graphs"):
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4 : n + 4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4 : n + 4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens = min(self.config.max_num_batched_tokens, 4096)
        seq_len = min(max_num_batched_tokens, self.config.max_model_len, 2048)
        num_seqs = max(1, min(max_num_batched_tokens // seq_len, self.config.max_num_seqs))
        seqs = [Sequence([0] * seq_len, block_size=self.block_size) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)

        is_int8_kv = config.attn_backend == "triton-int8kv"
        kv_dtype = torch.int8 if is_int8_kv else hf_config.dtype
        # Account for per-token-per-head FP16 scale overhead when using INT8 KV cache
        scale_bytes = (
            2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * 2 if is_int8_kv else 0
        )
        block_bytes = (
            2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * kv_dtype.itemsize
            + scale_bytes
        )
        # Reserve a small buffer for CUDA graph capture workspaces when enabled
        graph_reserve = 0 if self.enforce_eager else 256 * 1024 * 1024
        avail = int(total * config.gpu_memory_utilization - used - peak + current - graph_reserve)
        config.num_kvcache_blocks = max(1, avail // block_bytes)
        if self.world_size > 1:
            capacity = torch.tensor(config.num_kvcache_blocks, dtype=torch.long)
            dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
            config.num_kvcache_blocks = capacity.item()
        assert config.num_kvcache_blocks > 0

        self.kv_cache = torch.empty(
            2,
            hf_config.num_hidden_layers,
            config.num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=kv_dtype,
        )
        if is_int8_kv:
            self.kv_scales = torch.empty(
                2,
                hf_config.num_hidden_layers,
                config.num_kvcache_blocks,
                self.block_size,
                num_kv_heads,
                dtype=torch.float16,
            )
        else:
            self.kv_scales = None

        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                if is_int8_kv:
                    module.k_scales = self.kv_scales[0, layer_id]
                    module.v_scales = self.kv_scales[1, layer_id]
                layer_id += 1

        if config.cpu_kv_cache_gb > 0 and self.rank == 0:
            num_cpu_blocks = int(config.cpu_kv_cache_gb * (1024**3)) // block_bytes
            if num_cpu_blocks > 0:
                self.offload_manager = KVOffloadManager(
                    self.kv_cache, num_cpu_blocks, gpu_kv_scales=self.kv_scales
                )

    def prepare_block_tables(self, seqs: list[Sequence], width=None):
        max_len = width or max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        return torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

    def _append_prefill_slots(self, seq: Sequence, start: int, end: int, slot_mapping: list[int]):
        if not seq.block_table:
            return
        start_block = start // self.block_size
        end_block = (end + self.block_size - 1) // self.block_size
        for i in range(start_block, end_block):
            slot_start = seq.block_table[i] * self.block_size
            if i == start_block:
                slot_start += start % self.block_size
            if i != end_block - 1:
                slot_end = seq.block_table[i] * self.block_size + self.block_size
            else:
                slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
            slot_mapping.extend(range(slot_start, slot_end))

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids: list[int] = []
        positions: list[int] = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping: list[int] = []
        logit_indices: list[int] = []
        emit_seqs: list[Sequence] = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq.scheduled_prefill_tokens())
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            self._append_prefill_slots(seq, start, end, slot_mapping)
            if end == seq.num_tokens:
                logit_indices.append(cu_seqlens_q[-1] - 1)
                emit_seqs.append(seq)

        has_block_tables = bool(seqs and seqs[0].block_table)
        if has_block_tables and (
            cu_seqlens_k[-1] > cu_seqlens_q[-1] or self.config.attn_backend != "flash2"
        ):
            block_tables = self.prepare_block_tables(seqs)

        input_ids_t = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions_t = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_q_t = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_k_t = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        logit_idx_t = torch.tensor(logit_indices, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)
        set_context(
            True,
            cu_seqlens_q=cu_q_t,
            cu_seqlens_k=cu_k_t,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_t,
            block_tables=block_tables,
            logit_indices=logit_idx_t,
        )
        return input_ids_t, positions_t, emit_seqs

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        context_lens: list[int] = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        input_ids_t = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions_t = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        ctx_t = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        bt = self.prepare_block_tables(seqs)
        set_context(False, long_decode=len(seqs)==1 and len(seqs[0])>=2048, slot_mapping=slot_t, context_lens=ctx_t, block_tables=bt)
        return input_ids_t, positions_t, seqs

    def prepare_mixed(self, decode_seqs: list[Sequence], prefill_seqs: list[Sequence]):
        """Build unified tensor metadata for a Prefill+Decode Mixed Batching step."""
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        decode_context_lens: list[int] = []
        logit_indices: list[int] = []
        emit_seqs: list[Sequence] = []

        # 1. Decode tokens occupy [0 .. D-1]
        for idx, seq in enumerate(decode_seqs):
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            decode_context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
            logit_indices.append(idx)
            emit_seqs.append(seq)

        num_decode = len(decode_seqs)

        # 2. Prefill chunk tokens occupy [D .. D + P_tokens - 1]
        cu_q = [0]
        cu_k = [0]
        max_q = 0
        max_k = 0
        for seq in prefill_seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            input_ids.extend(seq.scheduled_prefill_tokens())
            positions.extend(range(start, end))
            cu_q.append(cu_q[-1] + seqlen_q)
            cu_k.append(cu_k[-1] + end)
            max_q = max(max_q, seqlen_q)
            max_k = max(max_k, end)
            self._append_prefill_slots(seq, start, end, slot_mapping)
            if end == seq.num_tokens:
                logit_indices.append(num_decode + cu_q[-1] - 1)
                emit_seqs.append(seq)

        num_prefill_tokens = cu_q[-1]
        input_ids_t = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions_t = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        dec_ctx_t = torch.tensor(decode_context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # Keep FA2 split selection independent of physical page count on
        # both mixed eager and graph paths.
        width = (self.config.max_model_len + self.block_size - 1) // self.block_size
        dec_bt = self.prepare_block_tables(decode_seqs, width)
        pre_cu_q = torch.tensor(cu_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        pre_cu_k = torch.tensor(cu_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        pre_bt = self.prepare_block_tables(prefill_seqs, width)
        logit_idx_t = torch.tensor(logit_indices, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)

        set_context(
            False,
            is_mixed=True,
            slot_mapping=slot_t,
            num_decode_tokens=num_decode,
            num_prefill_tokens=num_prefill_tokens,
            decode_context_lens=dec_ctx_t,
            decode_block_tables=dec_bt,
            prefill_cu_seqlens_q=pre_cu_q,
            prefill_cu_seqlens_k=pre_cu_k,
            prefill_max_seqlen_q=max_q,
            prefill_max_seqlen_k=self.config.max_model_len,
            prefill_block_tables=pre_bt,
            logit_indices=logit_idx_t,
        )
        return input_ids_t, positions_t, emit_seqs

    def _all_greedy(self, seqs: list[Sequence]) -> bool:
        if self.config.greedy:
            return True
        return all(s.temperature <= 1e-6 and s.repetition_penalty == 1.0 for s in seqs)

    def prepare_sample(self, seqs: list[Sequence]):
        temps = torch.tensor([s.temperature for s in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        top_ps = torch.tensor([s.top_p for s in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        top_ks = torch.tensor([s.top_k for s in seqs], dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        rep_pens = torch.tensor(
            [s.repetition_penalty for s in seqs], dtype=torch.float32, pin_memory=True
        ).cuda(non_blocking=True)
        seen = [s.token_ids for s in seqs] if any(s.repetition_penalty != 1.0 for s in seqs) else None
        return (temps, top_ps if any(s.top_p < 1 for s in seqs) else None,
                top_ks if any(s.top_k > 0 for s in seqs) else None, rep_pens, seen)

    @torch.inference_mode()
    def _forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, use_graph: bool) -> torch.Tensor:
        if not use_graph or self.enforce_eager or input_ids.size(0) > self.graph_bs[-1]:
            return self.model(input_ids, positions)
        bs = input_ids.size(0)
        target = self.config.fixed_decode_batch or bs
        if target < bs:
            raise ValueError("fixed decode bucket too small")
        graph = self.decode_graph(target, get_context().long_decode)
        self.stage_decode(input_ids, positions)
        graph.replay()
        return self.graph_vars["outputs"][:target]

    def decode_graph(self, n, long_decode):
        if n == 1 and long_decode and "long" in self.graphs:
            return self.graphs["long"]
        return self.graphs[next(x for x in self.graph_bs if x >= n)]

    def stage_decode(self, input_ids, positions):
        context = get_context()
        bs = input_ids.size(0)
        graph_vars = self.graph_vars
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph_vars["context_lens"].zero_()
        graph_vars["context_lens"][:bs] = context.context_lens
        graph_vars["block_tables"][:bs, : context.block_tables.size(1)] = context.block_tables

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        if self.offload_manager is not None:
            self.offload_manager.sync_pending_for_compute()

        decode_seqs = [s for s in seqs if not s.is_prefill]
        prefill_seqs = [s for s in seqs if s.is_prefill]

        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None:
            if (not prefill_seqs and len(seqs) <= self.graph_bs[-1]
                    and self._all_greedy(seqs) and not self.config.full_vocab_gather):
                try:
                    return pipeline.step(seqs)
                finally:
                    reset_context()
            pipeline.discard()
        if decode_seqs and prefill_seqs:
            input_ids, positions, emit_seqs = self.prepare_mixed(decode_seqs, prefill_seqs)
            use_graph = False
        elif prefill_seqs:
            input_ids, positions, emit_seqs = self.prepare_prefill(prefill_seqs)
            use_graph = False
        else:
            input_ids, positions, emit_seqs = self.prepare_decode(decode_seqs)
            use_graph = True

        if decode_seqs and prefill_seqs and self.mixed_graph is not None:
            hidden = self.mixed_graph.run(input_ids, positions)
        else:
            hidden = self._forward_hidden(input_ids, positions, use_graph=use_graph)

        if not emit_seqs:
            reset_context()
            return [] if self.rank == 0 else None

        all_greedy = self._all_greedy(emit_seqs)
        token_ids = None
        if all_greedy and not self.config.full_vocab_gather:
            tokens = self.model.lm_head.greedy(hidden)
            if tokens is not None:
                tokens = tokens[:len(emit_seqs)]
            if self.rank == 0:
                token_ids = tokens.tolist()
        else:
            logits = self.model.compute_logits(hidden)
            if logits is not None:
                logits = logits[:len(emit_seqs)]
            if self.rank == 0:
                if all_greedy:
                    tokens = logits.argmax(dim=-1)
                else:
                    temps, top_ps, top_ks, rep_pens, seen = self.prepare_sample(emit_seqs)
                    tokens = self.sampler(logits, temps, top_ps, top_ks, rep_pens, seen)
                token_ids = tokens.tolist()
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 256)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [b for b in (1, 2, 4, 8) if b <= max_bs] + list(range(16, max_bs + 1, 16))
        if self.graph_bs[-1] < max_bs:
            self.graph_bs.append(max_bs)
        self.graphs = {}
        self.graph_pool = None

        keys = list(reversed(self.graph_bs))
        if config.attn_backend=="triton-int8kv" and self.block_size==16 and config.max_model_len>=2048:
            keys.append("long")
        for key in keys:
            bs = 1 if key=="long" else key
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                long_decode=key=="long",
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
            )
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[key] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
