import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 128
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.85
    tensor_parallel_size: int = 1
    schedule_policy: str = "unified"
    chunk_tokens: int = 768
    attn_backend: str = "flash2"  # flash2 | triton | triton-int8kv
    quantization: str = "none"  # none | w4a16 | w8a8
    use_radix_cache: bool = True
    cpu_kv_cache_gb: float = 0.0
    rendezvous: str = "tcp://localhost:2333"
    ipc_name: str = "nanovllm"
    greedy: bool = False
    full_vocab_gather: bool = False
    overlap_decode: bool = False
    piecewise_graph: bool = False
    dynamic_mixed: bool = False
    fixed_decode_batch: int = 0
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        if self.attn_backend not in ("flash2", "triton", "triton-int8kv"):
            raise ValueError(f"Unsupported attn_backend: {self.attn_backend}")
        if self.quantization not in ("none", "w4a16", "w4a16-sm86", "w8a8"):
            raise ValueError(f"Unsupported quantization: {self.quantization}")
        if self.piecewise_graph and self.dynamic_mixed:
            raise ValueError("choose a single mixed graph strategy")
        if self.overlap_decode or self.piecewise_graph or self.dynamic_mixed:
            if self.tensor_parallel_size != 1 or self.enforce_eager or self.fixed_decode_batch:
                raise ValueError("v3 acceleration requires TP=1, graphs and dynamic decode buckets")
        if self.fixed_decode_batch and (self.enforce_eager or not 1 <= self.fixed_decode_batch <= min(256,self.max_num_seqs)):
            raise ValueError("fixed_decode_batch requires an available graph bucket")
        if self.cpu_kv_cache_gb > 0 and (self.tensor_parallel_size != 1 or not self.use_radix_cache):
            raise ValueError("CPU KV offload requires TP=1 and RadixCache")
        if min(self.max_num_seqs, self.max_num_batched_tokens, self.chunk_tokens) < 1:
            raise ValueError("scheduler limits must be positive")
        assert os.path.isdir(self.model), f"Model directory not found: {self.model}"
        if self.attn_backend == "flash2":
            assert self.kvcache_block_size % 256 == 0, "flash2 backend requires kvcache_block_size % 256 == 0"
        else:
            assert self.kvcache_block_size in (16, 32, 64, 128, 256), (
                "triton backend supports kvcache_block_size in {16, 32, 64, 128, 256}"
            )
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        self.chunk_tokens = min(self.chunk_tokens, self.max_num_batched_tokens)
