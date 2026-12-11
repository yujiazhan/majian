import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    schedule_policy: str = "baseline"
    chunk_tokens: int = 256
    rendezvous: str = "tcp://localhost:2333"
    ipc_name: str = "nanovllm"
    compression: str = "none"
    svd_rank: int = 512
    greedy: bool = False
    full_vocab_gather: bool = False
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        if self.compression not in ("none", "int4", "int8", "svd"):
            raise ValueError("Unsupported compression")
        if self.compression != "none" and self.tensor_parallel_size != 1:
            raise ValueError("Quantized down projections require TP1 per replica")
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
