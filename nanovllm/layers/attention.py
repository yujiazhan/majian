import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](
        key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D
    )


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        self.k_scales = self.v_scales = torch.tensor([])
        self.attn_backend = "flash2"

    def _store_kv(self, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor):
        if self.attn_backend == "triton-int8kv":
            from nanovllm.kernels.paged_attention import store_kvcache_int8
            store_kvcache_int8(k, v, self.k_cache, self.v_cache, self.k_scales, self.v_scales, slot_mapping)
        else:
            store_kvcache(k, v, self.k_cache, self.v_cache, slot_mapping)

    def _decode_attn(
        self,
        q: torch.Tensor,
        context_lens: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> torch.Tensor:
        if self.attn_backend == "triton-int8kv":
            from nanovllm.kernels.paged_attention import paged_decode_attention_int8
            return paged_decode_attention_int8(
                q, self.k_cache, self.v_cache, self.k_scales, self.v_scales,
                context_lens, block_tables, self.scale,
            )
        if self.attn_backend == "triton":
            from nanovllm.kernels.paged_attention import paged_decode_attention_bf16
            return paged_decode_attention_bf16(
                q, self.k_cache, self.v_cache, context_lens, block_tables, self.scale,
            )
        return flash_attn_with_kvcache(
            q.unsqueeze(1),
            self.k_cache,
            self.v_cache,
            cache_seqlens=context_lens,
            block_table=block_tables,
            softmax_scale=self.scale,
            causal=True,
        ).squeeze(1)

    def _prefill_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        block_tables: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.attn_backend in ("triton", "triton-int8kv") and block_tables is not None:
            from nanovllm.kernels.paged_attention import paged_prefill_attention
            return paged_prefill_attention(
                q,
                self.k_cache,
                self.v_cache,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                block_tables,
                self.scale,
                k_scales=self.k_scales if self.attn_backend == "triton-int8kv" else None,
                v_scales=self.v_scales if self.attn_backend == "triton-int8kv" else None,
            )
        if block_tables is not None:
            k, v = self.k_cache, self.v_cache
        return flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_k=max_seqlen_k,
            cu_seqlens_k=cu_seqlens_k,
            softmax_scale=self.scale,
            causal=True,
            block_table=block_tables,
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            self._store_kv(k, v, context.slot_mapping)

        if context.is_mixed:
            d = context.num_decode_tokens
            o_dec = self._decode_attn(
                q[:d],
                context.decode_context_lens,
                context.decode_block_tables,
            )
            o_pre = self._prefill_attn(
                q[d:],
                k[d:],
                v[d:],
                context.prefill_cu_seqlens_q,
                context.prefill_cu_seqlens_k,
                context.prefill_max_seqlen_q,
                context.prefill_max_seqlen_k,
                context.prefill_block_tables,
            )
            return torch.cat((o_dec, o_pre), dim=0)

        if context.is_prefill:
            return self._prefill_attn(
                q,
                k,
                v,
                context.cu_seqlens_q,
                context.cu_seqlens_k,
                context.max_seqlen_q,
                context.max_seqlen_k,
                context.block_tables,
            )

        return self._decode_attn(q, context.context_lens, context.block_tables)
