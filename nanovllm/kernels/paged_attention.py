"""High-performance Triton Paged Attention kernels for Majian-Serve v2.

v2 Hardware-Aware Optimizations (Ampere SM86 / RTX 3090):
1. GQA-Fused Split-K FlashDecoding: launches 1 CTA per (seq, kv_head, split) instead of
   per q_head, loading K/V from HBM ONCE and serving all GQA_RATIO Q heads via Tensor Core
   `tl.dot` (4x HBM traffic reduction for GQA=4!).
2. Online per-token per-head INT8 KV quantization (`store_kvcache_int8`) with fused
   in-register dequantization before Tensor Core MMA (additional ~2x KV HBM reduction
   and ~2x KV cache capacity).
3. Arbitrary page `block_size` (16, 32, 64, 128, 256) — breaks FlashAttention-2's
   `block_size % 256 == 0` limitation for fine-grained RadixTree prefix sharing.
4. `num_stages=3` async global->shared software pipelining + `evict_first` streaming hint.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _store_kvcache_int8_kernel(
    k_ptr,
    k_stride_tok,
    k_stride_h,
    v_ptr,
    v_stride_tok,
    v_stride_h,
    k_cache_ptr,
    v_cache_ptr,
    kc_stride_slot,
    kc_stride_h,
    k_scale_ptr,
    v_scale_ptr,
    ks_stride_slot,
    ks_stride_h,
    slot_mapping_ptr,
    HEAD_DIM: tl.constexpr,
):
    tok_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + tok_idx)
    if slot < 0:
        return

    d = tl.arange(0, HEAD_DIM)
    k = tl.load(k_ptr + tok_idx * k_stride_tok + head_idx * k_stride_h + d).to(tl.float32)
    v = tl.load(v_ptr + tok_idx * v_stride_tok + head_idx * v_stride_h + d).to(tl.float32)

    k_max = tl.maximum(tl.max(tl.abs(k), axis=0), 1e-6)
    v_max = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-6)
    k_scale = k_max / 127.0
    v_scale = v_max / 127.0

    k_q = tl.extra.cuda.libdevice.rint(k / k_scale)
    k_q = tl.minimum(tl.maximum(k_q, -127.0), 127.0).to(tl.int8)
    v_q = tl.extra.cuda.libdevice.rint(v / v_scale)
    v_q = tl.minimum(tl.maximum(v_q, -127.0), 127.0).to(tl.int8)

    dst = slot * kc_stride_slot + head_idx * kc_stride_h + d
    tl.store(k_cache_ptr + dst, k_q)
    tl.store(v_cache_ptr + dst, v_q)

    s_dst = slot * ks_stride_slot + head_idx * ks_stride_h
    tl.store(k_scale_ptr + s_dst, k_scale.to(tl.float16))
    tl.store(v_scale_ptr + s_dst, v_scale.to(tl.float16))


def store_kvcache_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """Quantize and scatter K/V tokens into paged INT8 KV cache + FP16 scales."""
    N, num_kv_heads, head_dim = key.shape
    k_flat = k_cache.view(-1, num_kv_heads, head_dim)
    v_flat = v_cache.view(-1, num_kv_heads, head_dim)
    ks_flat = k_scales.view(-1, num_kv_heads)
    vs_flat = v_scales.view(-1, num_kv_heads)
    _store_kvcache_int8_kernel[(N, num_kv_heads)](
        key,
        key.stride(0),
        key.stride(1),
        value,
        value.stride(0),
        value.stride(1),
        k_flat,
        v_flat,
        k_flat.stride(0),
        k_flat.stride(1),
        ks_flat,
        vs_flat,
        ks_flat.stride(0),
        ks_flat.stride(1),
        slot_mapping,
        HEAD_DIM=head_dim,
        num_warps=2,
    )


@triton.jit
def _paged_decode_gqa_splitk_stage1(
    q_ptr,
    q_stride_b,
    q_stride_h,
    k_cache_ptr,
    v_cache_ptr,
    kc_stride_blk,
    kc_stride_pos,
    kc_stride_h,
    k_scale_ptr,
    v_scale_ptr,
    ks_stride_blk,
    ks_stride_pos,
    ks_stride_h,
    context_lens_ptr,
    block_tables_ptr,
    bt_stride_b,
    mid_o_ptr,
    mid_o_stride_b,
    mid_o_stride_h,
    mid_o_stride_s,
    mid_lse_ptr,
    mid_lse_stride_b,
    mid_lse_stride_h,
    sm_scale,
    GQA_RATIO: tl.constexpr,
    GQA_PAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_INT8: tl.constexpr,
):
    """GQA-Fused Tensor-Core Split-K Paged Decode Attention (Stage 1).

    Each CTA owns (seq_idx, kv_head, split_idx) and processes ALL GQA_RATIO query heads
    simultaneously, reading K/V from HBM exactly once per KV head.
    """
    seq_idx = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_idx = tl.program_id(2)

    seq_len = tl.load(context_lens_ptr + seq_idx)
    num_tiles = (seq_len + BLOCK_N - 1) // BLOCK_N
    tiles_per_split = (num_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    start_tile = split_idx * tiles_per_split
    end_tile = tl.minimum(start_tile + tiles_per_split, num_tiles)

    g_offs = tl.arange(0, GQA_PAD)
    g_mask = g_offs < GQA_RATIO
    q_heads = kv_head * GQA_RATIO + g_offs

    lse_ptrs = mid_lse_ptr + seq_idx * mid_lse_stride_b + q_heads * mid_lse_stride_h + split_idx
    if start_tile >= end_tile:
        tl.store(lse_ptrs, float("-inf"), mask=g_mask)
        return

    d_offs = tl.arange(0, HEAD_DIM)
    q_ptrs = q_ptr + seq_idx * q_stride_b + q_heads[:, None] * q_stride_h + d_offs[None, :]
    q = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0)
    q_dtype = q.dtype

    m_i = tl.full([GQA_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([GQA_PAD], dtype=tl.float32)
    acc = tl.zeros([GQA_PAD, HEAD_DIM], dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    bt_row = block_tables_ptr + seq_idx * bt_stride_b

    for tile_idx in range(start_tile, end_tile):
        start_pos = tile_idx * BLOCK_N
        pos = start_pos + n_offs
        mask = pos < seq_len

        logical_blk = start_pos // BLOCK_SIZE
        in_blk_start = start_pos % BLOCK_SIZE
        phys_blk = tl.load(bt_row + logical_blk)

        in_blk_offs = in_blk_start + n_offs
        kv_ptrs = (
            phys_blk * kc_stride_blk
            + in_blk_offs[:, None] * kc_stride_pos
            + kv_head * kc_stride_h
            + d_offs[None, :]
        )
        k_raw = tl.load(k_cache_ptr + kv_ptrs, mask=mask[:, None], other=0, eviction_policy="evict_first")
        v_raw = tl.load(v_cache_ptr + kv_ptrs, mask=mask[:, None], other=0, eviction_policy="evict_first")

        if IS_INT8:
            s_ptrs = phys_blk * ks_stride_blk + in_blk_offs * ks_stride_pos + kv_head * ks_stride_h
            ks = tl.load(k_scale_ptr + s_ptrs, mask=mask, other=0.0).to(tl.float32)
            vs = tl.load(v_scale_ptr + s_ptrs, mask=mask, other=0.0).to(tl.float32)
            # Tensor-Core Q @ K^T in q_dtype, then apply per-token k_scale in FP32!
            # Avoids casting K to FP32 and back before MMA while preserving exact per-token scale!
            qk = tl.dot(q, tl.trans(k_raw.to(q_dtype))).to(tl.float32) * (ks[None, :] * sm_scale)
            v = (v_raw.to(tl.float32) * vs[:, None]).to(q_dtype)
        else:
            qk = tl.dot(q, tl.trans(k_raw.to(q_dtype))).to(tl.float32) * sm_scale
            v = v_raw.to(q_dtype)

        qk = tl.where(mask[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(q_dtype), v).to(tl.float32)
        m_i = m_new

    out_ptrs = (
        mid_o_ptr
        + seq_idx * mid_o_stride_b
        + q_heads[:, None] * mid_o_stride_h
        + split_idx * mid_o_stride_s
        + d_offs[None, :]
    )
    tl.store(out_ptrs, acc / l_i[:, None], mask=g_mask[:, None])
    tl.store(lse_ptrs, m_i + tl.log(l_i), mask=g_mask)


@triton.jit
def _paged_decode_splitk_reduce(
    mid_o_ptr,
    mid_o_stride_b,
    mid_o_stride_h,
    mid_o_stride_s,
    mid_lse_ptr,
    mid_lse_stride_b,
    mid_lse_stride_h,
    out_ptr,
    out_stride_b,
    out_stride_h,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    q_head = tl.program_id(1)

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_ptrs = mid_lse_ptr + seq_idx * mid_lse_stride_b + q_head * mid_lse_stride_h + s_offs
    lse = tl.load(lse_ptrs)
    max_lse = tl.max(lse, axis=0)
    weights = tl.where(lse == float("-inf"), 0.0, tl.exp(lse - max_lse))
    norm_w = weights / tl.maximum(tl.sum(weights, axis=0), 1.0)

    d_offs = tl.arange(0, HEAD_DIM)
    o_ptrs = (
        mid_o_ptr
        + seq_idx * mid_o_stride_b
        + q_head * mid_o_stride_h
        + s_offs[:, None] * mid_o_stride_s
        + d_offs[None, :]
    )
    o_all = tl.load(o_ptrs, mask=(lse != float("-inf"))[:, None], other=0.0)
    acc = tl.sum(norm_w[:, None] * o_all, axis=0)
    tl.store(
        out_ptr + seq_idx * out_stride_b + q_head * out_stride_h + d_offs,
        acc.to(out_ptr.dtype.element_ty),
    )


def _choose_num_splits(batch_size: int, num_kv_heads: int) -> int:
    # Target >= 128 CTAs to saturate all 82 SMs on RTX 3090 with high occupancy.
    total_kv_heads = batch_size * num_kv_heads
    if total_kv_heads <= 16:
        return 16
    if total_kv_heads <= 64:
        return 8
    if total_kv_heads <= 128:
        return 4
    return 2


def _paged_decode_impl(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    sm_scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    B, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    gqa_ratio = num_q_heads // num_kv_heads
    gqa_pad = max(16, triton.next_power_of_2(gqa_ratio))
    is_int8 = k_scales is not None
    from nanovllm.utils.context import get_context
    # Host-known lengths select a graph bucket, never synchronize context_lens.
    long_single = (B == 1 and num_kv_heads == 8 and head_dim == 128 and is_int8
                   and block_size == 16 and get_context().long_decode)
    num_splits = 32 if long_single else _choose_num_splits(B, num_kv_heads)
    # Largest tile <= 64 that evenly divides block_size (16->16, 32->32, 64/128/256->64)
    block_n = min(block_size, 64)

    mid_o = torch.empty((B, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, num_q_heads, num_splits), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)

    ks_ptr = k_scales if is_int8 else k_cache
    vs_ptr = v_scales if is_int8 else v_cache
    ks_s0 = k_scales.stride(0) if is_int8 else 0
    ks_s1 = k_scales.stride(1) if is_int8 else 0
    ks_s2 = k_scales.stride(2) if is_int8 else 0

    _paged_decode_gqa_splitk_stage1[(B, num_kv_heads, num_splits)](
        q,
        q.stride(0),
        q.stride(1),
        k_cache,
        v_cache,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        ks_ptr,
        vs_ptr,
        ks_s0,
        ks_s1,
        ks_s2,
        context_lens,
        block_tables,
        block_tables.stride(0),
        mid_o,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse,
        mid_lse.stride(0),
        mid_lse.stride(1),
        sm_scale,
        GQA_RATIO=gqa_ratio,
        GQA_PAD=gqa_pad,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
        IS_INT8=is_int8,
        num_warps=4,
        num_stages=2,
    )

    _paged_decode_splitk_reduce[(B, num_q_heads)](
        mid_o,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse,
        mid_lse.stride(0),
        mid_lse.stride(1),
        out,
        out.stride(0),
        out.stride(1),
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
        num_warps=2,
    )
    return out


def paged_decode_attention_bf16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _paged_decode_impl(q, k_cache, v_cache, context_lens, block_tables, sm_scale)


def paged_decode_attention_int8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _paged_decode_impl(
        q, k_cache, v_cache, context_lens, block_tables, sm_scale, k_scales=k_scales, v_scales=v_scales
    )


@triton.jit
def _paged_prefill_kernel(
    q_ptr,
    q_stride_tok,
    q_stride_h,
    k_cache_ptr,
    v_cache_ptr,
    kc_stride_blk,
    kc_stride_pos,
    kc_stride_h,
    k_scale_ptr,
    v_scale_ptr,
    ks_stride_blk,
    ks_stride_pos,
    ks_stride_h,
    cu_seqlens_q_ptr,
    cu_seqlens_k_ptr,
    block_tables_ptr,
    bt_stride_b,
    out_ptr,
    out_stride_tok,
    out_stride_h,
    sm_scale,
    GQA_RATIO: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_INT8: tl.constexpr,
):
    pid_m = tl.program_id(0)
    q_head = tl.program_id(1)
    seq_idx = tl.program_id(2)

    q_start = tl.load(cu_seqlens_q_ptr + seq_idx)
    q_end = tl.load(cu_seqlens_q_ptr + seq_idx + 1)
    q_len = q_end - q_start
    m_start = pid_m * BLOCK_M
    if m_start >= q_len:
        return

    k_start = tl.load(cu_seqlens_k_ptr + seq_idx)
    k_end = tl.load(cu_seqlens_k_ptr + seq_idx + 1)
    kv_len = k_end - k_start
    prefix_len = kv_len - q_len

    kv_head = q_head // GQA_RATIO
    m_offs = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_offs < q_len
    d_offs = tl.arange(0, HEAD_DIM)

    q_ptrs = q_ptr + (q_start + m_offs[:, None]) * q_stride_tok + q_head * q_stride_h + d_offs[None, :]
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    q_dtype = q.dtype

    q_abs_pos = prefix_len + m_offs
    max_k = tl.minimum(kv_len, prefix_len + m_start + BLOCK_M)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    bt_row = block_tables_ptr + seq_idx * bt_stride_b

    for start_n in range(0, max_k, BLOCK_N):
        k_pos = start_n + n_offs
        k_mask = k_pos < kv_len

        logical_blk = start_n // BLOCK_SIZE
        in_blk_start = start_n % BLOCK_SIZE
        phys_blk = tl.load(bt_row + logical_blk)

        in_blk_offs = in_blk_start + n_offs
        kv_ptrs = (
            phys_blk * kc_stride_blk
            + in_blk_offs[:, None] * kc_stride_pos
            + kv_head * kc_stride_h
            + d_offs[None, :]
        )
        k_raw = tl.load(k_cache_ptr + kv_ptrs, mask=k_mask[:, None], other=0)
        v_raw = tl.load(v_cache_ptr + kv_ptrs, mask=k_mask[:, None], other=0)

        if IS_INT8:
            s_ptrs = phys_blk * ks_stride_blk + in_blk_offs * ks_stride_pos + kv_head * ks_stride_h
            ks = tl.load(k_scale_ptr + s_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            vs = tl.load(v_scale_ptr + s_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k_raw.to(q_dtype))).to(tl.float32) * (ks[None, :] * sm_scale)
            v = (v_raw.to(tl.float32) * vs[:, None]).to(q_dtype)
        else:
            qk = tl.dot(q, tl.trans(k_raw.to(q_dtype))).to(tl.float32) * sm_scale
            v = v_raw.to(q_dtype)

        causal_mask = (k_pos[None, :] <= q_abs_pos[:, None]) & k_mask[None, :]
        qk = tl.where(causal_mask, qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(q_dtype), v).to(tl.float32)
        m_i = m_new

    out = (acc / l_i[:, None]).to(q_dtype)
    out_ptrs = out_ptr + (q_start + m_offs[:, None]) * out_stride_tok + q_head * out_stride_h + d_offs[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None])


def paged_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    block_tables: torch.Tensor,
    sm_scale: float,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    _, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    num_seqs = cu_seqlens_q.numel() - 1
    gqa_ratio = num_q_heads // num_kv_heads
    is_int8 = k_scales is not None
    block_m = 64
    block_n = min(block_size, 32)

    out = torch.empty_like(q)
    ks_ptr = k_scales if is_int8 else k_cache
    vs_ptr = v_scales if is_int8 else v_cache
    ks_s0 = k_scales.stride(0) if is_int8 else 0
    ks_s1 = k_scales.stride(1) if is_int8 else 0
    ks_s2 = k_scales.stride(2) if is_int8 else 0

    grid = (triton.cdiv(max_seqlen_q, block_m), num_q_heads, num_seqs)
    _paged_prefill_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        k_cache,
        v_cache,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        ks_ptr,
        vs_ptr,
        ks_s0,
        ks_s1,
        ks_s2,
        cu_seqlens_q,
        cu_seqlens_k,
        block_tables,
        block_tables.stride(0),
        out,
        out.stride(0),
        out.stride(1),
        sm_scale,
        GQA_RATIO=gqa_ratio,
        BLOCK_SIZE=block_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        IS_INT8=is_int8,
        num_warps=4,
        num_stages=2,
    )
    return out
