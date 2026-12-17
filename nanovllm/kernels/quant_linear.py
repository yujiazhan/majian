"""High-performance Triton W4A16 & Fused-Quant W8A8 Linear Kernels for Majian-Serve v2.

v2 Hardware-Aware Optimizations (Ampere SM86 / RTX 3090):
1. Zero-duplicate packed INT4 loading: loads `[BLOCK_K, BLOCK_N // 8]` packed int32 once
   (coalesced 128-bit HBM transactions) and unpacks 8 nibbles in registers via bitshift+reshape!
2. Split-K Small-Batch W4A16 Tensor-Core GEMM for ALL Decode batches (M = 1..32), saturating
   all 82 SMs of RTX 3090 instead of stalling with 40 CTAs!
3. Full-layer coverage (qkv_proj, o_proj, gate_up_proj, down_proj) with TP >= 1 support.
"""
import torch
from torch import nn
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _w4a16_splitk_small_m_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    mins_ptr,
    out_ptr,
    M,
    N,
    K,
    x_stride_m,
    qw_stride_k,
    s_stride_g,
    out_stride_m,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Split-K W4A16 Tensor-Core GEMM for memory-bound decode (M=1..32).

    Loads packed int32 `[BLOCK_K, BLOCK_N // 8]` ONCE (no duplicate word loads),
    unpacks 8x4-bit nibbles in registers, dequantizes with 1 FMA, and accumulates
    via Tensor Core `tl.dot` (or FMA for M=1) across SPLIT_K CTAs.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    n_start = pid_n * BLOCK_N
    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    pack_n_start = n_start // 8
    pack_offs = pack_n_start + tl.arange(0, BLOCK_N // 8)
    pack_mask = pack_offs < (N // 8)
    shifts = tl.arange(0, 8) * 4

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
    k_tile_start = pid_k * tiles_per_split
    k_tile_end = tl.minimum(k_tile_start + tiles_per_split, num_k_tiles)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for kt in range(k_tile_start, k_tile_end):
        k_start = kt * BLOCK_K
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        a = tl.load(
            x_ptr + m_offs[:, None] * x_stride_m + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        # Coalesced single load of packed int32 weights: [BLOCK_K, BLOCK_N // 8]
        qw = tl.load(
            qw_ptr + k_offs[:, None] * qw_stride_k + pack_offs[None, :],
            mask=k_mask[:, None] & pack_mask[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        # Unpack 8 nibbles in registers -> [BLOCK_K, BLOCK_N]
        nibbles = ((qw[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(BLOCK_K, BLOCK_N)

        g_idx = k_start // GROUP_SIZE
        sc = tl.load(scales_ptr + g_idx * s_stride_g + n_offs, mask=n_mask, other=0.0).to(a.dtype)
        mn = tl.load(mins_ptr + g_idx * s_stride_g + n_offs, mask=n_mask, other=0.0).to(a.dtype)
        w = nibbles.to(a.dtype) * sc[None, :] + mn[None, :]

        acc = tl.dot(a, w, acc=acc)

    tl.atomic_add(
        out_ptr + m_offs[:, None] * out_stride_m + n_offs[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _w4a16_gemv_m1_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    mins_ptr,
    out_ptr,
    K,
    N,
    qw_stride_k,
    s_stride_g,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Dedicated M=1 Split-K W4A16 GEMV kernel with zero-duplicate packed loads."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    n_start = pid_n * BLOCK_N
    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    pack_offs = (n_start // 8) + tl.arange(0, BLOCK_N // 8)
    pack_mask = pack_offs < (N // 8)
    shifts = tl.arange(0, 8) * 4

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
    k_tile_start = pid_k * tiles_per_split
    k_tile_end = tl.minimum(k_tile_start + tiles_per_split, num_k_tiles)

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for kt in range(k_tile_start, k_tile_end):
        k_start = kt * BLOCK_K
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        x = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        qw = tl.load(
            qw_ptr + k_offs[:, None] * qw_stride_k + pack_offs[None, :],
            mask=k_mask[:, None] & pack_mask[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        nibbles = ((qw[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(BLOCK_K, BLOCK_N).to(tl.float32)

        g_idx = k_start // GROUP_SIZE
        sc = tl.load(scales_ptr + g_idx * s_stride_g + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        mn = tl.load(mins_ptr + g_idx * s_stride_g + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        w = nibbles * sc[None, :] + mn[None, :]
        acc += tl.sum(x[:, None] * w, axis=0)

    tl.atomic_add(out_ptr + n_offs, acc, mask=n_mask)


@triton.jit
def _w4a16_gemm_large_m_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    mins_ptr,
    out_ptr,
    M,
    N,
    K,
    x_stride_m,
    qw_stride_k,
    s_stride_g,
    out_stride_m,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """L2-swizzled Tensor-Core W4A16 GEMM kernel for prefill & large batches (M > 32)."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_start = pid_n * BLOCK_N
    n_offs = n_start + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    pack_offs = (n_start // 8) + tl.arange(0, BLOCK_N // 8)
    pack_mask = pack_offs < (N // 8)
    shifts = tl.arange(0, 8) * 4

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        a = tl.load(
            x_ptr + m_offs[:, None] * x_stride_m + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        qw = tl.load(
            qw_ptr + k_offs[:, None] * qw_stride_k + pack_offs[None, :],
            mask=k_mask[:, None] & pack_mask[None, :],
            other=0,
        )
        nibbles = ((qw[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(BLOCK_K, BLOCK_N)

        g_idx = k_start // GROUP_SIZE
        sc = tl.load(scales_ptr + g_idx * s_stride_g + n_offs, mask=n_mask, other=0.0).to(a.dtype)
        mn = tl.load(mins_ptr + g_idx * s_stride_g + n_offs, mask=n_mask, other=0.0).to(a.dtype)
        w = nibbles.to(a.dtype) * sc[None, :] + mn[None, :]

        acc = tl.dot(a, w, acc=acc)

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + m_offs[:, None] * out_stride_m + n_offs[None, :],
        out,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def pack_w4a16(weight: torch.Tensor, group_size: int = 128):
    """Quantize [N, K] BF16/FP16 weight to packed W4A16 [K, N//8] int32 + scales/mins."""
    N, K = weight.shape
    assert N % 8 == 0 and K % group_size == 0, f"W4A16 requires N%8==0 and K%{group_size}==0, got {(N, K)}"
    w_kn = weight.float().T.contiguous()  # [K, N]
    w_g = w_kn.view(K // group_size, group_size, N)
    mins = w_g.amin(dim=1)
    maxs = w_g.amax(dim=1)
    scales = ((maxs - mins) / 15.0).clamp_min(1e-7)

    codes = ((w_g - mins.unsqueeze(1)) / scales.unsqueeze(1)).round().clamp(0, 15).to(torch.int32)
    codes = codes.view(K, N // 8, 8)
    packed = torch.zeros((K, N // 8), dtype=torch.int32, device=weight.device)
    for b in range(8):
        packed |= codes[:, :, b] << (b * 4)

    return (
        packed.contiguous(),
        scales.to(weight.dtype).contiguous(),
        mins.to(weight.dtype).contiguous(),
    )


def w4a16_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    mins: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2d.shape
    N = scales.size(1)

    if M == 1:
        out_f32 = torch.zeros((1, N), dtype=torch.float32, device=x.device)
        block_n = 128
        block_k = 64
        split_k = 8 if K >= 4096 else 4
        grid = (triton.cdiv(N, block_n), split_k)
        _w4a16_gemv_m1_kernel[grid](
            x2d,
            qweight,
            scales,
            mins,
            out_f32,
            K,
            N,
            qweight.stride(0),
            scales.stride(0),
            GROUP_SIZE=group_size,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=3,
        )
        out = out_f32.to(x.dtype)
    elif M <= 32:
        out_f32 = torch.zeros((M, N), dtype=torch.float32, device=x.device)
        block_m = 16 if M <= 16 else 32
        block_n = 128
        block_k = 64
        split_k = 8 if K >= 4096 else 4
        grid = (triton.cdiv(N, block_n), split_k, triton.cdiv(M, block_m))
        _w4a16_splitk_small_m_kernel[grid](
            x2d,
            qweight,
            scales,
            mins,
            out_f32,
            M,
            N,
            K,
            x2d.stride(0),
            qweight.stride(0),
            scales.stride(0),
            out_f32.stride(0),
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=3,
        )
        out = out_f32.to(x.dtype)
    else:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        block_m = 64
        block_n = 128
        block_k = 64
        grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
        _w4a16_gemm_large_m_kernel[grid](
            x2d,
            qweight,
            scales,
            mins,
            out,
            M,
            N,
            K,
            x2d.stride(0),
            qweight.stride(0),
            scales.stride(0),
            out.stride(0),
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            num_warps=4,
            num_stages=3,
        )
    return out.view(*orig_shape[:-1], N)


class TritonW4A16Linear(nn.Module):
    """Drop-in W4A16 replacement for ColumnParallel / RowParallel / QKV / MergedColumn linear layers."""

    def __init__(self, linear: nn.Module, group_size: int = 128, sm86=False):
        super().__init__()
        self.group_size = group_size
        self.tp_size = getattr(linear, "tp_size", 1)
        self.tp_rank = getattr(linear, "tp_rank", 0)
        self.is_row_parallel = linear.__class__.__name__ == "RowParallelLinear"

        qw, sc, mn = pack_w4a16(linear.weight.data, group_size=group_size)
        self.sm86 = sm86
        if sm86:
            from nanovllm.kernels.w4_cuda import shuffle
            packed, params = shuffle(qw, sc, mn)
            self.register_buffer("packed", packed)
            self.register_buffer("params", params)
        else:
            self.register_buffer("qweight", qw)
            self.register_buffer("scales", sc)
            self.register_buffer("mins", mn)
        if getattr(linear, "bias", None) is not None:
            self.register_buffer("bias", linear.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sm86:
            from nanovllm.kernels.w4_cuda import project
            y = project(x, self.packed, self.params)
        else:
            y = w4a16_matmul(x, self.qweight, self.scales, self.mins, self.group_size)
        if self.is_row_parallel:
            if self.tp_size > 1:
                dist.all_reduce(y)
            if self.bias is not None and self.tp_rank == 0:
                y = y + self.bias
        elif self.bias is not None:
            y = y + self.bias
        return y


@triton.jit
def _per_token_quant_int8_kernel(
    x_ptr,
    x_stride_m,
    q_ptr,
    q_stride_m,
    scale_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    """Single-pass Triton per-token dynamic INT8 activation quantizer."""
    row = tl.program_id(0)
    k_offs = tl.arange(0, BLOCK_K)
    row_max = 1e-6

    for k_start in range(0, K, BLOCK_K):
        offs = k_start + k_offs
        mask = offs < K
        val = tl.load(x_ptr + row * x_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        row_max = tl.maximum(row_max, tl.max(tl.abs(val), axis=0))

    scale = row_max / 127.0
    tl.store(scale_ptr + row, scale)

    inv_scale = 1.0 / scale
    for k_start in range(0, K, BLOCK_K):
        offs = k_start + k_offs
        mask = offs < K
        val = tl.load(x_ptr + row * x_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.extra.cuda.libdevice.rint(val * inv_scale)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(q_ptr + row * q_stride_m + offs, q, mask=mask)


def triton_quantize_per_token_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    padded_m = max(32, ((M + 7) // 8) * 8)
    q = torch.zeros((padded_m, K), dtype=torch.int8, device=x.device)
    scales = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    _per_token_quant_int8_kernel[(M,)](
        x, x.stride(0), q, q.stride(0), scales, K, BLOCK_K=1024, num_warps=4
    )
    return q, scales


class TritonW8A8Linear(nn.Module):
    """Per-output-channel INT8 weight + Triton fused per-token INT8 activation linear."""

    def __init__(self, linear: nn.Module):
        super().__init__()
        self.tp_size = getattr(linear, "tp_size", 1)
        self.tp_rank = getattr(linear, "tp_rank", 0)
        self.is_row_parallel = linear.__class__.__name__ == "RowParallelLinear"

        w = linear.weight.data.float()
        w_scale = (w.abs().amax(dim=1).clamp_min(1e-7) / 127.0).contiguous()
        w_int8 = (w / w_scale[:, None]).round().clamp(-127, 127).to(torch.int8).T.contiguous()
        self.register_buffer("weight_t", w_int8)
        self.register_buffer("w_scale", w_scale)
        if getattr(linear, "bias", None) is not None:
            self.register_buffer("bias", linear.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        M = x2d.size(0)
        q_x, a_scale = triton_quantize_per_token_int8(x2d)
        accum = torch._int_mm(q_x, self.weight_t)[:M]
        y = (accum.float() * a_scale * self.w_scale).to(x.dtype)
        if self.is_row_parallel:
            if self.tp_size > 1:
                dist.all_reduce(y)
            if self.bias is not None and self.tp_rank == 0:
                y = y + self.bias
        elif self.bias is not None:
            y = y + self.bias
        return y.view(*orig_shape[:-1], y.size(-1))


@torch.no_grad()
def apply_quantization(model: nn.Module, mode: str, group_size: int = 128) -> dict:
    """Replace all Transformer attention & MLP linear projections with quantized Triton modules."""
    dense_bytes = 0
    quant_bytes = 0
    replaced = 0
    for layer in model.model.layers:
        targets = [
            (layer.self_attn, "qkv_proj"),
            (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_up_proj"),
            (layer.mlp, "down_proj"),
        ]
        for parent, attr in targets:
            mod = getattr(parent, attr)
            w = mod.weight
            n, k = w.shape
            dense_bytes += w.numel() * w.element_size()
            if mode in ("w4a16", "w4a16-sm86") and (n % 8 == 0 and k % group_size == 0):
                native = (mode=="w4a16-sm86" and group_size==128 and n%128==0
                          and w.dtype==torch.bfloat16 and torch.cuda.get_device_capability(w.device)==(8,6))
                qmod = TritonW4A16Linear(mod, group_size=group_size, sm86=native)
            elif mode == "w8a8" and (n % 8 == 0 and k % 8 == 0):
                qmod = TritonW8A8Linear(mod)
            else:
                quant_bytes += w.numel() * w.element_size()
                continue
            setattr(parent, attr, qmod)
            quant_bytes += sum(b.numel() * b.element_size() for b in qmod.buffers())
            replaced += 1
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "mode": mode,
        "layers_replaced": replaced,
        "dense_gb": round(dense_bytes / 1e9, 3),
        "quant_gb": round(quant_bytes / 1e9, 3),
        "compression_ratio": round(dense_bytes / max(1, quant_bytes), 2),
    }
