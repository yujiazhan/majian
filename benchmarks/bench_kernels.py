"""Kernel correctness & Roofline microbenchmark suite for Majian-Serve v2 Phase 3.

Benchmarks and verifies:
1. Triton Split-K Paged Decode Attention (BF16 & INT8 KV, block_size=16/32/256) vs FlashAttention-2
2. Triton Paged Causal Prefill Attention (BF16 & INT8 KV, chunked prefix) vs PyTorch reference
3. Triton W4A16 Split-K GEMV / Tiled GEMM & W8A8 Fused Quant Linear vs cuBLAS BF16

Reports latency (us), speedup, effective HBM bandwidth (GB/s), and % of RTX 3090 peak (936 GB/s).
"""
import argparse
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
import triton

from flash_attn import flash_attn_with_kvcache
from nanovllm.kernels.paged_attention import (
    paged_decode_attention_bf16,
    paged_decode_attention_int8,
    paged_prefill_attention,
    store_kvcache_int8,
)
from nanovllm.kernels.quant_linear import (
    TritonW4A16Linear,
    TritonW8A8Linear,
    pack_w4a16,
    w4a16_matmul,
)
from nanovllm.layers.attention import store_kvcache

RTX3090_PEAK_BW_GBS = 936.2


def ref_decode_attention(q, k_full, v_full, sm_scale):
    # q: [B, Hq, D], k_full/v_full: [B, S, Hkv, D]
    B, Hq, D = q.shape
    Hkv = k_full.size(2)
    gqa = Hq // Hkv
    k = k_full.repeat_interleave(gqa, dim=2).float()  # [B, S, Hq, D]
    v = v_full.repeat_interleave(gqa, dim=2).float()
    scores = torch.einsum("bhd,bshd->bhs", q.float(), k) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhs,bshd->bhd", probs, v)
    return out.to(q.dtype)


def ref_prefill_attention(q_seq, k_seq, v_seq, sm_scale):
    # q_seq: [Lq, Hq, D], k_seq/v_seq: [Lk, Hkv, D]
    Lq, Hq, D = q_seq.shape
    Lk, Hkv, _ = k_seq.shape
    gqa = Hq // Hkv
    k = k_seq.repeat_interleave(gqa, dim=1).float()
    v = v_seq.repeat_interleave(gqa, dim=1).float()
    scores = torch.einsum("qhd,khd->hqk", q_seq.float(), k) * sm_scale
    prefix = Lk - Lq
    q_pos = torch.arange(prefix, Lk, device=q_seq.device)[:, None]
    k_pos = torch.arange(Lk, device=q_seq.device)[None, :]
    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", probs, v)
    return out.to(q_seq.dtype)


def bench_decode_kernels():
    torch.manual_seed(42)
    device = "cuda"
    Hq, Hkv, D = 32, 8, 128  # Qwen3-4B / Qwen3-8B GQA=4
    sm_scale = 1.0 / math.sqrt(D)
    rows = []

    print("=== 1. Paged Decode Attention Correctness & Roofline Benchmark ===")
    for B, S in [(1, 2048), (1, 8192), (4, 4096), (16, 2048), (16, 4096), (32, 2048)]:
        q = torch.randn(B, Hq, D, device=device, dtype=torch.bfloat16)
        k_full = torch.randn(B, S, Hkv, D, device=device, dtype=torch.bfloat16)
        v_full = torch.randn(B, S, Hkv, D, device=device, dtype=torch.bfloat16)
        ref = ref_decode_attention(q, k_full, v_full, sm_scale)

        # FlashAttn-2 (requires block_size=256)
        bs_fa = 256
        nblk_seq_fa = (S + bs_fa - 1) // bs_fa
        tot_blk_fa = B * nblk_seq_fa
        kc_fa = torch.zeros(tot_blk_fa, bs_fa, Hkv, D, device=device, dtype=torch.bfloat16)
        vc_fa = torch.zeros_like(kc_fa)
        bt_fa = torch.arange(tot_blk_fa, device=device, dtype=torch.int32).view(B, nblk_seq_fa)
        ctx = torch.full((B,), S, device=device, dtype=torch.int32)
        slots_fa = torch.cat([torch.arange(b * nblk_seq_fa * bs_fa, b * nblk_seq_fa * bs_fa + S, device=device, dtype=torch.int32) for b in range(B)])
        store_kvcache(k_full.reshape(-1, Hkv, D), v_full.reshape(-1, Hkv, D), kc_fa, vc_fa, slots_fa)

        fa_out = flash_attn_with_kvcache(q.unsqueeze(1), kc_fa, vc_fa, cache_seqlens=ctx, block_table=bt_fa, softmax_scale=sm_scale, causal=True).squeeze(1)
        fa_ms = triton.testing.do_bench(
            lambda: flash_attn_with_kvcache(q.unsqueeze(1), kc_fa, vc_fa, cache_seqlens=ctx, block_table=bt_fa, softmax_scale=sm_scale, causal=True),
            warmup=25, rep=100,
        )

        # Triton BF16 (block_size=16)
        bs_t = 16
        nblk_seq_t = (S + bs_t - 1) // bs_t
        tot_blk_t = B * nblk_seq_t
        kc_bf16 = torch.zeros(tot_blk_t, bs_t, Hkv, D, device=device, dtype=torch.bfloat16)
        vc_bf16 = torch.zeros_like(kc_bf16)
        bt_t = torch.arange(tot_blk_t, device=device, dtype=torch.int32).view(B, nblk_seq_t)
        slots_t = torch.cat([torch.arange(b * nblk_seq_t * bs_t, b * nblk_seq_t * bs_t + S, device=device, dtype=torch.int32) for b in range(B)])
        store_kvcache(k_full.reshape(-1, Hkv, D), v_full.reshape(-1, Hkv, D), kc_bf16, vc_bf16, slots_t)

        t_bf16_out = paged_decode_attention_bf16(q, kc_bf16, vc_bf16, ctx, bt_t, sm_scale)
        t_bf16_err = (t_bf16_out.float() - ref.float()).abs().max().item()
        t_bf16_ms = triton.testing.do_bench(
            lambda: paged_decode_attention_bf16(q, kc_bf16, vc_bf16, ctx, bt_t, sm_scale),
            warmup=25, rep=100,
        )

        # Triton INT8 KV (block_size=16)
        kc_i8 = torch.zeros(tot_blk_t, bs_t, Hkv, D, device=device, dtype=torch.int8)
        vc_i8 = torch.zeros_like(kc_i8)
        ks_i8 = torch.zeros(tot_blk_t, bs_t, Hkv, device=device, dtype=torch.float16)
        vs_i8 = torch.zeros_like(ks_i8)
        store_kvcache_int8(k_full.reshape(-1, Hkv, D), v_full.reshape(-1, Hkv, D), kc_i8, vc_i8, ks_i8, vs_i8, slots_t)

        t_i8_out = paged_decode_attention_int8(q, kc_i8, vc_i8, ks_i8, vs_i8, ctx, bt_t, sm_scale)
        t_i8_cos = F.cosine_similarity(t_i8_out.float().flatten(), ref.float().flatten(), dim=0).item()
        t_i8_err = (t_i8_out.float() - ref.float()).abs().max().item()
        t_i8_ms = triton.testing.do_bench(
            lambda: paged_decode_attention_int8(q, kc_i8, vc_i8, ks_i8, vs_i8, ctx, bt_t, sm_scale),
            warmup=25, rep=100,
        )

        bytes_bf16 = B * S * Hkv * D * 2 * 2 + B * Hq * D * 2 * 2
        bytes_int8 = B * S * Hkv * (D * 2 + 2 * 2) + B * Hq * D * 2 * 2
        fa_bw = bytes_bf16 / (fa_ms * 1e-3) / 1e9
        t_bf16_bw = bytes_bf16 / (t_bf16_ms * 1e-3) / 1e9
        t_i8_bw = bytes_int8 / (t_i8_ms * 1e-3) / 1e9
        eff_speedup_vs_fa = fa_ms / t_i8_ms

        row = {
            "B": B,
            "S": S,
            "flash2_bf16_us": round(fa_ms * 1000, 1),
            "flash2_bw_gbs": round(fa_bw, 1),
            "triton_bf16_us": round(t_bf16_ms * 1000, 1),
            "triton_bf16_bw_gbs": round(t_bf16_bw, 1),
            "triton_bf16_max_err": round(t_bf16_err, 5),
            "triton_int8_us": round(t_i8_ms * 1000, 1),
            "triton_int8_bw_gbs": round(t_i8_bw, 1),
            "triton_int8_bw_pct": round(100.0 * t_i8_bw / RTX3090_PEAK_BW_GBS, 1),
            "triton_int8_cos": round(t_i8_cos, 6),
            "triton_int8_max_err": round(t_i8_err, 4),
            "int8_vs_flash2_speedup": round(eff_speedup_vs_fa, 2),
        }
        rows.append(row)
        print(
            f"B={B:2d} S={S:5d} | FA2(256): {row['flash2_bf16_us']:6.1f}us ({row['flash2_bw_gbs']:5.1f}GB/s) | "
            f"Triton-BF16(16): {row['triton_bf16_us']:6.1f}us (err={row['triton_bf16_max_err']:.4f}) | "
            f"Triton-INT8(16): {row['triton_int8_us']:6.1f}us ({row['triton_int8_bw_gbs']:5.1f}GB/s, {row['triton_int8_bw_pct']:.1f}% peak, "
            f"cos={row['triton_int8_cos']:.5f}, {row['int8_vs_flash2_speedup']:.2f}x vs FA2)"
        )

    # Also verify Paged Prefill Attention (chunked prefix + block_size=16)
    print("\n=== 2. Paged Chunked-Prefill Attention Correctness (block_size=16) ===")
    prefix_len, chunk_len = 512, 128
    kv_len = prefix_len + chunk_len
    bs = 16
    nblk = (kv_len + bs - 1) // bs
    q_p = torch.randn(chunk_len, Hq, D, device=device, dtype=torch.bfloat16)
    k_p = torch.randn(kv_len, Hkv, D, device=device, dtype=torch.bfloat16)
    v_p = torch.randn(kv_len, Hkv, D, device=device, dtype=torch.bfloat16)
    ref_p = ref_prefill_attention(q_p, k_p, v_p, sm_scale)

    kc = torch.zeros(nblk, bs, Hkv, D, device=device, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    slots = torch.arange(kv_len, device=device, dtype=torch.int32)
    store_kvcache(k_p, v_p, kc, vc, slots)
    cu_q = torch.tensor([0, chunk_len], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, kv_len], device=device, dtype=torch.int32)
    bt = torch.arange(nblk, device=device, dtype=torch.int32).unsqueeze(0)
    out_p_bf16 = paged_prefill_attention(q_p, kc, vc, cu_q, cu_k, chunk_len, kv_len, bt, sm_scale)
    err_p_bf16 = (out_p_bf16.float() - ref_p.float()).abs().max().item()

    kc_i8 = torch.zeros(nblk, bs, Hkv, D, device=device, dtype=torch.int8)
    vc_i8 = torch.zeros_like(kc_i8)
    ks_i8 = torch.zeros(nblk, bs, Hkv, device=device, dtype=torch.float16)
    vs_i8 = torch.zeros_like(ks_i8)
    store_kvcache_int8(k_p, v_p, kc_i8, vc_i8, ks_i8, vs_i8, slots)
    out_p_i8 = paged_prefill_attention(q_p, kc_i8, vc_i8, cu_q, cu_k, chunk_len, kv_len, bt, sm_scale, ks_i8, vs_i8)
    cos_p_i8 = F.cosine_similarity(out_p_i8.float().flatten(), ref_p.float().flatten(), dim=0).item()
    print(f"Chunked Prefill (prefix={prefix_len}, q={chunk_len}, bs=16): BF16 max_err={err_p_bf16:.5f}, INT8 cos={cos_p_i8:.6f}")

    return rows, {"prefill_bf16_max_err": round(err_p_bf16, 5), "prefill_int8_cos": round(cos_p_i8, 6)}


def bench_quant_linear():
    torch.manual_seed(42)
    device = "cuda"
    rows = []
    print("\n=== 3. Triton W4A16 & W8A8 Linear Correctness & Speedup vs cuBLAS BF16 ===")
    # Qwen3-4B (2560, 9728) and Qwen3-8B (4096, 12288) MLP shapes
    shapes = [
        ("Qwen3-4B down_proj (2560x9728)", 2560, 9728),
        ("Qwen3-8B gate_up (24576x4096)", 24576, 4096),
        ("Qwen3-8B down_proj (4096x12288)", 4096, 12288),
    ]
    for label, N, K in shapes:
        lin = torch.nn.Linear(K, N, bias=False, device=device, dtype=torch.bfloat16)
        torch.nn.init.normal_(lin.weight, std=0.02)
        w4 = TritonW4A16Linear(lin, group_size=128)
        w8 = TritonW8A8Linear(lin)

        for M in [1, 4, 16, 64, 512]:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            ref = lin(x)
            y4 = w4(x)
            y8 = w8(x)
            cos4 = F.cosine_similarity(y4.float().flatten(), ref.float().flatten(), dim=0).item()
            cos8 = F.cosine_similarity(y8.float().flatten(), ref.float().flatten(), dim=0).item()

            bf16_ms = triton.testing.do_bench(lambda: lin(x), warmup=25, rep=100)
            w4_ms = triton.testing.do_bench(lambda: w4(x), warmup=25, rep=100)
            w8_ms = triton.testing.do_bench(lambda: w8(x), warmup=25, rep=100)

            w4_bytes = (N * K // 2) + (K // 128) * N * 4 + (M * K + M * N) * 2
            w4_bw = w4_bytes / (w4_ms * 1e-3) / 1e9
            row = {
                "shape": label,
                "M": M,
                "N": N,
                "K": K,
                "bf16_us": round(bf16_ms * 1000, 1),
                "w4a16_us": round(w4_ms * 1000, 1),
                "w4a16_speedup": round(bf16_ms / w4_ms, 2),
                "w4a16_bw_gbs": round(w4_bw, 1),
                "w4a16_cos": round(cos4, 5),
                "w8a8_us": round(w8_ms * 1000, 1),
                "w8a8_speedup": round(bf16_ms / w8_ms, 2),
                "w8a8_cos": round(cos8, 5),
            }
            rows.append(row)
            print(
                f"{label:32s} M={M:3d} | BF16: {row['bf16_us']:6.1f}us | "
                f"W4A16: {row['w4a16_us']:6.1f}us ({row['w4a16_speedup']:.2f}x, {row['w4a16_bw_gbs']:5.1f}GB/s, cos={row['w4a16_cos']:.5f}) | "
                f"W8A8: {row['w8a8_us']:6.1f}us ({row['w8a8_speedup']:.2f}x, cos={row['w8a8_cos']:.5f})"
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/v2_kernel_bench.json"))
    args = p.parse_args()
    decode_rows, prefill_check = bench_decode_kernels()
    linear_rows = bench_quant_linear()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "decode_attention": decode_rows,
                "prefill_attention_check": prefill_check,
                "quant_linear": linear_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved kernel benchmark report to {args.out}")


if __name__ == "__main__":
    main()
