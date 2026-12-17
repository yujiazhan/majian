// Warp tile M16 N32 K32. Each lane reads one aligned uint4 from the
// pre-shuffled weight stream. No atomic accumulation or global memset.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;

__device__ __forceinline__ unsigned deq(unsigned bits, bf2 scale, bf2 offset) {
    unsigned u;
    asm("lop3.b32 %0,%1,0x000f000f,0x43004300,0xea;" : "=r"(u) : "r"(bits));
    // 128 + nibble is exact in BF16. Subtract before scaling to avoid
    // cancellation when the scale or minimum is small.
    bf2 code = __hsub2(*reinterpret_cast<bf2*>(&u), __float2bfloat162_rn(128.f));
    bf2 val = __hadd2(__hmul2(code, scale), offset);
    return *reinterpret_cast<unsigned*>(&val);
}

__device__ __forceinline__ void mma(float *d, const unsigned *a, unsigned lo, unsigned hi) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi));
}

template<bool Full, int Tiles=1>
__global__ void w4_tile(const bf *x, const uint4 *w, const bf2 *params,
                        float *tmp, int m, int n, int k, int splits) {
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int tile = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = blockIdx.z * (16*Tiles) + g;
    const int col = tile * 32;
    float acc[Tiles][4][4] = {};
    const int groups = k / 128;
    for (int group = blockIdx.y; group < groups; group += splits) {
        bf2 scales[4], mins[4];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            bf2 p = params[group*n + col + j*8 + g];
            scales[j] = __bfloat162bfloat162(p.x);
            mins[j] = __bfloat162bfloat162(p.y);
        }
        #pragma unroll
        for (int s=0; s<4; ++s) {
            const int kk = group*128+s*32;
            uint4 words = w[(tile*(k/32)+kk/32)*32+lane];
            unsigned q[4] = {words.x, words.y, words.z, words.w};
            #pragma unroll
            for (int part=0; part<2; ++part) {
                unsigned lo[4], hi[4];
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    unsigned v = q[j] >> (part*8);
                    lo[j] = deq(v, scales[j], mins[j]);
                    hi[j] = deq(v>>4, scales[j], mins[j]);
                }
                #pragma unroll
                for (int tile_m=0; tile_m<Tiles; ++tile_m) {
                    unsigned a[4];
                    #pragma unroll
                    for (int j=0; j<4; ++j) {
                        const int r = row + tile_m*16 + 8*(j%2);
                        const int p = kk + part*16 + 8*(j/2) + t*2;
                        a[j] = (Full || r<m) ? *reinterpret_cast<const unsigned*>(x + r*k + p) : 0;
                    }
                    #pragma unroll
                    for (int j=0; j<4; ++j)
                        mma(acc[tile_m][j], a, lo[j], hi[j]);
                }
            }
        }
    }
    #pragma unroll
    for (int tile_m=0; tile_m<Tiles; ++tile_m)
    for (int j=0; j<4; ++j) {
        #pragma unroll
        for (int h=0; h<2; ++h) {
            const int r = row+tile_m*16+h*8;
            if (Full || r<m) {
                auto dst = tmp + (blockIdx.y*m+r)*n + col+j*8+t*2;
                *reinterpret_cast<float2*>(dst) = make_float2(acc[tile_m][j][h*2],acc[tile_m][j][h*2+1]);
            }
        }
    }
}

__global__ void reduce_k(const float *src, bf *out, int size, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=size) return;
    float sum = 0.f;
    for (int j=0; j<splits; ++j) sum += src[j*size+i];
    out[i] = __float2bfloat16(sum);
}

extern "C" int launch_w4(const bf *x, const uint4 *w, const bf2 *params,
                         float *tmp, bf *out, int m, int n, int k, int splits,
                         cudaStream_t stream) {
    dim3 grid(n/128, splits, (m+15)/16);
    if (m>32) {
        grid.z = (m+63)/64;
        if (m%64==0)
            w4_tile<true,4><<<grid,128,0,stream>>>(x,w,params,tmp,m,n,k,splits);
        else
            w4_tile<false,4><<<grid,128,0,stream>>>(x,w,params,tmp,m,n,k,splits);
    } else if (m%16==0)
        w4_tile<true><<<grid,128,0,stream>>>(x,w,params,tmp,m,n,k,splits);
    else
        w4_tile<false><<<grid,128,0,stream>>>(x,w,params,tmp,m,n,k,splits);
    reduce_k<<<(m*n+255)/256,256,0,stream>>>(tmp,out,m*n,splits);
    return int(cudaGetLastError());
}

// Large M: amortize one streamed unpack over an entire cuBLAS GEMM.
// A CTA transposes the lane layout back to a coalesced N x K tile.
__global__ void unpack_tile(const uint4 *w, const bf2 *params, bf *dst, int n, int k) {
    __shared__ unsigned tile[32][68];
    int th = threadIdx.x, warp = th / 32, lane = th % 32;
    int g = lane / 4, t = lane % 4;
    int col = blockIdx.x * 32, group = blockIdx.y;
    uint4 a = w[(blockIdx.x*(k/32) + group*4)*32 + th];
    unsigned words[4] = {a.x,a.y,a.z,a.w};
    #pragma unroll
    for(int j=0;j<4;++j) {
        bf2 p = params[group*n + col + j*8 + g];
        bf2 sc = __bfloat162bfloat162(p.x), mn = __bfloat162bfloat162(p.y);
        #pragma unroll
        for(int l=0;l<4;++l)
            tile[g+j*8][warp*16+l*4+t] = deq(words[j]>>(4*l), sc, mn);
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;++i) {
        int r = i*8+th/16, c = th%16;
        reinterpret_cast<uint4*>(dst + (col+r)*k + group*128)[c] =
            reinterpret_cast<uint4*>(&tile[r][0])[c];
    }
}

extern "C" int unpack_w4(const uint4 *w, const bf2 *params, bf *dst, int n, int k,
                         cudaStream_t stream) {
    unpack_tile<<<dim3(n/32,k/128),128,0,stream>>>(w,params,dst,n,k);
    return int(cudaGetLastError());
}
