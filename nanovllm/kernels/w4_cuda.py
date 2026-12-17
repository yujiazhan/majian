"""Optional SM86 BF16 W4 warp kernel. Compile once before graph capture."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import torch


@lru_cache(None)
def load():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "w4.so"
        subprocess.run(["nvcc","-O3","-arch=sm_86","--shared","-Xcompiler=-fPIC",
                        "-lineinfo",str(Path(__file__).with_name("w4_sm86.cu")),"-o",str(so)], check=True)
        lib = ct.CDLL(str(so))
        func = lib.launch_w4
    func.argtypes = [ct.c_void_p]*5 + [ct.c_int]*4 + [ct.c_void_p]
    func.restype = ct.c_int
    lib.unpack_w4.argtypes = [ct.c_void_p]*3 + [ct.c_int]*2 + [ct.c_void_p]
    lib.unpack_w4.restype = ct.c_int
    return func, lib.unpack_w4


def shuffle(q, scales, mins):
    k, n8 = q.shape
    # [K/32, k8, lane%4, parity, N/32, col8, lane//4]
    nib = (q[..., None] >> (torch.arange(8,device=q.device,dtype=torch.int32)*4)) & 15
    code = nib.view(k//32,4,4,2,n8//4,4,8).permute(4,0,6,2,5,3,1)
    words = code.flatten(-2)
    packed = torch.zeros_like(words[...,0],memory_format=torch.contiguous_format)
    for i in range(8):
        packed.bitwise_or_(words[...,i] << (4*i))
    return packed, torch.stack((scales,mins),dim=-1).contiguous()


def matmul(x, packed, params, splits):
    m, k = x.shape
    n = params.shape[1]
    if not (x.is_cuda and x.device == packed.device == params.device and
            x.dtype == params.dtype == torch.bfloat16 and x.data_ptr()%4==0 and packed.dtype == torch.int32 and
            all(t.is_contiguous() for t in (x,packed,params)) and
            0 < m <= 128 and n > 0 and n%128 == k%128 == 0 and 0<splits<=k//128 and
            params.shape == (k//128,n,2) and packed.numel()==k*n//8):
        raise ValueError("invalid W4 tensor layout or shape")
    tmp = torch.empty((splits,m,n),device=x.device,dtype=torch.float32)
    out = torch.empty((m,n),device=x.device,dtype=x.dtype)
    with torch.cuda.device(x.device):
        err = load()[0](*(t.data_ptr() for t in (x,packed,params,tmp,out)),m,n,k,splits,
                     torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"W4 CUDA launch failed {err}")
    return out


def unpack(packed, params):
    k, n = params.size(0)*128, params.size(1)
    if not (packed.device == params.device and params.is_cuda and params.dtype == torch.bfloat16
            and params.shape == (k//128,n,2) and packed.dtype == torch.int32 and
            packed.is_contiguous() and params.is_contiguous() and packed.numel()==k*n//8
            and n%128 == 0 and n>0 and k>0):
        raise ValueError("invalid W4 unpack layout")
    w = torch.empty((n,k), device=packed.device, dtype=params.dtype)
    with torch.cuda.device(w.device):
        err = load()[1](packed.data_ptr(), params.data_ptr(), w.data_ptr(), n, k,
                        torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"W4 CUDA unpack failed {err}")
    return w


def project(x, packed, params):
    shape = x.shape
    x = x.reshape(-1,shape[-1]).contiguous()
    m, k = x.shape
    n = params.size(1)
    # RTX 3090, group 128, Qwen3-8B. See benchmarks/w4_sweep.py.
    if m <= 128:
        if n == 24576:
            splits = 2 if m <= 16 or 32 < m <= 64 else 1
        elif n == 6144:
            splits = 8 if 8 < m <= 16 else 4
        elif m > 32:
            splits = 4 if m <= 64 else 2
        elif k == 4096:
            splits = 8 if m <= 16 else 4
        else:
            splits = 16 if m <= 16 else 8
        y = matmul(x, packed, params, min(k//128,splits))
    else:
        y = torch.nn.functional.linear(x, unpack(packed,params))
    return y.view(*shape[:-1],n)
