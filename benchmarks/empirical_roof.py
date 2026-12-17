"""Same-GPU reference ceilings. These quantities are not hardware counter measurements."""
import json
from pathlib import Path
import torch
from benchmarks.w4_sweep import us


@torch.inference_mode()
def main():
    folder = Path("results/verify")
    rows = json.loads((folder/"w4_final.json").read_text())
    # D2D copy, 256 MiB in each direction, far larger than the 3090 L2.
    src = torch.randn(64*1024*1024, device="cuda")
    dst = torch.empty_like(src)
    bw_gbs = 2*src.nbytes/us(lambda: dst.copy_(src))/1000
    size = 8192
    a, b = torch.randn(2,size,size,dtype=torch.bfloat16,device="cuda")
    tflops = 2*size**3/us(lambda: a@b)/1e6
    result = dict(device=torch.cuda.get_device_name(),copy_GBs=bw_gbs,gemm_TFLOPs=tflops,rows=[])
    for r in rows:
        m,n,k = r["m"],r["n"],r["k"]
        # Count each packed element, activation and output once, no temporary traffic.
        payload = k*n*0.53125 + 2*m*(k+n)
        flops = 2*m*n*k
        dt = r["times_us"]["dispatch"]
        intensity = flops/payload
        result["rows"].append(dict(name=r["name"],m=m,flop_per_byte=intensity,
                                    empirical_TFLOPs=min(bw_gbs*intensity/1000,tflops),
                                    actual_TFLOPs=flops/dt/1e6,payload_GBs=payload/dt/1000))
    print(bw_gbs, tflops, result["rows"][2])
    (folder/"empirical.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
