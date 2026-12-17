"""Graph replay, CUDA events, same packed values. Report payload GB/s, not DRAM counters."""
import json
import statistics
from pathlib import Path
import torch
from nanovllm.kernels.quant_linear import w4a16_matmul, pack_w4a16
from nanovllm.kernels.w4_cuda import matmul, shuffle, project, unpack


def us(fn):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)*20)
    return statistics.median(samples)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    rows = []
    for name, n,k in [("gate_up",24576,4096),("down",4096,12288),("qkv",6144,4096),("o",4096,4096)]:
        weight = torch.randn((n,k),device="cuda",dtype=torch.bfloat16)
        q,s,b = pack_w4a16(weight)
        packed, params = shuffle(q,s,b)
        codes = ((q[...,None] >> (torch.arange(8, device=q.device,dtype=torch.int32)*4)) & 15)
        ref = (codes.view(-1,128,n).bfloat16()*s[:,None,:]+b[:,None,:]).reshape(k,n)
        assert torch.equal(unpack(packed, params), ref.T)
        for m in (1,4,8,16,32,33,64,97,128,512,1024):
            x = torch.randn((m,k),device="cuda",dtype=torch.bfloat16)
            y = x @ ref
            times = {"bf16":us(lambda: x @ weight.T),"triton":us(lambda: w4a16_matmul(x,q,s,b))}
            times["dispatch"] = us(lambda: project(x,packed,params))
            errs = {}
            if m <= 128:
                for split in ((1,2,4,8,16) if m<=32 else (1,2,4)):
                    fn = lambda: matmul(x,packed,params,split)
                    diff = (fn().float()-y.float()).norm()/y.float().norm()
                    errs[split] = diff.item()
                    assert diff < 0.005, (name,m,split,diff,fn()[0,:5],y[0,:5])
                    times[f"sm86_{split}"] = us(fn)
            best = min((t for t in times if t!="bf16"),key=times.get)
            payload = k*n*0.53125 + 2*m*(k+n)
            rows.append(dict(name=name,m=m,n=n,k=k,times_us=times,rel_l2=errs,
                             best=best,payload_GBs=payload/times[best]/1000))
            print(name,m,best,round(times[best],2),round(times["triton"],2),
                  round(times["bf16"],2),round(rows[-1]["payload_GBs"],1),flush=True)
            Path("results/verify/w4_final.json").write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
