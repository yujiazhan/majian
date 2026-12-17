"""B=1 page-size-16 attention sweep, measuring store separately."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from flash_attn import flash_attn_with_kvcache
import nanovllm.kernels.paged_attention as pa
from benchmarks.w4_sweep import us


@torch.inference_mode()
def main():
    torch.manual_seed(44)
    rows = []
    for length in (256, 2048, 4096, 8192, 16384):
        q = torch.randn(1,32,128,device="cuda",dtype=torch.bfloat16)
        k,v = torch.randn(2,length,8,128,device="cuda",dtype=q.dtype)
        kc,vc = torch.empty(2,length//16,16,8,128,device="cuda",dtype=torch.int8)
        ks,vs = torch.empty(2,length//16,16,8,device="cuda",dtype=torch.float16)
        lens = torch.tensor([length],device="cuda",dtype=torch.int32)
        slots = torch.arange(length,device="cuda",dtype=torch.int32)
        pages = slots[:length//16][None,:]
        def store():
            pa.store_kvcache_int8(k,v,kc,vc,ks,vs,slots)
        def flash():
            return flash_attn_with_kvcache(q[:,None],k.view(-1,256,8,128),v.view(-1,256,8,128),
                cache_seqlens=lens,block_table=pages[:,:length//256],causal=True)
        store()
        ref = flash().float().flatten()
        row = dict(length=length, flash_us=us(flash), store_us=us(store), splits={})
        for splits in (8,16,32,64,128):
            with patch.object(pa,"_choose_num_splits",return_value=splits):
                def run():
                    return pa.paged_decode_attention_int8(q,kc,vc,ks,vs,lens,pages,128**-.5)
                sim = torch.nn.functional.cosine_similarity(ref,run().float().flatten(),dim=0).item()
                assert sim > .999
                row["splits"][splits] = [us(run),sim]
        print(row,flush=True)
        rows.append(row)
    Path("results/verify/attention.json").write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
