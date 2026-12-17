"""Run from the Majian v2 root, PYTHONPATH=. python -B check_l2_gpu.py
Synthetic page values, no model weights. Use one idle GPU.
"""
import torch
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.radix_cache import RadixBlockManager, KVOffloadManager

def check(cpu_capacity):
    gpu = torch.zeros((2,1,2,16,1,128), device="cuda", dtype=torch.int8)
    scales = torch.zeros(gpu.shape[:-1], device="cuda", dtype=torch.float16)
    cache = RadixBlockManager(2,16)
    mover = KVOffloadManager(gpu,cpu_capacity,scales)
    cache.attach_offload(mover)
    for tag in (1,2,3):
        q = Sequence([tag]*16,block_size=16)
        cache.allocate(q,0)
        mover.sync_pending_for_compute()
        gpu[:,:,q.block_table[0]].fill_(tag)
        scales[:,:,q.block_table[0]].fill_(tag+0.5)
        q.num_scheduled_tokens = 16
        cache.hash_blocks(q)
        cache.deallocate(q)
    q = Sequence([1]*16+[42],block_size=16)
    hits=cache.can_allocate(q)
    assert hits==1
    cache.allocate(q,hits)
    mover.sync_pending_for_compute()
    torch.cuda.synchronize()
    values=gpu[:,:,q.block_table[0]].unique().tolist()
    actual=scales[:,:,q.block_table[0]].unique().tolist()
    print("CPU slots",cpu_capacity,"hits",hits,"KV",values,"scales",actual,"expected [1], [1.5]")
    return values==[1] and actual==[1.5]
if __name__=="__main__":
    print(torch.cuda.get_device_name(0))
    assert check(4)
    assert check(1), "wrong prefix after CPU slot reuse"
