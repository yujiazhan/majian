"""Capture prefill and decode CPU/CUDA spans plus KV-block occupancy."""
import json
import tempfile
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity, record_function
from nanovllm import LLM, SamplingParams
from benchmarks.replay import prompt
import random


def main():
    with tempfile.TemporaryDirectory() as rendezvous:
        engine=LLM('models/Qwen3-4B',rendezvous=Path(rendezvous,'rdv').as_uri(),
                   enforce_eager=True,greedy=True,schedule_policy='fair',chunk_tokens=256,
                   max_model_len=4096,max_num_batched_tokens=4096,max_num_seqs=16,gpu_memory_utilization=.65)
        rng=random.Random(31)
        sched=engine.scheduler
        def add(n,out):
            engine.add_request(prompt(rng,n),SamplingParams(max_tokens=out,ignore_eos=True))
        add(2048,8)
        while not engine.is_finished():
            engine.step()
        add(64,32)
        usage=[]
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
            for i in range(12):
                if i==3:
                    add(2048,12)
                batch,prefill=sched.schedule()
                phase='prefill' if prefill else 'decode'
                with record_function('majian/'+phase):
                    ids=engine.model_runner.call('run',batch,prefill)
                sched.postprocess(batch,ids,prefill)
                usage.append(dict(step=i,phase=phase,kv_blocks=len(sched.block_manager.used_block_ids)))
        trace.export_chrome_trace('results/trace.json.gz')
        Path('results/profile.json').write_text(json.dumps(dict(steps=usage,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),block_size=sched.block_size)))


if __name__=='__main__':
    main()
