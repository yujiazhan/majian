"""Recreate the first divergence with teacher forcing and swap only the decode batch size."""
import argparse
import json
from pathlib import Path
import random
import torch
from nanovllm import LLM
from nanovllm.utils.context import reset_context


@torch.inference_mode()
def compare(engine, ids, a, b, index):
    assert index > 0 and a["tokens"][:index] == b["tokens"][:index]
    sched = engine.scheduler
    runner = engine.model_runner
    sizes = [r["batches"][index-1] for r in (a, b)]
    from nanovllm.engine.sequence import Sequence
    bm = sched.block_manager
    logits = []
    # Earlier batch changes also change *cached* activations. Replay every
    # shape to the divergence, not just the final step. Force identical IDs.
    for trace in (a, b):
        seq = Sequence(ids, block_size=engine.config.kvcache_block_size)
        bm.allocate(seq, 0)
        seq.num_scheduled_tokens = len(ids)
        runner.run([seq], True)
        seq.is_prefill = False
        extras = [Sequence([1]) for _ in range(max(trace["batches"][:index])-1)]
        for row in extras:
            bm.allocate(row, 0)
            row.is_prefill = False
        for step, n in enumerate(trace["batches"][:index]):
            seq.append_token(a["tokens"][step])
            bm.may_append(seq)
            x, pos, _ = runner.prepare_decode([seq]+extras[:n-1])
            h = runner._forward_hidden(x, pos, True)
            if step + 1 == index:
                logits.append(runner.model.compute_logits(h)[0].float().clone())
            reset_context()
        for row in [seq]+extras:
            bm.deallocate(row)
    eps = (logits[0]-logits[1]).abs().max().item()
    pair = logits[0].topk(2).values
    observed = [r["tokens"][index] for r in (a,b)]
    predicted = [x.argmax().item() for x in logits]
    return dict(index=index, sizes=sizes, observed=observed, predicted=predicted,
                reproduced=observed==predicted, max_error=eps, margin=(pair[0]-pair[1]).item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--model", default="models/Qwen3-4B")
    args = p.parse_args()
    data = json.loads(args.trace.read_text())
    rows = {mode:{r["req_id"]:r for r in records} for mode, records in data["rows"].items()}
    engine = LLM(args.model, greedy=True, max_num_seqs=128, max_model_len=4096,
                 gpu_memory_utilization=.75, schedule_policy="baseline")
    rng = random.Random(2026)
    out = {}
    for i in range(len(rows["blocking"])):
        key = f"req-{i}"
        a, b = rows["blocking"][key], rows["pipelined"][key]
        ids = [rng.randrange(1000, 30000) for _ in range(a["input_tokens"])]
        if a["tokens"] != b["tokens"]:
            k = next(j for j,(x,y) in enumerate(zip(a["tokens"],b["tokens"])) if x!=y)
            out[key] = compare(engine, ids, a, b, k) if k else {"prefill_mismatch":True}
    engine.exit()
    print(json.dumps(out))
    args.trace.with_suffix(".replay.json").write_text(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
