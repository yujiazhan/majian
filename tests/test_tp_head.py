"""Verify the distributed greedy head against a full-vocabulary gather."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanovllm.layers.embed_head import ParallelLMHead


def check_shards(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        head = ParallelLMHead(8, 2)
        weights = torch.tensor([[0, 1], [-1, 2], [1, 2], [1, 0],
                                [3, 0], [0, 2], [-3, 1], [2, 0]], dtype=torch.bfloat16)
        head.weight.data = weights.chunk(2)[rank].clone()
        hidden = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, 0], [1, 1]], dtype=weights.dtype)
        with torch.inference_mode():
            for context in (SimpleNamespace(is_prefill=False),
                            SimpleNamespace(is_prefill=True, cu_seqlens_q=torch.tensor([0, 3, 5]))):
                with patch("nanovllm.layers.embed_head.get_context", return_value=context):
                    logits = head(hidden)
                    actual = head.greedy(hidden)
                if rank == 0:
                    torch.testing.assert_close(actual, logits.argmax(dim=-1))
                else:
                    assert actual is None
    finally:
        dist.destroy_process_group()


class TestGreedyHead(unittest.TestCase):
    def test_global_argmax_and_ties(self):
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(check_shards, args=("file://" + os.path.join(folder, "rendezvous"),),
                     nprocs=2, join=True)
