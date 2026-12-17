"""Unit tests for Majian-Serve v2 core components (Phase 1 & Phase 2)."""
import unittest
import torch

from app.detokenizer import IncrementalDetokenizer
from nanovllm.config import Config
from nanovllm.engine.radix_cache import RadixBlockManager, KVOffloadManager
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.layers.sampler import Sampler
from nanovllm.sampling_params import SamplingParams


class FakeTokenizer:
    """UTF-8 byte-level fake tokenizer to stress multi-byte incremental decoding."""

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        raw = bytes(b for b in ids if 0 <= b < 256)
        return raw.decode("utf-8", errors="replace")


class DummyConfig:
    max_num_seqs = 8
    max_num_batched_tokens = 1024
    schedule_policy = "unified"
    chunk_tokens = 16
    eos = 99999
    kvcache_block_size = 4
    num_kvcache_blocks = 32
    use_radix_cache = True


class V2CoreTests(unittest.TestCase):
    def test_incremental_detokenizer_utf8_exact_match(self):
        tok = FakeTokenizer()
        sample = "你好，码间引擎！def schedule(x): return x + 1 🚀 测试多字节UTF-8边界拼接!"
        token_ids = list(sample.encode("utf-8"))
        detok = IncrementalDetokenizer(tok)
        out = []
        for idx, tid in enumerate(token_ids):
            out.append(detok.push(tid, finished=(idx == len(token_ids) - 1)))
        self.assertEqual("".join(out), sample)
        self.assertEqual(detok.total_tokens, len(token_ids))
        # Buffer stays bounded in O(1)
        self.assertLessEqual(len(detok.tokens), 12)

    def test_radix_tree_leaf_first_lru_eviction(self):
        # 6 GPU blocks of size 4
        mgr = RadixBlockManager(num_blocks=6, block_size=4)
        # Prefix A = [1,2,3,4], Branch B = [5,6,7,8], Branch C = [9,10,11,12]
        s1 = Sequence([1, 2, 3, 4, 5, 6, 7, 8, 99], block_size=4)
        self.assertEqual(mgr.can_allocate(s1), 0)
        mgr.allocate(s1, 0)
        s1.num_scheduled_tokens = len(s1)
        mgr.hash_blocks(s1)
        s1.num_cached_tokens = len(s1)
        mgr.deallocate(s1)

        # s2 shares block 0 [1,2,3,4], adds [9,10,11,12]
        s2 = Sequence([1, 2, 3, 4, 9, 10, 11, 12, 88], block_size=4)
        self.assertEqual(mgr.can_allocate(s2), 1)  # Hits prefix A!
        mgr.allocate(s2, 1)
        s2.num_scheduled_tokens = len(s2) - 4
        mgr.hash_blocks(s2)
        s2.num_cached_tokens = len(s2)
        mgr.deallocate(s2)

        # Now cached blocks on GPU: A (parent, 2 children B & C), B (older leaf), C (newer leaf).
        # Allocate s3 needing 5 fresh blocks -> forces evicting B first, then C, preserving A as long as possible!
        s3 = Sequence([20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36], block_size=4)
        self.assertEqual(mgr.can_allocate(s3), 0)
        mgr.allocate(s3, 0)
        # Only 1 cached block can remain on GPU: it MUST be the root-adjacent shared prefix A!
        h_a = mgr.compute_hash((1, 2, 3, 4), -1)
        h_b = mgr.compute_hash((5, 6, 7, 8), h_a)
        h_c = mgr.compute_hash((9, 10, 11, 12), h_a)
        self.assertIn(h_a, mgr.hash_to_block_id)
        self.assertNotIn(h_b, mgr.hash_to_block_id)
        self.assertNotIn(h_c, mgr.hash_to_block_id)
        mgr.deallocate(s3)

    def test_unified_mixed_batching_scheduler(self):
        sched = Scheduler(DummyConfig())
        # Short sequence completes prefill in step 1 -> enters running (decode)
        s_short = Sequence([1, 2, 3, 4, 5], SamplingParams(max_tokens=4), block_size=4)
        sched.add(s_short)
        batch, is_pre = sched.schedule()
        self.assertEqual(batch, [s_short])
        self.assertTrue(is_pre)
        sched.postprocess(batch, [101], is_pre)
        self.assertFalse(s_short.is_prefill)
        self.assertEqual(s_short.num_completion_tokens, 1)

        # Now add a long sequence (30 tokens > chunk_tokens=16) while s_short is decoding!
        s_long = Sequence(list(range(10, 40)), SamplingParams(max_tokens=2), block_size=4)
        sched.add(s_long)
        batch, is_pre = sched.schedule()
        # Mixed batch: decode s_short (1 token) + prefill chunk of s_long (15 tokens = 16 - 1)!
        self.assertEqual(batch, [s_short, s_long])
        self.assertFalse(s_short.is_prefill)
        self.assertEqual(s_short.num_scheduled_tokens, 1)
        self.assertTrue(s_long.is_prefill)
        self.assertEqual(s_long.num_scheduled_tokens, 15)
        self.assertEqual(sched.mixed_steps, 1)

        # Selective postprocess: only s_short emits a token (s_long is mid-chunk!)
        sched.postprocess(batch, [102], is_pre)
        self.assertEqual(s_short.num_completion_tokens, 2)
        self.assertEqual(s_long.num_cached_tokens, 15)
        self.assertEqual(s_long.num_completion_tokens, 0)

        # Next step: s_short decodes (1 tok) + s_long finishes remaining 15 tokens (15 tok) -> BOTH emit!
        batch2, is_pre2 = sched.schedule()
        self.assertEqual(batch2, [s_short, s_long])
        self.assertEqual(s_long.num_scheduled_tokens, 15)
        sched.postprocess(batch2, [103, 201], is_pre2)
        self.assertEqual(s_short.num_completion_tokens, 3)
        self.assertEqual(s_long.num_completion_tokens, 1)
        self.assertFalse(s_long.is_prefill)

    def test_sampler_modes(self):
        sampler = Sampler()
        logits = torch.tensor([[1.0, 5.0, 2.0, -1.0], [3.0, 1.0, 4.0, 0.0]])
        # Greedy
        out = sampler(logits, torch.tensor([0.0, 0.0]))
        self.assertEqual(out.tolist(), [1, 2])
        # Top-k = 1 behaves like greedy even with temperature > 0
        out_k1 = sampler(logits, torch.tensor([1.0, 1.0]), top_ks=torch.tensor([1, 1]))
        self.assertEqual(out_k1.tolist(), [1, 2])
        # Repetition penalty flips argmax when strong enough
        out_rep = sampler(
            logits,
            torch.tensor([0.0, 0.0]),
            repetition_penalties=torch.tensor([10.0, 1.0]),
            seen_token_ids=[[1], []],
        )
        self.assertEqual(out_rep.tolist(), [2, 2])


if __name__ == "__main__":
    unittest.main()
