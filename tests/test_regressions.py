"""Majian v2 5e2a056 control-plane regression tests. Run in the v2 checkout:
PYTHONPATH=. python -B /path/to/majian_v2_review_checks.py -v
No model or GPU allocation. Page transfers use a recording fake.
"""
import unittest
from collections import deque
from types import SimpleNamespace
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.radix_cache import RadixBlockManager
from nanovllm.engine.scheduler import Scheduler
from app.detokenizer import IncrementalDetokenizer


class Transfers:
    num_cpu_blocks = 1

    def __init__(self):
        self.free_cpu_blocks = deque([0])
        self.gpu = {}
        self.cpu = [None]
        self.trace = []

    def offload_block_async(self, gpu, cpu):
        self.cpu[cpu] = self.gpu[gpu]
        self.trace.append(("D2H", gpu, cpu, self.cpu[cpu]))

    def prefetch_block_async(self, cpu, gpu):
        self.gpu[gpu] = self.cpu[cpu]
        self.trace.append(("H2D", cpu, gpu, self.gpu[gpu]))


class Review(unittest.TestCase):
    def test_promotion_must_not_evict_its_own_source(self):
        bm = RadixBlockManager(2, 16)
        copy = Transfers()
        bm.attach_offload(copy)
        for tag in [1, 2, 3]:
            q = Sequence([tag]*16, block_size=16)
            bm.allocate(q, 0)
            copy.gpu[q.block_table[0]] = tag
            q.num_scheduled_tokens = 16
            bm.hash_blocks(q)
            bm.deallocate(q)
        q = Sequence([1]*16 + [42], block_size=16)
        hits = bm.can_allocate(q)
        self.assertEqual(hits, 1)
        bm.allocate(q, hits)
        print("pages", copy.trace, flush=True)
        self.assertEqual(copy.gpu[q.block_table[0]], 1, "prefetched another prefix")
        self.assertTrue(all(src >= 0 for op,src,_,_ in copy.trace if op=="H2D"))

    def test_decode_budget_contract(self):
        # If chunk is only a soft cap, document that contract instead.
        cfg = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=2048,
                              schedule_policy="unified",chunk_tokens=2,eos=-1,
                              kvcache_block_size=16,num_kvcache_blocks=16,use_radix_cache=True)
        s = Scheduler(cfg)
        for n in [1,2,3]:
            s.add(Sequence([n]*4, block_size=16))
        batch, pf = s.schedule()
        s.postprocess(batch, [42]*len(batch), pf)
        s.add(Sequence([4]*8,block_size=16))
        batch, pf = s.schedule()
        work = sum(seq.num_scheduled_tokens for seq in batch)
        print("decode selected", work, "configured chunk", cfg.chunk_tokens, flush=True)
        self.assertLessEqual(work, cfg.chunk_tokens, "not a hard total token budget")

    def test_incremental_work_bound(self):
        class Probe:
            cost = 0
            def decode(self, ids, **kwargs):
                self.cost += len(ids)
                return ''.join(chr(t) for t in ids)
        p = Probe()
        d = IncrementalDetokenizer(p)
        ids = [0xfffd] + [97]*511
        text = ''.join(d.push(t, i==len(ids)-1) for i,t in enumerate(ids))
        self.assertEqual(text, ''.join(map(chr,ids)))
        print("IDs processed", p.cost, "for", len(ids), "tokens", flush=True)
        self.assertLess(p.cost, 32*len(ids), "single U+FFFD defeats bounded window")

    def test_routing_mixed_accounting(self):
        from app.routing import ReplicaState
        state = ReplicaState()
        before = state.prefill_seconds, state.decode_seconds
        state.observe_step(13, 3, .041, 16)
        self.assertEqual((state.computed, state.decoded, state.reused), (13, 3, 16))
        self.assertEqual(before, (state.prefill_seconds, state.decode_seconds))

    def test_pin_whole_cpu_suffix_before_first_eviction(self):
        bm = RadixBlockManager(3, 16)
        copy = Transfers()
        copy.num_cpu_blocks = 2
        copy.cpu = [None, None]
        copy.free_cpu_blocks = deque([0, 1])
        bm.attach_offload(copy)
        for tags in ((1, 2), (3,), (4,), (5,)):
            q = Sequence([x for x in tags for _ in range(16)], block_size=16)
            bm.allocate(q, 0)
            for bid, value in zip(q.block_table, tags):
                copy.gpu[bid] = value
            q.num_scheduled_tokens = len(q)
            bm.hash_blocks(q)
            bm.deallocate(q)
        q = Sequence([1]*16 + [2]*16 + [42], block_size=16)
        self.assertEqual(bm.can_allocate(q), 2)
        bm.allocate(q, 2)
        self.assertEqual([copy.gpu[x] for x in q.block_table[:2]], [1, 2])
        bm.deallocate(q)
        self.assertEqual(bm.num_free_gpu_blocks, 3)

    def test_duplicate_active_pages_are_pinned(self):
        bm = RadixBlockManager(4, 16)
        rows = [Sequence([2]*16+[x], block_size=16) for x in (3,4)]
        for q in rows:
            bm.allocate(q, 0)
        for q in rows:
            q.num_scheduled_tokens = 17
            bm.hash_blocks(q)
        self.assertEqual(rows[0].block_table[0], rows[1].block_table[0])
        bm.deallocate(rows[0])
        self.assertEqual(bm.gpu_ref_counts[rows[1].block_table[0]], 1)
        bm.deallocate(rows[1])
        self.assertEqual(bm.num_free_gpu_blocks, 4)

    def test_offload_guard(self):
        from nanovllm.config import Config
        with self.assertRaisesRegex(ValueError, "TP=1"):
            Config(".", tensor_parallel_size=2, cpu_kv_cache_gb=1)

    def test_cpu_failure_releases_reservations(self):
        bm = RadixBlockManager(2, 16)
        copy = Transfers()
        bm.attach_offload(copy)
        for tag in (1, 2, 3):
            q = Sequence([tag]*16, block_size=16)
            bm.allocate(q, 0)
            copy.gpu[q.block_table[0]] = tag
            q.num_scheduled_tokens = 16
            bm.hash_blocks(q)
            bm.deallocate(q)
        def fail(*args):
            raise RuntimeError("transfer failed")
        copy.prefetch_block_async = fail
        q = Sequence([1]*16+[4], block_size=16)
        with self.assertRaises(RuntimeError):
            bm.allocate(q, 1)
        self.assertEqual(q.block_table, [])
        self.assertEqual(bm.num_free_gpu_blocks, 2)
        self.assertEqual(bm.can_allocate(q), 1)

if __name__ == "__main__":
    unittest.main(verbosity=2)
