import unittest
from app.routing import ReplicaState, prefix_hashes
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence


class CacheTests(unittest.TestCase):
    def test_completed_blocks_eviction_and_chain(self):
        size=Sequence.block_size
        manager=BlockManager(2,size)
        manager.events=[]
        state=ReplicaState()
        def sync():
            for added,block in manager.events:
                if added:
                    state.hashes.add(block)
                else:
                    state.hashes.discard(block)
            manager.events.clear()
        def write(token):
            seq=Sequence([token]*(size+1))
            manager.allocate(seq,0)
            seq.num_scheduled_tokens=size+1
            manager.hash_blocks(seq)
            manager.deallocate(seq)
            sync()
            return seq.token_ids
        old=write(2)
        self.assertEqual(state.overlap(list(prefix_hashes(old,size)),size),size)
        self.assertEqual(list(prefix_hashes(old[:size],size)),[])
        new=write(9)
        self.assertEqual(state.overlap(list(prefix_hashes(old,size)),size),0)
        self.assertEqual(state.overlap(list(prefix_hashes(new,size)),size),size)
        self.assertEqual(state.overlap([0,*state.hashes],size),0)

    def test_busy_worker_can_lose_even_with_cache(self):
        busy,idle=ReplicaState(),ReplicaState()
        self.assertLess(busy.cost(32),idle.cost(1024))
        busy.pending_decode=32
        self.assertGreater(busy.cost(32),idle.cost(1024))
