import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from app.retrieval import Index
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.sampling_params import SamplingParams


class ProjectTests(unittest.TestCase):
    def test_snapshot_citations(self):
        with tempfile.TemporaryDirectory() as path:
            def git(*args):
                subprocess.check_call(['git','-C',path,*args],stdout=subprocess.DEVNULL)
            git('init','-q')
            f=Path(path,'scheduler.py')
            f.write_text('def schedule():\n    return "old"\n')
            git('add','.')
            git('-c','user.name=t','-c','user.email=t@localhost','commit','-qm','test')
            f.write_text('uncommitted')
            idx=Index(path)
            hit=idx.passages[idx.search('调度')[0]]
            self.assertEqual((hit.path,hit.start,hit.end),('scheduler.py',1,2))
            self.assertIn('old',hit.body)
            self.assertEqual(idx.search('uncommitted'),[])

    def test_interleaving_and_cache(self):
        for policy in ('baseline','chunk','fair'):
            s=Scheduler(SimpleNamespace(max_num_seqs=4,max_num_batched_tokens=512,
                        schedule_policy=policy,chunk_tokens=128,eos=-1,kvcache_block_size=256,num_kvcache_blocks=32))
            def step():
                batch,prefill=s.schedule()
                s.postprocess(batch,[42]*len(batch),prefill)
                return prefill
            a=Sequence([1]*32,SamplingParams(max_tokens=8))
            s.add(a)
            self.assertTrue(step())
            b=Sequence([3]*513,SamplingParams(max_tokens=3))
            s.add(b)
            self.assertEqual(step(),policy!='fair')
            while not s.is_finished():
                step()
            self.assertEqual(b.completion_token_ids,[42]*3)
            self.assertEqual(a.completion_token_ids,[42]*8)
            c=Sequence([3]*513,SamplingParams(max_tokens=1))
            self.assertEqual(s.block_manager.can_allocate(c),2)
            s.add(c)
            step()
            self.assertTrue(c.is_finished)
            self.assertEqual(len(s.block_manager.free_block_ids),32)

    def test_short_prompt_bypass_preserves_long_progress(self):
        sched = Scheduler(SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=512,
                          schedule_policy="interactive", chunk_tokens=256, eos=-1,
                          kvcache_block_size=256, num_kvcache_blocks=32))
        long = Sequence([1]*1025, SamplingParams(max_tokens=1))
        sched.add(long)
        shorts = [Sequence([i]*32, SamplingParams(max_tokens=1)) for i in range(3)]
        for seq in shorts:
            sched.add(seq)
        def step():
            batch, prefill = sched.schedule()
            sched.postprocess(batch,[42]*len(batch),prefill)
            return batch[0]
        self.assertIs(step(), shorts[0])
        self.assertIs(step(), long)
        self.assertIs(step(), shorts[1])
        self.assertIs(step(), long)
        while not sched.is_finished():
            step()
        self.assertTrue(all(s.is_finished for s in [long, *shorts]))
        self.assertEqual(len(sched.block_manager.free_block_ids), 32)
