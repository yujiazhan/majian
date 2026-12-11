import unittest
import torch
from nanovllm.engine.speculation import propose, verified
from nanovllm.layers.compression import PackedInt4, FactoredLinear, DynamicInt8


class Experiments(unittest.TestCase):
    def test_lookup_and_verify(self):
        self.assertEqual(propose([1,2,3,4,5,1,2,3],2),[4,5])
        self.assertEqual(propose([1,2,3],4),[])
        self.assertEqual(verified([4,5],[9,8,7]),[9])
        self.assertEqual(verified([4,5],[4,8,7]),[4,8])
        self.assertEqual(verified([4,5],[4,5,7]),[4,5,7])

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_packed_gemm_matches_rounded_reference(self):
        torch.manual_seed(1)
        w=torch.randn(256,256,device='cuda',dtype=torch.bfloat16)
        x=torch.randn(4,256,device='cuda',dtype=w.dtype)
        module=PackedInt4(w)
        blocks=w.float().reshape(256,2,128)
        low,high=blocks.amin(-1,keepdim=True),blocks.amax(-1,keepdim=True)
        scale=((high-low)/15).clamp_min(1e-8)
        codes=((blocks-low)/scale).round().clamp(0,15)
        expected=((codes-8)*scale.bfloat16().float()+(low+8*scale).bfloat16().float()).reshape_as(w).bfloat16()
        torch.testing.assert_close(module(x),x@expected.T,atol=.35,rtol=.02)

    def test_exact_rank_factorization(self):
        w=torch.randn(32,3)@torch.randn(3,64)
        f=FactoredLinear(w,3)
        x=torch.randn(2,64)
        torch.testing.assert_close(f(x),x@w.T,rtol=1e-4,atol=1e-4)

    def test_speculative_commit_respects_page_eos_and_rejection(self):
        from types import SimpleNamespace
        from nanovllm.engine.scheduler import Scheduler
        from nanovllm.engine.sequence import Sequence
        from nanovllm.engine.speculation import decode_step
        from nanovllm.sampling_params import SamplingParams

        config=SimpleNamespace(max_num_seqs=16,max_num_batched_tokens=4096,
                    schedule_policy='fair',chunk_tokens=768,eos=77,
                    kvcache_block_size=256,num_kvcache_blocks=8)
        for length in (253,254,255,256):
            for mismatch in (False,True):
                sched=Scheduler(config)
                history=([1,2,3,4]*70)[:length]
                seq=Sequence(history,SamplingParams(max_tokens=8))
                sched.add(seq)
                batch,prefill=sched.schedule()
                sched.postprocess(batch,[1+length%4],prefill)
                class Runner:
                    def call(self,method,batch,prefill):
                        return [77]
                    def verify(self,view):
                        self_test.assertLessEqual(len(view),len(seq.block_table)*seq.block_size)
                        draft=view.token_ids[len(seq):]
                        return ([77]*len(draft) if mismatch else draft)+[77]
                self_test=self
                engine=SimpleNamespace(scheduler=sched,model_runner=Runner())
                batch,prefill=sched.schedule()
                tokens,proposed,accepted=decode_step(engine,batch,prefill,4)
                self.assertEqual(tokens[0][-1],77)
                self.assertTrue(seq.is_finished)
                self.assertEqual(seq.completion_token_ids[1:],tokens[0])
                self.assertEqual(accepted,0 if mismatch else proposed)
                self.assertEqual(len(sched.block_manager.free_block_ids),8)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_int8_padded_and_zero_rows(self):
        w=torch.randn(128,256,device='cuda',dtype=torch.bfloat16)
        module=DynamicInt8(w)
        x=torch.randn(3,256,device='cuda',dtype=w.dtype)
        x[0].zero_()
        actual=module(x)
        self.assertFalse(actual[0].any())
        torch.testing.assert_close(actual,x@w.T,atol=1.0,rtol=.06)
