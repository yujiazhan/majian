import asyncio
from collections import deque
from unittest import TestCase, skipUnless
import torch
from app.routing import ReplicaState
from app.workers import Pool, send_tokens
from nanovllm.layers.compression import PackedInt4, DynamicInt8


class Pipe:
    def __init__(self):
        self.messages = deque()

    def send(self, message):
        self.messages.append(message)

    def poll(self):
        return bool(self.messages)

    def recv(self):
        return self.messages.popleft()


class ServingOptions(TestCase):
    def test_ipc_round_trip(self):
        steps = [[('a', 17, False), ('b', 33, False)], [],
                 [('b', 40, True), ('cancelled', 5, True), ('a', 21, False)],
                 [('a', 8, True)]]
        for batch_ipc in (False, True):
            conn = Pipe()
            for events in steps:
                send_tokens(conn, events, batch_ipc)
            self.assertEqual(len(conn.messages), 3 if batch_ipc else 6)
            pool = Pool.__new__(Pool)
            pool.track_load = True
            pool.states = [ReplicaState()]
            pool.remaining = {key: [5, 3] for key in ('a', 'b')}
            pool.states[0].pending_prefill = 10
            pool.states[0].pending_decode = 6
            pool.load = [16]
            pool.conns = [conn]
            pool.jobs = {key: (0, 8, asyncio.Queue()) for key in ('a', 'b')}
            pool.receive(0)
            for key, expected in [('a', [(17,False),(21,False),(8,True)]),
                                  ('b', [(33,False),(40,True)])]:
                queue = pool.jobs[key][2]
                self.assertEqual([queue.get_nowait() for _ in range(queue.qsize())],expected)

            self.assertEqual(pool.states[0].pending_prefill, 0)
            self.assertEqual(pool.states[0].pending_decode, 1)
            for key in ('a', 'b'):
                pool.release(key, finished=True)
            self.assertEqual(pool.states[0].pending_decode, 0)
            self.assertEqual(pool.load, [0])

    @skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_quantized_projections(self):
        torch.manual_seed(7)
        w = torch.randn(256,256,device='cuda',dtype=torch.bfloat16)
        x = torch.randn(2,3,256,device='cuda',dtype=w.dtype)
        x[0,0].zero_()
        dense = x @ w.T
        for factory, tolerance in [(PackedInt4,.18),(DynamicInt8,.025)]:
            module = factory(w)
            output = module(x)
            self.assertEqual(output.shape,dense.shape)
            self.assertFalse(output[0,0].any())
            self.assertLess((output.float()-dense.float()).norm()/dense.float().norm(),tolerance)
            self.assertLess(sum(b.numel()*b.element_size() for b in module.buffers()),
                            w.numel()*w.element_size())
