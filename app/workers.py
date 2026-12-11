import atexit
import asyncio
import multiprocessing as mp
import os
import tempfile
import uuid
from time import perf_counter
from .routing import ReplicaState, prefix_hashes
from collections import deque
from pathlib import Path


def worker(conn, gpus, model, policy, chunk, memory, rendezvous, ident, cuda_graph, report_cache):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus
    os.environ.setdefault('OMP_NUM_THREADS','2')
    from nanovllm import LLM, SamplingParams
    engine = LLM(model, tensor_parallel_size=len(gpus.split(',')), max_num_seqs=16,
                 max_model_len=4096, max_num_batched_tokens=4096, gpu_memory_utilization=memory,
                 schedule_policy=policy, chunk_tokens=chunk, rendezvous=rendezvous,
                 ipc_name=ident, greedy=True, enforce_eager=not cuda_graph)
    sched = engine.scheduler
    seqs = {}
    keys = {}
    def forget(key, seq):
        seqs.pop(key,None)
        keys.pop(seq.seq_id,None)
        new_requests.discard(seq.seq_id)

    manager = sched.block_manager
    if report_cache:
        manager.events = []
    new_requests = set()
    conn.send(('ready',engine.config.num_kvcache_blocks, manager.block_size))
    while True:
        if engine.is_finished():
            conn.poll(None)
        while conn.poll():
            msg = conn.recv()
            if msg[0]=='stop':
                # multiprocessing joins child ranks before running ordinary atexit handlers.
                atexit.unregister(engine.exit)
                engine.exit()
                return
            key = msg[1]
            if msg[0]=='cancel':
                seq = seqs.get(key)
                if seq:
                    (sched.running if seq in sched.running else sched.waiting).remove(seq)
                    sched.block_manager.deallocate(seq)
                    forget(key,seq)
            else:
                _,_,ids,output,ignore_eos = msg
                seq = engine.add_request(ids,SamplingParams(max_tokens=output,ignore_eos=ignore_eos))
                seqs[key] = seq
                keys[seq.seq_id] = key
                new_requests.add(seq.seq_id)
        if engine.is_finished():
            continue
        started = perf_counter()
        batch,prefill = sched.schedule()
        count = sum(seq.num_scheduled_tokens for seq in batch)
        hits = sum(seq.num_cached_tokens for seq in batch if seq.seq_id in new_requests)
        new_requests.difference_update(seq.seq_id for seq in batch)
        prev = [seq.num_tokens for seq in batch]
        ids = engine.model_runner.call('run',batch,prefill)
        sched.postprocess(batch,ids,prefill)
        conn.send(('step', prefill, count, perf_counter()-started, hits, manager.events or []))
        if report_cache:
            manager.events.clear()
        for seq,n in zip(batch,prev):
            if seq.num_tokens>n:
                key = keys[seq.seq_id]
                conn.send(('token',key,seq.last_token,seq.is_finished))
                if seq.is_finished:
                    forget(key,seq)


class Pool:
    def __init__(self, groups, model, policy, chunk, memory, routing, cuda_graph=False):
        self.jobs = {}
        self.load = [0]*len(groups)
        self.order = deque(range(len(groups)))
        self.routing = routing
        self.states = [ReplicaState() for _ in groups]
        self.block_size = {}
        self.remaining = {}
        self.procs, self.conns, self.ready = [],[],set()
        self.tmp = tempfile.TemporaryDirectory(prefix='majian-')
        self.loop = asyncio.get_running_loop()
        self.capacity = {}
        ctx = mp.get_context('spawn')
        for i,group in enumerate(groups):
            conn, child = ctx.Pipe()
            rdv = Path(self.tmp.name,f'rdv-{i}').as_uri()
            proc = ctx.Process(target=worker,args=(child,group,model,policy,chunk,memory,rdv,'mj'+uuid.uuid4().hex,cuda_graph,routing in ("cache","cache-load")))
            proc.start()
            child.close()
            self.procs.append(proc)
            self.conns.append(conn)
            self.loop.add_reader(conn.fileno(),self.receive,i)

    def receive(self,i):
        conn = self.conns[i]
        try:
            for _ in range(128):
                if not conn.poll():
                    break
                msg = conn.recv()
                if msg[0]=='ready':
                    self.ready.add(i)
                    self.block_size[i] = msg[2]
                    self.capacity[i] = msg[1]*msg[2]
                elif msg[0]=='step':
                    _,prefill,count,duration,reused,events = msg
                    state = self.states[i]
                    state.observe(prefill,count,duration,reused)
                    for added,block in events:
                        if added:
                            state.hashes.add(block)
                        else:
                            state.hashes.discard(block)
                elif msg[1] in self.jobs:
                    pending = self.remaining[msg[1]]
                    self.states[i].pending_prefill -= pending[0]
                    pending[0] = 0
                    pending[1] -= 1
                    self.states[i].pending_decode -= 1
                    self.jobs[msg[1]][2].put_nowait(msg[2:])
        except (EOFError,OSError):
            self.ready.discard(i)
            self.states[i].hashes.clear()
            self.loop.remove_reader(conn.fileno())
            for owner,_,q in self.jobs.values():
                if owner==i:
                    q.put_nowait(None)

    def submit(self,ids,output,ignore_eos):
        cost=len(ids)+output
        eligible=[i for i in self.order if i in self.ready and cost<=self.capacity[i]]
        if not eligible or len(self.jobs)>=64:
            raise ValueError('副本未就绪、上下文过大或队列已满')
        uncached = len(ids)
        if self.routing in ('cache','cache-load'):
            size = self.block_size[eligible[0]]
            chain = list(prefix_hashes(ids,size))
            misses = {i:len(ids)-self.states[i].overlap(chain,size) for i in eligible}
            if self.routing=='cache':
                i = min(eligible,key=lambda i:(misses[i],self.load[i]))
            else:
                i = min(eligible,key=lambda i:self.states[i].cost(misses[i]))
            uncached = misses[i]
        else:
            i=min(eligible,key=self.load.__getitem__) if self.routing=='tokens' else eligible[0]
        self.order.rotate(-self.order.index(i)-1)
        key=uuid.uuid4().hex
        q=asyncio.Queue()
        self.conns[i].send(('add',key,ids,output,ignore_eos))
        self.jobs[key]=(i,cost,q)
        self.load[i]+=cost
        self.remaining[key] = [uncached,output]
        self.states[i].pending_prefill += uncached
        self.states[i].pending_decode += output
        return key,i,q

    def release(self,key,finished):
        i,cost,_=self.jobs.pop(key)
        self.load[i]-=cost
        prefill,decode = self.remaining.pop(key)
        self.states[i].pending_prefill -= prefill
        self.states[i].pending_decode -= decode
        if not finished and i in self.ready:
            self.conns[i].send(('cancel',key))

    def close(self):
        for i,conn in enumerate(self.conns):
            self.loop.remove_reader(conn.fileno())
            if self.procs[i].is_alive():
                try:
                    conn.send(('stop',))
                except (EOFError,OSError):
                    pass
        for proc,conn in zip(self.procs,self.conns):
            proc.join(45)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            conn.close()
        self.tmp.cleanup()
