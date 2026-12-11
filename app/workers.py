import atexit
import asyncio
import multiprocessing as mp
import os
import tempfile
import uuid
from time import perf_counter, monotonic

from .routing import ReplicaState, prefix_hashes
from collections import deque
from pathlib import Path


def send_tokens(conn, events, batch_ipc):
    if batch_ipc and events:
        conn.send(('tokens', events))
    else:
        for event in events:
            conn.send(('token', *event))


def worker(conn, gpus, model, policy, chunk, memory, rendezvous, ident, cuda_graph, batch_ipc, compression, full_vocab_gather, rank, spec_tokens, batch_wait_ms, report_cache, observe_steps):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus
    os.environ.setdefault('OMP_NUM_THREADS','2')
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.speculation import decode_step
    engine = LLM(model, tensor_parallel_size=len(gpus.split(',')), max_num_seqs=16,
                 max_model_len=4096, max_num_batched_tokens=4096, gpu_memory_utilization=memory,
                 schedule_policy=policy, chunk_tokens=chunk, rendezvous=rendezvous,
                 ipc_name=ident, compression=compression, greedy=True, enforce_eager=not cuda_graph,
                 full_vocab_gather=full_vocab_gather, svd_rank=rank)
    sched = engine.scheduler
    seqs = {}
    keys = {}
    manager = sched.block_manager
    if report_cache:
        manager.events = []
    new_requests = set()
    def forget(key, seq):
        seqs.pop(key,None)
        keys.pop(seq.seq_id,None)
        new_requests.discard(seq.seq_id)

    conn.send(('ready',engine.config.num_kvcache_blocks,engine.model_runner.down_bytes, manager.block_size))
    while True:
        idle=engine.is_finished()
        if idle:
            conn.poll(None)
        deadline=monotonic()+batch_wait_ms/1000
        while conn.poll() or (idle and seqs and len(seqs)<16 and batch_wait_ms
                              and conn.poll(max(0,deadline-monotonic()))):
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
                if observe_steps:
                    new_requests.add(seq.seq_id)
        if engine.is_finished():
            continue
        started = perf_counter() if observe_steps else 0
        batch,prefill = sched.schedule()
        if observe_steps:
            count = sum(seq.num_scheduled_tokens for seq in batch)
            hits = sum(seq.num_cached_tokens for seq in batch if seq.seq_id in new_requests)
            new_requests.difference_update(seq.seq_id for seq in batch)
        outputs,proposed,accepted = decode_step(engine,batch,prefill,spec_tokens)
        if observe_steps:
            conn.send(('step',prefill,count,perf_counter()-started,hits,manager.events or []))
            if report_cache:
                manager.events.clear()
        if proposed or batch_wait_ms:
            conn.send(('metrics',proposed,accepted,len(batch),prefill))
        events = []
        for seq,tokens in zip(batch,outputs):
            for pos,token in enumerate(tokens):
                events.append((keys[seq.seq_id],token,seq.is_finished and pos==len(tokens)-1))
            if seq.is_finished:
                forget(keys[seq.seq_id],seq)
        send_tokens(conn,events,batch_ipc)


class Pool:
    def __init__(self, groups, model, policy, chunk, memory, routing, cuda_graph=False, batch_ipc=True, compression="none", full_vocab_gather=False, *,
                 rank=512, spec_tokens=0, batch_wait_ms=0, routing_metrics=False):
        self.jobs = {}
        self.load = [0]*len(groups)
        self.order = deque(range(len(groups)))
        self.routing = routing
        self.track_load = routing == 'cache-load'
        report_cache = routing in ('cache','cache-load')
        self.observe_steps = routing_metrics or report_cache
        self.states = [ReplicaState() for _ in groups]
        self.block_size = {}
        self.remaining = {}
        self.metrics = dict(proposed=0,accepted=0,prefill_steps=0,prefill_sequences=0)
        self.procs, self.conns, self.ready = [],[],set()
        self.tmp = tempfile.TemporaryDirectory(prefix='majian-')
        self.loop = asyncio.get_running_loop()
        self.capacity = {}
        self.down_bytes = {}
        ctx = mp.get_context('spawn')
        for i,group in enumerate(groups):
            conn, child = ctx.Pipe()
            rdv = Path(self.tmp.name,f'rdv-{i}').as_uri()
            proc = ctx.Process(target=worker,args=(child,group,model,policy,chunk,memory,rdv,'mj'+uuid.uuid4().hex,cuda_graph,batch_ipc,compression,full_vocab_gather,
                                              rank,spec_tokens,batch_wait_ms,report_cache,self.observe_steps))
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
                    self.block_size[i] = msg[3]
                    self.capacity[i] = msg[1]*msg[3]
                    self.down_bytes[i] = msg[2]
                elif msg[0]=='step':
                    _,prefill,count,duration,reused,events = msg
                    state = self.states[i]
                    state.observe(prefill,count,duration,reused)
                    for added,block in events:
                        if added:
                            state.hashes.add(block)
                        else:
                            state.hashes.discard(block)
                elif msg[0]=='metrics':
                    self.metrics['proposed']+=msg[1]
                    self.metrics['accepted']+=msg[2]
                    if msg[4]:
                        self.metrics['prefill_steps']+=1
                        self.metrics['prefill_sequences']+=msg[3]
                elif msg[0]=='tokens':
                    for key,token,finished in msg[1]:
                        self.deliver(i,key,token,finished)
                elif msg[0]=='token':
                    self.deliver(i,*msg[1:])
        except (EOFError,OSError):
            self.ready.discard(i)
            self.states[i].hashes.clear()
            self.loop.remove_reader(conn.fileno())
            for owner,_,q in self.jobs.values():
                if owner==i:
                    q.put_nowait(None)

    def deliver(self,i,key,token,finished):
        if key not in self.jobs:
            return
        if self.track_load:
            pending = self.remaining[key]
            self.states[i].pending_prefill -= pending[0]
            pending[0] = 0
            pending[1] -= 1
            self.states[i].pending_decode -= 1
        self.jobs[key][2].put_nowait((token,finished))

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
        if self.track_load:
            self.remaining[key] = [uncached,output]
            self.states[i].pending_prefill += uncached
            self.states[i].pending_decode += output
        return key,i,q

    def release(self,key,finished):
        i,cost,_=self.jobs.pop(key)
        self.load[i]-=cost
        if self.track_load:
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
