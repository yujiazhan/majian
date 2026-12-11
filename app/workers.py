import atexit
import asyncio
import multiprocessing as mp
import os
import tempfile
import uuid
from time import monotonic
from dataclasses import dataclass
from collections import deque
from pathlib import Path


@dataclass(frozen=True)
class Options:
    compression: str = 'none'
    rank: int = 512
    spec_tokens: int = 0
    batch_wait_ms: float = 0
    batch_ipc: bool = False


def worker(conn, gpus, model, policy, chunk, memory, rendezvous, ident, cuda_graph, options):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus
    os.environ.setdefault('OMP_NUM_THREADS','2')
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.speculation import decode_step
    engine = LLM(model, tensor_parallel_size=len(gpus.split(',')), max_num_seqs=16,
                 max_model_len=4096, max_num_batched_tokens=4096, gpu_memory_utilization=memory,
                 schedule_policy=policy, chunk_tokens=chunk, rendezvous=rendezvous,
                 compression=options.compression, svd_rank=options.rank, ipc_name=ident, greedy=True, enforce_eager=not cuda_graph)
    sched = engine.scheduler
    seqs = {}
    keys = {}
    def forget(key, seq):
        seqs.pop(key,None)
        keys.pop(seq.seq_id,None)

    conn.send(('ready',engine.config.num_kvcache_blocks,engine.model_runner.down_bytes))
    while True:
        idle=engine.is_finished()
        if idle:
            conn.poll(None)
        deadline=monotonic()+options.batch_wait_ms/1000
        while conn.poll() or (idle and seqs and len(seqs)<16 and options.batch_wait_ms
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
        if engine.is_finished():
            continue
        batch,prefill = sched.schedule()
        outputs,proposed,accepted=decode_step(engine,batch,prefill,options.spec_tokens)
        if proposed or options.batch_wait_ms:
            conn.send(('metrics',proposed,accepted,len(batch),prefill))
        grouped=[]
        for seq,tokens in zip(batch,outputs):
            if tokens:
                key=keys[seq.seq_id]
                for pos,token in enumerate(tokens):
                    event=(key,token,seq.is_finished and pos==len(tokens)-1)
                    if options.batch_ipc:
                        grouped.append(event)
                    else:
                        conn.send(('token',*event))
                if seq.is_finished:
                    forget(key,seq)
        if grouped:
            conn.send(('tokens',grouped))


class Pool:
    def __init__(self, groups, model, policy, chunk, memory, routing, cuda_graph=False, options=Options()):
        self.jobs = {}
        self.load = [0]*len(groups)
        self.order = deque(range(len(groups)))
        self.routing = routing
        self.procs, self.conns, self.ready = [],[],set()
        self.tmp = tempfile.TemporaryDirectory(prefix='majian-')
        self.loop = asyncio.get_running_loop()
        self.capacity = {}
        self.down_bytes = {}
        self.metrics = dict(proposed=0,accepted=0,prefill_steps=0,prefill_sequences=0)
        ctx = mp.get_context('spawn')
        for i,group in enumerate(groups):
            conn, child = ctx.Pipe()
            rdv = Path(self.tmp.name,f'rdv-{i}').as_uri()
            proc = ctx.Process(target=worker,args=(child,group,model,policy,chunk,memory,rdv,'mj'+uuid.uuid4().hex,cuda_graph,options))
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
                    self.capacity[i] = msg[1]*256
                    self.down_bytes[i] = msg[2]
                elif msg[0]=='metrics':
                    self.metrics['proposed']+=msg[1]
                    self.metrics['accepted']+=msg[2]
                    if msg[4]:
                        self.metrics['prefill_steps']+=1
                        self.metrics['prefill_sequences']+=msg[3]
                elif msg[0]=='tokens':
                    for key,token,finished in msg[1]:
                        if key in self.jobs:
                            self.jobs[key][2].put_nowait((token,finished))
                elif msg[1] in self.jobs:
                    self.jobs[msg[1]][2].put_nowait(msg[2:])
        except (EOFError,OSError):
            self.ready.discard(i)
            self.loop.remove_reader(conn.fileno())
            for owner,_,q in self.jobs.values():
                if owner==i:
                    q.put_nowait(None)

    def submit(self,ids,output,ignore_eos):
        cost=len(ids)+output
        eligible=[i for i in self.order if i in self.ready and cost<=self.capacity[i]]
        if not eligible or len(self.jobs)>=64:
            raise ValueError('副本未就绪、上下文过大或队列已满')
        i=min(eligible,key=self.load.__getitem__) if self.routing=='tokens' else eligible[0]
        self.order.rotate(-self.order.index(i)-1)
        key=uuid.uuid4().hex
        q=asyncio.Queue()
        self.conns[i].send(('add',key,ids,output,ignore_eos))
        self.jobs[key]=(i,cost,q)
        self.load[i]+=cost
        return key,i,q

    def release(self,key,finished):
        i,cost,_=self.jobs.pop(key)
        self.load[i]-=cost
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
