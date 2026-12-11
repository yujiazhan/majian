"""Greedy prompt lookup with target verification confined to the current KV page."""


def propose(tokens, limit, order=3):
    if limit < 1 or len(tokens)<=order:
        return []
    suffix=tokens[-order:]
    for start in range(len(tokens)-order-1,-1,-1):
        if tokens[start:start+order]==suffix:
            return tokens[start+order:start+order+limit]
    return []


def verified(draft, target):
    for i,token in enumerate(draft):
        if target[i]!=token:
            return target[:i+1]
    return target


def decode_step(engine,batch,prefill,limit):
    """Returns committed tokens per sequence; scratch KV is invisible until committed."""
    sched=engine.scheduler
    proposed=accepted=0
    if limit and not prefill and len(batch)==1:
        seq=batch[0]
        room=len(seq.block_table)*seq.block_size-len(seq)
        remaining=seq.max_tokens-seq.num_completion_tokens
        draft=propose(seq.token_ids,min(limit,room,remaining-1))
        if draft:
            # Construct a fresh metadata view. Sequence.__getstate__ omits decode history.
            from .sequence import Sequence
            view=object.__new__(Sequence)
            view.__dict__=dict(seq.__dict__)
            view.token_ids=seq.token_ids+draft
            view.num_tokens=len(view.token_ids)
            view.num_scheduled_tokens=1+len(draft)
            view.is_prefill=True
            target=engine.model_runner.verify(view)
            output=[]
            for token in verified(draft,target):
                seq.num_scheduled_tokens=1
                sched.postprocess([seq],[token],False)
                output.append(token)
                if seq.is_finished:
                    break
            accepted=sum(1 for a,b in zip(output,draft) if a==b)
            return [output],len(draft),accepted
    prev=[len(seq) for seq in batch]
    ids=engine.model_runner.call('run',batch,prefill)
    sched.postprocess(batch,ids,prefill)
    return [seq.token_ids[n:] for seq,n in zip(batch,prev)],proposed,accepted
