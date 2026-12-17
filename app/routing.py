"""A replica-local advisory index. The worker remains authoritative on KV reuse."""
from nanovllm.engine.block_manager import BlockManager


def prefix_hashes(ids, size):
    prefix = -1
    # The engine always evaluates the final prompt token.
    for start in range(0, len(ids)-size, size):
        prefix = BlockManager.compute_hash(ids[start:start+size], prefix)
        yield prefix


class ReplicaState:
    def __init__(self):
        self.hashes = set()
        self.pending_prefill = 0
        self.pending_decode = 0
        # Initial estimates are replaced by observed step times (seconds/token).
        self.prefill_seconds = 0.0001
        self.decode_seconds = 0.01
        self.computed = self.reused = self.decoded = 0

    def observe_step(self, prefill_n, decode_n, duration, reused):
        self.decoded += decode_n
        if prefill_n and decode_n:
            # Mixed wall time is not attributable to either phase alone.
            self.computed += prefill_n
            self.reused += reused
        else:
            self.observe(bool(prefill_n), prefill_n + decode_n, duration, reused)

    def observe(self, prefill, count, duration, reused):
        per_token = duration / max(1, count)
        if prefill:
            self.prefill_seconds = .9*self.prefill_seconds + .1*per_token
            self.computed += count
            self.reused += reused
        else:
            self.decode_seconds = .9*self.decode_seconds + .1*per_token

    def overlap(self, chain, size):
        for i, key in enumerate(chain):
            if key not in self.hashes:
                return i*size
        return len(chain)*size

    def cost(self, uncached):
        return ((uncached + self.pending_prefill) * self.prefill_seconds
                + self.pending_decode * self.decode_seconds)
