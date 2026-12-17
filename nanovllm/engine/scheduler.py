from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.radix_cache import RadixBlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.policy = config.schedule_policy
        self.chunk_tokens = config.chunk_tokens
        self.last_prefill = False
        self.short_bypass_used = False
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        if getattr(config, "use_radix_cache", False):
            self.block_manager = RadixBlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        else:
            self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        # Metrics
        self.total_preemptions = 0
        self.mixed_steps = 0
        self.pure_decode_steps = 0
        self.pure_prefill_steps = 0

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def prioritize_short_prompt(self):
        # One bounded bypass, then the oldest request gets a prefill turn.
        if self.short_bypass_used:
            self.short_bypass_used = False
            return
        threshold = min(256, self.chunk_tokens)
        head = self.waiting[0]
        if head.num_tokens - head.num_cached_tokens <= threshold:
            return
        for candidate in self.waiting:
            if (
                not candidate.block_table
                and candidate.num_tokens <= threshold
                and self.block_manager.can_allocate(candidate) >= 0
            ):
                self.waiting.remove(candidate)
                self.waiting.appendleft(candidate)
                self.short_bypass_used = True
                return

    def _schedule_unified(self) -> tuple[list[Sequence], bool]:
        """Sarathi-Serve / vLLM V1 style Unified Prefill-Decode Mixed Batching.

        Every step shares a single token budget:
        1. Active decode sequences are scheduled first (1 token each), protecting ITL/TPOT.
        2. Remaining token budget is filled by chunking one or more waiting prefill sequences
           into the SAME forward pass, maximizing Tensor Core utilization without stalling decode.
        """
        decode_seqs: list[Sequence] = []
        prefill_seqs: list[Sequence] = []
        preempted = False

        # 1. Schedule active decode sequences first
        limit = min(self.max_num_seqs, self.max_num_batched_tokens, self.chunk_tokens)
        while self.running and len(decode_seqs) < limit:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                preempted = True
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                decode_seqs.append(seq)

        # Rotate on budget exhaustion so later decode rows cannot starve.
        self.running.extend(decode_seqs)

        # 2. Fill remaining token budget with chunked prefill (unless VRAM just forced preemption)
        budget = min(self.chunk_tokens, self.max_num_batched_tokens) if decode_seqs else min(self.max_num_batched_tokens, max(self.chunk_tokens, 2048))
        num_batched_tokens = len(decode_seqs)
        total_seqs = len(decode_seqs)

        if not preempted and self.waiting:
            self.prioritize_short_prompt()

        while (
            not preempted
            and self.waiting
            and total_seqs < self.max_num_seqs
            and num_batched_tokens < budget
        ):
            seq = self.waiting[0]
            remaining = budget - num_batched_tokens
            if remaining <= 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            scheduled = min(num_tokens, remaining)
            seq.num_scheduled_tokens = scheduled
            seq.is_prefill = True
            num_batched_tokens += scheduled
            total_seqs += 1
            if seq.num_cached_tokens + scheduled == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            prefill_seqs.append(seq)
            # If we couldn't fit the whole sequence, budget is exhausted
            if scheduled < num_tokens:
                break

        scheduled_seqs = decode_seqs + prefill_seqs
        if not scheduled_seqs and self.waiting and preempted:
            # Preemption freed blocks; retry once for prefill
            return self._schedule_unified()
        assert scheduled_seqs, (
            f"Scheduler could not admit any sequence (waiting={len(self.waiting)}, "
            f"free_blocks={len(self.block_manager.free_block_ids)})"
        )

        if decode_seqs and prefill_seqs:
            self.mixed_steps += 1
        elif prefill_seqs:
            self.pure_prefill_steps += 1
        else:
            self.pure_decode_steps += 1

        return scheduled_seqs, bool(prefill_seqs)

    def schedule(self) -> tuple[list[Sequence], bool]:
        if self.policy == "unified":
            return self._schedule_unified()

        scheduled_seqs = []
        num_batched_tokens = 0

        both = bool(self.waiting and self.running)
        decode_turn = both and self.policy in ("fair", "interactive") and self.last_prefill
        budget = self.max_num_batched_tokens
        if both and self.policy in ("fair", "chunk", "interactive"):
            budget = min(budget, self.chunk_tokens)

        if self.waiting and not decode_turn and self.policy == "interactive":
            self.prioritize_short_prompt()

        # prefill
        while self.waiting and not decode_turn and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = budget - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            seq.is_prefill = True
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            self.last_prefill = True
            self.pure_prefill_steps += 1
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        if not scheduled_seqs and self.waiting:
            self.last_prefill = False
            return self.schedule()
        assert scheduled_seqs
        self.last_prefill = False
        self.pure_decode_steps += 1
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        self.total_preemptions += 1
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        # Support both full-batch token_ids (legacy length == len(seqs)) and
        # selective token_ids (unified mode: only sequences finishing prefill or decoding).
        selective = len(token_ids) != len(seqs)
        tok_iter = iter(token_ids)
        for idx, seq in enumerate(seqs):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.is_prefill and seq.num_cached_tokens < seq.num_tokens:
                if not selective:
                    next(tok_iter)
                continue
            token_id = next(tok_iter)
            seq.is_prefill = False
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
