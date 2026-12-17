from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(
        self,
        token_ids: list[int],
        sampling_params: SamplingParams = SamplingParams(),
        block_size: int | None = None,
    ):
        self.seq_id = next(Sequence.counter)
        self.block_size = block_size if block_size is not None else Sequence.block_size
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table: list[int] = []
        self.temperature = sampling_params.temperature
        self.top_p = sampling_params.top_p
        self.top_k = sampling_params.top_k
        self.repetition_penalty = sampling_params.repetition_penalty
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        # Compact state for TP SharedMemory IPC
        if self.is_prefill:
            start = self.num_cached_tokens
            end = start + self.num_scheduled_tokens
            payload = self.token_ids[start:end]
        else:
            payload = self.last_token
        return (
            self.block_size,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.is_prefill,
            self.block_table,
            self.temperature,
            self.top_p,
            self.top_k,
            self.repetition_penalty,
            payload,
        )

    def __setstate__(self, state):
        (
            self.block_size,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.is_prefill,
            self.block_table,
            self.temperature,
            self.top_p,
            self.top_k,
            self.repetition_penalty,
            payload,
        ) = state
        if self.is_prefill:
            # Worker ranks only slice token_ids[start:end] during prepare_prefill/prepare_mixed
            self._prefill_slice = payload
            self.token_ids = []
            self.last_token = payload[-1] if payload else 0
        else:
            self._prefill_slice = None
            self.token_ids = []
            self.last_token = payload

    def scheduled_prefill_tokens(self) -> list[int]:
        if hasattr(self, "_prefill_slice") and self._prefill_slice is not None:
            return self._prefill_slice
        start = self.num_cached_tokens
        return self.token_ids[start : start + self.num_scheduled_tokens]
