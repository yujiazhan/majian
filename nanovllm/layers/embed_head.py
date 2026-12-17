import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        assert param_data.size() == loaded_weight.size()
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y
            dist.all_reduce(y)
        return y


class ParallelLMHead(VocabParallelEmbedding):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def _local_logits(self, x: torch.Tensor):
        context = get_context()
        if context.logit_indices is not None:
            if context.logit_indices.numel() == 0:
                return x.new_empty((0, self.num_embeddings_per_partition))
            x = x[context.logit_indices].contiguous()
        elif context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        return F.linear(x, self.weight)

    def greedy(self, x: torch.Tensor):
        """TP-sharded greedy argmax: gathers 2 scalars per sequence per rank instead of full vocab."""
        logits = self._local_logits(x)
        if logits.size(0) == 0:
            return logits.new_empty((0,), dtype=torch.long)
        if self.tp_size == 1:
            return logits.argmax(dim=-1)
        values, indices = logits.max(dim=-1)
        candidates = torch.stack(
            (values.float().view(torch.int32), (indices + self.vocab_start_idx).int()),
            dim=-1,
        )
        gathered = [torch.empty_like(candidates) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
        dist.gather(candidates, gathered, dst=0)
        if self.tp_rank != 0:
            return None
        pairs = torch.stack(gathered, dim=1)
        winners = pairs[:, :, 0].contiguous().view(torch.float32).argmax(dim=1, keepdim=True)
        return pairs[:, :, 1].gather(1, winners).squeeze(1).long()

    def forward(self, x: torch.Tensor):
        logits = self._local_logits(x)
        if logits.size(0) == 0:
            return logits.new_empty((0, self.num_embeddings)) if self.tp_rank == 0 else None
        if self.tp_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
