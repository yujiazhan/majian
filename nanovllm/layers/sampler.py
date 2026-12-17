"""Production GPU sampler supporting greedy, temperature, top-k, top-p, and repetition penalty."""
import torch
from torch import nn


class Sampler(nn.Module):
    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor | None = None,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
        repetition_penalties: torch.Tensor | None = None,
        seen_token_ids: list[list[int]] | None = None,
    ) -> torch.Tensor:
        if temperatures is None:
            return logits.argmax(dim=-1)

        logits = logits.float()
        if repetition_penalties is not None and seen_token_ids is not None:
            # Unique indices per row, one transfer and one vectorized update.
            pairs = [(i, token) for i, seen in enumerate(seen_token_ids) for token in set(seen)]
            if pairs:
                idx = torch.tensor(pairs, dtype=torch.long, device="cpu",
                                   pin_memory=logits.is_cuda).to(logits.device, non_blocking=True)
                row, col = idx.unbind(1)
                scores = logits[row, col]
                pen = repetition_penalties[row]
                logits = logits.clone()
                logits[row, col] = torch.where(scores < 0, scores * pen, scores / pen)

        greedy_mask = temperatures <= 1e-6
        greedy_tokens = logits.argmax(dim=-1)
        safe_temps = torch.where(greedy_mask, torch.ones_like(temperatures), temperatures)
        scaled = logits / safe_temps.unsqueeze(1)
        if top_ks is not None or top_ps is not None:
            values, indices = scaled.sort(descending=True, dim=-1)
            if top_ks is not None:
                k = torch.where(top_ks > 0, top_ks, values.size(1)).clamp_max(values.size(1))
                threshold = values.gather(1, (k.long()-1)[:, None])
                values = values.masked_fill(values < threshold, -torch.inf)
            if top_ps is not None:
                cumulative = values.softmax(dim=-1).cumsum(dim=-1)
                remove = (cumulative[:, :-1] >= top_ps[:, None]) & (top_ps[:, None] < 1.)
                values[:, 1:].masked_fill_(remove, -torch.inf)
            scaled = torch.empty_like(values).scatter_(1, indices, values)

        probs = torch.softmax(scaled, dim=-1)
        # Gumbel-max / exponential trick for fast GPU multinomial sampling
        sampled = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return torch.where(greedy_mask, greedy_tokens, sampled)
