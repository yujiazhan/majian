"""Single-rank inference representations for Qwen MLP down projections."""
import torch
from torch import nn
import torch.nn.functional as F


class PackedInt4(nn.Module):
    group = 128

    def __init__(self, weight):
        super().__init__()
        n, k = weight.shape
        if weight.dtype != torch.bfloat16 or n % 8 or k % 128:
            raise ValueError("INT4 requires BF16, output divisible by 8 and input divisible by 128")
        w = weight.float().reshape(n, -1, self.group)
        low, high = w.amin(-1), w.amax(-1)
        scale = ((high-low)/15).clamp_min(1e-8)
        codes = ((w-low.unsqueeze(-1))/scale.unsqueeze(-1)).round().clamp(0,15).byte().reshape(n,k)
        packed = (codes[:,::2] << 4) | codes[:,1::2]
        self.register_buffer("packed", torch.ops.aten._convert_weight_to_int4pack(packed.contiguous(),8))
        params = torch.stack((scale,low+8*scale),dim=-1).transpose(0,1).contiguous()
        self.register_buffer("params", params.to(weight.dtype))

    def forward(self, x):
        flat=x.reshape(-1,x.shape[-1]).contiguous()
        y=torch.ops.aten._weight_int4pack_mm(flat,self.packed,self.group,self.params)
        return y.reshape(*x.shape[:-1],y.shape[-1])


class DynamicInt8(nn.Module):
    """Per-output-channel weights and per-token activations, accumulated in INT32."""
    def __init__(self, weight):
        super().__init__()
        if weight.size(0)%8 or weight.size(1)%8:
            raise ValueError("INT8 GEMM requires channel dimensions divisible by 8")
        scale=weight.float().abs().amax(dim=1).clamp_min(1e-8)/127
        codes=(weight.float()/scale[:,None]).round().clamp(-127,127).to(torch.int8)
        self.register_buffer("weight_t",codes.T)
        self.register_buffer("scale",scale)

    def forward(self,x):
        flat=x.reshape(-1,x.size(-1)).float()
        scale=flat.abs().amax(dim=1,keepdim=True).clamp_min(1e-8)/127
        codes=(flat/scale).round().clamp(-127,127).to(torch.int8)
        # Pad small batches for the CUDA integer GEMM tile.
        rows=codes.size(0)
        padded_rows=max(32,((rows+7)//8)*8)
        codes=F.pad(codes,(0,0,0,padded_rows-rows))
        accum=torch._int_mm(codes,self.weight_t)[:rows]
        output=(accum.float()*scale*self.scale).to(x.dtype)
        return output.reshape(*x.shape[:-1],output.size(-1))


class FactoredLinear(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        if rank <= 0 or rank*(weight.size(0)+weight.size(1)) >= weight.numel():
            raise ValueError("rank must yield fewer stored elements than the dense matrix")
        # Oversample the factorization, then keep exactly rank singular directions.
        u,s,v = torch.svd_lowrank(weight.float(),q=min(rank+16,min(weight.shape)),niter=2)
        self.register_buffer("left",(u[:,:rank]*s[:rank]).to(weight.dtype).contiguous())
        self.register_buffer("right",v[:,:rank].T.to(weight.dtype).contiguous())

    def forward(self, x):
        return F.linear(F.linear(x,self.right),self.left)


@torch.no_grad()
def configure_down_projections(model, mode, rank=512):
    if mode == "svd":
        weight = model.model.layers[0].mlp.down_proj.weight
        with torch.random.fork_rng(devices=[weight.device] if weight.is_cuda else []):
            torch.random.default_generator.manual_seed(2026)
            if weight.is_cuda:
                torch.cuda.default_generators[weight.device.index].manual_seed(2026)
            return _configure(model, mode, lambda w: FactoredLinear(w, rank))
    return _configure(model, mode)


def _configure(model, mode, svd_factory=None):
    factories = {"int4": PackedInt4, "int8": DynamicInt8, "svd": svd_factory}
    if mode != "none" and mode not in factories:
        raise ValueError(f"Unsupported MLP compression: {mode}")
    dense_bytes = stored_bytes = 0
    for layer in model.model.layers:
        weight = layer.mlp.down_proj.weight
        size = weight.numel() * weight.element_size()
        dense_bytes += size
        if mode == "none":
            stored_bytes += size
            continue
        projection = factories[mode](weight)
        layer.mlp.down_proj = projection
        stored_bytes += sum(b.numel() * b.element_size() for b in projection.buffers())
    return dense_bytes, stored_bytes
