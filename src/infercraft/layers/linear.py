from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _swiglu(X, Out, N: tl.constexpr, WIDTH:tl.constexpr, TILE:tl.constexpr):
        i = tl.program_id(0) * TILE + tl.arange(0, TILE)
        offset = (i // WIDTH) * WIDTH * 2 + (i % WIDTH)
        gate = tl.load(X + offset, i< N, other = 0).to(tl.float32)
        up = tl.load(X + offset + WIDTH, i< N, other = 0)
        activated = (gate * tl.sigmoid(gate)).to(up.dtype)
        tl.store(Out + i, activated * up, mask=i < N)

def swiglu(x: torch.Tensor, fused: bool = True) -> torch.Tensor:
    width = x.shape[-1] // 2
    if fused and x.is_cuda and triton is not None:
        x = x.contiguous()
        out = torch.empty((*x.shape[:-1], width), device=x.device, dtype=x.dtype)
        _swiglu[(triton.cdiv(out.numel(), 256),)](x, out, out.numel(), width, 256)
        return out
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up

class MergedLinear(nn.Linear):
    def __init__(self, in_features:int, sizes: tuple[int, ...]) -> None:
        super().__init__(in_features, sum(sizes), bias=False)
        self.sizes = sizes

    def bind(self, *projections: nn.Linear) -> None:
        for projection, weight in zip(projections, self.weight.split(self.sizes, dim=0)):
            projection.weight = nn.Parameter(weight, requires_grad=False)
