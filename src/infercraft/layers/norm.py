"""基础算子：归一化与旋转位置编码。

这些函数刻意保持“无状态 + 纯张量”，因为后面每一个都会被替换：
- rms_norm → 阶段 3 的融合 residual-add；昇腾侧使用 torch_npu 的融合算子；
- rope → 阶段 5 的 mRoPE（Qwen3.5 的三段式位置），阶段 3 的 Triton 融合。
"""

from __future__ import annotations

import torch
from torch import nn

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm：不减去均值，只按均方根缩放。公式见 docs/00-architecture.md。
    # x: [batch, seq_len, hidden_size]
    # weight: [hidden_size]
    # eps: float
    """
    input_dtype = x.dtype
    x = x.to(torch.float32)
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return x.to(input_dtype) * weight

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """HF 约定（非 interleaved）：后半段取负放到前面。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding:
    """预计算 cos/sin 表，支持部分旋转（Qwen3.5 的 partial_rotary_factor）。"""

    def __init__(
            self,
            head_dim: int,
            base: float,
            max_pos: int,
            device: torch.device,
            rotary_dim: int | None = None,
    ) -> None:
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim or head_dim
        if(self.rotary_dim %2 != 0):
            raise ValueError(f"rotary_dim={self.rotary_dim} must be even")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=device) / self.rotary_dim)
        )
        positions = torch.arange(max_pos, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, inv_freq)          # [max_pos, rotary_dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)           # [max_pos, rotary_dim]
        self.cos = emb.cos()
        self.sin = emb.sin()

    def __call__(self, x:torch.Tensor, positions:torch.Tensor) -> torch.Tensor:
        """对输入张量 x 应用 RoPE。

        参数：
            x : [seq_len, num_heads, head_dim]
            positions : [seq_len]，绝对位置索引
        """
        cos = self.cos.index_select(0, positions).unsqueeze(1).to(x.dtype)   # [T, 1, rd]
        sin = self.sin.index_select(0, positions).unsqueeze(1).to(x.dtype)
        if self.rotary_dim == self.head_dim:
            return x * cos + _rotate_half(x) * sin
        rot, passthrough = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        rotated = rot * cos + _rotate_half(rot) * sin
        return torch.cat((rotated, passthrough), dim=-1)


