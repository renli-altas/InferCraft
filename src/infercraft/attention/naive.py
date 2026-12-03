"""阶段 1 的参考注意力：连续布局 KV + torch SDPA。

"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..attention.base import KVCachePool


class NaiveKVCache(KVCachePool):
    """连续布局 KV + torch SDPA 的参考实现。

    仅用于阶段 1 的正确性验证，性能不佳。

    [max_len, num_heads, head_dim] 的 KV 缓存，按请求顺序连续写入。
    """
    def __init__(
            self,
            num_layers: int,
            max_len: int, 
            num_heads: int, 
            head_dim: int, 
            device: torch.device, 
            dtype: torch.dtype
        )-> None:
            if(max_len <= 0 or num_heads <= 0 or head_dim <= 0):
                raise ValueError(f"max_len={max_len}, num_heads={num_heads}, head_dim={head_dim} must be positive")
            self._num_layers = num_layers
            self._max_len = max_len
            self.shape = (num_layers, max_len, num_heads, head_dim)
            self.k = torch.zeros(self.shape, device=device, dtype=dtype)
            self.v = torch.zeros(self.shape, device=device, dtype=dtype)
            self._length = 0

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def block_size(self) -> int:
        return self._max_len

    def k_cache(self, layer_idx: int) -> torch.Tensor:
        return self.k[layer_idx]

    def v_cache(self, layer_idx: int) -> torch.Tensor:
        return self.v[layer_idx]

    @property
    def length(self) -> int:
        return self._length

    def store(self, layer_idx: int,start: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """将本次请求的 KV 写入缓存。

        参数：
            layer_idx : 当前层的索引。
            k : [num_tokens, num_heads, head_dim]，本次请求的 K。
            v : [num_tokens, num_heads, head_dim]，本次请求的 V。
        """
        num_tokens = k.shape[0]
        if start + num_tokens > self._max_len:
            raise RuntimeError(f"KV 缓存溢出：{self._length} + {num_tokens} > {self._max_len}")
        self.k[layer_idx, start:start + num_tokens] = k
        self.v[layer_idx, start:start + num_tokens] = v
        if layer_idx == 0:
           self._length = max(self._length, start + num_tokens)


def sdpa_attention(
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        *,
        is_causal: bool = True,
    ) -> torch.Tensor:
    """使用 torch.nn.functional.scaled_dot_product_attention 计算注意力。

    参数：
        query : [T, num_heads, head_dim]
        key : [S, num_kv_heads, head_dim]
        value : [S, num_kv_heads, head_dim]

    """
    T, num_heads, head_dim = query.shape
    S = key.shape[0]
    if num_heads % key.shape[1] != 0:
        raise ValueError(f"query.shape[1] % key.shape[1] != 0: {num_heads} % {key.shape[1]}")
    repeat = num_heads // key.shape[1]
    if repeat > 1:
        key = key.repeat_interleave(repeat, dim=1)
        value = value.repeat_interleave(repeat, dim=1)

    query_batch = query.transpose(0,1).unsqueeze(0)  # [1, num_heads, T, head_dim]
    key_batch = key.transpose(0,1).unsqueeze(0)      # [1, num_heads, S, head_dim]
    value_batch = value.transpose(0,1).unsqueeze(0)  # [1, num_heads, S, head_dim]
    attn_output = F.scaled_dot_product_attention(
        query_batch, key_batch, value_batch,
        attn_mask=None,
        is_causal=is_causal,
    )  # [1, num_heads, T, head_dim]
    return attn_output.squeeze(0).transpose(0,1).contiguous()  # [T, num_heads, head_dim]