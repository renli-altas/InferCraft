"""分页 KV 池：真正的 ``[blocks, block_size, kv_heads, head_dim]`` 张量。

与 ``NaiveKVCache`` 的差别：
- Naive：每个请求一整块连续缓冲，按“位置区间”写入；
- 分页：全局共享一个块数组，按“槽位编号”写入，槽位 = block_id * block_size + offset。

为什么后者的显存利用率高：请求长度不一，连续缓冲要按最长请求预留，
分页则按块粒度（默认 16 token）分配，内部碎片最多 15 token。

显存占用公式（每个全注意力层）：
    num_blocks × block_size × num_kv_heads × head_dim × 2 (K和V) × itemsize
"""
from __future__ import annotations

import torch

from ..attention.base import KVCachePool


class PagedKVCachePool(KVCachePool):
    def __init__(
        self,
        num_layers:int,
        num_blocks:int,
        block_size:int,
        num_kv_heads:int,
        head_dim:int,
        dtype:torch.dtype,
        device:torch.device,
    ) -> None:
        if min(num_layers,num_blocks,block_size,num_kv_heads,head_dim)<=0:
            raise ValueError("Page KV Pool 各维度必须为正")

        self._num_layers = num_layers
        self._block_size = block_size
        shape = (num_blocks, block_size, num_kv_heads, head_dim)
        # 实际实现：[num_blocks, block_size, kv_heads, head_dim]，按 (层) 分开存
        self.k = torch.empty((num_layers, *shape), dtype=dtype, device=device)
        self.v = torch.empty((num_layers, *shape), dtype=dtype, device=device)


    @property
    def num_layers(self)-> int:
        return self._num_layers

    @property
    def block_size(self)-> int:
        return self._block_size

    def k_cache(self,layer_idx:int)->torch.Tensor:
        return self.k[layer_idx]

    def v_cache(self,layer_idx:int)->torch.Tensor:
        return self.v[layer_idx]

    @staticmethod
    def bytes_per_token(
        num_layers:int,
        num_kv_heads:int,
        head_dim:int,
        dtype_itemsize:int=2
    ) -> int:
         return 2 * num_layers * num_kv_heads * head_dim * dtype_itemsize

    def total_bytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2
