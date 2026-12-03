"""Triton 分页注意力（阶段 2 要你实现）。

两个 kernel，职责不同：

- **prefill**：q 长度为 T、历史长度 S，按 ``block_tables`` 分段 gather KV，
  再加因果掩码（注意跨请求边界：本请求的 q 不能看到同批其它请求的 token）；
- **decode**：q 长度为 1，历史长度 S。这是 split-K 的典型场景——把 S 切成若干
  段并行算，最后归约（否则单 CTA 串行走完整个历史，短 kernel 越到长上下文越慢）。

参考：nano-vllm `layers/attention.py`（最精简）、FlashInfer 的 decode 设计文档。
"""


from __future__ import annotations

import torch

from .base import AttentionBackend, AttentionMetadata, KVCachePool

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _store_kv(k,v,kcache,vcache,slots,WIDTH:tl.constexpr,TILE:tl.constexpr):
        token = tl.program_id(0)
        col = tl.program_id(1) * TILE + tl.arange(0, TILE)
        slot = tl.load(slots + token)
        k_ptr = kcache + slot * WIDTH + col
        v_ptr = vcache + slot * WIDTH + col
        k_tile = tl.load(k + token * WIDTH + col, mask=col < WIDTH, other=0)
        v_tile = tl.load(v + token * WIDTH + col, mask=col < WIDTH, other=0)
        tl.store(k_ptr, k_tile, mask=col < WIDTH)
        tl.store(v_ptr, v_tile, mask=col < WIDTH)

    @triton.jit
    def _kv_offsets(Tables, seq, key_pos, valid, kv_head,
                    PAGE:tl.constexpr, TABLE_WIDTH:tl.constexpr,
                    KV_HEADS:tl.constexpr, WIDTH:tl.constexpr):
        pages = tl.load(Tables + seq * TABLE_WIDTH + key_pos // PAGE, valid, other=0)
        slots = pages.to(tl.int64)*PAGE + key_pos%PAGE
        return (slots*KV_HEADS + kv_head)[:,None] * WIDTH+ tl.arange(0, WIDTH)[None,:]
        
class TritonPagedAttentionBackend(AttentionBackend):

    def __init__(self,num_heads:int, num_kv_heads:int,head_dim:int) -> None:
        super().__init__(num_heads, num_kv_heads, head_dim)
        if(num_heads % num_kv_heads != 0):
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttentionMetadata,
        *,
        layer_id: int,
        kv_cache_pool: KVCachePool,
    ) -> torch.Tensor:
        """
        Args:
            q: [B, T, H, D]
            k: [B, S, H, D]
            v: [B, S, H, D]
            meta: 注意力元数据
            layer_id: 当前层的索引
            kv_cache_pool: KV 缓存池

        Returns:
            输出张量，形状为 [B, T, H, D]
        """

    @property
    def suppported_head_dim(self) -> tuple[int, ...]:
        """返回支持的 head_dim 列表。"""
        return (64, 128, 256)