"""注意力后端抽象。

为什么要抽象：同一份模型代码要能在 SDPA（正确性基线）、Triton paged kernel
（CUDA 性能路径）、昇腾融合算子（torch_npu 提供的 paged attention）上运行。
模型层只构造 ``AttentionMetadata`` 并调用 ``backend.forward``，不关心实现对谁。

各阶段需要满足的契约：
- 阶段 1：``SDPAReferenceBackend``，仅支持连续布局，无 paged。
- 阶段 2：``TritonPagedBackend``，按 ``slot_mapping`` 写 KV，按 ``block_tables`` 读。
- 阶段 8：``NPUPagedBackend``，调用 torch_npu 已提供的融合算子（不在本项目内写设备 kernel）。
- 阶段 10：PD 分离时，读路径可能来自远端 KV（``kv_transfer`` 模块负责预取）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

@dataclass
class AttentionMetadata:
    """一次forward的批内元信息(批维度，不含层维度)

    - "query_len":每个请求本次送入的query长度(prefill整段或分块)
    - "seq_len":每个请求包含历史在内的总长度
    - "query_start_loc":前缀和,长度batch+1,用于把扁平query切回各请求
    - "slot_mapping":本次要写入的物理kv槽位,长度 sum(query_lens)
    - "block_table":[batch, max_blocks] 的页表:padding 部分指向 0 并在 mask 中屏蔽。
    """
    query_len: torch.Tensor  # [batch] int64
    seq_len: torch.Tensor  # [batch] int64
    query_start_loc: torch.Tensor  # [batch+1] int64
    slot_mapping: torch.Tensor  # [sum(query_len)] int64
    block_table: torch.Tensor  # [batch, max_blocks] int32
    max_query_len: int
    max_seq_len: int
    # None allows callers without a decode-only bound to use max_seq_len.
    max_decode_seq_len: int | None = None

    @property
    def num_tokens(self) -> int:
        return self.slot_mapping.numel()

    @property
    def is_prefill(self) -> bool:
        return self.max_query_len > 1

class AttentionBackend(ABC):
    """注意力后端抽象。"""

    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,  # [num_tokens, num_heads, head_dim]
        key: torch.Tensor,  # [num_tokens, num_heads, head_dim]
        value: torch.Tensor,  # [num_tokens, num_heads, head_dim]
        attn_meta: AttentionMetadata,
        *,
        layer_idx: int,
        kv_cache: "KVCachePool",          # noqa: F821  见 kv_cache/pool.py
    ) -> torch.Tensor:
        """
        注意力前向。

        参数：
            query : [num_tokens, num_heads, head_dim]，本次所有请求的 query token 首尾相接。
            key : [num_tokens, num_heads, head_dim]，本次所有请求的 key token 首尾相接。
            value : [num_tokens, num_heads, head_dim]，本次所有请求的 value token 首尾相接。
            attn_meta : 批内元信息。
            layer_idx : 当前层的索引。
            kv_cache : KV 缓存。

        返回：
            logits : [batch, vocab]，只保留每个请求的最后一个 query token。
        """
        raise NotImplementedError("子类必须实现 forward()")

    @property
    @abstractmethod
    def supported_head_dims(self) -> tuple[int, ...]:
        """后端支持的 head_dim 集合；加载模型时用于早期校验。"""
        raise NotImplementedError

class KVCachePool(ABC):
    """KV 存储抽象：分页池与混合模型的状态池都实现这个接口。"""

    @property
    @abstractmethod
    def num_layers(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def block_size(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def k_cache(self, layer_idx: int) -> torch.Tensor:
        """获取指定层的 K 缓存。"""
        raise NotImplementedError

    @abstractmethod
    def v_cache(self, layer_idx: int) -> torch.Tensor:
        """获取指定层的 V 缓存。"""
        raise NotImplementedError
