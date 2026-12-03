"""模型基类：所有模型实现只依赖配置、后端与 KV 池，不直接碰 CUDA/NPU。

约定
----
- ``forward`` 输入是**扁平化**的批：
  ``input_ids`` 是本次所有请求的 query token首尾相接，
  ``positions`` 是对应的绝对位置（RoPE 用）。
- 返回 logits 只保留每个请求的最后一个 query token（decode 时就是 1 个），
  形状 ``[batch, vocab]``。这样采样层不需要知道 attention 的批细节。
- 权重加载用 ``load_weights`` 迭代器：名字 → 张量。权重名字的映射放在
  各模型文件里（``models/qwen3.py`` 等），避免把 HF 命名泄漏到通用层。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Iterator

import torch
from torch import nn

from ..attention.base import AttentionMetadata, KVCachePool
from ..config import ModelConfig

class InferenceModel(nn.Module, ABC):
    """推理模型基类：只依赖配置、后端与 KV 池，不直接碰 CUDA/NPU。"""

    def __init__(
        self,
        config: ModelConfig,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = device
        self.dtype = dtype

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,  # [num_query_tokens] int64
        positions: torch.Tensor,  # [num_query_tokens] int64
        kv_cache_pool: KVCachePool,
        attn_meta: AttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, AttentionMetadata]:
        """
        前向推理。

        参数：
            input_ids : [batch, seq_len]，本次所有请求的 query token 首尾相接。
            positions : [batch, seq_len]，对应的绝对位置（RoPE 用）。
            kv_cache_pool : KV 缓存池。

        返回：
            logits : [batch, vocab]，只保留每个请求的最后一个 query token。
            metadata : 注意力元信息。
        """
        raise NotImplementedError("子类必须实现 forward()")

    @abstractmethod
    def load_weights(self, weight_loader: Iterable[tuple[str, torch.Tensor]]) -> None:
        """
        加载权重。

        参数：
            weight_loader : 迭代器，返回 (权重名字, 张量)。
        """
        raise NotImplementedError("子类必须实现 load_weights()")

    @property
    def num_hidden_layers(self) -> int:
        return self.config.num_hidden_layers

