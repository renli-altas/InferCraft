"""KV 缓存的最小单位：块（block）与块表（block table）。

术语对齐 vLLM / mini-sglang：
- 一个 block 是 ``block_size`` 个 token 的 K/V 存储槽位，编号从 0 开始。
- 一个请求的 KV 由若干 block 拼成，映射关系就是 ``BlockTable``。
- block 的物理分配与逻辑位置解耦，这是 PagedAttention 的前提。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

class BlockStatus(str,Enum):
    FREE = "free"        # 空闲，可分配
    ACTIVE = "active"    # 有请求正在使用（ref_cnt > 0）
    CACHED = "cached"    # 内容仍有效但无人使用，可被淘汰/命中
    # 说明：ACTIVE 的块也可能带 hash，供其他请求前缀命中

@dataclass
class KVCacheBlock:
    """KV 缓存的最小单位：块（block）"""

    block_id:int
    status:BlockStatus = BlockStatus.FREE
    ref_cnt:int = 0
    hash:int|None = None
    # 说明：
    # - ref_cnt > 0 时，status 必为 ACTIVE
    # - ref_cnt == 0 时，status 可为 FREE 或 CACHED

    def __post_init__(self):
        if self.block_id < 0:
            raise ValueError(f"block_id must be non-negative, got {self.block_id}")

    @property
    def is_evictable(self) -> bool:
        """是否可被淘汰（即无人使用且内容仍有效）"""
        return self.status == BlockStatus.CACHED and self.ref_cnt == 0

@dataclass
class BlockTable:
    """请求的 KV 缓存由若干块拼成，映射关系就是 BlockTable"""

    block_size:int
    blocks:list[int] = field(default_factory=list)
    # 说明：
    # - blocks 的长度就是请求的 KV 缓存占用的块数
    # - blocks[i] 的 block_id 就是逻辑位置 i 对应的物理块编号

    def __len__(self) -> int:
        return len(self.blocks)

    @property
    def num_slots(self) -> int:
        """KV 缓存的总槽位数"""
        return len(self.blocks) * self.block_size

    def append(self,block_id:int) -> None:
        """在 KV 缓存末尾追加一个块"""
        self.blocks.append(block_id)

    def required_blocks(self,num_tokens:int) -> int:
        """计算给定 token 数量需要多少块"""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        return (num_tokens + self.block_size - 1) // self.block_size

    def slot_mapping(self,start:int,num_tokens:int)->list[int]:
        """把逻辑 token 位置 [start, start+num_tokens) 映射到物理槽位。

        槽位编号约定：``block_id * block_size + offset``。这个约定同时被
        Triton paged attention 和昇腾的 paged 注意力算子使用，必须全局一致。
        """
        if start < 0 or num_tokens < 0:
            raise ValueError(f"start and num_tokens must be non-negative, got {start}, {num_tokens}")
        if start + num_tokens > self.num_slots:
            raise IndexError(
                f"逻辑位置越界：需要 {start + num_tokens} 个槽位，块表只有 {self.num_slots}"
            )
        out:list[int] = []
        for i in range(start, start + num_tokens):
            block_idx = i // self.block_size
            offset = i % self.block_size
            block_id = self.blocks[block_idx]
            slot_id = block_id * self.block_size + offset
            out.append(slot_id)
        return out
