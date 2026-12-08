from __future__ import annotations

import hashlib

from .block import KVCacheBlock
from .block_pool import BlockPool

def block_hash(parent_hash:int,token_ids:list[int])->int:
    """块级哈希：父哈希 + 本块全部 token。块大小固定，因此长度无需参与。"""
    h = hashlib.blake2b(digest_size=8)
    h.update(parent_hash.to_bytes(8,'little',signed=False))
    h.update(len(token_ids).to_bytes(4,'little'))
    for tid in token_ids:
        h.update(tid.to_bytes(4,'little',signed=False))
    return int.from_bytes(h.digest(),'little',signed=False)

def chain_hash(token_ids:list[int],block_size:int)->list[int]:
    """把 token 序列切成块，返回每块的哈希（链式，前缀不同则后续全不同）。"""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    hashes = []
    parent = 0
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        parent = block_hash(parent, token_ids[start : start + block_size])
        hashes.append(parent)
    return hashes

class PrefixCache:
    """前缀缓存：按块粒度缓存已计算的 KV，避免重复计算。"""

    def __init__(self,pool:BlockPool)->None:
        self.pool = pool
        self.hit_tokens = 0

    def match(self, token_ids:list[int])->tuple[int,list[KVCacheBlock]]:
        blocks = []
        for value in chain_hash(token_ids[:-1],self.pool.block_size):
            block = self.pool.get_cached(value)
            if block is None:
                break
            blocks.append(block)
        count = len(blocks) * self.pool.block_size
        self.hit_tokens += count
        return count, blocks

    def insert(self, token_ids:list[int], blocks:list[KVCacheBlock])->None:
        parent = 0
        size = self.pool.block_size
        for index, block in enumerate(blocks[:len(token_ids) // size]):
            # Previously published blocks are immutable. Resume the hash chain
            # from their digest instead of hashing the whole history per decode.
            if block.hash is None:
                parent = block_hash(parent, token_ids[index * size:(index + 1) * size])
                self.pool.cache_block(block, parent)
            else:
                parent = block.hash
