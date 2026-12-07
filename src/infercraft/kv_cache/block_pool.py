"""KV 块池：分配、引用计数、前缀缓存命中、LRU 淘汰。


1. 任何时刻 ``free + active + cached == num_blocks``。
2. ``ref_cnt == 0`` 的块只有两种归宿：立即回收（无 hash）或进入可淘汰队列（有 hash）。
3. 有 hash 的块在 ``ref_cnt > 0`` 时仍可被其他请求命中——命中只增加引用，不复制数据。
   （真正的数据共享依赖“内容相同 + 只读”，因此块一旦写入就不能再被改写。）

阶段 2 先用这个类跑通 continuous batching；阶段 3 在它上面加 block hash 链，
实现 radix/前缀共享；阶段 10 加远端淘汰（Mooncake）时，只需要换掉 ``evict``。
"""

from __future__ import annotations

from collections import OrderedDict, deque

from .block import BlockStatus, KVCacheBlock

class BlockPool:
    def __init__(self,num_blocks:int,block_size:int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")


        self.block_size = block_size
        self._blocks = [KVCacheBlock(block_id=i) for i in range(num_blocks)]
        self._free:deque[int]= deque(range(num_blocks))
        self._hash_to_block:dict[int,int] = {}
        self._evictable:OrderedDict[int,None]= OrderedDict()  # block_id -> None，按 LRU 排序

    @property
    def num_blocks(self) -> int:
        return len(self._blocks)

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def num_cached_blocks(self) -> int:
        return len(self._evictable)

    def get_block(self,block_id:int) -> KVCacheBlock:
        if block_id < 0 or block_id >= self.num_blocks:
            raise ValueError(f"block_id {block_id} out of range [0, {self.num_blocks})")
        return self._blocks[block_id]

    def allocate(self)->KVCacheBlock:
        """分配一个空闲块，返回 KVCacheBlock"""
        if not self._free:
            self.evict_lru()
        block_id = self._free.popleft()
        block = self._blocks[block_id]
        block.status = BlockStatus.ACTIVE
        block.ref_cnt = 1
        block.hash = None
        return block

    def get_cached(self,hash:int)->KVCacheBlock|None:
        """按 hash 查找可用的缓存块"""
        block_id = self._hash_to_block.get(hash)
        if block_id is None:
            return None
        block = self._blocks[block_id]
        if block.is_evictable:
            self._evictable.pop(block_id,None)
            # 该块已被淘汰，清理映射
        block.ref_cnt += 1
        block.status = BlockStatus.ACTIVE
        return block

    def cache_block(self,block:KVCacheBlock,hash:int) -> None:
        """将一个块标记为可缓存"""
        block.hash = hash
        self._hash_to_block[hash] = block.block_id
        if block.ref_cnt == 0:
            block.status = BlockStatus.CACHED
            self._evictable[block.block_id] = None

    def free(self,block:KVCacheBlock)->None:
        """释放一个块"""
        if block.ref_cnt <= 0:
            raise ValueError(f"Cannot free block {block.block_id} with ref_cnt={block.ref_cnt}")
        block.ref_cnt -= 1
        if block.ref_cnt == 0:
            if block.hash is not None:
                block.status = BlockStatus.CACHED
                self._evictable[block.block_id] = None
            else:
                block.status = BlockStatus.FREE
                self._free.append(block.block_id)

    def evict_lru(self)->None:
        """淘汰最久未使用的块"""
        if not self._evictable:
            raise RuntimeError("No evictable blocks available")
        block_id,_ = self._evictable.popitem(last=False)
        block = self._blocks[block_id]
        if block.hash is not None:
            if self._hash_to_block.get(block.hash) == block_id:
                del self._hash_to_block[block.hash]
        block.status = BlockStatus.FREE
        block.hash = None
        self._free.append(block_id)

    def status(self)->dict[str,int]:
        active = sum(1 for b in self._blocks if b.status is BlockStatus.ACTIVE)
        return {
            "total": self.num_blocks,
            "free": len(self._free),
            "active": active,
            "cached": len(self._evictable),
        }
