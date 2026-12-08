"""连续批调度。优先推进 decode，再按 token 预算分块 prefill。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from ..kv_cache.block import BlockTable
from ..kv_cache.block_pool import BlockPool
from ..kv_cache.prefix import PrefixCache
from .protocol import FinishReason
from .sequence import Sequence, SequenceStatus

@dataclass
class Batch:
    """本轮执行的请求以及各自的query长度"""

    seqs: list[Sequence] = field(default_factory=list)
    num_batched_tokens:int = 0
    query_lens:list[int]=field(default_factory=list)
    sample_indices:list[int]=field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.seqs)

    def append(self,seq:Sequence,query_len:int)->None:
        if query_len == seq.num_pending_tokens:
            self.sample_indices.append(len(self.seqs))
        self.seqs.append(seq)
        self.query_lens.append(query_len)
        self.num_batched_tokens += query_len

class Scheduler:
    """连续批调度器"""

    def __init__(self,max_num_seqs:int,max_num_batched_tokens:int,block_pool:BlockPool,*,enable_prefix_caching:bool=False)->None:
        if min(max_num_seqs,max_num_batched_tokens,block_pool.block_size)<=0:
            raise ValueError("Scheduler 的 max_num_seqs/max_num_batched_tokens 必须为正")
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.block_pool = block_pool
        self.waiting:deque[Sequence] = deque()
        self.running:list[Sequence] = []
        self.prefix_cache = PrefixCache(block_pool) if enable_prefix_caching else None

    def add_request(self,seq:Sequence)->None:
        """添加一个新请求"""
        if seq.status != SequenceStatus.WAITING or seq.block_table is not None:
            raise ValueError(f"只能添加 WAITING 请求，got {seq.status}")
        if any(seq.seq_id == other.seq_id for other in (*self.waiting, *self.running)):
            raise ValueError(f"重复的 seq_id={seq.seq_id}")
        if seq.num_prompt_tokens <= 0:
            raise ValueError("prompt 不能为空")

        max_kv_tokens = seq.num_prompt_tokens + seq.sampling_params.max_tokens - 1
        capacity = self.block_pool.block_size * self.block_pool.num_blocks
        if max_kv_tokens > capacity:
            raise ValueError(f"请求的 KV 缓存长度 {max_kv_tokens} 超过块池容量 {capacity}")
        self.waiting.append(seq)


    def _ensure_slots(self,seq:Sequence,query_len:int)->bool:
        table = seq.block_table
        if table is None:
            table = BlockTable(block_size=self.block_pool.block_size)
        needed = table.required_blocks(seq.num_computed_tokens + query_len) - len(table)
        if needed > self.block_pool.num_free_blocks + self.block_pool.num_cached_blocks:
            return False
        for _ in range(needed):
            table.append(self.block_pool.allocate().block_id)
        seq.block_table = table
        return True

    def _release(self, seq: Sequence) -> None:
        if seq.block_table is not None:
            for block_id in seq.block_table.blocks:
                self.block_pool.free(self.block_pool.get_block(block_id))
            seq.block_table = None

    def schedule(self) -> Batch:
        batch = Batch()
        budget = self.max_num_batched_tokens
        victims: list[Sequence] = []

        self.running.sort(key=lambda seq: seq.num_pending_tokens > 1)
        while len(batch.seqs) < len(self.running) and budget:
            seq = self.running[len(batch.seqs)]
            query_len = min(seq.num_pending_tokens, budget)
            while not self._ensure_slots(seq, query_len):
                victim = self.running.pop()
                self._release(victim)
                victim.preempt(preserve_output=True)
                victims.append(victim)
                if victim is seq:
                    break
            if seq.status is SequenceStatus.WAITING:
                break
            batch.append(seq, query_len)
            budget -= query_len

        # 给已推进的请求机会释放页，避免本轮回收的空间立即被新请求占满。
        if victims:
            self.waiting.extendleft(victims)
            return batch

        while self.waiting and len(self.running) < self.max_num_seqs and budget:
            seq = self.waiting[0]
            if self.prefix_cache is not None and seq.block_table is None:
                matched, blocks = self.prefix_cache.match(seq.all_token_ids)
                seq.num_computed_tokens = matched
                seq.block_table = BlockTable(block_size=self.block_pool.block_size, blocks=[b.block_id for b in blocks])

            query_len = min(seq.num_pending_tokens, budget)
            if not self._ensure_slots(seq, query_len):
                self._release(seq)
                seq.num_computed_tokens = 0
                break
            self.waiting.popleft()
            seq.mark_running()
            self.running.append(seq)
            batch.append(seq, query_len)
            budget -= query_len
        return batch

    def update(self,batch:Batch,sampled_tokens:list[int])->list[Sequence]:
        """更新 batch 中的请求状态"""
        sample_indices = batch.sample_indices
        if len(sample_indices) != len(sampled_tokens):
            raise ValueError(f"sampled_tokens 长度 {len(sampled_tokens)} 与 sample_indices 长度 {len(sample_indices)} 不匹配")
        for seq,query_len in zip(batch.seqs,batch.query_lens):
            seq.num_computed_tokens += query_len
            if self.prefix_cache is not None:
                self.prefix_cache.insert(
                    seq.all_token_ids[:seq.num_computed_tokens],
                    [self.block_pool.get_block(bid) for bid in seq.block_table.blocks],
                )

        finished: list[Sequence] = []
        for index,token in zip(sample_indices,sampled_tokens):
            seq = batch.seqs[index]
            reason = seq.append_token(token)
            if reason is not None:
                # 对外输出与阶段 1 一致，省略终止 token。
                if reason is FinishReason.STOP:
                    seq.output_token_ids.pop()
                self._release(seq)
                self.running.remove(seq)
                finished.append(seq)
        return finished

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def abort_all(self)->None:
        for seq in (*self.running, *self.waiting):
            self._release(seq)
            seq.finish(FinishReason.ABORT)
        self.running.clear()
        self.waiting.clear()
