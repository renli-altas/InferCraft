"""请求状态机。所有调度决策都以这里的状态为准。

状态迁移（阶段 2 的调度器必须维持这些不变量）：

    WAITING ──schedule──▶ RUNNING ──生成 eos/max_tokens──▶ FINISHED_*
       ▲                    │
       └──────preempt───────┘        （显存不足时抢占，回退已算 token）

``num_computed_tokens`` 与 ``output_token_ids`` 分开记录，是为了支持
chunked prefill（一次只算一段）和抢占后重算；写调度器时这两个字段最容易混淆：

- ``num_computed_tokens``：**已经写进 KV 缓存**的 token 数（prompt + output）。
- ``total_tokens``：**逻辑上已有**的 token 数。
- 两者之差就是本次 forward 要送进模型的 query 长度。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from .protocol import FinishReason, SamplingParams

from ..kv_cache.block import BlockTable

if TYPE_CHECKING:
    from torch import Generator

class SequenceStatus(str,Enum):
    WAITING = "waiting"      # 等待调度
    RUNNING = "running"      # 正在计算中
    FINISHED_STOPPED = "finished_stopped"  # 被用户停止
    FINISHED_LENGTH = "finished_length"    # 达到 max_tokens
    ABORTED = "aborted"        # 被调度器中止（显存不足等原因）

    @property
    def is_finished(self) -> bool:
        return self in {SequenceStatus.FINISHED_STOPPED,SequenceStatus.FINISHED_LENGTH,SequenceStatus.ABORTED}


def _status_for_reason(reason:FinishReason) -> SequenceStatus:
    if reason == FinishReason.STOP:
        return SequenceStatus.FINISHED_STOPPED
    elif reason == FinishReason.LENGTH:
        return SequenceStatus.FINISHED_LENGTH
    elif reason == FinishReason.ABORT:
        return SequenceStatus.ABORTED
    else:
        raise ValueError(f"Unknown FinishReason: {reason}")


@dataclass
class Sequence:
    seq_id:int
    prompt_token_ids:list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    request_id:str = ""
    output_token_ids:list[int] = field(default_factory=list)
    num_computed_tokens:int = 0
    status:SequenceStatus = SequenceStatus.WAITING
    block_table:BlockTable|None = None
    finish_reason:FinishReason|None = None

    preempt_count:int = 0
    generator:Generator|None = field(default=None,repr=False,compare=False)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens
    @property
    def num_pending_tokens(self) -> int:
        """逻辑长度 - 已写入 KV 的长度 = 下次 forward 的 query 长度。"""
        return self.total_tokens - self.num_computed_tokens

    @property
    def last_token_id(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def is_finished(self) -> bool:
        return self.status.is_finished

    def append_token(self,token_id:int) -> FinishReason|None:
        if self.is_finished:
            raise RuntimeError(f"Cannot append token to finished sequence {self.seq_id}")
        self.output_token_ids.append(token_id)
        if token_id in self.sampling_params.stop_token_ids:
            self.finish_reason = FinishReason.STOP
            self.status = SequenceStatus.FINISHED_STOPPED
            return FinishReason.STOP
        if self.num_output_tokens >= self.sampling_params.max_tokens:
            self.finish_reason = FinishReason.LENGTH
            self.status = SequenceStatus.FINISHED_LENGTH
            return FinishReason.LENGTH
        return None

    def finish(self,reason:FinishReason) -> None:
        if self.is_finished:
            raise RuntimeError(f"Cannot finish already finished sequence {self.seq_id}")
        self.finish_reason = reason
        self.status = _status_for_reason(reason)

    def preempt(self,*,preserve_output:bool=False) -> None:
        """抢占当前 sequence，回退已算 token"""
        if self.is_finished:
            return
        self.status = SequenceStatus.WAITING
        self.num_computed_tokens = 0

        self.preempt_count += 1
        self.block_table = None
        if not preserve_output:
            self.output_token_ids.clear()

    def mark_running(self) -> None:
        if self.is_finished:
            raise RuntimeError(f"Cannot mark finished sequence {self.seq_id} as running")
        self.status = SequenceStatus.RUNNING
