"""对外协议：采样参数、请求输出。这一层不依赖 torch，便于单测与跨进程传递。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

class FinishReason(str, Enum):
    """采样结束原因。"""

    STOP = "stop"       # 命中 eos / stop_token_ids
    LENGTH = "length"   # 达到 max_tokens 或上下文上限
    ERROR = "error"    
    ABORT = "abort"     # 被客户端取消 / 被调度器抢占后放弃

@dataclass(frozen=True)
class SamplingParams:
    """采样参数。"""

    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    max_tokens: int = 256
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError(f"temperature={self.temperature} < 0")
        if self.top_k < -1:
            raise ValueError(f"top_k={self.top_k} < -1")
        if not (0.0 <= self.top_p <= 1.0):
            raise ValueError(f"top_p={self.top_p} 不在 [0,1]")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError(f"min_p={self.min_p} 不在 [0,1]")
        if self.repetition_penalty < 1.0:
            raise ValueError(f"repetition_penalty={self.repetition_penalty} < 1")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens={self.max_tokens} <= 0")

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0 or (self.top_k == 1 and self.temperature <= 1e-6)

@dataclass
class CompletionOutput:
    index: int
    token_ids: list[int]=field(default_factory=list)
    text: str=""
    finish_reason: FinishReason=FinishReason.LENGTH

@dataclass
class RequestOutput:
    request_id: str
    prompt: str
    prompt_token_ids: list[int]=field(default_factory=list)
    outputs: list[CompletionOutput]=field(default_factory=list)
    finished: bool=False
