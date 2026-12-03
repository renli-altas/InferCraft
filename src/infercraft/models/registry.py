"""模型注册表：把 config 里的架构名映射到实现类。

新增模型的最小步骤：
1. 在 ``models/`` 下写实现类，用 ``@register_model("qwen3")`` 装饰；
2. 若结构有新增字段，在 ``ModelConfig`` 里加可选字段并在 ``from_hf_config`` 解析；
3. 在 ``tests/parity`` 里加与 HF 参考实现的 logits 对比。
"""


from __future__ import annotations

from typing import Callable, TypeVar

from ..config import ModelConfig
from .base import InferenceModel

M = TypeVar("M", bound=type[InferenceModel])

MODEL_REGISTRY: dict[str, type[InferenceModel]] = {}


def register_model(*arch_names: str) -> Callable[[M], M]:
    def deco(cls: M) -> M:
        for name in arch_names:
            if name in MODEL_REGISTRY:
                raise ValueError(f"模型架构 {name!r} 已注册")
            MODEL_REGISTRY[name] = cls
        return cls

    return deco


def resolve_model_cls(config: ModelConfig) -> type[InferenceModel]:
    """按架构名找实现；找不到时给出“下一步该写什么”的明确报错。"""
    candidates = [config.arch]
    if config.is_hybrid:
        candidates.append(config.arch + "_hybrid")
    if config.is_moe:
        candidates.append(config.arch + "_moe")
    for name in candidates:
        if name in MODEL_REGISTRY:
            return MODEL_REGISTRY[name]
    known = ", ".join(sorted(MODEL_REGISTRY)) or "<空>"
    raise KeyError(
        f"未实现的架构 {config.arch!r}（原始批次见 docs/01-roadmap.md）。已注册：{known}"
    )
