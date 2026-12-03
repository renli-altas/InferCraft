"""
对外入口

- 阶段 2 : continuous batching 替换 for 循环；
- 阶段 3 : paged + CUDA Graph 替换连续 KV 与手写循环；
- 阶段 4 : AsyncEngine 包装 ``generate`` 作为同步 fallback。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .attention.naive import NaiveKVCache
from .config import DeviceType, EngineConfig, ModelConfig
from .device import Device, resolve_device
from .engine.protocol import FinishReason, RequestOutput, SamplingParams
from .engine.sampler import Sampler
from .models.qwen3 import Qwen3ForCausalLM


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    output_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0

    @property
    def decode_tokens_per_second(self) -> float:
        return self.output_tokens / self.decode_seconds if self.decode_seconds > 0 else 0.0

    @property
    def time_to_first_token_ms(self) -> float:
        return self.prefill_seconds * 1000


class LLM:
    """最小可用引擎：Qwen3 dense + 朴素 KV + greedy/采样。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: DeviceType | str | None = None,
        device_index: int = 0,
        dtype: torch.dtype | None = None,
        max_model_len: int | None = None,
    ) -> None:
        dev = resolve_device(DeviceType.parse(device) if isinstance(device, str) else device, device_index)
        if dev.type is DeviceType.CPU:
            raise RuntimeError("阶段 1 需要 GPU；CPU 路径在阶段 1.5 补（用于 CI）")
        self.device = dev
        self.model_dir = str(model_path)
        self.config: ModelConfig = ModelConfig.from_model_dir(model_path)
        self.engine_config = EngineConfig.from_model_dir(
            model_path,
            device=dev.type,
            device_index=dev.index,
            max_model_len=max_model_len or min(self.config.max_position_embeddings, 8192),
        )
        self.dtype = dtype or torch.bfloat16
        self.model = Qwen3ForCausalLM.from_pretrained(self.model_dir, dev.torch_device, self.dtype)
        self.sampler = Sampler(dev.torch_device)
        from transformers import AutoTokenizer  # 延迟导入：推理主路径不依赖 transformers

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)

    # ------------------------------------------------------------------ 工具
    def _encode(self, text: str, use_chat_template: bool) -> list[int]:
        if use_chat_template:
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                return_tensors="pt",
            )[0]
            return ids.tolist()
        return self.tokenizer(text)["input_ids"]

    @torch.inference_mode()
    def _generate_one(
        self, prompt_token_ids: list[int], params: SamplingParams
    ) -> tuple[list[int], GenerationStats]:
        dev = self.device.torch_device
        max_len = self.engine_config.max_model_len
        if len(prompt_token_ids) >= max_len:
            raise ValueError(f"prompt 长度 {len(prompt_token_ids)} 超过 max_model_len={max_len}")
        budget = min(params.max_tokens, max_len - len(prompt_token_ids))
        eos = set(self.config.eos_token_ids) | set(params.stop_token_ids)

        cache = NaiveKVCache(
            self.config.num_hidden_layers,
            len(prompt_token_ids) + budget,
            self.config.num_key_value_heads,
            self.config.head_dim,
            dev,
            self.dtype,
        )
        input_ids = torch.tensor(prompt_token_ids, device=dev, dtype=torch.long)
        positions = torch.arange(len(prompt_token_ids), device=dev, dtype=torch.long)

        t0 = time.perf_counter()
        logits = self.model(input_ids, positions, cache)
        self.device.synchronize()
        prefill_s = time.perf_counter() - t0

        out: list[int] = []
        stats = GenerationStats(prompt_tokens=len(prompt_token_ids), prefill_seconds=prefill_s)
        t1 = time.perf_counter()
        for _ in range(budget):
            token = self.sampler.sample(logits[0], params, prompt_token_ids + out)
            if token in eos:
                break
            out.append(token)
            logits = self.model(
                torch.tensor([token], device=dev, dtype=torch.long),
                torch.tensor([len(prompt_token_ids) + len(out) - 1], device=dev, dtype=torch.long),
                cache,
            )
        self.device.synchronize()
        stats.decode_seconds = time.perf_counter() - t1
        stats.output_tokens = len(out)
        return out, stats

    # ------------------------------------------------------------------ 对外
    def generate(
        self,
        prompts: list[str],
        params: SamplingParams | None = None,
        *,
        use_chat_template: bool = False,
    ) -> list[RequestOutput]:
        params = params or SamplingParams(temperature=0.0, max_tokens=256)
        results: list[RequestOutput] = []
        for i, prompt in enumerate(prompts):
            token_ids = self._encode(prompt, use_chat_template)
            out_ids, stats = self._generate_one(token_ids, params)
            text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
            reason = FinishReason.LENGTH if len(out_ids) >= params.max_tokens else FinishReason.STOP
            results.append(
                RequestOutput(
                    request_id=f"req-{i}",
                    prompt=prompt,
                    prompt_token_ids=token_ids,
                    outputs=[CompletionOutput(index=0, token_ids=out_ids, text=text, finish_reason=reason)],
                    finished=True,
                )
            )
            self.last_stats = stats  # 阶段 1 用属性回传性能，阶段 4 改为 metrics 事件
        return results


from .engine.protocol import CompletionOutput  # noqa: E402  (避免循环导入)
