"""同步生成入口，CUDA 默认走分页 KV 与连续批，支持使用朴素 KV 做对照。"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

import torch

from .attention.naive import NaiveKVCache
from .config import CacheConfig, DeviceType, EngineConfig
from .device import resolve_device
from .engine.model_runner import ModelRunner
from .engine.protocol import CompletionOutput, FinishReason, RequestOutput, SamplingParams
from .engine.sampler import Sampler
from .engine.scheduler import Scheduler
from .engine.sequence import Sequence
from .models.qwen3 import Qwen3ForCausalLM


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    output_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0

    @property
    def decode_tokens_per_second(self) -> float:
        return max(0, self.output_tokens - 1) / self.decode_seconds if self.decode_seconds > 0 else 0.0

    @property
    def time_to_first_token_ms(self) -> float:
        return self.prefill_seconds * 1000


class LLM:
    def __init__(
        self,
        model_path: str | Path,
        *,
        device: DeviceType | str | None = None,
        device_index: int = 0,
        dtype: torch.dtype | None = None,
        max_model_len: int | None = None,
        cache_config: CacheConfig | None = None,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int | None = None,
        backend: str | None = None,
        enable_cuda_graph: bool = True,
        enable_fused_ops: bool = True,
    ) -> None:
        dev = resolve_device(DeviceType.parse(device) if isinstance(device, str) else device, device_index)
        if dev.type is DeviceType.CPU:
            raise RuntimeError("模型生成需要 CUDA 或 NPU")
        self.device = dev
        self.model_dir = str(model_path)
        self.dtype = dtype or torch.bfloat16
        cfg = EngineConfig.from_model_dir(
            model_path,
            device=dev.type,
            device_index=dev.index,
            dtype=str(self.dtype).removeprefix("torch."),
            cache=cache_config or CacheConfig(),
            max_num_seqs=max_num_seqs,
            enable_cuda_graph=enable_cuda_graph,
            enable_fused_ops=enable_fused_ops,
        )
        self.config = cfg.model
        model_len = min(self.config.max_position_embeddings, 8192) if max_model_len is None else max_model_len
        if not 2 <= model_len <= self.config.max_position_embeddings:
            raise ValueError(f"max_model_len 必须在 [2, {self.config.max_position_embeddings}] 内")
        self.engine_config = replace(
            cfg,
            max_model_len=model_len,
            max_num_batched_tokens=model_len if max_num_batched_tokens is None else max_num_batched_tokens,
        )

        backend = backend or ("paged" if dev.type is DeviceType.CUDA else "naive")
        self.runner: ModelRunner | None = None
        self.scheduler: Scheduler | None = None
        if backend == "paged":
            self.runner = ModelRunner(self.engine_config, dev)
            self.scheduler = Scheduler(
                max_num_seqs, self.engine_config.max_num_batched_tokens, self.runner.block_pool,
                enable_prefix_caching=cfg.cache.enable_prefix_caching,
            )
            self.model = self.runner.model
            self.sampler = self.runner.sampler
        elif backend == "naive":
            self.model = Qwen3ForCausalLM.from_pretrained(self.model_dir, dev.torch_device, self.dtype)
            self.model.set_fused_ops(enable_fused_ops)
            self.sampler = Sampler(dev.torch_device)
        else:
            raise ValueError(f"未知生成后端 {backend!r}")

        self._generate_lock = Lock()
        self.last_stats = GenerationStats()
        self.last_preemptions = 0
        self.last_peak_active_blocks = 0
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)

    def _encode(self, text: str, use_chat_template: bool) -> list[int]:
        if use_chat_template:
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            return ids["input_ids"][0].tolist()
        return self.tokenizer(text)["input_ids"]

    def _make_sequence(self, index: int, ids: list[int], params: SamplingParams) -> Sequence:
        max_len = self.engine_config.max_model_len
        if not 0 < len(ids) < max_len:
            raise ValueError(f"prompt 长度必须在 [1, {max_len - 1}] 内，收到 {len(ids)}")
        stop = set(params.stop_token_ids)
        if not params.ignore_eos:
            stop.update(self.config.eos_token_ids)
        effective = replace(
            params, max_tokens=min(params.max_tokens, max_len - len(ids)), stop_token_ids=tuple(sorted(stop)),
        )
        return Sequence(index, ids, effective, request_id=f"req-{index}")

    def _generate_naive(self, seq: Sequence) -> None:
        """阶段 1 的连续 KV 路径，每轮采样后按需计算下一位置。"""
        dev = self.device.torch_device
        params = seq.sampling_params
        cache = NaiveKVCache(
            self.config.num_hidden_layers,
            seq.num_prompt_tokens + params.max_tokens - 1,
            self.config.num_key_value_heads,
            self.config.head_dim,
            dev,
            self.dtype,
        )
        input_ids = torch.tensor(seq.prompt_token_ids, device=dev, dtype=torch.long)
        positions = torch.arange(seq.num_prompt_tokens, device=dev, dtype=torch.long)
        generator = None
        if params.seed is not None and not params.is_greedy:
            generator = torch.Generator(device=dev).manual_seed(params.seed)

        start = time.perf_counter()
        first = start
        seq.mark_running()
        while True:
            logits = self.model(input_ids, positions, cache)
            prev_ids = seq.all_token_ids if params.repetition_penalty != 1.0 else None
            token = self.sampler.sample(logits[0], params, prev_ids, generator=generator)
            if not seq.output_token_ids:
                first = time.perf_counter()
            reason = seq.append_token(token)
            if reason is not None:
                if reason is FinishReason.STOP:
                    seq.output_token_ids.pop()
                break
            input_ids = torch.tensor([token], device=dev, dtype=torch.long)
            positions = torch.tensor([seq.total_tokens - 1], device=dev, dtype=torch.long)

        self.last_stats = GenerationStats(
            seq.num_prompt_tokens, seq.num_output_tokens, first - start, time.perf_counter() - first,
        )

    def _generate_paged(self, seqs: list[Sequence]) -> None:
        runner, scheduler = self.runner, self.scheduler
        assert runner is not None and scheduler is not None
        start = time.perf_counter()
        first = start
        last = seqs[-1]
        pool = runner.block_pool
        self.last_peak_active_blocks = 0
        try:
            for seq in seqs:
                scheduler.add_request(seq)
            while scheduler.has_unfinished():
                batch = scheduler.schedule()
                if not batch:
                    raise RuntimeError("仍有待生成请求，但调度器无法推进")
                self.last_peak_active_blocks = max(
                    self.last_peak_active_blocks, pool.num_blocks - pool.num_free_blocks,
                )
                is_first = not last.output_token_ids and any(
                    batch.seqs[i] is last for i in batch.sample_indices
                )
                finished = scheduler.update(batch, runner.run(batch))
                now = time.perf_counter()
                if is_first:
                    first = now
                if any(seq is last for seq in finished):
                    self.last_stats = GenerationStats(
                        last.num_prompt_tokens, last.num_output_tokens, first - start, now - first,
                    )
        finally:
            self.last_preemptions = sum(seq.preempt_count for seq in seqs)
            if scheduler.has_unfinished():
                scheduler.abort_all()

    @torch.inference_mode()
    def generate_token_ids(
        self,
        prompts: list[list[int]],
        params: SamplingParams | None = None,
    ) -> list[CompletionOutput]:
        """直接从 token ID 生成，按输入顺序返回 token ID 与停止原因。"""
        if not prompts:
            return []
        params = params or SamplingParams(temperature=0.0, max_tokens=256)
        seqs = [self._make_sequence(i, ids, params) for i, ids in enumerate(prompts)]
        with self._generate_lock:
            if self.runner is None:
                for seq in seqs:
                    self._generate_naive(seq)
            else:
                self._generate_paged(seqs)
        return [
            CompletionOutput(index=0, token_ids=seq.output_token_ids, finish_reason=seq.finish_reason)
            for seq in seqs
        ]

    def generate(
        self,
        prompts: list[str],
        params: SamplingParams | None = None,
        *,
        use_chat_template: bool = False,
    ) -> list[RequestOutput]:
        token_ids = [self._encode(prompt, use_chat_template) for prompt in prompts]
        completions = self.generate_token_ids(token_ids, params)
        results = []
        for i, (prompt, ids, output) in enumerate(zip(prompts, token_ids, completions)):
            output.text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
            results.append(RequestOutput(
                request_id=f"req-{i}", prompt=prompt, prompt_token_ids=ids, outputs=[output], finished=True,
            ))
        return results
