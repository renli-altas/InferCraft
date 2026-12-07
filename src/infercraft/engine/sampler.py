"""采样：把 logits 变成 token id。策略顺序对齐 vLLM：

    repetition_penalty → temperature → top_k → top_p → min_p → 采样

greedy（temperature == 0）走 argmax，不构造概率分布，保证可复现。
概率采样的随机源由每个请求自己的 seed 派生，同一请求重放结果一致。
"""

from __future__ import annotations

import torch

from .protocol import SamplingParams




def _apply_repetition_penalty(logits: torch.Tensor, last_token_ids: list[int], penalty: float) -> None:
    """在 logits 上应用 repetition penalty。"""
    if penalty == 1.0 or not last_token_ids:
        return

    idx = torch.tensor(sorted(set(last_token_ids)), device=logits.device, dtype=torch.long)
    vals = logits.index_select(0, idx)
    logits.index_copy_(0, idx, torch.where(vals < 0, vals * penalty, vals / penalty))


def _top_k_mask(logits: torch.Tensor, k: int) -> torch.Tensor:
    """在 logits 上应用 top-k 策略。"""
    if k <= 0 or k >= logits.size(0):
        return logits
    threshold = torch.topk(logits, k, largest=True).values[-1]
    return logits.masked_fill(logits < threshold, float("-inf"))

def _top_p_mask(probs: torch.Tensor, p: float) -> torch.Tensor:
    """在 logits 上应用 top-p 策略。"""
    if p >= 1.0:
        return probs
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    remove = cumulative_probs - sorted_probs > p
    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
    out = torch.zeros_like(probs).scatter_(0, sorted_indices, sorted_probs)
    return out

def _min_p_mask(probs: torch.Tensor, min_p: float) -> torch.Tensor:
    """在 logits 上应用 min-p 策略。"""
    if min_p <= 0.0:
        return probs
    threshold = min_p * probs.max()
    return probs.masked_fill(probs < threshold, 0.0)

def logits_to_probs(
        logits: torch.Tensor, 
        params: SamplingParams, 
        prev_ids: list[int] | None = None,
    ) -> torch.Tensor:
    """把 logits 转成概率分布，按顺序应用各个采样策略。"""
    logits_clone = logits.float().clone()  # 避免原地修改 logits，影响后续计算
    _apply_repetition_penalty(logits_clone, prev_ids or [], params.repetition_penalty)
    if params.temperature != 1.0:
        logits_clone /= params.temperature
    logits_clone = _top_k_mask(logits_clone, params.top_k)
    probs = torch.softmax(logits_clone, dim=-1)
    probs = _top_p_mask(probs, params.top_p)
    probs = _min_p_mask(probs, params.min_p)
    total = probs.sum()

    if not torch.isfinite(total) or total <= 0.0:
        probs = torch.zeros_like(probs)
        probs[torch.argmax(logits_clone)] = 1.0
        return probs

    return probs / total

class Sampler:
    """采样器：把 logits 变成 token id。"""

    def __init__(
            self, 
            device: torch.device, 
            seed: int = 0
        ) -> None:
        self.device=device
        self.base_seed=seed
        self._generators:dict[int, torch.Generator]={}

    def _generator(self,seed:int|None)->torch.Generator | None:
        """返回一个随机数生成器，按请求 seed 派生。"""
        if seed is None:
            return None
        if seed not in self._generators:
            g=torch.Generator(device=self.device)
            g.manual_seed(seed)
            self._generators[seed]=g
        return self._generators[seed]

    def sample(
            self,
            logits: torch.Tensor,
            params: SamplingParams,
            prev_ids: list[int] | None = None,
            request_seed: int | None = None,
            *,
            generator: torch.Generator | None = None,
        ) -> int:
        """``logits`` 形状 [vocab]，返回 token id。"""
        if logits.dim() != 1:
            raise ValueError("sample() 接受单行 logits，批量请用 sample_batch()")
        if params.is_greedy:
            return int(torch.argmax(logits).item())
        probs = logits_to_probs(logits, params, prev_ids)
        g = generator if generator is not None else self._generator(
            request_seed if request_seed is not None else self.base_seed
        )
        return int(torch.multinomial(probs, 1, generator=g).item())

    def sample_batch(
            self,
            logits: torch.Tensor,
            params_list: list[SamplingParams],
            prev_ids_batch: list[list[int]] | None = None,
        ) -> list[int]:
        """``logits`` 形状 [batch, vocab]，返回 token id 列表。"""
        if logits.dim() != 2:
            raise ValueError("sample_batch() 接受二维 logits，单行请用 sample()")
        if logits.shape[0] != len(params_list):
            raise ValueError("sample_batch() 接受的 logits 和 params_list 长度不一致")

        prev_ids_batch = prev_ids_batch or [[] for _ in params_list]
        return [
            self.sample(logits[i], params_list[i], prev_ids_batch[i])
            for i in range(logits.shape[0])
        ]
