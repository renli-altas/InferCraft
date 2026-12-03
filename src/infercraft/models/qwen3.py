from __future__ import annotations

import contextlib
from typing import Iterable, Iterator

import torch
import torch.nn.functional as F
from torch import nn

from ..attention.base import AttentionMetadata, KVCachePool
from ..attention.naive import NaiveKVCache, sdpa_attention
from ..config import ModelConfig
from ..layers.norm import RMSNorm, RotaryEmbedding
from ..weights.loader import SafetensorsWeightLoader
from .base import InferenceModel
from .registry import register_model

@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)

class Qwen3MLP(nn.Module):
    """Qwen3 MLP：GELU + 线性 + 线性。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class Qwen3Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,  # [seq_len, hidden_size]
        rope: RotaryEmbedding,
        positions: torch.Tensor,  # [seq_len]
        kv_cache: NaiveKVCache,
        layer_idx: int,
        start_pos: int,
    ) -> torch.Tensor:
        seq_len = x.size(0)
        q = self.q_proj(x).view(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(seq_len, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(x).view(seq_len, self.num_key_value_heads, self.head_dim)
        q = rope(self.q_norm(q), positions)
        k = rope(self.k_norm(k), positions)

        kv_cache.store(layer_idx, start_pos, k, v)
        total = start_pos + seq_len
        out =sdpa_attention(
            q,
            kv_cache.k_cache(layer_idx)[:total],
            kv_cache.v_cache(layer_idx)[:total],
            is_causal=seq_len > 1,
        )
        return self.o_proj(out.reshape(seq_len, self.num_heads * self.head_dim))

class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(cfg)
        self.mlp = Qwen3MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,  # [seq_len, hidden_size]
        rope: RotaryEmbedding,
        positions: torch.Tensor,  # [seq_len]
        kv_cache: NaiveKVCache,
        layer_idx: int,
        start_pos: int,
    ) -> torch.Tensor:
        attn_out = self.self_attn(self.input_layernorm(x), rope, positions, kv_cache, layer_idx, start_pos)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

@register_model("qwen3")
class Qwen3ForCausalLM(InferenceModel):

    def __init__(self, cfg: ModelConfig, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__(cfg,device,dtype)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rope = RotaryEmbedding(
            cfg.head_dim,
            cfg.rope_theta,
            cfg.max_position_embeddings,
            device,
            rotary_dim=int(cfg.head_dim * cfg.partial_rotary_factor),
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen3ForCausalLM":
        cfg = ModelConfig.from_model_dir(model_dir)
        with torch.device(device), _default_dtype(dtype):
            model = cls(cfg, device, dtype)
        loader = SafetensorsWeightLoader(model_dir, device, dtype)
        unused = model.load_weights(loader.items())
        if unused:
            raise RuntimeError(f"以下权重没有对应的参数，名字映射有遗漏：{sorted(unused)[:5]} ...")
        model.eval()
        return model

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCachePool,
        attn_meta: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if attn_meta is not None:
            raise NotImplementedError("分页注意力在阶段 2/3 实现；当前只支持 NaiveKVCache")
        if not isinstance(kv_cache, NaiveKVCache):
            raise TypeError("阶段 1 只接受 NaiveKVCache")
        start = kv_cache.length
        x = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, self.rope, positions, kv_cache, i, start)
        x = self.norm(x)
        return self.lm_head(x[-1:]).float()

    def load_weights(self, weight_loader: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        used: set[str] = set()
        seen: set[str] = set()
        for name, tensor in weight_loader:
            seen.add(name)
            target = name[len("model."):]if name.startswith("model.") else name
            try:
                param = self.get_parameter(target)
            except AttributeError:
                continue
            if param.shape != tensor.shape:
                raise ValueError(f"{name} 形状不匹配：期望 {tuple(param.shape)}，实际 {tuple(tensor.shape)}")
            param.data.copy_(tensor)
            used.add(name)
        return seen - used