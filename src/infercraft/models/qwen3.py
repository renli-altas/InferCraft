from __future__ import annotations

import contextlib
from typing import Iterable, Iterator

import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import MergedLinear, swiglu

from ..attention.base import AttentionBackend, AttentionMetadata, KVCachePool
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
    """Qwen3 MLP，支持合并 gate/up 投影与融合 SwiGLU。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.gate_up_proj = MergedLinear(cfg.hidden_size, (cfg.intermediate_size, cfg.intermediate_size))
        self.gate_up_proj.bind(self.gate_proj, self.up_proj)
        self.fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.down_proj(swiglu(self.gate_up_proj(x)))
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
        self.qkv_proj = MergedLinear(cfg.hidden_size,
            (self.num_heads * self.head_dim, self.num_key_value_heads * self.head_dim, self.num_key_value_heads * self.head_dim
        ))
        self.qkv_proj.bind(self.q_proj, self.k_proj, self.v_proj)
        self.fused = True
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,  # [seq_len, hidden_size]
        rope: RotaryEmbedding,
        positions: torch.Tensor,  # [seq_len]
        kv_cache: KVCachePool,
        layer_idx: int,
        start_pos: int,
        attn_meta: AttentionMetadata | None = None,
        attn_backend: AttentionBackend | None = None,
    ) -> torch.Tensor:
        seq_len = x.size(0)
        if self.fused:
            q, k, v = self.qkv_proj(x).split(self.qkv_proj.sizes, dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.reshape(seq_len, self.num_heads, self.head_dim)
        k = k.reshape(seq_len, self.num_key_value_heads, self.head_dim)
        v = v.reshape(seq_len, self.num_key_value_heads, self.head_dim)
        q = rope(self.q_norm(q), positions)
        k = rope(self.k_norm(k), positions)

        if attn_meta is not None:
            if attn_backend is None:
                raise ValueError("分页前向需要设置 attn_backend")
            # 后端按 slot_mapping 写入本轮 KV，并通过页表读取各请求的历史。
            out = attn_backend.forward(q, k, v, attn_meta, layer_idx=layer_idx, kv_cache=kv_cache)
        else:
            if not isinstance(kv_cache, NaiveKVCache):
                raise TypeError("分页 KV 缓存需要提供 attn_meta")
            kv_cache.store(layer_idx, start_pos, k, v)
            total = start_pos + seq_len
            out = sdpa_attention(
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
        residual,
        rope: RotaryEmbedding,
        positions: torch.Tensor,  # [seq_len]
        kv_cache: KVCachePool,
        layer_idx: int,
        start_pos: int,
        attn_meta: AttentionMetadata | None = None,
        attn_backend: AttentionBackend | None = None,
    ):
        if residual is None:
            residual = x
            x = self.input_layernorm(x)
        else:
            x, residual = self.input_layernorm(x, residual)
        x = self.self_attn(
            x, rope, positions, kv_cache, layer_idx, start_pos,
            attn_meta=attn_meta, attn_backend=attn_backend,
        )
        x, residual = self.post_attention_layernorm(x, residual)
        return self.mlp(x) , residual

@register_model("qwen3")
class Qwen3ForCausalLM(InferenceModel):

    def __init__(self, cfg: ModelConfig, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__(cfg,device,dtype)
        self.attn_backend: AttentionBackend | None = None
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
        if attn_meta is None:
            if not isinstance(kv_cache, NaiveKVCache):
                raise TypeError("分页 KV 缓存需要提供 attn_meta")
            start = kv_cache.length
        else:
            if self.attn_backend is None:
                raise ValueError("分页前向需要设置 attn_backend")
            # 分页位置由每个请求的元数据决定，不使用共享的连续缓存长度。
            start = 0
        x = self.embed_tokens(input_ids)
        residual = None
        for i, layer in enumerate(self.layers):
            x, residual = layer(
                x, residual,self.rope, positions, kv_cache, i, start,
                attn_meta=attn_meta, attn_backend=self.attn_backend,
            )
        if attn_meta is None:
            last, last_residual = x[-1:], residual[-1:]
        else:
            # 扁平批内每个请求都要保留一行 logits，供 Runner 按请求采样。
            last_indices = attn_meta.query_start_loc[1:].long() - 1
            last = x.index_select(0, last_indices)
            last_residual = residual.index_select(0, last_indices)
        return self.lm_head(self.norm(last, last_residual)[0]).float()

    def set_fused_ops(self, enable: bool) -> None:
        for module in self.modules():
            if isinstance(module, (Qwen3Attention, Qwen3MLP, RMSNorm)):
                module.fused = enable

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
