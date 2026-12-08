"""

模型配置层

设计原则
--------
1. ``ModelConfig`` : 模型结构描述，纯数据类，模型实现按字段分支。
2. ``CacheConfig`` / ``ParallelConfig`` : 资源预算描述，描述模型运行时的资源使用情况。
3. ``EngineConfig`` : 引擎配置，包含 ``ModelConfig``、``CacheConfig`` 和 ``ParallelConfig`` 的组合，以及运行时的开关参数。

"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping


class DeviceType(str, Enum):
    CUDA = "cuda"
    NPU = "npu"  # 昇腾
    CPU = "cpu"

    @classmethod
    def parse(cls, value: str) -> "DeviceType":
        value = value.lower()
        if value.startswith("npu") or value == "ascend":
            return cls.NPU
        if value.startswith("cuda") or value == "gpu":
            return cls.CUDA
        return cls.CPU


_DTYPE_ALIASES = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
    "float32": "float32",
    "fp32": "float32",
}


@dataclass(frozen=True)
class ModelConfig:
    """
    与后端无关的模型结构描述。

    前 12 个字段是所有受支持模型都有的；其余字段为 None/False 时表示
    “这个能力不存在”，模型实现不应假设它们一定被填充。
    """

    arch: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    dtype: str = "bfloat16"

    # --- 混合注意力（Qwen3.5 / 3.6）：逐层类型，full_attention 与 linear_attention 交错
    layer_types: tuple[str, ...] | None = None
    full_attention_interval: int | None = None
    partial_rotary_factor: float = 1.0
    mrope_section: tuple[int, ...] | None = None
    attn_output_gate: bool = False
    # 线性注意力层参数（GatedDeltaNet 风格）
    linear_conv_kernel_dim: int | None = None
    linear_num_key_heads: int | None = None
    linear_num_value_heads: int | None = None
    linear_key_head_dim: int | None = None
    linear_value_head_dim: int | None = None
    # MTP / 投机解码
    mtp_num_hidden_layers: int = 0

    # --- MoE
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    moe_intermediate_size: int | None = None
    shared_expert_intermediate_size: int | None = None

    # --- 生成相关
    eos_token_ids: tuple[int, ...] = ()

    # ------------------------------------------------------------------ 派生属性
    @property
    def is_moe(self) -> bool:
        return bool(self.num_experts)

    @property
    def is_hybrid(self) -> bool:
        """是否混有线性注意力层（决定 KV 缓存必须是混合布局）。"""
        return self.layer_types is not None

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        if not self.is_hybrid:
            return tuple(range(self.num_hidden_layers))
        assert self.layer_types is not None
        return tuple(i for i, t in enumerate(self.layer_types) if t == "full_attention")

    @property
    def linear_attention_layers(self) -> tuple[int, ...]:
        if not self.is_hybrid:
            return ()
        assert self.layer_types is not None
        return tuple(i for i, t in enumerate(self.layer_types) if t == "linear_attention")

    @property
    def kv_bytes_per_token_per_full_layer(self) -> int:
        """单个 full-attention 层每 token 的 K+V 字节数（按配置的 dtype）。"""
        itemsize = 2 if self.dtype == "bfloat16" else 4
        return 2 * self.num_key_value_heads * self.head_dim * itemsize

    # ------------------------------------------------------------------ 构造
    @classmethod
    def from_hf_config(cls, raw: Mapping[str, Any]) -> "ModelConfig":
        """解析 HF ``config.json``，兼容 Qwen3（扁平）与 Qwen3.5/3.6（嵌套 text_config）。"""
        cfg: Mapping[str, Any] = raw
        model_type = str(raw.get("model_type", ""))
        if "text_config" in raw:
            cfg = raw["text_config"]
            if not model_type:
                model_type = str(cfg.get("model_type", ""))
            # 去掉 qwen3_5_text 之类后缀，归一到家族名
            model_type = model_type.split("_text")[0]

        arch = model_type or _arch_from_architectures(raw)
        eos = cfg.get("eos_token_id", raw.get("eos_token_id"))
        if isinstance(eos, int):
            eos_ids = (eos,)
        elif isinstance(eos, (list, tuple)):
            eos_ids = tuple(int(x) for x in eos)
        else:
            eos_ids = ()

        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        rope_theta = float(rope.get("rope_theta", cfg.get("rope_theta", 10000.0)))
        mrope_section = rope.get("mrope_section")
        partial_rotary = float(rope.get("partial_rotary_factor", 1.0))
        dtype = str(cfg.get("dtype") or cfg.get("torch_dtype") or "bfloat16")

        layer_types = cfg.get("layer_types")
        if layer_types is not None:
            layer_types = tuple(str(t) for t in layer_types)

        return cls(
            arch=arch,
            hidden_size=int(cfg["hidden_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg.get("num_key_value_heads", cfg["num_attention_heads"])),
            head_dim=int(cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]),
            intermediate_size=int(cfg["intermediate_size"]),
            vocab_size=int(cfg["vocab_size"]),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            max_position_embeddings=int(cfg.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            dtype=_DTYPE_ALIASES.get(dtype, "bfloat16"),
            layer_types=layer_types,
            full_attention_interval=_opt_int(cfg.get("full_attention_interval")),
            partial_rotary_factor=partial_rotary,
            mrope_section=tuple(int(x) for x in mrope_section) if mrope_section else None,
            attn_output_gate=bool(cfg.get("attn_output_gate", False)),
            linear_conv_kernel_dim=_opt_int(cfg.get("linear_conv_kernel_dim")),
            linear_num_key_heads=_opt_int(cfg.get("linear_num_key_heads")),
            linear_num_value_heads=_opt_int(cfg.get("linear_num_value_heads")),
            linear_key_head_dim=_opt_int(cfg.get("linear_key_head_dim")),
            linear_value_head_dim=_opt_int(cfg.get("linear_value_head_dim")),
            mtp_num_hidden_layers=int(cfg.get("mtp_num_hidden_layers", 0) or 0),
            num_experts=_opt_int(cfg.get("num_experts")),
            num_experts_per_tok=_opt_int(cfg.get("num_experts_per_tok")),
            moe_intermediate_size=_opt_int(cfg.get("moe_intermediate_size")),
            shared_expert_intermediate_size=_opt_int(cfg.get("shared_expert_intermediate_size")),
            eos_token_ids=eos_ids,
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "ModelConfig":
        path = Path(model_dir) / "config.json"
        with path.open("r", encoding="utf-8") as f:
            return cls.from_hf_config(json.load(f))


@dataclass(frozen=True)
class CacheConfig:
    """KV 缓存预算。num_gpu_blocks=None 时由显存探测结果决定（见阶段 2）。"""

    block_size: int = 16
    num_gpu_blocks: int | None = None
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = False
    # 混合模型：线性注意力层的状态缓存按并发槽位预算，不走分页
    num_linear_state_slots: int | None = None


@dataclass(frozen=True)
class ParallelConfig:
    tp_size: int = 1
    pp_size: int = 1
    ep_size: int = 1  # MoE 专家并行；1 表示专家全量本地
    master_addr: str = "127.0.0.1"
    master_port: int = 29500

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    model: ModelConfig
    cache: CacheConfig = CacheConfig()
    parallel: ParallelConfig = ParallelConfig()
    device: DeviceType = DeviceType.CUDA
    device_index: int = 0
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    max_model_len: int = 4096
    dtype: str = "bfloat16"
    seed: int = 0
    enable_cuda_graph: bool = True
    enable_fused_ops: bool = True
    # 阶段 6：MoE 专家 offload 到主机内存的比例（0 = 全量常驻显存）
    expert_offload_fraction: float = 0.0

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, **overrides: Any) -> "EngineConfig":
        model_dir = Path(model_dir)
        model = ModelConfig.from_model_dir(model_dir)
        cfg = cls(model_path=str(model_dir), model=model, dtype=model.dtype)
        return replace(cfg, **overrides) if overrides else cfg


def _opt_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _arch_from_architectures(raw: Mapping[str, Any]) -> str:
    archs = raw.get("architectures") or []
    if not archs:
        raise ValueError("config.json 缺少 model_type 与 architectures，无法判定模型类型")
    return str(archs[0])
