"""命令行入口。阶段 1 只有 ``info`` 与 ``generate``；后续阶段各自补子命令。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .config import ModelConfig
from .device import default_device

STAGE_STATUS = [
    ("1", "dense 单序列 + 朴素 KV（Qwen3-0.6B）", "已就绪"),
    ("2", "分页 KV + continuous batching + Triton attention", "已就绪"),
    ("3", "前缀缓存 + chunked prefill + CUDA Graph + 算子融合", "已就绪"),
    ("4", "OpenAI 兼容服务 + 流式 + 异步引擎", "待实现"),
    ("5", "Qwen3.5-0.8B 混合线性注意力 + mRoPE + 混合 KV", "待实现"),
    ("6", "Qwen3.6-35B-A3B MoE + GGUF + 专家 offload", "待实现"),
    ("7", "多卡 TP/EP（NCCL）", "待实现"),
    ("8", "昇腾后端（torch_npu 算子派发）", "待实现"),
    ("9", "Mooncake PD 分离与 KV 传输", "待实现"),
]


def _cmd_info(args: argparse.Namespace) -> int:
    cfg = ModelConfig.from_model_dir(args.model)
    dev = default_device()
    free, total = dev.memory_info()
    print(f"模型目录 : {Path(args.model).resolve()}")
    print(f"架构     : {cfg.arch}  (hybrid={cfg.is_hybrid}, moe={cfg.is_moe})")
    print(f"层数/隐藏: {cfg.num_hidden_layers} / {cfg.hidden_size}")
    print(f"注意力   : heads={cfg.num_attention_heads}, kv_heads={cfg.num_key_value_heads}, head_dim={cfg.head_dim}")
    print(f"位置编码 : theta={cfg.rope_theta:g}, partial_rotary={cfg.partial_rotary_factor}, mrope={cfg.mrope_section}")
    if cfg.is_moe:
        print(f"MoE      : experts={cfg.num_experts}, top_k={cfg.num_experts_per_tok}, moe_ff={cfg.moe_intermediate_size}")
    if cfg.is_hybrid:
        print(f"混合层   : full={cfg.full_attention_layers}, linear={len(cfg.linear_attention_layers)} 层")
    print(f"设备     : {dev.name}  显存 {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
    if not cfg.is_hybrid:
        per_tok = cfg.kv_bytes_per_token_per_full_layer * cfg.num_hidden_layers
        kv_gib = 8 * 2**30 / per_tok
        print(f"KV 预算  : {per_tok / 1024:.0f} KiB/token → 8GiB 约可容纳 {kv_gib:,.0f} token")
    print("\n阶段进度：")
    for stage, desc, status in STAGE_STATUS:
        print(f"  [{status:4}] 阶段 {stage}: {desc}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from .config import CacheConfig
    from .engine.protocol import SamplingParams
    from .llm import LLM

    llm = LLM(
        args.model, device=args.device, max_model_len=args.max_model_len,
        cache_config=CacheConfig(num_gpu_blocks=args.num_gpu_blocks, enable_prefix_caching=args.prefix_caching),
        backend=args.backend, max_num_batched_tokens=args.max_num_batched_tokens,
        enable_cuda_graph=not args.enforce_eager, enable_fused_ops=not args.disable_fused_ops,
    )
    params = SamplingParams(
        temperature=0.0 if args.greedy else args.temperature,
        max_tokens=args.max_new_tokens,
    )
    for out in llm.generate(args.prompt, params, use_chat_template=args.chat):
        text = out.outputs[0].text
        print(text)
    stats = llm.last_stats
    print(
        f"\n[stats] prefill {stats.prefill_seconds * 1000:.1f}ms, "
        f"decode {stats.decode_tokens_per_second:.1f} tok/s, "
        f"{stats.output_tokens} tokens",
        file=sys.stderr,
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    print("阶段 4 才会提供 HTTP 服务；当前请用 `infercraft generate`。", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="infercraft", description="从零实现的 LLM 推理引擎")
    sub = p.add_subparsers(dest="cmd", required=True)

    info = sub.add_parser("info", help="打印模型结构与显存预算")
    info.add_argument("--model", required=True)
    info.set_defaults(func=_cmd_info)

    gen = sub.add_parser("generate", help="文本生成（可重复传入 --prompt）")
    gen.add_argument("--model", required=True)
    gen.add_argument("--prompt", required=True, action="append")
    gen.add_argument("--max-new-tokens", type=int, default=128)
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--greedy", action="store_true")
    gen.add_argument("--chat", action="store_true", help="套用 chat template")
    gen.add_argument("--device", default=None, choices=[None, "cuda", "npu", "cpu"])
    gen.add_argument("--max-model-len", type=int, default=None)
    gen.add_argument("--num-gpu-blocks", type=int, default=None)
    gen.add_argument("--backend", choices=["paged", "naive"], default=None)
    gen.add_argument("--max-num-batched-tokens", type=int, default=None)
    gen.add_argument("--prefix-caching", action="store_true")
    gen.add_argument("--enforce-eager", action="store_true", help="关闭 decode CUDA Graph")
    gen.add_argument("--disable-fused-ops", action="store_true")
    gen.set_defaults(func=_cmd_generate)

    serve = sub.add_parser("serve", help="阶段 4：HTTP 服务（未实现）")
    serve.add_argument("--model", required=True)
    serve.set_defaults(func=_cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
