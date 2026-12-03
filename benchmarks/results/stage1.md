# 阶段 1 单请求推理性能基线

2026-11-26 在 RTX 5060 Ti 上实测 Qwen3-0.6B 单请求推理。预热后，**prefill 延迟中位数为 17.28 ms，decode 吞吐中位数为 54.32 tok/s**。

| 指标 | P50 | P95 | 实测范围 |
| --- | ---: | ---: | ---: |
| Prefill 延迟（ms） | 17.28 | 28.45 | 13.25–31.08 |
| Decode 吞吐（tok/s） | 54.32 | 65.44 | 41.10–68.29 |

Decode 吞吐的 P05 为 46.84 tok/s。30 次请求共生成 960 个 token，除以这些请求的 decode 总耗时，得到 **54.18 tok/s**。P05 和 P95 按每次请求的读数计算，采用线性插值。

## 环境与负载

- GPU 为 NVIDIA GeForce RTX 5060 Ti（16 GB），驱动版本为 616.56。
- Python 3.13.5、PyTorch 2.15.0+cu132（CUDA 13.2 构建）、Transformers 5.24.1。
- 本地模型为 `models/Qwen/Qwen3-0.6B`，使用 BF16、连续布局 `NaiveKVCache` 和 PyTorch SDPA。
- 复用同一个 `LLM` 实例，逐次发送单条请求，并发数为 1。prompt 与阶段 1 对齐测试相同，为 `PagedAttention 的核心思想是什么？`，关闭 chat template 后共 8 个输入 token。采用 greedy 生成，每次实际输出 32 个 token，所有请求的 token ID 序列一致。
- 模型加载后先预热 5 次，再统计 30 次。同一进程的首次请求 prefill 为 635.43 ms，计入预热记录。预热后的统计用于后续同负载对比。

## 计时口径

- **Prefill 延迟**使用 `llm.last_stats.prefill_seconds`。计时从 prompt 前向调用前开始，到 GPU 同步完成为止。KV 分配和输入张量准备在计时起点前提交，若仍有排队的 GPU 工作，可能被末尾同步一并计入。采样首个 token 发生在该区间之后。
- **Decode 吞吐**使用 `llm.last_stats.decode_tokens_per_second`，即实际输出 token 数除以 decode 循环耗时。这个区间包含 greedy 取样、逐 token 前向及末尾 GPU 同步。当前实现也会将最后一个输出 token 回灌并执行一次前向。
- 模型加载、文本编码和输出文本解码在上述计时区间之外。多请求调度的吞吐需在独立的并发负载下测量。

[生成与统计实现](../../src/infercraft/llm.py) · [阶段 1 对齐测试](../../tests/parity/test_parity_qwen3.py)

## 复现命令

在仓库根目录执行，确保本地权重可用且 CUDA 可见。

```bash
.venv/bin/python - <<'PY'
from statistics import median, quantiles

import torch
from infercraft.engine.protocol import SamplingParams
from infercraft.llm import LLM

prompt = "PagedAttention 的核心思想是什么？"
warmups, samples = 5, 30
llm = LLM("models/Qwen/Qwen3-0.6B", device="cuda", dtype=torch.bfloat16)
params = SamplingParams(temperature=0.0, max_tokens=32)

prefill_ms, decode_s, decode_tps = [], [], []
expected_tokens = None
for i in range(warmups + samples):
    output = llm.generate([prompt], params, use_chat_template=False)[0].outputs[0]
    stats = llm.last_stats
    assert stats.prompt_tokens == 8 and len(output.token_ids) == stats.output_tokens == 32
    if expected_tokens is None:
        expected_tokens = output.token_ids
    assert output.token_ids == expected_tokens
    if i >= warmups:
        prefill_ms.append(stats.prefill_seconds * 1000)
        decode_s.append(stats.decode_seconds)
        decode_tps.append(stats.decode_tokens_per_second)
    phase = "warmup" if i < warmups else "sample"
    index = i + 1 if i < warmups else i - warmups + 1
    print(
        f"{phase} {index:02d}: {stats.prefill_seconds * 1000:.4f} ms, "
        f"{stats.decode_tokens_per_second:.4f} tok/s",
        flush=True,
    )

for label, values in [("prefill (ms)", prefill_ms), ("decode (tok/s)", decode_tps)]:
    cuts = quantiles(values, n=20, method="inclusive")
    print(
        f"{label}: P50={median(values):.4f}, P05={cuts[0]:.4f}, P95={cuts[-1]:.4f}, "
        f"min={min(values):.4f}, max={max(values):.4f}"
    )
print(f"aggregate decode={32 * samples / sum(decode_s):.4f} tok/s")
PY
```
