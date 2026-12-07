# 学习日志

每完成一个阶段追加一条。写清楚三件事：**改了什么、数字怎么变、坑在哪**。
数字比结论重要，坑比数字重要。

## 模板

```markdown
## 阶段 N：<一句话标题>（YYYY-MM-DD）

**改了什么**
- 

**数字**
| 指标 | 上一阶段 | 本阶段 | 变化 |
|---|---|---|---|
| TTFT（2k prompt） | | | |
| decode tok/s（batch=1） | | | |
| 吞吐（batch=32） | | | |
| 峰值显存 | | | |

**踩的坑**
- 

**还没解决的**
- 

**下一次的入口**
- 
```

---

## 阶段 0：脚手架（2026-11-23）

**改了什么**
- 建立 `src/infercraft/` 骨架：配置、设备、KV 块池、状态机、采样、参考注意力。
- 文档：架构、路线、参考项目对照、硬件现实。

**数字**
| 指标 | 值 |
|---|---|
| 单测 | `python -m unittest discover -s tests` → 55 项通过，2 项跳过（需要 GPU 的对齐测试） |
| 端到端 | Qwen3-0.6B greedy 24 token：prefill 402 ms，decode 59.4 tok/s（未优化基线） |
| 模型结构解析 | 0.6B / 0.8B / 35B-A3B 三份配置均能解析 |

**踩的坑**
- 本地 venv 的 `infercraft.pth` 指向旧路径（`/home/renli/llama/...`），
  换目录后需 `uv pip install -e .` 重装。
- `pyproject.toml` 里 `readme = "README.md"`，文件缺失会直接导致构建失败。

**还没解决的**
- 阶段 2 起的所有模块只有接口，没有实现。

**下一次的入口**
- 阶段 1：用 `RUN_SLOW=1 python -m unittest tests.test_parity_hf` 对齐 HF。

## 阶段 2：分页前向与精度分层验收（2026-12-07，性能验收待完成）

**改了什么**
- 将分页元数据和 attention 后端贯穿 Qwen3 各层，按每个请求的末尾位置返回 logits。
- 修复块状态、调度扩容、终止生命周期、采样接口及 EngineConfig dtype 覆盖等错误。
- prefill 使用准确舍入的倒数再相乘，修正一个 BF16 中点舍入问题。
- 按用户确定的口径，FP32 与 HF 严格比较 32 个 greedy token；BF16 在相同前缀下检查
  显式数值预算和候选明显分离时的排序，并记录近似并列的变化。

**数字**
- 完整测试：`RUN_SLOW=1 .venv/bin/python -m unittest discover -s tests -v`，77 项通过，
  无跳过，耗时 21.665 秒。FP32 prefill 最大绝对误差阈值从 2e-2 收紧为 2e-4。
- BF16 三个场景共验证 186 个明显分离的候选，排序全部一致；记录 7 次近似并列区域的
  argmax 变化。最大相对 L2 误差约 0.03004，最大 KL 约 0.005984。
- BF16 抢占场景实际发生 2 次抢占，完成后所有物理块归还。

**踩的坑**
- 原版 HF 自身在 BF16 下 batch=1 与 batch=3 也会从首 token 起不同，prefill logits
  最大差值为 0.255859375；不能将跨批大小的位级复现直接等同于分页逻辑正确性。
- 除法舍入、GEMM 内核选择、softmax 分块和概率量化顺序都会影响 BF16 结果。
- 相同 Q/K/V 的首个 decode 对照中，Triton 的 FP32 累加更接近 FP64 数学值，但并不
  逐位复现所选 BF16 SDPA 内核。更高算术精度不能保证重现某个低精度内核的输出。

**还没解决的**
- BF16 跨 batch 逐 token 完全一致仍未实现，现作为独立可复现性指标保留诊断。
- 32 并发吞吐达到阶段 1 的 4 倍尚未实测；吞吐脚本及 LLM/CLI 的连续批接入仍需补充。

**下一次的入口**
- 诊断脚本：`benchmarks/diagnose_stage2.py`；原始结果与验收预算：
  `benchmarks/results/stage2-diagnostics.json`。
- 接通对外连续批入口并建立 BF16 吞吐基线，避免将 FP32 正确性路径作为性能基准。
