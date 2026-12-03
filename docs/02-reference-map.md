# 参考项目对照：抄什么，不抄什么

四个项目覆盖了不同的教学维度。**不要通读**，按阶段取用对应文件。

## nano-vllm（最小闭环，约 1k 行）

- **定位**：把 vLLM 的核心机制压缩到能一口气读完的规模。
- **抄**：
  - `engine/block_manager.py`：块分配、哈希前缀、驱逐的最短写法
  - `engine/scheduler.py`：running / waiting 两队列与抢占
  - `layers/attention.py`：Triton 分页注意力（decode + prefill 两个 kernel）
  - `engine/model_runner.py`：扁平 batch 的组装方式
- **不抄**：单文件塞满所有逻辑；错误处理几乎为零；没有混合模型与 MoE。
- **对应阶段**：2、3。

## mini-sglang（工程化，关注进程边界与 overlap）

- **定位**：接近生产结构的教学引擎，三进程 + ZMQ + overlap scheduling。
- **抄**：
  - `scheduler/`：prefill / decode 分管理器、`TableManager`（页表复用）、
    `CacheManager`（radix 缓存与持有关系）
  - `message/`：Tokenizer / Scheduler / Detokenizer 三进程的消息协议
  - `engine/graph.py`：CUDA Graph 的捕获与静态缓冲
  - `kvcache/radix_cache.py`：前缀树而非哈希链（能表达“共享前缀只是树的一条路径”）
  - `kernel/triton/fused_moe.py`：分组 GEMM 的写法
- **不抄**：为性能引入的复杂性（如自定义 pynccl）；先跑通再加。
- **对应阶段**：2、3、4、6。

## MinivLLM（nano-vllm 的扩展与评测）

- **定位**：在 nano-vllm 上补了 benchmark 与更多模型，适合学“怎么量”。
- **抄**：
  - `benchmark_prefilling.py` / `benchmark_decoding.py`：把两个阶段分开测的原因
  - `benchmark_tps.py`：吞吐测量的口径（含 warmup、固定输出长度）
- **不抄**：与 nano-vllm 重复的部分不必再看第二遍。
- **对应阶段**：每个阶段的验收环节。

## KuiperLLama（CUDA C++ 逐算子）

- **定位**：不用 PyTorch，从 allocator、tensor 到每个算子手写，回答“kernel 里到底发生了什么”。
- **抄**：
  - `kuiper/source/op/`：`rmsnorm`、`rope`、`swiglu`、`matmul`、`mha` 的 CUDA 实现
  - `kuiper/source/tensor/` + `base/alloc_cu.cpp`：设备内存分配与张量视图
  - `tools/export_*.py`：HF 权重 → 自定义二进制格式的转换（理解权重布局）
  - `demo/chat_qwen.cpp`：流式输出的最简实现
- **不抄**：C++ 的 `shared_ptr<BaseBuffer>` 所有权体系；没有 batching 与调度。
- **对应阶段**：1（理解公式）、3（融合算子为什么快）、6（量化解包）。

## 与本项目的模块映射

| 本项目 | nano-vllm | mini-sglang | KuiperLLama |
|---|---|---|---|
| `engine/scheduler.py` | `engine/scheduler.py` | `scheduler/*` | 无 |
| `kv_cache/*` | `engine/block_manager.py` | `kvcache/*` | `source/base/alloc_cu.cpp` |
| `attention/paged_triton.py` | `layers/attention.py` | `attention/fa.py` + `kernel/*` | `source/op/mha.cu` |
| `engine/model_runner.py` | `engine/model_runner.py` | `engine/engine.py` | `source/model/*.cpp` |
| `engine/graph.py` | 无 | `engine/graph.py` | 无 |
| `layers/moe.py` | 无 | `layers/moe.py` + `kernel/moe_impl.py` | 无 |
| `kv_transfer/*` | 无 | 无 | 无 |
| `serving/api_server.py` | 无 | `server/api_server.py` | 无 |

## 论文与文档清单（按阶段读）

| 阶段 | 材料 |
|---|---|
| 1 | Qwen3 技术报告（架构与 qk-norm 动机）；RoPE 原论文 |
| 2 | *PagedAttention / vLLM*；*Orca*（continuous batching 的提出） |
| 3 | *SARATHI*（chunked prefill）；*SGLang / RadixAttention*；FlashAttention-2 |
| 4 | vLLM 的 OpenAI 兼容协议文档 |
| 5 | Qwen3-Next 技术报告（Gated DeltaNet）；mRoPE；*Gated Linear Attention* 综述 |
| 6 | *DeepSeek-V3*（MoE 与 EP）；llama.cpp 的 GGUF 规范；KTransformers 设计文档 |
| 7 | *Megatron-LM*（张量并行）；NCCL 文档 |
| 8 | torch_npu / CANN 算子文档（只看接口与约束） |
| 9 | *Mooncake*（KVCache-centric 分离架构）；vLLM `KVConnector`；LMCache |

## 阅读方法

1. 先读本项目对应阶段的文档章节，带着问题去读参考实现；
2. 只读“能回答该阶段关键设计问题”的文件，其余跳过；
3. 读完后**关掉参考实现**，凭记忆写一版，再对照差异——差异处就是理解缺口；
4. 把差异写进 [04-stage-log.md](04-stage-log.md)。
