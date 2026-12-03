# 架构说明

## 1. 目标与边界

**目标**：用尽可能缩小但结构正确的代码，解释现代 LLM 推理引擎为什么长这样。

**非目标**：模型覆盖面（只要 Qwen3 家族三条代表线）、量化 kernel 的极致性能、
生产级容灾。这些是 vLLM 的战场，不是学习项目的战场。

判断标准只有一条：**每个模块的存在，都能对应到一个具体机制**（连续批、分页、
前缀共享、MoE 路由、张量并行、KV 迁移）。对不上机制的抽象一律不加。

## 2. 分层

```
┌───────────────────────────────────────────────────────────────┐
│ 接入层   cli.py / serving/api_server.py                        │
│          文本 ⇄ token，HTTP/SSE，请求生命周期                    │
├───────────────────────────────────────────────────────────────┤
│ 引擎层   engine/scheduler.py   每轮决定「这次算哪些请求的哪些 token」│
│          engine/model_runner.py 组张量 → 前向 → 采样 → 回填        │
│          engine/graph.py       CUDA Graph / ACL Graph 捕获回放     │
├───────────────────────────────────────────────────────────────┤
│ 状态层   engine/sequence.py    请求状态机（waiting/running/结束）   │
│          kv_cache/*            KV 的分配、复用、共享、淘汰          │
├───────────────────────────────────────────────────────────────┤
│ 模型层   models/*              权重命名映射 + 前向组装              │
│          layers/*              RMSNorm / RoPE / SwiGLU / MoE       │
├───────────────────────────────────────────────────────────────┤
│ 执行层   attention/*           注意力实现（SDPA / Triton / NPU）    │
│          device.py             设备与流的唯一入口                   │
│          parallel/*, kv_transfer/*  跨卡、跨机的数据搬运            │
└───────────────────────────────────────────────────────────────┘
```

依赖方向严格向上：执行层不知道模型是谁，模型层不知道调度策略，
调度器只碰 `Sequence` 与块池，接入层只碰 `RequestOutput`。

## 3. 一次请求的数据流

以阶段 3 之后（连续批 + 分页 + 前缀缓存）为准：

```
① 接入      prompt 文本 ──tokenize──▶ [121, 88, 7, ...]
                                    │
② 排队      Scheduler.waiting  ──▶ Sequence(waiting, prompt_ids)
                                    │
③ 调度      每轮 schedule():
               · 先给 waiting 请求分配块（可命中前缀缓存）
               · 再给 running 请求追加 1 块（decode 需要新槽位）
               · 显存不够 → preempt（回退到 waiting）或拒绝
               · 产出 Batch{seqs, token_budget}
                                    │
④ 组张量     ModelRunner 把 N 个请求拼成一个扁平 batch：
               input_ids  = 各请求「尚未计算」的 token 首尾相接
               positions  = 各自的绝对位置
               slot_mapping = 每个 query token 要写入的物理槽位
               block_tables = 每个请求的页表
                                    │
⑤ 前向      embed → 28×(RMSNorm → Attention(读写KV) → RMSNorm → SwiGLU) → norm
                                    │
⑥ 采样      logits[batch, vocab] ──▶ 每个请求 1 个新 token
                                    │
⑦ 回填      append_token → 检查 eos/max_tokens → finish 或继续
            释放已完成请求的块（ref_cnt--，可能转入 cached）
                                    │
⑧ 输出      RequestOutput（流式则只发增量文本）
```

关键点：**调度（CPU）与前向（GPU）解耦**。阶段 3 的 overlap 就是把 ③ 放到另一条
线程/流里，与上一轮 ⑤ 重叠——这也是 overloading 手段里性价比最高的一个。

## 4. 关键数据结构

| 结构 | 位置 | 语义 |
|---|---|---|
| `Sequence` | engine/sequence.py | 一个请求的全部状态；`num_computed_tokens` 是“已进 KV 的长度” |
| `BlockTable` | kv_cache/block.py | 逻辑位置 → 物理块号；槽位 = `block_id * block_size + offset` |
| `BlockPool` | kv_cache/block_pool.py | 块的所有权：free / active / cached 三态与引用计数 |
| `AttentionMetadata` | attention/base.py | 一次 forward 的批级元信息（长度、页表、槽位） |
| `Batch` | engine/scheduler.py | 调度产物：本轮到哪些请求、各算多少 token |
| `KVCachePool` | attention/base.py | KV 存储接口；分页池与线性状态池共同实现 |

### `num_computed_tokens` 与 `total_tokens`

这两个数之间的差，就是本轮要送进模型的 query 长度。chunked prefill（阶段 3）
只推进一部分；抢占（preempt）把它清零并丢弃输出 token，让请求重新排队。
**写调度器时 90% 的 bug 出在这里。**

## 5. 必须维持的不变量

1. `free + active + cached == num_blocks`（块池守恒）。
2. 一个块写入后内容不再改变；共享只靠“内容相同 + 引用计数”。
3. `slot_mapping` 的长度 == 本轮 query token 总数 == `input_ids` 的长度。
4. `positions` 是**绝对位置**，与请求在批内的位置无关（RoPE 依赖它）。
5. 每个请求的页表长度 × block_size ≥ 该请求 `total_tokens`。
6. 已完成请求的块必须在本轮结束前释放，否则下一轮分配会失败。
7. `block_size` 一旦确定，KV 池、页表、kernel 三处必须一致（默认 16）。

## 6. 五个“接缝”（只在这里做抽象）

| 接缝 | 接口 | 为什么在这里 | 阶段 |
|---|---|---|---|
| 设备 | `device.py: Device` | CUDA / 昇腾 / CPU 的差异被压成同步、显存、流、图 | 1 / 8 |
| 注意力 | `attention/base.py: AttentionBackend` | SDPA、Triton、NPU 融合算子可互换 | 1 / 2 / 8 |
| KV 存储 | `attention/base.py: KVCachePool` | 分页池、线性注意力状态池并存 | 1 / 5 |
| 通信 | `parallel/comm.py` | NCCL ↔ HCCL；单卡时是 no-op | 7 |
| KV 传输 | `kv_transfer/base.py: KVConnector` | 本机 no-op ↔ Mooncake | 9 |

其余地方（模型、层、采样、CLI）不做抽象：它们的变化频率低，抽象只会增加阅读成本。

## 7. 与 vLLM / SGLang 的对应关系

| InferCraft | vLLM V1 | mini-sglang |
|---|---|---|
| `engine/scheduler.py` | `Scheduler` + `KVCacheManager` | `scheduler/{prefill,decode}.py` |
| `engine/model_runner.py` | `GPUModelRunner` | `engine/engine.py` |
| `kv_cache/block_pool.py` | `BlockPool` | `kvcache/radix_cache.py` |
| `attention/paged_triton.py` | `attention/backends/flash_attn.py` | `attention/fa.py` |
| `engine/graph.py` | `CUDAGraphRunner` | `engine/graph.py` |
| `serving/api_server.py` | `entrypoints/openai` | `server/api_server.py` |
| `kv_transfer/` | `KVConnector` (v1) | 无 |

差异点：vLLM 把“谁执行”又拆了一层 `Executor/Worker`，为多机预留；本项目在阶段 7 才
引入同样的拆分，此前保持单进程，减少调试难度。

## 8. 代码总量预期

| 阶段 | 累计新增代码 | 说明 |
|---|---|---|
| 1 | ~800 行 | 已有（可替换） |
| 2 | +600 | 调度、分页池、Triton 注意力 |
| 3 | +500 | 前缀缓存、chunked prefill、图捕获 |
| 4 | +400 | HTTP/SSE、异步引擎 |
| 5 | +700 | 线性注意力、mRoPE、混合 KV |
| 6 | +900 | GGUF、MoE、专家 offload |
| 7 | +500 | TP/EP |
| 8 | +400 | NPU 派发 |
| 9 | +400 | Mooncake Connector（含一个假 master） |

总量约 5k 行，是同功能 vLLM 的一个数量级以下——这是刻意设计的可读性预算。
