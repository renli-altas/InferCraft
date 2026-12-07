# 实践路线：9 个阶段

依赖关系：

```
阶段1 ──▶ 阶段2 ──▶ 阶段3 ──▶ 阶段4
            │           │
            │           └────▶ 阶段5 ──▶ 阶段6
            │                              │
            └──────────▶ 阶段7 ◀───────────┘
                            │
                            ├──▶ 阶段8（昇腾，可与 7 并行准备环境）
                            └──▶ 阶段9（Mooncake，依赖 7）
```

每个阶段都按同一格式给出：**目标 → 你要写的文件 → 关键设计问题 → 验收标准 → 坑**。
验收标准全部可执行；`tests/` 里已有同名骨架，先让新用例失败，再让它通过。

---

## 阶段 0：脚手架与正确性基线（已提供，可直接替换）

**已提供**：配置解析、块/块表/块池、采样、序列状态机、RMSNorm/RoPE/SDPA 参考实现、
Qwen3 dense 模型、CLI、单测。这些不是“终稿”，而是**可运行的参照物**——学习者可以按
自己的想法重写，只要 `tests/` 仍然通过。

**这一阶段真正的任务**：把 [docs/00-architecture.md](00-architecture.md) 的 7 条不变量
读明白，并确认自己能手算下面三个数：

1. Qwen3-0.6B 单层每 token 的 KV 字节数；
2. `block_size=16` 时，一个 1000 token 的请求需要几个块；
3. `slot_mapping` 第 0 个元素是什么。

---

## 阶段 1：单请求跑通，并与 HF 对齐

**目标**：证明“我写的模型数学上是对的”，这是后面所有性能工作的地基。

**你要写的文件**
- `models/qwen3.py`：可参考现有实现重写（建议先删掉再默写一遍）
- `tests/test_qwen3_hf_ref.py`：与 `transformers` 的 `Qwen3ForCausalLM` 对齐 logits

**关键设计问题**
- 为什么 Qwen3 要 qk-norm？去掉后长上下文 logits 会怎样？
- `lm_head` 与 `embed_tokens` 是否共享权重（`tie_word_embeddings`）？
- GQA 在 decode 时 q 有 16 头、kv 只有 8 头，重复展开发生在哪一步？

**验收标准**
```bash
RUN_SLOW=1 python -m unittest tests.test_qwen3_hf_ref -v
# 1) 同一 prompt，greedy 生成 32 token，与 HF 逐 token 一致
# 2) prefill 最后一位 logits，max|Δ| < 2e-2（bf16 容差）
# 3) 记录基线：prefill 延迟、decode tok/s，写入 benchmarks/results/stage1.md
```

**参考**：`KuiperLLama/kuiper/source/op/`（每个算子的 CUDA 实现，用来看清公式）、
`nano-vllm/nanovllm/models/qwen3.py`。

**坑**
- RoPE 是 HF 约定（后半段取负），不是 interleaved 版本；
- q_norm/k_norm 作用在 `head_dim` 上，不是 `hidden_size`；
- bf16 下 SDPA 与 HF 的 fused attention 有 1e-2 量级差异，别用 1e-5 卡自己。

---

## 阶段 2：分页 KV + 连续批（本项目的核心）

**目标**：从“一次一个请求”跨到“动态进出的批”，吞吐至少翻 4 倍。

**你要写的文件**
- `attention/paged_triton.py`：按 `slot_mapping` 写、按 `block_tables` 读
- `kv_cache/paged_pool.py`：真正的 `[num_blocks, block_size, kv_heads, head_dim]` 张量
- `engine/scheduler.py`：`Batch` 定义 + 每轮调度
- `engine/model_runner.py`：把 N 个 `Sequence` 拼成扁平张量
- `tests/test_scheduler.py`、`tests/test_paged_attention.py`

**关键设计问题**
1. 调度器每轮先看 running 还是先看 waiting？为什么 vLLM 先排 running？
2. 新请求的 prompt 一次算完，还是拆块？两者对显存的瞬时占用差多少？
3. 显存不足时，抢占“最晚加入”的请求还是“最长”的请求？抢占后要丢弃什么？
4. prefill 和 decode 混在一个 batch 里，因果掩码怎么构造？（提示：decoder 的 q 长度=1，
   它只能看历史，不能看同批其它 token）

**验收标准**
```bash
.venv/bin/python -m unittest tests.test_paged_attention -v
RUN_SLOW=1 .venv/bin/python -m unittest tests.parity.test_parity_stage2 -v
RUN_SLOW=1 .venv/bin/python -m unittest tests.parity.test_stability_stage2_bf16 -v
# 吞吐脚本尚需补充；性能验收继续使用 BF16：
# python benchmarks/bench_throughput.py --num-seqs 32
# 1) FP32 与 HF greedy 32 token 逐 token 一致，prefill max|Δlogits| < 2e-4
# 2) 32 并发下总吞吐 ≥ 4 × 阶段 1 单请求吞吐
# 3) 结束后 block_pool.status(): free == total，active == cached == 0
# 4) 抢占路径：把 num_gpu_blocks 调到很小，程序不崩、不重复输出
```

**数值验收口径（2026-12-07 更新）**

- **FP32 正确性**：禁用 TF32，直接与同精度 HF 对照；覆盖单请求、变长批、动态加入和
  强制抢占，严格比较全部 32 个 greedy token。FP32 模型和 KV 均使用 FP32。
- **BF16 稳定性**：使用相同 batch 和相同输入前缀，对照独立分页 KV 上的 SDPA；每步
  使用参考 token 推进两条路径。检查有限值、按参考 logits 最大幅值归一化的最大误差、
  相对 L2 误差与 KL(reference || candidate)，并检查候选明显分离时的 argmax。
- BF16 的 `eps = 0.0078125`。归一化最大误差、相对 L2 的预算均为 `4*eps`；KL 预算为
  `eps` nats。参考 top1/top2 间隔大于 `4*eps*max(1, |top1|, |top2|)` 时要求排序一致；
  其余情况记录为近似并列。每个稳定性场景必须实际覆盖明显分离的候选，不能全部跳过。
- 这些是显式验收预算，并非任意深层网络的舍入误差定理。检查器还包含负向测试，确保串请求、
  NaN 与明显分离候选的排序翻转会失败。

本机原版 HF 在 BF16 下，batch=1 与 batch=3 的同一 prompt 也会生成不同 token；因此，
BF16 跨批大小逐 token 一致单独作为可复现性研究指标，不再作为分页逻辑正确性的必要条件。
诊断可运行 `.venv/bin/python benchmarks/diagnose_stage2.py hf-control`，原始证据见
[stage2-diagnostics.json](../benchmarks/results/stage2-diagnostics.json)。

**参考**：`nano-vllm/nanovllm/engine/{scheduler,block_manager}.py`（最短实现）、
`mini-sglang/python/minisgl/scheduler/{prefill,decode}.py`（工程化版本）、
论文 *Efficient Memory Management for LLM Serving with PagedAttention*。

**坑**
- `slot_mapping` 漏写/重写会造成“看起来正常但答非所问”，用 kernel 单测兜底；
- 页表 padding 到 0 号块时，mask 必须屏蔽，否则会读到别人的数据（安全隐患）；
- decode 阶段 batch 内长度不同，`is_causal` 不能直接用，必须构造位置掩码。

---

## 阶段 3：性能工程（让同一套逻辑快 2～3 倍）

**目标**：理解“吞吐不是靠换 kernel，而是靠减少无效工作与主机开销”。

**你要写的文件**
- `kv_cache/prefix.py`：块哈希链（`hash(父哈希, 本块 token)`）与命中/共享
- `engine/scheduler.py` 增加 chunked prefill（`max_num_batched_tokens` 预算）
- `engine/graph.py`：CUDA Graph 捕获（decode 的固定形状）+ padding 策略
- `layers/linear.py`：融合 QKV、融合 SwiGLU；`layers/norm.py` 融合 residual-add

**关键设计问题**
1. 前缀命中的粒度为什么是“块”而不是“token”？块内部分命中怎么办？
2. CUDA Graph 对 decode 有效、对 prefill 无效，为什么？解码 batch 变长怎么处理？
3. chunked prefill 与连续批是同一件事吗？（不是：前者切“算多少”，后者切“算谁”）
4. 什么时候该上 torch.compile，什么时候必须手写融合？（小模型更依赖减少启动开销）

**验收标准**
```bash
python benchmarks/bench_prefix.py     # 相同前缀的 N 个请求，TTFT 下降 ≥ 40%
python benchmarks/bench_decode.py     # 固定 batch=32，decode tok/s 提升 ≥ 1.5×
# 1) 命中前缀时，块池 cached 数量符合预期
# 2) 开启/关闭 CUDA Graph，输出逐 token 一致
# 3) 峰值显存不超过 stage2 的 110%
```

**参考**：`mini-sglang/.../kvcache/radix_cache.py`、`engine/graph.py`；
论文 *SGLang: Efficient Execution of Structured Language Model Programs*（RadixAttention）、
*SARATHI*（chunked prefill 的动机：decode 与 prefill 的算力/带宽特性差异）。

**坑**
- CUDA Graph 要求输入张量地址固定 → 需要静态缓冲区 + 拷贝，别直接图省事；
- 前缀缓存 + 抢占同时存在时，最容易出现“块被回收后又命中”的悬空引用；
- 融合算子先保证数值一致，再谈性能。

---

## 阶段 4：服务化（OpenAI 兼容 + 流式）

**目标**：把引擎变成别人能用的服务，理解“前端/核心分离”为什么必要。

**你要写的文件**
- `serving/api_server.py`：`/v1/completions`、`/v1/chat/completions`（SSE 流式）
- `engine/engine_core.py`：请求队列 + 后台调度循环（可以先用线程）
- `serving/metrics.py`：TTFT、TPOT、队列深度、块利用率

**关键设计问题**
1. 前端进程与推理进程为什么要分开？（GIL、CUDA 上下文、崩溃隔离）
2. 一个请求被取消时，块如何安全回收？正在跑的 batch 怎么办？
3. 流式输出为什么必须“按 token 边界”切，而不是按字节？
4. 采样参数不合法时，应该在接入层拒绝还是引擎层拒绝？

**验收标准**
```bash
python -m infercraft.cli serve --model models/Qwen/Qwen3-0.6B --port 8000
curl -N localhost:8000/v1/chat/completions -d '{...stream:true...}'   # 首 token < 300ms
# 1) 与 OpenAI SDK 兼容（openai>=1.x 直接可用）
# 2) 并发 16 路流式，无乱序、无串话
# 3) 取消请求后 3 秒内块池归零
```

**参考**：`mini-sglang/python/minisgl/server/`、`message/`（ZMQ 三进程模型）；
vLLM 的 `entrypoints/openai`（只看协议，不看实现）。

---

## 阶段 5：Qwen3.5-0.8B（混合线性注意力）

**目标**：第一次跳出“Transformer = 全注意力”的假设。0.8B 的配置里 **24 层只有 6 层
是全注意力**，其余是线性注意力（GatedDeltaNet 风格），并且用了 mRoPE。

**模型事实**（来自本地 `config.json`）
- 全注意力层：3/7/11/15/19/23；`head_dim=256`，8 q / 2 kv 头
- 线性注意力层：18 层；conv kernel 4；key/value head 16；head_dim 128
- `partial_rotary_factor=0.25`（只旋转 64 维）；`mrope_section=[11,11,10]`
- `attn_output_gate=true`（q 侧多一路门控）；带 1 层 MTP

**你要写的文件**
- `models/qwen3_5.py`：逐层按 `layer_types` 分支
- `layers/rotary.py`：mRoPE（时间/高/宽三轴，按 section 切分旋转频率）
- `layers/linear_attn.py`：因果卷积 + 门控 delta 规则（建议先写朴素循环版）
- `kv_cache/hybrid_pool.py`：**关键设计**——线性层的状态（conv state + recurrent state）
  不是“按 token 增长”的，而是“按序列”的定长状态，不能走分页

**关键设计问题**
1. 混合模型的 KV 预算怎么算？只有全注意力层吃 token 线性增长的 KV；
2. 线性状态每个请求约 18 MB（fp32），并发 64 就是 1.1 GB——放显存还是放主机？
3. 状态缓存的寻址用 `seq_id → slot`，与块池如何统一生命周期？
4. 部分旋转 + 三轴位置：文本请求里三轴取值相同，退化为一维 RoPE，怎么验证？

**验收标准**
```bash
# 1) 与 transformers 的 Qwen3_5 逐层对齐（先对齐 4 层，再全量）
# 2) greedy 32 token 一致；长上下文 32k 时显存占用不随并发线性爆炸（状态是定长的）
# 3) 关掉 MTP 也能生成；MTP 留作阶段 10 的投机解码素材
```

**参考**：`mini-sglang/python/minisgl/models/qwen3.py`（对照全注意力写法）、
Qwen3-Next 技术报告（Gated DeltaNet 的递推形式）、vLLM 的 hybrid allocator 设计。

**坑**
- 线性注意力是**顺序依赖**的递推，prefill 不能像全注意力那样一次性并行算完；
  先把朴素循环跑对，再考虑分块扫描（chunked scan）；
- mRoPE 的 section 切分顺序错一位，短 prompt 看不出来，长 prompt 全崩；
- 权重名是 `model.language_model.layers.*`，视觉塔与 MTP 权重需要显式跳过。

---

## 阶段 6：Qwen3.6-35B-A3B（MoE + GGUF + 16GB 显存约束）

**目标**：在 16GB 卡上跑 35B 总参 / 3B 激活的模型。这一阶段没有“标准答案”，
是硬件约束驱动的系统设计。

**模型事实**（来自本地 GGUF 元数据）
- 40 层、`hidden=2048`、16 q / 2 kv 头、`head_dim=256`、`full_attention_interval=4`
- 256 个专家，每 token 选 8 个；专家 FFN 宽 512；共享专家宽 512
- 文件：`Q3_K_S`，15 GB，733 个张量

**显存账（先算再写）**
- 激活部分（注意力 + 共享专家 + router + embedding）约 1.5–2.5B 参数，
  bf16 约 3–5 GB，可常驻；
- 专家部分约 32B 参数，Q3 约 15 GB，**放不进 16GB 卡**；
- 每 token 需读 40 层 × 8 专家 × ~3.1M 参数 ≈ 1B 参数 ≈ 0.5 GB 量化权重；
  以 PCIe 有效带宽 15–20 GB/s 计，理论下限 ~25–35 ms/token。

**你要写的文件**
- `models/gguf.py`：解析 GGUF（复用仓库里已有的元数据解析思路），按张量反量化
- `layers/moe.py`：router → top-k → 分组 GEMM（或按专家循环）→ 加权合并
- `layers/expert_offload.py`：主机 pin 内存 + 双缓冲预取 + LRU 专家缓存
- `models/qwen3_6_moe.py`

**关键设计问题**
1. top-8 的 8 个专家如何分组？按专家循环 vs 按 token 循环，哪种更适合小 batch？
2. 预取下一层的专家需要知道“下一层会选谁”——能否用上一层路由结果近似？
3. 专家缓存淘汰策略：LRU 还是按层固定槽位？显存里放几层？
4. 共享专家为什么必须常驻？（每 token 必用，offload 等于白白搬运）

**验收标准**
```bash
python main.py info --model models/Qwen/Qwen3.6-35B-A3B-UD-Q3_K_S.gguf
# 1) 在 16GB 卡上成功生成（哪怕 5 tok/s），峰值显存 ≤ 15.2GB
# 2) 输出与 llama.cpp 同一 GGUF 的结果抽样一致（贪心前 16 token）
# 3) 报告：专家命中率、每步主机→设备字节数、decode tok/s
```

**参考**：llama.cpp 的 `gguf` 解析与 `-n-cpu-moe`；KTransformers 的专家 offload 设计；
DeepSeek-V3 的 EP 分组 GEMM；`KuiperLLama` 的量化类型实现（Q3_K 的 scale/min 布局）。

**坑**
- Q3_K_S 是“超块 + 子块”两层 scale，反量化写错不会报错，只会输出乱码；
- 专家 offload 若用同步拷贝，性能会掉到 1 tok/s 以下，必须双缓冲；
- MoE 的 router 必须用 float32 计算 softmax/top-k，bf16 会改变选中的专家。

---

## 阶段 7：多卡（TP / EP）

**目标**：把单机代码切成 N 份，理解“什么可以切、切了要付什么通信代价”。

**你要写的文件**
- `parallel/state.py`：`rank / tp_rank / ep_rank` 的推导
- `parallel/comm.py`：`all_reduce`、`all_gather`（NCCL；昇腾换 HCCL）
- `layers/linear.py`：列并行 / 行并行的切分与权重加载切片
- `models/*`：把 `head` 维与专家维接上并行

**关键设计问题**
1. 为什么 QKV 用列并行、O 投影用行并行？中间激活要不要 all-reduce？
2. vocab 维切分后，lm_head 的 all_gather 怎么省掉？（提示：只在需要 top-k 时通信）
3. MoE 的 EP 与 TP 差别：专家切分后，token 需要 all-to-all；
4. 单卡上能否验证 TP 的正确性？（可以：`tp_size=1` 与“模拟切分后拼回”对比）

**验收标准**
```bash
# 单卡可验证的部分先做：TP 切分/拼回的数值一致性
python -m unittest tests.test_parallel -v
# 双卡（本机没有第二块卡时，租用 2×A6000 或昇腾 910B 验证）
infercraft generate --tp 2 ...   # 与 tp=1 输出一致；吞吐 ≥ 1.7×
```

**参考**：vLLM `distributed/`、`linear.py` 的 `ColumnParallelLinear`；
Megatron-LM 的 TP 论文（列并行 → 行并行 的两段式）。

**坑**
- 权重切片要按“输出维优先”切，别切错轴；
- 通信是同步点，TP 越大 decode 越受通信延迟限制，2 卡收益最大；
- 别忘了 `tie_word_embeddings` 时 embedding 也参与切分。

---

## 阶段 8：昇腾后端

**目标**：证明阶段 0 的接缝设计成立——同一套模型代码换设备能跑。

**范围界定**：本项目**不编写 Ascend C / CANN 设备侧 kernel**（tiling、队列、流水这些
不在学习目标里）。昇腾路径全部通过 **torch_npu 与 CANN 已提供的融合算子**完成：
注意力用已发布的 paged attention 算子，GEMM/Norm/RoPE 用 torch_npu 的算子，
图模式用 ACL Graph。学习重点是“派发层与内存/流语义”，不是 kernel 编写。

**你要写的文件**
- `attention/npu_paged.py`：把 `AttentionMetadata` 翻译成融合算子需要的参数
- `device.py`：补 NPU 分支（显存查询、同步、图捕获上下文）
- `parallel/comm.py`：NCCL → HCCL 的切换
- `tests/test_npu_smoke.py`：最小冒烟 + 与 GPU 输出抽样对比

**关键设计问题**
1. 昇腾上 `torch.cuda.Stream` 的等价物是什么？调度与计算的 overlap 怎么写？
2. 分页注意力的参数约定（块大小、页表布局）与 CUDA 实现是否一致？不一致时在哪层适配？
3. 显存（HBM）分配器的行为差异：预分配、碎片、`empty_cache` 语义；
4. dtype 支持：bf16/fp16 的算子覆盖差异，哪些层需要回退到 fp32。

**验收标准**
```bash
# 在昇腾机器上（CANN + torch_npu 版本按厂商矩阵对齐）
infercraft info --device npu
infercraft generate --model ... --device npu --greedy
# 1) 0.6B 能跑通，输出与 GPU 抽样一致
# 2) 记录 prefill/decode 延迟，与同参数 GPU 结果并列
# 3) 端到端不出现 host 同步（用 profiler 确认）
```

**参考**：torch_npu 文档、CANN 算子文档、vLLM-Ascend 的适配层（看接口，不看实现细节）。

**坑**
- torch / torch_npu / CANN 三者版本强绑定，先对齐再写代码；
- 算子对“非连续张量”的支持更保守，必要时显式 `.contiguous()`；
- 图捕获对动态 shape 更敏感，decode 的 padding 策略要与 CUDA 路径分开调。

---

## 阶段 9：Mooncake —— PD 分离与 KV 传输

**目标**：把 prefill 与 decode 拆到两台机器，KV 通过高速链路传输。这是
“存量 KV 比算力更贵”的架构回答。

**你要写的文件**
- `kv_transfer/base.py`：`KVConnector` 接口（生产者/消费者、按层传输、完成通知）
- `kv_transfer/mooncake.py`：接 Mooncake TransferEngine（本机可先用 TCP 模式）
- `engine/scheduler.py`：prefill 完成后不生成，而是把 KV 交给消费者并释放显存
- `benchmarks/bench_pd.py`：TTFT 与吞吐对比

**关键设计问题**
1. 为什么按层传而不是整份 KV 传？（重叠：第 i 层传完，第 i+1 层还在算）
2. 消费者如何知道“某层到了”？完成队列还是轮询元数据？
3. PD 分离后，前缀缓存还成立吗？（跨节点共享 = 远程 KV 命中）
4. 传输失败/超时的回退策略：重算，还是报错？

**验收标准**
```bash
# 单机双进程先跑通（TCP），再上双机
python benchmarks/bench_pd.py --prefill-device cuda:0 --decode-device cuda:1
# 1) PD 模式输出与单机一致（greedy）
# 2) 长 prompt（4k）下 TTFT 与总吞吐对比单机报告
# 3) 传输字节数 ≈ KV 理论大小，误差 < 5%
```

**参考**：Mooncake 论文（KVCache-centric disaggregated architecture）、
vLLM 的 `KVConnector` 接口、LMCache 的开源实现。

**坑**
- 先做“同步传输”验证正确性，再做异步重叠；否则错误会被掩盖；
- 两端的 block_size / dtype / 层数必须严格一致，否则读到的是乱码；
- 释放时机：消费者确认写入后才能释放生产者块，否则数据被回收。

---

## 对标 vLLM 的差距清单（有意不做的）

| 能力 | 是否实现 | 理由 |
|---|---|---|
| 多模型架构覆盖 | 只做 3 条线 | 学习目标是有代表性的结构差异 |
| 自定义量化 kernel（GPTQ/AWQ/fp8） | 否 | 只做 GGUF 反量化，够理解原理 |
| 分布式调度器（多机多引擎） | 否 | 阶段 9 只做 PD 两节点 |
| 结构化输出 / 工具调用 | 否 | 与推理引擎核心机制无关 |
| LoRA / 多模态 | 否 | Qwen3.5 的视觉塔权重直接跳过 |
| 投机解码 | 可选（阶段 10） | 0.8B 带 MTP，是很好的练手素材 |
| prefill 的 CUDA Graph | 否 | decode 的图在阶段 3 必做；prefill 的 query 长度动态变化，图化要靠分桶 padding，收益远小于代价（见阶段 3 关键问题 2） |

## 建议节奏

| 周 | 内容 |
|---|---|
| 1 | 阶段 0–1：对齐 HF，建立基线数字 |
| 2–3 | 阶段 2：分页 + 连续批（最重要，别赶） |
| 4 | 阶段 3：前缀缓存 + chunked prefill + graph |
| 5 | 阶段 4：服务化 |
| 6–7 | 阶段 5：混合线性注意力 |
| 8–9 | 阶段 6：MoE + offload |
| 10 | 阶段 7：TP（需要第二块卡） |
| 11 | 阶段 8：昇腾 |
| 12 | 阶段 9：Mooncake |

每完成一阶段，在 [04-stage-log.md](04-stage-log.md) 写一条记录：改了什么、数字变化、
踩了什么坑。这份日志比代码更能证明你学会了。
