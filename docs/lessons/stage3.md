# 阶段 3 学习笔记 — 前缀缓存、分块 prefill 与 CUDA Graph

阶段 3 将阶段 2 的分页 KV 和连续批接入公开生成入口，并从三个位置减少推理开销。前缀缓存复用已算过的 KV，chunked prefill 控制每轮处理的量，CUDA Graph 和算子融合减少模型前向的 kernel 启动与中间张量开销。本篇记录当前实现的关键改动、修复的边界问题和回归测试。负载、采样口径与实测结果见 [阶段 3 性能报告](../../benchmarks/results/stage3.md)。

## 1. CUDA 默认走分页生成

`LLM.generate()` 将文本编码后交给新的 `generate_token_ids()`，由同一个 `Scheduler` 和 `ModelRunner` 推进这一批请求。返回结果按原输入顺序排列，完成原因来自序列状态。CUDA 默认启用分页、decode CUDA Graph 和融合算子，前缀缓存需显式启用。NPU 默认走朴素 KV，CUDA 也可通过 `backend="naive"` 选择这条对照路径。CLI 支持重复传入 `--prompt`，以及 `--prefix-caching`、`--enforce-eager`、`--disable-fused-ops` 和 `--max-num-batched-tokens`。[LLM 入口](../../src/infercraft/llm.py) · [CLI 参数](../../src/infercraft/cli.py)

这次接入也整理了停止和状态清理。生成预算按模型剩余上下文裁剪。默认将模型 EOS 和显式停止 ID 合并，`ignore_eos=True` 只排除自动加入的模型 EOS，显式停止 ID 仍生效。序列只结束一次，停止 token 从输出移除，也无需再回灌最后一个已采样 token。分页生成异常退出时释放未完成请求持有的块，生成锁保护同一个实例中的调度和 KV 状态。chat template 调用显式传 `return_dict=True`，从返回结果中取出 `input_ids`。[生成循环与模板编码](../../src/infercraft/llm.py) · [停止条件回归](../../tests/test_stage3.py) · [真实模型入口测试](../../tests/parity/test_parity_stage3.py)

## 2. 前缀缓存按完整块复用 KV

每个块的哈希同时包含父块哈希和本块 token ID。即使两个块的 token 完全相同，只要前面的上下文不同，哈希链就不同。查找从首块开始，在第一个缺失块处停止。调度器只在前向完成后发布已经写满的块，因此其他请求可以只读共享这些物理页。哈希链能从已发布块的哈希接续，新发布的块才需要重新计算哈希。[前缀缓存实现](../../src/infercraft/kv_cache/prefix.py)

请求命中后，调度器把复用页放进该请求的块表，并把 `num_computed_tokens` 设为命中长度。查找只对 `token_ids[:-1]` 建链，确保至少保留一个位置执行前向来取得 logits。以 16-token 页为例，33-token prompt 最多复用 32 个 token，剩下 1 个用于产生首个输出。若 prompt 恰好是 32 个 token，只能复用第一个 16-token 页，最后一页需要重新计算。尾部未填满的页也由请求独占，后续写入从未命中的位置开始。[前缀匹配测试](../../tests/test_prefix_cache.py)

前缀缓存和抢占同时工作时，修复了两个容量与所有权边界。

| 边界 | 处理方式 |
| --- | --- |
| 空闲页不足，但有可淘汰的缓存页 | 扩容检查使用 `free + cached`。分配用完空闲页后才按 LRU 淘汰缓存页。仍有请求引用的页保持 ACTIVE。 |
| 等待请求先命中前缀，随后发现剩余页不够 | 归还刚取得的共享引用，清空块表和计算进度，供下一轮重新查找。 |
| 请求结束或被抢占 | 逐页减少引用计数。最后一个引用释放后，有哈希的页进入 CACHED，其余页进入 FREE。抢占后保留已输出 token，重新调度时可以匹配前缀，再计算剩余历史。 |

淘汰测试还覆盖了两个容易误判的状态。父块淘汰后，即使子块仍在缓存中，匹配也会停在父块处。同一个哈希可能在一批冷请求中对应多份物理页，淘汰旧页时只删除指向该页的映射，以保留后来发布的页。对账时同时检查块表、引用计数和 `free + active + cached == total`，请求跑完后 `active` 应为 0。[块池实现](../../src/infercraft/kv_cache/block_pool.py) · [所有权与抢占回归](../../tests/test_stage3.py) · [淘汰回归](../../tests/test_prefix_cache.py)

## 3. 分块 prefill 用 token 预算限制每轮工作

连续批决定本轮推进哪些请求，chunked prefill 决定每个请求本轮计算多少 token。阶段 2 要求新请求的 prompt 能在一轮预算内处理完。现在调度器先推进 running 中只剩一个待计算 token 的请求，再用剩余预算推进其他 running 请求和等待队列。每条序列本轮的 `query_len` 取待算长度和剩余预算的较小值，保留进度供下一轮续算。请求入队仍检查整个 KV 历史能否放入物理块池。[调度实现](../../src/infercraft/engine/scheduler.py)

分块后最容易出错的是把中间 chunk 末尾当成 prompt 末尾。这里只有 `query_len == seq.num_pending_tokens` 才把该请求加入 `sample_indices`。例如 9-token prompt 在每轮预算为 3 时会分成三次前向，前两轮只写 KV，第三轮才采样首 token。Runner 以 `num_computed_tokens` 为起点构造本轮输入、绝对位置和 KV 槽位。真实模型回归将批预算降到 3 后，逐个比较三条不同长度请求的 32 个输出 token。[调度与采样回归](../../tests/test_stage3.py) · [输入元数据](../../src/infercraft/engine/model_runner.py) · [端到端对齐](../../tests/parity/test_parity_stage3.py)

## 4. CUDA Graph 需要固定地址和安全的 padding

只有批内所有 query 的长度都是 1 时才走 Graph，普通多 token prefill 和包含多 token query 的混合批走 eager。这也允许已命中长前缀、只剩一个待算 token 的请求走相同的单步路径。首次遇到一个批大小与上下文长度的组合时，Runner 用旁路 stream 预热后捕获模型前向。后续重放前将 token、位置、序列长度、块表和写入槽位复制到固定地址，采样在图外执行。[图捕获与执行](../../src/infercraft/engine/graph.py) · [Runner 分流](../../src/infercraft/engine/model_runner.py)

批大小在 8 以内向上取 2 的幂，超过 8 时向上取 16 的倍数，再以配置并发上限截断。上下文桶以 128 为下限向上取 2 的幂，再以模型长度上限截断。重放前先重置静态缓冲区，避免上一次较大的批或较宽的块表留下旧数据。举例来说，3 条请求进入批大小为 4 的桶，补齐行使用 `seq_len=1`、零块号和 `slot_mapping=-1`，输出 logits 只取前 3 行。[分桶与缓冲区回归](../../tests/test_decode_graph.py)

补齐行的 `-1` 曾是 KV 写入的危险地址。Triton kernel 原先只检查列是否越界，负槽位会写到 KV 视图前面。现在 K、V 的 store mask 同时要求 `slot >= 0`。测试把哨兵放在缓存视图正前方，再传入 `-1`，直接断言前方哨兵和整个 KV 都保持原值。这个用例也能检出没有触发 CUDA 异常的越界写。[KV 写入 kernel](../../src/infercraft/attention/paged_triton.py) · [负槽位回归](../../tests/test_stage3.py)

## 5. 融合投影与归一化时保留权重布局和舍入顺序

- **QKV 和 gate/up 投影**共享合并权重的存储。checkpoint 仍按原来的 `q_proj`、`k_proj`、`v_proj`、`gate_proj`、`up_proj` 参数名加载，旧参数是合并权重的切片。这样融合与 eager 的拆分投影使用同一份已加载权重。Q/K/V 按各自宽度切回，再按 query head 和 KV head 的数量恢复形状。[合并 Linear](../../src/infercraft/layers/linear.py) · [Qwen3 投影和权重加载](../../src/infercraft/models/qwen3.py) · [checkpoint 回归](../../tests/test_fused_layers.py)
- **SwiGLU** 在同一个 Triton kernel 内计算 `SiLU(gate) * up`。kernel 用 FP32 计算 gate 的激活，先转回输入 dtype 再相乘，保留拆分实现的舍入位置。[SwiGLU 实现](../../src/infercraft/layers/linear.py)
- **Residual add + RMSNorm** 将残差相加和 RMSNorm 合并。残差相加后先按输入 dtype 存下残差，再用 FP32 计算平方均值和归一化，归一化结果转回输入 dtype 后乘权重。模型最后先提取每条请求的末尾隐藏状态与残差，再执行最终 norm 和输出投影，减少长 prefill 中只为输出头计算的归一化行数。[融合 RMSNorm](../../src/infercraft/layers/norm.py) · [decoder 残差路径](../../src/infercraft/models/qwen3.py)

阶段 2 的排查表明，改变 GEMM 形状、注意力 tile 或低精度舍入就可能改变近似并列候选的排序。阶段 3 用 FP32 测试真实模型在 eager/Graph、冷/热前缀和不同 prefill 预算下的逐 token 一致性，用 BF16 局部测试检验融合 RMSNorm、SwiGLU 与原算子的误差，同时保留阶段 2 的 BF16 数值回归。[阶段 2 精度排查](stage2.md) · [阶段 3 模型对齐](../../tests/parity/test_parity_stage3.py) · [融合算子回归](../../tests/test_stage3.py)

## 6. 验证

2026-12-08 使用本地 Qwen3-0.6B 和 RTX 5060 Ti 运行完整测试，**106 项全部通过**，耗时 25.172 秒，无跳过。

```bash
RUN_SLOW=1 .venv/bin/python -m unittest discover -s tests -v
```

| 检查 | 覆盖场景 |
| --- | --- |
| CUDA Graph | 3 条不同长度请求进入填充桶，Graph 与 eager 的 32 个输出 token 逐个一致，并确认发生重放。 |
| 前缀复用 | 3 条 33-token prompt 再次请求时合计命中 96 个 token，输出逐个一致。另测 ACTIVE 引用共享、分配失败回滚、LRU 淘汰及抢占。 |
| 分块 prefill | 覆盖中间 chunk 不采样、预算为 3 时的真实模型输出一致性。 |
| 融合与接口 | 覆盖 checkpoint 的拆分权重加载、算子数值、停止原因、显式 stop ID 和 chat template。 |
