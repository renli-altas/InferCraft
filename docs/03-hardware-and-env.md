# 硬件与环境现实

> 本文记录的是本机实测值（2026-11），不是通用建议。换机器请先重新测一遍，
> 并把结果追加到文末。

## 1. 本机基线

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti，16 GB |
| 计算能力 | sm_120（Blackwell） |
| 驱动 / CUDA UMD | 615.65 / 13.4 |
| Python | 3.10.22（uv 管理的 `.venv`） |
| PyTorch | 2.11.0+cu130 |
| Triton | 3.6.0 |
| transformers（仅作参考实现） | 5.17.0 |
| 磁盘可用 | ~699 GB |

WSL2 环境下显存与 Windows 共享，桌面/浏览器会占掉一部分（实测空闲时常已占用
约 4.8 GB）。**做显存预算时按 15 GB 上限估，不要按 16 GB。**

## 2. 对实现有影响的三个事实

1. **不要指望 FlashAttention / FlashInfer 的预编译轮子。** sm_120 较新，第三方
   kernel 库对它的支持滞后。阶段 2 的分页注意力用 **Triton 自己写**，阶段 1/2 的
   正确性基线用 `torch.nn.functional.scaled_dot_product_attention`。
2. **bf16 可用，fp8 不要碰。** 消费级 Blackwell 的 fp8 路径在框架层支持不完整，
   把精力放在 bf16 + 融合 + 减少主机开销上。
3. **CUDA Graph 可用且收益明显。** 0.6B 这类小模型 decode 时 kernel 启动开销占比高，
   阶段 3 的图捕获很可能比任何 kernel 优化都有效。

## 3. 三个模型的显存账

### Qwen3-0.6B（dense）

```
权重        : 0.6B × 2 B      ≈ 1.2 GB
KV / token  : 2 × 8 heads × 128 dim × 2 B × 28 层 = 112 KiB
8 GiB KV    : 8 GiB / 112 KiB ≈ 7.3 万 token
```

→ 32 并发 × 2k 上下文只占约 7 GiB KV，显存不是瓶颈，**算力与主机开销**才是。

### Qwen3.5-0.8B（混合线性注意力）

```
权重                     : ≈ 1.6 GB
全注意力层（6/24）KV/token: 2 × 2 heads × 256 dim × 2 B × 6 = 12 KiB
线性层状态 / 序列         : 18 层 × (16 × 128 × 128) × 4 B ≈ 18 MiB
                          + 因果卷积状态 ≈ 1.3 MiB
并发 64 的状态开销        : ≈ 1.2 GiB
```

→ 两个结论：**token 维的 KV 很便宜（12 KiB/token），序列维的状态很贵（19 MiB/条）**。
这决定了混合模型必须做“状态槽位池”，而不是把状态塞进分页块。

### Qwen3.6-35B-A3B（MoE，GGUF Q3_K_S）

```
专家参数    : 40 层 × 256 专家 × 3 × 2048 × 512 ≈ 32.2 B
非专家参数  : 注意力 + 共享专家 + router + embedding ≈ 2.8 B
文件大小    : 15 GB（Q3_K_S，733 个张量）
全注意力层  : 10/40 层，KV/token = 20 KiB
线性层状态  : 30 层 × 1 MiB ≈ 30 MiB/序列
每 token 读专家量: 40 × 8 × 3.1 M 参数 × ~0.42 B ≈ 0.43 GB
PCIe 有效带宽 15–20 GB/s → 每 token ≈ 21–29 ms（理论上限 35–47 tok/s）
```

→ 必须把专家放主机内存并做**异步预取**；共享专家、router、注意力常驻显存。
实测能到 10–20 tok/s 就算这一阶段成功。

## 4. 昇腾（NPU）环境

**范围**：本项目不写设备侧 kernel。昇腾路径只做“派发与适配”——

- 注意力：使用 CANN / torch_npu 已提供的 paged attention 融合算子；
- GEMM / Norm / RoPE / SwiGLU：使用 torch_npu 提供的算子；
- 图模式：ACL Graph；
- 通信：HCCL（把 `parallel/comm.py` 的实现换掉即可）。

**版本对齐**（最容易卡住的地方）：

| 组件 | 约束 |
|---|---|
| torch | 与 torch_npu 严格对应（torch_npu 有自己的版本矩阵） |
| torch_npu | 与 CANN toolkit 对应 |
| CANN | 与驱动/固件对应 |
| 驱动 / 固件 | 由机器厂商提供，通常不能自行升级 |

**适配检查清单**
1. `torch.npu.is_available()` 与显存查询是否正常；
2. `device.py` 的 NPU 分支（同步、显存、流）是否走通；
3. 分页算子的**页表布局与 block_size** 是否与 CUDA 路径一致（不一致就在
   `attention/npu_paged.py` 里做参数翻译，不要改全局约定）；
4. 非连续张量是否需要显式 `.contiguous()`；
5. 图捕获时的动态 shape 处理；
6. 与 GPU 输出抽样比对（贪心前 16 token + logits 最大偏差）。

**硬件差异提醒**：910B（训练/推理）与 310P（推理卡）算力与算子覆盖差别很大，
文档里的性能数字不要跨型号复用。

## 5. Mooncake 环境

- 组件：TransferEngine（数据面）+ Master（元数据/拓扑）。
- **先单机双进程、TCP 模式**跑通，再考虑 RDMA：单机验证正确性时带宽不是瓶颈，
  而 RDMA 的环境依赖（网卡、驱动、权限）会消耗掉大量时间。
- 两端必须一致：`block_size`、`num_layers`、`dtype`、页表编码。
- 观测点：每层传输字节数、传输耗时、消费者等待时间。若传输字节数明显大于
  KV 理论大小，多半是页表 padding 也被传了。

## 6. 版本与依赖策略

- 主依赖（torch / tokenizers / safetensors）锁定在本机已验证的组合；
- `transformers` 只用于参考实现与 tokenizer，不进入推理主路径；
- 昇腾相关依赖（torch_npu）**不要放进主依赖**，单独一组可选依赖，
  避免在 CUDA 机器上解析失败；
- Mooncake 同理，单独一组。

## 7. 实测记录（追加）

| 日期 | 阶段 | 配置 | TTFT | decode tok/s | 峰值显存 | 备注 |
|---|---|---|---|---|---|---|
| 2026-11-23 | 1 | Qwen3-0.6B bf16，单请求，prompt≈10 token | 402 ms | 59.4 | < 4 GiB | 朴素 KV + SDPA，未做任何优化 |
