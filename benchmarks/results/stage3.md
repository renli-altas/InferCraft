# 阶段 3 性能报告 — 融合算子、CUDA Graph 与前缀复用

2026-12-08 在 RTX 5060 Ti 上实测 Qwen3-0.6B BF16。**32 并发时，融合算子与 CUDA Graph 的纯 decode 吞吐为 5,312.65 tok/s，是阶段 2 历史基线的 2.93 倍。** 四条请求复用同一个 2,048-token 前缀时，**TTFT P50 从 368.24 ms 降到 15.48 ms，下降 95.80%**。两个负载各自按配置预热 5 批、正式采样 30 批。

[阶段 1 报告](stage1.md)记录了 54.18 tok/s 的单请求聚合 decode 吞吐和 17.28 ms 的 prefill P50，采用串行连续 KV，decode 区间包含首 token 采样及最后一个 token 的额外回灌，下表沿用阶段 2 的独立 decode 口径。[阶段 2 性能基线](stage2.md)

## 短上下文吞吐

短负载沿用阶段 2 的 prompt `PagedAttention 的核心思想是什么？`，关闭 chat template 后为 8 个 token。请求批内同时到达，每条 greedy 输出 32 个 token，关闭 EOS 停止与前缀缓存。阶段 3 的两个 eager 场景用于当日开关对照。各列单位均为 tok/s。

| 场景 | 并发 | 总输出 P50 | 总输出 P05 / P95 | 聚合总输出 | Decode P50 | Decode P05 / P95 | 聚合 decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 阶段 2 历史基线 | 1 | 58.72 | 51.31 / 62.65 | 57.95 | 58.77 | 51.23 / 62.58 | 57.98 |
| 阶段 2 历史基线 | 8 | 482.39 | 437.46 / 516.94 | 480.43 | 483.12 | 437.73 / 516.59 | 481.25 |
| 阶段 2 历史基线 | 32 | 1,822.66 | 1,675.21 / 1,958.15 | 1,809.83 | 1,825.39 | 1,675.14 / 1,958.37 | 1,812.07 |
| 阶段 3 eager，关闭融合 | 32 | 1,653.37 | 1,433.90 / 1,793.86 | 1,619.72 | 1,658.55 | 1,428.45 / 1,800.36 | 1,621.61 |
| 阶段 3 eager，开启融合 | 32 | 2,441.70 | 1,845.35 / 2,632.39 | 2,338.52 | 2,457.36 | 1,835.42 / 2,644.30 | 2,344.79 |
| 阶段 3 Graph + 融合 | 1 | 197.46 | 170.53 / 211.53 | 192.78 | 211.85 | 182.19 / 223.53 | 207.19 |
| 阶段 3 Graph + 融合 | 8 | 1,437.28 | 1,335.62 / 1,522.01 | 1,427.42 | 1,497.01 | 1,408.34 / 1,583.51 | 1,491.63 |
| 阶段 3 Graph + 融合 | 32 | 5,084.13 | 4,543.41 / 5,307.56 | 5,017.61 | 5,417.87 | 4,812.05 / 5,569.68 | 5,312.65 |

- 总输出吞吐覆盖入队、prefill、调度、采样和所有请求完成。纯 decode 从第一轮采样和状态更新结束开始计时，分子为每条请求剩余的 31 个 token。32 并发每批有 1,024 个总输出 token，其中 992 个计入 decode。聚合吞吐为正式批次的 token 总量除以对应耗时之和。
- 32 并发下，阶段 3 eager 开启融合后，聚合 decode 是关闭融合时的 **1.45 倍**。在保持融合开启的情况下，Graph 带来 **2.27 倍**的 decode 吞吐，总体相对当天关闭两项的 eager 为 **3.28 倍**。阶段 2 的历史对照为 2026-12-07 的同机测量。
- 32 并发 Graph + 融合与仅融合的完整输出 token 哈希一致。关闭融合时的哈希与二者不同。同一配置的 30 次样本各只有一种输出哈希，真实模型在变更执行形状时的逐 token 验收另用 FP32 执行。[阶段 3 正确性测试](../../tests/parity/test_parity_stage3.py)

## 短上下文延迟和显存

Prefill 为从开始入队到第一轮采样和状态更新结束的批次耗时。TTFT 和完成延迟从每条请求实际入队起计时，百分位汇总该场景所有正式样本的请求。同批请求共享大部分执行时间。

| 场景 | Prefill P50 / P95（ms） | TTFT P50 / P95（ms） | 完成 P50 / P95（ms） | 峰值 allocated（MiB） | 峰值 reserved（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 阶段 2，并发 32 | 17.98 / 20.04 | 17.96 / 20.15 | 561.72 / 611.21 | 1,739.48 | 2,120.00 |
| 阶段 3 eager，关闭融合，并发 32 | 20.14 / 22.77 | 20.12 / 22.96 | 619.28 / 715.21 | 1,740.83 | 2,188.00 |
| 阶段 3 eager，开启融合，并发 32 | 14.38 / 17.31 | 14.34 / 17.55 | 419.31 / 587.14 | 1,740.83 | 2,186.00 |
| 阶段 3 Graph + 融合，并发 1 | 15.08 / 24.75 | 15.08 / 24.75 | 161.96 / 187.51 | 1,749.10 | 1,952.00 |
| 阶段 3 Graph + 融合，并发 8 | 12.37 / 15.32 | 12.36 / 15.47 | 177.99 / 192.03 | 1,756.03 | 2,020.00 |
| 阶段 3 Graph + 融合，并发 32 | 15.71 / 26.61 | 15.69 / 29.34 | 201.23 / 226.85 | 1,758.66 | 1,924.00 |

32 并发 Graph + 融合把完成延迟 P50 降到 201.23 ms，TTFT P95 在该轮实测中则从阶段 2 的 20.15 ms 升到 29.34 ms。8-token prompt 的首次前向走 eager，Graph 在后续的单步前向中重放。32 并发的峰值 allocated 为阶段 2 同负载的 **101.10%**，低于 110% 目标。

显存峰值取正式样本中的 PyTorch 最大读数，包括常驻模型、KV 池和已捕获的图缓冲区。Reserved 会受缓存分配器保留空间和先前场景影响。Graph 场景按 32、1、8 的顺序复用 Runner，32 并发峰值对应单个 `(32, 128)` 桶。三个场景均实测每批重放 31 次。新桶首次捕获和初始化发生在预热批中。

## 长前缀复用

通过 `LLM.generate_token_ids()` 同时提交 4 条请求。每条请求由同样的 2,048 个前缀 token 和一个各不相同的末尾 token 组成，只生成 1 个输出。两组都开启融合并关闭 Graph，正式计时前各提交一次共享前缀加另一个末尾 token 的种子请求。开启缓存时，种子请求发布 128 个前缀页。表中 TTFT 从引擎开始入队到最后一条请求首 token 完成状态更新，每批记一次，四条请求在同一轮采样。

| 场景 | TTFT P50（ms） | TTFT P05 / P95（ms） | 每批命中 / 实算 token | 峰值活动页 | 批后 free / active / cached | 峰值 allocated / reserved（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 关闭前缀缓存 | 368.24 | 359.96 / 382.27 | 0 / 8,196 | 516 | 520 / 0 / 0 | 2,645.96 / 3,092.00 |
| 开启前缀缓存，热命中 | 15.48 | 14.27 / 17.09 | 8,192 / 4 | 132 | 392 / 0 / 128 | 2,418.93 / 3,092.00 |

命中时 4 条请求共享 128 个页，各自另用 1 个页，仍需对完整历史执行注意力来计算各自末尾 token 的 logits。两组均无抢占，所有正式样本的输出 token 哈希相同。TTFT P50 降幅超过路线图的 40% 目标，结果对应预先填充且整段命中的共享前缀负载。[阶段 3 验收目标](../../docs/01-roadmap.md)

## 环境和复测范围

- RTX 5060 Ti，16 GB，sm_120，KMD 616.56。Python 3.13.5、PyTorch 2.15.0+cu132、Triton 3.9.0、Transformers 5.24.1。本地权重 `models/Qwen/Qwen3-0.6B`，模型与 KV 均为 BF16。实测使用以 `0695755` 为 HEAD 的 Stage 3 工作区代码。
- 短上下文测试复用阶段 2 的 `run_paged` 和 `measure`，直接驱动 Runner 和 Scheduler。页大小为 16 token，预分配 128 页（224 MiB），并发上限 32，上下文上限 256，每轮 token 预算 4,096。三种并发的峰值活动页分别为 3、24、96，每批结束验证块全部释放。[阶段 2 基准脚本](../bench_throughput.py)
- 长前缀测试同样使用 16-token 页，预分配 520 页（910 MiB），并发上限 4，上下文上限 4,096，每轮 token 预算 8,196。显存目标使用上表相同短负载与阶段 2 对照。
- 计时排除模型加载、文本分词与文本解码。百分位使用线性插值，预热样本独立保留。本次跑分覆盖等长短批和长前缀热命中，分块 prefill、混合长度、动态到达与抢占通过完整回归测试验证。完整测试共 106 项通过。[学习笔记与测试命令](../../docs/lessons/stage3.md)

## 复现命令

从仓库根目录运行。控制台打印各场景统计，原始预热与正式样本写入 `/tmp/infercraft-stage3-bench.json`。

```bash
.venv/bin/python - <<'PY'
import gc
import json
import platform
import subprocess
from dataclasses import replace
from time import perf_counter

import torch
import transformers
import triton

from benchmarks.bench_throughput import PROMPT, fingerprint, measure, memory_metrics, run_paged
from infercraft.config import CacheConfig, DeviceType, EngineConfig
from infercraft.device import Device
from infercraft.engine.model_runner import ModelRunner
from infercraft.engine.protocol import FinishReason, SamplingParams
from infercraft.llm import LLM


model = "models/Qwen/Qwen3-0.6B"
tokenizer = transformers.AutoTokenizer.from_pretrained(model, local_files_only=True)
base = tokenizer(PROMPT)["input_ids"]
assert len(base) == 8
cfg = EngineConfig.from_model_dir(
    model, dtype="bfloat16", max_model_len=256, max_num_seqs=32,
    max_num_batched_tokens=4096, cache=CacheConfig(block_size=16, num_gpu_blocks=128),
)
results = {}


def release_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def record(name, run):
    result = measure(name, run, warmups=5, samples=30)
    results[name] = result
    print(name, json.dumps(result["summary"]), flush=True)


print(platform.python_version(), torch.__version__, torch.version.cuda,
      triton.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
print(subprocess.check_output(["nvidia-smi"], text=True), flush=True)
for label, fused, graph, sizes in [
    ("eager_unfused", False, False, [32]),
    ("eager_fused", True, False, [32]),
    ("graph_fused", True, True, [32, 1, 8]),
]:
    runner = ModelRunner(
        replace(cfg, enable_fused_ops=fused, enable_cuda_graph=graph), Device(DeviceType.CUDA),
    )
    for size in sizes:
        before = runner.graph_runner.replay_count if graph else 0
        name = f"{label}_{size}"
        record(name, lambda: run_paged(
            runner, [base] * size, [0] * size, max_tokens=32, num_blocks=128,
        ))
        if graph:
            replays = runner.graph_runner.replay_count - before
            assert replays == 35 * 31
            results[name]["graph_keys"] = sorted(runner.graph_runner.graphs)
            results[name]["graph_replays"] = replays
    del runner
    release_cuda()

prefix = base * 256
queries = [prefix + [token] for token in base[1:5]]
assert len(prefix) == 2048 and len({q[-1] for q in queries}) == 4
params = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
for enabled in (False, True):
    llm = LLM(
        model, device="cuda", dtype=torch.bfloat16, enable_cuda_graph=False,
        enable_fused_ops=True, max_model_len=4096, max_num_seqs=4,
        max_num_batched_tokens=4 * 2049,
        cache_config=CacheConfig(block_size=16, num_gpu_blocks=520, enable_prefix_caching=enabled),
    )
    llm.generate_token_ids([prefix + [base[0]]], params)
    pool = llm.runner.block_pool
    cache = llm.scheduler.prefix_cache

    def run_prefix():
        before = cache.hit_tokens if enabled else 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        outputs = llm.generate_token_ids(queries, params)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        assert all(len(out.token_ids) == 1 and out.finish_reason is FinishReason.LENGTH for out in outputs)
        hit_tokens = cache.hit_tokens - before if enabled else 0
        status = pool.status()
        assert hit_tokens == (8192 if enabled else 0)
        assert status == dict(total=520, free=392 if enabled else 520,
                              active=0, cached=128 if enabled else 0)
        assert llm.last_preemptions == 0
        ttft = llm.last_stats.time_to_first_token_ms
        return dict(
            elapsed_seconds=elapsed, output_tokens=4, output_tokens_per_second=4 / elapsed,
            ttft_ms=[ttft], request_latency_ms=[ttft],
            computed_tokens=sum(map(len, queries)) - hit_tokens,
            hit_tokens=hit_tokens, pool_after=status, peak_active_blocks=llm.last_peak_active_blocks,
            output_sha256=fingerprint([out.token_ids for out in outputs]), **memory_metrics(),
        )

    record(f"prefix_{'hit' if enabled else 'off'}", run_prefix)
    del llm, pool, cache
    release_cuda()

with open("/tmp/infercraft-stage3-bench.json", "w", encoding="utf-8") as output:
    json.dump(results, output, ensure_ascii=False, indent=2)
PY
```
