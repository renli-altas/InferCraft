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
