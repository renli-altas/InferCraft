# 阶段 1 学习笔记：Qwen3 单请求推理与 Hugging Face 对齐

阶段 1 用 Qwen3-0.6B 建立单请求推理的正确性基线。先用同一个 prompt 比较 prefill 最后一个位置的 logits，再比较 greedy 生成的 32 个 token ID。这次遇到了三个依次暴露的问题：checkpoint 权重找不到模型参数、KV 缓存误报溢出，以及 BF16 下的数值偏差改变了第一个生成 token。

## 1. 权重名如何找到模型参数

最初在 `LLM(...)` 构造期间报错，提示 `model.layers.0.self_attn.k_norm.weight`、`model.layers.0.self_attn.q_proj.weight` 等权重没有对应的参数。报错发生在模型执行前，当时还没有进入 prefill。

[SafetensorsWeightLoader](../../src/infercraft/weights/loader.py) 逐个产出 `(name, tensor)`。模型的 `load_weights()` 去掉 checkpoint 名称开头的 `model.`，再用 `self.get_parameter(target)` 查找已经注册的参数。查找成功后检查形状，然后把 checkpoint 张量复制进去。

```text
checkpoint 名称    model.layers.0.self_attn.q_proj.weight
去掉 model. 后          layers.0.self_attn.q_proj.weight
修改前的模型名称        layers.0.attn.q_proj.weight
修改后的模型名称        layers.0.self_attn.q_proj.weight
```

名称的每一段都来自模块结构。模型把 decoder 层放进 `self.layers = nn.ModuleList(...)`，所以第一层叫 `layers.0`。层里的 `self.self_attn` 注册了名为 `self_attn` 的子模块，注意力模块里的 `self.q_proj` 注册了 `q_proj`，它的 `nn.Linear` 注册了 `weight`。`get_parameter()` 沿这条路径查找，张量形状检查在查找之后才会发生。

这次直接把 decoder 层的构造和调用两处都改为 `self.self_attn`，让模块结构和 checkpoint 对齐。再次遇到一批同前缀权重未使用时，可以先从 `dict(model.named_parameters())` 查看实际路径，找出第一个不同的层级。若修改后 traceback 仍然一样，先确认文件已保存，以及当前解释器导入的是哪份模块。

```bash
.venv/bin/python -c 'import infercraft.models.qwen3 as m; print(m.__file__)'
```

Q/K Norm 还有一项独立的形状要求。Q 和 K 投影后分别变成 `[T, num_attention_heads, head_dim]` 和 `[T, num_key_value_heads, head_dim]`，归一化沿最后一维计算，每个头共享一条 `head_dim` 长度的缩放权重。Qwen3-0.6B 的 `head_dim` 是 128，`hidden_size` 是 1024，所以 `q_norm` 和 `k_norm` 要用 `RMSNorm(cfg.head_dim, ...)`。decoder 层对隐藏状态做的归一化仍用 `hidden_size`。[Qwen3 模块和加载逻辑](../../src/infercraft/models/qwen3.py)

当前加载检查主要回答“checkpoint 中出现的权重有没有用上”。排查缺失参数时还要反过来核对模型中有哪些参数没有被加载，并考虑共享参数。本次 checkpoint 同时存有 `lm_head.weight` 和 `model.embed_tokens.weight`，已确认二者张量值相同，输出头因此可以从文件直接加载。处理其他 checkpoint 时，要按其实际保存方式核对 `tie_word_embeddings`。

## 2. Prefill 处理了哪些 token，什么时候写 KV

`test_prefill_last_logits` 用下面的调用做一次完整的 prompt 前向。[测试代码](../../tests/parity/test_parity_qwen3.py)

```python
with torch.inference_mode():
    got = ours(ids[0], torch.arange(len(self.ids), device=device), cache)[0]
```

- `torch.inference_mode()` 关闭推理期间的梯度记录等开销。
- 输入的 `ids` 形状是 `[1, T]`，`ids[0]` 取出单条序列，得到 `[T]`。位置张量包含从 `0` 到 `T - 1` 的绝对位置。
- `cache` 是事先分配的可变对象。每一层注意力算出 Q、K、V，对 Q 和 K 做归一化和 RoPE，然后调用 `kv_cache.store(layer_idx, start_pos, k, v)`，写入旋转后的 K 和投影得到的 V。随后注意力读取当前层从位置 0 到本次写入末端的 K/V。[注意力前向](../../src/infercraft/models/qwen3.py)
- 模型用 `self.lm_head(x[-1:]).float()` 返回最后一个输入位置的 logits，形状是 `[1, vocab_size]`。外层 `[0]` 取出这一行，得到 `[vocab_size]`。

以 prompt `A B C` 为例，prefill 在每一层缓存 `A`、`B`、`C` 对应的 K/V。`C` 位置的 logits 用来预测下一个 token。假设选出了 `D`，下一次前向收到 `D` 后才会计算和写入 `D` 的 K/V，同时产生预测 `D` 后面 token 的 logits。可以通过这两个时刻区分“选出 token”和“把 token 输入模型”。

| 前向调用 | 输入位置 | 本次写入的 K/V | 返回的 logits 用来预测 |
| --- | --- | --- | --- |
| Prefill | 0、1、2 | A、B、C | C 后面的 token |
| 第一次 decode | 3 | D | D 后面的 token |

prefill 测试把 `len(self.ids)` 传给 `NaiveKVCache` 的第二个参数 `max_len`，因此每层只预留 prompt 所需的位置。`LLM.generate()` 还会执行 decode，所以它按 `len(prompt_token_ids) + budget` 分配。这里 `budget` 取 `max_tokens` 和模型长度剩余额度中的较小值。本次 prompt 是 8 个 token，生成预算是 32，生成路径的缓存容量是每层 40 个位置。[生成循环](../../src/infercraft/llm.py)

## 3. KV 缓存为什么在最后一个位置误报溢出

连续布局缓存的 K 和 V 各有一个 `[num_layers, max_len, num_kv_heads, head_dim]` 张量。同一次前向中，各层使用相同的 `start_pos`，将自己的 K/V 写入不同的 `layer_idx`，所以各层写入的 token 位置相同。模型在进入 decoder 层循环前读取一次 `cache.length` 作为 `start_pos`，第 0 层写入后更新缓存长度。[模型前向](../../src/infercraft/models/qwen3.py) · [缓存实现](../../src/infercraft/attention/naive.py)

旧的越界判断使用 `self._length + num_tokens > self._max_len`，收到的报错是 `KV 缓存溢出：40 + 1 > 40`。当解码准备写入位置 39 时，实际发生的是下面这三步。

1. 本次前向读取 `start_pos = 39`。
2. 第 0 层写入半开区间 `[39, 40)`，然后把 `_length` 更新到 40。
3. 后续层仍应写入自己的 `[39, 40)`，旧判断却用已更新的 `_length` 再加 1，误以为要写到位置 40。

当前容量判断基于实际写入的右边界 `start + num_tokens`。右边界等于 `max_len` 时写入合法，因为最后一个写入位置是 `max_len - 1`。用相同的规则还能解释为什么旧实现会让容量恰好等于 prompt 长度的纯 prefill 测试失败：第 0 层写完后，后续层会把 prompt 长度再算一次。

做后续分页 KV 时仍要区分序列已有的逻辑长度、本次 token 的逻辑位置，以及实际写入的物理位置。排查写入错误时，可同时打印 `layer_idx`、`start_pos`、`num_tokens`、`cache.length` 和 `max_len`。当前错误消息仍会显示 `_length + num_tokens`，阅读时应以实际的 `start + num_tokens` 检查为准。

## 4. 生成序列不同，先定位第一个分歧

缓存修好后，生成测试可以跑完整段，但首个 token 已经不同。HF 选择 `220`，InferCraft 选择 `99652`。greedy 生成的第一个 token 直接来自 prefill logits，此时 decode 还没开始。两个实现一旦选出不同 token，下一步的输入就不同，后续序列的差异会随之扩大。

最初复现时，prefill 最后位置的 logits 最大绝对偏差为 `0.248046875`。最高分候选的差异可以直接解释首个 token 的选择。

| 实现 | token 220 的分数 | token 99652 的分数 | `argmax` |
| --- | ---: | ---: | ---: |
| Hugging Face | 13.0625 | 13.0625 | 220 |
| 初始 InferCraft | 12.9375 | 13.0625 | 99652 |

HF 的两个最高分并列，`argmax` 返回第一个最大值的索引，即 `220`。InferCraft 的 `99652` 分数更高，因此选择发生变化。检查并列时应直接打印 `argmax()` 和相关 token 的分数，`topk()` 中并列项的排列顺序可能与 `argmax()` 的选择不同。

如果首个 token 一致而中途才分歧，可以让两边都使用同一串参考 token 做逐步前向。这样能在相同前缀下对比对应步的 logits，接着检查位置编号、KV 切片和注意力掩码，避免把不同输入造成的差异误判成算子错误。

## 5. BF16 对齐要核对转换精度的时机

### RoPE 的频率和角度用 FP32 计算

模型构造时会临时把 PyTorch 默认浮点 dtype 设为模型 dtype。旧 RoPE 实现在计算逆频率时没有显式指定浮点精度，用整数 `arange` 做除法后便受到这个默认设置影响。若频率和角度提前以 BF16 舍入，后续算出的 sin/cos 也会改变。现在频率索引和位置张量都显式使用 FP32，频率、角度和 cos/sin 表也在 FP32 中计算，应用到 Q/K 时才转成输入 dtype。旋转方式沿用 Qwen3 的 `rotate_half`，即把后半维取负放到前面，再接上前半维。[RoPE 实现](../../src/infercraft/layers/norm.py)

### RMSNorm 用 FP32 完成归一化乘法

旧实现用 FP32 计算平方的均值，但将 `rsqrt(var + eps)` 先转换成 BF16，再乘输入。这样会先舍入缩放因子，再舍入乘法结果。对照本地 Hugging Face 的 Qwen3 源码后，将转换移到归一化乘法完成之后，再用原 dtype 的归一化结果乘可学习权重。[RMSNorm 实现](../../src/infercraft/layers/norm.py)

```python
input_dtype = x.dtype
x = x.to(torch.float32)
var = x.pow(2).mean(-1, keepdim=True)
x = x * torch.rsqrt(var + eps)
return x.to(input_dtype) * weight
```

为区分两项修复，保留当前 FP32 RoPE，临时在诊断进程中换回旧 RMSNorm，并使用同一模型、同一输入重新比较。结果如下。

| InferCraft 配置 | 与 HF 的 logits 最大绝对偏差 | token 220 的分数 | token 99652 的分数 | `argmax` |
| --- | ---: | ---: | ---: | ---: |
| FP32 RoPE + 旧 RMSNorm | 0.3125 | 12.9375 | 13.0 | 99652 |
| FP32 RoPE + 当前 RMSNorm | 0.0 | 13.0625 | 13.0625 | 220 |

这个对照复现了单改 RoPE 后首个 token 仍然不一致的问题，也验证了在保留 FP32 RoPE 的条件下，修正 RMSNorm 可以让本例的 prefill logits 对齐。`0.0` 是本次硬件、依赖版本和 prompt 下的实测结果，回归测试仍以各自的验收标准判断。

## 6. 验证与后续排查顺序

在仓库根目录运行下面的命令。测试使用 CUDA 和本地 `models/Qwen/Qwen3-0.6B`，`RUN_SLOW=1` 用于启用这两项测试。

```bash
RUN_SLOW=1 .venv/bin/python -m unittest -v tests.parity.test_parity_qwen3
```

| 测试 | 验收条件 | 本次结果 |
| --- | --- | --- |
| `test_prefill_last_logits` | 同一 prompt 最后一位 logits 的最大绝对偏差小于 `0.02` | 通过 |
| `test_greedy_32_tokens` | greedy 生成的 32 个 token ID 与 HF 逐个一致 | 通过 |

本次复测使用 NVIDIA GeForce RTX 5060 Ti、PyTorch `2.15.0+cu132`、Transformers `5.24.1` 和 BF16。用例的 prompt 是 `PagedAttention 的核心思想是什么？`，共 8 个 token。性能基线属于阶段 1 的独立验收项。[阶段路线图](../01-roadmap.md)

今后替换注意力算子、缓存布局或调度方式时，可以用这套顺序定位偏差。

1. **构造阶段报错**时，比较 checkpoint key 和 `named_parameters()`，再核对形状、权重是否缺失以及共享参数的保存方式。
2. **写入阶段报错**时，用小容量精确覆盖边界，确认各层写同一段逻辑位置时都能通过，下一次超过右边界的真实写入会失败。
3. **首个生成 token 不同**时，先核对 token ID、位置和 dtype，再比较 prefill 的最大绝对偏差、`argmax` 和最高分候选。若仍有偏差，用 forward hook 找到第一个出现明显差异的中间张量，检查 RMSNorm、RoPE、注意力和输出头的运算顺序。
4. **中途才不同**时，用相同的参考前缀逐步比较 decode，重点核对每一步的绝对位置、缓存读写范围，以及两边 attention mask 是否等价。
5. **修改后**重跑 prefill 和 greedy 两项测试。prefill 检查数值接近程度，greedy 检查偏差是否改变整个生成过程的实际选择。
