# LLM 推理笔记

> 学习整理：推理阶段、Attention、KV Cache 与推理系统管理。

## 1. 推理整体流程

以 Decoder-only Transformer 为例：

```text
原始文本 → Tokenizer → Token IDs → Embedding → Transformer → 预测下一个 Token
```

LLM 推理可分为：

1. **预处理（Preprocessing）**：文本处理、分词、Token IDs、Position IDs、Attention Mask；通常由 CPU 完成，不属于自回归生成。
2. **Prefill（预填充）**：并行处理全部输入 Token，计算各层的 Q/K/V，建立 KV Cache，并得到第一个输出 Token；主要影响 **TTFT**（Time To First Token）。通常是 GEMM、计算密集型。
3. **Decode（解码）**：利用历史 KV Cache，自回归地逐步生成后续 Token；每个请求每轮通常处理一个新 Token。小 Batch 下通常是显存带宽密集型，主要影响 **TPOT/ITL**。

> 纠错：自回归主要发生在 Decode 阶段；模型逐个生成的是 Token，不一定是一个汉字。

## 2. Attention 与 Q、K、V

输入隐藏状态为 `X`，通过训练得到的投影矩阵生成：

```text
Q = X W_Q       K = X W_K       V = X W_V
```

- **Q（Query）**：当前 Token 想查询什么信息。
- **K（Key）**：每个 Token 用于被匹配的特征。
- **V（Value）**：每个 Token 实际提供的内容。

缩放点积注意力：

$$
Attention(Q,K,V)=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

计算顺序：Q 与 K 点积得到分数 → 缩放 → Softmax 将分数转成注意力权重 → 对 V 加权求和。

注意：**模型权重**是训练得到的固定参数；**注意力权重**是当前输入动态计算出来的分数比例，两者不是同一个概念。

## 3. KV Cache

### 3.1 为什么需要

没有 KV Cache 时，每生成一个新 Token 都可能重复计算历史 Token 的 K、V。有了 Cache：

- Prefill：并行计算输入 Token 的 K、V，并写入 Cache。
- Decode：只计算当前新 Token 的 Q、K、V；历史 K、V 直接读取；新 K、V 追加到 Cache。

KV Cache 的本质是**用显存空间换计算时间**。它避免历史 K、V 的重复计算，但 Decode 仍需要读取历史 K、V。

### 3.2 为什么缓存 K、V，不缓存 Q

当前 Token 只需要自己的 Q 去查询所有历史及当前 Token 的 K、V。历史 Q 不再参与后续位置的标准注意力计算；历史 K、V 则会被后续 Token 反复使用。

当前序列为“我、爱、北、京”时，计算“京”可写为：

```text
Q京 × [K我, K爱, K北, K京] → Softmax 权重
权重 × [V我, V爱, V北, V京] → “京”的上下文表示
```

处理后 Cache 保存 `[K我,K爱,K北,K京]` 和 `[V我,V爱,V北,V京]`，通常不保存 Q。

### 3.3 生命周期

```text
请求到达 → 分配空间 → Prefill 写入 → Decode 读取并追加 → EOS/超时/取消 → 释放或回收
```

- 每个 Transformer 层都有自己的 K、V Cache。
- Cache 随已处理 Token 数量线性增长。
- 请求结束后通常回收；Prefix Caching 开启时，部分前缀可能保留复用。

## 4. KV Cache 显存计算示例

以 Qwen2.5-1.5B 常见配置为例：`L=28` 层、`H_kv=2`、`head_dim=128`、FP16/BF16 每元素 `P=2 Bytes`、Batch Size `B=1`。

公式：

$$
M_{KV}=B\times S\times L\times 2\times H_{kv}\times D\times P
$$

其中 `2` 代表 K 和 V 两份数据。

每个 Token：

$$
28\times2\times2\times128\times2=28672\ Bytes=28\ KiB
$$

若输入上下文 `T=200`、输出 `l=100`：

| 阶段 | Token 数量 | KV Cache 有效数据量 |
|---|---:|---:|
| Prefill 结束 | 200 | 5.47 MiB |
| Decode 每增加 1 个缓存位置 | 1 | 28 KiB |
| Decode 增加 100 个位置 | 100 | 2.73 MiB |
| 最终总量（按 `T+l=300` 估算） | 300 | 8.20 MiB |

实际框架还会有分块、对齐、预分配等额外开销；严格来说停止时最后一个输出 Token 是否已送入下一轮模型，可能造成一个位置的口径差异。

## 5. Batch Size

在 Decode 语境中，Batch Size 简化理解为一次前向计算同时处理的请求数：

- Batch Size=1：一次处理一个请求的当前 Token。
- Batch Size=4：同时处理四个请求的当前 Token。

增大 Batch 可以让权重服务更多 Token，提高复用率和吞吐量，但不一定降低单个用户的延迟。

## 6. 连续显存管理与 CPU Offloading

### 连续分配的问题

- 预先按最大长度分配，实际短请求会造成预留浪费。
- 请求动态结束后产生外部碎片：总空闲显存足够，却没有足够大的连续空间。
- 扩容可能需要重新分配和复制 KV，增加显存带宽、调度和同步开销。
- 并发能力、显存利用率与系统吞吐量下降。

**PagedAttention** 将 KV Cache 切成固定大小 Block，逻辑连续、物理可不连续，按需分配，减少浪费和碎片；代价是页表/管理开销及最后一个 Block 未填满造成的少量浪费。

### CPU Offloading

将部分或全部 KV Cache 放到 CPU 内存，可以缓解 GPU 显存压力、支持更长上下文和更多请求，但 CPU-GPU 互连带宽远低于 GPU 本地显存带宽，并有传输延迟。Full Attention 的 Decode 需要频繁访问历史 K、V，因此会增加 TPOT、降低吞吐量。

常见缓解方式：部分/分层卸载、异步传输、预取、计算与传输重叠、KV 量化，以及优先卸载暂时挂起的请求。

## 7. 自测：从「我爱北京」到下一个 Token

> [!question]- 已经缓存「我、爱、北」，模型刚预测出「京」。现在缓存里有几个位置？下一轮要用哪些向量？
> 刚预测出「京」时，只有 3 个位置。把「京」送入下一轮后，每层新算 Q京、K京、V京。用 Q京 分别与 4 个 K 点积，缩放后经 Softmax 得到 4 个权重，再对 4 个 V 加权求和。保留 4 组 K、V，不保留历史 Q。因果掩码让旧位置看不到未来，所以追加「京」不改变旧位置的 K、V。

> [!question]- 例题中为什么是 2 个 KV 头，而不是 12 个？输出 100 个 Token 时，为什么可能只追加 99 次？
> Qwen2.5-1.5B 采用 GQA，12 个查询头分为两组，每 6 个共享一组 K、V。头维度为 1536 ÷ 12 = 128。每层每位置占 2 × 2 × 128 × 2 = 1024 字节，28 层共 28 KiB。Prefill 预测第一个输出，最后一个输出若不再送回，停止前缓存 299 个位置，约 8.18 MiB。300 个位置是容量估算。

**性能指标**：TTFT 是从发出请求到收到首个 Token 的时间，可能包含排队、网络和预处理。ITL 是相邻输出的时间间隔；TPOT 常按首个到最后一个输出的耗时除以输出间隔数计算。吞吐量看系统每秒总共生成多少 Token。为什么提高吞吐量不一定降低延迟，见 [[GPU笔记#6. Prefill 与 Decode 的硬件瓶颈|GPU 瓶颈分析]]。

## 8. 复习主线

```text
Attention 计算 QKV → 缓存历史 K/V 避免重复计算 → Cache 随长度增长
→ 并发下需要高效分页管理 → 显存不够时考虑 CPU Offloading
→ 容量收益与带宽/延迟代价之间权衡
```
