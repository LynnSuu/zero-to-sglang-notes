# GPU 笔记

> 学习整理：GPU 架构、带宽、存储层次，以及为什么 GPU 适合 LLM。

## 1. CPU 与 GPU 的本质区别

核心不是“CPU 做逻辑、GPU 做运算”，而是设计目标不同：

- **CPU：面向低延迟（Latency-oriented）**。核心较少但单核强，投入较多晶体管做复杂控制、分支预测、乱序执行和大缓存，适合串行任务、复杂分支和系统调度。
- **GPU：面向高吞吐（Throughput-oriented）**。拥有大量并行计算单元、较简单的控制结构、专用矩阵单元和高带宽显存，适合大量规则、相似、可并行的计算。

| 维度 | CPU | GPU |
|---|---|---|
| 目标 | 低延迟 | 高吞吐 |
| 并行规模 | 少量强核心 | 大量并行线程/计算单元 |
| 控制逻辑 | 复杂 | 相对简单、共享控制 |
| 适合任务 | 复杂逻辑、分支、调度 | 矩阵运算、图形渲染、深度学习 |

## 2. 为什么 GPU 适合深度学习矩阵运算

矩阵乘法 `C=A×B` 中，每个输出元素：

$$
C_{ij}=\sum_k A_{ik}B_{kj}
$$

不同输出元素之间高度独立，计算模式规则且重复，适合分块（Tile）后由大量线程协同执行。GPU 的优势包括：

1. 大规模数据并行。
2. 高显存带宽。
3. Tensor Core 等专用矩阵乘加硬件。
4. FP16、BF16、FP8、INT8/INT4 等低精度支持，减少数据量并提高吞吐（具体取决于硬件和算子）。
5. CUDA、cuBLAS、cuDNN、PyTorch、Triton、TensorRT-LLM、vLLM、FlashAttention 等成熟生态。

## 3. GPU 执行模型

常见层级：**线程（Thread）→ Warp 线程束 → Block 线程块 → SM（Streaming Multiprocessor）**。Block 被调度到 SM，SM 中的众多计算单元执行线程。

- **SPMD**：程序员写一份单线程程序，多个线程处理不同数据。
- **SIMD**：一条指令同时操作多个数据。
- **SIMT**：一条指令由多个线程并行执行；GPU 通常以 Warp 为调度单位，NVIDIA Warp 常见为 32 个线程。线程有独立状态，但分支发散会降低效率。

## 4. GPU 存储层次

离计算单元越近，通常越快但容量越小；越远则容量更大、访问成本更高。

```text
线程正在使用的数据：寄存器（最快、最小）
        ↓
片上缓存 / 共享内存（靠近 SM，可复用）
        ↓
L2 Cache（多个 SM 共享）
        ↓
GPU 显存/HBM（容量大、带宽高）
        ↓
CPU 内存（更大但经互连访问）
        ↓
SSD/硬盘（长期保存）
```

- **寄存器**：GPU 芯片内、按线程使用，保存当前计算中的少量数值和中间结果；数量有限，寄存器占用过高会降低同时驻留的线程数。
- **共享内存**：同一线程块内线程协作使用的片上存储，通常由程序显式管理，适合矩阵分块和数据复用。
- **缓存**：硬件自动管理，尽量保留近期或可能复用的数据。
- **显存**：存放模型权重、KV Cache、输入输出和中间数据；容量与带宽是不同指标。

## 5. 带宽、容量、延迟、算力

- **容量（GB）**：能存多少数据。
- **带宽（GB/s）**：单位时间能搬运多少数据。
- **延迟**：发起一次访问到数据可用所需的时间。
- **算力（TFLOPS）**：单位时间可执行多少浮点运算。

例如 GPU 计算 `3×5` 之前，要先读取数据；若计算单元很快但数据搬运很慢，就会出现 **memory-bound（带宽瓶颈）**。

## 6. Prefill 与 Decode 的硬件瓶颈

| 阶段 | 典型计算 | 权重复用 | 常见瓶颈 |
|---|---|---|---|
| Prefill | GEMM（矩阵×矩阵） | 高：多个输入 Token 共享权重 | Compute-bound，算力 |
| 小 Batch Decode | 接近 GEMV（矩阵×向量） | 低：每轮 Token 少但仍要读权重 | Memory-bound，显存带宽 |

### 算术强度

$$
AI=\frac{\text{FLOPs}}{\text{访问数据量（Bytes）}}
$$

AI 高，容易受算力限制；AI 低，容易受带宽限制。Roofline 上限可简化为：

$$
P_{actual}\leq\min(P_{peak}, BW\times AI)
$$

Prefill 的多个 Token 可以复用权重，AI 通常较高；小 Batch Decode 处理 Token 少，却需要读取大量权重与历史 KV，AI 通常较低。

## 7. GPU 为什么是 LLM 推理主力

Transformer 包含 Q/K/V 投影、Attention、FFN、输出层等大量矩阵乘法。GPU 能以高并行度执行这些规则运算，并通过 Tensor Core、低精度、高带宽显存和成熟软件栈提高吞吐。

但要区分阶段：Prefill 更看重 GPU 峰值算力；小 Batch Decode 更看重显存带宽与数据复用。不是 GPU 的所有推理工作都只由“算力”决定。

## 8. 典型优化方向

- Prefill：FlashAttention、Tensor Core、低精度、Kernel Fusion、Chunked Prefill、Prefix Caching、Tensor Parallelism。
- Decode：KV Cache、Continuous Batching、PagedAttention、权重量化、KV Cache 量化、GQA/MQA、Speculative Decoding、CUDA Graph。

## 9. 算例：14 GB 权重为什么不等于运行显存？

7B 稠密模型约有 70 亿个参数。用 FP16 存储，每个数占 2 字节，权重约 14 GB。它们通常常驻显存，**每轮读取权重不是每轮重新从硬盘加载**，而是计算单元需要从显存取得数据。

- **能否装下？** 运行显存还要容纳 [[LLM推理笔记#3. KV Cache|KV Cache]]、临时激活和框架工作区。24 GB 显存能放下权重，不保证能跑任意长的上下文。
- **能跑多快？** 假设单请求每步从显存读 14 GB 权重，带宽为 2000 GB/s。仅这部分传输至少要 14 ÷ 2000 = 0.007 秒，即 7 ms。只看权重带宽，理想上限约 143 token/s，不是实测速度。

### 用 Roofline 判断瓶颈

硬件拐点 $I^*=P_{peak}/BW$。假设同一精度下峰值为 100 TFLOP/s、显存带宽为 2000 GB/s，拐点就是 50 FLOP/Byte。任务的 AI 低于 50 时，带宽给出的上限更低；高于 50 时，算力给出的上限更低。分母要用实际读写的字节数，不是已占用的显存容量。

> [!question]- 自测：A 卡算力 100 TFLOP/s、带宽 2000 GB/s；B 卡算力 200 TFLOP/s、带宽 1000 GB/s。选哪张？
> 长输入 Prefill 若受算力限制，选 B；单请求 Decode 若受带宽限制，选 A。增加并发可以摊薄每个 Token 的权重读取成本，但历史 KV 仍要分别读取。

## 10. 速记

> CPU 追求单任务低延迟；GPU 追求大量任务高吞吐。矩阵乘法规则、重复、并行度高，所以适合 GPU。Prefill 是多个 Token 复用权重，通常缺算力；小 Batch Decode 是少量 Token 反复搬运大量权重和 KV，通常缺带宽。
