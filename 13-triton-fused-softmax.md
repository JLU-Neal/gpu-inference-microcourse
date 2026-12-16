# Triton Reduction 与 Fused Softmax：如何把五个算子融合成一个 Kernel？

关键词：Reduction · Kernel Fusion · Numerical Stability · tl.max · tl.sum · tl.exp

上一节我们学习了 Triton 的基本编程模型，通过 `program_id`、`tl.arange`、`tl.load` 和 `tl.store` 实现了向量加法。

但向量加法有一个特点：每个元素的计算都是独立的。

今天我们开始处理一种更复杂的计算：**一个元素的输出依赖其他所有元素的输入。**

我们将使用 Triton 实现 Fused Softmax。这是理解 Attention 和 FlashAttention 非常重要的一节。

## 一、什么是 Reduction？（2 分钟）

在 GPU 编程中，Reduction（归约）是指将多个输入元素通过某种运算合并成更少的输出元素。

例如：

```python
x = [1, 3, 5, 7]

sum(x)  # 16
max(x)  # 7
```

CPU 可以通过循环逐个累加。但 GPU 可以利用并行计算，通过 Tree Reduction（树形归约）减少计算的依赖深度。

**8 个元素的并行求和**

第一轮并行执行 4 次加法，第二轮执行 2 次，第三轮执行 1 次。

对于 1024 个元素：

| 指标 | 串行求和 | 理想树形归约 |
|--------|--------|--------|
| 总加法次数 | 1023 | 1023 |
| 计算依赖深度 | 1023 | 10 |
| 时间复杂度（依赖深度） | O(N) | O(log N) |

注意，并行归约没有减少数学运算总量，而是缩短了 Critical Path（关键依赖路径）。实际耗时还取决于硬件资源、线程通信和同步开销。

在 CUDA 中，你可以使用 Shared Memory、`__syncthreads()` 或 `__shfl_down_sync()` 实现归约。

而在 Triton 中，只需要：

```python
total = tl.sum(x, axis=0)
maximum = tl.max(x, axis=0)
```

编译器负责生成适合目标 GPU 和数据布局的归约实现。

## 二、Softmax 为什么需要 Reduction？（2 分钟）

Softmax 的数学公式：

$$
y_i=\frac{e^{x_i}}{\sum_{j=1}^{N}e^{x_j}}
$$
它将一组实数转换为一组非负、总和为 1 的数值。

在 Transformer Attention 中，我们会对 Attention Scores 执行 Softmax，将分数转换为对不同 Token 的注意力权重。

但是直接计算指数存在一个问题：**Floating-Point Overflow（浮点数溢出）**。

假设：

```python
x = [1000, 1001, 1002]
```

直接计算 `exp(1000)` 就会溢出。

解决方法是利用 Softmax 对整体平移的不变性：

$$
m=\max_j(x_j)
$$
$$
\boxed{y_i=\frac{e^{x_i-m}}{\sum_j e^{x_j-m}}}
$$
减去最大值之后，所有有效指数的输入都不大于零，避免了指数运算的上溢。

以 `[1, 2, 3]` 为例，减去最大值后为 `[-2, -1, 0]`。给每个输入都加 1000，减去新的最大值后仍然是这三个数，因此 Softmax 结果相同。

因此，一个数值稳定的 Softmax 包含五个主要操作：

`Max → Subtract → Exp → Sum → Divide`

其中 Max 和 Sum 都属于 Reduction，而其他三个属于 Element-wise Operation（逐元素运算）。

## 三、Kernel Fusion 到底优化了什么？（1 分钟）

假设我们直接使用 PyTorch Eager 编写 Softmax：

```python
def naive_softmax(x):
    m = x.max(dim=1, keepdim=True).values
    z = x - m
    e = torch.exp(z)
    s = e.sum(dim=1, keepdim=True)
    return e / s
```

这通常会启动多个 GPU Kernel，并物化多个中间 Tensor。

**未融合实现**

Global Memory

Output

**Fused Softmax**

Global Memory

Single Kernel

尽可能保留在片上存储

Output

假设输入矩阵形状为 `[4096, 1024]`，使用 FP32，忽略额外的索引输出、Cache 和其他硬件开销。

设矩阵有 `M` 行、`N` 列。按这段朴素实现的五步分别计数，未融合版逻辑上读取 `5MN + 2M` 个元素、写入 `3MN + 2M` 个元素；理想融合版只需读取 `MN` 个输入、写入 `MN` 个输出。

| FP32 逻辑读写合计 | 元素数 | 本例 |
|---|---:|---:|
| 未融合 | 8MN + 4M | 128.0625 MiB |
| 理想融合 | 2MN | 32 MiB |

这是简化的逻辑 Global Memory 读写量，不是实测 HBM 流量。

Fused Softmax 理论上可以减少约 75% 的逻辑数据流量，同时减少 Kernel Launch 次数。

这也是 Triton 官方 Fused Softmax 教程采用的优化思路。其效果尤其适用于能够有效容纳在 GPU 片上存储资源中的矩阵行。

需要区分的是，PyTorch 原生的 `torch.softmax()` 本身就有专门优化的 Kernel，并不是上面这种朴素实现。

## 四、NVIDIA GPU 实验：实现 Fused Softmax（3 分钟）

这次我们让一个 Triton Program Instance 负责矩阵的一整行。

对于形状为 `[4096, 1000]` 的矩阵：

- 启动 4096 个 Program Instance。
- 每个 Program 处理一行。
- 每行有 1000 个有效元素。
- `BLOCK` 设置为 1024，剩余 24 个元素使用 Mask 处理。

将以下代码保存为 `fused_softmax.py`，沿用上一节的 PyTorch 和 Triton 环境。

```python

import torch
import triton
import triton.language as tl
import triton.testing

@triton.jit
def softmax_kernel(X, Y, N, BLOCK: tl.constexpr):
    # 一个 Program 负责一行
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK)
    offsets = row * N + cols
    mask = cols < N

    # 1. 加载整行，无效位置填充负无穷
    x = tl.load(
        X + offsets,
        mask=mask,
        other=-float("inf")
    ).to(tl.float32)

    # 2. Reduction: 计算最大值
    m = tl.max(x, axis=0)

    # 3. 数值稳定的指数运算
    e = tl.exp(x - m)

    # 4. Reduction: 计算分母
    s = tl.sum(e, axis=0)

    # 5. 归一化
    y = e / s

    # 6. 仅写回有效位置
    tl.store(Y + offsets, y, mask=mask)

def launch(x, y):
    M, N = x.shape
    block = triton.next_power_of_2(N)

    softmax_kernel[(M,)](
        x, y, N,
        BLOCK=block,
        num_warps=4
    )

def naive_softmax(x):
    m = x.max(dim=1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=1, keepdim=True)

def main():
    torch.manual_seed(42)

    x = torch.randn(
        4096, 1000,
        device="cuda",
        dtype=torch.float32
    )
    y = torch.empty_like(x)

    # Warmup / JIT
    launch(x, y)

    # 验证正确性
    ref = torch.softmax(x, dim=1)
    torch.testing.assert_close(
        y, ref, atol=1e-6, rtol=1e-4
    )

    print("Correctness: PASS")
    print("First row sum:", y[0].sum().item())

    # 比较三种实现
    cases = {
        "Naive PyTorch": lambda: naive_softmax(x),
        "Torch Softmax": lambda: torch.softmax(x, dim=1),
        "Triton Fused": lambda: launch(x, y)
    }

    for name, fn in cases.items():
        ms = triton.testing.do_bench(fn)
        print(f"{name:16s}: {ms:.4f} ms")

if __name__ == "__main__":
    main()
```

运行：

```bash
python fused_softmax.py
```

正确性部分预期输出：

```text
Correctness: PASS
First row sum: 1.0
```

由于浮点数精度，第二行也可能输出非常接近 1 的数值。三种实现的耗时需要实际测量。

### 为什么 Mask 要填充负无穷，而不是 0？

这是今天代码中最值得注意的细节。

上一节向量加法使用：

```python
other=0.0
```

但今天使用：

```python
other=-float("inf")
```

因为 Softmax 不仅涉及读取，还需要对所有逻辑元素进行 Reduction。

$$
e^{-\infty}=0
$$
填充负无穷之后，无效元素既不会改变有限有效元素的最大值，也不会增加指数求和的分母。

如果直接填充 0，则这些位置也会参与计算，污染 Softmax 的结果。

**假设有效输入为 \[1, 2, 3\]，但 BLOCK = 4**

| 尾部填充值 | 减去最大值 3 后取指数 | 分母 | 写回的前三项概率之和 |
|---|---|---:|---:|
| 负无穷（正确） | 0.135335、0.367879、1、0 | 1.503215 | 1.000000 |
| 0（错误） | 0.135335、0.367879、1、0.049787 | 1.553002 | 0.967941 |

错误填充产生了额外的 0.0498，导致分母偏大。即使最终不写回这个位置，其他有效元素的结果也已经受到影响。

**实验限制：** 这个教学版本假设输入为连续存储的二维矩阵、每行至少有一个元素且输入值有限，并采用一个 Program 处理整行的策略。它不是支持任意形状和 Attention Mask 的生产级 Softmax。`tl.exp` 也采用近似指数运算，因此应使用误差容限验证结果。

代码未在真实 NVIDIA GPU 上实测，性能数据需要以你的运行结果为准。此外，Triton 版本预分配了输出 Tensor，而 PyTorch 版本包含输出分配行为，因此这里的 Benchmark 主要用于教学对比，并非严格控制变量的性能测试。

## 五、无需 GPU 的替代练习（1 分钟）

使用 Python 标准库模拟 Mask 和 Reduction。

```python

import math

def softmax(x, block, padding):
    padded = x + [padding] * (block - len(x))

    m = max(padded)
    e = [math.exp(v - m) for v in padded]
    s = sum(e)

    return [v / s for v in e[:len(x)]]

x = [1, 2, 3]

for padding in [-math.inf, 0]:
    result = softmax(x, 4, padding)

    print("Padding:", padding)
    print("Result:", [round(v, 4) for v in result])
    print("Sum:", round(sum(result), 4))
```

预期输出：

```text
Padding: -inf
Result: [0.09, 0.2447, 0.6652]
Sum: 1.0

Padding: 0
Result: [0.0871, 0.2369, 0.6439]
Sum: 0.9679
```

你可以进一步将输入修改为 `[1001, 1002, 1003]`，验证减去最大值之后，正确的 Softmax 结果仍然保持不变。

## 六、真实工程场景：FlashAttention 为什么还要进一步融合？（1 分钟）

回顾 Transformer Attention 的计算公式：

$$
S=\frac{QK^T}{\sqrt{d_k}}
$$
$$
P=\operatorname{Softmax}(S)
$$
$$
O=PV
$$
我们今天实现的 Fused Softmax，优化的是中间的第二步。

但如果 Sequence Length 很长，Attention Score 矩阵本身就会非常大。

Batch Size = 1、32 个 Attention Heads、FP16 时，完整 Score 矩阵占 `32 × N × N × 2` 字节。

| 序列长度 N | 每个 Head | 32 个 Head |
|---:|---:|---:|
| 1024 | 2 MiB | 64 MiB |
| 4096 | 32 MiB | 1 GiB |
| 8192 | 128 MiB | 4 GiB |
| 32768 | 2 GiB | 64 GiB |

矩阵面积随 Sequence Length 的平方增长。这里仅计算完整 Score 矩阵的存储量，不包含权重、KV Cache 或其他中间结果。

当 Sequence Length 为 8192 时，仅完整物化 32 个 Head 的 FP16 Attention Score 就需要 4 GiB。

FlashAttention 的思路更加激进：**能否连完整的 Attention Score 和 Softmax Probability 矩阵都不写入 Global Memory？**

**普通 Attention**

QKᵀ

Global Memory: S

Softmax

Global Memory: P

PV

**FlashAttention**

QKᵀ Tile

Online Softmax

PV Tile

分块计算与累加

Output

但是，这里有一个很大的数学难题：

Softmax 的分母需要知道整行所有元素的指数和。如果我们每次只读取一小块数据，怎么能够计算出正确的全局 Softmax？

答案就是下一节要学习的 **Online Softmax**。

## 七、自测题

一个 Triton Softmax Kernel 需要处理长度为 1000 的向量，但 `BLOCK=1024`。

开发者对多出来的 24 个元素执行 `tl.load(..., mask=mask, other=0.0)`，并在最终 `tl.store()` 时使用正确的 Mask。

**这种实现是否正确？**

A. 正确，因为无效元素不会被写回

B. 正确，因为 0 是加法的单位元

C. 错误，因为无效元素经过 exp 后仍会影响分母，也可能影响最大值

D. 错误，因为 Triton 不支持长度为 1000 的输入

<details>
<summary>答案与解析</summary>

C。零填充参与 `max` 与 `sum(exp(...))`，改变归一化；只遮罩写回不够。

</details>

## 本节总结

| 核心概念 | 需要掌握的知识 |
|--------|--------|
| Reduction | 利用并行归约缩短计算依赖路径 |
| Numerical Stability | Softmax 减去最大值，避免指数溢出 |
| Mask &amp; Padding | 无效元素不能污染归约结果 |
| Kernel Fusion | 减少中间 Tensor 物化和数据搬运 |
| Fused Softmax | 为理解 FlashAttention 建立基础 |

今天最重要的工程思想是：**GPU 优化不仅可以改变计算的执行方式，还可以利用数学性质重新组织计算过程，从而减少数据移动。**

**下一节（第 14 课）：Online Softmax 与 FlashAttention 的数学基础。**

我们将推导如何在不知道全局最大值的情况下，一边分块读取数据，一边动态修正最大值和指数累加结果，最终得到正确的 Softmax。这是从普通 GPU Kernel 优化进入现代 LLM Attention 推理优化的关键一步。

官方参考资料：[Triton Tutorial — Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
