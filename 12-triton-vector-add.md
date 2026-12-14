# Triton 入门：用 Python 编写第一个 GPU Kernel

关键词：Triton · JIT · Program Instance · tl.arange · Masked Load · Kernel Fusion

上一节我们学习了 Tensor Core、WMMA 和 `mma.sync`，并用 CUDA C++ 实现了一个 Warp 级矩阵乘法。

今天开始学习 **Triton**：一种面向 GPU Kernel 的 Python 风格编程语言和编译器。它让我们能够在不手动管理每个 CUDA Thread 的情况下，编写具有高性能潜力的 GPU Kernel。

今天的学习目标是：理解 Triton 与 CUDA 的执行模型差异，写出第一个可运行的 Triton Kernel，并理解它如何服务于 LLM 推理中的 Kernel Fusion。

## 一、Triton 与 CUDA 最重要的区别（2 分钟）

先看同一个向量加法：

$$
Z[i]=X[i]+Y[i]
$$
CUDA C++ 通常这样写：

```cpp
__global__ void add(
    const float* x, const float* y,
    float* z, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
        z[i] = x[i] + y[i];
}
```

**这里的 Kernel 函数描述的是单个 Thread 要做什么。**

Triton 则采用不同的抽象：一个 Program Instance 负责处理一块逻辑数据（Tile）。

```python
@triton.jit
def add_kernel(X, Y, Z, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)

    mask = offsets < N
    x = tl.load(X + offsets, mask=mask, other=0.0)
    y = tl.load(Y + offsets, mask=mask, other=0.0)

    tl.store(Z + offsets, x + y, mask=mask)
```

注意 `offsets` 不再是一个普通整数，而是一组索引，`x`、`y` 也代表逻辑向量。

| CUDA 概念 | Triton 对应抽象 |
|--------|--------|
| `blockIdx.x` | `tl.program_id(0)` |
| `threadIdx.x` | 不需要直接逐线程编写 |
| 每 Thread 处理一个元素 | 每 Program 处理一个 Tile |
| `if (i < N)` | 向量化的 `mask` |
| 显式组织线程内计算 | 编译器映射到 GPU 线程和指令 |

这里有一个重要细节：**Triton 的 `BLOCK` 是每个 Program 处理的逻辑元素数量，不是 CUDA Block 的物理线程数。**

例如 `BLOCK=256`、`num_warps=4`，并不意味着每个 Program 启动 256 个线程。通常是由 4 个 Warp（128 个线程）协作处理 256 个逻辑元素，具体映射由编译器决定。

Triton 并没有绕过 GPU 的 SIMT、Warp、Register 或 Shared Memory；它只是让编译器承担了更多低层映射工作。

## 二、理解 program\_id 与 tl.arange（2 分钟）

假设有一个长度为 1000 的数组，每个 Triton Program 处理 256 个元素。

所需 Program 数量为：

$$
\left\lceil \frac{1000}{256}\right\rceil=4
$$
| Program | 逻辑索引 | 有效元素数 |
|---:|---:|---:|
| 0 | 0–255 | 256 |
| 1 | 256–511 | 256 |
| 2 | 512–767 | 256 |
| 3 | 768–1023 | 232 |

最后一个 Program 的尾部 24 个位置需要遮罩。

这段代码：

```python
offsets = pid * BLOCK + tl.arange(0, BLOCK)
```

在 Program 3 中会得到：

```text
[768, 769, 770, ..., 1023]
```

但数组只到 `999`，因此后面 24 个索引无效。

此时：

```python
mask = offsets < N
```

生成一组 Boolean，标记哪些元素可以访问。

配合：

```python
tl.load(X + offsets, mask=mask, other=0.0)
```

无效 Lane 不会执行对应的内存读取，而是得到 `0.0`。`tl.store` 也需要使用相同的边界 Mask，避免越界写入。

这和 CUDA 中每线程进行边界判断的目的相同，只是 Triton 采用向量化的表达方式。

## 三、NVIDIA GPU 实验：运行第一个 Triton Kernel（3 分钟）

实验需要 NVIDIA GPU、兼容的 CUDA 驱动、CUDA 版 PyTorch 和 Triton。建议使用 Linux 或支持 GPU 的 WSL 环境。

Triton 官方提供 PyPI 安装方式；PyTorch 请使用与系统驱动兼容的 CUDA 版本。

```bash
# 先按 PyTorch 官网安装兼容的 CUDA 版本
pip install triton

python -c "import torch, triton; print(torch.cuda.is_available(), triton.__version__)"
```

下面是完整的 Python 脚本，保存为 `triton_add.py`。

```python

import torch
import triton
import triton.language as tl
import triton.testing

@triton.jit
def add_kernel(X, Y, Z, N, BLOCK: tl.constexpr):
    # 当前 Program Instance 的 ID
    pid = tl.program_id(axis=0)

    # 每个 Program 处理 BLOCK 个元素
    offsets = pid * BLOCK + tl.arange(0, BLOCK)

    # 防止末尾越界
    mask = offsets < N

    x = tl.load(X + offsets, mask=mask, other=0.0)
    y = tl.load(Y + offsets, mask=mask, other=0.0)

    result = x + y

    tl.store(Z + offsets, result, mask=mask)

def launch(x, y, z, block):
    n = x.numel()
    grid = (triton.cdiv(n, block),)

    add_kernel[grid](
        x, y, z, n,
        BLOCK=block,
        num_warps=4
    )

def main():
    assert torch.cuda.is_available(), "NVIDIA CUDA GPU required"

    torch.manual_seed(42)

    # 测试不能整除 BLOCK 的情况
    for n in [1000, 1 << 22]:
        x = torch.randn(n, device="cuda")
        y = torch.randn(n, device="cuda")
        z = torch.empty_like(x)

        launch(x, y, z, 256)

        # GPU 计算结果与 PyTorch 对比
        torch.testing.assert_close(z, x + y)
        print(f"N={n}: PASS")

    # 测试 BLOCK 对性能的影响
    print("\nBenchmark:")
    for block in [128, 256, 512, 1024]:
        launch(x, y, z, block)  # Warmup / JIT 编译

        ms = triton.testing.do_bench(
            lambda: launch(x, y, z, block)
        )

        print(f"BLOCK={block:4d}: {ms:.4f} ms")

if __name__ == "__main__":
    main()
```

运行：

```bash
python triton_add.py
```

正确性部分应该输出：

```text
N=1000: PASS
N=4194304: PASS
```

后面四组时间需要由你的 GPU 实测，不能预先假定最优 Block Size。

### 为什么要先 Warmup？

Triton 使用 JIT（Just-In-Time）编译。首次遇到某个新的编译配置时，需要把 Triton 程序编译成 GPU 能执行的代码。

如果把首次编译的时间算进 Kernel 执行时间，结果就会失真。

官方 Triton 教程也使用 `triton.testing.do_bench` 来测量不同配置的性能。

### 如何分析结果？

先比较四种 Block Size。如果 `BLOCK=1024` 比 `BLOCK=256` 更慢，不代表 Triton 出了问题。

你已经知道，Tile Size 会影响并行粒度、寄存器使用、Warp 工作量及实际内存访问效率。Block 更大，并不一定更快。

这正是之后学习 Triton Autotuning 的基础。

## 四、没有 GPU：用 Python 模拟 Triton 执行（1 分钟）

下面不依赖 PyTorch、CUDA 或 Triton。我们只模拟 Program Instance、Offset 和 Mask 的计算过程。

```python

N = 1000
BLOCK = 256

program_count = (N + BLOCK - 1) // BLOCK

output = [None] * N
x = list(range(N))
y = [10] * N

for pid in range(program_count):
    offsets = [
        pid * BLOCK + i
        for i in range(BLOCK)
    ]

    mask = [offset < N for offset in offsets]

    for offset, valid in zip(offsets, mask):
        if valid:
            output[offset] = x[offset] + y[offset]

print("Programs:", program_count)
print("Last program valid:", N - 3 * BLOCK)
print("Correct:", output == [
    x[i] + y[i] for i in range(N)
])
```

预期：

```text
Programs: 4
Last program valid: 232
Correct: True
```

虽然这里是 CPU 串行执行，但它模拟的索引与边界处理逻辑和 GPU 版一致。

## 五、真实工程场景：LLM Kernel Fusion（1 分钟）

Triton 在 LLM 推理中的一个重要应用是 **Kernel Fusion（算子融合）**。

假设某个网络模块需要执行：

$$
Y=\operatorname{ReLU}(X+R)
$$
其中 R 是 Residual Connection（残差连接）的输入。

使用普通 PyTorch Eager 执行：

```python
tmp = x + residual
y = torch.relu(tmp)
```

这通常对应两个独立的 GPU Kernel。

第一个 Kernel 读取 X、R，生成临时 Tensor；第二个 Kernel 读取临时 Tensor，执行 ReLU，再写入最终输出。

但是在 Triton 中，我们可以直接把前面的加法 Kernel 修改为：

```python
x = tl.load(X + offsets, mask=mask, other=0.0)
r = tl.load(Y + offsets, mask=mask, other=0.0)

result = tl.maximum(x + r, 0.0)

tl.store(Z + offsets, result, mask=mask)
```

这样就可以把残差加法和 ReLU 融合到同一个 Kernel 中，避免物化中间 Tensor。

以 FP32、每个输入元素只处理一次为例，理想的逻辑内存流量是：

| 实现 | 逻辑数据流量 / 元素 |
|--------|--------|
| PyTorch Eager 两个 Kernel | 20 Bytes |
| Triton 融合 Kernel | 12 Bytes |
| 减少的逻辑数据流量 | 40% |

这不代表一定能加速 40%。Cache、Kernel Launch、PyTorch `torch.compile` 的自动融合、张量形状都会影响实际结果。Triton 的优势在于允许你显式控制这种融合与数据访问逻辑。

在 Transformer 中，类似思想也用于融合 Residual Add、Normalization、Activation 和部分 Attention 操作。

## 六、自测题（1 分钟）

假设向量长度 `N=1025`，Triton Kernel 设置 `BLOCK=256`。

**需要启动多少个 Program Instance？最后一个 Program 有多少个有效元素？**

A. 4 个 Program，最后 1 个有效元素

B. 5 个 Program，最后 1 个有效元素

C. 5 个 Program，最后 256 个有效元素

D. 4 个 Program，最后 256 个有效元素

<details>
<summary>答案与解析</summary>

B。⌈1025/256⌉ = 5，前四块覆盖 1024 个元素，最后一块只覆盖一个。

</details>

## 本节总结

今天最关键的转变是：**从 CUDA 的 Thread-centric 编程，转向 Triton 的 Tile-centric 编程。**

你现在已经理解 `program_id`、`tl.arange`、`tl.load`、`tl.store` 和 `mask` 的基本用法，并能写出第一个 GPU Kernel。

下一节（第 13 课）我们将学习 **Triton Reduction 与 Fused Softmax**，使用 `tl.max`、`tl.sum` 和 `tl.exp`，将一个 Softmax 计算融合到单个 Kernel 中。这会直接连接到后续的 Attention、FlashAttention 和 LLM 推理优化。

官方学习资料：[Triton — Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) · [Triton Installation](https://triton-lang.org/main/getting-started/installation.html) · [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/)
