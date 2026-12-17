# GPU 内存层级：为什么计算很快，却还要等数据？

关键词：Register · Shared Memory · L1/L2 Cache · HBM · Memory-Bound

前两节我们已经学习了 CPU/GPU 架构差异，以及 SIMD、SIMT、Warp 和 `__ballot_sync()`。

今天继续深入一个与 LLM 推理性能直接相关的话题：

**GPU 的计算单元很快，但如果数据不能及时送到计算单元，再高的 TFLOPS 也发挥不出来。**

学完本节，你将能够理解 GPU 的主要内存层级、数据访问开销，以及为什么 LLM 推理优化经常围绕减少内存读写展开。

## 一、GPU 内存层级是什么？（3 分钟）

可以把 GPU 想象成一座拥有大量工人的工厂。

- Register（寄存器）是工人手边的工具，访问非常快。
- Shared Memory（共享内存）是工作小组共用的物料台。
- L1/L2 Cache（缓存）保存最近使用、可能再次使用的数据。
- HBM / Device DRAM（显存）则是容量很大的仓库。

NVIDIA GPU 内存层级示意

**Registers**

线程私有，低延迟

**Shared Memory / L1**

SM 本地的存储资源

**L2 Cache**

GPU 多个 SM 共享

**HBM / Device DRAM**

大容量、高总带宽、较高访问延迟

概念示意，非实际硬件连线图。Registers 和 Shared Memory 不属于 L1/L2 的逐级缓存链；L1 与 Shared Memory 在一些 NVIDIA 架构上共用部分片上存储资源。

| 存储类型 | 主要作用 | 管理方式 |
|--------|--------|--------|
| Registers | 保存线程局部变量 | 编译器分配 |
| Shared Memory | Block 内线程共享数据 | Kernel 显式使用 |
| L1 Cache | 缓存部分访存数据 | 主要由硬件管理 |
| L2 Cache | 为多个 SM 提供共享缓存 | 主要由硬件管理 |
| HBM / DRAM | 保存模型权重、激活值等大数据 | 程序分配显存，硬件负责访问 |

这里有两个重要细节。

**第一，访问速度与存储容量往往存在权衡。** 片上存储低延迟，但容量有限；显存容量和总带宽更大，但单次访问延迟通常更高。

**第二，HBM 的高带宽并不等于低延迟。** 大量并发请求可以充分利用它的吞吐能力，但单个线程等待一次显存读取，仍可能经历很长的延迟。

在 CUDA 编程模型中，Shared Memory 是 Block 级资源，而 L2 Cache 在 GPU 的多个 SM 之间共享。还有一个容易误解的概念：CUDA 的 **Local Memory** 虽然逻辑上属于单个线程，但通常位于设备内存中，并不等于片上寄存器。

## 二、为什么数据复用如此重要？（2 分钟）

假设我们有一个长度为 1024 的数组，需要对每个元素及左右相邻元素求和：

$$
Y[i]=X[i-1]+X[i]+X[i+1]
$$
越界位置视为零。这是一种简单的 Stencil 计算。

最直接的 CUDA 实现：

```cpp
__global__ void stencilGlobal(
    const float* x, float* y, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        float a = i > 0 ? x[i - 1] : 0.0f;
        float b = x[i];
        float c = i + 1 < n ? x[i + 1] : 0.0f;
        y[i] = a + b + c;
    }
}
```

观察数据访问：线程 10 需要读取 `X[9]、X[10]、X[11]`，线程 11 则需要 `X[10]、X[11]、X[12]`。

这两个线程读取了重复的数据。

相邻线程的数据复用

线程 10 读取 X\[9–11\] 线程 11 读取 X\[10–12\]

蓝色为两个线程都会读取的元素。重复读取可以被硬件 Cache 缓解，也可以由程序显式组织复用。

如果使用 Shared Memory，我们可以让一个 Block 的线程协作，先把需要的一段数组搬到片上存储，再重复使用。

例如一个有 256 个线程的 Block，只需要为这一段加载 256 个中心元素和最多 2 个边界元素，就可以算出 256 个输出。

| 1024 个元素 | Global 版本 | Shared 版本 |
|--------|--------|--------|
| 源码层面全局读取元素次数 | 3070 | 1030 |
| 每次输出的加法 | 2 次 | 2 次 |
| 额外 Block 同步 | 无 | 有 |

这里比较的是逻辑读取次数，**不是实际 HBM 访问次数**。因为 L1/L2 Cache 可能已经复用了那些数据，Shared Memory 版本不一定更快。这也是性能测试不可替代的原因。

## 三、CUDA 实验：使用 Shared Memory（3 分钟）

下面实现优化版本。它将每个 Block 的输入 Tile 先存入 Shared Memory，再执行计算。

```cpp

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

constexpr int B = 256;

__global__ void stencilShared(
    const float* x, float* y, int n
) {
    __shared__ float tile[B + 2];

    int t = threadIdx.x;
    int i = blockIdx.x * B + t;

    // 每个线程加载一个中心元素
    tile[t + 1] = i < n ? x[i] : 0.0f;

    // 左右边界由特定线程负责
    if (t == 0)
        tile[0] = i > 0 ? x[i - 1] : 0.0f;

    if (t == B - 1)
        tile[B + 1] = i + 1 < n
                    ? x[i + 1] : 0.0f;

    // 等待整个 Block 加载完成
    __syncthreads();

    if (i < n) {
        y[i] = tile[t] + tile[t + 1] + tile[t + 2];
    }
}

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    constexpr int N = 259; // 第二个 Block 只有 3 个有效输出
    float *x, *y;

    check(cudaMallocManaged(&x, N * sizeof(float)));
    check(cudaMallocManaged(&y, N * sizeof(float)));

    for (int i = 0; i < N; ++i) {
        x[i] = float(i % 17 - 8);
        y[i] = std::numeric_limits<float>::quiet_NaN();
    }

    stencilShared<<<(N + B - 1) / B, B>>>(x, y, N);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    for (int i = 0; i < N; ++i) {
        const float expected =
            (i > 0 ? x[i - 1] : 0.0f) + x[i]
            + (i + 1 < N ? x[i + 1] : 0.0f);
        if (!std::isfinite(y[i]) || y[i] != expected) {
            std::fprintf(stderr, "y[%d]: expected %.1f, got %.1f\n",
                         i, expected, y[i]);
            check(cudaFree(x));
            check(cudaFree(y));
            return EXIT_FAILURE;
        }
    }

    std::printf("y[0] = %.1f\n", y[0]);
    std::printf("y[255] = %.1f\n", y[255]);
    std::printf("y[256] = %.1f\n", y[256]);
    std::printf("y[258] = %.1f\n", y[258]);
    check(cudaFree(x));
    check(cudaFree(y));
    std::printf("Validation passed: %d outputs\n", N);
}
```

**运行命令**

```bash
nvcc -O2 stencil.cu -o stencil
./stencil
```

**预期输出**

```text
y[0] = -15.0
y[255] = -7.0
y[256] = -21.0
y[258] = -11.0
Validation passed: 259 outputs
```

变动的输入能暴露相邻元素取错的问题；全量校验能发现打印样本之外的错误。这里是可精确表示的小整数，所以可以直接比较浮点值。

### 这里有哪些新知识？

`__shared__ float tile[B + 2]` 声明了 Block 内共享的数组。它包含 256 个中心元素和两个 Halo（边界元素）。

`__syncthreads()` 是一个 Block 级同步屏障，确保所有线程完成加载之后，才能读取邻居放入 Shared Memory 的数据。

注意：不能把 `__syncthreads()` 随意放到只有部分线程进入的条件分支中，否则可能导致无法正确同步。这里把它放在所有线程都会经过的位置。第二个 Block 只有 3 个线程写输出，但完整 Block 仍执行加载与同步，无效中心位置先填 0，再用 `i < n` 保护写回。

## 四、无 GPU 替代练习（1 分钟）

在 Python 中模拟两种实现的逻辑读取次数：

```python

N = 1024
B = 256

# 原始算法：每个元素读取自己和相邻元素
naive_loads = 0
for i in range(N):
    naive_loads += 1
    naive_loads += int(i > 0)
    naive_loads += int(i + 1 < N)

# Shared Memory Tiling：
# 每个 Block 加载自己的 Tile 和边界
tiled_loads = 0
for start in range(0, N, B):
    end = min(start + B, N)
    tiled_loads += end - start
    tiled_loads += int(start > 0)
    tiled_loads += int(end < N)

print("Naive:", naive_loads)
print("Tiled:", tiled_loads)
```

预期输出分别是 `3070` 和 `1030`。

思考一下：如果把 B 从 256 改成 128，逻辑加载次数会变多还是变少？

答案是变多，因为 Tile 数量增加，需要重复加载更多边界元素。但这不意味着增大 B 一定能提升真实 GPU 性能，因为还会受到寄存器、共享内存容量和 Occupancy 等因素制约。

## 五、真实工程场景：FlashAttention（1 分钟）

今天的原理，正是理解 FlashAttention 的重要基础。

传统的朴素 Attention 实现：

$$
S=QK^T,\quad P=\operatorname{softmax}(S),\quad O=PV
$$
可能把较大的中间矩阵写入显存，然后在后续计算中重新读取。

FlashAttention 的核心思想是使用 **Tiling（分块）** 和在线 Softmax，让数据尽可能在片上存储中被处理和复用，减少 HBM 读写，不必完整物化 Attention Score 矩阵。

朴素 Attention

HBM 中间矩阵

更多中间数据读写

FlashAttention

片上 Tile 运算

减少 HBM 数据搬运

它说明了一个很重要的 GPU 工程原则：**减少数据移动，有时比减少计算指令更有价值。**

## 六、自测题（1 分钟）

**为什么把数据搬到 Shared Memory 后，Kernel 仍然可能比直接访问 Global Memory 更慢？**

A. Shared Memory 一定位于 HBM 中

B. 加载和同步有额外开销，原始数据也可能已被 Cache 复用

C. Shared Memory 不能在同一 Block 的线程间共享

D. GPU 不能同时使用 Shared Memory 和 Registers

<details>
<summary>答案与解析</summary>

B。搬运和同步有开销，缓存也可能已经消除了部分重复读取。

</details>

## 本节总结

今天最重要的概念是：GPU 性能同时受到**计算吞吐、内存带宽和数据访问模式**的约束。

你已经能够读懂一个简单的 Shared Memory Kernel，并理解为什么数据复用会影响性能。

**下一节（第 04 课）** 我们将研究 Memory Coalescing（合并访存），通过一个具体的 CUDA 实验解释：为什么两个 Warp 即使都读取 32 个 float，仅仅因为地址排列方式不同，就可能产生差异很大的内存访问开销。

参考资料：[NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) · [FlashAttention 原论文](https://arxiv.org/abs/2205.14135)
