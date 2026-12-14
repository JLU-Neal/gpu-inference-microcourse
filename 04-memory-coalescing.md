# Memory Coalescing：为什么相邻线程应该访问相邻内存？

上一节我们了解了 Register、Shared Memory、L1/L2 Cache 和 HBM，并学习了如何通过 Shared Memory 减少重复读取。

今天研究另一个关键问题：

**即使两个 Warp 都读取 32 个 `float`，它们产生的内存访问开销也可能相差 8 倍。**

这就是 Memory Coalescing（合并访存）要解决的问题。

## 一、为什么 GPU 要合并访存？（2 分钟）

假设一个 Warp 有 32 个线程，每个线程需要读取一个 `float`，即 4 Bytes。

一共需要：

$$
32\times4=128\text{ Bytes}
$$
但 GPU 的内存子系统并不是对每个 4 Bytes 需求都单独搬运 4 Bytes。

在 NVIDIA Compute Capability 6.0 及以上架构的常见 Global Memory 访问模型中，Warp 的访存请求会合并成覆盖目标地址所需的 **32-byte Sector**。

### 情况 A：连续访问（Coalesced）

```cpp
float value = input[tid];
```

Warp 内 Thread 0–31 分别读取 `input[0]` 到 `input[31]`。

32 个线程，访问连续 128 Bytes

4 个 32-byte Sector，128 Bytes 全部被利用

### 情况 B：跨步访问（Strided / Uncoalesced）

```cpp
float value = input[tid * 32];
```

这一次，Thread 0 读取 `input[0]`，Thread 1 读取 `input[32]`，Thread 2 读取 `input[64]`……

每两个线程的访问地址相差 128 Bytes，所以一个 Warp 的 32 个请求落在 32 个不同的 Sector。

32 个线程，分散到 32 个 Sector

S0–S31：每个线程分别触及一个独立的 32-byte Sector

32 个 Sector，合计 1024 Bytes，真正需要的数据只有 128 Bytes

在这个简化模型中：

| 指标 | 连续访问 | Stride = 32 |
|--------|--------|--------|
| 有效读取数据 | 128 B | 128 B |
| 触及的 32 B Sector | 4 | 32 |
| Sector 数据量 | 128 B | 1024 B |
| Sector 利用率 | 100% | 12.5% |

因此，**8 倍是这个访问模式下的 Sector 数据量差异，不代表 Kernel 一定慢 8 倍**。Cache 命中、相邻 Warp 的数据复用和访存指令的执行等因素都会影响实际耗时。

## 二、交互实验：Stride 对访存效率的影响（1 分钟）

改变相邻线程的访问间隔，观察 Sector 数量。

| Stride（float） | 触及的 32 B sector | 有效数据占比 |
|---:|---:|---:|
| 1 | 4 | 100% |
| 2 | 8 | 50% |
| 4 | 16 | 25% |
| 8 | 32 | 12.5% |
| 32 | 32 | 12.5% |

这是单个 Warp、单条 Load 指令的理想化分析，不包含跨 Warp 缓存复用和实际 HBM 事务。

你应该能观察到：当 Stride 达到 8 个 float，即相邻线程地址间隔为 32 Bytes 时，32 个线程已分别触及不同 Sector；继续增加 Stride，Sector 利用率不会进一步下降。

## 三、CUDA 实验：测量 Coalesced 与 Strided 的性能（3 分钟）

这次我们不只验证计算正确性，还要真正测量 GPU Kernel 的运行时间。

我们准备一个 $4096\times4096$ 的矩阵（64 MiB），让所有元素都执行 `+1`。两个 Kernel 处理的数据总量完全相同，仅改变线程访问内存的顺序。

### 两种访问模式

矩阵采用 Row-Major（行优先）存储

Coalesced

相邻线程沿行方向访问连续元素

Strided

相邻线程沿列方向访问不同的行

示意矩阵缩小为 5×5，实际实验为 4096×4096。

下面的代码可以完整复制运行。

```cpp

#include <cuda_runtime.h>
#include <cstdio>

constexpr int SIDE = 4096;
constexpr int N = SIDE * SIDE;
constexpr int B = 256;

// Kernel A：连续访存
__global__ void coalesced(const float* in, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i] + 1.0f;
}

// Kernel B：跨行访存
__global__ void strided(const float* in, float* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        int row = tid % SIDE;
        int col = tid / SIDE;
        int i = row * SIDE + col;
        out[i] = in[i] + 1.0f;
    }
}

float benchmark(bool bad, float* in, float* out) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    constexpr int R = 20;
    cudaEventRecord(start);

    for (int r = 0; r < R; ++r) {
        if (bad)
            strided<<<N / B, B>>>(in, out);
        else
            coalesced<<<N / B, B>>>(in, out);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / R;
}

int main() {
    float *in, *out;
    size_t bytes = size_t(N) * sizeof(float);

    cudaMalloc(&in, bytes);
    cudaMalloc(&out, bytes);
    cudaMemset(in, 0, bytes);

    // GPU 预热
    coalesced<<<N / B, B>>>(in, out);
    strided<<<N / B, B>>>(in, out);
    cudaDeviceSynchronize();

    float good = benchmark(false, in, out);
    float bad = benchmark(true, in, out);

    float check = 0;
    cudaMemcpy(&check, out + N - 1,
               sizeof(float), cudaMemcpyDeviceToHost);

    printf("Coalesced: %.4f ms\n", good);
    printf("Strided:   %.4f ms\n", bad);
    printf("Ratio:     %.2fx\n", bad / good);
    printf("Last value: %.1f\n", check);

    cudaFree(in);
    cudaFree(out);
}
```

**运行命令**

```bash
nvcc -O3 -std=c++17 coalescing.cu -o coalescing
./coalescing
```

正确执行时 `Last value` 应为 `1.0`。

`Coalesced`、`Strided` 和 `Ratio` 的具体数值由你的显卡决定，不应预先假定一个固定加速倍数。

### 怎样正确理解测量结果？

这里首次使用 `cudaEventRecord()` 与 `cudaEventElapsedTime()` 测量 GPU 侧耗时，避免把 CPU 到 GPU 的数据拷贝也计入 Kernel 耗时。

但仍有几个需要注意的点：两种 Kernel 的索引运算略有区别；重复运行可能受 L2 Cache 命中影响；GPU 时钟、温度也可能影响结果。因此这个实验用于初步观察，而不是严格的微架构基准测试。

如果你的系统安装了 NVIDIA Nsight Compute，后续可以进一步用它观察 Global Load/Store 的 Sector 数量，直接验证是否存在不合并访存。

## 四、无 GPU 替代练习（1 分钟）

我们可以在 Python 中模拟每个 Warp 触及的 32-byte Sector。

```python

def count_sectors(stride, offset=0):
    addresses = [
        offset + lane * stride * 4
        for lane in range(32)
    ]
    sectors = {addr // 32 for addr in addresses}
    return len(sectors)

for stride in [1, 2, 4, 8, 32]:
    n = count_sectors(stride)
    efficiency = 128 / (n * 32)
    print(stride, n, f"{efficiency:.1%}")
```

预期输出：

```text
1  4   100.0%
2  8    50.0%
4  16   25.0%
8  32   12.5%
32 32   12.5%
```

然后再尝试：

```python
print(count_sectors(1, offset=4))
```

你会得到 `5`。虽然 32 个线程仍然读取连续的 128 Bytes，但因为起始地址偏移 4 Bytes，数据跨越了 5 个 Sector。这就是 Memory Alignment（内存对齐）也会影响性能的原因。

## 五、真实工程场景：LLM KV Cache 的内存布局（1 分钟）

在 LLM Decode 阶段，Attention Kernel 需要不断读取历史 Token 对应的 K/V 数据。

假设一段 K Cache 的逻辑形状为：

$$
K \in \mathbb{R}^{[T,D]}
$$
其中 $T$ 是历史 Token 数量，$D$ 是每个 Attention Head 的维度。为了方便理解，假设它是连续的 Row-Major 存储。

K Cache：Token × Head Dimension

沿 Head Dimension 读取

沿 Token 维度读取

如果相邻 Lane 读取同一个 Token 的相邻 Feature：

```cpp
float value = K[token * D + lane];
```

这些地址是连续的，更容易实现 Coalesced Access。

如果相邻 Lane 读取不同 Token 的相同 Feature：

```cpp
float value = K[lane * D + feature];
```

那么相邻地址之间会相隔 `D * sizeof(float)` Bytes，当 D 足够大时，就可能导致大量分散的访存。

这并不意味着必须始终按 Head Dimension 并行。现代 Attention Kernel 需要同时考虑 Token 维度、Feature 维度、Tiling、Tensor Core、KV Cache Layout 及并行度。

但你已经可以看出：**同样的数据和数学计算，仅仅修改内存布局与线程映射，就可能显著改变执行效率。**

## 六、自测题（1 分钟）

假设一个 Warp 的 32 个线程，各读取一个连续的 `float`，但第一个线程的访问地址相比 32-byte 对齐边界偏移了 4 Bytes。

在本节的 Sector 模型下，至少需要触及多少个 32-byte Sector？

A. 4 个

B. 5 个

C. 8 个

D. 32 个

<details>
<summary>答案与解析</summary>

B。起点从 sector 边界后 4 B 开始，128 B 有效地址跨过 5 个 32 B sector。

</details>

## 本节总结

三个需要记住的工程原则：

1. **Coalescing 是 Warp 级的访存行为**，关注的是同一条内存指令中，各线程访问地址的分布。
2. 连续且正确对齐的访存通常更高效；跨步访存可能产生大量额外 Sector 数据。
3. 优化 GPU Kernel 时，不仅要看读取了多少数据，还要看线程是以什么地址模式读取的。

下一节（第 05 课）将学习 **Shared Memory Bank Conflict**。我们会继续追踪数据从 HBM 搬到 Shared Memory 之后会发生什么，以及为什么 Shared Memory 已经很快，访问模式却仍然可能导致严重的性能损失。

参考：[NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · [NVIDIA: Unlock GPU Performance — Global Memory Access](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)
