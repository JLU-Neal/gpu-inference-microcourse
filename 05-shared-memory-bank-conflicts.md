# Shared Memory Bank Conflict：为什么片上内存也会发生访问冲突？

上一节我们学习了 **Memory Coalescing**：相邻线程访问连续的 Global Memory，通常能减少不必要的内存事务。

今天研究一个很有意思的问题：

**假设数据已经从 HBM 搬到了速度很快的 Shared Memory，为什么访问方式不合理，仍然会让 GPU 性能大幅下降？**

本节的目标是理解 Bank Conflict 的硬件原理，掌握 Padding 优化，并通过 CUDA 实验观察它的性能影响。

## 一、Shared Memory 为什么要分成 Bank？（2 分钟）

回顾上一节：一个 SM 上运行着许多 Warp，而 Shared Memory 是 SM 内不同 Block 可以分别使用的一种片上存储资源。一个 Block 内的线程可以通过它共享数据。

如果 32 个线程同时访问 Shared Memory，硬件需要处理这 32 个访问请求。

为了支持高并行度，NVIDIA GPU 将 Shared Memory 组织成多个 **Bank（存储体）**。

在我们讨论的现代 NVIDIA GPU 常见模式下，Shared Memory 有 32 个 Bank，连续的 32-bit Word 映射到连续 Bank，随后循环。

对于一个起始地址对齐的 `float` 数组，映射公式可以简化为：

$$
\text{Bank}(i)=i\bmod32
$$
其中 `i` 是数组下标。

**32 个 Shared Memory Bank**

连续 32 个 float 分布在 Bank 0–31。第 33 个 float 又映射回 Bank 0。

假设 Warp 的 32 个线程同时执行：

```cpp
float value = shared[threadIdx.x];
```

那么：

- Thread 0 访问 Bank 0
- Thread 1 访问 Bank 1
- Thread 2 访问 Bank 2
- ……
- Thread 31 访问 Bank 31

各线程读取不同 Bank，能够并行服务。这属于 **Conflict-Free Access（无 Bank 冲突访问）**。

但如果我们改成：

```cpp
float value = shared[threadIdx.x * 32];
```

问题就出现了。

Thread 0 读取 `shared[0]`，Thread 1 读取 `shared[32]`，Thread 2 读取 `shared[64]`。

这三个地址虽然不同，却全部映射到 Bank 0。

整个 Warp 的 32 个线程恰好都访问 Bank 0 内的不同数据，形成典型的 **32-way Bank Conflict**。

硬件需要将这条访问请求拆分处理，导致执行开销增加。

## 二、静态练习：为什么 Padding +1 可以消除冲突？（2 分钟）

假设有一个二维数组：

```cpp
__shared__ float tile[32][32];
```

CUDA 的二维 C 数组采用 Row-Major（行优先）存储，所以：

$$
\text{Index}(row,col)=row\times32+col
$$
如果一个 Warp 的 32 个线程分别读取同一列的不同行：

```cpp
float value = tile[threadIdx.x][0];
```

对应的 Bank 就是：

$$
\text{Bank}(t)=(t\times32)\bmod32=0
$$
所有线程都争用 Bank 0。

解决方案非常简单：

```cpp
__shared__ float tile[32][33];
```

每一行额外分配一个 `float`，让行宽变成 33。

$$
\text{Bank}(t)=(t\times33)\bmod32=t
$$
于是 32 个线程恰好映射到 32 个不同的 Bank。

| 行宽（float） | 32 个 Lane 使用的 Bank 数 | 每个 Bank 最多收到的不同地址数 |
|---:|---:|---:|
| 32 | 1 | 32 |
| 33 | 32 | 1 |
| 34 | 16 | 2 |

**加练：同样 8 个 Lane，冲突一样吗？** 行宽取 34，各 Lane 读取 `tile[lane][0]`。比较 Lane 0–7 和 Lane 0–3、16–19。前者映射到 0、2、4、6、8、10、12、14，无冲突；后者两组都映射到 0、2、4、6，每个 Bank 有两个不同地址，形成 2-way 冲突。

注意一个重要例外：如果 32 个线程都读取 `shared[0]` 这**同一个地址**，硬件可以通过 Broadcast 广播相同的数据，不会出现 32-way Bank Conflict。

因此，判断 Bank Conflict 要同时看 **Bank 是否相同、访问的具体地址是否相同**。

## 三、CUDA 实验：验证 32-way Conflict 的性能开销（3 分钟）

下面我们分别创建两个 Kernel：

- `PITCH=32`：所有 Lane 访问不同的存储位置，但落在同一个 Bank。
- `PITCH=33`：所有 Lane 访问不同 Bank。

两个 Kernel 执行相同的运算、相同的循环次数，最后比较 GPU 时间。

```cpp

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int BLOCKS = 512;
constexpr int ITERS = 512;
constexpr int REPEATS = 10;
constexpr int N = BLOCKS * 32;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template<int PITCH>
__global__ void bankKernel(float* output) {
    __shared__ volatile float tile[32 * PITCH];

    int lane = threadIdx.x;

    // 每个线程初始化自己的数据
    tile[lane * PITCH] = float(lane + 1);
    __syncthreads();

    float sum = 0.0f;

    // volatile 确保循环内实际执行共享内存加载
    #pragma unroll 1
    for (int i = 0; i < ITERS; ++i) {
        sum += tile[lane * PITCH];
    }

    output[blockIdx.x * 32 + lane] = sum;
}

template<int PITCH>
void launch(float* output) {
    bankKernel<PITCH><<<BLOCKS, 32>>>(output);
    check(cudaGetLastError());
}

template<int PITCH>
void validate(float* output) {
    // 0xff 的 FP32 位模式是 NaN；独立验证，不让上一次的值掩盖漏写。
    constexpr size_t bytes = N * sizeof(float);
    check(cudaMemset(output, 0xff, bytes));
    launch<PITCH>(output);
    check(cudaDeviceSynchronize());

    std::vector<float> actual(N);
    check(cudaMemcpy(actual.data(), output, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i) {
        float expected = float(ITERS * (i % 32 + 1));
        if (!std::isfinite(actual[i]) || actual[i] != expected) {
            std::fprintf(stderr, "Pitch %d: mismatch at %d\n", PITCH, i);
            std::exit(EXIT_FAILURE);
        }
    }
}

template<int PITCH>
float benchmark(float* output) {
    // 预热和正确性检查都在计时之外。
    validate<PITCH>(output);

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start));
    for (int i = 0; i < REPEATS; ++i) launch<PITCH>(output);
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));

    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms / REPEATS;
}

int main() {
    float* output;
    check(cudaMalloc(&output, N * sizeof(float)));

    float t32 = benchmark<32>(output);
    float t33 = benchmark<33>(output);

    std::printf("Both pitches passed full validation.\n");
    std::printf("Pitch 32: %.4f ms\n", t32);
    std::printf("Pitch 33: %.4f ms\n", t33);
    if (t33 > 0) std::printf("Ratio: %.2fx\n", t32 / t33);

    check(cudaFree(output));
}
```

**编译和运行**

```bash
nvcc -O3 -std=c++17 bank_conflict.cu -o bank_conflict
./bank_conflict
```

正确执行时，两种行宽都应通过全量校验；每个 Block 的首尾期望值分别为 512 和 16,384。耗时取决于 GPU 型号、编译器及运行条件。

### 应该观察什么？

理论上，`PITCH=32` 的 Shared Memory Load 需要处理 32 个不同地址之间的 Bank 冲突，而 `PITCH=33` 没有这种冲突。因此后者通常具有更好的共享内存访问效率。

但实际运行时间不一定恰好差 32 倍。两个版本的共享内存分配大小不同，初始化的共享内存写入也使用了不同的行宽。因此这个 Kernel 的耗时比值不能单独归因于循环内的读取。循环与累加本身也有开销。

如果已安装 Nsight Compute，可以进一步执行：

```bash
ncu --section MemoryWorkloadAnalysis_Tables ./bank_conflict
```

查看 Shared Memory 的 Requests、Wavefronts 和 Bank Conflicts 等指标。它们能帮助你区分“代码运行更慢”与“确实产生了更多 Shared Memory 冲突”。

## 四、无 GPU 替代练习（1 分钟）

使用 Python 模拟 Bank 映射，完全不需要 CUDA 环境。

```python

from collections import Counter

BANKS = 32

def analyze(pitch):
    mapping = [
        (lane * pitch) % BANKS
        for lane in range(32)
    ]
    counts = Counter(mapping)

    print("Pitch:", pitch)
    print("Used banks:", len(counts))
    print("Max conflict:", max(counts.values()))
    print("Bank mapping:", mapping)
    print()

for pitch in [32, 33, 34, 35]:
    analyze(pitch)
```

| Pitch | 使用的 Bank 数量 | 最大冲突程度 |
|--------|--------|--------|
| 32 | 1 | 32-way |
| 33 | 32 | 无冲突 |
| 34 | 16 | 2-way |
| 35 | 32 | 无冲突 |

你会发现，这个规律和数学中的最大公约数有关。

对于上述单 Warp、不同地址、32-bit Word 的访问模式：

$$
\text{Conflict Degree}=\gcd(\text{Pitch},32)
$$
只要 Pitch 与 32 互质，就能够遍历全部 32 个 Bank。因为 32 是 $2^5$，所以所有奇数 Pitch 都与 32 互质。

但别直接得出“所有 Shared Memory 数组都应该加一列”的结论。Padding 增加了共享内存占用；对于其他线程映射、矩阵形状或 Tensor Core 布局，还需要重新分析。

## 五、真实工程场景：GEMM 与 LLM 推理（1 分钟）

我们把今天的内容连接到后面要学习的 GEMM（General Matrix Multiplication）。

Transformer 中的 Linear Projection、QKV Projection 和 FFN，包含大量矩阵乘法。

$$
C=A\times B
$$
高性能 GEMM Kernel 通常需要经历以下过程：

**HBM / Global Memory**

读取 A、B 的矩阵 Tile

**Shared Memory**

保存 Tile、重排布局、协作复用

**Registers / Tensor Core**

执行 Multiply-Accumulate

**写回结果 C**

你已经学过两个重要优化原则：

**Global Memory Coalescing：** 把 HBM 中的数据高效搬进来，减少不必要的内存事务。

**Shared Memory Bank Conflict Optimization：** 让数据进入片上存储后，也能够高效地被 Warp 读取和复用。

实际的 Tensor Core GEMM、Triton 和 FlashAttention Kernel 往往使用更复杂的 Swizzled Layout（重排布局），而不只是简单地加一个 Padding。

这里很重要的一点是：**Global Memory 和 Shared Memory 的最佳访问布局，可能不是同一种布局。**

## 六、自测题（1 分钟）

假设 32 个线程分别读取 `shared[lane * 16]`，每个元素都是 32-bit float，访问的是不同地址。

**这次 Shared Memory Load 的 Bank Conflict 程度是多少？**

A. 无冲突

B. 2-way Conflict

C. 16-way Conflict

D. 32-way Conflict

<details>
<summary>答案与解析</summary>

C。`(lane × 16) mod 32` 只有 0 和 16 两个 bank，每个有 16 个不同地址。

</details>

## 本节总结

今天要记住的是：

- Shared Memory 快，是因为它由多个 Bank 提供并行访问能力。
- Bank Conflict 的本质是同一个 Warp 的多个线程需要访问**同一个 Bank 内的不同地址**。
- 对于简单的 `float tile[32][32]` 列访问，改成 `[32][33]` 就可以消除典型的 32-way Conflict。
- 优化 GPU Kernel 时，要同时关注 Global Memory 的合并访存和 Shared Memory 的 Bank Conflict。

**下一节（第 06 课）：Occupancy、Register Pressure 与 Latency Hiding。**

我们会回答一个更深入的问题：既然 GPU 依赖大量线程隐藏内存延迟，为什么一个 Kernel 使用更多 Register，有时反而会变慢？又为什么 Occupancy 达到 100% 并不代表性能最好？

参考：[NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) · [Shared Memory Access Patterns](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) · [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
