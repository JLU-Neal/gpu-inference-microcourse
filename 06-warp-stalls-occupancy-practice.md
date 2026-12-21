# Occupancy、Register Pressure 与 Latency Hiding

**为什么 GPU 在等待内存数据时，仍然能够继续计算？**

关键词：Warp Scheduler · Occupancy · Register File · Register Spilling · TLP · ILP

前面三节续学课程分别介绍了 Data Reuse、Memory Coalescing 和 Shared Memory Bank Conflict，解决的都是数据如何高效搬运的问题。

今天我们从内存系统进入 GPU 的调度系统，研究三个问题：当 Warp 等待数据时，GPU 在做什么？一个 SM 能同时容纳多少个 Warp？为什么使用更多高速 Register，反而可能使 Kernel 变慢？

## 一、Latency Hiding：GPU 如何隐藏访存延迟？（2 分钟）

假设一个 Thread 执行以下代码：

```cpp
float a = input[i];
float b = a * 2.0f;
float c = b + 1.0f;
```

这里存在一条数据依赖链：

$$
\text{Load }a\rightarrow b\rightarrow c
$$

如果 `input[i]` 没有命中 Cache，需要从物理显存获取数据，那么后面的乘法就必须等待。

但是 GPU 并不会因此停止整个 SM 的计算。

**Warp Scheduler 会尝试选择其他已经准备好的 Warp，继续发射指令。**

**静态时序：** W0 发射 Load，随后等待依赖；期间可发射 W1 的就绪指令。W0 的数据就绪后才可发射依赖该数据的计算。

概念性时间线，不代表真实 GPU 的时钟周期、流水线数量或精确调度顺序。

这与操作系统的线程调度有一点相似，但 GPU 有一个关键优势：驻留 Warp 的寄存器和执行状态已经保存在片上硬件资源中，正常的 Warp 调度不需要像操作系统线程切换那样保存和恢复完整的软件上下文。

这就是 **Latency Hiding（延迟隐藏）**。

注意，GPU 并没有缩短单次内存读取的延迟，而是利用等待时间执行其他工作。

## 二、Occupancy 到底是什么？（2 分钟）

为了隐藏延迟，我们希望一个 SM 内有足够多的 Warp 可供调度。

Occupancy 的定义为：

$$
\boxed{
\text{Occupancy}=
\frac{\text{Resident Warps per SM}}
{\text{Maximum Warps per SM}}
}
$$

假设一个 SM 最多支持 64 个驻留 Warp：若实际驻留 32 个，Occupancy 为 50%。

这里必须区分三个概念：

| Warp 状态 | 含义 |
|--------|--------|
| Active / Resident | 已经驻留在 SM 中 |
| Eligible | 依赖已满足，可以发射下一条指令 |
| Issued | 被 Scheduler 实际选中发射指令 |

一个 SM 即使拥有 64 个 Resident Warps，也可能因为大量 Warp 正在等待内存数据，而缺少 Eligible Warps。

因此：

**100% Occupancy 不等于 100% GPU Utilization，更不等于达到峰值计算吞吐。**

## 三、Register Pressure：为什么不能无限增加 Warp？（2 分钟）

每个 Thread 都需要 Register 保存局部变量、地址、计算中间结果等。

但是一个 SM 的 Register File 容量有限，驻留在同一个 SM 中的所有线程都需要分配这些资源。

假设我们有一个用于教学的 SM：

| 硬件资源 | 容量 |
|--------|--------|
| 32-bit Registers | 65,536 个 |
| 最大驻留 Threads | 2,048 |
| 最大驻留 Warps | 64 |
| Shared Memory | 64 KiB |
| 最大驻留 Blocks | 16 |

假设每个 Block 有 256 个 Threads，每个 Thread 需要 64 个 Register。

那么每个 Block 消耗：

$$
256\times64=16384
$$

仅考虑 Register 容量，一个 SM 最多容纳：

$$
\left\lfloor\frac{65536}{16384}\right\rfloor
=4\text{ Blocks}
$$

每个 Block 有 8 个 Warp，所以：

$$
\text{Occupancy}=\frac{4\times8}{64}=50\%
$$

### 静态练习：计算 SM 的资源分配

对每个资源分别求它能容纳的 Block 数，取其中最小值，再用驻留 Block 数乘以每 Block 的 Warp 数。例如 256 线程、32 个寄存器/线程、8 KiB 共享内存的配置，在上述 SM 上受线程数、寄存器和共享内存限制均为 8 个 Block，硬件 Block 上限为 16，取最小值 8。

这是简化的教学模型，忽略 Register Allocation Granularity、SM 子分区、Shared Memory 分配粒度等架构细节。

建议保持 256 Threads 和 8 KiB Shared Memory 不变，只调整 Registers：

| Registers / Thread | 理论驻留 Blocks | Occupancy |
|--------|--------|--------|
| 32 | 8 | 100% |
| 64 | 4 | 50% |
| 96 | 2 | 25% |
| 128 | 2 | 25% |

你会发现，Occupancy 并不是连续下降的，而是呈现阶梯状变化。这是因为 GPU 需要以 Block 等分配单位组织驻留资源。

真实 GPU 的 Register 分配还涉及硬件分配粒度，所以工程中应使用 CUDA Occupancy API 或 Nsight Compute 计算，而不是只依赖手算。

### Register Spilling 又是什么？

当编译器需要的 Register 超过可用资源或编译限制时，部分变量可能被放入 Local Memory。

```cpp
float a0, a1, a2, a3;
// ... 大量同时存活的变量
```

虽然它叫 Local Memory，但这里的 Local 指的是 Thread 私有的地址空间，并不意味着它位于高速片上存储。

**Thread 的局部变量**

由编译器分配存储位置

**Register**

片上寄存器

低访问延迟

**Local Memory**

Register Spilling

经过 Cache 或显存

这意味着限制 Register 数量虽然可能提高 Occupancy，却也可能引入额外的内存读取和写入，最终使 Kernel 更慢。

## 四、NVIDIA GPU 实验：不修改 Kernel，改变 Occupancy（2 分钟）

今天使用一种比较有价值的实验方法：保持 Kernel 的计算逻辑、线程数、数据访问模式不变，仅改变启动时为每个 Block 预留的 Dynamic Shared Memory。

NVIDIA 官方也建议通过这种方法研究 Kernel 性能对 Occupancy 的敏感程度。

我们使用一个 Pointer Chasing（索引追踪）任务：

```cpp
int p = i;

for (int r = 0; r < 64; ++r) {
    p = next[p];
}
```

每一次内存读取都依赖上一次读取的结果，因此同一个 Thread 很难提前发出下一次读取请求，适合观察 Latency Hiding。

将下面代码保存为 `occupancy.cu`。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int N = 1 << 22;
constexpr int B = 256;
constexpr int STEPS = 64;
constexpr int SHIFT = 8224;

__global__ void walk(const int* next, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int p = i;

    // 每次 Load 都依赖上一次 Load 的结果
    #pragma unroll 1
    for (int r = 0; r < STEPS; ++r) {
        p = next[p];
    }

    out[i] = p;
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr, walk));

    printf("GPU: %s\n", prop.name);
    printf("Registers/thread: %d\n", attr.numRegs);

    std::vector<int> host(N), result(N);

    for (int i = 0; i < N; ++i)
        host[i] = (i + SHIFT) & (N - 1);

    int *next, *out;
    size_t bytes = N * sizeof(int);

    CHECK(cudaMalloc(&next, bytes));
    CHECK(cudaMalloc(&out, bytes));
    CHECK(cudaMemcpy(next, host.data(), bytes,
                     cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int kb : {0, 8, 16, 32, 48}) {
        size_t smem = size_t(kb) * 1024;

        if (smem + attr.sharedSizeBytes >
            prop.sharedMemPerBlock ||
            smem > size_t(attr.maxDynamicSharedSizeBytes))
            continue;

        int blocks;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, walk, B, smem));

        if (blocks == 0) continue;

        float occupancy =
            100.0f * blocks * B /
            prop.maxThreadsPerMultiProcessor;

        // 第三个启动参数：预留 Shared Memory
        walk<<<N/B, B, smem>>>(next, out);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaEventRecord(start));

        for (int r = 0; r < 5; ++r)
            walk<<<N/B, B, smem>>>(next, out);

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        CHECK(cudaMemcpy(result.data(), out, bytes,
                         cudaMemcpyDeviceToHost));

        int errors = 0;
        for (int i = 0; i < N; ++i) {
            int expected =
                (i + STEPS * SHIFT) & (N - 1);
            errors += result[i] != expected;
        }

        printf("SMEM=%2d KiB | Blocks=%2d | "
               "Occ=%5.1f%% | %.3f ms | Errors=%d\n",
               kb, blocks, occupancy, ms/5, errors);
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(next));
    CHECK(cudaFree(out));
}
```

编译运行：

```bash
nvcc -O3 -std=c++17 -Xptxas=-v occupancy.cu -o occupancy
./occupancy
```

重点观察以下四个数据：

| 输出 | 意义 |
|--------|--------|
| `Registers/thread` | 编译器实际分配的 Register 数量 |
| `Blocks` | 每个 SM 理论可驻留的 Block 数量 |
| `Occ` | CUDA Runtime 计算的理论 Occupancy |
| `ms` | Kernel 的实际平均执行时间 |

所有配置的 `Errors` 都应该为 0。注意：这段讲义代码复用输出缓冲区，要独立验证某个配置是否漏写，应在计时外用 `-1` 预填输出缓冲区，再单独启动一次并逐元素比较；合法输出非负。

注意下面这行代码：

```cpp
walk<<<N/B, B, smem>>>(next, out);
```

即使 Kernel 没有使用这部分 Dynamic Shared Memory，我们仍可以通过增加预留容量，限制同时驻留的 Block 数量。

### 如何分析实验结果？

以下描述是理论上的可能趋势，不是本实验的实测数据。

如果提高 Occupancy 后，Kernel 时间明显下降，说明增加驻留并行工作量可能有助于隐藏延迟。如果 Occupancy 继续提升，但耗时不再下降，则可能已经拥有足够多的并行工作。

本实验也存在一个控制变量限制：部分 GPU 的 Shared Memory 和 L1 Cache 共享物理存储资源，因此增加 Shared Memory 预留量可能同时影响 Cache 配置，不能把所有性能变化都归因于 Occupancy。

## 五、无需 GPU：模拟 Warp Scheduler（1 分钟）

我们用 Python 模拟一个简化的调度器。

假设每个 Warp 发射一条指令之后，需要等待 4 个时钟周期才能发射下一条依赖指令。Scheduler 每周期最多发射一条指令。

```python

def simulate(warps, latency=4, cycles=120):
    ready_at = [0] * warps
    issued = 0

    for clock in range(cycles):
        for w in range(warps):
            if ready_at[w] <= clock:
                issued += 1
                ready_at[w] = clock + latency
                break

    return issued / cycles

for warps in [1, 2, 3, 4, 8]:
    utilization = simulate(warps)

    print(
        f"Warps={warps}, "
        f"Issue utilization={utilization:.1%}"
    )
```

**静态模拟结果：** 依赖间隔为 4 个周期、每周期最多发射一条指令。

| 驻留 Warp 数 | 模型中的指令发射利用率 |
| ---: | ---: |
| 1 | 25% |
| 2 | 50% |
| 3 | 75% |
| 4 | 100% |
| 8 | 100% |

例如前四个周期，两个 Warp 时的发射序列为 W0、W1、空闲、空闲；四个 Warp 时是 W0、W1、W2、W3。真实 GPU 有多个 Scheduler 和更复杂的依赖关系。

你会看到：在这个模型中，4 个 Warp 就足以隐藏全部指令依赖延迟。增加到 8 个 Warp，并没有额外收益。

这解释了为什么更高的 Occupancy 不一定带来更高的性能。

## 六、真实工程场景：LLM GEMM 中的 TLP 与 ILP（1 分钟）

除了增加 Warp 数量，GPU 还有另一种隐藏延迟的方式：让同一个 Thread 拥有多个独立的计算任务。

这对应两种不同的并行机制。

**TLP**

Thread-Level Parallelism

通过多个 Warp 交替执行，隐藏等待时间。

**ILP**

Instruction-Level Parallelism

在同一个 Thread 中执行多个独立的指令链。

例如，普通的矩阵乘法可能使用一个累加器：

```cpp
acc = fmaf(a0, b0, acc);
acc = fmaf(a1, b1, acc);
acc = fmaf(a2, b2, acc);
```

这三条 FMA 之间存在连续的数据依赖。

而另一种实现可以维护多个独立累加器：

```cpp
acc0 = fmaf(a, b0, acc0);
acc1 = fmaf(a, b1, acc1);
acc2 = fmaf(a, b2, acc2);
acc3 = fmaf(a, b3, acc3);
```

这样，同一个 Thread 中就存在更多独立的指令，硬件可以利用这些独立性提高流水线效率。

但是它需要更多 Register，可能降低 Occupancy。

这是高性能 GEMM 中非常重要的权衡：

| 优化方向 | 潜在收益 | 潜在代价 |
|--------|--------|--------|
| 增加 Resident Warps | 提升 TLP | 更多线程共享片上资源 |
| 增加独立累加器 | 提升 ILP、数据复用 | Register Pressure |
| 增大 Shared Memory Tile | 减少重复读取 | 减少驻留 Block 数 |
| 限制 Register 数量 | 可能提高 Occupancy | 可能导致 Spilling |

实际的 cuBLAS、CUTLASS 和 Triton Kernel 设计，都需要在这些资源之间寻找平衡，而不是简单地追求最高 Occupancy。

## 七、自测题

假设一个 SM 具有以下资源：

| 资源 | 容量 |
|--------|--------|
| Registers | 65,536 |
| 最大 Threads | 2,048 |
| 最大 Warps | 64 |
| Shared Memory | 64 KiB |

某 Kernel 的配置为：

- 256 Threads / Block
- 32 Registers / Thread
- 24 KiB Shared Memory / Block

忽略其他硬件限制，**该 Kernel 的理论 Occupancy 是多少？主要限制因素是什么？**

A. 100%，Register 限制

B. 50%，Thread 数量限制

C. 25%，Shared Memory 限制

D. 75%，Register 限制

<details>
<summary>查看答案与解析</summary>

**C：25%，主要受 Shared Memory 限制。** 线程数和寄存器分别允许 8 个 Block，但 64 KiB 只能容纳两个 24 KiB 的 Block。每个 Block 有 8 个 Warp，因此有 16 个驻留 Warp，占最大 64 个的 25%。

</details>

## 本节知识总结

| 概念 | 核心理解 |
|--------|--------|
| Latency Hiding | 在一个 Warp 等待时执行其他工作 |
| Occupancy | 驻留 Warp 数量占硬件上限的比例 |
| Register Pressure | Register 需求对硬件资源造成的压力 |
| Register Spilling | 部分变量被分配至 Local Memory |
| TLP | 利用多个线程或 Warp 的并行性 |
| ILP | 利用独立指令之间的并行性 |

今天最需要建立的工程思维是：**GPU Kernel 优化本质上是有限硬件资源下的吞吐最大化问题，而不是单纯地增加线程数量或追求 100% Occupancy。**

**下一节：[Roofline Model 与 Arithmetic Intensity](07-roofline.md)。**

CUDA 示例未在真实 NVIDIA GPU 上实测，调度模拟和性能趋势仅用于理解原理。

参考资料：[CUDA Best Practices Guide](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html) · [CUDA Occupancy API](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__OCCUPANCY.html) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
