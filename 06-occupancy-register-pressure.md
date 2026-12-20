# Occupancy、Register Pressure 与 Latency Hiding

**为什么 GPU 线程越多，不一定越快？**

前五节我们已经学习了 GPU 的线程组织、Warp、Global Memory Coalescing 和 Shared Memory Bank Conflict。

今天把这些知识连接起来，理解 GPU 性能优化中的三个核心概念：

- **Occupancy**：一个 SM 上驻留了多少活跃 Warp？
- **Register Pressure**：Kernel 使用的寄存器会怎样限制并发？
- **Latency Hiding**：GPU 如何通过 Warp 调度隐藏数据访问延迟？

学完后，你应该能理解，为什么增加一个 Kernel 的线程数、Block 数或者 Occupancy，不一定能提高性能。

## 一、GPU 如何隐藏内存延迟？（2 分钟）

假设一个 Warp 执行：

```cpp
float x = input[i];
float y = x * 2.0f;
output[i] = y;
```

第二行依赖第一行的读取结果。如果 `input[i]` 的数据尚未到达，第二行就不能继续执行。

CPU 往往利用乱序执行、推测执行和 Cache 等机制，尽可能减少单线程的停顿。

GPU 则大量依赖另一种方式：**当 Warp A 因数据依赖而无法继续时，Warp Scheduler 可以选择另一个已经就绪的 Warp B 执行。**

Warp 调度时间线（概念示意）

不同 Warp 的指令可以交错推进。等待中的 Warp 不必阻止其他就绪 Warp 执行；真实 GPU 的调度与流水线更复杂。

这种技术叫 **Latency Hiding（延迟隐藏）**。

关键不是让一次显存读取本身变快，而是让 GPU 在等待期间继续完成其他有用工作。

但如果 GPU 里只有很少几个 Warp，所有 Warp 又恰好都在等待数据，计算单元就可能出现空闲。

因此，我们需要足够的并发 Warp。不过，足够不等于越多越好。

## 二、什么是 Occupancy？（2 分钟）

Occupancy 的定义是：

$$
\text{Occupancy} =
\frac{\text{每个 SM 的驻留活跃 Warp 数}}
{\text{该 SM 支持的最大驻留 Warp 数}}
$$
注意这里的 Active Warp 指**已驻留在 SM 上、尚未执行完毕的 Warp**，而不是此刻正在发射指令的 Warp。一个正在等待内存数据的 Warp 仍可能被计入 Occupancy。

假设一款 GPU 的每个 SM 最多驻留 64 个 Warp：

| 驻留 Warp 数 | Occupancy |
|--------|--------|
| 16 | 25% |
| 32 | 50% |
| 48 | 75% |
| 64 | 100% |

那么为什么不直接把 Occupancy 提高到 100%？

因为 SM 的硬件资源有限，每个线程都需要 Registers，每个 Block 还可能需要 Shared Memory。它们会限制同时驻留的 Block 和 Warp 数量。

### Register Pressure：寄存器竞争

假设一个 SM 有 65,536 个 32-bit Registers，最多支持 2,048 个驻留线程，也就是 64 个 Warp。

现在每个 Block 使用 256 个线程，观察不同 Register 数量的影响。

| Registers / 线程 | 驻留 Blocks / SM | 驻留 Warps / SM | 理论 Occupancy |
| ---: | ---: | ---: | ---: |
| 32 | 8 | 64 | 100% |
| 64 | 4 | 32 | 50% |
| 96 | 2 | 16 | 25% |
| 128 | 2 | 16 | 25% |

简化模型：假设没有 Shared Memory 限制，最多允许 8 个 256-thread Block 驻留，并忽略额外的寄存器分配粒度限制；真实结果取决于 GPU 架构。

你会发现：

每线程 32 Registers 时，SM 可以驻留 8 个 Block；提高到 64 Registers，通常只能驻留 4 个；提高到 128 Registers，只能驻留 2 个。

这就是 **Register Pressure 可能降低 Occupancy** 的原因。

但还有第二层权衡：如果强行限制每线程 Register 数量，编译器可能把本来存放在寄存器中的变量溢出到 Local Memory。这种现象叫 **Register Spilling**，会产生额外的访存指令。

因此：

**Register 用得太多，会限制并发；Register 给得太少，又可能导致 Spilling。**

最优位置往往在两者之间。

## 三、CUDA 实验：观察 Register 与 Occupancy 的关系（3 分钟）

我们编写一个具有多组独立累加变量的 Kernel，并使用 CUDA Occupancy API 查询实际的理论占用率。

先把以下代码保存为 `occupancy.cu`。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do {                              \
    cudaError_t e = (call);                           \
    if (e != cudaSuccess) {                           \
        fprintf(stderr, "%s\n", cudaGetErrorString(e));\
        exit(1);                                      \
    }                                                 \
} while (0)

constexpr int N = 1 << 18;
constexpr int B = 256;
constexpr int K = 48;

__global__ void workload(const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float a[K];
    float seed = x[i];

    #pragma unroll
    for (int j = 0; j < K; ++j)
        a[j] = seed + j * 0.001f;

    #pragma unroll 1
    for (int r = 0; r < 64; ++r) {
        #pragma unroll
        for (int j = 0; j < K; ++j)
            a[j] = fmaf(a[j], 1.00001f,
                        (j + 1) * 0.00001f);
    }

    float sum = 0;
    #pragma unroll
    for (int j = 0; j < K; ++j)
        sum += a[j];

    y[i] = sum;
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr, workload));

    int blocksPerSM = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocksPerSM, workload, B, 0));

    float occupancy =
        100.0f * blocksPerSM * B /
        prop.maxThreadsPerMultiProcessor;

    printf("Registers/thread: %d\n", attr.numRegs);
    printf("Local bytes/thread: %zu\n",
           attr.localSizeBytes);
    printf("Resident blocks/SM: %d\n", blocksPerSM);
    printf("Theoretical occupancy: %.1f%%\n",
           occupancy);

    float *x, *y;
    CHECK(cudaMalloc(&x, N * sizeof(float)));
    CHECK(cudaMalloc(&y, N * sizeof(float)));
    CHECK(cudaMemset(x, 0, N * sizeof(float)));

    // 预热
    workload<<<N / B, B>>>(x, y);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    for (int r = 0; r < 10; ++r)
        workload<<<N / B, B>>>(x, y);

    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("Average kernel time: %.4f ms\n",
           ms / 10);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}
```

### 步骤一：使用编译器默认 Register 分配策略

```bash
nvcc -O3 -Xptxas=-v occupancy.cu -o default
./default
```

`-Xptxas=-v` 会输出编译器使用的 Register 数量，以及 Spill Load、Spill Store 等信息。

### 步骤二：限制每线程最多 32 个 Registers

```bash
nvcc -O3 -Xptxas=-v \
  -maxrregcount=32 \
  occupancy.cu -o cap32

./cap32
```

比较两次输出中的：

| 指标 | 应该观察什么 |
|--------|--------|
| Registers/thread | 限制后是否下降？ |
| Resident blocks/SM | 是否可以同时驻留更多 Block？ |
| Theoretical occupancy | 是否提高？ |
| Spill Load / Store | 是否出现寄存器溢出？ |
| Average kernel time | 最终执行时间是否改善？ |

`cudaOccupancyMaxActiveBlocksPerMultiprocessor()` 根据设备资源和 Kernel 配置计算每个 SM 最多可驻留多少个 Block，而不是测量真实执行期间的平均 Occupancy。

**比较前先验证结果：** 上面的计时实验使用全零输入，且不验证输出。若要据此选择配置，请给两种编译版本相同的非均匀输入，在计时外用 NaN 初始化各自的输出缓冲区并单独运行一次，再逐元素比较 CPU 参考值，拒绝非有限值和超过误差范围的结果。否则漏写或下标错误可能被忽略。

这是一个实验性 Kernel，具体 Register 数量受编译器、目标架构影响。你可能观察到 Occupancy 上升但执行反而变慢，也可能没有明显变化。不要预设固定的性能结果。

想进一步分析，可以运行：

```bash
ncu --section Occupancy \
    --section SchedulerStats ./default
```

Nsight Compute 能帮助区分驻留 Warp（Active Warp）、准备好发射指令的 Warp（Eligible Warp）以及实际发射的 Warp（Issued Warp）。

## 四、无 GPU 替代练习（1 分钟）

我们用 Python 模拟 Register 如何限制一个 SM 可以驻留的 Block 数。

```python

REGS_PER_SM = 65536
MAX_THREADS = 2048
THREADS_PER_BLOCK = 256

def estimate(regs_per_thread):
    regs_per_block = regs_per_thread * THREADS_PER_BLOCK

    blocks_by_regs = REGS_PER_SM // regs_per_block
    blocks_by_threads = MAX_THREADS // THREADS_PER_BLOCK

    blocks = min(blocks_by_regs, blocks_by_threads)
    occupancy = blocks * THREADS_PER_BLOCK / MAX_THREADS

    return blocks, occupancy

for regs in [32, 64, 96, 128]:
    blocks, occ = estimate(regs)
    print(f"{regs:3d} regs: {blocks} blocks, {occ:.0%}")
```

预期输出

```text
 32 regs: 8 blocks, 100%
 64 regs: 4 blocks, 50%
 96 regs: 2 blocks, 25%
128 regs: 2 blocks, 25%
```

这是简化的资源上限计算，忽略了 Shared Memory、最大驻留 Block 数和 Register 分配粒度等限制。

请特别观察 96 和 128 Registers：两者在这个模型中都只有 25% Occupancy。这说明 **Register 数量与 Occupancy 不是线性关系，而是存在台阶效应**。

有时减少几个 Register 没有任何效果，但跨过某个资源阈值，就可能突然多驻留一个 Block。

**接上一课，不用 GPU：** [第 5 课实验](05-shared-memory-bank-conflicts.md) 启动了 512 个 Block，每个只有 32 个线程。为什么在 Compute Capability 8.6 的 GPU 上，只看 Block 数限制，每个 SM 的理论 Occupancy 也最多只有三分之一？

**答案：** 512 是整个 Grid 的 Block 总数，不是单个 SM 能同时驻留的数量。根据 [NVIDIA Ampere 调优指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#occupancy)，8.6 的每个 SM 同时最多驻留 16 个 Block、48 个 Warp。这里每个 Block 只有 1 个 Warp，因此上限为 $16\times1/48=33.3\%$。寄存器或共享内存还可能进一步降低上限；这不是实测 Occupancy，也不能用来推断 Bank Conflict 的耗时。

## 五、真实工程场景：FlashAttention 与 Tensor Core Kernel（1 分钟）

假设你正在优化一个 LLM Attention Kernel，需要决定每个 Block 处理多大的 Tile。

方案 A 使用更大的 Tile。好处是数据复用更多，可能减少 HBM 访问和循环开销；但也可能增加 Registers、Shared Memory 的需求，降低 Occupancy。

方案 B 使用更小的 Tile。它可能让更多 Block 同时驻留，但数据复用下降，可能出现更多计算或内存访问开销。

Kernel Tile Size 的典型权衡

**较大 Tile**

更多片上数据复用，但单 Block 资源需求可能较高

**较小 Tile**

单 Block 资源需求可能较低，但复用机会减少

在 FlashAttention、Triton GEMM 和其他 Tensor Core Kernel 中，调整 `BLOCK_M`、`BLOCK_N`、`num_warps` 等参数，经常涉及这种权衡。

实际工程中要同时观察 Kernel 延迟、Registers/thread、Spilling、Occupancy，以及计算单元和内存系统利用率。

特别是在 LLM Decode 中，较小 Batch 下还可能因为并行工作量不足，无法充分利用所有 SM。**单个 SM 的高 Occupancy 并不能保证整张 GPU 都被充分利用。**

## 六、自测题（1 分钟）

某 GPU 的每个 SM 拥有 65,536 个 32-bit Registers，最多驻留 64 个 Warp。

假设每个 Block 有 256 个线程，每线程使用 64 个 Registers，没有 Shared Memory 和其他资源限制。

**问题：该 Kernel 理论上最多能达到多少 Occupancy？**

A. 25%

B. 50%

C. 75%

D. 100%

**正确答案：B，50%**

每个 Block 需要：

$$
256\times64=16384\text{ Registers}
$$
因此最多驻留：

$$
65536/16384=4\text{ Blocks}
$$
每个 Block 有 8 个 Warp，所以：

$$
\text{Occupancy}=\frac{4\times8}{64}=50\%
$$
进一步思考：如果把 Registers/thread 降到 32，Occupancy 可以达到 100%，但若因此产生大量 Register Spilling，性能可能反而变差。

## 本节总结

今天最重要的结论是：**Occupancy 是帮助 GPU 隐藏延迟的手段，而不是最终的性能指标。**

我们已经建立了一个完整的分析链条：

Register Pressure → 驻留 Block 数 → Active Warps → Latency Hiding 能力 → 实际执行效率。

其中每一步都受到其他硬件与程序因素影响。不要仅仅为了追求 100% Occupancy 而减少 Registers 或增加线程数。

**下一节（第 07 课）：Roofline Model 与 Arithmetic Intensity。** 我们会把前几节的内存带宽、计算吞吐和并行执行知识结合起来，学习如何判断一个 Kernel 是 Compute-Bound 还是 Memory-Bound，以及为什么 LLM Prefill 与 Decode 的性能瓶颈往往不同。

参考资料：[NVIDIA CUDA Best Practices — Occupancy](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html) · [CUDA Occupancy API](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__OCCUPANCY.html) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
