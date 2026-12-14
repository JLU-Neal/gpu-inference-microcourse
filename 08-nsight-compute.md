# Nsight Compute：如何找出 GPU Kernel 真正的性能瓶颈？

关键词：Profiling · SM Throughput · Memory Throughput · Warp Stall · Eligible Warps

上一节我们学习了 Roofline Model，知道如何通过 Arithmetic Intensity 判断一个 Kernel 更可能受到计算吞吐还是内存带宽限制。

但 Roofline 只能告诉我们理论上限。实际工程中，一个 Kernel 可能只有 20% 的 GPU 计算资源利用率，原因却有很多种：访存效率差、Warp 不足、寄存器压力过大，甚至是指令依赖。

今天我们要从理论走向实战，学习使用 NVIDIA 的性能分析器 **Nsight Compute (`ncu`\)**，找到真正值得优化的瓶颈。

## 一、Nsight Systems 与 Nsight Compute 有什么不同？（1 分钟）

**Nsight Systems**

宏观性能分析

看 CPU/GPU 时间线、Kernel Launch、同步、数据拷贝与空闲间隙。

**Nsight Compute**

单个 Kernel 深度分析

看硬件吞吐、访存行为、Occupancy、Warp Scheduler 与 Stall Reasons。

图中的数值只是示意，不是测量结果。

实际的分析顺序通常是：先用 Nsight Systems 找出时间花在哪些 Kernel 上，再用 Nsight Compute 分析其中值得优化的 Kernel。

## 二、第一次打开 Nsight Compute，该看什么？（3 分钟）

不需要立刻研究几百个底层硬件指标。先学会读五类信息。

| 指标 / Section | 主要回答的问题 |
|--------|--------|
| **Duration** | Kernel 执行了多长时间？ |
| **SpeedOfLight** | 计算或内存子系统接近哪种吞吐上限？ |
| **MemoryWorkloadAnalysis** | HBM、L2、L1 和访存流水线承受了多少压力？ |
| **Occupancy / SchedulerStats** | 有多少驻留 Warp？多少 Warp 准备好发射指令？ |
| **WarpStateStats / SourceCounters** | Warp 主要在等待什么？ |

这些 Section 名称与 NVIDIA 的 Nsight Compute 文档一致。具体展示的 Metric 和支持情况会随 GPU 架构及工具版本变化。

### 重点理解：Active、Eligible 和 Issued Warp

这是很多刚开始分析 GPU 的工程师容易混淆的地方。

**Active Warps**

当前驻留在 SM 中的 Warp

**Eligible Warps**

当前没有被阻塞、可以发射下一条指令的 Warp

**Issued Warp**

调度器实际选中并发射了指令的 Warp

例如某个 Warp Scheduler 平均有 12 个 Active Warps，但只有 0.5 个 Eligible Warp，那么即使 Occupancy 看起来不低，调度器仍可能经常找不到可以运行的指令。

这就是为什么 **High Occupancy 不等于 High GPU Utilization**。

反过来，如果经常存在多个 Eligible Warps，调度器已经持续发射指令，再增加 Occupancy 通常也未必有帮助。

### Warp Stall Reasons 应该怎么解读？

| Stall Reason | 常见含义 | 下一步排查 |
|--------|--------|--------|
| Long Scoreboard | 等待通常来自 L1TEX 以外数据路径的依赖结果，例如 L2/DRAM 加载 | 查看访存模式、Cache 命中及数据复用 |
| Short Scoreboard | 等待较近存储或相关指令的依赖结果 | 查看 Shared Memory、局部数据依赖 |
| Barrier | 等待同步条件 | 排查 `__syncthreads()` 附近的工作分布 |
| Not Selected | Warp 已经就绪，但调度器选了其他 Warp | 不一定是坏事，可能说明可运行 Warp 充足 |

**一个重要原则：不要因为某项 Stall 占比最高，就认定它是瓶颈。**

只有当 Warp Scheduler 无法持续发射指令时，Stall Reasons 才更值得作为优化方向；而且需要结合访存和计算指标验证。

补充一个精确的硬件定义：**Long Scoreboard** 指等待由 L1TEX 路径上的 Global、Local、Texture 等访存操作产生的数据依赖。数据可能最终来自 L1、L2 或 DRAM，并不是指 L1TEX 以外的操作。它往往提示访存延迟问题，但不直接证明 HBM 带宽已经饱和。

## 三、GPU 实验：第一次使用 `ncu`（3 分钟）

我们编写一个非常简单的 Vector Triad Kernel：

$$
C[i]=2A[i]+B[i]+1
$$
这个 Kernel 的数据复用很少，适合作为研究内存吞吐和 Warp 调度的起点。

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

constexpr int N = 1 << 24;
constexpr int B = 256;

__global__ void triad(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        c[i] = 2.0f * a[i] + b[i] + 1.0f;
    }
}

int main() {
    float *a, *b, *c;
    size_t bytes = size_t(N) * sizeof(float);

    CHECK(cudaMalloc(&a, bytes));
    CHECK(cudaMalloc(&b, bytes));
    CHECK(cudaMalloc(&c, bytes));

    CHECK(cudaMemset(a, 0, bytes));
    CHECK(cudaMemset(b, 0, bytes));

    // Warmup
    triad<<<N / B, B>>>(a, b, c, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    triad<<<N / B, B>>>(a, b, c, N);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    float result = 0;
    CHECK(cudaMemcpy(&result, c, sizeof(float),
                     cudaMemcpyDeviceToHost));

    printf("Kernel time: %.4f ms\n", ms);
    printf("Result: %.1f\n", result);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
}
```

### 第一步：编译运行

```bash
nvcc -O3 -std=c++17 triad.cu -o triad
./triad
```

预期 `Result: 1.0`；Kernel 耗时取决于 GPU。

### 第二步：使用 Nsight Compute

确保已经安装与 GPU、驱动兼容的 Nsight Compute，并执行：

```bash
ncu --version
ncu --list-sections
```

然后分析我们预热之后的第二次 `triad` Kernel Launch：

```bash
ncu \
  --kernel-name regex:triad \
  --launch-skip 1 \
  --launch-count 1 \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section SchedulerStats \
  --section WarpStateStats \
  ./triad
```

这是官方支持的 Section 与 Kernel 过滤方式。不同 Nsight Compute 版本可能支持不同 Section，遇到缺失时以 `--list-sections` 为准。

如果出现 `ERR_NVGPUCTRPERM`，说明当前账户没有 GPU Performance Counter 权限，需要管理员授权或以适当权限运行分析器。

### 第三步：分析数据

重点观察以下指标，而不是尝试一次解读所有数字。

| 观察项 | 如何判断 |
|--------|--------|
| DRAM Throughput | 如果接近硬件可持续上限，考虑带宽是否饱和 |
| SM Compute Throughput | 查看计算流水线是否达到高吞吐 |
| Eligible Warps per Scheduler | 如果长期偏低，考虑指令依赖或等待 |
| Long Scoreboard | 是否存在显著访存数据依赖等待 |
| Kernel Duration | 最终优化是否真正降低延迟 |

尤其注意：Memory Throughput 不是一个单一的 HBM 读写速率。`SpeedOfLight` 中的总体 Memory Throughput 可能受到多个内存子系统的影响，需要进入 `MemoryWorkloadAnalysis` 查看具体的 DRAM、L2、L1 等数据。

本实验约有 64 MiB 的 A、64 MiB 的 B 以及 64 MiB 的 C，逻辑读写量合计约 192 MiB。它很可能呈现带宽敏感特征，但 GPU Cache 命中情况、Kernel 时间和实际事务量仍需要 Profiling 确认。

## 四、无 GPU 替代练习：计算有效带宽（1 分钟）

即使没有 GPU，也可以练习通过测量数据计算 Kernel 的 Effective Bandwidth。

假设这个 Triad Kernel 总共传输了约 192 MiB 的逻辑数据，测得执行耗时为 1.2 ms。

```python

N = 1 << 24

# 读取 A、B，写入 C
logical_bytes = 3 * N * 4

kernel_ms = 1.2

effective_bandwidth = (
    logical_bytes / (kernel_ms / 1000) / 1e9
)

print(f"{effective_bandwidth:.1f} GB/s")
```

预期输出：

```text
167.8 GB/s
```

假设你的 GPU 标称 HBM 带宽为 1 TB/s，那么这个值仅相当于其 16.8%。

但是，**不能直接说 Kernel 只用了 16.8% 的内存带宽能力**。这是基于逻辑字节数计算的 Effective Bandwidth，而不是测得的 DRAM 实际流量。

如果部分数据来自 Cache，或者 Kernel 受访存延迟、指令吞吐等限制，这两个数字可能差异很大。

## 五、真实工程场景：诊断 LLM Decode 性能（1 分钟）

假设你在优化一个 LLM 推理服务，发现 Batch Size = 1 时 Token Generation 速度偏慢。

你用 `ncu` 分析某个 Kernel，得到以下假设性结果：

假设的 Decode Kernel 分析报告

---

Eligible Warps / Scheduler / Cycle **0.35**

主要 Stall **Long Scoreboard**

以上全部是教学用假设值，不代表实际模型或某款 GPU 的测试结果。

如果只看 DRAM Throughput 的 24%，你可能会认为内存带宽不是问题。

但结合 Eligible Warps 只有 0.35，以及 Long Scoreboard 占据较多等待时间，更合理的**待验证假设**是：Kernel 可能受到访存数据依赖延迟限制，且没有足够的可运行 Warp 隐藏这些延迟，而不是 HBM 吞吐已经达到上限。

下一步可以尝试增大并行工作量、优化 KV Cache 访问的 Coalescing，或者增加独立的内存请求来改善 Latency Hiding，然后重新测量。

当然，Batch Size = 1 时也可能存在 SM 之间工作分配不足等问题。只有结合 Kernel 配置、SM 工作分布和实际测量，才能确定根因。

这就是 Profiling 的价值：把“GPU 利用率低”这个模糊现象，逐渐转化成可以验证的硬件瓶颈假设。

## 六、自测题（1 分钟）

某 Kernel 的 Nsight Compute 报告显示：

- Achieved Occupancy = 75%
- Eligible Warps per Scheduler = 0.2
- Long Scoreboard 占主要 Stall 比例
- DRAM Throughput = 20% of peak

**哪一种判断最合理？**

A. Occupancy 已达 75%，说明 GPU 执行效率很高

B. 应优先增加浮点计算指令，以提高 SM Throughput

C. 应调查访存延迟与数据依赖，并检查是否缺少可运行 Warp

D. DRAM Throughput 只有 20%，说明内存系统不可能是瓶颈

<details>
<summary>答案与解析</summary>

C。高 Long Scoreboard、低带宽利用率是调查访存延迟和 Warp 就绪情况的线索，不是结论。

</details>

## 七、本节总结

掌握一个可重复使用的 GPU 性能分析流程：

你现在已经从硬件架构、Warp、内存层级、Coalescing、Bank Conflict、Occupancy 和 Roofline，走到了使用真实硬件指标来指导优化这一步。

**下一节（第 09 课）：CUDA Kernel Tiling 与 GEMM 基础。** 我们将开始编写二维矩阵乘法 Kernel，理解为什么一次全局内存读取能够被多个乘加操作复用，并逐步进入 Tensor Core 和 Triton 的学习。

参考资料：[NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [NVIDIA Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/) · [Nsight Compute CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)
