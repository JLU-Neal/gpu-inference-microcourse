# GPU 与 AI 推理工程 · 第 8 课加练：Nsight Profiling 与 Kernel Launch

2026 年 12 月 27 日 · 约 10 分钟

本练习补充[原第 8 课](08-nsight-compute.md)，比较同步与连续提交两种路径。

## GPU Profiling 实战：如何定位真正的性能瓶颈？

关键词：Nsight Systems · Nsight Compute · Kernel Launch Overhead · Hardware Counter · Warp Stall · Long Scoreboard

上一节我们介绍了 Roofline Model，通过 Arithmetic Intensity、Compute Throughput 和 Memory Bandwidth 计算 Kernel 的理论性能上限。

但假设一个 Kernel 的理论执行时间是 1 ms，实际却需要 5 ms，这多出来的 4 ms 究竟消耗在哪里？

可能是 CPU 提交任务太慢，也可能是 GPU 访存效率低、计算流水线利用率不足，或者 Warp 在等待数据。

今天我们学习如何利用 **Profiling（性能剖析）**，把这些猜测转化为可验证的工程结论。

---

## 一、两种 GPU Profiler 的区别（1 分钟）

NVIDIA 提供了两种非常重要的性能分析工具。

**Nsight Systems**

命令：nsys

系统级分析，观察 CPU、GPU、CUDA API 和 Stream 的时间线。

**时间花在哪里？**

[官方使用手册](https://docs.nvidia.com/nsight-systems/UserGuide/)

**Nsight Compute**

命令：ncu

Kernel 级分析，观察硬件计数器、内存访问和 Warp 调度。

**为什么这个 Kernel 慢？**

[官方使用手册](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

如果类比后端软件工程，Nsight Systems 类似于 Distributed Tracing，用于定位耗时发生在哪个环节；Nsight Compute 则类似于 CPU Profiler 加上硬件性能计数器，用于深入分析某个函数为什么慢。

两者的标准使用顺序是：先用 Systems 找到瓶颈，再用 Compute 深入分析目标 Kernel，最后重新测量整体性能。

## 二、Nsight Systems：GPU 可能根本没在工作（2 分钟）

考虑以下 CUDA 代码：

```cpp
for (int i = 0; i < 1000; ++i) {
    kernel<<<grid, block>>>(data);

    cudaDeviceSynchronize();
}
```

每执行一个 Kernel，CPU 都会等待 GPU 完成，然后再提交下一个 Kernel。

但 CUDA Kernel Launch 通常是相对于 Host 异步的。如果不存在必须由 CPU 获取中间结果的依赖，就可以改成：

```cpp
for (int i = 0; i < 1000; ++i) {
    kernel<<<grid, block>>>(data);
}

cudaDeviceSynchronize();
```

在同一个 CUDA Stream 中，Kernel 仍然按照提交顺序执行，但 CPU 不再需要在每次执行之后等待 GPU。

**两种提交方式的概念时间线**

```text
每次同步：CPU [提交1][等待1] [提交2][等待2] [提交3][等待3]
          GPU     [执行1]       [执行2]       [执行3]
连续提交：CPU [提交1][提交2][提交3][等待全部]
          GPU     [执行1][执行2][执行3]
```

同一 Stream 的三次自增仍顺序执行。

概念性时间线。连续提交不保证完全消除 GPU 空闲，也不意味着这些 Kernel 会并行执行。

这个优化没有改变任何 Kernel 内部的算法，却可能显著降低整个程序的执行时间。

这就是为什么性能优化不能只关注 Kernel 本身。

### 静态实验：Kernel 执行时间与调度开销

假设 1000 个串行 Kernel，每个耗时 4 μs。以下是教学计算，并非实测。

| 相邻 Kernel 间隔 | 从首个开始到最后一个完成 | GPU Kernel 时间 | 时间线忙碌比例 |
|---:|---:|---:|---:|
| 6 μs | 9994 μs | 4000 μs | 40.02% |
| 0 μs | 4000 μs | 4000 μs | 100% |

总跨度 = 1000 × 4 + 999 × 间隔，理想消除间隔后的加速比为 9994 / 4000 = 2.4985×。平均 Kernel 时长始终为 4 μs；只看聚合 Kernel 时长会漏掉空闲间隔。这里是时间线跨度，不是进程总耗时、SM 或 Tensor Core 利用率。

在 LLM Decode 阶段，这种问题尤其值得关注，因为每生成一个 Token，模型可能需要执行大量持续时间很短的 Kernel。

## 三、Nsight Compute：GPU 在工作，但工作效率如何？（2 分钟）

假设通过 Nsight Systems，我们发现 GPU 时间线上没有明显空闲，但某个 Kernel 的执行时间仍然很长。

接下来就需要观察 GPU 内部的硬件计数器。

建议你现阶段重点掌握以下指标：

| 指标 | 反映的问题 |
|--------|--------|
| SM Throughput | SM 计算相关资源的利用程度 |
| DRAM Throughput | 显存带宽利用程度 |
| Achieved Occupancy | 实际驻留 Warp 比例 |
| Eligible Warps / Scheduler | 平均有多少 Warp 已经准备好发射指令 |
| Issue Slot Utilization | 指令发射机会的利用程度 |
| Warp Stall Reasons | Warp 为什么无法继续发射指令 |
| Sectors / Request | Global Memory 合并访存效率 |
| Bank Conflicts | Shared Memory 访问冲突 |

这些指标分别对应我们前面几节课学习的硬件原理。

### 三份模拟性能报告

以下是替代交互图的三组**定性教学示例**，不是原组件的隐藏数据，也不是 GPU 实测：

| 示例 | 观察到的组合 | 下一步调查方向 |
|---|---|---|
| A | SM 吞吐较高，接近适用计算上限 | 看指令组合与计算流水线 |
| B | DRAM 吞吐接近可用带宽 | 查实际访问量、合并访存及复用 |
| C | DRAM 吞吐低、就绪 Warp 少、Long Scoreboard 高 | 查访存依赖、延迟与并行请求数量 |

单个指标不足以证明具体瓶颈；应结合其他计数器、实际访存模式和时间线。

第三种情况非常重要：显存带宽利用率低，并不代表内存系统没有问题。

一个 Kernel 可能频繁等待内存，但由于并行访存请求不足，始终无法充分利用显存带宽。

这就是 **Memory Latency-bound 与 Memory Bandwidth-bound 的区别**。

## 四、Warp Stall：如何知道 GPU 究竟在等什么？（1 分钟）

GPU 内部存在一种用于追踪指令依赖关系的机制，可以理解为 **Scoreboard（记分板）**。

例如：

```cpp
float a = input[i];  // Global Memory Load
float b = a * 2;     // 依赖 a
```

当 `a` 尚未准备好时，后面的乘法指令不能发射。硬件需要追踪这个依赖关系，直到所需数据返回。

下面是几个常见的 Warp Stall Reason。

| Stall Reason | 含义 | 优化方向 |
|--------|--------|--------|
| Long Scoreboard | 等待 L1TEX 相关访存操作的依赖 | Coalescing、Cache、Data Reuse |
| Short Scoreboard | 等待其他 MIO 操作的依赖，例如 Shared Memory | 检查 Bank Conflict |
| Barrier | 等待其他 Warp 到达同步屏障 | 减少不必要的同步、负载均衡 |
| Math Pipe Throttle | 所需计算流水线暂时无法接收指令 | 优化指令组合 |
| Not Selected | Warp 已经就绪，但 Scheduler 选择了其他 Warp | 通常不需要直接优化 |

这些 Stall Reason 的含义及适用的优化方向，可以在 NVIDIA 的 [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) 中查阅。

特别注意：

- Long Scoreboard 不一定意味着 HBM 带宽不足。
- Short Scoreboard 不一定意味着 Bank Conflict。
- Not Selected 较高也不一定是坏事，可能说明 GPU 已拥有足够的就绪 Warp。

只有当 Scheduler 缺少可发射的指令时，Warp Stall 才特别值得作为性能瓶颈进行分析。

## 五、NVIDIA GPU 实验：完整走一遍 Profiling 流程（2 分钟）

今天不再编写复杂的 Kernel，而是通过一个简单的自增算子，分别制造三种执行环境。

| 模式 | 元素数量 | 提交方式 |
|--------|--------|--------|
| small\_sync | 4,096 | 每次同步 |
| small\_async | 4,096 | 连续提交 |
| large\_async | 16,777,216 | 连续提交 |

这样可以观察两个不同维度：Host 调度开销，以及 GPU 工作负载大小。

将代码保存为 `profiling.cu`。

整理版增加独立的正确性模式 `--check` / `--check_sync`（4099 个元素，含不完整的最后一个 Block）。两个模式各自初始化，执行一次 Warmup 加 100 次自增，逐元素验证，不增加任何性能测量模式的 Kernel Launch 次数。CUDA 代码尚未在真实 GPU 上编译或运行。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cmath>
#include <vector>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int B = 256;
constexpr int REPEAT = 100;

__global__ void increment(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
        x[i] += 1.0f;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1
        ? argv[1] : "small_sync";

    bool large = strcmp(mode, "large_async") == 0;
    bool check = strcmp(mode, "--check") == 0
              || strcmp(mode, "--check_sync") == 0;
    bool sync = strcmp(mode, "small_sync") == 0
             || strcmp(mode, "--check_sync") == 0;
    if (!large && !check && !sync &&
        strcmp(mode, "small_async") != 0) {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        return EXIT_FAILURE;
    }

    int n = check ? 4099 : (large ? (1 << 24) : 4096);
    int grid = (n + B - 1) / B;

    float* x;
    CHECK(cudaMalloc(&x, n * sizeof(float)));
    CHECK(cudaMemset(x, 0, n * sizeof(float)));

    // Warmup
    increment<<<grid, B>>>(x, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    auto start = std::chrono::steady_clock::now();

    for (int r = 0; r < REPEAT; ++r) {
        increment<<<grid, B>>>(x, n);
        if (check) CHECK(cudaGetLastError());

        if (sync)
            CHECK(cudaDeviceSynchronize());
    }

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    auto stop = std::chrono::steady_clock::now();

    double us =
        std::chrono::duration<double, std::micro>(
            stop - start
        ).count();

    if (check) {
        // 检验全部元素，不报告 benchmark 时间
        std::vector<float> result(n);
        CHECK(cudaMemcpy(result.data(), x, n * sizeof(float),
                         cudaMemcpyDeviceToHost));
        int errors = 0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(result[i]) || result[i] != float(REPEAT + 1))
                ++errors;
        }
        printf("Mode: %s, n=%d, expected=%d, errors=%d\n",
               mode, n, REPEAT + 1, errors);
        CHECK(cudaFree(x));
        return errors ? EXIT_FAILURE : EXIT_SUCCESS;
    }

    float result;
    CHECK(cudaMemcpy(&result, x, sizeof(float),
                     cudaMemcpyDeviceToHost));

    printf("Mode: %s\n", mode);
    printf("Blocks: %d\n", grid);
    printf("Total wall time: %.2f us\n", us);
    printf("Average iteration: %.2f us\n", us/REPEAT);
    printf("Result: %.0f, Expected: %d\n",
           result, REPEAT + 1);

    CHECK(cudaFree(x));
    return std::isfinite(result) && result == float(REPEAT + 1)
        ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

### Step 1：测量原始性能

```bash
nvcc -O3 -lineinfo -std=c++17 \
    profiling.cu -o profiling

./profiling --check
./profiling --check_sync

./profiling small_sync
./profiling small_async
./profiling large_async
```

`-lineinfo` 保留源码与 GPU 指令之间的行号关联信息，方便后续 Profiling，同时不必关闭编译器优化。

两个正确性模式都应为 `errors=0`，每个元素都为 101。三个性能模式还会报告第一个元素，应该为 101，但单点检查不是完整验证。这里的 Wall Time 包括 CPU 提交、GPU 执行以及必要的同步时间。

**为何使用 4099 个元素？** 256 线程的 Block 需要 17 个 Block。若错误地使用整除，只会覆盖 4096 个元素；若最后一次自增遗漏最后一个元素，首元素也仍是 101。CPU 模拟中，正确实现有 0 个错误，遗漏最终尾部写入有 1 个，整除网格有 3 个。正确性检查必须独立运行，不要在 profiling 模式的 Warmup 前额外发射 Kernel。

无需 GPU 也可以用以下 Python 故障注入复现检查的区别。这里只模拟数组更新，不模拟 CUDA 调度或性能。

```python
n, block, expected = 4099, 256, 101
correct = [expected] * n
missed_tail = correct.copy()
missed_tail[-1] -= 1
floor_coverage = n // block * block
floor_grid = [expected] * floor_coverage + [0] * (n - floor_coverage)

def mismatches(values):
    return sum(value != expected for value in values)

assert [case[0] for case in (correct, missed_tail, floor_grid)] == [101] * 3
assert [mismatches(case) for case in (correct, missed_tail, floor_grid)] == [0, 1, 3]
```

### Step 2：使用 Nsight Systems

```bash
nsys profile --trace=cuda \
    -o small_sync ./profiling small_sync

nsys profile --trace=cuda \
    -o small_async ./profiling small_async
```

查看 Kernel 执行汇总：

```bash
nsys stats --report cuda_gpu_kern_sum \
    small_sync.nsys-rep

nsys stats --report cuda_gpu_kern_sum \
    small_async.nsys-rep
```

然后通过 Nsight Systems GUI 打开报告，比较 CUDA API、GPU Stream、Kernel Duration 和相邻 Kernel 之间的间隔。

你可能发现：两个版本的单个 Kernel 耗时差别不大，但整体执行时间存在明显差异。

### Step 3：使用 Nsight Compute

```bash
ncu --kernel-name regex:increment \
    --launch-skip 1 --launch-count 1 \
    --section SpeedOfLight \
    --section Occupancy \
    --section SchedulerStats \
    --section WarpStateStats \
    --section MemoryWorkloadAnalysis \
    -o large_compute \
    ./profiling large_async
```

再对 `small_async` 执行同样的分析，对比两者的硬件利用率。

这里有几个重要参数：

| 参数 | 作用 |
|--------|--------|
| `--kernel-name` | 只分析指定 Kernel |
| `--launch-skip 1` | 跳过第一次 Warmup |
| `--launch-count 1` | 只分析一次 Kernel 执行 |
| `--section` | 指定需要采集的指标集合 |
| `-o` | 保存性能分析报告 |

这些参数已经根据当前 NVIDIA [Nsight Compute CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) 核对。

**不要直接使用 ncu 分析时的程序总耗时作为 Benchmark。**

因为 Nsight Compute 为了采集不同的硬件计数器，可能多次 Replay Kernel，同时引入额外开销并改变部分运行条件。对于原地自增，Kernel Replay 的内存保存和恢复也需要注意。参考 [Kernel Replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#kernel-replay)。

## 六、无需 GPU：练习性能瓶颈诊断（1 分钟）

假设我们有一份 GPU 推理服务的模拟 Profiling 报告：

**单次 Decode Step 耗时分布：1.00 ms**

以下为静态教学示例（非原组件隐藏数值）：GEMM 450 μs、Attention 200 μs、调度间隔 200 μs、其他 150 μs。

假设各阶段串行执行、时间互不重叠。

现在有三种优化方案：优化 GEMM、优化 Attention，或者减少调度间隔。

使用 **Amdahl's Law（阿姆达尔定律）**，可以计算局部优化对整体性能的影响：

$$
S_{\text{total}}=
\frac{1}{(1-f)+\frac{f}{S_{\text{local}}}}
$$

其中 $f$ 是优化部分占原总耗时的比例。

**静态实验：局部优化对整体性能的影响**

| 单独实施的优化 | 优化后耗时 | 整体加速比 |
|---|---:|---:|
| GEMM 2× | 775 μs | 1.290× |
| Attention 10× | 820 μs | 1.220× |
| 调度间隔减半 | 900 μs | 1.111× |
| 消除调度间隔 | 800 μs | 1.250× |

对应的 Python 代码非常简单：

```python
def speedup(fraction, local_speedup):
    return 1 / (
        1 - fraction + fraction / local_speedup
    )

print(speedup(0.45, 2))   # 1.2903
print(speedup(0.20, 10))  # 1.2195
```

即使将 Attention 优化到原来的 10 倍速度，整体收益仍然不及将 GEMM 优化到原来的 2 倍速度。

**局部加速比很大，不代表整体优化收益很大。**

## 七、真实工程场景：LLM Decode 与 CUDA Graph

LLM 每生成一个 Token，通常需要执行多个模型层，每一层又包含多个 Kernel。

假设某次 Decode Step 的瓶颈不是 Tensor Core 算力，也不是显存带宽，而是 CPU 反复提交大量小 Kernel 的开销。

这种情况下，可以考虑使用 **CUDA Graph**。

普通提交：Host 分别发射 K1 → K2 → K3。

Graph Replay：预先构建依赖图，Host 一次提交 Replay，GPU 仍按图的依赖执行 K1 → K2 → K3。

CUDA Graph 将可复用的执行依赖图提前构建，通过 Graph Replay 降低重复的任务提交开销。

在支持 CUDA Graph 的推理框架中，部分重复执行的模型计算流程可以提前 Capture，然后在后续 Decode Step 中 Replay。

不过，CUDA Graph 也存在约束，例如动态 Tensor Shape、内存地址稳定性、Graph 实例化开销等。不是所有推理任务都适合直接使用。

后面学习 LLM 推理引擎时，我们会专门研究这个问题。

## 八、自测题

你正在优化一个 LLM Attention Kernel，通过 Nsight Compute 得到了以下数据：

| 指标 | 测量值 |
|--------|--------|
| SM Throughput | 18% |
| DRAM Throughput | 22% |
| Achieved Occupancy | 78% |
| Eligible Warps / Scheduler | 0.2 |
| Issue Slot Utilization | 19% |
| 主要 Stall Reason | Long Scoreboard |

**最合理的下一步是什么？**

A. 更换计算能力更强的 GPU

B. 更换显存带宽更大的 GPU

C. 检查访存依赖、Memory Coalescing、Cache 和数据复用

D. 不计代价将 Occupancy 提升至 100%

**答案：C。** Occupancy 已达 78%，但 Eligible Warps 仅 0.2 且 Long Scoreboard 为主要等待原因，说明值得检查访存依赖、合并访存、缓存和数据复用。DRAM Throughput 仅 22%，不能据此断言带宽饱和；也不应不计成本提高 Occupancy。

## 九、建立标准的 GPU 性能优化流程

今天最重要的工程思想是：

**Don't guess. Measure.**

不要因为一个 Kernel 很慢，就默认它需要更多 Shared Memory、更高 Occupancy 或更低精度。先通过 Profiling 找到证据，再选择优化手段。

---

## 当前续学路径

**下一节（第 9 课）：GEMM 与 CUDA Tiling——从零实现一个矩阵乘法 Kernel。**

前八节建立了 GPU 硬件与性能分析的基础。下一节开始，我们将把 Shared Memory、Coalescing、Bank Conflict、Occupancy 和 Roofline 真正应用到 LLM 最核心的计算算子——矩阵乘法中，并逐步理解 cuBLAS 为什么能够如此高效。

本节采用同步与异步提交的对比作为新实验。CUDA 代码未在真实 NVIDIA GPU 上实测，模拟性能报告仅用于教学。不同 GPU 和工具版本的指标名称及采集权限可能存在差异。参见[原第 8 课](08-nsight-compute.md)。

官方参考资料已于 2026 年 12 月 27 日查阅：[NVIDIA Developer Tools](https://developer.nvidia.com/tools-downloads/) · [Nsight Systems Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
