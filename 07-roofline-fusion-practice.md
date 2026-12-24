# GPU 与 AI 推理工程 · 第 7 课加练 · Kernel Fusion

2026 年 12 月 24 日 · 约 10 分钟

本练习补充[原第 7 课](07-roofline.md)，以算子融合为例。

## Roofline Model：如何定量判断 GPU Kernel 的性能瓶颈？

关键词：Arithmetic Intensity · FLOPS · Memory Bandwidth · Ridge Point · Compute-bound · Memory-bound

上一节我们学习了 Occupancy、Register Pressure 和 Latency Hiding，理解了 GPU 如何通过调度其他 Warp 隐藏指令与访存延迟。

此前几节课介绍的优化技术，包括 Shared Memory、Memory Coalescing、Bank Conflict Avoidance，都有各自适用的场景。

但在真正的工程实践中，面对一个执行缓慢的 Kernel，我们首先应该回答：

**究竟应该优化计算，还是优化数据搬运？优化之后，理论上还能快多少？**

今天学习的 Roofline Model，就是 GPU 性能工程中用于回答这些问题的定量分析工具。

## 一、GPU 性能的两个物理上限（2 分钟）

假设我们有一张用于教学的 GPU：

FP32 Peak Compute

**20 TFLOPS**

每秒最多执行 20 万亿次浮点运算

Memory Bandwidth

**500 GB/s**

每秒最多传输 500 GB 显存数据

以上为教学假设，并非某款 GPU 的实际规格。

假设一个 Kernel 需要完成 $F$ 次浮点运算，同时搬运 $D$ Bytes 的显存数据。

那么计算所需的理论最短时间为：

$$
T_{\text{compute}}=\frac{F}{P_{\text{peak}}}
$$

数据搬运所需的理论最短时间为：

$$
T_{\text{memory}}=\frac{D}{B_{\text{peak}}}
$$

假设计算和数据搬运能够理想重叠，那么：

$$
\boxed{
T_{\min}=\max(T_{\text{compute}},T_{\text{memory}})
}
$$

实际执行时间不能低于这个理想下界。

### 一个直观的例子

假设 Kernel 需要执行 100 GFLOPs 的计算，同时搬运 10 GB 数据。

计算所需时间 **5 ms**

数据搬运所需时间 **20 ms**

---

理论最短执行时间

**20 ms**

即使把 GPU 的计算能力从 20 TFLOPS 提升至 40 TFLOPS，理论执行时间下界仍然是 20 ms。

因为在这个案例中，Memory Bandwidth 才是更严格的性能上限。

## 二、Arithmetic Intensity：衡量计算与访存的比例（2 分钟）

Arithmetic Intensity（算术强度）定义为：

$$
\boxed{I=\frac{\text{FLOPs}}{\text{Bytes}}}
$$

它描述的是：**每搬运一个 Byte 的数据，能够执行多少次浮点运算。**

例如，一个最简单的 CUDA 向量加法：

```cpp
c[i] = a[i] + b[i];
```

假设数据类型为 FP32，每个元素占 4 Bytes。

| 操作 | 数据量或计算量 |
|--------|--------|
| 读取 `a[i]` | 4 Bytes |
| 读取 `b[i]` | 4 Bytes |
| 写入 `c[i]` | 4 Bytes |
| 浮点加法 | 1 FLOP |

因此：

$$
I=\frac{1}{12}\approx0.0833
$$

在上述教学 GPU 上，如果这些逻辑数据流量全部由显存承担，那么带宽所允许的最大计算吞吐为：

$$
P=500\times0.0833
\approx41.7\text{ GFLOPS}
$$

向量加法的带宽约束下的计算吞吐上限

**41.7 GFLOPS**

约 0.21% 的 FP32 峰值算力 峰值：20,000 GFLOPS

即使这个 Kernel 已经非常高效，浮点计算吞吐也可能只达到 GPU 理论峰值的 0.21%。

这不是程序写得差，而是计算任务本身没有提供足够的浮点计算工作。

## 三、理解完整的 Roofline Model（2 分钟）

将计算吞吐上限与内存带宽上限结合起来：

$$
\boxed{
P_{\max}=\min(P_{\text{peak}},B_{\text{peak}}\times I)
}
$$

两条性能边界的交点叫作 **Ridge Point（屋脊点）**。

$$
I_{\text{ridge}}=\frac{P_{\text{peak}}}{B_{\text{peak}}}
$$

对于我们的教学 GPU：

$$
I_{\text{ridge}}=\frac{20000}{500}
=40\text{ FLOP/Byte}
$$

NVIDIA 的 Nsight Compute 正是使用类似的 Roofline Chart，将 Kernel 的实测计算吞吐和 Arithmetic Intensity 放到同一张图中进行分析。

### 静态 Roofline 参数练习

采用教学假设 20 TFLOP/s、500 GB/s（0.5 TB/s），计算两条性能边界：

| 算术强度（FLOP/B） | 带宽上限（TFLOP/s） | 综合上限（TFLOP/s） |
|---:|---:|---:|
| 10 | 5 | 5 |
| 40 | 20 | 20 |
| 100 | 50 | 20 |

屋脊点为 40 FLOP/B。若强度为 10，带宽翻倍将理论上限从 5 提高到 10 TFLOP/s；仅计算峰值翻倍仍是 5 TFLOP/s。这里是理论模型，不是 GPU 实测。

### Roofline 最容易被误解的地方

一个 Kernel 的 Arithmetic Intensity 位于 Ridge Point 左边，并不意味着它已经耗尽了显存带宽。

例如，一个 Kernel 的理论吞吐上限为 500 GFLOPS，但实际上只有 50 GFLOPS，它可能还存在其他问题。

| 性能现象 | 可能原因 |
|--------|--------|
| 接近倾斜的 Roofline | 显存带宽接近饱和 |
| 接近水平的 Roofline | 计算流水线接近饱和 |
| 远低于两条边界 | Occupancy、访存延迟、数据依赖、同步等问题 |

这就与上一节的 Latency Hiding 建立了联系。

**Roofline 告诉你性能的理论上限，Profiling 才能进一步解释为什么没有达到上限。**

## 四、NVIDIA GPU 实验：通过 Kernel Fusion 提高算术强度（2 分钟）

这一次我们不改变计算量，而是减少数据搬运量，从而观察 Arithmetic Intensity 的提升。

假设我们需要执行：

$$
t_i=2x_i+1
$$

$$
y_i=t_i^2+t_i
$$

两个表达式各可以用一次 FMA（Fused Multiply-Add）实现，总计算量为每元素 4 FLOPs。

**两个独立 Kernel**

Global: X

Kernel A

t = 2x + 1

**Global: T**

中间数组

Kernel B

y = t² + t

Global: Y

**16 B**

逻辑流量 / 元素

**融合 Kernel**

Global: X

Fused Kernel

t = 2x + 1

Register: t

y = t² + t

Global: Y

**8 B**

逻辑流量 / 元素

| 指标 | 独立 Kernel | Fused Kernel |
|--------|--------|--------|
| 浮点运算量 / 元素 | 4 FLOPs | 4 FLOPs |
| Global Memory 逻辑流量 | 16 B | 8 B |
| Arithmetic Intensity | 0.25 | 0.5 |
| Kernel Launch 次数 | 2 | 1 |
| 假设带宽下的吞吐上限 | 125 GFLOPS | 250 GFLOPS |

计算量没有减少，但理想的数据流量减少了一半，算术强度提高了一倍。

### 完整 CUDA 实验

将以下代码保存为 `roofline.cu`。

整理版实验改进：两个模式独立初始化并验证输出，避免遗漏写入时误用前一模式残留的正确值；验证不计入计时。此版本仍未在 NVIDIA GPU 上运行。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int N = 1 << 24;
constexpr int B = 256;
constexpr int REPEAT = 20;

__global__ void stage1(const float* x, float* t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    t[i] = fmaf(2.0f, x[i], 1.0f);
}

__global__ void stage2(const float* t, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = t[i];
    y[i] = fmaf(v, v, v);
}

__global__ void fused(const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // 中间结果通常保存在 Register
    float t = fmaf(2.0f, x[i], 1.0f);
    y[i] = fmaf(t, t, t);
}

int main() {
    size_t bytes = size_t(N) * sizeof(float);
    float *x, *t, *y;

    CHECK(cudaMalloc(&x, bytes));
    CHECK(cudaMalloc(&t, bytes));
    CHECK(cudaMalloc(&y, bytes));

    std::vector<float> input(N), result(N);

    for (int i = 0; i < N; ++i)
        input[i] = float(i % 1024) / 1024.0f;

    CHECK(cudaMemcpy(x, input.data(), bytes,
                     cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int mode = 0; mode < 2; ++mode) {
        auto launch = [&](bool validate = false) {
            if (mode == 0) {
                stage1<<<N/B, B>>>(x, t);
                if (validate) CHECK(cudaGetLastError());
                stage2<<<N/B, B>>>(t, y);
                if (validate) CHECK(cudaGetLastError());
            } else {
                fused<<<N/B, B>>>(x, y);
                if (validate) CHECK(cudaGetLastError());
            }
        };

        // 单独验证：FP32 全 1 位模式为 NaN，遗漏写入可被检测
        CHECK(cudaMemset(y, 0xff, bytes));
        if (mode == 0) CHECK(cudaMemset(t, 0xff, bytes));
        launch(true);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(result.data(), y, bytes,
                         cudaMemcpyDeviceToHost));

        int errors = 0;
        for (int i = 0; i < N; ++i) {
            float v = std::fma(2.0f, input[i], 1.0f);
            float expected = std::fma(v, v, v);
            if (!std::isfinite(result[i]) || result[i] != expected)
                ++errors;
        }
        if (errors != 0) {
            fprintf(stderr, "%s validation failed: %d errors\n",
                    mode ? "Fused" : "Split", errors);
            return EXIT_FAILURE;
        }

        // Warmup
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaEventRecord(start));

        for (int r = 0; r < REPEAT; ++r)
            launch();

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        ms /= REPEAT;

        double flops = 4.0 * N;
        double traffic = (mode ? 8.0 : 16.0) * N;

        double gflops = flops / (ms * 1e6);
        double bandwidth = traffic / (ms * 1e6);

        printf("%s: %.4f ms, %.2f GFLOPS, "
               "%.2f GB/s, errors=%d\n",
               mode ? "Fused" : "Split",
               ms, gflops, bandwidth, errors);
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(x));
    CHECK(cudaFree(t));
    CHECK(cudaFree(y));
}
```

编译运行：

```bash
nvcc -O3 -std=c++17 roofline.cu -o roofline
./roofline
```

两个版本都应该输出 `errors=0`。实际耗时需要自行测量。实验约占用 192 MiB 的设备数组存储空间。

进一步使用 Nsight Compute：

```bash
ncu --section SpeedOfLight_RooflineChart \
    --kernel-name regex:fused \
    --launch-count 1 \
    -o roofline_report \
    ./roofline
```

生成的报告可以通过 Nsight Compute GUI 打开，查看真实 Kernel 的 Roofline 位置。该 Section 的用法可以参考 NVIDIA 的 [Roofline Analysis 教程](https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis/)。

注意，代码打印的 GB/s 是基于逻辑流量计算的 Effective Bandwidth，不是硬件实测 DRAM Bandwidth。Nsight Compute 则能提供硬件计数器数据。

另外，融合前后的 Kernel Launch 数量也发生了变化，因此实际加速比不一定恰好为两倍。

例如，仅作算术演示：当 N = 2^24，假设 Split 耗时 1.00 ms、Fused 耗时 0.75 ms，输出吞吐提升约 1.33 倍；按逻辑字节计算的 GB/s 却从 268.44 降到 178.96，因为分子也改变了（16N → 8N B）。两者都不是实测 DRAM 带宽。

上面的 Nsight Compute 命令只采集 Fused。若要归因，分别分析 stage1、stage2 和 fused 的 DRAM/L2 流量，并用不带 profiler 的 CUDA Event 测量整条路径；不要简单累加 profiler 中的单核时间作为端到端时间。注意 replay 和 cache-control 设置，默认 replay 可能清空缓存，不能直接代表生产者刚写入后消费者读取的缓存状态。参见 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

## 五、无需 GPU：计算一个 Kernel 的理论性能（1 分钟）

使用 Python 标准库，根据计算量和数据搬运量估算性能上限。

```python

PEAK_FLOPS = 20e12
MEM_BW = 500e9

def roofline(flops, traffic_bytes):
    intensity = flops / traffic_bytes

    compute_time = flops / PEAK_FLOPS
    memory_time = traffic_bytes / MEM_BW

    lower_bound = max(compute_time, memory_time)
    peak = flops / lower_bound

    print(f"AI: {intensity:.2f} FLOP/Byte")
    print(f"Compute time: {compute_time*1000:.3f} ms")
    print(f"Memory time: {memory_time*1000:.3f} ms")
    print(f"Time lower bound: {lower_bound*1000:.3f} ms")
    print(f"Performance ceiling: {peak/1e12:.3f} TFLOPS")

print("Before optimization:")
roofline(100e9, 10e9)

print("\nAfter optimization:")
roofline(100e9, 1e9)
```

预期结果：

| 指标 | 优化前 | 优化后 |
|--------|--------|--------|
| 计算量 | 100 GFLOPs | 100 GFLOPs |
| 数据搬运量 | 10 GB | 1 GB |
| Arithmetic Intensity | 10 | 100 |
| 计算时间下界 | 5 ms | 5 ms |
| 访存时间下界 | 20 ms | 2 ms |
| 理论执行时间下界 | 20 ms | 5 ms |

这里出现了一个非常重要的性能工程现象：**Bottleneck Shifting（瓶颈转移）**。

优化前是 Memory-bound，优化后变成了 Compute-bound。此时再减少数据搬运量，已经无法进一步降低这个简化模型中的执行时间下界。

## 六、真实工程场景：LLM 的 SwiGLU 算子融合（1 分钟）

在许多现代 LLM 的 Feed-Forward Network 中，会使用 SwiGLU 激活结构：

$$
Y=\operatorname{SiLU}(G)\odot U
$$

其中：

$$
\operatorname{SiLU}(x)=x\cdot\sigma(x)
$$

使用普通 PyTorch Eager 可以表达为：

```python
gate = torch.nn.functional.silu(gate)
output = gate * up
```

假设 Gate 和 Up 都是 FP16 Tensor，且每个中间结果也以 FP16 存储。

**SwiGLU 逐元素部分的逻辑内存流量（FP16）**

| 路径 | 读写次数（每元素） | 逻辑流量 |
|---|---:|---:|
| 分离 | 5（读 Gate、写 SiLU、读 SiLU、读 Up、写输出） | 10 B |
| 融合 | 3（读 Gate、读 Up、写输出） | 6 B |

逻辑流量减少 **40%**。

仅计算激活与逐元素乘法，不包含前面的矩阵乘法，也不考虑 Cache 和中间精度变化。

通过融合，GPU 可以尽可能在 Register 中保存 SiLU 的中间结果，避免将临时 Tensor 写入 Global Memory 后又重新读取。

这就是为什么 AI 推理工程师会大量研究 Kernel Fusion。

但对于 SiLU 中的指数运算，还需要考虑专用数学指令的吞吐限制，不能简单地用普通 FP32 FMA 的 FLOPS 峰值完全描述性能。

## 七、自测题

假设一张 GPU 具有以下规格：

| 硬件指标 | 数值 |
|--------|--------|
| FP32 峰值吞吐 | 40 TFLOPS |
| 显存带宽 | 1 TB/s |
| Kernel Arithmetic Intensity | 10 FLOP/Byte |

**这个 Kernel 的理论计算吞吐上限是多少？哪项优化能够直接提高该上限？**

A. 40 TFLOPS，增加 CUDA Core

B. 10 TFLOPS，提高显存带宽

C. 10 TFLOPS，仅提高计算峰值

D. 40 TFLOPS，提高 Occupancy

**答案：B。** 带宽允许的上限 = 1 TB/s × 10 FLOP/B = 10 TFLOP/s。综合上限为 min(40, 10) = 10 TFLOP/s。提高带宽能直接抬高该理论上限，仅提高计算峰值不能。Occupancy 优化可能让实测值更接近上限，但不直接改变这两个设定的硬件峰值。

## 八、本节知识总结

现在我们已经建立了一套相对完整的 GPU 性能分析框架。

| 已学优化技术 | 对性能的主要作用 |
|--------|--------|
| Shared Memory / Data Reuse | 减少重复数据搬运 |
| Memory Coalescing | 提高 Global Memory 访问效率 |
| Bank Conflict Avoidance | 提高 Shared Memory 并行访问效率 |
| Occupancy / Latency Hiding | 提高硬件资源的实际利用率 |
| Kernel Fusion | 减少中间 Tensor 的物化 |
| Roofline Model | 定量分析计算与访存性能上限 |

今天最需要记住的三个公式：

Arithmetic Intensity

$$
I=\frac{FLOPs}{Bytes}
$$

---

Performance Ceiling

$$
P_{\max}=\min(P_{\text{peak}},B_{\text{peak}}I)
$$

---

Ridge Point

$$
I_{\text{ridge}}=\frac{P_{\text{peak}}}{B_{\text{peak}}}
$$

**优化 GPU Kernel 之前，先计算理论性能上限，再决定优化方向，而不是直接修改代码。**

---

## 当前续学路径

**下一节（第 8 课）：GPU Profiling 实战——Nsight Systems 与 Nsight Compute。**

我们将研究如何从真实的 GPU 性能报告中识别 Kernel Launch Overhead、Memory Throughput、SM Throughput、Warp Stall 和 Long Scoreboard，并建立一套完整的性能诊断流程。

本节采用 Kernel Fusion 作为新实验，补充原第 7 课的 FMA 循环实验。CUDA 实验尚未在真实 NVIDIA GPU 上执行，文中的性能上限均为理论计算。

参考资料（2026 年 12 月 24 日查阅）：

- [NVIDIA Nsight Compute Profiling Guide — Roofline Charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [NVIDIA GPU Performance Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/)
- [NERSC — Roofline Performance Model](https://docs.nersc.gov/tools/performance/roofline/)
