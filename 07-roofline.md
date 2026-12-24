# Roofline Model：如何判断 Kernel 是计算受限还是内存受限？

关键词：Arithmetic Intensity · FLOPS · Memory Bandwidth · Compute-Bound · Memory-Bound

上一节我们学习了 Occupancy、Register Pressure 和 Latency Hiding，理解了为什么 GPU 线程越多不一定越快。

今天要建立一套更系统的性能分析方法：**在优化 Kernel 之前，先判断它的理论性能瓶颈究竟在哪里。**

这也是分析 LLM Prefill 和 Decode 性能差异的重要基础。

## 一、GPU 性能有两种主要上限（2 分钟）

想象你在一座工厂工作：

- 工人每秒最多可以加工 60 万个零件。
- 运输系统每秒只能送来 1 万箱材料。
- 每箱材料能加工多少零件，决定工厂究竟受工人数量还是运输能力限制。

GPU 也是如此。

一个 GPU Kernel 的性能，至少受到两个重要资源的限制：

**Compute Throughput（计算吞吐）**：GPU 每秒最多完成多少次运算，通常用 TFLOP/s 表示。

**Memory Bandwidth（内存带宽）**：每秒能从某一层内存移动多少数据，通常用 GB/s 或 TB/s 表示。

我们需要一个指标把二者联系起来。

## 二、Arithmetic Intensity：每读取一个 Byte，做了多少次计算？（2 分钟）

Arithmetic Intensity，简称 AI，定义为：

$$
I=\frac{\text{FLOPs}}{\text{Bytes Transferred}}
$$
单位是 FLOP/Byte。

注意 FLOP 是运算次数，FLOP/s 才是计算速度。

例如 CUDA 中有一个向量计算：

```cpp
y[i] = a * x[i] + b;
```

如果 `a`、`b` 已在寄存器中，每个线程需要：

- 从内存读取一个 FP32 `x[i]`：4 Bytes。
- 执行一次乘法和一次加法：2 FLOPs（可由一条 FMA 指令完成）。
- 写入一个 FP32 `y[i]`：4 Bytes。

在忽略 Cache、额外访问等因素的理想模型中：

$$
I=\frac{2}{4+4}=0.25\ \text{FLOP/Byte}
$$
这个 Kernel 每完成 2 次运算，就需要移动 8 Bytes。

相对计算而言，它的数据移动量很大，因此很可能是 Memory-Bound。

反过来，如果数据加载到寄存器之后能够被重复使用 100 次，Arithmetic Intensity 就会明显增加。

## 三、Roofline Model：把性能瓶颈画出来（2 分钟）

Roofline Model 的核心公式非常简洁：

$$
\boxed{P_{\max}(I)=\min(P_{\text{peak}},B_{\text{peak}}\times I)}
$$
其中：

| 符号 | 含义 |
|--------|--------|
| $P_{\text{peak}}$ | 峰值计算吞吐，TFLOP/s |
| $B_{\text{peak}}$ | 峰值内存带宽，TB/s |
| $I$ | Arithmetic Intensity，FLOP/Byte |
| \(P_{\max}(I)\) | Roofline 预测的理论性能上限 |

我们假设有一张用于教学的 GPU：

计算吞吐上限

# 60 TFLOP/s

HBM 带宽上限

# 1 TB/s

这不是某款具体显卡的规格，而是为了方便计算。

**Roofline 性能上限示意图**

线性坐标的简化 Roofline。专业工具通常使用对数坐标。曲线表示性能上限，而非实际 Kernel 性能。

曲线左侧是一段向上的斜线。这表示随着 Arithmetic Intensity 增加，内存能够支撑的计算吞吐也增加。

右侧变成水平线，因为计算单元已经达到理论吞吐上限，再增加数据复用也无法突破计算能力本身。

两段线的交点叫 **Ridge Point（屋脊点）**：

$$
I^*=\frac{P_{\text{peak}}}{B_{\text{peak}}}
=\frac{60}{1}=60\ \text{FLOP/Byte}
$$
这意味着对于这张假想 GPU，在理想模型中：

- AI 低于 60：HBM 带宽给出的性能上限更严格。
- AI 高于 60：计算吞吐给出的性能上限更严格。

### 亲手计算不同 Kernel 的性能上限

**先算再对答案：** 假设峰值算力为 60 TFLOP/s、HBM 带宽为 1 TB/s。算术强度 $I$ 分别为 1、60、120 FLOP/B 时，理论性能上限各是多少？

<details>
<summary>查看答案</summary>

用 $P_{\max}(I)=\min(60,1\times I)$ 计算，以 TFLOP/s 为单位：

| 算术强度（FLOP/B） | 理论性能上限（TFLOP/s） | 哪个上限更严格 |
| ---: | ---: | --- |
| 1 | 1 | 带宽上限 |
| 60 | 60 | 带宽与算力上限相交 |
| 120 | 60 | 算力上限 |

</details>

这个模型仅考虑两个理想峰值，不包含访存延迟、指令依赖、Occupancy、Kernel Launch 等其他性能限制。

NVIDIA Nsight Compute 的 Roofline Chart 正是利用计算量、数据流量和硬件峰值来识别性能约束，并能扩展到不同缓存层级的 Roofline。

## 四、CUDA 实验：让同一份数据执行更多计算（2 分钟）

我们设计两个 Kernel：

- `K=1`：每个线程读取一个 `float`，执行 4 次 FMA，再写回。
- `K=64`：读取和写回的数据量相同，但在寄存器里重复执行 64 轮 FMA。

每次 FMA 算 2 FLOPs，因此循环主体执行约 `8 × K` FLOPs。忽略少量初始化和求和运算，每线程逻辑读写量为 8 Bytes，估算 AI 约为 `K FLOP/Byte`。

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
constexpr int RUNS = 10;

template<int K>
__global__ void rooflineKernel(
    const float* x, float* y
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float v = x[i];
    float a = v, b = v + 1.0f;
    float c = v + 2.0f, d = v + 3.0f;

    #pragma unroll 1
    for (int j = 0; j < K; ++j) {
        a = fmaf(a, 1.000001f, 0.001f);
        b = fmaf(b, 1.000002f, 0.002f);
        c = fmaf(c, 1.000003f, 0.003f);
        d = fmaf(d, 1.000004f, 0.004f);
    }

    y[i] = (a + b) + (c + d);
}

template<int K>
void benchmark(float* x, float* y) {
    rooflineKernel<K><<<N / B, B>>>(x, y);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    for (int r = 0; r < RUNS; ++r)
        rooflineKernel<K><<<N / B, B>>>(x, y);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= RUNS;

    double flops = 8.0 * K * N;
    double tflops = flops / (ms * 1e9);

    printf("K=%d | time=%.4f ms | %.3f TFLOP/s\n",
           K, ms, tflops);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

int main() {
    float *x, *y;
    size_t bytes = size_t(N) * sizeof(float);

    CHECK(cudaMalloc(&x, bytes));
    CHECK(cudaMalloc(&y, bytes));
    CHECK(cudaMemset(x, 0, bytes));

    benchmark<1>(x, y);
    benchmark<64>(x, y);

    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}
```

**GPU 运行命令：**

```bash
nvcc -O3 -std=c++17 roofline.cu -o roofline
./roofline
```

你将得到两组实际 Kernel 时间和估算计算吞吐。重点观察 K 增大后，TFLOP/s 是否提升、Kernel 时间是否同比例增加。

注意：这个实验不是严格的 HBM Roofline Benchmark。GPU Cache 可能复用数据，循环中的 FMA 又有数据依赖，导致执行受指令流水线限制。估算 FLOP 数也应在严谨 Profiling 时与编译器实际生成的指令核对。

如果安装了 Nsight Compute，可以分两次采集，每次只采一个预热后的 Kernel：

```bash
# K=1：跳过 1 次预热，采集该配置的第 1 次正式 launch
ncu --kernel-name regex:rooflineKernel --launch-skip 1 --launch-count 1 \
    --section SpeedOfLight_RooflineChart --print-details all ./roofline

# K=64：跳过 K=1 的 11 次 launch，以及 K=64 的 1 次预热
ncu --kernel-name regex:rooflineKernel --launch-skip 12 --launch-count 1 \
    --section SpeedOfLight_RooflineChart --print-details all ./roofline
```

`--launch-skip` 只数匹配过滤器的 launch。这里的 12 来自 `RUNS + 2`，修改循环次数后要一起调整。确认两份报告分别显示 `rooflineKernel<1>` 和 `rooflineKernel<64>`；如果当前版本找不到该 Section，可先用 `ncu --list-sections` 查看。命令按源码和工具文档核对，未在 GPU 上实测。Profiler 可能重放 Kernel，不要把采集期间的计时与直接运行 `./roofline` 得到的 CUDA Event 时间混用。

## 五、无 GPU 替代练习（1 分钟）

使用 Python 实现 Roofline 计算器，不需要显卡。

```python

def roofline(peak_tflops, bandwidth_tb, intensity):
    memory_ceiling = bandwidth_tb * intensity
    ceiling = min(peak_tflops, memory_ceiling)

    # 比较理论上限，不是实测的瓶颈诊断
    if memory_ceiling < peak_tflops:
        bottleneck = "Bandwidth Ceiling"
    elif memory_ceiling > peak_tflops:
        bottleneck = "Compute Ceiling"
    else:
        bottleneck = "Ridge Point"
    return ceiling, bottleneck

peak = 60
bandwidth = 1

for ai in [0.25, 1, 10, 60, 120]:
    perf, limit = roofline(peak, bandwidth, ai)
    print(f"AI={ai:6.2f}: {perf:6.2f} TFLOP/s, {limit}")
```

预测结果：

| AI (FLOP/B) | 理论吞吐上限 | 限制 |
|--------|--------|--------|
| 0.25 | 0.25 TFLOP/s | 内存带宽 |
| 1 | 1 TFLOP/s | 内存带宽 |
| 10 | 10 TFLOP/s | 内存带宽 |
| 60 | 60 TFLOP/s | 两种屋顶交点 |
| 120 | 60 TFLOP/s | 计算吞吐 |

这只是上限比较。即使 AI 很高，实际 Kernel 也可能由于指令依赖、低 Occupancy、访存延迟等原因，无法达到计算屋顶。

## 六、真实工程场景：为什么 LLM Prefill 和 Decode 的瓶颈不同？（1 分钟）

这是今天最值得带到实际工程中的知识。

Transformer 中的大量 Linear Layer 都可以写成矩阵乘法：

$$
Y=XW
$$
假设一个线性层的权重矩阵大小为 `4096 × 4096`，使用 FP16 存储。

同一个 Linear Layer，不同推理阶段

**Decode**

一个 Token 使用一次权重矩阵

**Prefill**

128 个 Token 共享一次权重加载

### Decode：Batch Size = 1

只处理一个 Token 时，这个线性层大致执行：

$$
2\times4096^2\approx3355\text{ 万 FLOPs}
$$
权重矩阵本身就占用：

$$
4096^2\times2=32\text{ MiB}
$$
如果权重从 HBM 加载一次，忽略其他数据流量：

$$
I_{\text{decode}}\approx1\text{ FLOP/Byte}
$$
如此低的 Arithmetic Intensity，通常容易受到内存带宽限制。

### Prefill：一次处理 128 个 Token

相同权重被重复用于 128 个 Token，计算量变成：

$$
2\times128\times4096^2\approx42.95\text{ 亿 FLOPs}
$$
假设权重加载一次、输入输出各传输一次，理想 AI 约为 120 FLOP/Byte，远高于单 Token Decode。

所以较长的 Prefill 往往更容易利用 GPU 的计算能力，而小 Batch Decode 经常受到权重与 KV Cache 访存限制。

这也是为什么 LLM 推理引擎经常使用 Continuous Batching：将多个请求的 Decode 合并，让权重在一次执行中服务更多 Token，从而增加数据复用。

不过这不是绝对规律。短 Prompt、不同 Batch Size、KV Cache 大小、权重量化、Tensor Core 精度以及模型结构，都可能改变最终瓶颈。

## 七、自测题（1 分钟）

一款 GPU 有以下指标：

- 峰值计算性能：80 TFLOP/s
- HBM 带宽：2 TB/s
- 某 Kernel 的 Arithmetic Intensity：10 FLOP/Byte

**问题：在 Roofline Model 下，该 Kernel 的理论吞吐上限是多少？主要受到什么限制？**

A. 80 TFLOP/s，Compute-Bound

B. 20 TFLOP/s，Memory-Bound

C. 10 TFLOP/s，Memory-Bound

D. 40 TFLOP/s，Compute-Bound

<details>
<summary>答案与解析</summary>

B。带宽上限是 2 TB/s × 10 FLOP/B = 20 TFLOP/s，低于算力峰值 80 TFLOP/s。

</details>

## 本节总结

今天我们建立了一个非常实用的性能分析框架：

**先计算 Arithmetic Intensity → 再与 GPU Ridge Point 比较 → 判断优先优化数据移动还是计算效率。**

以后你遇到性能较差的 GPU Kernel，不要一上来就增加线程数、Block Size 或 Register 使用量，而应该先理解它的硬件约束，再决定如何优化。

下一节（第 08 课）我们将进入 **CUDA Kernel 性能分析实战：用 Nsight Compute 识别瓶颈**。重点是如何看懂 SM Utilization、Memory Throughput、Warp Stall Reasons，以及如何将 Roofline 的理论分析转化为真实的优化决策。

延伸阅读：[NVIDIA Nsight Compute — Roofline Charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [NERSC Roofline Performance Model](https://docs.nersc.gov/tools/performance/roofline/)
