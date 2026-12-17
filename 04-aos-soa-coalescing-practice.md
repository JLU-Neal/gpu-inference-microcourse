# 第 04 课加练：AoS 与 SoA 的合并访存

约 10 分钟 · 建议先读[第 04 课主讲义](04-memory-coalescing.md)。

关键词：Memory Transaction · Sector · Alignment · Stride · AoS · SoA

上一节我们通过三点 Stencil 学习了如何利用 Shared Memory 减少重复读取。

今天我们研究另一个维度的问题：**即使读取次数完全相同，改变数据在内存中的分布，也可能显著影响 GPU 的执行效率。**

## 一、GPU 是怎样执行一次内存读取的？（2 分钟）

假设我们编写一个 CUDA Kernel：

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
float value = input[i];
```

从程序员的角度看，每个 Thread 都独立读取一个 4 Bytes 的 `float`。

但从硬件角度看，GPU 并不需要为 Warp 中的 32 个线程分别执行一次独立的显存传输。

对于 Compute Capability 6.0 及以上的 NVIDIA GPU，可以使用 **32 Bytes 对齐的 Sector（扇区）** 来分析 Warp 的 Global Memory 合并访存行为。硬件会将同一 Warp 中一条访存指令的访问请求尽可能合并。

**一个 Warp 读取连续的 32 个 float**

假设起始地址满足 32 Bytes 对齐，每个线程读取一个 FP32 元素。

一个 Sector 可以容纳：

$$
32/4=8\text{ floats}
$$

因此，32 个线程读取连续的 32 个 float，只需要覆盖：

$$
32/8=4\text{ Sectors}
$$

有效数据量是 128 Bytes，Sector 覆盖的数据量也是 128 Bytes。

这就是理想的 **Coalesced Memory Access（合并访存）**。

## 二、一个实际的软件工程问题：AoS 与 SoA（2 分钟）

假设我们正在开发一个 GPU 数据处理系统，每条记录包含四个 FP32 字段。

传统 C++ 代码可能这样设计：

```cpp
struct Record {
    float score;
    float weight;
    float bias;
    float threshold;
};

Record records[N];
```

这种布局叫作 **AoS（Array of Structures）**。

如果 GPU Kernel 只需要读取每条记录的 `score`：

```cpp
float value = records[i].score;
```

那么相邻线程虽然访问的是相邻记录，但它们实际读取的内存地址相隔 16 Bytes，而不是 4 Bytes。

另一种设计是 **SoA（Structure of Arrays）**：

```cpp
struct Records {
    float* scores;
    float* weights;
    float* biases;
    float* thresholds;
};
```

现在读取：

```cpp
float value = records.scores[i];
```

相邻线程就会访问连续的 float。

访问前两条记录时，AoS 的 `score` 位于字节偏移 0、16；SoA 的 `score` 位于 0、4。下面假设两种数组起点均按 32 B 对齐。

对于一个完整 Warp：

| 指标 | AoS | SoA |
|--------|--------|--------|
| 每线程读取 | 4 Bytes | 4 Bytes |
| 地址步长 | 16 Bytes | 4 Bytes |
| 有效数据量 | 128 Bytes | 128 Bytes |
| 覆盖的 Sector 数量 | 16 | 4 |
| Sector 覆盖字节数 | 512 B | 128 B |
| 有效数据占比 | 25% | 100% |

**两段代码具有相同的算法时间复杂度，却具有不同的内存访问效率。**

这也是 GPU 编程区别于普通业务软件开发的一个重要地方：数据结构的物理布局，本身就是性能设计的一部分。

## 三、静态练习：Stride 与 Alignment（1 分钟）

我们可以用一个简单公式模拟 Warp 中每个 Lane 访问的 Sector 编号。

$$
\operatorname{Address}(t)=4(t\times s+o)
$$

$$
\operatorname{Sector}(t)=
\left\lfloor\frac{\operatorname{Address}(t)}{32}\right\rfloor
$$

其中 $`s`$ 是 Stride（元素步长），$`o`$ 是 Offset（起始元素偏移）。

试算下表，并用第五节的 Python 代码核对：

| Stride | Offset | 触及的 Sector | 有效数据占比 |
|---:|---:|---:|---:|
| 1 | 0 | 4 | 100% |
| 1 | 1 | 5 | 80% |
| 8 | 0 | 32 | 12.5% |

模拟单个 Warp 的标量 FP32 读取，不包含 Cache 命中、其他 Warp 的数据复用和实际 DRAM 事务。

建议你尝试两组配置：

- Stride = 1，Offset 从 0 改成 1：Sector 数量由 4 增至 5。
- Stride = 8，Offset = 0：Sector 数量增至 32，有效数据占比只有 12.5%。

第一组说明，即使数据连续，**Alignment（内存对齐）** 仍然会影响访存效率。

第二组说明，当线程的访问步长足够大时，每个线程可能分别访问不同的 Sector。

## 四、NVIDIA GPU 实验：比较 AoS 与 SoA（3 分钟）

我们准备两份逻辑数据完全相同、但存储布局不同的数组。

两个 Kernel 都只读取 `score`，将它乘以 2，再写入输出数组。唯一主要区别是输入数据的访问布局。

将下面的代码保存为 `coalescing.cu`。

```cpp

#include <cuda_runtime.h>
#include <cmath>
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
constexpr int REPEATS = 30;

struct Record {
    float score, weight, bias, threshold;
};

// 初始化逻辑内容相同的两种布局
__global__ void init(Record* aos, float* soa) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = float(i) + 0.5f;

    aos[i] = {v, 1.0f, 2.0f, 3.0f};

    soa[i]       = v;
    soa[N + i]   = 1.0f;
    soa[2*N + i] = 2.0f;
    soa[3*N + i] = 3.0f;
}

// AoS: 相邻线程读取地址相隔 16 Bytes
__global__ void readAoS(
    const Record* input, float* output
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    output[i] = input[i].score * 2.0f;
}

// SoA: 相邻线程读取地址相隔 4 Bytes
__global__ void readSoA(
    const float* input, float* output
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    output[i] = input[i] * 2.0f;
}

int main() {
    static_assert(sizeof(Record) == 16);

    Record* aos;
    float *soa, *out;

    CHECK(cudaMalloc(&aos, N * sizeof(Record)));
    CHECK(cudaMalloc(&soa, 4ULL * N * sizeof(float)));
    CHECK(cudaMalloc(&out, N * sizeof(float)));

    init<<<N/B, B>>>(aos, soa);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    std::vector<float> result(N);

    for (int mode = 0; mode < 2; ++mode) {
        auto launch = [&]() {
            if (mode == 0)
                readAoS<<<N/B, B>>>(aos, out);
            else
                readSoA<<<N/B, B>>>(soa, out);
        };

        // Warmup
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaEventRecord(start));

        for (int r = 0; r < REPEATS; ++r)
            launch();

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        ms /= REPEATS;

        // 逻辑有效带宽：每元素读取 4B，写入 4B
        double bandwidth = 8.0 * N / (ms * 1e6);

        // 独立校验，不让上一轮输出掩盖漏写。0xff 的 FP32 位模式是 NaN。
        // 清空、单次执行和拷贝均在计时区间之外。
        CHECK(cudaMemset(out, 0xff, N * sizeof(float)));
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(
            result.data(), out, N * sizeof(float),
            cudaMemcpyDeviceToHost
        ));

        for (int i = 0; i < N; ++i) {
            float expected = 2.0f * i + 1.0f;
            if (!std::isfinite(result[i]) || result[i] != expected) {
                std::fprintf(stderr, "%s[%d]: expected %.1f, got %.1f\n",
                             mode == 0 ? "AoS" : "SoA",
                             i, expected, result[i]);
                return EXIT_FAILURE;
            }
        }

        printf("%s: %.4f ms, %.2f GB/s, errors=0\n",
               mode == 0 ? "AoS" : "SoA",
               ms, bandwidth);
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(aos));
    CHECK(cudaFree(soa));
    CHECK(cudaFree(out));
}
```

编译运行：

```bash
nvcc -O3 -std=c++17 coalescing.cu -o coalescing
./coalescing
```

两个版本都应该输出 `errors=0`。本例中的输入和预期结果可用 FP32 精确表示，逐项比较能同时发现漏写和读取错误索引。本实验需要约 144 MiB 的 GPU 数据存储空间，不包含 CUDA Runtime 的其他开销。

### 如何验证硬件确实进行了合并访存？

如果安装了 Nsight Compute，可以运行：

```bash
# 分开运行，各跳过匹配 Kernel 的一次预热
ncu --kernel-name regex:readAoS --launch-skip 1 --launch-count 1 \
    --section MemoryWorkloadAnalysis_Tables ./coalescing
ncu --kernel-name regex:readSoA --launch-skip 1 --launch-count 1 \
    --section MemoryWorkloadAnalysis_Tables ./coalescing
```

在 L1/TEX Cache 的 Global Load 统计中，重点寻找 `Sectors/Req`（每个请求平均覆盖的 Sector 数量）。

**理论预期：Global Load Sectors/Request**

理论值，假设所有 Lane 参与一次标量 32-bit 读取，并采用上述对齐布局，并非实测结果。

NVIDIA 的 Profiling Guide 将完整 Warp 的连续、对齐 32-bit 读取所对应的理想 `Sectors/Req` 定义为 4。这个指标可以帮助我们判断访存模式是否高效。

这里要注意：即使 AoS 的读取覆盖了四倍 Sector，SoA 也不一定能获得四倍的实际加速。输出写回、Cache、指令执行和其他硬件开销都会影响结果。

## 五、无需 GPU 的替代练习（1 分钟）

使用 Python 模拟单个 Warp 的访存请求。无需安装任何第三方库。

```python

WARP_SIZE = 32
FLOAT_BYTES = 4
SECTOR_BYTES = 32

def analyze(stride, offset=0):
    addresses = [
        (lane * stride + offset) * FLOAT_BYTES
        for lane in range(WARP_SIZE)
    ]

    sectors = {
        addr // SECTOR_BYTES
        for addr in addresses
    }

    useful = WARP_SIZE * FLOAT_BYTES
    covered = len(sectors) * SECTOR_BYTES
    efficiency = useful / covered

    print(
        f"Stride={stride:2d}, Offset={offset}, "
        f"Sectors={len(sectors):2d}, "
        f"Efficiency={efficiency:.1%}"
    )

for stride in [1, 2, 4, 8, 32]:
    analyze(stride)

analyze(stride=1, offset=1)
```

预期结果：

| Stride | Offset | Sectors | 有效数据占比 |
|--------|--------|--------|--------|
| 1 | 0 | 4 | 100% |
| 2 | 0 | 8 | 50% |
| 4 | 0 | 16 | 25% |
| 8 | 0 | 32 | 12.5% |
| 32 | 0 | 32 | 12.5% |
| 1 | 1 | 5 | 80% |

思考一下：为什么 Stride 从 8 增加到 32，Sector 数量没有继续增加？

因为 Warp 只有 32 个线程，在本例中每个线程只读取一个自然对齐的 float。当每个线程已经分别访问一个不同的 Sector 时，单条 Warp Load 覆盖的 Sector 数量就已经达到 32。

## 六、真实工程场景：LLM 的 KV Cache 布局（1 分钟）

假设一个简化的 KV Cache Tensor 使用以下布局：

```text
[sequence_length, num_heads, head_dim]
```

其中：

```text
sequence_length = 4096
num_heads       = 32
head_dim        = 128
dtype           = FP16
```

假设 Tensor 采用连续的 Row-Major 存储。

现在有两种 Warp 任务分配方式。

**方案 A：Warp 内线程沿 Head Dimension 读取**

Lane 0–31 读取同一个 Token、同一个 Head 的连续维度。

相邻 Lane 地址间隔 **2 Bytes**

---

**方案 B：Warp 内线程沿 Sequence Dimension 读取**

不同 Lane 读取不同 Token 中相同 Head、相同维度的数据。

相邻 Lane 地址间隔 **8192 Bytes**

下表假设每次执行单条标量读取指令，且第一个 Lane 的地址按 32 B 对齐。

因为两个相邻 Token 之间的内存跨度是：

$$
32\times128\times2=8192\text{ Bytes}
$$

所以两种访问模式的理论 Sector 效率差异非常明显。

| Warp 分配方式 | 有效数据 | Sector 数量 | 有效数据占比 |
|--------|--------|--------|--------|
| 沿 Head Dimension | 64 B | 2 | 100% |
| 沿 Sequence Dimension | 64 B | 32 | 6.25% |

这不意味着所有 Attention Kernel 都应该沿 Head Dimension 分配线程。真实推理引擎还需要考虑 KV Cache 分页布局、GQA、向量化读取、Reduction 和并行粒度。

但你现在已经具备了一种基础分析能力：**通过 Tensor Shape、Stride 和线程映射，推导 GPU 的访存效率。**

## 七、自测题

一个 Warp 的 32 个线程执行：

```cpp
float value = input[lane * 2 + 1];
```

假设 `input` 起始地址满足 32 Bytes 对齐，每个 float 为 4 Bytes。

**这次 Warp Load 覆盖多少个 Sector？有效数据占比是多少？**

A. 4 个 Sector，100%

B. 8 个 Sector，50%

C. 9 个 Sector，44.4%

D. 32 个 Sector，12.5%

<details>
<summary>答案与解析</summary>

B。字节偏移为 `4 * (2 * lane + 1)`，从 4 到 252，覆盖编号 0–7 的八个 32 B Sector。32 个线程各取 4 B，有效数据为 128 B，覆盖 256 B，有效占比为 50%。

</details>

## 本节总结

| 优化方式 | 核心目标 |
|--------|--------|
| Data Reuse（上一课） | 减少重复读取 |
| Memory Coalescing（本课） | 让同一条访存指令覆盖尽可能少的 Sector |
| Memory Alignment | 避免不必要的跨 Sector 访问 |
| Data Layout | 让数据的物理分布适应线程的访问方式 |

今天最重要的工程思维是：**不要只计算程序读取了多少数据，还要分析硬件为了满足这些读取请求，需要处理多少数据。**

CUDA 实验尚未在真实 GPU 上实测；访存推导不是实际耗时或 HBM 流量。

**下一节（第 5 课）：Shared Memory Bank Conflict。**

我们将从 Global Memory 进入 SM 内部，研究为什么已经把数据搬到了高速 Shared Memory，32 个线程仍然可能发生访问冲突，以及怎样通过 Padding 和数据布局解决这个问题。

参考资料（2026 年 12 月 17 日查阅）：[NVIDIA CUDA Best Practices Guide — Coalesced Access](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#coalesced-access-to-global-memory) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)