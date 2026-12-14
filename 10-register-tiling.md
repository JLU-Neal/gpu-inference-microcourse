# Register Tiling：为什么一个 GPU Thread 要计算多个输出？

关键词：Register Tiling · Thread-Level Data Reuse · FMA · ILP · Register Pressure

上一节我们实现了第一个 Tiled GEMM，通过 Shared Memory 复用矩阵数据，减少重复的 Global Memory 读取。

今天再深入一层：**数据已经加载到 Shared Memory，能否进一步减少 Shared Memory 访问，让每个线程执行更多有效计算？**

这正是 Register Tiling 的核心，也是 CUTLASS、Triton 等高性能 GEMM 实现中的重要设计思想。

## 一、上一节的 GEMM 还有什么优化空间？（2 分钟）

回顾之前的计算：

$$
C[i,j]=\sum_{k=0}^{K-1}A[i,k]B[k,j]
$$
上一节，每个线程负责一个输出元素：

```cpp
float sum = 0.0f;

for (int k = 0; k < TILE; ++k) {
    sum = fmaf(As[ty][k], Bs[k][tx], sum);
}
```

其中：

- `As` 和 `Bs` 存放在 Shared Memory。
- `sum` 通常存放在 Register 中。
- 每轮从 Shared Memory 取两个值，执行一个 FMA。

这里还有一层数据复用没有充分利用。

考虑同一行的两个输出：

$$
C[i,j]=\sum_k A[i,k]B[k,j]
$$
$$
C[i,j+1]=\sum_k A[i,k]B[k,j+1]
$$
它们需要的 **A\[i,k\] 完全相同**。

如果把这两个输出交给同一个线程计算，这个线程就可以把 `A[i,k]` 读取到 Register，一次服务两个 FMA。

**一个线程计算两个输出**

Register 中保存

**a = As\[row\]\[k\]**

**acc0**

a × B\[k,j\]

**acc1**

a × B\[k,j+1\]

一个 A 值供给两个独立的乘加操作。两个累加器都由同一线程持有。

对应代码只需要：

```cpp
float acc0 = 0.0f;
float acc1 = 0.0f;

for (int k = 0; k < TILE; ++k) {
    float a = As[ty][k];

    acc0 = fmaf(a, Bs[k][tx], acc0);
    acc1 = fmaf(a, Bs[k][tx + TILE], acc1);
}
```

这个改动同时带来两种潜在收益：

**Register Reuse**：同一个 `a` 可以在同一线程中使用两次，不必为每个输出重新访问 Shared Memory。

**Instruction-Level Parallelism（ILP）**：`acc0` 和 `acc1` 是两条独立的累加链，硬件有机会交错执行，以隐藏部分 FMA 数据依赖延迟。

注意：CUDA 源码中的局部变量不一定全部放进物理 Register；实际分配由编译器决定。

## 二、计算映射发生了什么变化？（2 分钟）

上一节：

- 每个 Block 有 16×16 = 256 个 Threads。
- 每个 Thread 计算一个输出。
- 整个 Block 计算 16×16 个输出。

本节：

- 仍然使用 256 个 Threads。
- 每个 Thread 计算两个输出。
- 整个 Block 计算 16×32 个输出。

普通 Tiling

示意：每线程 1 个输出

Register Tiling

示意：每线程 2 个输出

两图缩小显示，实际分别为 16×16 和 16×32。右图中同一线程负责左右两个子区域中对应位置的元素。

### Arithmetic Intensity 会怎样改变？

先只计算一个 K Tile 的输入加载，不计输出写回。

普通 16×16 GEMM：

$$
\begin{aligned}
\text{FLOPs} &= 2\times16^3=8192\\
\text{Input Bytes} &= (256+256)\times4=2048\\
I &= 4\ \text{FLOP/Byte}
\end{aligned}
$$
Register Tiling 版本每个 Block 计算 16×32 个输出：

$$
\begin{aligned}
\text{FLOPs} &= 2\times16\times32\times16=16384\\
\text{Input Bytes} &= (256+512)\times4=3072\\
I &\approx5.33\ \text{FLOP/Byte}
\end{aligned}
$$
计算量翻倍，但 A Tile 不需要额外读取。

| 每线程输出数量 | Block 输出形状 | A/B Tile 元素数 | FLOP/Byte |
|---:|---:|---:|---:|
| 1 | 16×16 | 256 / 256 | 4.00 |
| 2 | 16×32 | 256 / 512 | 5.33 |
| 4 | 16×64 | 256 / 1024 | 6.40 |

这是单轮 Tile 的简化输入流量模型。更大的 Thread Tile 也需要更多 Register，性能不保证随输出数量单调增加。

这里有一个重要的联系：第 06 课我们学过 Register Pressure。现在你可以看出，**数据复用与 Occupancy 是相互制约的**。

## 三、NVIDIA GPU 实验：每线程 1 个 vs 2 个输出（3 分钟）

这次我们用同样数量的 Threads、同样的矩阵和计算精度，比较两个 CUDA Kernel。

为了突出核心原理，矩阵大小固定为 1024×1024，能够被 Tile Size 16 整除。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while(0)

constexpr int N = 1024;
constexpr int T = 16;
constexpr int REPEAT = 10;

// 版本 A：每个 Thread 计算 1 个输出
__global__ void gemm1(
    const float* A, const float* B, float* C
) {
    __shared__ float As[T][T], Bs[T][T];

    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * T + y;
    int col = blockIdx.x * T + x;

    float acc = 0.0f;

    for (int q = 0; q < N / T; ++q) {
        As[y][x] = A[row*N + q*T + x];
        Bs[y][x] = B[(q*T+y)*N + col];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < T; ++k)
            acc = fmaf(As[y][k], Bs[k][x], acc);

        __syncthreads();
    }

    C[row*N + col] = acc;
}

// 版本 B：每个 Thread 计算 2 个输出
__global__ void gemm2(
    const float* A, const float* B, float* C
) {
    __shared__ float As[T][T], Bs[T][2*T];

    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * T + y;
    int col0 = blockIdx.x * (2*T) + x;
    int col1 = col0 + T;

    float acc0 = 0.0f, acc1 = 0.0f;

    for (int q = 0; q < N / T; ++q) {
        As[y][x] = A[row*N + q*T + x];

        Bs[y][x] = B[(q*T+y)*N + col0];
        Bs[y][x+T] = B[(q*T+y)*N + col1];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < T; ++k) {
            float a = As[y][k];
            acc0 = fmaf(a, Bs[k][x], acc0);
            acc1 = fmaf(a, Bs[k][x+T], acc1);
        }

        __syncthreads();
    }

    C[row*N + col0] = acc0;
    C[row*N + col1] = acc1;
}

void launch(int version, float* a, float* b, float* c) {
    dim3 block(T, T);
    dim3 grid(N / (version == 1 ? T : 2*T), N/T);

    if (version == 1)
        gemm1<<<grid, block>>>(a, b, c);
    else
        gemm2<<<grid, block>>>(a, b, c);

    CHECK(cudaGetLastError());
}

float measure(int version, float* a, float* b, float* c) {
    launch(version, a, b, c);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    for (int i = 0; i < REPEAT; ++i)
        launch(version, a, b, c);

    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return ms / REPEAT;
}

int main() {
    size_t bytes = size_t(N)*N*sizeof(float);
    std::vector<float> ones(size_t(N)*N, 1.0f);
    std::vector<float> result(size_t(N)*N);

    float *a, *b, *c;
    CHECK(cudaMalloc(&a, bytes));
    CHECK(cudaMalloc(&b, bytes));
    CHECK(cudaMalloc(&c, bytes));

    CHECK(cudaMemcpy(a, ones.data(), bytes,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b, ones.data(), bytes,
                     cudaMemcpyHostToDevice));

    for (int v = 1; v <= 2; ++v) {
        float ms = measure(v, a, b, c);
        CHECK(cudaMemcpy(result.data(), c, bytes,
                         cudaMemcpyDeviceToHost));

        float error = 0;
        for (float x : result)
            error = std::max(error, std::fabs(x - N));

        printf("GEMM%d: %.4f ms, max error: %.4f\n",
               v, ms, error);
    }

    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
}
```

**编译与运行**

```bash
nvcc -O3 -std=c++17 \
  -Xptxas=-v gemm_regtile.cu -o gemm_regtile

./gemm_regtile
```

预期两个版本的 `max error` 都是 `0.0000`。

实际执行时间由 GPU 和 CUDA 编译器决定，不应预设 GEMM2 一定更快。

### 实验重点观察什么？

| 维度 | GEMM1 | GEMM2 |
|--------|--------|--------|
| Threads / Block | 256 | 256 |
| 输出元素 / Thread | 1 | 2 |
| 输出 Tile | 16×16 | 16×32 |
| 累加器 / Thread | 1 | 2 |
| Shared Memory / Block | 2 KiB | 3 KiB |
| Grid Block 数 | 4096 | 2048 |

编译时观察 `ptxas info` 中两种 Kernel 的 Registers/thread、Shared Memory 和 Spilling 信息，再对照执行耗时。

你可以进一步尝试：

```bash
ncu --section Occupancy \
    --section SchedulerStats \
    ./gemm_regtile
```

注意，这个实验除了 Register Reuse，也改变了 Block 的输出尺寸、Shared Memory 使用量和 Grid 数，因此若出现性能差异，不能简单归因于寄存器复用一个因素。必须结合 Profiling 结果判断。

## 四、无需 GPU 的替代练习（1 分钟）

用 Python 计算不同 Register Tile 大小的理论数据复用效率：

```python

T = 16

for outputs_per_thread in [1, 2, 4, 8]:
    a_loads = T * T
    b_loads = T * T * outputs_per_thread

    flops = 2 * T**3 * outputs_per_thread
    bytes_read = (a_loads + b_loads) * 4

    ai = flops / bytes_read

    print(
        f"Outputs/thread={outputs_per_thread}, "
        f"AI={ai:.2f} FLOP/Byte"
    )
```

预期得到：

```text
Outputs/thread=1, AI=4.00 FLOP/Byte
Outputs/thread=2, AI=5.33 FLOP/Byte
Outputs/thread=4, AI=6.40 FLOP/Byte
Outputs/thread=8, AI=7.11 FLOP/Byte
```

从数学上看，当输出数量继续增加，AI 会逐渐接近 8 FLOP/Byte，而不是无限增长。

这是因为 B Tile 的数据量也在增加。仅仅沿输出列方向复用 A，只能带来有限改善。

这提示我们下一步：**既沿行方向复用 B，又沿列方向复用 A，形成二维 Register Tile（Outer Product）**。高性能 GEMM 通常会采用这种更完整的线程级分块思想。

## 五、真实工程场景：Transformer Prefill 中的 GEMM（1 分钟）

以一个 Transformer FFN 的线性层为例：

$$
X_{[128,4096]}\times W_{[4096,11008]}
$$
这可以视为一个大型矩阵乘法。

在 Prefill 阶段，多个 Token 的输入可以复用相同的 Weight Tile；Block 内又可以使用 Shared Memory，让多线程共享数据；而 Register Tiling 则进一步让单个线程复用数据并维护多个输出累加器。

这构成了一个层次化的复用体系：

**HBM / Global Memory**

存放大型权重矩阵和输入

**Shared Memory**

Block 级 Tile 复用

**Registers**

Thread 级复用及多个 Accumulators

**FMA / MMA**

执行乘加运算

NVIDIA CUTLASS 的 GEMM 实现正是利用 Threadblock、Warp、Thread 多层级 Tiling 来适配 GPU 的计算和存储架构。现代 Tensor Core GEMM 则进一步使用专用 MMA 指令，而不是只依靠标量 FMA。

另外，Register Tiling 并不是越大越好：累加器过多会增加 Register Pressure，可能降低 Occupancy，甚至产生 Register Spilling。

## 六、自测题（1 分钟）

一个 GEMM Kernel 原本每线程维护 1 个累加器。现在改为每线程维护 8 个累加器，数据复用更充分，但实际 Kernel 却变慢了。

**最合理的解释是什么？**

A. Register 的访问速度一定比 Shared Memory 慢

B. 更多累加器可能增加 Register Pressure，降低 Occupancy 或引发 Spilling

C. GPU 不允许一个线程计算多个输出

D. Arithmetic Intensity 越高，计算吞吐一定越低

<details>
<summary>答案与解析</summary>

B。更多累加器可能增加寄存器压力，降低驻留 Warp 数或触发 spill。

</details>

## 本节总结

今天最重要的概念是：

**Shared Memory Tiling 让不同线程共享数据；Register Tiling 则让同一个线程复用数据，计算多个输出。**

现在我们已经完成了 GEMM 性能优化的两个关键步骤：Block-level Tiling 和 Thread-level Tiling。

**下一节（第 11 课）：Tensor Core 与 MMA 指令。** 我们将进一步学习为什么 GPU 能够通过专用矩阵乘加硬件，一次处理多个矩阵元素，以及 `mma.sync`、FP16、BF16、TF32 分别意味着什么。这会为后续使用 Triton 编写高性能矩阵乘法 Kernel 打下基础。

参考：[NVIDIA CUTLASS — Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html) · [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
