# CUDA Tiling 与 GEMM：GPU 如何高效完成矩阵乘法？

关键词：GEMM · Tiling · Data Reuse · Shared Memory · Arithmetic Intensity

上一节我们已经学会使用 Nsight Compute 分析 Kernel 的计算吞吐、访存瓶颈和 Warp Stall。

今天开始真正优化一个具有代表性的 GPU 算法：**矩阵乘法（GEMM，General Matrix Multiplication）**。

它是 Transformer 中 Linear Projection、QKV Projection 和 FFN 的核心计算。我们会从最朴素的 CUDA 实现开始，逐步优化成使用 Shared Memory Tiling 的版本。

## 一、为什么朴素矩阵乘法会浪费内存带宽？（2 分钟）

假设有两个矩阵：

$$
A\in\mathbb{R}^{M\times K},\quad B\in\mathbb{R}^{K\times N}
$$
我们要计算：

$$
C=A\times B
$$
其中：

$$
C[i,j]=\sum_{k=0}^{K-1}A[i,k]\times B[k,j]
$$
对于一个 $4\times4$ 的例子，每个输出元素都是 A 的一行与 B 的一列进行点积。

矩阵乘法如何计算 C\[1,2\]？

一个输出元素需要 K 次乘法及累加；多个输出元素会重复使用相同的 A、B 元素。

最直接的 CUDA Kernel 是：

```cpp
__global__ void matmulNaive(
    const float* A, const float* B,
    float* C, int N
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}
```

在这个实现中，**每个 Thread 负责计算 C 的一个元素**。

问题在于：计算相邻的 C 元素时，需要重复读取很多相同的 A 或 B 元素。虽然硬件 Cache 能缓解一部分重复访问，但线程之间没有显式组织数据复用。

这就引出了 Tiling。

## 二、Tiling：将大型矩阵拆成小块（2 分钟）

核心思想是：**不再让线程各自反复从 Global Memory 获取数据，而是让一个 Block 协作加载矩阵子块到 Shared Memory，再反复使用。**

假设 Tile Size = 16。

每个 Block 负责计算 C 中一个 $16\times16$ 的结果区域。

在每轮循环中：

1. 从 A 读取一个 $16\times16$ Tile。
2. 从 B 读取一个 $16\times16$ Tile。
3. 将二者放进 Shared Memory。
4. 利用这两个 Tile 计算 C 对应区域的部分结果。
5. 沿 K 方向移动到下一组 Tile，继续累加。

Tiled GEMM 的数据流

**A Tile**

16 × 16

**Shared A**

**B Tile**

16 × 16

**Shared B**

**16 × 16 个线程协作计算**

256 个输出累加器，每线程一个

每个输出在本轮完成 16 次乘加

**C Tile（16 × 16）**

在 Registers 中累加，全部 K Tile 处理完后写回

### 为什么它能提升 Arithmetic Intensity？

对于一轮 $T\times T$ 的 Tile 计算：

- A 和 B 各加载 $T^2$ 个 float。
- 合计加载 $2T^2\times4$ Bytes。
- 计算 $T^2$ 个输出，每个执行 T 次乘加，即 $2T^3$ FLOPs。

因此，按显式加载两个 Tile 的逻辑流量估算：

$$
I=\frac{2T^3}{8T^2}=\frac{T}{4}\ \text{FLOP/Byte}
$$
这意味着增大 Tile Size，可以提高每次 Global Memory 加载所支持的计算量。

| Tile 边长 | 每轮输入 float 数 | 每轮 FLOPs | FLOP/Byte |
|---:|---:|---:|---:|
| 8 | 128 | 1024 | 2 |
| 16 | 512 | 8192 | 4 |
| 32 | 2048 | 65536 | 8 |

忽略输出写回、Cache 和额外操作。更大的 Tile 不一定更快，它也可能增加 Shared Memory、Register 与线程资源压力。32×32 对应 1024 个线程，已达到许多 CUDA GPU 单 Block 线程数上限。

这是一个关键进步：我们不只是减少指令，而是在提高 **数据复用效率（Data Reuse）**。NVIDIA 的 CUDA Best Practices Guide 也用 Shared Memory Matrix Multiplication 说明了这种优化方法。

## 三、编写 Tiled CUDA Kernel（3 分钟）

我们先实现最容易理解的版本：每个 Block 有 $16\times16$ 个线程，每个线程负责一个 C 元素，不使用 Tensor Core。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>

#define CHECK(call) do {                               \
    cudaError_t e = (call);                            \
    if (e != cudaSuccess) {                            \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1);                                       \
    }                                                  \
} while (0)

constexpr int N = 512;
constexpr int T = 16;
constexpr int REPEATS = 5;

// 基准版本：一个线程计算一个输出
__global__ void naive(
    const float* A, const float* B, float* C
) {
    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;

    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum = fmaf(A[row*N+k], B[k*N+col], sum);

    C[row*N+col] = sum;
}

// 优化版本：一个 Block 协作加载 Tile
__global__ void tiled(
    const float* A, const float* B, float* C
) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * T + ty;
    int col = blockIdx.x * T + tx;

    float sum = 0.0f;

    for (int tile = 0; tile < (N+T-1)/T; ++tile) {
        int ak = tile*T + tx;
        int bk = tile*T + ty;

        // Global Memory -> Shared Memory
        As[ty][tx] =
            (row < N && ak < N) ? A[row*N+ak] : 0.0f;

        Bs[ty][tx] =
            (bk < N && col < N) ? B[bk*N+col] : 0.0f;

        __syncthreads();

        // 从 Shared Memory 重复读取
        #pragma unroll
        for (int k = 0; k < T; ++k) {
            sum = fmaf(As[ty][k], Bs[k][tx], sum);
        }

        // 重新装载下一轮 Tile 前等待其他线程
        __syncthreads();
    }

    if (row < N && col < N)
        C[row*N+col] = sum;
}

float benchmark(bool useTiled,
                float* A, float* B, float* C) {
    dim3 block(T, T);
    dim3 grid((N+T-1)/T, (N+T-1)/T);

    auto launch = [&]() {
        if (useTiled)
            tiled<<<grid, block>>>(A, B, C);
        else
            naive<<<grid, block>>>(A, B, C);
        CHECK(cudaGetLastError());
    };

    launch();
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    for (int i = 0; i < REPEATS; ++i)
        launch();

    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return ms / REPEATS;
}

int main() {
    size_t count = size_t(N) * N;
    size_t bytes = count * sizeof(float);

    std::vector<float> host(count, 1.0f);
    std::vector<float> result(count);

    float *A, *B, *C;
    CHECK(cudaMalloc(&A, bytes));
    CHECK(cudaMalloc(&B, bytes));
    CHECK(cudaMalloc(&C, bytes));

    CHECK(cudaMemcpy(A, host.data(), bytes,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, host.data(), bytes,
                     cudaMemcpyHostToDevice));

    float t1 = benchmark(false, A, B, C);
    float t2 = benchmark(true, A, B, C);

    CHECK(cudaMemcpy(result.data(), C, bytes,
                     cudaMemcpyDeviceToHost));

    float maxError = 0.0f;
    for (float v : result)
        maxError = std::max(maxError,
                            std::fabs(v - float(N)));

    printf("Naive: %.4f ms\n", t1);
    printf("Tiled: %.4f ms\n", t2);
    printf("Speedup: %.2fx\n", t1/t2);
    printf("C[0,0]: %.1f\n", result[0]);
    printf("Max error: %.6f\n", maxError);

    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C));
}
```

**运行实验**

保存为 `gemm.cu`：

```bash
nvcc -O3 -std=c++17 gemm.cu -o gemm
./gemm
```

预期正确性输出：

```text
C[0,0]: 512.0
Max error: 0.000000
```

`Naive`、`Tiled` 和 `Speedup` 由 GPU 实测决定，不预设加速倍数。

### 理解两个 `__syncthreads()`

这是整个 Kernel 最重要的地方。

第一次同步保证：所有线程已经将 A、B 的数据写入 Shared Memory，其他线程才能读取。

第二次同步保证：所有线程已经完成当前 Tile 的计算，才能开始覆盖 Shared Memory 中的数据。

特别注意：当矩阵尺寸不能被 Tile Size 整除时，我们用零填充无效区域，但仍让所有线程经过两个同步点。不能让边界线程提前 `return`，否则可能破坏 Block 级同步。

### 为什么 Tiled 版本不一定一定更快？

它显式复用数据，但还引入了同步、Shared Memory 访问和额外的地址计算。

而且朴素版本的 Global Load 可能被硬件 Cache 自动复用。对于较小矩阵，缓存效果可能已经很好。

这个实验的正确分析方式是：先验证结果，再比较耗时，然后使用 Nsight Compute 检查实际 Global Load、Shared Memory 使用、Occupancy 和 Stall Reasons。

## 四、无 GPU 替代练习（1 分钟）

我们用 Python 模拟 Tiled GEMM 的执行逻辑，并与 NumPy 的矩阵乘法结果比较。

```python

import numpy as np

N = 8
T = 4

A = np.arange(N*N, dtype=np.float32).reshape(N, N)
B = np.eye(N, dtype=np.float32)
C = np.zeros((N, N), dtype=np.float32)

for row in range(0, N, T):
    for col in range(0, N, T):
        accumulator = np.zeros((T, T), dtype=np.float32)

        for k in range(0, N, T):
            a_tile = A[row:row+T, k:k+T]
            b_tile = B[k:k+T, col:col+T]

            # 对应 CUDA 中的 Shared Memory Tile 复用
            for i in range(T):
                for j in range(T):
                    for q in range(T):
                        accumulator[i, j] += (
                            a_tile[i, q] * b_tile[q, j]
                        )

        C[row:row+T, col:col+T] = accumulator

print("Correct:", np.allclose(C, A @ B))
print("C[2,3]:", C[2,3])
```

预期输出：

```text
Correct: True
C[2,3]: 19.0
```

这个练习虽然是串行模拟，却能帮你理解 Block、Tile 与累加器之间的关系。

之后可以将 `N` 修改为 9，并尝试实现边界 Tile 的零填充——这正是 CUDA Kernel 必须处理的工程细节。

## 五、真实工程场景：LLM 的 FFN 为什么依赖 GEMM 优化？（1 分钟）

Transformer 的 Feed-Forward Network（FFN）通常包含类似以下计算：

$$
H=\operatorname{Activation}(XW_1)
$$
$$
Y=HW_2
$$
实际模型可能采用 SwiGLU 等门控 FFN 结构，但其中最主要的计算仍然包含矩阵乘法。

假设输入为：

$$
X\in\mathbb{R}^{128\times4096}
$$
权重为：

$$
W_1\in\mathbb{R}^{4096\times11008}
$$
这一步 GEMM 的计算量约为：

$$
2\times128\times4096\times11008
\approx11.54\text{ GFLOPs}
$$
高性能 Kernel 不会简单地让每个 Thread 计算一个完整点积，而是利用 Blocking、Shared Memory、Register Tiling、Warp-level 分工和 Tensor Core，尽可能提高数据复用和计算吞吐。

我们今天写出的 Tiled Kernel，只是其中的第一层。

可以把后续的优化过程理解成：

**Naive GEMM**

每线程一个输出，重复读取输入

**Shared Memory Tiling**

Block 协作加载，片上复用

**Register Tiling**

每线程计算多个输出，提高寄存器复用

**Tensor Core / MMA**

使用专用矩阵乘加硬件提高吞吐

这也是为什么 cuBLAS、CUTLASS、Triton 等高性能计算工具与 LLM 推理引擎密切相关。

## 六、自测题（1 分钟）

假设一个 Tiled GEMM Kernel 每个 Block 计算一个 $16\times16$ 的输出 Tile。

每轮需要从 Global Memory 加载一个 $16\times16$ 的 A Tile 和一个 $16\times16$ 的 B Tile，数据为 FP32。

**问题：忽略输出写回，这一轮计算的 Arithmetic Intensity 约为多少？**

A. 0.25 FLOP/Byte

B. 2 FLOP/Byte

C. 4 FLOP/Byte

D. 16 FLOP/Byte

<details>
<summary>答案与解析</summary>

C。一次计算 2 × 16³ FLOPs，读取 2 × 16² × 4 Bytes；比值是 4 FLOP/Byte。

</details>

## 本节总结

今天掌握三个重要观点：

1. **Tiling 的本质是提升 Data Reuse**，不是简单地把矩阵切成小块。
2. **Shared Memory 是程序员可管理的片上存储**，能够让一个 Block 的线程协作加载数据，并重复使用。
3. **Arithmetic Intensity 会随着 Tile Size 增大而提高**，但最终性能还受到 Occupancy、Registers、同步与硬件 Cache 等因素影响。

下一节（第 10 课）我们将继续优化 GEMM，深入 **Register Tiling 与 Thread-Level Data Reuse**，解释为什么高性能 GEMM 通常让一个线程计算多个输出，以及如何为后续 Tensor Core 和 Triton 编程打基础。

参考资料：[NVIDIA CUDA Best Practices Guide — Shared Memory in Matrix Multiplication](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-c-best-practices-guide/index.html) · [NVIDIA CUDA Programming Guide — Writing SIMT Kernels](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
