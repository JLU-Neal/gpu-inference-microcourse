# GPU 与 AI 推理工程 · 第 9 课加练：非方阵 GEMM 与 Block Tiling

2026 年 12 月 28 日 · 约 10 分钟

本练习补充[原第 9 课](09-cuda-tiling-gemm.md)，重点是非方阵边界以及不同 Tile Size。

## GEMM 与 CUDA Tiling：从零实现高性能矩阵乘法的基础

关键词：GEMM · Matrix Multiplication · Block Tiling · K-loop · Accumulator · Data Reuse

前几节课程分别介绍了 GPU 内存层级、Memory Coalescing、Bank Conflict、Occupancy、Roofline Model 和 Profiling。

从今天开始，我们将这些相对独立的知识应用到 LLM 最核心的计算算子——**GEMM（General Matrix Multiplication，通用矩阵乘法）**。

今天需要理解一个关键问题：为什么两个数学计算过程完全相同的矩阵乘法 Kernel，性能却可能相差数倍甚至数十倍？

本节使用非方阵、边界处理和不同 Tile Size 的性能对比作为新的学习案例。

## 一、为什么 GEMM 是 AI Infra 的核心？（1 分钟）

在 Transformer 中，大量计算都可以表示为矩阵乘法。

| LLM 计算过程 | 矩阵运算 |
|--------|--------|
| Query Projection | $Q=XW_Q$ |
| Key Projection | $K=XW_K$ |
| Value Projection | $V=XW_V$ |
| Attention Scores | $QK^T$ |
| Attention Output | $PV$ |
| FFN / MLP | $XW_1,\ HW_2$ |

严格来说，标准 GEMM 的计算形式是：

$$
C=\alpha AB+\beta C
$$

今天先研究它的简化形式：

$$
C=AB
$$

假设三个矩阵的 Shape 分别为：A[M, K]、B[K, N]、C[M, N]。

M 决定输出行数，N 决定输出列数，K 决定每个输出元素需要累加多少项。

其中每一个输出元素：

$$
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj}
$$

如果将一次乘法和一次加法分别计为一个 FLOP，则 GEMM 通常采用以下计算量估算：

$$
\boxed{\text{FLOPs}=2MNK}
$$

这个公式以后会经常用于计算 GPU 的实际 TFLOPS，以及估算 LLM 推理的理论性能。

## 二、Naive GEMM：最直观的 GPU 实现（1 分钟）

假设每个 Thread 负责计算一个输出元素。

```cpp
__global__ void naiveGemm(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N)
        return;

    float acc = 0.0f;

    for (int k = 0; k < K; ++k) {
        acc = fmaf(
            A[row * K + k],
            B[k * N + col],
            acc
        );
    }

    C[row * N + col] = acc;
}
```

这段代码已经实现了 GPU 并行计算：不同 Thread 独立计算不同的输出元素。

但它存在一个非常大的优化空间：相邻线程会重复读取相同的数据。

**静态示例：** C[0,0] 依赖 A 的第 0 行和 B 的第 0 列；C[0,1] 与前者共享 A 的第 0 行，而 C[1,0] 与前者共享 B 的第 0 列。

同一行的输出共享 A 的输入行，同一列的输出共享 B 的输入列。这就是 GEMM 中大量存在的数据复用机会。

对于一个负责计算 16×16 输出区域的 Block：

- 一共有 256 个 Thread。
- 每个 Thread 需要从 A 和 B 各读取 K 个元素。
- 总逻辑 Global Memory 读取次数为 $256\times2K$。

相同的数据虽然可能通过硬件 Cache 被复用，但程序没有显式地利用 Block 内部的数据共享。

## 三、Block Tiling：矩阵乘法真正的优化起点（2 分钟）

我们不再让每个 Thread 独立从 Global Memory 获取全部输入，而是让整个 Block 协作加载 A 和 B 的一小块数据到 Shared Memory。

这个过程叫作 **Block Tiling**。

假设：

$$
A_{4\times6}\times B_{6\times4}=C_{4\times4}
$$

Tile Size 为 2×2。

那么每个 Block 负责计算一个 2×2 的输出 Tile。由于 K=6，需要沿 K Dimension 分三轮完成计算。

**静态演示：沿 K Dimension 逐块累加**

输出右上角 2×2 Tile 对应行 0–1、列 2–3：

| 轮次 | A Tile | B Tile | K 计算进度 |
|---|---|---|---|
| 1 | 行 0–1、列 0–1 | 行 0–1、列 2–3 | 2 / 6 |
| 2 | 行 0–1、列 2–3 | 行 2–3、列 2–3 | 4 / 6 |
| 3 | 行 0–1、列 4–5 | 行 4–5、列 2–3 | 6 / 6 |

每轮的 2×2 乘积累加到同一输出 Tile，具体数字见第六节。

每一轮重新加载 A、B 的 Tile，但输出累加器始终保留，直到整个 K Dimension 计算完成。

在真实 CUDA Kernel 中，每轮计算包含以下过程：

1. 协作加载 A、B Tile 到 Shared Memory。
2. `__syncthreads()` 等待所有加载完成。
3. 每个线程从 Shared Memory 读取对应元素，累加到自己的 Register。
4. `__syncthreads()`，再进入下一轮。

注意这里存在两次 `__syncthreads()`。第一次防止读取尚未写入的数据；第二次防止下一轮加载覆盖仍然被其他 Warp 使用的数据。

这也是 NVIDIA 官方矩阵乘法优化示例所采用的核心数据复用思想。

## 四、定量分析：Tiling 究竟节省了多少访存？（1 分钟）

假设 Tile Size 为 $T\times T$，且当前 Block 和 K Tile 均不存在边界问题。

在一轮 K Tile 计算中：

Naive GEMM 的逻辑输入读取次数：

$$
T^2\times2T=2T^3
$$

Tiled GEMM 只需要协作加载两个 Tile：

$$
T^2+T^2=2T^2
$$

因此，逻辑 Global Memory 输入读取次数的缩减倍数为：

$$
\boxed{\frac{2T^3}{2T^2}=T}
$$

**Tile Size 与数据复用（静态计算）**

| Tile Size | 逻辑输入读取缩减 | Shared Memory / Block | Threads / Block | 近似算术强度 |
|---:|---:|---:|---:|---:|
| 8×8 | 8× | 0.5 KiB | 64 | 2 FLOP/B |
| 16×16 | 16× | 2 KiB | 256 | 4 FLOP/B |
| 32×32 | 32× | 8 KiB | 1024 | 8 FLOP/B |

基于 FP32、每 Thread 一个输出元素的教学模型。算术强度暂时忽略最终输出写回，逻辑流量不等于实测 DRAM 流量。

将今天的知识与第 7 课 Roofline Model 联系起来：

$$
I_{\text{naive}}\approx\frac{1}{4}
$$

$$
I_{\text{tiled}}\approx\frac{T}{4}
$$

| 实现方式 | 近似 Arithmetic Intensity |
|--------|--------|
| Naive | 0.25 FLOP/Byte |
| Tile = 8 | 2 FLOP/Byte |
| Tile = 16 | 4 FLOP/Byte |
| Tile = 32 | 8 FLOP/Byte |

我们没有减少浮点计算量，却显著提高了每次数据加载所能支持的计算量。

**这就是 Tiling 能够提高 GEMM 性能的根本原因。**

但 Tile 并不是越大越好。更大的 Tile 会消耗更多 Shared Memory、Threads 和其他片上资源，并可能影响 Occupancy。

## 五、NVIDIA GPU 实验：实现支持任意矩阵尺寸的 Tiled GEMM（3 分钟）

原第 9 课使用的是规则方阵。今天进一步考虑一个更接近真实工程的问题：如果矩阵的维度不是 Tile Size 的整数倍，该怎么办？

我们使用：

```text
M = 513
N = 1025
K = 769
```

这三个维度都不是 16 的整数倍，因此需要正确处理 Boundary Tile（边界分块）。

### 核心 CUDA Kernel

```cpp
template<int T>
__global__ void tiledGemm(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * T + ty;
    int col = blockIdx.x * T + tx;

    float acc = 0.0f;

    for (int base = 0; base < K; base += T) {

        // 1. 协作加载，越界位置填充 0
        As[ty][tx] =
            (row < M && base + tx < K)
            ? A[row * K + base + tx] : 0.0f;

        Bs[ty][tx] =
            (base + ty < K && col < N)
            ? B[(base + ty) * N + col] : 0.0f;

        // 2. 等待所有数据加载完成
        __syncthreads();

        // 3. 从 Shared Memory 读取并累加
        #pragma unroll
        for (int k = 0; k < T; ++k) {
            acc = fmaf(As[ty][k],
                       Bs[k][tx], acc);
        }

        // 4. 防止下一轮提前覆盖数据
        __syncthreads();
    }

    // 5. 仅写回合法位置
    if (row < M && col < N)
        C[row * N + col] = acc;
}
```

这段代码中有一个非常重要的细节：

**不能像 Naive GEMM 一样，让输出位置越界的 Thread 提前退出。**

因为即使某个 Thread 不负责有效的输出元素，它仍然可能负责加载其他 Thread 所需要的 Shared Memory 数据，同时必须正确参与 Block 内的同步。

**Boundary Tile 与 Zero Padding**

例如 M=N=K=3、T=2，最后一个 K Tile 只有 1 个合法 K 元素，另一项加载 0；最右下角输出 Tile 只有 C[2,2] 合法。所有线程参与同步，只有合法位置写回。通过 Zero Padding 保持计算结构一致，同时避免越界读取。

### 完整 Benchmark 程序

将前面的 `naiveGemm` 和 `tiledGemm` 两个 Kernel 插入下面代码中标注的位置，保存为 `gemm.cu`。

整理版增加独立的 `--check` 模式，使用 M=35、N=37、K=33 的小非方阵及独立 CPU 参考；每种实现只验证一次且先初始化输出为 NaN，检查所有值。默认仍测原来的 513×1025×769，比较与 Naive 的一致性而不是独立验证大矩阵。尚未在真实 NVIDIA GPU 上编译或运行。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <vector>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

// 在这里插入 naiveGemm 和 tiledGemm

int main(int argc, char** argv) {
    const bool check = argc == 2 && strcmp(argv[1], "--check") == 0;
    if (argc > 1 && !check) {
        fprintf(stderr, "Usage: gemm [--check]\n");
        return EXIT_FAILURE;
    }
    const int M = check ? 35 : 513;
    const int N = check ? 37 : 1025;
    const int K = check ? 33 : 769;
    bool failed = false;

    std::vector<float> a(M*K), b(K*N);
    std::vector<float> ref(M*N), result(M*N);

    // 使用小整数，方便精确验证正确性
    for (int i = 0; i < M*K; ++i)
        a[i] = float(i % 5 - 2);

    for (int i = 0; i < K*N; ++i)
        b[i] = float(i % 7 - 3);

    // 独立 CPU 参考：不使用 GPU 输出，也不复用 tiled 算法
    if (check) {
        for (int row = 0; row < M; ++row)
            for (int col = 0; col < N; ++col) {
                float sum = 0;
                for (int k = 0; k < K; ++k)
                    sum += a[row*K + k] * b[k*N + col];
                ref[row*N + col] = sum;
            }
    }

    std::vector<float> sentinel;
    if (check)
        sentinel.assign(M*N, std::numeric_limits<float>::quiet_NaN());

    float *A, *B, *C;
    CHECK(cudaMalloc(&A, M*K*sizeof(float)));
    CHECK(cudaMalloc(&B, K*N*sizeof(float)));
    CHECK(cudaMalloc(&C, M*N*sizeof(float)));

    CHECK(cudaMemcpy(A, a.data(), M*K*sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, b.data(), K*N*sizeof(float),
                     cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int mode : {0, 8, 16, 32}) {

        int t = mode == 0 ? 16 : mode;
        dim3 block(t, t);
        dim3 grid((N+t-1)/t, (M+t-1)/t);

        auto launch = [&]() {
            if (mode == 0)
                naiveGemm<<<grid, block>>>(
                    A, B, C, M, N, K);
            else if (mode == 8)
                tiledGemm<8><<<grid, block>>>(
                    A, B, C, M, N, K);
            else if (mode == 16)
                tiledGemm<16><<<grid, block>>>(
                    A, B, C, M, N, K);
            else
                tiledGemm<32><<<grid, block>>>(
                    A, B, C, M, N, K);
        };

        if (check) {
            // 每种实现独立验证一次，避免正确的旧值掩盖漏写
            CHECK(cudaMemcpy(C, sentinel.data(), M*N*sizeof(float),
                             cudaMemcpyHostToDevice));
            launch();
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(result.data(), C, M*N*sizeof(float),
                             cudaMemcpyDeviceToHost));
            int errors = 0;
            for (int i = 0; i < M*N; ++i)
                if (!std::isfinite(result[i]) || result[i] != ref[i])
                    ++errors;
            printf("Tile=%2d | check errors=%d\n", mode, errors);
            failed = failed || errors != 0;
            continue;
        }

        // Warmup：清除前一种模式的输出；计时前执行
        CHECK(cudaMemset(C, 0xff, M*N*sizeof(float)));
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaEventRecord(start));

        for (int r = 0; r < 20; ++r)
            launch();

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        ms /= 20;

        CHECK(cudaMemcpy(
            result.data(), C, M*N*sizeof(float),
            cudaMemcpyDeviceToHost));

        if (mode == 0)
            ref = result;

        int errors = 0;
        for (int i = 0; i < M*N; ++i)
            errors += !std::isfinite(result[i]) || !std::isfinite(ref[i])
                   || result[i] != ref[i];
        failed = failed || errors != 0;

        double tflops = 2.0*M*N*K / (ms*1e9);

        printf("Tile=%2d | %.4f ms | "
               "%.3f TFLOPS | errors=%d\n",
               mode, ms, tflops, errors);
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C));
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
```

编译运行：

```bash
nvcc -O3 -lineinfo -std=c++17 \
    -Xptxas=-v gemm.cu -o gemm

./gemm --check
./gemm
```

独立检查应报告四种模式各自 `check errors=0`。默认计时仅检查最后一次输出与 Naive 的一致性，重复运行仍可能掩盖个别 Launch 漏写。`--check` 有单次启动和全量验证，并且所有 M、N、K 都含边界 Tile。这里 `Tile=0` 代表 Naive GEMM。

重点观察：

| 指标 | 验证目的 |
|--------|--------|
| `errors` | 优化版本是否与 Naive 结果一致 |
| `ms` | 实际 Kernel 执行时间 |
| `TFLOPS` | 有效浮点计算吞吐 |
| `ptxas Used registers` | 每 Thread 的 Register 消耗 |
| `ptxas smem` | Shared Memory 资源消耗 |

然后使用上一节学习的 Nsight Compute：

```bash
ncu --kernel-name regex:tiledGemm \
    --launch-count 1 \
    --section SpeedOfLight \
    --section Occupancy \
    --section MemoryWorkloadAnalysis \
    ./gemm
```

这条命令先分析首次匹配的 Tiled Kernel，也就是 tile-8 的 Warmup。若要分析 tile-8 的第一次计时 Launch，保持过滤条件不变并添加 `--launch-skip 1`。其他 Tile Size 需要先确认专用 Kernel 名称过滤条件或单独选择模式，不要把单份报告当成三个 Tile Size 的比较结果。正确性检查与 profiling 分开运行；报告指标也不能替代不带 profiler 的性能计时。参考 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#profile)。

特别值得思考的是：**Tile=32 的理论数据复用率最高，但为什么实际性能不一定最好？**

因为这个实现中，32×32 Tile 需要一个包含 1024 个 Thread 的 Block，可能限制驻留 Block 数量。此外，边界填充、同步、Cache 和 Register 等因素也会影响性能。

## 六、无需 GPU：手动实现 K-loop（1 分钟）

以下练习的重点不是模拟 GPU 的执行速度，而是理解矩阵分块计算为什么在数学上成立。

假设：

$$
A=
\begin{bmatrix}
1&2&3&4\\
5&6&7&8
\end{bmatrix}
$$

$$
B=
\begin{bmatrix}
1&0\\
0&1\\
1&1\\
2&1
\end{bmatrix}
$$

沿 K Dimension 每次处理两个元素。

第一轮：K = 0, 1

$$
\begin{bmatrix}1&2\\5&6\end{bmatrix}
\begin{bmatrix}1&0\\0&1\end{bmatrix}
=
\begin{bmatrix}1&2\\5&6\end{bmatrix}
$$

---

第二轮：K = 2, 3

$$
\begin{bmatrix}3&4\\7&8\end{bmatrix}
\begin{bmatrix}1&1\\2&1\end{bmatrix}
=
\begin{bmatrix}11&7\\23&15\end{bmatrix}
$$

---

最终累加结果

$$
C=
\begin{bmatrix}
12&9\\
28&21
\end{bmatrix}
$$

使用 Python 实现：

```python

A = [[1, 2, 3, 4],
     [5, 6, 7, 8]]

B = [[1, 0],
     [0, 1],
     [1, 1],
     [2, 1]]

M, N, K = 2, 2, 4
T = 2

C = [[0] * N for _ in range(M)]

for base in range(0, K, T):
    for i in range(M):
        for j in range(N):
            for k in range(base, min(base+T, K)):
                C[i][j] += A[i][k] * B[k][j]

    print(f"K Tile {base // T}: {C}")

print("Final:", C)
```

预期输出：

```text
K Tile 0: [[1, 2], [5, 6]]
K Tile 1: [[12, 9], [28, 21]]
Final: [[12, 9], [28, 21]]
```

尝试将 `T` 改为 1、3、4，你会发现中间的累加过程发生变化，但最终计算结果保持一致。

这就是分块计算的数学基础。

### 额外 CPU 自测：边界及遗漏写回

下例采用独立参考模拟验证，不测 GPU 性能。用 Python 的小整数得到精确结果，最后验证一个错误的 K-loop 以及旧输出掩盖漏写的问题。

```python
M, N, K = 35, 37, 33
A = [i % 5 - 2 for i in range(M*K)]
B = [i % 7 - 3 for i in range(K*N)]

def reference(limit):
    return [sum(A[row*K+k] * B[k*N+col] for k in range(limit))
            for row in range(M) for col in range(N)]

expected = reference(K)
assert (expected[0], expected[-1]) == (-4, 5)
for T in (8, 16, 32):
    # 错误处理：仅累加完整的 K Tile
    wrong = reference((K // T) * T)
    assert sum(x != y for x, y in zip(wrong, expected)) == 896

# 模拟一次漏掉最后一个 store
stale = expected.copy()  # 上一模式留下正确输出
fresh = [float("nan")] * (M*N)
stale[:-1] = fresh[:-1] = expected[:-1]
assert sum(x != y for x, y in zip(stale, expected)) == 0
assert sum(x != y for x, y in zip(fresh, expected)) == 1
```

## 七、真实工程场景：为什么 LLM Prefill 比 Decode 更容易利用 GPU 算力？（1 分钟）

今天我们可以提前解释一个非常重要的 LLM 推理现象。

假设模型的一个 Query Projection Layer：

```text
Hidden Size = 4096
Weight Shape = [4096, 4096]
Weight dtype = FP16
```

权重矩阵占用 32 MiB。

当执行 Prefill 时，可能同时处理大量 Token：

$$
X_{512\times4096}W_{4096\times4096}
$$

而在单请求 Decode 时，通常一次只处理一个新 Token：

$$
X_{1\times4096}W_{4096\times4096}
$$

这两种计算都需要访问相同的权重，但权重被复用的程度完全不同。

**LLM Linear Layer 数据复用（静态计算）**

设参与计算的 Token 数为 M，输入、权重和输出均为 FP16，理想情况下从显存各读取一次输入和权重，输出只写一次。FLOPs = 2×M×4096²，逻辑字节数 = 2×(M×4096 + 4096² + M×4096)，理想算术强度为 M×4096/(4096+2M)。

| Token 数 | 理想 Arithmetic Intensity (FLOP/B) |
|---:|---:|
| 1 | 1.00 |
| 16 | 15.88 |
| 128 | 120.47 |
| 512 | 409.60 |
| 1024 | 682.67 |

不包含其他模型层和 KV Cache、额外读写、Cache 或实际硬件行为。此处仅是模型计算，不是 DRAM 实测。

当 Token 数量为 1 时，矩阵乘法实际上退化为 GEMV（General Matrix-Vector Multiplication），权重数据复用空间较小。

当 Token 数量增加时，同一份模型权重可以服务更多计算，Arithmetic Intensity 显著提升。

这也解释了为什么 Batching 通常能够提高 LLM 推理吞吐量，以及为什么 Prefill 和 Decode 往往需要不同的 Kernel 优化策略。

这里并不是说 Prefill 一定 Compute-bound、Decode 一定 Memory-bound，而是它们具有不同的典型计算与访存特征。

## 八、自测题

一个 FP32 Tiled GEMM Kernel 使用以下配置：

- Tile Size：16 × 16
- 每个 Thread 负责一个输出元素
- A 和 B 的 Tile 均加载至 Shared Memory
- 每轮处理 16 个 K Dimension 元素

忽略边界和最终输出写回，**每个 Block 在一轮 K-loop 中执行多少 FLOPs？读取多少 Global Memory 数据？**

A. 4096 FLOPs，1024 Bytes

B. 8192 FLOPs，2048 Bytes

C. 8192 FLOPs，8192 Bytes

D. 16384 FLOPs，2048 Bytes

**答案：B。** 一个 16×16 Tile 有 256 个输出，每个输出累加 16 项，每项按 2 FLOPs 计，合计 8192 FLOPs。A、B 各读 16×16 个 FP32 元素，总输入流量 2×256×4 = 2048 Bytes。忽略边界和输出写回，理想算术强度为 4 FLOP/B。

## 九、本节总结：高性能 GEMM 的优化层级

**Global Memory**

完整的 A、B、C 矩阵

Memory Coalescing

**Shared Memory Tiling**

本节：Block 级数据复用

Bank Conflict Avoidance

**Register Tiling**

下一节：Thread 级数据复用

**CUDA Core / Tensor Core**

后续课程：MMA、混合精度计算

今天的实现只是高性能 GEMM 的第一层优化。真正的 cuBLAS、CUTLASS 等高性能矩阵乘法实现，还会进一步利用 Register Tiling、Warp Tiling、Double Buffering、Software Pipelining 和 Tensor Core。

**GPU 优化的一个核心思想，就是尽可能让数据停留在距离计算单元更近的存储层级中，并在数据被替换前完成尽可能多的计算。**

---

## 当前续学路径

**下一节（第 10 课）：Register Tiling——为什么一个 Thread 应该计算多个输出元素？**

今天每个 Thread 只负责一个输出元素。下一节我们将让一个 Thread 负责多个输出元素，例如 4×4 的 Register Tile，进一步降低 Shared Memory 读取次数、提高 Instruction-Level Parallelism，并理解为什么高性能 GEMM 往往不追求最高 Occupancy。

本节实验采用非方阵和不同 Tile Size 的对比，区别于 11 月 16 日发出的原第 9 课方阵实验。参见[原第 9 课](09-cuda-tiling-gemm.md)。CUDA 代码尚未在真实 NVIDIA GPU 上实测；小矩阵正确性验证以独立 CPU 参考为基准，大矩阵计时比较与 Naive GPU 版本的一致性。当前实现使用普通 FP32 FMA，不使用 Tensor Core。

参考资料（2026 年 12 月 28 日查阅）

- [NVIDIA CUDA Best Practices Guide — Shared Memory in Matrix Multiplication](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-in-matrix-multiplication-c-ab)
- Cornell University — Thread Tiling
- NVIDIA CUDA Programming Guide — Writing SIMT Kernels
