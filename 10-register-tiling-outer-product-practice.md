# GPU 与 AI 推理工程 · 第 10 课加练：二维 Register Tiling 与 Outer Product

2026 年 12 月 31 日 · 约 10 分钟

本练习补充[原第 10 课](10-register-tiling.md)，固定 Block Tile，比较不同 Thread Tile。

## Register Tiling：为什么一个 GPU Thread 应该计算多个输出元素？

关键词：Thread Tiling · Register Blocking · Outer Product · Accumulator · ILP · Register Pressure

上一节我们实现了基于 Shared Memory Tiling 的 GEMM Kernel，让同一个 Block 内的线程共享输入数据。

但那个实现仍然存在一个优化空间：每个 Thread 只负责计算一个输出元素，需要不断从 Shared Memory 读取数据。

今天我们将进一步深入 GPU 的存储层级，研究如何让数据在 Register 中被反复使用。

这也是理解 cuBLAS、CUTLASS 和高性能 Triton GEMM Kernel 的重要基础。

## 一、Shared Memory Tiling 之后，还有什么可以优化？（1 分钟）

回顾上一节的矩阵乘法 Kernel：

```cpp
float acc = 0.0f;

for (int k = 0; k < TILE; ++k) {
    acc = fmaf(
        As[ty][k],
        Bs[k][tx],
        acc
    );
}
```

每个 Thread 在每轮 K 循环中：

- 从 Shared Memory 读取两个 FP32 元素。
- 执行一次 FMA，即 2 FLOPs。
- 更新一个 Register 中的累加器。

虽然我们已经通过 Shared Memory 减少了 Global Memory 读取，但 Shared Memory 本身也存在带宽限制。

**Global Memory**

完整矩阵 A、B

第 9 课：Block Tiling

**Shared Memory**

Block 内数据复用

本节优化目标

**Register File**

Thread 内数据复用

**CUDA Cores**

执行浮点乘加运算

如果一个 Thread 从 Shared Memory 加载一个数据之后，只使用一次就不再使用，那么 Register 这一层的复用能力就没有被充分发挥。

**Register Tiling 的核心思想：让一个 Thread 负责多个输出元素，从而让一次数据读取服务多次计算。**

## 二、从 Dot Product 到 Outer Product（2 分钟）

之前一个 Thread 负责计算一个输出元素：

$$
C_{ij}=\sum_k A_{ik}B_{kj}
$$

这是 Dot Product（内积）的计算视角。

现在我们让一个 Thread 负责一个 2×2 输出区域。假设在某一轮 K 循环中，它读取了：

$$
a=\begin{bmatrix}2\\3\end{bmatrix},
\quad b=\begin{bmatrix}5&7\end{bmatrix}
$$

那么这四个数据可以进行交叉组合：

$$
ab=
\begin{bmatrix}
2\times5&2\times7\\
3\times5&3\times7
\end{bmatrix}
=
\begin{bmatrix}
10&14\\
15&21
\end{bmatrix}
$$

这种计算方式叫作 **Outer Product（外积）**。

**静态演示：一个 Thread 计算 2×2 Register Tile**

一次读取 `a0=2`、`a1=3`、`b0=5`、`b1=7` 后，四个独立累加器分别增加 10、14、15、21。共 **4 次逻辑 Shared Memory 元素读取、8 FLOPs**。

图中展示的是单轮 K 循环产生的乘积。实际 GEMM 会将这些乘积累加至四个独立的 Accumulator 中。

对应的 CUDA C++ 代码非常简单：

```cpp
float a0 = As[row0][k];
float a1 = As[row1][k];

float b0 = Bs[k][col0];
float b1 = Bs[k][col1];

acc00 = fmaf(a0, b0, acc00);
acc01 = fmaf(a0, b1, acc01);
acc10 = fmaf(a1, b0, acc10);
acc11 = fmaf(a1, b1, acc11);
```

注意，`a0` 被使用了两次，`b0` 也被使用了两次。

如果按照之前每个 Thread 负责一个输出的方式，四个 Thread 共需要执行八次逻辑 Shared Memory 元素读取。而现在，一个 Thread 只需要四次。

NVIDIA 的 CUTLASS 也采用分层 Tiling 和累积 Outer Product 的方式实现高效的矩阵乘法。

## 三、定量理解 Register Tiling 的收益（2 分钟）

假设一个 Thread 负责一个 $T_M\times T_N$ 的输出 Tile。

每轮 K 循环需要从 Shared Memory 读取：

$$
D=T_M+T_N
$$

个 FP32 元素。

能够执行：

$$
F=2T_MT_N
$$

次浮点运算。

因此，相对于 Shared Memory 逻辑读取量的 Arithmetic Intensity 为：

$$
\boxed{
I_{\text{shared}}=
\frac{2T_MT_N}{4(T_M+T_N)}
}
$$

如果 Register Tile 是正方形，即 $T_M=T_N=R$，则可以简化为：

$$
\boxed{I_{\text{shared}}=\frac{R}{4}}
$$

**Register Tile Size 静态比较**

输入片段和累加器的概念性 FP32 存储需求为 $T_M+T_N+T_MT_N$ 个 32-bit 值；不包含地址、循环变量等额外资源，也不等于编译器实际分配的 Register 数量。

| Register Tile | 输出元素/累加器 | 每轮读取 | 每轮 FLOPs | 算术强度 (FLOP/B) | 概念性 FP32 值 |
|---|---:|---:|---:|---:|---:|
| 1×1 | 1 | 2 | 2 | 0.25 | 3 |
| 2×2 | 4 | 4 | 8 | 0.50 | 8 |
| 4×4 | 16 | 8 | 32 | 1.00 | 24 |
| 8×8 | 64 | 16 | 128 | 2.00 | 80 |
| 16×16 | 256 | 32 | 512 | 4.00 | 288 |

最后一行仅用于说明数学增长趋势，并不是可执行配置。

但这里出现了一个很重要的矛盾：



随着 Register Tile 增大：

- 数据读取需求呈线性增长。
- Accumulator 数量呈平方增长。
- 数据复用率提高，但 Register Pressure 也迅速增加。
- 独立累加器增多，有机会提高 ILP，但 Occupancy 可能下降。

还记得第 6 课吗？Register 使用过多可能减少驻留 Warp 数量，甚至导致 Register Spilling。

所以，Register Tiling 并不是越大越好。

## 四、NVIDIA GPU 实验：固定 Block Tile，改变 Thread Tile（3 分钟）

原第 10 课比较过每个 Thread 计算一个和两个输出元素的情况。

今天换一种实验设计：**固定 Block 负责的输出区域为 16×32，仅改变每个 Thread 负责的 Register Tile。**

这样可以保持 Block 级别的逻辑 Global Memory 加载量一致，更集中地研究 Thread 级数据复用。

| 配置 | Block 输出区域 | Threads / Block | 输出 / Thread |
|--------|--------|--------|--------|
| R = 1 | 16×32 | 512 | 1 |
| R = 2 | 16×32 | 128 | 4 |
| R = 4 | 16×32 | 32 | 16 |

### 核心 Kernel

我们使用 **Striped Mapping（交错式线程映射）**，让相邻线程在相同的输出写回指令中尽可能访问相邻列，而不是直接为每个线程分配连续的小矩形。

将以下代码保存为 `register_tiling.cu`。

整理版新增独立的 `--check` 模式，使用可整除的 64×64 方阵、非均匀数据及独立 CPU 参考。每种 R 配置验证一次，先将输出置为 NaN，全量检查并在失败时返回非零退出码。默认性能模式保持 1024×1024 方阵和原来的启动顺序。此 Kernel 仍只支持整除尺寸，不宣称支持任意边界；CUDA 代码尚未编译或实测。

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

constexpr int N = 1024;
constexpr int BM = 16;
constexpr int BN = 32;
constexpr int BK = 8;

template<int R, int S = N>
__global__ void gemm(
    const float* A,
    const float* B,
    float* C
) {
    static_assert(S % BM == 0 && S % BN == 0 && S % BK == 0,
                  "Square dimensions must be divisible by block sizes");
    static_assert(BM % R == 0 && BN % R == 0,
                  "Register tile must divide the block tile");
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    constexpr int TM = BM / R;
    constexpr int TN = BN / R;
    constexpr int THREADS = TM * TN;

    int t = threadIdx.x;
    int ty = t / TN;
    int tx = t % TN;

    int row = blockIdx.y * BM;
    int col = blockIdx.x * BN;

    // Thread 私有的 R × R 累加器
    float acc[R][R] = {};

    for (int base = 0; base < S; base += BK) {

        // Block 协作加载 Shared Memory
        for (int i = t; i < BM*BK; i += THREADS)
            As[i/BK][i%BK] =
                A[(row+i/BK)*S + base+i%BK];

        for (int i = t; i < BK*BN; i += THREADS)
            Bs[i/BN][i%BN] =
                B[(base+i/BN)*S + col+i%BN];

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {

            float a[R], b[R];

            // Shared Memory -> Register
            #pragma unroll
            for (int i = 0; i < R; ++i)
                a[i] = As[ty+i*TM][k];

            #pragma unroll
            for (int j = 0; j < R; ++j)
                b[j] = Bs[k][tx+j*TN];

            // Register Outer Product
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                #pragma unroll
                for (int j = 0; j < R; ++j)
                    acc[i][j] = fmaf(
                        a[i], b[j], acc[i][j]
                    );
            }
        }

        __syncthreads();
    }

    // 写回 R × R 个输出
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            int r = row + ty + i*TM;
            int c = col + tx + j*TN;

            C[r*S+c] = acc[i][j];
        }
    }
}

template<int R>
bool benchmark(float* A, float* B, float* C) {
    constexpr int threads = BM*BN/(R*R);
    dim3 grid(N/BN, N/BM);

    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr, gemm<R>));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    // 清掉前一种模式的输出，计时区外完成
    CHECK(cudaMemset(C, 0xff, N*N*sizeof(float)));
    gemm<R><<<grid, threads>>>(A, B, C);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(start));

    for (int r = 0; r < 20; ++r)
        gemm<R><<<grid, threads>>>(A, B, C);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= 20;

    std::vector<float> result(N*N);

    CHECK(cudaMemcpy(result.data(), C,
        N*N*sizeof(float), cudaMemcpyDeviceToHost));

    int errors = 0;

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int a = i%7 - 3;
            int b = j%5 - 2;

            float expected =
                (N/2) * (a*b + (a+1)*(b-1));

            errors += !std::isfinite(result[i*N+j])
                   || result[i*N+j] != expected;
        }
    }

    printf("R=%d | threads=%d | regs=%d | "
           "%.3f ms | %.3f TFLOPS | errors=%d\n",
           R, threads, attr.numRegs, ms,
           2.0*N*N*N/(ms*1e9), errors);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return errors == 0;
}

template<int R, int S>
bool validate(float* A, float* B, float* C,
              const std::vector<float>& expected) {
    constexpr int threads = BM*BN/(R*R);
    dim3 grid(S/BN, S/BM);
    std::vector<float> sentinel(S*S, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> result(S*S);
    CHECK(cudaMemcpy(C, sentinel.data(), S*S*sizeof(float),
                     cudaMemcpyHostToDevice));

    // 每个模式只启动一次，避免重用正确的旧输出
    gemm<R,S><<<grid, threads>>>(A, B, C);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(result.data(), C, S*S*sizeof(float),
                     cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < S*S; ++i)
        if (!std::isfinite(result[i]) || result[i] != expected[i])
            ++errors;
    printf("R=%d | check errors=%d\n", R, errors);
    return errors == 0;
}

int main(int argc, char** argv) {
    constexpr int S = 64;
    const bool check = argc == 2 && strcmp(argv[1], "--check") == 0;
    if (argc > 1 && !check) {
        fprintf(stderr, "Usage: register_tiling [--check]\n");
        return EXIT_FAILURE;
    }
    const int size = check ? S : N;
    std::vector<float> a(size*size), b(size*size), ref;

    if (check) {
        for (int i = 0; i < S*S; ++i) {
            a[i] = i%5 - 2;
            b[i] = i%7 - 3;
        }
        ref.resize(S*S);
        // 独立 CPU 三重循环参考（小整数，FP32 精确）
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j) {
                float sum = 0;
                for (int k = 0; k < S; ++k)
                    sum += a[i*S+k] * b[k*S+j];
                ref[i*S+j] = sum;
            }
    } else {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                a[i*N+j] = i%7 - 3 + j%2;
                b[i*N+j] = j%5 - 2 - i%2;
            }
    }

    float *A, *B, *C;
    size_t bytes = size*size*sizeof(float);

    CHECK(cudaMalloc(&A, bytes));
    CHECK(cudaMalloc(&B, bytes));
    CHECK(cudaMalloc(&C, bytes));

    CHECK(cudaMemcpy(A, a.data(), bytes,
        cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, b.data(), bytes,
        cudaMemcpyHostToDevice));

    bool ok1, ok2, ok4;
    if (check) {
        ok1 = validate<1,S>(A, B, C, ref);
        ok2 = validate<2,S>(A, B, C, ref);
        ok4 = validate<4,S>(A, B, C, ref);
    } else {
        ok1 = benchmark<1>(A, B, C);
        ok2 = benchmark<2>(A, B, C);
        ok4 = benchmark<4>(A, B, C);
    }

    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C));
    return ok1 && ok2 && ok4 ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

编译执行：

```bash
nvcc -O3 -std=c++17 -lineinfo \
    -Xptxas=-v register_tiling.cu -o register_tiling

./register_tiling --check
./register_tiling
```

独立检查应输出三种模式各自 `check errors=0`。默认性能模式仍用原有解析参考公式检查最后一次输出；重复启动可能掩盖一次漏写，因此不能代替独立单次校验。三个性能版本都应该输出 `errors=0`。重点观察 `regs`、`ms` 和 `TFLOPS`。

这里的 `#pragma unroll` 和编译期常量 `R` 非常重要。它们有利于编译器展开循环，并将局部数组中的元素映射到独立的 Register，但不保证所有变量一定驻留在 Register 中。

### 理论上减少了多少 Shared Memory 读取？

对于同一个 16×32 输出区域，在单次 K 迭代中：

| R | Threads/Block | 每 Thread 读元素 | Block 逻辑读取元素 |
|---:|---:|---:|---:|
| 1 | 512 | 2 | 1024 |
| 2 | 128 | 4 | 512 |
| 4 | 32 | 8 | 256 |

每轮有效浮点计算量 **均为 1024 FLOPs**

Shared Memory 容量 **均为 1.5 KiB / Block**

逻辑 Thread 级元素读取次数，不等于 Shared Memory 硬件事务数量。Broadcast、编译器优化和 Bank Conflict 都会影响实际情况。

进一步使用上一节学习的 Nsight Compute：

```bash
ncu --kernel-name regex:gemm \
    --filter-mode per-launch-config \
    --launch-skip 1 --launch-count 1 \
    --section Occupancy \
    --section SchedulerStats \
    --section MemoryWorkloadAnalysis \
    ./register_tiling
```

此处依据 [Nsight Compute CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#profile) 使用 `per-launch-config`，三个版本的 Block Size 不同，因此各配置跳过一次 Warmup 后采集第一次计时 Launch。请核对安装版本的 `ncu --help` 及报告中的 Grid/Block Size（未在 GPU 上执行本命令）。独立 `--check` 不与 profiling 混跑；profiler 采集开销不等于普通 benchmark 时间。

如果 R=4 的实际速度反而不如 R=2，也不奇怪。R=4 的 Block 只有一个 Warp，可能受到每 SM 最大驻留 Block 数量等资源限制。

这里改变 Register Tile 的同时也改变了 Thread 数量，因此不是严格只改变单个硬件变量的实验。

## 五、无需 GPU：模拟 Register Outer Product（1 分钟）

使用 Python 验证 Register Tiling 的数学正确性，同时统计逻辑 Shared Memory 读取次数。

```python

A = [[1, 2, 3],
     [4, 5, 6]]

B = [[1, 2],
     [3, 4],
     [5, 6]]

R = 2
K = 3

acc = [[0] * R for _ in range(R)]
reads = 0

for k in range(K):
    # 模拟 Shared Memory -> Register
    a = [A[i][k] for i in range(R)]
    b = [B[k][j] for j in range(R)]

    reads += len(a) + len(b)

    # Register Outer Product
    for i in range(R):
        for j in range(R):
            acc[i][j] += a[i] * b[j]

    print(f"k={k}: {acc}")

naive_reads = R * R * K * 2

print("Result:", acc)
print("Naive reads:", naive_reads)
print("Register tiled reads:", reads)
```

预期输出：

```text
k=0: [[1, 2], [4, 8]]
k=1: [[7, 10], [19, 28]]
k=2: [[22, 28], [49, 64]]

Result: [[22, 28], [49, 64]]
Naive reads: 24
Register tiled reads: 12
```

这个实验说明，改变计算的组织方式，并不需要改变数学计算结果，就能够减少数据搬运。

### 额外 CPU 自测：Striped Mapping 的输出归属

以下不模拟 CUDA 调度，只检查 64×64 输出是否被覆盖一次，以及坐标对应的计算结果。漏掉最后一次写回时，NaN 初始化可以暴露问题。

```python
S, BM, BN = 64, 16, 32
A = [i % 5 - 2 for i in range(S*S)]
B = [i % 7 - 3 for i in range(S*S)]

def dot(row, col):
    return sum(A[row*S+k] * B[k*S+col] for k in range(S))

expected = [dot(row, col) for row in range(S) for col in range(S)]
assert (expected[0], expected[1], expected[S], expected[-1]) == (-6, 6, 2, 3)

def striped(R, omit_last=False):
    out = [float("nan")] * (S*S)
    visits = [0] * (S*S)
    TM, TN = BM//R, BN//R
    for row in range(0, S, BM):
        for col in range(0, S, BN):
            for t in range(TM*TN):
                ty, tx = divmod(t, TN)
                for i in range(R):
                    for j in range(R):
                        r = row + ty + i*TM
                        c = col + tx + j*TN
                        if omit_last and r == S-1 and c == S-1:
                            continue
                        out[r*S+c] = dot(r, c)
                        visits[r*S+c] += 1
    return out, visits

for R in (1, 2, 4):
    out, visits = striped(R)
    assert out == expected and all(v == 1 for v in visits)
    bad, _ = striped(R, omit_last=True)
    assert sum(x != y for x, y in zip(bad, expected)) == 1
```

每个正确模拟覆盖 4096 个位置一次；模拟跳过最后一格写回的三个模式都出现 1 个错误，而不是性能数据。这个有效尺寸例子不验证非整除边界。

## 六、真实工程场景：cuBLAS 为什么能够如此高效？（1 分钟）

现代高性能 GEMM 并不是简单地将矩阵分成许多 Block，而是采用多级 Tiling。

**Hierarchical GEMM Tiling**

| Block Tiling | Global → Shared Memory |
|--------|--------|
| Warp Tiling | 组织 Warp 协作计算 |
| Register Tiling | Shared Memory → Register |
| Compute | CUDA Core / Tensor Core |

概念性分层示意。真实 Kernel 的 Tile Shape 和线程映射方式会随 GPU 架构、数据类型和矩阵尺寸变化。

NVIDIA CUTLASS 的高性能 GEMM 实现中，Accumulator 通常会占用相当一部分 Register 资源。因此，这类 Kernel 即使没有非常高的 Occupancy，也可以通过 Data Reuse、ILP 和 Software Pipelining 获得较高的吞吐量。

除此之外，真实 GEMM 还需要解决输出写回的 Coalescing 问题。CUTLASS 中专门存在一个阶段叫作 **Epilogue**，负责组织累加结果的写回，并可融合部分 Bias、Scaling 和 Activation 操作。

你现在可以开始理解，为什么高性能矩阵乘法 Kernel 的代码会比普通的三重循环复杂那么多。

它们的数学计算没有本质变化，复杂性主要来自硬件资源的组织与调度。

## 七、自测题

某个 FP32 GEMM Kernel 使用 4×8 Register Tile，每个 Thread 负责 32 个输出元素。

假设每轮 K 循环执行一次完整的 Outer Product，忽略额外指令和数据搬运。

**每个 Thread 需要读取多少个 Shared Memory 元素？执行多少 FLOPs？算术强度是多少？**

A. 12 个元素，32 FLOPs，0.67 FLOP/B

B. 12 个元素，64 FLOPs，1.33 FLOP/B

C. 32 个元素，64 FLOPs，0.50 FLOP/B

D. 64 个元素，64 FLOPs，0.25 FLOP/B

**答案：B。** 每轮读取 4+8=12 个 FP32 元素，即 48 Bytes；执行 4×8=32 次 FMA，共 64 FLOPs。因此逻辑 Shared Memory 算术强度是 64/48≈1.33 FLOP/B，不代表硬件实测事务。

## 本节知识总结

| 概念 | 核心理解 |
|--------|--------|
| Block Tiling | Block 内复用 Global Memory 数据 |
| Register Tiling | Thread 内复用 Shared Memory 数据 |
| Outer Product | 少量输入元素组合产生多个输出 |
| Accumulator | 保存矩阵乘法的中间累加结果 |
| ILP | 利用多个独立累加器减少指令依赖限制 |
| Register Pressure | 更大的 Tile 可能消耗更多寄存器 |
| Epilogue | 组织输出写回及融合后处理运算 |

今天最需要建立的工程思维是：

**高性能计算不仅需要减少数据搬运，还需要让每一次数据搬运产生尽可能多的有效计算。**

---

## 当前续学路径

**下一节（第 11 课）：Tensor Core 与 MMA——为什么 FP16、FP8、FP4 的计算吞吐量会有如此大的差异？**

我们将深入研究 CUDA Core 与 Tensor Core 的硬件功能差异、Matrix Multiply-Accumulate 指令、Warp-level MMA、混合精度累加，以及如何使用 CUDA WMMA API 实现 Tensor Core 矩阵乘法。

这也会帮助你从硬件角度理解低精度算子与芯片算力之间的关系。

本节采用固定 Block Tile、变化二维 Register Tile 的新实验，区别于 2026 年 11 月 19 日原第 10 课的一维 Thread Tiling 实验。参见[原第 10 课](10-register-tiling.md)。CUDA 实验未在真实 NVIDIA GPU 上实测，仅支持可整除方阵配置，且使用普通 FP32 FMA，不使用 Tensor Core。

参考资料（2026 年 12 月 31 日查阅）

- [NVIDIA CUTLASS — Efficient GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md)
- [NVIDIA Technical Blog — Hierarchical GEMM Structure](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)
- [Writing Advanced CUDA GEMM](https://junyeol.me/2024/09/03/advanced-cuda-gemm)
