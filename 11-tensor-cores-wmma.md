# Tensor Core 与 MMA：GPU 为什么能如此快地计算矩阵乘法？

关键词：Tensor Core · MMA · WMMA · FP16 · BF16 · TF32 · Mixed Precision

上一节我们完成了 Register Tiling：让一个 Thread 维护多个 Accumulator，复用数据并增加 Instruction-Level Parallelism。

今天继续深入 GPU 的计算单元本身。

**为什么现代 NVIDIA GPU 在执行 FP16/BF16 矩阵乘法时，计算吞吐可以远高于普通 FP32 标量计算？**

关键在于 GPU 内部拥有专门针对矩阵乘加设计的 **Tensor Core**。

## 一、普通 CUDA Core 与 Tensor Core 有什么区别？（2 分钟）

我们先看上一节的 GEMM 核心代码：

```cpp
acc = fmaf(a, b, acc);
```

一次 FMA（Fused Multiply-Add）计算：

$$
d=a\times b+c
$$
按照惯例，一次 FMA 计为 2 FLOPs。

而 Tensor Core 的目标是高效执行矩阵版本的乘加：

$$
\boxed{D=A\times B+C}
$$
这称为 **MMA（Matrix Multiply-Accumulate）**。

例如一次 Warp 级的 FP16 WMMA 操作可以处理：

$$
A_{16\times16}\times B_{16\times16}+C_{16\times16}
$$
标量 FMA 与矩阵 MMA

Scalar FMA

处理一次标量乘加

Warp-level WMMA

一次矩阵级操作涉及 8192 FLOPs

矩阵缩略图仅作示意。WMMA 是一个 Warp 协作执行的矩阵操作，并非由单个线程独自完成，也不意味着一条底层指令就完成整个 16×16×16 计算。

计算量为：

$$
2\times16\times16\times16=\boxed{8192\text{ FLOPs}}
$$
这里要特别区分：

- `fmaf()`：CUDA C++ 中的标量乘加操作。
- `wmma::mma_sync()`：CUDA 提供的 Warp 级矩阵乘加 API。
- `mma.sync`：PTX ISA 中的矩阵运算指令族。

`wmma::mma_sync()` 会被编译器映射到适合目标架构的底层矩阵运算指令序列，不应将这三者简单理解为一一对应。

Tensor Core 的高吞吐来自专用矩阵计算数据通路、低精度数据表示和高效的数据组织，并不是把普通 CUDA Core 的时钟提高。

## 二、32 个线程怎样协作执行矩阵乘法？（2 分钟）

之前我们习惯于让一个 Thread 负责一个或者几个输出元素。

但 Tensor Core 的 WMMA 编程模型不同：**一个 Warp 的 32 个线程共同持有和处理矩阵 Fragment。**

Fragment 可以理解成由一个 Warp 中多个线程的寄存器共同保存的逻辑矩阵片段。

WMMA 数据流

**A Fragment**

16×16 FP16

**B Fragment**

16×16 FP16

**一个 Warp：32 个 Lane 协作**

wmma::mma\_sync()

D = A × B + C

**Accumulator Fragment**

16×16 FP32

最关键的 4 个 API 是：

```cpp
wmma::load_matrix_sync(a_frag, A, 16);
wmma::load_matrix_sync(b_frag, B, 16);

wmma::fill_fragment(c_frag, 0.0f);

wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
```

执行逻辑如下：

1. `load_matrix_sync` 将矩阵 Tile 装载到 Warp 分布式 Fragment 中。
2. `fill_fragment` 将累加器初始化为零。
3. `mma_sync` 让 Warp 协作完成矩阵乘加。
4. `store_matrix_sync` 将结果写回内存。

需要注意：Fragment 的每个元素具体由哪个 Lane、哪个 Register 保存，由编译器和架构决定，不能假设 Lane 0 一定持有矩阵的第一行。

同时，Warp 内所有线程必须参与匹配的 WMMA 调用，不能让一部分线程跳过 `mma_sync()`。

## 三、FP16、BF16、TF32 为什么重要？（1 分钟）

Tensor Core 的性能与数值精度密切相关。

| 格式 | 存储位数 | 指数位 | 尾数字段位 | 主要特点 |
|--------|--------|--------|--------|--------|
| FP32 | 32 | 8 | 23 | 精度较高 |
| FP16 | 16 | 5 | 10 | 精度相对较高，但动态范围小 |
| BF16 | 16 | 8 | 7 | 动态范围接近 FP32 |
| TF32 | 通常以 FP32 存储 | 8 | 10 | Tensor Core 运算使用降低精度的输入尾数 |

在常见的混合精度 GEMM 中：

$$
\text{FP16}\times\text{FP16}\rightarrow\text{FP32 Accumulator}
$$
这意味着输入采用较低精度，但累加器可以采用 FP32，以缓解累加误差。

不过 **FP32 Accumulation 并不意味着结果等同于完整 FP32 矩阵乘法**。输入在转换成 FP16 时，可能已经发生舍入或溢出。

FP16 WMMA 可用于 Compute Capability 7.0 及以上的兼容设备；BF16 和 TF32 Tensor Core 操作需要相应的更新架构支持，典型要求为 Compute Capability 8.0 及以上。

## 四、NVIDIA GPU 实验：亲手调用 Tensor Core（3 分钟）

今天不追求最高 GEMM 性能，而是写一个最小可运行的 WMMA Kernel，真正触发 Tensor Core 矩阵计算。

任务：

$$
A_{16\times16}\times B_{16\times16}=C_{16\times16}
$$
其中 A 是全 1 矩阵，B 是对角元素为 2 的单位矩阵，所以正确结果应该是全 2。

```cpp

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

using namespace nvcuda;

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s\n", \
                cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int N = 16;
constexpr int ELEMENTS = N * N;

__global__ void tensorCoreGemm(
    const half* A,
    const half* B,
    float* C
) {
    // 整个 Warp 共同持有这些 Fragment
    wmma::fragment<
        wmma::matrix_a, 16, 16, 16,
        half, wmma::row_major
    > aFrag;

    wmma::fragment<
        wmma::matrix_b, 16, 16, 16,
        half, wmma::row_major
    > bFrag;

    wmma::fragment<
        wmma::accumulator, 16, 16, 16,
        float
    > cFrag;

    // A、B 都采用 Row-Major，行跨度为 16
    wmma::load_matrix_sync(aFrag, A, N);
    wmma::load_matrix_sync(bFrag, B, N);

    wmma::fill_fragment(cFrag, 0.0f);

    // Warp 协作执行矩阵乘加
    wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);

    // 结果使用 FP32 保存
    wmma::store_matrix_sync(
        C, cFrag, N, wmma::mem_row_major);
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    if (prop.major < 7) {
        printf("GPU does not support FP16 WMMA\n");
        return 1;
    }

    std::vector<half> hA(ELEMENTS);
    std::vector<half> hB(ELEMENTS);
    std::vector<float> hC(ELEMENTS);

    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            hA[r*N+c] = __float2half(1.0f);
            hB[r*N+c] = __float2half(
                r == c ? 2.0f : 0.0f);
        }
    }

    half *dA, *dB;
    float *dC;

    CHECK(cudaMalloc(&dA, ELEMENTS*sizeof(half)));
    CHECK(cudaMalloc(&dB, ELEMENTS*sizeof(half)));
    CHECK(cudaMalloc(&dC, ELEMENTS*sizeof(float)));

    CHECK(cudaMemcpy(dA, hA.data(),
        ELEMENTS*sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, hB.data(),
        ELEMENTS*sizeof(half), cudaMemcpyHostToDevice));

    // 恰好一个 Warp
    tensorCoreGemm<<<1, 32>>>(dA, dB, dC);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(hC.data(), dC,
        ELEMENTS*sizeof(float), cudaMemcpyDeviceToHost));

    float maxError = 0.0f;
    for (float v : hC) {
        float err = std::fabs(v - 2.0f);
        if (err > maxError) maxError = err;
    }

    printf("C[0,0] = %.1f\n", hC[0]);
    printf("C[7,9] = %.1f\n", hC[7*N+9]);
    printf("Max error = %.6f\n", maxError);

    CHECK(cudaFree(dA));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dC));
}
```

### 编译运行

对于 Ampere GPU，可以使用：

```bash
nvcc -O3 -std=c++17 -arch=sm_80 \
  wmma_demo.cu -o wmma_demo

./wmma_demo
```

其他架构需要将 `sm_80` 替换成工具链支持的、与实际 GPU 匹配的架构，例如 Volta 的 `sm_70`、Turing 的 `sm_75`。

**预期输出**

```text
C[0,0] = 2.0
C[7,9] = 2.0
Max error = 0.000000
```

**如果想看底层指令**

```bash
cuobjdump --dump-sass ./wmma_demo
```

在支持的架构上，观察 `HMMA` 等 Tensor Core 指令助记符。具体反汇编结果因架构而异。

这个实验有三个特别重要的限制：

第一，`load_matrix_sync()` 对指针和 Leading Dimension 有对齐要求。这里 `cudaMalloc` 提供足够的基址对齐，行跨度为 16 个 half，满足这个例子的要求。

第二，所有 32 个 Lane 都必须执行相同的 WMMA 调用。

第三，这个 Kernel 只有一个 Warp、只处理 16×16 矩阵，因此非常不适合测量 Tensor Core 的峰值吞吐。它的作用是**验证编程模型和计算正确性**，而不是证明 Tensor Core 比普通 CUDA Core 快多少。

正确性提示：常量或对角输入只能做基础检查，可能掩盖 B 布局写反等错误。验证时加入非对称输入、检查所有输出均为有限值，再比较误差。

## 五、无需 GPU 的替代练习（1 分钟）

不用 CUDA，我们也可以在 CPU 上模拟 WMMA 的矩阵级计算，并统计 FLOPs。

```python

N = 16

A = [[1.0] * N for _ in range(N)]

B = [
    [2.0 if i == j else 0.0 for j in range(N)]
    for i in range(N)
]

C = [[0.0] * N for _ in range(N)]

for i in range(N):
    for j in range(N):
        for k in range(N):
            C[i][j] += A[i][k] * B[k][j]

flops = 2 * N * N * N

print("C[0][0]:", C[0][0])
print("C[7][9]:", C[7][9])
print("FLOPs:", flops)
```

预期输出：

```text
C[0][0]: 2.0
C[7][9]: 2.0
FLOPs: 8192
```

这段 Python 使用普通双精度浮点数，并没有模拟 FP16 舍入或真实 Tensor Core 的内部计算顺序。

你可以进一步把 B 改成任意非对角矩阵，观察矩阵结果。下一步真正重要的是理解：**这 8192 FLOPs 在标量循环里逐个执行，而 WMMA 将其表达为 Warp 协作的矩阵级运算。**

## 六、真实工程场景：LLM Prefill 为什么适合 Tensor Core？（1 分钟）

在 Transformer 的 Prefill 阶段，模型会处理多个输入 Token。

例如一个 QKV Projection：

$$
X_{[128,4096]}\times W_{[4096,12288]}
$$
这是一个大型 GEMM，非常适合采用 Tensor Core 加速。

高性能实现会经历这样的数据流：

**HBM / Global Memory**

FP16 / BF16 的 X 和 W

**Shared Memory Tiling**

复用矩阵 Tile，减少数据重复搬运

**Warp-level MMA / Tensor Core**

矩阵乘加，通常使用混合精度累加

**Output / Epilogue**

写回结果，可能融合 Bias、Activation 等操作

与之相比，Batch Size = 1 的 Decode 阶段，一些 Linear Layer 的计算形状接近 Matrix-Vector Multiplication（GEMV），矩阵计算资源未必能够得到充分利用，而且可能更加受 Memory Bandwidth 限制。

这也是为什么推理引擎往往需要根据 Batch Size、矩阵形状和精度，选择不同的 Kernel。

实际工程中通常使用 cuBLASLt、CUTLASS、Triton 等库与编程工具构建高性能矩阵乘法，而不直接把上面的最小 WMMA 示例用于生产环境。

## 七、自测题（1 分钟）

某个 Tensor Core GEMM 使用 FP16 输入、FP32 Accumulator。开发者认为：

“既然累加器是 FP32，那么结果一定和完整 FP32 GEMM 一模一样。”

**这个判断是否正确？**

A. 正确，因为 FP32 Accumulator 能恢复 FP16 丢失的精度

B. 错误，FP16 输入转换已经可能发生舍入，FP32 Accumulator 无法恢复丢失的信息

C. 正确，因为 Tensor Core 内部全部使用 FP64

D. 错误，因为 Tensor Core 不能使用 FP32 Accumulator

<details>
<summary>答案与解析</summary>

B。FP32 累加不能恢复把输入舍入到 FP16 时已经丢失的信息。

</details>

## 本节总结

今天需要掌握三个核心知识：

1. **Tensor Core 是专门的矩阵计算硬件**，WMMA 提供 Warp 级矩阵乘加的 CUDA 编程接口。
2. **Fragment 是 Warp 协作持有的逻辑矩阵片段**，不是某一个 Thread 独占的矩阵。
3. **Mixed Precision 是性能与数值精度之间的权衡**。FP16/BF16 输入和 FP32 Accumulator 是常见组合，但不能保证与完整 FP32 计算完全一致。

我们已经从 Naive GEMM → Shared Memory Tiling → Register Tiling → Tensor Core，逐步走到了高性能 GPU 矩阵计算的核心。

**下一节（第 12 课）：Triton 入门——如何不用手写 CUDA Thread、Warp 和 WMMA，直接编写高性能 GPU Kernel？**

届时我们将用 Triton 实现第一个 GPU Kernel，理解 `program_id`、`tl.arange`、`tl.load` 和 `tl.store`，并与此前学过的 CUDA 执行模型建立联系。

参考：[NVIDIA CUDA Programming Guide — Warp Matrix Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) · [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) · [NVIDIA CUTLASS](https://docs.nvidia.com/cutlass/)
