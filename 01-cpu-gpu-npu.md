# 为什么 GPU 比 CPU 更适合 AI 计算？

今天从硬件架构开始，理解 CPU、GPU、NPU 的本质差异，并亲手运行第一个 CUDA Kernel。

## 一、CPU、GPU、NPU 究竟有什么不同？（3 分钟）

假设有一个任务：把 100 万个数字分别加 1。

CPU 和 GPU 都能完成，但它们的硬件设计目标不同。

概念性架构示意（非实际芯片比例）

**CPU** 低延迟、灵活控制

示意：复杂控制逻辑、缓存、少量高性能核心

---

**GPU** 高吞吐、海量并行

示意：多个 SM，每个 SM 包含大量算术执行资源

---

**NPU** 专用张量计算

示意：矩阵运算阵列、片上存储及专用数据通路

| 维度 | CPU | GPU | NPU |
|--------|--------|--------|--------|
| 主要目标 | 降低单任务延迟 | 提高并行吞吐 | 提高 AI 算子效率与能效 |
| 计算组织 | 少量复杂核心 | 大量并行执行资源 | 专用矩阵/张量计算单元 |
| 控制流 | 非常灵活 | 适合规则并行 | 取决于专用指令和硬件 |
| 典型任务 | 系统服务、调度 | LLM、图形、科学计算 | 端侧 AI、专用推理 |

### 一个容易误解的地方

GPU 快，不是因为它的每一个计算核心都比 CPU 核心快，而是因为它能让大量独立运算同时推进，并通过切换可执行的线程组来隐藏部分访存延迟。

CPU 则投入更多硬件资源支持乱序执行、分支预测、复杂缓存等，擅长低延迟和不规则工作负载。

NPU 也不是简单的“更快 GPU”。它是一个宽泛的硬件类别，通常针对矩阵乘法、卷积、低精度计算做专门优化，但可能牺牲一些通用编程能力。

## 二、GPU 内部的计算是如何组织的？（2 分钟）

理解 NVIDIA GPU，先记住以下层级：

**GPU**

包含多个 Streaming Multiprocessor

示意图：省略了 Warp Scheduler、Tensor Core、Cache 等组件

SM（Streaming Multiprocessor）是 NVIDIA GPU 的重要计算单元，内部包含算术执行单元、寄存器、Warp 调度器和 Shared Memory 等资源。

CUDA 程序的执行层级则是：

`Grid → Block → Thread`

一个 Block 中的线程通常被组织成每组 32 个线程的 Warp，以 SIMT（Single Instruction, Multiple Threads）模型执行。每个线程有自己的寄存器状态和数据，但同一 Warp 的执行受到共同指令调度的约束。

例如，一个 Block 包含 256 个线程，就相当于 8 个 Warp。注意：**256 个线程并不意味着一定有 256 个独立指令流同时执行。**

## 三、第一个 CUDA Kernel（3 分钟）

我们实现最简单的向量加法：

$$
C[i] = A[i] + B[i]
$$
```cpp

#include <cuda_runtime.h>
#include <cstdio>

// GPU 上执行的 Kernel
__global__ void vectorAdd(
    const float* a, const float* b,
    float* c, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    constexpr int N = 1 << 20;
    constexpr int B = 256;
    float *a, *b, *c;

    cudaMallocManaged(&a, N * sizeof(float));
    cudaMallocManaged(&b, N * sizeof(float));
    cudaMallocManaged(&c, N * sizeof(float));

    for (int i = 0; i < N; ++i) {
        a[i] = 1.0f;
        b[i] = 2.0f;
    }

    vectorAdd<<<(N + B - 1) / B, B>>>(a, b, c, N);

    auto err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n",
               cudaGetErrorString(err));
        return 1;
    }

    printf("Result: %.1f\n", c[0]);

    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
}
```

这段代码有三个关键点。

**1\. `__global__`** 表示函数是从 Host（CPU 侧）启动、在 Device（GPU 侧）执行的 Kernel。

**2\. `<<<4096, 256>>>`** 表示创建 4096 个 Block，每个 Block 有 256 个线程，共覆盖 1,048,576 个元素。

**3\. `blockIdx.x * blockDim.x + threadIdx.x`** 为线程计算全局数据索引，使不同线程处理不同数组元素。

这里使用 `cudaMallocManaged` 简化 CPU/GPU 内存管理。Managed Memory 不代表数据传输没有成本；驱动仍可能需要迁移内存页面。

## 四、动手实验（1 分钟）

**实验 A：有 NVIDIA GPU**

将上面的代码保存为 `vector_add.cu`。安装 CUDA Toolkit 后执行：

```bash
nvidia-smi
nvcc -O2 vector_add.cu -o vector_add
./vector_add
```

预期输出：`Result: 3.0`

这个实验验证计算正确性，尚未证明 GPU 更快。正式评估性能还需要计入 Kernel Launch、同步与数据迁移成本。

---

**实验 B：没有 GPU**

用 C++ 模拟 CUDA 的线程索引：

```cpp

#include <iostream>

int main() {
    constexpr int N = 1000;
    constexpr int B = 256;
    int validThreads = 0;

    for (int block = 0; block < (N + B - 1) / B; ++block) {
        for (int thread = 0; thread < B; ++thread) {
            int i = block * B + thread;
            if (i < N) ++validThreads;
        }
    }

    std::cout << validThreads << "\n";
}
```

使用 `g++ -O2 main.cpp -o main && ./main` 运行。输出为 `1000`。

注意：这只是串行模拟索引规则，并不具备 GPU 并行执行能力。

## 五、联系 LLM 推理工程

假设 Transformer 中有一个 Residual Connection：

$$
Y = X + F(X)
$$
这个逐元素加法与今天的 Vector Addition 本质相同。

但它存在一个重要性能问题：对于 FP32 向量加法，在理想化条件下，每计算一次加法，需要读取两个 4-byte 数字，再写入一个 4-byte 结果。

即：

$$
\text{Arithmetic Intensity} \approx \frac{1\ \text{FLOP}}{12\ \text{Bytes}}
$$
计算量相对内存数据量非常低，因此大型向量加法通常属于 **Memory-Bound（内存带宽受限）** 工作负载，而不是纯计算受限。

这也是为什么 LLM 推理优化不仅关注 TFLOPS，还要研究内存带宽、Kernel Fusion、KV Cache 和数据移动成本。

## 六、自测题（1 分钟）

如果数组长度为 1000，CUDA 每个 Block 有 256 个 Thread，需要多少个 Block？总共会启动多少个逻辑线程？

A. 3 个 Block，768 个线程

B. 4 个 Block，1024 个线程

C. 4 个 Block，1000 个线程

D. 5 个 Block，1280 个线程

<details>
<summary>答案与解析</summary>

B。向上取整得到 4 个 Block，总共启动 1024 个线程；条件判断让最后 24 个不访问数组。

</details>

## 本节总结

记住一个核心观点：

**CPU 主要面向灵活、低延迟的通用计算；GPU 面向大规模并行吞吐；NPU 则针对特定 AI 运算进一步专用化。**

下一节（第 02 课）将深入 **SIMD 与 SIMT，以及 Warp 是如何执行指令的**。届时会讨论一个非常关键的问题：为什么 GPU 上的 `if/else` 有时会降低执行效率，以及这对 Kernel 性能优化意味着什么。

参考资料：[NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) · [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
