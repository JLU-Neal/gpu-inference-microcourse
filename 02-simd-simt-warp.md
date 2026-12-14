# SIMD、SIMT 与 Warp：为什么 GPU 上的 if/else 可能很昂贵？

上一节我们学习了 CPU、GPU、NPU 的架构区别，并通过 CUDA Vector Addition 理解了 `Grid → Block → Thread`。

今天进一步深入 GPU 的指令执行机制，解决一个关键问题：

**GPU 虽然有成千上万的线程，但这些线程真的能够像 CPU 线程一样，各自独立执行不同的指令吗？**

## 一、SIMD 与 SIMT 的区别（2 分钟）

先看一个非常普通的数组运算：

```cpp
for (int i = 0; i < 8; ++i) {
    c[i] = a[i] + b[i];
}
```

在 CPU 上，编译器可能使用 AVX 等 SIMD 指令，把多次加法合并成一条向量指令。在 NVIDIA GPU 上，我们则通常编写单线程的逻辑，让大量线程共同执行。

|  | SIMD | SIMT |
|--------|--------|--------|
| 全称 | Single Instruction, Multiple Data | Single Instruction, Multiple Threads |
| 编程视角 | 一条向量指令处理多个元素 | 每个线程编写自己的标量逻辑 |
| 典型例子 | CPU AVX、NEON | NVIDIA CUDA |
| 控制流 | 向量元素共享指令控制 | 线程有独立状态，按 Warp 组织执行 |

SIMT 并不意味着 32 个线程拥有 32 套完全独立的指令发射硬件。

在 NVIDIA GPU 中，**32 个线程构成一个 Warp**。Warp Scheduler 选择可执行的 Warp，向其活跃线程发射指令。现代 GPU 允许线程保留独立执行状态，但相同执行路径的线程仍会被组织起来共同执行。

## 二、Warp Divergence 是如何发生的？（3 分钟）

想象一个 Warp 有 32 个线程，分别编号 0–31。执行以下代码：

```cpp
if (threadIdx.x % 2 == 0) {
    // Path A：计算 A
} else {
    // Path B：计算 B
}
```

偶数线程走 A，奇数线程走 B。

一个 Warp 的 32 个 Lane

Path A

Path B

情况 A：交错分支（发生 Divergence）

16 个线程走 A，16 个线程走 B。两个路径都需要执行。

---

情况 B：按 Warp 分组（无 Warp 内分歧）

Warp 0 全部执行 A；Warp 1 可以全部执行 B。各 Warp 内部没有分歧。

当同一个 Warp 的线程进入不同分支时，硬件需要分别推进被采用的路径，暂时屏蔽不属于当前路径的线程。

在概念上，如果 A、B 各需要 100 条指令：

- 无分歧的 Warp 只需要执行自己对应的约 100 条路径指令。
- 发生分歧的 Warp 则需要推进两条路径，总计约 200 条路径指令，其中每条路径只有部分 Lane 活跃。

这就是 **Warp Divergence（Warp 分支发散）**。

不过，不能由此直接断言真实程序一定慢 2 倍。因为编译器可能把短分支转换成 Predication（谓词执行），而实际时间还取决于内存访问、调度、计算单元利用率等因素。

### 一个重要的现代 GPU 细节

从 NVIDIA Volta 架构开始，Independent Thread Scheduling 为线程提供了更细粒度的执行状态管理。这并不意味着 Divergence 的代价消失了；同一 Warp 内的不同路径仍可能降低执行效率。

## 三、CUDA 代码：识别不同的 Warp 执行模式（2 分钟）

CUDA 提供 `__ballot_sync()`，用于收集 Warp 中满足某个条件的线程，并生成 32-bit 位掩码（Mask）。

我们用它观察两种条件下的线程分布。

```cpp

#include <cuda_runtime.h>
#include <cstdio>

__global__ void inspect(unsigned int* alt,
                        unsigned int* grouped) {
    int tid = threadIdx.x;
    int warp = tid / warpSize;

    // 条件 1：每隔一个线程为 true
    bool p1 = (tid % 2 == 0);

    // 条件 2：同一个 Warp 内的线程结果相同
    bool p2 = (warp == 0);

    unsigned int mask1 = __ballot_sync(0xffffffff, p1);
    unsigned int mask2 = __ballot_sync(0xffffffff, p2);

    if (tid % warpSize == 0) {
        alt[warp] = mask1;
        grouped[warp] = mask2;
    }
}

int main() {
    unsigned int *a, *b;
    cudaMallocManaged(&a, 2 * sizeof(unsigned int));
    cudaMallocManaged(&b, 2 * sizeof(unsigned int));

    inspect<<<1, 64>>>(a, b);
    cudaError_t err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    for (int w = 0; w < 2; ++w)
        printf("Warp %d: alt=%08x grouped=%08x\n",
               w, a[w], b[w]);

    cudaFree(a);
    cudaFree(b);
}
```

这段 Kernel 启动 64 个 Thread，分成两个 Warp。所有线程都在分支前参与 `__ballot_sync`，因此使用完整的 `0xffffffff` 掩码是有效的。

预期输出

```text
Warp 0: alt=55555555 grouped=ffffffff
Warp 1: alt=55555555 grouped=00000000
```

十六进制 `0x55555555` 的二进制是交替出现的 0 和 1，表明仅有偶数 Lane 满足条件。

`0xffffffff` 表示全部 32 个 Lane 满足条件，`0x00000000` 则表示一个都不满足。

请注意：这个实验展示的是**分支条件的 Warp 内分布**，不是对实际分支执行时间的测量。

## 四、动手实践（1 分钟）

**有 NVIDIA GPU**

保存代码为 `warp.cu`，执行：

```bash
nvcc -O2 warp.cu -o warp
./warp
```

观察两个 Warp 的 Mask，并尝试把 `p1` 修改为 `(tid < 32)`。你会发现 `alt` 的两个 Mask 变成 `ffffffff` 和 `00000000`。

---

**没有 GPU：用 Python 模拟 Warp Mask**

```python

def ballot(predicate, warp_id):
    mask = 0
    for lane in range(32):
        tid = warp_id * 32 + lane
        if predicate(tid):
            mask |= 1 << lane
    return f"{mask:08x}"

for w in range(2):
    print(w,
          ballot(lambda i: i % 2 == 0, w),
          ballot(lambda i: i // 32 == 0, w))
```

对照 CUDA 输出，重点理解 Lane 与 Mask 的映射关系。

## 五、真实工程场景：LLM 的 MoE 推理

在 Mixture of Experts（MoE）模型中，Router 会根据 Token 特征，把不同 Token 分配给不同 Expert。

假设 32 个 Token 被分配到 Expert A 或 Expert B：

概念性 MoE 路由示意

**32 个 Token**

**Router**

选择 Expert

**Expert A**

16 个 Token

**Expert B**

16 个 Token

一种朴素实现是让线程根据 Token 的 Expert ID 执行不同分支。这可能导致 Warp Divergence。

实际高性能 MoE 推理通常采用 Token Dispatch、Grouping、Grouped GEMM 等技术：先按照 Expert 组织计算任务，再高效执行矩阵运算。

当然，真实 MoE 的性能问题不止 Divergence，还包括 Expert 负载不均衡、数据重排、通信以及小矩阵利用率等。

这个例子说明：**GPU 优化不只是让代码并行，还需要合理组织数据和任务，让硬件能够高效执行。**

## 六、自测题（1 分钟）

假设每个 Block 有 128 个线程，执行下面的 CUDA 代码：

```cpp
if (threadIdx.x < 64) {
    computeA();
} else {
    computeB();
}
```

假设四个完整 Warp 都参与执行，且没有其他条件分支。

**问题：有多少个 Warp 会发生由这个条件引起的 Branch Divergence？**

A. 0 个

B. 2 个

C. 4 个

D. 无法确定

<details>
<summary>答案与解析</summary>

A。阈值 64 位于 Warp 边界，前两个 Warp 都执行 A，后两个都执行 B，同一 Warp 内不分歧。

</details>

## 本节要掌握的三个概念

1. **SIMD** 直接以向量为指令处理单位；**SIMT** 以独立线程为编程抽象，由硬件组织成 Warp 执行。
2. **Warp Divergence** 发生在同一 Warp 内的活跃线程选择了不同执行路径，而不是不同 Warp 选择不同路径。
3. Branch Divergence 并非所有 `if/else` 都很昂贵。实际优化需要结合编译器行为和性能分析结果，而不是机械地删除所有条件判断。

下一节（第 03 课）：**GPU 内存层级——Register、Shared Memory、L1/L2 Cache 与 HBM**。我们将开始理解为什么 GPU 拥有极高的 TFLOPS，但一个简单的向量运算却可能被内存带宽限制。

延伸阅读：[NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) · [Branching and Divergence 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
