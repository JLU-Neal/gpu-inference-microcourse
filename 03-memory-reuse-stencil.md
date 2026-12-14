# GPU 内存层级：Shared Memory 如何减少重复访存？

关键词：Register · Global Memory · Shared Memory · Data Reuse · Stencil · Synchronization

本篇用三点 Stencil 练习 GPU 内存层级：观察相邻输出如何复用输入，以及协作加载怎样减少重复读取。无需 Triton 基础。

原讲义：[第 03 课：GPU 内存层级](03-gpu-memory-hierarchy.md)。

## 一、重新认识 GPU 的内存层级（2 分钟）

CPU 和 GPU 都存在多级存储结构。但 GPU 有一个特别值得关注的设计：程序员可以显式管理 Shared Memory，让同一个 Block 内的线程共享数据。

概念性架构示意，并非真实物理连线。Registers、Shared Memory 和 Cache 的容量及组织方式因 GPU 架构而异。

| 存储层级 | 可访问范围 | 管理方式 |
|--------|--------|--------|
| Register | 单个 Thread 的私有状态 | 编译器分配 |
| Shared Memory | 同一个 Block 的线程 | 程序员显式管理 |
| L1 Cache | SM 内的访存请求 | 硬件管理 |
| L2 Cache | GPU 上多个 SM | 硬件管理 |
| Global Memory | GPU 中的线程 | 程序显式读写，硬件参与缓存 |

你可以将 Shared Memory 理解为一个由程序员管理的 **Scratchpad（暂存工作区）**。它位于 SM 内，通常具有比 Global Memory 更低的访问延迟和更高的带宽。

用 CUDA C++ 表达这种区别：

```cpp
float a = 1.0f;             // 局部变量，通常分配至 Register
__shared__ float tile[256]; // Block 共享的片上内存
float b = input[i];         // Global Memory 读取
```

需要特别注意：Global Memory 是一种地址空间，而 HBM/GDDR 是物理存储。读取 Global Memory 并不意味着每次都要访问物理显存，也可能命中 L1 或 L2 Cache。

## 二、为什么 Shared Memory 可以减少重复读取？（2 分钟）

我们使用一个简单但非常具有代表性的算法：**Three-point Stencil（三点模板计算）**。

假设输入为：

```text
X = [1, 2, 3, 4, 5, 6, 7]
```

每个输出元素等于自身与左右邻居之和：

$$
Y_i=X_{i-1}+X_i+X_{i+1}
$$
边界以零填充（Zero Padding）。

### 方案 A：每个 Thread 独立读取

每个线程负责一个输出元素。计算 `Y[2]` 时，需要读取 `X[1]`、`X[2]`、`X[3]`。

但是计算 `Y[3]` 时，又需要读取 `X[2]`、`X[3]`、`X[4]`。

同一份输入数据被多个线程重复读取。

**静态算例（索引从 0 开始）**

- `Y[2] = X[1] + X[2] + X[3] = 2 + 3 + 4 = 9`
- `Y[3] = X[2] + X[3] + X[4] = 3 + 4 + 5 = 12`

两个输出都用到了 `X[2]` 和 `X[3]`。左边界同理，缺失的邻居按 0 处理：`Y[0] = 0 + 1 + 2 = 3`。

相邻线程的读取范围大量重叠，这就是可以利用的数据复用机会。

七个线程一共需要执行 19 次有效的逻辑 Global Memory 元素读取。首尾两个线程各读取两个有效元素，中间五个线程各读取三个。

### 方案 B：Block 协作加载到 Shared Memory

假设每个 Block 包含 4 个线程，每个 Block 负责 4 个输出元素。

为了计算这 4 个输出，需要加载 6 个位置：4 个核心元素，加上左右两个邻居。

额外加载的边缘数据称为 **Halo**。

**Global Memory → Shared Memory**

每个 Block 拥有独立的 Shared Memory。Block 1 最后一个输出位置越界，因此不写回。

现在，Block 0 只需从 Global Memory 读取 5 个有效元素，Block 1 只需读取 4 个有效元素。

逻辑 Global Memory 读取次数减少

# 52.6%

但不要忽略代价：我们增加了 Shared Memory 的读写和线程同步。

**19 次与 9 次是算法层面的有效元素读取次数，不是 GPU 实际发出的内存事务数量，更不是 HBM 访问次数。**

## 三、CUDA 代码：线程如何协作？（2 分钟）

下面是使用 Shared Memory 的 Stencil Kernel：

```cpp
constexpr int T = 256;

__global__ void stencilShared(
    const float* x, float* y, int n
) {
    __shared__ float tile[T + 2];

    int t = threadIdx.x;
    int base = blockIdx.x * T;
    int i = base + t;

    // 1. 协作加载核心数据与 Halo
    for (int j = t; j < T + 2; j += T) {
        int g = base + j - 1;
        tile[j] = (g >= 0 && g < n)
                  ? x[g] : 0.0f;
    }

    // 2. 等待整个 Block 完成加载
    __syncthreads();

    // 3. 从 Shared Memory 读取邻居
    if (i < n) {
        y[i] = tile[t]
             + tile[t + 1]
             + tile[t + 2];
    }
}
```

这里最重要的不是数组声明，而是 `__syncthreads()`。

假设 Thread 0 已经完成自己的数据加载，但 Thread 1 还没完成。如果 Thread 0 提前读取 Thread 1 负责写入的 Shared Memory，就可能产生 Data Race。

**Block-level Synchronization**

所有参与线程完成同步之前，不能进入依赖其他线程数据的计算阶段。

将它与第 2 课的知识连接起来：

| CUDA 函数 | 作用范围 | 功能 |
|--------|--------|--------|
| `__ballot_sync()` | Warp | 收集各参与 Lane 的布尔条件，生成 Bitmask |
| `__syncwarp()` | Warp | 同步指定的参与 Lane，并提供相应内存排序保证 |
| `__syncthreads()` | Block | Block 级同步及相应内存可见性保证 |

`__ballot_sync()` 不是 Block 级内存同步屏障。即使线程属于同一个 Warp，也不能随意省略数据共享所需的同步。

## 四、NVIDIA GPU 实验（2 分钟）

我们验证两个 Kernel 的计算结果是否一致，并比较执行时间。

将上面的 `stencilShared` 和 `constexpr int T = 256;` 放入 `stencil.cu`，文件开头添加以下头文件，再加入下面的基准 Kernel 和 `main()`。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cmath>

// 在这里插入前面的 T 和 stencilShared

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

__global__ void stencilNaive(
    const float* x, float* y, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        float left = i > 0 ? x[i-1] : 0;
        float right = i+1 < n ? x[i+1] : 0;

        y[i] = left + x[i] + right;
    }
}

int main() {
    const int N = (1 << 22) + 7;
    size_t bytes = size_t(N) * sizeof(float);

    std::vector<float> host(N);
    std::vector<float> result(N);

    for (int i = 0; i < N; ++i)
        host[i] = float(i % 100);

    float *x, *y;
    CHECK(cudaMalloc(&x, bytes));
    CHECK(cudaMalloc(&y, bytes));

    CHECK(cudaMemcpy(x, host.data(), bytes,
                     cudaMemcpyHostToDevice));

    int blocks = (N + T - 1) / T;

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    bool passed = true;
    for (int mode = 0; mode < 2; ++mode) {
        auto launch = [&]() {
            if (mode == 0)
                stencilNaive<<<blocks, T>>>(x, y, N);
            else
                stencilShared<<<blocks, T>>>(x, y, N);
        };

        // Warmup
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaEventRecord(start));

        for (int r = 0; r < 50; ++r)
            launch();

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        // 计时结束后独立验证：0xff 填充的 FP32 位模式是 NaN。
        // 初始化和 Kernel 都在默认流，避免继承上一轮的输出。
        CHECK(cudaMemsetAsync(y, 0xff, bytes, 0));
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaMemcpy(result.data(), y, bytes,
                         cudaMemcpyDeviceToHost));

        int errors = 0;

        for (int i = 0; i < N; ++i) {
            float expected = host[i]
                + (i > 0 ? host[i-1] : 0)
                + (i+1 < N ? host[i+1] : 0);

            if (!std::isfinite(result[i]) || result[i] != expected)
                ++errors;
        }

        printf("%s: %.4f ms, errors=%d\n",
               mode == 0 ? "Naive" : "Shared",
               ms / 50, errors);
        if (errors != 0) passed = false;
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

每种实现都在计时之外重置输出并单独运行一次。若某个线程漏写，那个位置仍是 NaN，即使另一种实现曾写对，也无法通过检查。

编译并执行：

```bash
nvcc -O3 -std=c++17 stencil.cu -o stencil
./stencil
```

两个 Kernel 的 `errors` 都应该为 0。

**如果 Shared Memory 版本反而更慢，是否说明优化失败了？**

对于这个简单的 Stencil，不一定。Naive 版本相邻线程读取的地址具有较好的局部性，硬件 Cache 本身就能复用部分数据。而 Shared Memory 版本额外引入了数据搬运及同步开销。

这正是 GPU 性能优化与普通算法复杂度分析不同的地方：减少逻辑访存次数，不一定能够减少实际执行时间。

## 五、无需 GPU 的替代练习（1 分钟）

使用 Python 模拟整个数据加载过程，同时统计有效读取次数。

```python

x = [1, 2, 3, 4, 5, 6, 7]
T = 4

def load(i):
    return x[i] if 0 <= i < len(x) else 0

naive = [
    load(i-1) + load(i) + load(i+1)
    for i in range(len(x))
]

naive_reads = sum(
    0 <= j < len(x)
    for i in range(len(x))
    for j in [i-1, i, i+1]
)

tiled = []
shared_reads = 0

for base in range(0, len(x), T):
    indices = range(base-1, base+T+1)

    tile = [load(i) for i in indices]

    shared_reads += sum(
        0 <= i < len(x) for i in indices
    )

    for t in range(min(T, len(x)-base)):
        tiled.append(sum(tile[t:t+3]))

print("Naive:", naive)
print("Tiled:", tiled)
print("Naive global reads:", naive_reads)
print("Tiled global reads:", shared_reads)
print("Correct:", naive == tiled)
```

预期输出：

```text
Naive: [3, 6, 9, 12, 15, 18, 13]
Tiled: [3, 6, 9, 12, 15, 18, 13]
Naive global reads: 19
Tiled global reads: 9
Correct: True
```

进一步尝试把 `T` 改为 2、4、8，观察 Tile Size 如何影响重复读取。

| Tile Size | Block 数 | 逻辑读取次数 |
|---:|---:|---:|
| 1 | 7 | 19 |
| 2 | 4 | 13 |
| 4 | 2 | 9 |
| 8 | 1 | 7 |

Tile 越大，跨 Block 重复加载 Halo 的情况通常越少，但真实 GPU 上还要考虑并行度和片上资源限制。

## 六、真实工程场景：LLM 矩阵乘法

今天的 Stencil 并不是 LLM 的核心算子，但它所体现的 **Data Reuse** 思想，是高性能 LLM 推理的基础。

假设 Transformer 的 Linear Layer 执行：

$$
Y=XW
$$
多个输出元素会使用相同的输入元素和权重元素。

如果让每个线程独立读取权重，会产生大量重复的逻辑访存请求。而高性能 GEMM Kernel 可以让多个线程协作加载一部分权重，再进行多次乘加计算。

**Global Memory**

存储模型权重和输入 Tensor

**Shared Memory**

Block 内多个线程共享权重 Tile

**Registers**

保存计算数据和累加器

**CUDA Core / Tensor Core**

这种将大型数据拆分成较小区域、加载到片上存储并反复使用的方法，叫作 **Tiling（分块计算）**。

之后学习 GEMM、Triton 和 FlashAttention 时，你会反复看到这个设计。

## 七、自测题

假设一个 Block 有 256 个线程，每个线程计算一个三点 Stencil 输出。该 Block 位于数组中间，不存在越界访问。

使用 Shared Memory 协作加载时，最少需要读取多少个 Global Memory 元素？

A. 256 个

B. 258 个

C. 512 个

D. 768 个

<details>
<summary>答案与解析</summary>

B。中间块协作加载 256 个核心元素和左右各 1 个 halo 元素，共 258 个。

</details>

## 本节知识总结

| 概念 | 核心理解 |
|--------|--------|
| Register | 保存 Thread 私有的计算状态 |
| Shared Memory | Block 内可显式管理的片上共享存储 |
| Cache | 由硬件管理的数据缓存 |
| Data Reuse | 让一次数据加载服务多次计算 |
| Tiling | 将计算拆分成适合片上存储的数据块 |
| Synchronization | 保证线程之间正确地共享数据 |

**今天最需要建立的工程思维：在 GPU 编程中，如何搬运和复用数据，往往与如何执行计算同样重要。**

本节采用三点 Stencil 作为新的教学案例，选择了零填充边界条件。CUDA 实验代码未在真实 NVIDIA GPU 上实测，实际性能请以运行结果为准。

下一节我们继续第 4 课 **Memory Coalescing（合并访存）**，研究为什么同样读取 32 个 float，改变线程的访问地址分布，就可能导致完全不同的内存事务数量。

参考资料：[NVIDIA CUDA Programming Guide — Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) · [CUDA Best Practices Guide — Memory Optimizations](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
