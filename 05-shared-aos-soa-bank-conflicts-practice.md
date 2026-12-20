# Shared Memory Bank Conflict：为什么访问片上内存也会发生性能瓶颈？

关键词：Memory Bank · Bank Conflict · Broadcast · Padding · Swizzling

上一节我们通过 AoS 和 SoA 理解了 Global Memory Coalescing：Warp 中线程的访存地址分布，会决定硬件需要处理多少个 Memory Sector。

今天我们继续深入 SM 内部。

第 3 课已经介绍过 Shared Memory 的速度优势，但是，**即使数据已经被加载到 Shared Memory，32 个线程同时读取数据，也不一定能够真正并行完成。**

今天我们使用新的案例研究这一问题，并建立一套可以直接计算 Bank Conflict 的方法。

## 一、Shared Memory 的物理结构（2 分钟）

从 CUDA 程序员的角度看，Shared Memory 是一个普通数组：

```cpp
__shared__ float data[1024];
```

但在硬件层面，Shared Memory 并不是只有一个访问端口的大型存储器，而是被划分成多个可以并行访问的存储模块，称为 **Memory Bank**。

现代 NVIDIA GPU 通常具有以下组织方式：

| 属性 | 数值 |
|--------|--------|
| Warp Size | 32 Threads |
| Shared Memory Banks | 32 |
| 每个 Bank 的带宽 | 32 bits / clock |
| 连续 FP32 元素 | 映射到连续 Bank |

连续的 32-bit 数据按照 Bank 编号循环分布。

**Shared Memory 的物理地址映射**

例如，`data[0]`、`data[32]`、`data[64]` 位于同一个 Bank，但属于不同存储位置。

对于自然对齐的 FP32 数组，假设数组起始位置对应 Bank 0，那么：

$$
\boxed{\operatorname{Bank}(i)=i\bmod32}
$$

例如：

| 数组元素 | Bank ID |
|--------|--------|
| `data[0]` | 0 |
| `data[1]` | 1 |
| `data[31]` | 31 |
| `data[32]` | 0 |
| `data[65]` | 1 |

如果从字节地址出发，更一般的计算方式是：

$$
\operatorname{Bank}(addr)=
\left\lfloor\frac{addr}{4}\right\rfloor\bmod32
$$

GPU 可以同时服务不同 Bank 的访问请求，但同一个 Warp 的一条标量读取指令，如果要求同一个 Bank 提供多个不同的存储字，就需要将这些访问拆分处理。

这就是 **Bank Conflict（存储体冲突）**。

## 二、三种典型的访问模式（2 分钟）

假设 `lane` 是 Warp 中线程的编号，取值为 0～31。

### 情况 A：每个线程访问不同的 Bank

```cpp
float v = data[lane];
```

32 个线程访问 32 个不同的 Bank，可以并行服务。

### 情况 B：多个线程访问同一 Bank 的不同地址

```cpp
float v = data[lane * 2];
```

线程 0 访问 `data[0]`，线程 16 访问 `data[32]`。这两个地址不同，却都映射到 Bank 0。

因此形成 **2-way Bank Conflict**。

### 情况 C：所有线程读取同一个地址

```cpp
float v = data[0];
```

这并不会产生 32-way Conflict。

因为所有线程需要的都是同一个存储字，硬件可以读取后广播给多个线程，这称为 **Broadcast**。

下面可以直接模拟不同访问模式。

**静态模拟：** `data[lane * stride]`。Stride 为 0 时，32 个 Lane 读取同一存储字，1 个 Bank 通过广播服务；Stride 为 2 时使用 16 个 Bank，每个有 2 个不同地址；Stride 为 32 时所有 Lane 访问同一个 Bank 的 32 个不同地址。下表和 CPU 练习给出其他步长。

这是标量 FP32 访存的简化模型，服务阶段数不等于完整指令或 Kernel 的实际时钟周期数。

### 一个很好用的数学规律

当全部 32 个线程参与、每个线程读取不同的 FP32 元素，且访问模式为固定正整数 Stride 时：

$$
\boxed{\text{Conflict Degree}=\gcd(\text{Stride},32)}
$$

其中 `gcd` 是最大公约数。

| Stride | 使用的 Bank 数量 | 冲突程度 |
|--------|--------|--------|
| 1 | 32 | 无冲突 |
| 2 | 16 | 2-way |
| 4 | 8 | 4-way |
| 8 | 4 | 8-way |
| 16 | 2 | 16-way |
| 32 | 1 | 32-way |
| 33 | 32 | 无冲突 |

这个公式不适用于所有任意地址分布或向量化访存，但对当前的标量等步长模型非常实用。

## 三、延续上一课：AoS 与 SoA 在 Shared Memory 中的区别（1 分钟）

上一节我们已经知道 AoS 可能影响 Global Memory Coalescing。

现在假设我们把每个元素的两个属性放进 Shared Memory。

```cpp
struct Item {
    float score;
    float weight;
};

__shared__ Item items[128];

// 每个线程读取一个 score
float s = items[threadIdx.x].score;
```

每个 Item 占用 8 Bytes，因此相邻线程访问的 `score` 相隔两个 FP32 存储字。

其 Bank 映射为：

$$
\operatorname{Bank}(t)=2t\bmod32
$$

产生 2-way Bank Conflict。

如果改成 SoA：

```cpp
__shared__ float scores[128];
__shared__ float weights[128];

float s = scores[threadIdx.x];
```

就变成了连续 FP32 读取。

**静态示例：** AoS 的 `score` 访问中，Lane 0 与 Lane 16 的 Bank 相同（相对于字段基址，均为 Bank 0）。SoA 连续访问中，两者分别落在相对 Bank 0 和 16。

这两个版本的 Shared Memory 总容量完全相同，区别只是数据布局。

所以，**Bank Conflict 不是容量不足，而是并行访问资源发生竞争。**

## 四、NVIDIA GPU 实验：验证 Shared Memory Bank Conflict（3 分钟）

我们编写两个逻辑等价的 Kernel，分别采用 AoS 和 SoA 布局，让 Warp 内线程反复读取其他 Lane 保存的数据。

使用相同的线程数量、相同的 Shared Memory 容量、相同的计算任务，观察布局变化带来的性能差异。

将代码保存为 `bank_conflict.cu`。

```cpp

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int B = 128;
constexpr int GRID = 4096;
constexpr int ROUNDS = 128;

// 根据布局计算物理数组下标
template<bool SOA>
__device__ __forceinline__
int index(int t, int field) {
    return SOA ? field * B + t : 2 * t + field;
}

template<bool SOA>
__global__ void gather(float* out) {
    __shared__ float storage[2 * B];

    // 避免编译器消除实验所需的访存
    volatile float* s = storage;

    int t = threadIdx.x;
    int lane = t % 32;
    int base = t - lane;

    // 写入两个字段
    s[index<SOA>(t, 0)] = float(t);
    s[index<SOA>(t, 1)] = float(2*t + 1);

    __syncthreads();

    float acc = 0.0f;

    #pragma unroll 1
    for (int r = 0; r < ROUNDS; ++r) {
        // Warp 内循环移动读取位置
        int j = base + ((lane + r) & 31);
        int k = base + ((lane + r + 1) & 31);

        float score = s[index<SOA>(j, 0)];
        float weight = s[index<SOA>(k, 1)];

        acc += score + weight;
    }

    out[blockIdx.x * B + t] = acc;
}

int main(int argc, char** argv) {
    float* out;
    CHECK(cudaMalloc(&out, GRID*B*sizeof(float)));

    std::vector<float> result(GRID*B);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int mode = 0; mode < 2; ++mode) {
        const char* name = mode ? "soa" : "aos";

        if (argc > 1 && strcmp(argv[1], name) != 0)
            continue;

        auto launch = [&]() {
            if (mode == 0)
                gather<false><<<GRID, B>>>(out);
            else
                gather<true><<<GRID, B>>>(out);
        };

        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaEventRecord(start));
        for (int r = 0; r < 10; ++r)
            launch();
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        CHECK(cudaMemcpy(
            result.data(), out,
            GRID*B*sizeof(float),
            cudaMemcpyDeviceToHost
        ));

        int errors = 0;

        for (int i = 0; i < GRID*B; ++i) {
            int base = ((i % B) / 32) * 32;
            float expected = ROUNDS * (3*base + 47.5f);
            errors += result[i] != expected;
        }

        printf("%s: %.4f ms, errors=%d\n",
               name, ms/10, errors);
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(out));
}
```

编译并运行：

```bash
nvcc -O3 -std=c++17 bank_conflict.cu -o bank
./bank
```

两个版本的 `errors` 都应该为 0。执行时间取决于实际 GPU。这个示例在两个模式之间复用了输出缓冲区；验证漏写时，应分别运行 `./bank aos` 和 `./bank soa`，并在每次独立校验运行前将输出填为 NaN。当前期望值在同一 Warp 内、不同 Block 间有重复，因此它不是通用的下标置换检测。

### 使用 Nsight Compute 验证

我们不需要等到后面的 Profiling 课程才开始接触性能指标。现在就可以尝试运行：

```bash
ncu --section MemoryWorkloadAnalysis_Tables \
    --launch-count 1 ./bank aos

ncu --section MemoryWorkloadAnalysis_Tables \
    --launch-count 1 ./bank soa
```

在 Shared Memory 统计表中，重点观察 `Requests`、`Wavefronts` 和 `Bank Conflicts`。这些指标可以帮助我们区分访存请求数量与硬件实际需要拆分处理的工作量。

**两种布局的理论对比**

假设一次完整 Warp 的标量 FP32 Shared Load。

| Shared Memory 容量 | 均为 1 KiB / Block |
|--------|--------|
| 每个 Thread 的循环次数 | 均为 128 |
| 理论标量读取冲突 | 2-way vs 无冲突 |

注意，`volatile` 是为了尽量保留本实验的内存操作，不是生产环境中解决 Bank Conflict 的方法，也不能替代 `__syncthreads()`。

另外，减少一半的访存服务阶段，不代表整个 Kernel 的运行时间一定减少一半。

## 五、无需 GPU 的替代练习（1 分钟）

今天我们不只计算 Bank ID，还要能够正确区分 Broadcast 与 Bank Conflict。

```python

def analyze(indices):
    banks = [set() for _ in range(32)]

    for i in indices:
        bank = i % 32

        # set 去除重复地址，模拟 Broadcast
        banks[bank].add(i)

    degree = max(map(len, banks))
    used = sum(bool(b) for b in banks)

    return used, degree

for stride in [0, 1, 2, 4, 6, 8, 32, 33]:
    indices = [lane * stride for lane in range(32)]

    used, degree = analyze(indices)

    print(
        f"Stride={stride:2d}, "
        f"Banks={used:2d}, "
        f"Phases={degree:2d}"
    )
```

预期输出：

```text
Stride= 0, Banks= 1, Phases= 1
Stride= 1, Banks=32, Phases= 1
Stride= 2, Banks=16, Phases= 2
Stride= 4, Banks= 8, Phases= 4
Stride= 6, Banks=16, Phases= 2
Stride= 8, Banks= 4, Phases= 8
Stride=32, Banks= 1, Phases=32
Stride=33, Banks=32, Phases= 1
```

额外思考：为什么 Stride = 6 只有 2-way Conflict，而不是 6-way？

因为：

$$
\gcd(6,32)=2
$$

冲突程度由地址在 Bank 中的循环分布决定，而不是单纯由 Stride 的大小决定。

## 六、真实工程场景：GEMM 与 FlashAttention（1 分钟）

在 LLM 推理的矩阵乘法和 Attention Kernel 中，我们经常需要将二维矩阵分块加载至 Shared Memory，再改变线程读取数据的方向。

例如：

```cpp
__shared__ float tile[32][32];

// Warp 沿行访问
float a = tile[row][lane];

// Warp 沿列访问
float b = tile[lane][col];
```

第一种访问的 Stride 为 1，第二种访问的 Stride 为 32。

沿列读取会导致严重的 Bank Conflict。

一种解决方法叫作 **Padding**：

```cpp
// 每行额外增加一个 float
__shared__ float tile[32][33];
```

此时沿列访问的 Stride 变成 33，理论上可以消除这个标量访问模式的冲突。

**普通布局**

每一行的第一个元素映射到 Bank 0。

**Padding 布局**

每一行的第一个元素映射到不同 Bank。

例如固定第 0 列，前三行从 Bank `0, 0, 0` 变成 `0, 1, 2`（基址为 Bank 0）。

Shared Memory 额外开销 **3.125%**

理论标量列读取冲突 **32-way → 无冲突**

NVIDIA 的 CUDA Best Practices Guide 中也采用这种方式优化矩阵运算中的 Shared Memory 访问。

在更复杂的 Tensor Core Kernel 中，还会使用 **Swizzling（地址重排）**：通过重新映射逻辑索引与物理存储地址，在不一定增加存储容量的情况下减少 Bank Conflict。

后续学习 CUTLASS、Triton 和 FlashAttention 时，我们会进一步研究它。

## 七、自测题

假设一个 Warp 的 32 个线程执行：

```cpp
float v = shared[lane * 12 + 3];
```

Shared Memory 有 32 个 Bank，每个元素为 FP32，数组基址对应 Bank 0。

**这条指令会产生多少程度的 Bank Conflict？**

A. 无冲突

B. 2-way Bank Conflict

C. 4-way Bank Conflict

D. 12-way Bank Conflict

E. 32-way Bank Conflict

<details>
<summary>查看答案与解析</summary>

**C：4-way Bank Conflict。** $\gcd(12,32)=4$，一共访问 8 个 Bank，各有 4 个不同的存储字。偏移 `+3` 只改变 Bank 编号，不改变分组。

</details>

## 八、建立完整的 GPU 访存优化思维

现在可以把最近三节课程连接起来：

**Global Memory（HBM / GDDR）**

第 4 课：Memory Coalescing

减少访存请求覆盖的 Sector

**Shared Memory**

第 3 课：Data Reuse

减少重复的 Global Memory 读取

**Shared Memory Banks**

第 5 课：Bank Conflict

让片上存储能够充分并行访问

**Registers & Compute Units**

尽可能高效地完成计算

这三个优化目标看似相似，实际上解决的是不同层级的问题。

| 优化技术 | 解决的问题 |
|--------|--------|
| Data Reuse | 数据被重复读取 |
| Memory Coalescing | Global Memory 访问过于分散 |
| Bank Conflict Avoidance | Shared Memory 访问资源竞争 |

**GPU 性能优化的本质之一，就是让数据布局与硬件的并行结构相匹配。**

**下一节：[Occupancy、Register Pressure 与 Latency Hiding](06-occupancy-register-pressure.md)。**

CUDA 代码尚未在真实 NVIDIA GPU 上实测，性能数据需要自行运行验证。

参考资料：[CUDA Best Practices Guide：Shared Memory and Memory Banks](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
