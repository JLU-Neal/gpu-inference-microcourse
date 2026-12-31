# GPU 与 AI 推理工程微课

面向有软件工程背景、想补 GPU 底层并理解 LLM 推理性能的读者。每课约 10 分钟，包含原理、代码示例、工程场景、实验和自测。这里是公开整理版，交互组件改成了可读的 Markdown 或静态练习。

**怎么学：** 从第 01 课开始；已经熟悉线程和 Warp，可以从[第 03 课](03-gpu-memory-hierarchy.md)和[数据复用练习](03-memory-reuse-stencil.md)接上。没有 NVIDIA GPU 时先做 CPU 练习。性能数据应以自己的设备实测为准。

## 课程目录

| 课次 | 讲义 |
|---|---|
| 01 | [CPU、GPU、NPU 与第一个 CUDA Kernel](01-cpu-gpu-npu.md) |
| 02 | [SIMD、SIMT 与 Warp](02-simd-simt-warp.md) |
| 03 | [GPU 内存层级与 Shared Memory](03-gpu-memory-hierarchy.md) |
| 04 | [合并访存（Memory Coalescing）](04-memory-coalescing.md) |
| 05 | [Shared Memory Bank Conflict](05-shared-memory-bank-conflicts.md) |
| 06 | [Occupancy、Register Pressure 与延迟隐藏](06-occupancy-register-pressure.md) |
| 07 | [Roofline 与 Arithmetic Intensity](07-roofline.md) |
| 08 | [用 Nsight Compute 定位瓶颈](08-nsight-compute.md) |
| 09 | [CUDA Tiling 与 GEMM](09-cuda-tiling-gemm.md) |
| 10 | [Register Tiling 与线程内复用](10-register-tiling.md) |
| 11 | [Tensor Core、MMA 与混合精度](11-tensor-cores-wmma.md) |
| 12 | [Triton 入门与向量加法](12-triton-vector-add.md) |
| 13 | [Triton Reduction 与 Fused Softmax](13-triton-fused-softmax.md) |

## 衔接练习

- [第 03 课：用三点 Stencil 理解数据复用](03-memory-reuse-stencil.md)
- [第 04 课：用 AoS 与 SoA 理解合并访存](04-aos-soa-coalescing-practice.md)
- [第 05 课：用 AoS 与 SoA 理解 Shared Memory Bank Conflict](05-shared-aos-soa-bank-conflicts-practice.md)
- [第 06 课：用指针追踪与 Warp 调度理解 Occupancy](06-warp-stalls-occupancy-practice.md)
- [第 07 课：用 Kernel Fusion 理解 Roofline 与算术强度](07-roofline-fusion-practice.md)
- [第 08 课：用 Nsight 理解 Kernel Launch 与同步开销](08-nsight-profiling-launch-practice.md)
- [第 09 课：非方阵 GEMM 与 Block Tiling](09-non-square-gemm-tiling-practice.md)
- [第 10 课：二维 Register Tiling 与 Outer Product](10-register-tiling-outer-product-practice.md)

## 实验环境

- CUDA C++ 实验：NVIDIA GPU、兼容驱动和 CUDA Toolkit（`nvcc`）。
- Triton 实验：可运行相应 Triton 版本的 GPU 环境；先按讲义检查驱动与 PyTorch。
- 无 GPU：优先运行讲义中的 Python 替代练习。它们用于验证逻辑，不是 GPU 性能测量。
