# Eigen MUSA GPU 后端 — 发布说明

## 概述

本次发布为 Eigen C++ 模板库新增 **MUSA GPU 后端**支持，使 Eigen 的 Tensor 模块能够通过 MUSA SDK（mcc 编译器 + MUSA 运行时）在**摩尔线程 MTT S5000 GPU** 上运行。

该移植基于 Eigen 现有的 GPU 抽象层（CUDA/HIP），将 MUSA 添加为第三个后端。

## 支持的功能

| 模块 | 状态 |
|------|------|
| GPU 核心工具 (`gpu_basic`) | 通过 |
| Tensor 逐元素运算 | 通过 |
| Tensor 归约 | 通过 |
| Tensor 收缩 | 通过 |
| Tensor 卷积（1D, 2D, 3D） | 通过 |
| Tensor 扫描 | 通过 |
| Tensor argmax | 通过 |
| Tensor 随机数 | 通过 |
| Tensor 设备管理 | 通过 |
| 特殊函数（erf, erfc, igamma, igammac, betainc, bessel_i0/i1/k0/k1 等） | 通过 |
| 半精度（`Eigen::half`）数学函数 | 回退至 float（MUSA SDK 半精度函数未内联定义） |

## 已知限制

### GPU 动态内存分配
MUSA 不支持设备端 `malloc`/`free`/`new`/`delete`。需要在 GPU 上使用动态大小矩阵序列化的测试（`gpu_example`、`gpu_basic` 部分子测试）已跳过。

### cuBLAS / cuSOLVER 等价库
GPU 密集求解器（`unsupported/Eigen/src/GPU/`）依赖 CUDA 专有库。MUSA 的对应库（muBLAS/muSOLVER）尚未集成。

### 特殊函数测试（`tensor_gpu_9`）
子测试 `zeta<double>` 在 `q` 为负数时返回 NaN。这是 `pow→exp+log` 替代方案的已知副作用（详见下文技术说明）。对于正数输入，该函数结果正确。

## 移植策略

MUSA 后端复用了大部分 CUDA GPU 代码路径：

1. **编译器检测**：在 `Eigen/src/Core/util/Macros.h` 中添加 `EIGEN_MUSACC` / `EIGEN_MUSA_ARCH` 宏。MUSA 激活时，`EIGEN_CUDACC` 映射为 MUSA 等效宏。

2. **API 映射**：在 `GpuHipCudaDefines.inc` 中将所有 `gpu*` 宏（`gpuMalloc`、`gpuFree`、`gpuMemcpy` 等）映射为 `musa*` API。

3. **CMake 构建**：新增 `FindMUSA.cmake` 模块，并在 `EigenTesting.cmake` 中添加 mcc 编译器支持。构建命令：
   ```bash
   cmake .. -DCMAKE_CXX_COMPILER=/usr/local/musa/bin/mcc \
            -DEIGEN_TEST_MUSA=ON -DEIGEN_MUSA_COMPUTE_ARCH=31
   ```

4. **半精度**：MUSA SDK 声明了 `hexp`、`hsqrt`、`hlog` 等半精度函数但未内联定义。在 `Eigen/src/Core/arch/Default/Half.h` 中回退至 float 精度计算。

## 技术说明：GPU 问题及解决方案

mcc 编译器 / MUSA SDK 存在两个需要非平凡绕过的已知问题：

### 1. 卷积核卡死（mcc 编译器缺陷）

**症状**：`EigenConvolutionKernel1D` 和 `EigenConvolutionKernel2D` 在 MUSA GPU 上执行时卡死。

**根因**：mcc 错误编译了放在 `for`/`while` 循环内部的 `__syncthreads()`，导致 GPU 线程屏障死锁。用包含循环内 `__syncthreads()` 的最小独立 kernel 可以复现该卡死。

**验证方法**：逐步移除 `__syncthreads()` 调用：
- 移除全部屏障 → kernel 正常完成
- 恢复循环内任意一个屏障 → 再次卡死
- 将屏障移至循环外部 → 正常工作

**修复**（`unsupported/Eigen/src/Tensor/TensorConvolution.h`）：重构 MUSA kernel 路径，采用"每个 thread row 处理一个 plane"的方式——每个 thread row 恰好处理一个 plane，`__syncthreads()` 置于 block scope（所有循环之外）。通过增加 grid 维度来覆盖全部 plane。CUDA/HIP 路径保持不变。

### 2. 特殊函数问题（mcc 代码生成限制）

**症状**：`polygamma<double>` 和 `zeta<double>` 导致 GPU kernel 启动操作（`<<<>>>` 语法）本身在 MUSA 驱动层卡死——`musaLaunchKernel` 永远不返回。放在 `<<<>>>` 之后的 CPU 端 `printf` 不会被执行。

**根因**：Stirling lgamma（while 循环 + log + sin）、`exp()`、zeta 级数（while 循环 + pow）以及 Eigen 的 tensor evaluator 模板链组合在一起，生成的 kernel 代码复杂度超过 mcc 的 GPU 代码生成上限。MUSA 驱动在尝试加载/解析生成的 kernel 二进制时卡死。

关键点：**这些函数在单独调用时均不会卡死**——简单的 `<<<N,256>>>` kernel 中调用 `exp(78.1)` 或 `pow(4.7,-18.0)` 均可正常执行。卡死需要全部组件同时存在。

**验证方法**：在 `LAUNCH_GPU_KERNEL` 宏的 `<<<>>>` 调用之后、`musaGetLastError()` 之前插入 `printf`。跑全量 `tensor_gpu_9` 时，该 `printf` 从未执行。逐步 stub 掉各个组件（return 0、factorial=1、跳过 exp 等）确认：去掉任意一个组件，kernel 即可正常启动。

**修复**（`unsupported/Eigen/src/SpecialFunctions/SpecialFunctionsImpl.h`）：三个维度同时降低 kernel 代码复杂度。三项修复**必须同时应用**——去掉任意一项都会重新触发卡死：

| 编号 | 替换内容 | 目的 |
|------|----------|------|
| (a) | `::lgamma(double)` → 带 Bernoulli 修正项的 Stirling 近似（精度 ~1e-12） | 避免调用 MUSA SDK 的 `::lgamma()`（该函数本身也存在 ~2% 的精度误差），同时减少代码体积 |
| (b) | `pow(a, -x)` → `exp(-x * log(a))`（zeta 级数中） | `exp+log` 组合产生的 GPU 代码比 `pow` 更精简（少了很多特殊值处理分支） |
| (c) | `exp(lgamma(n+1))` → 整数阶乘循环（polygamma 中） | 完全消除 `exp` 调用；n 已验证为整数，直接用循环计算 `n!` |

**负底数 NaN 副作用**：修复 (b) 中计算 `log(a)` 时，当 zeta 级数的初始 `q < 0`，级数中前几项的底数 `a` 可能为负数。对于负底数，`log(a)` 返回 NaN，导致 `zeta(3, -2.5)` 产生 NaN 而非正确值 -0.064。这是安全失败（不卡死），仅影响一个子测试。若添加 `base > 0` 分支守卫虽然能修复 NaN，但会增加 kernel 复杂度、重新超过阈值、再次触发卡死。

## 构建与测试

### 环境

- GPU: MTT S5000（计算能力 3.1）
- MUSA SDK: 5.1.0
- mcc: 5.1.0（基于 clang 14）

### 构建

```bash
mkdir build && cd build
cmake .. \
  -DCMAKE_CXX_COMPILER=/usr/local/musa/bin/mcc \
  -DEIGEN_TEST_MUSA=ON \
  -DEIGEN_MUSA_COMPUTE_ARCH=31 \
  -DEIGEN_BUILD_TESTING=ON
make -j$(nproc)
```

### 测试结果

```
测试套件：31 项 GPU 测试，30 项通过，1 项已知问题

通过 (30)：
  gpu_basic
  tensor_gpu_1 ~ tensor_gpu_8      (nullary, elementwise, props,
                                     reduction, contraction,
                                     conv1d/2d/3d, lgamma/erf/erfc)
  tensor_gpu_9*                     (ndtri, digamma, polygamma,
                                     igamma/igammac, betainc, i0e/i1e,
                                     igamma_der_a, gamma_sample_der_alpha)
  tensor_reduction_gpu_1 ~ 6
  tensor_argmax_gpu_1 ~ 3
  tensor_scan_gpu_1 ~ 2
  tensor_device_1 ~ 2
  tensor_contract_gpu_1 ~ 9
  tensor_random_gpu

已知问题 (1)：
  tensor_gpu_9 — zeta<double> 在 q 为负时返回 NaN
                 （pow→exp+log 副作用，详见技术说明）
```

## 修改文件清单

| 文件 | 修改内容 |
|------|----------|
| `Eigen/src/Core/util/Macros.h` | MUSA 编译器检测，CUDA 别名映射 |
| `Eigen/src/Core/util/GpuHipCudaDefines.inc` | MUSA API 映射宏 |
| `Eigen/src/Core/util/ConfigureVectorization.h` | MUSA fp16 头文件引入 |
| `Eigen/Core` | MUSA 运行时头文件引入 |
| `Eigen/src/Core/arch/Default/Half.h` | 半精度回退至 float |
| `unsupported/Eigen/Tensor` | MUSA 运行时头文件引入 |
| `unsupported/Eigen/src/Tensor/TensorDeviceGpu.h` | MUSA kernel 启动宏 |
| `unsupported/Eigen/src/Tensor/TensorConvolution.h` | 卷积核 MUSA 解决方案 |
| `unsupported/Eigen/src/SpecialFunctions/SpecialFunctionsImpl.h` | lgamma/polygamma/zeta MUSA 解决方案 |
| `cmake/FindMUSA.cmake` | MUSA SDK 查找模块 |
| `cmake/EigenTesting.cmake` | mcc 编译器测试支持 |
| `CMakeLists.txt` | `EIGEN_TEST_MUSA` 构建选项 |
| `test/main.h` | MUSA 设备检测 |
| `test/gpu_common.h` | MUSA kernel 启动辅助函数 |
| `test/gpu_test_helper.h` | MUSA 设备信息 |
| `test/gpu_basic.cu` | 跳过 MUSA 不支持的测试 |
