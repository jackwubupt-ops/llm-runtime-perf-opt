# CUDA 高性能算子开发与优化

**12 个前向算子 · 78 组性能配置 · 3 轮独立运行**  
RTX 3070 Ti Laptop GPU (8 GB, SM 8.6) · PyTorch 2.14.1+cu126 · CUDA C++ / NVRTC

[CUDA 源码](kernels.cu) · [基准与数值检查](bench.py) · [完整结果](reference/summary.csv) · [原始数据](reference/) · [离线校验](verify_reference.py)

## 结果概览

在 4096 × 4096 的 FP32 输入上，RMSNorm 有效带宽为 **352.27 GB/s**，相对 PyTorch 加速 **1.48×**。将残差加法与归一化合并后，相对分步表达式加速 **1.99×**。3072 阶稠密 GEMM 采用 FP16 输入与 FP32 累加、输出，达到 **27.22 TFLOP/s**。

| 算子 | 内核 | PyTorch (μs) | CUDA (μs) | 加速比 | 有效吞吐 |
|:--|:--|--:|--:|--:|--:|
| Reduce Sum | `sum_row` | 184.58 | 184.45 | 1.001× | 363.93 GB/s |
| Reduce Max | `max_row` | 183.92 | 183.80 | 1.001× | 365.22 GB/s |
| GEMV | `gemv` | 185.22 | 184.06 | 1.006× | 364.77 GB/s |
| RMSNorm | `rms4` | 564.22 | 381.06 | 1.481× | 352.27 GB/s |
| LayerNorm | `layer4` | 563.19 | 382.85 | 1.471× | 350.66 GB/s |
| Softmax | `softmax4` | 377.83 | 379.39 | 0.996× | 353.77 GB/s |
| GELU | `gelu` | 380.29 | 378.24 | 1.005× | 354.85 GB/s |
| SiLU | `silu` | 381.06 | 377.82 | 1.009× | 355.24 GB/s |
| Residual Add + RMSNorm | `add_rms4` | 1123.84 | 565.12 | 1.989× | 356.28 GB/s |
| Bias + GELU | `bias_gelu` | 754.56 | 376.42 | 2.005× | 356.61 GB/s |
| SiLU × Mul | `silu_mul` | 942.21 | 554.86 | 1.698× | 362.84 GB/s |
| FC / GEMM | `tc4` | 2258.43 | 2129.92 | 1.060× | 27.22 TFLOP/s |

前 11 行使用 4096 × 4096 FP32 输入。最后一行采用 3072 阶方阵。加速比按 PyTorch 中位耗时除以 CUDA 中位耗时计算。两边均使用 CUDA Graph。融合基线为 PyTorch 分步表达式，未启用 torch.compile。拷贝参照和同一算子的不同优化版本不重复计数。

## 从耗时定位优化收益

**RMSNorm** 每线程处理一行的基线耗时 2406.53 μs。改为每个线程块处理一行，通过 warp shuffle 和共享内存归约，降至 523.01 μs。宽度为 4096 时，256 个线程各缓存 16 个元素，用 `float4` 读写，避免计算缩放系数后再次读取输入，最终耗时 381.06 μs。向量化和缓存同时引入，数据反映二者的组合收益。

**矩阵乘法** 在 2048 阶纯 FP32 测试中，朴素版、共享内存分块版、寄存器分块版依次为 19.88、15.16、2.24 ms，PyTorch 为 2.06 ms。混合精度路径另用相同输入布局和精度对照，`tc4` 的四个 warp 负责一个 128 × 128 输出块，通过 `cp.async` 双缓冲与 `ldmatrix`、`mma.sync` 配合。

| 方阵阶数 | tc4 (TFLOP/s) | 估算峰值占比 | 相对 PyTorch |
|---:|---:|---:|---:|
| 2048 | 25.971 | 67.444% | 0.983× |
| 3072 | 27.223 | 70.694% | 1.060× |
| 4096 | 27.219 | 70.685% | 1.022× |
| 4608 | 26.948 | 69.982% | 1.014× |

2048 阶下 PyTorch 更快。4096 阶下，双缓冲、重排线程块、重排加三级流水的耗时分别为 5.049、5.109 和 5.102 ms。增加流水级数没有带来稳定收益。

## 复现实验

在仓库根目录运行以下命令。第一步只需 Python 3.11，可在没有 GPU 的机器上校验源码哈希，并从三份原始 JSON 重新生成 CSV 与发布版逐字节比较。

```sh
cd cuda-kernels
python verify_reference.py
```

在 Windows 与 SM 8.6 设备上，使用带 CUDA 12.6 的 PyTorch 环境，执行以下 PowerShell 命令重新测量。建议保持供电和电源模式稳定，关闭其他 GPU 负载。

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
foreach ($s in 7104,7105,7106) {
  python -u bench.py $s
  if ($LASTEXITCODE -ne 0) { throw "benchmark failed" }
}
python summarize.py
```

测试环境使用 Python 3.11、PyTorch 2.14.1+cu126 与 NVIDIA 616.56。jit.py 用 ctypes 调用 PyTorch 自带 NVRTC 和系统 CUDA 驱动，在当前 GPU 编译 CUBIN，无需本地 nvcc、MSVC 或额外依赖。要求设备 0、Windows CUDA wheel 自带 `nvrtc64_*_0.dll`。三份 JSON 与 summary.csv 输出到当前目录，同名复跑结果会被替换。支持先只执行第一轮，成功标记为 PASS 113 78。汇总需要三个种子、相同 GPU 规格与代码哈希。源码哈希包含换行符，仓库通过 `.gitattributes` 保留实验时的字节序列。

## 如何读代码

1. jit.py 负责检查 NVRTC 编译日志，调用 cuModuleLoadData、cuLaunchKernel。bench.py 的 cases 定义参考表达式与逻辑流量，bind 决定网格，validated 负责逐元素检查，measure 计时。
2. kernels.cu 的 row 实现行归约、GEMV、RMSNorm、带仿射 LayerNorm、Softmax 与残差归一化。每块 256 线程，warp 用 XOR shuffle，8 个 warp 的结果经共享内存再次归约。rms_serial 为每线程一行。后缀 4 表示仅用于连续、16 字节对齐、行宽 4096 的 float4 缓存版，每线程存 16 个值。LayerNorm 按均值和中心化平方差计算，epsilon 为 1e-5。Softmax 减行最大值，使用 __expf。add_rms 只输出归一化结果。
3. MAP 实现 GELU（erf）、SiLU、Bias+GELU、SiLU×Mul。copy_fp32 只做带宽参照。归约、矩阵向量乘均按行。所有 FP32 路径使用连续行主序，正尺寸，32 位索引。没有定义 NaN/Inf、空维、任意 stride 或反向传播。这里是固定实验调度器，不能直接传入任意张量指针。
4. 无偏置 FC 计一个算子。FP32 用 X @ W，mm0 每线程一个输出，mm16 共享内存分块，mm128 每线程 8×8，要求方阵边长为 128 的倍数。Tensor Core 用 X @ W.T（权重预存为 [N,K]），输入 FP16、累加输出 FP32，使用 cp.async / ldmatrix / mma.sync.m16n8k16。tc4 每块 4 个 warp，128×128 输出，双缓冲。tc4s 重排相邻 4×4 个 CTA 的映射，tc4p 进一步用三级流水。三者共同测试范围为正方形、边长 512 的倍数。两个精度各自与同布局、同数据类型的 PyTorch 比较。


## 数据和局限

- 每个配置 4 次热身，CUDA Graph 捕获后预跑，另丢弃前 2 组。每组每个版本各回放一次，顺序随机，CUDA Event 计时除以图内次数（常规 8，FP32 FC 3，Tensor Core 2）。每轮 15 个样本先取中位数，再取三轮中位数。torch 为图内原生算子或表达式，融合对照没有 torch.compile。包含图回放开销，不含编译、输入生成及 CPU 调度的端到端时间。
- reference/measurements_*.json 保存硬件、种子、代码 SHA256、容差、最大绝对误差和全部微秒样本。GPU 字符串字段依次是设备、驱动、最大 SM 与显存频率、当前 SM 与显存频率（MHz）、温度、功率、功率上限。samples 为各批测试后的快照，并非持续采样。sm_khz 为驱动报告的时钟属性，峰值估算统一用 nvidia-smi 所报的最大 SM 频率 1635 MHz。
- 三轮各 113 个输出张量检查，含变体、拷贝和不同形状。torch.testing.assert_close 的 rtol=1e-4，正常输入 atol 为 5e-5，求和、FP32 FC、GEMV 为 2e-3，Tensor Core 为 6e-3，极值放大组的 atol 乘 25。Tensor Core 另采样 16×16 个输出对 FP64 验证。浮点归约顺序和快速指数函数可能造成差异。未运行硬件计数器或内存检查器。
- summary.csv 的 us 是三轮中位数，speedup 为 torch_us/us，value 和 pct 按 metric 区分。带宽按逻辑最少字节计，权重仅计一次，中间张量不计。带宽分母 2 × 6001 MHz × 256/8 = 384.064 GB/s。计算量近似 2MNK，FP32 峰值 46 × 128 × 2 × 1.635 GHz，稠密 FP16 输入 FP32 累加按 GA10x 每 SM 每周期 512 FLOPs。非稀疏，不用 FP16 累加峰值。结果为有效吞吐与估算峰值之比，不代表 NCU 实测 DRAM 或 SM busy。
- NVIDIA GA102 白皮书表 2、表 6，见 https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf 。计时及有效带宽定义见 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#bandwidth 。

