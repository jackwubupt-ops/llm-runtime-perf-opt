# CUDA 算子与 LLM 推理性能优化

[12 项 CUDA 算子](cuda-kernels/) · [内核源码](cuda-kernels/kernels.cu) · [实测数据](cuda-kernels/reference/summary.csv) · [运行时优化实验](RUNTIME.md)

在 RTX 3070 Ti Laptop GPU 上对比归约、归一化、激活函数、矩阵乘法与算子融合。每轮记录 78 组性能配置和 113 组数值检查，共运行三轮。原始计时和校验脚本随源码提供。

## CUDA C++ 算子

| 实验 | 优化方法 | 结果 |
|:--|:--|:--|
| RMSNorm · FP32 | Warp Shuffle、共享内存归约、向量化加载与行内缓存 | 4096 × 4096 下 **352.27 GB/s**，相对 PyTorch **1.48×** |
| Residual Add + RMSNorm | 合并残差相加与归一化，省去中间张量 | 4096 × 4096 下 **1123.84 → 565.12 μs** |
| Bias + GELU | 一次读取完成偏置与激活 | 4096 × 4096 下相对分步表达式 **2.005×** |
| Tensor Core GEMM | 分块矩阵乘、异步拷贝、双缓冲 | 3072 阶 FP16 输入、FP32 累加，**27.22 TFLOP/s** |

RMSNorm 有效带宽相当于理论显存带宽的 **91.72%**，3072 阶 GEMM 吞吐相当于同精度稠密峰值的 **70.69%**。两项均按计时和硬件规格估算。2048 阶 GEMM 和 4096 列 Softmax 在对应测试中略慢于 PyTorch。

[查看全部 12 项结果、优化过程与测量口径](cuda-kernels/README.md)

### 复核发布数据

```sh
cd cuda-kernels
python verify_reference.py
```

离线复核只依赖 Python 标准库。重新运行 GPU 实验请参阅[环境与复现步骤](cuda-kernels/README.md#复现实验)。

## 推理运行时实验

[运行时技术说明](RUNTIME.md)保留了批量 D2D 拷贝、异步通信、同步消除、MoE 多流与推测解码五组实验。这组数据单独记录在 [benchmarks/results.json](benchmarks/results.json)，与上面的单算子微基准分别统计。

[技术报告](docs/technical-report.md) · [运行时源码](src/) · [测试](tests/) · [MIT License](LICENSE)
