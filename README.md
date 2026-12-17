# LLM Runtime 与 MoE 专家并行通信

[MoE 通信实现](moe_ep/) · [本地验证](moe_ep/check.py) · [运行时实验](RUNTIME.md) · [技术报告](docs/technical-report.md) · [原始基准](benchmarks/results.json)

本仓库研究两类推理问题：一类是专家并行中如何分发 Token 并准确恢复输出，另一类是如何减少 GPU 数据搬运、主机同步和串行调度带来的等待。

## MoE 专家并行

[PyTorch 实现](moe_ep/routing.py)将通信分为 Dispatch、局部专家计算和 Combine。优化版从专家计数推导进程之间的收发划分，并在返回时反向复用。两个版本使用相同的 Top-K 输入，可直接对照输出。

| 路径 | Dispatch | Combine | 总调用次数 |
|:--|--:|--:|--:|
| 基线 | 3 | 2 | 5 |
| 计数复用与紧凑重排 | 2 | 1 | 3 |

在 **CPU 双进程 Gloo** 上，两个版本均通过 5 类功能检查，包含重复路由、空专家和被屏蔽的槽位。调用次数减少 40%，尚未测量多卡延迟。[DeepEP 对照脚本](moe_ep/compare_deepep.py)保留为独立验证入口。

```sh
python moe_ep/check.py
```

## 推理运行时优化

以下为 RTX 3070 Ti Laptop GPU 上的独立微基准，与上面的专家并行功能测试分开记录。

| 模块 | 对照场景 | 实测结果 |
|:--|:--|:--|
| [批量 D2D](src/fused_d2d/) | 256 × 16 KiB，统一入口与逐块循环 | 3.9725 → 0.0787 ms |
| [异步 AllGather](src/async_allgather/) | 单卡独立流模拟 32 MB 通信负载 | 3.5484 → 2.4205 ms |
| [异步传输](src/sync_elimination/) | 30 步，每步 4 MiB 元数据 | 60.71 → 26.93 ms |
| [MoE 双流](src/moe_multistream/) | 共享专家与路由专家，8 层 | T=1 为 1.12×，T=16 为 0.99× |
| [推测解码](src/speculative_mtp/) | 图模式下比较串行与重叠 | Batch 32 延迟降 11.11%，Batch 1 延迟增 11.82% |

[五组实验复现指南](RUNTIME.md) · [原有单元测试](tests/)

## 相关项目

[CUDA 高性能算子与基准](https://github.com/jackwubupt-ops/CUDA-) · [SGLang INT8 KV Cache](https://github.com/jackwubupt-ops/int8-kv-cache) · [MIT](LICENSE)
