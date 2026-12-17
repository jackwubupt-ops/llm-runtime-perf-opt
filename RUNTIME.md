# llm-runtime-perf-opt

面向 LLM 推理框架（SGLang / vLLM 架构范式）的**框架侧性能优化工程与基准套件**，聚焦**减少 CUDA Stream 执行气泡、提升 GPU 硬件利用率**，涵盖 5 类核心优化手段的端到端实现、数值等价性验证（16 项 GPU 单元测试）及实测评测：

1. **融合算子消除 `for` 循环频繁 D2D**：消除调度路径中逐槽位 D2D 拷贝的 `O(N)` Python / CUDA Launch 开销（提供 CUDA C++ 128-bit 向量化内核、Triton 内核与 PyTorch 向量化融合实现，附 Quant + FC 融合参考）。
2. **异步 `allgather` + `pin_memory` + `Event` 通信计算隐藏**：利用同流 FIFO 顺序与锁页内存非阻塞 D2H，在不阻塞 CPU 算子下发的前提下实现集合通信、D2H 与独立计算的 Overlap。
3. **消除同步点减少执行气泡**：对比 Pageable 同步 H2D/D2H（及 `.item()` 隐式同步）与预分配 `pin_memory=True` + `non_blocking=True` + 延迟 `Event` 同步流水线。
4. **多 Stream 并行 DeepSeekMoE 共享专家优化**：实现 Shared Expert 与 Routed Experts 双 Stream 并行（含 `wait_stream` / `record_stream` 跨流显存生命周期保护），并系统评测 SM 未打满（Case 3）与资源饱和（Case 2）边界。
5. **推测解码（MTP=1）CUDA Graph + 假设全接受 Overlap**：打破 `Verify → Draft` 串行数据依赖，通过 `q_seq=2` 双分支推测 + 异步锁页 D2H + 事后 O(1) KV Cache 回滚，在保持 **100% 数值等价**的前提下消除 Verify/Process 气泡。

---

## 核心实测结果

测试环境：`NVIDIA GeForce RTX 3070 Ti Laptop GPU`（46 SM / 8 GB）· `PyTorch 2.14.1+cu126` · `CUDA 12.6` · `Python 3.11`。完整原始 JSON 见 [benchmarks/results.json](benchmarks/results.json)，深入分析见 [docs/technical-report.md](docs/technical-report.md)。

| 优化模块 | 测试场景 | 基线耗时 | 优化后耗时 | 收益 / 加速比 | 正确性验证 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **01 · 融合 D2D 拷贝** | 64 × 16KB KV Block 拷贝 | 0.989 ms | **0.051 ms** | **-0.94 ms（19.31×）** | 逐比特一致 (`torch.equal`) |
| **01 · 融合 D2D 拷贝** | 256 × 16KB KV Block 拷贝 | 3.973 ms | **0.079 ms** | **-3.89 ms（50.48×）** | 逐比特一致 (`torch.equal`) |
| **02 · 异步 AllGather Overlap** | EP-8 Heavy (32MB 独立通信流仿真) | 3.548 ms | **2.421 ms** | **-1.13 ms（1.47×）** | 逐元素一致 + 无脏读 |
| **03 · 同步点消除（异步 H2D/D2H）** | 30-step Decode，Meta 1024KB | 41.27 ms | **29.14 ms** | **1.42×（单步 -0.40 ms）** | 30 步结果误差 < 1e-3 |
| **03 · 同步点消除（异步 H2D/D2H）** | 30-step Decode，Meta 4096KB | 60.71 ms | **26.93 ms** | **2.25×（单步 -1.13 ms）** | 30 步结果误差 < 1e-3 |
| **04 · 多 Stream 并行（SM 饱和对照）** | `256×256` 双分支（SM 未打满，Case 3） | 0.384 ms | **0.251 ms** | **1.53×** | 逐比特一致 (`torch.equal`) |
| **04 · 多 Stream DeepSeekMoE** | 8 层 MoE，`T=1` / `T=16` | 1.784 / 11.16 ms | **1.590** / 11.23 ms | **1.12×** / 0.99×（如实报告，见下） | `allclose(1e-3)` |
| **05 · 推测解码 MTP Overlap** | 20-step, `Batch=16` (CUDA Graph) | 97.83 ms | **88.28 ms** | **-9.76%（1.108×）** | Accept/Reject/混合 100% 等价 |
| **05 · 推测解码 MTP Overlap** | 20-step, `Batch=32` (CUDA Graph) | 110.83 ms | **98.51 ms** | **-11.11%（1.125×）** | Accept/Reject/混合 100% 等价 |

> 注：模块 5 中开启 **CUDA Graph** 本身将 20 步解码从 Eager 模式的 `603–641 ms` 压缩至 `75–111 ms`（**5.4×–8.5×**）；在此基础上再叠加假设全接受 Overlap，在 `Batch=4 / 16 / 32` 上进一步降低 **7.65% / 9.76% / 11.11%** 端到端延迟；而在 `Batch=1` 极小批次下如实观测到 **-11.82% 退化**（Draft 极短，无法覆盖 `q_seq=2` 与跨流 Event 开销）。

---

## 各模块原理与实测图表

### 01 · 融合算子消除 `for` 循环频繁 D2D

针对调度器中 `for` 循环逐条执行 `dst[d].copy_(src[s])` 带来的大量小 Kernel Launch 开销，将 `O(N)` 次下发收敛为单次融合拷贝：
- [src/fused_d2d/csrc/fused_d2d_copy.cu](src/fused_d2d/csrc/fused_d2d_copy.cu)：CUDA C++ 128-bit (`float4`) 向量化单 Kernel 批量非连续 D2D 拷贝（含 `bindings.cpp` 与 `setup.py`）
- [src/fused_d2d/triton_kernel.py](src/fused_d2d/triton_kernel.py)：Triton 2D Grid 单 Kernel 实现
- [src/fused_d2d/fused_ops.py](src/fused_d2d/fused_ops.py)：自动按 `CUDA 扩展 → Triton → PyTorch 向量化` 分派；另附 `csrc/fused_quant_linear.cu`（per-token 动态 INT8 量化融合参考）

![Fused D2D Benchmark](assets/01_fused_d2d.svg)

---

### 02 · 异步 AllGather + `pin_memory` + `Event` 通信计算隐藏

在独立通信流上依次下发 `allgather(async_op=True)` → `pinned_cpu.copy_(gpu_tensor, non_blocking=True)` → `event.record()`，利用同流 FIFO 保证 D2H 严格等待 `allgather` 完成而不阻塞 CPU；在等待期间并发执行无关的 GPU 算子与 CPU 调度逻辑，直到真正消费 Host 端数据前再调用 `event.synchronize()`。

```mermaid
sequenceDiagram
    participant CPU as Host CPU
    participant Comm as comm_stream
    participant Comp as compute_stream
    CPU->>Comm: 1. allgather(async_op=True)
    CPU->>Comm: 2. pinned_cpu.copy_(global_tokens, non_blocking=True)
    CPU->>Comm: 3. event.record(comm_stream)
    Note over CPU,Comp: CPU 不阻塞，立即下发独立计算（与 AllGather + D2H 重叠）
    CPU->>Comp: 4. 独立 GPU 算子 + CPU 调度逻辑
    CPU->>Comm: 5. event.synchronize()（仅在读取前同步）
    Comm-->>CPU: global_num_tokens_cpu 数据就绪
```

- [src/async_allgather/overlap_comm.py](src/async_allgather/overlap_comm.py)：同步基线与异步 Overlap 实现
- [src/async_allgather/dist_simulator.py](src/async_allgather/dist_simulator.py)：生产多卡 `torch.distributed` (NCCL) 封装 + 单卡独立流环形 DMA 仿真器

![Async AllGather Benchmark](assets/02_async_allgather.svg)

---

### 03 · 消除同步点：`pin_memory` + `non_blocking` 异步 H2D/D2H

普通 Pageable 内存无法被 GPU DMA 引擎直接访问，即使调用 `non_blocking=True` 也会在驱动层退化为同步暂存拷贝；配合循环内的 `.item()` / 同步 `.cpu()`，每一步都会强制清空 GPU 流水线。通过预分配 `pin_memory=True` 锁页缓冲 + `non_blocking=True` + 延迟 `Event` 同步，CPU 可连续超前下发全部解码步骤，显著消除流气泡。

- [src/sync_elimination/async_transfer.py](src/sync_elimination/async_transfer.py)：同步基线 vs 持久化 `AsyncPinnedPipeline`

![Sync Elimination Benchmark](assets/03_sync_elimination.svg)

---

### 04 · 多 Stream 并行 DeepSeekMoE 共享专家优化

DeepSeekMoE 中 Shared Expert 与 Routed Experts 输入相同、无数据依赖，可通过双 Stream 并发执行并在残差相加前用 `default_stream.wait_stream(shared_stream)` 做 GPU 侧流同步（零 Host 阻塞），同时对跨流张量做好入口 `wait_stream` 与 `record_stream` 显存生命周期保护。

```mermaid
flowchart LR
    X["Input Hidden States"] --> S1["Stream 1: Shared Experts"]
    X --> S0["Default Stream: Router + Top-K Routed Experts"]
    S1 --> J["GPU wait_stream (零 Host 同步)"]
    S0 --> J
    J --> ADD["Add: routed_out + shared_out"]
```

**硬件资源隔离与边界实测（对应三类硬件执行模型）：**
- **Case 3（SM 未打满）**：`256×256` 双分支实测 **1.53×**，8 层 DeepSeekMoE `T=1` 实测 **1.12×**。
- **Case 2（SM / HBM 带宽打满）**：随着矩阵规模增大至 `2048×2048`（1.05×）或 8 层 MoE 增至 `T=4~32`（0.99×~1.00×），显存带宽与 SM 饱和后多 Stream 退化为串行。
- **Case 1（异构计算单元隔离）**：在国产 AI 芯片（SIMD 默认打满）场景下，需将两分支分别映射到独立计算单元（如 Vector Core vs Cube/Tensor Core）并以 Stream 隔离，才能避免资源抢占并获得稳定并行收益。

- [src/moe_multistream/deepseek_moe.py](src/moe_multistream/deepseek_moe.py)

![Multi-Stream MoE Benchmark](assets/04_moe_multistream.svg)

---

### 05 · 推测解码（MTP=1）假设全接受实现 D2H 与 Draft Overlap

原始串行流程必须在 `Verify` 完成同步 D2H 并在 CPU 判定 `T5 == T5'` 后才能准备并执行 `Draft`。本模块实现了 **CUDA Graph + 乐观全接受 Overlap 引擎**：
- Target Forward 输出 `(T5, T6')` 后，在 `transfer_stream` 发起异步锁页 D2H，同时 CPU 不阻塞，直接以 **`q_seq=2`** 输入 `[T5, T6']` 触发 `draft_graph.replay()`；
- 利用 Causal Attention 掩码，位置 0 (`T5`) 严格只看到 `..T5` 输出 **`T6''`**（对应 Reject 路径），位置 1 (`T6'`) 看到 `..T5, T6'` 输出 **`T7'`**（对应 Accept 路径）；
- CPU 在 GPU 执行 Draft 期间并发完成 `verify_d2h_event.synchronize()` 与 `process_result`：若 Accept 则保留 `T7'`；若 Reject 则选用 `T6''`，并以 O(1) 指针回退丢弃 Target KV 中无效的 `T5'` 以及 **Draft KV 中无效的 `T6'`**。

```mermaid
flowchart TB
    subgraph Serial["原始串行模式（Verify 同步 D2H 阻断 GPU）"]
        A1["Target Forward (q=2)"] --> A2["Verify 同步 D2H + CPU Process (GPU 气泡)"] --> A3["Draft Forward (q=1/2)"] --> A4["Next Target"]
    end
    subgraph Overlap["假设全接受 Overlap 模式（D2H + CPU 与 Draft 并行）"]
        B1["Target Forward (q=2)"] --> B2["Draft Forward (q=2: T6'' & T7')"]
        B1 -.->|"异步 Pinned D2H"| B3["CPU Verify & Process Result (并行)"]
        B2 --> B4["按校验结果选择 Token / 回滚 1 槽 Draft KV"]
        B3 --> B4
        B4 --> B5["Next Target"]
    end
```

| Batch Size | Accept Rate | Eager Serial (20 steps) | CUDA Graph Serial | **CUDA Graph + Overlap** | CG 加速比 | Overlap 延迟变化 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 25.0% | 641.45 ms | 75.58 ms | 84.51 ms | 8.49× | +11.82%（小 Batch 边界，如实报告） |
| 4 | 35.0% | 607.11 ms | 87.35 ms | **80.66 ms** | 6.95× | **-7.65%（1.083×）** |
| 16 | 30.0% | 623.92 ms | 97.83 ms | **88.28 ms** | 6.38× | **-9.76%（1.108×）** |
| 32 | 26.9% | 603.01 ms | 110.83 ms | **98.51 ms** | 5.44× | **-11.11%（1.125×）** |

![Speculative MTP Overlap Benchmark](assets/05_mtp_overlap.svg)

---

## 目录结构

```text
llm-runtime-perf-opt/
├── src/
│   ├── fused_d2d/           # 模块 1：融合 D2D 拷贝（CUDA C++ / Triton / PyTorch）+ Quant-FC 参考
│   ├── async_allgather/     # 模块 2：异步 AllGather + pin_memory + Event（NCCL & 单卡流仿真）
│   ├── sync_elimination/    # 模块 3：pin_memory + non_blocking 异步 H2D/D2H 流水线
│   ├── moe_multistream/     # 模块 4：DeepSeekMoE 双 Stream 并行 + SM 饱和度对照
│   ├── speculative_mtp/     # 模块 5：MTP=1 推测解码（StaticKVCache + CUDA Graph + Overlap 引擎）
│   └── utils/               # CUDA Event / Wall-Clock 精确计时工具
├── benchmarks/              # 5 个独立基准脚本 + run_all.py 一键评测 + SVG 图表生成
├── tests/                   # 16 项 GPU 数值等价性单元测试（含 Accept/Reject/混合/CUDA Graph）
├── docs/technical-report.md # 完整技术报告（原理剖析、并发防坑要点、边界退化分析）
└── assets/                  # 自动生成的 5 张实测对比 SVG 图表
```

---

## 快速复现

```bash
pip install -r requirements.txt

# 1. 运行全部 16 项 GPU 正确性与数值等价性测试
pytest -v

# 2. 一键运行 5 大模块基准测试，输出 benchmarks/results.json 并重新生成 assets/*.svg
python -m benchmarks.run_all

# （可选，Linux + nvcc 环境）编译 CUDA C++ 128-bit 向量化融合 D2D 扩展
python setup.py build_ext --inplace
```

---

## License

MIT
