"""Benchmark 04: Multi-stream parallel DeepSeekMoE & SM saturation study (Case 3 vs Case 2)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import torch

from src.moe_multistream import (
    DeepSeekMoEBlock,
    DeepSeekMoEConfig,
    HeterogeneousParallelDemo,
)
from src.utils import benchmark_cuda_fn


def _capture_graph(fn) -> torch.cuda.CUDAGraph:
    s = torch.cuda.Stream(device="cuda")
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def run_benchmark() -> Dict[str, Any]:
    torch.manual_seed(42)

    # Part A: Controlled SM-utilization sweep (Case 3 SM under-utilized -> Case 2 SM saturated)
    sm_sweep: List[Dict[str, Any]] = []
    for size, iters, regime in [
        (256, 30, "SM未打满 (Case 3)"),
        (512, 20, "SM部分并行 (Case 3)"),
        (1024, 12, "SM趋近饱和"),
        (2048, 6, "SM打满 (Case 2)"),
    ]:
        demo = HeterogeneousParallelDemo(size=size, num_iters=iters)
        gs = _capture_graph(demo.run_serial)
        gm = _capture_graph(demo.run_multistream)
        base = benchmark_cuda_fn(gs.replay, f"sm_serial_{size}", warmup=15, iters=80)
        opt = benchmark_cuda_fn(gm.replay, f"sm_multi_{size}", warmup=15, iters=80)
        sm_sweep.append(
            {
                "matrix_size": f"{size}x{size}",
                "regime": regime,
                "serial_ms": base.median_ms,
                "multistream_ms": opt.median_ms,
                "saved_ms": round(base.median_ms - opt.median_ms, 4),
                "speedup": round(base.median_ms / max(opt.median_ms, 1e-6), 2),
            }
        )

    # Part B: DeepSeekMoEBlock (8 stacked layers in CUDA Graph) across decode batch sizes
    cfg = DeepSeekMoEConfig(
        hidden_size=1024,
        shared_intermediate_size=2048,
        routed_intermediate_size=256,
        num_routed_experts=16,
        top_k=4,
    )
    block = DeepSeekMoEBlock(cfg)
    moe_rows: List[Dict[str, Any]] = []
    for num_tokens in [1, 4, 8, 16, 32]:
        x = torch.randn(num_tokens, cfg.hidden_size, dtype=cfg.dtype, device="cuda")

        def run_s(inp=x):
            h = inp
            for _ in range(8):
                h = block.forward_serial(h)
            return h

        def run_m(inp=x):
            h = inp
            for _ in range(8):
                h = block.forward_multistream(h)
            return h

        gs = _capture_graph(run_s)
        gm = _capture_graph(run_m)
        base = benchmark_cuda_fn(gs.replay, f"moe_serial_T{num_tokens}", warmup=15, iters=60)
        opt = benchmark_cuda_fn(gm.replay, f"moe_multi_T{num_tokens}", warmup=15, iters=60)
        moe_rows.append(
            {
                "num_tokens": num_tokens,
                "layers": 8,
                "serial_ms": base.median_ms,
                "multistream_ms": opt.median_ms,
                "saved_ms": round(base.median_ms - opt.median_ms, 4),
                "speedup": round(base.median_ms / max(opt.median_ms, 1e-6), 2),
            }
        )

    return {
        "module": "04_moe_multistream",
        "sm_saturation_sweep": sm_sweep,
        "moe_results": moe_rows,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, ensure_ascii=False))
