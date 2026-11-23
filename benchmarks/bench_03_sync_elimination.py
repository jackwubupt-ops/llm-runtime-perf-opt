"""Benchmark 03: Sync-point elimination via pin_memory + non_blocking H2D/D2H."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import torch
from torch.profiler import ProfilerActivity, profile

from src.sync_elimination import (
    AsyncPinnedPipeline,
    DecodeStepWorkload,
    TransferPipelineConfig,
    run_async_pinned_pipeline,
    run_sync_transfer_pipeline,
)
from src.utils import benchmark_cuda_fn


def _measure_gpu_busy_ratio(fn) -> float:
    """Measure GPU kernel active ratio (GPU time / wall time) via torch.profiler."""
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    wall_us = (t1 - t0) * 1e6
    cuda_kernel_us = sum(
        evt.device_time_total
        for evt in prof.key_averages()
        if evt.device_time_total > 0 and "Memcpy" not in evt.key
    )
    return round(min(100.0, (cuda_kernel_us / max(wall_us, 1.0)) * 100.0), 1)


def run_benchmark() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for meta_kb, meta_len in [(256, 65536), (1024, 262144), (4096, 1048576)]:
        cfg = TransferPipelineConfig(
            num_steps=30,
            batch_size=64,
            hidden_dim=2048,
            meta_len=meta_len,
            compute_layers=6,
        )
        workload = DecodeStepWorkload(cfg)
        runner = AsyncPinnedPipeline(cfg, workload.device)

        base = benchmark_cuda_fn(
            lambda: run_sync_transfer_pipeline(workload),
            name=f"sync_{meta_kb}KB",
            warmup=5,
            iters=20,
            use_wall_clock=True,
        )
        opt = benchmark_cuda_fn(
            lambda: run_async_pinned_pipeline(workload, pipeline=runner),
            name=f"async_{meta_kb}KB",
            warmup=5,
            iters=20,
            use_wall_clock=True,
        )

        # Warmup before profiling GPU utilization
        run_sync_transfer_pipeline(workload)
        run_async_pinned_pipeline(workload, pipeline=runner)
        base_gpu_pct = _measure_gpu_busy_ratio(lambda: run_sync_transfer_pipeline(workload))
        opt_gpu_pct = _measure_gpu_busy_ratio(
            lambda: run_async_pinned_pipeline(workload, pipeline=runner)
        )

        rows.append(
            {
                "meta_kb": meta_kb,
                "num_steps": cfg.num_steps,
                "baseline_total_ms": base.median_ms,
                "optimized_total_ms": opt.median_ms,
                "per_step_saved_ms": round((base.median_ms - opt.median_ms) / cfg.num_steps, 4),
                "speedup": round(base.median_ms / max(opt.median_ms, 1e-6), 2),
                "baseline_gpu_busy_pct": base_gpu_pct,
                "optimized_gpu_busy_pct": opt_gpu_pct,
            }
        )

    return {"module": "03_sync_elimination", "results": rows}


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, ensure_ascii=False))
