"""Benchmark 02: Async AllGather + pin_memory + Event overlap vs Sync baseline."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import torch

from src.async_allgather import (
    SingleGPUCommSimulator,
    run_async_allgather_overlap_step,
    run_sync_allgather_step,
)
from src.utils import benchmark_cuda_fn


def _cpu_scheduler_prep(iters: int = 8000) -> None:
    acc = 0
    for i in range(iters):
        acc = (acc + (i * 13 + 7)) & 0xFFFF


def run_benchmark() -> Dict[str, Any]:
    torch.manual_seed(7)
    local_num_tokens = torch.tensor([256], dtype=torch.int64, device="cuda")
    pinned_buf = torch.empty(8, dtype=torch.int64, pin_memory=True)

    # Independent GPU work (e.g., RMSNorm / projection / attention prep unrelated to EP count)
    a = torch.randn(1024, 2048, dtype=torch.float16, device="cuda")
    b = torch.randn(2048, 1024, dtype=torch.float16, device="cuda")

    def gpu_work() -> torch.Tensor:
        out = torch.matmul(a, b)
        out = torch.matmul(out, a[:1024, :1024])
        return out

    # Stabilize GPU boost clocks before sweeping scenarios
    for _ in range(30):
        gpu_work()
    torch.cuda.synchronize()

    rows: List[Dict[str, Any]] = []
    # Sweep simulated collective payload (representing different EP/TP communication times)
    for label, payload_mb, ring_steps in [
        ("EP-8 Light (8MB)", 8.0, 4),
        ("EP-8 Medium (16MB)", 16.0, 6),
        ("EP-8 Heavy (32MB)", 32.0, 8),
    ]:
        comm = SingleGPUCommSimulator(
            world_size=8, comm_payload_mb=payload_mb, ring_steps=ring_steps
        )
        base = benchmark_cuda_fn(
            lambda: run_sync_allgather_step(
                local_num_tokens, comm, gpu_work, _cpu_scheduler_prep
            ),
            name=f"sync_{label}",
            warmup=10,
            iters=40,
            use_wall_clock=True,
        )
        opt = benchmark_cuda_fn(
            lambda: run_async_allgather_overlap_step(
                local_num_tokens,
                comm,
                gpu_work,
                _cpu_scheduler_prep,
                pinned_buffer=pinned_buf,
            ),
            name=f"async_{label}",
            warmup=10,
            iters=40,
            use_wall_clock=True,
        )
        saved_ms = round(base.median_ms - opt.median_ms, 4)
        speedup = round(base.median_ms / max(opt.median_ms, 1e-6), 2)
        rows.append(
            {
                "scenario": label,
                "payload_mb": payload_mb,
                "baseline_ms": base.median_ms,
                "optimized_ms": opt.median_ms,
                "saved_ms": saved_ms,
                "speedup": speedup,
            }
        )

    return {"module": "02_async_allgather", "results": rows}


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, ensure_ascii=False))
