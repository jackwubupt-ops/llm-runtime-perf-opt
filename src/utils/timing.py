"""Timing and profiling utilities for CUDA runtime benchmarks."""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

import torch


@dataclass
class TimingStats:
    name: str
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    iters: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def get_env_info() -> Dict[str, str]:
    info = {
        "torch_version": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_sm_count"] = str(props.multi_processor_count)
        info["gpu_mem_gb"] = f"{props.total_memory / (1024 ** 3):.2f}"
    return info


def benchmark_cuda_fn(
    fn: Callable[[], object],
    name: str,
    warmup: int = 15,
    iters: int = 60,
    use_wall_clock: bool = False,
    setup_fn: Optional[Callable[[], None]] = None,
) -> TimingStats:
    """Measure latency of a GPU/hybrid CPU-GPU callable.

    When `use_wall_clock=True`, measures end-to-end host wall time (including CPU
    launch overhead, host sync bubbles, and D2H/H2D transfers), synchronized at
    iteration boundaries. When `False`, measures pure CUDA event duration on the
    current stream.
    """
    assert torch.cuda.is_available(), "CUDA device is required for GPU benchmarks."

    for _ in range(warmup):
        if setup_fn is not None:
            setup_fn()
        fn()
    torch.cuda.synchronize()

    samples_ms: List[float] = []
    if use_wall_clock:
        for _ in range(iters):
            if setup_fn is not None:
                setup_fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            samples_ms.append((t1 - t0) * 1000.0)
    else:
        for _ in range(iters):
            if setup_fn is not None:
                setup_fn()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples_ms.append(start.elapsed_time(end))

    sorted_s = sorted(samples_ms)
    p95_idx = min(len(sorted_s) - 1, int(len(sorted_s) * 0.95))
    return TimingStats(
        name=name,
        mean_ms=round(statistics.mean(samples_ms), 4),
        median_ms=round(statistics.median(samples_ms), 4),
        p95_ms=round(sorted_s[p95_idx], 4),
        min_ms=round(sorted_s[0], 4),
        max_ms=round(sorted_s[-1], 4),
        iters=iters,
    )
