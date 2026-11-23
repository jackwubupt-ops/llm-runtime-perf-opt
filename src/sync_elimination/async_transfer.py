"""Sync-point elimination via pinned memory and non-blocking H2D/D2H transfers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch


@dataclass
class TransferPipelineConfig:
    num_steps: int = 30
    batch_size: int = 64
    hidden_dim: int = 2048
    meta_len: int = 65536  # Metadata/index tensor elements per step (e.g., slot mapping)
    compute_layers: int = 6


class DecodeStepWorkload:
    """Representative decode workload mixing H2D metadata, GPU GEMM, and D2H results."""

    def __init__(self, cfg: TransferPipelineConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        torch.manual_seed(42)
        self.weights = [
            torch.randn(
                cfg.hidden_dim, cfg.hidden_dim, dtype=torch.float16, device=self.device
            )
            * 0.02
            for _ in range(cfg.compute_layers)
        ]
        self.x_init = torch.randn(
            cfg.batch_size, cfg.hidden_dim, dtype=torch.float16, device=self.device
        )
        # Pageable CPU metadata (used by naive sync baseline)
        self.step_meta_cpu: List[torch.Tensor] = [
            torch.full((cfg.meta_len,), fill_value=step + 1, dtype=torch.int32)
            for step in range(cfg.num_steps)
        ]
        # Pre-staged pinned CPU metadata (used by async pinned pipeline — no extra CPU memcpy)
        self.step_meta_pinned: List[torch.Tensor] = [
            t.pin_memory() for t in self.step_meta_cpu
        ]

    def gpu_step(self, x: torch.Tensor, meta_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x
        for w in self.weights:
            h = torch.matmul(h, w)
        # Produce per-step output token/logit summary depending on meta_gpu
        meta_bias = (meta_gpu[0].to(torch.float16) * 1e-4)
        out_summary = (h.sum(dim=-1, dtype=torch.float32) + meta_bias.float()).to(torch.float32)
        return h, out_summary


def run_sync_transfer_pipeline(workload: DecodeStepWorkload) -> List[float]:
    """Baseline: synchronous pageable H2D + synchronous D2H (.cpu() / .item()) per step.

    Every iteration stalls the CPU waiting for GPU completion before preparing
    the next step, creating severe execution bubbles on the GPU stream.
    """
    cfg = workload.cfg
    x = workload.x_init.clone()
    results: List[float] = []

    for step in range(cfg.num_steps):
        # 1. Blocking H2D from pageable memory (driver stages through internal pinned buffer)
        meta_gpu = workload.step_meta_cpu[step].to(workload.device, non_blocking=False)

        # 2. GPU compute
        x, out_summary = workload.gpu_step(x, meta_gpu)

        # 3. Implicit host-device sync point: pageable D2H + immediate CPU read
        out_cpu = out_summary.to("cpu", non_blocking=False)
        results.append(float(out_cpu.sum().item()))

    return results


class AsyncPinnedPipeline:
    """Reusable persistent async H2D/D2H pipeline using pinned memory + non_blocking.

    Eliminates per-step CPU-GPU sync bubbles by:
      1. Using `pin_memory=True` host buffers so DMA engines transfer directly over PCIe
         without driver staging copies or host blocking.
      2. Queueing `non_blocking=True` H2D and D2H on the CUDA stream so the CPU continuously
         dispatches all decode steps ahead of GPU execution (deep command queue, zero bubbles).
      3. Recording per-step CUDA `Event`s and deferring `event.synchronize()` until host readout.
    """

    def __init__(self, cfg: TransferPipelineConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.h2d_gpu = [
            torch.empty(cfg.meta_len, dtype=torch.int32, device=device)
            for _ in range(2)
        ]
        self.d2h_pinned = [
            torch.empty(cfg.batch_size, dtype=torch.float32, pin_memory=True)
            for _ in range(cfg.num_steps)
        ]
        self.d2h_done_events = [torch.cuda.Event() for _ in range(cfg.num_steps)]

    def run(self, workload: DecodeStepWorkload) -> List[float]:
        """Run multi-step decode with non_blocking pinned H2D/D2H and deferred Event sync."""
        cfg = workload.cfg
        stream = torch.cuda.current_stream(self.device)
        x = workload.x_init.clone()

        # Enqueue ALL steps without a single host-device synchronization!
        for step in range(cfg.num_steps):
            slot = step & 1
            # 1. Non-blocking H2D directly from pinned host buffer
            self.h2d_gpu[slot].copy_(workload.step_meta_pinned[step], non_blocking=True)
            # 2. GPU compute (strictly ordered after H2D on the same stream)
            x, out_summary = workload.gpu_step(x, self.h2d_gpu[slot])
            # 3. Non-blocking D2H directly into pinned host buffer + Event record
            self.d2h_pinned[step].copy_(out_summary, non_blocking=True)
            self.d2h_done_events[step].record(stream)

        # Deferred host consumption: GPU is already streaming continuously without bubbles
        results: List[float] = []
        for step in range(cfg.num_steps):
            self.d2h_done_events[step].synchronize()
            results.append(float(self.d2h_pinned[step].sum().item()))

        return results


def run_async_pinned_pipeline(
    workload: DecodeStepWorkload,
    pipeline: AsyncPinnedPipeline | None = None,
) -> List[float]:
    """Convenience wrapper executing the persistent AsyncPinnedPipeline."""
    runner = pipeline if pipeline is not None else AsyncPinnedPipeline(workload.cfg, workload.device)
    return runner.run(workload)
