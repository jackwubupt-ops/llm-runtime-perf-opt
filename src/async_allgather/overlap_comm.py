"""Async AllGather + pin_memory + CUDA Event communication-computation overlap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .dist_simulator import SingleGPUCommSimulator


@dataclass
class BatchCommState:
    global_num_tokens_cpu: torch.Tensor
    global_num_tokens_event: Optional[torch.cuda.Event] = None


def run_sync_allgather_step(
    local_num_tokens: torch.Tensor,
    comm_backend: SingleGPUCommSimulator,
    independent_gpu_fn: Callable[[], torch.Tensor],
    independent_cpu_fn: Optional[Callable[[], None]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline: blocking AllGather -> blocking pageable D2H -> serial compute.

    Because both AllGather and D2H synchronize the host thread before launching
    independent work, communication and computation cannot overlap.
    """
    handle = comm_backend.all_gather(local_num_tokens, async_op=False)
    # Blocking D2H into pageable host memory
    global_num_tokens_cpu = handle.output.to(device="cpu", non_blocking=False)

    # Independent GPU and CPU work executes only AFTER communication & D2H finish
    compute_out = independent_gpu_fn()
    if independent_cpu_fn is not None:
        independent_cpu_fn()

    return global_num_tokens_cpu, compute_out


def run_async_allgather_overlap_step(
    local_num_tokens: torch.Tensor,
    comm_backend: SingleGPUCommSimulator,
    independent_gpu_fn: Callable[[], torch.Tensor],
    independent_cpu_fn: Optional[Callable[[], None]] = None,
    pinned_buffer: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimized: async AllGather -> non-blocking pinned D2H -> Event -> overlap compute.

    Execution timeline:
      1. Launch async AllGather on `comm_stream` (returns immediately to CPU).
      2. Queue `non_blocking=True` D2H into a `pin_memory=True` host buffer on the
         SAME `comm_stream`: CUDA stream FIFO order guarantees D2H runs only
         after AllGather finishes, while keeping CPU completely unblocked.
      3. Record a CUDA `Event` on `comm_stream`.
      4. Dispatch independent GPU kernels (on default compute stream) and CPU
         scheduling logic — overlapping them with in-flight AllGather + D2H.
      5. Call `event.synchronize()` right before CPU consumes `global_num_tokens_cpu`.
    """
    # 1. Async AllGather on comm_stream
    handle = comm_backend.all_gather(local_num_tokens, async_op=True)
    global_num_tokens = handle.output
    comm_stream = handle.stream

    # 2. Pinned host buffer (reusing pre-allocated buffer avoids cudaHostAlloc overhead)
    if pinned_buffer is None:
        global_num_tokens_cpu = torch.empty_like(
            global_num_tokens, device="cpu", pin_memory=True
        )
    else:
        global_num_tokens_cpu = pinned_buffer

    # 3. Same-stream non-blocking D2H + Event record
    with torch.cuda.stream(comm_stream):
        global_num_tokens_cpu.copy_(global_num_tokens, non_blocking=True)
        event = torch.cuda.Event()
        event.record(comm_stream)

    batch_state = BatchCommState(
        global_num_tokens_cpu=global_num_tokens_cpu,
        global_num_tokens_event=event,
    )

    # 4. Overlap window: launch independent GPU kernels + CPU scheduling work
    compute_out = independent_gpu_fn()
    if independent_cpu_fn is not None:
        independent_cpu_fn()

    # 5. Synchronize ONLY when CPU actually needs to read the host tensor
    assert batch_state.global_num_tokens_event is not None
    batch_state.global_num_tokens_event.synchronize()

    return batch_state.global_num_tokens_cpu.clone(), compute_out
