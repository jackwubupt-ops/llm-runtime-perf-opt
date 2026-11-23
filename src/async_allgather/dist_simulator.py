"""Multi-GPU NCCL and Single-GPU stream-isolated AllGather backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist


@dataclass
class AllGatherHandle:
    output: torch.Tensor
    stream: torch.cuda.Stream
    work: Optional[object] = None

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()  # type: ignore[union-attr]
        return self.output


class NCCLAsyncAllGatherBackend:
    """Production multi-GPU async AllGather via torch.distributed (NCCL)."""

    def __init__(self, group=None):
        assert dist.is_initialized(), "torch.distributed must be initialized."
        self.group = group
        self.world_size = dist.get_world_size(group=group)

    def all_gather(
        self,
        local_tensor: torch.Tensor,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = True,
    ) -> AllGatherHandle:
        target_stream = stream if stream is not None else torch.cuda.current_stream()
        out = torch.empty(
            (self.world_size * local_tensor.shape[0], *local_tensor.shape[1:]),
            dtype=local_tensor.dtype,
            device=local_tensor.device,
        )
        with torch.cuda.stream(target_stream):
            work = dist.all_gather_into_tensor(
                out, local_tensor, group=self.group, async_op=async_op
            )
        return AllGatherHandle(output=out, stream=target_stream, work=work)


class SingleGPUCommSimulator:
    """Single-GPU dedicated-stream AllGather simulator for local overlap studies.

    On a single-GPU workstation without multi-rank NVLink/NCCL, collective
    latency is simulated on an isolated `comm_stream` via a configurable
    device-memory ring-copy workload (no host sleep!) followed by writing the
    exact gathered token counts into `output`. This preserves authentic CUDA
    stream concurrency, memory-bus contention, and Event synchronization
    semantics.
    """

    def __init__(
        self,
        world_size: int = 8,
        comm_payload_mb: float = 16.0,
        ring_steps: int = 6,
        device: str = "cuda",
    ):
        self.world_size = world_size
        self.ring_steps = ring_steps
        self.device = torch.device(device)
        self.comm_stream = torch.cuda.Stream(device=self.device)

        # Pre-allocated scratch buffers representing collective ring traffic
        num_floats = max(1024, int((comm_payload_mb * 1024 * 1024) // 4))
        self._ring_src = torch.ones(num_floats, dtype=torch.float32, device=self.device)
        self._ring_dst = torch.empty_like(self._ring_src)
        self._peer_offsets = torch.arange(
            world_size, dtype=torch.int64, device=self.device
        )

    def all_gather(
        self,
        local_tensor: torch.Tensor,
        stream: Optional[torch.cuda.Stream] = None,
        async_op: bool = True,
    ) -> AllGatherHandle:
        """Simulate EP/TP AllGather of `local_tensor` across `world_size` ranks."""
        target_stream = stream if stream is not None else self.comm_stream
        producer_stream = torch.cuda.current_stream(self.device)
        target_stream.wait_stream(producer_stream)

        out = torch.empty(
            (self.world_size * local_tensor.numel(),),
            dtype=local_tensor.dtype,
            device=self.device,
        )
        with torch.cuda.stream(target_stream):
            # Simulate multi-hop collective payload movement on comm_stream
            for _ in range(self.ring_steps):
                self._ring_dst.copy_(self._ring_src)
            # Materialize deterministic gathered values: [local + 0, local + 1, ...]
            gathered = local_tensor.reshape(1) + self._peer_offsets
            out.copy_(gathered)

        if not async_op:
            target_stream.synchronize()

        return AllGatherHandle(output=out, stream=target_stream, work=None)
