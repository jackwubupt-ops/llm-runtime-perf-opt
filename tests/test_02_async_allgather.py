"""Unit tests for Module 2: Async AllGather + pin_memory + Event overlap."""

from __future__ import annotations

import pytest
import torch

from src.async_allgather import (
    SingleGPUCommSimulator,
    run_async_allgather_overlap_step,
    run_sync_allgather_step,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_async_allgather_matches_sync() -> None:
    torch.manual_seed(7)
    comm = SingleGPUCommSimulator(world_size=8, comm_payload_mb=4.0, ring_steps=4)
    local_num_tokens = torch.tensor([128], dtype=torch.int64, device="cuda")

    a = torch.randn(512, 512, dtype=torch.float16, device="cuda")
    b = torch.randn(512, 512, dtype=torch.float16, device="cuda")
    gpu_fn = lambda: torch.matmul(a, b)

    pinned_buf = torch.empty(8, dtype=torch.int64, pin_memory=True)

    ref_cpu, ref_out = run_sync_allgather_step(local_num_tokens, comm, gpu_fn)
    opt_cpu, opt_out = run_async_allgather_overlap_step(
        local_num_tokens, comm, gpu_fn, pinned_buffer=pinned_buf
    )
    torch.cuda.synchronize()

    expected = torch.arange(128, 136, dtype=torch.int64)
    assert torch.equal(ref_cpu, expected)
    assert torch.equal(opt_cpu, expected)
    assert torch.equal(ref_out, opt_out)
