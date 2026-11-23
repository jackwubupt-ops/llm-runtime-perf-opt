"""Unit tests for Module 3: Sync-point elimination via pinned async H2D/D2H."""

from __future__ import annotations

import pytest
import torch

from src.sync_elimination import (
    AsyncPinnedPipeline,
    DecodeStepWorkload,
    TransferPipelineConfig,
    run_async_pinned_pipeline,
    run_sync_transfer_pipeline,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_async_pinned_pipeline_matches_sync() -> None:
    cfg = TransferPipelineConfig(num_steps=20, batch_size=16, hidden_dim=512, meta_len=4096)
    workload = DecodeStepWorkload(cfg)
    runner = AsyncPinnedPipeline(cfg, workload.device)

    ref_res = run_sync_transfer_pipeline(workload)
    opt_res = run_async_pinned_pipeline(workload, pipeline=runner)
    torch.cuda.synchronize()

    assert len(ref_res) == len(opt_res) == cfg.num_steps
    for step, (r, o) in enumerate(zip(ref_res, opt_res)):
        assert abs(r - o) < 1e-3, f"Mismatch at step {step}: ref={r}, opt={o}"
