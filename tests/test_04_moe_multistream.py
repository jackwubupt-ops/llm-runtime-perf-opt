"""Unit tests for Module 4: Multi-stream parallel DeepSeekMoE."""

from __future__ import annotations

import pytest
import torch

from src.moe_multistream import (
    DeepSeekMoEBlock,
    DeepSeekMoEConfig,
    HeterogeneousParallelDemo,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 48])
def test_deepseek_moe_multistream_equivalence(num_tokens: int) -> None:
    torch.manual_seed(42)
    cfg = DeepSeekMoEConfig(
        hidden_size=1024,
        shared_intermediate_size=2048,
        routed_intermediate_size=256,
        num_routed_experts=16,
        top_k=4,
    )
    block = DeepSeekMoEBlock(cfg)
    x = torch.randn(num_tokens, cfg.hidden_size, dtype=cfg.dtype, device="cuda")

    out_serial = block.forward_serial(x)
    out_multi = block.forward_multistream(x)
    torch.cuda.synchronize()

    assert torch.allclose(out_serial, out_multi, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_heterogeneous_parallel_demo_equivalence() -> None:
    demo = HeterogeneousParallelDemo(size=256, num_iters=10)
    y_s, z_s = demo.run_serial()
    y_m, z_m = demo.run_multistream()
    torch.cuda.synchronize()

    assert torch.equal(y_s, y_m)
    assert torch.equal(z_s, z_m)
