"""Unit tests for Module 1: Fused D2D block copy & Quant+Linear."""

from __future__ import annotations

import pytest
import torch

from src.fused_d2d import (
    fused_d2d_copy,
    fused_dynamic_quant_linear_torch,
    loop_d2d_copy,
    unfused_dynamic_quant_linear,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_copies", [1, 16, 64, 128])
def test_fused_d2d_copy_bit_exact(num_copies: int) -> None:
    torch.manual_seed(0)
    num_slots = 512
    slot_shape = (16, 8, 64)  # e.g., KV block [block_size, kv_heads, head_dim]
    src_pool = torch.randn((num_slots, *slot_shape), dtype=torch.float16, device="cuda")
    dst_ref = torch.zeros_like(src_pool)
    dst_opt = torch.zeros_like(src_pool)

    perm_src = torch.randperm(num_slots)[:num_copies]
    perm_dst = torch.randperm(num_slots)[:num_copies]

    loop_d2d_copy(src_pool, dst_ref, perm_src.tolist(), perm_dst.tolist())
    fused_d2d_copy(src_pool, dst_opt, perm_src.cuda(), perm_dst.cuda())

    torch.cuda.synchronize()
    assert torch.equal(dst_ref, dst_opt), "Fused D2D copy must be bit-exact with loop D2D."


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_dynamic_quant_linear_close() -> None:
    torch.manual_seed(1)
    x = torch.randn(32, 1024, dtype=torch.float16, device="cuda")
    w_int8 = torch.randint(-127, 127, (512, 1024), dtype=torch.int8, device="cuda")
    w_scale = torch.rand(512, 1, dtype=torch.float16, device="cuda") * 0.02 + 1e-4

    ref = unfused_dynamic_quant_linear(x, w_int8, w_scale)
    opt = fused_dynamic_quant_linear_torch(x, w_int8, w_scale)
    torch.cuda.synchronize()
    assert torch.allclose(ref, opt, rtol=1e-2, atol=2e-2)
