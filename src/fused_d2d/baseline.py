"""Baseline implementations with Python for-loop D2D copies."""

from __future__ import annotations

from typing import Sequence

import torch


def loop_d2d_copy(
    src_pool: torch.Tensor,
    dst_pool: torch.Tensor,
    src_indices: Sequence[int],
    dst_indices: Sequence[int],
) -> torch.Tensor:
    """Naive scheduler-side D2D copy using a Python for-loop.

    Each iteration dispatches an individual `copy_` / `cudaMemcpyAsync` kernel
    (e.g., copying KV-cache slots or prefix-cache blocks for active requests),
    incurring O(N) Python loop and CUDA kernel launch overhead.
    """
    assert len(src_indices) == len(dst_indices)
    for s_idx, d_idx in zip(src_indices, dst_indices):
        dst_pool[d_idx].copy_(src_pool[s_idx])
    return dst_pool


def loop_d2d_copy_tensor_idx(
    src_pool: torch.Tensor,
    dst_pool: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
) -> torch.Tensor:
    """Variant where indices live in a CPU list/tensor iterated per slot."""
    n = src_indices.shape[0]
    for i in range(n):
        dst_pool[dst_indices[i]].copy_(src_pool[src_indices[i]])
    return dst_pool


def unfused_dynamic_quant_linear(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Unfused per-token dynamic INT8 activation quantization + Linear.

    Launches multiple separate elementwise/reduction kernels (abs, amax, div,
    round, clamp, dequantize, matmul) causing extra HBM read/write traffic.
    """
    # Step 1: per-token scale (computed in FP32 for quantization accuracy)
    x_fp32 = x.float()
    abs_max = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    x_scale = abs_max / 127.0
    # Step 2: quantize to int8
    x_int8 = torch.clamp(torch.round(x_fp32 / x_scale), -128, 127).to(torch.int8)
    # Step 3: dequantized GEMM (unfused dequantization before matmul)
    x_deq = x_int8.float() * x_scale
    w_deq = weight_int8.float() * weight_scale.float()
    return torch.matmul(x_deq, w_deq.t()).to(x.dtype)
