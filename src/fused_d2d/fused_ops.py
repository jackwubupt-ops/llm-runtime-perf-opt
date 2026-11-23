"""Fused / single-launch D2D block-copy operators eliminating Python for-loops."""

from __future__ import annotations

import torch

try:
    import llm_runtime_perf_opt_cuda as _cuda_ext

    HAS_CUDA_EXT = True
except Exception:
    HAS_CUDA_EXT = False
    _cuda_ext = None

try:
    from .triton_kernel import HAS_TRITON, triton_fused_d2d_copy
except Exception:
    HAS_TRITON = False
    triton_fused_d2d_copy = None  # type: ignore[assignment]


def fused_d2d_copy_torch(
    src_pool: torch.Tensor,
    dst_pool: torch.Tensor,
    src_indices_gpu: torch.Tensor,
    dst_indices_gpu: torch.Tensor,
) -> torch.Tensor:
    """Eliminate O(N) loop launches by dispatching a vectorized GPU scatter-gather.

    Instead of N separate `copy_` kernel launches from a Python loop, this
    reduces host dispatch to constant O(1) GPU kernel launches using pre-staged
    device index tensors (`index_select` + `index_copy_`), eliminating launch
    bubbles on the CUDA stream.
    """
    gathered = src_pool.index_select(0, src_indices_gpu)
    dst_pool.index_copy_(0, dst_indices_gpu, gathered)
    return dst_pool


def fused_d2d_copy(
    src_pool: torch.Tensor,
    dst_pool: torch.Tensor,
    src_indices_gpu: torch.Tensor,
    dst_indices_gpu: torch.Tensor,
    prefer_triton: bool = True,
) -> torch.Tensor:
    """Unified entry point: dispatches CUDA C++ extension -> Triton -> PyTorch."""
    if HAS_CUDA_EXT and _cuda_ext is not None and src_pool.is_cuda:
        return _cuda_ext.fused_batch_d2d_copy(
            src_pool, dst_pool, src_indices_gpu, dst_indices_gpu
        )
    if prefer_triton and HAS_TRITON and triton_fused_d2d_copy is not None and src_pool.is_cuda:
        return triton_fused_d2d_copy(src_pool, dst_pool, src_indices_gpu, dst_indices_gpu)
    return fused_d2d_copy_torch(src_pool, dst_pool, src_indices_gpu, dst_indices_gpu)


@torch.no_grad()
def fused_dynamic_quant_linear_torch(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Fused activation quantization + linear with FP32/INT32 accumulation & scale epilogue.

    Matches `unfused_dynamic_quant_linear` numerically while accumulating the
    integer GEMM in FP32 (matching hardware INT32 GEMM accumulators to avoid
    FP16 overflow) and folding `(x_scale * weight_scale)` once in the epilogue.
    """
    x_fp32 = x.float()
    x_scale = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    x_q = torch.clamp(torch.round(x_fp32 / x_scale), -128.0, 127.0)
    raw_out = torch.matmul(x_q, weight_int8.float().t())
    return (raw_out * (x_scale * weight_scale.float().t())).to(x.dtype)
