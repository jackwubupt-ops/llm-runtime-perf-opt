"""Triton single-kernel fused batch D2D block copy (Linux / Triton environments)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fused_d2d_copy_kernel(
        src_ptr,
        dst_ptr,
        src_idx_ptr,
        dst_idx_ptr,
        row_elems,
        BLOCK_SIZE: tl.constexpr,
    ):
        copy_id = tl.program_id(0)
        tile_id = tl.program_id(1)

        src_row = tl.load(src_idx_ptr + copy_id).to(tl.int64)
        dst_row = tl.load(dst_idx_ptr + copy_id).to(tl.int64)

        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_elems

        vals = tl.load(src_ptr + src_row * row_elems + offsets, mask=mask)
        tl.store(dst_ptr + dst_row * row_elems + offsets, vals, mask=mask)

    def triton_fused_d2d_copy(
        src_pool: torch.Tensor,
        dst_pool: torch.Tensor,
        src_indices_gpu: torch.Tensor,
        dst_indices_gpu: torch.Tensor,
    ) -> torch.Tensor:
        """Copy N non-contiguous rows from src_pool to dst_pool in ONE kernel launch."""
        assert src_pool.is_contiguous() and dst_pool.is_contiguous()
        num_copies = src_indices_gpu.numel()
        row_elems = src_pool[0].numel()
        block_size = 1024
        grid = (num_copies, triton.cdiv(row_elems, block_size))
        _fused_d2d_copy_kernel[grid](
            src_pool,
            dst_pool,
            src_indices_gpu,
            dst_indices_gpu,
            row_elems,
            BLOCK_SIZE=block_size,
        )
        return dst_pool

else:

    def triton_fused_d2d_copy(
        src_pool: torch.Tensor,
        dst_pool: torch.Tensor,
        src_indices_gpu: torch.Tensor,
        dst_indices_gpu: torch.Tensor,
    ) -> torch.Tensor:
        raise RuntimeError("Triton is not installed in this environment.")
