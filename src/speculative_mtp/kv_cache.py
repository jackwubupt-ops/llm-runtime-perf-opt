"""Lightweight static KV Cache pool with O(1) rollback for speculative decoding."""

from __future__ import annotations

import torch


class StaticKVCache:
    """Per-request KV cache supporting variable sequence lengths and O(1) rollback.

    Rolling back rejected speculative tokens only decrements the logical length
    pointer (`kv_lens`), avoiding any physical tensor reallocation or copy; the
    next step overwrites stale slots via `scatter_`.
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cuda",
    ):
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        self.k_cache = torch.zeros(
            (num_layers, batch_size, num_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=self.device,
        )
        self.v_cache = torch.zeros(
            (num_layers, batch_size, num_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=self.device,
        )
        # Logical valid KV length per request (maintained on both GPU and CPU to avoid D2H)
        self.kv_lens_gpu = torch.zeros(batch_size, dtype=torch.int64, device=self.device)
        self.kv_lens_cpu = [0] * batch_size

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.kv_lens_gpu.zero_()
        self.kv_lens_cpu = [0] * self.batch_size

    def update_layer(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        start_positions: torch.Tensor,
    ) -> None:
        """Write [B, H, S, D] keys/values at per-request `start_positions`."""
        bsz, num_heads, seq_len, head_dim = k_new.shape
        offsets = torch.arange(seq_len, device=self.device, dtype=torch.int64)
        slots = start_positions.unsqueeze(1) + offsets.unsqueeze(0)  # [B, S]
        scatter_idx = slots[:, None, :, None].expand(bsz, num_heads, seq_len, head_dim)
        self.k_cache[layer_idx].scatter_(dim=2, index=scatter_idx, src=k_new)
        self.v_cache[layer_idx].scatter_(dim=2, index=scatter_idx, src=v_new)

    def get_layer_slice(self, layer_idx: int, max_k_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.k_cache[layer_idx, :, :, :max_k_len, :],
            self.v_cache[layer_idx, :, :, :max_k_len, :],
        )

    def advance_cpu_lens(self, delta: list[int] | int) -> None:
        if isinstance(delta, int):
            self.kv_lens_cpu = [v + delta for v in self.kv_lens_cpu]
        else:
            self.kv_lens_cpu = [v + d for v, d in zip(self.kv_lens_cpu, delta)]

    def rollback_cpu_lens(self, rollback_counts: list[int]) -> None:
        self.kv_lens_cpu = [v - r for v, r in zip(self.kv_lens_cpu, rollback_counts)]

    @property
    def max_cpu_len(self) -> int:
        return max(self.kv_lens_cpu) if self.kv_lens_cpu else 0
