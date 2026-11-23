"""Multi-stream parallel DeepSeekMoE (Shared Expert + Routed Experts)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeepSeekMoEConfig:
    hidden_size: int = 2048
    shared_intermediate_size: int = 4096
    routed_intermediate_size: int = 512
    num_routed_experts: int = 32
    top_k: int = 4
    routed_scaling_factor: float = 2.5
    dtype: torch.dtype = torch.float16


class SwiGLUFFN(nn.Module):
    """Shared Expert SwiGLU MLP."""

    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RoutedExperts(nn.Module):
    """Zero-sync Top-K routed SwiGLU experts (exact routing, no host synchronization)."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k

        scale = 0.02
        self.w_gate_up = nn.Parameter(
            torch.randn(num_experts, hidden_size, 2 * intermediate_size, dtype=dtype) * scale
        )
        self.w_down = nn.Parameter(
            torch.randn(num_experts, intermediate_size, hidden_size, dtype=dtype) * scale
        )

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        """Compute exact top-k weighted expert outputs without CPU-GPU sync points."""
        num_tokens, hidden = hidden_states.shape
        probs = F.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(hidden_states.dtype)

        output = torch.zeros_like(hidden_states)
        # Process in bounded token chunks to keep gathered expert weights compact in VRAM
        chunk_size = 16
        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            x_chunk = hidden_states[start:end]  # [C, H]
            c = end - start
            for k in range(self.top_k):
                idx_k = topk_indices[start:end, k]  # [C]
                w_k = topk_weights[start:end, k].unsqueeze(-1)  # [C, 1]

                w_gu = self.w_gate_up.index_select(0, idx_k)  # [C, H, 2*I]
                w_dn = self.w_down.index_select(0, idx_k)  # [C, I, H]

                # Batched GEMM per token-expert pair
                gu = torch.bmm(x_chunk.unsqueeze(1), w_gu).squeeze(1)  # [C, 2*I]
                gate, up = gu.chunk(2, dim=-1)
                act = F.silu(gate) * up  # [C, I]
                expert_out = torch.bmm(act.unsqueeze(1), w_dn).squeeze(1)  # [C, H]
                output[start:end] += expert_out * w_k

        return output


class DeepSeekMoEBlock(nn.Module):
    """DeepSeekMoE block supporting both serial and multi-stream parallel execution."""

    def __init__(self, cfg: DeepSeekMoEConfig, device: str = "cuda"):
        super().__init__()
        self.cfg = cfg
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.shared_experts = SwiGLUFFN(
            cfg.hidden_size, cfg.shared_intermediate_size, cfg.dtype
        ).to(device)
        self.gate = nn.Linear(
            cfg.hidden_size, cfg.num_routed_experts, bias=False, dtype=cfg.dtype
        ).to(device)
        self.experts = RoutedExperts(
            cfg.num_routed_experts,
            cfg.hidden_size,
            cfg.routed_intermediate_size,
            cfg.top_k,
            cfg.dtype,
        ).to(device)

        # Pre-allocate persistent CUDA stream (avoid per-forward Stream creation overhead)
        self.shared_stream = torch.cuda.Stream(device=torch.device(device))

    @torch.no_grad()
    def forward_serial(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Baseline: Shared Expert and Routed Experts execute serially on the default stream."""
        shared_output = self.shared_experts(hidden_states)
        router_logits = self.gate(hidden_states)
        routed_output = (
            self.experts(hidden_states, router_logits) * self.routed_scaling_factor
        )
        return routed_output + shared_output

    @torch.no_grad()
    def forward_multistream(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Optimized: Shared Expert runs on `shared_stream` concurrently with Routed Experts.

        Safety guarantees for production PyTorch CUDA multi-stream execution:
          1. `shared_stream.wait_stream(default_stream)` ensures `hidden_states`
             is fully materialized before `shared_experts` reads it.
          2. `record_stream(...)` informs PyTorch's caching allocator about cross-stream
             tensor lifetimes so buffers are never prematurely recycled.
          3. `default_stream.wait_stream(self.shared_stream)` synchronizes streams on GPU
             (zero host stall!) right before the final elementwise residual addition.
        """
        default_stream = torch.cuda.current_stream(hidden_states.device)

        # Ensure shared_stream sees the latest producer writes to hidden_states
        self.shared_stream.wait_stream(default_stream)
        hidden_states.record_stream(self.shared_stream)

        # Branch 1 (Stream 1): Shared Expert
        with torch.cuda.stream(self.shared_stream):
            shared_output = self.shared_experts(hidden_states)
            shared_output.record_stream(default_stream)

        # Branch 2 (Default Stream 0): Router + Routed Experts (parallel!)
        router_logits = self.gate(hidden_states)
        routed_output = (
            self.experts(hidden_states, router_logits) * self.routed_scaling_factor
        )

        # GPU-side stream join before addition (no CPU synchronize!)
        default_stream.wait_stream(self.shared_stream)
        return routed_output + shared_output


class HeterogeneousParallelDemo:
    """Controlled SM-utilization & multi-stream concurrency study (Case 3 vs Case 2).

    Runs two independent compute branches (simulating Shared Expert vs Routed Expert
    GEMM pipelines) of configurable matrix size `size`:
      - Small `size` (e.g., 256): each kernel launches fewer CTAs than the GPU's
        SM count -> SMs are under-utilized (Case 3) -> true multi-stream overlap.
      - Large `size` (e.g., 2048): each kernel saturates all SMs & HBM bandwidth
        (Case 2) -> multi-stream degrades to serial (~1.0x).
    """

    def __init__(self, size: int = 256, num_iters: int = 30, device: str = "cuda"):
        self.device = torch.device(device)
        self.num_iters = num_iters
        self.aux_stream = torch.cuda.Stream(device=self.device)
        scale = 1.0 / (size ** 0.5)
        self.a1 = torch.randn(size, size, dtype=torch.float16, device=self.device) * scale
        self.b1 = torch.randn(size, size, dtype=torch.float16, device=self.device) * scale
        self.a2 = torch.randn(size, size, dtype=torch.float16, device=self.device) * scale
        self.b2 = torch.randn(size, size, dtype=torch.float16, device=self.device) * scale

    @torch.no_grad()
    def _branch_a(self) -> torch.Tensor:
        out = self.a1
        for _ in range(self.num_iters):
            out = torch.matmul(out, self.b1)
        return out

    @torch.no_grad()
    def _branch_b(self) -> torch.Tensor:
        out = self.a2
        for _ in range(self.num_iters):
            out = torch.matmul(out, self.b2)
        return out

    @torch.no_grad()
    def run_serial(self) -> tuple[torch.Tensor, torch.Tensor]:
        y = self._branch_a()
        z = self._branch_b()
        return y, z

    @torch.no_grad()
    def run_multistream(self) -> tuple[torch.Tensor, torch.Tensor]:
        default_stream = torch.cuda.current_stream(self.device)
        self.aux_stream.wait_stream(default_stream)
        with torch.cuda.stream(self.aux_stream):
            y = self._branch_a()
            y.record_stream(default_stream)
        z = self._branch_b()
        default_stream.wait_stream(self.aux_stream)
        return y, z
