"""Compact causal Transformer target and draft (MTP) models with KV cache."""

from __future__ import annotations

from dataclasses import dataclass

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .kv_cache import StaticKVCache


@dataclass
class SpecModelConfig:
    vocab_size: int = 1024
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_heads: int = 12
    target_layers: int = 4
    draft_layers: int = 1
    max_seq_len: int = 256
    eos_token_id: int = 2
    dtype: torch.dtype = torch.float16


class CausalTransformerLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, dtype: torch.dtype):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(hidden_size, dtype=dtype)
        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)

        self.norm2 = nn.LayerNorm(hidden_size, dtype=dtype)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: StaticKVCache,
        layer_idx: int,
        start_positions: torch.Tensor,
        max_k_len: int,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, S, H, D]
        q = q.transpose(1, 2)  # [B, H, S, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        kv_cache.update_layer(layer_idx, k, v, start_positions)
        k_all, v_all = kv_cache.get_layer_slice(layer_idx, max_k_len)

        # Causal attention mask using per-request start_positions (zero host sync)
        scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale  # [B, H, S, K]
        k_pos = torch.arange(max_k_len, device=x.device, dtype=torch.int64)[None, None, None, :]
        q_pos = (
            start_positions[:, None]
            + torch.arange(seq_len, device=x.device, dtype=torch.int64)[None, :]
        )[:, None, :, None]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        x = x + self.o_proj(ctx)

        h2 = self.norm2(x)
        ffn = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn


class CausalLM(nn.Module):
    """Minimal causal LM used for both Target and Draft (MTP) models."""

    def __init__(self, cfg: SpecModelConfig, num_layers: int):
        super().__init__()
        self.cfg = cfg
        self.num_layers = num_layers
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=cfg.dtype)
        self.pos_embed = nn.Embedding(cfg.max_seq_len, cfg.hidden_size, dtype=cfg.dtype)
        self.layers = nn.ModuleList(
            [
                CausalTransformerLayer(
                    cfg.hidden_size, cfg.num_heads, cfg.intermediate_size, cfg.dtype
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.hidden_size, dtype=cfg.dtype)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=cfg.dtype)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: StaticKVCache,
        start_positions: torch.Tensor,
        max_k_len: int,
    ) -> torch.Tensor:
        """Return greedy next-token predictions [B, S] for each input position."""
        bsz, seq_len = input_ids.shape
        pos_ids = start_positions[:, None] + torch.arange(
            seq_len, device=input_ids.device, dtype=torch.int64
        )[None, :]
        x = self.embed(input_ids) + self.pos_embed(pos_ids)
        for idx, layer in enumerate(self.layers):
            x = layer(x, kv_cache, idx, start_positions, max_k_len)
        logits = self.lm_head(self.final_norm(x))
        return logits.argmax(dim=-1)


def build_target_and_draft_models(
    cfg: SpecModelConfig,
    device: str = "cuda",
    draft_noise_std: float = 0.015,
    seed: int = 123,
) -> tuple[CausalLM, CausalLM]:
    """Create paired Target and Draft models with controllable acceptance rate.

    Setting `draft_noise_std=0.0` (with matching layers) yields ~100% accept;
    increasing `draft_noise_std` smoothly lowers acceptance rate for realistic
    mixed accept/reject stress testing.
    """
    torch.manual_seed(seed)
    target = CausalLM(cfg, num_layers=cfg.target_layers).to(device).eval()
    draft = CausalLM(cfg, num_layers=cfg.draft_layers).to(device).eval()

    with torch.no_grad():
        # Copy embedding, first layer, norm, and head from target so draft aligns realistically
        draft.embed.weight.copy_(target.embed.weight)
        draft.pos_embed.weight.copy_(target.pos_embed.weight)
        draft.final_norm.weight.copy_(target.final_norm.weight)
        draft.final_norm.bias.copy_(target.final_norm.bias)
        draft.lm_head.weight.copy_(target.lm_head.weight)
        for i in range(min(cfg.draft_layers, cfg.target_layers)):
            draft.layers[i].load_state_dict(target.layers[i].state_dict())

        if draft_noise_std > 0.0:
            for p in draft.parameters():
                p.add_(torch.randn_like(p) * draft_noise_std)

    return target, draft
