"""Unit tests for Module 5: Speculative MTP Serial vs Overlap exact equivalence."""

from __future__ import annotations

import pytest
import torch

from src.speculative_mtp import (
    OverlapSpeculativeEngine,
    SerialSpeculativeEngine,
    SpecModelConfig,
    build_target_and_draft_models,
)


def _run_equivalence_case(
    batch_size: int,
    prompt_len: int,
    num_steps: int,
    target_layers: int,
    draft_layers: int,
    draft_noise_std: float,
) -> tuple[int, int]:
    # Use float32 in equivalence tests so GEMM batch-shape rounding does not flip argmax ties
    cfg = SpecModelConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        target_layers=target_layers,
        draft_layers=draft_layers,
        max_seq_len=128,
        dtype=torch.float32,
    )
    target, draft = build_target_and_draft_models(
        cfg, device="cuda", draft_noise_std=draft_noise_std, seed=99
    )
    torch.manual_seed(2026)
    prompts = torch.randint(3, cfg.vocab_size, (batch_size, prompt_len), dtype=torch.int64)

    serial_engine = SerialSpeculativeEngine(target, draft, cfg, cpu_bookkeeping_iters=10)
    overlap_engine = OverlapSpeculativeEngine(target, draft, cfg, cpu_bookkeeping_iters=10)

    res_serial = serial_engine.generate(prompts, num_decode_steps=num_steps)
    res_overlap = overlap_engine.generate(prompts, num_decode_steps=num_steps)
    torch.cuda.synchronize()

    assert res_serial.generated_tokens == res_overlap.generated_tokens, (
        "Overlap speculative decoding must produce identical token sequences to serial!"
    )
    assert res_serial.total_accepted == res_overlap.total_accepted
    assert res_serial.target_kv_lens == res_overlap.target_kv_lens
    assert res_serial.draft_kv_lens == res_overlap.draft_kv_lens
    return res_serial.total_accepted, batch_size * num_steps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_speculative_all_accept_path() -> None:
    """Identical target & draft -> 100% accept path must match exactly."""
    accepted, total = _run_equivalence_case(
        batch_size=4, prompt_len=8, num_steps=12,
        target_layers=2, draft_layers=2, draft_noise_std=0.0,
    )
    assert accepted == total


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_speculative_all_reject_path() -> None:
    """Heavily perturbed draft -> near-0% accept (exercises KV rollback on every step)."""
    accepted, total = _run_equivalence_case(
        batch_size=4, prompt_len=8, num_steps=12,
        target_layers=3, draft_layers=1, draft_noise_std=0.5,
    )
    assert accepted < total * 0.25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_speculative_mixed_accept_reject_batch() -> None:
    """Realistic mixed batch where requests independently accept and reject."""
    accepted, total = _run_equivalence_case(
        batch_size=8, prompt_len=10, num_steps=20,
        target_layers=2, draft_layers=1, draft_noise_std=0.03,
    )
    assert 0 <= accepted <= total


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_speculative_cudagraph_overlap_equivalence() -> None:
    """Verify CUDAGraph Serial and CUDAGraph Overlap match Eager Serial exactly."""
    cfg = SpecModelConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        target_layers=2,
        draft_layers=1,
        max_seq_len=96,
        dtype=torch.float32,
    )
    target, draft = build_target_and_draft_models(
        cfg, device="cuda", draft_noise_std=0.03, seed=99
    )
    torch.manual_seed(2026)
    prompts = torch.randint(3, cfg.vocab_size, (4, 8), dtype=torch.int64)

    eager_serial = SerialSpeculativeEngine(target, draft, cfg, cpu_bookkeeping_iters=10, use_cudagraph=False)
    graph_serial = SerialSpeculativeEngine(target, draft, cfg, cpu_bookkeeping_iters=10, use_cudagraph=True)
    graph_overlap = OverlapSpeculativeEngine(target, draft, cfg, cpu_bookkeeping_iters=10, use_cudagraph=True)

    r0 = eager_serial.generate(prompts, num_decode_steps=15)
    r1 = graph_serial.generate(prompts, num_decode_steps=15)
    r2 = graph_overlap.generate(prompts, num_decode_steps=15)
    torch.cuda.synchronize()

    assert r0.generated_tokens == r1.generated_tokens == r2.generated_tokens
    assert r0.total_accepted == r1.total_accepted == r2.total_accepted
    assert r0.target_kv_lens == r1.target_kv_lens == r2.target_kv_lens
    assert r0.draft_kv_lens == r1.draft_kv_lens == r2.draft_kv_lens
