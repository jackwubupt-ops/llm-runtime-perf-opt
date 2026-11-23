"""Benchmark 05: Speculative MTP — Eager Serial vs CUDAGraph Serial vs CUDAGraph+Overlap."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import torch

from src.speculative_mtp import (
    OverlapSpeculativeEngine,
    SerialSpeculativeEngine,
    SpecModelConfig,
    build_target_and_draft_models,
)
from src.utils import benchmark_cuda_fn


def run_benchmark() -> Dict[str, Any]:
    cfg = SpecModelConfig(
        vocab_size=1024,
        hidden_size=1024,
        intermediate_size=2816,
        num_heads=16,
        target_layers=6,
        draft_layers=2,
        max_seq_len=160,
        dtype=torch.float16,
    )
    target, draft = build_target_and_draft_models(
        cfg, device="cuda", draft_noise_std=0.010, seed=123
    )

    num_decode_steps = 20
    prompt_len = 16
    rows: List[Dict[str, Any]] = []

    # Stabilize GPU clocks before sweeping batch sizes
    warm_prompts = torch.randint(3, cfg.vocab_size, (8, prompt_len), dtype=torch.int64)
    warm_eng = SerialSpeculativeEngine(target, draft, cfg, cpu_bookkeeping_iters=10, use_cudagraph=True)
    warm_eng.prepare(8)
    for _ in range(3):
        warm_eng.generate(warm_prompts, num_decode_steps=10)
    torch.cuda.synchronize()

    for batch_size in [1, 4, 16, 32]:
        torch.manual_seed(2026)
        prompts = torch.randint(3, cfg.vocab_size, (batch_size, prompt_len), dtype=torch.int64)

        # Representative scheduler CPU work per step (detokenize, EOS check, KV free-list)
        cpu_work = 120
        eager_serial = SerialSpeculativeEngine(
            target, draft, cfg, cpu_bookkeeping_iters=cpu_work, use_cudagraph=False
        )
        graph_serial = SerialSpeculativeEngine(
            target, draft, cfg, cpu_bookkeeping_iters=cpu_work, use_cudagraph=True
        )
        graph_overlap = OverlapSpeculativeEngine(
            target, draft, cfg, cpu_bookkeeping_iters=cpu_work, use_cudagraph=True
        )
        graph_serial.prepare(batch_size)
        graph_overlap.prepare(batch_size)

        sample_res = graph_overlap.generate(prompts, num_decode_steps=num_decode_steps)
        accept_rate = round(
            sample_res.total_accepted / (batch_size * num_decode_steps) * 100.0, 1
        )
        total_tokens = sum(len(seq) for seq in sample_res.generated_tokens)

        eager_stats = benchmark_cuda_fn(
            lambda: eager_serial.generate(prompts, num_decode_steps=num_decode_steps),
            name=f"spec_eager_B{batch_size}",
            warmup=2,
            iters=6,
            use_wall_clock=True,
        )
        base = benchmark_cuda_fn(
            lambda: graph_serial.generate(prompts, num_decode_steps=num_decode_steps),
            name=f"spec_graph_serial_B{batch_size}",
            warmup=4,
            iters=16,
            use_wall_clock=True,
        )
        opt = benchmark_cuda_fn(
            lambda: graph_overlap.generate(prompts, num_decode_steps=num_decode_steps),
            name=f"spec_graph_overlap_B{batch_size}",
            warmup=4,
            iters=16,
            use_wall_clock=True,
        )

        gain_pct = round((base.median_ms - opt.median_ms) / max(base.median_ms, 1e-6) * 100.0, 2)
        speedup = round(base.median_ms / max(opt.median_ms, 1e-6), 3)
        cg_speedup = round(eager_stats.median_ms / max(base.median_ms, 1e-6), 2)

        rows.append(
            {
                "batch_size": batch_size,
                "decode_steps": num_decode_steps,
                "accept_rate_pct": accept_rate,
                "total_tokens_generated": total_tokens,
                "eager_serial_total_ms": eager_stats.median_ms,
                "serial_total_ms": base.median_ms,
                "overlap_total_ms": opt.median_ms,
                "cudagraph_speedup": cg_speedup,
                "serial_step_ms": round(base.median_ms / num_decode_steps, 4),
                "overlap_step_ms": round(opt.median_ms / num_decode_steps, 4),
                "gain_pct": gain_pct,
                "speedup": speedup,
            }
        )

    return {"module": "05_speculative_mtp", "results": rows}


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, ensure_ascii=False))
