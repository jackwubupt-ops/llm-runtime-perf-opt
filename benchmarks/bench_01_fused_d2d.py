"""Benchmark 01: Fused D2D block copy vs Python for-loop D2D copy."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import torch

from src.fused_d2d import fused_d2d_copy, loop_d2d_copy
from src.utils import benchmark_cuda_fn


def run_benchmark() -> Dict[str, Any]:
    torch.manual_seed(0)
    num_slots = 1024
    # KV block: [16 tokens, 8 kv_heads, 64 head_dim] in FP16 = 16 KB per block
    slot_shape = (16, 8, 64)
    src_pool = torch.randn((num_slots, *slot_shape), dtype=torch.float16, device="cuda")
    dst_pool = torch.empty_like(src_pool)

    rows: List[Dict[str, Any]] = []
    for num_copies in [32, 64, 128, 256]:
        src_idx = torch.randperm(num_slots)[:num_copies]
        dst_idx = torch.randperm(num_slots)[:num_copies]
        src_list = src_idx.tolist()
        dst_list = dst_idx.tolist()
        src_gpu = src_idx.cuda()
        dst_gpu = dst_idx.cuda()

        # Wall-clock captures both Python loop dispatch overhead and CUDA execution
        base = benchmark_cuda_fn(
            lambda: loop_d2d_copy(src_pool, dst_pool, src_list, dst_list),
            name=f"loop_d2d_N{num_copies}",
            warmup=10,
            iters=50,
            use_wall_clock=True,
        )
        opt = benchmark_cuda_fn(
            lambda: fused_d2d_copy(src_pool, dst_pool, src_gpu, dst_gpu),
            name=f"fused_d2d_N{num_copies}",
            warmup=10,
            iters=50,
            use_wall_clock=True,
        )
        saved_ms = round(base.median_ms - opt.median_ms, 4)
        speedup = round(base.median_ms / max(opt.median_ms, 1e-6), 2)
        rows.append(
            {
                "num_copies": num_copies,
                "block_kb": 16,
                "baseline_ms": base.median_ms,
                "optimized_ms": opt.median_ms,
                "saved_ms": saved_ms,
                "speedup": speedup,
            }
        )

    return {"module": "01_fused_d2d", "results": rows}


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, ensure_ascii=False))
