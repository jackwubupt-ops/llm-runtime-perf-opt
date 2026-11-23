"""Run all 5 framework-side performance benchmarks and generate SVG charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from benchmarks.bench_01_fused_d2d import run_benchmark as run_01
from benchmarks.bench_02_async_allgather import run_benchmark as run_02
from benchmarks.bench_03_sync_elimination import run_benchmark as run_03
from benchmarks.bench_04_moe_multistream import run_benchmark as run_04
from benchmarks.bench_05_speculative_mtp import run_benchmark as run_05
from benchmarks.generate_charts import generate_all_charts
from src.utils import get_env_info


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    env = get_env_info()
    print("=== Environment ===")
    for k, v in env.items():
        print(f"  {k}: {v}")

    all_results: Dict[str, Any] = {"env": env}
    for key, fn in [
        ("01_fused_d2d", run_01),
        ("02_async_allgather", run_02),
        ("03_sync_elimination", run_03),
        ("04_moe_multistream", run_04),
        ("05_speculative_mtp", run_05),
    ]:
        print(f"\n>>> Running {key} ...")
        res = fn()
        all_results[key] = res
        print(json.dumps(res, indent=2, ensure_ascii=False))

    out_json = root / "benchmarks" / "results.json"
    out_json.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved raw results to {out_json}")

    charts = generate_all_charts(all_results, root / "assets")
    print(f"Generated {len(charts)} SVG charts in {root / 'assets'}")


if __name__ == "__main__":
    main()
