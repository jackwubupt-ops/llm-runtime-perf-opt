"""Generate crisp, dependency-free SVG benchmark charts for GitHub README."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _svg_grouped_bar_chart(
    title: str,
    subtitle: str,
    y_label: str,
    groups: List[Tuple[str, float, float, str]],
    legend_a: str,
    legend_b: str,
    color_a: str = "#94A3B8",
    color_b: str = "#2563EB",
    width: int = 760,
    height: int = 380,
) -> str:
    """Render a clean grouped bar chart as standalone SVG with speedup badges."""
    pad_left = 72
    pad_right = 32
    pad_top = 76
    pad_bottom = 64
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    max_val = max(max(a, b) for _, a, b, _ in groups) * 1.22
    if max_val <= 0:
        max_val = 1.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<defs><style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }',
        '</style></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="28" y="32" font-size="16" font-weight="700" fill="#0F172A">{title}</text>',
        f'<text x="28" y="52" font-size="12" fill="#64748B">{subtitle}</text>',
    ]

    # Legend top-right
    leg_x = width - 270
    lines.append(f'<rect x="{leg_x}" y="20" width="12" height="12" rx="3" fill="{color_a}"/>')
    lines.append(f'<text x="{leg_x + 18}" y="30" font-size="12" fill="#334155">{legend_a}</text>')
    lines.append(f'<rect x="{leg_x + 125}" y="20" width="12" height="12" rx="3" fill="{color_b}"/>')
    lines.append(f'<text x="{leg_x + 143}" y="30" font-size="12" fill="#334155">{legend_b}</text>')

    # Horizontal gridlines & Y ticks
    num_ticks = 5
    for i in range(num_ticks + 1):
        val = max_val * i / num_ticks
        y = pad_top + plot_h - (val / max_val) * plot_h
        lines.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" '
            f'stroke="#E2E8F0" stroke-width="1" stroke-dasharray="{"" if i == 0 else "3,3"}"/>'
        )
        lines.append(
            f'<text x="{pad_left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{val:.2f}</text>'
        )

    # Y axis label
    lines.append(
        f'<text x="18" y="{pad_top + plot_h / 2:.1f}" transform="rotate(-90 18 {pad_top + plot_h / 2:.1f})" '
        f'text-anchor="middle" font-size="12" font-weight="600" fill="#475569">{y_label}</text>'
    )

    # Bars
    n = len(groups)
    slot_w = plot_w / max(n, 1)
    bar_w = min(44.0, slot_w * 0.28)
    gap = 8.0

    for idx, (label, val_a, val_b, badge) in enumerate(groups):
        cx = pad_left + slot_w * (idx + 0.5)
        xa = cx - bar_w - gap / 2
        xb = cx + gap / 2

        ha = (val_a / max_val) * plot_h
        hb = (val_b / max_val) * plot_h
        ya = pad_top + plot_h - ha
        yb = pad_top + plot_h - hb

        lines.append(f'<rect x="{xa:.1f}" y="{ya:.1f}" width="{bar_w:.1f}" height="{ha:.1f}" rx="4" fill="{color_a}"/>')
        lines.append(f'<rect x="{xb:.1f}" y="{yb:.1f}" width="{bar_w:.1f}" height="{hb:.1f}" rx="4" fill="{color_b}"/>')

        lines.append(
            f'<text x="{xa + bar_w / 2:.1f}" y="{ya - 6:.1f}" text-anchor="middle" font-size="11" fill="#475569">{val_a:.2f}</text>'
        )
        lines.append(
            f'<text x="{xb + bar_w / 2:.1f}" y="{yb - 6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1D4ED8">{val_b:.2f}</text>'
        )

        # Speedup badge above the taller bar
        top_y = min(ya, yb) - 24
        if badge:
            badge_w = max(56, len(badge) * 7 + 14)
            lines.append(
                f'<rect x="{cx - badge_w / 2:.1f}" y="{top_y - 12:.1f}" width="{badge_w:.1f}" height="18" rx="9" fill="#DBEAFE"/>'
            )
            lines.append(
                f'<text x="{cx:.1f}" y="{top_y + 1:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#1E40AF">{badge}</text>'
            )

        # X axis label
        lines.append(
            f'<text x="{cx:.1f}" y="{pad_top + plot_h + 22:.1f}" text-anchor="middle" font-size="12" fill="#334155">{label}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def generate_all_charts(results: Dict[str, Any], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = results.get("env", {}).get("gpu_name", "NVIDIA GPU")
    written: List[Path] = []

    # 1. Fused D2D
    m1 = results["01_fused_d2d"]["results"]
    svg1 = _svg_grouped_bar_chart(
        title="01 · 融合算子消除 for 循环频繁 D2D（延迟越低越好）",
        subtitle=f"{gpu_name} · 单 Block 16KB (FP16 KV-Cache 槽位批量搬运)",
        y_label="Median Latency (ms)",
        groups=[
            (f"N={r['num_copies']}", r["baseline_ms"], r["optimized_ms"], f"{r['speedup']}x")
            for r in m1
        ],
        legend_a="Loop D2D",
        legend_b="Fused D2D",
    )
    p1 = out_dir / "01_fused_d2d.svg"
    p1.write_text(svg1, encoding="utf-8")
    written.append(p1)

    # 2. Async AllGather
    m2 = results["02_async_allgather"]["results"]
    svg2 = _svg_grouped_bar_chart(
        title="02 · 异步 AllGather + pin_memory + Event 通信计算隐藏",
        subtitle=f"{gpu_name} · 独立通信流仿真 + 异步固定内存 D2H + Event 延迟同步",
        y_label="Median Step Latency (ms)",
        groups=[
            (r["scenario"], r["baseline_ms"], r["optimized_ms"], f"{r['speedup']}x")
            for r in m2
        ],
        legend_a="Sync Baseline",
        legend_b="Async Overlap",
    )
    p2 = out_dir / "02_async_allgather.svg"
    p2.write_text(svg2, encoding="utf-8")
    written.append(p2)

    # 3. Sync elimination
    m3 = results["03_sync_elimination"]["results"]
    n_steps = m3[0]["num_steps"] if m3 else 30
    svg3 = _svg_grouped_bar_chart(
        title=f"03 · pin_memory + non_blocking 消除同步点（{n_steps}-step Decode）",
        subtitle=f"{gpu_name} · 预分配 Pinned Memory + 非阻塞 H2D/D2H + 延迟 Event 同步",
        y_label=f"Total {n_steps}-Step Latency (ms)",
        groups=[
            (f"Meta {r['meta_kb']}KB", r["baseline_total_ms"], r["optimized_total_ms"], f"{r['speedup']}x")
            for r in m3
        ],
        legend_a="Sync Pageable",
        legend_b="Async Pinned",
    )
    p3 = out_dir / "03_sync_elimination.svg"
    p3.write_text(svg3, encoding="utf-8")
    written.append(p3)

    # 4. MoE Multi-stream (SM saturation sweep: Case 3 -> Case 2)
    m4 = results["04_moe_multistream"]["sm_saturation_sweep"]
    svg4 = _svg_grouped_bar_chart(
        title="04 · 多 Stream 并行收益与 SM 资源饱和度关系（Case 3 → Case 2）",
        subtitle=f"{gpu_name} · 双分支独立计算：小规模 SM 未打满显著并行，大规模 SM 打满退化为串行",
        y_label="Median Latency (ms)",
        groups=[
            (r["matrix_size"], r["serial_ms"], r["multistream_ms"], f"{r['speedup']}x")
            for r in m4
        ],
        legend_a="Single Stream",
        legend_b="Multi-Stream",
    )
    p4 = out_dir / "04_moe_multistream.svg"
    p4.write_text(svg4, encoding="utf-8")
    written.append(p4)

    # 5. Speculative MTP Overlap
    m5 = results["05_speculative_mtp"]["results"]
    svg5 = _svg_grouped_bar_chart(
        title="05 · 推测解码 MTP 假设全接受实现 D2H 与 Draft Overlap",
        subtitle=f"{gpu_name} · 20 Decode Steps (CUDAGraph, MTP=1, Target 6L + Draft 2L)",
        y_label="Total 20-Step Latency (ms)",
        groups=[
            (
                f"Batch={r['batch_size']}",
                r["serial_total_ms"],
                r["overlap_total_ms"],
                f"-{r['gain_pct']:.1f}%" if r["gain_pct"] >= 0 else f"+{abs(r['gain_pct']):.1f}%",
            )
            for r in m5
        ],
        legend_a="CG Serial",
        legend_b="CG + Overlap",
    )
    p5 = out_dir / "05_mtp_overlap.svg"
    p5.write_text(svg5, encoding="utf-8")
    written.append(p5)

    return written


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    paths = generate_all_charts(data, root / "assets")
    for p in paths:
        print("Generated:", p)
