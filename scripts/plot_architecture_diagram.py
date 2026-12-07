"""Generate restrained monochrome academic architecture diagram and clean report figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#ffffff",
    edgecolor: str = "#111827",
    title_color: str = "#111827",
    sub_color: str = "#4b5563",
    lw: float = 1.6,
    title_fs: float = 12.2,
    sub_fs: float = 9.8,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(cx, y + h * 0.64, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.28, subtitle, ha="center", va="center", fontsize=sub_fs, color=sub_color, zorder=4)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)


def _arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = "#1f2937",
    lw: float = 1.6,
    ls: str = "-",
) -> None:
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    x0, y0 = pts[-2]
    x1, y1 = pts[-1]
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=1.0,
        zorder=5,
    )
    ax.add_patch(arr)


def plot_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.4, 5.2), dpi=300)
    ax.set_xlim(0.0, 14.4)
    ax.set_ylim(0.0, 5.2)
    ax.axis("off")

    # Subtle grayscale group containers
    audio_grp = FancyBboxPatch(
        (2.55, 2.86), 6.25, 2.12,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#fafafa", edgecolor="#6b7280", linewidth=1.1, linestyle="--", zorder=1,
    )
    ax.add_patch(audio_grp)
    ax.text(2.74, 4.78, "语音主线（同源转写与音频归属）", fontsize=10.5, fontweight="bold", color="#1f2937", ha="left", va="center", zorder=2)

    video_grp = FancyBboxPatch(
        (2.55, 0.26), 6.25, 2.28,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#f5f5f5", edgecolor="#9ca3af", linewidth=1.1, linestyle="--", zorder=1,
    )
    ax.add_patch(video_grp)
    ax.text(2.74, 2.34, "视觉辅助与失同步自检支线（可选）", fontsize=10.5, fontweight="bold", color="#374151", ha="left", va="center", zorder=2)

    # Col 1: Input
    _draw_node(
        ax, 0.16, 1.98, 1.90, 1.32,
        "双人音视频输入",
        "单路混音 · 单机位画面",
        facecolor="#f3f4f6", edgecolor="#111827", lw=1.7, title_fs=12.0, sub_fs=9.4,
    )

    # Col 2: Feature extraction
    _draw_node(
        ax, 2.75, 3.86, 2.95, 0.74,
        "中文转写与字级对齐",
        "Qwen3-ASR + ForcedAligner",
        facecolor="#ffffff", edgecolor="#111827", lw=1.6, title_fs=12.6, sub_fs=9.2,
    )
    _draw_node(
        ax, 2.75, 2.96, 2.95, 0.72,
        "说话人切分与聚类",
        "pyannote Community-1",
        facecolor="#ffffff", edgecolor="#111827", lw=1.6, title_fs=12.6, sub_fs=9.2,
    )
    _draw_node(
        ax, 2.75, 1.42, 2.95, 0.72,
        "人脸追踪与可见度估计",
        "S3FD",
        facecolor="#ffffff", edgecolor="#4b5563", lw=1.4, title_fs=12.6, sub_fs=9.2,
    )
    _draw_node(
        ax, 2.75, 0.38, 2.95, 0.72,
        "活跃说话人检测",
        "LR-ASD",
        facecolor="#ffffff", edgecolor="#4b5563", lw=1.4, title_fs=12.6, sub_fs=9.2,
    )

    # Col 3: Calibration & Sync
    _draw_node(
        ax, 6.20, 3.22, 2.42, 1.14,
        "音频基线与身份校准",
        "开场映射 · 不确定度",
        facecolor="#ffffff", edgecolor="#111827", lw=1.6, title_fs=12.6, sub_fs=9.2,
    )
    _draw_node(
        ax, 6.20, 0.86, 2.42, 1.12,
        "独立音画同步自检",
        "语音包络 ↔ 嘴部运动",
        facecolor="#ffffff", edgecolor="#4b5563", lw=1.5, title_fs=12.6, sub_fs=9.2,
    )

    # Col 4: Core Dynamic Gating Fusion
    _draw_node(
        ax, 9.32, 1.94, 2.38, 1.42,
        "动态门控归属融合",
        "同步与可见度门控 · 安全回退",
        facecolor="#e5e7eb", edgecolor="#111827", lw=2.0, title_fs=13.0, sub_fs=9.2,
    )

    # Col 5: Output
    _draw_node(
        ax, 12.22, 1.98, 2.02, 1.32,
        "归属转写与字幕",
        "说话人标签 · 访谈字幕",
        facecolor="#ffffff", edgecolor="#111827", lw=1.9, title_fs=12.8, sub_fs=9.2,
    )

    # Clean orthogonal connectors
    # Input -> Audio & Video branches
    _arrow(ax, [(2.06, 2.86), (2.32, 2.86), (2.32, 4.23), (2.71, 4.23)])
    _arrow(ax, [(2.32, 3.32), (2.71, 3.32)])
    _arrow(ax, [(2.06, 2.42), (2.32, 2.42), (2.32, 1.78), (2.71, 1.78)], color="#4b5563")
    _arrow(ax, [(2.32, 1.78), (2.32, 0.74), (2.71, 0.74)], color="#4b5563")

    # Audio branch internal
    _arrow(ax, [(5.70, 4.23), (5.95, 4.23), (5.95, 3.96), (6.16, 3.96)])
    _arrow(ax, [(5.70, 3.32), (5.95, 3.32), (5.95, 3.60), (6.16, 3.60)])

    # Video branch internal
    _arrow(ax, [(4.22, 1.38), (4.22, 1.14)], color="#4b5563")
    _arrow(ax, [(5.70, 1.78), (5.95, 1.78), (5.95, 1.56), (6.16, 1.56)], color="#4b5563")

    # Audio envelope dashed link to independent sync
    _arrow(ax, [(5.95, 3.32), (5.95, 2.68), (7.41, 2.68), (7.41, 2.02)], color="#6b7280", lw=1.3, ls="--")
    ax.text(7.52, 2.34, "语音包络", fontsize=8.8, color="#4b5563", ha="left", va="center", zorder=6)

    # Col 3 -> Fusion
    _arrow(ax, [(8.62, 3.79), (9.02, 3.79), (9.02, 2.98), (9.28, 2.98)])
    _arrow(ax, [(8.62, 1.42), (9.02, 1.42), (9.02, 2.54), (9.28, 2.54)], color="#4b5563")

    # LR-ASD -> Fusion (routed cleanly underneath sync box)
    _arrow(ax, [(5.70, 0.56), (9.12, 0.56), (9.12, 2.24), (9.28, 2.24)], color="#4b5563")
    ax.text(7.41, 0.43, "视觉打分", fontsize=8.8, color="#4b5563", ha="center", va="top", zorder=6)

    # Fusion -> Output
    _arrow(ax, [(11.70, 2.64), (12.18, 2.64)], lw=1.9)

    fig.tight_layout(pad=0.18)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_demos_preview(demos_dir: Path, out_path: Path) -> None:
    specs = [
        (demos_dir / "preview_demo1.png", "(a) 0 dB 噪声下的视觉归属纠偏"),
        (demos_dir / "preview_demo2.png", "(b) 5 dB 噪声与 +0.5 s 偏移下的动态回退"),
        (demos_dir / "preview_demo3.png", "(c) 真实对话 0 dB 噪声与原生失同步防护"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 3.4), dpi=240)
    for ax, (img_path, title) in zip(axes, specs):
        img = mpimg.imread(img_path)
        ax.imshow(img)
        ax.set_title(title, fontsize=10.0, fontweight="bold", color="#111827", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#9ca3af")
            spine.set_linewidth(0.9)
    fig.tight_layout(w_pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def trim_redundant_suptitles(out_dir: Path) -> None:
    """Create clean copies of experimental plots with redundant engineering suptitles cropped."""
    specs = [
        ("outputs/stage03_dev/stage03_timeline_diagnostic.png", "fig2_timeline.png", 47),
        ("outputs/stage04_exp/figures/fig1_noise_sweep_test.png", "fig3a_noise_sweep.png", 64),
        ("outputs/stage04_exp/figures/fig2_video_perturb_test.png", "fig3b_video_perturb.png", 64),
        ("outputs/stage04_exp/figures/fig3_external_validation.png", "fig4_external_val.png", 64),
        ("outputs/stage04_ablation/fig5_ablation_and_pareto.png", "fig5_ablation_pareto.png", 64),
        ("outputs/stage04_exp/figures/fig4_case_studies.png", "fig6_case_studies.png", 0),
        ("outputs/stage05_ext/figures/fig_stage05_avsr_comparison.png", "fig7_en_avsr.png", 64),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    for src_rel, dst_name, crop_top in specs:
        src = Path(src_rel)
        if not src.is_file():
            continue
        im = Image.open(src).convert("RGB")
        w, h = im.size
        cropped = im.crop((0, crop_top, w, h))
        # Add clean 10px white top padding
        canvas = Image.new("RGB", (w, h - crop_top + 10), (255, 255, 255))
        canvas.paste(cropped, (0, 10))
        canvas.save(out_dir / dst_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("report/figures"))
    parser.add_argument("--demos-dir", type=Path, default=Path("outputs/stage04_exp/demos"))
    args = parser.parse_args()

    arch_path = args.out_dir / "fig0_system_architecture.png"
    demos_path = args.out_dir / "fig_demos_preview.png"
    plot_architecture(arch_path)
    plot_demos_preview(args.demos_dir, demos_path)
    trim_redundant_suptitles(args.out_dir)
    print(f"Generated {arch_path}, {demos_path}, and cleaned experimental plots in {args.out_dir}")


if __name__ == "__main__":
    main()
