"""CPU-only plotting for Stage 05 Extended English AVSR comparison figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COND_ORDER = [
    ("clean_sync", "Clean\n同步"),
    ("noisy_sync", "MUSAN 0dB\n同步"),
    ("noisy_delayed", "MUSAN 0dB\n延迟+0.52s"),
    ("noisy_occluded", "MUSAN 0dB\n全黑遮挡"),
    ("babble_0db_sync", "Babble 0dB\n同步"),
    ("babble_0db_delayed", "Babble 0dB\n延迟+0.52s"),
    ("babble_0db_occluded", "Babble 0dB\n全黑遮挡"),
]


def _find_latest_summary(stage05_ext_dir: Path) -> Path:
    candidates = sorted(stage05_ext_dir.glob("colab-*/result/summary.json"))
    if not candidates:
        raise FileNotFoundError(f"No summary.json found under {stage05_ext_dir}/colab-*/result/")
    return candidates[-1]


def plot_stage05_comparison(summary: dict[str, Any], out_path: Path) -> None:
    test = summary["test"]
    conds = [(k, lbl) for k, lbl in COND_ORDER if k in test]
    x = np.arange(len(conds))

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Grouped bar chart Audio-only vs Whisper-Flamingo AV WER (%)
    ax = axes[0]
    aud_wers = [test[k]["audio"]["wer"] * 100.0 for k, _ in conds]
    av_wers = [test[k]["av"]["wer"] * 100.0 for k, _ in conds]
    bw = 0.36
    b_aud = ax.bar(x - bw / 2, aud_wers, width=bw, color="#4c566a", alpha=0.90, label="纯音频 (Whisper En-X Small)")
    b_av = ax.bar(x + bw / 2, av_wers, width=bw, color="#1b9e77", alpha=0.90, label="音视频 (Whisper-Flamingo En-X Small)")

    max_y = max(max(aud_wers), max(av_wers))
    for bars in (b_aud, b_av):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + max_y * 0.015, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5)

    ax.axvline(0.5, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.axvline(3.5, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conds], fontsize=8.5)
    ax.set_ylim(0.0, max_y * 1.24)
    ax.set_ylabel("词错误率 WER (%) ↓")
    ax.set_title("(a) 160 条 LRS3/MuAViC 配对测试集：纯音频 vs Whisper-Flamingo WER", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.92)

    # Panel (b): Forest plot of paired delta WER (AV - Audio, pp) + 95% bootstrap CI
    ax2 = axes[1]
    y_pos = np.arange(len(conds))[::-1]
    deltas = [(test[k]["av"]["wer"] - test[k]["audio"]["wer"]) * 100.0 for k, _ in conds]
    ci_lows = [test[k]["av_minus_audio_pp_ci95"][0] for k, _ in conds]
    ci_highs = [test[k]["av_minus_audio_pp_ci95"][1] for k, _ in conds]
    xerr_low = [d - lo for d, lo in zip(deltas, ci_lows)]
    xerr_high = [hi - d for d, hi in zip(deltas, ci_highs)]

    ax2.axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    for idx, (yi, d, lo, hi, (k, _)) in enumerate(zip(y_pos, deltas, ci_lows, ci_highs, conds)):
        col = "#1b9e77" if hi < 0 else ("#d95f02" if lo > 0 else "#386cb0")
        ax2.errorbar(
            d, yi, xerr=[[d - lo], [hi - d]],
            fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=7, zorder=4,
        )
        better = test[k]["av_better"]
        worse = test[k]["av_worse"]
        ax2.text(
            hi + 0.22, yi,
            f"{d:+.2f} pp [{lo:+.2f}, {hi:+.2f}] (优{better}/劣{worse})",
            va="center", ha="left", fontsize=7.6, color="#1e293b", zorder=5,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )

    min_x = min(ci_lows) - 0.8
    max_x = max(ci_highs) + 6.2
    ax2.set_xlim(min_x, max_x)
    ax2.set_ylim(-2.0, len(conds) - 0.45)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl.replace("\n", " ") for _, lbl in conds], fontsize=8.5)
    ax2.set_xlabel("配对 WER 差值 Δ = AV − Audio (百分点，负值表示 AV 更优)")
    ax2.set_title("(b) 配对 ΔWER 与 95% Bootstrap 置信区间", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, zorder=1)

    # Perturbation delta callout box (AV perturbed - AV sync)
    callout_lines = []
    for key, label in (
        ("delay_effect_on_av", "MUSAN +0.52s 延迟退化"),
        ("occlusion_effect_on_av", "MUSAN 全黑遮挡退化"),
        ("babble_delay_effect_on_av", "Babble +0.52s 延迟退化"),
        ("babble_occlusion_effect_on_av", "Babble 全黑遮挡退化"),
    ):
        if key in summary:
            eff = summary[key]
            lo, hi = eff["ci95_pp"]
            callout_lines.append(f"{label}: {eff['wer_increase_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    if callout_lines:
        ax2.text(
            0.02, 0.03, "\n".join(callout_lines),
            transform=ax2.transAxes, ha="left", va="bottom", fontsize=7.4,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.94},
        )

    n_words = test[conds[0][0]]["ref_words"]
    n_clips = test[conds[0][0]]["clips"]
    fig.suptitle(
        f"Stage 05 拓展 3A：英文 Whisper-Flamingo 受控噪声、音画延迟与嘴部遮挡对比 ({n_clips} 片段, {n_words} 词)",
        fontsize=12.2, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--stage05-ext-dir", type=Path, default=Path("outputs/stage05_ext"))
    parser.add_argument("--out-path", type=Path, default=Path("outputs/stage05_ext/figures/fig_stage05_avsr_comparison.png"))
    args = parser.parse_args()

    summary_path = args.summary_json or _find_latest_summary(args.stage05_ext_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    plot_stage05_comparison(summary, args.out_path)
    print(f"Generated Stage 05 comparison figure at {args.out_path} from {summary_path}")


if __name__ == "__main__":
    main()
