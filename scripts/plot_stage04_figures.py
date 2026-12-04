"""CPU-only plotting for Stage 04 Chinese main-line experiment figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from voice_final.schema import load_json  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STRAT_META = [
    ("pure_audio", "纯音频基线", "#4c566a", "o", "--"),
    ("fixed_fusion", "固定融合 (w=0.55)", "#d95f02", "s", "-."),
    ("dynamic_fusion", "动态融合 (自适应)", "#1b9e77", "^", "-"),
]


def _plot_noise_sweep(summary: dict[str, Any], out_path: Path) -> None:
    test_sp = summary["splits"]["test"]
    conds = ["clean", "snr_10db", "snr_5db", "snr_0db"]
    labels = ["Clean\n(同步)", "10 dB\n(同步)", "5 dB\n(同步)", "0 dB\n(同步)"]
    x = np.arange(len(conds))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)

    # Panel A: CER + micro cpCER
    ax = axes[0]
    cer_vals = [test_sp[c]["pure_audio"]["micro_cer"] * 100.0 for c in conds]
    ax.plot(x, cer_vals, color="#7f7f7f", linestyle=":", marker="D", linewidth=1.6, label="前端 CER (三策略同源)")
    for s_key, s_lbl, col, mk, ls in STRAT_META:
        vals = [test_sp[c][s_key]["micro_cpcer"] * 100.0 for c in conds]
        ax.plot(x, vals, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=f"{s_lbl} cpCER")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("字错率 (%) ↓")
    ax.set_title("(a) 受控测试集噪声扫描：CER 与 cpCER")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: Fixed-identity char attribution accuracy + turn accuracy
    ax = axes[1]
    for s_key, s_lbl, col, mk, ls in STRAT_META:
        vals = [test_sp[c][s_key]["micro_char_acc"] * 100.0 for c in conds]
        ax.plot(x, vals, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=6.5, label=f"{s_lbl} 字级贴对率")
    for s_key, s_lbl, col, _, _ in STRAT_META:
        t_vals = [test_sp[c][s_key]["micro_turn_acc"] * 100.0 for c in conds]
        ax.plot(x, t_vals, color=col, linestyle=":", marker="x", linewidth=1.2, markersize=5, alpha=0.75, label=f"{s_lbl} 轮次贴对率")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("固定身份贴对率 (%) ↑")
    ax.set_ylim(max(50.0, min(test_sp[c]["pure_audio"]["micro_turn_acc"] * 100.0 for c in conds) - 8.0), 102.0)
    ax.set_title("(b) 固定人脸身份字幕贴对率（字级与轮次级）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left", ncol=1)

    # Panel C: Mean visual weight & sync confidence
    ax = axes[2]
    dyn_w = [test_sp[c]["dynamic_fusion"]["mean_visual_weight"] for c in conds]
    fix_w = [test_sp[c]["fixed_fusion"]["mean_visual_weight"] for c in conds]
    sync_c = [test_sp[c]["dynamic_fusion"]["mean_sync_confidence"] for c in conds]
    w_bar = 0.32
    ax.bar(x - w_bar / 2, dyn_w, width=w_bar, color="#1b9e77", alpha=0.88, label="动态融合平均 w_av")
    ax.bar(x + w_bar / 2, sync_c, width=w_bar, color="#386cb0", alpha=0.78, label="独立嘴部同步度 sync_conf")
    ax.plot(x, fix_w, color="#d95f02", linestyle="--", marker="s", linewidth=1.6, label="固定融合权重 (0.55)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("权重 / 同步置信度")
    ax.set_title("(c) 同步噪声音视频融合权重与同步度")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")

    fig.suptitle("Stage 04 Tier-1 Chinese-LiPS Test 噪声强度消融曲线 (n=3 片段, 1,419 参考字)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_video_perturb(summary: dict[str, Any], out_path: Path) -> None:
    test_sp = summary["splits"]["test"]
    conds = [
        "offset_neg1.0s", "offset_neg0.5s", "offset_neg0.3s", "clean",
        "offset_pos0.3s", "offset_pos0.5s", "offset_pos1.0s",
        "occlude_A", "snr_5db+offset_pos0.5s", "snr_5db+occlude_A",
    ]
    labels = [
        "-1.0s", "-0.5s", "-0.3s", "0.0s\n(同步)", "+0.3s", "+0.5s", "+1.0s",
        "遮挡A", "5dB+\n+0.5s", "5dB+\n遮挡A",
    ]
    exp_lags = [-1.0, -0.52, -0.32, 0.0, 0.32, 0.52, 1.0, 0.0, 0.52, 0.0]
    x = np.arange(len(conds))

    fig, axes = plt.subplots(2, 1, figsize=(14.0, 8.2), dpi=180, sharex=True)

    # Top panel: micro cpCER (bars) + micro char acc (overlay or twin? No, keep clean side-by-side subplots or dual clear axes)
    ax = axes[0]
    bw = 0.25
    for idx, (s_key, s_lbl, col, _, _) in enumerate(STRAT_META):
        vals = [test_sp[c][s_key]["micro_cpcer"] * 100.0 for c in conds]
        ax.bar(x + (idx - 1) * bw, vals, width=bw, color=col, alpha=0.88, label=f"{s_lbl} cpCER (%)")
    ax.axvline(6.5, color="#666666", linestyle=":", linewidth=1.2)
    ax.axvline(7.5, color="#666666", linestyle=":", linewidth=1.2)
    ax.set_ylabel("micro cpCER (%) ↓")
    ax.set_title("(a) 音画偏移、遮挡及组合压力下的 cpCER 对比（越低越好）")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9, loc="upper left", ncol=3)

    # Second panel: Char attribution acc + mean w_av + lag tracking
    ax2 = axes[1]
    for s_key, s_lbl, col, mk, ls in STRAT_META:
        vals = [test_sp[c][s_key]["micro_char_acc"] * 100.0 for c in conds]
        ax2.plot(x, vals, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=f"{s_lbl} 字级贴对率 (%)")
    ax2.set_ylabel("固定身份字级贴对率 (%) ↑")
    min_acc = min(test_sp[c][s]["micro_char_acc"] * 100.0 for c in conds for s in ("pure_audio", "fixed_fusion", "dynamic_fusion"))
    ax2.set_ylim(max(40.0, min_acc - 6.0), 102.5)
    ax2.grid(alpha=0.25)

    ax2r = ax2.twinx()
    dyn_w = [test_sp[c]["dynamic_fusion"]["mean_visual_weight"] for c in conds]
    ax2r.bar(x, dyn_w, width=0.45, color="#386cb0", alpha=0.22, label="动态权重均值 w_av (右轴)")
    ax2r.set_ylabel("动态视觉权重均值 w_av")
    ax2r.set_ylim(0.0, 0.72)

    # Annotate measured lag on offset points
    for i, c in enumerate(conds[:7]):
        lag = test_sp[c]["dynamic_fusion"]["mean_best_lag_s"]
        ax2r.text(i, dyn_w[i] + 0.015, f"lag\n{lag:+.2f}s", ha="center", va="bottom", fontsize=7.5, color="#234876")

    ax2.axvline(6.5, color="#666666", linestyle=":", linewidth=1.2)
    ax2.axvline(7.5, color="#666666", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("视频扰动与组合压力条件")
    ax2.set_title("(b) 固定身份字级贴对率、独立同步器延迟测算 (lag) 与动态权重门控响应")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper left", ncol=2, framealpha=0.92)

    fig.suptitle("Stage 04 Tier-1 Test 失同步、局部遮挡与组合压力对比 (n=3 片段)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_external_validation(summary: dict[str, Any], out_path: Path) -> None:
    et_sp = summary["splits"].get("ext_emotiontalk", {})
    tv_sp = summary["splits"].get("ext_talkvid", {})

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=180)
    groups = [
        ("clean", "Clean\n同步"),
        ("synced_noisy", "带噪同步\n(SNR)"),
        ("all_offsets", "音画偏移\n(Offsets)"),
        ("occlude_A", "局部遮挡\n(occlude_A)"),
        ("combo_stress", "组合压力\n(5dB+扰动)"),
    ]
    tv_groups = [
        ("clean", "Clean\n同步"),
        ("synced_noisy", "带噪同步\n(5/0 dB)"),
        ("offset_pos0.5s", "偏移\n(+0.5s)"),
        ("occlude_A", "遮挡\n(occlude_A)"),
        ("combo_stress", "组合压力\n(5dB+扰动)"),
    ]

    for ax, sp_data, g_list, title in [
        (axes[0], et_sp, groups, "(a) EmotionTalk 真实双人互动对话 (et_real_01/02)"),
        (axes[1], tv_sp, tv_groups, "(b) TalkVid 野生网播域对话 (ext_01/02)"),
    ]:
        if not sp_data:
            continue
        valid_g = [(k, lbl) for k, lbl in g_list if k in sp_data and sp_data[k]]
        x = np.arange(len(valid_g))
        bw = 0.25
        max_y = 0.0
        for idx, (s_key, s_lbl, col, _, _) in enumerate(STRAT_META):
            vals = [sp_data[k][s_key]["micro_cpcer"] * 100.0 for k, _ in valid_g]
            max_y = max(max_y, max(vals) if vals else 0.0)
            bars = ax.bar(x + (idx - 1) * bw, vals, width=bw, color=col, alpha=0.88, label=f"{s_lbl} cpCER (%)")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_ylim(0.0, max_y * 1.28)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in valid_g])
        ax.set_ylabel("micro cpCER (%) ↓")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.0, loc="upper center", ncol=3, framealpha=0.92)

    fig.suptitle("Stage 04 Tier-2 外部真实互动对话与跨域验证集对比", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _extract_single_frame_rgb(video_path: Path, timestamp_s: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    target_idx = max(0, int(round(timestamp_s * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _plot_case_studies(case_studies: dict[str, Any], pred_root: Path, out_path: Path) -> None:
    rescue_list = case_studies.get("rescue_units_top20", [])
    fallback_list = case_studies.get("fallback_units_top20", [])
    fail_list = case_studies.get("failure_units_top20", [])

    # Prefer distinct clips/scenarios for the 3 columns
    cases: list[tuple[str, dict[str, Any]]] = []
    if rescue_list:
        cases.append(("案例1：噪声下同步视觉纠偏成功", rescue_list[0]))
    if fallback_list:
        # Prefer fallback case where dynamic_weight actually dropped near zero via desync/occlusion gating
        zero_fb = [x for x in fallback_list if float(x["dynamic_weight"]) < 0.05]
        cases.append(("案例2：受扰下固定退化与动态安全回退", zero_fb[0] if zero_fb else fallback_list[0]))
    if fail_list:
        # Prefer an unrescued unit where dynamic weight was capped < 0.5 despite clean visual signal
        capped = [x for x in fail_list if x["split"] == "test" and x["video_cond"] == "clean" and float(x["dynamic_weight"]) > 0.1]
        et_fails = [x for x in fail_list if x["split"] == "ext_emotiontalk"]
        chosen_fail = capped[0] if capped else (et_fails[0] if et_fails else fail_list[0])
        cases.append(("案例3：系统边界（高置信音频误差压过动态权重）", chosen_fail))

    if not cases:
        return

    fig, axes = plt.subplots(2, len(cases), figsize=(5.4 * len(cases), 8.2), dpi=180, gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.45})
    if len(cases) == 1:
        axes = np.asarray([[axes[0]], [axes[1]]])

    for col_idx, (c_title, item) in enumerate(cases):
        bundle_p = pred_root / item["clip_id"] / f"{item['condition_label']}.json"
        bundle = load_json(bundle_p)
        t_mid = 0.5 * (float(item["start_s"]) + float(item["end_s"]))
        frame_rgb = _extract_single_frame_rgb(Path(bundle["video_path"]), t_mid)

        ax_img = axes[0, col_idx]
        if frame_rgb is not None:
            ax_img.imshow(frame_rgb)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_title(f"{c_title}\n{item['clip_id']} · {item['condition_label']} [{item['start_s']:.2f}-{item['end_s']:.2f}s]", fontsize=10, fontweight="bold")
        txt_box = (
            f"文本: \"{item['text'][:18]}\"\n"
            f"GT={item['gt_speaker']} | 纯音频={item['pure_audio']} | 固定={item['fixed_fusion']} | 动态={item['dynamic_fusion']}"
        )
        ax_img.text(
            0.5, -0.06, txt_box,
            transform=ax_img.transAxes, ha="center", va="top", fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f4f6f9", "edgecolor": "#cbd5e1"},
        )

        # Bottom subplot: Audio scores vs AV scores + weights/factors
        ax_bar = axes[1, col_idx]
        aud_a = float(item["audio_scores"].get("A", 0.0))
        aud_b = float(item["audio_scores"].get("B", 0.0))
        av_a = float(item["av_scores"].get("A", 0.0)) if item.get("av_scores") else 0.0
        av_b = float(item["av_scores"].get("B", 0.0)) if item.get("av_scores") else 0.0

        dy_preds = bundle["strategies"]["dynamic_fusion"]["predictions"]
        dy_u = next((p for p in dy_preds if p["unit_id"] == item["unit_id"]), None)
        fus_a = float(dy_u["fused_scores_by_id"]["A"]) if dy_u else 0.0
        fus_b = float(dy_u["fused_scores_by_id"]["B"]) if dy_u else 0.0

        cats = ["纯音频得分", "视觉相对概率", "动态融合得分"]
        bx = np.arange(len(cats))
        w = 0.30
        ax_bar.bar(bx - w / 2, [aud_a, av_a, fus_a], width=w, color="#1f77b4", label="说话人 A (左)")
        ax_bar.bar(bx + w / 2, [aud_b, av_b, fus_b], width=w, color="#d95f02", label="说话人 B (右)")
        ax_bar.set_xticks(bx)
        ax_bar.set_xticklabels(cats, fontsize=8.5)
        ax_bar.set_ylim(0.0, 1.18)
        ax_bar.set_ylabel("归一化得分")
        fac = item["factors"]
        fb = item.get("fallback_reason") or "active"
        ax_bar.set_title(
            f"w_dyn={item['dynamic_weight']:.2f} (w_fix={item['fixed_weight']:.2f}) | "
            f"sync={fac['sync_confidence']:.2f}, vis={fac['visibility']:.2f}\n原因: {fb}",
            fontsize=8.6,
        )
        ax_bar.grid(axis="y", alpha=0.25)
        ax_bar.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 04 figures from summary tables and case studies.")
    parser.add_argument("--exp-dir", type=Path, default=Path("outputs/stage04_exp"))
    args = parser.parse_args()

    summary = load_json(args.exp_dir / "stage04_summary_tables.json")
    case_studies = load_json(args.exp_dir / "stage04_case_studies.json")
    fig_dir = args.exp_dir / "figures"

    _plot_noise_sweep(summary, fig_dir / "fig1_noise_sweep_test.png")
    _plot_video_perturb(summary, fig_dir / "fig2_video_perturb_test.png")
    _plot_external_validation(summary, fig_dir / "fig3_external_validation.png")
    _plot_case_studies(case_studies, args.exp_dir / "predictions", fig_dir / "fig4_case_studies.png")
    print(f"Generated Stage 04 figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
