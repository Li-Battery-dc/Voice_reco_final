"""Generate Stage 03 single-clip decision timeline & lag-sweep diagnostic plots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import yaml

from voice_final.fusion import (
    build_calibration_identity_mapping,
    calibrate_face_asd_scores,
    run_attribution_strategy,
)
from voice_final.schema import load_json
from voice_final.visual_sync import compute_av_sync_profile

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEV_PATHS = {
    "dev_01": Path("data/benchmark_v1/dev/dev_01"),
    "dev_02": Path("data/benchmark_v1/dev/dev_02"),
}


def _select_best_diagnostic_clip(tuning_path: Path) -> tuple[str, str]:
    """Pick the synced noisy dev clip (snr_5db/0db) where fusion yields largest recovery."""
    data = load_json(tuning_path)
    rows = data.get("dev_condition_rows", [])
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        by_key[(r["clip_id"], r["audio_cond"], r["video_cond"], r["strategy"])] = r

    best_key = ("dev_01", "snr_5db")
    best_gain = -1.0
    for cid in ("dev_01", "dev_02"):
        for acond in ("snr_5db", "snr_0db", "snr_10db"):
            pa = by_key.get((cid, acond, "clean", "pure_audio"))
            dy = by_key.get((cid, acond, "clean", "dynamic_fusion"))
            if pa and dy:
                gain = float(dy["char_attribution_acc"]) - float(pa["char_attribution_acc"])
                if gain > best_gain:
                    best_gain = gain
                    best_key = (cid, acond)
    return best_key


def _draw_track_bars(ax: Any, items: list[dict[str, Any]], y: float, height: float, label_key: str) -> None:
    colors = {"A": "#1f77b4", "B": "#d95f02", "UNK": "#7f7f7f"}
    for it in items:
        s0 = float(it["start_s"])
        dur = max(0.02, float(it["end_s"]) - s0)
        lbl = str(it.get(label_key, "UNK"))
        c = colors.get(lbl, "#7f7f7f")
        ax.broken_barh([(s0, dur)], (y - 0.5 * height, height), facecolors=c, alpha=0.85, edgecolors="white", linewidth=0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Stage 03 timeline and A/V sync diagnostics.")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/stage03_cache"))
    parser.add_argument("--tuning-json", type=Path, default=Path("outputs/stage03_dev/dev_tuning_results.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/fusion_v1.yaml"))
    parser.add_argument("--out-path", type=Path, default=Path("outputs/stage03_dev/stage03_timeline_diagnostic.png"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    clip_id, noisy_acond = _select_best_diagnostic_clip(args.tuning_json)
    clip_dir = DEV_PATHS[clip_id]
    cdir = args.cache_dir / clip_id
    ref = load_json(clip_dir / "reference.json")
    manifest = load_json(clip_dir / "perturbations_manifest.json")

    calib_end_s = float(ref["calib_end_s"])
    calib_turns = [t for t in ref["turns"] if t.get("is_calibration", False)]
    dur_s = float(ref["duration_s"])

    # Load synced noisy condition + clean/offset/occlude variants
    aud_noisy = load_json(cdir / f"audio_{noisy_acond}.json")
    aud_clean = load_json(cdir / "audio_clean.json")
    vis_clean = load_json(cdir / "video_clean_visual.json")
    vis_off = load_json(cdir / "video_offset_pos0.5s_visual.json")
    vis_neg = load_json(cdir / "video_offset_neg0.5s_visual.json")
    vis_pos1 = load_json(cdir / "video_offset_pos1.0s_visual.json")
    vis_occ = load_json(cdir / "video_occlude_A_visual.json")

    av_noisy = load_json(cdir / f"av_{noisy_acond}__clean.json")
    av_off = load_json(cdir / "av_clean__offset_pos0.5s.json")
    av_occ = load_json(cdir / "av_clean__occlude_A.json")

    def _run(aud: dict, vis: dict, av: dict, strat: str):
        mapping = build_calibration_identity_mapping(
            aud["diarization_tracks"],
            calib_end_s=calib_end_s,
            calibration_turns=calib_turns,
            tracks_summary=av.get("tracks_summary"),
            face_asd_frames=av.get("face_asd_frames"),
        )
        cal = calibrate_face_asd_scores(av["face_asd_frames"], mapping)
        sync_prof = compute_av_sync_profile(aud["audio_env"], vis, aud["diarization_tracks"], **cfg["sync"])
        res = run_attribution_strategy(
            aud["transcript_units"],
            aud["diarization_tracks"],
            mapping,
            strategy=strat,
            config=cfg,
            face_asd_frames=av["face_asd_frames"],
            calibrated_asd=cal,
            visual_activity=vis,
            sync_profile=sync_prof,
        )
        return mapping, cal, sync_prof, res

    _, cal_noisy, sync_noisy, res_pa = _run(aud_noisy, vis_clean, av_noisy, "pure_audio")
    _, _, _, res_fix = _run(aud_noisy, vis_clean, av_noisy, "fixed_fusion")
    _, _, _, res_dyn = _run(aud_noisy, vis_clean, av_noisy, "dynamic_fusion")
    _, _, sync_off, res_dyn_off = _run(aud_clean, vis_off, av_off, "dynamic_fusion")
    _, _, sync_occ, res_dyn_occ = _run(aud_clean, vis_occ, av_occ, "dynamic_fusion")

    # Also compute clean and -0.5s/+1.0s sync curves for Panel B
    sync_clean = compute_av_sync_profile(aud_clean["audio_env"], vis_clean, aud_clean["diarization_tracks"], **cfg["sync"])
    sync_neg = compute_av_sync_profile(aud_clean["audio_env"], vis_neg, aud_clean["diarization_tracks"], **cfg["sync"])
    sync_pos1 = compute_av_sync_profile(aud_clean["audio_env"], vis_pos1, aud_clean["diarization_tracks"], **cfg["sync"])

    wav, sr = sf.read(aud_noisy["audio_path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    # Downsample waveform envelope for clean plotting
    step = max(1, len(wav) // 3000)
    wav_t = np.arange(0, len(wav), step) / float(sr)
    wav_v = wav[::step]

    fig = plt.figure(figsize=(14, 13), dpi=160)
    gs = fig.add_gridspec(5, 1, height_ratios=[1.05, 1.2, 1.0, 1.2, 1.55], hspace=0.58)

    # Row 0: Noisy audio waveform + Calib boundary
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(wav_t, wav_v, color="#444444", linewidth=0.5, alpha=0.85)
    ax0.axvline(calib_end_s, color="#222222", linestyle="--", linewidth=1.2, label=f"校准/评测边界 ({calib_end_s:.2f}s)")
    ax0.set_xlim(0.0, dur_s)
    ax0.set_ylabel("波形幅度")
    ax0.set_title(f"Stage 03 决策时间线诊断（{clip_id}, {noisy_acond} + 同步/偏移/遮挡权重对照）", fontsize=12, fontweight="bold")
    ax0.legend(loc="upper right", fontsize=9)
    ax0.grid(alpha=0.25)

    # Row 1: Calibrated LR-ASD scores for A & B
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    idx_a = cal_noisy["indexed"]["A"]
    idx_b = cal_noisy["indexed"]["B"]
    ax1.plot(idx_a["ts"], idx_a["z"], color="#1f77b4", linewidth=0.9, alpha=0.85, label="校准后 ASD z_A (左)")
    ax1.plot(idx_b["ts"], idx_b["z"], color="#d95f02", linewidth=0.9, alpha=0.85, label="校准后 ASD z_B (右)")
    ax1.axhline(0.0, color="#888888", linestyle=":", linewidth=0.8)
    ax1.axvline(calib_end_s, color="#222222", linestyle="--", linewidth=1.0)
    ax1.set_ylabel("LR-ASD z 得分")
    ax1.legend(loc="upper right", ncol=2, fontsize=9)
    ax1.grid(alpha=0.25)

    # Row 2: Dynamic weight w_av comparison across synced, +0.5s offset, and occlude_A
    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    def _pred_series(preds: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for p in preds:
            xs.append(0.5 * (float(p["start_s"]) + float(p["end_s"])))
            ys.append(float(p["visual_weight"]))
        return xs, ys

    xs_n, ys_n = _pred_series(res_dyn["predictions"])
    xs_o, ys_o = _pred_series(res_dyn_off["predictions"])
    xs_c, ys_c = _pred_series(res_dyn_occ["predictions"])
    ax2.plot(xs_n, ys_n, "-o", markersize=2.5, color="#2ca02c", linewidth=1.3, label=f"{noisy_acond} 同步 (均权 {np.mean(ys_n):.3f})")
    ax2.plot(xs_o, ys_o, "--s", markersize=2.2, color="#d62728", linewidth=1.1, label=f"+0.5s 偏移 (均权 {np.mean(ys_o):.3f})")
    ax2.plot(xs_c, ys_c, "-^", markersize=2.2, color="#9467bd", linewidth=1.1, label=f"occlude_A 遮挡 (均权 {np.mean(ys_c):.3f})")
    occ_var = [v for v in manifest["video_variants"] if v["condition_id"] == "occlude_A"][0]
    for idx_i, iv in enumerate(occ_var["occlusion_intervals"]):
        ax2.axvspan(iv["start_s"], iv["end_s"], color="#9467bd", alpha=0.14, label="A 被遮挡区间" if idx_i == 0 else None)
    ax2.set_ylim(-0.04, 0.90)
    ax2.set_ylabel("动态视觉权重 w_av")
    ax2.legend(loc="upper right", ncol=4, fontsize=8.5)
    ax2.grid(alpha=0.25)

    # Row 3: GT vs pure_audio vs fixed_fusion vs dynamic_fusion attribution bars
    ax3 = fig.add_subplot(gs[3], sharex=ax0)
    gt_items = [{"start_s": t["start_s"], "end_s": t["end_s"], "speaker_id": t["speaker_id"]} for t in ref["turns"]]
    map_audio_disp = {m["speaker_id"]: m["display_id"] for m in build_calibration_identity_mapping(
        aud_noisy["diarization_tracks"], calib_end_s=calib_end_s, calibration_turns=calib_turns
    ) if m.get("speaker_id")}
    py_items = [
        {"start_s": t["start_s"], "end_s": t["end_s"], "disp": map_audio_disp.get(t["speaker_id"], "UNK")}
        for t in aud_noisy["diarization_tracks"]
        if t["track_type"] == "exclusive"
    ]
    _draw_track_bars(ax3, res_dyn["predictions"], 1.0, 0.6, "display_id")
    _draw_track_bars(ax3, res_fix["predictions"], 2.0, 0.6, "display_id")
    _draw_track_bars(ax3, res_pa["predictions"], 3.0, 0.6, "display_id")
    _draw_track_bars(ax3, py_items, 4.0, 0.6, "disp")
    _draw_track_bars(ax3, gt_items, 5.0, 0.6, "speaker_id")
    ax3.set_yticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax3.set_yticklabels(["动态融合", "固定融合", "纯音频基线", "pyannote 互斥", "参考真值 GT"])
    ax3.set_ylim(0.4, 5.6)
    ax3.set_xlabel("时间 (秒)   [蓝色: A (左) | 橙色: B (右) | 灰色: UNK]")
    ax3.grid(axis="x", alpha=0.25)

    # Panel B (Row 4): Lag cross-correlation curves showing lag peak shift under offsets
    ax4 = fig.add_subplot(gs[4])
    lags_s = sync_clean["lags_s"]
    curves = [
        ("clean 同步", sync_clean["clip_summary"], "#2ca02c", "-"),
        ("offset -0.5s (画面提前)", sync_neg["clip_summary"], "#1f77b4", "--"),
        ("offset +0.5s (画面滞后)", sync_off["clip_summary"], "#d62728", "-."),
        ("offset +1.0s (画面滞后)", sync_pos1["clip_summary"], "#9467bd", ":"),
    ]
    for label, cs, col, ls in curves:
        ax4.plot(
            lags_s,
            cs["combined_curve"],
            color=col,
            linestyle=ls,
            linewidth=1.5,
            label=f"{label} (峰 {cs['best_lag_s']:+.2f}s, sync={cs['sync_confidence']:.2f})",
        )
    ax4.axvspan(-float(cfg["sync"]["lag_tol_s"]), float(cfg["sync"]["lag_tol_s"]), color="#2ca02c", alpha=0.10, label="零延迟容差带")
    ax4.axvline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    all_y = [float(v) for _, cs, _, _ in curves for v in cs["combined_curve"]]
    y_min = min(-0.16, min(all_y) - 0.03)
    y_max = max(0.22, max(all_y) + 0.11)
    ax4.set_ylim(y_min, y_max)
    ax4.set_xlabel("视听相对延迟 lag (秒) [corr(A_t, V_{t+k})]")
    ax4.set_ylabel("独立音画相关性")
    ax4.set_title("独立嘴部运动-语音包络互相关滞后曲线（仅由音频与嘴部像素差驱动，不依赖 LR-ASD）", fontsize=11, pad=8)
    ax4.legend(loc="upper center", ncol=3, fontsize=8.5, framealpha=0.92)
    ax4.grid(alpha=0.25)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved diagnostic plot -> {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
