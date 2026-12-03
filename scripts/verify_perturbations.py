"""Automated Stage 02 verification (O(1)-RAM streaming): SNR, clipping, offset lag, occlusion."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def _ffprobe_duration(media_path: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(media_path)],
        capture_output=True, text=True, check=True,
    )
    return float(res.stdout.strip())


def _read_downscaled_window(video_path: Path, start_frame: int, num_frames: int) -> list[np.ndarray]:
    """Read a compact downscaled (160x90) window of frames to keep RAM tiny."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    out = []
    for _ in range(num_frames):
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32))
    cap.release()
    return out


def _read_single_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed reading frame {frame_idx} from {video_path}")
    return fr


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Stage 02 dataset and perturbations.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmark_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/stage02_data"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((args.data_dir / "dataset_index.json").read_text(encoding="utf-8"))

    report = {"clips": [], "all_passed": True}
    demo_strip_done = False

    for clip_dir_str in idx["clips"]:
        clip_dir = Path(clip_dir_str)
        ref = json.loads((clip_dir / "reference.json").read_text(encoding="utf-8"))
        pm = json.loads((clip_dir / "perturbations_manifest.json").read_text(encoding="utf-8"))
        clean_wav = Path(ref["clean_wav"])
        clean_mp4 = Path(ref["clean_mp4"])
        clean_dur = sf.info(str(clean_wav)).duration

        # 1. Audio SNR, clipping & duration checks
        audio_checks = []
        for av in pm["audio_variants"]:
            ap = Path(av["audio_path"])
            dur = sf.info(str(ap)).duration
            snr_err = abs(float(av["measured_snr_db"]) - float(av["target_snr_db"]))
            clipped = int(av["clipped_samples"])
            dur_diff = abs(dur - clean_dur)
            ok = snr_err <= 0.1 and clipped == 0 and dur_diff < 0.005
            if not ok:
                report["all_passed"] = False
            audio_checks.append(
                {
                    "condition_id": av["condition_id"],
                    "target_snr_db": av["target_snr_db"],
                    "measured_snr_db": av["measured_snr_db"],
                    "snr_err_db": round(snr_err, 4),
                    "clipped_samples": clipped,
                    "dur_diff_s": round(dur_diff, 5),
                    "ok": ok,
                }
            )

        # 2. Video offset & occlusion verification
        check_lags = ref["clip_id"] in ("demo_01", "dev_01", "test_01")
        win_start = int(ref["eval_start_s"] * ref["fps"])
        win_len = min(350, max(100, ref["num_frames"] - win_start - 10))
        clean_win = _read_downscaled_window(clean_mp4, win_start, win_len) if check_lags else None

        video_checks = []
        for vv in pm["video_variants"]:
            vp = Path(vv["video_path"])
            vid_dur = _ffprobe_duration(vp)
            if "shift_frames" in vv:
                sh = int(vv["shift_frames"])
                v_ok = abs(vid_dur - clean_dur) < 0.06
                best_lag = None
                if clean_win is not None:
                    p_win = _read_downscaled_window(vp, win_start, win_len)
                    best_mse = float("inf")
                    for lag in range(-32, 33):
                        diffs = []
                        for f in range(40, min(len(clean_win), len(p_win)) - 40, 4):
                            src_f = f - lag
                            if 0 <= src_f < len(clean_win):
                                diffs.append(np.mean((p_win[f] - clean_win[src_f]) ** 2))
                        if diffs:
                            mse = float(np.mean(diffs))
                            if mse < best_mse:
                                best_mse = mse
                                best_lag = lag
                    v_ok = v_ok and (best_lag == sh)
                if not v_ok:
                    report["all_passed"] = False
                video_checks.append(
                    {
                        "condition_id": vv["condition_id"],
                        "expected_shift_frames": sh,
                        "detected_lag_frames": best_lag,
                        "duration_s": round(vid_dur, 3),
                        "ok": v_ok,
                    }
                )
            elif "occlusion_intervals" in vv:
                occ_stds = []
                other_stds = []
                mid_occ_frame = None
                mid_clean_frame = None
                target = vv["target_speaker"]

                for iv in vv["occlusion_intervals"]:
                    f_mid = (iv["start_frame"] + iv["end_frame"]) // 2
                    fr = _read_single_frame(vp, f_mid)
                    half_w = fr.shape[1] // 2
                    tx0, tx1 = (0, half_w) if target == "A" else (half_w, fr.shape[1])
                    ox0, ox1 = (half_w, fr.shape[1]) if target == "A" else (0, half_w)
                    occ_stds.append(float(np.std(fr[:, tx0 + 20 : tx1 - 20])))
                    other_stds.append(float(np.std(fr[:, ox0 + 20 : ox1 - 20])))
                    if mid_occ_frame is None and ref["clip_id"] == "demo_01":
                        mid_occ_frame = fr
                        mid_clean_frame = _read_single_frame(clean_mp4, f_mid)

                v_ok = all(s < 2.0 for s in occ_stds) and all(s > 10.0 for s in other_stds)
                if not v_ok:
                    report["all_passed"] = False
                video_checks.append(
                    {
                        "condition_id": vv["condition_id"],
                        "occluded_half_std": [round(s, 3) for s in occ_stds],
                        "visible_half_std": [round(s, 3) for s in other_stds],
                        "ok": v_ok,
                    }
                )

                if not demo_strip_done and mid_occ_frame is not None and mid_clean_frame is not None:
                    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
                    axes[0].imshow(cv2.cvtColor(mid_clean_frame, cv2.COLOR_BGR2RGB))
                    axes[0].set_title(f"{ref['clip_id']} Clean Frame")
                    axes[0].axis("off")

                    axes[1].imshow(cv2.cvtColor(mid_occ_frame, cv2.COLOR_BGR2RGB))
                    axes[1].set_title(f"{ref['clip_id']} Occluded Speaker {target}")
                    axes[1].axis("off")

                    c_sig, sr = sf.read(str(clean_wav), dtype="float32")
                    n0_sig, _ = sf.read(str(clip_dir / "perturbations" / "audio_snr0db.wav"), dtype="float32")
                    t_axis = np.arange(len(c_sig)) / float(sr)
                    step = max(1, len(c_sig) // 4000)
                    axes[2].plot(t_axis[::step], n0_sig[::step], alpha=0.6, label="0 dB Mix", linewidth=0.6)
                    axes[2].plot(t_axis[::step], c_sig[::step], alpha=0.8, label="Clean", linewidth=0.6)
                    axes[2].set_title(f"{ref['clip_id']} Audio Clean vs 0 dB")
                    axes[2].set_xlabel("Time (s)")
                    axes[2].legend(loc="upper right")

                    fig.tight_layout()
                    fig.savefig(args.out_dir / "perturbation_verify.png", dpi=140)
                    plt.close(fig)
                    demo_strip_done = True

        report["clips"].append(
            {
                "clip_id": ref["clip_id"],
                "split": ref["split"],
                "duration_s": ref["duration_s"],
                "eval_speech_s": ref["total_eval_speech_s"],
                "overlap_s": ref["total_overlap_s"],
                "audio_checks": audio_checks,
                "video_checks": video_checks,
            }
        )

    out_report = args.out_dir / "verification_report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Verification summary -> all_passed:", report["all_passed"], "| report:", out_report)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
