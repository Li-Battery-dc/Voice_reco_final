"""Build EmotionTalk real-dialogue clips, streaming perturbations, and automated checks."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import yaml

from voice_final.emotiontalk_builder import build_emotiontalk_clips
from voice_final.perturbations import (
    generate_audio_noise_variant,
    generate_video_occlusion_variant,
    generate_video_offset_variant,
)


def _read_downscaled_window(video_path: Path, start_frame: int, num_frames: int) -> list[np.ndarray]:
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
    parser = argparse.ArgumentParser(description="Build & verify EmotionTalk real-dialogue clips and perturbations.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_v1.yaml"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/benchmark_v1"))
    parser.add_argument("--verify-dir", type=Path, default=Path("outputs/stage02_data"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    et_manifest = json.loads((args.raw_root / "emotiontalk" / "emotiontalk_manifest.json").read_text(encoding="utf-8"))
    fps = int(cfg["fps"])
    sr = int(cfg["sample_rate"])
    base_seed = int(cfg["seed"]) + 9000

    specs = [
        {"clip_id": "demo_et_01", "split": "demo_real", "conv_id": "G00001_02", "max_duration_s": 88.0},
        {"clip_id": "et_real_01", "split": "ext_emotiontalk", "conv_id": "G00001_07", "max_duration_s": 94.0},
        {"clip_id": "et_real_02", "split": "ext_emotiontalk", "conv_id": "G00001_08", "max_duration_s": 96.0},
    ]

    refs = build_emotiontalk_clips(
        specs,
        raw_root=args.raw_root / "emotiontalk",
        out_dir=args.out_dir,
        source_sha=et_manifest["sha"],
        fps=fps,
        sr=sr,
    )

    musan_root = args.raw_root / "musan_noise"
    noise_map = {
        "demo_real": cfg["musan_noise_by_split"]["demo"],
        "ext_emotiontalk": cfg["musan_noise_by_split"]["ext_talkvid"],
    }

    report = {"clips": [], "all_passed": True}
    demo_strip_done = False

    for c_idx, ref in enumerate(refs):
        split = ref["split"]
        clip_id = ref["clip_id"]
        clip_dir = Path(ref["clean_wav"]).parent
        pdir = clip_dir / "perturbations"
        pdir.mkdir(parents=True, exist_ok=True)

        clean_wav = Path(ref["clean_wav"])
        clean_mp4 = Path(ref["clean_mp4"])
        clean_dur = sf.info(str(clean_wav)).duration
        noise_rel = noise_map[split][c_idx % len(noise_map[split])]
        noise_wav = musan_root / noise_rel

        audio_variants = []
        audio_checks = []
        for s_idx, snr_db in enumerate([10.0, 5.0, 0.0]):
            out_wav = pdir / f"audio_snr{int(snr_db)}db.wav"
            av = generate_audio_noise_variant(
                clean_wav,
                ref["turns"],
                noise_wav,
                out_wav,
                target_snr_db=snr_db,
                seed=base_seed + c_idx * 100 + s_idx,
            )
            av["noise_repo_path"] = noise_rel
            audio_variants.append(av)
            dur = sf.info(str(out_wav)).duration
            snr_err = abs(av["measured_snr_db"] - snr_db)
            ok = snr_err <= 0.1 and av["clipped_samples"] == 0 and abs(dur - clean_dur) < 0.005
            if not ok:
                report["all_passed"] = False
            audio_checks.append(
                {
                    "condition_id": av["condition_id"],
                    "measured_snr_db": av["measured_snr_db"],
                    "snr_err_db": round(snr_err, 4),
                    "clipped_samples": av["clipped_samples"],
                    "ok": ok,
                }
            )

        offset_list = [-1.0, -0.5, -0.3, 0.3, 0.5, 1.0] if split == "demo_real" else [-0.5, 0.5, 1.0]
        video_variants = []
        video_checks = []

        win_start = int(ref["eval_start_s"] * fps)
        win_len = min(320, max(100, ref["num_frames"] - win_start - 10))
        clean_win = _read_downscaled_window(clean_mp4, win_start, win_len) if split == "demo_real" else None

        for off in offset_list:
            tag = f"video_offset_{'pos' if off >= 0 else 'neg'}{abs(off):.1f}s.mp4"
            vv = generate_video_offset_variant(clean_mp4, clean_wav, pdir / tag, nominal_offset_s=off, fps=fps)
            video_variants.append(vv)

            best_lag = None
            v_ok = True
            if clean_win is not None:
                p_win = _read_downscaled_window(Path(vv["video_path"]), win_start, win_len)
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
                v_ok = best_lag == vv["shift_frames"]
            if not v_ok:
                report["all_passed"] = False
            video_checks.append(
                {
                    "condition_id": vv["condition_id"],
                    "expected_shift_frames": vv["shift_frames"],
                    "detected_lag_frames": best_lag,
                    "ok": v_ok,
                }
            )

        occ_meta = generate_video_occlusion_variant(
            clean_mp4, clean_wav, ref["turns"], pdir / "video_occlude_A.mp4", target_speaker="A", num_turns=2, fps=fps
        )
        video_variants.append(occ_meta)
        occ_stds, other_stds = [], []
        mid_occ, mid_clean = None, None
        for iv in occ_meta["occlusion_intervals"]:
            f_mid = (iv["start_frame"] + iv["end_frame"]) // 2
            fr = _read_single_frame(Path(occ_meta["video_path"]), f_mid)
            occ_stds.append(float(np.std(fr[:, 20:620])))
            other_stds.append(float(np.std(fr[:, 660:1260])))
            if mid_occ is None and split == "demo_real":
                mid_occ = fr
                mid_clean = _read_single_frame(clean_mp4, f_mid)
        v_ok = all(s < 2.0 for s in occ_stds) and all(s > 10.0 for s in other_stds)
        if not v_ok:
            report["all_passed"] = False
        video_checks.append(
            {
                "condition_id": occ_meta["condition_id"],
                "occluded_half_std": [round(s, 3) for s in occ_stds],
                "visible_half_std": [round(s, 3) for s in other_stds],
                "ok": v_ok,
            }
        )

        if not demo_strip_done and mid_occ is not None and mid_clean is not None:
            args.verify_dir.mkdir(parents=True, exist_ok=True)
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            axes[0].imshow(cv2.cvtColor(mid_clean, cv2.COLOR_BGR2RGB))
            axes[0].set_title(f"{clip_id} ({ref['source_conversation']}) Clean")
            axes[0].axis("off")

            axes[1].imshow(cv2.cvtColor(mid_occ, cv2.COLOR_BGR2RGB))
            axes[1].set_title(f"{clip_id} Occluded Speaker A")
            axes[1].axis("off")

            c_sig, _ = sf.read(str(clean_wav), dtype="float32")
            n0_sig, _ = sf.read(str(pdir / "audio_snr0db.wav"), dtype="float32")
            t_ax = np.arange(len(c_sig)) / float(sr)
            step = max(1, len(c_sig) // 4000)
            axes[2].plot(t_ax[::step], n0_sig[::step], alpha=0.6, label="0 dB Mix", linewidth=0.6)
            axes[2].plot(t_ax[::step], c_sig[::step], alpha=0.8, label="Clean", linewidth=0.6)
            axes[2].set_title(f"{clip_id} Clean vs 0 dB")
            axes[2].set_xlabel("Time (s)")
            axes[2].legend(loc="upper right")

            fig.tight_layout()
            fig.savefig(args.verify_dir / "emotiontalk_verify.png", dpi=140)
            plt.close(fig)
            demo_strip_done = True

        pm = {"clip_id": clip_id, "split": split, "audio_variants": audio_variants, "video_variants": video_variants}
        (clip_dir / "perturbations_manifest.json").write_text(json.dumps(pm, ensure_ascii=False, indent=2), encoding="utf-8")
        report["clips"].append({"clip_id": clip_id, "split": split, "audio_checks": audio_checks, "video_checks": video_checks})
        gc.collect()

    out_rep = args.verify_dir / "emotiontalk_verification_report.json"
    out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EmotionTalk verification -> all_passed:", report["all_passed"], "| report:", out_rep)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
