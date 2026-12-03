"""Extract and cache ASR, diarization, audio envelope, face tracks, mouth motion, and LR-ASD scores."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from voice_final.asd_lrasd import detect_video_face_tracks, score_lrasd_from_tracks
from voice_final.asr_qwen import run_qwen_asr_and_align
from voice_final.diarize_pyannote import run_pyannote_diarization
from voice_final.schema import get_peak_rss_mb, load_json, save_json
from voice_final.visual_sync import extract_audio_envelope_25fps, extract_visual_mouth_activity

CLIP_DIRS = {
    "dev_01": Path("data/benchmark_v1/dev/dev_01"),
    "dev_02": Path("data/benchmark_v1/dev/dev_02"),
    "demo_et_01": Path("data/benchmark_v1/demo_real/demo_et_01"),
}

DEV_AUDIO_CONDS = ["clean", "snr_10db", "snr_5db", "snr_0db"]
DEV_VIDEO_CONDS = [
    "clean",
    "offset_neg1.0s",
    "offset_neg0.5s",
    "offset_neg0.3s",
    "offset_pos0.3s",
    "offset_pos0.5s",
    "offset_pos1.0s",
    "occlude_A",
]
DEV_AV_PAIRS = [
    ("clean", "clean"),
    ("snr_10db", "clean"),
    ("snr_5db", "clean"),
    ("snr_0db", "clean"),
    ("clean", "offset_neg1.0s"),
    ("clean", "offset_neg0.5s"),
    ("clean", "offset_neg0.3s"),
    ("clean", "offset_pos0.3s"),
    ("clean", "offset_pos0.5s"),
    ("clean", "offset_pos1.0s"),
    ("clean", "occlude_A"),
    ("snr_5db", "offset_pos0.5s"),
    ("snr_5db", "occlude_A"),
]

DEMO_ET_AUDIO_CONDS = ["clean", "snr_5db"]
DEMO_ET_VIDEO_CONDS = ["clean", "offset_pos0.5s", "occlude_A"]
DEMO_ET_AV_PAIRS = [
    ("clean", "clean"),
    ("snr_5db", "clean"),
    ("clean", "offset_pos0.5s"),
    ("clean", "occlude_A"),
]


def _resolve_clip_paths(clip_id: str) -> tuple[dict[str, Path], dict[str, Path], int]:
    clip_dir = CLIP_DIRS[clip_id]
    ref = load_json(clip_dir / "reference.json")
    manifest = load_json(clip_dir / "perturbations_manifest.json")

    audio_map: dict[str, Path] = {"clean": Path(ref["clean_wav"])}
    for av in manifest.get("audio_variants", []):
        audio_map[av["condition_id"]] = Path(av["audio_path"])

    video_map: dict[str, Path] = {"clean": Path(ref["clean_mp4"])}
    for vv in manifest.get("video_variants", []):
        video_map[vv["condition_id"]] = Path(vv["video_path"])

    return audio_map, video_map, int(ref["num_frames"])


def verify_lrasd_parity(cached_av_path: Path, stage01_bundle_path: Path) -> dict[str, Any]:
    """Confirm decoupled detect+score reproduces Stage 01 raw logits within GPU float tolerance."""
    import numpy as np

    cached = load_json(cached_av_path)
    bundle = load_json(stage01_bundle_path)
    ref_map = {(int(r["track_id"]), int(r["frame_idx"])): float(r["asd_score"]) for r in bundle["face_asd_frames"]}
    new_map = {(int(r["track_id"]), int(r["frame_idx"])): float(r["asd_score"]) for r in cached["face_asd_frames"]}

    common = sorted(set(ref_map.keys()) & set(new_map.keys()))
    ref_arr = np.asarray([ref_map[k] for k in common], dtype=np.float64)
    new_arr = np.asarray([new_map[k] for k in common], dtype=np.float64)
    diffs = np.abs(new_arr - ref_arr)
    mean_diff = float(np.mean(diffs)) if len(diffs) else float("inf")
    max_diff = float(np.max(diffs)) if len(diffs) else float("inf")
    corr = float(np.corrcoef(ref_arr, new_arr)[0, 1]) if len(common) > 1 else 0.0
    res = {
        "ref_count": len(ref_map),
        "new_count": len(new_map),
        "common_count": len(common),
        "mean_abs_diff": round(mean_diff, 6),
        "max_abs_diff": round(max_diff, 6),
        "pearson_r": round(corr, 8),
        "passed": (
            (len(ref_map) == len(new_map) == len(common))
            and (mean_diff < 1e-3)
            and (max_diff < 5e-3)
            and (corr > 0.99999)
        ),
    }
    if not res["passed"]:
        raise AssertionError(f"LR-ASD decoupled parity failed: {res}")
    return res


def extract_for_clip(
    clip_id: str,
    cache_root: Path,
    *,
    device: str = "cuda:0",
    skip_existing: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    audio_map, video_map, num_frames = _resolve_clip_paths(clip_id)
    out_dir = cache_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if clip_id == "demo_et_01":
        audio_conds, video_conds, av_pairs = DEMO_ET_AUDIO_CONDS, DEMO_ET_VIDEO_CONDS, DEMO_ET_AV_PAIRS
    else:
        audio_conds, video_conds, av_pairs = DEV_AUDIO_CONDS, DEV_VIDEO_CONDS, DEV_AV_PAIRS

    stats: dict[str, Any] = {"clip_id": clip_id, "audio": {}, "video": {}, "av": {}}

    # 1. Audio caches: ASR + ForcedAligner + pyannote + 25fps audio envelope
    for acond in audio_conds:
        wav_path = audio_map[acond]
        cache_file = out_dir / f"audio_{acond}.json"
        if skip_existing and cache_file.exists():
            print(f"[{clip_id}] skip existing {cache_file}", flush=True)
            stats["audio"][acond] = {"status": "cached"}
            continue

        print(f"[{clip_id}] extracting audio ({acond}): {wav_path}", flush=True)
        asr_res = run_qwen_asr_and_align(wav_path, language="Chinese", device=device)
        diar_res = run_pyannote_diarization(wav_path, device=device, num_speakers=2)
        env_res = extract_audio_envelope_25fps(wav_path, fps=25, target_num_frames=num_frames)
        payload = {
            "clip_id": clip_id,
            "audio_condition": acond,
            "audio_path": str(wav_path),
            "transcript_units": asr_res["transcript_units"],
            "full_text": asr_res["full_text"],
            "char_alignments": asr_res["char_alignments"],
            "diarization_tracks": diar_res["diarization_tracks"],
            "audio_env": env_res,
            "model_versions": {**asr_res["model_versions"], **diar_res["model_versions"]},
            "metrics": {"asr": asr_res["metrics"], "diarization": diar_res["metrics"]},
        }
        save_json(payload, cache_file)
        stats["audio"][acond] = {
            "status": "computed",
            "units": len(asr_res["transcript_units"]),
            "diar_tracks": len(diar_res["diarization_tracks"]),
            "asr_peak_gpu_mb": asr_res["metrics"].get("asr_peak_gpu_mem_mb"),
            "diar_peak_gpu_mb": diar_res["metrics"].get("peak_gpu_mem_mb"),
        }

    # 2. Video caches: S3FD tracking + 112x112 crops NPZ + independent mouth ROI activity
    for vcond in video_conds:
        mp4_path = video_map[vcond]
        tracks_file = out_dir / f"video_{vcond}_tracks.json"
        crops_file = out_dir / f"video_{vcond}_crops.npz"
        visual_file = out_dir / f"video_{vcond}_visual.json"

        if skip_existing and tracks_file.exists() and crops_file.exists() and visual_file.exists():
            print(f"[{clip_id}] skip existing video ({vcond})", flush=True)
            stats["video"][vcond] = {"status": "cached"}
            continue

        print(f"[{clip_id}] detecting faces & extracting mouth ROI ({vcond}): {mp4_path}", flush=True)
        tracks_res = detect_video_face_tracks(mp4_path, crops_npz_path=crops_file, device=device)
        save_json(tracks_res, tracks_file)
        vis_res = extract_visual_mouth_activity(mp4_path, tracks_res, fps=25)
        save_json(vis_res, visual_file)
        stats["video"][vcond] = {
            "status": "computed",
            "num_tracks": len(tracks_res["tracks"]),
            "sfd_peak_gpu_mb": tracks_res["metrics"].get("peak_gpu_mem_mb"),
        }

    # 3. Paired LR-ASD scoring on pre-extracted face track crops
    for acond, vcond in av_pairs:
        av_file = out_dir / f"av_{acond}__{vcond}.json"
        if skip_existing and av_file.exists():
            print(f"[{clip_id}] skip existing {av_file}", flush=True)
            stats["av"][f"{acond}__{vcond}"] = {"status": "cached"}
            continue

        tracks_res = load_json(out_dir / f"video_{vcond}_tracks.json")
        crops_file = out_dir / f"video_{vcond}_crops.npz"
        wav_path = audio_map[acond]
        print(f"[{clip_id}] scoring LR-ASD ({acond} x {vcond})", flush=True)
        asd_res = score_lrasd_from_tracks(tracks_res, wav_path, crops_npz_path=crops_file, device=device)
        payload = {
            "clip_id": clip_id,
            "audio_condition": acond,
            "video_condition": vcond,
            **asd_res,
        }
        save_json(payload, av_file)
        stats["av"][f"{acond}__{vcond}"] = {
            "status": "computed",
            "face_frames": len(asd_res["face_asd_frames"]),
            "asd_peak_gpu_mb": asd_res["metrics"].get("peak_gpu_mem_mb"),
        }

    stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
    stats["peak_rss_mb"] = get_peak_rss_mb()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache Stage 03 dev & demo_et_01 features.")
    parser.add_argument("--clips", nargs="+", default=["dev_01", "dev_02", "demo_et_01"], choices=sorted(CLIP_DIRS.keys()))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/stage03_cache"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--skip-parity-check", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary: dict[str, Any] = {"clips": {}, "parity_check": None}
    for cid in args.clips:
        summary["clips"][cid] = extract_for_clip(
            cid,
            args.cache_dir,
            device=args.device,
            skip_existing=not args.no_skip_existing,
        )

    stage01_bundle = Path("outputs/stage01_mvp/demo_et_01_bundle.json")
    demo_av_cache = args.cache_dir / "demo_et_01" / "av_clean__clean.json"
    if not args.skip_parity_check and stage01_bundle.exists() and demo_av_cache.exists():
        summary["parity_check"] = verify_lrasd_parity(demo_av_cache, stage01_bundle)
        print(f"[parity] demo_et_01 LR-ASD check: {summary['parity_check']}", flush=True)

    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    summary["peak_rss_mb"] = get_peak_rss_mb()

    summary_path = args.cache_dir / "extraction_summary.json"
    if summary_path.exists():
        prev = load_json(summary_path)
        merged_clips = {**prev.get("clips", {}), **summary["clips"]}
        summary["clips"] = merged_clips
        if summary["parity_check"] is None:
            summary["parity_check"] = prev.get("parity_check")
    save_json(summary, summary_path)
    print(f"Saved cache summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
