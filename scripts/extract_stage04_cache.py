"""Extract and cache Stage 04 test & external validation features (GPU-heavy, Colab-ready)."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

from voice_final.asd_lrasd import detect_video_face_tracks, score_lrasd_from_tracks
from voice_final.asr_qwen import run_qwen_asr_and_align
from voice_final.diarize_pyannote import run_pyannote_diarization
from voice_final.schema import get_peak_rss_mb, load_json, save_json
from voice_final.visual_sync import extract_audio_envelope_25fps, extract_visual_mouth_activity

CLIP_SPECS: dict[str, dict[str, Any]] = {
    "test_01": {
        "dir": Path("data/benchmark_v1/test/test_01"),
        "split": "test",
        "audio_conds": ["clean", "snr_10db", "snr_5db", "snr_0db"],
        "video_conds": [
            "clean",
            "offset_neg1.0s",
            "offset_neg0.5s",
            "offset_neg0.3s",
            "offset_pos0.3s",
            "offset_pos0.5s",
            "offset_pos1.0s",
            "occlude_A",
        ],
        "av_pairs": [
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
        ],
    },
    "test_02": {
        "dir": Path("data/benchmark_v1/test/test_02"),
        "split": "test",
    },
    "test_03": {
        "dir": Path("data/benchmark_v1/test/test_03"),
        "split": "test",
    },
    "et_real_01": {
        "dir": Path("data/benchmark_v1/ext_emotiontalk/et_real_01"),
        "split": "ext_emotiontalk",
        "audio_conds": ["clean", "snr_10db", "snr_5db", "snr_0db"],
        "video_conds": [
            "clean",
            "offset_neg0.5s",
            "offset_pos0.5s",
            "offset_pos1.0s",
            "occlude_A",
        ],
        "av_pairs": [
            ("clean", "clean"),
            ("snr_10db", "clean"),
            ("snr_5db", "clean"),
            ("snr_0db", "clean"),
            ("clean", "offset_neg0.5s"),
            ("clean", "offset_pos0.5s"),
            ("clean", "offset_pos1.0s"),
            ("clean", "occlude_A"),
            ("snr_5db", "offset_pos0.5s"),
            ("snr_5db", "occlude_A"),
        ],
    },
    "et_real_02": {
        "dir": Path("data/benchmark_v1/ext_emotiontalk/et_real_02"),
        "split": "ext_emotiontalk",
    },
    "ext_01": {
        "dir": Path("data/benchmark_v1/ext_talkvid/ext_01"),
        "split": "ext_talkvid",
        "audio_conds": ["clean", "snr_5db", "snr_0db"],
        "video_conds": ["clean", "offset_pos0.5s", "occlude_A"],
        "av_pairs": [
            ("clean", "clean"),
            ("snr_5db", "clean"),
            ("snr_0db", "clean"),
            ("clean", "offset_pos0.5s"),
            ("clean", "occlude_A"),
            ("snr_5db", "offset_pos0.5s"),
            ("snr_5db", "occlude_A"),
        ],
    },
    "ext_02": {
        "dir": Path("data/benchmark_v1/ext_talkvid/ext_02"),
        "split": "ext_talkvid",
    },
}

# Copy split templates cleanly
for _cid, _tmpl in [
    ("test_02", "test_01"),
    ("test_03", "test_01"),
    ("et_real_02", "et_real_01"),
    ("ext_02", "ext_01"),
]:
    CLIP_SPECS[_cid]["audio_conds"] = list(CLIP_SPECS[_tmpl]["audio_conds"])
    CLIP_SPECS[_cid]["video_conds"] = list(CLIP_SPECS[_tmpl]["video_conds"])
    CLIP_SPECS[_cid]["av_pairs"] = list(CLIP_SPECS[_tmpl]["av_pairs"])

DEFAULT_CLIPS = ["test_01", "test_02", "test_03", "et_real_01", "et_real_02", "ext_01", "ext_02"]


def _atomic_save_json(data: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_json(data, tmp)
    os.replace(tmp, path)


def _get_env_metadata(device: str) -> dict[str, Any]:
    gpu_name = None
    gpu_vram_gb = None
    if device.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        gpu_name = props.name
        gpu_vram_gb = round(props.total_memory / (1024.0 ** 3), 2)
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": device,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
    }


def _resolve_clip_paths(clip_id: str) -> tuple[dict[str, Path], dict[str, Path], int]:
    clip_dir = CLIP_SPECS[clip_id]["dir"]
    ref = load_json(clip_dir / "reference.json")
    manifest = load_json(clip_dir / "perturbations_manifest.json")

    audio_map: dict[str, Path] = {"clean": Path(ref["clean_wav"])}
    for av in manifest.get("audio_variants", []):
        audio_map[av["condition_id"]] = Path(av["audio_path"])

    video_map: dict[str, Path] = {"clean": Path(ref["clean_mp4"])}
    for vv in manifest.get("video_variants", []):
        video_map[vv["condition_id"]] = Path(vv["video_path"])

    return audio_map, video_map, int(ref["num_frames"])


def expected_clip_filenames(clip_id: str) -> list[str]:
    spec = CLIP_SPECS[clip_id]
    files = [f"audio_{ac}.json" for ac in spec["audio_conds"]]
    for vc in spec["video_conds"]:
        files.append(f"video_{vc}_tracks.json")
        files.append(f"video_{vc}_visual.json")
    for ac, vc in spec["av_pairs"]:
        files.append(f"av_{ac}__{vc}.json")
    return files


def extract_for_clip(
    clip_id: str,
    cache_root: Path,
    *,
    device: str = "cuda:0",
    skip_existing: bool = True,
    delete_crops_after_clip: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = CLIP_SPECS[clip_id]
    audio_conds: list[str] = spec["audio_conds"]
    video_conds: list[str] = spec["video_conds"]
    av_pairs: list[tuple[str, str]] = spec["av_pairs"]

    audio_map, video_map, num_frames = _resolve_clip_paths(clip_id)
    out_dir = cache_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = cache_root / "progress.json"

    stats: dict[str, Any] = {
        "clip_id": clip_id,
        "split": spec["split"],
        "audio": {},
        "video": {},
        "av": {},
        "model_versions": {},
    }

    # 1. Audio caches: Qwen3-ASR + ForcedAligner + pyannote Community-1 + 25fps envelope
    t_aud0 = time.perf_counter()
    for idx, acond in enumerate(audio_conds, start=1):
        wav_path = audio_map[acond]
        cache_file = out_dir / f"audio_{acond}.json"
        if skip_existing and cache_file.exists():
            print(f"[{clip_id}] skip existing {cache_file}", flush=True)
            stats["audio"][acond] = {"status": "cached"}
            continue

        _atomic_save_json(
            {"clip_id": clip_id, "step": "audio", "item": acond, "idx": idx, "total": len(audio_conds)},
            progress_file,
        )
        print(f"[{clip_id}] audio ({idx}/{len(audio_conds)} {acond}): {wav_path}", flush=True)
        asr_res = run_qwen_asr_and_align(wav_path, language="Chinese", device=device)
        diar_res = run_pyannote_diarization(wav_path, device=device, num_speakers=2)
        env_res = extract_audio_envelope_25fps(wav_path, fps=25, target_num_frames=num_frames)
        model_vers = {**asr_res["model_versions"], **diar_res["model_versions"]}
        stats["model_versions"].update(model_vers)

        payload = {
            "clip_id": clip_id,
            "audio_condition": acond,
            "audio_path": str(wav_path),
            "transcript_units": asr_res["transcript_units"],
            "full_text": asr_res["full_text"],
            "char_alignments": asr_res["char_alignments"],
            "diarization_tracks": diar_res["diarization_tracks"],
            "audio_env": env_res,
            "model_versions": model_vers,
            "metrics": {"asr": asr_res["metrics"], "diarization": diar_res["metrics"]},
        }
        _atomic_save_json(payload, cache_file)
        stats["audio"][acond] = {
            "status": "computed",
            "units": len(asr_res["transcript_units"]),
            "diar_tracks": len(diar_res["diarization_tracks"]),
            "asr_peak_gpu_mb": asr_res["metrics"].get("asr_peak_gpu_mem_mb"),
            "align_peak_gpu_mb": asr_res["metrics"].get("align_peak_gpu_mem_mb"),
            "diar_peak_gpu_mb": diar_res["metrics"].get("peak_gpu_mem_mb"),
        }
    stats["audio_elapsed_s"] = round(time.perf_counter() - t_aud0, 2)

    # 2. Video caches: S3FD tracking + 112x112 crops NPZ + independent mouth ROI activity
    t_vid0 = time.perf_counter()
    for idx, vcond in enumerate(video_conds, start=1):
        mp4_path = video_map[vcond]
        tracks_file = out_dir / f"video_{vcond}_tracks.json"
        crops_file = out_dir / f"video_{vcond}_crops.npz"
        visual_file = out_dir / f"video_{vcond}_visual.json"

        need_av_for_vcond = any(
            not (out_dir / f"av_{ac}__{vc}.json").exists()
            for ac, vc in av_pairs
            if vc == vcond
        )
        need_crops = need_av_for_vcond or (not delete_crops_after_clip)

        if (
            skip_existing
            and tracks_file.exists()
            and visual_file.exists()
            and (crops_file.exists() or not need_crops)
        ):
            print(f"[{clip_id}] skip existing video ({vcond})", flush=True)
            stats["video"][vcond] = {"status": "cached"}
            continue

        _atomic_save_json(
            {"clip_id": clip_id, "step": "video", "item": vcond, "idx": idx, "total": len(video_conds)},
            progress_file,
        )
        print(f"[{clip_id}] video ({idx}/{len(video_conds)} {vcond}): {mp4_path}", flush=True)
        tracks_res = detect_video_face_tracks(mp4_path, crops_npz_path=crops_file, device=device)
        _atomic_save_json(tracks_res, tracks_file)
        vis_res = extract_visual_mouth_activity(mp4_path, tracks_res, fps=25)
        _atomic_save_json(vis_res, visual_file)
        stats["model_versions"].update(
            {k: v for k, v in tracks_res.get("model_versions", {}).items() if k != "asd_weight"}
        )
        stats["video"][vcond] = {
            "status": "computed",
            "num_tracks": len(tracks_res["tracks"]),
            "sfd_peak_gpu_mb": tracks_res["metrics"].get("peak_gpu_mem_mb"),
        }
    stats["video_elapsed_s"] = round(time.perf_counter() - t_vid0, 2)

    # 3. Paired LR-ASD scoring on pre-extracted face track crops
    t_av0 = time.perf_counter()
    for idx, (acond, vcond) in enumerate(av_pairs, start=1):
        av_file = out_dir / f"av_{acond}__{vcond}.json"
        if skip_existing and av_file.exists():
            print(f"[{clip_id}] skip existing {av_file}", flush=True)
            stats["av"][f"{acond}__{vcond}"] = {"status": "cached"}
            continue

        _atomic_save_json(
            {"clip_id": clip_id, "step": "av", "item": f"{acond}__{vcond}", "idx": idx, "total": len(av_pairs)},
            progress_file,
        )
        tracks_res = load_json(out_dir / f"video_{vcond}_tracks.json")
        crops_file = out_dir / f"video_{vcond}_crops.npz"
        if not crops_file.exists():
            print(f"[{clip_id}] rebuilding missing {crops_file.name} for {vcond}", flush=True)
            tracks_res = detect_video_face_tracks(video_map[vcond], crops_npz_path=crops_file, device=device)
            _atomic_save_json(tracks_res, out_dir / f"video_{vcond}_tracks.json")

        wav_path = audio_map[acond]
        print(f"[{clip_id}] LR-ASD ({idx}/{len(av_pairs)} {acond} x {vcond})", flush=True)
        asd_res = score_lrasd_from_tracks(tracks_res, wav_path, crops_npz_path=crops_file, device=device)
        stats["model_versions"].update(asd_res.get("model_versions", {}))
        payload = {
            "clip_id": clip_id,
            "audio_condition": acond,
            "video_condition": vcond,
            **asd_res,
        }
        _atomic_save_json(payload, av_file)
        stats["av"][f"{acond}__{vcond}"] = {
            "status": "computed",
            "face_frames": len(asd_res["face_asd_frames"]),
            "asd_peak_gpu_mb": asd_res["metrics"].get("peak_gpu_mem_mb"),
        }
    stats["av_elapsed_s"] = round(time.perf_counter() - t_av0, 2)

    missing = [fn for fn in expected_clip_filenames(clip_id) if not (out_dir / fn).is_file()]
    if missing:
        raise RuntimeError(f"[{clip_id}] missing expected cache files before completion: {missing}")

    if delete_crops_after_clip:
        removed = 0
        for p in out_dir.glob("video_*_crops.npz"):
            p.unlink(missing_ok=True)
            removed += 1
        stats["crops_deleted"] = removed

    stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
    stats["peak_rss_mb"] = get_peak_rss_mb()

    done_payload = {
        "clip_id": clip_id,
        "split": spec["split"],
        "files_verified": len(expected_clip_filenames(clip_id)),
        "elapsed_s": stats["elapsed_s"],
        "audio_elapsed_s": stats["audio_elapsed_s"],
        "video_elapsed_s": stats["video_elapsed_s"],
        "av_elapsed_s": stats["av_elapsed_s"],
        "peak_rss_mb": stats["peak_rss_mb"],
    }
    _atomic_save_json(done_payload, out_dir / "_DONE.json")
    print(f"[{clip_id}] DONE in {stats['elapsed_s']:.2f}s ({done_payload['files_verified']} files verified)", flush=True)
    return stats


def _merge_and_save_summary(
    summary_path: Path,
    env_meta: dict[str, Any],
    clip_stats: dict[str, Any],
    total_elapsed_s: float,
) -> None:
    prev = load_json(summary_path) if summary_path.exists() else {}
    merged_clips = {**prev.get("clips", {}), **clip_stats}
    payload = {
        "environment": env_meta,
        "clips": merged_clips,
        "total_elapsed_s": round(total_elapsed_s, 2),
        "peak_rss_mb": get_peak_rss_mb(),
    }
    _atomic_save_json(payload, summary_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache Stage 04 test & external validation features.")
    parser.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS, choices=sorted(CLIP_SPECS.keys()))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/stage04_cache"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--delete-crops-after-clip", action="store_true")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    env_meta = _get_env_metadata(args.device)
    print(f"[stage04-extract] env={env_meta}", flush=True)

    t0 = time.perf_counter()
    all_clip_stats: dict[str, Any] = {}
    summary_path = args.cache_dir / "extraction_summary.json"
    status_path = args.cache_dir / "job_status.json"
    _atomic_save_json({"phase": "running", "clips_requested": args.clips, "env": env_meta}, status_path)

    try:
        for cid in args.clips:
            cstats = extract_for_clip(
                cid,
                args.cache_dir,
                device=args.device,
                skip_existing=not args.no_skip_existing,
                delete_crops_after_clip=args.delete_crops_after_clip,
            )
            all_clip_stats[cid] = cstats
            _merge_and_save_summary(summary_path, env_meta, all_clip_stats, time.perf_counter() - t0)
    except Exception as exc:
        _atomic_save_json({"phase": "failed", "error": repr(exc)}, status_path)
        raise

    _atomic_save_json(
        {
            "phase": "complete",
            "clips_completed": list(all_clip_stats.keys()),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
        },
        status_path,
    )
    print(f"All requested clips completed in {time.perf_counter() - t0:.2f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
