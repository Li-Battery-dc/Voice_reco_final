"""Aggregate system efficiency metrics (timings, RTF, VRAM, RSS, CU) across Stages 01-05."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_cu_balance(path: Path) -> float | None:
    if not path.is_file():
        return None
    m = re.search(r"Current balance:\s*([\d.]+)\s*compute units", path.read_text(encoding="utf-8"))
    return float(m.group(1)) if m else None


def _summarize_stage01_bundle(path: Path) -> dict[str, Any]:
    d = _load_json(path)
    m = d["metrics"]
    asr = m["asr"]
    diar = m["diarization"]
    asd = m["asd"]
    dur = float(asr["audio_duration_s"])
    infer_total = (
        float(asr["asr_infer_time_s"])
        + float(asr["align_infer_time_s"])
        + float(diar["infer_time_s"])
        + float(asd["prep_time_s"])
        + float(asd["face_detect_time_s"])
        + float(asd["asd_infer_time_s"])
    )
    load_total = float(asr["asr_load_time_s"]) + float(asr["align_load_time_s"]) + float(diar["load_time_s"]) + float(asd["load_time_s"])
    return {
        "clip_id": d["clip_id"],
        "audio_duration_s": dur,
        "load_time_s": round(load_total, 2),
        "infer_time_s": round(infer_total, 2),
        "infer_rtf": round(infer_total / dur, 4) if dur > 0 else None,
        "module_infer_s": {
            "qwen3_asr": round(float(asr["asr_infer_time_s"]), 3),
            "qwen3_forced_aligner": round(float(asr["align_infer_time_s"]), 3),
            "pyannote_community1": round(float(diar["infer_time_s"]), 3),
            "lrasd_ffmpeg_prep": round(float(asd["prep_time_s"]), 3),
            "s3fd_face_detect": round(float(asd["face_detect_time_s"]), 3),
            "lrasd_score_infer": round(float(asd["asd_infer_time_s"]), 3),
        },
        "s3fd_share_of_infer": round(float(asd["face_detect_time_s"]) / infer_total, 4) if infer_total > 0 else None,
        "peak_vram_mb": {
            "qwen3_asr": asr["asr_peak_gpu_mem_mb"],
            "qwen3_forced_aligner": asr["align_peak_gpu_mem_mb"],
            "pyannote_community1": diar["peak_gpu_mem_mb"],
            "lrasd_pipeline": asd["peak_gpu_mem_mb"],
            "overall_max": max(
                asr["asr_peak_gpu_mem_mb"],
                asr["align_peak_gpu_mem_mb"],
                diar["peak_gpu_mem_mb"],
                asd["peak_gpu_mem_mb"],
            ),
        },
        "peak_rss_mb": max(asr["peak_rss_mb"], diar["peak_rss_mb"], asd["peak_rss_mb"]),
    }


def _summarize_stage03_cache(path: Path) -> dict[str, Any]:
    d = _load_json(path)
    clips = {}
    for cid, info in d.get("clips", {}).items():
        clips[cid] = {
            "elapsed_s": info.get("elapsed_s"),
            "peak_rss_mb": info.get("peak_rss_mb"),
        }
    return {
        "hardware": "Local RTX 5060 Laptop GPU (8151 MiB VRAM) + WSL2 (13 GiB RAM)",
        "total_elapsed_s": d.get("total_elapsed_s"),
        "peak_rss_mb": d.get("peak_rss_mb"),
        "parity_check": d.get("parity_check"),
        "clips": clips,
    }


def _summarize_stage04_cache(cache_summary_path: Path, sup_status_path: Path) -> dict[str, Any]:
    d = _load_json(cache_summary_path)
    sup = _load_json(sup_status_path) if sup_status_path.is_file() else {}
    clips = {}
    tot_aud = tot_vid = tot_av = 0.0
    max_asr_vram = max_align_vram = max_diar_vram = max_sfd_vram = max_asd_vram = 0.0

    for cid, info in d.get("clips", {}).items():
        ae = float(info.get("audio_elapsed_s", 0.0))
        ve = float(info.get("video_elapsed_s", 0.0))
        ave = float(info.get("av_elapsed_s", 0.0))
        tot_aud += ae
        tot_vid += ve
        tot_av += ave
        clips[cid] = {
            "split": info.get("split"),
            "audio_elapsed_s": ae,
            "video_elapsed_s": ve,
            "av_elapsed_s": ave,
            "elapsed_s": info.get("elapsed_s"),
            "peak_rss_mb": info.get("peak_rss_mb"),
        }
        for a in info.get("audio", {}).values():
            max_asr_vram = max(max_asr_vram, float(a.get("asr_peak_gpu_mb", 0.0)))
            max_align_vram = max(max_align_vram, float(a.get("align_peak_gpu_mb", 0.0)))
            max_diar_vram = max(max_diar_vram, float(a.get("diar_peak_gpu_mb", 0.0)))
        for v in info.get("video", {}).values():
            max_sfd_vram = max(max_sfd_vram, float(v.get("sfd_peak_gpu_mb", 0.0)))
        for av in info.get("av", {}).values():
            max_asd_vram = max(max_asd_vram, float(av.get("asd_peak_gpu_mb", 0.0)))

    tot = float(d.get("total_elapsed_s", 0.0))
    return {
        "environment": d.get("environment"),
        "total_elapsed_s": tot,
        "peak_rss_mb": d.get("peak_rss_mb"),
        "stage_breakdown_s": {
            "audio_asr_align_diar": round(tot_aud, 2),
            "video_s3fd_roi": round(tot_vid, 2),
            "lrasd_scoring": round(tot_av, 2),
            "s3fd_roi_share_of_total": round(tot_vid / tot, 4) if tot > 0 else None,
        },
        "peak_vram_mb": {
            "qwen3_asr": round(max_asr_vram, 2),
            "qwen3_forced_aligner": round(max_align_vram, 2),
            "pyannote_community1": round(max_diar_vram, 2),
            "s3fd": round(max_sfd_vram, 2),
            "lrasd": round(max_asd_vram, 2),
        },
        "supervisor": sup,
        "clips": clips,
    }


def _summarize_stage05_run(res_path: Path, cloud_dir: Path | None = None) -> dict[str, Any]:
    r = _load_json(res_path)
    out = {
        "device": r.get("device"),
        "total_cuda_mib": r.get("total_cuda_mib"),
        "torch": r.get("torch"),
        "cuda": r.get("cuda"),
        "peak_rss_mib": r.get("peak_rss_mib"),
        "groups": r.get("groups"),
    }
    if cloud_dir is not None:
        cu_before = _parse_cu_balance(cloud_dir / "colab_usage_before.txt")
        cu_after = _parse_cu_balance(cloud_dir / "colab_usage_after.txt")
        out["cu_before"] = cu_before
        out["cu_after"] = cu_after
        if cu_before is not None and cu_after is not None:
            out["cu_used"] = round(cu_before - cu_after, 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-path", type=Path, default=Path("outputs/stage06_prep/system_efficiency_summary.json"))
    args = parser.parse_args()

    stage05_ext_res = sorted(Path("outputs/stage05_ext").glob("colab-*/result/resources.json"))
    if not stage05_ext_res:
        raise FileNotFoundError("Missing Stage 05 extended resources.json under outputs/stage05_ext/colab-*/result/")

    summary = {
        "stage01_local_rtx5060": {
            "mvp_01_22s": _summarize_stage01_bundle(Path("outputs/stage01_mvp/mvp_full_bundle.json")),
            "demo_et_01_87s": _summarize_stage01_bundle(Path("outputs/stage01_mvp/demo_et_01_bundle.json")),
        },
        "stage03_local_rtx5060_dev_cache": _summarize_stage03_cache(Path("outputs/stage03_cache/extraction_summary.json")),
        "stage04_colab_l4_test_ext_cache": _summarize_stage04_cache(
            Path("outputs/stage04_cache/extraction_summary.json"),
            Path("outputs/stage04_cache/supervisor_status.json"),
        ),
        "stage05_english_avsr": {
            "local_cpu_author_demo": _summarize_stage05_run(Path("outputs/stage05_local_smoke/official/resources.json")),
            "colab_l4_v1_160clips": _summarize_stage05_run(
                Path("outputs/stage05_cloud/colab-20261205-021802/result/resources.json"),
                Path("outputs/stage05_cloud"),
            ),
            "colab_l4_ext_160clips_resumed": _summarize_stage05_run(
                stage05_ext_res[-1],
                Path("outputs/stage05_ext"),
            ),
        },
    }

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved system efficiency summary to {args.out_path}")


if __name__ == "__main__":
    main()
