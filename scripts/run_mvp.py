"""Stage 01 MVP runner: ASR + ForcedAligner + pyannote + LR-ASD + FFmpeg subtitles."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any

from voice_final.asd_lrasd import run_lrasd
from voice_final.asr_qwen import run_qwen_asr_and_align
from voice_final.diarize_pyannote import run_pyannote_diarization
from voice_final.schema import load_json, make_bundle, save_json
from voice_final.subtitles import (
    attribute_mvp_predictions,
    build_mvp_identity_mapping,
    render_subtitled_video,
    write_ass_subtitles,
    write_srt_subtitles,
)


def extract_audio_16k_mono(input_media: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(input_media),
            "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
            str(out_wav), "-loglevel", "error",
        ],
        check=True,
    )
    return out_wav


def run_pipeline(
    *,
    clip_id: str,
    condition_id: str,
    audio_path: Path,
    video_path: Path | None,
    out_dir: Path,
    device: str = "cuda:0",
    num_speakers: int | None = 2,
    calib_end_s: float | None = None,
    audio_only: bool = False,
    asd_weight: str = "weight/pretrain_AVA.model",
    render_video: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. ASR + ForcedAligner
    asr_res = run_qwen_asr_and_align(audio_path, language="Chinese", device=device)

    # 2. Audio diarization
    diar_res = run_pyannote_diarization(audio_path, device=device, num_speakers=num_speakers)

    # 3. Optional video ASD
    effective_video = None if audio_only else video_path
    asd_res = run_lrasd(effective_video, audio_path, asd_weight_rel=asd_weight, device=device)

    # 4. Identity mapping + MVP predictions
    frame_w = int(asd_res["metrics"].get("frame_width", 1280) or 1280)
    identity_mapping = build_mvp_identity_mapping(
        diar_res["diarization_tracks"],
        asd_res["face_asd_frames"],
        calib_end_s=calib_end_s,
        tracks_summary=asd_res.get("tracks_summary"),
        frame_width=frame_w,
    )
    strategy = "audio_only_mvp" if (audio_only or not asd_res["face_asd_frames"]) else "audio_mvp_with_av_calib"
    predictions = attribute_mvp_predictions(
        asr_res["transcript_units"],
        diar_res["diarization_tracks"],
        identity_mapping,
        asd_res["face_asd_frames"],
        strategy=strategy,
    )

    model_versions = {
        **asr_res["model_versions"],
        **diar_res["model_versions"],
        **asd_res["model_versions"],
    }
    metrics = {
        "asr": asr_res["metrics"],
        "diarization": diar_res["metrics"],
        "asd": asd_res["metrics"],
    }

    bundle = make_bundle(
        clip_id=clip_id,
        condition_id=condition_id,
        audio_path=str(audio_path),
        video_path=str(effective_video) if effective_video is not None else None,
        model_versions=model_versions,
        transcript_units=asr_res["transcript_units"],
        subtitle_segments=asr_res["transcript_units"],
        diarization_tracks=diar_res["diarization_tracks"],
        face_asd_frames=asd_res["face_asd_frames"],
        identity_mapping=identity_mapping,
        predictions=predictions,
        metrics=metrics,
    )
    bundle["full_asr_text"] = asr_res["full_text"]
    bundle["char_alignments"] = asr_res["char_alignments"]
    bundle["tracks_summary"] = asd_res.get("tracks_summary", [])

    bundle_path = save_json(bundle, out_dir / f"{condition_id}_bundle.json")
    ass_path = write_ass_subtitles(predictions, out_dir / f"{condition_id}.ass")
    srt_path = write_srt_subtitles(predictions, out_dir / f"{condition_id}.srt")

    out_video = None
    if render_video and effective_video is not None and effective_video.exists():
        out_video = render_subtitled_video(
            effective_video,
            ass_path,
            out_dir / f"{condition_id}_subtitled.mp4",
            audio_override_path=audio_path,
        )

    return {
        "bundle_path": str(bundle_path),
        "ass_path": str(ass_path),
        "srt_path": str(srt_path),
        "video_path": str(out_video) if out_video else None,
        "metrics": metrics,
        "identity_mapping": identity_mapping,
        "prediction_count": len(predictions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 01 Chinese two-speaker MVP pipeline.")
    parser.add_argument("--clip-id", default="mvp_01")
    parser.add_argument("--condition-id", default="mvp_clean")
    parser.add_argument("--audio", type=Path, required=False)
    parser.add_argument("--video", type=Path, required=False)
    parser.add_argument("--ref-json", type=Path, required=False)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/stage01_mvp"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--calib-end-s", type=float, default=None)
    parser.add_argument("--audio-only", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--asd-weight", default="weight/pretrain_AVA.model")
    args = parser.parse_args()

    calib_end = args.calib_end_s
    if args.ref_json and args.ref_json.exists() and calib_end is None:
        ref = load_json(args.ref_json)
        calib_end = ref.get("calib_end_s")

    audio_path = args.audio
    if audio_path is None:
        if args.video is None:
            raise ValueError("Provide --audio or --video")
        audio_path = extract_audio_16k_mono(args.video, args.out_dir / f"{args.clip_id}_16k.wav")

    res = run_pipeline(
        clip_id=args.clip_id,
        condition_id=args.condition_id,
        audio_path=audio_path,
        video_path=args.video,
        out_dir=args.out_dir,
        device=args.device,
        num_speakers=args.num_speakers if args.num_speakers > 0 else None,
        calib_end_s=calib_end,
        audio_only=args.audio_only,
        asd_weight=args.asd_weight,
        render_video=not args.no_render,
    )
    print("MVP DONE:", res)


if __name__ == "__main__":
    main()
