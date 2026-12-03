"""pyannote/speaker-diarization-community-1 inference wrapper."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from huggingface_hub import HfApi

from voice_final.schema import get_peak_rss_mb, track_gpu_memory


def _get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        return token_file.read_text(encoding="utf-8").strip()
    return None


def _resolve_hf_revision(repo_id: str, token: str | None) -> str:
    try:
        info = HfApi().model_info(repo_id, token=token)
        return str(info.sha or "unknown")
    except Exception:
        return "unknown"


def _annotation_to_tracks(annotation: Any, track_type: str) -> list[dict[str, Any]]:
    tracks: list[dict[str, Any]] = []
    if annotation is None:
        return tracks
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        st = round(float(turn.start), 4)
        en = round(float(turn.end), 4)
        if en > st:
            tracks.append(
                {
                    "speaker_id": str(speaker),
                    "start_s": st,
                    "end_s": en,
                    "track_type": track_type,
                }
            )
    tracks.sort(key=lambda x: (x["start_s"], x["end_s"], x["speaker_id"]))
    return tracks


def run_pyannote_diarization(
    audio_path: str | Path,
    *,
    model_id: str = "pyannote/speaker-diarization-community-1",
    device: str = "cuda:0",
    num_speakers: int | None = 2,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> dict[str, Any]:
    """Run pyannote Community-1 and extract both standard and exclusive tracks."""
    from pyannote.audio import Pipeline

    token = _get_hf_token()
    rev = _resolve_hf_revision(model_id, token)

    with track_gpu_memory(device) as load_mem:
        pipeline = Pipeline.from_pretrained(model_id, token=token)
        pipeline.to(torch.device(device))

    # Load via soundfile to avoid any external audio decoder edge cases.
    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(wav.T.copy())  # (channels, samples)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    audio_input = {"waveform": waveform, "sample_rate": int(sr)}

    call_kwargs: dict[str, Any] = {}
    if num_speakers is not None:
        call_kwargs["num_speakers"] = int(num_speakers)
    else:
        if min_speakers is not None:
            call_kwargs["min_speakers"] = int(min_speakers)
        if max_speakers is not None:
            call_kwargs["max_speakers"] = int(max_speakers)

    with track_gpu_memory(device) as inf_mem:
        output = pipeline(audio_input, **call_kwargs)

    std_ann = getattr(output, "speaker_diarization", output)
    exc_ann = getattr(output, "exclusive_speaker_diarization", None)

    std_tracks = _annotation_to_tracks(std_ann, "standard")
    exc_tracks = _annotation_to_tracks(exc_ann, "exclusive")
    all_tracks = std_tracks + exc_tracks

    std_speakers = sorted({t["speaker_id"] for t in std_tracks})
    exc_speakers = sorted({t["speaker_id"] for t in exc_tracks})

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "diarization_tracks": all_tracks,
        "model_versions": {
            "diarization_model": model_id,
            "diarization_revision": rev,
            "num_speakers_arg": num_speakers,
        },
        "metrics": {
            "load_time_s": load_mem["elapsed_s"],
            "infer_time_s": inf_mem["elapsed_s"],
            "peak_gpu_mem_mb": max(load_mem["peak_mb"], inf_mem["peak_mb"]),
            "peak_rss_mb": get_peak_rss_mb(),
            "standard_track_count": len(std_tracks),
            "exclusive_track_count": len(exc_tracks),
            "standard_speakers": std_speakers,
            "exclusive_speakers": exc_speakers,
        },
    }
