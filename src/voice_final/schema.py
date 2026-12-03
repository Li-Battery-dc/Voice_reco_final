"""Intermediate timeline JSON schema and resource profiling helpers.

Matches the specification in docs/03-speaker-attribution-and-fusion.md:
- Time origin is the start of the raw/reference audio (0.0 s).
- Intervals use half-open [start_s, end_s) bounds in seconds.
"""

from __future__ import annotations

import json
import resource
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = "0.1"


@dataclass
class RunMetrics:
    """Timing and memory metrics for a pipeline stage."""

    stage: str
    device: str
    load_time_s: float = 0.0
    infer_time_s: float = 0.0
    peak_gpu_mem_mb: float | None = None
    peak_rss_mb: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux ru_maxrss is in KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return round(ru.ru_maxrss / 1024.0, 2)


@contextmanager
def track_gpu_memory(device: str = "cuda:0") -> Iterator[dict[str, float]]:
    """Reset CUDA peak stats on entry and record max allocated MiB on exit."""
    import torch

    stats: dict[str, float] = {"peak_mb": 0.0}
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        if use_cuda:
            torch.cuda.synchronize()
            stats["peak_mb"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
        stats["elapsed_s"] = round(time.perf_counter() - t0, 3)


def make_bundle(
    *,
    clip_id: str,
    condition_id: str,
    audio_path: str,
    video_path: str | None,
    model_versions: dict[str, Any],
    transcript_units: list[dict[str, Any]],
    subtitle_segments: list[dict[str, Any]] | None = None,
    diarization_tracks: list[dict[str, Any]] | None = None,
    face_asd_frames: list[dict[str, Any]] | None = None,
    identity_mapping: list[dict[str, Any]] | None = None,
    predictions: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a complete intermediate JSON bundle."""
    return {
        "schema_version": SCHEMA_VERSION,
        "clip_id": clip_id,
        "condition_id": condition_id,
        "inputs": {
            "audio_path": audio_path,
            "video_path": video_path,
        },
        "model_versions": model_versions,
        "transcript_units": transcript_units,
        "subtitle_segments": subtitle_segments or [],
        "diarization_tracks": diarization_tracks or [],
        "face_asd_frames": face_asd_frames or [],
        "identity_mapping": identity_mapping or [],
        "predictions": predictions or [],
        "metrics": metrics or {},
    }


def save_json(data: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return p


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
