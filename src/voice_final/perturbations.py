"""Deterministic audio-noise, A/V desync offset, and visual occlusion generators."""

from __future__ import annotations

import math
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf


def _active_speech_mask(num_samples: int, sr: int, turns: list[dict[str, Any]]) -> np.ndarray:
    mask = np.zeros(num_samples, dtype=bool)
    for t in turns:
        s0 = max(0, int(round(float(t["start_s"]) * sr)))
        s1 = min(num_samples, int(round(float(t["end_s"]) * sr)))
        if s1 > s0:
            mask[s0:s1] = True
    return mask


def generate_audio_noise_variant(
    clean_wav_path: Path,
    turns: list[dict[str, Any]],
    noise_wav_path: Path,
    out_wav_path: Path,
    *,
    target_snr_db: float,
    seed: int,
) -> dict[str, Any]:
    """Mix traceable MUSAN noise into clean speech at exact active-speech SNR without clipping."""
    clean, sr = sf.read(str(clean_wav_path), dtype="float32")
    if clean.ndim > 1:
        clean = clean.mean(axis=1)

    noise_raw, n_sr = sf.read(str(noise_wav_path), dtype="float32")
    if noise_raw.ndim > 1:
        noise_raw = noise_raw.mean(axis=1)
    if n_sr != sr:
        import librosa

        noise_raw = librosa.resample(noise_raw, orig_sr=n_sr, target_sr=sr).astype(np.float32)

    n_samples = len(clean)
    rng = random.Random(seed)
    crop_offset = rng.randint(0, max(0, len(noise_raw) - 1))

    # Tile starting from deterministic crop_offset
    rolled = np.roll(noise_raw, -crop_offset)
    if len(rolled) < n_samples:
        reps = int(math.ceil(n_samples / max(1, len(rolled))))
        noise_seg = np.tile(rolled, reps)[:n_samples]
    else:
        noise_seg = rolled[:n_samples].copy()

    mask = _active_speech_mask(n_samples, sr, turns)
    if not np.any(mask):
        mask[:] = True

    speech_rms = float(np.sqrt(np.mean(clean[mask].astype(np.float64) ** 2))) + 1e-12
    noise_rms = float(np.sqrt(np.mean(noise_seg[mask].astype(np.float64) ** 2))) + 1e-12
    noise_gain = speech_rms / (noise_rms * (10.0 ** (target_snr_db / 20.0)))

    scaled_noise = noise_seg.astype(np.float64) * noise_gain
    mixed = clean.astype(np.float64) + scaled_noise

    peak = float(np.max(np.abs(mixed)))
    global_scale = 1.0
    if peak > 0.98:
        global_scale = 0.98 / peak
        mixed = mixed * global_scale
        scaled_noise = scaled_noise * global_scale
        clean_scaled = clean.astype(np.float64) * global_scale
    else:
        clean_scaled = clean.astype(np.float64)

    # Measure SNR strictly over active speech mask
    p_sig = float(np.sum(clean_scaled[mask] ** 2))
    p_noi = float(np.sum(scaled_noise[mask] ** 2)) + 1e-18
    measured_snr_db = 10.0 * math.log10(p_sig / p_noi)

    mixed_f32 = mixed.astype(np.float32)
    clipped_samples = int(np.sum(np.abs(mixed_f32) >= 0.9999))

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), mixed_f32, sr, subtype="PCM_16")

    return {
        "condition_id": f"snr_{int(target_snr_db)}db" if float(target_snr_db).is_integer() else f"snr_{target_snr_db}db",
        "audio_path": str(out_wav_path),
        "noise_source": str(noise_wav_path),
        "seed": seed,
        "crop_offset_samples": crop_offset,
        "target_snr_db": float(target_snr_db),
        "measured_snr_db": round(measured_snr_db, 4),
        "noise_gain": round(float(noise_gain), 6),
        "global_scale": round(float(global_scale), 6),
        "peak_amplitude": round(float(np.max(np.abs(mixed_f32))), 5),
        "clipped_samples": clipped_samples,
        "duration_s": round(n_samples / float(sr), 4),
    }


def _mux_frames_with_audio(frames: list[np.ndarray], audio_wav_path: Path, out_mp4: Path, fps: int) -> None:
    h, w = frames[0].shape[:2]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="perturb_vid_") as td:
        raw_avi = Path(td) / "raw.avi"
        writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        for fr in frames:
            writer.write(fr)
        writer.release()
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_avi), "-i", str(audio_wav_path),
                "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(out_mp4), "-loglevel", "error",
            ],
            check=True,
        )


def _read_all_frames(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def generate_video_offset_variant(
    clean_mp4_path: Path,
    clean_wav_path: Path,
    out_mp4_path: Path,
    *,
    nominal_offset_s: float,
    fps: int = 25,
    frames_cache: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Shift video frames relative to audio (+ = video delayed, - = video advanced)."""
    frames = frames_cache if frames_cache is not None else _read_all_frames(clean_mp4_path)
    n = len(frames)
    # Round half away from zero so +/-0.5s has symmetric magnitude
    shift_frames = int(math.copysign(math.floor(abs(nominal_offset_s * fps) + 0.5), nominal_offset_s))
    actual_offset_s = round(shift_frames / float(fps), 4)

    if shift_frames > 0:
        # Video delayed: frame[t] shows original frame[t - shift_frames]
        pad = [frames[0]] * min(shift_frames, n)
        shifted = (pad + frames)[:n]
    elif shift_frames < 0:
        # Video advanced: frame[t] shows original frame[t + |shift_frames|]
        k = min(abs(shift_frames), n)
        pad = [frames[-1]] * k
        shifted = (frames[k:] + pad)[:n]
    else:
        shifted = frames

    _mux_frames_with_audio(shifted, clean_wav_path, out_mp4_path, fps=fps)

    tag = f"offset_{'pos' if nominal_offset_s >= 0 else 'neg'}{abs(nominal_offset_s):.1f}s"
    return {
        "condition_id": tag,
        "video_path": str(out_mp4_path),
        "nominal_offset_s": float(nominal_offset_s),
        "shift_frames": shift_frames,
        "actual_offset_s": actual_offset_s,
        "fps": fps,
        "num_frames": n,
    }


def generate_video_occlusion_variant(
    clean_mp4_path: Path,
    clean_wav_path: Path,
    turns: list[dict[str, Any]],
    out_mp4_path: Path,
    *,
    target_speaker: str = "A",
    num_turns: int = 2,
    fps: int = 25,
    frames_cache: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Occlude target_speaker's half-frame during selected non-calibration speaking turns."""
    frames = [fr.copy() for fr in (frames_cache if frames_cache is not None else _read_all_frames(clean_mp4_path))]
    n = len(frames)
    h, w = frames[0].shape[:2]

    eval_target_turns = [t for t in turns if not t.get("is_calibration", False) and t["speaker_id"] == target_speaker]
    # Pick evenly spaced eval turns of target_speaker (e.g., 1st and 3rd if available)
    if len(eval_target_turns) >= num_turns * 2:
        selected = eval_target_turns[::2][:num_turns]
    else:
        selected = eval_target_turns[:num_turns]

    x0, x1 = (0, w // 2) if target_speaker == "A" else (w // 2, w)
    occlusion_intervals: list[dict[str, Any]] = []
    for t in selected:
        f0 = max(0, int(round(float(t["start_s"]) * fps)))
        f1 = min(n, int(round(float(t["end_s"]) * fps)))
        for fi in range(f0, f1):
            frames[fi][:, x0:x1] = (28, 28, 28)
        occlusion_intervals.append(
            {
                "speaker_id": target_speaker,
                "turn_id": t.get("turn_id"),
                "start_s": round(f0 / float(fps), 3),
                "end_s": round(f1 / float(fps), 3),
                "start_frame": f0,
                "end_frame": f1,
                "bbox_region": [x0, 0, x1, h],
            }
        )

    _mux_frames_with_audio(frames, clean_wav_path, out_mp4_path, fps=fps)

    return {
        "condition_id": f"occlude_{target_speaker}",
        "video_path": str(out_mp4_path),
        "target_speaker": target_speaker,
        "occlusion_intervals": occlusion_intervals,
        "fps": fps,
        "num_frames": n,
    }
