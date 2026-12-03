"""Compose Stage 01 Chinese two-speaker MVP clip from open TalkVid-bench clips."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

CLIP_A = Path("data/raw/talkvid_zh/TalkVid-bench/language/videos_w_audios/Chinese/videovideoA8fi4PhdCoM-scene4_scene1.mp4")
CLIP_B = Path("data/raw/talkvid_zh/TalkVid-bench/language/videos_w_audios/Chinese/videovideo_m3zx0crioes-scene32_scene1.mp4")
PROBE_JSON = Path("data/raw/talkvid_zh/probe_summary.json")


def _extract_25fps_and_16k(src_mp4: Path, tmp_dir: Path, tag: str, face_box: list[float]) -> tuple[list[np.ndarray], np.ndarray]:
    """Extract 25fps frames cropped to 640x720 around face_box and 16k mono audio."""
    frames_dir = tmp_dir / f"frames_{tag}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    wav_path = tmp_dir / f"{tag}.wav"

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_mp4), "-r", "25", "-qscale:v", "2", str(frames_dir / "%05d.jpg"), "-loglevel", "error"],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_mp4), "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(wav_path), "-loglevel", "error"],
        check=True,
    )
    audio, sr = sf.read(str(wav_path), dtype="float32")
    assert sr == 16000

    # Normalize audio RMS to target ~0.08
    rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-8
    audio = np.clip(audio * (0.08 / rms), -0.95, 0.95).astype(np.float32)

    cx = (face_box[0] + face_box[2]) * 0.5
    cy = (face_box[1] + face_box[3]) * 0.5
    frames: list[np.ndarray] = []
    for fp in sorted(frames_dir.glob("*.jpg")):
        img = cv2.imread(str(fp))
        h, w = img.shape[:2]
        # Crop a 640x720 region preserving aspect ratio by scaling height to 720 first
        scale = 720.0 / h
        new_w = int(round(w * scale))
        resized = cv2.resize(img, (new_w, 720), interpolation=cv2.INTER_AREA)
        cx_scaled = cx * scale
        x0 = int(round(cx_scaled - 320))
        x0 = max(0, min(new_w - 640, x0))
        crop = resized[:, x0 : x0 + 640].copy()
        frames.append(crop)

    return frames, audio


def _find_idle_pingpong(frames: list[np.ndarray], audio: np.ndarray, fps: int = 25, sr: int = 16000, win_frames: int = 15) -> list[np.ndarray]:
    """Select the lowest-audio-energy window of frames and ping-pong loop it."""
    win_samples = int(win_frames / fps * sr)
    hop = int(sr / fps)
    best_idx = 0
    best_energy = float("inf")
    max_start = max(0, min(len(frames) - win_frames, (len(audio) - win_samples) // hop))
    for f0 in range(0, max_start + 1):
        s0 = f0 * hop
        e = float(np.mean(audio[s0 : s0 + win_samples] ** 2))
        if e < best_energy:
            best_energy = e
            best_idx = f0
    seg = frames[best_idx : best_idx + win_frames]
    if len(seg) < 3:
        return seg
    return seg + seg[-2:0:-1]


def main() -> None:
    out_dir = Path("data/mvp")
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = {Path(item["file"]).name: item for item in json.loads(PROBE_JSON.read_text(encoding="utf-8"))}
    info_a = probe[CLIP_A.name]
    info_b = probe[CLIP_B.name]

    with tempfile.TemporaryDirectory(prefix="mvp_prep_") as td:
        tmp = Path(td)
        frames_a, audio_a = _extract_25fps_and_16k(CLIP_A, tmp, "A", info_a["faces"][0])
        frames_b, audio_b = _extract_25fps_and_16k(CLIP_B, tmp, "B", info_b["faces"][0])

        idle_a = _find_idle_pingpong(frames_a, audio_a)
        idle_b = _find_idle_pingpong(frames_b, audio_b)

        fps = 25
        sr = 16000
        samples_per_frame = sr // fps  # 640

        # Align each clip to exact multiple of frame duration
        n_a = min(len(frames_a), len(audio_a) // samples_per_frame)
        n_b = min(len(frames_b), len(audio_b) // samples_per_frame)
        frames_a, audio_a = frames_a[:n_a], audio_a[: n_a * samples_per_frame]
        frames_b, audio_b = frames_b[:n_b], audio_b[: n_b * samples_per_frame]

        # Build timeline: A -> pause(0.5s) -> B -> pause(0.5s) -> A -> pause(0.5s) -> B
        pause_frames = int(0.5 * fps)
        schedule = [
            ("PAUSE", pause_frames),
            ("A", n_a),
            ("PAUSE", pause_frames),
            ("B", n_b),
            ("PAUSE", pause_frames),
            ("A", n_a),
            ("PAUSE", pause_frames),
            ("B", n_b),
            ("PAUSE", pause_frames),
        ]

        canvas_frames: list[np.ndarray] = []
        audio_chunks: list[np.ndarray] = []
        turns: list[dict] = []

        cur_frame = 0
        idle_ptr_a = 0
        idle_ptr_b = 0

        for kind, count in schedule:
            start_s = round(cur_frame / fps, 3)
            if kind == "PAUSE":
                for _ in range(count):
                    fa = idle_a[idle_ptr_a % len(idle_a)]
                    fb = idle_b[idle_ptr_b % len(idle_b)]
                    idle_ptr_a += 1
                    idle_ptr_b += 1
                    canvas_frames.append(np.hstack([fa, fb]))
                audio_chunks.append(np.zeros(count * samples_per_frame, dtype=np.float32))
            elif kind == "A":
                for k in range(count):
                    fa = frames_a[k]
                    fb = idle_b[idle_ptr_b % len(idle_b)]
                    idle_ptr_b += 1
                    canvas_frames.append(np.hstack([fa, fb]))
                audio_chunks.append(audio_a[: count * samples_per_frame])
                turns.append(
                    {
                        "speaker_id": "A",
                        "start_s": start_s,
                        "end_s": round((cur_frame + count) / fps, 3),
                        "text": info_a["text"],
                        "is_calibration": len(turns) < 2,
                    }
                )
            elif kind == "B":
                for k in range(count):
                    fa = idle_a[idle_ptr_a % len(idle_a)]
                    fb = frames_b[k]
                    idle_ptr_a += 1
                    canvas_frames.append(np.hstack([fa, fb]))
                audio_chunks.append(audio_b[: count * samples_per_frame])
                turns.append(
                    {
                        "speaker_id": "B",
                        "start_s": start_s,
                        "end_s": round((cur_frame + count) / fps, 3),
                        "text": info_b["text"],
                        "is_calibration": len(turns) < 2,
                    }
                )
            cur_frame += count

        full_audio = np.concatenate(audio_chunks, axis=0)
        wav_out = out_dir / "mvp_two_speaker.wav"
        sf.write(str(wav_out), full_audio, sr, subtype="PCM_16")

        raw_avi = tmp / "raw_canvas.avi"
        writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (1280, 720))
        for fr in canvas_frames:
            # Draw subtle 2px divider at x=640
            fr[:, 639:641] = (40, 40, 40)
            writer.write(fr)
        writer.release()

        mp4_out = out_dir / "mvp_two_speaker.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_avi), "-i", str(wav_out),
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(mp4_out), "-loglevel", "error",
            ],
            check=True,
        )

        # Build masked-face fallback variant (Speaker B right half masked out)
        masked_avi = tmp / "masked_canvas.avi"
        m_writer = cv2.VideoWriter(str(masked_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (1280, 720))
        for fr in canvas_frames:
            mfr = fr.copy()
            mfr[:, 640:] = (32, 32, 32)
            m_writer.write(mfr)
        m_writer.release()

        masked_mp4 = out_dir / "mvp_one_face_masked.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(masked_avi), "-i", str(wav_out),
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(masked_mp4), "-loglevel", "error",
            ],
            check=True,
        )

        calib_end_s = turns[1]["end_s"] + 0.25
        ref = {
            "clip_id": "mvp_01",
            "source": "FreedomIntelligence/TalkVid (TalkVid-bench/Chinese)",
            "duration_s": round(cur_frame / fps, 3),
            "fps": fps,
            "sample_rate": sr,
            "calib_end_s": round(calib_end_s, 3),
            "speakers": {
                "A": {"position": "left", "clip": CLIP_A.name},
                "B": {"position": "right", "clip": CLIP_B.name},
            },
            "turns": turns,
        }
        (out_dir / "mvp_reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"MVP prepared: duration={ref['duration_s']}s, calib_end_s={ref['calib_end_s']}s, turns={len(turns)}")


if __name__ == "__main__":
    main()
