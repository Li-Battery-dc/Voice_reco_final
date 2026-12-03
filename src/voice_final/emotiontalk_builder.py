"""Build natural dual-camera Chinese two-speaker dialogue clips from BAAI/Emotiontalk."""

from __future__ import annotations

import gc
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import soundfile as sf

from voice_final.dataset_builder import _FaceCenterEstimator, _make_idle_pingpong

_ET_TAG_RE = re.compile(r"[\[【]/?(?:over|interrupted)/?[\]】]")


def clean_emotiontalk_text(raw_text: str) -> str:
    """Strip inline [over/] / [interrupted] markup (both ASCII and full-width brackets)."""
    txt = _ET_TAG_RE.sub("", raw_text)
    return re.sub(r"\s+", " ", txt).strip()


def _detect_speaker_box(est: _FaceCenterEstimator, mp4_paths: list[Path]) -> tuple[float, float, float] | None:
    """Estimate median (cx, cy, face_h) across up to 3 clips of a speaker."""
    import torch
    import warnings
    from voice_final.asd_lrasd import LR_ASD_ROOT, _ensure_lrasd_imports

    # Re-use est.net directly to get full bbox
    cxs, cys, fhs = [], [], []
    for mp in mp4_paths[:3]:
        cap = cv2.VideoCapture(str(mp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
        ok, img = cap.read()
        cap.release()
        if not ok or img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sc = cv2.resize(rgb, dsize=(0, 0), fx=0.25, fy=0.25)
        sc = np.swapaxes(np.swapaxes(sc, 1, 2), 1, 0)[[2, 1, 0], :, :].astype(np.float32) - est.img_mean
        sc = sc[[2, 1, 0], :, :]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with torch.no_grad():
                y = est.net(torch.from_numpy(sc).unsqueeze(0).to(est.device)).data
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        best_sc = 0.0
        best_box = None
        for i in range(y.size(1)):
            j = 0
            while j < y.size(2) and float(y[0, i, j, 0]) > 0.8:
                sc_v = float(y[0, i, j, 0])
                if sc_v > best_sc:
                    best_sc = sc_v
                    best_box = (y[0, i, j, 1:] * scale).cpu().numpy()
                j += 1
        if best_box is not None:
            cxs.append(float((best_box[0] + best_box[2]) * 0.5))
            cys.append(float((best_box[1] + best_box[3]) * 0.5))
            fhs.append(float(best_box[3] - best_box[1]))
    if not cxs:
        return None
    return float(np.median(cxs)), float(np.median(cys)), float(np.median(fhs))


def _extract_et_clip_640x720(
    mp4_path: Path,
    *,
    crop_box: tuple[float, float, float] | None,
    target_face_h: float = 170.0,
    target_rms: float = 0.08,
    fps: int = 25,
    sr: int = 16000,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert 1080x1920 EmotionTalk MP4 to 25fps eye-aligned 640x720 frames + 16k mono audio."""
    with tempfile.TemporaryDirectory(prefix="et_clip_") as td:
        tmp = Path(td)
        frames_dir = tmp / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        wav_out = tmp / "audio_16k.wav"

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp4_path), "-r", str(fps), "-qscale:v", "2", str(frames_dir / "%05d.jpg"), "-loglevel", "error"],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp4_path), "-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le", str(wav_out), "-loglevel", "error"],
            check=True,
        )
        audio, got_sr = sf.read(str(wav_out), dtype="float32")
        assert got_sr == sr

        rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-8
        audio = np.clip(audio * (target_rms / rms), -0.95, 0.95).astype(np.float32)

        frames: list[np.ndarray] = []
        for fp in sorted(frames_dir.glob("*.jpg")):
            img = cv2.imread(str(fp))
            h, w = img.shape[:2]
            if crop_box is not None:
                cx, cy, fh = crop_box
                # Match target face height while keeping scaled width >= 640 and reasonable zoom
                scale = max(640.0 / w, min(0.85, target_face_h / max(60.0, fh)))
            else:
                cx, cy = w * 0.5, h * 0.45
                scale = 760.0 / w
            new_w = max(640, int(round(w * scale)))
            new_h = max(720, int(round(h * scale)))
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

            cx_s = cx * scale
            cy_s = cy * scale
            x0 = int(round(cx_s - 320))
            x0 = max(0, min(new_w - 640, x0))
            # Align eye-line (~face center) to 36% height of 720p frame
            y0 = int(round(cy_s - 0.36 * 720))
            y0 = max(0, min(new_h - 720, y0))
            frames.append(resized[y0 : y0 + 720, x0 : x0 + 640].copy())

        samples_per_frame = sr // fps
        n_frames = min(len(frames), len(audio) // samples_per_frame)
        return frames[:n_frames], audio[: n_frames * samples_per_frame]


def build_emotiontalk_clips(
    specs: list[dict[str, Any]],
    *,
    raw_root: Path,
    out_dir: Path,
    source_sha: str,
    fps: int = 25,
    sr: int = 16000,
) -> list[dict[str, Any]]:
    """Build real interactive dual-camera Chinese conversations from EmotionTalk."""
    est = _FaceCenterEstimator(device="cuda:0")
    samples_per_frame = sr // fps
    built_refs: list[dict[str, Any]] = []

    try:
        for spec in specs:
            conv_id = spec["conv_id"]
            clip_id = spec["clip_id"]
            split = spec["split"]
            max_dur_s = float(spec.get("max_duration_s", 92.0))

            # Load all utterance JSONs for this conversation sorted by live startTime
            json_files = sorted((raw_root / "audio_json" / "G00001" / conv_id).rglob("*.json"))
            raw_utts = []
            for jp in json_files:
                d = json.loads(jp.read_text(encoding="utf-8"))
                mp4 = raw_root / "mp4" / "G00001" / conv_id / jp.parent.name / f"{jp.stem}.mp4"
                if not mp4.exists():
                    continue
                p = d["paragraphs"]
                raw_utts.append(
                    {
                        "utt_id": jp.stem,
                        "spk_raw": str(d["speaker_id"]),
                        "start_abs": float(p["startTime"]),
                        "end_abs": float(p["endTime"]),
                        "raw_text": d["content"],
                        "text": clean_emotiontalk_text(d["content"]),
                        "emotion": d.get("emotion_result", "neutral"),
                        "mp4": mp4,
                    }
                )
            raw_utts.sort(key=lambda u: (u["start_abs"], u["utt_id"]))
            if not raw_utts:
                raise RuntimeError(f"No valid utterances found for {conv_id}")

            # Slice coherent opening segment up to max_dur_s
            t_first = raw_utts[0]["start_abs"]
            t_origin = t_first - 0.52  # 0.52s natural lead-in
            selected_utts = []
            for u in raw_utts:
                rel_end = u["end_abs"] - t_origin
                if len(selected_utts) >= 6 and rel_end > max_dur_s:
                    break
                selected_utts.append(u)

            # Map speaker_id "01" -> A (left), "02" -> B (right) consistently (or by first appearance)
            spk_ids = sorted({u["spk_raw"] for u in selected_utts})
            assert len(spk_ids) == 2, f"Expected 2 speakers in {conv_id}, got {spk_ids}"
            first_spk = selected_utts[0]["spk_raw"]
            other_spk = [s for s in spk_ids if s != first_spk][0]
            spk_map = {first_spk: "A", other_spk: "B"}

            # Estimate consistent face framing per speaker across their utterances
            box_a = _detect_speaker_box(est, [u["mp4"] for u in selected_utts if spk_map[u["spk_raw"]] == "A"])
            box_b = _detect_speaker_box(est, [u["mp4"] for u in selected_utts if spk_map[u["spk_raw"]] == "B"])

            # Extract each utterance's 25fps 640x720 video & normalized 16k audio
            extracted_a, extracted_b = [], []
            for u in selected_utts:
                disp = spk_map[u["spk_raw"]]
                cbox = box_a if disp == "A" else box_b
                frs, aud = _extract_et_clip_640x720(u["mp4"], crop_box=cbox, fps=fps, sr=sr)
                u["display_id"] = disp
                u["frames"] = frs
                u["audio"] = aud
                if disp == "A":
                    extracted_a.append((frs, aud))
                else:
                    extracted_b.append((frs, aud))

            idle_a = _make_idle_pingpong(extracted_a, fps=fps, sr=sr, win_frames=16)
            idle_b = _make_idle_pingpong(extracted_b, fps=fps, sr=sr, win_frames=16)

            # Determine exact live frame spans from EmotionTalk timestamps
            # Avoid minor frame overrun between consecutive turns of the same speaker
            scheduled = []
            for idx, u in enumerate(selected_utts):
                st_f = max(0, int(round((u["start_abs"] - t_origin) * fps)))
                n_fr = len(u["frames"])
                en_f = st_f + n_fr
                scheduled.append(
                    {
                        "turn_id": f"t_{idx + 1:03d}",
                        "speaker_id": u["display_id"],
                        "raw_speaker_id": u["spk_raw"],
                        "utterance_id": u["utt_id"],
                        "start_frame": st_f,
                        "end_frame": en_f,
                        "raw_text": u["raw_text"],
                        "text": u["text"],
                        "emotion": u["emotion"],
                        "frames": u["frames"],
                        "audio": u["audio"],
                    }
                )

            # Clamp same-speaker turn end so consecutive turns of same speaker never overwrite awkwardly
            for spk in ("A", "B"):
                spk_turns = [t for t in scheduled if t["speaker_id"] == spk]
                for k in range(len(spk_turns) - 1):
                    nxt_st = spk_turns[k + 1]["start_frame"]
                    if spk_turns[k]["end_frame"] > nxt_st:
                        keep = max(1, nxt_st - spk_turns[k]["start_frame"])
                        spk_turns[k]["end_frame"] = spk_turns[k]["start_frame"] + keep
                        spk_turns[k]["frames"] = spk_turns[k]["frames"][:keep]
                        spk_turns[k]["audio"] = spk_turns[k]["audio"][: keep * samples_per_frame]

            # Calibration cutoff: after both A and B have completed at least 1 full turn cleanly
            seen_first: dict[str, int] = {}
            for t in scheduled:
                if t["speaker_id"] not in seen_first:
                    seen_first[t["speaker_id"]] = t["end_frame"]
            calib_end_frame = max(seen_first.values()) + int(round(0.25 * fps))
            # Ensure calib_end_frame does not split inside the next turn
            for t in scheduled:
                if t["start_frame"] < calib_end_frame < t["end_frame"]:
                    calib_end_frame = t["start_frame"]

            total_frames = max(t["end_frame"] for t in scheduled) + int(round(0.52 * fps))
            total_samples = total_frames * samples_per_frame

            audio_buf = np.zeros(total_samples, dtype=np.float32)
            for t in scheduled:
                s0 = t["start_frame"] * samples_per_frame
                s1 = s0 + len(t["audio"])
                audio_buf[s0:s1] += t["audio"]

            peak = float(np.max(np.abs(audio_buf)))
            if peak > 0.95:
                audio_buf = (audio_buf * (0.95 / peak)).astype(np.float32)

            clip_dir = out_dir / split / clip_id
            clip_dir.mkdir(parents=True, exist_ok=True)
            clean_wav = clip_dir / "clean.wav"
            clean_mp4 = clip_dir / "clean.mp4"
            sf.write(str(clean_wav), audio_buf, sr, subtype="PCM_16")

            # Build lookup intervals per speaker and stream composite frames directly to ffmpeg
            turns_a = [t for t in scheduled if t["speaker_id"] == "A"]
            turns_b = [t for t in scheduled if t["speaker_id"] == "B"]

            def _frame_for_speaker(fi: int, spk_turns: list[dict[str, Any]], idle: list[np.ndarray]) -> np.ndarray:
                for t in spk_turns:
                    if t["start_frame"] <= fi < t["end_frame"]:
                        return t["frames"][fi - t["start_frame"]]
                return idle[fi % len(idle)]

            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", "1280x720", "-r", str(fps), "-i", "pipe:0",
                "-i", str(clean_wav),
                "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(clean_mp4), "-loglevel", "error",
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            try:
                for fi in range(total_frames):
                    fa = _frame_for_speaker(fi, turns_a, idle_a)
                    fb = _frame_for_speaker(fi, turns_b, idle_b)
                    canvas = np.hstack([fa, fb])
                    canvas[:, 639:641] = (40, 40, 40)
                    proc.stdin.write(np.ascontiguousarray(canvas).tobytes())
            finally:
                proc.stdin.close()
                ret = proc.wait()
                if ret != 0:
                    raise subprocess.CalledProcessError(ret, cmd)

            # Compute exact overlap intervals
            overlap_intervals = []
            for ta in turns_a:
                a0, a1 = ta["start_frame"] / float(fps), ta["end_frame"] / float(fps)
                for tb in turns_b:
                    b0, b1 = tb["start_frame"] / float(fps), tb["end_frame"] / float(fps)
                    o0, o1 = max(a0, b0), min(a1, b1)
                    if o1 > o0 + 1e-3:
                        overlap_intervals.append({"start_s": round(o0, 3), "end_s": round(o1, 3), "speakers": ["A", "B"]})
            overlap_intervals.sort(key=lambda x: x["start_s"])

            turns_meta = []
            for t in scheduled:
                st_s = round(t["start_frame"] / float(fps), 3)
                en_s = round(t["end_frame"] / float(fps), 3)
                is_cal = t["end_frame"] <= calib_end_frame
                has_ov = any(not (ov["end_s"] <= st_s or ov["start_s"] >= en_s) for ov in overlap_intervals)
                turns_meta.append(
                    {
                        "turn_id": t["turn_id"],
                        "speaker_id": t["speaker_id"],
                        "raw_speaker_id": t["raw_speaker_id"],
                        "utterance_id": t["utterance_id"],
                        "start_s": st_s,
                        "end_s": en_s,
                        "text": t["text"],
                        "raw_text": t["raw_text"],
                        "emotion": t["emotion"],
                        "is_calibration": is_cal,
                        "has_overlap": has_ov,
                        "visible_A": True,
                        "visible_B": True,
                    }
                )

            duration_s = round(total_frames / float(fps), 3)
            calib_end_s = round(calib_end_frame / float(fps), 3)
            eval_speech_s = sum(tm["end_s"] - tm["start_s"] for tm in turns_meta if not tm["is_calibration"])
            total_ov_s = sum(o["end_s"] - o["start_s"] for o in overlap_intervals)

            ref = {
                "clip_id": clip_id,
                "split": split,
                "source_dataset": "BAAI/Emotiontalk",
                "source_conversation": conv_id,
                "source_sha": source_sha,
                "license": "CC BY-NC-SA-4.0",
                "transcript_source": "human_verified_dataset_gt",
                "pair_type": "real_interactive_dialogue",
                "duration_s": duration_s,
                "fps": fps,
                "sample_rate": sr,
                "num_frames": total_frames,
                "calib_end_s": calib_end_s,
                "eval_start_s": calib_end_s,
                "valid_common_interval": [round(calib_end_s + 1.0, 3), round(duration_s - 1.0, 3)],
                "speakers": {
                    "A": {"speaker_id": f"{conv_id}_{first_spk}", "position": "left"},
                    "B": {"speaker_id": f"{conv_id}_{other_spk}", "position": "right"},
                },
                "clean_wav": str(clean_wav),
                "clean_mp4": str(clean_mp4),
                "turns": turns_meta,
                "overlap_intervals": overlap_intervals,
                "total_eval_speech_s": round(eval_speech_s, 3),
                "total_overlap_s": round(total_ov_s, 3),
            }
            (clip_dir / "reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
            built_refs.append(ref)

            scheduled.clear()
            extracted_a.clear()
            extracted_b.clear()
            gc.collect()
            print(f"[EmotionTalk] Built {split}/{clip_id} ({conv_id}): dur={duration_s}s, calib={calib_end_s}s, eval_speech={ref['total_eval_speech_s']}s, overlap={ref['total_overlap_s']}s, turns={len(turns_meta)}")
    finally:
        est.close()

    return built_refs
