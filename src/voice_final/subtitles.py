"""MVP speaker attribution, ASS/SRT subtitle export, and FFmpeg video rendering."""

from __future__ import annotations

import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any


def interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def compute_audio_unit_scores(
    transcript_units: list[dict[str, Any]],
    diarization_tracks: list[dict[str, Any]],
    *,
    preferred_track_type: str = "exclusive",
) -> list[dict[str, float]]:
    """Compute normalized overlap ratio between each transcript unit and diarization speakers."""
    tracks = [t for t in diarization_tracks if t["track_type"] == preferred_track_type]
    if not tracks:
        tracks = [t for t in diarization_tracks if t["track_type"] == "standard"]

    unit_scores: list[dict[str, float]] = []
    for unit in transcript_units:
        u0, u1 = float(unit["start_s"]), float(unit["end_s"])
        dur = max(1e-6, u1 - u0)
        by_spk: dict[str, float] = defaultdict(float)
        for tr in tracks:
            ov = interval_overlap(u0, u1, float(tr["start_s"]), float(tr["end_s"]))
            if ov > 0.0:
                by_spk[tr["speaker_id"]] += ov
        unit_scores.append({spk: round(ov / dur, 4) for spk, ov in by_spk.items()})
    return unit_scores


def build_mvp_identity_mapping(
    diarization_tracks: list[dict[str, Any]],
    face_asd_frames: list[dict[str, Any]],
    *,
    calib_end_s: float | None = None,
    tracks_summary: list[dict[str, Any]] | None = None,
    frame_width: int = 1280,
) -> list[dict[str, Any]]:
    """Bind diarization speakers and left/right faces to fixed display IDs A and B."""
    tracks = [t for t in diarization_tracks if t["track_type"] == "exclusive"]
    if not tracks:
        tracks = [t for t in diarization_tracks if t["track_type"] == "standard"]

    # Map left face (< W/2) -> A, right face (>= W/2) -> B
    face_to_display: dict[str, str] = {}
    if tracks_summary:
        for tr in tracks_summary:
            fid = tr["face_id"]
            cx_norm = float(tr.get("median_cx_norm", 0.5))
            face_to_display[fid] = "A" if cx_norm < 0.5 else "B"
    elif face_asd_frames:
        xs: dict[str, list[float]] = defaultdict(list)
        for fr in face_asd_frames:
            bb = fr["bbox"]
            xs[fr["face_id"]].append((bb[0] + bb[2]) * 0.5 / max(1, frame_width))
        for fid, vals in xs.items():
            face_to_display[fid] = "A" if (sum(vals) / len(vals)) < 0.5 else "B"

    # Determine speaker order: if calibration window or ASD correlation exists, align speakers to A/B.
    spk_first_start: dict[str, float] = {}
    for tr in tracks:
        spk = tr["speaker_id"]
        if spk not in spk_first_start or tr["start_s"] < spk_first_start[spk]:
            spk_first_start[spk] = float(tr["start_s"])

    ordered_spks = sorted(spk_first_start.keys(), key=lambda s: spk_first_start[s])
    spk_to_display: dict[str, str] = {}

    if face_asd_frames and ordered_spks:
        # Match each speaker_id to display_id A/B via ASD activity inside speaker turns
        window_tracks = [t for t in tracks if (calib_end_s is None or float(t["start_s"]) < calib_end_s)]
        if not window_tracks:
            window_tracks = tracks
        spk_disp_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for fr in face_asd_frames:
            disp = face_to_display.get(fr["face_id"])
            if disp not in ("A", "B"):
                continue
            ts = float(fr["timestamp_s"])
            for tr in window_tracks:
                if float(tr["start_s"]) <= ts < float(tr["end_s"]):
                    spk_disp_scores[tr["speaker_id"]][disp].append(float(fr["asd_score"]))
        # Greedy assignment by average ASD score difference
        if len(ordered_spks) >= 2 and spk_disp_scores:
            s0, s1 = ordered_spks[0], ordered_spks[1]
            def _mean(xs: list[float]) -> float:
                return sum(xs) / len(xs) if xs else -99.0
            score_direct = (_mean(spk_disp_scores[s0]["A"]) - _mean(spk_disp_scores[s0]["B"])) + (
                _mean(spk_disp_scores[s1]["B"]) - _mean(spk_disp_scores[s1]["A"])
            )
            score_swap = (_mean(spk_disp_scores[s0]["B"]) - _mean(spk_disp_scores[s0]["A"])) + (
                _mean(spk_disp_scores[s1]["A"]) - _mean(spk_disp_scores[s1]["B"])
            )
            if score_direct >= score_swap:
                spk_to_display[s0], spk_to_display[s1] = "A", "B"
            else:
                spk_to_display[s0], spk_to_display[s1] = "B", "A"
            mapping_source = "av_asd_turn_correlation"
        else:
            for idx, spk in enumerate(ordered_spks[:2]):
                spk_to_display[spk] = "A" if idx == 0 else "B"
            mapping_source = "first_appearance_order"
    else:
        for idx, spk in enumerate(ordered_spks[:2]):
            spk_to_display[spk] = "A" if idx == 0 else "B"
        mapping_source = "audio_only_first_appearance"

    display_to_face = {v: k for k, v in face_to_display.items()}
    mappings: list[dict[str, Any]] = []
    for spk in ordered_spks:
        disp = spk_to_display.get(spk, "UNK")
        mappings.append(
            {
                "speaker_id": spk,
                "face_id": display_to_face.get(disp),
                "display_id": disp,
                "mapping_source": mapping_source,
            }
        )
    # Include any unmapped face_id (e.g. if audio had fewer speakers)
    mapped_faces = {m["face_id"] for m in mappings if m["face_id"] is not None}
    for fid, disp in sorted(face_to_display.items()):
        if fid not in mapped_faces:
            mappings.append(
                {
                    "speaker_id": None,
                    "face_id": fid,
                    "display_id": disp,
                    "mapping_source": "spatial_layout_only",
                }
            )
    return mappings


def attribute_mvp_predictions(
    transcript_units: list[dict[str, Any]],
    diarization_tracks: list[dict[str, Any]],
    identity_mapping: list[dict[str, Any]],
    face_asd_frames: list[dict[str, Any]] | None = None,
    *,
    strategy: str = "audio_only_mvp",
) -> list[dict[str, Any]]:
    """Attribute each transcript unit to A, B, or UNK using audio overlap (+ optional visual ASD)."""
    spk_to_disp = {m["speaker_id"]: m["display_id"] for m in identity_mapping if m["speaker_id"] is not None}
    face_to_disp = {m["face_id"]: m["display_id"] for m in identity_mapping if m["face_id"] is not None}
    unit_aud_scores = compute_audio_unit_scores(transcript_units, diarization_tracks)

    predictions: list[dict[str, Any]] = []
    for unit, spk_ov in zip(transcript_units, unit_aud_scores):
        u0, u1 = float(unit["start_s"]), float(unit["end_s"])
        aud_disp: dict[str, float] = {"A": 0.0, "B": 0.0}
        for spk, ov in spk_ov.items():
            disp = spk_to_disp.get(spk)
            if disp in aud_disp:
                aud_disp[disp] += ov

        av_disp: dict[str, float] = {}
        if face_asd_frames and face_to_disp:
            raw_by_disp: dict[str, list[float]] = defaultdict(list)
            for fr in face_asd_frames:
                ts = float(fr["timestamp_s"])
                if u0 <= ts < u1 and fr.get("visible", True):
                    disp = face_to_disp.get(fr["face_id"])
                    if disp in ("A", "B"):
                        raw_by_disp[disp].append(float(fr["asd_score"]))
            for disp, vals in raw_by_disp.items():
                if vals:
                    # Logistic transform for display comparability only
                    mean_logit = sum(vals) / len(vals)
                    av_disp[disp] = round(1.0 / (1.0 + pow(2.718281828, -mean_logit)), 4)

        best_aud_disp = max(aud_disp.items(), key=lambda kv: kv[1])
        audio_top_score = round(best_aud_disp[1], 4)
        if audio_top_score <= 0.0:
            chosen = "UNK"
            if av_disp:
                best_av = max(av_disp.items(), key=lambda kv: kv[1])
                if best_av[1] >= 0.5 and strategy != "audio_only_mvp":
                    chosen = best_av[0]
        else:
            # Handle tie
            if abs(aud_disp["A"] - aud_disp["B"]) < 1e-4:
                chosen = "UNK"
            else:
                chosen = best_aud_disp[0]

        av_score = av_disp.get(chosen) if chosen in av_disp else (max(av_disp.values()) if av_disp else None)
        predictions.append(
            {
                "unit_id": unit["unit_id"],
                "start_s": unit["start_s"],
                "end_s": unit["end_s"],
                "text": unit["text"],
                "display_id": chosen,
                "strategy": strategy,
                "audio_score": audio_top_score,
                "audio_scores_by_id": aud_disp,
                "av_score": av_score,
                "av_scores_by_id": av_disp,
                "visual_weight": 0.0 if strategy == "audio_only_mvp" else 0.0,
            }
        )
    return predictions


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    cs_total = int(round(sec * 100.0))
    cs = cs_total % 100
    s_total = cs_total // 100
    s = s_total % 60
    m_total = s_total // 60
    m = m_total % 60
    h = m_total // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _fmt_srt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    ms_total = int(round(sec * 1000.0))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    s = s_total % 60
    m_total = s_total // 60
    m = m_total % 60
    h = m_total // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_ass_subtitles(
    predictions: list[dict[str, Any]],
    out_path: str | Path,
    *,
    play_res_x: int = 1280,
    play_res_y: int = 720,
    font_name: str = "Noto Sans CJK SC",
    font_size: int = 40,
) -> Path:
    """Write color-coded Chinese ASS subtitles ([A] cyan, [B] amber, [UNK] gray)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header = f"""[Script Info]
Title: Chinese Two-Speaker Attributed Subtitles
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: SpkA,{font_name},{font_size},&H00FFE080,&H000000FF,&H00181818,&H80000000,1,0,0,0,100,100,0,0,3,2.5,0,2,40,40,36,1
Style: SpkB,{font_name},{font_size},&H0080DCFF,&H000000FF,&H00181818,&H80000000,1,0,0,0,100,100,0,0,3,2.5,0,2,40,40,36,1
Style: SpkUNK,{font_name},{font_size},&H00CCCCCC,&H000000FF,&H00181818,&H80000000,1,0,0,0,100,100,0,0,3,2.5,0,2,40,40,36,1
Style: Badge,{font_name},26,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,3,2,0,7,20,20,16,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    style_map = {"A": "SpkA", "B": "SpkB"}
    for pred in predictions:
        disp = pred["display_id"]
        style = style_map.get(disp, "SpkUNK")
        st = _fmt_ass_time(pred["start_s"])
        en = _fmt_ass_time(max(pred["end_s"], pred["start_s"] + 0.1))
        txt = str(pred["text"]).replace("\n", " ")
        lines.append(f"Dialogue: 0,{st},{en},{style},{disp},0,0,0,,[{disp}] {txt}\n")

    out_p.write_text("".join(lines), encoding="utf-8")
    return out_p


def write_srt_subtitles(predictions: list[dict[str, Any]], out_path: str | Path) -> Path:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for idx, pred in enumerate(predictions, start=1):
        st = _fmt_srt_time(pred["start_s"])
        en = _fmt_srt_time(max(pred["end_s"], pred["start_s"] + 0.1))
        blocks.append(f"{idx}\n{st} --> {en}\n[{pred['display_id']}] {pred['text']}\n")
    out_p.write_text("\n".join(blocks), encoding="utf-8")
    return out_p


def render_subtitled_video(
    video_path: str | Path,
    ass_path: str | Path,
    out_video_path: str | Path,
    *,
    audio_override_path: str | Path | None = None,
) -> Path:
    """Burn ASS subtitles onto MP4 via FFmpeg."""
    out_p = Path(out_video_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Escape colons/backslashes for ffmpeg filter arg
    ass_escaped = str(Path(ass_path).resolve()).replace("\\", "\\\\").replace(":", "\\:")
    cmd = ["ffmpeg", "-y", "-i", str(video_path)]
    if audio_override_path is not None:
        cmd.extend(["-i", str(audio_override_path), "-map", "0:v:0", "-map", "1:a:0"])
    cmd.extend([
        "-vf", f"ass={ass_escaped}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest",
        str(out_p), "-loglevel", "error",
    ])
    subprocess.run(cmd, check=True)
    return out_p
