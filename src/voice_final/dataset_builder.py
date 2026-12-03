"""Build speaker-disjoint Chinese two-speaker benchmark clips from open datasets.

Primary dataset: BAAI/Chinese-LiPS (val.zip, CC BY-NC-SA-4.0)
External cross-domain dataset: FreedomIntelligence/TalkVid (TalkVid-bench/Chinese, CC BY-NC-4.0)
"""

from __future__ import annotations

import csv
import gc
import json
import random
import subprocess
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch

from voice_final.asd_lrasd import LR_ASD_ROOT, _ensure_lrasd_imports


def _resolve_chinese_lips_root(val_extracted_dir: Path) -> Path:
    if (val_extracted_dir / "val").is_dir():
        return val_extracted_dir / "val"
    return val_extracted_dir


def _resolve_chinese_lips_file(val_root: Path, csv_rel_path: str) -> Path:
    p1 = val_root / csv_rel_path
    if p1.exists():
        return p1
    parts = Path(csv_rel_path).parts
    if len(parts) > 1:
        p2 = val_root / Path(*parts[1:])
        if p2.exists():
            return p2
    return p1


class _FaceCenterEstimator:
    """Lightweight S3FD single-frame estimator to keep cropped faces well-centered."""

    def __init__(self, device: str = "cuda:0") -> None:
        S3FDNet, _, nms_ = _ensure_lrasd_imports()
        self.device = device if torch.cuda.is_available() else "cpu"
        self.nms_ = nms_
        self.net = S3FDNet(device=self.device).to(self.device)
        sfd_w = LR_ASD_ROOT / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"
        self.net.load_state_dict(torch.load(str(sfd_w), map_location=self.device, weights_only=False))
        self.net.eval()
        self.img_mean = np.array([104.0, 117.0, 123.0], dtype=np.float32)[:, None, None]

    def estimate_cx(self, video_path: Path) -> float | None:
        cap = cv2.VideoCapture(str(video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
        ok, img = cap.read()
        cap.release()
        if not ok or img is None:
            return None
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sc = cv2.resize(rgb, dsize=(0, 0), fx=0.25, fy=0.25)
        sc = np.swapaxes(np.swapaxes(sc, 1, 2), 1, 0)[[2, 1, 0], :, :].astype(np.float32) - self.img_mean
        sc = sc[[2, 1, 0], :, :]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="An output with one or more elements was resized.*")
            with torch.no_grad():
                y = self.net(torch.from_numpy(sc).unsqueeze(0).to(self.device)).data
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        best_score = 0.0
        best_cx = None
        for i in range(y.size(1)):
            j = 0
            while j < y.size(2) and float(y[0, i, j, 0]) > 0.8:
                sc_val = float(y[0, i, j, 0])
                if sc_val > best_score:
                    pt = (y[0, i, j, 1:] * scale).cpu().numpy()
                    best_score = sc_val
                    best_cx = float((pt[0] + pt[2]) * 0.5)
                j += 1
        return best_cx

    def close(self) -> None:
        del self.net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _extract_25fps_crop_and_16k(
    video_path: Path,
    audio_src_path: Path,
    *,
    face_cx: float | None,
    target_rms: float = 0.08,
    fps: int = 25,
    sr: int = 16000,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert clip to 25fps 640x720 center-cropped frames + normalized 16k mono float32 audio."""
    with tempfile.TemporaryDirectory(prefix="clip_prep_") as td:
        tmp = Path(td)
        frames_dir = tmp / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        wav_out = tmp / "audio_16k.wav"

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-r", str(fps), "-qscale:v", "2", str(frames_dir / "%05d.jpg"), "-loglevel", "error"],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(audio_src_path), "-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le", str(wav_out), "-loglevel", "error"],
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
            scale = 720.0 / h
            new_w = int(round(w * scale))
            if new_w < 640:
                # Aspect ratio narrower than 640x720: scale width to 640 and center-crop/pad height
                scale_w = 640.0 / w
                new_h = int(round(h * scale_w))
                resized = cv2.resize(img, (640, new_h), interpolation=cv2.INTER_AREA)
                if new_h >= 720:
                    y0 = (new_h - 720) // 2
                    crop = resized[y0 : y0 + 720, :].copy()
                else:
                    pad_t = (720 - new_h) // 2
                    pad_b = 720 - new_h - pad_t
                    crop = cv2.copyMakeBorder(resized, pad_t, pad_b, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            else:
                resized = cv2.resize(img, (new_w, 720), interpolation=cv2.INTER_AREA)
                cx_scaled = (face_cx * scale) if face_cx is not None else (new_w * 0.5)
                x0 = int(round(cx_scaled - 320))
                x0 = max(0, min(new_w - 640, x0))
                crop = resized[:, x0 : x0 + 640].copy()
            frames.append(crop)

        samples_per_frame = sr // fps
        n_frames = min(len(frames), len(audio) // samples_per_frame)
        return frames[:n_frames], audio[: n_frames * samples_per_frame]


def _make_idle_pingpong(
    utterance_pool: list[tuple[list[np.ndarray], np.ndarray]],
    *,
    fps: int = 25,
    sr: int = 16000,
    win_frames: int = 15,
) -> list[np.ndarray]:
    """Select the window with lowest combined audio energy & mouth-region motion, then ping-pong loop."""
    samples_per_frame = sr // fps
    win_samples = win_frames * samples_per_frame
    best_seg: list[np.ndarray] | None = None
    best_score = float("inf")

    for frames, audio in utterance_pool:
        if len(frames) < win_frames:
            continue
        h, w = frames[0].shape[:2]
        # Compute per-frame lower-center face motion (mouth/chin ROI)
        roi_y0, roi_y1 = int(h * 0.42), int(h * 0.85)
        roi_x0, roi_x1 = int(w * 0.25), int(w * 0.75)
        motion = np.zeros(len(frames), dtype=np.float64)
        for fi in range(1, len(frames)):
            diff = cv2.absdiff(
                frames[fi][roi_y0:roi_y1, roi_x0:roi_x1],
                frames[fi - 1][roi_y0:roi_y1, roi_x0:roi_x1],
            )
            motion[fi] = float(np.mean(diff))
        motion_norm = motion / (float(np.max(motion)) + 1e-6)

        frame_e = np.array(
            [float(np.mean(audio[f0 * samples_per_frame : (f0 + 1) * samples_per_frame] ** 2)) for f0 in range(len(frames))],
            dtype=np.float64,
        )
        e_norm = frame_e / (float(np.max(frame_e)) + 1e-12)

        for f0 in range(0, len(frames) - win_frames + 1):
            s0 = f0 * samples_per_frame
            win_e = float(np.mean(e_norm[f0 : f0 + win_frames]))
            win_m = float(np.mean(motion_norm[f0 : f0 + win_frames]))
            # Strongly penalize windows with high speech energy OR active lip motion
            score = win_e + 0.5 * win_m
            if score < best_score:
                best_score = score
                best_seg = frames[f0 : f0 + win_frames]

    if best_seg is None:
        best_seg = utterance_pool[0][0][: min(win_frames, len(utterance_pool[0][0]))]
    if len(best_seg) < 3:
        return best_seg
    return best_seg + best_seg[-2:0:-1]


def _compose_two_speaker_clip(
    *,
    clip_id: str,
    split: str,
    utts_a: list[dict[str, Any]],
    utts_b: list[dict[str, Any]],
    idle_a: list[np.ndarray],
    idle_b: list[np.ndarray],
    out_dir: Path,
    seed: int,
    eval_turns: int,
    overlap_turns: int,
    source_meta: dict[str, Any],
    fps: int = 25,
    sr: int = 16000,
) -> dict[str, Any]:
    """Assemble alternating + overlapping two-speaker conversation and write MP4/WAV/reference.json."""
    rng = random.Random(seed)
    samples_per_frame = sr // fps  # 640

    # First utterance of each speaker goes to calibration; remaining go to evaluation
    calib_a, eval_a = utts_a[0], utts_a[1:]
    calib_b, eval_b = utts_b[0], utts_b[1:]

    # Build ordered turn plan: (speaker, utt_dict, is_calibration, overlap_prev_s)
    plan: list[tuple[str, dict[str, Any], bool, float]] = [
        ("A", calib_a, True, 0.0),
        ("B", calib_b, True, 0.0),
    ]
    n_pairs = eval_turns // 2
    eval_seq: list[tuple[str, dict[str, Any]]] = []
    for i in range(n_pairs):
        eval_seq.append(("A", eval_a[i % len(eval_a)]))
        eval_seq.append(("B", eval_b[i % len(eval_b)]))

    # Choose evenly spaced evaluation turn transitions >= index 2 to insert controlled overlaps
    candidate_ov_indices = list(range(2, len(eval_seq) - 1, 2))
    ov_indices = set(candidate_ov_indices[:overlap_turns])

    for idx, (spk, utt) in enumerate(eval_seq):
        ov_s = round(rng.uniform(0.55, 0.85), 2) if idx in ov_indices else 0.0
        plan.append((spk, utt, False, ov_s))

    # Compute exact start_frame and end_frame for every turn
    cur_frame = int(round(0.48 * fps))  # 0.48s initial pause
    scheduled_turns: list[dict[str, Any]] = []
    calib_end_frame = 0

    for t_idx, (spk, utt, is_calib, ov_s) in enumerate(plan):
        n_fr = len(utt["frames"])
        if t_idx == 2:
            # Extra pause separating calibration from evaluation
            cur_frame += int(round(0.36 * fps))
            calib_end_frame = cur_frame
        if ov_s > 0.0 and scheduled_turns:
            prev_end_f = scheduled_turns[-1]["end_frame"]
            prev_dur_f = scheduled_turns[-1]["end_frame"] - scheduled_turns[-1]["start_frame"]
            ov_f = min(int(round(ov_s * fps)), max(5, prev_dur_f // 3), max(5, n_fr // 3))
            start_f = prev_end_f - ov_f
        else:
            start_f = cur_frame

        end_f = start_f + n_fr
        scheduled_turns.append(
            {
                "turn_id": f"t_{t_idx + 1:03d}",
                "speaker_id": spk,
                "utterance_id": utt["id"],
                "start_frame": start_f,
                "end_frame": end_f,
                "start_s": round(start_f / float(fps), 3),
                "end_s": round(end_f / float(fps), 3),
                "text": utt["text"],
                "is_calibration": is_calib,
                "frames": utt["frames"],
                "audio": utt["audio"],
            }
        )
        gap_s = 0.48 if is_calib else rng.uniform(0.28, 0.52)
        cur_frame = end_f + int(round(gap_s * fps))

    total_frames = max(t["end_frame"] for t in scheduled_turns) + int(round(0.52 * fps))
    total_samples = total_frames * samples_per_frame

    # Initialize both halves with ping-pong looped idle frames
    left_frames = [idle_a[i % len(idle_a)] for i in range(total_frames)]
    right_frames = [idle_b[i % len(idle_b)] for i in range(total_frames)]
    audio_buf = np.zeros(total_samples, dtype=np.float32)

    for st in scheduled_turns:
        f0, f1 = st["start_frame"], st["end_frame"]
        if st["speaker_id"] == "A":
            for k, fi in enumerate(range(f0, f1)):
                left_frames[fi] = st["frames"][k]
        else:
            for k, fi in enumerate(range(f0, f1)):
                right_frames[fi] = st["frames"][k]
        s0 = f0 * samples_per_frame
        s1 = s0 + len(st["audio"])
        audio_buf[s0:s1] += st["audio"]

    peak = float(np.max(np.abs(audio_buf)))
    if peak > 0.95:
        audio_buf = (audio_buf * (0.95 / peak)).astype(np.float32)

    # Compute exact pairwise overlap intervals
    turns_a = [t for t in scheduled_turns if t["speaker_id"] == "A"]
    turns_b = [t for t in scheduled_turns if t["speaker_id"] == "B"]
    overlap_intervals: list[dict[str, Any]] = []
    for ta in turns_a:
        for tb in turns_b:
            o0 = max(ta["start_s"], tb["start_s"])
            o1 = min(ta["end_s"], tb["end_s"])
            if o1 > o0 + 1e-3:
                overlap_intervals.append({"start_s": round(o0, 3), "end_s": round(o1, 3), "speakers": ["A", "B"]})

    overlap_intervals.sort(key=lambda x: x["start_s"])

    clip_dir = out_dir / split / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    clean_wav = clip_dir / "clean.wav"
    clean_mp4 = clip_dir / "clean.mp4"
    sf.write(str(clean_wav), audio_buf, sr, subtype="PCM_16")

    with tempfile.TemporaryDirectory(prefix=f"mux_{clip_id}_") as td:
        raw_avi = Path(td) / "canvas.avi"
        writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (1280, 720))
        for fa, fb in zip(left_frames, right_frames):
            canvas = np.hstack([fa, fb])
            canvas[:, 639:641] = (40, 40, 40)
            writer.write(canvas)
        writer.release()

        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_avi), "-i", str(clean_wav),
                "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(clean_mp4), "-loglevel", "error",
            ],
            check=True,
        )

    duration_s = round(total_frames / float(fps), 3)
    calib_end_s = round(calib_end_frame / float(fps), 3)

    clean_turns_meta = []
    for st in scheduled_turns:
        has_ov = any(not (ov["end_s"] <= st["start_s"] or ov["start_s"] >= st["end_s"]) for ov in overlap_intervals)
        clean_turns_meta.append(
            {
                "turn_id": st["turn_id"],
                "speaker_id": st["speaker_id"],
                "utterance_id": st["utterance_id"],
                "start_s": st["start_s"],
                "end_s": st["end_s"],
                "text": st["text"],
                "is_calibration": st["is_calibration"],
                "has_overlap": has_ov,
                "visible_A": True,
                "visible_B": True,
            }
        )

    eval_speech_s = sum(t["end_s"] - t["start_s"] for t in clean_turns_meta if not t["is_calibration"])
    total_ov_s = sum(o["end_s"] - o["start_s"] for o in overlap_intervals)

    ref = {
        "clip_id": clip_id,
        "split": split,
        **source_meta,
        "duration_s": duration_s,
        "fps": fps,
        "sample_rate": sr,
        "num_frames": total_frames,
        "calib_end_s": calib_end_s,
        "eval_start_s": calib_end_s,
        "valid_common_interval": [round(calib_end_s + 1.0, 3), round(duration_s - 1.0, 3)],
        "clean_wav": str(clean_wav),
        "clean_mp4": str(clean_mp4),
        "turns": clean_turns_meta,
        "overlap_intervals": overlap_intervals,
        "total_eval_speech_s": round(eval_speech_s, 3),
        "total_overlap_s": round(total_ov_s, 3),
    }
    (clip_dir / "reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
    return ref


def build_chinese_lips_splits(
    cfg: dict[str, Any],
    *,
    raw_root: Path,
    out_dir: Path,
    source_sha: str,
) -> list[dict[str, Any]]:
    """Build speaker-disjoint demo/dev/test splits from BAAI/Chinese-LiPS val.zip."""
    meta_csv = raw_root / "meta_valid.csv"
    val_root = _resolve_chinese_lips_root(raw_root / "val_extracted")

    by_spk: dict[str, list[dict[str, str]]] = defaultdict(list)
    with meta_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            spk = row["WAV"].split("/")[1]
            by_spk[spk].append(row)

    face_est = _FaceCenterEstimator(device="cuda:0")
    seed = int(cfg["seed"])
    fps = int(cfg["fps"])
    sr = int(cfg["sample_rate"])
    built_refs: list[dict[str, Any]] = []

    try:
        for split_name in ["demo", "dev", "test"]:
            for c_idx, spec in enumerate(cfg["chinese_lips_splits"][split_name]):
                clip_id = spec["clip_id"]
                spk_a, spk_b = spec["speaker_a"], spec["speaker_b"]
                need_a = 1 + int(spec["eval_turns"]) // 2
                need_b = 1 + int(spec["eval_turns"]) // 2

                def _select_utts(spk_id: str, need_cnt: int, sub_seed: int) -> tuple[list[dict[str, Any]], float | None]:
                    cands = list(by_spk[spk_id])
                    rng = random.Random(sub_seed)
                    rng.shuffle(cands)
                    picked = []
                    cx_ref = None
                    for r in cands:
                        wp = _resolve_chinese_lips_file(val_root, r["WAV"])
                        fp = _resolve_chinese_lips_file(val_root, r["FACE"])
                        if not wp.exists() or not fp.exists():
                            continue
                        dur = sf.info(str(wp)).duration
                        if not (2.0 <= dur <= 10.5):
                            continue
                        if len(r["TEXT"].strip()) < 10:
                            continue
                        if cx_ref is None:
                            cx_ref = face_est.estimate_cx(fp)
                        frames, audio = _extract_25fps_crop_and_16k(fp, wp, face_cx=cx_ref, fps=fps, sr=sr)
                        if len(frames) < fps * 2:
                            continue
                        picked.append({"id": r["ID"], "text": r["TEXT"].strip(), "frames": frames, "audio": audio})
                        if len(picked) >= need_cnt:
                            break
                    if len(picked) < need_cnt:
                        raise RuntimeError(f"Insufficient valid utterances for {spk_id}: got {len(picked)} < {need_cnt}")
                    return picked, cx_ref

                utts_a, _ = _select_utts(spk_a, need_a, seed + c_idx * 101 + 1)
                utts_b, _ = _select_utts(spk_b, need_b, seed + c_idx * 101 + 2)
                idle_a = _make_idle_pingpong([(u["frames"], u["audio"]) for u in utts_a], fps=fps, sr=sr)
                idle_b = _make_idle_pingpong([(u["frames"], u["audio"]) for u in utts_b], fps=fps, sr=sr)

                parts_a = spk_a.split("_")
                parts_b = spk_b.split("_")
                source_meta = {
                    "source_dataset": "BAAI/Chinese-LiPS",
                    "source_split": "valid",
                    "source_sha": source_sha,
                    "license": "CC BY-NC-SA-4.0",
                    "transcript_source": "human_verified_dataset_gt",
                    "pair_type": spec["pair_type"],
                    "speakers": {
                        "A": {"speaker_id": spk_a, "age": parts_a[1], "gender": parts_a[2], "topic": parts_a[3], "position": "left"},
                        "B": {"speaker_id": spk_b, "age": parts_b[1], "gender": parts_b[2], "topic": parts_b[3], "position": "right"},
                    },
                }

                ref = _compose_two_speaker_clip(
                    clip_id=clip_id,
                    split=split_name,
                    utts_a=utts_a,
                    utts_b=utts_b,
                    idle_a=idle_a,
                    idle_b=idle_b,
                    out_dir=out_dir,
                    seed=seed + c_idx * 17,
                    eval_turns=int(spec["eval_turns"]),
                    overlap_turns=int(spec["overlap_turns"]),
                    source_meta=source_meta,
                    fps=fps,
                    sr=sr,
                )
                built_refs.append(ref)
                utts_a.clear()
                utts_b.clear()
                idle_a.clear()
                idle_b.clear()
                gc.collect()
                print(f"[Chinese-LiPS] Built {split_name}/{clip_id}: dur={ref['duration_s']}s, eval_speech={ref['total_eval_speech_s']}s, overlap={ref['total_overlap_s']}s")
    finally:
        face_est.close()

    return built_refs


def build_ext_talkvid_split(
    *,
    probe_json: Path,
    out_dir: Path,
    source_sha: str,
    seed: int = 20261203,
    fps: int = 25,
    sr: int = 16000,
) -> list[dict[str, Any]]:
    """Build cross-domain external validation clips from FreedomIntelligence/TalkVid Chinese."""
    probe_map = {Path(item["file"]).name: item for item in json.loads(probe_json.read_text(encoding="utf-8"))}

    # Disjoint from MVP speakers (A8fi4PhdCoM, m3zx0crioes)
    ext_specs = [
        {
            "clip_id": "ext_01",
            "file_a": "videovideopUomsHBPjAU-scene11_scene6.mp4",
            "file_b": "videovideo_DWiGs8QEoXM-scene4_scene7.mp4",
        },
        {
            "clip_id": "ext_02",
            "file_a": "videovideoRZbAO6Xq9GU-scene5_scene56.mp4",
            "file_b": "videovideoC31IJoDcBhA-scene14_scene3.mp4",
        },
    ]

    refs: list[dict[str, Any]] = []
    for idx, spec in enumerate(ext_specs):
        ia = probe_map[spec["file_a"]]
        ib = probe_map[spec["file_b"]]
        pa = Path(ia["file"])
        pb = Path(ib["file"])
        cxa = (ia["faces"][0][0] + ia["faces"][0][2]) * 0.5
        cxb = (ib["faces"][0][0] + ib["faces"][0][2]) * 0.5

        fa, aa = _extract_25fps_crop_and_16k(pa, pa, face_cx=cxa, fps=fps, sr=sr)
        fb, ab = _extract_25fps_crop_and_16k(pb, pb, face_cx=cxb, fps=fps, sr=sr)

        # 1 calib turn + 2 eval turns per speaker (~33 s clip with 1 overlap)
        utts_a = [{"id": f"{pa.stem}_c{k}", "text": ia["text"], "frames": fa, "audio": aa} for k in range(3)]
        utts_b = [{"id": f"{pb.stem}_c{k}", "text": ib["text"], "frames": fb, "audio": ab} for k in range(3)]
        idle_a = _make_idle_pingpong([(fa, aa)], fps=fps, sr=sr)
        idle_b = _make_idle_pingpong([(fb, ab)], fps=fps, sr=sr)

        source_meta = {
            "source_dataset": "FreedomIntelligence/TalkVid",
            "source_split": "TalkVid-bench/Chinese",
            "source_sha": source_sha,
            "license": "CC BY-NC-4.0",
            "transcript_source": "qwen3_asr_clean_single_speaker_audited",
            "pair_type": "in_the_wild_web",
            "speakers": {
                "A": {"speaker_id": pa.stem, "position": "left"},
                "B": {"speaker_id": pb.stem, "position": "right"},
            },
        }
        ref = _compose_two_speaker_clip(
            clip_id=spec["clip_id"],
            split="ext_talkvid",
            utts_a=utts_a,
            utts_b=utts_b,
            idle_a=idle_a,
            idle_b=idle_b,
            out_dir=out_dir,
            seed=seed + 500 + idx,
            eval_turns=4,
            overlap_turns=1,
            source_meta=source_meta,
            fps=fps,
            sr=sr,
        )
        refs.append(ref)
        print(f"[TalkVid] Built ext_talkvid/{spec['clip_id']}: dur={ref['duration_s']}s, eval_speech={ref['total_eval_speech_s']}s, overlap={ref['total_overlap_s']}s")

    return refs
