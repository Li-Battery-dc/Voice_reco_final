"""LR-ASD wrapper: S3FD face detection + IoU tracking + raw pre-smoothing ASD scores."""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import python_speech_features
import torch
from scipy import signal
from scipy.io import wavfile

from voice_final.schema import get_peak_rss_mb, track_gpu_memory

REPO_ROOT = Path(__file__).resolve().parents[2]
LR_ASD_ROOT = REPO_ROOT / "repos" / "LR-ASD"


def _nms_safe(dets: np.ndarray, thresh: float) -> np.ndarray:
    """Drop-in replacement for upstream s3fd/box_utils.py:nms_ fixing deprecated np.int."""
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-12)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return np.array(keep, dtype=int)


_LRASD_CACHE: tuple[Any, Any, Any] | None = None


def _ensure_lrasd_imports():
    """Import LR-ASD S3FDNet, ASD, and safe nms_ while avoiding sys.modules['model'] collisions (e.g. nagisa)."""
    global _LRASD_CACHE
    if _LRASD_CACHE is not None:
        return _LRASD_CACHE

    lrasd_str = str(LR_ASD_ROOT)
    orig_sys_path = list(sys.path)
    # PEP 420 namespace packages (repos/LR-ASD/model) lose to any regular model.py on sys.path (nagisa/model.py).
    sys.path[:] = [lrasd_str] + [p for p in orig_sys_path if "nagisa" not in p and p != lrasd_str]

    saved_modules: dict[str, Any] = {}
    for mod_name in list(sys.modules.keys()):
        if mod_name == "model" or mod_name.startswith("model.") or mod_name == "loss":
            saved_modules[mod_name] = sys.modules.pop(mod_name)

    orig_cwd = os.getcwd()
    try:
        import importlib

        os.chdir(lrasd_str)
        importlib.invalidate_caches()
        import model.faceDetector.s3fd.box_utils as box_utils

        box_utils.nms_ = _nms_safe
        from ASD import ASD
        from model.faceDetector.s3fd.nets import S3FDNet

        _LRASD_CACHE = (S3FDNet, ASD, _nms_safe)
    finally:
        os.chdir(orig_cwd)
        for mod_name in list(sys.modules.keys()):
            if mod_name == "model" or mod_name.startswith("model.") or mod_name == "loss":
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_modules)
        sys.path[:] = orig_sys_path

    return _LRASD_CACHE


def _get_lrasd_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(LR_ASD_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _bbox_iou(box_a: list[float] | np.ndarray, box_b: list[float] | np.ndarray) -> float:
    x_a = max(float(box_a[0]), float(box_b[0]))
    y_a = max(float(box_a[1]), float(box_b[1]))
    x_b = min(float(box_a[2]), float(box_b[2]))
    y_b = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x_b - x_a) * max(0.0, y_b - y_a)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    return inter / float(area_a + area_b - inter + 1e-12)


def _track_shot(
    scene_faces: list[list[dict[str, Any]]],
    *,
    iou_thres: float = 0.5,
    num_failed_det: int = 10,
    min_track: int = 10,
    min_face_size: int = 1,
) -> list[dict[str, Any]]:
    """Track faces across contiguous frames inside a scene (mirrors Columbia_test.py)."""
    # Deep copy lists so mutation does not surprise callers
    frames_pool = [list(f) for f in scene_faces]
    tracks: list[dict[str, Any]] = []
    while True:
        track: list[dict[str, Any]] = []
        for frame_faces in frames_pool:
            for face in list(frame_faces):
                if not track:
                    track.append(face)
                    frame_faces.remove(face)
                elif face["frame"] - track[-1]["frame"] <= num_failed_det:
                    if _bbox_iou(face["bbox"], track[-1]["bbox"]) > iou_thres:
                        track.append(face)
                        frame_faces.remove(face)
                        continue
                else:
                    break
        if not track:
            break
        if len(track) > min_track:
            frame_num = np.array([f["frame"] for f in track], dtype=int)
            bboxes = np.array([np.array(f["bbox"], dtype=float) for f in track])
            frame_i = np.arange(frame_num[0], frame_num[-1] + 1)
            bboxes_i = np.stack([np.interp(frame_i, frame_num, bboxes[:, j]) for j in range(4)], axis=1)
            mean_w = float(np.mean(bboxes_i[:, 2] - bboxes_i[:, 0]))
            mean_h = float(np.mean(bboxes_i[:, 3] - bboxes_i[:, 1]))
            if max(mean_w, mean_h) > min_face_size:
                tracks.append({"frame": frame_i, "bbox": bboxes_i})
    return tracks


def _probe_has_video_stream(video_path: str | Path) -> bool:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video_path)],
            capture_output=True, text=True, check=True,
        )
        return "video" in res.stdout
    except Exception:
        return False


def run_lrasd(
    video_path: str | Path | None,
    audio_path: str | Path | None = None,
    *,
    asd_weight_rel: str = "weight/pretrain_AVA.model",
    device: str = "cuda:0",
    facedet_scale: float = 0.25,
    conf_th: float = 0.9,
    min_track: int = 10,
    num_failed_det: int = 10,
    crop_scale: float = 0.40,
) -> dict[str, Any]:
    """Run S3FD + IoU face tracking + LR-ASD on a video file.

    Returns pre-smoothing, unrounded per-frame raw ASD logits (`asd_score`) from
    `lossAV.forward(out, labels=None)` at 25 fps timestamps (`frame_idx / 25.0`).
    """
    lrasd_commit = _get_lrasd_commit()
    asd_weight_path = LR_ASD_ROOT / asd_weight_rel
    sfd_weight_path = LR_ASD_ROOT / "model" / "faceDetector" / "s3fd" / "sfd_face.pth"

    if video_path is None or not Path(video_path).exists() or not _probe_has_video_stream(video_path):
        return {
            "face_asd_frames": [],
            "tracks_summary": [],
            "model_versions": {
                "lrasd_commit": lrasd_commit,
                "asd_weight": asd_weight_rel,
                "sfd_weight": "model/faceDetector/s3fd/sfd_face.pth",
            },
            "metrics": {
                "status": "skipped_no_video",
                "num_frames_25fps": 0,
                "num_tracks": 0,
                "load_time_s": 0.0,
                "face_detect_time_s": 0.0,
                "asd_infer_time_s": 0.0,
                "peak_gpu_mem_mb": 0.0,
                "peak_rss_mb": get_peak_rss_mb(),
            },
        }

    S3FDNet, ASD, nms_ = _ensure_lrasd_imports()
    from scenedetect.detectors import ContentDetector
    from scenedetect.scene_manager import SceneManager
    from scenedetect.stats_manager import StatsManager
    from scenedetect.video_manager import VideoManager

    with tempfile.TemporaryDirectory(prefix="lrasd_work_") as tmpdir:
        tmp = Path(tmpdir)
        norm_video = tmp / "video_25fps.avi"
        frames_dir = tmp / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        norm_wav = tmp / "audio_16k.wav"

        t_prep0 = time.perf_counter()
        # Normalize video to exact 25 fps and extract frames
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-qscale:v", "2", "-r", "25", "-an", str(norm_video), "-loglevel", "error"],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(norm_video), "-qscale:v", "2", "-f", "image2", str(frames_dir / "%06d.jpg"), "-loglevel", "error"],
            check=True,
        )
        audio_src = str(audio_path) if audio_path is not None else str(video_path)
        subprocess.run(
            ["ffmpeg", "-y", "-i", audio_src, "-ac", "1", "-vn", "-acodec", "pcm_s16le", "-ar", "16000", str(norm_wav), "-loglevel", "error"],
            check=True,
        )
        prep_time_s = round(time.perf_counter() - t_prep0, 3)

        flist = sorted(frames_dir.glob("*.jpg"))
        num_frames = len(flist)
        if num_frames == 0:
            return {
                "face_asd_frames": [],
                "tracks_summary": [],
                "model_versions": {"lrasd_commit": lrasd_commit, "asd_weight": asd_weight_rel},
                "metrics": {"status": "empty_frames", "num_frames_25fps": 0, "num_tracks": 0},
            }

        sample_img = cv2.imread(str(flist[0]))
        frame_h, frame_w = sample_img.shape[:2]

        # Scene detection
        vm = VideoManager([str(norm_video)])
        sm = SceneManager(StatsManager())
        sm.add_detector(ContentDetector())
        base_tc = vm.get_base_timecode()
        vm.set_downscale_factor()
        vm.start()
        sm.detect_scenes(frame_source=vm)
        scene_list = sm.get_scene_list(base_tc)
        if not scene_list:
            scene_list = [(vm.get_base_timecode(), vm.get_current_timecode())]
        vm.release()

        # Load S3FD
        with track_gpu_memory(device) as sfd_load_mem:
            s3fd_net = S3FDNet(device=device).to(device)
            sfd_state = torch.load(str(sfd_weight_path), map_location=device, weights_only=False)
            s3fd_net.load_state_dict(sfd_state)
            s3fd_net.eval()

        img_mean = np.array([104.0, 117.0, 123.0], dtype=np.float32)[:, None, None]

        def detect_faces(image_rgb: np.ndarray) -> np.ndarray:
            h, w = image_rgb.shape[:2]
            bboxes = np.empty((0, 5), dtype=np.float64)
            with torch.no_grad():
                scaled = cv2.resize(image_rgb, dsize=(0, 0), fx=facedet_scale, fy=facedet_scale, interpolation=cv2.INTER_LINEAR)
                scaled = np.swapaxes(scaled, 1, 2)
                scaled = np.swapaxes(scaled, 1, 0)
                scaled = scaled[[2, 1, 0], :, :].astype(np.float32)
                scaled -= img_mean
                scaled = scaled[[2, 1, 0], :, :]
                x = torch.from_numpy(scaled).unsqueeze(0).to(device)
                y = s3fd_net(x).data
                scale = torch.tensor([w, h, w, h], dtype=torch.float32)
                for i in range(y.size(1)):
                    j = 0
                    while j < y.size(2) and float(y[0, i, j, 0]) > conf_th:
                        score = float(y[0, i, j, 0])
                        pt = (y[0, i, j, 1:] * scale).cpu().numpy()
                        bboxes = np.vstack((bboxes, (float(pt[0]), float(pt[1]), float(pt[2]), float(pt[3]), score)))
                        j += 1
                if len(bboxes) > 0:
                    keep = nms_(bboxes, 0.1)
                    bboxes = bboxes[keep]
            return bboxes

        # Face detection across all frames
        dets: list[list[dict[str, Any]]] = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="An output with one or more elements was resized.*")
            with track_gpu_memory(device) as sfd_inf_mem:
                for fidx, fp in enumerate(flist):
                    img = cv2.imread(str(fp))
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    boxes = detect_faces(img_rgb)
                    frame_dets = []
                    for b in boxes:
                        frame_dets.append({"frame": fidx, "bbox": b[:4].tolist(), "conf": float(b[4])})
                    dets.append(frame_dets)

        del s3fd_net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Face tracking per scene
        tracks: list[dict[str, Any]] = []
        for start_tc, end_tc in scene_list:
            f0 = start_tc.frame_num
            f1 = end_tc.frame_num
            if f1 - f0 >= min_track:
                tracks.extend(
                    _track_shot(
                        dets[f0:f1],
                        iou_thres=0.5,
                        num_failed_det=num_failed_det,
                        min_track=min_track,
                    )
                )

        if not tracks:
            return {
                "face_asd_frames": [],
                "tracks_summary": [],
                "model_versions": {
                    "lrasd_commit": lrasd_commit,
                    "asd_weight": asd_weight_rel,
                    "sfd_weight": "model/faceDetector/s3fd/sfd_face.pth",
                },
                "metrics": {
                    "status": "no_faces_detected",
                    "num_frames_25fps": num_frames,
                    "frame_width": frame_w,
                    "frame_height": frame_h,
                    "num_tracks": 0,
                    "prep_time_s": prep_time_s,
                    "load_time_s": sfd_load_mem["elapsed_s"],
                    "face_detect_time_s": sfd_inf_mem["elapsed_s"],
                    "asd_infer_time_s": 0.0,
                    "peak_gpu_mem_mb": max(sfd_load_mem["peak_mb"], sfd_inf_mem["peak_mb"]),
                    "peak_rss_mb": get_peak_rss_mb(),
                },
            }

        # Load ASD model
        with track_gpu_memory(device) as asd_load_mem:
            asd_net = ASD()
            self_state = asd_net.state_dict()
            loaded_state = torch.load(str(asd_weight_path), map_location=device, weights_only=False)
            for name, param in loaded_state.items():
                target_name = name if name in self_state else name.replace("module.", "")
                if target_name in self_state and self_state[target_name].size() == param.size():
                    self_state[target_name].copy_(param)
            asd_net.eval()

        sr, audio_pcm = wavfile.read(str(norm_wav))
        assert sr == 16000
        if audio_pcm.ndim > 1:
            audio_pcm = audio_pcm.mean(axis=1)

        # Sort tracks deterministically left-to-right by median x center
        def _median_cx(tr: dict[str, Any]) -> float:
            bb = tr["bbox"]
            return float(np.median((bb[:, 0] + bb[:, 2]) * 0.5))

        tracks.sort(key=_median_cx)

        # Evaluate ASD per track directly in memory
        face_asd_frames: list[dict[str, Any]] = []
        tracks_summary: list[dict[str, Any]] = []
        all_raw_scores: list[float] = []
        duration_set = [1, 2, 3, 4, 5, 6]

        with track_gpu_memory(device) as asd_inf_mem:
            for tidx, tr in enumerate(tracks):
                frames_idx = tr["frame"]
                bboxes = tr["bbox"]
                # Smooth crop params matching Columbia_test.py
                s_arr = np.maximum(bboxes[:, 3] - bboxes[:, 1], bboxes[:, 2] - bboxes[:, 0]) * 0.5
                y_arr = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
                x_arr = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
                s_smooth = signal.medfilt(s_arr, kernel_size=13)
                x_smooth = signal.medfilt(x_arr, kernel_size=13)
                y_smooth = signal.medfilt(y_arr, kernel_size=13)

                video_feats = []
                for k, fidx in enumerate(frames_idx):
                    bs = float(s_smooth[k])
                    bsi = int(bs * (1.0 + 2.0 * crop_scale))
                    img = cv2.imread(str(flist[int(fidx)]))
                    padded = np.pad(img, ((bsi, bsi), (bsi, bsi), (0, 0)), mode="constant", constant_values=(110, 110))
                    my = y_smooth[k] + bsi
                    mx = x_smooth[k] + bsi
                    y0, y1 = int(my - bs), int(my + bs * (1.0 + 2.0 * crop_scale))
                    x0, x1 = int(mx - bs * (1.0 + crop_scale)), int(mx + bs * (1.0 + crop_scale))
                    y0 = max(0, y0)
                    x0 = max(0, x0)
                    y1 = min(padded.shape[0], max(y0 + 1, y1))
                    x1 = min(padded.shape[1], max(x0 + 1, x1))
                    crop = cv2.resize(padded[y0:y1, x0:x1], (224, 224))
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    # Center 112x112 crop matching Columbia_test.py line 206
                    video_feats.append(gray[56:168, 56:168])

                video_feat_arr = np.asarray(video_feats, dtype=np.float32)

                # Slice audio corresponding to track's frame interval
                a_start = max(0, int(round((int(frames_idx[0]) / 25.0) * 16000)))
                a_end = min(len(audio_pcm), int(round(((int(frames_idx[-1]) + 1) / 25.0) * 16000)))
                audio_seg = audio_pcm[a_start:a_end]
                audio_feat_arr = python_speech_features.mfcc(audio_seg, 16000, numcep=13, winlen=0.025, winstep=0.010)

                # Fix Columbia_test.py line 211 bug: divide videoFeature frames by 25.0 to get seconds!
                length_s = min(
                    (audio_feat_arr.shape[0] - (audio_feat_arr.shape[0] % 4)) / 100.0,
                    video_feat_arr.shape[0] / 25.0,
                )
                n_v = int(round(length_s * 25))
                n_a = int(round(length_s * 100))
                if n_v == 0 or n_a == 0:
                    continue
                audio_in = audio_feat_arr[:n_a, :]
                video_in = video_feat_arr[:n_v, :, :]

                per_dur_scores = []
                with torch.no_grad():
                    for dur in duration_set:
                        batch_cnt = int(math.ceil(length_s / dur))
                        scores_list: list[float] = []
                        for bi in range(batch_cnt):
                            a_sl = audio_in[bi * dur * 100 : (bi + 1) * dur * 100, :]
                            v_sl = video_in[bi * dur * 25 : (bi + 1) * dur * 25, :, :]
                            if len(a_sl) < 4 or len(v_sl) == 0:
                                continue
                            # Ensure exact 4:1 audio-to-video frame ratio per chunk
                            chunk_v = min(len(v_sl), len(a_sl) // 4)
                            a_sl = a_sl[: chunk_v * 4, :]
                            v_sl = v_sl[:chunk_v, :, :]
                            inp_a = torch.as_tensor(a_sl, dtype=torch.float32, device=device).unsqueeze(0)
                            inp_v = torch.as_tensor(v_sl, dtype=torch.float32, device=device).unsqueeze(0)
                            emb_a = asd_net.model.forward_audio_frontend(inp_a)
                            emb_v = asd_net.model.forward_visual_frontend(inp_v)
                            out = asd_net.model.forward_audio_visual_backend(emb_a, emb_v)
                            sc = asd_net.lossAV.forward(out, labels=None)
                            scores_list.extend(np.atleast_1d(sc).tolist())
                        if len(scores_list) == n_v:
                            per_dur_scores.append(scores_list)

                if not per_dur_scores:
                    continue
                raw_scores = np.mean(np.asarray(per_dur_scores, dtype=np.float64), axis=0)
                face_id = f"face_{tidx:02d}"
                med_cx = _median_cx(tr)

                tracks_summary.append(
                    {
                        "face_id": face_id,
                        "track_id": tidx,
                        "start_frame": int(frames_idx[0]),
                        "end_frame": int(frames_idx[-1]) + 1,
                        "start_s": round(int(frames_idx[0]) / 25.0, 3),
                        "end_s": round((int(frames_idx[-1]) + 1) / 25.0, 3),
                        "scored_frames": len(raw_scores),
                        "median_cx_px": round(med_cx, 1),
                        "median_cx_norm": round(med_cx / max(1, frame_w), 4),
                        "score_min": round(float(np.min(raw_scores)), 4),
                        "score_max": round(float(np.max(raw_scores)), 4),
                        "score_mean": round(float(np.mean(raw_scores)), 4),
                    }
                )

                for local_k in range(len(raw_scores)):
                    fidx = int(frames_idx[local_k])
                    sc_val = float(raw_scores[local_k])
                    all_raw_scores.append(sc_val)
                    face_asd_frames.append(
                        {
                            "face_id": face_id,
                            "track_id": tidx,
                            "frame_idx": fidx,
                            "timestamp_s": round(fidx / 25.0, 4),
                            "bbox": [round(float(v), 1) for v in bboxes[local_k]],
                            "asd_score": round(sc_val, 4),
                            "visible": True,
                        }
                    )

        del asd_net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        score_stats = (
            {
                "min": round(float(np.min(all_raw_scores)), 4),
                "p10": round(float(np.percentile(all_raw_scores, 10)), 4),
                "median": round(float(np.median(all_raw_scores)), 4),
                "p90": round(float(np.percentile(all_raw_scores, 90)), 4),
                "max": round(float(np.max(all_raw_scores)), 4),
            }
            if all_raw_scores
            else {}
        )

        return {
            "face_asd_frames": face_asd_frames,
            "tracks_summary": tracks_summary,
            "model_versions": {
                "lrasd_commit": lrasd_commit,
                "asd_weight": asd_weight_rel,
                "sfd_weight": "model/faceDetector/s3fd/sfd_face.pth",
            },
            "metrics": {
                "status": "ok",
                "num_frames_25fps": num_frames,
                "frame_width": frame_w,
                "frame_height": frame_h,
                "num_tracks": len(tracks_summary),
                "total_face_frames": len(face_asd_frames),
                "score_type": "raw_logit_class1_pre_smoothing",
                "score_stats": score_stats,
                "prep_time_s": prep_time_s,
                "load_time_s": round(sfd_load_mem["elapsed_s"] + asd_load_mem["elapsed_s"], 3),
                "face_detect_time_s": sfd_inf_mem["elapsed_s"],
                "asd_infer_time_s": asd_inf_mem["elapsed_s"],
                "peak_gpu_mem_mb": max(
                    sfd_load_mem["peak_mb"],
                    sfd_inf_mem["peak_mb"],
                    asd_load_mem["peak_mb"],
                    asd_inf_mem["peak_mb"],
                ),
                "peak_rss_mb": get_peak_rss_mb(),
            },
        }
