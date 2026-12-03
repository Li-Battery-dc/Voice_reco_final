"""Audio-independent visual mouth-ROI motion extraction and sliding-window A/V sync estimation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
from scipy import signal


def _safe_bandpass(x: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth bandpass with short-array guard."""
    arr = np.asarray(x, dtype=np.float64)
    nyq = 0.5 * fs
    if len(arr) < 18 or high_hz >= nyq:
        return arr - float(np.mean(arr)) if len(arr) > 0 else arr
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), len(arr) - 1)
    if padlen < 1:
        return arr - float(np.mean(arr))
    return signal.sosfiltfilt(sos, arr, padlen=padlen)


def extract_audio_envelope_25fps(
    audio_path: str | Path,
    *,
    fps: int = 25,
    target_num_frames: int | None = None,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    mod_band_hz: tuple[float, float] = (0.8, 5.0),
) -> dict[str, Any]:
    """Extract bandpass speech RMS envelope and syllable-rate modulation at 25 fps."""
    wav, sr = sf.read(str(audio_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000 and len(wav) > 0:
        wav = signal.resample_poly(wav, 16000, sr).astype(np.float32)
        sr = 16000

    n_samples = len(wav)
    num_frames = int(target_num_frames) if target_num_frames is not None else max(1, int(round(n_samples / float(sr) * fps)))
    timestamps = (np.arange(num_frames, dtype=np.float64) + 0.5) / float(fps)

    if n_samples < 32 or float(np.max(np.abs(wav))) < 1e-6:
        zeros = np.zeros(num_frames, dtype=np.float64)
        return {
            "fps": fps,
            "num_frames": num_frames,
            "timestamps_s": timestamps.tolist(),
            "rms": zeros.tolist(),
            "env_log": zeros.tolist(),
            "env_mod": zeros.tolist(),
            "active_mask": [False] * num_frames,
        }

    sos = signal.butter(4, [low_hz, min(high_hz, 0.48 * sr)], btype="bandpass", fs=sr, output="sos")
    filtered = signal.sosfiltfilt(sos, wav.astype(np.float64))

    sq = filtered ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    half_win = max(1, int(round(0.030 * sr)))  # +/- 30 ms -> 60 ms window
    centers = np.round(((np.arange(num_frames, dtype=np.float64) + 0.5) * sr) / float(fps)).astype(int)
    s0 = np.clip(centers - half_win, 0, n_samples)
    s1 = np.clip(centers + half_win + 1, 0, n_samples)
    counts = np.maximum(1, s1 - s0)
    rms = np.sqrt(np.maximum(0.0, (csum[s1] - csum[s0]) / counts))

    p15 = float(np.percentile(rms, 15))
    scale_floor = max(p15, 1e-5)
    env_log = np.log1p(rms / scale_floor)
    env_mod = _safe_bandpass(env_log, float(fps), mod_band_hz[0], mod_band_hz[1], order=3)

    p25 = float(np.percentile(rms, 25))
    p90 = float(np.percentile(rms, 90))
    if p90 < 1e-5:
        active_mask = np.zeros(num_frames, dtype=bool)
    else:
        thresh = p25 + 0.20 * max(0.0, p90 - p25)
        active_mask = rms > thresh

    return {
        "fps": fps,
        "num_frames": num_frames,
        "timestamps_s": [round(float(x), 4) for x in timestamps],
        "rms": [round(float(x), 6) for x in rms],
        "env_log": [round(float(x), 6) for x in env_log],
        "env_mod": [round(float(x), 6) for x in env_mod],
        "active_mask": [bool(x) for x in active_mask],
    }


def extract_visual_mouth_activity(
    video_path: str | Path | None,
    tracks_result: dict[str, Any] | None,
    *,
    fps: int = 25,
    min_roi_std: float = 5.0,
) -> dict[str, Any]:
    """Stream video via O(1) RAM and extract audio-independent mouth-ROI motion per seat A/B."""
    n_target = int((tracks_result or {}).get("num_frames_25fps", 0))
    tracks = list((tracks_result or {}).get("tracks", []))
    if video_path is None or not Path(video_path).exists() or n_target <= 0 or not tracks:
        return {
            "fps": fps,
            "num_frames": n_target,
            "has_video": False,
            "visible_A": [False] * n_target,
            "visible_B": [False] * n_target,
            "motion_A": [0.0] * n_target,
            "motion_B": [0.0] * n_target,
            "motion_valid_A": [False] * n_target,
            "motion_valid_B": [False] * n_target,
            "per_face": [],
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "fps": fps,
            "num_frames": n_target,
            "has_video": False,
            "visible_A": [False] * n_target,
            "visible_B": [False] * n_target,
            "motion_A": [0.0] * n_target,
            "motion_B": [0.0] * n_target,
            "motion_valid_A": [False] * n_target,
            "motion_valid_B": [False] * n_target,
            "per_face": [],
        }

    cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    if cap_fps <= 1e-3:
        cap_fps = float(fps)

    # Index active tracks by frame index and assign spatial display seat (left < 0.5 -> A, right >= 0.5 -> B).
    frame_lookup: dict[int, list[tuple[int, np.ndarray]]] = {}
    track_seats: list[str] = []
    for tidx, tr in enumerate(tracks):
        seat = "A" if float(tr.get("median_cx_norm", 0.5)) < 0.5 else "B"
        track_seats.append(seat)
        frames = tr["frames"]
        bboxes = tr["bboxes"]
        for k, fidx in enumerate(frames):
            fi = int(fidx)
            if 0 <= fi < n_target:
                frame_lookup.setdefault(fi, []).append((tidx, np.asarray(bboxes[k], dtype=np.float64)))

    visible_by_seat = {"A": np.zeros(n_target, dtype=bool), "B": np.zeros(n_target, dtype=bool)}
    motion_by_seat = {"A": np.zeros(n_target, dtype=np.float64), "B": np.zeros(n_target, dtype=np.float64)}
    valid_by_seat = {"A": np.zeros(n_target, dtype=bool), "B": np.zeros(n_target, dtype=bool)}

    prev_patch: dict[int, np.ndarray] = {}
    prev_fidx: dict[int, int] = {}
    prev_center: dict[int, tuple[float, float]] = {}
    vis_counts = [0] * len(tracks)

    raw_idx = 0
    last_mapped = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fidx = raw_idx if abs(cap_fps - fps) < 0.25 else int(round(raw_idx * float(fps) / cap_fps))
            raw_idx += 1
            if fidx == last_mapped and abs(cap_fps - fps) >= 0.25:
                continue
            last_mapped = fidx
            if fidx >= n_target:
                break
            jobs = frame_lookup.get(fidx)
            if not jobs:
                continue

            h_img, w_img = frame.shape[:2]
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            for tidx, bb in jobs:
                seat = track_seats[tidx]
                x1, y1, x2, y2 = bb
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                mx1 = max(0, min(w_img - 1, int(round(x1 + 0.22 * bw))))
                mx2 = max(mx1 + 1, min(w_img, int(round(x1 + 0.78 * bw))))
                my1 = max(0, min(h_img - 1, int(round(y1 + 0.58 * bh))))
                my2 = max(my1 + 1, min(h_img, int(round(y1 + 0.92 * bh))))
                if (mx2 - mx1) < 4 or (my2 - my1) < 4:
                    prev_patch.pop(tidx, None)
                    continue

                roi = gray_frame[my1:my2, mx1:mx2]
                patch = cv2.resize(roi, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                roi_std = float(np.std(patch))
                if roi_std < min_roi_std:
                    prev_patch.pop(tidx, None)
                    continue

                visible_by_seat[seat][fidx] = True
                vis_counts[tidx] += 1

                # Local illumination normalization while bounding low-contrast amplification
                norm_patch = (patch - float(np.mean(patch))) / max(roi_std, 12.0)
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)

                if tidx in prev_patch and prev_fidx.get(tidx, -999) == fidx - 1:
                    pcx, pcy = prev_center[tidx]
                    jump = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
                    if jump < 0.25 * max(bw, bh):
                        diff = float(np.mean(np.abs(norm_patch - prev_patch[tidx])))
                        motion_by_seat[seat][fidx] = diff
                        valid_by_seat[seat][fidx] = True

                prev_patch[tidx] = norm_patch
                prev_fidx[tidx] = fidx
                prev_center[tidx] = (cx, cy)
    finally:
        cap.release()

    per_face = [
        {
            "face_id": tr["face_id"],
            "seat": track_seats[i],
            "visible_frames": vis_counts[i],
            "total_track_frames": len(tr["frames"]),
        }
        for i, tr in enumerate(tracks)
    ]

    return {
        "fps": fps,
        "num_frames": n_target,
        "has_video": True,
        "visible_A": visible_by_seat["A"].tolist(),
        "visible_B": visible_by_seat["B"].tolist(),
        "motion_A": [round(float(x), 6) for x in motion_by_seat["A"]],
        "motion_B": [round(float(x), 6) for x in motion_by_seat["B"]],
        "motion_valid_A": valid_by_seat["A"].tolist(),
        "motion_valid_B": valid_by_seat["B"].tolist(),
        "per_face": per_face,
    }


def _masked_pearson_at_lag(
    a: np.ndarray,
    v: np.ndarray,
    valid_a: np.ndarray,
    valid_v: np.ndarray,
    lag_frames: int,
    min_points: int = 25,
) -> tuple[float, int]:
    """Compute Pearson correlation corr(a[t], v[t + lag_frames]) over valid paired indices.

    Matching perturbations.py convention:
      - offset > 0 delays video: V_shifted[t] = V_orig[t - k], so peak of corr(A[t], V[t + k]) is at +k.
      - offset < 0 advances video: V_shifted[t] = V_orig[t + k], so peak is at -k.
    """
    n = len(a)
    if lag_frames >= 0:
        if lag_frames >= n:
            return 0.0, 0
        a_sl = a[: n - lag_frames]
        v_sl = v[lag_frames:]
        m_sl = valid_a[: n - lag_frames] & valid_v[lag_frames:]
    else:
        kk = -lag_frames
        if kk >= n:
            return 0.0, 0
        a_sl = a[kk:]
        v_sl = v[: n - kk]
        m_sl = valid_a[kk:] & valid_v[: n - kk]

    cnt = int(np.sum(m_sl))
    if cnt < min_points:
        return 0.0, cnt

    xa = a_sl[m_sl]
    xv = v_sl[m_sl]
    da = xa - float(np.mean(xa))
    dv = xv - float(np.mean(xv))
    denom = float(np.sqrt(np.sum(da * da) * np.sum(dv * dv)))
    if denom < 1e-12:
        return 0.0, cnt
    return float(np.sum(da * dv) / denom), cnt


def _build_diar_diff_25fps(diarization_tracks: list[dict[str, Any]] | None, num_frames: int, fps: int = 25) -> np.ndarray | None:
    """Build speaker activity difference (spk_0 - spk_1) at 25 fps, invariant to GT IDs."""
    if not diarization_tracks or num_frames <= 0:
        return None
    tracks = [t for t in diarization_tracks if t.get("track_type") == "exclusive"]
    if not tracks:
        tracks = [t for t in diarization_tracks if t.get("track_type") == "standard"]
    if not tracks:
        return None

    # Keep top-2 speakers by total duration
    dur_by_spk: dict[str, float] = {}
    for tr in tracks:
        spk = str(tr["speaker_id"])
        dur_by_spk[spk] = dur_by_spk.get(spk, 0.0) + max(0.0, float(tr["end_s"]) - float(tr["start_s"]))
    top_spks = sorted(dur_by_spk.keys(), key=lambda s: -dur_by_spk[s])[:2]
    if len(top_spks) < 2:
        return None

    s0, s1 = top_spks[0], top_spks[1]
    sig = np.zeros(num_frames, dtype=np.float64)
    for tr in tracks:
        spk = str(tr["speaker_id"])
        val = 1.0 if spk == s0 else (-1.0 if spk == s1 else 0.0)
        if val == 0.0:
            continue
        f0 = max(0, min(num_frames, int(round(float(tr["start_s"]) * fps))))
        f1 = max(0, min(num_frames, int(round(float(tr["end_s"]) * fps))))
        if f1 > f0:
            sig[f0:f1] += val
    return sig


def compute_av_sync_profile(
    audio_env: dict[str, Any],
    visual_activity: dict[str, Any] | None,
    diarization_tracks: list[dict[str, Any]] | None = None,
    *,
    window_s: float = 12.0,
    hop_s: float = 1.0,
    max_lag_s: float = 1.4,
    lag_tol_s: float = 0.12,
    lag_sigma_s: float = 0.16,
    corr_min: float = 0.05,
    corr_full: float = 0.25,
    alpha_sync: float = 1.0,
    mod_band_hz: tuple[float, float] | list[float] = (0.3, 4.0),
    turn_band_hz: tuple[float, float] | list[float] = (0.4, 3.0),
    min_active_ratio: float = 0.15,
    min_valid_ratio: float = 0.30,
) -> dict[str, Any]:
    """Compute sliding-window and clip-level A/V sync confidence and best lag from independent signals."""
    fps = int(audio_env.get("fps", 25))
    num_frames = int(audio_env["num_frames"])

    if not visual_activity or not visual_activity.get("has_video", False) or num_frames == 0:
        return {
            "fps": fps,
            "num_frames": num_frames,
            "has_video": False,
            "lags_frames": [],
            "lags_s": [],
            "windows": [],
            "clip_summary": {
                "best_lag_s": 0.0,
                "zero_lag_corr": 0.0,
                "peak_corr": 0.0,
                "sync_confidence": 0.0,
                "syllable_curve": [],
                "combined_curve": [],
            },
        }

    # Align frame length cleanly
    n = min(num_frames, len(visual_activity["motion_A"]))
    active_mask = np.asarray(audio_env["active_mask"][:n], dtype=bool)
    env_log = np.asarray(audio_env["env_log"][:n], dtype=np.float64)
    env_mod = _safe_bandpass(env_log, float(fps), mod_band_hz[0], mod_band_hz[1], order=3)

    m_A = np.asarray(visual_activity["motion_A"][:n], dtype=np.float64)
    m_B = np.asarray(visual_activity["motion_B"][:n], dtype=np.float64)
    val_A = np.asarray(visual_activity["motion_valid_A"][:n], dtype=bool)
    val_B = np.asarray(visual_activity["motion_valid_B"][:n], dtype=bool)

    # Normalize each face's motion scale unsupervised so closer camera doesn't dominate
    def _robust_norm(m: np.ndarray, val: np.ndarray) -> np.ndarray:
        out = np.zeros_like(m)
        if np.any(val):
            p90 = float(np.percentile(m[val], 90))
            denom = max(p90, 1e-4)
            out[val] = np.clip(m[val] / denom, 0.0, 2.5)
        return out

    norm_A = _robust_norm(m_A, val_A)
    norm_B = _robust_norm(m_B, val_B)
    any_val = val_A | val_B
    both_val = val_A & val_B

    vis_comb = np.maximum(norm_A, norm_B)
    vis_mod = _safe_bandpass(vis_comb, float(fps), mod_band_hz[0], mod_band_hz[1], order=3)

    # Optional unsupervised turn-transition signal (high-passed so edges are crisp, not wide plateaus)
    diar_diff = _build_diar_diff_25fps(diarization_tracks, n, fps=fps)
    use_turn = diar_diff is not None
    if diar_diff is not None:
        diar_bp = _safe_bandpass(diar_diff, float(fps), turn_band_hz[0], turn_band_hz[1], order=2)
        vis_diff_bp = _safe_bandpass(norm_A - norm_B, float(fps), turn_band_hz[0], turn_band_hz[1], order=2)
    else:
        diar_bp = np.zeros(n, dtype=np.float64)
        vis_diff_bp = np.zeros(n, dtype=np.float64)

    max_k = int(round(max_lag_s * fps))
    lags_frames = list(range(-max_k, max_k + 1))
    lags_s = [round(k / float(fps), 4) for k in lags_frames]
    tol_k = max(0, int(round(lag_tol_s * fps)))

    win_frames = max(int(round(window_s * fps)), 2 * max_k + 25)
    hop_frames = max(1, int(round(hop_s * fps)))
    if n <= win_frames:
        slice_bounds: list[tuple[int, int, int]] = [(0, n, max(30, min(150, n // 3)))]
        is_single_win = True
    else:
        starts = list(range(0, n - win_frames + 1, hop_frames))
        if starts[-1] + win_frames < n:
            starts.append(n - win_frames)
        slice_bounds = [(0, n, max(30, min(150, n // 3)))] + [
            (s0, min(n, s0 + win_frames), max(30, win_frames // 4)) for s0 in starts
        ]
        is_single_win = False

    n_slices = len(slice_bounds)
    n_lags = len(lags_frames)
    s0_vec = np.asarray([b[0] for b in slice_bounds], dtype=int)
    s1_vec = np.asarray([b[1] for b in slice_bounds], dtype=int)
    minp_vec = np.asarray([b[2] for b in slice_bounds], dtype=float)

    def _vectorized_lag_corr(a_arr: np.ndarray, v_arr: np.ndarray, va_arr: np.ndarray, vv_arr: np.ndarray) -> np.ndarray:
        out = np.zeros((n_slices, n_lags), dtype=np.float64)
        for li, k in enumerate(lags_frames):
            kk = abs(k)
            if kk >= n:
                continue
            m_len = n - kk
            if k >= 0:
                ax = a_arr[:m_len]
                vy = v_arr[kk:]
                m = va_arr[:m_len] & vv_arr[kk:]
            else:
                ax = a_arr[kk:]
                vy = v_arr[:m_len]
                m = va_arr[kk:] & vv_arr[:m_len]

            mf = m.astype(np.float64)
            ax_m = np.where(m, ax, 0.0)
            vy_m = np.where(m, vy, 0.0)

            cs_m = np.concatenate(([0.0], np.cumsum(mf)))
            cs_x = np.concatenate(([0.0], np.cumsum(ax_m)))
            cs_y = np.concatenate(([0.0], np.cumsum(vy_m)))
            cs_xx = np.concatenate(([0.0], np.cumsum(ax_m * ax_m)))
            cs_yy = np.concatenate(([0.0], np.cumsum(vy_m * vy_m)))
            cs_xy = np.concatenate(([0.0], np.cumsum(ax_m * vy_m)))

            lo = np.minimum(s0_vec, m_len)
            hi = np.clip(s1_vec - kk, lo, m_len)
            cnt = cs_m[hi] - cs_m[lo]
            valid_sl = cnt >= minp_vec
            if not np.any(valid_sl):
                continue

            c_sub = cnt[valid_sl]
            sx = cs_x[hi[valid_sl]] - cs_x[lo[valid_sl]]
            sy = cs_y[hi[valid_sl]] - cs_y[lo[valid_sl]]
            sxx = cs_xx[hi[valid_sl]] - cs_xx[lo[valid_sl]]
            syy = cs_yy[hi[valid_sl]] - cs_yy[lo[valid_sl]]
            sxy = cs_xy[hi[valid_sl]] - cs_xy[lo[valid_sl]]

            num = sxy - (sx * sy) / c_sub
            vx = np.maximum(0.0, sxx - (sx * sx) / c_sub)
            vy_v = np.maximum(0.0, syy - (sy * sy) / c_sub)
            denom = np.sqrt(vx * vy_v)
            r_vals = np.where(denom > 1e-12, num / np.maximum(denom, 1e-12), 0.0)
            out[valid_sl, li] = r_vals
        return out

    all_true = np.ones(n, dtype=bool)
    syl_mat = _vectorized_lag_corr(env_mod, vis_mod, all_true, any_val)

    need_turn = use_turn and (alpha_sync < 0.999)
    if need_turn:
        turn_mat = np.abs(_vectorized_lag_corr(diar_bp, vis_diff_bp, all_true, both_val))
    else:
        turn_mat = np.zeros_like(syl_mat)

    cs_act = np.concatenate(([0.0], np.cumsum(active_mask.astype(np.float64))))
    cs_val = np.concatenate(([0.0], np.cumsum(any_val.astype(np.float64))))
    cs_both = np.concatenate(([0.0], np.cumsum(both_val.astype(np.float64))))
    zero_mask = np.asarray([abs(k) <= tol_k for k in lags_frames], dtype=bool)

    evals: list[dict[str, Any]] = []
    for si, (s0, s1, _) in enumerate(slice_bounds):
        sl_len = max(1, s1 - s0)
        active_ratio = float((cs_act[s1] - cs_act[s0]) / sl_len)
        valid_ratio = float((cs_val[s1] - cs_val[s0]) / sl_len)
        both_ratio = float((cs_both[s1] - cs_both[s0]) / sl_len)

        d_sig = diar_bp[s0:s1]
        turn_ok = need_turn and (both_ratio >= 0.30) and (float(np.std(d_sig)) > 1e-4)
        syl_arr = syl_mat[si]
        comb_arr = (alpha_sync * syl_arr + (1.0 - alpha_sync) * turn_mat[si]) if turn_ok else syl_arr

        r_zero = float(np.max(comb_arr[zero_mask])) if np.any(zero_mask) else 0.0
        peak_idx = int(np.argmax(comb_arr))
        r_peak = float(comb_arr[peak_idx])
        best_lag = float(lags_frames[peak_idx] / float(fps))

        lag_excess = max(0.0, abs(best_lag) - lag_tol_s)
        lag_score = float(np.exp(-((lag_excess / max(1e-6, lag_sigma_s)) ** 2)))
        corr_score = float(np.clip((r_zero - corr_min) / max(1e-6, corr_full - corr_min), 0.0, 1.0))
        zero_to_peak = float(np.clip(r_zero / max(r_peak, 1e-6), 0.0, 1.0)) if r_peak > 1e-6 else 0.0
        activity_gate = float(np.clip(active_ratio / max(1e-6, min_active_ratio), 0.0, 1.0)) * float(
            np.clip(valid_ratio / max(1e-6, min_valid_ratio), 0.0, 1.0)
        )
        sync_conf = float(np.clip(activity_gate * corr_score * lag_score * zero_to_peak, 0.0, 1.0))

        item: dict[str, Any] = {
            "start_s": round(s0 / float(fps), 3),
            "end_s": round(s1 / float(fps), 3),
            "active_ratio": round(active_ratio, 4),
            "valid_ratio": round(valid_ratio, 4),
            "best_lag_s": round(best_lag, 4),
            "zero_lag_corr": round(r_zero, 4),
            "peak_corr": round(r_peak, 4),
            "lag_score": round(lag_score, 4),
            "corr_score": round(corr_score, 4),
            "zero_to_peak": round(zero_to_peak, 4),
            "sync_confidence": round(sync_conf, 4),
        }
        if si == 0:
            item["syllable_curve"] = [round(float(x), 4) for x in syl_arr]
            item["combined_curve"] = [round(float(x), 4) for x in comb_arr]
        evals.append(item)

    clip_eval = evals[0]
    if is_single_win:
        w0 = dict(clip_eval)
        w0.pop("syllable_curve", None)
        w0.pop("combined_curve", None)
        windows = [w0]
    else:
        windows = evals[1:]

    return {
        "fps": fps,
        "num_frames": n,
        "has_video": True,
        "lags_frames": lags_frames,
        "lags_s": lags_s,
        "windows": windows,
        "clip_summary": clip_eval,
    }


def query_unit_visual_sync(
    sync_profile: dict[str, Any] | None,
    visual_activity: dict[str, Any] | None,
    start_s: float,
    end_s: float,
) -> dict[str, float]:
    """Query face visibility in [start_s, end_s) and sliding-window sync confidence centered at midpoint."""
    if not visual_activity or not visual_activity.get("has_video", False):
        return {
            "vis_A": 0.0,
            "vis_B": 0.0,
            "visibility": 0.0,
            "sync_confidence": 0.0,
            "best_lag_s": 0.0,
            "zero_lag_corr": 0.0,
            "peak_corr": 0.0,
            "active_ratio": 0.0,
        }

    fps = int(visual_activity.get("fps", 25))
    n = len(visual_activity["visible_A"])
    f0 = max(0, min(n, int(math.floor(start_s * fps))))
    f1 = min(n, max(f0 + 1, int(math.ceil(end_s * fps)))) if (n > 0 and f0 < n) else 0

    if n == 0 or f0 >= n or f1 <= f0:
        vis_A, vis_B = 0.0, 0.0
    else:
        vis_A = float(np.mean(visual_activity["visible_A"][f0:f1]))
        vis_B = float(np.mean(visual_activity["visible_B"][f0:f1]))
    visibility = float(min(vis_A, vis_B))

    windows = (sync_profile or {}).get("windows", [])
    if not windows:
        return {
            "vis_A": round(vis_A, 4),
            "vis_B": round(vis_B, 4),
            "visibility": round(visibility, 4),
            "sync_confidence": 0.0,
            "best_lag_s": 0.0,
            "zero_lag_corr": 0.0,
            "peak_corr": 0.0,
            "active_ratio": 0.0,
        }

    mid_s = 0.5 * (float(start_s) + float(end_s))
    overlapping = [w for w in windows if float(w["start_s"]) <= mid_s < float(w["end_s"])]
    if not overlapping:
        # Fallback to nearest window by midpoint distance
        nearest = min(windows, key=lambda w: abs(0.5 * (w["start_s"] + w["end_s"]) - mid_s))
        overlapping = [nearest]

    # Weight windows containing midpoint closer to their center so boundary transitions are smooth
    weights: list[float] = []
    for w in overlapping:
        w_mid = 0.5 * (float(w["start_s"]) + float(w["end_s"]))
        half_w = max(0.5, 0.5 * (float(w["end_s"]) - float(w["start_s"])))
        wt = max(0.1, 1.0 - abs(mid_s - w_mid) / (half_w + 1e-6))
        weights.append(wt)
    w_sum = sum(weights)

    def _wavg(key: str) -> float:
        return sum(wt * float(w[key]) for wt, w in zip(weights, overlapping)) / w_sum

    # Report best_lag_s from the window whose center is closest to mid_s
    closest = min(overlapping, key=lambda w: abs(0.5 * (w["start_s"] + w["end_s"]) - mid_s))
    return {
        "vis_A": round(vis_A, 4),
        "vis_B": round(vis_B, 4),
        "visibility": round(visibility, 4),
        "sync_confidence": round(_wavg("sync_confidence"), 4),
        "best_lag_s": float(closest["best_lag_s"]),
        "zero_lag_corr": round(_wavg("zero_lag_corr"), 4),
        "peak_corr": round(_wavg("peak_corr"), 4),
        "active_ratio": round(_wavg("active_ratio"), 4),
    }
