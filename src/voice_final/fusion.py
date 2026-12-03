"""Calibration-only identity mapping, unsupervised ASD normalization, and A/V fusion strategies."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from typing import Any

import numpy as np

from voice_final.subtitles import interval_overlap
from voice_final.visual_sync import query_unit_visual_sync

DEFAULT_FUSION_CONFIG: dict[str, Any] = {
    "audio": {
        "preferred_track_type": "exclusive",
        "tie_eps": 1e-4,
        "min_score_thresh": 1e-4,
    },
    "av": {
        "mode": "relative_softmax",
        "temp": 1.5,
        "unit_pad_s": 0.02,
    },
    "fixed": {
        "w_fixed": 0.35,
    },
    "dynamic": {
        "w_max": 0.70,
        "u_base": 0.15,
        "boundary_tau_s": 0.60,
        "boundary_alpha": 0.60,
    },
    "sync": {
        "window_s": 12.0,
        "hop_s": 1.0,
        "max_lag_s": 1.4,
        "lag_tol_s": 0.12,
        "lag_sigma_s": 0.16,
        "corr_min": 0.05,
        "corr_full": 0.25,
        "alpha_sync": 1.0,
        "mod_band_hz": [0.3, 4.0],
        "min_active_ratio": 0.15,
        "min_valid_ratio": 0.30,
    },
}


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _select_tracks(diarization_tracks: list[dict[str, Any]], preferred: str = "exclusive") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    exc = [t for t in diarization_tracks if t.get("track_type") == preferred]
    std = [t for t in diarization_tracks if t.get("track_type") == "standard"]
    primary = exc if exc else std
    return primary, (std if std else primary)


def _extract_face_seats(
    tracks_summary: list[dict[str, Any]] | None,
    face_asd_frames: list[dict[str, Any]] | None,
    frame_width: int,
) -> dict[str, str]:
    face_to_disp: dict[str, str] = {}
    if tracks_summary:
        for tr in tracks_summary:
            cx_norm = float(tr.get("median_cx_norm", 0.5))
            face_to_disp[str(tr["face_id"])] = "A" if cx_norm < 0.5 else "B"
    elif face_asd_frames:
        xs: dict[str, list[float]] = defaultdict(list)
        for fr in face_asd_frames:
            bb = fr["bbox"]
            xs[str(fr["face_id"])].append((float(bb[0]) + float(bb[2])) * 0.5 / max(1, frame_width))
        for fid, vals in xs.items():
            face_to_disp[fid] = "A" if (sum(vals) / len(vals)) < 0.5 else "B"
    return face_to_disp


def build_calibration_identity_mapping(
    diarization_tracks: list[dict[str, Any]],
    *,
    calib_end_s: float,
    calibration_turns: list[dict[str, Any]] | None = None,
    tracks_summary: list[dict[str, Any]] | None = None,
    face_asd_frames: list[dict[str, Any]] | None = None,
    frame_width: int = 1280,
    preferred_track_type: str = "exclusive",
) -> list[dict[str, Any]]:
    """Bind diarization speaker_ids and spatial face_ids to fixed display IDs A/B without test leakage."""
    if calibration_turns is not None:
        for turn in calibration_turns:
            if not turn.get("is_calibration", False):
                raise ValueError(f"Non-calibration turn leaked into mapping builder: {turn.get('turn_id')}")
            if float(turn["end_s"]) > float(calib_end_s) + 1e-3:
                raise ValueError(
                    f"Calibration turn {turn.get('turn_id')} ends at {turn['end_s']}s > calib_end_s={calib_end_s}s"
                )

    primary_tracks, _ = _select_tracks(diarization_tracks, preferred=preferred_track_type)
    face_to_disp = _extract_face_seats(tracks_summary, face_asd_frames, frame_width)

    first_seen: dict[str, float] = {}
    for tr in primary_tracks:
        spk = str(tr["speaker_id"])
        st = float(tr["start_s"])
        if spk not in first_seen or st < first_seen[spk]:
            first_seen[spk] = st
    ordered_spks = sorted(first_seen.keys(), key=lambda s: (first_seen[s], s))

    # Restrict diarization tracks strictly to [0, calib_end_s)
    calib_tracks: list[dict[str, Any]] = []
    for tr in primary_tracks:
        s0 = max(0.0, float(tr["start_s"]))
        s1 = min(float(calib_end_s), float(tr["end_s"]))
        if s1 > s0:
            calib_tracks.append({"speaker_id": str(tr["speaker_id"]), "start_s": s0, "end_s": s1})

    spk_to_disp: dict[str, str] = {}
    spk_source: dict[str, str] = {}

    if calibration_turns and ordered_spks and calib_tracks:
        ov: dict[str, dict[str, float]] = {s: {"A": 0.0, "B": 0.0} for s in ordered_spks}
        for ctr in calib_tracks:
            spk = ctr["speaker_id"]
            for turn in calibration_turns:
                disp = str(turn["speaker_id"])
                if disp in ("A", "B"):
                    ov[spk][disp] += interval_overlap(ctr["start_s"], ctr["end_s"], float(turn["start_s"]), float(turn["end_s"]))

        active_calib_spks = [s for s in ordered_spks if (ov[s]["A"] + ov[s]["B"]) > 1e-6]
        if len(active_calib_spks) >= 2:
            best_pair: tuple[str, str] | None = None
            best_score = -1.0
            for sa in active_calib_spks:
                for sb in active_calib_spks:
                    if sa == sb:
                        continue
                    sc = ov[sa]["A"] + ov[sb]["B"]
                    if sc > best_score:
                        best_score = sc
                        best_pair = (sa, sb)
            if best_pair is not None:
                spk_to_disp[best_pair[0]] = "A"
                spk_to_disp[best_pair[1]] = "B"
                spk_source[best_pair[0]] = "calib_turn_overlap"
                spk_source[best_pair[1]] = "calib_turn_overlap"
        elif len(active_calib_spks) == 1:
            s0 = active_calib_spks[0]
            disp0 = "A" if ov[s0]["A"] >= ov[s0]["B"] else "B"
            disp1 = "B" if disp0 == "A" else "A"
            spk_to_disp[s0] = disp0
            spk_source[s0] = "calib_turn_overlap"
            remaining = [s for s in ordered_spks if s != s0]
            if remaining:
                spk_to_disp[remaining[0]] = disp1
                spk_source[remaining[0]] = "calib_turn_overlap_partial"

    # Secondary path when calibration turns were absent or yielded zero overlap
    if not spk_to_disp and ordered_spks:
        if face_asd_frames and face_to_disp and len(ordered_spks) >= 2 and calib_tracks:
            s0, s1 = ordered_spks[0], ordered_spks[1]
            bins: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for fr in face_asd_frames:
                ts = float(fr["timestamp_s"])
                if ts >= float(calib_end_s) or not fr.get("visible", True):
                    continue
                disp = face_to_disp.get(str(fr["face_id"]))
                if disp not in ("A", "B"):
                    continue
                for ctr in calib_tracks:
                    if ctr["start_s"] <= ts < ctr["end_s"]:
                        bins[ctr["speaker_id"]][disp].append(float(fr["asd_score"]))

            def _mean(vals: list[float]) -> float:
                return sum(vals) / len(vals) if vals else 0.0

            sc_direct = (_mean(bins[s0]["A"]) - _mean(bins[s0]["B"])) + (_mean(bins[s1]["B"]) - _mean(bins[s1]["A"]))
            sc_swap = (_mean(bins[s0]["B"]) - _mean(bins[s0]["A"])) + (_mean(bins[s1]["A"]) - _mean(bins[s1]["B"]))
            if sc_direct >= sc_swap:
                spk_to_disp[s0], spk_to_disp[s1] = "A", "B"
            else:
                spk_to_disp[s0], spk_to_disp[s1] = "B", "A"
            spk_source[s0] = "calib_av_asd_correlation"
            spk_source[s1] = "calib_av_asd_correlation"
        else:
            # First-appearance order inside calibration window (fallback overall order)
            calib_seen: dict[str, float] = {}
            for ctr in calib_tracks:
                if ctr["speaker_id"] not in calib_seen:
                    calib_seen[ctr["speaker_id"]] = ctr["start_s"]
            order_for_map = sorted(
                ordered_spks,
                key=lambda s: (0 if s in calib_seen else 1, calib_seen.get(s, first_seen[s]), s),
            )
            for idx, spk in enumerate(order_for_map[:2]):
                spk_to_disp[spk] = "A" if idx == 0 else "B"
                spk_source[spk] = "calib_first_appearance"

    # Collect ordered face IDs per display seat (handles split tracks from occlusions)
    faces_by_disp: dict[str, list[str]] = {"A": [], "B": []}
    for fid in sorted(face_to_disp.keys()):
        d = face_to_disp[fid]
        if d in faces_by_disp:
            faces_by_disp[d].append(fid)

    mappings: list[dict[str, Any]] = []
    emitted_faces: set[str] = set()
    for spk in ordered_spks:
        disp = spk_to_disp.get(spk, "UNK")
        src = spk_source.get(spk, "calib_unmapped")
        fid = faces_by_disp[disp][0] if disp in faces_by_disp and faces_by_disp[disp] else None
        if fid is not None:
            emitted_faces.add(fid)
        mappings.append(
            {
                "speaker_id": spk,
                "face_id": fid,
                "display_id": disp,
                "mapping_source": src,
            }
        )

    for fid in sorted(face_to_disp.keys()):
        if fid not in emitted_faces:
            mappings.append(
                {
                    "speaker_id": None,
                    "face_id": fid,
                    "display_id": face_to_disp[fid],
                    "mapping_source": "spatial_layout_only",
                }
            )
    return mappings


def calibrate_face_asd_scores(
    face_asd_frames: list[dict[str, Any]] | None,
    identity_mapping: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute unsupervised per-face p10/p90 baseline calibration and sorted lookup arrays."""
    face_to_disp = {str(m["face_id"]): str(m["display_id"]) for m in identity_mapping if m.get("face_id") is not None}
    raw_by_disp: dict[str, list[tuple[float, float, bool]]] = {"A": [], "B": []}

    for fr in face_asd_frames or []:
        disp = face_to_disp.get(str(fr["face_id"]))
        if disp not in ("A", "B"):
            continue
        vis = bool(fr.get("visible", True))
        raw_by_disp[disp].append((float(fr["timestamp_s"]), float(fr["asd_score"]), vis))

    stats: dict[str, dict[str, float]] = {}
    indexed: dict[str, dict[str, np.ndarray]] = {}
    for disp in ("A", "B"):
        pts = raw_by_disp[disp]
        pts.sort(key=lambda x: x[0])
        vis_scores = [p[1] for p in pts if p[2]]
        if vis_scores:
            arr_vis = np.asarray(vis_scores, dtype=np.float64)
            p10 = float(np.percentile(arr_vis, 10))
            p90 = float(np.percentile(arr_vis, 90))
            mid = 0.5 * (p10 + p90)
            scale = max(0.5, 0.5 * (p90 - p10))
        else:
            p10, p90, mid, scale = 0.0, 0.0, 0.0, 1.0
        stats[disp] = {
            "count": len(pts),
            "visible_count": len(vis_scores),
            "p10": round(p10, 4),
            "p90": round(p90, 4),
            "mid": round(mid, 4),
            "scale": round(scale, 4),
        }
        ts_arr = np.asarray([p[0] for p in pts], dtype=np.float64)
        raw_arr = np.asarray([p[1] for p in pts], dtype=np.float64)
        vis_arr = np.asarray([p[2] for p in pts], dtype=bool)
        z_arr = (raw_arr - mid) / scale
        indexed[disp] = {"ts": ts_arr, "raw": raw_arr, "vis": vis_arr, "z": z_arr}

    return {
        "score_transform": "p10_p90_symmetric_z",
        "per_display_stats": stats,
        "indexed": indexed,
    }


def _compute_standard_overlap_ratio(std_tracks: list[dict[str, Any]], spk_to_disp: dict[str, str], u0: float, u1: float) -> float:
    """Fraction of [u0, u1) during which >=2 speakers overlap in standard diarization tracks."""
    dur = max(1e-6, u1 - u0)
    by_disp: dict[str, list[tuple[float, float]]] = {"A": [], "B": []}
    other_segs: list[tuple[float, float]] = []
    for tr in std_tracks:
        a = max(u0, float(tr["start_s"]))
        b = min(u1, float(tr["end_s"]))
        if b <= a:
            continue
        disp = spk_to_disp.get(str(tr["speaker_id"]), "UNK")
        if disp in by_disp:
            by_disp[disp].append((a, b))
        else:
            other_segs.append((a, b))

    if by_disp["A"] and by_disp["B"]:
        ov_ab = sum(interval_overlap(a0, a1, b0, b1) for a0, a1 in by_disp["A"] for b0, b1 in by_disp["B"])
        return float(min(1.0, ov_ab / dur))
    if other_segs and (by_disp["A"] or by_disp["B"]):
        known = by_disp["A"] + by_disp["B"]
        ov_ko = sum(interval_overlap(a0, a1, b0, b1) for a0, a1 in known for b0, b1 in other_segs)
        return float(min(1.0, ov_ko / dur))
    return 0.0


def _find_speaker_switch_times(primary_tracks: list[dict[str, Any]]) -> list[float]:
    ordered = sorted(primary_tracks, key=lambda x: (float(x["start_s"]), float(x["end_s"])))
    switches: list[float] = []
    for i in range(len(ordered) - 1):
        if str(ordered[i]["speaker_id"]) != str(ordered[i + 1]["speaker_id"]):
            switches.append(0.5 * (float(ordered[i]["end_s"]) + float(ordered[i + 1]["start_s"])))
    return switches


def _query_calibrated_asd_window(
    calibrated_asd: dict[str, Any] | None,
    u0: float,
    u1: float,
    pad_s: float = 0.02,
) -> dict[str, float | None]:
    if calibrated_asd is None:
        return {"mean_z_A": None, "mean_z_B": None}
    out: dict[str, float | None] = {}
    q0 = u0 - pad_s
    q1 = u1 + pad_s
    for disp in ("A", "B"):
        idx = calibrated_asd["indexed"][disp]
        ts = idx["ts"]
        if len(ts) == 0:
            out[f"mean_z_{disp}"] = None
            continue
        i0 = int(np.searchsorted(ts, q0, side="left"))
        i1 = int(np.searchsorted(ts, q1, side="right"))
        if i1 <= i0:
            out[f"mean_z_{disp}"] = None
            continue
        vis_mask = idx["vis"][i0:i1]
        if not np.any(vis_mask):
            out[f"mean_z_{disp}"] = None
            continue
        out[f"mean_z_{disp}"] = float(np.mean(idx["z"][i0:i1][vis_mask]))
    return out


def run_attribution_strategy(
    transcript_units: list[dict[str, Any]],
    diarization_tracks: list[dict[str, Any]],
    identity_mapping: list[dict[str, Any]],
    *,
    strategy: str,
    config: dict[str, Any] | None = None,
    face_asd_frames: list[dict[str, Any]] | None = None,
    calibrated_asd: dict[str, Any] | None = None,
    visual_activity: dict[str, Any] | None = None,
    sync_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one of {'pure_audio', 'fixed_fusion', 'dynamic_fusion'} on shared units & mapping."""
    if strategy not in {"pure_audio", "fixed_fusion", "dynamic_fusion"}:
        raise ValueError(f"Unknown attribution strategy: {strategy}")

    cfg = copy.deepcopy(DEFAULT_FUSION_CONFIG)
    if config:
        for sec, vals in config.items():
            if isinstance(vals, dict) and isinstance(cfg.get(sec), dict):
                cfg[sec].update(vals)
            else:
                cfg[sec] = vals

    aud_cfg = cfg["audio"]
    av_cfg = cfg["av"]
    fix_cfg = cfg["fixed"]
    dyn_cfg = cfg["dynamic"]

    preferred_track_type = str(aud_cfg["preferred_track_type"])
    tie_eps = float(aud_cfg["tie_eps"])
    min_score_thresh = float(aud_cfg["min_score_thresh"])

    av_mode = str(av_cfg["mode"])
    av_temp = float(av_cfg["temp"])
    unit_pad_s = float(av_cfg["unit_pad_s"])
    w_fixed = float(fix_cfg["w_fixed"])

    w_max = float(dyn_cfg["w_max"])
    u_base = float(dyn_cfg["u_base"])
    boundary_tau_s = float(dyn_cfg["boundary_tau_s"])
    boundary_alpha = float(dyn_cfg["boundary_alpha"])

    primary_tracks, std_tracks = _select_tracks(diarization_tracks, preferred=preferred_track_type)
    spk_to_disp = {str(m["speaker_id"]): str(m["display_id"]) for m in identity_mapping if m.get("speaker_id") is not None}
    switch_times = _find_speaker_switch_times(primary_tracks)

    if calibrated_asd is None and face_asd_frames is not None:
        calibrated_asd = calibrate_face_asd_scores(face_asd_frames, identity_mapping)

    vis_has_video = bool(visual_activity and visual_activity.get("has_video", False))

    predictions: list[dict[str, Any]] = []
    fallback_counts: dict[str, int] = defaultdict(int)
    weights_used: list[float] = []

    for unit in transcript_units:
        u0 = float(unit["start_s"])
        u1 = float(unit["end_s"])
        dur = max(1e-6, u1 - u0)
        mid_s = 0.5 * (u0 + u1)

        # Primary (exclusive) overlap per mapped speaker ID A/B
        ov_by_disp = {"A": 0.0, "B": 0.0}
        for tr in primary_tracks:
            ov = interval_overlap(u0, u1, float(tr["start_s"]), float(tr["end_s"]))
            if ov > 0.0:
                disp = spk_to_disp.get(str(tr["speaker_id"]), "UNK")
                if disp in ov_by_disp:
                    ov_by_disp[disp] += ov
        ov_A = min(1.0, ov_by_disp["A"] / dur)
        ov_B = min(1.0, ov_by_disp["B"] / dur)

        # Standard diarization overlap + multi-speaker overlap fraction (always preserved as diagnostic)
        std_by_disp = {"A": 0.0, "B": 0.0}
        for tr in std_tracks:
            ov = interval_overlap(u0, u1, float(tr["start_s"]), float(tr["end_s"]))
            if ov > 0.0:
                disp = spk_to_disp.get(str(tr["speaker_id"]), "UNK")
                if disp in std_by_disp:
                    std_by_disp[disp] += ov
        std_ov_A = min(1.0, std_by_disp["A"] / dur)
        std_ov_B = min(1.0, std_by_disp["B"] / dur)
        overlap_ratio = _compute_standard_overlap_ratio(std_tracks, spk_to_disp, u0, u1)

        # Audio attribution uncertainty
        cov = min(1.0, ov_A + ov_B)
        margin = abs(ov_A - ov_B)
        margin_unc = 1.0 - min(1.0, margin)
        cov_unc = 1.0 - cov
        overlap_unc = min(1.0, overlap_ratio)
        if switch_times:
            bdist = min(abs(mid_s - st) for st in switch_times)
            boundary_unc = math.exp(-bdist / max(1e-6, boundary_tau_s))
        else:
            bdist = 999.0
            boundary_unc = 0.0
        max_unc = max(margin_unc, cov_unc, overlap_unc, boundary_alpha * boundary_unc)
        audio_uncertainty = float(np.clip(u_base + (1.0 - u_base) * max_unc, 0.0, 1.0))

        # Calibrated AV ASD scores in window
        z_res = _query_calibrated_asd_window(calibrated_asd, u0, u1, pad_s=unit_pad_s)
        zA, zB = z_res["mean_z_A"], z_res["mean_z_B"]
        has_any_av = (zA is not None) or (zB is not None)
        if zA is not None and zB is not None:
            if av_mode == "relative_softmax":
                av_A = _sigmoid(av_temp * (zA - zB))
                av_B = 1.0 - av_A
            else:
                av_A = _sigmoid(av_temp * zA)
                av_B = _sigmoid(av_temp * zB)
        elif zA is not None:
            av_A = _sigmoid(av_temp * zA)
            av_B = 0.0
        elif zB is not None:
            av_A = 0.0
            av_B = _sigmoid(av_temp * zB)
        else:
            av_A, av_B = 0.0, 0.0

        # Query independent mouth-ROI visibility & sync profile
        sync_q = query_unit_visual_sync(sync_profile, visual_activity, u0, u1)
        vis_A = sync_q["vis_A"]
        vis_B = sync_q["vis_B"]
        visibility = sync_q["visibility"]
        sync_conf = sync_q["sync_confidence"]
        if not vis_has_video or not has_any_av:
            visibility = 0.0
            sync_conf = 0.0

        fallback_reason: str | None = None
        if strategy == "pure_audio":
            w_av = 0.0
            fallback_reason = "pure_audio_baseline"
        elif strategy == "fixed_fusion":
            if not has_any_av:
                w_av = 0.0
                fallback_reason = "no_visible_faces"
            else:
                w_av = float(np.clip(w_fixed, 0.0, 1.0))
        else:  # dynamic_fusion
            if w_max <= 1e-6:
                w_av = 0.0
                fallback_reason = "w_max_zero"
            elif not vis_has_video or not has_any_av:
                w_av = 0.0
                fallback_reason = "no_video_or_faces"
            elif visibility <= 1e-4:
                w_av = 0.0
                fallback_reason = "face_occluded_or_missing"
            else:
                w_raw = w_max * visibility * sync_conf * audio_uncertainty
                w_av = float(np.clip(w_raw, 0.0, 1.0))
                if w_av < 1e-6:
                    w_av = 0.0
                    if sync_conf <= 1e-4:
                        fallback_reason = "av_desync_or_low_activity"
                    else:
                        fallback_reason = "high_audio_confidence"

        # Fused score calculation (strict identity when w_av == 0.0)
        if w_av == 0.0:
            score_A, score_B = ov_A, ov_B
        else:
            score_A = (1.0 - w_av) * ov_A + w_av * av_A
            score_B = (1.0 - w_av) * ov_B + w_av * av_B

        if max(score_A, score_B) < min_score_thresh:
            chosen = "UNK"
            if w_av == 0.0 and fallback_reason in (None, "pure_audio_baseline"):
                fallback_reason = "no_audio_overlap"
        elif abs(score_A - score_B) < tie_eps:
            chosen = "UNK"
            if w_av == 0.0 and fallback_reason in (None, "pure_audio_baseline"):
                fallback_reason = "audio_tie"
        else:
            chosen = "A" if score_A > score_B else "B"

        if fallback_reason is not None:
            fallback_counts[fallback_reason] += 1
        weights_used.append(w_av)

        audio_top = round(max(ov_A, ov_B), 4)
        av_top = round(av_A if chosen == "A" else (av_B if chosen == "B" else max(av_A, av_B)), 4) if has_any_av else None

        predictions.append(
            {
                "unit_id": unit["unit_id"],
                "start_s": unit["start_s"],
                "end_s": unit["end_s"],
                "text": unit["text"],
                "display_id": chosen,
                "strategy": strategy,
                "audio_score": audio_top,
                "av_score": av_top,
                "visual_weight": round(w_av, 4),
                "audio_scores_by_id": {"A": round(ov_A, 4), "B": round(ov_B, 4)},
                "standard_audio_scores_by_id": {"A": round(std_ov_A, 4), "B": round(std_ov_B, 4)},
                "av_scores_by_id": {"A": round(av_A, 4), "B": round(av_B, 4)} if has_any_av else {},
                "fused_scores_by_id": {"A": round(score_A, 4), "B": round(score_B, 4)},
                "factors": {
                    "visibility": round(visibility, 4),
                    "vis_A": round(vis_A, 4),
                    "vis_B": round(vis_B, 4),
                    "sync_confidence": round(sync_conf, 4),
                    "best_lag_s": sync_q["best_lag_s"],
                    "zero_lag_corr": sync_q["zero_lag_corr"],
                    "audio_uncertainty": round(audio_uncertainty, 4),
                    "overlap_ratio": round(overlap_ratio, 4),
                },
                "fallback_reason": fallback_reason,
            }
        )

    return {
        "strategy": strategy,
        "predictions": predictions,
        "summary": {
            "num_units": len(predictions),
            "mean_visual_weight": round(float(np.mean(weights_used)) if weights_used else 0.0, 4),
            "max_visual_weight": round(float(np.max(weights_used)) if weights_used else 0.0, 4),
            "unk_count": sum(1 for p in predictions if p["display_id"] == "UNK"),
            "fallback_counts": dict(fallback_counts),
        },
        "config_used": cfg,
    }
