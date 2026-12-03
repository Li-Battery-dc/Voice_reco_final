"""Mandatory Stage 03 unit, sanity, fallback, offset, occlusion, edge-case, and leakage checks."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from voice_final.eval_metrics import evaluate_predictions
from voice_final.fusion import (
    build_calibration_identity_mapping,
    calibrate_face_asd_scores,
    run_attribution_strategy,
)
from voice_final.schema import load_json, save_json
from voice_final.visual_sync import compute_av_sync_profile

CACHE_DIR = Path("outputs/stage03_cache")
DEV_PATHS = {
    "dev_01": Path("data/benchmark_v1/dev/dev_01"),
    "dev_02": Path("data/benchmark_v1/dev/dev_02"),
}


def _load_frozen_cfg() -> dict[str, Any]:
    with Path("configs/fusion_v1.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _run_cached_clip(
    clip_id: str,
    acond: str,
    vcond: str,
    cfg: dict[str, Any],
    *,
    strategy: str,
) -> dict[str, Any]:
    ref = load_json(DEV_PATHS[clip_id] / "reference.json")
    manifest = load_json(DEV_PATHS[clip_id] / "perturbations_manifest.json")
    aud = load_json(CACHE_DIR / clip_id / f"audio_{acond}.json")
    vis = load_json(CACHE_DIR / clip_id / f"video_{vcond}_visual.json")
    av = load_json(CACHE_DIR / clip_id / f"av_{acond}__{vcond}.json")

    calib_end_s = float(ref["calib_end_s"])
    calib_turns = [t for t in ref["turns"] if t.get("is_calibration", False)]
    mapping = build_calibration_identity_mapping(
        aud["diarization_tracks"],
        calib_end_s=calib_end_s,
        calibration_turns=calib_turns,
        tracks_summary=av.get("tracks_summary"),
        face_asd_frames=av.get("face_asd_frames"),
        frame_width=int(av["metrics"].get("frame_width", 1280) or 1280),
    )
    sync_prof = compute_av_sync_profile(aud["audio_env"], vis, aud["diarization_tracks"], **cfg["sync"])
    res = run_attribution_strategy(
        aud["transcript_units"],
        aud["diarization_tracks"],
        mapping,
        strategy=strategy,
        config=cfg,
        face_asd_frames=av["face_asd_frames"],
        visual_activity=vis,
        sync_profile=sync_prof,
    )
    ev = evaluate_predictions(ref, res["predictions"])
    return {
        "ref": ref,
        "manifest": manifest,
        "aud": aud,
        "vis": vis,
        "av": av,
        "mapping": mapping,
        "sync_prof": sync_prof,
        "res": res,
        "ev": ev,
    }


def check_1_shared_asr_and_mapping(cfg: dict[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {}
    for cond in ("clean", "snr_5db"):
        outs = {s: _run_cached_clip("dev_01", cond, "clean", cfg, strategy=s) for s in ("pure_audio", "fixed_fusion", "dynamic_fusion")}
        units_list = [[(u["unit_id"], u["start_s"], u["end_s"], u["text"]) for u in o["aud"]["transcript_units"]] for o in outs.values()]
        assert units_list[0] == units_list[1] == units_list[2], f"Transcript units differ on dev_01 {cond}"

        cers = [o["ev"]["cer"]["cer"] for o in outs.values()]
        tot_units = [o["ev"]["subtitle_attribution"]["total_units"] for o in outs.values()]
        tot_chars = [o["ev"]["subtitle_attribution"]["total_chars"] for o in outs.values()]
        assert len(set(cers)) == 1, f"CER differs across strategies on {cond}: {cers}"
        assert len(set(tot_units)) == 1 and len(set(tot_chars)) == 1, f"Denominators differ on {cond}"

        maps = [o["mapping"] for o in outs.values()]
        assert maps[0] == maps[1] == maps[2], f"identity_mapping differs on {cond}"
        details[cond] = {"cer": cers[0], "total_units": tot_units[0], "total_chars": tot_chars[0]}

    # Pure audio must be invariant to video perturbations on same audio
    pa_clean = [(p["unit_id"], p["display_id"]) for p in _run_cached_clip("dev_01", "clean", "clean", cfg, strategy="pure_audio")["res"]["predictions"]]
    pa_off = [(p["unit_id"], p["display_id"]) for p in _run_cached_clip("dev_01", "clean", "offset_pos0.5s", cfg, strategy="pure_audio")["res"]["predictions"]]
    pa_occ = [(p["unit_id"], p["display_id"]) for p in _run_cached_clip("dev_01", "clean", "occlude_A", cfg, strategy="pure_audio")["res"]["predictions"]]
    assert pa_clean == pa_off == pa_occ, "pure_audio changed under video perturbations!"
    details["pure_audio_video_invariance"] = True
    return {"passed": True, "details": details}


def check_2_fallback_equivalence(cfg: dict[str, Any]) -> dict[str, Any]:
    base = _run_cached_clip("dev_01", "clean", "clean", cfg, strategy="pure_audio")
    pa_preds = base["res"]["predictions"]
    pa_labels = [p["display_id"] for p in pa_preds]
    aud = base["aud"]
    mapping_audio = build_calibration_identity_mapping(
        aud["diarization_tracks"],
        calib_end_s=float(base["ref"]["calib_end_s"]),
        calibration_turns=[t for t in base["ref"]["turns"] if t.get("is_calibration", False)],
    )

    # 2a. Audio-only (no video/faces)
    dyn_ao = run_attribution_strategy(
        aud["transcript_units"],
        aud["diarization_tracks"],
        mapping_audio,
        strategy="dynamic_fusion",
        config=cfg,
        face_asd_frames=None,
        visual_activity=None,
        sync_profile=None,
    )
    assert [p["display_id"] for p in dyn_ao["predictions"]] == pa_labels
    assert all(p["visual_weight"] == 0.0 and p["fallback_reason"] is not None for p in dyn_ao["predictions"])

    # 2b. Empty face tracks with video metadata
    dyn_empty = run_attribution_strategy(
        aud["transcript_units"],
        aud["diarization_tracks"],
        mapping_audio,
        strategy="dynamic_fusion",
        config=cfg,
        face_asd_frames=[],
        visual_activity={"has_video": True, "fps": 25, "visible_A": [False] * 100, "visible_B": [False] * 100},
        sync_profile=base["sync_prof"],
    )
    assert [p["display_id"] for p in dyn_empty["predictions"]] == pa_labels
    assert all(p["visual_weight"] == 0.0 and p["fallback_reason"] is not None for p in dyn_empty["predictions"])

    # 2c. All-invisible faces
    invis_frames = [{**fr, "visible": False} for fr in base["av"]["face_asd_frames"]]
    vis_all_false = copy.deepcopy(base["vis"])
    vis_all_false["visible_A"] = [False] * len(vis_all_false["visible_A"])
    vis_all_false["visible_B"] = [False] * len(vis_all_false["visible_B"])
    dyn_invis = run_attribution_strategy(
        aud["transcript_units"],
        aud["diarization_tracks"],
        base["mapping"],
        strategy="dynamic_fusion",
        config=cfg,
        face_asd_frames=invis_frames,
        visual_activity=vis_all_false,
        sync_profile=base["sync_prof"],
    )
    assert [p["display_id"] for p in dyn_invis["predictions"]] == pa_labels
    assert all(p["visual_weight"] == 0.0 and p["fallback_reason"] is not None for p in dyn_invis["predictions"])

    # 2d. w_max = 0.0
    cfg_zero = copy.deepcopy(cfg)
    cfg_zero["dynamic"]["w_max"] = 0.0
    dyn_zero = run_attribution_strategy(
        aud["transcript_units"],
        aud["diarization_tracks"],
        base["mapping"],
        strategy="dynamic_fusion",
        config=cfg_zero,
        face_asd_frames=base["av"]["face_asd_frames"],
        visual_activity=base["vis"],
        sync_profile=base["sync_prof"],
    )
    assert [p["display_id"] for p in dyn_zero["predictions"]] == pa_labels
    assert all(p["visual_weight"] == 0.0 and p["fallback_reason"] == "w_max_zero" for p in dyn_zero["predictions"])

    return {
        "passed": True,
        "details": {
            "audio_only_fallback_counts": dyn_ao["summary"]["fallback_counts"],
            "empty_faces_fallback_counts": dyn_empty["summary"]["fallback_counts"],
            "all_invisible_fallback_counts": dyn_invis["summary"]["fallback_counts"],
            "w_max_zero_fallback_counts": dyn_zero["summary"]["fallback_counts"],
        },
    }


def check_3_sync_offset_and_occlusion(cfg: dict[str, Any]) -> dict[str, Any]:
    clip_results: dict[str, Any] = {}
    for cid in ("dev_01", "dev_02"):
        clean_out = _run_cached_clip(cid, "clean", "clean", cfg, strategy="dynamic_fusion")
        clean_cs = clean_out["sync_prof"]["clip_summary"]
        clean_w = clean_out["res"]["summary"]["mean_visual_weight"]
        assert abs(clean_cs["best_lag_s"]) <= 0.16, f"{cid} clean lag out of range: {clean_cs}"
        assert clean_cs["sync_confidence"] > 0.25, f"{cid} clean sync conf too low: {clean_cs}"

        off_stats: dict[str, Any] = {}
        for vcond, exp_sign in (("offset_neg1.0s", -1), ("offset_neg0.5s", -1), ("offset_pos0.5s", 1), ("offset_pos1.0s", 1)):
            o = _run_cached_clip(cid, "clean", vcond, cfg, strategy="dynamic_fusion")
            cs = o["sync_prof"]["clip_summary"]
            mw = o["res"]["summary"]["mean_visual_weight"]
            assert cs["best_lag_s"] * exp_sign > 0.20, f"{cid} {vcond} lag wrong sign/mag: {cs['best_lag_s']}"
            assert cs["sync_confidence"] < 0.25 * clean_cs["sync_confidence"] + 0.05, f"{cid} {vcond} sync_conf did not drop: {cs}"
            assert mw < 0.35 * clean_w + 0.01, f"{cid} {vcond} weight did not drop: {mw} vs clean {clean_w}"
            off_stats[vcond] = {
                "best_lag_s": cs["best_lag_s"],
                "sync_confidence": cs["sync_confidence"],
                "mean_visual_weight": mw,
            }

        occ_dyn = _run_cached_clip(cid, "clean", "occlude_A", cfg, strategy="dynamic_fusion")
        occ_pa = _run_cached_clip(cid, "clean", "occlude_A", cfg, strategy="pure_audio")
        occ_variant = [vv for vv in occ_dyn["manifest"]["video_variants"] if vv["condition_id"] == "occlude_A"][0]
        occ_units = 0
        for p_dyn, p_pa in zip(occ_dyn["res"]["predictions"], occ_pa["res"]["predictions"]):
            u0, u1 = float(p_dyn["start_s"]), float(p_dyn["end_s"])
            inside_occ = any(
                u0 >= float(iv["start_s"]) + 0.04 and u1 <= float(iv["end_s"]) - 0.04
                for iv in occ_variant["occlusion_intervals"]
            )
            if inside_occ:
                occ_units += 1
                assert p_dyn["factors"]["vis_A"] == 0.0, f"Expected vis_A==0 in occlusion: {p_dyn}"
                assert p_dyn["factors"]["visibility"] == 0.0
                assert p_dyn["visual_weight"] == 0.0
                assert p_dyn["fallback_reason"] == "face_occluded_or_missing"
                assert p_dyn["display_id"] == p_pa["display_id"]
        assert occ_units >= 2, f"Expected >=2 occluded test units on {cid}, found {occ_units}"
        clip_results[cid] = {
            "clean_lag_s": clean_cs["best_lag_s"],
            "clean_sync_conf": clean_cs["sync_confidence"],
            "clean_mean_w": clean_w,
            "offsets": off_stats,
            "occluded_units_verified": occ_units,
        }

    return {"passed": True, "details": clip_results}


def check_4_edge_cases(cfg: dict[str, Any]) -> dict[str, Any]:
    units = [
        {"unit_id": "u_0001", "start_s": 0.5, "end_s": 2.0, "text": "测试第一句"},
        {"unit_id": "u_0002", "start_s": 5.0, "end_s": 7.0, "text": "测试重叠句"},
        {"unit_id": "u_0003", "start_s": 10.0, "end_s": 12.0, "text": "测试第三人"},
    ]

    # 4a. Silence (empty diarization tracks, no video)
    out_sil = run_attribution_strategy(units, [], [], strategy="dynamic_fusion", config=cfg)
    assert all(p["display_id"] == "UNK" for p in out_sil["predictions"])

    # 4b. Exact 50/50 overlap tie without video -> UNK and overlap_ratio == 1.0
    diar_tie = [
        {"speaker_id": "SPEAKER_00", "start_s": 0.5, "end_s": 2.0, "track_type": "exclusive"},
        {"speaker_id": "SPEAKER_00", "start_s": 5.0, "end_s": 7.0, "track_type": "standard"},
        {"speaker_id": "SPEAKER_01", "start_s": 5.0, "end_s": 7.0, "track_type": "standard"},
        {"speaker_id": "SPEAKER_00", "start_s": 5.0, "end_s": 6.0, "track_type": "exclusive"},
        {"speaker_id": "SPEAKER_01", "start_s": 6.0, "end_s": 7.0, "track_type": "exclusive"},
    ]
    map_2 = [
        {"speaker_id": "SPEAKER_00", "face_id": None, "display_id": "A", "mapping_source": "test"},
        {"speaker_id": "SPEAKER_01", "face_id": None, "display_id": "B", "mapping_source": "test"},
    ]
    out_tie = run_attribution_strategy([units[1]], diar_tie, map_2, strategy="dynamic_fusion", config=cfg)
    p_tie = out_tie["predictions"][0]
    assert p_tie["display_id"] == "UNK"
    assert abs(p_tie["factors"]["overlap_ratio"] - 1.0) < 1e-4
    assert p_tie["standard_audio_scores_by_id"] == {"A": 1.0, "B": 1.0}

    # 4c. Unknown 3rd speaker mapped via calibration -> UNK, never coerced to A/B
    diar_3spk = [
        {"speaker_id": "SPEAKER_00", "start_s": 0.0, "end_s": 2.0, "track_type": "exclusive"},
        {"speaker_id": "SPEAKER_01", "start_s": 2.0, "end_s": 4.0, "track_type": "exclusive"},
        {"speaker_id": "SPEAKER_02", "start_s": 10.0, "end_s": 12.0, "track_type": "exclusive"},
    ]
    calib_turns = [
        {"turn_id": "c1", "speaker_id": "A", "start_s": 0.0, "end_s": 2.0, "is_calibration": True},
        {"turn_id": "c2", "speaker_id": "B", "start_s": 2.0, "end_s": 4.0, "is_calibration": True},
    ]
    map_3 = build_calibration_identity_mapping(diar_3spk, calib_end_s=4.0, calibration_turns=calib_turns)
    spk2_map = [m for m in map_3 if m["speaker_id"] == "SPEAKER_02"]
    assert len(spk2_map) == 1 and spk2_map[0]["display_id"] == "UNK"
    out_3spk = run_attribution_strategy([units[2]], diar_3spk, map_3, strategy="dynamic_fusion", config=cfg)
    assert out_3spk["predictions"][0]["display_id"] == "UNK"

    # 4d. Dropped frames -> partial visibility & reduced visual weight without crashing
    base = _run_cached_clip("dev_01", "clean", "clean", cfg, strategy="dynamic_fusion")
    vis_drop = copy.deepcopy(base["vis"])
    frames_drop = []
    for idx in range(len(vis_drop["visible_A"])):
        if idx % 2 == 1:
            vis_drop["visible_A"][idx] = False
    for fr in base["av"]["face_asd_frames"]:
        fr_copy = dict(fr)
        if int(fr["frame_idx"]) % 2 == 1:
            fr_copy["visible"] = False
        frames_drop.append(fr_copy)
    out_drop = run_attribution_strategy(
        base["aud"]["transcript_units"],
        base["aud"]["diarization_tracks"],
        base["mapping"],
        strategy="dynamic_fusion",
        config=cfg,
        face_asd_frames=frames_drop,
        visual_activity=vis_drop,
        sync_profile=base["sync_prof"],
    )
    mid_vis = [p["factors"]["visibility"] for p in out_drop["predictions"] if 0.2 <= p["factors"]["visibility"] <= 0.8]
    assert len(mid_vis) > 0, "Expected fractional visibility under 50% dropped frames"
    assert out_drop["summary"]["mean_visual_weight"] < base["res"]["summary"]["mean_visual_weight"]

    return {
        "passed": True,
        "details": {
            "silence_unk": len(out_sil["predictions"]),
            "tie_overlap_ratio": p_tie["factors"]["overlap_ratio"],
            "third_speaker_display": spk2_map[0]["display_id"],
            "dropped_frame_mean_weight": out_drop["summary"]["mean_visual_weight"],
            "clean_mean_weight": base["res"]["summary"]["mean_visual_weight"],
        },
    }


def check_5_ab_swap_and_leakage_isolation(cfg: dict[str, Any]) -> dict[str, Any]:
    base = _run_cached_clip("dev_01", "clean", "clean", cfg, strategy="pure_audio")
    orig_ev = base["ev"]

    swapped_preds = []
    for p in base["res"]["predictions"]:
        pc = dict(p)
        if pc["display_id"] == "A":
            pc["display_id"] = "B"
        elif pc["display_id"] == "B":
            pc["display_id"] = "A"
        swapped_preds.append(pc)
    swap_ev = evaluate_predictions(base["ref"], swapped_preds)

    cpcer_diff = abs(orig_ev["cpcer"]["cpcer"] - swap_ev["cpcer"]["cpcer"])
    acc_drop = orig_ev["subtitle_attribution"]["char_attribution_acc"] - swap_ev["subtitle_attribution"]["char_attribution_acc"]
    assert cpcer_diff < 1e-12, f"cpCER not permutation invariant! diff={cpcer_diff}"
    assert acc_drop > 0.70, f"A/B swap did not drop fixed subtitle attribution enough: {acc_drop}"

    # Anti-leakage guard: reject non-calibration or post-calib_end turns
    bad_turn_flag = False
    try:
        build_calibration_identity_mapping(
            base["aud"]["diarization_tracks"],
            calib_end_s=float(base["ref"]["calib_end_s"]),
            calibration_turns=[t for t in base["ref"]["turns"] if not t.get("is_calibration", False)][:1],
        )
    except ValueError:
        bad_turn_flag = True
    assert bad_turn_flag, "Failed to reject non-calibration turn!"

    bad_time_flag = False
    try:
        build_calibration_identity_mapping(
            base["aud"]["diarization_tracks"],
            calib_end_s=1.0,
            calibration_turns=[{"turn_id": "bad", "speaker_id": "A", "start_s": 0.5, "end_s": 5.0, "is_calibration": True}],
        )
    except ValueError:
        bad_time_flag = True
    assert bad_time_flag, "Failed to reject turn extending past calib_end_s!"

    cfg_text = Path("configs/fusion_v1.yaml").read_text(encoding="utf-8")
    for forbidden in ("test_01", "test_02", "test_03", "et_real_01", "et_real_02", "ext_01", "ext_02"):
        assert forbidden not in cfg_text, f"Forbidden test/ext split {forbidden} referenced in frozen config!"

    return {
        "passed": True,
        "details": {
            "orig_cpcer": orig_ev["cpcer"]["cpcer"],
            "swapped_cpcer": swap_ev["cpcer"]["cpcer"],
            "cpcer_diff": cpcer_diff,
            "orig_char_acc": orig_ev["subtitle_attribution"]["char_attribution_acc"],
            "swapped_char_acc": swap_ev["subtitle_attribution"]["char_attribution_acc"],
            "char_acc_drop": round(acc_drop, 6),
            "rejected_non_calibration_turn": bad_turn_flag,
            "rejected_post_calib_turn": bad_time_flag,
            "test_splits_isolated_in_config": True,
        },
    }


def main() -> None:
    cfg = _load_frozen_cfg()
    checks = {
        "check_1_shared_asr_and_mapping": check_1_shared_asr_and_mapping(cfg),
        "check_2_fallback_equivalence": check_2_fallback_equivalence(cfg),
        "check_3_sync_offset_and_occlusion": check_3_sync_offset_and_occlusion(cfg),
        "check_4_edge_cases": check_4_edge_cases(cfg),
        "check_5_ab_swap_and_leakage_isolation": check_5_ab_swap_and_leakage_isolation(cfg),
    }
    all_passed = all(c["passed"] for c in checks.values())
    report = {
        "all_passed": all_passed,
        "num_passed": sum(1 for c in checks.values() if c["passed"]),
        "num_total": len(checks),
        "checks": checks,
    }
    out_path = save_json(report, Path("outputs/stage03_dev/stage03_checks_report.json"))
    for name, res in checks.items():
        print(f"[{'PASS' if res['passed'] else 'FAIL'}] {name}", flush=True)
    print(f"Saved checks report -> {out_path} (all_passed={all_passed})", flush=True)
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
