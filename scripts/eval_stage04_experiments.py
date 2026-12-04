"""CPU-only Stage 04 evaluation, mandatory integrity checks, case-study mining, and demo spec selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from extract_stage04_cache import CLIP_SPECS, DEFAULT_CLIPS  # noqa: E402
from voice_final.eval_metrics import evaluate_predictions  # noqa: E402
from voice_final.fusion import (  # noqa: E402
    build_calibration_identity_mapping,
    calibrate_face_asd_scores,
    run_attribution_strategy,
)
from voice_final.schema import load_json, save_json  # noqa: E402
from voice_final.visual_sync import compute_av_sync_profile  # noqa: E402

STRATEGIES = ("pure_audio", "fixed_fusion", "dynamic_fusion")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cond_label(acond: str, vcond: str) -> str:
    return acond if vcond == "clean" else (vcond if acond == "clean" else f"{acond}+{vcond}")


def _resolve_media_paths(clip_id: str) -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
    clip_dir = CLIP_SPECS[clip_id]["dir"]
    ref = load_json(clip_dir / "reference.json")
    manifest = load_json(clip_dir / "perturbations_manifest.json")
    audio_map = {"clean": str(ref["clean_wav"])}
    for av in manifest.get("audio_variants", []):
        audio_map[av["condition_id"]] = str(av["audio_path"])
    video_map = {"clean": str(ref["clean_mp4"])}
    offsets: dict[str, float] = {"clean": 0.0}
    for vv in manifest.get("video_variants", []):
        video_map[vv["condition_id"]] = str(vv["video_path"])
        if "actual_offset_s" in vv and vv["actual_offset_s"] is not None:
            offsets[vv["condition_id"]] = float(vv["actual_offset_s"])
    return audio_map, video_map, offsets


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = len(rows)
    cer_err = sum(int(r["cer_errors"]) for r in rows)
    cer_sub = sum(int(r["cer_sub"]) for r in rows)
    cer_ins = sum(int(r["cer_ins"]) for r in rows)
    cer_del = sum(int(r["cer_del"]) for r in rows)
    cer_ref = sum(int(r["cer_ref_chars"]) for r in rows)

    cp_err = sum(int(r["cpcer_errors"]) for r in rows)
    cp_ref = sum(int(r["cpcer_ref_chars"]) for r in rows)
    cp_unk = sum(int(r["cpcer_unk_chars"]) for r in rows)

    cor_u = sum(int(r["correct_units"]) for r in rows)
    wrg_u = sum(int(r["wrong_units"]) for r in rows)
    unk_u = sum(int(r["unk_units"]) for r in rows)
    tot_u = sum(int(r["total_units"]) for r in rows)

    cor_c = sum(int(r["correct_chars"]) for r in rows)
    wrg_c = sum(int(r["wrong_chars"]) for r in rows)
    unk_c = sum(int(r["unk_chars"]) for r in rows)
    tot_c = sum(int(r["total_chars"]) for r in rows)

    t_cor = sum(int(r["turn_correct"]) for r in rows)
    t_cov = sum(int(r["turn_covered"]) for r in rows)
    t_tot = sum(int(r["total_single_turns"]) for r in rows)

    ov_turns = sum(int(r["overlap_turns"]) for r in rows)
    ov_dur_a = round(sum(float(r["overlap_dur_A"]) for r in rows), 3)
    ov_dur_b = round(sum(float(r["overlap_dur_B"]) for r in rows), 3)
    ov_dur_u = round(sum(float(r["overlap_dur_UNK"]) for r in rows), 3)

    fb_counter: Counter[str] = Counter()
    for r in rows:
        fb_counter.update(r.get("fallback_counts") or {})

    return {
        "n_pairs": n,
        "micro_cer": round(cer_err / cer_ref, 6) if cer_ref > 0 else 0.0,
        "macro_cer": round(sum(float(r["cer"]) for r in rows) / n, 6),
        "cer_errors": cer_err,
        "cer_sub": cer_sub,
        "cer_ins": cer_ins,
        "cer_del": cer_del,
        "cer_ref_chars": cer_ref,
        "micro_cpcer": round(cp_err / cp_ref, 6) if cp_ref > 0 else 0.0,
        "macro_cpcer": round(sum(float(r["cpcer"]) for r in rows) / n, 6),
        "cpcer_errors": cp_err,
        "cpcer_ref_chars": cp_ref,
        "cpcer_unk_chars": cp_unk,
        "micro_char_acc": round(cor_c / tot_c, 6) if tot_c > 0 else 0.0,
        "macro_char_acc": round(sum(float(r["char_attribution_acc"]) for r in rows) / n, 6),
        "micro_char_cov": round((cor_c + wrg_c) / tot_c, 6) if tot_c > 0 else 0.0,
        "correct_chars": cor_c,
        "wrong_chars": wrg_c,
        "unk_chars": unk_c,
        "total_chars": tot_c,
        "micro_unit_acc": round(cor_u / tot_u, 6) if tot_u > 0 else 0.0,
        "micro_unit_cov": round((cor_u + wrg_u) / tot_u, 6) if tot_u > 0 else 0.0,
        "correct_units": cor_u,
        "wrong_units": wrg_u,
        "unk_units": unk_u,
        "total_units": tot_u,
        "micro_turn_acc": round(t_cor / t_tot, 6) if t_tot > 0 else 0.0,
        "macro_turn_acc": round(sum(float(r["turn_attribution_acc"]) for r in rows) / n, 6),
        "micro_turn_cov": round(t_cov / t_tot, 6) if t_tot > 0 else 0.0,
        "turn_correct": t_cor,
        "turn_covered": t_cov,
        "total_single_turns": t_tot,
        "mean_visual_weight": round(sum(float(r["mean_visual_weight"]) for r in rows) / n, 4),
        "mean_sync_confidence": round(sum(float(r["sync_confidence"]) for r in rows) / n, 4),
        "mean_best_lag_s": round(sum(float(r["best_lag_s"]) for r in rows) / n, 4),
        "overlap_diagnostics": {
            "overlap_turns": ov_turns,
            "dur_A": ov_dur_a,
            "dur_B": ov_dur_b,
            "dur_UNK": ov_dur_u,
        },
        "fallback_counts": dict(fb_counter),
    }


def _unit_gt_map(reference: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    from voice_final.eval_metrics import normalize_zh_text
    from voice_final.subtitles import interval_overlap

    eval_turns = [t for t in reference["turns"] if not t.get("is_calibration", False)]
    single_turns = [t for t in eval_turns if not t.get("has_overlap", False)]
    out: dict[str, dict[str, Any]] = {}
    for pred in predictions:
        u0, u1 = float(pred["start_s"]), float(pred["end_s"])
        dur = max(1e-6, u1 - u0)
        best_single = None
        best_ov = 0.0
        for st in single_turns:
            ov = interval_overlap(u0, u1, float(st["start_s"]), float(st["end_s"]))
            if ov > best_ov:
                best_ov = ov
                best_single = st
        if best_single is None or best_ov < 0.5 * dur:
            continue
        gt_spk = str(best_single["speaker_id"])
        other_ov = sum(
            interval_overlap(u0, u1, float(t["start_s"]), float(t["end_s"]))
            for t in eval_turns
            if str(t["speaker_id"]) != gt_spk
        )
        if other_ov > 1e-6:
            continue
        out[pred["unit_id"]] = {
            "gt_speaker": gt_spk,
            "n_chars": len(normalize_zh_text(pred.get("text", ""))),
            "turn_id": best_single.get("turn_id"),
            "has_overlap": False,
        }
    return out


def _pick_window(clip_dur: float, start_s: float, end_s: float, min_win: float = 24.0, max_win: float = 34.0) -> tuple[float, float]:
    span = end_s - start_s
    target = max(min_win, min(max_win, span + 10.0))
    mid = 0.5 * (start_s + end_s)
    w0 = max(0.0, mid - 0.5 * target)
    w1 = min(clip_dur, w0 + target)
    w0 = max(0.0, w1 - target)
    return round(w0, 2), round(w1, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 04 full experiments on frozen fusion_v1.yaml.")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/stage04_cache"))
    parser.add_argument("--config", type=Path, default=Path("configs/fusion_v1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/stage04_exp"))
    parser.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS, choices=sorted(CLIP_SPECS.keys()))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg.get("frozen_on_split") != "dev":
        raise AssertionError(f"Expected frozen_on_split=='dev' in {args.config}, got {cfg.get('frozen_on_split')!r}")
    cfg_sha256 = _sha256_file(args.config)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_root = args.out_dir / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    # For integrity checks and case mining
    by_pair_strat: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    by_clip_cond_bundle: dict[tuple[str, str, str], dict[str, Any]] = {}

    for cid in args.clips:
        spec = CLIP_SPECS[cid]
        split = spec["split"]
        clip_dir = spec["dir"]
        ref = load_json(clip_dir / "reference.json")
        audio_paths, video_paths, offset_map = _resolve_media_paths(cid)
        calib_end_s = float(ref["calib_end_s"])
        calib_turns = [t for t in ref["turns"] if t.get("is_calibration", False)]
        cdir = args.cache_dir / cid

        audio_cache: dict[str, Any] = {}
        visual_cache: dict[str, Any] = {}
        tracks_cache: dict[str, Any] = {}

        for acond, vcond in spec["av_pairs"]:
            if acond not in audio_cache:
                audio_cache[acond] = load_json(cdir / f"audio_{acond}.json")
            if vcond not in visual_cache:
                visual_cache[vcond] = load_json(cdir / f"video_{vcond}_visual.json")
                tracks_cache[vcond] = load_json(cdir / f"video_{vcond}_tracks.json")

            aud = audio_cache[acond]
            vis = visual_cache[vcond]
            trk = tracks_cache[vcond]
            av = load_json(cdir / f"av_{acond}__{vcond}.json")
            cond_lbl = _cond_label(acond, vcond)
            frame_w = int(trk.get("frame_width", 1280) or 1280)

            mapping = build_calibration_identity_mapping(
                aud["diarization_tracks"],
                calib_end_s=calib_end_s,
                calibration_turns=calib_turns,
                tracks_summary=av.get("tracks_summary"),
                face_asd_frames=av.get("face_asd_frames"),
                frame_width=frame_w,
                preferred_track_type=str(cfg["audio"]["preferred_track_type"]),
            )
            cal_asd = calibrate_face_asd_scores(av["face_asd_frames"], mapping)
            sync_prof = compute_av_sync_profile(aud["audio_env"], vis, aud["diarization_tracks"], **cfg["sync"])
            sync_cs = sync_prof["clip_summary"]

            strat_outputs: dict[str, Any] = {}
            strat_evals: dict[str, Any] = {}
            for strat in STRATEGIES:
                out = run_attribution_strategy(
                    aud["transcript_units"],
                    aud["diarization_tracks"],
                    mapping,
                    strategy=strat,
                    config=cfg,
                    face_asd_frames=av["face_asd_frames"],
                    calibrated_asd=cal_asd,
                    visual_activity=vis,
                    sync_profile=sync_prof,
                )
                ev = evaluate_predictions(ref, out["predictions"])
                strat_outputs[strat] = out
                strat_evals[strat] = ev

                cer_d = ev["cer"]
                cp_d = ev["cpcer"]
                sa = ev["subtitle_attribution"]
                ovd = sa["overlap_diagnostics"]
                row = {
                    "split": split,
                    "clip_id": cid,
                    "pair_type": ref.get("pair_type", ""),
                    "audio_cond": acond,
                    "video_cond": vcond,
                    "condition_label": cond_lbl,
                    "expected_offset_s": offset_map.get(vcond, 0.0),
                    "is_synced": vcond == "clean",
                    "strategy": strat,
                    "cer": cer_d["cer"],
                    "cer_errors": cer_d["errors"],
                    "cer_sub": cer_d["sub"],
                    "cer_ins": cer_d["ins"],
                    "cer_del": cer_d["del"],
                    "cer_ref_chars": cer_d["ref_chars"],
                    "cpcer": cp_d["cpcer"],
                    "cpcer_errors": cp_d["min_errors"],
                    "cpcer_ref_chars": cp_d["total_ref_chars"],
                    "cpcer_unk_chars": cp_d["unk_chars"],
                    "cpcer_best_perm": cp_d["best_perm"],
                    "unit_attribution_acc": sa["unit_attribution_acc"],
                    "char_attribution_acc": sa["char_attribution_acc"],
                    "unit_coverage": sa["unit_coverage"],
                    "char_coverage": sa["char_coverage"],
                    "correct_units": sa["correct_units"],
                    "wrong_units": sa["wrong_units"],
                    "unk_units": sa["unk_units"],
                    "total_units": sa["total_units"],
                    "correct_chars": sa["correct_chars"],
                    "wrong_chars": sa["wrong_chars"],
                    "unk_chars": sa["unk_chars"],
                    "total_chars": sa["total_chars"],
                    "turn_attribution_acc": sa["turn_attribution_acc"],
                    "turn_coverage": sa["turn_coverage"],
                    "turn_correct": sa["turn_correct"],
                    "turn_covered": sa["turn_covered"],
                    "total_single_turns": sa["total_single_turns"],
                    "overlap_turns": ovd["overlap_turns"],
                    "overlap_dur_A": ovd["dur_A"],
                    "overlap_dur_B": ovd["dur_B"],
                    "overlap_dur_UNK": ovd["dur_UNK"],
                    "mean_visual_weight": out["summary"]["mean_visual_weight"],
                    "max_visual_weight": out["summary"]["max_visual_weight"],
                    "unk_count": out["summary"]["unk_count"],
                    "best_lag_s": sync_cs["best_lag_s"],
                    "zero_lag_corr": sync_cs["zero_lag_corr"],
                    "peak_corr": sync_cs["peak_corr"],
                    "sync_confidence": sync_cs["sync_confidence"],
                    "fallback_counts": out["summary"]["fallback_counts"],
                }
                all_rows.append(row)
                by_pair_strat[(cid, acond, vcond, strat)] = {
                    "row": row,
                    "out": out,
                    "ev": ev,
                    "mapping": mapping,
                    "units": aud["transcript_units"],
                }

            pred_bundle_path = pred_root / cid / f"{cond_lbl}.json"
            save_json(
                {
                    "clip_id": cid,
                    "split": split,
                    "audio_cond": acond,
                    "video_cond": vcond,
                    "condition_label": cond_lbl,
                    "audio_path": audio_paths[acond],
                    "video_path": video_paths[vcond],
                    "reference_path": str(clip_dir / "reference.json"),
                    "tracks_json_path": str(cdir / f"video_{vcond}_tracks.json"),
                    "identity_mapping": mapping,
                    "asd_calibration": cal_asd["per_display_stats"],
                    "sync_summary": sync_cs,
                    "strategies": {
                        s: {
                            "summary": strat_outputs[s]["summary"],
                            "metrics": strat_evals[s],
                            "predictions": strat_outputs[s]["predictions"],
                        }
                        for s in STRATEGIES
                    },
                },
                pred_bundle_path,
            )
            by_clip_cond_bundle[(cid, acond, vcond)] = {
                "ref": ref,
                "pred_bundle_path": str(pred_bundle_path),
                "audio_path": audio_paths[acond],
                "video_path": video_paths[vcond],
                "reference_path": str(clip_dir / "reference.json"),
                "tracks_json_path": str(cdir / f"video_{vcond}_tracks.json"),
                "sync_summary": sync_cs,
                "cal_asd": cal_asd,
                "strat_outputs": strat_outputs,
                "strat_evals": strat_evals,
            }

    # --- Mandatory Stage 4 Integrity Checks ---
    same_audio_failures: list[str] = []
    pure_audio_inv_failures: list[str] = []

    by_clip_audio: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cid, acond, vcond in by_clip_cond_bundle:
        by_clip_audio[(cid, acond)].append(vcond)

    for (cid, acond), vconds in sorted(by_clip_audio.items()):
        ref_units = [(u["unit_id"], u["start_s"], u["end_s"], u["text"]) for u in by_pair_strat[(cid, acond, vconds[0], "pure_audio")]["units"]]
        ref_cer_sig = None
        ref_pa_labels = None
        for vc in vconds:
            cers = set()
            maps = []
            for s in STRATEGIES:
                d = by_pair_strat[(cid, acond, vc, s)]
                r = d["row"]
                sig = (r["cer"], r["cer_errors"], r["cer_sub"], r["cer_ins"], r["cer_del"], r["cer_ref_chars"])
                cers.add(sig)
                u_sig = [(u["unit_id"], u["start_s"], u["end_s"], u["text"]) for u in d["units"]]
                if u_sig != ref_units:
                    same_audio_failures.append(f"{cid} {acond} {vc} {s}: transcript_units mismatch")
                maps.append(d["mapping"])
            if len(cers) != 1:
                same_audio_failures.append(f"{cid} {acond} {vc}: CER differs across strategies {cers}")
            if not (maps[0] == maps[1] == maps[2]):
                same_audio_failures.append(f"{cid} {acond} {vc}: identity_mapping differs across strategies")
            cur_sig = next(iter(cers))
            if ref_cer_sig is None:
                ref_cer_sig = cur_sig
            elif cur_sig != ref_cer_sig:
                same_audio_failures.append(f"{cid} {acond} {vc}: CER differs across video_conds {cur_sig} != {ref_cer_sig}")

            pa_d = by_pair_strat[(cid, acond, vc, "pure_audio")]
            pa_labels = [(p["unit_id"], p["display_id"]) for p in pa_d["out"]["predictions"]]
            if ref_pa_labels is None:
                ref_pa_labels = pa_labels
            elif pa_labels != ref_pa_labels:
                pure_audio_inv_failures.append(f"{cid} {acond} {vc}: pure_audio labels shifted under video cond")

    # A/B swap check on test_01 clean (using dynamic_fusion predictions)
    swap_ref = load_json(CLIP_SPECS["test_01"]["dir"] / "reference.json")
    orig_preds = by_pair_strat[("test_01", "clean", "clean", "dynamic_fusion")]["out"]["predictions"]
    swapped_preds = []
    for p in orig_preds:
        pc = dict(p)
        if pc["display_id"] == "A":
            pc["display_id"] = "B"
        elif pc["display_id"] == "B":
            pc["display_id"] = "A"
        swapped_preds.append(pc)
    ev_orig = evaluate_predictions(swap_ref, orig_preds)
    ev_swap = evaluate_predictions(swap_ref, swapped_preds)
    cpcer_diff = round(abs(ev_orig["cpcer"]["cpcer"] - ev_swap["cpcer"]["cpcer"]), 8)
    acc_orig = ev_orig["subtitle_attribution"]["char_attribution_acc"]
    acc_swap = ev_swap["subtitle_attribution"]["char_attribution_acc"]
    ab_swap_ok = (cpcer_diff == 0.0) and ((acc_orig - acc_swap) >= 0.80)

    checks_report = {
        "config_path": str(args.config),
        "config_sha256": cfg_sha256,
        "same_audio_invariance": {
            "passed": len(same_audio_failures) == 0,
            "checked_audio_groups": len(by_clip_audio),
            "failures": same_audio_failures,
        },
        "pure_audio_video_invariance": {
            "passed": len(pure_audio_inv_failures) == 0,
            "checked_audio_groups": len(by_clip_audio),
            "failures": pure_audio_inv_failures,
        },
        "ab_swap_sanity_test_01_clean": {
            "passed": ab_swap_ok,
            "orig_cpcer": ev_orig["cpcer"]["cpcer"],
            "swapped_cpcer": ev_swap["cpcer"]["cpcer"],
            "cpcer_abs_diff": cpcer_diff,
            "orig_char_acc": acc_orig,
            "swapped_char_acc": acc_swap,
            "char_acc_drop": round(acc_orig - acc_swap, 6),
        },
        "all_passed": (len(same_audio_failures) == 0) and (len(pure_audio_inv_failures) == 0) and ab_swap_ok,
    }
    save_json(checks_report, args.out_dir / "stage04_checks.json")
    if not checks_report["all_passed"]:
        raise AssertionError(f"Stage 04 integrity checks failed: {checks_report}")

    # --- Write condition table CSV (all 219 rows) ---
    csv_fields = [
        "split", "clip_id", "pair_type", "condition_label", "audio_cond", "video_cond",
        "expected_offset_s", "is_synced", "strategy",
        "cer", "cer_errors", "cer_sub", "cer_ins", "cer_del", "cer_ref_chars",
        "cpcer", "cpcer_errors", "cpcer_ref_chars", "cpcer_unk_chars", "cpcer_best_perm",
        "unit_attribution_acc", "char_attribution_acc", "unit_coverage", "char_coverage",
        "correct_units", "wrong_units", "unk_units", "total_units",
        "correct_chars", "wrong_chars", "unk_chars", "total_chars",
        "turn_attribution_acc", "turn_coverage", "turn_correct", "turn_covered", "total_single_turns",
        "overlap_turns", "overlap_dur_A", "overlap_dur_B", "overlap_dur_UNK",
        "mean_visual_weight", "max_visual_weight", "unk_count",
        "best_lag_s", "zero_lag_corr", "peak_corr", "sync_confidence",
    ]
    csv_path = args.out_dir / "stage04_condition_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row[k] for k in csv_fields})

    # --- Build Split-Separated Summary Tables ---
    split_groups: dict[str, list[tuple[str, Any]]] = {
        "test": [
            ("clean", lambda r: r["condition_label"] == "clean"),
            ("snr_10db", lambda r: r["condition_label"] == "snr_10db"),
            ("snr_5db", lambda r: r["condition_label"] == "snr_5db"),
            ("snr_0db", lambda r: r["condition_label"] == "snr_0db"),
            ("synced_noisy", lambda r: r["is_synced"] and r["audio_cond"] != "clean"),
            ("synced_all", lambda r: r["is_synced"]),
            ("offset_neg1.0s", lambda r: r["condition_label"] == "offset_neg1.0s"),
            ("offset_neg0.5s", lambda r: r["condition_label"] == "offset_neg0.5s"),
            ("offset_neg0.3s", lambda r: r["condition_label"] == "offset_neg0.3s"),
            ("offset_pos0.3s", lambda r: r["condition_label"] == "offset_pos0.3s"),
            ("offset_pos0.5s", lambda r: r["condition_label"] == "offset_pos0.5s"),
            ("offset_pos1.0s", lambda r: r["condition_label"] == "offset_pos1.0s"),
            ("all_offsets", lambda r: r["audio_cond"] == "clean" and str(r["video_cond"]).startswith("offset_")),
            ("occlude_A", lambda r: r["condition_label"] == "occlude_A"),
            ("snr_5db+offset_pos0.5s", lambda r: r["condition_label"] == "snr_5db+offset_pos0.5s"),
            ("snr_5db+occlude_A", lambda r: r["condition_label"] == "snr_5db+occlude_A"),
            ("combo_stress", lambda r: r["audio_cond"] != "clean" and r["video_cond"] != "clean"),
            ("video_perturbed_and_combo", lambda r: r["video_cond"] != "clean"),
            ("all_conditions", lambda r: True),
        ],
        "ext_emotiontalk": [
            ("clean", lambda r: r["condition_label"] == "clean"),
            ("snr_10db", lambda r: r["condition_label"] == "snr_10db"),
            ("snr_5db", lambda r: r["condition_label"] == "snr_5db"),
            ("snr_0db", lambda r: r["condition_label"] == "snr_0db"),
            ("synced_noisy", lambda r: r["is_synced"] and r["audio_cond"] != "clean"),
            ("synced_all", lambda r: r["is_synced"]),
            ("offset_neg0.5s", lambda r: r["condition_label"] == "offset_neg0.5s"),
            ("offset_pos0.5s", lambda r: r["condition_label"] == "offset_pos0.5s"),
            ("offset_pos1.0s", lambda r: r["condition_label"] == "offset_pos1.0s"),
            ("all_offsets", lambda r: r["audio_cond"] == "clean" and str(r["video_cond"]).startswith("offset_")),
            ("occlude_A", lambda r: r["condition_label"] == "occlude_A"),
            ("snr_5db+offset_pos0.5s", lambda r: r["condition_label"] == "snr_5db+offset_pos0.5s"),
            ("snr_5db+occlude_A", lambda r: r["condition_label"] == "snr_5db+occlude_A"),
            ("combo_stress", lambda r: r["audio_cond"] != "clean" and r["video_cond"] != "clean"),
            ("video_perturbed_and_combo", lambda r: r["video_cond"] != "clean"),
            ("all_conditions", lambda r: True),
        ],
        "ext_talkvid": [
            ("clean", lambda r: r["condition_label"] == "clean"),
            ("snr_5db", lambda r: r["condition_label"] == "snr_5db"),
            ("snr_0db", lambda r: r["condition_label"] == "snr_0db"),
            ("synced_noisy", lambda r: r["is_synced"] and r["audio_cond"] != "clean"),
            ("synced_all", lambda r: r["is_synced"]),
            ("offset_pos0.5s", lambda r: r["condition_label"] == "offset_pos0.5s"),
            ("occlude_A", lambda r: r["condition_label"] == "occlude_A"),
            ("snr_5db+offset_pos0.5s", lambda r: r["condition_label"] == "snr_5db+offset_pos0.5s"),
            ("snr_5db+occlude_A", lambda r: r["condition_label"] == "snr_5db+occlude_A"),
            ("combo_stress", lambda r: r["audio_cond"] != "clean" and r["video_cond"] != "clean"),
            ("video_perturbed_and_combo", lambda r: r["video_cond"] != "clean"),
            ("all_conditions", lambda r: True),
        ],
    }

    summary_tables: dict[str, Any] = {
        "config_path": str(args.config),
        "config_sha256": cfg_sha256,
        "splits": {},
        "per_clip_highlights": {},
    }

    for sp_name, groups in split_groups.items():
        sp_rows = [r for r in all_rows if r["split"] == sp_name]
        if not sp_rows:
            continue
        sp_dict: dict[str, Any] = {}
        for gname, pred_fn in groups:
            g_dict: dict[str, Any] = {}
            for strat in STRATEGIES:
                sub = [r for r in sp_rows if r["strategy"] == strat and pred_fn(r)]
                g_dict[strat] = _aggregate_rows(sub)
            # Paired deltas vs pure_audio & dynamic vs fixed
            pa = g_dict["pure_audio"]
            fx = g_dict["fixed_fusion"]
            dy = g_dict["dynamic_fusion"]
            if pa and fx and dy:
                g_dict["deltas"] = {
                    "fixed_minus_pure_cpcer": round(fx["micro_cpcer"] - pa["micro_cpcer"], 6),
                    "dynamic_minus_pure_cpcer": round(dy["micro_cpcer"] - pa["micro_cpcer"], 6),
                    "dynamic_minus_fixed_cpcer": round(dy["micro_cpcer"] - fx["micro_cpcer"], 6),
                    "fixed_minus_pure_char_acc": round(fx["micro_char_acc"] - pa["micro_char_acc"], 6),
                    "dynamic_minus_pure_char_acc": round(dy["micro_char_acc"] - pa["micro_char_acc"], 6),
                    "dynamic_minus_fixed_char_acc": round(dy["micro_char_acc"] - fx["micro_char_acc"], 6),
                }
            sp_dict[gname] = g_dict
        summary_tables["splits"][sp_name] = sp_dict

    for cid in args.clips:
        c_rows = [r for r in all_rows if r["clip_id"] == cid]
        summary_tables["per_clip_highlights"][cid] = {
            strat: {
                "synced_noisy": _aggregate_rows([r for r in c_rows if r["strategy"] == strat and r["is_synced"] and r["audio_cond"] != "clean"]),
                "video_perturbed_and_combo": _aggregate_rows([r for r in c_rows if r["strategy"] == strat and not r["is_synced"]]),
                "all": _aggregate_rows([r for r in c_rows if r["strategy"] == strat]),
            }
            for strat in STRATEGIES
        }

    save_json(summary_tables, args.out_dir / "stage04_summary_tables.json")

    # --- Case Study Mining & Classroom Demo Candidates ---
    rescue_units: list[dict[str, Any]] = []
    fallback_units: list[dict[str, Any]] = []
    failure_units: list[dict[str, Any]] = []
    pair_level_contrasts: list[dict[str, Any]] = []

    for (cid, acond, vcond), b in sorted(by_clip_cond_bundle.items()):
        ref = b["ref"]
        pa_preds = b["strat_outputs"]["pure_audio"]["predictions"]
        fx_preds = b["strat_outputs"]["fixed_fusion"]["predictions"]
        dy_preds = b["strat_outputs"]["dynamic_fusion"]["predictions"]
        gt_map = _unit_gt_map(ref, pa_preds)

        pa_ev = b["strat_evals"]["pure_audio"]
        fx_ev = b["strat_evals"]["fixed_fusion"]
        dy_ev = b["strat_evals"]["dynamic_fusion"]

        rescue_cnt = 0
        fallback_cnt = 0
        fail_cnt = 0
        rescued_items = []
        fallback_items = []

        for p_pa, p_fx, p_dy in zip(pa_preds, fx_preds, dy_preds):
            uid = p_pa["unit_id"]
            if uid not in gt_map:
                continue
            gt = gt_map[uid]["gt_speaker"]
            nch = gt_map[uid]["n_chars"]
            pa_ok = p_pa["display_id"] == gt
            fx_ok = p_fx["display_id"] == gt
            dy_ok = p_dy["display_id"] == gt

            entry = {
                "split": ref["split"],
                "clip_id": cid,
                "condition_label": _cond_label(acond, vcond),
                "audio_cond": acond,
                "video_cond": vcond,
                "unit_id": uid,
                "start_s": p_pa["start_s"],
                "end_s": p_pa["end_s"],
                "text": p_pa["text"],
                "n_chars": nch,
                "gt_speaker": gt,
                "pure_audio": p_pa["display_id"],
                "fixed_fusion": p_fx["display_id"],
                "dynamic_fusion": p_dy["display_id"],
                "audio_scores": p_pa["audio_scores_by_id"],
                "av_scores": p_dy["av_scores_by_id"],
                "fixed_weight": p_fx["visual_weight"],
                "dynamic_weight": p_dy["visual_weight"],
                "factors": p_dy["factors"],
                "fallback_reason": p_dy["fallback_reason"],
            }

            if vcond == "clean" and (not pa_ok) and dy_ok:
                rescue_cnt += nch
                rescue_units.append(entry)
                rescued_items.append(entry)
            if vcond != "clean" and pa_ok and (not fx_ok) and dy_ok:
                fallback_cnt += nch
                fallback_units.append(entry)
                fallback_items.append(entry)
            if not dy_ok:
                fail_cnt += nch
                failure_units.append(entry)

        pair_level_contrasts.append(
            {
                "split": ref["split"],
                "clip_id": cid,
                "audio_cond": acond,
                "video_cond": vcond,
                "condition_label": _cond_label(acond, vcond),
                "rescued_chars": rescue_cnt,
                "fallback_saved_chars": fallback_cnt,
                "dynamic_wrong_chars": fail_cnt,
                "pa_char_acc": pa_ev["subtitle_attribution"]["char_attribution_acc"],
                "fx_char_acc": fx_ev["subtitle_attribution"]["char_attribution_acc"],
                "dy_char_acc": dy_ev["subtitle_attribution"]["char_attribution_acc"],
                "pa_cpcer": pa_ev["cpcer"]["cpcer"],
                "fx_cpcer": fx_ev["cpcer"]["cpcer"],
                "dy_cpcer": dy_ev["cpcer"]["cpcer"],
                "dy_mean_w_av": b["strat_outputs"]["dynamic_fusion"]["summary"]["mean_visual_weight"],
                "sync_confidence": b["sync_summary"]["sync_confidence"],
                "best_lag_s": b["sync_summary"]["best_lag_s"],
                "rescued_items": rescued_items,
                "fallback_items": fallback_items,
            }
        )

    # Select 3 classroom demo specs
    demo_specs: list[dict[str, Any]] = []

    # Demo 1: Tier 1 test synced noisy visual rescue (prefer highest rescued_chars, tie-break by snr_5db/10db/0db and dynamic accuracy)
    cands_1 = [
        p for p in pair_level_contrasts
        if p["split"] == "test" and p["video_cond"] == "clean" and p["audio_cond"] != "clean"
    ]
    cands_1.sort(key=lambda p: (p["rescued_chars"], p["dy_char_acc"] - p["pa_char_acc"], -p["dy_cpcer"]), reverse=True)
    if cands_1:
        p1 = cands_1[0]
        b1 = by_clip_cond_bundle[(p1["clip_id"], p1["audio_cond"], p1["video_cond"])]
        dur1 = float(b1["ref"]["duration_s"])
        if p1["rescued_items"]:
            u_st = min(x["start_s"] for x in p1["rescued_items"][:3])
            u_en = max(x["end_s"] for x in p1["rescued_items"][:3])
        else:
            u_st, u_en = float(b1["ref"]["eval_start_s"]), min(dur1, float(b1["ref"]["eval_start_s"]) + 24.0)
        w0, w1 = _pick_window(dur1, u_st, u_en, min_win=24.0, max_win=34.0)
        demo_specs.append(
            {
                "demo_id": "demo1_noisy_visual_rescue",
                "title": f"场景1：带噪同步视觉纠偏（{p1['clip_id']} · {p1['condition_label']}）",
                "clip_id": p1["clip_id"],
                "audio_cond": p1["audio_cond"],
                "video_cond": p1["video_cond"],
                "condition_label": p1["condition_label"],
                "start_s": w0,
                "end_s": w1,
                "audio_path": b1["audio_path"],
                "video_path": b1["video_path"],
                "reference_path": b1["reference_path"],
                "pred_bundle_path": b1["pred_bundle_path"],
                "tracks_json_path": b1["tracks_json_path"],
                "highlight_units": [x["unit_id"] for x in p1["rescued_items"]],
                "summary_stats": {
                    "pa_char_acc": p1["pa_char_acc"],
                    "fx_char_acc": p1["fx_char_acc"],
                    "dy_char_acc": p1["dy_char_acc"],
                    "pa_cpcer": p1["pa_cpcer"],
                    "dy_cpcer": p1["dy_cpcer"],
                    "rescued_chars": p1["rescued_chars"],
                },
            }
        )

    # Demo 2: Desync or Occlusion fixed regression vs dynamic safe fallback (prefer test, else any split)
    cands_2 = [
        p for p in pair_level_contrasts
        if p["video_cond"] != "clean"
    ]
    cands_2.sort(
        key=lambda p: (
            1 if p["split"] == "test" else 0,
            p["fallback_saved_chars"],
            round(p["dy_char_acc"] - p["fx_char_acc"], 6),
            round(p["fx_cpcer"] - p["dy_cpcer"], 6),
        ),
        reverse=True,
    )
    if cands_2:
        p2 = cands_2[0]
        b2 = by_clip_cond_bundle[(p2["clip_id"], p2["audio_cond"], p2["video_cond"])]
        dur2 = float(b2["ref"]["duration_s"])
        if p2["fallback_items"]:
            u_st = min(x["start_s"] for x in p2["fallback_items"][:3])
            u_en = max(x["end_s"] for x in p2["fallback_items"][:3])
        else:
            u_st, u_en = float(b2["ref"]["eval_start_s"]), min(dur2, float(b2["ref"]["eval_start_s"]) + 24.0)
        w0, w1 = _pick_window(dur2, u_st, u_en, min_win=24.0, max_win=34.0)
        demo_specs.append(
            {
                "demo_id": "demo2_desync_occlude_fallback",
                "title": f"场景2：视听受扰下固定退化与动态回退（{p2['clip_id']} · {p2['condition_label']}）",
                "clip_id": p2["clip_id"],
                "audio_cond": p2["audio_cond"],
                "video_cond": p2["video_cond"],
                "condition_label": p2["condition_label"],
                "start_s": w0,
                "end_s": w1,
                "audio_path": b2["audio_path"],
                "video_path": b2["video_path"],
                "reference_path": b2["reference_path"],
                "pred_bundle_path": b2["pred_bundle_path"],
                "tracks_json_path": b2["tracks_json_path"],
                "highlight_units": [x["unit_id"] for x in p2["fallback_items"]],
                "summary_stats": {
                    "pa_char_acc": p2["pa_char_acc"],
                    "fx_char_acc": p2["fx_char_acc"],
                    "dy_char_acc": p2["dy_char_acc"],
                    "fx_cpcer": p2["fx_cpcer"],
                    "dy_cpcer": p2["dy_cpcer"],
                    "fallback_saved_chars": p2["fallback_saved_chars"],
                },
            }
        )

    # Demo 3: Real EmotionTalk dialogue showcase (pick best contrast on et_real_01/02)
    cands_3 = [p for p in pair_level_contrasts if p["split"] == "ext_emotiontalk"]
    cands_3.sort(
        key=lambda p: (
            p["rescued_chars"] + p["fallback_saved_chars"],
            round(p["dy_char_acc"] - min(p["pa_char_acc"], p["fx_char_acc"]), 6),
            1 if p["audio_cond"] == "snr_5db" else 0,
        ),
        reverse=True,
    )
    if cands_3:
        p3 = cands_3[0]
        b3 = by_clip_cond_bundle[(p3["clip_id"], p3["audio_cond"], p3["video_cond"])]
        dur3 = float(b3["ref"]["duration_s"])
        focus_items = p3["rescued_items"] or p3["fallback_items"]
        if focus_items:
            u_st = min(x["start_s"] for x in focus_items[:3])
            u_en = max(x["end_s"] for x in focus_items[:3])
        else:
            u_st, u_en = float(b3["ref"]["eval_start_s"]), min(dur3, float(b3["ref"]["eval_start_s"]) + 28.0)
        w0, w1 = _pick_window(dur3, u_st, u_en, min_win=24.0, max_win=34.0)
        demo_specs.append(
            {
                "demo_id": "demo3_real_dialogue_showcase",
                "title": f"场景3：真实双人互动对话迁移展示（{p3['clip_id']} · {p3['condition_label']}）",
                "clip_id": p3["clip_id"],
                "audio_cond": p3["audio_cond"],
                "video_cond": p3["video_cond"],
                "condition_label": p3["condition_label"],
                "start_s": w0,
                "end_s": w1,
                "audio_path": b3["audio_path"],
                "video_path": b3["video_path"],
                "reference_path": b3["reference_path"],
                "pred_bundle_path": b3["pred_bundle_path"],
                "tracks_json_path": b3["tracks_json_path"],
                "highlight_units": [x["unit_id"] for x in focus_items],
                "summary_stats": {
                    "pa_char_acc": p3["pa_char_acc"],
                    "fx_char_acc": p3["fx_char_acc"],
                    "dy_char_acc": p3["dy_char_acc"],
                    "pa_cpcer": p3["pa_cpcer"],
                    "dy_cpcer": p3["dy_cpcer"],
                    "rescued_chars": p3["rescued_chars"],
                    "fallback_saved_chars": p3["fallback_saved_chars"],
                },
            }
        )

    rescue_units.sort(key=lambda x: (x["split"] == "test", x["n_chars"], abs(x["audio_scores"]["A"] - x["audio_scores"]["B"])), reverse=True)
    fallback_units.sort(key=lambda x: (x["split"] == "test", x["n_chars"], x["fixed_weight"] - x["dynamic_weight"]), reverse=True)
    failure_units.sort(key=lambda x: (x["split"] == "ext_emotiontalk", x["n_chars"]), reverse=True)

    case_studies = {
        "rescue_units_top20": rescue_units[:20],
        "fallback_units_top20": fallback_units[:20],
        "failure_units_top20": failure_units[:20],
        "pair_contrasts": [
            {k: v for k, v in p.items() if k not in ("rescued_items", "fallback_items")}
            for p in pair_level_contrasts
        ],
        "demo_candidates": demo_specs,
    }
    save_json(case_studies, args.out_dir / "stage04_case_studies.json")
    save_json({"demos": demo_specs}, args.out_dir / "demo_render_spec.json")

    print(
        f"Stage 04 eval done ({len(all_rows)} rows, all_checks_passed={checks_report['all_passed']}). "
        f"Rescued units={len(rescue_units)}, Fallback-saved units={len(fallback_units)}, Failure units={len(failure_units)}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
