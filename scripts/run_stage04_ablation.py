"""Post-hoc component ablation and Safety-Gain Pareto sensitivity analysis for Stage 04 (CPU-only)."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_stage04_experiments import _aggregate_rows, _cond_label, _unit_gt_map  # noqa: E402
from extract_stage04_cache import CLIP_SPECS  # noqa: E402
from tune_stage03_dev import ALL_DEV_PAIRS, DEV_CLIPS, DEV_PATHS  # noqa: E402
from voice_final.eval_metrics import evaluate_predictions  # noqa: E402
from voice_final.fusion import (  # noqa: E402
    build_calibration_identity_mapping,
    calibrate_face_asd_scores,
    run_attribution_strategy,
)
from voice_final.schema import load_json, save_json  # noqa: E402
from voice_final.visual_sync import compute_av_sync_profile  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ABLATION_VARIANTS = (
    "pure_audio",
    "fixed_fusion",
    "dynamic_full_v1",
    "ablation_no_sync",
    "ablation_no_vis",
    "ablation_no_audio_unc",
)

PARETO_WEIGHTS = (0.0, 0.35, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90)


def _build_clip_specs_with_dev() -> list[tuple[str, str, Path, list[tuple[str, str]], Path]]:
    specs: list[tuple[str, str, Path, list[tuple[str, str]], Path]] = []
    for cid in DEV_CLIPS:
        specs.append((cid, "dev", DEV_PATHS[cid], list(ALL_DEV_PAIRS), Path("outputs/stage03_cache")))
    for cid in ("test_01", "test_02", "test_03", "et_real_01", "et_real_02"):
        sp = CLIP_SPECS[cid]
        specs.append((cid, sp["split"], sp["dir"], list(sp["av_pairs"]), Path("outputs/stage04_cache")))
    return specs


def _load_all_cached_bundles(base_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    bundles: list[dict[str, Any]] = []
    for cid, split, clip_dir, av_pairs, cache_root in _build_clip_specs_with_dev():
        ref = load_json(clip_dir / "reference.json")
        manifest = load_json(clip_dir / "perturbations_manifest.json")
        offset_map = {"clean": 0.0}
        for vv in manifest.get("video_variants", []):
            if vv.get("actual_offset_s") is not None:
                offset_map[vv["condition_id"]] = float(vv["actual_offset_s"])

        calib_end_s = float(ref["calib_end_s"])
        calib_turns = [t for t in ref["turns"] if t.get("is_calibration", False)]
        cdir = cache_root / cid

        audio_cache: dict[str, Any] = {}
        visual_cache: dict[str, Any] = {}
        tracks_cache: dict[str, Any] = {}

        for acond, vcond in av_pairs:
            if acond not in audio_cache:
                audio_cache[acond] = load_json(cdir / f"audio_{acond}.json")
            if vcond not in visual_cache:
                visual_cache[vcond] = load_json(cdir / f"video_{vcond}_visual.json")
                tracks_cache[vcond] = load_json(cdir / f"video_{vcond}_tracks.json")

            aud = audio_cache[acond]
            vis = visual_cache[vcond]
            trk = tracks_cache[vcond]
            av = load_json(cdir / f"av_{acond}__{vcond}.json")
            frame_w = int(trk.get("frame_width", 1280) or 1280)

            mapping = build_calibration_identity_mapping(
                aud["diarization_tracks"],
                calib_end_s=calib_end_s,
                calibration_turns=calib_turns,
                tracks_summary=av.get("tracks_summary"),
                face_asd_frames=av.get("face_asd_frames"),
                frame_width=frame_w,
                preferred_track_type=str(base_cfg["audio"]["preferred_track_type"]),
            )
            cal_asd = calibrate_face_asd_scores(av["face_asd_frames"], mapping)
            sync_prof = compute_av_sync_profile(aud["audio_env"], vis, aud["diarization_tracks"], **base_cfg["sync"])

            vis_no_gate = copy.deepcopy(vis)
            n_frames = int(vis_no_gate.get("num_frames", len(vis_no_gate.get("visible_A", []))))
            vis_no_gate["visible_A"] = [True] * n_frames
            vis_no_gate["visible_B"] = [True] * n_frames

            sync_no_gate = copy.deepcopy(sync_prof)
            for w in sync_no_gate.get("windows", []):
                w["sync_confidence"] = 1.0
            if "clip_summary" in sync_no_gate:
                sync_no_gate["clip_summary"]["sync_confidence"] = 1.0

            bundles.append(
                {
                    "split": split,
                    "clip_id": cid,
                    "pair_type": ref.get("pair_type", ""),
                    "audio_cond": acond,
                    "video_cond": vcond,
                    "condition_label": _cond_label(acond, vcond),
                    "expected_offset_s": offset_map.get(vcond, 0.0),
                    "is_synced": vcond == "clean",
                    "ref": ref,
                    "transcript_units": aud["transcript_units"],
                    "diarization_tracks": aud["diarization_tracks"],
                    "mapping": mapping,
                    "face_asd_frames": av["face_asd_frames"],
                    "calibrated_asd": cal_asd,
                    "visual_activity": vis,
                    "visual_no_gate": vis_no_gate,
                    "sync_profile": sync_prof,
                    "sync_no_gate": sync_no_gate,
                }
            )
    return bundles


def _eval_bundle_variant(
    bundle: dict[str, Any],
    *,
    variant: str,
    strategy: str,
    cfg: dict[str, Any],
    use_sync_gate: bool = True,
    use_vis_gate: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    vis_arg = bundle["visual_activity"] if use_vis_gate else bundle["visual_no_gate"]
    sync_arg = bundle["sync_profile"] if use_sync_gate else bundle["sync_no_gate"]
    out = run_attribution_strategy(
        bundle["transcript_units"],
        bundle["diarization_tracks"],
        bundle["mapping"],
        strategy=strategy,
        config=cfg,
        face_asd_frames=bundle["face_asd_frames"],
        calibrated_asd=bundle["calibrated_asd"],
        visual_activity=vis_arg,
        sync_profile=sync_arg,
    )
    ev = evaluate_predictions(bundle["ref"], out["predictions"])
    cer_d = ev["cer"]
    cp_d = ev["cpcer"]
    sa = ev["subtitle_attribution"]
    ovd = sa["overlap_diagnostics"]
    sync_cs = sync_arg["clip_summary"]
    row = {
        "split": bundle["split"],
        "clip_id": bundle["clip_id"],
        "pair_type": bundle["pair_type"],
        "audio_cond": bundle["audio_cond"],
        "video_cond": bundle["video_cond"],
        "condition_label": bundle["condition_label"],
        "expected_offset_s": bundle["expected_offset_s"],
        "is_synced": bundle["is_synced"],
        "variant": variant,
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
    return row, out


def _verify_parity_with_stage04(ablation_summary: dict[str, Any], stage04_summary_path: Path) -> dict[str, Any]:
    ref_summary = json.loads(stage04_summary_path.read_text(encoding="utf-8"))
    variant_to_strat = {
        "pure_audio": "pure_audio",
        "fixed_fusion": "fixed_fusion",
        "dynamic_full_v1": "dynamic_fusion",
    }
    metrics = ("micro_cer", "micro_cpcer", "micro_char_acc", "micro_turn_acc", "mean_visual_weight")
    max_diff = 0.0
    checked = 0
    for split in ("test", "ext_emotiontalk"):
        for gname, g_dict in ablation_summary["splits"][split].items():
            ref_group = ref_summary["splits"][split].get(gname)
            if not ref_group:
                continue
            for vname, sname in variant_to_strat.items():
                for m in metrics:
                    diff = abs(float(g_dict[vname][m]) - float(ref_group[sname][m]))
                    max_diff = max(max_diff, diff)
                    checked += 1
                    if diff > 1e-6:
                        raise AssertionError(f"Stage 04 parity mismatch at {split}/{gname}/{vname}/{m}: diff={diff}")
    return {"passed": True, "checked_fields": checked, "max_abs_diff": round(max_diff, 10)}


def _split_group_defs() -> dict[str, list[tuple[str, Any]]]:
    return {
        "test": [
            ("clean", lambda r: r["condition_label"] == "clean"),
            ("synced_noisy", lambda r: r["is_synced"] and r["audio_cond"] != "clean"),
            ("synced_all", lambda r: r["is_synced"]),
            ("all_offsets", lambda r: r["audio_cond"] == "clean" and str(r["video_cond"]).startswith("offset_")),
            ("occlude_A", lambda r: r["condition_label"] == "occlude_A"),
            ("snr_5db+offset_pos0.5s", lambda r: r["condition_label"] == "snr_5db+offset_pos0.5s"),
            ("snr_5db+occlude_A", lambda r: r["condition_label"] == "snr_5db+occlude_A"),
            ("video_perturbed_and_combo", lambda r: r["video_cond"] != "clean"),
            ("all_conditions", lambda r: True),
        ],
        "ext_emotiontalk": [
            ("clean", lambda r: r["condition_label"] == "clean"),
            ("synced_noisy", lambda r: r["is_synced"] and r["audio_cond"] != "clean"),
            ("snr_0db", lambda r: r["condition_label"] == "snr_0db"),
            ("all_offsets", lambda r: r["audio_cond"] == "clean" and str(r["video_cond"]).startswith("offset_")),
            ("occlude_A", lambda r: r["condition_label"] == "occlude_A"),
            ("combo_stress", lambda r: r["audio_cond"] != "clean" and r["video_cond"] != "clean"),
            ("offsets_and_combo", lambda r: (str(r["video_cond"]).startswith("offset_")) or (r["audio_cond"] != "clean" and r["video_cond"] != "clean")),
            ("video_perturbed_and_combo", lambda r: r["video_cond"] != "clean"),
            ("all_conditions", lambda r: True),
        ],
        "dev": [
            ("synced_noisy", lambda r: r["is_synced"] and r["audio_cond"] != "clean"),
            ("video_perturbed_and_combo", lambda r: r["video_cond"] != "clean"),
            ("all_conditions", lambda r: True),
        ],
    }


def run_part_a_ablation(bundles: list[dict[str, Any]], base_cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg_no_unc = copy.deepcopy(base_cfg)
    cfg_no_unc["dynamic"]["u_base"] = 1.0
    cfg_no_unc["dynamic"]["boundary_alpha"] = 0.0

    variant_specs = [
        ("pure_audio", "pure_audio", base_cfg, True, True),
        ("fixed_fusion", "fixed_fusion", base_cfg, True, True),
        ("dynamic_full_v1", "dynamic_fusion", base_cfg, True, True),
        ("ablation_no_sync", "dynamic_fusion", base_cfg, False, True),
        ("ablation_no_vis", "dynamic_fusion", base_cfg, True, False),
        ("ablation_no_audio_unc", "dynamic_fusion", cfg_no_unc, True, True),
    ]

    all_rows: list[dict[str, Any]] = []
    # Keep unit-level outputs for occluded-interval-only diagnostic
    occ_records: dict[str, list[dict[str, Any]]] = {v: [] for v, *_ in variant_specs}

    for b in bundles:
        is_occ = b["video_cond"] == "occlude_A"
        gt_map = _unit_gt_map(b["ref"], b["transcript_units"]) if is_occ else {}
        orig_vis_map: dict[str, float] = {}

        per_var_out: dict[str, dict[str, Any]] = {}
        for vname, strat, cfg, use_sync, use_vis in variant_specs:
            row, out = _eval_bundle_variant(
                b,
                variant=vname,
                strategy=strat,
                cfg=cfg,
                use_sync_gate=use_sync,
                use_vis_gate=use_vis,
            )
            all_rows.append(row)
            per_var_out[vname] = out
            if is_occ and vname == "dynamic_full_v1":
                for p in out["predictions"]:
                    orig_vis_map[p["unit_id"]] = float(p["factors"]["vis_A"])

        if is_occ:
            for vname, *_ in variant_specs:
                for p in per_var_out[vname]["predictions"]:
                    uid = p["unit_id"]
                    if uid not in gt_map:
                        continue
                    if orig_vis_map.get(uid, 1.0) >= 0.5:
                        continue
                    gt = gt_map[uid]["gt_speaker"]
                    nch = int(gt_map[uid]["n_chars"])
                    occ_records[vname].append(
                        {
                            "split": b["split"],
                            "clip_id": b["clip_id"],
                            "condition_label": b["condition_label"],
                            "unit_id": uid,
                            "gt_speaker": gt,
                            "pred": p["display_id"],
                            "n_chars": nch,
                            "correct_unit": int(p["display_id"] == gt),
                            "correct_chars": nch if p["display_id"] == gt else 0,
                            "visual_weight": float(p["visual_weight"]),
                            "fallback_reason": p["fallback_reason"] or "active",
                        }
                    )

    # Aggregate split groups
    summary: dict[str, Any] = {"splits": {}, "occluded_interval_diagnostic": {}}
    table_rows: list[dict[str, Any]] = []
    for sp_name, groups in _split_group_defs().items():
        sp_rows = [r for r in all_rows if r["split"] == sp_name]
        sp_dict: dict[str, Any] = {}
        for gname, pred_fn in groups:
            g_dict: dict[str, Any] = {}
            for vname in ABLATION_VARIANTS:
                sub = [r for r in sp_rows if r["variant"] == vname and pred_fn(r)]
                g_dict[vname] = _aggregate_rows(sub)
            pa_cp = g_dict["pure_audio"]["micro_cpcer"]
            pa_ca = g_dict["pure_audio"]["micro_char_acc"]
            for vname in ABLATION_VARIANTS:
                agg = g_dict[vname]
                agg["delta_cpcer_vs_pure"] = round(agg["micro_cpcer"] - pa_cp, 6)
                agg["delta_char_acc_vs_pure"] = round(agg["micro_char_acc"] - pa_ca, 6)
                table_rows.append(
                    {
                        "split": sp_name,
                        "group": gname,
                        "variant": vname,
                        "n_pairs": agg["n_pairs"],
                        "micro_cer": agg["micro_cer"],
                        "micro_cpcer": agg["micro_cpcer"],
                        "delta_cpcer_vs_pure": agg["delta_cpcer_vs_pure"],
                        "micro_char_acc": agg["micro_char_acc"],
                        "delta_char_acc_vs_pure": agg["delta_char_acc_vs_pure"],
                        "micro_turn_acc": agg["micro_turn_acc"],
                        "mean_visual_weight": agg["mean_visual_weight"],
                    }
                )
            sp_dict[gname] = g_dict
        summary["splits"][sp_name] = sp_dict

    # Occluded-interval-only diagnostic (per split & combined test+ext_emotiontalk)
    def _agg_occ(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {}
        n_u = len(items)
        n_c = sum(x["n_chars"] for x in items)
        cor_u = sum(x["correct_unit"] for x in items)
        cor_c = sum(x["correct_chars"] for x in items)
        fb = Counter(x["fallback_reason"] for x in items)
        return {
            "units": n_u,
            "chars": n_c,
            "unit_acc": round(cor_u / n_u, 6),
            "char_acc": round(cor_c / n_c, 6) if n_c else 0.0,
            "mean_w_av": round(sum(x["visual_weight"] for x in items) / n_u, 4),
            "fallback_counts": dict(fb),
        }

    for scope_name, allowed_splits in (
        ("test", {"test"}),
        ("ext_emotiontalk", {"ext_emotiontalk"}),
        ("dev", {"dev"}),
        ("test_plus_emotiontalk", {"test", "ext_emotiontalk"}),
    ):
        summary["occluded_interval_diagnostic"][scope_name] = {
            vname: _agg_occ([x for x in occ_records[vname] if x["split"] in allowed_splits])
            for vname in ABLATION_VARIANTS
        }

    return summary, table_rows


def run_part_b_pareto(bundles: list[dict[str, Any]], base_cfg: dict[str, Any]) -> dict[str, Any]:
    # Precompute pure_audio reference rows for deltas
    pure_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for b in bundles:
        row, _ = _eval_bundle_variant(b, variant="pure_audio", strategy="pure_audio", cfg=base_cfg)
        pure_rows[(b["clip_id"], b["condition_label"])] = row

    families = [
        ("fixed_sweep", "fixed_fusion", None),
        ("dynamic_v1_u070", "dynamic_fusion", 0.70),
        ("dynamic_vis_sync_only", "dynamic_fusion", 1.00),
    ]

    sweep_points: list[dict[str, Any]] = []
    for fam_name, strat, u_base in families:
        for w in PARETO_WEIGHTS:
            cfg = copy.deepcopy(base_cfg)
            if strat == "fixed_fusion":
                cfg["fixed"]["w_fixed"] = float(w)
            else:
                cfg["dynamic"]["w_max"] = float(w)
                cfg["dynamic"]["u_base"] = float(u_base)
                cfg["dynamic"]["boundary_alpha"] = 0.0

            rows = []
            for b in bundles:
                row, _ = _eval_bundle_variant(b, variant=fam_name, strategy=strat, cfg=cfg)
                rows.append(row)

            def _cpcer_delta(pred_fn) -> float:
                sub = [r for r in rows if pred_fn(r)]
                pure_sub = [pure_rows[(r["clip_id"], r["condition_label"])] for r in sub]
                agg = _aggregate_rows(sub)
                agg_p = _aggregate_rows(pure_sub)
                return float(agg["micro_cpcer"] - agg_p["micro_cpcer"])

            test_sn_gain = -_cpcer_delta(lambda r: r["split"] == "test" and r["is_synced"] and r["audio_cond"] != "clean")
            et_sn_gain = -_cpcer_delta(lambda r: r["split"] == "ext_emotiontalk" and r["is_synced"] and r["audio_cond"] != "clean")
            comb_sn_gain = -_cpcer_delta(lambda r: r["split"] in {"test", "ext_emotiontalk"} and r["is_synced"] and r["audio_cond"] != "clean")
            dev_sn_gain = -_cpcer_delta(lambda r: r["split"] == "dev" and r["is_synced"] and r["audio_cond"] != "clean")

            reg_test_5db_05 = _cpcer_delta(lambda r: r["split"] == "test" and r["condition_label"] == "snr_5db+offset_pos0.5s")
            reg_test_offsets = _cpcer_delta(lambda r: r["split"] == "test" and r["audio_cond"] == "clean" and str(r["video_cond"]).startswith("offset_"))
            reg_et_offsets = _cpcer_delta(lambda r: r["split"] == "ext_emotiontalk" and r["audio_cond"] == "clean" and str(r["video_cond"]).startswith("offset_"))
            reg_et_combo = _cpcer_delta(lambda r: r["split"] == "ext_emotiontalk" and r["audio_cond"] != "clean" and r["video_cond"] != "clean")
            reg_et02_0db = _cpcer_delta(lambda r: r["clip_id"] == "et_real_02" and r["condition_label"] == "snr_0db")

            # Worst single (clip_id, condition) regression across all video-perturbed + native-desync conditions on test + ext_emotiontalk
            pert_rows = [
                r for r in rows
                if r["split"] in {"test", "ext_emotiontalk"}
                and (r["video_cond"] != "clean" or (r["clip_id"] == "et_real_02" and r["audio_cond"] != "clean"))
            ]
            worst_reg = 0.0
            worst_case = "none"
            for r in pert_rows:
                pr = pure_rows[(r["clip_id"], r["condition_label"])]
                d = float(r["cpcer"] - pr["cpcer"])
                if d > worst_reg:
                    worst_reg = d
                    worst_case = f"{r['clip_id']}:{r['condition_label']}"

            max_group_reg = max(0.0, reg_test_5db_05, reg_test_offsets, reg_et_offsets, reg_et_combo, reg_et02_0db)

            sweep_points.append(
                {
                    "family": fam_name,
                    "strategy": strat,
                    "u_base": u_base,
                    "w": float(w),
                    "is_frozen_v1": (
                        (fam_name == "fixed_sweep" and abs(w - 0.55) < 1e-9)
                        or (fam_name == "dynamic_v1_u070" and abs(w - 0.70) < 1e-9)
                    ),
                    "test_synced_noisy_gain_pp": round(test_sn_gain * 100.0, 4),
                    "et_synced_noisy_gain_pp": round(et_sn_gain * 100.0, 4),
                    "combined_synced_noisy_gain_pp": round(comb_sn_gain * 100.0, 4),
                    "dev_synced_noisy_gain_pp": round(dev_sn_gain * 100.0, 4),
                    "reg_test_5db_offset_pos05_pp": round(reg_test_5db_05 * 100.0, 4),
                    "reg_test_all_offsets_pp": round(reg_test_offsets * 100.0, 4),
                    "reg_et_all_offsets_pp": round(reg_et_offsets * 100.0, 4),
                    "reg_et_combo_stress_pp": round(reg_et_combo * 100.0, 4),
                    "reg_et02_snr0db_native_desync_pp": round(reg_et02_0db * 100.0, 4),
                    "max_group_reg_pp": round(max_group_reg * 100.0, 4),
                    "max_single_cond_reg_pp": round(worst_reg * 100.0, 4),
                    "worst_single_cond": worst_case,
                }
            )
    return {"weights": list(PARETO_WEIGHTS), "points": sweep_points}


def _plot_ablation_and_pareto(ablation_summary: dict[str, Any], pareto_data: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=180)

    # Panel (a): Component ablation grouped bars
    ax = axes[0]
    groups = [
        ("test", "synced_noisy", "Test\n带噪同步"),
        ("test", "snr_5db+offset_pos0.5s", "Test\n5dB+0.5s"),
        ("ext_emotiontalk", "synced_noisy", "EmotionTalk\n带噪同步"),
        ("ext_emotiontalk", "offsets_and_combo", "EmotionTalk\n偏移+组合"),
    ]
    variants = [
        ("pure_audio", "纯音频基线", "#4c566a"),
        ("fixed_fusion", "固定融合 (0.55)", "#d95f02"),
        ("dynamic_full_v1", "动态融合 v1 (完整)", "#1b9e77"),
        ("ablation_no_sync", "消融：去同步门控", "#e7298a"),
        ("ablation_no_vis", "消融：去可见度门控", "#a6761d"),
        ("ablation_no_audio_unc", "消融：去音频不确定性", "#386cb0"),
    ]
    x = np.arange(len(groups))
    bw = 0.13
    max_y = 0.0
    for idx, (vkey, vlbl, col) in enumerate(variants):
        vals = [ablation_summary["splits"][sp][gp][vkey]["micro_cpcer"] * 100.0 for sp, gp, _ in groups]
        max_y = max(max_y, max(vals))
        bars = ax.bar(x + (idx - 2.5) * bw, vals, width=bw, color=col, alpha=0.90, label=vlbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in groups], fontsize=9)
    ax.set_ylim(0.0, max_y * 1.25)
    ax.set_ylabel("micro cpCER (%) ↓")
    ax.set_title("(a) 动态融合组件消融实验 (Test 与 EmotionTalk)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.92)

    # Panel (b): Safety-Gain Pareto frontier
    ax2 = axes[1]
    fam_meta = [
        ("fixed_sweep", "固定权重融合 (w_fixed 扫描)", "#d95f02", "s", "--"),
        ("dynamic_v1_u070", "动态融合 v1 (u_base=0.70, w_max 扫描)", "#1b9e77", "^", "-"),
        ("dynamic_vis_sync_only", "动态无音频折扣 (u_base=1.0, w_max 扫描)", "#386cb0", "o", "-."),
    ]
    pts = pareto_data["points"]

    def _draw_pareto_curves(target_ax, annotate_zoom: bool) -> None:
        for fam_key, fam_lbl, col, mk, ls in fam_meta:
            sub = sorted([p for p in pts if p["family"] == fam_key], key=lambda p: p["w"])
            xs = [p["max_single_cond_reg_pp"] for p in sub]
            ys = [p["combined_synced_noisy_gain_pp"] for p in sub]
            target_ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=5.8, label=fam_lbl)
            for p in sub:
                if p["is_frozen_v1"]:
                    target_ax.scatter(
                        [p["max_single_cond_reg_pp"]],
                        [p["combined_synced_noisy_gain_pp"]],
                        s=135,
                        facecolors="none",
                        edgecolors="#111827",
                        linewidths=1.8,
                        zorder=5,
                    )
            if annotate_zoom:
                # Specific non-overlapping annotations inside zoomed inset
                ann_offsets = {
                    ("fixed_sweep", 0.55): (0.42, -0.18, "固定 w=0.55"),
                    ("fixed_sweep", 0.60): (0.42, -0.42, "固定 w=0.60"),
                    ("dynamic_v1_u070", 0.70): (0.55, -0.48, "冻结 v1 (w=0.70)"),
                    ("dynamic_v1_u070", 0.80): (-1.65, 0.28, "v1 w=0.80"),
                    ("dynamic_v1_u070", 0.90): (-1.45, 0.25, "v1 w=0.90"),
                    ("dynamic_vis_sync_only", 0.55): (0.35, -0.15, "无折扣 w=0.55"),
                    ("dynamic_vis_sync_only", 0.60): (-1.65, 0.30, "无折扣 w=0.60"),
                }
                for p in sub:
                    key = (fam_key, round(p["w"], 2))
                    if key in ann_offsets:
                        dx, dy, txt = ann_offsets[key]
                        target_ax.annotate(
                            txt,
                            (p["max_single_cond_reg_pp"], p["combined_synced_noisy_gain_pp"]),
                            xytext=(p["max_single_cond_reg_pp"] + dx, p["combined_synced_noisy_gain_pp"] + dy),
                            fontsize=6.9,
                            color=col,
                            fontweight="bold" if p["is_frozen_v1"] else "normal",
                            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7, "alpha": 0.75},
                        )

    _draw_pareto_curves(ax2, annotate_zoom=False)
    # Annotate high-regression fixed_sweep points on main axis
    for p in pts:
        if p["family"] == "fixed_sweep" and p["w"] in (0.70, 0.80, 0.90):
            dx = -3.8 if p["w"] == 0.90 else (-6.0 if p["w"] == 0.80 else 0.8)
            dy = -0.34 if p["w"] == 0.90 else (-0.42 if p["w"] == 0.80 else -0.32)
            ax2.annotate(
                f"固定 w={p['w']:.2f}\n({p['max_single_cond_reg_pp']:.1f}pp)",
                (p["max_single_cond_reg_pp"], p["combined_synced_noisy_gain_pp"]),
                xytext=(p["max_single_cond_reg_pp"] + dx, p["combined_synced_noisy_gain_pp"] + dy),
                fontsize=7.1,
                color="#d95f02",
                arrowprops={"arrowstyle": "-", "color": "#d95f02", "lw": 0.7},
            )

    ax2.axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    ax2.axvline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    ax2.set_xlim(-2.0, 53.5)
    ax2.set_ylim(-0.25, 4.45)
    ax2.set_xlabel("最坏受扰/原生失同步退化 ΔcpCER (百分点，越靠左越安全) →")
    ax2.set_ylabel("同步带噪纠偏收益 −ΔcpCER (百分点，越高越好) ↑")
    ax2.set_title("(b) Safety–Gain 帕累托权衡曲线（Test + EmotionTalk 联合诊断）", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.6, loc="upper right", framealpha=0.94)

    # Zoomed inset on safe low-regression region [0, 7.2 pp]
    axins = ax2.inset_axes([0.23, 0.08, 0.53, 0.56])
    _draw_pareto_curves(axins, annotate_zoom=True)
    axins.axhline(0.0, color="#6b7280", linestyle=":", linewidth=0.8)
    axins.axvline(0.0, color="#6b7280", linestyle=":", linewidth=0.8)
    axins.set_xlim(-0.4, 7.3)
    axins.set_ylim(-0.22, 3.95)
    axins.tick_params(labelsize=7.0)
    axins.grid(alpha=0.25)
    axins.set_title("安全前沿局部放大 (0–7 pp)", fontsize=7.8, pad=3)
    ax2.indicate_inset_zoom(axins, edgecolor="#64748b", alpha=0.6)

    fig.suptitle("Stage 04 补充消融 P0：动态门控消融与保守性机制诊断（事后分析）", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fusion_v1.yaml"))
    parser.add_argument("--stage04-summary", type=Path, default=Path("outputs/stage04_exp/stage04_summary_tables.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/stage04_ablation"))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        ablation_summary = load_json(args.out_dir / "ablation_summary.json")
        pareto_data = load_json(args.out_dir / "pareto_sweep.json")
        _plot_ablation_and_pareto(ablation_summary, pareto_data, args.out_dir / "fig5_ablation_and_pareto.png")
        print(f"Re-plotted {args.out_dir / 'fig5_ablation_and_pareto.png'}")
        return

    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if base_cfg.get("frozen_on_split") != "dev":
        raise AssertionError(f"Expected frozen_on_split=='dev' in {args.config}")

    bundles = _load_all_cached_bundles(base_cfg)
    ablation_summary, table_rows = run_part_a_ablation(bundles, base_cfg)
    parity = _verify_parity_with_stage04(ablation_summary, args.stage04_summary)
    ablation_summary["parity_vs_stage04_exp"] = parity

    pareto_data = run_part_b_pareto(bundles, base_cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_json(ablation_summary, args.out_dir / "ablation_summary.json")
    save_json(pareto_data, args.out_dir / "pareto_sweep.json")

    with (args.out_dir / "ablation_table.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(table_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_rows)

    with (args.out_dir / "pareto_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(pareto_data["points"][0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pareto_data["points"])

    _plot_ablation_and_pareto(ablation_summary, pareto_data, args.out_dir / "fig5_ablation_and_pareto.png")
    print(f"Parity vs stage04_exp: {parity}")
    print(f"Saved P0 ablation and Pareto artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
