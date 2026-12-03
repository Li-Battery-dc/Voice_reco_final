"""Dev-only hyperparameter search for sync, fixed fusion, and dynamic fusion; freeze configs/fusion_v1.yaml."""

from __future__ import annotations

import csv
import datetime as dt
import itertools
import time
from pathlib import Path
from typing import Any

import yaml

from voice_final.eval_metrics import evaluate_predictions
from voice_final.fusion import (
    DEFAULT_FUSION_CONFIG,
    build_calibration_identity_mapping,
    calibrate_face_asd_scores,
    run_attribution_strategy,
)
from voice_final.schema import load_json, save_json
from voice_final.visual_sync import compute_av_sync_profile

DEV_CLIPS = ["dev_01", "dev_02"]
DEV_PATHS = {
    "dev_01": Path("data/benchmark_v1/dev/dev_01"),
    "dev_02": Path("data/benchmark_v1/dev/dev_02"),
    "demo_et_01": Path("data/benchmark_v1/demo_real/demo_et_01"),
}

SYNCED_PAIRS = [
    ("clean", "clean"),
    ("snr_10db", "clean"),
    ("snr_5db", "clean"),
    ("snr_0db", "clean"),
]

PERTURBED_PAIRS = [
    ("clean", "offset_neg1.0s"),
    ("clean", "offset_neg0.5s"),
    ("clean", "offset_neg0.3s"),
    ("clean", "offset_pos0.3s"),
    ("clean", "offset_pos0.5s"),
    ("clean", "offset_pos1.0s"),
    ("clean", "occlude_A"),
    ("snr_5db", "offset_pos0.5s"),
    ("snr_5db", "occlude_A"),
]

ALL_DEV_PAIRS = SYNCED_PAIRS + PERTURBED_PAIRS


def _cond_label(acond: str, vcond: str) -> str:
    return acond if vcond == "clean" else (vcond if acond == "clean" else f"{acond}+{vcond}")


def load_clip_bundle(clip_id: str, pairs: list[tuple[str, str]], cache_dir: Path) -> dict[str, Any]:
    clip_dir = DEV_PATHS[clip_id]
    ref = load_json(clip_dir / "reference.json")
    manifest = load_json(clip_dir / "perturbations_manifest.json")
    offset_map = {vv["condition_id"]: float(vv["actual_offset_s"]) for vv in manifest.get("video_variants", []) if "actual_offset_s" in vv}

    calib_end_s = float(ref["calib_end_s"])
    calib_turns = [t for t in ref["turns"] if t.get("is_calibration", False)]
    cdir = cache_dir / clip_id

    audio_cache: dict[str, Any] = {}
    visual_cache: dict[str, Any] = {}
    tracks_cache: dict[str, Any] = {}
    items: list[dict[str, Any]] = []

    for acond, vcond in pairs:
        if acond not in audio_cache:
            audio_cache[acond] = load_json(cdir / f"audio_{acond}.json")
        if vcond not in visual_cache:
            visual_cache[vcond] = load_json(cdir / f"video_{vcond}_visual.json")
            tracks_cache[vcond] = load_json(cdir / f"video_{vcond}_tracks.json")

        av = load_json(cdir / f"av_{acond}__{vcond}.json")
        aud = audio_cache[acond]
        vis = visual_cache[vcond]
        trk = tracks_cache[vcond]

        frame_w = int(trk.get("frame_width", 1280) or 1280)
        mapping = build_calibration_identity_mapping(
            aud["diarization_tracks"],
            calib_end_s=calib_end_s,
            calibration_turns=calib_turns,
            tracks_summary=av.get("tracks_summary"),
            face_asd_frames=av.get("face_asd_frames"),
            frame_width=frame_w,
        )
        cal_asd = calibrate_face_asd_scores(av["face_asd_frames"], mapping)

        items.append(
            {
                "clip_id": clip_id,
                "audio_cond": acond,
                "video_cond": vcond,
                "condition_label": _cond_label(acond, vcond),
                "expected_offset_s": offset_map.get(vcond, 0.0),
                "reference": ref,
                "transcript_units": aud["transcript_units"],
                "diarization_tracks": aud["diarization_tracks"],
                "audio_env": aud["audio_env"],
                "visual_activity": vis,
                "identity_mapping": mapping,
                "face_asd_frames": av["face_asd_frames"],
                "calibrated_asd": cal_asd,
            }
        )
    return {"clip_id": clip_id, "reference": ref, "items": items}


def search_sync_params(dev_items: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Phase A: Verify and select clean physically-grounded A/V sync parameters on dev only."""
    grid = list(
        itertools.product(
            [12.0, 16.0],                             # window_s
            [(0.25, 3.5), (0.30, 4.0), (0.35, 4.0)],  # mod_band_hz
            [1.00],                                   # alpha_sync (strictly audio-independent visual ROI)
            [0.12, 0.16],                             # lag_tol_s
            [0.14, 0.18],                             # lag_sigma_s
            [0.04, 0.06],                             # corr_min
            [0.14, 0.18],                             # corr_full
        )
    )
    candidates: list[dict[str, Any]] = []
    for win_s, mod_band, alpha_sync, lag_tol, lag_sig, c_min, c_full in grid:
        synced_confs: list[float] = []
        offset_confs: list[float] = []
        clean_lag_ok = True
        sign_ok = True

        for it in dev_items:
            if not (it["video_cond"] == "clean" or abs(float(it["expected_offset_s"])) >= 0.45):
                continue
            prof = compute_av_sync_profile(
                it["audio_env"],
                it["visual_activity"],
                None,
                window_s=win_s,
                hop_s=1.0,
                lag_tol_s=lag_tol,
                lag_sigma_s=lag_sig,
                corr_min=c_min,
                corr_full=c_full,
                alpha_sync=alpha_sync,
                mod_band_hz=mod_band,
            )
            cs = prof["clip_summary"]
            ws = prof["windows"]
            win_mean = sum(float(w["sync_confidence"]) for w in ws) / max(1, len(ws))
            best_lag = float(cs["best_lag_s"])

            if it["video_cond"] == "clean":
                synced_confs.append(win_mean)
                if it["audio_cond"] == "clean" and abs(best_lag) > 0.16:
                    clean_lag_ok = False
            elif it["video_cond"].startswith("offset_"):
                offset_confs.append(win_mean)
                if best_lag * float(it["expected_offset_s"]) <= 0.0:
                    sign_ok = False

        mean_sync = sum(synced_confs) / len(synced_confs)
        mean_off = sum(offset_confs) / len(offset_confs)
        sep = mean_sync - mean_off
        candidates.append(
            {
                "window_s": win_s,
                "hop_s": 1.0,
                "max_lag_s": 1.4,
                "lag_tol_s": lag_tol,
                "lag_sigma_s": lag_sig,
                "corr_min": c_min,
                "corr_full": c_full,
                "alpha_sync": alpha_sync,
                "mod_band_hz": [float(mod_band[0]), float(mod_band[1])],
                "min_active_ratio": 0.15,
                "min_valid_ratio": 0.30,
                "synced_lag_ok": clean_lag_ok,
                "offset_sign_ok": sign_ok,
                "mean_win_sync_synced": round(mean_sync, 4),
                "mean_win_sync_offset": round(mean_off, 4),
                "separation": round(sep, 4),
            }
        )

    valid = [c for c in candidates if c["synced_lag_ok"] and c["offset_sign_ok"]]
    pool = valid if valid else [c for c in candidates if c["offset_sign_ok"]] or candidates
    best = max(pool, key=lambda c: (c["separation"], c["mean_win_sync_synced"]))

    best_sync_cfg = {
        k: best[k]
        for k in [
            "window_s",
            "hop_s",
            "max_lag_s",
            "lag_tol_s",
            "lag_sigma_s",
            "corr_min",
            "corr_full",
            "alpha_sync",
            "mod_band_hz",
            "min_active_ratio",
            "min_valid_ratio",
        ]
    }
    return best_sync_cfg, sorted(candidates, key=lambda c: (-int(c["synced_lag_ok"] and c["offset_sign_ok"]), -c["separation"]))[:10]


def _eval_strategy_on_items(
    items: list[dict[str, Any]],
    strategy: str,
    cfg: dict[str, Any],
    sync_profiles: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for it in items:
        key = (it["clip_id"], it["condition_label"])
        out = run_attribution_strategy(
            it["transcript_units"],
            it["diarization_tracks"],
            it["identity_mapping"],
            strategy=strategy,
            config=cfg,
            face_asd_frames=it["face_asd_frames"],
            calibrated_asd=it["calibrated_asd"],
            visual_activity=it["visual_activity"],
            sync_profile=sync_profiles.get(key),
        )
        ev = evaluate_predictions(it["reference"], out["predictions"])
        sa = ev["subtitle_attribution"]
        rows.append(
            {
                "clip_id": it["clip_id"],
                "audio_cond": it["audio_cond"],
                "video_cond": it["video_cond"],
                "condition_label": it["condition_label"],
                "is_synced": it["video_cond"] == "clean",
                "strategy": strategy,
                "cer": ev["cer"]["cer"],
                "cpcer": ev["cpcer"]["cpcer"],
                "cpcer_errors": ev["cpcer"]["min_errors"],
                "cpcer_ref_chars": ev["cpcer"]["total_ref_chars"],
                "unit_attribution_acc": sa["unit_attribution_acc"],
                "char_attribution_acc": sa["char_attribution_acc"],
                "unit_coverage": sa["unit_coverage"],
                "char_coverage": sa["char_coverage"],
                "turn_attribution_acc": sa["turn_attribution_acc"],
                "mean_visual_weight": out["summary"]["mean_visual_weight"],
                "unk_count": out["summary"]["unk_count"],
                "predictions": out["predictions"],
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = Path("outputs/stage03_cache")
    out_dir = Path("outputs/stage03_dev")
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_items: list[dict[str, Any]] = []
    for cid in DEV_CLIPS:
        dev_items.extend(load_clip_bundle(cid, ALL_DEV_PAIRS, cache_dir)["items"])

    # Phase A: Independent visual sync parameter selection on dev
    sync_cfg, sync_top = search_sync_params(dev_items)
    sync_profiles: dict[tuple[str, str], dict[str, Any]] = {}
    sync_report_rows: list[dict[str, Any]] = []
    for it in dev_items:
        prof = compute_av_sync_profile(
            it["audio_env"],
            it["visual_activity"],
            it["diarization_tracks"],
            **sync_cfg,
        )
        sync_profiles[(it["clip_id"], it["condition_label"])] = prof
        cs = prof["clip_summary"]
        sync_report_rows.append(
            {
                "clip_id": it["clip_id"],
                "condition": it["condition_label"],
                "expected_offset_s": it["expected_offset_s"],
                "best_lag_s": cs["best_lag_s"],
                "zero_lag_corr": cs["zero_lag_corr"],
                "peak_corr": cs["peak_corr"],
                "sync_confidence": cs["sync_confidence"],
            }
        )
        print(
            f"[Phase A sync] {it['clip_id']} {it['condition_label']:22s} "
            f"exp={it['expected_offset_s']:+5.2f}s lag={cs['best_lag_s']:+5.2f}s "
            f"r0={cs['zero_lag_corr']:+.3f} rp={cs['peak_corr']:+.3f} conf={cs['sync_confidence']:.3f}",
            flush=True,
        )

    # Pure audio baseline on all dev conditions
    base_cfg = {**DEFAULT_FUSION_CONFIG, "sync": sync_cfg}
    pure_rows = _eval_strategy_on_items(dev_items, "pure_audio", base_cfg, sync_profiles)
    pure_synced = [r for r in pure_rows if r["is_synced"]]
    pure_pert = [r for r in pure_rows if not r["is_synced"]]
    pure_pert_char_acc = sum(r["char_attribution_acc"] for r in pure_pert) / len(pure_pert)
    print(
        f"[Baseline pure_audio] synced_char_acc={sum(r['char_attribution_acc'] for r in pure_synced)/len(pure_synced):.4f} "
        f"pert_char_acc={pure_pert_char_acc:.4f} "
        f"mean_cpcer={sum(r['cpcer'] for r in pure_rows)/len(pure_rows):.4f}",
        flush=True,
    )

    # Phase B: Fixed fusion search ONLY on synced conditions (clean, 10dB, 5dB, 0dB)
    synced_items = [it for it in dev_items if it["video_cond"] == "clean"]
    fixed_grid = list(
        itertools.product(
            ["relative_softmax", "calibrated_sigmoid"],
            [1.2, 2.0, 3.0, 4.5],
            [0.25, 0.35, 0.45, 0.55, 0.65],
        )
    )
    fixed_trials: list[dict[str, Any]] = []
    for av_mode, av_temp, w_fixed in fixed_grid:
        cfg_b = {
            "audio": dict(DEFAULT_FUSION_CONFIG["audio"]),
            "av": {"mode": av_mode, "temp": av_temp, "unit_pad_s": 0.02},
            "fixed": {"w_fixed": w_fixed},
            "dynamic": dict(DEFAULT_FUSION_CONFIG["dynamic"]),
            "sync": sync_cfg,
        }
        rows_b = _eval_strategy_on_items(synced_items, "fixed_fusion", cfg_b, sync_profiles)
        mean_acc = sum(r["char_attribution_acc"] for r in rows_b) / len(rows_b)
        mean_cpcer = sum(r["cpcer"] for r in rows_b) / len(rows_b)
        fixed_trials.append(
            {
                "av_mode": av_mode,
                "av_temp": av_temp,
                "w_fixed": w_fixed,
                "mean_synced_char_acc": round(mean_acc, 6),
                "mean_synced_cpcer": round(mean_cpcer, 6),
            }
        )

    best_fixed = max(fixed_trials, key=lambda x: (x["mean_synced_char_acc"], -x["mean_synced_cpcer"]))
    print(f"[Phase B best fixed_fusion] {best_fixed}", flush=True)

    # Phase C: Dynamic fusion search across ALL 13 dev conditions with fixed (av_mode, av_temp) from Phase B
    dyn_grid = list(
        itertools.product(
            [0.55, 0.70, 0.85, 0.95],        # w_max
            [0.0, 0.25, 0.50, 0.70],         # u_base
            [0.4, 0.8],                      # boundary_tau_s
            [0.0, 0.5, 0.8],                 # boundary_alpha
        )
    )
    dyn_trials: list[dict[str, Any]] = []
    for w_max, u_base, b_tau, b_alpha in dyn_grid:
        cfg_c = {
            "audio": dict(DEFAULT_FUSION_CONFIG["audio"]),
            "av": {"mode": best_fixed["av_mode"], "temp": best_fixed["av_temp"], "unit_pad_s": 0.02},
            "fixed": {"w_fixed": best_fixed["w_fixed"]},
            "dynamic": {
                "w_max": w_max,
                "u_base": u_base,
                "boundary_tau_s": b_tau,
                "boundary_alpha": b_alpha,
            },
            "sync": sync_cfg,
        }
        rows_c = _eval_strategy_on_items(dev_items, "dynamic_fusion", cfg_c, sync_profiles)
        sync_rows = [r for r in rows_c if r["is_synced"]]
        pert_rows = [r for r in rows_c if not r["is_synced"]]
        m_sync = sum(r["char_attribution_acc"] for r in sync_rows) / len(sync_rows)
        m_pert = sum(r["char_attribution_acc"] for r in pert_rows) / len(pert_rows)
        m_cpcer = sum(r["cpcer"] for r in rows_c) / len(rows_c)
        noisy_rows = [r for r in sync_rows if r["audio_cond"] in ("snr_5db", "snr_0db")]
        m_noisy = sum(r["char_attribution_acc"] for r in noisy_rows) / len(noisy_rows)
        penalty = 2.0 * max(0.0, pure_pert_char_acc - m_pert)
        objective = 0.5 * (m_sync + m_pert) - penalty
        dyn_trials.append(
            {
                "w_max": w_max,
                "u_base": u_base,
                "boundary_tau_s": b_tau,
                "boundary_alpha": b_alpha,
                "mean_synced_char_acc": round(m_sync, 6),
                "mean_noisy_synced_char_acc": round(m_noisy, 6),
                "mean_perturbed_char_acc": round(m_pert, 6),
                "mean_all_cpcer": round(m_cpcer, 6),
                "objective": round(objective, 6),
            }
        )

    best_dyn = max(
        dyn_trials,
        key=lambda x: (x["objective"], x["mean_noisy_synced_char_acc"], -x["mean_all_cpcer"]),
    )
    print(f"[Phase C best dynamic_fusion] {best_dyn}", flush=True)

    # Build frozen YAML configuration
    frozen_cfg = {
        "schema_version": "0.1",
        "frozen_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
        "frozen_on_split": "dev",
        "dev_clips": DEV_CLIPS,
        "tuning_summary": {
            "phase_a_sync_best": sync_cfg,
            "phase_b_fixed_best": best_fixed,
            "phase_c_dynamic_best": best_dyn,
            "pure_audio_dev_baseline": {
                "mean_synced_char_acc": round(sum(r["char_attribution_acc"] for r in pure_synced) / len(pure_synced), 6),
                "mean_perturbed_char_acc": round(pure_pert_char_acc, 6),
            },
        },
        "audio": dict(DEFAULT_FUSION_CONFIG["audio"]),
        "av": {
            "mode": best_fixed["av_mode"],
            "temp": float(best_fixed["av_temp"]),
            "unit_pad_s": 0.02,
        },
        "fixed": {
            "w_fixed": float(best_fixed["w_fixed"]),
        },
        "dynamic": {
            "w_max": float(best_dyn["w_max"]),
            "u_base": float(best_dyn["u_base"]),
            "boundary_tau_s": float(best_dyn["boundary_tau_s"]),
            "boundary_alpha": float(best_dyn["boundary_alpha"]),
        },
        "sync": sync_cfg,
    }
    cfg_path = Path("configs/fusion_v1.yaml")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(frozen_cfg, f, allow_unicode=True, sort_keys=False)

    # Full comparison across all 3 strategies on all 13 dev conditions with frozen params
    final_rows: list[dict[str, Any]] = []
    for strat in ("pure_audio", "fixed_fusion", "dynamic_fusion"):
        s_rows = _eval_strategy_on_items(dev_items, strat, frozen_cfg, sync_profiles)
        for r in s_rows:
            r_clean = {k: v for k, v in r.items() if k != "predictions"}
            final_rows.append(r_clean)

    csv_path = out_dir / "dev_condition_table.csv"
    fieldnames = [
        "clip_id", "condition_label", "audio_cond", "video_cond", "is_synced", "strategy",
        "cer", "cpcer", "cpcer_errors", "cpcer_ref_chars",
        "unit_attribution_acc", "char_attribution_acc", "unit_coverage", "char_coverage",
        "turn_attribution_acc", "mean_visual_weight", "unk_count",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in final_rows:
            writer.writerow({k: row[k] for k in fieldnames})

    # Diagnostic check on demo_et_01 (strictly excluded from tuning)
    demo_pairs = [("clean", "clean"), ("snr_5db", "clean"), ("clean", "offset_pos0.5s"), ("clean", "occlude_A")]
    demo_items = load_clip_bundle("demo_et_01", demo_pairs, cache_dir)["items"]
    demo_sync_profiles = {
        (it["clip_id"], it["condition_label"]): compute_av_sync_profile(
            it["audio_env"], it["visual_activity"], it["diarization_tracks"], **sync_cfg
        )
        for it in demo_items
    }
    demo_rows: list[dict[str, Any]] = []
    for strat in ("pure_audio", "fixed_fusion", "dynamic_fusion"):
        for r in _eval_strategy_on_items(demo_items, strat, frozen_cfg, demo_sync_profiles):
            demo_rows.append({k: v for k, v in r.items() if k != "predictions"})

    save_json(
        {
            "excluded_from_tuning": True,
            "clip_id": "demo_et_01",
            "sync_diagnostics": [
                {
                    "condition": it["condition_label"],
                    **demo_sync_profiles[(it["clip_id"], it["condition_label"])]["clip_summary"],
                }
                for it in demo_items
            ],
            "strategy_rows": demo_rows,
        },
        out_dir / "demo_et_01_diagnostic.json",
    )

    save_json(
        {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "sync_top_candidates": sync_top,
            "sync_per_dev_condition": sync_report_rows,
            "fixed_trials": sorted(fixed_trials, key=lambda x: -x["mean_synced_char_acc"]),
            "dynamic_top10_trials": sorted(dyn_trials, key=lambda x: -x["objective"])[:10],
            "frozen_config": frozen_cfg,
            "dev_condition_rows": final_rows,
        },
        out_dir / "dev_tuning_results.json",
    )
    print(f"Froze {cfg_path} and wrote results under {out_dir}", flush=True)


if __name__ == "__main__":
    main()
