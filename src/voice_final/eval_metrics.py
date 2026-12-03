"""Evaluation metrics: Chinese text normalization, CER, permutation-invariant cpCER, and subtitle attribution."""

from __future__ import annotations

import unicodedata
from typing import Any

from voice_final.subtitles import interval_overlap


def normalize_zh_text(text: str) -> str:
    """Normalize Chinese/alphanumeric text by removing whitespace and all punctuation."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    out: list[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat.startswith("L") or cat.startswith("N"):
            if "A" <= ch <= "Z":
                out.append(ch.lower())
            else:
                out.append(ch)
    return "".join(out)


def char_edit_counts(ref_text: str, hyp_text: str) -> dict[str, Any]:
    """Exact Wagner-Fischer character edit distance with S/I/D breakdown."""
    r = normalize_zh_text(ref_text)
    h = normalize_zh_text(hyp_text)
    n = len(r)
    m = len(h)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ri = r[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost_sub = prev[j - 1] + (0 if ri == h[j - 1] else 1)
            cost_del = prev[j] + 1
            cost_ins = row[j - 1] + 1
            best = cost_sub
            if cost_del < best:
                best = cost_del
            if cost_ins < best:
                best = cost_ins
            row[j] = best

    sub = ins = dele = 0
    i, j = n, m
    while i > 0 or j > 0:
        cur = dp[i][j]
        if i > 0 and j > 0 and r[i - 1] == h[j - 1] and cur == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and cur == dp[i - 1][j - 1] + 1:
            sub += 1
            i -= 1
            j -= 1
        elif i > 0 and cur == dp[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    errors = sub + ins + dele
    if n == 0:
        cer = 0.0 if m == 0 else 1.0
    else:
        cer = errors / float(n)
    return {
        "ref_chars": n,
        "hyp_chars": m,
        "sub": sub,
        "ins": ins,
        "del": dele,
        "errors": errors,
        "cer": round(cer, 6),
    }


def select_eval_turns_and_predictions(
    reference: dict[str, Any],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select non-calibration turns and aligned predictions in the valid evaluation window."""
    calib_end_s = float(reference.get("calib_end_s", 0.0))
    eval_start_s = float(reference.get("eval_start_s", calib_end_s))
    duration_s = float(reference.get("duration_s", 1e9))
    valid_interval = reference.get("valid_common_interval", [eval_start_s, duration_s - 1.0])
    turns = list(reference.get("turns", []))

    eval_turns = [
        t
        for t in turns
        if not t.get("is_calibration", False)
        and float(t["start_s"]) >= eval_start_s - 1e-3
        and float(t["end_s"]) <= duration_s - 1.0 + 1e-3
    ]
    if not eval_turns:
        v0, v1 = float(valid_interval[0]), float(valid_interval[1])
        eval_turns = [
            t
            for t in turns
            if not t.get("is_calibration", False)
            and v0 - 1e-3 <= 0.5 * (float(t["start_s"]) + float(t["end_s"])) <= v1 + 1e-3
        ]

    single_turns = [t for t in eval_turns if not t.get("has_overlap", False)]
    overlap_turns = [t for t in eval_turns if t.get("has_overlap", False)]

    if eval_turns:
        t_min = min(float(t["start_s"]) for t in eval_turns)
        t_max = max(float(t["end_s"]) for t in eval_turns)
    else:
        t_min = float(valid_interval[0])
        t_max = float(valid_interval[1])

    eval_preds: list[dict[str, Any]] = []
    for p in predictions:
        mid = 0.5 * (float(p["start_s"]) + float(p["end_s"]))
        if mid >= calib_end_s - 1e-3 and (t_min - 0.2) <= mid <= (t_max + 0.2):
            eval_preds.append(p)
    eval_preds.sort(key=lambda x: (float(x["start_s"]), float(x["end_s"])))

    return {
        "eval_turns": eval_turns,
        "single_speaker_turns": single_turns,
        "overlap_turns": overlap_turns,
        "eval_predictions": eval_preds,
    }


def compute_cer(reference: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall character error rate over selected evaluation turns vs predictions."""
    sel = select_eval_turns_and_predictions(reference, predictions)
    eval_turns = sorted(sel["eval_turns"], key=lambda x: (float(x["start_s"]), float(x["end_s"])))
    eval_preds = sel["eval_predictions"]

    ref_concat = "".join(str(t.get("text", "")) for t in eval_turns)
    hyp_concat = "".join(str(p.get("text", "")) for p in eval_preds)
    counts = char_edit_counts(ref_concat, hyp_concat)
    return {
        **counts,
        "num_eval_turns": len(eval_turns),
        "num_eval_units": len(eval_preds),
    }


def compute_cpcer(reference: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute permutation-invariant concatenated minimum-permutation CER (including UNK penalty)."""
    sel = select_eval_turns_and_predictions(reference, predictions)
    eval_turns = sorted(sel["eval_turns"], key=lambda x: (float(x["start_s"]), float(x["end_s"])))
    eval_preds = sel["eval_predictions"]

    ref_by_spk = {
        "A": "".join(str(t.get("text", "")) for t in eval_turns if t.get("speaker_id") == "A"),
        "B": "".join(str(t.get("text", "")) for t in eval_turns if t.get("speaker_id") == "B"),
    }
    hyp_by_id = {
        "A": "".join(str(p.get("text", "")) for p in eval_preds if p.get("display_id") == "A"),
        "B": "".join(str(p.get("text", "")) for p in eval_preds if p.get("display_id") == "B"),
        "UNK": "".join(str(p.get("text", "")) for p in eval_preds if p.get("display_id") not in ("A", "B")),
    }
    unk_chars = len(normalize_zh_text(hyp_by_id["UNK"]))
    total_ref_chars = len(normalize_zh_text(ref_by_spk["A"])) + len(normalize_zh_text(ref_by_spk["B"]))

    perms = [
        {"name": "A->A,B->B", "map": {"A": "A", "B": "B"}},
        {"name": "A->B,B->A", "map": {"A": "B", "B": "A"}},
    ]

    best_res: dict[str, Any] | None = None
    for perm in perms:
        mp = perm["map"]
        c_a = char_edit_counts(ref_by_spk["A"], hyp_by_id[mp["A"]])
        c_b = char_edit_counts(ref_by_spk["B"], hyp_by_id[mp["B"]])
        tot_err = int(c_a["errors"]) + int(c_b["errors"]) + unk_chars
        cpcer = tot_err / float(total_ref_chars) if total_ref_chars > 0 else (0.0 if tot_err == 0 else 1.0)
        cand = {
            "cpcer": round(cpcer, 6),
            "min_errors": tot_err,
            "total_ref_chars": total_ref_chars,
            "best_perm": perm["name"],
            "unk_chars": unk_chars,
            "per_speaker": {"A": c_a, "B": c_b},
        }
        if best_res is None or cand["min_errors"] < best_res["min_errors"]:
            best_res = cand

    assert best_res is not None
    return best_res


def compute_subtitle_attribution(reference: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute fixed-identity (no permutation) subtitle attribution accuracy & coverage."""
    sel = select_eval_turns_and_predictions(reference, predictions)
    eval_turns = sel["eval_turns"]
    single_turns = sel["single_speaker_turns"]
    overlap_turns = sel["overlap_turns"]
    eval_preds = sel["eval_predictions"]

    correct_units = wrong_units = unk_units = total_units = 0
    correct_chars = wrong_chars = unk_chars = total_chars = 0

    for pred in eval_preds:
        u0, u1 = float(pred["start_s"]), float(pred["end_s"])
        dur = max(1e-6, u1 - u0)

        best_single: dict[str, Any] | None = None
        best_ov = 0.0
        for st in single_turns:
            ov = interval_overlap(u0, u1, float(st["start_s"]), float(st["end_s"]))
            if ov > best_ov:
                best_ov = ov
                best_single = st

        if best_single is None or best_ov < 0.5 * dur:
            continue

        gt_spk = str(best_single["speaker_id"])
        # Require strictly zero overlap with any other speaker's evaluation turn
        other_ov = sum(
            interval_overlap(u0, u1, float(t["start_s"]), float(t["end_s"]))
            for t in eval_turns
            if str(t["speaker_id"]) != gt_spk
        )
        if other_ov > 1e-6:
            continue

        n_ch = len(normalize_zh_text(str(pred.get("text", ""))))
        disp = str(pred.get("display_id", "UNK"))
        total_units += 1
        total_chars += n_ch
        if disp == gt_spk:
            correct_units += 1
            correct_chars += n_ch
        elif disp in ("A", "B"):
            wrong_units += 1
            wrong_chars += n_ch
        else:
            unk_units += 1
            unk_chars += n_ch

    covered_units = correct_units + wrong_units
    covered_chars = correct_chars + wrong_chars

    # Turn-level majority metric over single-speaker evaluation turns
    turn_correct = turn_covered = 0
    for st in single_turns:
        t0, t1 = float(st["start_s"]), float(st["end_s"])
        gt = str(st["speaker_id"])
        other = "B" if gt == "A" else "A"
        dur_by = {"A": 0.0, "B": 0.0, "UNK": 0.0}
        for pred in eval_preds:
            ov = interval_overlap(t0, t1, float(pred["start_s"]), float(pred["end_s"]))
            if ov > 0.0:
                d = str(pred.get("display_id", "UNK"))
                dur_by[d if d in ("A", "B") else "UNK"] += ov
        tot_ov = dur_by["A"] + dur_by["B"] + dur_by["UNK"]
        if (dur_by["A"] + dur_by["B"]) > 0.0:
            turn_covered += 1
        if tot_ov > 0.0 and dur_by[gt] > dur_by[other] and dur_by[gt] >= 0.5 * tot_ov:
            turn_correct += 1

    # Overlap diagnostics (separate from single-speaker attribution)
    ov_diag = {"overlap_turns": len(overlap_turns), "dur_A": 0.0, "dur_B": 0.0, "dur_UNK": 0.0}
    for ot in overlap_turns:
        t0, t1 = float(ot["start_s"]), float(ot["end_s"])
        for pred in eval_preds:
            ov = interval_overlap(t0, t1, float(pred["start_s"]), float(pred["end_s"]))
            if ov > 0.0:
                d = str(pred.get("display_id", "UNK"))
                key = f"dur_{d}" if d in ("A", "B") else "dur_UNK"
                ov_diag[key] += ov
    ov_diag["dur_A"] = round(ov_diag["dur_A"], 3)
    ov_diag["dur_B"] = round(ov_diag["dur_B"], 3)
    ov_diag["dur_UNK"] = round(ov_diag["dur_UNK"], 3)

    n_turns = len(single_turns)
    return {
        "unit_attribution_acc": round(correct_units / total_units, 6) if total_units > 0 else 0.0,
        "char_attribution_acc": round(correct_chars / total_chars, 6) if total_chars > 0 else 0.0,
        "unit_coverage": round(covered_units / total_units, 6) if total_units > 0 else 0.0,
        "char_coverage": round(covered_chars / total_chars, 6) if total_chars > 0 else 0.0,
        "correct_units": correct_units,
        "wrong_units": wrong_units,
        "unk_units": unk_units,
        "total_units": total_units,
        "correct_chars": correct_chars,
        "wrong_chars": wrong_chars,
        "unk_chars": unk_chars,
        "total_chars": total_chars,
        "turn_attribution_acc": round(turn_correct / n_turns, 6) if n_turns > 0 else 0.0,
        "turn_coverage": round(turn_covered / n_turns, 6) if n_turns > 0 else 0.0,
        "turn_correct": turn_correct,
        "turn_covered": turn_covered,
        "total_single_turns": n_turns,
        "overlap_diagnostics": ov_diag,
    }


def evaluate_predictions(reference: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute complete CER, cpCER, and subtitle attribution breakdown."""
    return {
        "clip_id": reference.get("clip_id"),
        "split": reference.get("split"),
        "cer": compute_cer(reference, predictions),
        "cpcer": compute_cpcer(reference, predictions),
        "subtitle_attribution": compute_subtitle_attribution(reference, predictions),
    }
