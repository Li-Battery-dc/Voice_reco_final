#!/usr/bin/env python3
"""Unified CLI entrypoint for the Chinese two-speaker AV attributed transcription project.

Provides clean subcommands wrapping the modular stage scripts without altering
any frozen experimental configurations or cached outputs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _python() -> str:
    venv_py = ROOT / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.is_file() else sys.executable


def _run(cmd: list[str], cwd: Path = ROOT) -> int:
    print(f"[run_project] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd))
    return proc.returncode


def _cmd_inventory(_args: argparse.Namespace) -> int:
    items = [
        ("PDF Report", ROOT / "report/voice_final_report.pdf"),
        ("LaTeX Source", ROOT / "report/main.tex"),
        ("Architecture Diagram", ROOT / "report/figures/fig0_system_architecture.png"),
        ("Demos Preview Composite", ROOT / "report/figures/fig_demos_preview.png"),
        ("PPT Design Outline", ROOT / "docs/ppt-outline.md"),
        ("Frozen Fusion Config", ROOT / "configs/fusion_v1.yaml"),
        ("Stage 05 Ext Config", ROOT / "configs/stage05_avsr_ext.json"),
        ("Stage 04 Main Tables", ROOT / "outputs/stage04_exp/stage04_summary_tables.json"),
        ("Stage 04 P0 Ablation", ROOT / "outputs/stage04_ablation/ablation_summary.json"),
        ("Stage 04 P0 Figure", ROOT / "outputs/stage04_ablation/fig5_ablation_and_pareto.png"),
        ("Stage 05 P1 Summary", ROOT / "outputs/stage05_ext/colab-20261205-120650/result/summary.json"),
        ("Stage 05 P1 Figure", ROOT / "outputs/stage05_ext/figures/fig_stage05_avsr_comparison.png"),
        ("Efficiency Summary", ROOT / "outputs/stage06_prep/system_efficiency_summary.json"),
        ("Demo 1 (Noisy Rescue)", ROOT / "outputs/stage04_exp/demos/demo1_noisy_visual_rescue.mp4"),
        ("Demo 2 (Desync Fallback)", ROOT / "outputs/stage04_exp/demos/demo2_desync_occlude_fallback.mp4"),
        ("Demo 3 (Real Dialogue)", ROOT / "outputs/stage04_exp/demos/demo3_real_dialogue_showcase.mp4"),
        ("Demo 4 (English AVSR)", ROOT / "outputs/stage05_ext/colab-20261205-120650/result/author_demo.mp4"),
    ]
    missing = 0
    for label, path in items:
        ok = path.is_file()
        size_str = f"{path.stat().st_size / 1024:.1f} KiB" if ok else "MISSING"
        status = "OK     " if ok else "MISSING"
        rel = path.relative_to(ROOT)
        print(f"[{status}] {label:<26} | {size_str:>10} | {rel}")
        if not ok:
            missing += 1
    print(f"\nChecked {len(items)} deliverables ({len(items) - missing} present, {missing} missing).")
    return 0 if missing == 0 else 1


def _cmd_build_report(args: argparse.Namespace) -> int:
    py = _python()
    if not args.skip_figures:
        rc = _run([py, "scripts/plot_architecture_diagram.py"])
        if rc != 0:
            return rc
    report_dir = ROOT / "report"
    for pass_idx in (1, 2):
        print(f"[run_project] XeLaTeX pass {pass_idx}/2 ...", flush=True)
        rc = _run(
            ["xelatex", "-interaction=nonstopmode", "-jobname=voice_final_report", "main.tex"],
            cwd=report_dir,
        )
        if rc != 0:
            return rc
    if not args.keep_aux:
        for ext in (".aux", ".log", ".out"):
            p = report_dir / f"voice_final_report{ext}"
            if p.is_file():
                p.unlink()
    print(f"[run_project] Built {report_dir / 'voice_final_report.pdf'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/run_project.py",
        description="Unified entrypoint for Chinese AV attributed transcription, evaluations, plots, and report build.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mvp = sub.add_parser("mvp", help="Run end-to-end single-clip Chinese ASR + diarization + LR-ASD + subtitles.")
    p_mvp.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to scripts/run_mvp.py")

    sub.add_parser("verify-data", help="Verify deterministic SNR, A/V offset, and occlusion perturbations.")
    sub.add_parser("stage03-checks", help="Run the 5 mandatory Stage 03 isolation & fallback unit checks.")
    sub.add_parser("eval-zh", help="Recompute Stage 04 Chinese main-line tables from frozen cache (CPU).")
    sub.add_parser("ablation-zh", help="Run Stage 04 P0 component ablation & Safety-Gain Pareto analysis (CPU).")
    sub.add_parser("plot-zh", help="Regenerate Stage 04 main figures and P0 ablation/Pareto figure.")
    sub.add_parser("plot-en", help="Regenerate Stage 05 extended 7-condition English AVSR comparison figure.")
    sub.add_parser("efficiency", help="Regenerate cross-stage hardware/RTF/VRAM/CU efficiency summary JSON.")

    p_rep = sub.add_parser("build-report", help="Generate report diagrams and compile report/voice_final_report.pdf via XeLaTeX.")
    p_rep.add_argument("--skip-figures", action="store_true", help="Skip regenerating report/figures/*.png before XeLaTeX.")
    p_rep.add_argument("--keep-aux", action="store_true", help="Keep XeLaTeX .aux/.log/.out files after compiling.")

    sub.add_parser("inventory", help="Check presence and file sizes of all report, PPT outline, chart, and demo deliverables.")

    args = parser.parse_args(argv)
    py = _python()

    if args.command == "mvp":
        forwarded = list(args.extra)
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        return _run([py, "scripts/run_mvp.py", *forwarded])
    if args.command == "verify-data":
        return _run([py, "scripts/verify_perturbations.py"])
    if args.command == "stage03-checks":
        return _run([py, "scripts/test_stage03_checks.py"])
    if args.command == "eval-zh":
        return _run([py, "scripts/eval_stage04_experiments.py"])
    if args.command == "ablation-zh":
        return _run([py, "scripts/run_stage04_ablation.py"])
    if args.command == "plot-zh":
        rc = _run([py, "scripts/plot_stage04_figures.py"])
        if rc != 0:
            return rc
        return _run([py, "scripts/run_stage04_ablation.py", "--plot-only"])
    if args.command == "plot-en":
        return _run([py, "scripts/plot_stage05_figures.py"])
    if args.command == "efficiency":
        return _run([py, "scripts/summarize_system_efficiency.py"])
    if args.command == "build-report":
        return _cmd_build_report(args)
    if args.command == "inventory":
        return _cmd_inventory(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
