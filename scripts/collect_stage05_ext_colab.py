#!/usr/bin/env python3
"""Verify the locally collected extended Stage 05 evidence before the supervisor releases Colab."""

import argparse
import json
import subprocess
from pathlib import Path

EXPECTED_AV_CONDITIONS = {
    "clean_sync",
    "noisy_sync",
    "noisy_delayed",
    "noisy_occluded",
    "babble_0db_sync",
    "babble_0db_delayed",
    "babble_0db_occluded",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    output = parser.parse_args().directory / "result"
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    expected = manifest["config"]["test_clips"]
    if len(manifest["test"]) != expected or any(row["clips"] != expected for row in summary["test"].values()):
        raise ValueError("Missing paired test results")
    if set(summary["test"]) != EXPECTED_AV_CONDITIONS:
        raise ValueError(f"Unexpected experimental conditions: {sorted(summary['test'])}")
    required_contrasts = {
        "delay_effect_on_av",
        "occlusion_effect_on_av",
        "babble_delay_effect_on_av",
        "babble_occlusion_effect_on_av",
    }
    if not required_contrasts.issubset(summary):
        raise ValueError(f"Missing perturbation contrasts: {required_contrasts - set(summary)}")
    if set(summary["author_demo"]) != {"clean", "noisy"}:
        raise ValueError("Missing author demo results")
    counts = {name: len((output / f"{name}.jsonl").read_text().splitlines()) for name in ("audio", "av")}
    expected_counts = {"audio": 3 * expected + 2, "av": 7 * expected + 2}
    if counts != expected_counts:
        raise ValueError(f"Unexpected prediction coverage: {counts} != {expected_counts}")
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
        str(output / "author_demo.mp4"),
    ], capture_output=True, text=True, check=True, timeout=15)
    if set(probe.stdout.splitlines()) != {"video", "audio"}:
        raise ValueError("The demonstration needs both an audio and a video stream")
    print(f"Verified extended {expected} paired clips (7 AV conditions), official example and demonstration video")


if __name__ == "__main__":
    main()
