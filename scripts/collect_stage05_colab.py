#!/usr/bin/env python3
"""Verify the locally collected Stage 05 evidence before the supervisor releases Colab."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    output = parser.parse_args().directory / "result"
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    expected = manifest["config"]["test_clips"]
    if len(manifest["test"]) != expected or any(row["clips"] != expected for row in summary["test"].values()):
        raise ValueError("Missing paired test results")
    if set(summary["test"]) != {"clean_sync", "noisy_sync", "noisy_delayed"}:
        raise ValueError("Missing experimental conditions")
    if set(summary["author_demo"]) != {"clean", "noisy"}:
        raise ValueError("Missing author demo results")
    counts = {name: len((output / f"{name}.jsonl").read_text().splitlines()) for name in ("audio", "av")}
    if counts != {"audio": 2 * expected + 2, "av": 3 * expected + 2}:
        raise ValueError(f"Unexpected prediction coverage: {counts}")
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
        str(output / "author_demo.mp4"),
    ], capture_output=True, text=True, check=True, timeout=15)
    if set(probe.stdout.splitlines()) != {"video", "audio"}:
        raise ValueError("The demonstration needs both an audio and a video stream")
    print(f"Verified {expected} paired clips, official example and demonstration video")


if __name__ == "__main__":
    main()
