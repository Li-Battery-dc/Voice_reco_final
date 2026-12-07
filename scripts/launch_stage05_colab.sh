#!/usr/bin/env bash
# Package the English AVSR job and hand it to the reusable Colab supervisor.
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
root="$(pwd)"
output="$root/outputs/stage05_cloud"
staging="$output/staging"
mkdir -p "$staging/noise_inputs"
cp data/raw/musan_noise/noise/free-sound/noise-free-sound-{0086,0232,0248}.wav "$staging/noise_inputs/"
tar -czf "$staging/code.tar.gz" scripts/run_stage05_colab.sh scripts/run_stage05_avsr.py \
    configs/stage05_avsr.json src/voice_final/{__init__,perturbations}.py -C "$staging" noise_inputs

python="$root/.venv/bin/python"
"$python" - "$output/job.json" "$root" <<'PY'
import json
import sys
from pathlib import Path

path, root = map(Path, sys.argv[1:])
spec = {
    "session": "voice-stage05",
    "gpu": "L4",
    "bundle": "staging/code.tar.gz",
    "command": ["bash", "scripts/run_stage05_colab.sh"],
    "min_cu": 50,
    "first_check_seconds": 600,
    "next_check_seconds": 300,
    "max_restarts": 2,
    "checkpoint_files": ["result/input_sha256.txt", "result/audio.jsonl", "result/av.jsonl"],
    "verify_command": [str(root / ".venv/bin/python"), str(root / "scripts/collect_stage05_colab.py")],
}
path.write_text(json.dumps(spec, indent=2) + "\n")
PY

proxy_env=()
for key in http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY; do
    if [[ -v "$key" ]]; then
        proxy_env+=("--setenv=$key=${!key}")
    fi
done
systemd-run --user --collect --unit=voice-stage05-launch "${proxy_env[@]}" \
    --property="StandardOutput=append:$output/launcher.log" --property=StandardError=inherit \
    "$python" "$root/scripts/colab_gpu_supervisor.py" launch "$output/job.json"
