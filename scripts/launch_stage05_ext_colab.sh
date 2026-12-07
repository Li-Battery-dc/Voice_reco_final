#!/usr/bin/env bash
# Package the extended English AVSR job, pre-seed v1 JSONL checkpoints, and hand to the Colab supervisor.
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
root="$(pwd)"
output="$root/outputs/stage05_ext"
gpu="${1:-L4}"
staging="$output/staging"
mkdir -p "$staging/noise_inputs"
cp data/raw/musan_noise/noise/free-sound/noise-free-sound-{0086,0232,0248}.wav "$staging/noise_inputs/"
tar -czf "$staging/code.tar.gz" scripts/run_stage05_ext_colab.sh scripts/run_stage05_avsr.py \
    configs/stage05_avsr_ext.json src/voice_final/{__init__,perturbations}.py -C "$staging" noise_inputs

python="$root/.venv/bin/python"
seed_src="$root/outputs/stage05_cloud/colab-20261205-021802/result"
if [[ ! -f "$output/checkpoint.tar.gz" ]]; then
    "$python" - "$seed_src" "$output/checkpoint.tar.gz" <<'PY'
import sys
import tarfile
from pathlib import Path

seed_dir = Path(sys.argv[1])
ckpt_path = Path(sys.argv[2])
tmp_path = ckpt_path.with_suffix(".part")
with tarfile.open(tmp_path, "w:gz") as bundle:
    for name in ("audio.jsonl", "av.jsonl"):
        src = seed_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing v1 seed file: {src}")
        bundle.add(src, arcname=f"result/{name}")
tmp_path.replace(ckpt_path)
print(f"Pre-seeded {ckpt_path} from {seed_dir}")
PY
fi

"$python" - "$output/job.json" "$root" "$gpu" <<'PY'
import json
import sys
from pathlib import Path

path, root = map(Path, sys.argv[1:3])
gpu = sys.argv[3]
spec = {
    "session": "voice-stage05-ext",
    "gpu": gpu,
    "bundle": "staging/code.tar.gz",
    "command": ["bash", "scripts/run_stage05_ext_colab.sh"],
    "min_cu": 50,
    "allocation_retry_seconds": [30, 60],
    "first_check_seconds": 540,
    "next_check_seconds": 240,
    "max_restarts": 2,
    "checkpoint_files": ["result/input_sha256.txt", "result/audio.jsonl", "result/av.jsonl"],
    "verify_command": [str(root / ".venv/bin/python"), str(root / "scripts/collect_stage05_ext_colab.py")],
}
path.write_text(json.dumps(spec, indent=2) + "\n")
PY

proxy_env=()
for key in http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY; do
    if [[ -v "$key" ]]; then
        proxy_env+=("--setenv=$key=${!key}")
    fi
done
systemd-run --user --collect --unit=voice-stage05-ext-launch "${proxy_env[@]}" \
    --property="StandardOutput=append:$output/launcher.log" --property=StandardError=inherit \
    "$python" "$root/scripts/colab_gpu_supervisor.py" launch "$output/job.json"
