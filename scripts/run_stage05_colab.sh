#!/usr/bin/env bash
# From the extracted project directory on a fresh Colab L4 VM.
set -euo pipefail

root="$(pwd)"
export MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
output="$root/result"
mkdir -p "$output" "$root/models" "$root/data" "$root/repos"
status="$root/status"
echo running > "$status"
phase="bootstrap"

finish() {
    exit_code=$?
    trap - EXIT
    if [ "$exit_code" -ne 0 ]; then
        printf 'failed %s %s\n' "$phase" "$exit_code" > "$status"
    else
        printf 'complete\n' > "$status"
    fi
    # Keep incomplete predictions and logs available for diagnosis.
    tar -czf "$root/results.tar.gz.part" --exclude='*/wav' \
        -C "$root" result run.log
    mv "$root/results.tar.gz.part" "$root/results.tar.gz"
    exit "$exit_code"
}
trap finish EXIT

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$output/gpu.csv"
grep -q 'NVIDIA L4' "$output/gpu.csv"

base="https://data.csail.mit.edu/public-release-sls/whisper-flamingo"
fetch() {
    url="$1"
    dest="$2"
    if [ -s "$dest" ]; then
        return
    fi
    curl -fsSL --connect-timeout 20 --max-time 660 --retry 3 --retry-max-time 900 \
        --continue-at - --output "$dest.part" "$url"
    mv "$dest.part" "$dest"
    printf 'Fetched %s (%s bytes)\n' "$dest" "$(stat -c '%s' "$dest")"
}

fetch "$base/demo.tar.gz" data/demo.tar.gz & demo_pid=$!
fetch "$base/muavic.tar.gz" data/muavic.tar.gz & data_pid=$!
fetch "$base/noise.tar.gz" data/noise.tar.gz & noise_pid=$!
fetch "$base/models/whisper_en-x_small.pt" models/whisper_en-x_small.pt & audio_pid=$!
fetch "$base/models/whisper-flamingo_en-x_small.pt" models/whisper-flamingo_en-x_small.pt & av_pid=$!
fetch "$base/models/large_noise_pt_noise_ft_433h_only_weights.pt" models/large_noise_pt_noise_ft_433h_only_weights.pt & hubert_pid=$!
fetch 'https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt' models/small.pt & base_pid=$!

if ! command -v uv >/dev/null; then
    python -m pip install uv==0.9.17
fi
uv venv --allow-existing --python 3.10 --seed .venv
py="$root/.venv/bin/python"
"$py" -m pip install pip==24.0 setuptools==69.5.1 wheel==0.45.1
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.5.1 torchaudio==2.5.1
"$py" -m pip install numpy==1.23.5 scipy==1.12.0 Cython==0.29.37 \
    opencv-python-headless==4.10.0.84 soundfile==0.13.1 tiktoken==0.5.2 \
    pytorch-lightning==2.1.3 torchmetrics==1.3.2 transformers==4.36.2 \
    python-speech-features==0.6 editdistance==0.8.1 jiwer==4.0.0 tqdm==4.67.1 \
    numba==0.58.1 more-itertools==10.5.0 sentencepiece==0.2.0
if [ ! -d repos/whisper-flamingo/.git ]; then
    git clone --no-checkout https://github.com/roudimit/whisper-flamingo.git repos/whisper-flamingo
fi
git -C repos/whisper-flamingo checkout a0e7e47f9ab6e3f076ca3473812ce8c70003e1f1
if [ ! -d repos/av_hubert/.git ]; then
    git clone --branch muavic --no-checkout https://github.com/facebookresearch/av_hubert.git repos/av_hubert
fi
git -C repos/av_hubert checkout e8a6d4202c208f1ec10f5d41a66a61f96d1c442f
git -C repos/av_hubert submodule update --init --depth 1
# AV-HuBERT inference uses Fairseq's Python modules and PyTorch operations.
# Skip optional training/decoding extensions tied to the VM's system CUDA toolkit.
READTHEDOCS=1 "$py" -m pip install --no-build-isolation ./repos/av_hubert/fairseq
"$py" -m pip freeze > "$output/python_packages.txt"

for pid in "$demo_pid" "$data_pid" "$noise_pid" "$audio_pid" "$av_pid" "$hubert_pid" "$base_pid"; do
    wait "$pid"
done
echo '9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794  models/small.pt' | sha256sum -c -
for archive in demo muavic noise; do
    tar -xf "$root/data/$archive.tar.gz" -C "$root/data"
done
if [ -f "$output/input_sha256.txt" ]; then
    sha256sum -c "$output/input_sha256.txt"
else
    sha256sum data/*.tar.gz models/*.pt noise_inputs/*.wav > "$output/input_sha256.txt.tmp"
    mv "$output/input_sha256.txt.tmp" "$output/input_sha256.txt"
fi
git -C repos/whisper-flamingo rev-parse HEAD > "$output/whisper_flamingo_revision.txt"
git -C repos/av_hubert rev-parse HEAD > "$output/avhubert_revision.txt"
git -C repos/av_hubert/fairseq rev-parse HEAD > "$output/fairseq_revision.txt"

phase="pilot"
echo 'running pilot' > "$status"
common=(scripts/run_stage05_avsr.py --data "$root/data" --noise-dir "$root/noise_inputs")
"$py" -u "${common[@]}" --output "$output/pilot" --pilot
phase="benchmark"
echo 'running benchmark' > "$status"
"$py" -u "${common[@]}" --output "$output"
