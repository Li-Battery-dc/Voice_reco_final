"""Download and prepare open-source Chinese AV data & traceable MUSAN noises.

Sources:
1. BAAI/Chinese-LiPS (CC BY-NC-SA-4.0): meta_valid.csv + val.zip (extract WAV/ and FACE/ only, skip PPT/)
2. FreedomIntelligence/TalkVid (CC BY-NC-4.0): TalkVid-bench/language/videos_w_audios/Chinese/*.mp4
3. FluidInference/musan (Public Domain free-sound background noises + sound-bible ambient)
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

DEFAULT_MUSAN_BG_FILES = [
    # Split-disjoint ambient/background noise WAVs >= 1 MB (~30-90s @ 16kHz mono)
    # Dev noises:
    "noise/free-sound/noise-free-sound-0030.wav",
    "noise/free-sound/noise-free-sound-0064.wav",
    "noise/free-sound/noise-free-sound-0232.wav",
    "noise/free-sound/noise-free-sound-0370.wav",
    # Test noises:
    "noise/free-sound/noise-free-sound-0234.wav",
    "noise/free-sound/noise-free-sound-0430.wav",
    "noise/free-sound/noise-free-sound-0489.wav",
    "noise/free-sound/noise-free-sound-0841.wav",
    # External/demo noises:
    "noise/free-sound/noise-free-sound-0086.wav",
    "noise/free-sound/noise-free-sound-0248.wav",
    "noise/free-sound/noise-free-sound-0781.wav",
    "noise/free-sound/noise-free-sound-0840.wav",
]


def download_chinese_lips_val(out_dir: Path, *, extract: bool = True) -> dict:
    api = HfApi()
    repo_id = "BAAI/Chinese-LiPS"
    sha = api.dataset_info(repo_id).sha
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_csv = hf_hub_download(repo_id, "meta_valid.csv", repo_type="dataset", local_dir=out_dir)
    val_zip = hf_hub_download(repo_id, "val.zip", repo_type="dataset", local_dir=out_dir)

    extracted_dir = out_dir / "val_extracted"
    extracted_wavs = 0
    extracted_faces = 0
    if extract:
        extracted_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(val_zip, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = member.filename
                # Keep only /WAV/ (.wav, .json) and /FACE/ (.mp4); skip /PPT/ to save disk & time
                if "/PPT/" in name:
                    continue
                if "/WAV/" in name or "/FACE/" in name:
                    target = extracted_dir / name
                    if not target.exists() or target.stat().st_size != member.file_size:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, target.open("wb") as dst:
                            while chunk := src.read(1024 * 1024):
                                dst.write(chunk)
                    if "/WAV/" in name and name.endswith(".wav"):
                        extracted_wavs += 1
                    elif "/FACE/" in name and name.endswith(".mp4"):
                        extracted_faces += 1

    return {
        "repo_id": repo_id,
        "sha": sha,
        "license": "CC BY-NC-SA-4.0",
        "meta_valid_csv": str(meta_csv),
        "val_zip": str(val_zip),
        "extracted_dir": str(extracted_dir),
        "extracted_wavs": extracted_wavs,
        "extracted_faces": extracted_faces,
    }


def download_talkvid_zh(out_dir: Path) -> dict:
    api = HfApi()
    repo_id = "FreedomIntelligence/TalkVid"
    sha = api.dataset_info(repo_id).sha
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f.path
        for f in api.list_repo_tree(
            repo_id,
            path_in_repo="TalkVid-bench/language/videos_w_audios/Chinese",
            repo_type="dataset",
            recursive=False,
        )
        if getattr(f, "path", "").endswith(".mp4")
    )
    local_files = [
        str(hf_hub_download(repo_id, fp, repo_type="dataset", local_dir=out_dir))
        for fp in files
    ]
    return {
        "repo_id": repo_id,
        "sha": sha,
        "license": "CC BY-NC-4.0",
        "files": local_files,
    }


def download_musan_noise(out_dir: Path) -> dict:
    api = HfApi()
    repo_id = "FluidInference/musan"
    sha = api.dataset_info(repo_id).sha
    out_dir.mkdir(parents=True, exist_ok=True)

    for doc_file in ["noise/free-sound/ANNOTATIONS", "noise/free-sound/LICENSE"]:
        hf_hub_download(repo_id, doc_file, repo_type="dataset", local_dir=out_dir)

    local_files = []
    for rel in DEFAULT_MUSAN_BG_FILES:
        lp = hf_hub_download(repo_id, rel, repo_type="dataset", local_dir=out_dir)
        local_files.append({"repo_path": rel, "local_path": str(lp)})

    return {
        "repo_id": repo_id,
        "sha": sha,
        "license": "Public Domain (Freesound selected recordings per noise/free-sound/LICENSE)",
        "files": local_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open-source datasets for Stage 02.")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--skip-chinese-lips", action="store_true")
    parser.add_argument("--skip-talkvid", action="store_true")
    parser.add_argument("--skip-musan", action="store_true")
    args = parser.parse_args()

    manifest = {}
    if not args.skip_talkvid:
        manifest["talkvid_zh"] = download_talkvid_zh(args.data_root / "talkvid_zh")
    if not args.skip_musan:
        manifest["musan_noise"] = download_musan_noise(args.data_root / "musan_noise")
    if not args.skip_chinese_lips:
        manifest["chinese_lips_val"] = download_chinese_lips_val(args.data_root / "chinese_lips")

    manifest_path = args.data_root / "open_data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved open data manifest to:", manifest_path)


if __name__ == "__main__":
    main()
