"""Build Stage 02 open-source benchmark splits and deterministic perturbations."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import yaml

from voice_final.dataset_builder import build_chinese_lips_splits, build_ext_talkvid_split
from voice_final.perturbations import (
    generate_audio_noise_variant,
    generate_video_occlusion_variant,
    generate_video_offset_variant,
)


def _load_existing_refs(out_dir: Path, cfg: dict) -> list[dict]:
    refs = []
    for split in ["demo", "dev", "test"]:
        for spec in cfg["chinese_lips_splits"][split]:
            rp = out_dir / split / spec["clip_id"] / "reference.json"
            if rp.exists():
                refs.append(json.loads(rp.read_text(encoding="utf-8")))
    for cid in ["ext_01", "ext_02"]:
        rp = out_dir / "ext_talkvid" / cid / "reference.json"
        if rp.exists():
            refs.append(json.loads(rp.read_text(encoding="utf-8")))
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 02 dataset splits and perturbations.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset_v1.yaml"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/benchmark_v1"))
    parser.add_argument("--reuse-clean", action="store_true", help="Reuse existing clean reference.json/wav/mp4 clips.")
    parser.add_argument("--skip-chinese-lips", action="store_true")
    parser.add_argument("--skip-talkvid", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    open_manifest = json.loads((args.raw_root / "open_data_manifest.json").read_text(encoding="utf-8"))

    all_refs: list[dict] = []
    if args.reuse_clean:
        all_refs = _load_existing_refs(args.out_dir, cfg)
        print(f"Reusing {len(all_refs)} existing clean clips from {args.out_dir}")
    else:
        if not args.skip_chinese_lips:
            cl_sha = open_manifest.get("chinese_lips_val", {}).get("sha", "unknown")
            all_refs.extend(
                build_chinese_lips_splits(
                    cfg,
                    raw_root=args.raw_root / "chinese_lips",
                    out_dir=args.out_dir,
                    source_sha=cl_sha,
                )
            )
            gc.collect()

        if not args.skip_talkvid:
            tv_sha = open_manifest.get("talkvid_zh", {}).get("sha") or "11145b122686d7c4d5f7f9294564dd5b467378a7"
            all_refs.extend(
                build_ext_talkvid_split(
                    probe_json=args.raw_root / "talkvid_zh" / "probe_summary.json",
                    out_dir=args.out_dir,
                    source_sha=tv_sha,
                    seed=int(cfg["seed"]),
                    fps=int(cfg["fps"]),
                    sr=int(cfg["sample_rate"]),
                )
            )
            gc.collect()

    pcfg = cfg["perturbations"]
    fps = int(cfg["fps"])
    base_seed = int(cfg["seed"])
    musan_root = args.raw_root / "musan_noise"

    for c_idx, ref in enumerate(all_refs):
        split = ref["split"]
        clip_id = ref["clip_id"]
        clip_dir = Path(ref["clean_wav"]).parent
        pdir = clip_dir / "perturbations"
        pdir.mkdir(parents=True, exist_ok=True)

        clean_wav = Path(ref["clean_wav"])
        clean_mp4 = Path(ref["clean_mp4"])
        noise_pool = cfg["musan_noise_by_split"][split]
        noise_rel = noise_pool[c_idx % len(noise_pool)]
        noise_wav = musan_root / noise_rel

        snr_list = [5.0, 0.0] if split == "ext_talkvid" else list(pcfg["snr_dbs"])
        offset_list = [0.5] if split == "ext_talkvid" else list(pcfg["video_offsets_s"])

        audio_variants = []
        for s_idx, snr_db in enumerate(snr_list):
            out_wav = pdir / f"audio_snr{int(snr_db)}db.wav"
            meta = generate_audio_noise_variant(
                clean_wav,
                ref["turns"],
                noise_wav,
                out_wav,
                target_snr_db=float(snr_db),
                seed=base_seed + c_idx * 100 + s_idx,
            )
            meta["noise_repo_path"] = noise_rel
            audio_variants.append(meta)

        video_variants = []
        for off in offset_list:
            tag = f"video_offset_{'pos' if off >= 0 else 'neg'}{abs(off):.1f}s.mp4"
            meta = generate_video_offset_variant(
                clean_mp4,
                clean_wav,
                pdir / tag,
                nominal_offset_s=float(off),
                fps=fps,
            )
            video_variants.append(meta)

        occ_target = str(pcfg.get("occlusion_target_speaker", "A"))
        occ_meta = generate_video_occlusion_variant(
            clean_mp4,
            clean_wav,
            ref["turns"],
            pdir / f"video_occlude_{occ_target}.mp4",
            target_speaker=occ_target,
            num_turns=int(pcfg.get("occlusion_num_turns", 2)),
            fps=fps,
        )
        video_variants.append(occ_meta)

        p_manifest = {
            "clip_id": clip_id,
            "split": split,
            "audio_variants": audio_variants,
            "video_variants": video_variants,
        }
        (clip_dir / "perturbations_manifest.json").write_text(json.dumps(p_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        gc.collect()
        print(f"[Perturb] {split}/{clip_id}: {len(audio_variants)} audio + {len(video_variants)} video variants")

    index_path = args.out_dir / "dataset_index.json"
    index_path.write_text(json.dumps({"clips": [str(Path(r["clean_wav"]).parent) for r in all_refs]}, indent=2), encoding="utf-8")
    print("Dataset & perturbations complete:", index_path)


if __name__ == "__main__":
    main()
