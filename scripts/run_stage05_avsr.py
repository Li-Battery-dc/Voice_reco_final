#!/usr/bin/env python3
"""Run the author demo and a frozen, paired LRS3/MuAViC English test subset."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/stage05_avsr.json"
DEMO_ID = "0gks6ceq4eQ/00007"
DEMO_TALKS = {DEMO_ID.split("/")[0], "0ZfSOArXbGQ"}


def get_condition_specs(cfg):
    """Build audio and AV condition specs from config (backward compatible with v1)."""
    delay_frames = int(cfg["video_delay_frames"])
    audio_conditions = {
        "clean_sync": "clean",
        "noisy_sync": "noisy",
    }
    av_conditions = {
        "clean_sync": {"audio_kind": "clean", "baseline": "clean_sync", "shift": 0, "occlude": False},
        "noisy_sync": {"audio_kind": "noisy", "baseline": "noisy_sync", "shift": 0, "occlude": False},
        "noisy_delayed": {"audio_kind": "noisy", "baseline": "noisy_sync", "shift": delay_frames, "occlude": False},
    }
    if cfg.get("extended", False):
        audio_conditions["babble_0db_sync"] = "babble"
        av_conditions.update({
            "noisy_occluded": {"audio_kind": "noisy", "baseline": "noisy_sync", "shift": 0, "occlude": True},
            "babble_0db_sync": {"audio_kind": "babble", "baseline": "babble_0db_sync", "shift": 0, "occlude": False},
            "babble_0db_delayed": {"audio_kind": "babble", "baseline": "babble_0db_sync", "shift": delay_frames, "occlude": False},
            "babble_0db_occluded": {"audio_kind": "babble", "baseline": "babble_0db_sync", "shift": 0, "occlude": True},
        })
    return audio_conditions, av_conditions


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def load_manifest(data, cfg):
    corpus = data / "muavic/en"
    source = (corpus / "test.tsv").read_text().splitlines()[1:]
    references = (corpus / "test.en").read_text().splitlines()
    rows = {}
    for line, reference in zip(source, references, strict=True):
        key, _, _, frames, samples = line.split("\t")
        if key in rows:
            raise ValueError(f"Duplicate source utterance: {key}")
        rows[key] = {
            "id": key,
            "reference": reference.strip(),
            "frames": int(frames),
            "samples": int(samples),
            "audio": str(corpus / f"audio/test/{key}.wav"),
            "video": str(corpus / f"video/test/{key}.mp4"),
        }
    candidates = sorted(rows.values(), key=lambda row: sha256(f"{cfg['seed']}:{row['id']}".encode()))
    talks = set(DEMO_TALKS)
    selected = []
    for row in candidates:
        talk = row["id"].split("/")[0]
        if talk in talks or not row["reference"] or not 25 <= row["frames"] or not 16000 <= row["samples"] <= 480000:
            continue
        if not all(Path(row[k]).is_file() for k in ("audio", "video")):
            raise FileNotFoundError(row)
        selected.append(row)
        talks.add(talk)
        if len(selected) == cfg["test_clips"]:
            break
    if len(selected) != cfg["test_clips"]:
        raise ValueError(f"Only {len(selected)} eligible distinct talks")
    demo = dict(
        rows[DEMO_ID],
        audio=str(data / "demo/lrs3_0gks6ceq4eQ_test_00007.mp4"),
        video=str(data / "demo/demo_lrs3_roi.mp4"),
    )
    return demo, selected, len(rows)


def prepare_audio(data_dir, noise_dir, work, rows, cfg):
    import soundfile as sf

    sys.path.insert(0, str(ROOT / "src"))
    from voice_final.perturbations import generate_audio_noise_variant

    extended = bool(cfg.get("extended", False))
    babble_path = (data_dir / cfg["babble_noise_relpath"]) if extended else None
    if extended and not babble_path.is_file():
        raise FileNotFoundError(f"Missing babble noise file: {babble_path}")

    for row in rows:
        clean, sr = sf.read(row["audio"], dtype="float32")
        if clean.ndim != 1 or sr != 16000 or len(clean) != row["samples"]:
            raise ValueError(f"Unexpected audio shape for {row['id']}: {clean.shape}, {sr}")
        seed = int(sha256(f"{cfg['seed']}:{row['id']}".encode())[:8], 16)
        noise = noise_dir / cfg["noise_files"][seed % len(cfg["noise_files"])]
        noisy = work / (row["id"].replace("/", "_") + "_noisy.wav")
        info = generate_audio_noise_variant(
            Path(row["audio"]), [], noise, noisy, target_snr_db=cfg["snr_db"], seed=seed
        )
        measured, measured_sr = sf.read(noisy, dtype="float32")
        if len(measured) != len(clean) or measured_sr != sr or info["clipped_samples"]:
            raise ValueError(f"Invalid noise variant for {row['id']}: {info}")
        if abs(info["measured_snr_db"] - cfg["snr_db"]) > 0.01:
            raise ValueError(f"Unexpected SNR for {row['id']}: {info}")
        row.update(noisy=str(noisy), noise=info)
        row["audio_hash"] = {"clean": sha256(clean.tobytes()), "noisy": sha256(measured.tobytes())}

        if extended:
            babble_seed = int(sha256(f"{cfg['seed']}:babble:{row['id']}".encode())[:8], 16)
            babble_snr = float(cfg["babble_snr_db"])
            babble_wav = work / (row["id"].replace("/", "_") + "_babble.wav")
            babble_info = generate_audio_noise_variant(
                Path(row["audio"]), [], babble_path, babble_wav, target_snr_db=babble_snr, seed=babble_seed
            )
            babble_sig, babble_sr = sf.read(babble_wav, dtype="float32")
            if len(babble_sig) != len(clean) or babble_sr != sr or babble_info["clipped_samples"]:
                raise ValueError(f"Invalid babble variant for {row['id']}: {babble_info}")
            if abs(babble_info["measured_snr_db"] - babble_snr) > 0.01:
                raise ValueError(f"Unexpected babble SNR for {row['id']}: {babble_info}")
            row.update(babble=str(babble_wav), babble_noise=babble_info)
            row["audio_hash"]["babble"] = sha256(babble_sig.tobytes())

        clip = cv2.VideoCapture(row["video"])
        frame_count = int(clip.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_rate = clip.get(cv2.CAP_PROP_FPS)
        shape = (int(clip.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(clip.get(cv2.CAP_PROP_FRAME_WIDTH)))
        clip.release()
        if frame_count - row["frames"] not in (0, 1) or abs(frame_rate - cfg["video_fps"]) > 0.01 or min(shape) < 88:
            raise ValueError(f"Unexpected ROI for {row['id']}: {frame_count} frames, {frame_rate} fps, {shape}")
        row["roi_frames"] = frame_count


def read_model(whisper, torch, cfg, models, avhubert, av, device):
    options = {}
    if av:
        options = dict(
            video=True, video_model_path=str(models / cfg["avhubert_checkpoint"]),
            av_hubert_path=str(avhubert), av_hubert_encoder=True,
            av_fusion="separate", add_gated_x_attn=1,
        )
    model = whisper.load_model(cfg["model_type"], device="cpu", download_root=str(models), **options)
    filename = cfg["av_checkpoint"] if av else cfg["audio_checkpoint"]
    with open(models / filename, "rb") as checkpoint_file:
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    weights = checkpoint["state_dict"]
    if not all(key.startswith("model.") for key in weights):
        raise ValueError(f"Checkpoint {filename} has unexpected prefixes")
    status = model.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()}, strict=False)
    if status.unexpected_keys or set(status.missing_keys) - {"encoder.video_projection_scalar"}:
        raise ValueError(f"Checkpoint {filename} mismatch: {status}")
    if status.missing_keys:
        print(f"{filename}: author compatibility fallback for {status.missing_keys} (initialized to 1)")
    del checkpoint, weights
    model = model.eval().to(device)
    if av and device == "cuda":
        model.encoder.video_projection_scalar.data = model.encoder.video_projection_scalar.half()
        model.encoder.video_model.half()
        for block in model.decoder.blocks:
            block.attn_gate.data = block.attn_gate.half()
            block.ff_gate.data = block.ff_gate.half()
    return model, list(status.missing_keys)


def run_predictions(args, cfg, demo, rows, output):
    import torch

    sys.path.insert(0, str(args.upstream))
    import whisper
    from utils import add_noise, load_video_feats
    from whisper.normalizers import EnglishTextNormalizer
    import soundfile as sf

    cuda = not (args.author_demo_cpu or args.cpu_smoke_one)
    device = "cuda" if cuda else "cpu"
    name = torch.cuda.get_device_name() if cuda else "CPU"
    if cuda and not any(g in name for g in ("L4", "T4", "A100")):
        raise RuntimeError(f"Expected a Colab GPU (L4/T4/A100), got {name}")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    normalize = EnglishTextNormalizer()
    options = whisper.DecodingOptions(
        language="en", task="transcribe", without_timestamps=True, beam_size=1, fp16=cuda
    )
    clean = whisper.load_audio(demo["audio"])
    noisy = add_noise(clean * 32768.0, [str(args.data / "noise/babble/lrs3/noise.wav")], noise_snr=-5.0)
    demo_audio = {"clean": clean, "noisy": noisy.reshape(-1).astype(np.float32) / 32768.0}
    sf.write(output / "author_demo_noisy.wav", demo_audio["noisy"], 16000, subtype="PCM_16")
    demo_reference = normalize(demo["reference"])
    audio_conditions, av_conditions = get_condition_specs(cfg)
    occ_norm_val = np.float32((float(cfg.get("occlusion_pixel_value", 0.0)) / 255.0 - 0.421) / 0.165)
    required_audio_kinds = tuple(dict.fromkeys(audio_conditions.values()))
    groups = {}
    for av in (False, True):
        group = "av" if av else "audio"
        start = time.monotonic()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        model, missing_keys = read_model(whisper, torch, cfg, args.models, args.avhubert, av, device)
        print(f"{group} loaded after {time.monotonic() - start:.1f} s", flush=True)

        def predict(audio, rgb=None, shift=0, occlude=False):
            mel = whisper.log_mel_spectrogram(audio).to(model.device)
            video = None
            if rgb is not None:
                if occlude:
                    rgb = np.full_like(rgb, occ_norm_val, dtype=np.float32)
                elif shift:
                    rgb = rgb[np.maximum(np.arange(len(rgb)) - shift, 0)]
                video = torch.from_numpy(rgb).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
                video = video.to(model.device, dtype=torch.float16 if cuda else torch.float32)
            with torch.inference_mode():
                return model.decode(mel, options, video).text

        pending = output / f"{group}.jsonl"
        previous = {}
        if pending.is_file():
            for line in pending.read_text().splitlines():
                record = json.loads(line)
                previous[record["split"], record["id"], record["condition"]] = record
        with pending.open("a", buffering=1) as stream:
            def write(record):
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

            def transcribe(split, clip, condition, reference, waveform_hash, audio, feats, shift=0, occlude=False):
                record = previous.get((split, clip, condition))
                if record is not None:
                    if (record["audio_sha256"], record["reference"], record["group"]) != (waveform_hash, reference, group):
                        raise ValueError(f"Resume prediction does not match frozen inputs for {clip} {condition}")
                    return record["raw"]
                text = predict(audio, feats, shift=shift, occlude=occlude)
                write(dict(split=split, id=clip, condition=condition, group=group, reference=reference,
                           raw=text, hypothesis=normalize(text), audio_sha256=waveform_hash))
                return text

            demo_feats = load_video_feats(demo["video"]).astype(np.float32) if av else None
            for condition, audio in demo_audio.items():
                text = transcribe("author_demo", demo["id"], condition, demo_reference,
                                  sha256(audio.tobytes()), audio, demo_feats)
                print(f"{group} demo {condition}: {text}", flush=True)
            for i, row in enumerate(rows, 1):
                feats = load_video_feats(row["video"]).astype(np.float32) if av else None
                if av and len(feats) != row["roi_frames"]:
                    raise ValueError(f"Failed to decode all ROI frames for {row['id']}")
                audio_by_kind = {}
                for kind in required_audio_kinds:
                    audio_path = row["audio"] if kind == "clean" else row[kind]
                    audio, _ = sf.read(audio_path, dtype="float32")
                    if sha256(audio.tobytes()) != row["audio_hash"][kind]:
                        raise ValueError(f"Waveform changed for {row['id']} {kind}")
                    audio_by_kind[kind] = audio
                if not av:
                    for condition, kind in audio_conditions.items():
                        transcribe("test", row["id"], condition, normalize(row["reference"]),
                                   row["audio_hash"][kind], audio_by_kind[kind], None)
                else:
                    for condition, cspec in av_conditions.items():
                        kind = cspec["audio_kind"]
                        transcribe(
                            "test", row["id"], condition, normalize(row["reference"]),
                            row["audio_hash"][kind], audio_by_kind[kind], feats,
                            shift=cspec["shift"], occlude=cspec["occlude"],
                        )
                if i in {1, len(rows)} or i % 25 == 0:
                    print(f"{group}: {i}/{len(rows)} clips, {time.monotonic() - start:.1f} s", flush=True)
        groups[group] = dict(
            elapsed_s=round(time.monotonic() - start, 2), missing_checkpoint_keys=missing_keys,
            peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2) if cuda else 0,
            peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2) if cuda else 0,
        )
        del model
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    save(output / "resources.json", {
        "device": name, "total_cuda_mib": torch.cuda.get_device_properties(0).total_memory / 2**20 if cuda else 0,
        "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version,
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        "groups": groups,
    })


def summarize(rows, output, cfg):
    import jiwer

    seed = int(cfg["seed"])
    audio_conditions, av_conditions = get_condition_specs(cfg)
    records = {}
    for group in ("audio", "av"):
        for line in (output / f"{group}.jsonl").read_text().splitlines():
            record = json.loads(line)
            ref, hyp = record["reference"], record["hypothesis"]
            wer = jiwer.process_words(ref, hyp)
            record.update(sub=wer.substitutions, ins=wer.insertions, delete=wer.deletions,
                          errors=wer.substitutions + wer.insertions + wer.deletions,
                          ref_words=wer.hits + wer.substitutions + wer.deletions)
            key = (record["split"], record["id"], record["condition"], record["group"])
            if key in records:
                raise ValueError(f"Duplicate prediction for {key}")
            records[key] = record

    by_clip = {}
    result = {}
    draws = np.random.default_rng(seed).integers(0, len(rows), size=(5000, len(rows)))
    for condition, cspec in av_conditions.items():
        baseline = cspec["baseline"]
        pairs = []
        for row in rows:
            key = row["id"]
            a = records["test", key, baseline, "audio"]
            av = records["test", key, condition, "av"]
            if a["audio_sha256"] != av["audio_sha256"] or a["reference"] != av["reference"] or not a["ref_words"]:
                raise ValueError(f"Pair mismatch for {key} {condition}")
            by_clip.setdefault(key, {})[condition] = {"audio": a, "av": av}
            pairs.append((a, av))
        reference = np.array([a["ref_words"] for a, _ in pairs])
        error_delta = np.array([av["errors"] - a["errors"] for a, av in pairs])
        boot = error_delta[draws].sum(axis=1) / reference[draws].sum(axis=1)
        result[condition] = {
            "clips": len(rows), "ref_words": int(reference.sum()), "audio_baseline_condition": baseline,
            "av_minus_audio_pp_ci95": (np.quantile(boot, [0.025, 0.975]) * 100).tolist(),
            "av_better": int((error_delta < 0).sum()), "av_worse": int((error_delta > 0).sum()),
            "tied": int((error_delta == 0).sum()),
        }
        for column, group in enumerate(("audio", "av")):
            counts = {name: sum(pair[column][name] for pair in pairs) for name in ("sub", "ins", "delete", "errors")}
            result[condition][group] = dict(counts, wer=counts["errors"] / int(reference.sum()))

    ref_words_arr = np.array([by_clip[row["id"]]["clean_sync"]["audio"]["ref_words"] for row in rows])

    def _perturbation_contrast(target_cond, base_cond):
        delta = np.array([
            by_clip[row["id"]][target_cond]["av"]["errors"] - by_clip[row["id"]][base_cond]["av"]["errors"]
            for row in rows
        ])
        boot = delta[draws].sum(axis=1) / ref_words_arr[draws].sum(axis=1)
        return {
            "wer_increase_pp": float(delta.sum() * 100 / ref_words_arr.sum()),
            "ci95_pp": (np.quantile(boot, [0.025, 0.975]) * 100).tolist(),
            "av_better": int((delta < 0).sum()),
            "av_worse": int((delta > 0).sum()),
            "tied": int((delta == 0).sum()),
        }

    delay_effect = _perturbation_contrast("noisy_delayed", "noisy_sync")
    expected_records = len(rows) * (len(audio_conditions) + len(av_conditions)) + 4
    if len(records) != expected_records:
        raise ValueError(f"Unexpected prediction count: {len(records)} != {expected_records}")
    demo = {}
    for condition in ("clean", "noisy"):
        pair = {group: records["author_demo", DEMO_ID, condition, group] for group in ("audio", "av")}
        if pair["audio"]["audio_sha256"] != pair["av"]["audio_sha256"]:
            raise ValueError("Waveform changed between demo models")
        demo[condition] = pair

    summary_payload = {"test": result, "delay_effect_on_av": delay_effect, "author_demo": demo}
    if cfg.get("extended", False):
        summary_payload.update({
            "occlusion_effect_on_av": _perturbation_contrast("noisy_occluded", "noisy_sync"),
            "babble_delay_effect_on_av": _perturbation_contrast("babble_0db_delayed", "babble_0db_sync"),
            "babble_occlusion_effect_on_av": _perturbation_contrast("babble_0db_occluded", "babble_0db_sync"),
        })
    save(output / "summary.json", summary_payload)
    save(output / "scored_predictions.json", by_clip)
    return by_clip, demo


def render_author_demo(output, data, demo):
    noisy = demo["noisy"]
    text = output / "demo_captions.txt"
    captions = [
        "Whisper-Flamingo | Author's LRS3 example | -5 dB babble",
        "Reference: " + noisy["audio"]["reference"],
        "Audio only: " + noisy["audio"]["raw"],
        "Audio + video: " + noisy["av"]["raw"],
    ]
    lines = [line for caption in captions for line in textwrap.wrap(caption, width=83)]
    text.write_text("\n".join(lines) + "\n")
    panel_height = 32 * len(lines) + 32
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-i", str(data / "demo/lrs3_0gks6ceq4eQ_test_00007.mp4"), "-i", "author_demo_noisy.wav",
        "-vf", f"scale=960:-2,pad=960:ih+{panel_height}:0:0:color=0x122131,"
               "drawtext=textfile=demo_captions.txt:expansion=none:fontsize=21:"
               f"fontcolor=white:x=22:y=h-{panel_height - 16}:line_spacing=13",
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", "author_demo.mp4",
    ], check=True, cwd=output)


def select_cases(output, scores, extended=False):
    def noisy_gain(entry):
        return entry["noisy_sync"]["audio"]["errors"] - entry["noisy_sync"]["av"]["errors"]

    def delay_loss(entry):
        return entry["noisy_delayed"]["av"]["errors"] - entry["noisy_sync"]["av"]["errors"]

    gains = max(scores.values(), key=lambda entry: (noisy_gain(entry), delay_loss(entry)))
    failure = max(scores.values(), key=delay_loss)
    payload = {"best_sync_gain": gains, "largest_delay_degradation": failure}
    if extended:
        def babble_gain(entry):
            return entry["babble_0db_sync"]["audio"]["errors"] - entry["babble_0db_sync"]["av"]["errors"]

        def babble_delay_loss(entry):
            return entry["babble_0db_delayed"]["av"]["errors"] - entry["babble_0db_sync"]["av"]["errors"]

        def babble_occ_loss(entry):
            return entry["babble_0db_occluded"]["av"]["errors"] - entry["babble_0db_sync"]["av"]["errors"]

        payload.update({
            "best_babble_sync_gain": max(scores.values(), key=lambda entry: (babble_gain(entry), babble_delay_loss(entry))),
            "largest_babble_delay_degradation": max(scores.values(), key=babble_delay_loss),
            "largest_babble_occlusion_degradation": max(scores.values(), key=babble_occ_loss),
        })
    save(output / "cases.json", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--upstream", type=Path, default=ROOT / "repos/whisper-flamingo")
    parser.add_argument("--avhubert", type=Path, default=ROOT / "repos/av_hubert/avhubert")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--author-demo-cpu", action="store_true", help="Local short smoke using only the author demo")
    mode.add_argument("--cpu-smoke-one", action="store_true", help="Local CPU smoke on 1 test clip + author demo")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    work = args.output / "wav"
    work.mkdir(exist_ok=True)
    cfg = json.loads(args.config.read_text())
    demo, rows, source_count = load_manifest(args.data, cfg)
    if args.author_demo_cpu:
        rows = []
    elif args.cpu_smoke_one:
        rows = rows[:1]
    elif args.pilot:
        rows = rows[:3]
    prepare_audio(args.data, args.noise_dir, work, rows, cfg)
    save(args.output / "manifest.json", {"config": cfg, "source_rows": source_count, "author_demo": demo, "test": rows})
    if args.preflight:
        print(f"Input preflight passed on {len(rows)} pairs from {source_count} source rows")
        return
    run_predictions(args, cfg, demo, rows, args.output)
    if args.author_demo_cpu:
        author = {"clean": {}, "noisy": {}}
        for group in ("audio", "av"):
            for line in (args.output / f"{group}.jsonl").read_text().splitlines():
                record = json.loads(line)
                author[record["condition"]][group] = record
        save(args.output / "author_demo.json", author)
        render_author_demo(args.output, args.data.resolve(), author)
        return
    cases, author = summarize(rows, args.output, cfg)
    if not args.pilot:
        select_cases(args.output, cases, extended=bool(cfg.get("extended", False)))
        if not args.cpu_smoke_one:
            render_author_demo(args.output, args.data.resolve(), author)


if __name__ == "__main__":
    main()
