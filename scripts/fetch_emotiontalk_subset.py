"""Stream-extract a clean 3-conversation subset from BAAI/Emotiontalk (G00001).

Avoids downloading the full 36 GB (Audio.tar + Multimodal.tar) by streaming tar members
and stopping immediately once G00001 JSONs and target conversation MP4s are extracted.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi, hf_hub_url


def _get_hf_token() -> str:
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    if not tok_p.exists():
        raise FileNotFoundError("HuggingFace token not found at ~/.cache/huggingface/token")
    return tok_p.read_text(encoding="utf-8").strip()


def fetch_g00001_audio_jsons(out_json_dir: Path, token: str) -> dict[str, list[dict[str, Any]]]:
    """Stream Audio.tar and extract Audio/json/G00001/*.json."""
    out_json_dir.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url("BAAI/Emotiontalk", "Audio.tar", repo_type="dataset")
    convs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=60)
    r.raise_for_status()
    saw_g1 = False
    try:
        with tarfile.open(fileobj=r.raw, mode="r|*") as tf:
            for m in tf:
                name = m.name.lstrip("./")
                if name.startswith("Audio/json/G00001/") and m.isfile() and name.endswith(".json"):
                    saw_g1 = True
                    raw = tf.extractfile(m).read()
                    rel = Path(name).relative_to("Audio/json")
                    dst = out_json_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(raw)
                    data = json.loads(raw.decode("utf-8"))
                    # e.g. G00001/G00001_02/G00001_02_01/G00001_02_01_002.json
                    conv_id = rel.parts[1]
                    data["_rel_stem"] = rel.with_suffix("").as_posix()
                    convs[conv_id].append(data)
                elif saw_g1 and not name.startswith("Audio/json/G00001"):
                    # Archive passed G00001 JSONs
                    break
    finally:
        r.close()

    return dict(convs)


def rank_and_select_conversations(
    convs: dict[str, list[dict[str, Any]]],
    *,
    num_select: int = 3,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Analyze G00001 conversations and pick 3 rich, balanced two-speaker dialogues."""
    summaries = []
    for conv_id in sorted(convs):
        items = convs[conv_id]
        by_spk: dict[str, int] = defaultdict(int)
        starts, ends = [], []
        overlaps = 0
        for it in items:
            by_spk[str(it["speaker_id"])] += 1
            p = it.get("paragraphs", {})
            if "startTime" in p and "endTime" in p:
                starts.append(float(p["startTime"]))
                ends.append(float(p["endTime"]))
            if "[over" in it.get("content", ""):
                overlaps += 1
        if len(by_spk) != 2 or not starts:
            continue
        dur = max(ends) - min(starts)
        min_turns_per_spk = min(by_spk.values())
        summaries.append(
            {
                "conv_id": conv_id,
                "speakers": dict(sorted(by_spk.items())),
                "num_utterances": len(items),
                "min_turns_per_spk": min_turns_per_spk,
                "duration_s": round(dur, 2),
                "overlap_tagged_utts": overlaps,
            }
        )

    # Prefer well-balanced conversations (>=5 turns per speaker, 50-140s, overlaps>=1, low archive index)
    candidates = [
        s for s in summaries
        if s["min_turns_per_spk"] >= 5 and s["duration_s"] >= 45.0 and s["overlap_tagged_utts"] >= 1
    ]
    if len(candidates) < num_select:
        candidates = [s for s in summaries if s["min_turns_per_spk"] >= 4 and s["duration_s"] >= 35.0]

    # Sort by closeness to ~80s and low conv index so Multimodal.tar hits them early
    candidates.sort(key=lambda s: (int(s["conv_id"].split("_")[-1]) > 20, abs(s["duration_s"] - 80.0)))
    # Ensure G00001_02 is included if valid (we verified its natural dialogue content)
    selected_ids = []
    if any(s["conv_id"] == "G00001_02" for s in candidates):
        selected_ids.append("G00001_02")
    for s in candidates:
        if s["conv_id"] not in selected_ids:
            selected_ids.append(s["conv_id"])
        if len(selected_ids) >= num_select:
            break

    return selected_ids, summaries


def fetch_selected_mp4s(
    convs: dict[str, list[dict[str, Any]]],
    selected_ids: list[str],
    out_mp4_dir: Path,
    token: str,
    *,
    max_stream_gb: float = 3.0,
) -> dict[str, int]:
    """Stream Multimodal.tar and extract only MP4s belonging to selected_ids."""
    out_mp4_dir.mkdir(parents=True, exist_ok=True)
    needed_targets: set[str] = set()
    for cid in selected_ids:
        for it in convs[cid]:
            needed_targets.add(f"Multimodal/mp4/{it['_rel_stem']}.mp4")

    # Skip files already present locally
    remaining = {t for t in needed_targets if not (out_mp4_dir / Path(t).relative_to("Multimodal/mp4")).exists()}
    extracted_counts: dict[str, int] = defaultdict(int)
    for t in needed_targets - remaining:
        cid = Path(t).relative_to("Multimodal/mp4").parts[1]
        extracted_counts[cid] += 1

    if not remaining:
        print("All target EmotionTalk MP4s already cached locally.")
        return dict(extracted_counts)

    url = hf_hub_url("BAAI/Emotiontalk", "Multimodal.tar", repo_type="dataset")
    r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=120)
    r.raise_for_status()
    bytes_limit = int(max_stream_gb * (1024 ** 3))
    saw_g1_mp4 = False

    try:
        with tarfile.open(fileobj=r.raw, mode="r|*") as tf:
            for m in tf:
                name = m.name.lstrip("./")
                if m.isfile() and name.startswith("Multimodal/mp4/G00001/"):
                    saw_g1_mp4 = True
                elif saw_g1_mp4 and m.isfile() and name.startswith("Multimodal/mp4/") and not name.startswith("Multimodal/mp4/G00001/"):
                    print(f"[Stream stop] Reached past G00001 MP4 files at {name}")
                    break

                if name in remaining and m.isfile():
                    raw = tf.extractfile(m).read()
                    rel = Path(name).relative_to("Multimodal/mp4")
                    dst = out_mp4_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(raw)
                    remaining.remove(name)
                    cid = rel.parts[1]
                    extracted_counts[cid] += 1
                    print(f"  extracted ({len(needed_targets) - len(remaining)}/{len(needed_targets)}): {rel} ({len(raw)/1e6:.2f} MB)")
                    if not remaining:
                        break

                if r.raw.tell() > bytes_limit:
                    print(f"[Stream stop] Exceeded max_stream_gb={max_stream_gb} GB; remaining={len(remaining)}")
                    break
    finally:
        r.close()

    return dict(extracted_counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch EmotionTalk G00001 subset via streaming tar.")
    parser.add_argument("--out-root", type=Path, default=Path("data/raw/emotiontalk"))
    parser.add_argument("--num-convs", type=int, default=3)
    args = parser.parse_args()

    token = _get_hf_token()
    repo_id = "BAAI/Emotiontalk"
    sha = str(HfApi().dataset_info(repo_id, token=token).sha or "unknown")

    print("1. Streaming Audio.tar for G00001 JSON metadata...")
    convs = fetch_g00001_audio_jsons(args.out_root / "audio_json", token)
    print(f"   Found {len(convs)} conversations in G00001.")

    selected_ids, summaries = rank_and_select_conversations(convs, num_select=args.num_convs)
    print("2. Top G00001 conversation summaries (first 10):")
    for s in summaries[:10]:
        print("  ", s)
    print("   Selected conversations:", selected_ids)

    print("3. Streaming Multimodal.tar for selected G00001 MP4s...")
    mp4_counts = fetch_selected_mp4s(convs, selected_ids, args.out_root / "mp4", token)

    manifest = {
        "repo_id": repo_id,
        "sha": sha,
        "license": "CC BY-NC-SA-4.0",
        "selected_conversations": selected_ids,
        "extracted_mp4_counts": mp4_counts,
        "g00001_summaries": [s for s in summaries if s["conv_id"] in selected_ids],
    }
    mpath = args.out_root / "emotiontalk_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved manifest:", mpath)


if __name__ == "__main__":
    main()
