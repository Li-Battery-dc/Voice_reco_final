"""Qwen3-ASR 0.6B + Qwen3-ForcedAligner 0.6B offline Chinese ASR and alignment."""

from __future__ import annotations

import gc
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import HfApi

from voice_final.schema import get_peak_rss_mb, track_gpu_memory

CLAUSE_BREAK_CHARS = set("。！？；，、,.!?;:")
STRONG_BREAK_CHARS = set("。！？；.!?;")


def _resolve_hf_revision(repo_id: str) -> str:
    try:
        info = HfApi().model_info(repo_id)
        return str(info.sha or "unknown")
    except Exception:
        return "unknown"


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def _is_kept_char(ch: str) -> bool:
    if ch == "'":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def _match_text_tokens_to_spans(text: str) -> list[tuple[str, int, int]]:
    """Mirror Qwen3ForceAlignProcessor.tokenize_space_lang while keeping char offsets."""
    tokens: list[tuple[str, int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        # Collect kept chars and their original indices inside this whitespace-free segment.
        kept: list[tuple[str, int]] = [(text[k], k) for k in range(i, j) if _is_kept_char(text[k])]
        buf: list[tuple[str, int]] = []
        for ch, idx in kept:
            if _is_cjk(ch):
                if buf:
                    tokens.append(("".join(c for c, _ in buf), buf[0][1], buf[-1][1] + 1))
                    buf = []
                tokens.append((ch, idx, idx + 1))
            else:
                buf.append((ch, idx))
        if buf:
            tokens.append(("".join(c for c, _ in buf), buf[0][1], buf[-1][1] + 1))
        i = j
    return tokens


def group_aligned_text_into_units(
    text: str,
    aligned_items: list[dict[str, Any]],
    *,
    pause_break_s: float = 0.40,
    max_chars: int = 24,
    max_duration_s: float = 5.5,
    unit_start_idx: int = 1,
) -> list[dict[str, Any]]:
    """Group punctuated ASR text + token alignments into subtitle-sized transcript units."""
    text = text.strip()
    if not text or not aligned_items:
        return []

    spans = _match_text_tokens_to_spans(text)
    if len(spans) != len(aligned_items):
        # Fallback: distribute proportional boundaries if unexpected mismatch occurs.
        spans = spans[: len(aligned_items)]
        if not spans:
            return [
                {
                    "unit_id": f"u_{unit_start_idx:04d}",
                    "text": text,
                    "start_s": round(float(aligned_items[0]["start_s"]), 3),
                    "end_s": round(max(float(aligned_items[-1]["end_s"]), float(aligned_items[0]["start_s"]) + 0.04), 3),
                    "token_count": len(aligned_items),
                }
            ]

    units: list[dict[str, Any]] = []
    cur_start_char = 0
    cur_first_tok = 0
    uid = unit_start_idx

    for tok_idx in range(len(spans)):
        _, s_off, e_off = spans[tok_idx]
        is_last = tok_idx == len(spans) - 1

        # Include trailing punctuation immediately following this token up to next token or end.
        next_tok_off = spans[tok_idx + 1][1] if not is_last else len(text)
        inter_text = text[e_off:next_tok_off]
        has_punct_break = any(ch in CLAUSE_BREAK_CHARS for ch in inter_text)
        has_strong_punct = any(ch in STRONG_BREAK_CHARS for ch in inter_text)

        gap_next = (
            float(aligned_items[tok_idx + 1]["start_s"]) - float(aligned_items[tok_idx]["end_s"])
            if not is_last
            else 0.0
        )
        cur_span_text = text[cur_start_char:next_tok_off].strip()
        cur_dur = float(aligned_items[tok_idx]["end_s"]) - float(aligned_items[cur_first_tok]["start_s"])
        cur_len = tok_idx - cur_first_tok + 1

        should_break = (
            is_last
            or has_strong_punct
            or (has_punct_break and cur_len >= 4)
            or (gap_next >= pause_break_s and cur_len >= 2)
            or cur_len >= max_chars
            or cur_dur >= max_duration_s
        )
        if should_break:
            # Consume trailing punctuation attached to this token, excluding leading spaces for next token.
            end_char = e_off
            while end_char < next_tok_off and not text[end_char].isspace():
                end_char += 1
            seg_text = text[cur_start_char:end_char].strip()
            if seg_text:
                st = float(aligned_items[cur_first_tok]["start_s"])
                en = max(float(aligned_items[tok_idx]["end_s"]), st + 0.04)
                units.append(
                    {
                        "unit_id": f"u_{uid:04d}",
                        "text": seg_text,
                        "start_s": round(st, 3),
                        "end_s": round(en, 3),
                        "token_count": cur_len,
                    }
                )
                uid += 1
            cur_start_char = next_tok_off
            cur_first_tok = tok_idx + 1

    return units


def run_qwen_asr_and_align(
    audio_path: str | Path,
    *,
    language: str = "Chinese",
    asr_model_id: str = "Qwen/Qwen3-ASR-0.6B",
    aligner_model_id: str = "Qwen/Qwen3-ForcedAligner-0.6B",
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    max_chunk_sec: float = 180.0,
) -> dict[str, Any]:
    """Run Qwen3-ASR 0.6B and Qwen3-ForcedAligner 0.6B sequentially to bound VRAM."""
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
    from qwen_asr.inference.utils import normalize_audio_input, split_audio_into_chunks

    torch_dtype = getattr(torch, dtype)
    audio_path = str(audio_path)
    wav = normalize_audio_input(audio_path)
    sr = 16000
    duration_s = round(len(wav) / float(sr), 3)

    chunks = split_audio_into_chunks(wav=wav, sr=sr, max_chunk_sec=max_chunk_sec)

    asr_rev = _resolve_hf_revision(asr_model_id)
    aligner_rev = _resolve_hf_revision(aligner_model_id)

    # 1. ASR pass
    with track_gpu_memory(device) as asr_load_mem:
        asr_model = Qwen3ASRModel.from_pretrained(
            asr_model_id,
            dtype=torch_dtype,
            device_map=device,
            max_inference_batch_size=8,
            max_new_tokens=1024,
        )

    chunk_inputs = [(cwav, sr) for cwav, _ in chunks]
    with track_gpu_memory(device) as asr_inf_mem:
        asr_outputs = asr_model.transcribe(
            audio=chunk_inputs,
            language=language,
            return_time_stamps=False,
        )

    del asr_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    chunk_texts = [out.text.strip() for out in asr_outputs]
    non_empty_indices = [i for i, t in enumerate(chunk_texts) if t]

    # 2. Forced alignment pass
    with track_gpu_memory(device) as align_load_mem:
        aligner = Qwen3ForcedAligner.from_pretrained(
            aligner_model_id,
            dtype=torch_dtype,
            device_map=device,
        )

    char_alignments: list[dict[str, Any]] = []
    transcript_units: list[dict[str, Any]] = []
    next_uid = 1

    with track_gpu_memory(device) as align_inf_mem:
        if non_empty_indices:
            align_audios = [(chunks[i][0], sr) for i in non_empty_indices]
            align_texts = [chunk_texts[i] for i in non_empty_indices]
            align_langs = [language] * len(non_empty_indices)
            aligned_results = aligner.align(audio=align_audios, text=align_texts, language=align_langs)

            for chunk_idx, res in zip(non_empty_indices, aligned_results):
                offset_s = float(chunks[chunk_idx][1])
                chunk_items = []
                for it in res.items:
                    st = round(float(it.start_time) + offset_s, 3)
                    en = round(max(float(it.end_time) + offset_s, st), 3)
                    row = {"text": it.text, "start_s": st, "end_s": en}
                    chunk_items.append(row)
                    char_alignments.append(row)
                chunk_units = group_aligned_text_into_units(
                    chunk_texts[chunk_idx],
                    chunk_items,
                    unit_start_idx=next_uid,
                )
                transcript_units.extend(chunk_units)
                next_uid += len(chunk_units)

    del aligner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    full_text = "".join(chunk_texts)
    raw_token_count = sum(len(_match_text_tokens_to_spans(t)) for t in chunk_texts)
    covered_s = sum(max(0.0, u["end_s"] - u["start_s"]) for u in transcript_units)

    return {
        "full_text": full_text,
        "transcript_units": transcript_units,
        "char_alignments": char_alignments,
        "model_versions": {
            "asr_model": asr_model_id,
            "asr_revision": asr_rev,
            "aligner_model": aligner_model_id,
            "aligner_revision": aligner_rev,
            "dtype": dtype,
        },
        "metrics": {
            "audio_duration_s": duration_s,
            "num_chunks": len(chunks),
            "asr_load_time_s": asr_load_mem["elapsed_s"],
            "asr_infer_time_s": asr_inf_mem["elapsed_s"],
            "asr_peak_gpu_mem_mb": max(asr_load_mem["peak_mb"], asr_inf_mem["peak_mb"]),
            "align_load_time_s": align_load_mem["elapsed_s"],
            "align_infer_time_s": align_inf_mem["elapsed_s"],
            "align_peak_gpu_mem_mb": max(align_load_mem["peak_mb"], align_inf_mem["peak_mb"]),
            "peak_rss_mb": get_peak_rss_mb(),
            "aligned_token_count": len(char_alignments),
            "expected_token_count": raw_token_count,
            "token_alignment_coverage": round(len(char_alignments) / max(1, raw_token_count), 4),
            "unit_count": len(transcript_units),
            "covered_speech_s": round(covered_s, 3),
        },
    }
