"""Render side-by-side 3-strategy classroom presentation comparison demos (runs on Colab L4)."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _find_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    # Fallback via fc-match if path differs
    try:
        out = subprocess.check_output(["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True).strip()
        if out and Path(out).is_file():
            return ImageFont.truetype(out, size=size)
    except Exception:
        pass
    return ImageFont.load_default()


def _probe_nvenc() -> bool:
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        return "h264_nvenc" in res.stdout
    except Exception:
        return False


def _active_pred(preds: list[dict[str, Any]], t_s: float) -> dict[str, Any] | None:
    for p in preds:
        if float(p["start_s"]) <= t_s < float(p["end_s"]):
            return p
    return None


def _gt_speaker_at(turns: list[dict[str, Any]], t_s: float) -> list[str]:
    spks = []
    for tr in turns:
        if float(tr["start_s"]) <= t_s < float(tr["end_s"]):
            spks.append(str(tr["speaker_id"]))
    return spks


def _build_frame_face_lookup(tracks_data: dict[str, Any], identity_mapping: list[dict[str, Any]]) -> dict[int, dict[str, list[float]]]:
    """Map frame_idx -> {'A': bbox, 'B': bbox} from S3FD tracks."""
    face_to_disp = {str(m["face_id"]): str(m["display_id"]) for m in identity_mapping if m.get("face_id")}
    frame_w = int(tracks_data.get("frame_width", 1280) or 1280)
    by_frame: dict[int, dict[str, list[float]]] = {}
    for tr in tracks_data.get("tracks", []):
        fid = str(tr["face_id"])
        disp = face_to_disp.get(fid)
        if disp not in ("A", "B"):
            cx = float(tr.get("median_cx_px", frame_w * 0.5))
            disp = "A" if cx < 0.5 * frame_w else "B"
        for fidx, bbox in zip(tr.get("frames", []), tr.get("bboxes", [])):
            by_frame.setdefault(int(fidx), {})[disp] = [float(v) for v in bbox]
    return by_frame


def render_single_demo(spec: dict[str, Any], out_mp4: Path, *, use_nvenc: bool) -> dict[str, Any]:
    ref = json.loads(Path(spec["reference_path"]).read_text(encoding="utf-8"))
    bundle = json.loads(Path(spec["pred_bundle_path"]).read_text(encoding="utf-8"))
    tracks_data = json.loads(Path(spec["tracks_json_path"]).read_text(encoding="utf-8"))

    video_path = Path(spec["video_path"])
    audio_path = Path(spec["audio_path"])
    start_s = float(spec["start_s"])
    end_s = float(spec["end_s"])
    dur_s = max(1.0, end_s - start_s)

    fps = int(round(float(ref.get("fps", 25.0))))
    f_start = max(0, int(round(start_s * fps)))
    f_end = int(round(end_s * fps))

    pa_preds = bundle["strategies"]["pure_audio"]["predictions"]
    fx_preds = bundle["strategies"]["fixed_fusion"]["predictions"]
    dy_preds = bundle["strategies"]["dynamic_fusion"]["predictions"]
    sync_cs = bundle.get("sync_summary", {})
    face_lookup = _build_frame_face_lookup(tracks_data, bundle.get("identity_mapping", []))
    turns = ref.get("turns", [])
    highlight_set = set(spec.get("highlight_units", []))

    font_title = _find_cjk_font(22)
    font_hud = _find_cjk_font(19)
    font_row = _find_cjk_font(26)
    font_badge = _find_cjk_font(22)

    out_w, out_h = 1280, 900  # 720p video + 180px 3-strategy comparison dock
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    v_codec_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", str(fps),
        "-i", "-",
        "-ss", f"{start_s:.3f}",
        "-t", f"{dur_s:.3f}",
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        *v_codec_args,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        str(out_mp4),
        "-loglevel", "error",
    ]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # RGB colors for PIL (converted to BGR at end)
    COL_A = (70, 195, 255)      # Cyan/Sky blue
    COL_B = (255, 175, 65)      # Warm Amber
    COL_UNK = (180, 180, 180)
    COL_OK = (80, 220, 120)
    COL_ERR = (255, 95, 95)

    frames_written = 0
    fidx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or fidx >= f_end:
                break
            if fidx < f_start:
                fidx += 1
                continue

            if frame.shape[1] != 1280 or frame.shape[0] != 720:
                frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

            t_s = fidx / float(fps)
            p_pa = _active_pred(pa_preds, t_s)
            p_fx = _active_pred(fx_preds, t_s)
            p_dy = _active_pred(dy_preds, t_s)
            gt_spks = _gt_speaker_at(turns, t_s)

            # Compose 1280x900 canvas
            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            canvas[:720, :, :] = frame
            canvas[720:, :, :] = (20, 22, 28)  # Dark slate dock in BGR

            # Draw face bounding boxes on video area
            faces = face_lookup.get(fidx, {})
            dy_disp = p_dy["display_id"] if p_dy else None
            for disp, col_rgb in (("A", COL_A), ("B", COL_B)):
                if disp in faces:
                    x1, y1, x2, y2 = [int(round(v)) for v in faces[disp]]
                    is_spk = (dy_disp == disp)
                    thick = 4 if is_spk else 2
                    col_bgr = (col_rgb[2], col_rgb[1], col_rgb[0])
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col_bgr, thick)

            # Convert to PIL RGB for crisp Noto CJK text & translucent HUD
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")

            # Top HUD bar
            draw.rectangle([0, 0, 1280, 44], fill=(12, 14, 20, 195))
            draw.text((16, 10), spec["title"], font=font_title, fill=(245, 245, 250))

            w_av_val = float(p_dy["visual_weight"]) if p_dy else 0.0
            sync_c = float(p_dy["factors"]["sync_confidence"]) if p_dy else float(sync_cs.get("sync_confidence", 0.0))
            lag_v = p_dy["factors"].get("best_lag_s") if p_dy else sync_cs.get("best_lag_s")
            lag_str = f"{lag_v:+.2f}s" if lag_v is not None else "n/a"
            hud_right = f"t={t_s:5.1f}s | 同步度={sync_c:.2f} (lag={lag_str}) | 动态w_av={w_av_val:.2f}"
            draw.text((710, 12), hud_right, font=font_hud, fill=(210, 230, 255))

            # Face speaker tag pills
            for disp, col_rgb in (("A", COL_A), ("B", COL_B)):
                if disp in faces:
                    x1, y1, _, _ = [int(round(v)) for v in faces[disp]]
                    draw.rectangle([max(4, x1), max(48, y1 - 30), max(4, x1) + 74, max(48, y1 - 2)], fill=(15, 18, 25, 210))
                    draw.text((max(10, x1 + 8), max(50, y1 - 28)), f"说话人{disp}", font=font_hud, fill=col_rgb)

            # Bottom 3-row live subtitle comparison dock
            draw.line([(0, 720), (1280, 720)], fill=(70, 80, 95), width=2)
            rows_meta = [
                ("纯音频基线", p_pa, 730, (165, 175, 190)),
                ("固定融合", p_fx, 786, (235, 185, 110)),
                ("动态融合", p_dy, 842, (120, 225, 175)),
            ]
            gt_label = "/".join(gt_spks) if gt_spks else "静默"
            draw.text((1085, 724), f"真值: {gt_label}", font=font_hud, fill=(200, 205, 215))

            for label, pred, ry, lbl_col in rows_meta:
                draw.rounded_rectangle([14, ry, 148, ry + 42], radius=6, fill=(38, 44, 56))
                draw.text((24, ry + 8), label, font=font_badge, fill=lbl_col)

                if pred is None:
                    draw.text((166, ry + 9), "（当前无对齐字幕单元）", font=font_row, fill=(115, 120, 130))
                    continue

                disp = str(pred["display_id"])
                txt = str(pred["text"])
                uid = str(pred["unit_id"])
                badge_col = COL_A if disp == "A" else (COL_B if disp == "B" else COL_UNK)

                is_hi = uid in highlight_set
                if is_hi:
                    draw.rounded_rectangle([156, ry - 2, 1068, ry + 44], radius=6, fill=(45, 52, 70))

                draw.rounded_rectangle([162, ry + 2, 222, ry + 40], radius=6, fill=badge_col)
                draw.text((173, ry + 8), f"[{disp}]", font=font_badge, fill=(15, 18, 24))
                draw.text((236, ry + 6), txt[:32], font=font_row, fill=(248, 248, 252))

                # Right-side status badge (GT check + weight/fallback)
                if len(gt_spks) == 1:
                    ok_flag = disp == gt_spks[0]
                    st_txt = "✓ 对" if ok_flag else "✗ 错"
                    st_col = COL_OK if ok_flag else COL_ERR
                elif len(gt_spks) > 1:
                    st_txt = "重叠"
                    st_col = (240, 210, 100)
                else:
                    st_txt = "边沿"
                    st_col = (160, 165, 175)

                w_str = f"w={float(pred['visual_weight']):.2f}"
                fb = pred.get("fallback_reason")
                if label == "动态融合" and fb == "face_occluded_or_missing":
                    w_str = "遮挡回退"
                elif label == "动态融合" and fb == "av_desync_or_low_activity":
                    w_str = "失同步回退"
                draw.text((1085, ry + 9), f"{st_txt} | {w_str}", font=font_hud, fill=st_col)

            out_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            proc.stdin.write(out_bgr.tobytes())
            frames_written += 1
            fidx += 1
    finally:
        cap.release()
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=120)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed for {out_mp4} (rc={rc}): {stderr_bytes.decode(errors='replace')}")

    return {
        "demo_id": spec["demo_id"],
        "out_mp4": str(out_mp4),
        "frames_written": frames_written,
        "duration_s": round(frames_written / float(fps), 2),
        "encoder": "h264_nvenc" if use_nvenc else "libx264",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 04 side-by-side comparison demos.")
    parser.add_argument("--spec", type=Path, default=Path("outputs/stage04_exp/demo_render_spec.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/stage04_exp/demos"))
    args = parser.parse_args()

    spec_doc = json.loads(args.spec.read_text(encoding="utf-8"))
    demos = spec_doc.get("demos", [])
    use_nvenc = _probe_nvenc()
    print(f"[render-demos] count={len(demos)} use_nvenc={use_nvenc}", flush=True)

    results = []
    for d in demos:
        out_mp4 = args.out_dir / f"{d['demo_id']}.mp4"
        print(f"[render-demos] rendering {out_mp4} [{d['start_s']}s - {d['end_s']}s]...", flush=True)
        try:
            res = render_single_demo(d, out_mp4, use_nvenc=use_nvenc)
        except Exception as exc:
            if use_nvenc:
                print(f"[render-demos] nvenc failed ({exc}), falling back to libx264...", flush=True)
                res = render_single_demo(d, out_mp4, use_nvenc=False)
            else:
                raise
        results.append(res)
        print(f"[render-demos] saved {out_mp4} ({res['frames_written']} frames, {res['duration_s']}s)", flush=True)

    summary_p = args.out_dir / "render_summary.json"
    summary_p.write_text(json.dumps({"demos": results}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
