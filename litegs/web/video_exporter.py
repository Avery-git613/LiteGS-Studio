"""Split-curtain 3DGS orbital & keyframe fly-through video (MP4) and animated GIF showcase exporter."""

from __future__ import annotations

from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from litegs.trainer import render_tensors


def _load_cn_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]:
        p = Path(cand)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _interpolate_poses(keyframes: list[dict] | None, num_frames: int) -> list[tuple[float, float, float, float, float, int]]:
    """Build smooth camera parameter trajectory across user keyframes or default orbital sweep."""
    traj = []
    if keyframes and len(keyframes) >= 2:
        kfs = keyframes
        segs = len(kfs) - 1
        for i in range(num_frames):
            t_glob = i / max(num_frames - 1, 1) * segs
            s_idx = min(int(t_glob), segs - 1)
            u = t_glob - s_idx
            s = 0.5 - 0.5 * np.cos(np.pi * u)
            a, b = kfs[s_idx], kfs[s_idx + 1]
            yaw = float(a.get("yaw_deg", 0.0)) * (1 - s) + float(b.get("yaw_deg", 0.0)) * s
            pitch = float(a.get("pitch_deg", 0.0)) * (1 - s) + float(b.get("pitch_deg", 0.0)) * s
            zoom = float(a.get("zoom", 1.0)) * (1 - s) + float(b.get("zoom", 1.0)) * s
            px = float(a.get("pan_x", 0.0)) * (1 - s) + float(b.get("pan_x", 0.0)) * s
            py = float(a.get("pan_y", 0.0)) * (1 - s) + float(b.get("pan_y", 0.0)) * s
            vidx = int(a.get("view_idx", 0))
            traj.append((yaw, pitch, zoom, px, py, vidx))
    else:
        vidx = int(keyframes[0].get("view_idx", 0)) if keyframes else 0
        for i in range(num_frames):
            ph = 2.0 * np.pi * (i / max(num_frames, 1))
            yaw = 26.0 * np.sin(ph)
            pitch = 8.0 * np.sin(2.0 * ph) - 2.0
            zoom = 1.08 + 0.34 * (0.5 - 0.5 * np.cos(ph))
            traj.append((yaw, pitch, zoom, 0.0, 0.0, vidx))
    return traj


def export_split_curtain_turntable(
    st,
    left_variant: str,
    right_variant: str,
    keyframes: list[dict] | None,
    out_mp4_path: str | Path,
    out_gif_path: str | Path,
    pose_fn,
    num_frames: int = 54,
    fps: int = 18,
) -> dict:
    """Render synchronized dual-variant 3D trajectory with sweeping split-curtain and export MP4 + GIF."""
    t0 = time.perf_counter()
    lv = st.variants.get(left_variant) or st.variants["orig"]
    rv = st.variants.get(right_variant) or st.variants.get("ours_full") or st.variants["orig"]

    w0, h0 = int(st.width), int(st.height)
    max_w = 640
    scale_f = min(1.0, max_w / max(w0, 1))
    w = max(64, (int(round(w0 * scale_f)) // 2) * 2)
    h = max(64, (int(round(h0 * scale_f)) // 2) * 2)

    K_scaled = st.K.clone()
    K_scaled[0, :] *= float(w) / float(w0)
    K_scaled[1, :] *= float(h) / float(h0)

    font_sm = _load_cn_font(max(12, min(15, h // 28)))
    traj = _interpolate_poses(keyframes, num_frames)

    frames_rgb: list[np.ndarray] = []
    for f_idx, (yaw, pitch, zoom, px, py, vidx) in enumerate(traj):
        vm = pose_fn(st, yaw, pitch, zoom, px, py, vidx)
        with torch.no_grad():
            l_img = (render_tensors(lv["tensors"], vm, K_scaled, w, h, sh_degree=3).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            r_img = (render_tensors(rv["tensors"], vm, K_scaled, w, h, sh_degree=3).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        curtain = 0.5 + 0.34 * np.sin(2.0 * np.pi * (f_idx / max(num_frames, 1)))
        cx = int(np.clip(round(curtain * w), 10, w - 10))
        comp = l_img.copy()
        comp[:, cx:, :] = r_img[:, cx:, :]

        pil_im = Image.fromarray(comp)
        draw = ImageDraw.Draw(pil_im, "RGBA")
        draw.rectangle([0, 0, w, 28], fill=(7, 11, 20, 195))
        draw.line([(cx, 28), (cx, h)], fill=(56, 189, 248, 255), width=2)
        draw.ellipse([cx - 10, h // 2 - 10, cx + 10, h // 2 + 10], fill=(2, 132, 199, 235), outline=(255, 255, 255, 255), width=2)
        left_txt = f"左: {lv['label'][:24]}"
        right_txt = f"右: {rv['label'][:26]}"
        draw.text((8, 5), left_txt, font=font_sm, fill=(226, 232, 240, 255))
        draw.text((w // 2 + 6, 5), right_txt, font=font_sm, fill=(56, 189, 248, 255))
        frames_rgb.append(np.array(pil_im, dtype=np.uint8))

    out_mp4 = Path(out_mp4_path)
    out_gif = Path(out_gif_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if vw.isOpened():
        try:
            for fr in frames_rgb:
                vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        finally:
            vw.release()

    # Adaptive palette GIF capped at <= 520px width for crisp playback under ~2.2 MB
    gif_w = min(w, 500)
    gif_h = max(64, int(round(h * (gif_w / float(w)))))
    gif_frames = []
    for fr in frames_rgb[::2]:  # ~9 fps keeps GIF compact while smooth
        im = Image.fromarray(fr)
        if gif_w != w:
            im = im.resize((gif_w, gif_h), Image.Resampling.BILINEAR)
        gif_frames.append(im.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    if gif_frames:
        gif_frames[0].save(
            out_gif,
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(round(1000.0 / (fps / 2.0))),
            loop=0,
            optimize=True,
        )

    return {
        "mp4_path": str(out_mp4),
        "mp4_kb": round(out_mp4.stat().st_size / 1024.0, 1) if out_mp4.exists() else 0.0,
        "gif_path": str(out_gif),
        "gif_kb": round(out_gif.stat().st_size / 1024.0, 1) if out_gif.exists() else 0.0,
        "num_frames": len(frames_rgb),
        "width": w,
        "height": h,
        "render_time_s": round(time.perf_counter() - t0, 2),
    }
