"""Paired, same-count comparison of ROI prioritization at a single camera pose."""
from __future__ import annotations

import base64
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from fastapi import HTTPException

from litegs.codec.bitstream import CodecConfig, compress_model
from litegs.codec.importance import compute_importance_scores
from litegs.scene_editor import select_3d_gaussians_from_2d_box
from litegs.trainer import render_tensors
from litegs.web.showcase import allocation


def region_metrics(ref, prediction, region):
    # Floating point RGB in [0, 1], before overlays, JPEG or resizing.
    error = np.mean((prediction - ref) ** 2, axis=2, dtype=np.float64)

    def psnr(values):
        return round(float(-10 * np.log10(max(values.mean(), 1e-12))), 4) if values.size else None

    return dict(inside_db=psnr(error[region]), outside_db=psnr(error[~region]), full_db=psnr(error))


def _png(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf).decode("ascii")


@torch.no_grad()
def compare_roi(st, vm, box, fraction):
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise HTTPException(422, "选区必须位于画面内")
    w, h = st.width, st.height
    x0, y0, x1, y1 = np.rint(np.array(box) * [w, h, w, h]).astype(int).tolist()
    if min(x1-x0, y1-y0) < 5:
        raise HTTPException(422, "请框选至少 5 × 5 像素的区域")
    region = np.zeros((h, w), dtype=bool)
    region[y0:y1, x0:x1] = True
    mask = select_3d_gaussians_from_2d_box(
        st.orig_model, st.orig_tensors, vm, st.K, w, h, tuple(box), mode="lock_roi"
    )
    if not mask.any():
        raise HTTPException(422, "未命中前景，请换个角度或扩大选区")
    if st.importance is None:
        # The edge probe may require gradients, including after editing a scene.
        with torch.enable_grad():
            st.importance = compute_importance_scores(
                st.orig_model, views=st.scene_data["train"] if st.scene_data else None,
                K=st.K, width=w, height=h, device="cuda",
            )

    def render(tensors):
        return render_tensors(tensors, vm, st.K, w, h, sh_degree=3).clamp(0, 1).cpu().numpy()

    def crop(img):
        return _png(np.rint(img[y0:y1, x0:x1] * 255).astype(np.uint8))

    ref = render(st.orig_tensors)
    variants = {}
    rows = []
    cfg = CodecConfig(mode_name="roi_trial", prune_keep_ratio=fraction, finetune_steps=0, seed=42)
    with TemporaryDirectory(prefix="litegs_trial_") as tmp:
        for key, title, priority in (("trial_a", "实验 A · 无选区", None), ("trial_b", "实验 B · 选区优先", mask)):
            path = Path(tmp) / (key + ".mesongs")
            result = compress_model(st.orig_model, path, config=cfg, importance=st.importance, roi_mask=priority)
            model = result["decoded_model"]
            tensors = model.to_torch("cuda")
            pred = render(tensors)
            size = path.stat().st_size
            indices = result["keep_mask_orig_indices"]
            error = np.abs(pred - ref).mean(axis=2)[y0:y1, x0:x1]
            heat = cv2.applyColorMap(np.minimum(255, error * 1275).astype(np.uint8), cv2.COLORMAP_INFERNO)
            rows.append(dict(
                variant_id=key, bytes=size, kept=model.num_gaussians, selected_kept=int(mask[indices].sum()),
                crop=crop(pred), heat=_png(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)),
                **region_metrics(ref, pred, region),
            ))
            variants[key] = dict(stream=path.read_bytes(), variant_id=key, label=title, model=model, tensors=tensors, disk_mb=size / 2**20,
                                 ratio=st.orig_mb * 2**20 / size, num_gaussians=model.num_gaussians, keep_mask=indices)
    st.variants.update(variants)
    return dict(scene_id=st.scene_id, ref_crop=crop(ref), box_px=[x0,y0,x1,y1], resolution=[w,h],
                allocation=allocation(st, vm, ref, mask, variants["trial_a"]["keep_mask"], variants["trial_b"]["keep_mask"]),
                selected=int(mask.sum()), source_count=st.orig_model.num_gaussians, config=result["config"],
                reference="current uncompressed model, RGB float, PSNR capped at 120 dB", rows=rows)
