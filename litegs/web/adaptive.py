"""Rate-bounded ROI refinement using a rendered residual and measured background error."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
from fastapi import HTTPException
from gsplat import rasterization
import numpy as np
import torch

from litegs.codec.bitstream import CodecConfig, compress_model
from litegs.codec.importance import compute_importance_scores
from litegs.scene_editor import select_3d_gaussians_from_2d_box
from litegs.trainer import render_tensors
from litegs.web.roi_trial import _png, region_metrics
from litegs.web.showcase import allocation


@torch.enable_grad()
def residual_priority(st, vm, weights):
    """Backproject per-pixel squared error via the alpha-compositing Jacobian."""
    t = st.orig_tensors
    probe = torch.ones_like(t["means"], requires_grad=True)
    rgb, _, _ = rasterization(
        means=t["means"], quats=t["quats"], scales=t["scales"].exp(),
        opacities=t["opacities"].sigmoid(), colors=probe, viewmats=vm[None], Ks=st.K[None],
        width=st.width, height=st.height, sh_degree=None, packed=False, render_mode="RGB",
    )
    objective = (rgb[0, :, :, 0] * torch.as_tensor(weights, device=vm.device)).sum()
    return torch.autograd.grad(objective, probe)[0][:, 0].detach().cpu().numpy()


def choose(rows, limit, tolerance):
    """The unmodified anchor is always eligible. Never consult held-out scores here."""
    anchor = rows[0]
    for row in rows:
        loss = 0.0 if anchor["outside_db"] is None else anchor["outside_db"] - row["outside_db"]
        row["eligible"] = row["bytes"] <= limit and loss <= tolerance + 1e-8
    return max((r for r in rows if r["eligible"]), key=lambda r: (r["inside_db"], -r["bytes"]))


def reselect(st, trial_id, tolerance):
    """Reuse only this scene's last interactive trial. Keep the exported B in sync."""
    cache = st.refinement
    if cache is None or cache["id"] != trial_id:
        raise HTTPException(409, "底稿或选区已更换，请重新框选对照")
    rows = cache["rows"]
    best = choose(rows, rows[0]["bytes"], tolerance)
    st.variants["rate_c"] = dict(cache["models"][best["key"]], variant_id="rate_c", label="自适应保护")
    return dict(selected=best["key"], eligible=[r["key"] for r in rows if r["eligible"]])


@torch.no_grad()
def refine(st, vm, req, *, use_residual=True, shared_controls=None):
    box = req.box_norm
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise HTTPException(422, "选区超出图像")
    w, h = st.width, st.height
    x, y, u, v = np.rint(np.array(box) * [w, h, w, h]).astype(int).tolist()
    if min(u-x, v-y) < 5 or (u-x)*(v-y) > .9*w*h:
        raise HTTPException(422, "请保留一部分背景，选区至少 5 × 5 像素")
    region = np.zeros((h, w), bool)
    region[y:v, x:u] = True
    mask = select_3d_gaussians_from_2d_box(st.orig_model, st.orig_tensors, vm, st.K, w, h,
                                            tuple(box), mode="lock_roi")
    if not mask.any():
        raise HTTPException(422, "未命中前景，请扩大选区")
    if st.importance is None:
        with torch.enable_grad():
            st.importance = compute_importance_scores(
                st.orig_model, views=st.scene_data["train"] if st.scene_data else None,
                K=st.K, width=w, height=h, device="cuda")
    cfg = CodecConfig(mode_name="residual", prune_keep_ratio=req.fraction, seed=42, finetune_steps=0)
    n = st.orig_model.num_gaussians

    def render(t, camera=vm):
        return render_tensors(t, camera, st.K, w, h).clamp(0, 1)

    def crop(a):
        return _png(np.rint(a[y:v, x:u]*255).astype(np.uint8))

    source = render(st.orig_tensors).cpu().numpy()
    rows, models = [], {}
    with TemporaryDirectory(prefix="litegs_rate_") as tmp:
        def measure(key, locked, limit=None):
            # For paired offline ablations, reuse the exact same anchor and
            # full-priority files within one scene, pose, box and budget.
            shared = shared_controls is not None and key in ("edge", "100")
            if shared and key in shared_controls:
                row, models[key], pred = shared_controls[key]
                rows.append(row.copy())
                return pred
            path = Path(tmp) / (key + ".mesongs")
            config = cfg
            imp = st.importance
            priority = locked
            if key not in ("edge", "100"):
                # Promote only missing splats. Avoid triggering the global high-bit
                # tier for all high-salience blocks when repairing a small patch.
                score = imp.score_ours.copy()
                score[locked] = score.max() + 1
                imp = replace(imp, score_ours=score)
                priority = None
            for attempt in range(4):
                result = compress_model(st.orig_model, path, config=config, importance=imp,
                                        roi_mask=priority, device="cuda")
                size = path.stat().st_size
                if limit is None or size <= limit:
                    break
                config = replace(config, prune_keep_ratio=result["kept_gaussians"]/n * limit/size * .996)
            model = result["decoded_model"]
            tensors = model.to_torch("cuda")
            pred = render(tensors).cpu().numpy()
            diff = np.abs(source-pred).mean(axis=2)[y:v,x:u]
            heat = cv2.applyColorMap(np.minimum(255, diff*1275).astype(np.uint8), cv2.COLORMAP_INFERNO)
            indices = result["keep_mask_orig_indices"]
            rows.append(dict(key=key, bytes=size, attempts=attempt+1, kept=model.num_gaussians,
                             requested=int(locked.sum()) if locked is not None else 0,
                             selected_kept=int(mask[indices].sum()), crop=crop(pred),
                             heat=_png(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)), **region_metrics(source, pred, region)))
            models[key] = dict(model=model, tensors=tensors, disk_mb=size/2**20, ratio=st.orig_mb*2**20/size,
                               num_gaussians=model.num_gaussians, keep_mask=indices, stream=path.read_bytes())
            if shared:
                shared_controls[key] = (rows[-1].copy(), models[key], pred)
            return pred

        anchor = measure("edge", None)
        limit = rows[0]["bytes"]
        # The visibility-only alternative is used in the offline ablation.
        weights = region * ((source-anchor)**2).mean(axis=2) if use_residual else region.astype(np.float32)
        sal = residual_priority(st, vm, weights)
        missing = mask.copy()
        missing[models["edge"]["keep_mask"]] = False
        ids = np.flatnonzero(missing & (sal > 0))
        ids = ids[np.argsort(-sal[ids], kind="stable")]
        for pct in (5, 15, 35):
            if not len(ids):
                break
            locked = np.zeros_like(mask)
            locked[ids[:max(1, round(len(ids)*pct/100))]] = True
            measure(str(pct), locked, limit)
        measure("100", mask, limit)
    best = choose(rows, limit, req.tolerance)
    # Only after selection, evaluate the other camera views against their real images.
    tests = [(i,t) for i,t in enumerate(st.scene_data["test"]) if i != req.view_idx] if (
        st.scene_data and st.orig_model is st.base_orig_model) else []
    display = [("edge","rate_a","边缘基准"), ("100","rate_b","全区优先"), (best["key"],"rate_c","自适应保护")]
    for key, _, _ in display:
        row = next(r for r in rows if r["key"] == key)
        if "test_db" in row:
            continue
        scores = []
        for _, test in tests:
            mse = (render(models[key]["tensors"], test["viewmat"])-test["image"]).square().mean()
            scores.append(float(-10*torch.log10(mse.clamp_min(1e-12))))
        row["test_db"] = round(float(np.mean(scores)), 4) if scores else None
    for key, vid, label in display:
        st.variants[vid] = dict(models[key], variant_id=vid, label=label)
    st.refinement = None
    trial_id = None
    if getattr(req, "interactive", False):
        trial_id = uuid4().hex
        stats = []
        for row in rows:
            row["allocation"] = allocation(st, vm, source, mask, models["edge"]["keep_mask"],
                                           models[row["key"]]["keep_mask"])
            stats.append({k: row[k] for k in ("key", "inside_db", "outside_db", "bytes")})
        st.refinement = dict(id=trial_id, rows=stats, models=models)
    return dict(trial_id=trial_id, choices=rows, selected=best["key"], limit=limit, roi_count=int(mask.sum()), missing_visible=len(ids), ref_crop=crop(source),
                box_px=[x,y,u,v], test_views=[i for i,_ in tests], params=req.model_dump(),
                source_count=n, config=asdict(cfg))
