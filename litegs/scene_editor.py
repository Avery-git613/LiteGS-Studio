"""Interactive 3DGS scene editor: SOR floater removal, depth-gated 2D->3D box selection, and 3D spatial pins."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
import torch
from gsplat import rasterization

from litegs.ply_io import GaussianModel


def clean_floaters_sor(
    model: GaussianModel,
    k: int = 16,
    std_ratio: float = 2.1,
    min_opa_prob: float = 0.025,
) -> tuple[GaussianModel, np.ndarray, dict]:
    """Remove isolated spatial floaters and near-transparent ghost Gaussians via k-NN Statistical Outlier Removal."""
    n = model.num_gaussians
    if n <= 32:
        idx = np.arange(n, dtype=np.int64)
        return model, idx, {"before_n": n, "after_n": n, "removed_n": 0, "removed_pct": 0.0}

    k_eff = min(k + 1, n)
    tree = cKDTree(model.means)
    dists, _ = tree.query(model.means, k=k_eff, workers=-1)
    d_mean = dists[:, 1:].mean(axis=1).astype(np.float64)

    med = float(np.median(d_mean))
    mad = float(np.median(np.abs(d_mean - med)))
    robust_sigma = max(1.4826 * mad, float(np.std(d_mean)) * 0.25, 1e-6)
    dist_thresh = med + std_ratio * robust_sigma

    opa_prob = 1.0 / (1.0 + np.exp(-np.clip(model.opacities.astype(np.float64), -12.0, 12.0)))
    keep_mask = (d_mean <= dist_thresh) & (opa_prob >= min_opa_prob)

    # Safety clamp: never strip more than 45% of Gaussians in automated floater cleaning
    min_keep = max(int(np.ceil(n * 0.55)), min(64, n))
    if int(keep_mask.sum()) < min_keep:
        # Score by inverse normalized distance * opacity and keep top 55%
        score = opa_prob / np.maximum(d_mean, 1e-6)
        top_idx = np.argpartition(score, n - min_keep)[n - min_keep :]
        keep_mask = np.zeros((n,), dtype=bool)
        keep_mask[top_idx] = True

    keep_idx = np.sort(np.where(keep_mask)[0]).astype(np.int64)
    cleaned = model.subset(keep_idx)
    removed_n = int(n - len(keep_idx))
    info = {
        "before_n": int(n),
        "after_n": int(len(keep_idx)),
        "removed_n": removed_n,
        "removed_pct": round(100.0 * removed_n / max(n, 1), 2),
    }
    return cleaned, keep_idx, info


@torch.no_grad()
def render_expected_depth(
    tensors: dict[str, torch.Tensor],
    viewmat: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Render per-pixel alpha-blended expected surface depth (ED) and accumulated opacity via gsplat."""
    renders, alphas, _ = rasterization(
        means=tensors["means"],
        quats=tensors["quats"],
        scales=torch.exp(tensors["scales"]),
        opacities=torch.sigmoid(tensors["opacities"]),
        colors=tensors["sh0"],
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=0,
        packed=False,
        render_mode="RGB+ED",
    )
    ed_hw = renders[0, :, :, 3].detach().cpu().numpy().astype(np.float32)
    alpha_hw = alphas[0, :, :, 0].detach().cpu().numpy().astype(np.float32)
    return ed_hw, alpha_hw


def select_3d_gaussians_from_2d_box(
    model: GaussianModel,
    tensors: dict[str, torch.Tensor],
    viewmat: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    box_norm: tuple[float, float, float, float],
    mode: str = "lock_roi",
) -> np.ndarray:
    """Project a user 2D viewport rectangle (x0,y0,x1,y1 in [0,1]) into depth-gated 3D Gaussian indices.

    Modes:
      - 'lock_roi': Selects visible surface Gaussians projected into the box with depth occlusion gating.
      - 'crop_subject': Estimates the 3D subject bounding ellipsoid centered on the foreground depth cluster
        so the entire 3D object (front & back) is kept while surrounding table/room clutter is removed.
      - 'erase_box': Selects depth-gated foreground Gaussians inside the box for deletion.
    """
    n = model.num_gaussians
    if n == 0:
        return np.zeros((0,), dtype=bool)

    x0, y0, x1, y1 = [float(np.clip(v, 0.0, 1.0)) for v in box_norm]
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    u0, u1 = int(round(x0 * width)), int(round(x1 * width))
    v0, v1 = int(round(y0 * height)), int(round(y1 * height))
    u0, u1 = max(0, min(u0, width - 2)), max(u0 + 2, min(u1, width - 1))
    v0, v1 = max(0, min(v0, height - 2)), max(v0 + 2, min(v1, height - 1))

    vm_np = viewmat.detach().cpu().numpy().astype(np.float64)
    K_np = K.detach().cpu().numpy().astype(np.float64)
    R = vm_np[:3, :3]
    t = vm_np[:3, 3]
    xc = model.means.astype(np.float64) @ R.T + t[None, :]
    zc = xc[:, 2]
    fx, fy, cx, cy = K_np[0, 0], K_np[1, 1], K_np[0, 2], K_np[1, 2]
    u = fx * (xc[:, 0] / np.maximum(zc, 1e-4)) + cx
    v = fy * (xc[:, 1] / np.maximum(zc, 1e-4)) + cy

    in_rect = (zc > 0.05) & (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
    if int(in_rect.sum()) == 0:
        return np.zeros((n,), dtype=bool)

    ed_hw, alpha_hw = render_expected_depth(tensors, viewmat, K, width, height)
    ed_patch = ed_hw[v0 : v1 + 1, u0 : u1 + 1]
    alpha_patch = alpha_hw[v0 : v1 + 1, u0 : u1 + 1]
    valid_ed = ed_patch[(alpha_patch > 0.15) & np.isfinite(ed_patch) & (ed_patch > 0.05)]

    center = model.means.mean(axis=0)
    scene_rad = float(np.percentile(np.linalg.norm(model.means - center[None, :], axis=1), 90))
    scene_rad = max(scene_rad, 0.25)

    if valid_ed.size >= 8:
        ed_p10 = float(np.percentile(valid_ed, 10))
        ed_med = float(np.median(valid_ed))
        u_int = np.clip(np.rint(u).astype(np.int32), 0, width - 1)
        v_int = np.clip(np.rint(v).astype(np.int32), 0, height - 1)
        pix_ed = ed_hw[v_int, u_int]
        pix_alpha = alpha_hw[v_int, u_int]
        ref_ed = np.where(pix_alpha > 0.15, pix_ed, ed_med)
        tol_front = max(0.08 * scene_rad, 0.12 * ed_med)
        tol_back = max(0.14 * scene_rad, 0.18 * ed_med)
        fg_mask = in_rect & (zc >= (ed_p10 - tol_front)) & (zc <= (ref_ed + tol_back))
    else:
        fg_mask = in_rect

    if int(fg_mask.sum()) < min(24, int(in_rect.sum())):
        rect_idx = np.where(in_rect)[0]
        k_sub = min(len(rect_idx), max(32, int(len(rect_idx) * 0.5)))
        near_sub = rect_idx[np.argsort(zc[rect_idx])[:k_sub]]
        fg_mask = np.zeros((n,), dtype=bool)
        fg_mask[near_sub] = True

    if mode in ("lock_roi", "erase_box"):
        return fg_mask

    if mode == "crop_subject":
        fg_pts = model.means[fg_mask]
        fg_center = np.median(fg_pts, axis=0)
        z_med = float(np.median(zc[fg_mask]))
        rx = max(0.58 * (u1 - u0) * z_med / max(fx, 1.0), 0.12 * scene_rad)
        ry = max(0.58 * (v1 - v0) * z_med / max(fy, 1.0), 0.12 * scene_rad)
        rz = max(rx, ry) * 1.15
        # Local camera axes rotated back to world space so the bounding ellipsoid aligns with camera framing
        diff_w = model.means - fg_center[None, :]
        diff_c = diff_w @ R.T
        norm_ell = (diff_c[:, 0] / rx) ** 2 + (diff_c[:, 1] / ry) ** 2 + (diff_c[:, 2] / rz) ** 2
        subj_mask = (norm_ell <= 1.25) | fg_mask
        return subj_mask

    raise ValueError(f"Unsupported 2D->3D selection mode: {mode}")


def pick_3d_surface_anchor(
    model: GaussianModel,
    tensors: dict[str, torch.Tensor],
    viewmat: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    u_norm: float,
    v_norm: float,
) -> dict:
    """Pick an exact 3D world point on the splat surface from a normalized 2D viewport click."""
    u_px = int(np.clip(round(u_norm * width), 0, width - 1))
    v_px = int(np.clip(round(v_norm * height), 0, height - 1))
    ed_hw, alpha_hw = render_expected_depth(tensors, viewmat, K, width, height)

    x0, x1 = max(0, u_px - 3), min(width, u_px + 4)
    y0, y1 = max(0, v_px - 3), min(height, v_px + 4)
    win_d = ed_hw[y0:y1, x0:x1]
    win_a = alpha_hw[y0:y1, x0:x1]
    valid = win_d[(win_a > 0.1) & np.isfinite(win_d) & (win_d > 0.05)]
    if valid.size > 0:
        d = float(np.median(valid))
    else:
        valid_all = ed_hw[(alpha_hw > 0.1) & np.isfinite(ed_hw) & (ed_hw > 0.05)]
        d = float(np.median(valid_all)) if valid_all.size > 0 else 2.0

    K_np = K.detach().cpu().numpy().astype(np.float64)
    vm_np = viewmat.detach().cpu().numpy().astype(np.float64)
    fx, fy, cx, cy = K_np[0, 0], K_np[1, 1], K_np[0, 2], K_np[1, 2]
    xc = np.array([(u_px - cx) * d / max(fx, 1.0), (v_px - cy) * d / max(fy, 1.0), d], dtype=np.float64)
    R = vm_np[:3, :3]
    t = vm_np[:3, 3]
    xw = R.T @ (xc - t)

    # Gentle snap toward nearest Gaussian center so the pin clings naturally to geometry
    if model.num_gaussians > 0:
        dists = np.linalg.norm(model.means - xw[None, :], axis=1)
        nearest = model.means[int(np.argmin(dists))].astype(np.float64)
        xw = 0.7 * xw + 0.3 * nearest

    return {"xyz": [round(float(v), 5) for v in xw], "depth": round(d, 4)}


def project_3d_pins(pins: list[dict], viewmat_np: np.ndarray, K_np: np.ndarray, width: int, height: int) -> list[dict]:
    """Project stored 3D spatial pins into normalized viewport coordinates for the current camera."""
    out = []
    R = viewmat_np[:3, :3]
    t = viewmat_np[:3, 3]
    fx, fy, cx, cy = float(K_np[0, 0]), float(K_np[1, 1]), float(K_np[0, 2]), float(K_np[1, 2])
    for pin in pins:
        xw = np.array(pin["xyz"], dtype=np.float64)
        xc = R @ xw + t
        z = float(xc[2])
        if z <= 0.05:
            out.append({**pin, "visible": False, "u_norm": -1.0, "v_norm": -1.0})
            continue
        u = (fx * (xc[0] / z) + cx) / max(width, 1)
        v = (fy * (xc[1] / z) + cy) / max(height, 1)
        vis = -0.05 <= u <= 1.05 and -0.05 <= v <= 1.05
        out.append({**pin, "visible": bool(vis), "u_norm": round(float(u), 4), "v_norm": round(float(v), 4)})
    return out
