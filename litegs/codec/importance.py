"""Importance scoring for 3DGS pruning: Vanilla MesonGS and Edge-Curvature Protection."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from gsplat import rasterization


@dataclass
class ImportanceResult:
    """Per-Gaussian importance breakdown for pruning and edge-aware quantization."""

    w_view: np.ndarray        # (N,) view-dependent cumulative transmittance * alpha
    w_edge: np.ndarray        # (N,) transmission-weighted 2D image edge salience
    curvature: np.ndarray     # (N,) 3D local k-NN surface curvature ratio
    vol_norm: np.ndarray      # (N,) normalized 3D Gaussian volume in (0, 1]
    eta_salience: np.ndarray  # (N,) combined high-freq salience in [0, 1]
    score_vanilla: np.ndarray # (N,) MesonGS (ECCV'24) importance score
    score_ours: np.ndarray    # (N,) Edge- & curvature-protected importance score


def compute_image_edge_map(img_rgb_hwc: torch.Tensor) -> torch.Tensor:
    """Compute normalized Scharr gradient magnitude map [H, W] in [0, 1]."""
    img_u8 = (torch.clamp(img_rgb_hwc, 0.0, 1.0).detach().cpu().numpy() * 255.0).astype(np.uint8)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    q98 = float(np.quantile(mag, 0.98)) if mag.size > 0 else 1.0
    mag_norm = np.clip(mag / max(q98, 1e-6), 0.0, 1.0)
    return torch.tensor(mag_norm, dtype=torch.float32, device=img_rgb_hwc.device)


def compute_3d_curvature(xyz: np.ndarray, k: int = 16) -> np.ndarray:
    """Compute intrinsic local surface variation lambda_1 / (lambda_1 + lambda_2 + lambda_3) via k-NN PCA."""
    n = len(xyz)
    if n <= 4:
        return np.zeros((n,), dtype=np.float32)
    k_eff = min(k + 1, n)
    tree = cKDTree(xyz)
    _, idxs = tree.query(xyz, k=k_eff, workers=-1)
    nbrs = xyz[idxs[:, 1:]]  # (N, k, 3)
    centered = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / max(k_eff - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)  # ascending: eigvals[:, 0] <= eigvals[:, 1] <= eigvals[:, 2]
    eigvals = np.maximum(eigvals, 0.0)
    denom = eigvals.sum(axis=1) + 1e-8
    curv = eigvals[:, 0] / denom
    return curv.astype(np.float32)


def compute_importance_scores(
    model,
    views: list[dict] | None = None,
    K: torch.Tensor | None = None,
    width: int | None = None,
    height: int | None = None,
    gamma: float = 0.5,
    alpha_edge: float = 0.65,
    alpha_curv: float = 0.35,
    beta_edge: float = 0.90,
    beta_curv: float = 0.45,
    device: torch.device | str = "cuda",
) -> ImportanceResult:
    """Compute Vanilla MesonGS and Edge-Curvature-protected importance scores.

    Uses a dual-channel gradient probe through gsplat.rasterization (sh_degree=None) to
    compute exact per-Gaussian cumulative alpha blending weights and edge-weighted salience
    in one forward+backward pass per training view.
    """
    n = model.num_gaussians
    scales_exp = np.exp(np.clip(model.scales, -12.0, 4.0))
    vols = np.prod(scales_exp, axis=1).astype(np.float64)
    v_ref = float(np.quantile(vols, 0.99)) if n > 0 else 1.0
    vol_norm = np.clip(vols / max(v_ref, 1e-12), 1e-6, 1.0).astype(np.float32)

    curvature = compute_3d_curvature(model.means, k=16)

    if views is not None and K is not None and width is not None and height is not None and len(views) > 0:
        means_t = torch.tensor(model.means, dtype=torch.float32, device=device)
        quats_t = torch.tensor(model.quats, dtype=torch.float32, device=device)
        scales_t = torch.exp(torch.tensor(np.clip(model.scales, -12.0, 4.0), dtype=torch.float32, device=device))
        opas_t = torch.sigmoid(torch.tensor(model.opacities, dtype=torch.float32, device=device))
        bg = torch.zeros((1, 3), dtype=torch.float32, device=device)

        w_view_acc = torch.zeros((n,), dtype=torch.float32, device=device)
        w_edge_acc = torch.zeros((n,), dtype=torch.float32, device=device)

        for v in views:
            probe = torch.ones((n, 3), dtype=torch.float32, device=device, requires_grad=True)
            edge_map = v.get("edge_map")
            if edge_map is None:
                edge_map = compute_image_edge_map(v["image"])
                v["edge_map"] = edge_map

            renders, _, _ = rasterization(
                means=means_t,
                quats=quats_t,
                scales=scales_t,
                opacities=opas_t,
                colors=probe,
                viewmats=v["viewmat"][None],
                Ks=K[None],
                width=width,
                height=height,
                sh_degree=None,
                packed=False,
                absgrad=False,
                backgrounds=bg,
                render_mode="RGB",
            )
            loss = renders[0, :, :, 0].sum() + (renders[0, :, :, 1] * edge_map).sum()
            loss.backward()
            w_view_acc += probe.grad[:, 0].detach()
            w_edge_acc += probe.grad[:, 1].detach()

        w_view = w_view_acc.cpu().numpy().astype(np.float32)
        w_edge_raw = w_edge_acc.cpu().numpy().astype(np.float32)
        # Transmission-weighted mean image edge strength on pixels covered by Gaussian i
        w_edge_mean = w_edge_raw / np.maximum(w_view, 1e-6)
        w_edge_mean = np.where(w_view > 1e-6, w_edge_mean, 0.0)
    else:
        # Pure-3D fallback for standalone PLY / depth-initialized single-frame compression
        opa_sig = 1.0 / (1.0 + np.exp(-np.clip(model.opacities, -15.0, 15.0)))
        w_view = (opa_sig * np.cbrt(vol_norm)).astype(np.float32)
        tree = cKDTree(model.means)
        _, idxs = tree.query(model.means, k=min(9, n), workers=-1)
        sh0_rgb = model.sh0.reshape(n, 3)
        nbr_diff = np.linalg.norm(sh0_rgb[idxs[:, 1:]] - sh0_rgb[:, None, :], axis=2).mean(axis=1)
        w_edge_mean = nbr_diff.astype(np.float32)

    q_edge = float(np.quantile(w_edge_mean, 0.95)) if n > 0 else 1.0
    q_curv = float(np.quantile(curvature, 0.95)) if n > 0 else 1.0
    edge_norm = np.clip(w_edge_mean / max(q_edge, 1e-6), 0.0, 1.0).astype(np.float32)
    curv_norm = np.clip(curvature / max(q_curv, 1e-6), 0.0, 1.0).astype(np.float32)

    eta_salience = np.clip(alpha_edge * edge_norm + alpha_curv * curv_norm, 0.0, 1.0).astype(np.float32)

    # Vanilla MesonGS score: view-dependent contribution * (normalized volume)^gamma
    score_vanilla = (w_view * (vol_norm ** gamma)).astype(np.float32)

    # Improved Edge- & Curvature-protected score: reduce small-volume penalty on sharp edges/text
    gamma_eff = gamma * (1.0 - 0.85 * eta_salience)
    score_ours = (
        w_view
        * (1.0 + beta_edge * edge_norm)
        * (1.0 + beta_curv * curv_norm)
        * (vol_norm ** gamma_eff)
    ).astype(np.float32)

    return ImportanceResult(
        w_view=w_view,
        w_edge=edge_norm,
        curvature=curv_norm,
        vol_norm=vol_norm,
        eta_salience=eta_salience,
        score_vanilla=score_vanilla,
        score_ours=score_ours,
    )
