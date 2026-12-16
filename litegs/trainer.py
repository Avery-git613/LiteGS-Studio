"""GPU 3DGS trainer, evaluator, and rendering utilities built on gsplat."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

from litegs.data_utils import imread_rgb, load_scene_manifest
from litegs.ply_io import C0, GaussianModel, save_ply


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    kernel_2d = g[:, None] * g[None, :]
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def ssim_torch(pred_bhwc: torch.Tensor, gt_bhwc: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute mean SSIM between [B, H, W, 3] tensors in [0, 1]."""
    x = pred_bhwc.permute(0, 3, 1, 2)
    y = gt_bhwc.permute(0, 3, 1, 2)
    channels = x.shape[1]
    win = _gaussian_window(window_size, 1.5, channels, x.device)
    pad = window_size // 2

    mu1 = F.conv2d(x, win, padding=pad, groups=channels)
    mu2 = F.conv2d(y, win, padding=pad, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(x * x, win, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(y * y, win, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(x * y, win, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return (num / den).mean()


def eval_image_metrics(pred_hwc: torch.Tensor, gt_hwc: torch.Tensor) -> dict[str, float]:
    """Compute PSNR (dB), SSIM, and MAE for a single view."""
    pred_c = torch.clamp(pred_hwc, 0.0, 1.0)
    mse = float(F.mse_loss(pred_c, gt_hwc).item())
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    mae = float(F.l1_loss(pred_c, gt_hwc).item())
    ssim_val = float(ssim_torch(pred_c[None], gt_hwc[None]).item())
    return {"psnr_db": psnr, "ssim": ssim_val, "mae": mae}


@torch.no_grad()
def render_tensors(
    tensors: dict[str, torch.Tensor],
    viewmat: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int = 3,
    bg_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Render an RGB image [H, W, 3] in [0, 1] using gsplat."""
    bg = torch.tensor([list(bg_color)], dtype=torch.float32, device=viewmat.device)
    colors = torch.cat([tensors["sh0"], tensors["shN"]], dim=1)
    renders, _, _ = rasterization(
        means=tensors["means"],
        quats=tensors["quats"],
        scales=torch.exp(tensors["scales"]),
        opacities=torch.sigmoid(tensors["opacities"]),
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
        absgrad=False,
        backgrounds=bg,
        render_mode="RGB",
    )
    return torch.clamp(renders[0], 0.0, 1.0)


def load_scene_tensors(manifest: dict, device: torch.device | str = "cuda") -> dict:
    """Load scene images, camera matrices, and initial point cloud onto the target device."""
    undist_dir = Path(manifest["undistorted_dir"])
    K = torch.tensor(manifest["K"], dtype=torch.float32, device=device)

    def _load_split(records: list[dict]) -> list[dict]:
        out = []
        for rec in records:
            img_np = imread_rgb(undist_dir / rec["name"]).astype(np.float32) / 255.0
            out.append(
                {
                    "name": rec["name"],
                    "viewmat": torch.tensor(rec["viewmat"], dtype=torch.float32, device=device),
                    "image": torch.tensor(img_np, dtype=torch.float32, device=device),
                    "center": np.array(rec["center"], dtype=np.float32),
                }
            )
        return out

    pts = np.load(manifest["init_points_npz"])
    return {
        "scene_name": manifest["scene_name"],
        "width": int(manifest["width"]),
        "height": int(manifest["height"]),
        "K": K,
        "scene_scale": float(manifest["scene_scale"]),
        "init_xyz": pts["xyz"].astype(np.float32),
        "init_rgb": pts["rgb"].astype(np.float32),
        "train": _load_split(manifest["train_views"]),
        "test": _load_split(manifest["test_views"]),
    }


def evaluate_model_on_scene(
    model: GaussianModel,
    scene_data: dict,
    device: torch.device | str = "cuda",
    sh_degree: int = 3,
    edge_roi_masks: dict[str, torch.Tensor] | None = None,
) -> dict:
    """Evaluate a GaussianModel across all held-out test views (overall + high-freq edge ROI PSNR)."""
    tensors = model.to_torch(device=device)
    K = scene_data["K"]
    W = scene_data["width"]
    H = scene_data["height"]

    per_view = []
    psnrs, ssims, maes, roi_psnrs = [], [], [], []
    for item in scene_data["test"]:
        pred = render_tensors(tensors, item["viewmat"], K, W, H, sh_degree=sh_degree)
        gt = item["image"]
        m = eval_image_metrics(pred, gt)
        if edge_roi_masks is not None and item["name"] in edge_roi_masks:
            mask = edge_roi_masks[item["name"]]
            diff_sq = (torch.clamp(pred, 0.0, 1.0) - gt) ** 2
            roi_mse = float(diff_sq[mask].mean().item())
            m["edge_roi_psnr_db"] = float(10.0 * np.log10(1.0 / max(roi_mse, 1e-12)))
            roi_psnrs.append(m["edge_roi_psnr_db"])
        m["name"] = item["name"]
        per_view.append(m)
        psnrs.append(m["psnr_db"])
        ssims.append(m["ssim"])
        maes.append(m["mae"])

    res = {
        "num_gaussians": model.num_gaussians,
        "mean_psnr_db": float(np.mean(psnrs)),
        "mean_ssim": float(np.mean(ssims)),
        "mean_mae": float(np.mean(maes)),
        "per_view": per_view,
    }
    if roi_psnrs:
        res["mean_edge_roi_psnr_db"] = float(np.mean(roi_psnrs))
    return res


def compute_edge_roi_masks(scene_data: dict, top_frac: float = 0.20) -> dict[str, torch.Tensor]:
    """Compute top-k% high-frequency image gradient masks for held-out test views."""
    import cv2

    masks: dict[str, torch.Tensor] = {}
    for item in scene_data["test"]:
        img_np = (item["image"].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)
        thresh = float(np.quantile(mag, 1.0 - top_frac))
        mask_np = mag >= thresh
        masks[item["name"]] = torch.tensor(mask_np, dtype=torch.bool, device=item["image"].device)
    return masks


def train_3dgs_scene(
    manifest_path: str | Path,
    out_ply_path: str | Path,
    num_steps: int = 6000,
    max_init_points: int = 60000,
    grow_grad2d: float = 0.00025,
    seed: int = 42,
    device: torch.device | str = "cuda",
) -> dict:
    """Train a standard 3DGS model on GPU using gsplat and save to binary PLY."""
    set_seed(seed)
    manifest = load_scene_manifest(manifest_path)
    scene_data = load_scene_tensors(manifest, device=device)

    xyz = scene_data["init_xyz"]
    rgb = scene_data["init_rgb"]
    if len(xyz) > max_init_points:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(xyz), size=max_init_points, replace=False)
        sel.sort()
        xyz = xyz[sel]
        rgb = rgb[sel]

    n = len(xyz)
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=4)
    knn_mean = np.clip(np.mean(dists[:, 1:], axis=1), 1e-4, 0.5)
    log_scales = np.log(knn_mean)[:, None].repeat(3, axis=1).astype(np.float32)

    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0
    logit_opa = np.full((n,), np.log(0.1 / 0.9), dtype=np.float32)
    sh0 = ((rgb - 0.5) / C0)[:, None, :].astype(np.float32)
    shN = np.zeros((n, 15, 3), dtype=np.float32)

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.tensor(xyz, dtype=torch.float32, device=device)),
            "scales": torch.nn.Parameter(torch.tensor(log_scales, dtype=torch.float32, device=device)),
            "quats": torch.nn.Parameter(torch.tensor(quats, dtype=torch.float32, device=device)),
            "opacities": torch.nn.Parameter(torch.tensor(logit_opa, dtype=torch.float32, device=device)),
            "sh0": torch.nn.Parameter(torch.tensor(sh0, dtype=torch.float32, device=device)),
            "shN": torch.nn.Parameter(torch.tensor(shN, dtype=torch.float32, device=device)),
        }
    )

    scene_scale = scene_data["scene_scale"]
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    optimizers = {
        k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15)
        for k in params
    }
    gamma = 0.01 ** (1.0 / max(num_steps, 1))
    means_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=gamma)

    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=grow_grad2d,
        grow_scale3d=0.01,
        grow_scale2d=0.05,
        prune_scale3d=0.1,
        prune_scale2d=0.15,
        refine_start_iter=500,
        refine_stop_iter=min(3500, int(num_steps * 0.65)),
        reset_every=1500,
        refine_every=100,
        absgrad=False,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    bg = torch.zeros((1, 3), dtype=torch.float32, device=device)
    K = scene_data["K"]
    W = scene_data["width"]
    H = scene_data["height"]
    train_views = scene_data["train"]
    n_train = len(train_views)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    history = []
    for step in range(1, num_steps + 1):
        view = train_views[int(rng.integers(0, n_train))]
        sh_deg = min(step // 1000, 3)

        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        renders, _, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=view["viewmat"][None],
            Ks=K[None],
            width=W,
            height=H,
            sh_degree=sh_deg,
            packed=False,
            absgrad=False,
            backgrounds=bg,
            render_mode="RGB",
        )
        pred = renders[0]
        gt = view["image"]
        loss = 0.8 * F.l1_loss(pred, gt) + 0.2 * (1.0 - ssim_torch(pred[None], gt[None]))

        strategy.step_pre_backward(params, optimizers, state, step - 1, info)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_scheduler.step()
        strategy.step_post_backward(params, optimizers, state, step - 1, info, packed=False)

        if step % 1000 == 0 or step == num_steps:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            model_snap = GaussianModel.from_torch(params)
            eval_res = evaluate_model_on_scene(model_snap, scene_data, device=device)
            history.append({"step": step, "elapsed_s": round(elapsed, 2), **eval_res})
            print(
                f"[{manifest['scene_name']}] step={step:4d} | N={model_snap.num_gaussians:6d} | "
                f"Test PSNR={eval_res['mean_psnr_db']:.2f} dB | SSIM={eval_res['mean_ssim']:.4f} | t={elapsed:.1f}s"
            )

    final_model = GaussianModel.from_torch(params)
    ply_bytes = save_ply(final_model, out_ply_path)
    edge_masks = compute_edge_roi_masks(scene_data, top_frac=0.20)
    final_eval = evaluate_model_on_scene(final_model, scene_data, device=device, edge_roi_masks=edge_masks)

    summary = {
        "scene_name": manifest["scene_name"],
        "ply_path": str(out_ply_path),
        "ply_bytes": ply_bytes,
        "ply_mb": round(ply_bytes / (1024.0 * 1024.0), 4),
        "num_steps": num_steps,
        "train_time_s": round(time.perf_counter() - t0, 2),
        "final_eval": final_eval,
        "history": history,
    }
    Path(out_ply_path).with_suffix(".train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
