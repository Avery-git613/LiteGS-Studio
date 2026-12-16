"""Fast quantization-aware post-compression fine-tuning to recover pruning & quantization fidelity."""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from litegs.ply_io import GaussianModel
from litegs.trainer import ssim_torch


def fast_post_finetune(
    model: GaussianModel,
    train_views: list[dict],
    K: torch.Tensor,
    width: int,
    height: int,
    num_steps: int = 120,
    freeze_geom_shN: bool = True,
    seed: int = 42,
    device: torch.device | str = "cuda",
) -> tuple[GaussianModel, float]:
    """Optimize color (sh0) and opacities over frozen quantized geometry + VQ shN."""
    if num_steps <= 0 or not train_views:
        return model, 0.0

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    tensors = model.to_torch(device=device)

    if freeze_geom_shN:
        params = {
            "means": tensors["means"],
            "scales": tensors["scales"],
            "quats": tensors["quats"],
            "shN": tensors["shN"],
            "opacities": torch.nn.Parameter(tensors["opacities"]),
            "sh0": torch.nn.Parameter(tensors["sh0"]),
        }
        opt = torch.optim.Adam(
            [
                {"params": params["sh0"], "lr": 2.5e-3},
                {"params": params["opacities"], "lr": 3.0e-2},
            ],
            eps=1e-15,
        )
    else:
        params = {k: torch.nn.Parameter(v) for k, v in tensors.items()}
        lrs = {
            "means": 1.0e-4,
            "scales": 3.0e-3,
            "quats": 5.0e-4,
            "opacities": 2.5e-2,
            "sh0": 2.0e-3,
            "shN": 2.0e-3 / 15.0,
        }
        opt = torch.optim.Adam([{"params": params[k], "lr": lrs[k]} for k in params], eps=1e-15)

    bg = torch.zeros((1, 3), dtype=torch.float32, device=device)
    n_views = len(train_views)
    scales_exp = torch.exp(params["scales"]) if freeze_geom_shN else None

    for _ in range(num_steps):
        v = train_views[int(rng.integers(0, n_views))]
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        renders, _, _ = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=scales_exp if freeze_geom_shN else torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=v["viewmat"][None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=3,
            packed=False,
            absgrad=False,
            backgrounds=bg,
            render_mode="RGB",
        )
        pred = renders[0]
        gt = v["image"]
        loss = 0.8 * F.l1_loss(pred, gt) + 0.2 * (1.0 - ssim_torch(pred[None], gt[None]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    return GaussianModel.from_torch(params), round(time.perf_counter() - t0, 3)
