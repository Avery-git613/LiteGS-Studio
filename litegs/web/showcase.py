"""View-dependent demonstrations using the actual scene tensors and pruning IDs."""
import base64

import cv2
import numpy as np
import torch
from gsplat import rasterization

from litegs.trainer import render_tensors


def changed_ids(before, after, count):
    """IDs refer to the current pre-codec model, never to Morton-sorted rows."""
    changes = np.zeros(count, dtype=np.int8)
    changes[before] = -1
    changes[after] += 1
    return changes


@torch.no_grad()
def allocation(st, vm, reference, roi, before, after):
    """Rasterize gains and losses through the original splats, including occlusion."""
    changes = changed_ids(before, after, len(roi))
    added, removed = changes == 1, changes == -1
    t = st.orig_tensors
    gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    base = (gray[:, :, None] * .48 + .05) * np.array([.89, .95, 1], dtype=np.float32)
    if np.any(changes):
        colors = torch.zeros_like(t["means"])
        colors[:, :2] = torch.as_tensor(np.stack((added, removed), axis=1), device=vm.device)
        rgb, _, _ = rasterization(
            means=t["means"], quats=t["quats"], scales=t["scales"].exp(),
            opacities=t["opacities"].sigmoid(), colors=colors, viewmats=vm[None],
            Ks=st.K[None], width=st.width, height=st.height, packed=False, sh_degree=None,
        )
        strength = rgb[0, :, :, :2].cpu().numpy()
        # Enlarge small contributions for projection on a classroom screen.
        strength = cv2.dilate(strength, np.ones((3, 3), np.uint8))
        mix = np.clip(strength.max(axis=2, keepdims=True) * 3, 0, 1) ** .55
        tint = np.array([[.16, 1., .80], [1., .32, .39]], np.float32)[strength.argmax(axis=2)]
        base = base * (1 - mix) + tint * mix
    img = np.rint(base * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise RuntimeError("Could not encode allocation map")
    return dict(added=int(added.sum()), removed=int(removed.sum()),
                added_roi=int((added & roi).sum()), removed_roi=int((removed & roi).sum()),
                image=base64.b64encode(buf).decode("ascii"))


@torch.no_grad()
def formation_frames(st, vm, encode, steps=48):
    """Reveal nested samples of the finished model. No synthetic training iterations."""
    original = st.orig_tensors
    n = st.orig_model.num_gaussians
    order = torch.randperm(n, generator=torch.Generator().manual_seed(42)).to(vm.device)
    frames = []
    for i in range(steps):
        u = i / (steps - 1)
        count = min(n, max(1, round(n * (.002 + .998 * u**2))))
        if i == steps - 1:
            # Preserve the exact rasterization order of the live viewport.
            subset = original
        else:
            subset = {k: v.index_select(0, order[:count]) for k, v in original.items()}
            # Start with small footprints so the centers remain visually distinct.
            subset["scales"] = subset["scales"] - 2.4 * (1 - u)**2
        rgb = render_tensors(subset, vm, st.K, st.width, st.height)
        img = (rgb * 255).round().clamp(0, 255).byte().cpu().numpy()
        frames.append(dict(count=count, image=encode(img)))
    return frames
