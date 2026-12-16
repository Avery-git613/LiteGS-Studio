"""In-process GPU monocular depth estimation (YOLO26n-depth) and anisotropic 3DGS builder."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from litegs.codec.transforms import canonicalize_quaternions
from litegs.ply_io import C0, GaussianModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPTH_WEIGHTS = Path(os.environ.get("LITEGS_DEPTH_WEIGHTS", str(ROOT / "weights" / "yolo26n-depth.pt")))


class MonocularDepthEstimator:
    """Thread-safe singleton running YOLO26n-depth directly in the project GPU environment."""

    _lock = threading.RLock()
    _model = None
    _weights_path: Path | None = None

    @classmethod
    def get_model(cls, weights_path: Path | None = None):
        wp = weights_path or DEFAULT_DEPTH_WEIGHTS
        with cls._lock:
            if cls._model is None or cls._weights_path != wp:
                from ultralytics import YOLO

                target = str(wp) if wp.exists() else "yolo26n-depth.pt"
                cls._model = YOLO(target)
                cls._weights_path = wp
            return cls._model

    @classmethod
    def infer_rgb_depth(
        cls,
        image_path: str | Path,
        imgsz: int = 640,
        max_edge: int = 640,
        device: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Load photo (with EXIF orientation), predict metric depth, and return (rgb_u8, depth_m, info)."""
        t0 = time.perf_counter()
        with Image.open(image_path) as orig:
            photo = ImageOps.exif_transpose(orig).convert("RGB")
        photo.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

        dev = device or ("0" if torch.cuda.is_available() else "cpu")
        with cls._lock:
            model = cls.get_model()
            try:
                result = model.predict(source=photo, imgsz=imgsz, device=dev, verbose=False)[0]
            except Exception:
                if dev != "cpu":
                    result = model.predict(source=photo, imgsz=imgsz, device="cpu", verbose=False)[0]
                    dev = "cpu"
                else:
                    raise

        if result.depth is None:
            raise RuntimeError("Monocular depth model did not return a depth map.")
        depth_m = result.depth.data.float().cpu().numpy().astype(np.float32)
        rgb_u8 = np.array(photo, dtype=np.uint8)
        if depth_m.shape != rgb_u8.shape[:2]:
            depth_m = cv2.resize(depth_m, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)

        valid = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
        info = {
            "width": int(rgb_u8.shape[1]),
            "height": int(rgb_u8.shape[0]),
            "device": str(dev),
            "infer_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "depth_min": round(float(np.min(valid)) if valid.size else 0.5, 4),
            "depth_max": round(float(np.max(valid)) if valid.size else 5.0, 4),
        }
        return rgb_u8, depth_m, info


def _rotmats_to_quats(R: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) rotation matrices to unit quaternions (w, x, y, z)."""
    n = R.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    m0 = trace > 0.0
    s0 = np.sqrt(np.maximum(trace[m0] + 1.0, 1e-12)) * 2.0
    q[m0, 0] = 0.25 * s0
    q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s0
    q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s0
    q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s0

    m1 = (~m0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    s1 = np.sqrt(np.maximum(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2], 1e-12)) * 2.0
    q[m1, 0] = (R[m1, 2, 1] - R[m1, 1, 2]) / s1
    q[m1, 1] = 0.25 * s1
    q[m1, 2] = (R[m1, 0, 1] + R[m1, 1, 0]) / s1
    q[m1, 3] = (R[m1, 0, 2] + R[m1, 2, 0]) / s1

    m2 = (~m0) & (~m1) & (R[:, 1, 1] > R[:, 2, 2])
    s2 = np.sqrt(np.maximum(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2], 1e-12)) * 2.0
    q[m2, 0] = (R[m2, 0, 2] - R[m2, 2, 0]) / s2
    q[m2, 1] = (R[m2, 0, 1] + R[m2, 1, 0]) / s2
    q[m2, 2] = 0.25 * s2
    q[m2, 3] = (R[m2, 1, 2] + R[m2, 2, 1]) / s2

    m3 = (~m0) & (~m1) & (~m2)
    s3 = np.sqrt(np.maximum(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1], 1e-12)) * 2.0
    q[m3, 0] = (R[m3, 1, 0] - R[m3, 0, 1]) / s3
    q[m3, 1] = (R[m3, 0, 2] + R[m3, 2, 0]) / s3
    q[m3, 2] = (R[m3, 1, 2] + R[m3, 2, 1]) / s3
    q[m3, 3] = 0.25 * s3

    return canonicalize_quaternions(q)


def depth_to_anisotropic_gaussians(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    target_points: int = 150000,
    fov_factor: float = 1.05,
) -> tuple[GaussianModel, np.ndarray, np.ndarray]:
    """Backproject RGB-D into surface-aligned anisotropic 3D Gaussians.

    Proportionally resizes dense grid to ~target_points (stride=1) to prevent
    subsampling aliasing and keep end-to-end compression fast (<5s).
    Returns (GaussianModel, K_3x3, default_viewmat_4x4).
    """
    h0, w0 = depth_m.shape
    if h0 * w0 > target_points:
        scale_r = float(np.sqrt(target_points / float(h0 * w0)))
        w = max(64, int(round(w0 * scale_r)))
        h = max(64, int(round(h0 * scale_r)))
        rgb_u8 = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_AREA)
        depth_m = cv2.resize(depth_m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        h, w = h0, w0

    fx = fy = float(fov_factor * max(h, w))
    cx = w * 0.5
    cy = h * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    z = np.where(np.isfinite(depth_m) & (depth_m > 0.05), depth_m, np.nan).astype(np.float32)
    valid_vals = z[np.isfinite(z)]
    med_z = float(np.median(valid_vals)) if valid_vals.size else 2.0
    z = np.where(np.isfinite(z), z, med_z)

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    X = (uu - cx) * z / fx
    Y = (vv - cy) * z / fy
    Z = z
    pts_grid = np.stack([X, Y, Z], axis=-1)

    du = np.gradient(pts_grid, axis=1)
    dv = np.gradient(pts_grid, axis=0)

    pts_s = pts_grid.reshape(-1, 3)
    du_s = du.reshape(-1, 3)
    dv_s = dv.reshape(-1, 3)
    rgb_s = (rgb_u8.reshape(-1, 3).astype(np.float32)) / 255.0
    z_s = z.reshape(-1)

    t_u = du_s / np.maximum(np.linalg.norm(du_s, axis=1, keepdims=True), 1e-6)
    normal = np.cross(t_u, dv_s)
    n_norm = np.linalg.norm(normal, axis=1, keepdims=True)
    bad_n = n_norm[:, 0] < 1e-6
    normal = np.where(bad_n[:, None], np.array([[0.0, 0.0, -1.0]], dtype=np.float32), normal / np.maximum(n_norm, 1e-6))
    t_v = np.cross(normal, t_u)
    t_v = t_v / np.maximum(np.linalg.norm(t_v, axis=1, keepdims=True), 1e-6)

    R = np.stack([t_u, t_v, normal], axis=-1)
    quats = _rotmats_to_quats(R)

    px_step = z_s / fx
    s_u = np.clip(0.82 * px_step, 1e-4, 0.06 * med_z)
    s_v = np.clip(0.82 * px_step, 1e-4, 0.06 * med_z)
    s_n = 0.25 * np.minimum(s_u, s_v)
    scales = np.log(np.column_stack([s_u, s_v, s_n])).astype(np.float32)

    n = len(pts_s)
    opacities = np.full((n,), np.log(0.92 / 0.08), dtype=np.float32)
    sh0 = ((rgb_s - 0.5) / C0)[:, None, :].astype(np.float32)
    shN = np.zeros((n, 15, 3), dtype=np.float32)

    model = GaussianModel(
        means=pts_s.astype(np.float32),
        scales=scales,
        quats=quats.astype(np.float32),
        opacities=opacities,
        sh0=sh0,
        shN=shN,
    )
    viewmat = np.eye(4, dtype=np.float32)
    return model, K, viewmat
