"""Dataset and camera utilities for COLMAP binary and Nerfstudio multi-view scenes."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CameraModel:
    model_id: int
    model_name: str
    num_params: int


CAMERA_MODELS: dict[int, CameraModel] = {
    0: CameraModel(0, "SIMPLE_PINHOLE", 3),
    1: CameraModel(1, "PINHOLE", 4),
    2: CameraModel(2, "SIMPLE_RADIAL", 4),
    3: CameraModel(3, "RADIAL", 5),
    4: CameraModel(4, "OPENCV", 8),
    5: CameraModel(5, "OPENCV_FISHEYE", 8),
    6: CameraModel(6, "FULL_OPENCV", 12),
    7: CameraModel(7, "FOV", 5),
    8: CameraModel(8, "SIMPLE_RADIAL_FISHEYE", 4),
    9: CameraModel(9, "RADIAL_FISHEYE", 5),
    10: CameraModel(10, "THIN_PRISM_FISHEYE", 12),
}


@dataclass
class ColmapCamera:
    camera_id: int
    model_id: int
    model_name: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ColmapImage:
    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str

    @property
    def R(self) -> np.ndarray:
        """World-to-camera rotation matrix R (Xc = R @ Xw + t)."""
        return qvec2rotmat(self.qvec)

    @property
    def viewmat(self) -> np.ndarray:
        """4x4 world-to-camera matrix."""
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3] = self.R.astype(np.float32)
        vm[:3, 3] = self.tvec.astype(np.float32)
        return vm

    @property
    def camera_center(self) -> np.ndarray:
        """Camera optical center in world coordinates: C = -R^T @ t."""
        R = self.R
        return -R.T @ self.tvec


def imread_rgb(path: str | Path) -> np.ndarray:
    """Read an image into an RGB uint8 NumPy array (UTF-8 path safe on Windows)."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def imwrite_rgb(path: str | Path, img_rgb: np.ndarray) -> None:
    """Save an RGB uint8 or float [0, 1] image (UTF-8 path safe on Windows)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if img_rgb.dtype != np.uint8:
        arr = np.clip(np.rint(img_rgb * 255.0), 0, 255).astype(np.uint8)
    else:
        arr = img_rgb
    Image.fromarray(arr, mode="RGB").save(out_path)


def _read_next_bytes(fid: BinaryIO, num_bytes: int, fmt: str) -> tuple:
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError(f"Expected {num_bytes} bytes, got {len(data)}")
    return struct.unpack("<" + fmt, data)


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion (qw, qx, qy, qz) to 3x3 rotation matrix R."""
    qw, qx, qy, qz = [float(v) for v in qvec]
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def read_cameras_binary(path: str | Path) -> dict[int, ColmapCamera]:
    """Parse COLMAP cameras.bin into a dict keyed by camera_id."""
    cameras: dict[int, ColmapCamera] = {}
    with Path(path).open("rb") as fid:
        (num_cameras,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model_id={model_id}")
            model = CAMERA_MODELS[model_id]
            params = np.array(
                _read_next_bytes(fid, 8 * model.num_params, "d" * model.num_params),
                dtype=np.float64,
            )
            cameras[camera_id] = ColmapCamera(
                camera_id=camera_id,
                model_id=model_id,
                model_name=model.model_name,
                width=int(width),
                height=int(height),
                params=params,
            )
    return cameras


def read_images_binary(path: str | Path) -> dict[int, ColmapImage]:
    """Parse COLMAP images.bin into a dict keyed by image_id (skips 2D tracks for speed)."""
    images: dict[int, ColmapImage] = {}
    with Path(path).open("rb") as fid:
        (num_reg_images,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_reg_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])

            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if not ch:
                    raise EOFError("Unexpected EOF while reading image name")
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            image_name = name_bytes.decode("utf-8")

            (num_points2D,) = _read_next_bytes(fid, 8, "Q")
            if num_points2D > 0:
                fid.seek(24 * num_points2D, 1)

            images[image_id] = ColmapImage(
                image_id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
            )
    return images


def read_points3D_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast loader returning (xyz [N,3] float32, rgb [N,3] float32 in [0,1])."""
    with Path(path).open("rb") as fid:
        (num_points,) = _read_next_bytes(fid, 8, "Q")
        xyz = np.empty((num_points, 3), dtype=np.float32)
        rgb = np.empty((num_points, 3), dtype=np.float32)
        for idx in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            xyz[idx] = props[1:4]
            rgb[idx] = (props[4] / 255.0, props[5] / 255.0, props[6] / 255.0)
            (track_length,) = _read_next_bytes(fid, 8, "Q")
            if track_length > 0:
                fid.seek(8 * track_length, 1)
    return xyz, rgb


def extract_intrinsics_and_dist(cam: ColmapCamera, target_w: int, target_h: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Scale COLMAP camera intrinsics to target resolution and return (K_scaled, dist_coeffs, is_fisheye)."""
    sx = float(target_w) / float(cam.width)
    sy = float(target_h) / float(cam.height)
    p = [float(v) for v in cam.params]
    name = cam.model_name
    is_fisheye = False
    if name == "SIMPLE_PINHOLE":
        f, cx, cy = p
        K = np.array([[f * sx, 0.0, cx * sx], [0.0, f * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(4, dtype=np.float64)
    elif name == "PINHOLE":
        fx, fy, cx, cy = p
        K = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(4, dtype=np.float64)
    elif name == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p
        K = np.array([[f * sx, 0.0, cx * sx], [0.0, f * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)
    elif name == "RADIAL":
        f, cx, cy, k1, k2 = p
        K = np.array([[f * sx, 0.0, cx * sx], [0.0, f * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
    elif name == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        K = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, k2, p1, p2], dtype=np.float64)
    elif name == "OPENCV_FISHEYE":
        fx, fy, cx, cy, k1, k2, k3, k4 = p
        K = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, k2, k3, k4], dtype=np.float64)
        is_fisheye = True
    else:
        raise ValueError(f"Unsupported camera model for undistortion: {name}")
    return K, dist, is_fisheye


def undistort_images_and_build_manifest(
    scene_name: str,
    raw_dir: Path,
    undist_dir: Path,
    cameras_bin: Path,
    images_bin: Path,
    points_bin: Path,
    manifest_path: Path,
    forced_test_names: list[str] | None = None,
    holdout_every: int = 8,
) -> dict:
    """Undistort available raw images, match COLMAP poses, and write scene manifest.json."""
    cameras = read_cameras_binary(cameras_bin)
    images = read_images_binary(images_bin)
    by_basename = {Path(im.name).name: im for im in images.values()}

    raw_files = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not raw_files:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    sample = imread_rgb(raw_files[0])
    target_h, target_w = sample.shape[:2]

    first_im = by_basename[raw_files[0].name]
    cam = cameras[first_im.camera_id]
    K_scaled, dist, is_fisheye = extract_intrinsics_and_dist(cam, target_w, target_h)
    has_dist = bool(np.any(np.abs(dist) > 1e-12))
    if is_fisheye:
        K_undist = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K_scaled, dist, (target_w, target_h), np.eye(3), balance=0.0, new_size=(target_w, target_h)
        )
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K_scaled, dist, np.eye(3), K_undist, (target_w, target_h), cv2.CV_16SC2
        )
    elif has_dist:
        K_undist, _ = cv2.getOptimalNewCameraMatrix(K_scaled, dist, (target_w, target_h), alpha=0.0, newImgSize=(target_w, target_h))
    else:
        K_undist = K_scaled.copy()

    undist_dir.mkdir(parents=True, exist_ok=True)
    matched_records: list[dict] = []
    centers = []

    for img_path in raw_files:
        fn = img_path.name
        if fn not in by_basename:
            continue
        im = by_basename[fn]
        out_p = undist_dir / fn
        if not out_p.exists() or out_p.stat().st_size == 0:
            rgb = imread_rgb(img_path)
            if is_fisheye:
                undist = cv2.remap(rgb, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            elif has_dist:
                undist = cv2.undistort(rgb, K_scaled, dist, None, K_undist)
            else:
                undist = rgb
            imwrite_rgb(out_p, undist)

        vm = im.viewmat.tolist()
        centers.append(im.camera_center)
        matched_records.append({"name": fn, "viewmat": vm, "center": im.camera_center.tolist()})

    centers_np = np.array(centers, dtype=np.float64)
    scene_scale = float(np.max(np.linalg.norm(centers_np - centers_np.mean(axis=0), axis=1)) * 1.1)

    forced_set = set(forced_test_names or [])
    train_views: list[dict] = []
    test_views: list[dict] = []
    for idx, rec in enumerate(matched_records):
        is_test = (rec["name"] in forced_set) or (holdout_every > 0 and idx % holdout_every == 0)
        if is_test:
            test_views.append(rec)
        else:
            train_views.append(rec)

    if not test_views:
        test_views.append(train_views.pop(0))

    xyz, rgb = read_points3D_arrays(points_bin)
    pts_cache = manifest_path.parent / "init_points.npz"
    np.savez_compressed(pts_cache, xyz=xyz.astype(np.float32), rgb=rgb.astype(np.float32))

    manifest = {
        "scene_name": scene_name,
        "width": int(target_w),
        "height": int(target_h),
        "K": K_undist.astype(float).tolist(),
        "K_scaled": K_scaled.astype(float).tolist(),
        "dist": dist.astype(float).tolist(),
        "scene_scale": scene_scale,
        "num_init_points": int(len(xyz)),
        "init_points_npz": str(pts_cache),
        "undistorted_dir": str(undist_dir),
        "train_views": train_views,
        "test_views": test_views,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_scene_manifest(manifest_path: str | Path) -> dict:
    """Load a prepared scene manifest.json."""
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))
