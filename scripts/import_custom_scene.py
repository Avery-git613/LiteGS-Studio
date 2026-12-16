"""Import a custom multi-view phone photo folder -> SfM (COLMAP or OpenCV SIFT fallback) -> 3DGS -> MesonGS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litegs.codec.bitstream import CodecConfig, compress_model
from litegs.data_utils import imread_rgb, imwrite_rgb, load_scene_manifest, undistort_images_and_build_manifest
from litegs.ply_io import load_ply
from litegs.trainer import load_scene_tensors, train_3dgs_scene
from litegs.web.html_exporter import export_offline_webgl_html


def find_colmap_exe() -> Path | None:
    local_colmap = ROOT.parent / ".tools" / "colmap" / "COLMAP.bat"
    if local_colmap.exists():
        return local_colmap
    local_exe = ROOT.parent / ".tools" / "colmap" / "bin" / "colmap.exe"
    if local_exe.exists():
        return local_exe
    found = shutil.which("colmap")
    return Path(found) if found else None


def run_colmap_sfm(raw_dir: Path, work_dir: Path, colmap_exe: Path) -> Path:
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(colmap_exe), "feature_extractor", "--database_path", str(db_path), "--image_path", str(raw_dir), "--ImageReader.single_camera", "1"],
        check=True,
    )
    subprocess.run([str(colmap_exe), "exhaustive_matcher", "--database_path", str(db_path)], check=True)
    subprocess.run(
        [str(colmap_exe), "mapper", "--database_path", str(db_path), "--image_path", str(raw_dir), "--output_path", str(sparse_dir)],
        check=True,
    )
    model0 = sparse_dir / "0"
    if not (model0 / "images.bin").exists():
        raise RuntimeError("COLMAP mapper did not produce sparse/0 reconstruction.")
    return model0


def run_opencv_incremental_sfm(raw_dir: Path, scene_dir: Path, max_edge: int = 800, holdout_every: int = 8) -> Path:
    """Pure-OpenCV SIFT incremental SfM fallback when external COLMAP binary is unavailable."""
    raw_files = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if len(raw_files) < 6:
        raise ValueError(f"Need at least 6 overlapping photos for OpenCV SfM, found {len(raw_files)}")

    undist_dir = scene_dir / "undistorted"
    undist_dir.mkdir(parents=True, exist_ok=True)

    sift = cv2.SIFT_create(nfeatures=4000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    imgs_rgb, kps_list, des_list, names = [], [], [], []
    for p in raw_files:
        rgb = imread_rgb(p)
        h0, w0 = rgb.shape[:2]
        if max(h0, w0) > max_edge:
            sc = max_edge / float(max(h0, w0))
            rgb = cv2.resize(rgb, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
        imwrite_rgb(undist_dir / p.name, rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        imgs_rgb.append(rgb)
        kps_list.append(kp)
        des_list.append(des)
        names.append(p.name)

    h, w = imgs_rgb[0].shape[:2]
    f_est = 1.1 * max(h, w)
    K = np.array([[f_est, 0.0, w * 0.5], [0.0, f_est, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    def match_pair(i: int, j: int):
        matches = bf.knnMatch(des_list[i], des_list[j], k=2)
        good = [m for m, n in matches if m.distance < 0.72 * n.distance]
        pts1 = np.float32([kps_list[i][m.queryIdx].pt for m in good])
        pts2 = np.float32([kps_list[j][m.trainIdx].pt for m in good])
        return good, pts1, pts2

    # Initialize from view 0 and view 1
    good01, pts0, pts1 = match_pair(0, 1)
    if len(good01) < 20:
        raise RuntimeError("Insufficient feature matches between frame 0 and 1. Capture with >60% overlap.")
    E, mask_e = cv2.findEssentialMat(pts0, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
    _, R1, t1, mask_pose = cv2.recoverPose(E, pts0, pts1, K, mask=mask_e)
    inliers = mask_pose.ravel() > 0

    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K @ np.hstack([R1, t1])
    pts4d = cv2.triangulatePoints(P0, P1, pts0[inliers].T, pts1[inliers].T)
    pts3d = (pts4d[:3] / pts4d[3]).T

    # Track map: (img_idx, kp_idx) -> point3d_idx
    pt_cloud = list(pts3d)
    pt_colors = []
    obs_map: dict[tuple[int, int], int] = {}
    inlier_matches = [m for m, ok in zip(good01, inliers) if ok]
    for p_idx, m in enumerate(inlier_matches):
        obs_map[(0, m.queryIdx)] = p_idx
        obs_map[(1, m.trainIdx)] = p_idx
        u, v = kps_list[0][m.queryIdx].pt
        pt_colors.append(imgs_rgb[0][min(int(v), h - 1), min(int(u), w - 1)] / 255.0)

    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {
        0: (np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)),
        1: (R1, t1),
    }

    # Incremental PnP + Triangulation
    for cur in range(2, len(names)):
        obj_pts, img_pts = [], []
        for prev in range(cur):
            if prev not in poses:
                continue
            good, _, _ = match_pair(prev, cur)
            for m in good:
                pid = obs_map.get((prev, m.queryIdx))
                if pid is not None:
                    obj_pts.append(pt_cloud[pid])
                    img_pts.append(kps_list[cur][m.trainIdx].pt)
        if len(obj_pts) < 12:
            print(f"[Warn] Frame {names[cur]} skipped (only {len(obj_pts)} 2D-3D correspondences)")
            continue
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            np.asarray(obj_pts, dtype=np.float64),
            np.asarray(img_pts, dtype=np.float64),
            K,
            None,
            reprojectionError=4.0,
            confidence=0.99,
        )
        if not ok:
            continue
        R_c, _ = cv2.Rodrigues(rvec)
        poses[cur] = (R_c, tvec)

        # Triangulate new points with previous frame
        prev = cur - 1 if (cur - 1) in poses else 0
        R_p, t_p = poses[prev]
        good_pc, p_p, p_c = match_pair(prev, cur)
        if len(good_pc) >= 16:
            Pp = K @ np.hstack([R_p, t_p])
            Pc = K @ np.hstack([R_c, tvec])
            F_mat, mask_f = cv2.findFundamentalMat(p_p, p_c, cv2.FM_RANSAC, 2.0, 0.99)
            if mask_f is not None:
                valid = mask_f.ravel() > 0
                new4 = cv2.triangulatePoints(Pp, Pc, p_p[valid].T, p_c[valid].T)
                new3 = (new4[:3] / np.where(np.abs(new4[3]) > 1e-6, new4[3], 1e-6)).T
                for m, x3 in zip([mm for mm, ok_m in zip(good_pc, valid) if ok_m], new3):
                    if np.all(np.isfinite(x3)) and np.linalg.norm(x3) < 200.0:
                        pid = len(pt_cloud)
                        pt_cloud.append(x3)
                        u, v = kps_list[cur][m.trainIdx].pt
                        pt_colors.append(imgs_rgb[cur][min(int(v), h - 1), min(int(u), w - 1)] / 255.0)
                        obs_map[(prev, m.queryIdx)] = pid
                        obs_map[(cur, m.trainIdx)] = pid

    xyz_np = np.asarray(pt_cloud, dtype=np.float32)
    rgb_np = np.asarray(pt_colors, dtype=np.float32)
    pts_npz = scene_dir / "init_points.npz"
    np.savez_compressed(pts_npz, xyz=xyz_np, rgb=rgb_np)

    records, centers = [], []
    for idx in sorted(poses.keys()):
        R_i, t_i = poses[idx]
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3] = R_i.astype(np.float32)
        vm[:3, 3] = t_i.reshape(3).astype(np.float32)
        cc = (-R_i.T @ t_i).reshape(3).astype(float).tolist()
        centers.append(cc)
        records.append({"name": names[idx], "viewmat": vm.tolist(), "center": cc})

    centers_np = np.asarray(centers, dtype=np.float64)
    scene_scale = float(max(np.max(np.linalg.norm(centers_np - centers_np.mean(axis=0), axis=1)) * 1.1, 1.0))
    train_views = [r for i, r in enumerate(records) if i % holdout_every != 0]
    test_views = [r for i, r in enumerate(records) if i % holdout_every == 0] or [train_views.pop(0)]

    manifest = {
        "scene_name": scene_dir.name,
        "width": int(w),
        "height": int(h),
        "K": K.astype(float).tolist(),
        "K_scaled": K.astype(float).tolist(),
        "dist": [0.0, 0.0, 0.0, 0.0],
        "scene_scale": scene_scale,
        "num_init_points": int(len(xyz_np)),
        "init_points_npz": str(pts_npz),
        "undistorted_dir": str(undist_dir),
        "train_views": train_views,
        "test_views": test_views,
    }
    manifest_path = scene_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Import custom multi-view photos into LiteGS-Studio")
    parser.add_argument("--images_dir", type=str, required=True, help="Directory of overlapping phone photos")
    parser.add_argument("--scene_id", type=str, default="custom_scene", help="Scene identifier (alphanumeric)")
    parser.add_argument("--target_mb", type=float, default=2.0, help="Target compressed .mesongs size (MB)")
    parser.add_argument("--steps", type=int, default=4000, help="3DGS training steps")
    args = parser.parse_args()

    raw_dir = Path(args.images_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Input images directory not found: {raw_dir}")

    scene_dir = ROOT / "data" / args.scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = scene_dir / "manifest.json"

    colmap_exe = find_colmap_exe()
    if colmap_exe is not None:
        print(f"[SfM] Using COLMAP executable: {colmap_exe}")
        sparse0 = run_colmap_sfm(raw_dir, scene_dir / "colmap_work", colmap_exe)
        manifest_path = undistort_images_and_build_manifest(
            scene_name=args.scene_id,
            raw_dir=raw_dir,
            undist_dir=scene_dir / "undistorted",
            cameras_bin=sparse0 / "cameras.bin",
            images_bin=sparse0 / "images.bin",
            points_bin=sparse0 / "points3D.bin",
            manifest_path=manifest_path,
        )
    else:
        print("[SfM] External COLMAP not found -> using built-in OpenCV SIFT incremental SfM pipeline...")
        manifest_path = run_opencv_incremental_sfm(raw_dir, scene_dir)

    ply_path = ROOT / "outputs" / "models" / f"{args.scene_id}_baseline.ply"
    train_summary = train_3dgs_scene(manifest_path, ply_path, num_steps=args.steps, seed=42)
    print(f"[Train] Baseline PLY saved: {ply_path} ({train_summary['ply_mb']:.2f} MB)")

    manifest = load_scene_manifest(manifest_path)
    sdata = load_scene_tensors(manifest, device="cuda")
    model = load_ply(ply_path)

    out_mesongs = ROOT / "outputs" / "compressed" / f"{args.scene_id}_ours_full_tau0.34.mesongs"
    cfg = CodecConfig(mode_name="custom_ours_full", use_edge_protection=True, use_edge_mixed_quant=True, finetune_steps=120)
    res = compress_model(
        model,
        out_mesongs,
        config=cfg,
        target_mb=args.target_mb,
        train_views=sdata["train"],
        K=sdata["K"],
        width=sdata["width"],
        height=sdata["height"],
        device="cuda",
    )
    export_offline_webgl_html(
        res["decoded_model"],
        ROOT / "outputs" / "exports" / f"{args.scene_id}_compressed_offline.html",
        scene_name=args.scene_id,
        orig_mb=train_summary["ply_mb"],
        compressed_mb=res["encode"]["total_mb"],
        init_viewmat=sdata["test"][0]["viewmat"].cpu().numpy(),
    )
    print(
        f"[Done] Custom scene '{args.scene_id}' compressed to {res['encode']['total_mb']:.2f} MB "
        f"({train_summary['ply_mb']/res['encode']['total_mb']:.1f}x) and auto-registered for Web Studio!"
    )


if __name__ == "__main__":
    main()
