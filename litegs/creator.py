"""Universal 3DGS scene creator: anti-blur video keyframing, SfM + depth fusion, streaming training, and PLY import."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from litegs.data_utils import imread_rgb, imwrite_rgb, load_scene_manifest
from litegs.ply_io import C0, GaussianModel, load_ply, save_ply
from litegs.single_photo_3dgs import MonocularDepthEstimator
from litegs.trainer import eval_image_metrics, load_scene_tensors, render_tensors, set_seed, ssim_torch


def extract_sharp_frames_from_video(
    video_path: str | Path,
    out_dir: str | Path,
    num_frames: int = 18,
    max_edge: int = 640,
) -> tuple[list[Path], list[dict]]:
    """Sample sharp keyframes uniformly across video timeline using Laplacian variance anti-blur scoring."""
    vp = Path(video_path)
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vp}")

    frames_bgr: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_bgr.append(fr)
    cap.release()

    total = len(frames_bgr)
    if total < 2:
        raise RuntimeError(f"Video has too few readable frames ({total}): {vp}")

    target_k = min(num_frames, total)
    buckets = np.array_split(np.arange(total), target_k)
    saved_paths: list[Path] = []
    frame_stats: list[dict] = []

    for b_idx, b_indices in enumerate(buckets):
        best_idx = int(b_indices[0])
        best_sharp = -1.0
        scores_in_bucket: list[float] = []
        for idx in b_indices.tolist():
            fr = frames_bgr[idx]
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            scores_in_bucket.append(sharp)
            if sharp > best_sharp:
                best_sharp = sharp
                best_idx = idx

        rgb = cv2.cvtColor(frames_bgr[best_idx], cv2.COLOR_BGR2RGB)
        h0, w0 = rgb.shape[:2]
        if max(h0, w0) > max_edge:
            sc = max_edge / float(max(h0, w0))
            rgb = cv2.resize(rgb, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)

        out_p = out_d / f"kf_{b_idx:03d}.png"
        imwrite_rgb(out_p, rgb)
        saved_paths.append(out_p)
        frame_stats.append(
            {
                "bucket": b_idx,
                "src_frame_idx": best_idx,
                "sharpness_var": round(best_sharp, 2),
                "bucket_mean_var": round(float(np.mean(scores_in_bucket)), 2),
                "path": str(out_p),
            }
        )
    return saved_paths, frame_stats


def _fit_robust_depth_scale(pred_d: np.ndarray, ref_d: np.ndarray) -> tuple[float, float]:
    """Fit positive linear calibration pred_calibrated = scale * pred_d + shift robustly."""
    if len(pred_d) < 8:
        return 1.0, 0.0
    med_p = float(np.median(pred_d))
    med_r = float(np.median(ref_d))
    mad_p = max(float(np.median(np.abs(pred_d - med_p))), 1e-4)
    mad_r = max(float(np.median(np.abs(ref_d - med_r))), 1e-4)
    scale = float(np.clip(mad_r / mad_p, 0.05, 25.0))
    shift = med_r - scale * med_p
    return scale, shift


def build_manifest_from_uncalibrated_images(
    image_paths: list[Path],
    scene_dir: Path,
    scene_name: str,
    max_edge: int = 640,
    holdout_every: int = 8,
    progress_cb=None,
) -> dict:
    """Run OpenCV SIFT incremental SfM + YOLO26n-depth dense surface fusion (with zero-crash turntable fallback)."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    undist_dir = scene_dir / "undistorted"
    undist_dir.mkdir(parents=True, exist_ok=True)

    if len(image_paths) < 2:
        raise ValueError(f"Need at least 2 images, got {len(image_paths)}")

    if progress_cb:
        progress_cb("sfm_extract", 0.08, "正在提取多视角 SIFT 特征并匹配稀疏结构...")

    sift = cv2.SIFT_create(nfeatures=4500)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    imgs_rgb, kps_list, des_list, names, saved_files = [], [], [], [], []

    for idx, p in enumerate(image_paths):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.array(im, dtype=np.uint8)
        h0, w0 = rgb.shape[:2]
        if max(h0, w0) > max_edge:
            sc = max_edge / float(max(h0, w0))
            rgb = cv2.resize(rgb, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
        fn = f"frame_{idx:04d}.png"
        dst = undist_dir / fn
        imwrite_rgb(dst, rgb)
        saved_files.append(dst)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        imgs_rgb.append(rgb)
        kps_list.append(kp)
        des_list.append(des)
        names.append(fn)

    h, w = imgs_rgb[0].shape[:2]
    f_est = 1.08 * max(h, w)
    K = np.array([[f_est, 0.0, w * 0.5], [0.0, f_est, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    def match_pair(i: int, j: int):
        if des_list[i] is None or des_list[j] is None or len(des_list[i]) < 8 or len(des_list[j]) < 8:
            return [], np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        matches = bf.knnMatch(des_list[i], des_list[j], k=2)
        good = []
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good.append(pair[0])
        pts1 = np.float32([kps_list[i][m.queryIdx].pt for m in good])
        pts2 = np.float32([kps_list[j][m.trainIdx].pt for m in good])
        return good, pts1, pts2

    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pt_cloud: list[np.ndarray] = []
    pt_colors: list[np.ndarray] = []
    obs_map: dict[tuple[int, int], int] = {}

    def _triangulate_checked(Ra, ta, Rb, tb, pts_a, pts_b, matches_ab, img_a_rgb, frame_a, frame_b):
        Pa = K @ np.hstack([Ra, ta])
        Pb = K @ np.hstack([Rb, tb])
        pts4d = cv2.triangulatePoints(Pa, Pb, pts_a.T, pts_b.T)
        w4 = pts4d[3]
        valid_w = np.abs(w4) > 1e-6
        pts3 = (pts4d[:3] / np.where(valid_w, w4, 1e-6)).T
        for m, x3, okw in zip(matches_ab, pts3, valid_w):
            if not okw or not np.all(np.isfinite(x3)) or np.linalg.norm(x3) > 80.0:
                continue
            xa = Ra @ x3 + ta.reshape(3)
            xb = Rb @ x3 + tb.reshape(3)
            if xa[2] <= 0.15 or xb[2] <= 0.15:
                continue
            ua = K[0, 0] * (xa[0] / xa[2]) + K[0, 2]
            va = K[1, 1] * (xa[1] / xa[2]) + K[1, 2]
            ub = K[0, 0] * (xb[0] / xb[2]) + K[0, 2]
            vb = K[1, 1] * (xb[1] / xb[2]) + K[1, 2]
            pa = kps_list[frame_a][m.queryIdx].pt
            pb = kps_list[frame_b][m.trainIdx].pt
            if np.hypot(ua - pa[0], va - pa[1]) > 3.5 or np.hypot(ub - pb[0], vb - pb[1]) > 3.5:
                continue
            existing_a = obs_map.get((frame_a, m.queryIdx))
            existing_b = obs_map.get((frame_b, m.trainIdx))
            if existing_a is not None:
                obs_map[(frame_b, m.trainIdx)] = existing_a
            elif existing_b is not None:
                obs_map[(frame_a, m.queryIdx)] = existing_b
            else:
                pid = len(pt_cloud)
                pt_cloud.append(x3.astype(np.float32))
                pt_colors.append(img_a_rgb[min(int(pa[1]), h - 1), min(int(pa[0]), w - 1)] / 255.0)
                obs_map[(frame_a, m.queryIdx)] = pid
                obs_map[(frame_b, m.trainIdx)] = pid

    # Try candidate initialization pairs (prefer wider baseline j=2..5 first, then 1)
    init_j = None
    best_good, best_p0, best_p1, R1, t1, inliers = [], np.zeros((0, 2)), np.zeros((0, 2)), None, None, None
    cand_order = [j for j in range(2, min(6, len(names)))] + ([1] if len(names) > 1 else [])
    for cand_j in cand_order:
        g, p0, p1 = match_pair(0, cand_j)
        if len(g) < 18 or len(g) <= len(best_good):
            continue
        try:
            E, mask_e = cv2.findEssentialMat(
                np.ascontiguousarray(p0, dtype=np.float64),
                np.ascontiguousarray(p1, dtype=np.float64),
                K,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=2.0,
            )
            if E is None or E.shape[0] < 3 or E.shape[1] < 3:
                continue
            _, R_cand, t_cand, mask_pose = cv2.recoverPose(
                E[:3, :3],
                np.ascontiguousarray(p0, dtype=np.float64),
                np.ascontiguousarray(p1, dtype=np.float64),
                K,
                mask=mask_e,
            )
            inl = mask_pose.ravel() > 0
            if int(inl.sum()) >= 12:
                best_good, best_p0, best_p1, init_j = g, p0, p1, cand_j
                R1, t1, inliers = R_cand, t_cand, inl
        except cv2.error:
            continue

    if init_j is not None and R1 is not None and t1 is not None and inliers is not None:
        R0 = np.eye(3, dtype=np.float64)
        t0 = np.zeros((3, 1), dtype=np.float64)
        poses[0] = (R0, t0)
        poses[init_j] = (R1, t1)
        inl_matches = [m for m, ok in zip(best_good, inliers) if ok]
        _triangulate_checked(R0, t0, R1, t1, best_p0[inliers], best_p1[inliers], inl_matches, imgs_rgb[0], 0, init_j)

        for cur in range(1, len(names)):
            if cur in poses:
                continue
            obj_pts, img_pts = [], []
            seen_pids: set[int] = set()
            for prev in sorted(poses.keys())[-6:] + ([0] if 0 in poses else []):
                good, _, _ = match_pair(prev, cur)
                for m in good:
                    pid = obs_map.get((prev, m.queryIdx))
                    if pid is not None and pid not in seen_pids:
                        seen_pids.add(pid)
                        obj_pts.append(pt_cloud[pid])
                        img_pts.append(kps_list[cur][m.trainIdx].pt)
            if len(obj_pts) < 10:
                continue
            obj_arr = np.asarray(obj_pts, dtype=np.float64)
            img_arr = np.asarray(img_pts, dtype=np.float64)
            try:
                ok, rvec, tvec, pnp_inl = cv2.solvePnPRansac(
                    obj_arr,
                    img_arr,
                    K,
                    None,
                    reprojectionError=4.0,
                    confidence=0.99,
                )
                if ok and pnp_inl is not None and len(pnp_inl) >= 8:
                    inl_idx = pnp_inl.ravel()
                    rvec, tvec = cv2.solvePnPRefineLM(obj_arr[inl_idx], img_arr[inl_idx], K, None, rvec, tvec)
            except cv2.error:
                ok = False
            if not ok:
                continue
            R_c, _ = cv2.Rodrigues(rvec)
            poses[cur] = (R_c, tvec)

            # Triangulate against recent registered views (up to last 3 views) for dense crisp SfM points
            ref_cands = [k for k in sorted(poses.keys()) if k < cur][-3:]
            for prev_ref in ref_cands:
                R_p, t_p = poses[prev_ref]
                good_pc, p_p, p_c = match_pair(prev_ref, cur)
                if len(good_pc) >= 14:
                    try:
                        _, mask_f = cv2.findFundamentalMat(p_p, p_c, cv2.FM_RANSAC, 2.5, 0.99)
                    except cv2.error:
                        mask_f = None
                    if mask_f is not None:
                        valid = mask_f.ravel() > 0
                        v_matches = [mm for mm, ok_m in zip(good_pc, valid) if ok_m]
                        _triangulate_checked(R_p, t_p, R_c, tvec, p_p[valid], p_c[valid], v_matches, imgs_rgb[prev_ref], prev_ref, cur)

    used_fallback = False
    if len(poses) < 4:
        # Smooth turntable / orbital arc fallback around canonical pivot (0, 0, 2.4)
        used_fallback = True
        poses = {}
        pivot = np.array([0.0, 0.0, 2.4], dtype=np.float64)
        for idx in range(len(names)):
            ang = np.deg2rad(-22.0 + 44.0 * (idx / max(len(names) - 1, 1)))
            c, s = np.cos(ang), np.sin(ang)
            R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
            eye = pivot + R.T @ (-pivot)
            tvec = (-R @ eye).reshape(3, 1)
            poses[idx] = (R, tvec)

    if progress_cb:
        progress_cb("depth_fusion", 0.18, "正在融合 YOLO26n-depth 稠密表面点云...")

    # Guarded dense depth-fused augmentation (only add views whose calibrated depth agrees with SfM sparse depth)
    reg_keys = sorted(poses.keys())
    sample_idx = [reg_keys[int(round(i * (len(reg_keys) - 1) / min(4, len(reg_keys) - 1)))] for i in range(min(5, len(reg_keys)))]
    sparse_xyz = np.asarray(pt_cloud, dtype=np.float64) if pt_cloud else np.zeros((0, 3), dtype=np.float64)

    for vk in sample_idx:
        rgb_d, depth_m, _ = MonocularDepthEstimator.infer_rgb_depth(saved_files[vk], imgsz=640, max_edge=max_edge)
        hd, wd = depth_m.shape
        R_i, t_i = poses[vk]
        scale_d, shift_d = 1.0, 0.0
        z_lo, z_hi = 0.25, 35.0
        accept_dense = used_fallback
        if len(sparse_xyz) >= 16:
            xc = sparse_xyz @ R_i.T + t_i.reshape(1, 3)
            zc = xc[:, 2]
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            u_s = fx * (xc[:, 0] / np.maximum(zc, 1e-4)) + cx
            v_s = fy * (xc[:, 1] / np.maximum(zc, 1e-4)) + cy
            vis = (zc > 0.15) & (u_s >= 0) & (u_s < wd - 1) & (v_s >= 0) & (v_s < hd - 1)
            if int(vis.sum()) >= 12:
                ui = np.rint(u_s[vis]).astype(np.int32)
                vi = np.rint(v_s[vis]).astype(np.int32)
                scale_d, shift_d = _fit_robust_depth_scale(depth_m[vi, ui], zc[vis])
                d_cal_vis = scale_d * depth_m[vi, ui] + shift_d
                rel_err = float(np.median(np.abs(d_cal_vis - zc[vis]) / np.maximum(zc[vis], 1e-3)))
                if rel_err < 0.34:
                    accept_dense = True
                    z_lo = max(0.2, float(np.percentile(zc[vis], 5)) * 0.85)
                    z_hi = float(np.percentile(zc[vis], 95)) * 1.15
        elif used_fallback:
            med = float(np.median(depth_m))
            scale_d = 2.4 / max(med, 0.2)

        if accept_dense:
            d_cal = np.clip(depth_m * scale_d + shift_d, z_lo, z_hi)
            stride = max(2, int(np.sqrt((hd * wd) / 2500.0)))
            ys = np.arange(0, hd, stride)
            xs = np.arange(0, wd, stride)
            gx, gy = np.meshgrid(xs, ys)
            z_sub = d_cal[gy, gx].reshape(-1)
            x_c = (gx.reshape(-1) - K[0, 2]) * z_sub / K[0, 0]
            y_c = (gy.reshape(-1) - K[1, 2]) * z_sub / K[1, 1]
            pts_c = np.column_stack([x_c, y_c, z_sub])
            pts_w = (pts_c - t_i.reshape(1, 3)) @ R_i
            cols_sub = rgb_d[gy, gx].reshape(-1, 3) / 255.0
            for p3, c3 in zip(pts_w, cols_sub):
                pt_cloud.append(p3)
                pt_colors.append(c3)

    xyz_np = np.asarray(pt_cloud, dtype=np.float32)
    rgb_np = np.asarray(pt_colors, dtype=np.float32)
    pts_npz = scene_dir / "init_points.npz"
    np.savez_compressed(pts_npz, xyz=xyz_np, rgb=rgb_np)

    records, centers = [], []
    for idx in reg_keys:
        R_i, t_i = poses[idx]
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3] = R_i.astype(np.float32)
        vm[:3, 3] = t_i.reshape(3).astype(np.float32)
        cc = (-R_i.T @ t_i).reshape(3).astype(float).tolist()
        centers.append(cc)
        records.append({"name": names[idx], "viewmat": vm.tolist(), "center": cc})

    centers_np = np.asarray(centers, dtype=np.float64)
    scene_scale = float(max(np.max(np.linalg.norm(centers_np - centers_np.mean(axis=0), axis=1)) * 1.1, 1.0))
    test_indices = {i for i in range(2, len(records) - 1) if (i - 3) % holdout_every == 0}
    if not test_indices and len(records) >= 3:
        test_indices = {len(records) // 2}
    train_views = [r for i, r in enumerate(records) if i not in test_indices]
    test_views = [r for i, r in enumerate(records) if i in test_indices] or [train_views[-1]]

    manifest = {
        "scene_name": scene_name,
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
    return {
        "manifest_path": manifest_path,
        "num_input": len(names),
        "num_registered": len(records),
        "num_init_points": int(len(xyz_np)),
        "used_fallback": used_fallback,
    }


def _b64_preview(img_t: torch.Tensor) -> str:
    u8 = (torch.clamp(img_t, 0.0, 1.0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return base64.b64encode(enc.tobytes()).decode("ascii")


def train_3dgs_streaming(
    manifest_path: str | Path,
    out_ply_path: str | Path,
    num_steps: int = 550,
    max_init_points: int = 45000,
    seed: int = 42,
    gpu_lock: threading.Lock | None = None,
    step_cb=None,
    device: str = "cuda",
) -> dict:
    """Fast GPU 3DGS training with slice-based GPU locking and live intermediate JPEG preview callbacks."""
    set_seed(seed)
    manifest = load_scene_manifest(manifest_path)
    scene_data = load_scene_tensors(manifest, device=device)

    xyz = scene_data["init_xyz"]
    rgb = scene_data["init_rgb"]
    if len(xyz) > max_init_points:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(len(xyz), size=max_init_points, replace=False))
        xyz = xyz[sel]
        rgb = rgb[sel]

    n = len(xyz)
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=min(4, max(n, 1)))
    knn_mean = np.clip(np.mean(dists[:, 1:], axis=1) if dists.ndim == 2 and dists.shape[1] > 1 else np.full((n,), 0.02), 1e-4, 0.4)
    log_scales = np.log(knn_mean)[:, None].repeat(3, axis=1).astype(np.float32)

    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0
    logit_opa = np.full((n,), np.log(0.18 / 0.82), dtype=np.float32)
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
        "scales": 6e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 3.0e-3,
        "shN": 3.0e-3 / 20.0,
    }
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    means_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.02 ** (1.0 / max(num_steps, 1)))

    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0002,
        grow_scale3d=0.012,
        grow_scale2d=0.05,
        prune_scale3d=0.12,
        prune_scale2d=0.15,
        refine_start_iter=min(40, max(20, num_steps // 10)),
        refine_stop_iter=int(num_steps * 0.72),
        reset_every=max(400, num_steps // 2),
        refine_every=35 if num_steps <= 800 else 60,
        absgrad=False,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    bg = torch.zeros((1, 3), dtype=torch.float32, device=device)
    K = scene_data["K"]
    W, H = scene_data["width"], scene_data["height"]
    train_views = scene_data["train"]
    test_view0 = scene_data["test"][0]
    n_train = len(train_views)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    snapshots: list[dict] = []
    slice_size = 25

    for start in range(1, num_steps + 1, slice_size):
        end = min(start + slice_size - 1, num_steps)
        if gpu_lock is not None:
            gpu_lock.acquire()
        try:
            for step in range(start, end + 1):
                view = train_views[int(rng.integers(0, n_train))]
                sh_deg = min(step // max(num_steps // 3, 150), 3)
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
                strategy.step_pre_backward(params=params, optimizers=optimizers, state=state, step=step, info=info)
                pred = torch.clamp(renders[0], 0.0, 1.0)
                gt = view["image"]
                loss = 0.8 * F.l1_loss(pred, gt) + 0.2 * (1.0 - ssim_torch(pred[None], gt[None]))
                loss.backward()
                for opt in optimizers.values():
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                means_scheduler.step()
                strategy.step_post_backward(params=params, optimizers=optimizers, state=state, step=step, info=info, packed=False)

                if step in (1, num_steps) or step % 50 == 0:
                    with torch.no_grad():
                        ev_img = render_tensors(params, test_view0["viewmat"], K, W, H, sh_degree=sh_deg)
                        ev_m = eval_image_metrics(ev_img, test_view0["image"])
                        snap = {
                            "step": step,
                            "num_steps": num_steps,
                            "psnr_db": round(ev_m["psnr_db"], 2),
                            "num_gaussians": int(params["means"].shape[0]),
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                            "preview_b64": _b64_preview(ev_img),
                        }
                        snapshots.append(snap)
                        if step_cb is not None:
                            step_cb(snap)
        finally:
            if gpu_lock is not None:
                gpu_lock.release()

    final_model = GaussianModel.from_torch(params)
    ply_bytes = save_ply(final_model, out_ply_path)
    return {
        "ply_path": str(out_ply_path),
        "ply_mb": round(ply_bytes / (1024.0 * 1024.0), 4),
        "num_gaussians": final_model.num_gaussians,
        "train_time_s": round(time.perf_counter() - t0, 2),
        "snapshots": snapshots,
        "final_psnr_db": snapshots[-1]["psnr_db"] if snapshots else 0.0,
    }


def auto_camera_for_ply(model: GaussianModel, width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray]:
    """Compute sensible default intrinsics K (3x3) and front-facing viewmat (4x4) for an arbitrary imported PLY."""
    center = model.means.mean(axis=0).astype(np.float64)
    dists = np.linalg.norm(model.means - center[None, :], axis=1)
    rad = float(np.percentile(dists, 90)) if len(dists) else 1.5
    rad = max(rad, 0.35)

    fx = fy = 1.05 * max(width, height)
    K = np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)

    eye = center + np.array([0.0, -0.15 * rad, 2.2 * rad], dtype=np.float64)
    forward = center - eye
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= float(np.linalg.norm(right))
    down = np.cross(forward, right)
    R = np.vstack([right, down, forward])
    t = -R @ eye
    vm = np.eye(4, dtype=np.float32)
    vm[:3, :3] = R.astype(np.float32)
    vm[:3, 3] = t.astype(np.float32)
    return K, vm
