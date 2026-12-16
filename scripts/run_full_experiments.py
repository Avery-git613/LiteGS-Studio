"""Run comprehensive compression, ablation, failure boundary, and single-photo 3DGS experiments."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litegs.codec.bitstream import CodecConfig, compress_model, decode_from_file
from litegs.codec.importance import compute_importance_scores
from litegs.codec.size_planner import plan_compression_for_budget
from litegs.codec.transforms import raht_transform
from litegs.data_utils import load_scene_manifest
from litegs.experiments.plotting import (
    plot_fig01_architecture,
    plot_fig02_storage_breakdown,
    plot_fig03_unit_tests_sanity,
    plot_fig04_rd_curves,
    plot_fig06_keep_prune_saliency,
    plot_fig08_ablation,
    plot_fig09_failure_diagnosis,
    plot_fig10_single_photo_3dgs,
    plot_visual_comparison_grid,
)
from litegs.ply_io import GaussianModel, load_ply, save_ply
from litegs.single_photo_3dgs import MonocularDepthEstimator, depth_to_anisotropic_gaussians
from litegs.trainer import compute_edge_roi_masks, evaluate_model_on_scene, load_scene_tensors, render_tensors
from litegs.web.html_exporter import export_offline_webgl_html


def _render_u8(model: GaussianModel, viewmat: torch.Tensor, K: torch.Tensor, W: int, H: int) -> np.ndarray:
    t = model.to_torch("cuda")
    img = render_tensors(t, viewmat, K, W, H, sh_degree=3)
    return (img.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def _auto_high_edge_crop(gt_u8: np.ndarray, crop_w: int, crop_h: int) -> tuple[int, int, int, int]:
    """Find the richest high-frequency edge region (e.g. text/detail) automatically for zoom comparison."""
    import cv2

    gray = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mag = np.hypot(cv2.Scharr(gray, cv2.CV_32F, 1, 0), cv2.Scharr(gray, cv2.CV_32F, 0, 1))
    h, w = gray.shape
    cw = min(crop_w, w // 2)
    ch = min(crop_h, h // 2)
    best_score = -1.0
    best_box = (w // 4, h // 4, w // 4 + cw, h // 4 + ch)
    step = 8
    for y in range(16, h - ch - 16, step):
        for x in range(16, w - cw - 16, step):
            sc = float(mag[y : y + ch, x : x + cw].mean())
            if sc > best_score:
                best_score = sc
                best_box = (x, y, x + cw, y + ch)
    return best_box


def evaluate_scene_suite(
    scene_key: str,
    manifest_path: Path,
    ply_path: Path,
    comp_dir: Path,
    fig_dir: Path,
    vis_view_name: str | None = None,
) -> dict:
    """Run all 4 methods across Rate-Distortion operating points + visual comparison on one scene."""
    manifest = load_scene_manifest(manifest_path)
    scene_data = load_scene_tensors(manifest, device="cuda")
    orig_model = load_ply(ply_path)
    orig_bytes = int(ply_path.stat().st_size)
    orig_mb = orig_bytes / (1024.0 * 1024.0)

    edge_masks = compute_edge_roi_masks(scene_data, top_frac=0.20)
    orig_eval = evaluate_model_on_scene(orig_model, scene_data, device="cuda", edge_roi_masks=edge_masks)
    print(
        f"\n=== [{scene_key}] Orig N={orig_model.num_gaussians:,}, PLY={orig_mb:.2f} MB, "
        f"PSNR={orig_eval['mean_psnr_db']:.2f} dB, EdgeROI={orig_eval['mean_edge_roi_psnr_db']:.2f} dB ==="
    )

    imp = compute_importance_scores(
        orig_model,
        views=scene_data["train"],
        K=scene_data["K"],
        width=scene_data["width"],
        height=scene_data["height"],
        device="cuda",
    )

    # Target compression operating points (~35x, ~24x, ~18x, ~12x, ~8x)
    keep_ratios = [0.16, 0.24, 0.34, 0.48, 0.65]
    rd_points: dict[str, list[dict]] = {
        "baseline": [],
        "vanilla_mesongs": [],
        "ours_no_ilp": [],
        "ours_full": [],
    }

    mid_idx = 2  # ~0.34 keep ratio (~20x compression) for matched visual comparison
    matched_models: dict[str, tuple[GaussianModel, dict]] = {}

    for r_idx, tau in enumerate(keep_ratios):
        shN_r = 0.0 if tau <= 0.18 else (0.25 if tau <= 0.36 else 0.45)
        shN_k = 0 if shN_r == 0.0 else (256 if tau <= 0.26 else (512 if tau <= 0.40 else 1024))

        # 1) Baseline: random/naive pruning + uniform 6-bit scalar quant (no RAHT, no Euler, no edge boost)
        cfg_base = CodecConfig(
            mode_name="baseline",
            prune_keep_ratio=tau,
            octree_depth=11,
            sh0_bits=6,
            scale_bits=5,
            euler_bits=5,
            opacity_bits=5,
            shN_keep_ratio=0.0,
            shN_codebook_k=0,
            use_importance_prune=False,
            use_edge_protection=False,
            use_euler=False,
            use_hemisphere_canon=False,
            use_raht=False,
            use_edge_mixed_quant=False,
            use_shN_vq=False,
            finetune_steps=0,
        )
        # 2) Vanilla MesonGS (ECCV'24 reproduction)
        cfg_van = CodecConfig(
            mode_name="vanilla_mesongs",
            prune_keep_ratio=tau,
            octree_depth=12,
            sh0_bits=7,
            scale_bits=6,
            euler_bits=6,
            opacity_bits=6,
            shN_keep_ratio=shN_r,
            shN_codebook_k=shN_k,
            use_importance_prune=True,
            use_edge_protection=False,
            use_euler=True,
            use_hemisphere_canon=True,
            use_raht=True,
            use_edge_mixed_quant=False,
            use_shN_vq=shN_k > 0,
            finetune_steps=0,
        )
        # 3) Ours w/o ILP/FT (Edge-Curvature protection + Edge mixed quant)
        cfg_edge = CodecConfig(
            mode_name="ours_no_ilp",
            prune_keep_ratio=tau,
            octree_depth=12,
            sh0_bits=7,
            scale_bits=6,
            euler_bits=6,
            opacity_bits=6,
            shN_keep_ratio=shN_r,
            shN_codebook_k=shN_k,
            use_importance_prune=True,
            use_edge_protection=True,
            use_euler=True,
            use_hemisphere_canon=True,
            use_raht=True,
            use_edge_mixed_quant=True,
            use_shN_vq=shN_k > 0,
            finetune_steps=0,
        )

        for method_key, cfg in [
            ("baseline", cfg_base),
            ("vanilla_mesongs", cfg_van),
            ("ours_no_ilp", cfg_edge),
        ]:
            out_f = comp_dir / f"{scene_key}_{method_key}_tau{tau:.2f}.mesongs"
            res = compress_model(
                orig_model,
                out_f,
                config=cfg,
                train_views=scene_data["train"],
                K=scene_data["K"],
                width=scene_data["width"],
                height=scene_data["height"],
                importance=imp,
                device="cuda",
            )
            ev = evaluate_model_on_scene(res["decoded_model"], scene_data, device="cuda", edge_roi_masks=edge_masks)
            pt = {
                "tau": tau,
                "disk_bytes": res["encode"]["total_bytes"],
                "disk_mb": res["encode"]["total_mb"],
                "ratio": round(orig_mb / max(res["encode"]["total_mb"], 1e-4), 2),
                "encode_s": res["encode"]["encode_time_s"],
                "decode_s": res["decode_time_s"],
                "channel_bytes": res["encode"]["channel_bytes"],
                **ev,
            }
            rd_points[method_key].append(pt)
            if r_idx == mid_idx:
                matched_models[method_key] = (res["decoded_model"], pt, res["keep_mask_orig_indices"])
            print(
                f"  [{method_key:15s} tau={tau:.2f}] N={ev['num_gaussians']:6d} | "
                f"Size={pt['disk_mb']:.2f} MB ({pt['ratio']:4.1f}x) | "
                f"PSNR={ev['mean_psnr_db']:.2f} dB | EdgeROI={ev['mean_edge_roi_psnr_db']:.2f} dB"
            )

        # 4) Ours Full (match Vanilla's exact disk MB via 0-1 ILP budget + 150-step fast FT!)
        van_mb = rd_points["vanilla_mesongs"][-1]["disk_mb"]
        cfg_full = CodecConfig(
            mode_name="ours_full",
            use_importance_prune=True,
            use_edge_protection=True,
            use_euler=True,
            use_hemisphere_canon=True,
            use_raht=True,
            use_edge_mixed_quant=True,
            use_shN_vq=True,
            finetune_steps=150,
        )
        out_f_full = comp_dir / f"{scene_key}_ours_full_tau{tau:.2f}.mesongs"
        res_full = compress_model(
            orig_model,
            out_f_full,
            config=cfg_full,
            target_mb=van_mb,
            train_views=scene_data["train"],
            K=scene_data["K"],
            width=scene_data["width"],
            height=scene_data["height"],
            importance=imp,
            device="cuda",
        )
        ev_full = evaluate_model_on_scene(res_full["decoded_model"], scene_data, device="cuda", edge_roi_masks=edge_masks)
        pt_full = {
            "tau": res_full["keep_ratio_actual"],
            "disk_bytes": res_full["encode"]["total_bytes"],
            "disk_mb": res_full["encode"]["total_mb"],
            "ratio": round(orig_mb / max(res_full["encode"]["total_mb"], 1e-4), 2),
            "encode_s": res_full["encode"]["encode_time_s"],
            "finetune_s": res_full["finetune_time_s"],
            "decode_s": res_full["decode_time_s"],
            "channel_bytes": res_full["encode"]["channel_bytes"],
            "plan": res_full["plan"],
            **ev_full,
        }
        rd_points["ours_full"].append(pt_full)
        if r_idx == mid_idx:
            matched_models["ours_full"] = (res_full["decoded_model"], pt_full, res_full["keep_mask_orig_indices"])
        print(
            f"  [ours_full       bgt={van_mb:.2f}] N={ev_full['num_gaussians']:6d} | "
            f"Size={pt_full['disk_mb']:.2f} MB ({pt_full['ratio']:4.1f}x) | "
            f"PSNR={ev_full['mean_psnr_db']:.2f} dB | EdgeROI={ev_full['mean_edge_roi_psnr_db']:.2f} dB"
        )

    # Render matched visual comparison on chosen test view
    test_item = scene_data["test"][0]
    if vis_view_name is not None:
        for tv in scene_data["test"]:
            if tv["name"] == vis_view_name:
                test_item = tv
                break

    gt_u8 = (test_item["image"].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    W, H = scene_data["width"], scene_data["height"]
    crop_box = _auto_high_edge_crop(gt_u8, max(W // 4, 80), max(H // 4, 80))

    orig_u8 = _render_u8(orig_model, test_item["viewmat"], scene_data["K"], W, H)
    panels = [(f"原始 PLY ({orig_mb:.1f} MB)\nPSNR {orig_eval['mean_psnr_db']:.2f} dB", orig_u8)]
    for k, title_prefix in [
        ("baseline", "朴素基线"),
        ("vanilla_mesongs", "Vanilla MesonGS"),
        ("ours_no_ilp", "仅边缘保护"),
        ("ours_full", "本文完整版"),
    ]:
        mdl, pt_m, _ = matched_models[k]
        u8 = _render_u8(mdl, test_item["viewmat"], scene_data["K"], W, H)
        panels.append((f"{title_prefix} ({pt_m['disk_mb']:.2f} MB, {pt_m['ratio']:.0f}×)\nPSNR {pt_m['mean_psnr_db']:.2f} dB", u8))

    if scene_key == "poster_hd":
        vis_path = fig_dir / "fig05_poster_text_zoom_comparison.png"
        vis_title = f"Poster 高清场景同等约 20× 体积下多方案重建与细小文字局部放大对比 ({test_item['name']})"
    else:
        vis_path = fig_dir / "fig07_scene2_visual_comparison.png"
        vis_title = f"Dozer 360° 复杂三维场景同等高倍压缩多方案视觉与几何边缘对比 ({test_item['name']})"
    plot_visual_comparison_grid(vis_title, gt_u8, panels, crop_box, vis_path)

    # Also save salience / keep-prune distribution figure and storage breakdown for poster_hd
    if scene_key == "poster_hd":
        plot_fig02_storage_breakdown(orig_mb, matched_models["ours_full"][1]["channel_bytes"], fig_dir / "fig02_attribute_storage_breakdown.png")
        plot_fig06_keep_prune_saliency(
            orig_model.means,
            imp.eta_salience,
            matched_models["vanilla_mesongs"][2],
            matched_models["ours_no_ilp"][2],
            fig_dir / "fig06_keep_prune_saliency_3d.png",
        )

    # Export offline standalone WebGL HTML for matched compressed ours_full
    export_dir = ROOT / "outputs" / "exports"
    export_info = export_offline_webgl_html(
        matched_models["ours_full"][0],
        export_dir / f"{scene_key}_compressed_offline.html",
        scene_name=scene_key,
        orig_mb=orig_mb,
        compressed_mb=matched_models["ours_full"][1]["disk_mb"],
        init_viewmat=test_item["viewmat"].cpu().numpy(),
        max_points=85000,
    )

    return {
        "scene_name": scene_key,
        "width": W,
        "height": H,
        "orig_ply_bytes": orig_bytes,
        "orig_ply_mb": round(orig_mb, 4),
        "orig_eval": orig_eval,
        "rd_points": rd_points,
        "matched_summary": {k: v[1] for k, v in matched_models.items()},
        "offline_html_export": export_info,
    }


def run_ablation_and_failure_diagnosis(comp_dir: Path, fig_dir: Path) -> tuple[list[dict], dict]:
    """Run 6 single-variable ablations on poster_hd and failure boundary diagnosis on dozer_hd."""
    # 1. Ablation on poster_hd around ~0.34 keep ratio
    poster_manifest = load_scene_manifest(ROOT / "data" / "poster_hd" / "manifest.json")
    poster_data = load_scene_tensors(poster_manifest, device="cuda")
    poster_model = load_ply(ROOT / "outputs" / "models" / "poster_hd_baseline.ply")
    edge_masks = compute_edge_roi_masks(poster_data, top_frac=0.20)
    imp = compute_importance_scores(
        poster_model,
        views=poster_data["train"],
        K=poster_data["K"],
        width=poster_data["width"],
        height=poster_data["height"],
        device="cuda",
    )

    ablation_configs = [
        ("1. 完整版 (Edge+ILP+RAHT+FT)", CodecConfig(prune_keep_ratio=0.34, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512, use_edge_protection=True, use_euler=True, use_hemisphere_canon=True, use_raht=True, use_edge_mixed_quant=True, use_shN_vq=True, finetune_steps=150)),
        ("2. 去除 150 步快速微调", CodecConfig(prune_keep_ratio=0.34, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512, use_edge_protection=True, use_euler=True, use_hemisphere_canon=True, use_raht=True, use_edge_mixed_quant=True, use_shN_vq=True, finetune_steps=0)),
        ("3. 去除边缘梯度+曲率保护", CodecConfig(prune_keep_ratio=0.34, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512, use_edge_protection=False, use_euler=True, use_hemisphere_canon=True, use_raht=True, use_edge_mixed_quant=False, use_shN_vq=True, finetune_steps=0)),
        ("4. 去除正交 RAHT 变换", CodecConfig(prune_keep_ratio=0.34, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512, use_edge_protection=False, use_euler=True, use_hemisphere_canon=True, use_raht=False, use_edge_mixed_quant=False, use_shN_vq=True, finetune_steps=0)),
        ("5. 去除欧拉角与半球规范化", CodecConfig(prune_keep_ratio=0.34, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512, use_edge_protection=False, use_euler=False, use_hemisphere_canon=False, use_raht=True, use_edge_mixed_quant=False, use_shN_vq=True, finetune_steps=0)),
        ("6. 去除高阶球谐 VQ (shN=0)", CodecConfig(prune_keep_ratio=0.34, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.0, shN_codebook_k=0, use_edge_protection=False, use_euler=True, use_hemisphere_canon=True, use_raht=True, use_edge_mixed_quant=False, use_shN_vq=False, finetune_steps=0)),
    ]

    ablation_rows = []
    for idx, (lbl, cfg) in enumerate(ablation_configs):
        res = compress_model(
            poster_model,
            comp_dir / f"ablation_{idx}.mesongs",
            config=cfg,
            train_views=poster_data["train"],
            K=poster_data["K"],
            width=poster_data["width"],
            height=poster_data["height"],
            importance=imp,
            device="cuda",
        )
        ev = evaluate_model_on_scene(res["decoded_model"], poster_data, device="cuda", edge_roi_masks=edge_masks)
        ablation_rows.append({"label": lbl, "disk_mb": res["encode"]["total_mb"], **ev})
        print(f"[Ablation] {lbl}: Size={res['encode']['total_mb']:.2f} MB | PSNR={ev['mean_psnr_db']:.2f} dB | EdgeROI={ev['mean_edge_roi_psnr_db']:.2f} dB")

    ilp_demo = plan_compression_for_budget(poster_model.num_gaussians, target_mb=2.0, importance_scores=imp.score_ours)
    plot_fig08_ablation(ablation_rows, ilp_demo.__dict__, fig_dir / "fig08_ablation_study.png")

    # 2. Failure boundary diagnosis on dozer_hd (50x extreme collapse + shN=0 vs shN VQ specular loss)
    dozer_manifest = load_scene_manifest(ROOT / "data" / "dozer_hd" / "manifest.json")
    dozer_data = load_scene_tensors(dozer_manifest, device="cuda")
    dozer_model = load_ply(ROOT / "outputs" / "models" / "dozer_hd_baseline.ply")
    imp_d = compute_importance_scores(
        dozer_model, views=dozer_data["train"], K=dozer_data["K"], width=dozer_data["width"], height=dozer_data["height"], device="cuda"
    )
    tv = dozer_data["test"][min(2, len(dozer_data["test"]) - 1)]
    gt_u8 = (tv["image"].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    W, H = dozer_data["width"], dozer_data["height"]
    crop_box = _auto_high_edge_crop(gt_u8, 180, 120)

    cfg_ext = CodecConfig(prune_keep_ratio=0.05, octree_depth=9, sh0_bits=4, scale_bits=4, euler_bits=4, opacity_bits=4, shN_keep_ratio=0.0, shN_codebook_k=0, use_edge_protection=False)
    res_ext = compress_model(dozer_model, comp_dir / "dozer_extreme_fail.mesongs", config=cfg_ext, importance=imp_d, device="cuda")
    ev_ext = evaluate_model_on_scene(res_ext["decoded_model"], dozer_data, device="cuda")

    cfg_nosh = CodecConfig(prune_keep_ratio=0.35, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.0, shN_codebook_k=0)
    res_nosh = compress_model(dozer_model, comp_dir / "dozer_no_shN.mesongs", config=cfg_nosh, importance=imp_d, device="cuda")
    ev_nosh = evaluate_model_on_scene(res_nosh["decoded_model"], dozer_data, device="cuda")

    cfg_sh = CodecConfig(prune_keep_ratio=0.35, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.60, shN_codebook_k=1024)
    res_sh = compress_model(dozer_model, comp_dir / "dozer_with_shN.mesongs", config=cfg_sh, importance=imp_d, device="cuda")
    ev_sh = evaluate_model_on_scene(res_sh["decoded_model"], dozer_data, device="cuda")

    plot_fig09_failure_diagnosis(
        gt_u8,
        _render_u8(res_ext["decoded_model"], tv["viewmat"], dozer_data["K"], W, H),
        f"{res_ext['encode']['total_mb']:.2f} MB, PSNR {ev_ext['mean_psnr_db']:.2f} dB",
        _render_u8(res_nosh["decoded_model"], tv["viewmat"], dozer_data["K"], W, H),
        _render_u8(res_sh["decoded_model"], tv["viewmat"], dozer_data["K"], W, H),
        crop_box,
        fig_dir / "fig09_failure_boundary_diagnosis.png",
    )

    fail_diag = {
        "extreme_50x": {"disk_mb": res_ext["encode"]["total_mb"], "psnr_db": ev_ext["mean_psnr_db"], "ssim": ev_ext["mean_ssim"]},
        "no_shN": {"disk_mb": res_nosh["encode"]["total_mb"], "psnr_db": ev_nosh["mean_psnr_db"], "ssim": ev_nosh["mean_ssim"]},
        "with_shN_vq": {"disk_mb": res_sh["encode"]["total_mb"], "psnr_db": ev_sh["mean_psnr_db"], "ssim": ev_sh["mean_ssim"]},
    }
    return ablation_rows, fail_diag


def run_single_photo_benchmark(comp_dir: Path, fig_dir: Path) -> dict:
    """Benchmark single-photo YOLO26-depth -> anisotropic 3DGS -> Edge-Size-MesonGS compression."""
    sample_photo = ROOT / "assets" / "sample_mobile_input.jpg"
    if not sample_photo.exists():
        sample_photo = ROOT / "data" / "poster_hd" / "undistorted_4" / "frame_00001.png"

    t0 = time.perf_counter()
    rgb_u8, depth_m, depth_info = MonocularDepthEstimator.infer_rgb_depth(sample_photo, imgsz=640, max_edge=640)
    np.savez_compressed(comp_dir / "single_photo_depth.npz", rgb=rgb_u8, depth_m=depth_m)

    t_build0 = time.perf_counter()
    model, K_np, vm_center = depth_to_anisotropic_gaussians(rgb_u8, depth_m, target_points=140000)
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    raw_ply = comp_dir / "single_photo_raw.ply"
    raw_bytes = save_ply(model, raw_ply)
    raw_mb = raw_bytes / (1024.0 * 1024.0)

    comp_file = comp_dir / "single_photo_compressed.mesongs"
    cfg = CodecConfig(mode_name="single_photo_edge", use_edge_protection=True, use_edge_mixed_quant=True, finetune_steps=0)
    res = compress_model(model, comp_file, config=cfg, target_mb=1.5, device="cuda")
    dec_model: GaussianModel = res["decoded_model"]
    total_s = time.perf_counter() - t0

    H, W = rgb_u8.shape[:2]
    K_t = torch.tensor(K_np, dtype=torch.float32, device="cuda")

    def _orbit_vm(yaw_deg: float) -> torch.Tensor:
        rad = np.deg2rad(yaw_deg)
        c, s = np.cos(rad), np.sin(rad)
        med_z = float(np.median(depth_m))
        pivot = np.array([0.0, 0.0, med_z], dtype=np.float32)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
        eye = pivot + R.T @ (-pivot)
        vm = np.eye(4, dtype=np.float32)
        vm[:3, :3] = R
        vm[:3, 3] = -R @ eye
        return torch.tensor(vm, dtype=torch.float32, device="cuda")

    r_left = _render_u8(dec_model, _orbit_vm(-10.0), K_t, W, H)
    r_center = _render_u8(dec_model, torch.tensor(vm_center, dtype=torch.float32, device="cuda"), K_t, W, H)
    r_right = _render_u8(dec_model, _orbit_vm(10.0), K_t, W, H)

    meta_text = f"原始 {raw_mb:.1f} MB -> {res['encode']['total_mb']:.2f} MB ({raw_mb/res['encode']['total_mb']:.1f}×), 总耗时 {total_s:.2f}s"
    plot_fig10_single_photo_3dgs(rgb_u8, depth_m, r_center, r_left, r_right, meta_text, fig_dir / "fig10_single_photo_depth_3dgs.png")

    export_offline_webgl_html(
        dec_model,
        ROOT / "outputs" / "exports" / "single_photo_demo_offline.html",
        scene_name="Single-Photo-3DGS",
        orig_mb=raw_mb,
        compressed_mb=res["encode"]["total_mb"],
        init_viewmat=vm_center,
        max_points=90000,
    )

    return {
        "input_photo": str(sample_photo),
        "width": W,
        "height": H,
        "depth_infer_ms": depth_info["infer_ms"],
        "build_gaussians_ms": round(build_ms, 2),
        "orig_gaussians": model.num_gaussians,
        "orig_ply_mb": round(raw_mb, 4),
        "compressed_gaussians": dec_model.num_gaussians,
        "compressed_mb": res["encode"]["total_mb"],
        "compression_ratio": round(raw_mb / max(res["encode"]["total_mb"], 1e-4), 2),
        "total_pipeline_s": round(total_s, 3),
    }


def main() -> None:
    comp_dir = ROOT / "outputs" / "compressed"
    fig_dir = ROOT / "outputs" / "figures"
    metrics_dir = ROOT / "outputs" / "metrics"
    assets_dir = ROOT / "assets"
    comp_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1 & Fig 3 (Architecture & Unit Test Sanity)
    plot_fig01_architecture(fig_dir / "fig01_pipeline_architecture.png")
    raht_in = np.array([4.0, 8.0, 6.0, 2.0], dtype=np.float32)
    raht_out = raht_transform(raht_in, np.array([0, 1, 2, 3], dtype=np.uint64), num_bits=3)
    ilp_recs = []
    # Run quick ILP sanity plot on poster_hd
    poster_m = load_ply(ROOT / "outputs" / "models" / "poster_hd_baseline.ply")
    for bgt in [1.5, 2.5, 4.0]:
        r_b = compress_model(poster_m, comp_dir / f"ilp_check_{bgt}.mesongs", target_mb=bgt, device="cuda")
        ilp_recs.append({"budget_mb": bgt, "actual_mb": r_b["encode"]["total_mb"]})
    plot_fig03_unit_tests_sanity(raht_in, raht_out, ilp_recs, fig_dir / "fig03_unit_tests_sanity.png")

    # Main multi-scene RD experiments
    scenes_summary = {}
    scenes_summary["poster_hd"] = evaluate_scene_suite(
        "poster_hd",
        ROOT / "data" / "poster_hd" / "manifest.json",
        ROOT / "outputs" / "models" / "poster_hd_baseline.ply",
        comp_dir,
        fig_dir,
        vis_view_name="frame_00001.png",
    )
    scenes_summary["dozer_hd"] = evaluate_scene_suite(
        "dozer_hd",
        ROOT / "data" / "dozer_hd" / "manifest.json",
        ROOT / "outputs" / "models" / "dozer_hd_baseline.ply",
        comp_dir,
        fig_dir,
    )
    plot_fig04_rd_curves(scenes_summary, fig_dir / "fig04_rd_curves_multi_scene.png")

    # Ablation & Failure Diagnosis
    ablation_rows, fail_diag = run_ablation_and_failure_diagnosis(comp_dir, fig_dir)

    # Single-photo Depth -> 3DGS -> MesonGS Benchmark
    single_photo_summary = run_single_photo_benchmark(comp_dir, fig_dir)

    full_summary = {
        "gpu": torch.cuda.get_device_name(0),
        "ilp_budget_checks": ilp_recs,
        "scenes": scenes_summary,
        "ablation": ablation_rows,
        "failure_diagnosis": fail_diag,
        "single_photo_pipeline": single_photo_summary,
    }
    (metrics_dir / "experiment_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Sync selected showcase figures to assets/ for GitHub README
    for fn in [
        "fig01_pipeline_architecture.png",
        "fig04_rd_curves_multi_scene.png",
        "fig05_poster_text_zoom_comparison.png",
        "fig10_single_photo_depth_3dgs.png",
    ]:
        src = fig_dir / fn
        if src.exists():
            shutil.copy2(src, assets_dir / fn)

    print("\n=== ALL FULL EXPERIMENTS & 10 FIGURES COMPLETED ===")


if __name__ == "__main__":
    main()
