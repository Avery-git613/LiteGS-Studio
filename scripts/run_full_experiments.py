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
from litegs.codec.progressive import decode_progressive_bytes, encode_progressive_to_file
from litegs.codec.size_planner import plan_compression_for_budget
from litegs.codec.transforms import raht_transform
from litegs.creator import build_manifest_from_uncalibrated_images, extract_sharp_frames_from_video, train_3dgs_streaming
from litegs.data_utils import imread_rgb, load_scene_manifest
from litegs.experiments.plotting import (
    plot_fig01_architecture,
    plot_fig02_storage_breakdown,
    plot_fig03_unit_tests_sanity,
    plot_fig04_rd_curves,
    plot_fig06_keep_prune_saliency,
    plot_fig08_ablation,
    plot_fig09_failure_diagnosis,
    plot_fig10_single_photo_3dgs,
    plot_fig11_bonsai_and_subject_crop,
    plot_fig12_roi_foveated,
    plot_fig13_progressive_streaming,
    plot_fig14_video_live_growth,
    plot_visual_comparison_grid,
)
from litegs.ply_io import GaussianModel, load_ply, save_ply
from litegs.scene_editor import clean_floaters_sor, select_3d_gaussians_from_2d_box
from litegs.single_photo_3dgs import MonocularDepthEstimator, depth_to_anisotropic_gaussians
from litegs.trainer import compute_edge_roi_masks, eval_image_metrics, evaluate_model_on_scene, load_scene_tensors, render_tensors
from litegs.web.html_exporter import export_offline_webgl_html
from litegs.web.video_exporter import export_split_curtain_turntable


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
        plot_visual_comparison_grid(vis_title, gt_u8, panels, crop_box, vis_path)
    elif scene_key == "dozer_hd":
        vis_path = fig_dir / "fig07_scene2_visual_comparison.png"
        vis_title = f"Dozer 360° 复杂三维场景同等高倍压缩多方案视觉与几何边缘对比 ({test_item['name']})"
        plot_visual_comparison_grid(vis_title, gt_u8, panels, crop_box, vis_path)

    # Pre-encode 3-layer progressive stream (.msgp) for matched ours_full model
    prog_info = encode_progressive_to_file(
        matched_models["ours_full"][0],
        CodecConfig(mode_name=f"{scene_key}_prog", octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512),
        comp_dir / f"{scene_key}_ours_prog.msgp",
        device="cuda",
    )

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
        "progressive_summary": prog_info,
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


def run_v2_feature_benchmarks(comp_dir: Path, fig_dir: Path, scenes_summary: dict) -> dict:
    """Run quantitative benchmarks for v2.0 features: Bonsai subject crop, ROI lock, progressive TTFF, video creation."""
    import base64
    import cv2
    from gsplat import rasterization

    # 1. Fig 11: Bonsai_HD matched comparison + SOR floater removal & 3D Subject Cropping
    bonsai_man = load_scene_manifest(ROOT / "data" / "bonsai_hd" / "manifest.json")
    bonsai_data = load_scene_tensors(bonsai_man, device="cuda")
    bonsai_orig = load_ply(ROOT / "outputs" / "models" / "bonsai_hd_baseline.ply")
    tv_b = bonsai_data["test"][0]
    W_b, H_b = bonsai_data["width"], bonsai_data["height"]
    gt_b = (tv_b["image"].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

    b_cleaned, _, sor_info = clean_floaters_sor(bonsai_orig)
    box_crop = (0.27, 0.12, 0.73, 0.88)
    subj_mask = select_3d_gaussians_from_2d_box(
        b_cleaned, b_cleaned.to_torch("cuda"), tv_b["viewmat"], bonsai_data["K"], W_b, H_b, box_crop, mode="crop_subject"
    )
    subj_model = b_cleaned.subset(np.sort(np.where(subj_mask)[0]))
    subj_res = compress_model(
        subj_model,
        comp_dir / "bonsai_cropped_subject.mesongs",
        config=CodecConfig(mode_name="bonsai_subj", use_edge_protection=True, use_edge_mixed_quant=True),
        target_mb=0.45,
        device="cuda",
    )

    b_van_m, _ = decode_from_file(comp_dir / "bonsai_hd_vanilla_mesongs_tau0.34.mesongs")
    b_ours_m, _ = decode_from_file(comp_dir / "bonsai_hd_ours_full_tau0.34.mesongs")
    b_sc = scenes_summary["bonsai_hd"]
    b_van_pt = b_sc["matched_summary"]["vanilla_mesongs"]
    b_our_pt = b_sc["matched_summary"]["ours_full"]
    plot_fig11_bonsai_and_subject_crop(
        gt_b,
        _render_u8(bonsai_orig, tv_b["viewmat"], bonsai_data["K"], W_b, H_b),
        _render_u8(b_van_m, tv_b["viewmat"], bonsai_data["K"], W_b, H_b),
        _render_u8(b_ours_m, tv_b["viewmat"], bonsai_data["K"], W_b, H_b),
        _render_u8(subj_res["decoded_model"], tv_b["viewmat"], bonsai_data["K"], W_b, H_b),
        box_crop,
        [
            "真值参考 (GT)",
            f"原始 PLY ({b_sc['orig_ply_mb']:.1f} MB)\n框选目标主体",
            f"Vanilla ({b_van_pt['disk_mb']:.2f} MB)\nPSNR {b_van_pt['mean_psnr_db']:.2f} dB",
            f"本文完整版 ({b_our_pt['disk_mb']:.2f} MB)\nPSNR {b_our_pt['mean_psnr_db']:.2f} dB",
            f"去噪+抠主体压缩 ({subj_res['encode']['total_mb']:.2f} MB)\n留 {subj_res['kept_gaussians']:,} 点 ({b_sc['orig_ply_mb']/subj_res['encode']['total_mb']:.0f}×)",
        ],
        fig_dir / "fig11_bonsai_visual_and_subject_crop.png",
    )

    # 2. Fig 12: Interactive 3D ROI Foveated Text Protection on Poster_HD under ultra-tight ~0.42 MB budget
    p_man = load_scene_manifest(ROOT / "data" / "poster_hd" / "manifest.json")
    p_data = load_scene_tensors(p_man, device="cuda")
    p_orig = load_ply(ROOT / "outputs" / "models" / "poster_hd_baseline.ply")
    p_imp = compute_importance_scores(p_orig, views=p_data["train"], K=p_data["K"], width=p_data["width"], height=p_data["height"], device="cuda")
    tv_p = p_data["test"][0]
    W_p, H_p = p_data["width"], p_data["height"]
    gt_p = (tv_p["image"].cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    x0, y0, x1, y1 = _auto_high_edge_crop(gt_p, max(W_p // 3, 96), max(H_p // 4, 96))
    roi_box_norm = (x0 / float(W_p), y0 / float(H_p), x1 / float(W_p), y1 / float(H_p))
    roi_mask = select_3d_gaussians_from_2d_box(
        p_orig, p_orig.to_torch("cuda"), tv_p["viewmat"], p_data["K"], W_p, H_p, roi_box_norm, mode="lock_roi"
    )

    budget_roi = 0.42
    res_std = compress_model(
        p_orig,
        comp_dir / "poster_roi_bench_std.mesongs",
        config=CodecConfig(mode_name="std_tight", finetune_steps=120),
        target_mb=budget_roi,
        train_views=p_data["train"],
        K=p_data["K"],
        width=W_p,
        height=H_p,
        importance=p_imp,
        roi_mask=None,
        device="cuda",
    )
    res_roi = compress_model(
        p_orig,
        comp_dir / "poster_roi_bench_locked.mesongs",
        config=CodecConfig(mode_name="roi_tight", finetune_steps=120),
        target_mb=budget_roi,
        train_views=p_data["train"],
        K=p_data["K"],
        width=W_p,
        height=H_p,
        importance=p_imp,
        roi_mask=roi_mask,
        device="cuda",
    )
    std_u8 = _render_u8(res_std["decoded_model"], tv_p["viewmat"], p_data["K"], W_p, H_p)
    roi_u8 = _render_u8(res_roi["decoded_model"], tv_p["viewmat"], p_data["K"], W_p, H_p)

    # Golden highlight render showing depth-gated 3D ROI subset
    roi_sub = p_orig.subset(np.where(roi_mask)[0]).to_torch("cuda")
    gold_col = torch.tensor([[1.0, 0.8, 0.12]], dtype=torch.float32, device="cuda").expand(int(roi_mask.sum()), 3)
    _, a_roi, _ = rasterization(
        means=roi_sub["means"], quats=roi_sub["quats"], scales=torch.exp(roi_sub["scales"]),
        opacities=torch.sigmoid(roi_sub["opacities"]), colors=gold_col, viewmats=tv_p["viewmat"][None],
        Ks=p_data["K"][None], width=W_p, height=H_p, sh_degree=None, packed=False, render_mode="RGB"
    )
    a_np = np.clip(a_roi[0, :, :, 0].detach().cpu().numpy(), 0.0, 1.0)
    roi_vis = np.clip(gt_p.astype(np.float32) * (1.0 - 0.45 * a_np[:, :, None]) + np.array([255, 204, 21])[None, None, :] * (0.45 * a_np[:, :, None]), 0, 255).astype(np.uint8)

    def _box_psnr(im_u8: np.ndarray) -> float:
        mse = float(np.mean(((im_u8[y0:y1, x0:x1].astype(np.float32) - gt_p[y0:y1, x0:x1].astype(np.float32)) / 255.0) ** 2))
        return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    std_roi_psnr = _box_psnr(std_u8)
    locked_roi_psnr = _box_psnr(roi_u8)
    roi_info = {
        "budget_mb": budget_roi,
        "roi_count": int(roi_mask.sum()),
        "std_mb": res_std["encode"]["total_mb"],
        "roi_mb": res_roi["encode"]["total_mb"],
        "std_roi_psnr": round(std_roi_psnr, 2),
        "roi_locked_psnr": round(locked_roi_psnr, 2),
        "roi_gain_db": round(locked_roi_psnr - std_roi_psnr, 2),
    }
    plot_fig12_roi_foveated(gt_p, std_u8, roi_u8, roi_vis, (x0, y0, x1, y1), roi_info, fig_dir / "fig12_interactive_roi_foveated_protection.png")

    # 3. Fig 13: 3-Layer Progressive Streaming & Weak-Net TTFF on Bonsai_HD
    prog_p = comp_dir / "bonsai_hd_ours_prog.msgp"
    raw_prog = prog_p.read_bytes()
    _, meta_full = decode_progressive_bytes(raw_prog, max_layer=2)
    ends = meta_full["layer_byte_ends"]
    prog_records, layer_imgs = [], []
    for li, end_b in enumerate(ends):
        m_li, dmeta = decode_progressive_bytes(raw_prog[:end_b], max_layer=li)
        t_li = m_li.to_torch("cuda")
        img_t = render_tensors(t_li, tv_b["viewmat"], bonsai_data["K"], W_b, H_b, sh_degree=3 if li == 2 else 0)
        psnr_v = float(eval_image_metrics(img_t, tv_b["image"])["psnr_db"])
        mb_v = end_b / (1024.0 * 1024.0)
        prog_records.append(
            {
                "layer": li,
                "bytes": end_b,
                "mb": round(mb_v, 4),
                "pct_bytes": round(100.0 * end_b / len(raw_prog), 1),
                "num_gaussians": m_li.num_gaussians,
                "decode_ms": dmeta["decode_time_ms"],
                "psnr_db": round(psnr_v, 2),
                "ttff_500kbs": round((end_b / 1024.0) / 500.0, 2),
            }
        )
        layer_imgs.append((img_t.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    plot_fig13_progressive_streaming(prog_records, layer_imgs, fig_dir / "fig13_progressive_streaming_ttff.png")

    # 4. Fig 14: Video Keyframe Extraction + Live 550-step 3DGS Training Growth + Compression
    vid_p = ROOT / "outputs" / "samples" / "sample_ring_video.mp4"
    vid_work = ROOT / "outputs" / "created_scenes" / "bench_sample_video"
    kf_paths, kf_stats = extract_sharp_frames_from_video(vid_p, vid_work / "kf", num_frames=16, max_edge=640)
    man_v = build_manifest_from_uncalibrated_images(kf_paths, vid_work / "scene", "bench_sample_video", max_edge=640)
    tr_v = train_3dgs_streaming(man_v["manifest_path"], vid_work / "vid_raw.ply", num_steps=550, device="cuda")
    vid_model = load_ply(vid_work / "vid_raw.ply")
    vid_man = load_scene_manifest(man_v["manifest_path"])
    vid_sdata = load_scene_tensors(vid_man, device="cuda")
    vid_comp = compress_model(
        vid_model,
        comp_dir / "sample_video_compressed.mesongs",
        config=CodecConfig(mode_name="video_bench", finetune_steps=60),
        target_mb=1.2,
        train_views=vid_sdata["train"],
        K=vid_sdata["K"],
        width=vid_sdata["width"],
        height=vid_sdata["height"],
        device="cuda",
    )
    tv_v = vid_sdata["test"][0]
    vid_comp_u8 = _render_u8(vid_comp["decoded_model"], tv_v["viewmat"], vid_sdata["K"], vid_sdata["width"], vid_sdata["height"])

    def _b64_to_rgb(b64_s: str) -> np.ndarray:
        arr = np.frombuffer(base64.b64decode(b64_s), dtype=np.uint8)
        return cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    snaps = tr_v["snapshots"]
    s_early = snaps[min(1, len(snaps) - 1)]
    s_mid = snaps[len(snaps) // 2]
    vid_meta = {
        "num_init_points": man_v["num_init_points"],
        "num_registered": man_v["num_registered"],
        "orig_mb": tr_v["ply_mb"],
        "compressed_mb": vid_comp["encode"]["total_mb"],
        "ratio": round(tr_v["ply_mb"] / max(vid_comp["encode"]["total_mb"], 1e-4), 1),
        "train_time_s": tr_v["train_time_s"],
        "final_psnr_db": tr_v["final_psnr_db"],
    }
    plot_fig14_video_live_growth(
        imread_rgb(kf_paths[0]),
        [
            (f"2. Step {s_early['step']} ({s_early['num_gaussians']:,}点)\nPSNR {s_early['psnr_db']:.2f} dB", _b64_to_rgb(s_early["preview_b64"])),
            (f"3. Step {s_mid['step']} ({s_mid['num_gaussians']:,}点)\nPSNR {s_mid['psnr_db']:.2f} dB", _b64_to_rgb(s_mid["preview_b64"])),
        ],
        vid_comp_u8,
        [{"step": s["step"], "psnr_db": s["psnr_db"]} for s in snaps],
        vid_meta,
        fig_dir / "fig14_video_creation_live_growth.png",
    )

    return {
        "bonsai_subject_crop": {**sor_info, "cropped_gaussians": subj_res["kept_gaussians"], "cropped_compressed_mb": subj_res["encode"]["total_mb"]},
        "interactive_roi_protection": roi_info,
        "progressive_streaming": prog_records,
        "video_creation": vid_meta,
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
    poster_m = load_ply(ROOT / "outputs" / "models" / "poster_hd_baseline.ply")
    for bgt in [1.5, 2.5, 4.0]:
        r_b = compress_model(poster_m, comp_dir / f"ilp_check_{bgt}.mesongs", target_mb=bgt, device="cuda")
        ilp_recs.append({"budget_mb": bgt, "actual_mb": r_b["encode"]["total_mb"]})
    plot_fig03_unit_tests_sanity(raht_in, raht_out, ilp_recs, fig_dir / "fig03_unit_tests_sanity.png")

    # Main 3-scene RD experiments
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
    scenes_summary["bonsai_hd"] = evaluate_scene_suite(
        "bonsai_hd",
        ROOT / "data" / "bonsai_hd" / "manifest.json",
        ROOT / "outputs" / "models" / "bonsai_hd_baseline.ply",
        comp_dir,
        fig_dir,
    )
    plot_fig04_rd_curves(scenes_summary, fig_dir / "fig04_rd_curves_multi_scene.png")

    # Ablation & Failure Diagnosis
    ablation_rows, fail_diag = run_ablation_and_failure_diagnosis(comp_dir, fig_dir)

    # Single-photo Depth -> 3DGS -> MesonGS Benchmark
    single_photo_summary = run_single_photo_benchmark(comp_dir, fig_dir)

    # v2.0 Feature Benchmarks (Fig 11-14)
    v2_bench = run_v2_feature_benchmarks(comp_dir, fig_dir, scenes_summary)

    # Showcase split-curtain turntable video/GIF export benchmark for poster_hd
    p_man = load_scene_manifest(ROOT / "data" / "poster_hd" / "manifest.json")
    p_sdata = load_scene_tensors(p_man, device="cuda")
    p_van, _ = decode_from_file(comp_dir / "poster_hd_vanilla_mesongs_tau0.34.mesongs")
    p_our, _ = decode_from_file(comp_dir / "poster_hd_ours_full_tau0.34.mesongs")
    class _StubSt:
        width = p_sdata["width"]
        height = p_sdata["height"]
        K = p_sdata["K"]
        center = p_our.means.mean(axis=0).astype(np.float32)
        radius = float(np.percentile(np.linalg.norm(p_our.means - center[None, :], axis=1), 90))
        default_viewmat = p_sdata["test"][0]["viewmat"].detach().cpu().numpy()
        scene_data = p_sdata
        variants = {
            "vanilla": {"label": "Vanilla MesonGS", "tensors": p_van.to_torch("cuda")},
            "ours_full": {"label": "Edge-Size-MesonGS", "tensors": p_our.to_torch("cuda")},
        }
    def _stub_pose(st, yaw_deg, pitch_deg, zoom, px, py, vidx):
        R0 = st.default_viewmat[:3, :3]; t0 = st.default_viewmat[:3, 3]; c0 = -R0.T @ t0
        cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
        cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        Rd = R0.T @ (Ry @ Rx) @ R0
        nc = st.center + (Rd @ (c0 - st.center)) / max(zoom, 0.2)
        nR = R0 @ Rd.T; vm = np.eye(4, dtype=np.float32); vm[:3, :3] = nR; vm[:3, 3] = -nR @ nc
        return torch.tensor(vm, dtype=torch.float32, device="cuda")

    vid_exp = export_split_curtain_turntable(
        _StubSt(), "vanilla", "ours_full", None,
        ROOT / "outputs" / "exports" / "poster_hd_showcase_compare.mp4",
        ROOT / "outputs" / "exports" / "poster_hd_showcase_compare.gif",
        pose_fn=_stub_pose, num_frames=40, fps=16
    )

    full_summary = {
        "gpu": torch.cuda.get_device_name(0),
        "ilp_budget_checks": ilp_recs,
        "scenes": scenes_summary,
        "ablation": ablation_rows,
        "failure_diagnosis": fail_diag,
        "single_photo_pipeline": single_photo_summary,
        "v2_benchmarks": v2_bench,
        "showcase_video_export": vid_exp,
    }
    (metrics_dir / "experiment_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for fn in [
        "fig01_pipeline_architecture.png",
        "fig04_rd_curves_multi_scene.png",
        "fig05_poster_text_zoom_comparison.png",
        "fig10_single_photo_depth_3dgs.png",
        "fig11_bonsai_visual_and_subject_crop.png",
        "fig12_interactive_roi_foveated_protection.png",
        "fig13_progressive_streaming_ttff.png",
        "fig14_video_creation_live_growth.png",
    ]:
        src = fig_dir / fn
        if src.exists():
            shutil.copy2(src, assets_dir / fn)
    gif_src = ROOT / "outputs" / "exports" / "poster_hd_showcase_compare.gif"
    if gif_src.exists() and gif_src.stat().st_size < 1.8 * 1024 * 1024:
        shutil.copy2(gif_src, assets_dir / "showcase_split_curtain.gif")

    print("\n=== ALL 3-SCENE & v2.0 FULL EXPERIMENTS & 14 FIGURES COMPLETED ===")


if __name__ == "__main__":
    main()
