"""FastAPI backend for LiteGS-Studio desktop workbench and mobile scan-to-3D H5 app."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import numpy as np
from pydantic import BaseModel
import qrcode
import torch
from gsplat import rasterization

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from litegs.codec.bitstream import CodecConfig, compress_model, decode_from_file
from litegs.codec.importance import ImportanceResult, compute_importance_scores
from litegs.data_utils import load_scene_manifest
from litegs.ply_io import C0, GaussianModel, load_ply, save_ply
from litegs.single_photo_3dgs import MonocularDepthEstimator, depth_to_anisotropic_gaussians
from litegs.trainer import compute_edge_roi_masks, evaluate_model_on_scene, load_scene_tensors, render_tensors
from litegs.web.html_exporter import export_offline_webgl_html, pack_model_for_webgl


STATIC_DIR = Path(__file__).resolve().parent / "static"


class SceneState:
    def __init__(
        self,
        scene_id: str,
        display_name: str,
        orig_model: GaussianModel,
        orig_mb: float,
        K: torch.Tensor,
        width: int,
        height: int,
        default_viewmat: np.ndarray,
        scene_data: dict | None = None,
        edge_masks: dict | None = None,
        is_mobile: bool = False,
        mobile_preview_b64: str | None = None,
    ) -> None:
        self.scene_id = scene_id
        self.display_name = display_name
        self.orig_model = orig_model
        self.orig_tensors = orig_model.to_torch("cuda")
        self.orig_mb = orig_mb
        self.K = K
        self.width = width
        self.height = height
        self.default_viewmat = default_viewmat
        self.scene_data = scene_data
        self.edge_masks = edge_masks
        self.is_mobile = is_mobile
        self.mobile_preview_b64 = mobile_preview_b64
        self.center = orig_model.means.mean(axis=0).astype(np.float32)
        dists = np.linalg.norm(orig_model.means - self.center[None, :], axis=1)
        self.radius = float(np.percentile(dists, 90)) if len(dists) else 1.5
        self.importance: ImportanceResult | None = None
        self.variants: dict[str, dict] = {
            "orig": {
                "variant_id": "orig",
                "label": f"原始未压缩 PLY ({orig_mb:.2f} MB)",
                "model": orig_model,
                "tensors": self.orig_tensors,
                "disk_mb": round(orig_mb, 4),
                "ratio": 1.0,
                "num_gaussians": orig_model.num_gaussians,
                "keep_mask": np.arange(orig_model.num_gaussians, dtype=np.int64),
            }
        }


class StudioManager:
    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.scenes: dict[str, SceneState] = {}
        self.latest_mobile_scene_id: str | None = None
        self.experiment_summary: dict = {}
        self.port: int = 8080

    def load_initial_scenes(self) -> None:
        summary_p = ROOT / "outputs" / "metrics" / "experiment_summary.json"
        if summary_p.exists():
            self.experiment_summary = json.loads(summary_p.read_text(encoding="utf-8"))

        display_map = {
            "poster_hd": "Poster 高清海报 (文字细节)",
            "dozer_hd": "Dozer 360° 工程车辆 (曲面材质)",
        }
        data_root = ROOT / "data"
        discovered = []
        if data_root.exists():
            for d in sorted(data_root.iterdir()):
                if d.is_dir() and (d / "manifest.json").exists():
                    discovered.append((d.name, display_map.get(d.name, f"自定义实拍场景 ({d.name})")))

        for scene_id, display in discovered:
            m_path = ROOT / "data" / scene_id / "manifest.json"
            ply_path = ROOT / "outputs" / "models" / f"{scene_id}_baseline.ply"
            if not (m_path.exists() and ply_path.exists()):
                continue
            manifest = load_scene_manifest(m_path)
            sdata = load_scene_tensors(manifest, device="cuda")
            emasks = compute_edge_roi_masks(sdata, top_frac=0.20)
            orig_model = load_ply(ply_path)
            orig_mb = ply_path.stat().st_size / (1024.0 * 1024.0)
            default_vm = sdata["test"][0]["viewmat"].detach().cpu().numpy()

            st = SceneState(
                scene_id=scene_id,
                display_name=display,
                orig_model=orig_model,
                orig_mb=orig_mb,
                K=sdata["K"],
                width=sdata["width"],
                height=sdata["height"],
                default_viewmat=default_vm,
                scene_data=sdata,
                edge_masks=emasks,
            )
            st.importance = compute_importance_scores(
                orig_model, views=sdata["train"], K=sdata["K"], width=sdata["width"], height=sdata["height"], device="cuda"
            )

            # Register precomputed matched ~0.34 variants if present on disk
            for v_key, label_prefix, fname in [
                ("vanilla", "Vanilla MesonGS 复现", f"{scene_id}_vanilla_mesongs_tau0.34.mesongs"),
                ("ours_full", "本文 Edge-Size-MesonGS", f"{scene_id}_ours_full_tau0.34.mesongs"),
            ]:
                fp = ROOT / "outputs" / "compressed" / fname
                if fp.exists():
                    dec_m, _ = decode_from_file(fp)
                    d_mb = fp.stat().st_size / (1024.0 * 1024.0)
                    # Determine approximate keep mask for 3D prune map visualization
                    scores = st.importance.score_ours if v_key == "ours_full" else st.importance.score_vanilla
                    k_keep = min(dec_m.num_gaussians, orig_model.num_gaussians)
                    km = np.sort(np.argpartition(scores, orig_model.num_gaussians - k_keep)[orig_model.num_gaussians - k_keep :])
                    st.variants[v_key] = {
                        "variant_id": v_key,
                        "label": f"{label_prefix} ({d_mb:.2f} MB, {orig_mb/max(d_mb,1e-4):.1f}×)",
                        "model": dec_m,
                        "tensors": dec_m.to_torch("cuda"),
                        "disk_mb": round(d_mb, 4),
                        "ratio": round(orig_mb / max(d_mb, 1e-4), 2),
                        "num_gaussians": dec_m.num_gaussians,
                        "file_path": str(fp),
                        "keep_mask": km,
                    }
            self.scenes[scene_id] = st


STUDIO = StudioManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STUDIO.load_initial_scenes()
    try:
        MonocularDepthEstimator.get_model()
    except Exception as exc:
        print(f"[WARN] Depth model preload skipped: {exc}")
    yield


app = FastAPI(title="LiteGS-Studio Interactive Workbench", lifespan=lifespan)


def _get_ipv4_candidates() -> list[str]:
    ips: list[str] = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip not in ips and not ip.startswith("127."):
            ips.insert(0, ip)
    except Exception:
        pass
    if not ips:
        ips.append("127.0.0.1")
    return ips


def _build_orbit_viewmat(st: SceneState, yaw_deg: float, pitch_deg: float, zoom: float, pan_x: float, pan_y: float, view_idx: int) -> torch.Tensor:
    if view_idx >= 0 and st.scene_data is not None and view_idx < len(st.scene_data["test"]):
        base_vm = st.scene_data["test"][view_idx]["viewmat"].detach().cpu().numpy()
    else:
        base_vm = st.default_viewmat.copy()

    if abs(yaw_deg) < 1e-4 and abs(pitch_deg) < 1e-4 and abs(zoom - 1.0) < 1e-4 and abs(pan_x) < 1e-4 and abs(pan_y) < 1e-4:
        return torch.tensor(base_vm, dtype=torch.float32, device="cuda")

    R0 = base_vm[:3, :3]
    t0 = base_vm[:3, 3]
    c0 = -R0.T @ t0
    pivot = st.center + np.array([pan_x, pan_y, 0.0], dtype=np.float32) * st.radius * 0.5
    rel = c0 - pivot

    cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    R_delta = R0.T @ (Ry @ Rx) @ R0
    new_c = pivot + (R_delta @ rel) / max(zoom, 0.2)
    new_R = R0 @ R_delta.T
    new_t = -new_R @ new_c
    vm = np.eye(4, dtype=np.float32)
    vm[:3, :3] = new_R
    vm[:3, 3] = new_t
    return torch.tensor(vm, dtype=torch.float32, device="cuda")


def _encode_jpg_b64(img_u8: np.ndarray, quality: int = 88) -> str:
    bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(enc.tobytes()).decode("ascii")


def _render_variant_mode(
    st: SceneState,
    variant_id: str,
    vm: torch.Tensor,
    K: torch.Tensor,
    w: int,
    h: int,
    render_mode: str,
) -> np.ndarray:
    var = st.variants.get(variant_id) or st.variants["orig"]
    tensors = var["tensors"]

    if render_mode == "rgb":
        img_t = render_tensors(tensors, vm, K, w, h, sh_degree=3)
        return (img_t.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

    if render_mode == "ellipsoids":
        # Shrink scales slightly & color by local 3D orientation for crystal-clear Gaussian ellipsoid inspection
        bg = torch.tensor([[0.04, 0.06, 0.09]], dtype=torch.float32, device="cuda")
        q = tensors["quats"]
        col = torch.clamp(torch.abs(q[:, 1:4]) * 0.9 + 0.15, 0.1, 1.0)
        renders, _, _ = rasterization(
            means=tensors["means"],
            quats=q,
            scales=torch.exp(tensors["scales"] - 0.35),
            opacities=torch.sigmoid(tensors["opacities"]),
            colors=col,
            viewmats=vm[None],
            Ks=K[None],
            width=w,
            height=h,
            sh_degree=None,
            packed=False,
            backgrounds=bg,
            render_mode="RGB",
        )
        return (torch.clamp(renders[0], 0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)

    if render_mode == "prune_map":
        n0 = st.orig_model.num_gaussians
        cols = torch.zeros((n0, 3), dtype=torch.float32, device="cuda")
        cols[:, 0] = 0.92
        cols[:, 1] = 0.18
        cols[:, 2] = 0.22  # Pruned = crimson red
        km = var.get("keep_mask")
        if km is not None and len(km) > 0:
            km_t = torch.tensor(km, dtype=torch.long, device="cuda")
            cols[km_t, 0] = 0.10
            cols[km_t, 1] = 0.88
            cols[km_t, 2] = 0.45  # Kept = emerald green
        bg = torch.tensor([[0.04, 0.06, 0.09]], dtype=torch.float32, device="cuda")
        renders, _, _ = rasterization(
            means=st.orig_tensors["means"],
            quats=st.orig_tensors["quats"],
            scales=torch.exp(st.orig_tensors["scales"]),
            opacities=torch.sigmoid(st.orig_tensors["opacities"]),
            colors=cols,
            viewmats=vm[None],
            Ks=K[None],
            width=w,
            height=h,
            sh_degree=None,
            packed=False,
            backgrounds=bg,
            render_mode="RGB",
        )
        return (torch.clamp(renders[0], 0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)

    if render_mode == "error_heatmap":
        ref_t = render_tensors(st.orig_tensors, vm, K, w, h, sh_degree=3)
        var_t = render_tensors(tensors, vm, K, w, h, sh_degree=3)
        diff = torch.mean(torch.abs(ref_t - var_t), dim=2).cpu().numpy()
        heat_u8 = np.clip(diff * 5.0 * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    raise HTTPException(status_code=400, detail=f"Unknown render_mode: {render_mode}")


class RenderPairReq(BaseModel):
    scene_id: str
    left_variant: str = "orig"
    right_variant: str = "ours_full"
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    view_idx: int = 0
    render_mode: str = "rgb"


class CompressReq(BaseModel):
    scene_id: str
    target_mb: float = 2.0
    edge_protect: bool = True
    use_raht: bool = True
    use_euler: bool = True
    use_shN_vq: bool = True
    finetune_steps: int = 0


class AblationReq(BaseModel):
    scene_id: str = "poster_hd"
    prune_keep_ratio: float = 0.34
    use_edge_protection: bool = True
    use_raht: bool = True
    use_euler: bool = True
    use_shN_vq: bool = True
    use_edge_mixed_quant: bool = True


class ExportHtmlReq(BaseModel):
    scene_id: str
    variant_id: str = "ours_full"


@app.get("/", response_class=HTMLResponse)
def index_page():
    return (STATIC_DIR / "desktop.html").read_text(encoding="utf-8")


@app.get("/mobile", response_class=HTMLResponse)
def mobile_page():
    return (STATIC_DIR / "mobile.html").read_text(encoding="utf-8")


@app.get("/api/network_info")
def get_network_info(ip: str | None = None, port: int = 8080):
    ips = _get_ipv4_candidates()
    active_ip = ip if (ip and ip in ips) else ips[0]
    mobile_url = f"http://{active_ip}:{port}/mobile"
    qr = qrcode.QRCode(box_size=8, border=2)
    qr.add_data(mobile_url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    qr_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "ips": ips,
        "active_ip": active_ip,
        "port": port,
        "mobile_url": mobile_url,
        "qr_png_b64": qr_b64,
        "latest_mobile_scene_id": STUDIO.latest_mobile_scene_id,
    }


@app.get("/api/scenes")
def list_scenes():
    out = []
    for sid, st in STUDIO.scenes.items():
        variants = [
            {
                "variant_id": v["variant_id"],
                "label": v["label"],
                "disk_mb": v["disk_mb"],
                "ratio": v["ratio"],
                "num_gaussians": v["num_gaussians"],
            }
            for v in st.variants.values()
        ]
        n_test = len(st.scene_data["test"]) if st.scene_data is not None else 0
        out.append(
            {
                "scene_id": sid,
                "display_name": st.display_name,
                "width": st.width,
                "height": st.height,
                "orig_mb": round(st.orig_mb, 4),
                "orig_gaussians": st.orig_model.num_gaussians,
                "num_test_views": n_test,
                "is_mobile": st.is_mobile,
                "variants": variants,
            }
        )
    return {
        "scenes": out,
        "latest_mobile_scene_id": STUDIO.latest_mobile_scene_id,
        "experiment_summary": STUDIO.experiment_summary,
    }


@app.post("/api/render")
def render_pair(req: RenderPairReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    with STUDIO.gpu_lock:
        t0 = time.perf_counter()
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)
        left_u8 = _render_variant_mode(st, req.left_variant, vm, st.K, st.width, st.height, "rgb" if req.render_mode == "error_heatmap" else req.render_mode)
        right_u8 = _render_variant_mode(st, req.right_variant, vm, st.K, st.width, st.height, req.render_mode)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "left_b64": _encode_jpg_b64(left_u8),
        "right_b64": _encode_jpg_b64(right_u8),
        "render_ms": round(dt_ms, 2),
        "fps_est": round(1000.0 / max(dt_ms / 2.0, 0.5), 1),
    }


@app.post("/api/compress")
def compress_live(req: CompressReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    out_file = ROOT / "outputs" / "compressed" / f"live_{req.scene_id}.mesongs"
    with STUDIO.gpu_lock:
        if st.importance is None:
            st.importance = compute_importance_scores(
                st.orig_model,
                views=st.scene_data["train"] if st.scene_data else None,
                K=st.K if st.scene_data else None,
                width=st.width if st.scene_data else None,
                height=st.height if st.scene_data else None,
                device="cuda",
            )
        cfg = CodecConfig(
            mode_name="live_custom",
            use_importance_prune=True,
            use_edge_protection=req.edge_protect,
            use_edge_mixed_quant=req.edge_protect,
            use_raht=req.use_raht,
            use_euler=req.use_euler,
            use_hemisphere_canon=req.use_euler,
            use_shN_vq=req.use_shN_vq,
            finetune_steps=req.finetune_steps,
        )
        res = compress_model(
            st.orig_model,
            out_file,
            config=cfg,
            target_mb=req.target_mb,
            train_views=st.scene_data["train"] if st.scene_data else None,
            K=st.K if st.scene_data else None,
            width=st.width if st.scene_data else None,
            height=st.height if st.scene_data else None,
            importance=st.importance,
            device="cuda",
        )
        dec_m: GaussianModel = res["decoded_model"]
        d_mb = res["encode"]["total_mb"]
        ratio = round(st.orig_mb / max(d_mb, 1e-4), 2)
        eval_res = (
            evaluate_model_on_scene(dec_m, st.scene_data, device="cuda", edge_roi_masks=st.edge_masks)
            if st.scene_data is not None
            else {"mean_psnr_db": None, "mean_ssim": None, "mean_edge_roi_psnr_db": None}
        )
        st.variants["live_custom"] = {
            "variant_id": "live_custom",
            "label": f"现场实时压缩 ({d_mb:.2f} MB, {ratio:.1f}×)",
            "model": dec_m,
            "tensors": dec_m.to_torch("cuda"),
            "disk_mb": d_mb,
            "ratio": ratio,
            "num_gaussians": dec_m.num_gaussians,
            "file_path": str(out_file),
            "keep_mask": res["keep_mask_orig_indices"],
        }

    return {
        "variant_id": "live_custom",
        "file_path": str(out_file),
        "total_bytes": res["encode"]["total_bytes"],
        "disk_mb": d_mb,
        "orig_mb": round(st.orig_mb, 4),
        "ratio": ratio,
        "kept_gaussians": dec_m.num_gaussians,
        "encode_time_s": res["encode"]["encode_time_s"],
        "decode_time_s": res["decode_time_s"],
        "plan": res["plan"],
        "channel_bytes": res["encode"]["channel_bytes"],
        "eval": {
            "mean_psnr_db": eval_res.get("mean_psnr_db"),
            "mean_ssim": eval_res.get("mean_ssim"),
            "mean_edge_roi_psnr_db": eval_res.get("mean_edge_roi_psnr_db"),
        },
    }


@app.post("/api/ablation")
def run_live_ablation(req: AblationReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None or st.scene_data is None:
        raise HTTPException(status_code=404, detail="Multi-view scene not found")
    out_file = ROOT / "outputs" / "compressed" / f"ablation_live_{req.scene_id}.mesongs"
    with STUDIO.gpu_lock:
        cfg = CodecConfig(
            mode_name="ablation_live",
            prune_keep_ratio=req.prune_keep_ratio,
            octree_depth=12,
            sh0_bits=7,
            scale_bits=6,
            euler_bits=6,
            opacity_bits=6,
            shN_keep_ratio=0.25 if req.use_shN_vq else 0.0,
            shN_codebook_k=512 if req.use_shN_vq else 0,
            use_importance_prune=True,
            use_edge_protection=req.use_edge_protection,
            use_euler=req.use_euler,
            use_hemisphere_canon=req.use_euler,
            use_raht=req.use_raht,
            use_edge_mixed_quant=req.use_edge_mixed_quant,
            use_shN_vq=req.use_shN_vq,
            finetune_steps=0,
        )
        res = compress_model(
            st.orig_model,
            out_file,
            config=cfg,
            train_views=st.scene_data["train"],
            K=st.K,
            width=st.width,
            height=st.height,
            importance=st.importance,
            device="cuda",
        )
        dec_m = res["decoded_model"]
        ev = evaluate_model_on_scene(dec_m, st.scene_data, device="cuda", edge_roi_masks=st.edge_masks)
        tv = st.scene_data["test"][0]
        img_t = render_tensors(dec_m.to_torch("cuda"), tv["viewmat"], st.K, st.width, st.height)
        u8 = (img_t.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

    return {
        "disk_mb": res["encode"]["total_mb"],
        "ratio": round(st.orig_mb / max(res["encode"]["total_mb"], 1e-4), 2),
        "mean_psnr_db": round(ev["mean_psnr_db"], 3),
        "mean_ssim": round(ev["mean_ssim"], 4),
        "mean_edge_roi_psnr_db": round(ev.get("mean_edge_roi_psnr_db", ev["mean_psnr_db"]), 3),
        "preview_b64": _encode_jpg_b64(u8),
    }


@app.post("/api/export_html")
def export_html(req: ExportHtmlReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    var = st.variants.get(req.variant_id) or st.variants.get("ours_full") or st.variants["orig"]
    fn = f"{req.scene_id}_{var['variant_id']}_offline.html"
    out_p = ROOT / "outputs" / "exports" / fn
    info = export_offline_webgl_html(
        var["model"],
        out_p,
        scene_name=st.display_name,
        orig_mb=st.orig_mb,
        compressed_mb=var["disk_mb"],
        init_viewmat=st.default_viewmat,
        max_points=85000,
    )
    return {**info, "download_url": f"/api/download_export/{fn}", "filename": fn}


@app.get("/api/download_export/{filename}")
def download_export(filename: str):
    p = ROOT / "outputs" / "exports" / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Export file not found")
    return FileResponse(p, filename=p.name, media_type="text/html")


@app.get("/api/mobile_scene_payload/{scene_id}")
def get_mobile_scene_payload(scene_id: str, variant_id: str = "ours_full"):
    st = STUDIO.scenes.get(scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    var = st.variants.get(variant_id) or st.variants.get("live_custom") or st.variants["orig"]
    raw_bytes, meta = pack_model_for_webgl(var["model"], max_points=65000)
    meta["init_viewmat"] = st.default_viewmat.reshape(-1).tolist()
    return {
        "scene_id": scene_id,
        "display_name": st.display_name,
        "orig_mb": round(st.orig_mb, 2),
        "compressed_mb": round(var["disk_mb"], 2),
        "ratio": round(st.orig_mb / max(var["disk_mb"], 1e-4), 1),
        "meta": meta,
        "payload_b64": base64.b64encode(raw_bytes).decode("ascii"),
    }


@app.post("/api/mobile_photo_to_3d")
async def mobile_photo_to_3d(file: UploadFile = File(...), target_mb: float = Form(1.5)):
    t0 = time.perf_counter()
    uid = uuid.uuid4().hex[:8]
    up_dir = ROOT / "outputs" / "mobile_uploads" / uid
    up_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "photo.jpg").suffix or ".jpg"
    raw_photo = up_dir / f"input{suffix}"
    raw_photo.write_bytes(await file.read())

    rgb_u8, depth_m, depth_res = MonocularDepthEstimator.infer_rgb_depth(raw_photo, imgsz=640, max_edge=512)
    np.savez_compressed(up_dir / "depth.npz", rgb=rgb_u8, depth_m=depth_m)

    model, K_np, vm_center = depth_to_anisotropic_gaussians(rgb_u8, depth_m, target_points=140000)
    raw_ply = up_dir / "raw_depth_3dgs.ply"
    raw_bytes = save_ply(model, raw_ply)
    raw_mb = raw_bytes / (1024.0 * 1024.0)

    comp_file = up_dir / "compressed.mesongs"
    with STUDIO.gpu_lock:
        cfg = CodecConfig(mode_name="mobile_edge_size", use_edge_protection=True, use_edge_mixed_quant=True, finetune_steps=0)
        comp_res = compress_model(model, comp_file, config=cfg, target_mb=target_mb, device="cuda")
        dec_m: GaussianModel = comp_res["decoded_model"]
        d_mb = comp_res["encode"]["total_mb"]
        ratio = round(raw_mb / max(d_mb, 1e-4), 1)

        scene_id = f"mobile_{uid}"
        H, W = rgb_u8.shape[:2]
        K_t = torch.tensor(K_np, dtype=torch.float32, device="cuda")
        st = SceneState(
            scene_id=scene_id,
            display_name=f"手机实拍 #{uid} ({d_mb:.2f} MB)",
            orig_model=model,
            orig_mb=raw_mb,
            K=K_t,
            width=W,
            height=H,
            default_viewmat=vm_center,
            is_mobile=True,
        )
        st.variants["ours_full"] = {
            "variant_id": "ours_full",
            "label": f"手机单图 3D 压缩 ({d_mb:.2f} MB, {ratio}×)",
            "model": dec_m,
            "tensors": dec_m.to_torch("cuda"),
            "disk_mb": d_mb,
            "ratio": ratio,
            "num_gaussians": dec_m.num_gaussians,
            "file_path": str(comp_file),
            "keep_mask": comp_res["keep_mask_orig_indices"],
        }
        STUDIO.scenes[scene_id] = st
        STUDIO.latest_mobile_scene_id = scene_id

    # Depth preview heatmap for mobile display
    d_norm = np.clip((depth_m - depth_m.min()) / max(float(depth_m.max() - depth_m.min()), 1e-4), 0, 1)
    d_col = cv2.cvtColor(cv2.applyColorMap((d_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    depth_b64 = _encode_jpg_b64(d_col, quality=85)

    gl_raw, gl_meta = pack_model_for_webgl(dec_m, max_points=65000)
    gl_meta["init_viewmat"] = vm_center.reshape(-1).tolist()

    return {
        "scene_id": scene_id,
        "total_time_s": round(time.perf_counter() - t0, 2),
        "depth_infer_ms": depth_res["infer_ms"],
        "orig_gaussians": model.num_gaussians,
        "orig_mb": round(raw_mb, 2),
        "compressed_gaussians": dec_m.num_gaussians,
        "compressed_mb": round(d_mb, 2),
        "ratio": ratio,
        "depth_preview_b64": depth_b64,
        "meta": gl_meta,
        "payload_b64": base64.b64encode(gl_raw).decode("ascii"),
    }


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")


if __name__ == "__main__":
    main()
