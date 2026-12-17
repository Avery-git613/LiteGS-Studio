"""FastAPI backend for LiteGS-Studio v3.1 workbench: 3D editing, ROI compression, progressive streaming, video/PLY creator, and mobile sync."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
import json
from pathlib import Path
import socket
import sys
import threading
import time
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.background import BackgroundTask
from litegs.web.adaptive import refine, reselect
from litegs.web.ply_views import cameras
from litegs.web.showcase import formation_frames
import numpy as np
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
from litegs.web.roi_trial import compare_roi
import qrcode
import torch
from gsplat import rasterization

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from litegs.codec.bitstream import CodecConfig, compress_model, decode_from_file
from litegs.codec.importance import ImportanceResult, compute_importance_scores
from litegs.codec.progressive import decode_progressive_bytes, encode_progressive_to_file
from litegs.creator import (
    auto_camera_for_ply,
    build_manifest_from_uncalibrated_images,
    extract_sharp_frames_from_video,
    train_3dgs_streaming,
)
from litegs.data_utils import load_scene_manifest
from litegs.ply_io import GaussianModel, load_ply, save_ply
from litegs.scene_editor import (
    clean_floaters_sor,
    pick_3d_surface_anchor,
    project_3d_pins,
    select_3d_gaussians_from_2d_box,
)
from litegs.single_photo_3dgs import MonocularDepthEstimator, depth_to_anisotropic_gaussians
from litegs.trainer import compute_edge_roi_masks, eval_image_metrics, evaluate_model_on_scene, load_scene_tensors, render_tensors
from litegs.web.html_exporter import export_offline_webgl_html, pack_model_for_webgl
from litegs.web.video_exporter import export_split_curtain_turntable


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
        self.base_orig_model = orig_model
        self.orig_model = orig_model
        self.orig_tensors = orig_model.to_torch("cuda")
        self.base_orig_mb = orig_mb
        self.orig_mb = orig_mb
        self.K = K
        self.width = width
        self.height = height
        self.default_viewmat = default_viewmat
        self.scene_data = scene_data
        self.camera_views = []
        self.edge_masks = edge_masks
        self.is_mobile = is_mobile
        self.mobile_preview_b64 = mobile_preview_b64
        self._update_bounds()
        self.importance: ImportanceResult | None = None
        self.roi_mask: np.ndarray | None = None
        self.pins: list[dict] = []
        self.keyframes: list[dict] = []
        self.prog_file_path: Path | None = None
        self.edit_summary: str = ""
        self.variants: dict[str, dict] = {}
        self.history = []
        self.future = []
        self.selection = None
        self.base_variants = {}
        self.base_prog = None
        self.reset_orig_variant()

    def snapshot(self):
        return self.selection, self.roi_mask, self.edit_summary

    def record_subset(self, indices):
        self.history = self.history[-7:] + [self.snapshot()]
        self.future.clear()
        self.selection = indices if self.selection is None else self.selection[indices]

    def refresh_edit(self):
        self.importance = None
        self.prog_file_path = None
        self.variants = {}
        self.reset_orig_variant()
        if self.selection is None:
            self.variants.update(self.base_variants)
            self.prog_file_path = self.base_prog
        else:
            self.variants["before"] = dict(self.base_variants["orig"], variant_id="before", label="编辑前")
            self.variants["orig"]["label"] = "编辑后"

    def _update_bounds(self) -> None:
        if self.orig_model.num_gaussians > 0:
            self.center = self.orig_model.means.mean(axis=0).astype(np.float32)
            dists = np.linalg.norm(self.orig_model.means - self.center[None, :], axis=1)
            self.radius = max(float(np.percentile(dists, 90)), 0.25)
        else:
            self.center = np.zeros((3,), dtype=np.float32)
            self.radius = 1.5

    def reset_orig_variant(self) -> None:
        self.refinement = None
        self._update_bounds()
        self.orig_tensors = self.orig_model.to_torch("cuda")
        est_mb = round((self.orig_model.num_gaussians * 248.0 + 1800.0) / (1024.0 * 1024.0), 3)
        self.orig_mb = est_mb if self.orig_model.num_gaussians != self.base_orig_model.num_gaussians else self.base_orig_mb
        self.variants["orig"] = {
            "variant_id": "orig",
            "label": f"原始/当前编辑底稿 ({self.orig_mb:.2f} MB)",
            "model": self.orig_model,
            "tensors": self.orig_tensors,
            "disk_mb": round(self.orig_mb, 4),
            "ratio": 1.0,
            "num_gaussians": self.orig_model.num_gaussians,
            "keep_mask": np.arange(self.orig_model.num_gaussians, dtype=np.int64),
        }


class StudioManager:
    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.scenes: dict[str, SceneState] = {}
        self.latest_mobile_scene_id: str | None = None
        self.experiment_summary: dict = {}
        self.jobs: dict[str, dict] = {}
        self.port: int = 8080
        self.local_only = False

    def load_initial_scenes(self) -> None:
        summary_p = ROOT / "outputs" / "metrics" / "experiment_summary.json"
        if summary_p.exists():
            self.experiment_summary = json.loads(summary_p.read_text(encoding="utf-8"))

        display_map = {
            "poster_hd": "Poster 高清海报 (文字细节)",
            "dozer_hd": "Dozer 360° 工程车辆 (曲面材质)",
            "bonsai_hd": "Bonsai 乐高盆栽桌面 (3D抠图与局部精修)",
        }
        data_root = ROOT / "data"
        discovered = []
        if data_root.exists():
            for d in sorted(data_root.iterdir()):
                if d.is_dir() and (d / "manifest.json").exists():
                    discovered.append((d.name, display_map.get(d.name, f"自建/实拍三维场景 ({d.name})")))

        for scene_id, display in discovered:
            m_path = ROOT / "data" / scene_id / "manifest.json"
            ply_path = ROOT / "outputs" / "models" / f"{scene_id}_baseline.ply"
            if not ply_path.is_file() and scene_id in display_map:
                ply_path = ROOT / "ply" / ply_path.name
            if not (m_path.exists() and ply_path.exists()):
                continue
            manifest = load_scene_manifest(m_path)
            sdata = load_scene_tensors(manifest, device="cuda")
            emasks = compute_edge_roi_masks(sdata, top_frac=0.20)
            orig_model = load_ply(ply_path)
            orig_mb = ply_path.stat().st_size / (1024.0 * 1024.0)
            start = {"poster_hd": 9, "bonsai_hd": 8, "dozer_hd": 1}.get(scene_id, 0)
            default_vm = sdata["test"][min(start, len(sdata["test"]) - 1)]["viewmat"].detach().cpu().numpy()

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

            for v_key, label_prefix, fname in [
                ("vanilla", "Vanilla MesonGS 复现", f"{scene_id}_vanilla_mesongs_tau0.34.mesongs"),
                ("ours_full", "本文 Edge-Size-MesonGS", f"{scene_id}_ours_full_tau0.34.mesongs"),
            ]:
                fp = ROOT / "outputs" / "compressed" / fname
                if fp.exists():
                    dec_m, _ = decode_from_file(fp)
                    d_mb = fp.stat().st_size / (1024.0 * 1024.0)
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
            prog_p = ROOT / "outputs" / "compressed" / f"{scene_id}_ours_prog.msgp"
            if prog_p.exists():
                st.prog_file_path = prog_p
            st.base_variants = st.variants.copy()
            st.base_prog = st.prog_file_path
            self.scenes[scene_id] = st

        # PLY-only distribution. Never pass camera poses off as ground-truth photos.
        for sid in ("bonsai_hd", "dozer_hd", "poster_hd"):
            if sid in self.scenes:
                continue
            path = ROOT / "ply" / f"{sid}_baseline.ply"
            if not path.is_file():
                path = ROOT / "outputs" / "models" / path.name
            if not path.is_file():
                continue
            w, h, K, start, views = cameras(sid)
            model = load_ply(path)
            if not model.num_gaussians or not all(np.isfinite(a).all() for a in vars(model).values()):
                print(f"[WARN] Invalid Gaussian data in {path.name}")
                continue
            st = SceneState(sid, display_map[sid], model, path.stat().st_size / 2**20,
                            torch.as_tensor(K, device="cuda"), w, h, views[start])
            st.camera_views = views
            st.base_variants = st.variants.copy()
            self.scenes[sid] = st


STUDIO = StudioManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STUDIO.load_initial_scenes()
    try:
        MonocularDepthEstimator.get_model()
    except Exception as exc:
        print(f"[WARN] Depth model preload skipped: {exc}")
    yield


app = FastAPI(title="LiteGS-Studio v3.1 Interactive Workbench", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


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
    elif 0 <= view_idx < len(st.camera_views):
        base_vm = st.camera_views[view_idx]
    else:
        base_vm = st.default_viewmat.copy()

    if abs(yaw_deg) < 1e-4 and abs(pitch_deg) < 1e-4 and abs(zoom - 1.0) < 1e-4 and abs(pan_x) < 1e-4 and abs(pan_y) < 1e-4:
        return torch.tensor(base_vm, dtype=torch.float32, device="cuda")

    R0 = base_vm[:3, :3]
    t0 = base_vm[:3, 3]
    c0 = -R0.T @ t0
    pivot = st.center + np.array([pan_x, pan_y, 0.0], dtype=np.float32) * st.radius * 0.5
    if st.camera_views:
        # Large background splats skew the centroid. Orbit around the optical axis.
        distance = max(float((st.center - c0) @ R0[2]), .25)
        pivot = c0 + distance * R0[2]
    rel = c0 - pivot

    cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    R_delta = R0.T @ (Ry @ Rx) @ R0
    new_c = pivot + (R_delta @ rel) / max(zoom, 0.2)
    new_R = R0 @ R_delta.T
    new_t = -new_R @ new_c
    if st.camera_views:
        new_t[:2] += np.array([pan_x, pan_y]) * distance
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

    if render_mode == "prune_map" and variant_id == "before":
        return _render_variant_mode(st, "before", vm, K, w, h, "rgb")
    if render_mode == "prune_map":
        n0 = st.orig_model.num_gaussians
        cols = torch.zeros((n0, 3), dtype=torch.float32, device="cuda")
        cols[:, 0] = 0.92
        cols[:, 1] = 0.18
        cols[:, 2] = 0.22
        km = var.get("keep_mask")
        if km is not None and len(km) > 0:
            km_valid = km[km < n0]
            if len(km_valid) > 0:
                km_t = torch.tensor(km_valid, dtype=torch.long, device="cuda")
                cols[km_t, 0] = 0.10
                cols[km_t, 1] = 0.88
                cols[km_t, 2] = 0.45
        if st.roi_mask is not None and len(st.roi_mask) == n0 and np.any(st.roi_mask):
            roi_t = torch.tensor(np.where(st.roi_mask)[0], dtype=torch.long, device="cuda")
            cols[roi_t, 0] = 1.0
            cols[roi_t, 1] = 0.78
            cols[roi_t, 2] = 0.08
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

    raise HTTPException(status_code=400, detail=f"Unknown render_mode: {render_mode}")


def _render_error_pair(st: SceneState, left: dict, right: dict, vm: torch.Tensor, gain: int):
    """Measure the selected A and B before JPEG encoding or any display overlay."""
    def rgb(variant):
        return render_tensors(variant["tensors"], vm, st.K, st.width, st.height, sh_degree=3)

    a = rgb(left)
    b = a if left is right else rgb(right)
    diff = (a - b).abs().mean(dim=2).cpu().numpy() * 255.0
    level = np.clip(diff * gain, 0, 255).round().astype(np.uint8)
    heatmap = cv2.applyColorMap(level, cv2.COLORMAP_INFERNO)
    stats = {"mae_255": float(diff.mean()), "gain": gain, "visible": bool(level.any())}
    left_u8 = (a.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return left_u8, cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), stats


def _render_roi_highlight(st: SceneState, u8_img: np.ndarray, vm: torch.Tensor) -> np.ndarray:
    """Subtle translucent golden highlight overlay on active locked 3D ROI Gaussians."""
    if st.roi_mask is None or len(st.roi_mask) != st.orig_model.num_gaussians or not np.any(st.roi_mask):
        return u8_img
    roi_idx = np.where(st.roi_mask)[0]
    m_sub = st.orig_model.subset(roi_idx)
    t_sub = m_sub.to_torch("cuda")
    gold_col = torch.tensor([[1.0, 0.80, 0.12]], dtype=torch.float32, device="cuda").expand(len(roi_idx), 3)
    bg = torch.zeros((1, 3), dtype=torch.float32, device="cuda")
    _, alphas, _ = rasterization(
        means=t_sub["means"],
        quats=t_sub["quats"],
        scales=torch.exp(t_sub["scales"]),
        opacities=torch.sigmoid(t_sub["opacities"]),
        colors=gold_col,
        viewmats=vm[None],
        Ks=st.K[None],
        width=st.width,
        height=st.height,
        sh_degree=None,
        packed=False,
        backgrounds=bg,
        render_mode="RGB",
    )
    a_np = np.clip(alphas[0, :, :, 0].detach().cpu().numpy(), 0.0, 1.0)
    out = u8_img.astype(np.float32)
    gold = np.array([255.0, 200.0, 30.0], dtype=np.float32)
    blend = 0.28 * a_np[:, :, None]
    out = out * (1.0 - blend) + gold[None, None, :] * blend
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class SceneIdReq(BaseModel):
    scene_id: str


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
    highlight_roi: bool = True
    error_gain: int = Field(default=5, ge=1, le=20)


class BoxActionReq(BaseModel):
    scene_id: str
    action: str  # "lock_roi" | "crop_subject" | "erase_box"
    box_norm: list[float]  # [x0, y0, x1, y1]
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    view_idx: int = 0


class AddPinReq(BaseModel):
    scene_id: str
    u_norm: float
    v_norm: float
    label: str = "重点细节标记"
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    view_idx: int = 0


class SaveKeyframeReq(BaseModel):
    scene_id: str
    name: str = ""
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    view_idx: int = 0


class ExportVideoReq(BaseModel):
    scene_id: str
    left_variant: str = "vanilla"
    right_variant: str = "ours_full"
    num_frames: int = 54


class ProgressivePkReq(BaseModel):
    scene_id: str
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    view_idx: int = 0


class TrialRequest(ProgressivePkReq):
    box_norm: list[float]
    fraction: float = Field(default=0.10, ge=0.03, le=0.5)


@app.post("/api/roi_trial")
def roi_trial(req: TrialRequest):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(404, "场景不存在")
    with STUDIO.gpu_lock:
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)
        return compare_roi(st, vm, req.box_norm, req.fraction)


@app.post("/api/edit/clear_roi")
def clear_roi(req: SceneIdReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(404, "场景不存在")
    with STUDIO.gpu_lock:
        st.roi_mask = None
        st.edit_summary = ""
    return {"roi_count": 0}


class RefineRequest(TrialRequest):
    tolerance: float = Field(default=0.3, ge=0, le=3)
    interactive: bool = False


class SelectRequest(SceneIdReq):
    trial_id: str
    tolerance: float = Field(ge=0, le=3)


@app.post("/api/refine/select")
def select_candidate(req: SelectRequest):
    with STUDIO.gpu_lock:
        st = STUDIO.scenes.get(req.scene_id)
        if st is None:
            raise HTTPException(404, "场景不存在")
        return reselect(st, req.trial_id, req.tolerance)


@app.post("/api/formation")
def formation(req: ProgressivePkReq):
    with STUDIO.gpu_lock:
        st = STUDIO.scenes.get(req.scene_id)
        if st is None:
            raise HTTPException(404, "场景不存在")
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)
        return {"total": st.orig_model.num_gaussians, "frames": formation_frames(st, vm, _encode_jpg_b64)}


@app.post("/api/refine")
def adaptive_roi(req: RefineRequest):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(404, "场景不存在")
    with STUDIO.gpu_lock:
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)
        return refine(st, vm, req)


@app.post("/api/edit/history/{direction}")
def edit_history(direction: str, req: SceneIdReq):
    st = STUDIO.scenes.get(req.scene_id)
    if not st or direction not in ("undo", "redo"):
        raise HTTPException(404, "场景或操作不存在")
    with STUDIO.gpu_lock:
        src, dst = (st.history, st.future) if direction == "undo" else (st.future, st.history)
        if not src:
            raise HTTPException(409, "没有可恢复的编辑")
        dst.append(st.snapshot())
        st.selection, st.roi_mask, st.edit_summary = src.pop()
        st.orig_model = st.base_orig_model if st.selection is None else st.base_orig_model.subset(st.selection)
        st.refresh_edit()
        return {"points": st.orig_model.num_gaussians}


@app.get("/api/sample_frames")
def sample_frames():
    """A short contact sheet from the same local video the job will use."""
    video = cv2.VideoCapture(str(ROOT / "outputs/samples/sample_ring_video.mp4"))
    frames = []
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in np.linspace(0, max(0, count-1), min(8, count), dtype=int):
            video.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            success, bgr = video.read()
            if success:
                frames.append(_encode_jpg_b64(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        video.release()
    return frames


@app.get("/api/frames/{scene_id}")
def test_frames(scene_id: str):
    st = STUDIO.scenes.get(scene_id)
    if not st or not st.scene_data:
        return []
    frames = []
    for v in st.scene_data["test"]:
        frame = (v["image"].clamp(0,1)*255).byte().cpu().numpy()
        scale = 144 / max(frame.shape[:2])
        thumb = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(_encode_jpg_b64(thumb))
    return frames


@app.get("/api/model/{scene_id}/{variant}/{fmt}")
def model_file(scene_id: str, variant: str, fmt: str):
    st = STUDIO.scenes.get(scene_id)
    var = st.variants.get(variant) if st else None
    if not var:
        raise HTTPException(404, "该版本已失效，请切换模型")
    filename = f"LiteGS-{variant}.{fmt}"
    if fmt == "ply":
        path = ROOT / "outputs/exports" / (uuid.uuid4().hex + ".ply")
        save_ply(var["model"], path)
        return FileResponse(path, filename=filename, background=BackgroundTask(path.unlink, missing_ok=True))
    if fmt == "mesongs" and (var.get("stream") or var.get("file_path")):
        with STUDIO.gpu_lock:
            data = var.get("stream") or Path(var["file_path"]).read_bytes()
        return Response(data, media_type="application/octet-stream",
                        headers={"Content-Disposition": f"attachment; filename={filename}"})
    raise HTTPException(404, "无对应码流")


class CompressReq(BaseModel):
    scene_id: str
    target_mb: float = Field(default=2.0, gt=0, le=1024)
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


class ExportHtmlReq(ProgressivePkReq):
    view_idx: int = -1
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
        "mobile_url": mobile_url, "local_only": STUDIO.local_only,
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
                "encoded": bool(v.get("stream") or v.get("file_path")),
                "disk_mb": v["disk_mb"],
                "ratio": v["ratio"],
                "num_gaussians": v["num_gaussians"],
            }
            for v in st.variants.copy().values()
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
                "undo": len(st.history), "redo": len(st.future),
                "base_gaussians": st.base_orig_model.num_gaussians,
                "num_test_views": n_test,
                "num_cameras": len(st.camera_views) or n_test,
                "is_mobile": st.is_mobile,
                "roi_count": int(st.roi_mask.sum()) if st.roi_mask is not None else 0,
                "pins": st.pins,
                "keyframes": st.keyframes,
                "edit_summary": st.edit_summary,
                "variants": variants,
            }
        )
    sample_vid_exists = (ROOT / "outputs" / "samples" / "sample_ring_video.mp4").exists()
    return {
        "scenes": out,
        "latest_mobile_scene_id": STUDIO.latest_mobile_scene_id,
        "experiment_summary": STUDIO.experiment_summary,
        "sample_video_available": sample_vid_exists,
        "studio_version": 3, "adaptive": True, "pair_error": True,
    }


@app.post("/api/render")
def render_pair(req: RenderPairReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    with STUDIO.gpu_lock:
        t0 = time.perf_counter()
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)
        left = st.variants.get(req.left_variant)
        right = st.variants.get(req.right_variant)
        # Clients may omit the default compressed version on PLY-only scenes.
        if right is None and req.right_variant == "ours_full":
            right = st.variants["orig"]
        if left is None or right is None:
            raise HTTPException(status_code=409, detail="模型版本已更新，请刷新页面重新选择")
        error = None
        if req.render_mode == "error_heatmap":
            left_u8, right_u8, error = _render_error_pair(st, left, right, vm, req.error_gain)
        else:
            left_u8 = _render_variant_mode(st, left["variant_id"], vm, st.K, st.width, st.height, req.render_mode)
            right_u8 = left_u8 if left is right else _render_variant_mode(
                st, right["variant_id"], vm, st.K, st.width, st.height, req.render_mode
            )
        if req.highlight_roi and req.render_mode == "rgb" and st.roi_mask is not None and np.any(st.roi_mask):
            right_u8 = _render_roi_highlight(st, right_u8, vm)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        vm_np = vm.detach().cpu().numpy()
        K_np = st.K.detach().cpu().numpy()
        proj_pins = project_3d_pins(st.pins, vm_np, K_np, st.width, st.height)
    left_jpg = _encode_jpg_b64(left_u8)
    return {
        "left_b64": left_jpg,
        "right_b64": left_jpg if left_u8 is right_u8 else _encode_jpg_b64(right_u8),
        "error": error,
        "render_ms": round(dt_ms, 2),
        "fps_est": round(1000.0 * (1 if left is right else 2) / max(dt_ms, 0.5), 1),
        "projected_pins": proj_pins,
        "roi_count": int(st.roi_mask.sum()) if st.roi_mask is not None else 0,
        "orig_gaussians": st.orig_model.num_gaussians,
    }


@app.post("/api/edit/clean_floaters")
def api_clean_floaters(req: SceneIdReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    with STUDIO.gpu_lock:
        cleaned, keep_idx, info = clean_floaters_sor(st.orig_model)
        st.record_subset(keep_idx)
        st.orig_model = cleaned
        if st.roi_mask is not None and len(st.roi_mask) == info["before_n"]:
            st.roi_mask = st.roi_mask[keep_idx]
        st.refresh_edit()
        st.edit_summary = f"已自动清理漂浮噪点：{info['removed_n']:,} 颗（-{info['removed_pct']}%），留存 {info['after_n']:,} 颗纯净高斯"
    return {"status": "ok", **info, "orig_mb": round(st.orig_mb, 3), "message": st.edit_summary}


@app.post("/api/edit/box_action")
def api_box_action(req: BoxActionReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    if len(req.box_norm) != 4:
        raise HTTPException(status_code=400, detail="box_norm must contain [x0, y0, x1, y1]")
    if req.action not in ("lock_roi", "crop_subject", "erase_box"):
        raise HTTPException(status_code=400, detail=f"Invalid action: {req.action}")

    with STUDIO.gpu_lock:
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)
        sel_mask = select_3d_gaussians_from_2d_box(
            st.orig_model,
            st.orig_tensors,
            vm,
            st.K,
            st.width,
            st.height,
            tuple(req.box_norm),  # type: ignore[arg-type]
            mode=req.action,
        )
        n_sel = int(sel_mask.sum())
        if req.action == "lock_roi":
            if n_sel == 0:
                return {"status": "empty", "selected_gaussians": 0, "roi_count": 0, "message": "框选区域内未命中前景三维高斯"}
            if st.roi_mask is None or len(st.roi_mask) != st.orig_model.num_gaussians:
                st.roi_mask = sel_mask
            else:
                st.roi_mask = st.roi_mask | sel_mask
            cnt = int(st.roi_mask.sum())
            st.edit_summary = f"已加入压缩保护区，共 {cnt:,} 颗三维高斯（占 {100.0*cnt/max(st.orig_model.num_gaussians,1):.1f}%）"
            return {"status": "ok", "selected_gaussians": n_sel, "roi_count": cnt, "message": st.edit_summary}

        # crop_subject or erase_box modifies st.orig_model
        keep_mask = sel_mask if req.action == "crop_subject" else (~sel_mask)
        n_keep = int(keep_mask.sum())
        if n_keep < 64:
            raise HTTPException(status_code=400, detail="Selection would leave fewer than 64 Gaussians")
        keep_idx = np.sort(np.where(keep_mask)[0]).astype(np.int64)
        before_n = st.orig_model.num_gaussians
        st.record_subset(keep_idx)
        st.orig_model = st.orig_model.subset(keep_idx)
        if st.roi_mask is not None and len(st.roi_mask) == before_n:
            st.roi_mask = st.roi_mask[keep_idx]
        else:
            st.roi_mask = None
        st.refresh_edit()
        if req.action == "crop_subject":
            st.edit_summary = f"3D 抠主体完成：{before_n:,} → {n_keep:,} 颗高斯（已移除周围 {before_n - n_keep:,} 颗背景）"
        else:
            st.edit_summary = f"已擦除选区 {before_n - n_keep:,} 颗背景/杂物高斯，剩余 {n_keep:,} 颗"
    return {
        "status": "ok",
        "before_n": before_n,
        "after_n": n_keep,
        "orig_mb": round(st.orig_mb, 3),
        "roi_count": int(st.roi_mask.sum()) if st.roi_mask is not None else 0,
        "message": st.edit_summary,
    }


@app.post("/api/edit/add_pin")
def api_add_pin(req: AddPinReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    with STUDIO.gpu_lock:
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)
        picked = pick_3d_surface_anchor(st.orig_model, st.orig_tensors, vm, st.K, st.width, st.height, req.u_norm, req.v_norm)
    pin = {"id": uuid.uuid4().hex[:6], "label": (req.label or "空间标记").strip()[:28], "xyz": picked["xyz"], "depth": picked["depth"]}
    st.pins.append(pin)
    return {"status": "ok", "pin": pin, "pins": st.pins}


@app.post("/api/edit/clear_pins")
def api_clear_pins(req: SceneIdReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    st.pins = []
    return {"status": "ok", "pins": []}


@app.post("/api/edit/reset")
def api_reset_scene(req: SceneIdReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    with STUDIO.gpu_lock:
        st.history.clear()
        st.future.clear()
        st.selection = None
        st.orig_model = st.base_orig_model
        st.roi_mask = None
        st.pins = []
        st.importance = None
        st.prog_file_path = None
        st.edit_summary = "已一键还原至最初完整三维模型"
        st.variants.clear()
        st.reset_orig_variant()
        st.variants.update(st.base_variants)
        st.prog_file_path = st.base_prog
    return {"status": "ok", "after_n": st.orig_model.num_gaussians, "orig_mb": round(st.orig_mb, 3), "message": st.edit_summary}


@app.post("/api/keyframes/save")
def api_save_keyframe(req: SaveKeyframeReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    idx = len(st.keyframes) + 1
    kf = {
        "id": uuid.uuid4().hex[:6],
        "name": req.name.strip() or f"机位{idx}",
        "yaw_deg": round(req.yaw_deg, 2),
        "pitch_deg": round(req.pitch_deg, 2),
        "zoom": round(req.zoom, 3),
        "pan_x": round(req.pan_x, 3),
        "pan_y": round(req.pan_y, 3),
        "view_idx": int(req.view_idx),
    }
    st.keyframes.append(kf)
    return {"status": "ok", "keyframe": kf, "keyframes": st.keyframes}


@app.post("/api/keyframes/clear")
def api_clear_keyframes(req: SceneIdReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    st.keyframes = []
    return {"status": "ok", "keyframes": []}


@app.post("/api/export_video")
def api_export_video(req: ExportVideoReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    export_dir = ROOT / "outputs" / "exports"
    stamp = uuid.uuid4().hex[:6]
    mp4_name = f"{req.scene_id}_showcase_{stamp}.mp4"
    gif_name = f"{req.scene_id}_showcase_{stamp}.gif"
    with STUDIO.gpu_lock:
        info = export_split_curtain_turntable(
            st,
            left_variant=req.left_variant,
            right_variant=req.right_variant,
            keyframes=st.keyframes,
            out_mp4_path=export_dir / mp4_name,
            out_gif_path=export_dir / gif_name,
            pose_fn=_build_orbit_viewmat,
            num_frames=max(24, min(int(req.num_frames), 120)),
        )
    return {
        **info,
        "mp4_filename": mp4_name,
        "gif_filename": gif_name,
        "mp4_url": f"/api/download_export/{mp4_name}",
        "gif_url": f"/api/download_export/{gif_name}",
    }


@app.post("/api/compress")
def compress_live(req: CompressReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    out_file = ROOT / "outputs" / "compressed" / f"live_{req.scene_id}.mesongs"
    prog_file = ROOT / "outputs" / "compressed" / f"live_{req.scene_id}.msgp"
    with STUDIO.gpu_lock:
        if st.importance is None or len(st.importance.score_ours) != st.orig_model.num_gaussians:
            can_use_views = st.scene_data is not None and not st.is_mobile
            st.importance = compute_importance_scores(
                st.orig_model,
                views=st.scene_data["train"] if can_use_views else None,
                K=st.K if can_use_views else None,
                width=st.width if can_use_views else None,
                height=st.height if can_use_views else None,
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
        inputs = dict(
            train_views=st.scene_data["train"] if st.scene_data else None,
            K=st.K if st.scene_data else None,
            width=st.width if st.scene_data else None,
            height=st.height if st.scene_data else None,
            importance=st.importance, roi_mask=st.roi_mask, device="cuda",
        )
        res = compress_model(st.orig_model, out_file, config=cfg, target_mb=req.target_mb, **inputs)
        # The planner estimates rate before fine-tuning. Check the final on-disk
        # length and keep its allocation while reducing point count if necessary.
        plan = res["plan"]
        budget = int(req.target_mb * 2**20)
        retries = 0
        while out_file.stat().st_size > budget and retries < 3:
            cfg = CodecConfig(**res["config"])
            cfg.prune_keep_ratio = (res["kept_gaussians"] / st.orig_model.num_gaussians
                                    * budget / out_file.stat().st_size * 0.97)
            res = compress_model(st.orig_model, out_file, config=cfg, **inputs)
            retries += 1
        dec_m: GaussianModel = res["decoded_model"]
        prog_cfg = CodecConfig(**res["config"])
        prog_info = encode_progressive_to_file(
            dec_m,
            prog_cfg,
            prog_file,
            importance=res.get("pruned_importance"),
            roi_mask_kept=res.get("roi_mask_kept"),
            device="cuda",
        )
        st.prog_file_path = prog_file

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
        "prog_file_path": str(prog_file),
        "prog_cumulative_mb": prog_info["cumulative_mb"],
        "total_bytes": res["encode"]["total_bytes"],
        "disk_mb": d_mb,
        "orig_mb": round(st.orig_mb, 4),
        "ratio": ratio,
        "kept_gaussians": dec_m.num_gaussians,
        "roi_kept_gaussians": res.get("roi_kept_gaussians", 0),
        "encode_time_s": res["encode"]["encode_time_s"],
        "decode_time_s": res["decode_time_s"],
        "plan": plan,
        "budget_retries": retries,
        "actual_config": res["config"],
        "channel_bytes": res["encode"]["channel_bytes"],
        "eval": {
            "mean_psnr_db": eval_res.get("mean_psnr_db"),
            "mean_ssim": eval_res.get("mean_ssim"),
            "mean_edge_roi_psnr_db": eval_res.get("mean_edge_roi_psnr_db"),
        },
    }


@app.post("/api/progressive_pk")
def api_progressive_pk(req: ProgressivePkReq):
    """Run real prefix-truncated MSGP progressive decoding across L0 -> L1 -> L2 for weak-net PK demo."""
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")

    with STUDIO.gpu_lock:
        if st.prog_file_path is None or not Path(st.prog_file_path).exists():
            # Build progressive stream cleanly from best available compressed variant or pruned orig
            var = st.variants.get("live_custom") or st.variants.get("ours_full")
            if var is not None:
                mdl_src = var["model"]
                cfg_p = CodecConfig(mode_name="prog_auto", octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512)
                imp_p = compute_importance_scores(mdl_src, device="cuda")
            else:
                mdl_src = st.orig_model
                cfg_p = CodecConfig(mode_name="prog_auto", octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.25, shN_codebook_k=512)
                imp_p = st.importance or compute_importance_scores(mdl_src, device="cuda")
            prog_p = ROOT / "outputs" / "compressed" / f"{req.scene_id}_live_prog.msgp"
            encode_progressive_to_file(mdl_src, cfg_p, prog_p, importance=imp_p, device="cuda")
            st.prog_file_path = prog_p

        raw_all = Path(st.prog_file_path).read_bytes()
        # First parse full header via layer 2 decode just to obtain exact layer byte boundaries
        _, meta_full = decode_progressive_bytes(raw_all, max_layer=2)
        ends = meta_full["layer_byte_ends"]
        total_b = len(raw_all)
        vm = _build_orbit_viewmat(st, req.yaw_deg, req.pitch_deg, req.zoom, req.pan_x, req.pan_y, req.view_idx)

        tv0 = st.scene_data["test"][req.view_idx] if st.scene_data and 0 <= req.view_idx < len(st.scene_data["test"]) else None
        layers_out = []
        layer_labels = ["L0 核心层", "L0+L1 结构层", "L0+L1+L2 完整层"]
        for li in range(len(ends)):
            prefix = raw_all[: ends[li]]
            m_li, dmeta = decode_progressive_bytes(prefix, max_layer=li)
            t_li = m_li.to_torch("cuda")
            img_t = render_tensors(t_li, vm, st.K, st.width, st.height, sh_degree=3 if li == 2 else 0)
            u8 = (img_t.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            psnr_val = None
            if tv0 is not None:
                ev_t = render_tensors(t_li, tv0["viewmat"], st.K, st.width, st.height, sh_degree=3 if li == 2 else 0)
                psnr_val = round(eval_image_metrics(ev_t, tv0["image"])["psnr_db"], 2)
            layers_out.append(
                {
                    "layer": li,
                    "label": layer_labels[li] if li < len(layer_labels) else f"Layer {li}",
                    "bytes": len(prefix),
                    "mb": round(len(prefix) / (1024.0 * 1024.0), 4),
                    "pct_bytes": round(100.0 * len(prefix) / max(total_b, 1), 1),
                    "num_gaussians": m_li.num_gaussians,
                    "decode_ms": dmeta["decode_time_ms"],
                    "psnr_db": psnr_val,
                    "img_b64": _encode_jpg_b64(u8),
                }
            )

    return {
        "scene_id": req.scene_id,
        "prog_file": str(st.prog_file_path),
        "total_bytes": total_b,
        "total_mb": round(total_b / (1024.0 * 1024.0), 4),
        "layers": layers_out,
    }


def _launch_reconstruction_job(
    job_id: str,
    image_paths: list[Path],
    work_dir: Path,
    scene_name: str,
    steps: int,
    target_mb: float,
    from_mobile: bool,
) -> None:
    job = STUDIO.jobs[job_id]

    def _run():
        try:
            job["status"] = "running"
            job["stage"] = "sfm"
            job["message"] = "正在运行增量 SfM 相机位姿估计与单目深度点云融合..."

            def _sfm_cb(stage, prog, msg):
                job["stage"] = stage
                job["progress"] = prog
                job["message"] = msg

            man_info = build_manifest_from_uncalibrated_images(
                image_paths, work_dir / "scene_data", scene_name, max_edge=640, progress_cb=_sfm_cb
            )
            job["progress"] = 0.25
            job["message"] = f"初始点云融合完成 ({man_info['num_init_points']:,} 点，{man_info['num_registered']} 帧)，正在 GPU 实时生长训练..."

            ply_out = ROOT / "outputs" / "models" / f"{scene_name}_baseline.ply"

            def _step_cb(snap: dict):
                job["stage"] = "training"
                frac = snap["step"] / max(snap["num_steps"], 1)
                job["progress"] = round(0.25 + 0.65 * frac, 3)
                job["step"] = snap["step"]
                job["num_steps"] = snap["num_steps"]
                job["current_psnr"] = snap["psnr_db"]
                job["current_gaussians"] = snap["num_gaussians"]
                job["preview_b64"] = snap["preview_b64"]
                job["psnr_history"].append({"step": snap["step"], "psnr_db": snap["psnr_db"]})
                job["message"] = f"3DGS 实时生长中：{snap['step']}/{snap['num_steps']} 步 | {snap['num_gaussians']:,} 高斯 | PSNR {snap['psnr_db']:.2f} dB"

            tr_res = train_3dgs_streaming(
                man_info["manifest_path"],
                ply_out,
                num_steps=steps,
                gpu_lock=STUDIO.gpu_lock,
                step_cb=_step_cb,
                device="cuda",
            )

            job["stage"] = "compressing"
            job["progress"] = 0.92
            job["message"] = "训练完成，正在执行边缘保护定容压缩与渐进式封包..."
            manifest = load_scene_manifest(man_info["manifest_path"])
            with STUDIO.gpu_lock:
                sdata = load_scene_tensors(manifest, device="cuda")
                emasks = compute_edge_roi_masks(sdata, top_frac=0.20)
                orig_model = load_ply(ply_out)
                orig_mb = tr_res["ply_mb"]
                imp = compute_importance_scores(
                    orig_model, views=sdata["train"], K=sdata["K"], width=sdata["width"], height=sdata["height"], device="cuda"
                )
                comp_p = ROOT / "outputs" / "compressed" / f"{scene_name}_ours_full_tau0.34.mesongs"
                prog_p = ROOT / "outputs" / "compressed" / f"{scene_name}_ours_prog.msgp"
                cfg = CodecConfig(mode_name="created_ours_full", use_edge_protection=True, use_edge_mixed_quant=True, finetune_steps=80)
                comp_res = compress_model(
                    orig_model,
                    comp_p,
                    config=cfg,
                    target_mb=target_mb,
                    train_views=sdata["train"],
                    K=sdata["K"],
                    width=sdata["width"],
                    height=sdata["height"],
                    importance=imp,
                    device="cuda",
                )
                dec_m: GaussianModel = comp_res["decoded_model"]
                encode_progressive_to_file(
                    dec_m, CodecConfig(**comp_res["config"]), prog_p, importance=comp_res.get("pruned_importance"), device="cuda"
                )
                d_mb = comp_res["encode"]["total_mb"]
                ratio = round(orig_mb / max(d_mb, 1e-4), 2)

                st = SceneState(
                    scene_id=scene_name,
                    display_name=f"实拍视频重建 #{scene_name[-6:]} ({d_mb:.2f} MB)",
                    orig_model=orig_model,
                    orig_mb=orig_mb,
                    K=sdata["K"],
                    width=sdata["width"],
                    height=sdata["height"],
                    default_viewmat=sdata["test"][0]["viewmat"].detach().cpu().numpy(),
                    scene_data=sdata,
                    edge_masks=emasks,
                )
                st.importance = imp
                st.prog_file_path = prog_p
                st.variants["ours_full"] = {
                    "variant_id": "ours_full",
                    "label": f"本文压缩重建 ({d_mb:.2f} MB, {ratio:.1f}×)",
                    "model": dec_m,
                    "tensors": dec_m.to_torch("cuda"),
                    "disk_mb": d_mb,
                    "ratio": ratio,
                    "num_gaussians": dec_m.num_gaussians,
                    "file_path": str(comp_p),
                    "keep_mask": comp_res["keep_mask_orig_indices"],
                }
                st.base_variants = st.variants.copy()
                st.base_prog = st.prog_file_path
                STUDIO.scenes[scene_name] = st
                if from_mobile:
                    STUDIO.latest_mobile_scene_id = scene_name

            job["status"] = "done"
            job["stage"] = "done"
            job["progress"] = 1.0
            job["created_scene_id"] = scene_name
            job["orig_mb"] = round(orig_mb, 2)
            job["compressed_mb"] = round(d_mb, 2)
            job["ratio"] = ratio
            job["message"] = f"三维重建与 {ratio:.1f}× 压缩全部就绪！{orig_mb:.1f} MB → {d_mb:.2f} MB"
        except Exception as exc:
            job["status"] = "error"
            job["stage"] = "error"
            job["message"] = f"重建失败: {exc}"

    th = threading.Thread(target=_run, daemon=True)
    th.start()


@app.post("/api/create/import_ply")
async def api_import_ply(file: UploadFile = File(...), target_mb: float = Form(1.2)):
    uid = uuid.uuid4().hex[:6]
    sid = f"ply_{uid}"
    up_dir = ROOT / "outputs" / "created_scenes" / sid
    up_dir.mkdir(parents=True, exist_ok=True)
    ply_p = up_dir / (Path(file.filename or "imported.ply").name)
    ply_p.write_bytes(await file.read())

    model = load_ply(ply_p)
    orig_mb = ply_p.stat().st_size / (1024.0 * 1024.0)
    K_np, vm_np = auto_camera_for_ply(model, width=640, height=480)
    comp_p = up_dir / "compressed.mesongs"
    prog_p = up_dir / "compressed.msgp"

    with STUDIO.gpu_lock:
        imp = compute_importance_scores(model, device="cuda")
        cfg = CodecConfig(mode_name="imported_ply", use_edge_protection=True, use_edge_mixed_quant=True, finetune_steps=0)
        res = compress_model(model, comp_p, config=cfg, target_mb=target_mb, importance=imp, device="cuda")
        dec_m: GaussianModel = res["decoded_model"]
        encode_progressive_to_file(
            dec_m, CodecConfig(**res["config"]), prog_p, importance=res.get("pruned_importance"), device="cuda"
        )
        d_mb = res["encode"]["total_mb"]
        ratio = round(orig_mb / max(d_mb, 1e-4), 2)
        st = SceneState(
            scene_id=sid,
            display_name=f"导入 PLY #{uid} ({ply_p.stem[:14]})",
            orig_model=model,
            orig_mb=orig_mb,
            K=torch.tensor(K_np, dtype=torch.float32, device="cuda"),
            width=640,
            height=480,
            default_viewmat=vm_np,
        )
        st.importance = imp
        st.prog_file_path = prog_p
        st.variants["ours_full"] = {
            "variant_id": "ours_full",
            "label": f"导入即时压缩 ({d_mb:.2f} MB, {ratio:.1f}×)",
            "model": dec_m,
            "tensors": dec_m.to_torch("cuda"),
            "disk_mb": d_mb,
            "ratio": ratio,
            "num_gaussians": dec_m.num_gaussians,
            "file_path": str(comp_p),
            "keep_mask": res["keep_mask_orig_indices"],
        }
        st.base_variants = st.variants.copy()
        st.base_prog = st.prog_file_path
        STUDIO.scenes[sid] = st

    return {
        "status": "ok",
        "scene_id": sid,
        "orig_gaussians": model.num_gaussians,
        "orig_mb": round(orig_mb, 2),
        "compressed_gaussians": dec_m.num_gaussians,
        "compressed_mb": round(d_mb, 2),
        "ratio": ratio,
    }


@app.post("/api/create/from_video")
async def api_create_from_video(
    file: UploadFile | None = File(None),
    use_sample: bool = Form(False),
    preset: str = Form("fast"),
    target_mb: float = Form(1.5),
    from_mobile: bool = Form(False),
):
    uid = uuid.uuid4().hex[:6]
    sid = f"vid_{uid}"
    work_dir = ROOT / "outputs" / "created_scenes" / sid
    work_dir.mkdir(parents=True, exist_ok=True)

    if use_sample or file is None:
        vid_path = ROOT / "outputs" / "samples" / "sample_ring_video.mp4"
        if not vid_path.exists():
            raise HTTPException(status_code=404, detail="Sample ring video not found on disk")
    else:
        vid_path = work_dir / f"upload{Path(file.filename or 'ring.mp4').suffix or '.mp4'}"
        vid_path.write_bytes(await file.read())

    frames_dir = work_dir / "extracted_frames"
    num_kf = 20 if preset == "high" else 16
    saved_frames, frame_stats = extract_sharp_frames_from_video(vid_path, frames_dir, num_frames=num_kf, max_edge=640)
    steps = 1600 if preset == "high" else 550

    job_id = f"job_{uid}"
    STUDIO.jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": "extract",
        "progress": 0.05,
        "step": 0,
        "num_steps": steps,
        "current_psnr": 0.0,
        "current_gaussians": 0,
        "preview_b64": None,
        "psnr_history": [],
        "frame_stats": frame_stats,
        "created_scene_id": None,
        "message": f"已完成抗模糊挑帧：抽取 {len(saved_frames)} 帧高锐度关键帧，准备重建...",
    }
    _launch_reconstruction_job(job_id, saved_frames, work_dir, sid, steps, target_mb, from_mobile)
    return {"job_id": job_id, "num_keyframes": len(saved_frames), "steps": steps, "frame_stats": frame_stats}


@app.post("/api/create/from_photos")
async def api_create_from_photos(
    files: list[UploadFile] = File(...),
    preset: str = Form("fast"),
    target_mb: float = Form(1.5),
):
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="Please upload at least 2 overlapping photos")
    uid = uuid.uuid4().hex[:6]
    sid = f"mvs_{uid}"
    work_dir = ROOT / "outputs" / "created_scenes" / sid
    raw_dir = work_dir / "raw_photos"
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved_frames: list[Path] = []
    for idx, f in enumerate(files):
        suf = Path(f.filename or f"p_{idx}.jpg").suffix or ".jpg"
        dst = raw_dir / f"in_{idx:03d}{suf}"
        dst.write_bytes(await f.read())
        saved_frames.append(dst)

    steps = 1600 if preset == "high" else 550
    job_id = f"job_{uid}"
    STUDIO.jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": "upload",
        "progress": 0.05,
        "step": 0,
        "num_steps": steps,
        "current_psnr": 0.0,
        "current_gaussians": 0,
        "preview_b64": None,
        "psnr_history": [],
        "created_scene_id": None,
        "message": f"已接收 {len(saved_frames)} 张实拍图片，开始三维重建...",
    }
    _launch_reconstruction_job(job_id, saved_frames, work_dir, sid, steps, target_mb, False)
    return {"job_id": job_id, "num_photos": len(saved_frames), "steps": steps}


@app.get("/api/create/job/{job_id}")
def api_get_job(job_id: str):
    job = STUDIO.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/ablation")
def run_live_ablation(req: AblationReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None or st.scene_data is None:
        raise HTTPException(status_code=404, detail="Multi-view scene not found")
    out_file = ROOT / "outputs" / "compressed" / f"ablation_live_{req.scene_id}.mesongs"
    with STUDIO.gpu_lock:
        if st.importance is None or len(st.importance.score_ours) != st.orig_model.num_gaussians:
            st.importance = compute_importance_scores(
                st.orig_model, views=st.scene_data["train"], K=st.K, width=st.width, height=st.height, device="cuda"
            )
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


def preview_scores(model: GaussianModel, view: np.ndarray, st: SceneState) -> np.ndarray:
    """Prefer visible splats without letting large, distant background blobs dominate."""
    xyz = model.means @ view[:3, :3].T + view[:3, 3]
    depth = np.maximum(xyz[:, 2], 0.1)
    k = st.K.cpu().numpy()
    uv = np.abs(xyz[:, :2] / depth[:, None] * [k[0, 0], k[1, 1]])
    visible = (xyz[:, 2] > 0.1) & (uv[:, 0] < st.width * .56) & (uv[:, 1] < st.height * .56)
    opacity = 1 / (1 + np.exp(-model.opacities.clip(-15, 15)))
    radius = np.exp(np.median(model.scales, axis=1).clip(-12, 4)) * k[0, 0] / depth
    return opacity * np.clip(radius, .4, 3.) * np.where(visible, 1., .12)


@app.post("/api/export_html")
def export_html(req: ExportHtmlReq):
    st = STUDIO.scenes.get(req.scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    var = st.variants.get(req.variant_id) or st.variants.get("ours_full") or st.variants["orig"]
    fn = f"{req.scene_id}_{var['variant_id']}_offline.html"
    out_p = ROOT / "outputs" / "exports" / fn

    def export_pose(pose):
        return _build_orbit_viewmat(
            st, pose.yaw_deg, pose.pitch_deg, pose.zoom, pose.pan_x, pose.pan_y, pose.view_idx
        ).cpu().numpy()

    with STUDIO.gpu_lock:
        first_pose = export_pose(req)
        keyframes = [
            dict(kf, viewmat=export_pose(ProgressivePkReq(scene_id=req.scene_id, **kf)).flatten().tolist())
            for kf in st.keyframes
        ]
    info = export_offline_webgl_html(
        var["model"],
        out_p,
        scene_name=st.display_name,
        orig_mb=st.orig_mb,
        compressed_mb=var["disk_mb"],
        init_viewmat=first_pose,
        max_points=85000,
        pins=st.pins,
        keyframes=keyframes,
        importance_scores=preview_scores(var["model"], first_pose, st),
    )
    return {**info, "download_url": f"/api/download_export/{fn}", "filename": fn}


@app.get("/api/download_export/{filename}")
def download_export(filename: str):
    p = ROOT / "outputs" / "exports" / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Export file not found")
    ext = p.suffix.lower()
    mtype = {".html": "text/html", ".mp4": "video/mp4", ".gif": "image/gif"}.get(ext, "application/octet-stream")
    return FileResponse(p, filename=p.name, media_type=mtype)


@app.get("/api/mobile_scene_payload/{scene_id}")
def get_mobile_scene_payload(scene_id: str, variant_id: str = "ours_full"):
    st = STUDIO.scenes.get(scene_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    var = st.variants.get(variant_id) or st.variants.get("live_custom") or st.variants["orig"]
    scores = preview_scores(var["model"], st.default_viewmat, st)
    raw_bytes, meta = pack_model_for_webgl(var["model"], max_points=85000, importance_scores=scores)
    meta["init_viewmat"] = st.default_viewmat.reshape(-1).tolist()
    meta["focal_ratio"] = float(st.K[0,0]) / max(st.width, st.height)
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
    prog_file = up_dir / "compressed.msgp"
    with STUDIO.gpu_lock:
        cfg = CodecConfig(mode_name="mobile_edge_size", use_edge_protection=True, use_edge_mixed_quant=True, finetune_steps=0)
        comp_res = compress_model(model, comp_file, config=cfg, target_mb=target_mb, device="cuda")
        dec_m: GaussianModel = comp_res["decoded_model"]
        encode_progressive_to_file(
            dec_m, CodecConfig(**comp_res["config"]), prog_file, importance=comp_res.get("pruned_importance"), device="cuda"
        )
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
        st.prog_file_path = prog_file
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
        st.base_variants = st.variants.copy()
        st.base_prog = st.prog_file_path
        STUDIO.scenes[scene_id] = st
        STUDIO.latest_mobile_scene_id = scene_id

    d_norm = np.clip((depth_m - depth_m.min()) / max(float(depth_m.max() - depth_m.min()), 1e-4), 0, 1)
    d_col = cv2.cvtColor(cv2.applyColorMap((d_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    depth_b64 = _encode_jpg_b64(d_col, quality=85)

    gl_raw, gl_meta = pack_model_for_webgl(dec_m, max_points=65000)
    gl_meta["init_viewmat"] = vm_center.reshape(-1).tolist()
    gl_meta["focal_ratio"] = float(K_np[0,0]) / max(W, H)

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

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--launch", action="store_true", help="Select a free port and open the workbench")
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    if args.launch:
        import webbrowser
        import urllib.request

        for candidate in range(args.port, args.port + 20):
            with socket.socket() as sock:
                try:
                    sock.bind((args.host, candidate))
                except OSError:
                    continue
                args.port = candidate
                break
        else:
            parser.error("No free port available")
        url = f"http://127.0.0.1:{args.port}"
        print(f"LiteGS Studio 3.1 · {url}", flush=True)

        def open_when_ready():
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(180):
                try:
                    with opener.open(url + "/api/scenes", timeout=1) as response:
                        if json.load(response).get("studio_version") == 3:
                            webbrowser.open(url)
                            return
                except (OSError, ValueError):
                    pass
                time.sleep(0.5)

        threading.Thread(target=open_when_ready, daemon=True).start()
    STUDIO.local_only = args.host in ("127.0.0.1", "localhost", "::1")
    STUDIO.port = args.port
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
