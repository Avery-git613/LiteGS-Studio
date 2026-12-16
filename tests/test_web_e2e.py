"""End-to-end verification of the LiteGS-Studio FastAPI server, mobile photo-to-3D, and offline HTML export."""

from __future__ import annotations

import base64
from pathlib import Path
import re
import socket
import sys
import threading
import time
import urllib.request
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litegs.web.server import app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _req_json(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        with _DIRECT_OPENER.open(url, timeout=30) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with _DIRECT_OPENER.open(req, timeout=60) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _req_text(url: str) -> str:
    with _DIRECT_OPENER.open(url, timeout=20) as resp:
        assert resp.status == 200
        return resp.read().decode("utf-8")


def _post_multipart(url: str, file_path: Path, target_mb: float = 1.5) -> dict:
    boundary = "----LiteGSBoundary7MA4YWxkTrZu0gW"
    file_bytes = file_path.read_bytes()
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"target_mb\"\r\n\r\n{target_mb}\r\n".encode("utf-8"),
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_path.name}\"\r\n"
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with _DIRECT_OPENER.open(req, timeout=60) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _decode_b64_img(b64_str: str) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    base = f"http://127.0.0.1:{port}"
    # Wait for server startup (loading 2 scenes, importance probes & YOLO26n-depth can take ~25-35s)
    for _ in range(120):
        try:
            _req_text(f"{base}/")
            break
        except Exception:
            time.sleep(0.5)
    else:
        raise RuntimeError("FastAPI test server failed to start in time")

    try:
        # 1. Desktop & Mobile HTML pages
        desktop_html = _req_text(f"{base}/")
        mobile_html = _req_text(f"{base}/mobile")
        assert "LiteGS-Studio" in desktop_html and "LiteGS-Studio" in mobile_html
        print("[PASS] GET / and GET /mobile -> 200 OK")

        # 2. Network QR & Scenes
        net = _req_json(f"{base}/api/network_info?port={port}")
        assert net["qr_png_b64"] and net["mobile_url"].endswith("/mobile")
        scenes = _req_json(f"{base}/api/scenes")
        sids = [s["scene_id"] for s in scenes["scenes"]]
        assert "poster_hd" in sids and "dozer_hd" in sids
        print(f"[PASS] GET /api/network_info & /api/scenes -> {sids}")

        # 3. Render all 4 diagnostic modes
        mode_imgs = {}
        for mode in ["rgb", "ellipsoids", "prune_map", "error_heatmap"]:
            r = _req_json(
                f"{base}/api/render",
                {
                    "scene_id": "poster_hd",
                    "left_variant": "orig",
                    "right_variant": "ours_full",
                    "yaw_deg": 4.0,
                    "pitch_deg": -2.0,
                    "zoom": 1.05,
                    "view_idx": 0,
                    "render_mode": mode,
                },
            )
            assert r["left_b64"] and r["right_b64"] and r["fps_est"] > 10.0
            mode_imgs[mode] = _decode_b64_img(r["right_b64"])
            if mode == "rgb":
                mode_imgs["orig_rgb"] = _decode_b64_img(r["left_b64"])
            print(f"[PASS] POST /api/render mode={mode} -> {r['render_ms']}ms ({r['fps_est']} FPS)")

        # 4. Live size-budget compression
        comp = _req_json(
            f"{base}/api/compress",
            {"scene_id": "poster_hd", "target_mb": 1.2, "edge_protect": True, "finetune_steps": 60},
        )
        assert Path(comp["file_path"]).exists()
        assert comp["disk_mb"] <= 1.28, f"Budget exceeded: {comp['disk_mb']}"
        print(
            f"[PASS] POST /api/compress target=1.2 MB -> actual={comp['disk_mb']:.3f} MB "
            f"({comp['ratio']}x), PSNR={comp['eval']['mean_psnr_db']:.2f} dB"
        )

        # 5. Live ablation endpoint
        ab = _req_json(
            f"{base}/api/ablation",
            {"scene_id": "poster_hd", "prune_keep_ratio": 0.34, "use_edge_protection": True},
        )
        assert ab["mean_psnr_db"] > 25.0 and ab["preview_b64"]
        print(f"[PASS] POST /api/ablation -> {ab['disk_mb']} MB, PSNR={ab['mean_psnr_db']} dB")

        # 6. Offline zero-CDN HTML export
        exp = _req_json(f"{base}/api/export_html", {"scene_id": "poster_hd", "variant_id": "live_custom"})
        exp_html = _req_text(f"{base}{exp['download_url']}")
        ext_urls = re.findall(r"https?://[^\s'\"<>]+", exp_html)
        assert not ext_urls, f"Found external URLs in offline HTML: {ext_urls}"
        assert exp["html_mb"] < 4.0
        print(f"[PASS] POST /api/export_html -> {exp['filename']} ({exp['html_mb']:.2f} MB, zero external URLs)")

        # 7. Mobile scene payload
        mp = _req_json(f"{base}/api/mobile_scene_payload/poster_hd?variant_id=ours_full")
        assert mp["payload_b64"] and mp["meta"]["n"] > 1000
        print(f"[PASS] GET /api/mobile_scene_payload/poster_hd -> n={mp['meta']['n']}")

        # 8. Mobile photo-to-3D (< 10s requirement)
        sample_photo = ROOT / "assets" / "sample_mobile_input.jpg"
        mob = _post_multipart(f"{base}/api/mobile_photo_to_3d", sample_photo, target_mb=1.5)
        assert mob["total_time_s"] < 10.0, f"Mobile pipeline took {mob['total_time_s']}s (>= 10s)"
        assert mob["compressed_mb"] <= 1.65 and mob["payload_b64"]
        print(
            f"[PASS] POST /api/mobile_photo_to_3d -> {mob['scene_id']}, "
            f"{mob['orig_mb']} MB -> {mob['compressed_mb']} MB ({mob['ratio']}x) in {mob['total_time_s']}s"
        )

        # 9. Build Fig 11: Web Studio & Mobile Overview visual showcase
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
        tiles = [
            ("1. 原始渲染对比基准 (RGB)", mode_imgs["orig_rgb"]),
            ("2. 本文压缩实时渲染 (RGB)", mode_imgs["rgb"]),
            ("3. 三维高斯椭球几何骨架", mode_imgs["ellipsoids"]),
            ("4. 3D 保留/剪枝分布 (绿留红删)", mode_imgs["prune_map"]),
            ("5. 5× 像素误差热力图诊断", mode_imgs["error_heatmap"]),
            ("6. 手机扫码随手拍联动二维码", _decode_b64_img(net["qr_png_b64"])),
        ]
        for ax, (t_str, im) in zip(axes.flat, tiles):
            ax.imshow(im)
            ax.set_title(t_str, fontsize=10, fontweight="bold")
            ax.axis("off")
        fig.suptitle(
            f"LiteGS-Studio 全栈交互工作台与手机 H5 实测截图总览 (目标 1.2MB -> 实盘 {comp['disk_mb']:.2f}MB, 单图 3D 耗时 {mob['total_time_s']:.2f}s)",
            fontsize=12.5,
            fontweight="bold",
        )
        plt.tight_layout()
        fig11_p = ROOT / "outputs" / "figures" / "fig11_web_studio_overview.png"
        fig11_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig11_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        import shutil
        (ROOT / "assets").mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig11_p, ROOT / "assets" / "fig11_web_studio_overview.png")
        print(f"[PASS] Generated {fig11_p}")

        print("\nALL E2E WEB & MOBILE TESTS PASSED.")
    finally:
        server.should_exit = True
        th.join(timeout=5)


if __name__ == "__main__":
    main()
