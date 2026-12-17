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


def verify_showcase(base: str) -> None:
    """Check interactive PLY demos without training or writing figures."""
    scenes = {s["scene_id"]: s for s in _req_json(f"{base}/api/scenes")["scenes"]}
    for sid, idx in [("bonsai_hd", 8), ("dozer_hd", 1), ("poster_hd", 9)]:
        scene = scenes[sid]
        assert scene["num_cameras"] > idx
        view = {"scene_id": sid, "view_idx": idx}
        render = _req_json(f"{base}/api/render", view)["left_b64"]
        assert render != _req_json(f"{base}/api/render", dict(view, view_idx=idx-1))["left_b64"]
        movie = _req_json(f"{base}/api/formation", view)
        frames = movie["frames"]
        assert len(frames) > 2 and frames[-1]["image"] == render
        assert all(a["count"] < b["count"] for a, b in zip(frames, frames[1:]))
        assert frames[-1]["count"] == scene["orig_gaussians"] == movie["total"]
        print(f"[PASS] {sid} formation, {len(frames)} frames")

    data = _req_json(f"{base}/api/refine", dict(scene_id="poster_hd", view_idx=9,
                     box_norm=[.25, .53, .62, .62], fraction=.1, tolerance=.3, interactive=True))
    anchor = data["choices"][0]
    for row in data["choices"]:
        m = row["allocation"]
        assert m["image"] and row["kept"] - anchor["kept"] == m["added"] - m["removed"]
        assert row["selected_kept"] - anchor["selected_kept"] == m["added_roi"] - m["removed_roi"]
    for tol in (0, 1, .3):
        choice = _req_json(f"{base}/api/refine/select", dict(scene_id="poster_hd",
                           trial_id=data["trial_id"], tolerance=tol))
        valid = [r for r in data["choices"] if r["bytes"] <= anchor["bytes"]
                 and anchor["outside_db"] - r["outside_db"] <= tol + 1e-8]
        best = max(valid, key=lambda r: (r["inside_db"], -r["bytes"]))
        assert choice["selected"] == best["key"]
        with _DIRECT_OPENER.open(f"{base}/api/model/poster_hd/rate_c/mesongs") as f:
            assert len(f.read()) == best["bytes"]
        print(f"[PASS] tolerance {tol} dB, {best['key']}, {best['bytes']} bytes")

    def heat(left, right, gain=5):
        return _req_json(f"{base}/api/render", dict(scene_id="poster_hd", view_idx=9,
                         left_variant=left, right_variant=right, render_mode="error_heatmap",
                         error_gain=gain))

    for variant in ("orig", "rate_a"):
        identical = heat(variant, variant)["error"]
        assert not identical["visible"] and identical["mae_255"] == 0
    ab, ba = heat("orig", "rate_a"), heat("rate_a", "orig")
    assert ab["error"]["visible"] and ab["error"]["mae_255"] > 0
    assert ab["right_b64"] == ba["right_b64"] and ab["left_b64"] != ba["left_b64"]
    amplified = heat("rate_a", "orig", 20)
    assert amplified["right_b64"] != ba["right_b64"]
    assert np.isclose(amplified["error"]["mae_255"], ba["error"]["mae_255"])
    print("[PASS] A/B heatmap symmetry, zero difference and independent display gain")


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
        if "--showcase-only" in sys.argv:
            verify_showcase(base)
            return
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
        assert "poster_hd" in sids and "dozer_hd" in sids and "bonsai_hd" in sids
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

        # Single-pose paired compression and independent ROI count verification
        assert scenes["studio_version"] == 3
        trial = _req_json(f"{base}/api/roi_trial", {
            "scene_id": "poster_hd", "view_idx": 9, "box_norm": [0.25, 0.53, 0.62, 0.62], "fraction": 0.1
        })
        a, b = trial["rows"]
        assert 0 < a["kept"] == b["kept"]
        assert a["selected_kept"] <= b["selected_kept"] == trial["selected"]
        assert all(r["bytes"] and r["heat"] and r["crop"] and r["inside_db"] > 0 for r in (a, b))
        print(f"[PASS] ROI A/B -> {a['inside_db']} vs {b['inside_db']} dB")
        refined = _req_json(f"{base}/api/refine", {
            "scene_id": "poster_hd", "view_idx": 9, "box_norm": [0.25, 0.53, 0.62, 0.62],
            "fraction": 0.1, "tolerance": 0.3,
        })
        anchor = refined["choices"][0]
        best = next(row for row in refined["choices"] if row["key"] == refined["selected"])
        assert best["eligible"] and best["inside_db"] >= anchor["inside_db"]
        assert best["outside_db"] >= anchor["outside_db"] - .30001
        n_test = next(s["num_test_views"] for s in scenes["scenes"] if s["scene_id"] == "poster_hd")
        assert 9 not in refined["test_views"]
        assert (best["test_db"] is not None) == bool(refined["test_views"])
        with _DIRECT_OPENER.open(f"{base}/api/model/poster_hd/rate_c/mesongs") as f:
            assert len(f.read()) == best["bytes"] <= anchor["bytes"]
        assert len(_req_json(f"{base}/api/frames/poster_hd")) == n_test
        assert len(refined["test_views"]) == max(0, n_test - 1)
        print("[PASS] constrained selection, camera split, downloaded bytes")
        # 4. Interactive 3D Editor: SOR cleaner, ROI lock, Crop Subject on bonsai_hd, 3D Pin, Keyframes & Video export
        pin_res = _req_json(
            f"{base}/api/edit/add_pin",
            {"scene_id": "poster_hd", "u_norm": 0.5, "v_norm": 0.5, "label": "文字核验点"},
        )
        assert len(pin_res["pins"]) >= 1
        roi_res = _req_json(
            f"{base}/api/edit/box_action",
            {"scene_id": "poster_hd", "action": "lock_roi", "box_norm": [0.25, 0.45, 0.70, 0.85]},
        )
        assert roi_res["roi_count"] > 100
        kf1 = _req_json(f"{base}/api/keyframes/save", {"scene_id": "poster_hd", "name": "正视全景", "yaw_deg": 0.0, "zoom": 1.0})
        kf2 = _req_json(f"{base}/api/keyframes/save", {"scene_id": "poster_hd", "name": "右侧细节", "yaw_deg": 18.0, "zoom": 1.35})
        assert len(kf2["keyframes"]) >= 2

        sor_res = _req_json(f"{base}/api/edit/clean_floaters", {"scene_id": "bonsai_hd"})
        crop_res = _req_json(
            f"{base}/api/edit/box_action",
            {"scene_id": "bonsai_hd", "action": "crop_subject", "box_norm": [0.27, 0.12, 0.73, 0.88]},
        )
        assert crop_res["after_n"] < sor_res["after_n"]
        for action, expected in [("undo", sor_res), ("redo", crop_res)]:
            result = _req_json(f"{base}/api/edit/history/{action}", {"scene_id": "bonsai_hd"})
            assert result["points"] == expected["after_n"]
        _req_json(f"{base}/api/edit/reset", {"scene_id": "bonsai_hd"})
        print(
            f"[PASS] 3D Editor (Pins={len(pin_res['pins'])}, ROI={roi_res['roi_count']}, "
            f"Bonsai Crop {sor_res['after_n']}->{crop_res['after_n']})"
        )

        # 5. Live size-budget compression (with locked ROI) & Progressive PK
        comp = _req_json(
            f"{base}/api/compress",
            {"scene_id": "poster_hd", "target_mb": 1.2, "edge_protect": True, "finetune_steps": 60},
        )
        assert Path(comp["file_path"]).exists() and comp["roi_kept_gaussians"] > 0
        assert comp["total_bytes"] <= 1.2 * 2**20, f"Budget exceeded: {comp['disk_mb']}"
        pk = _req_json(f"{base}/api/progressive_pk", {"scene_id": "poster_hd"})
        assert len(pk["layers"]) == 3 and pk["layers"][0]["bytes"] < pk["layers"][2]["bytes"]
        print(
            f"[PASS] POST /api/compress & /api/progressive_pk -> {comp['disk_mb']:.3f} MB, "
            f"L0={pk['layers'][0]['mb']:.2f}MB -> L2={pk['layers'][2]['mb']:.2f}MB"
        )

        # 6. Export Split-Curtain Video/GIF
        vid_exp = _req_json(
            f"{base}/api/export_video",
            {"scene_id": "poster_hd", "left_variant": "vanilla", "right_variant": "live_custom", "num_frames": 24},
        )
        assert vid_exp["mp4_kb"] > 10.0 and vid_exp["gif_kb"] > 10.0
        print(f"[PASS] POST /api/export_video -> MP4={vid_exp['mp4_kb']} KB, GIF={vid_exp['gif_kb']} KB")

        # 7. Live ablation endpoint
        ab = _req_json(
            f"{base}/api/ablation",
            {"scene_id": "poster_hd", "prune_keep_ratio": 0.34, "use_edge_protection": True},
        )
        assert ab["mean_psnr_db"] > 25.0 and ab["preview_b64"]
        print(f"[PASS] POST /api/ablation -> {ab['disk_mb']} MB, PSNR={ab['mean_psnr_db']} dB")

        # 8. Offline zero-CDN Progressive HTML export (with embedded Pins & Keyframes)
        exp = _req_json(f"{base}/api/export_html", {"scene_id": "poster_hd", "variant_id": "live_custom"})
        exp_html = _req_text(f"{base}{exp['download_url']}")
        ext_urls = re.findall(r"https?://[^\s'\"<>]+", exp_html)
        assert not ext_urls, f"Found external URLs in offline HTML: {ext_urls}"
        assert "文字核验点" in exp_html and "CHUNKS_B64" in exp_html and exp["html_mb"] < 4.0
        print(f"[PASS] POST /api/export_html (Progressive+Pins) -> {exp['filename']} ({exp['html_mb']:.2f} MB, 0 URLs)")

        # 9. External PLY Import & Sample Video Creation endpoints
        ply_path = ROOT / "outputs" / "models" / "poster_hd_baseline.ply"
        imp_res = _post_multipart(f"{base}/api/create/import_ply", ply_path, target_mb=1.2)
        assert imp_res["compressed_mb"] <= 1.35
        print(f"[PASS] POST /api/create/import_ply -> {imp_res['scene_id']} ({imp_res['orig_mb']} -> {imp_res['compressed_mb']} MB)")

        # Trigger sample video creation job and wait for completion
        boundary = "----LiteGSVideoBoundary"
        v_body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"use_sample\"\r\n\r\ntrue\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"preset\"\r\n\r\nfast\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"target_mb\"\r\n\r\n1.5\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        v_req = urllib.request.Request(
            f"{base}/api/create/from_video", data=v_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST"
        )
        with _DIRECT_OPENER.open(v_req, timeout=30) as resp:
            v_job = json.loads(resp.read().decode("utf-8"))
        for _ in range(90):
            js = _req_json(f"{base}/api/create/job/{v_job['job_id']}")
            if js["status"] in ("done", "error"):
                break
            time.sleep(1.0)
        assert js["status"] == "done", f"Sample video job failed: {js}"
        print(f"[PASS] POST /api/create/from_video (Sample Ring Video) -> {js['created_scene_id']} ({js['orig_mb']} -> {js['compressed_mb']} MB)")

        # 10. Mobile scene payload & photo-to-3D (< 10s requirement)
        mp = _req_json(f"{base}/api/mobile_scene_payload/bonsai_hd?variant_id=ours_full")
        assert mp["payload_b64"] and mp["meta"]["n"] > 1000
        sample_photo = ROOT / "assets" / "sample_mobile_input.jpg"
        mob = _post_multipart(f"{base}/api/mobile_photo_to_3d", sample_photo, target_mb=1.5)
        assert mob["total_time_s"] < 10.0, f"Mobile pipeline took {mob['total_time_s']}s (>= 10s)"
        assert mob["compressed_mb"] <= 1.65 and mob["payload_b64"]
        print(
            f"[PASS] Mobile presets & POST /api/mobile_photo_to_3d -> {mob['scene_id']}, "
            f"{mob['orig_mb']} MB -> {mob['compressed_mb']} MB ({mob['ratio']}x) in {mob['total_time_s']}s"
        )

        if "--skip-figure" in sys.argv:
            print("ALL WEB TESTS PASSED; existing report figures preserved.")
            return
        # 11. Build Fig 15: Web Studio v2.0 & Progressive Showcase Overview
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6))
        l0_u8 = _decode_b64_img(pk["layers"][0]["img_b64"])
        tiles = [
            ("1. 真实光影对比 (含金色 ROI 锁区)", mode_imgs["rgb"]),
            ("2. 三维高斯椭球几何骨架", mode_imgs["ellipsoids"]),
            ("3. 绿留/红删/金锁 3D 空间分布", mode_imgs["prune_map"]),
            ("4. 5× 像素误差热力图诊断", mode_imgs["error_heatmap"]),
            (f"5. MSGP v2 首包 L0 秒开 ({pk['layers'][0]['mb']:.2f}MB)", l0_u8),
            ("6. 手机扫码拍照/录视频联动二维码", _decode_b64_img(net["qr_png_b64"])),
        ]
        for ax, (t_str, im) in zip(axes.flat, tiles):
            ax.imshow(im)
            ax.set_title(t_str, fontsize=9.8, fontweight="bold")
            ax.axis("off")
        fig.suptitle(
            f"LiteGS-Studio v2.0 全栈交互工作台总览 (3D 精修+ROI锁 · 定容 {comp['disk_mb']:.2f}MB · 单图 {mob['total_time_s']:.2f}s · 渐进首包 {pk['layers'][0]['mb']:.2f}MB)",
            fontsize=12.0,
            fontweight="bold",
        )
        plt.tight_layout()
        fig15_p = ROOT / "outputs" / "figures" / "fig15_web_studio_v2_overview.png"
        fig15_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig15_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        import shutil
        (ROOT / "assets").mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig15_p, ROOT / "assets" / "fig15_web_studio_v2_overview.png")
        print(f"[PASS] Generated {fig15_p}")

        print("\nALL E2E v2.0 WEB, VIDEO CREATOR & MOBILE TESTS PASSED.")
    finally:
        server.should_exit = True
        th.join(timeout=5)


if __name__ == "__main__":
    main()
