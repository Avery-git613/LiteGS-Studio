"""Prepare three complementary public multi-view datasets (poster_hd, dozer_hd, bonsai_hd) and sample video."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litegs.data_utils import undistort_images_and_build_manifest

HF_API_BASES = [
    "https://huggingface.co/api/datasets/nerfstudioteam/datasets/tree/main",
    "https://hf-mirror.com/api/datasets/nerfstudioteam/datasets/tree/main",
]
HF_RESOLVE_BASES = [
    "https://huggingface.co/datasets/nerfstudioteam/datasets/resolve/main",
    "https://hf-mirror.com/datasets/nerfstudioteam/datasets/resolve/main",
]


def fetch_json(url: str, timeout: int = 20) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


BONSAI_API_BASES = [
    "https://huggingface.co/api/datasets/yuangjia/mipnerf-bonsai/tree/main",
    "https://hf-mirror.com/api/datasets/yuangjia/mipnerf-bonsai/tree/main",
]
BONSAI_RESOLVE_BASES = [
    "https://huggingface.co/datasets/yuangjia/mipnerf-bonsai/resolve/main",
    "https://hf-mirror.com/datasets/yuangjia/mipnerf-bonsai/resolve/main",
]


def list_hf_files(subpath: str, api_bases: list[str] | None = None) -> list[str]:
    last_err: Exception | None = None
    for base in (api_bases or HF_API_BASES):
        url = f"{base}/{subpath}"
        try:
            items = fetch_json(url)
            return sorted(Path(it["path"]).name for it in items if it.get("type") == "file")
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to list HuggingFace directory {subpath}: {last_err}")


def download_file(
    rel_path: str,
    dest: Path,
    seed_file: Path | None = None,
    resolve_bases: list[str] | None = None,
) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    if seed_file is not None and seed_file.exists() and seed_file.stat().st_size > 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed_file, dest)
        return "copied"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for base in (resolve_bases or HF_RESOLVE_BASES):
        url = f"{base}/{rel_path}?download=true"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if not data:
                raise RuntimeError("Empty response body")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "downloaded"
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            last_err = exc
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {rel_path}: {last_err}")


def download_many(
    items: list[tuple[str, Path, Path | None]],
    label: str,
    max_workers: int = 8,
    resolve_bases: list[str] | None = None,
) -> None:
    stats = {"skip": 0, "copied": 0, "downloaded": 0}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(download_file, rel, dst, seed, resolve_bases) for rel, dst, seed in items]
        for idx, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            stats[st] += 1
            if idx % 25 == 0 or idx == len(items):
                print(f"[{label}] {idx}/{len(items)} -> {stats}")


def prepare_poster_hd() -> dict:
    scene_dir = ROOT / "data" / "poster_hd"
    colmap_dir = scene_dir / "colmap"
    raw_dir = scene_dir / "images_4"
    undist_dir = scene_dir / "undistorted_4"

    colmap_items = [
        (f"poster/colmap/sparse/0/{fn}", colmap_dir / fn, None)
        for fn in ["cameras.bin", "images.bin", "points3D.bin"]
    ]
    download_many(colmap_items, "poster_hd colmap", max_workers=3)

    if (scene_dir / "manifest.json").exists():
        manifest = json.loads((scene_dir / "manifest.json").read_text(encoding="utf-8"))
        print(f"[poster_hd] manifest exists: {manifest['width']}x{manifest['height']}, train={len(manifest['train_views'])}, test={len(manifest['test_views'])}")
        return manifest

    local_imgs = sorted(p.name for p in raw_dir.iterdir()) if raw_dir.exists() else []
    if len(local_imgs) < 50:
        img_names = list_hf_files("poster/images_4")
        print(f"[poster_hd] found {len(img_names)} images in poster/images_4")
        img_items = [(f"poster/images_4/{fn}", raw_dir / fn, None) for fn in img_names]
        download_many(img_items, "poster_hd images_4", max_workers=8)

    manifest = undistort_images_and_build_manifest(
        scene_name="poster_hd",
        raw_dir=raw_dir,
        undist_dir=undist_dir,
        cameras_bin=colmap_dir / "cameras.bin",
        images_bin=colmap_dir / "images.bin",
        points_bin=colmap_dir / "points3D.bin",
        manifest_path=scene_dir / "manifest.json",
        forced_test_names=["frame_00001.png", "frame_00076.png"],
        holdout_every=8,
    )
    print(
        f"[poster_hd] ready: {manifest['width']}x{manifest['height']}, "
        f"train={len(manifest['train_views'])}, test={len(manifest['test_views'])}, "
        f"init_pts={manifest['num_init_points']}"
    )
    return manifest


def prepare_dozer_hd() -> dict:
    scene_dir = ROOT / "data" / "dozer_hd"
    colmap_dir = scene_dir / "colmap"
    raw_dir = scene_dir / "images_4"
    undist_dir = scene_dir / "undistorted_4"

    colmap_items = [
        (f"dozer/colmap/sparse/0/{fn}", colmap_dir / fn, None)
        for fn in ["cameras.bin", "images.bin", "points3D.bin"]
    ]
    download_many(colmap_items, "dozer_hd colmap", max_workers=3)

    if (scene_dir / "manifest.json").exists():
        manifest = json.loads((scene_dir / "manifest.json").read_text(encoding="utf-8"))
        print(f"[dozer_hd] manifest exists: {manifest['width']}x{manifest['height']}, train={len(manifest['train_views'])}, test={len(manifest['test_views'])}")
        return manifest

    local_imgs = sorted(p.name for p in raw_dir.iterdir()) if raw_dir.exists() else []
    if len(local_imgs) < 50:
        img_names = list_hf_files("dozer/images_4")
        print(f"[dozer_hd] found {len(img_names)} images in dozer/images_4")
        img_items = [(f"dozer/images_4/{fn}", raw_dir / fn, None) for fn in img_names]
        download_many(img_items, "dozer_hd images_4", max_workers=8)

    manifest = undistort_images_and_build_manifest(
        scene_name="dozer_hd",
        raw_dir=raw_dir,
        undist_dir=undist_dir,
        cameras_bin=colmap_dir / "cameras.bin",
        images_bin=colmap_dir / "images.bin",
        points_bin=colmap_dir / "points3D.bin",
        manifest_path=scene_dir / "manifest.json",
        forced_test_names=None,
        holdout_every=8,
    )
    print(
        f"[dozer_hd] ready: {manifest['width']}x{manifest['height']}, "
        f"train={len(manifest['train_views'])}, test={len(manifest['test_views'])}, "
        f"init_pts={manifest['num_init_points']}"
    )
    return manifest


def prepare_bonsai_hd(max_edge: int = 780) -> dict:
    """Download Mip-NeRF 360 LEGO Bonsai tabletop scene (evenly strided ~98 views) & prepare manifest."""
    import cv2
    from litegs.data_utils import imread_rgb, imwrite_rgb

    scene_dir = ROOT / "data" / "bonsai_hd"
    colmap_dir = scene_dir / "colmap"
    raw_dir = scene_dir / "images_4"
    undist_dir = scene_dir / "undistorted_4"
    manifest_p = scene_dir / "manifest.json"

    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        print(
            f"[bonsai_hd] manifest exists: {manifest['width']}x{manifest['height']}, "
            f"train={len(manifest['train_views'])}, test={len(manifest['test_views'])}"
        )
        return manifest

    colmap_items = [
        (f"sparse/0/{fn}", colmap_dir / fn, None)
        for fn in ["cameras.bin", "images.bin", "points3D.bin"]
    ]
    download_many(colmap_items, "bonsai_hd colmap", max_workers=3, resolve_bases=BONSAI_RESOLVE_BASES)

    all_imgs = list_hf_files("images", api_bases=BONSAI_API_BASES)
    chosen_names = all_imgs[::3]  # ~98 views around 360° tabletop bonsai
    local_imgs = sorted(p.name for p in raw_dir.iterdir()) if raw_dir.exists() else []
    if len(local_imgs) < len(chosen_names):
        print(f"[bonsai_hd] downloading {len(chosen_names)} strided views from yuangjia/mipnerf-bonsai...")
        img_items = [(f"images/{fn}", raw_dir / fn, None) for fn in chosen_names]
        download_many(img_items, "bonsai_hd images", max_workers=8, resolve_bases=BONSAI_RESOLVE_BASES)

    # Resize large raw images down to <= max_edge on disk so intrinsics scale uniformly
    for fn in chosen_names:
        p = raw_dir / fn
        if p.exists():
            rgb = imread_rgb(p)
            h0, w0 = rgb.shape[:2]
            if max(h0, w0) > max_edge:
                sc = max_edge / float(max(h0, w0))
                nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
                rgb_rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                imwrite_rgb(p, rgb_rs)

    manifest = undistort_images_and_build_manifest(
        scene_name="bonsai_hd",
        raw_dir=raw_dir,
        undist_dir=undist_dir,
        cameras_bin=colmap_dir / "cameras.bin",
        images_bin=colmap_dir / "images.bin",
        points_bin=colmap_dir / "points3D.bin",
        manifest_path=manifest_p,
        forced_test_names=None,
        holdout_every=8,
    )
    print(
        f"[bonsai_hd] ready: {manifest['width']}x{manifest['height']}, "
        f"train={len(manifest['train_views'])}, test={len(manifest['test_views'])}, "
        f"init_pts={manifest['num_init_points']}"
    )
    return manifest


def build_sample_ring_video(scene_dir: Path, out_mp4: Path, num_frames: int = 36, fps: float = 12.0) -> Path:
    """Assemble an ordered multi-view sample ring video (.mp4) from undistorted frames."""
    import cv2
    from litegs.data_utils import imread_rgb

    manifest = json.loads((scene_dir / "manifest.json").read_text(encoding="utf-8"))
    undist_dir = Path(manifest["undistorted_dir"])
    all_names = sorted(p.name for p in undist_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    # Take a contiguous smooth sweep of frames (mimicking a real 5-10s handheld ring video)
    chosen = all_names[: min(num_frames, len(all_names))]

    first = imread_rgb(undist_dir / chosen[0])
    h0, w0 = first.shape[:2]
    max_edge = 640
    if max(h0, w0) > max_edge:
        sc = max_edge / float(max(h0, w0))
        w = max(64, (int(round(w0 * sc)) // 2) * 2)
        h = max(64, (int(round(h0 * sc)) // 2) * 2)
    else:
        w, h = (w0 // 2) * 2, (h0 // 2) * 2

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_mp4}")
    try:
        for fn in chosen:
            rgb = imread_rgb(undist_dir / fn)
            if rgb.shape[1] != w or rgb.shape[0] != h:
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        vw.release()
    print(f"[SampleVideo] built {out_mp4} ({len(chosen)} frames, {w}x{h}, {out_mp4.stat().st_size / 1024:.1f} KB)")
    return out_mp4


def main() -> None:
    prepare_poster_hd()
    prepare_dozer_hd()
    prepare_bonsai_hd()
    sample_mp4 = ROOT / "outputs" / "samples" / "sample_ring_video.mp4"
    build_sample_ring_video(ROOT / "data" / "bonsai_hd", sample_mp4)


if __name__ == "__main__":
    main()
