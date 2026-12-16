"""Prepare two complementary public multi-view datasets (poster_hd and dozer_hd) for LiteGS-Studio."""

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


def list_hf_files(subpath: str) -> list[str]:
    last_err: Exception | None = None
    for base in HF_API_BASES:
        url = f"{base}/{subpath}"
        try:
            items = fetch_json(url)
            return sorted(Path(it["path"]).name for it in items if it.get("type") == "file")
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to list HuggingFace directory {subpath}: {last_err}")


def download_file(rel_path: str, dest: Path, seed_file: Path | None = None) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    if seed_file is not None and seed_file.exists() and seed_file.stat().st_size > 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed_file, dest)
        return "copied"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for base in HF_RESOLVE_BASES:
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


def download_many(items: list[tuple[str, Path, Path | None]], label: str, max_workers: int = 8) -> None:
    stats = {"skip": 0, "copied": 0, "downloaded": 0}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(download_file, rel, dst, seed) for rel, dst, seed in items]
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


def main() -> None:
    prepare_poster_hd()
    prepare_dozer_hd()


if __name__ == "__main__":
    main()
