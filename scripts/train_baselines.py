"""Train baseline 3DGS models for poster_hd and dozer_hd on RTX 5070."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litegs.trainer import train_3dgs_scene


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for baseline 3DGS training.")

    out_dir = ROOT / "outputs" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    poster_manifest = ROOT / "data" / "poster_hd" / "manifest.json"
    dozer_manifest = ROOT / "data" / "dozer_hd" / "manifest.json"

    results = {}
    if poster_manifest.exists():
        results["poster_hd"] = train_3dgs_scene(
            manifest_path=poster_manifest,
            out_ply_path=out_dir / "poster_hd_baseline.ply",
            num_steps=6000,
            max_init_points=50000,
            grow_grad2d=0.0002,
            seed=42,
        )
    if dozer_manifest.exists():
        results["dozer_hd"] = train_3dgs_scene(
            manifest_path=dozer_manifest,
            out_ply_path=out_dir / "dozer_hd_baseline.ply",
            num_steps=6000,
            max_init_points=60000,
            grow_grad2d=0.00025,
            seed=42,
        )

    (out_dir / "baselines_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Baseline Training Complete ===")
    for k, v in results.items():
        ev = v["final_eval"]
        print(
            f"{k}: N={ev['num_gaussians']}, PLY={v['ply_mb']:.2f} MB, "
            f"PSNR={ev['mean_psnr_db']:.2f} dB, SSIM={ev['mean_ssim']:.4f}, "
            f"EdgeROI_PSNR={ev.get('mean_edge_roi_psnr_db', 0.0):.2f} dB"
        )


if __name__ == "__main__":
    main()
