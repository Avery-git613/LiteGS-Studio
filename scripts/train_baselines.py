"""Train baseline 3DGS models for poster_hd, dozer_hd, and figurines_hd (or fallback) on RTX 5070."""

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
    summary_path = out_dir / "baselines_summary.json"
    results = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    specs = [
        ("poster_hd", 50000, 0.0002),
        ("dozer_hd", 60000, 0.00025),
        ("bonsai_hd", 60000, 0.00022),
    ]
    for scene_key, max_pts, grow_grad in specs:
        manifest_p = ROOT / "data" / scene_key / "manifest.json"
        ply_p = out_dir / f"{scene_key}_baseline.ply"
        if not manifest_p.exists():
            continue
        if ply_p.exists() and scene_key in results:
            print(f"[Skip] {scene_key} baseline already trained: {ply_p}")
            continue
        results[scene_key] = train_3dgs_scene(
            manifest_path=manifest_p,
            out_ply_path=ply_p,
            num_steps=6000,
            max_init_points=max_pts,
            grow_grad2d=grow_grad,
            seed=42,
        )

    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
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
