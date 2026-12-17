"""Offline ablation. Replace the residual map with a constant inside the ROI."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from check_adaptive import CASES
from litegs.web.server import StudioManager, RefineRequest, _build_orbit_viewmat
from litegs.web.adaptive import refine


def main():
    manager = StudioManager()
    manager.load_initial_scenes()
    output = []
    for scene, view, box in CASES:
        state = manager.scenes[scene]
        vm = _build_orbit_viewmat(state, 0, 0, 1, 0, 0, view)
        for fraction in (.10, .20, .34):
            req = RefineRequest(scene_id=scene, view_idx=view, box_norm=box, fraction=fraction, tolerance=.3)
            controls = {}
            for mode in ("visibility", "residual"):
                result = refine(state, vm, req, use_residual=mode == "residual", shared_controls=controls)
                rows = result["choices"]
                if mode == "visibility":
                    baseline = rows[0]
                else:
                    assert baseline["bytes"] == rows[0]["bytes"]
                    assert abs(baseline["inside_db"] - rows[0]["inside_db"]) < .01
                for row in rows:
                    chosen = result["selected"] == row["key"]
                    if chosen:
                        assert row["eligible"]
                        print(scene, fraction, mode, row["key"], row["inside_db"], row["outside_db"], flush=True)
                    output.append(dict(scene=scene, view=view, box=box, fraction=fraction, mode=mode,
                                       selected=chosen, visible=result["missing_visible"],
                                       **{k: v for k, v in row.items() if k not in ("crop", "heat")}))
    with (ROOT / "assets/residual_ablation.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
