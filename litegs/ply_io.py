"""Standard 3D Gaussian Splatting binary PLY I/O and unified GaussianModel container."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch


C0 = 0.28209479177387814


@dataclass
class GaussianModel:
    """In-memory representation of a 3D Gaussian Splatting scene (float32 NumPy arrays)."""

    means: np.ndarray      # (N, 3) float32
    scales: np.ndarray     # (N, 3) float32 (log scales)
    quats: np.ndarray      # (N, 4) float32 (w, x, y, z)
    opacities: np.ndarray  # (N,)   float32 (logit opacities)
    sh0: np.ndarray        # (N, 1, 3) float32
    shN: np.ndarray        # (N, 15, 3) float32 (degree 1..3 SH)

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    def to_torch(self, device: torch.device | str = "cuda") -> dict[str, torch.Tensor]:
        """Convert to a dictionary of float32 tensors on the target device."""
        return {
            "means": torch.tensor(self.means, dtype=torch.float32, device=device),
            "scales": torch.tensor(self.scales, dtype=torch.float32, device=device),
            "quats": torch.tensor(self.quats, dtype=torch.float32, device=device),
            "opacities": torch.tensor(self.opacities, dtype=torch.float32, device=device),
            "sh0": torch.tensor(self.sh0, dtype=torch.float32, device=device),
            "shN": torch.tensor(self.shN, dtype=torch.float32, device=device),
        }

    @classmethod
    def from_torch(cls, params: dict[str, torch.Tensor]) -> "GaussianModel":
        """Create a detached CPU NumPy GaussianModel from torch tensors or ParameterDict."""
        quats = params["quats"].detach().cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        quats = quats / np.maximum(norms, 1e-8)
        return cls(
            means=params["means"].detach().cpu().numpy().astype(np.float32),
            scales=params["scales"].detach().cpu().numpy().astype(np.float32),
            quats=quats,
            opacities=params["opacities"].detach().cpu().numpy().astype(np.float32).reshape(-1),
            sh0=params["sh0"].detach().cpu().numpy().astype(np.float32).reshape(-1, 1, 3),
            shN=params["shN"].detach().cpu().numpy().astype(np.float32).reshape(-1, 15, 3),
        )

    def subset(self, indices: np.ndarray) -> "GaussianModel":
        """Return a new GaussianModel containing only the selected Gaussian indices."""
        return GaussianModel(
            means=self.means[indices].copy(),
            scales=self.scales[indices].copy(),
            quats=self.quats[indices].copy(),
            opacities=self.opacities[indices].copy(),
            sh0=self.sh0[indices].copy(),
            shN=self.shN[indices].copy(),
        )


def save_ply(model: GaussianModel, path: str | Path) -> int:
    """Save GaussianModel in standard Inria 59-attribute binary little-endian PLY format.

    Returns the exact file size in bytes.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = model.num_gaussians

    prop_names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    dtype = np.dtype([(name, "<f4") for name in prop_names])
    arr = np.empty(n, dtype=dtype)

    arr["x"] = model.means[:, 0]
    arr["y"] = model.means[:, 1]
    arr["z"] = model.means[:, 2]
    arr["nx"] = 0.0
    arr["ny"] = 0.0
    arr["nz"] = 0.0

    sh0_flat = model.sh0.reshape(n, 3)
    for c in range(3):
        arr[f"f_dc_{c}"] = sh0_flat[:, c]

    # Standard 3DGS PLY stores f_rest in [N, 3, 15] channel-major order
    shN_cm = np.transpose(model.shN, (0, 2, 1)).reshape(n, 45)
    for i in range(45):
        arr[f"f_rest_{i}"] = shN_cm[:, i]

    arr["opacity"] = model.opacities.reshape(n)
    for c in range(3):
        arr[f"scale_{c}"] = model.scales[:, c]
    for c in range(4):
        arr[f"rot_{c}"] = model.quats[:, c]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ] + [f"property float {name}" for name in prop_names] + ["end_header\n"]
    header_bytes = "\n".join(header_lines).encode("ascii")

    with out_path.open("wb") as f:
        f.write(header_bytes)
        arr.tofile(f)

    return int(out_path.stat().st_size)


def load_ply(path: str | Path) -> GaussianModel:
    """Load a standard Inria binary little-endian 3DGS PLY file."""
    p = Path(path)
    prop_names: list[str] = []
    num_vertices = 0
    with p.open("rb") as f:
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                num_vertices = int(line.split()[-1])
            elif line.startswith("property float"):
                prop_names.append(line.split()[-1])
            elif line == "end_header":
                break
        dtype = np.dtype([(name, "<f4") for name in prop_names])
        arr = np.fromfile(f, dtype=dtype, count=num_vertices)

    means = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
    sh0 = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).reshape(num_vertices, 1, 3).astype(np.float32)

    rest_cols = [f"f_rest_{i}" for i in range(45)]
    if all(c in arr.dtype.names for c in rest_cols):
        shN_cm = np.column_stack([arr[c] for c in rest_cols]).reshape(num_vertices, 3, 15)
        shN = np.transpose(shN_cm, (0, 2, 1)).astype(np.float32)
    else:
        shN = np.zeros((num_vertices, 15, 3), dtype=np.float32)

    opacities = arr["opacity"].astype(np.float32).reshape(-1)
    scales = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32)
    quats = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float32)
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = quats / np.maximum(norms, 1e-8)

    return GaussianModel(
        means=means,
        scales=scales,
        quats=quats,
        opacities=opacities,
        sh0=sh0,
        shN=shN,
    )
