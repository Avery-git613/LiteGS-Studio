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


_PLY_DTYPE_MAP = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
}


def load_ply(path: str | Path) -> GaussianModel:
    """Load any standard 3DGS PLY or colored point-cloud PLY (binary_little_endian or ascii)."""
    p = Path(path)
    props: list[tuple[str, str]] = []
    num_vertices = 0
    is_ascii = False
    in_vertex = False
    with p.open("rb") as f:
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise EOFError(f"Missing end_header in PLY: {p}")
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                is_ascii = "ascii" in line
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex:
                    num_vertices = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if len(parts) >= 3 and parts[1] != "list":
                    dt = _PLY_DTYPE_MAP.get(parts[1], "<f4")
                    props.append((parts[2], dt))
            elif line == "end_header":
                break
        if is_ascii:
            txt = f.read().decode("utf-8", errors="ignore")
            rows = np.loadtxt(txt.splitlines()[:num_vertices], dtype=np.float32)
            if rows.ndim == 1:
                rows = rows[None, :]
            names = [n for n, _ in props]
            arr = {n: rows[:, idx] for idx, n in enumerate(names)}
        else:
            dtype = np.dtype(props)
            raw_arr = np.fromfile(f, dtype=dtype, count=num_vertices)
            arr = {n: raw_arr[n] for n in raw_arr.dtype.names}

    means = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)

    if all(c in arr for c in ("f_dc_0", "f_dc_1", "f_dc_2")):
        sh0 = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).reshape(num_vertices, 1, 3).astype(np.float32)
    elif all(c in arr for c in ("red", "green", "blue")):
        rgb = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.float32)
        if float(np.max(rgb)) > 1.5:
            rgb = rgb / 255.0
        sh0 = ((rgb - 0.5) / C0).reshape(num_vertices, 1, 3).astype(np.float32)
    else:
        sh0 = np.zeros((num_vertices, 1, 3), dtype=np.float32)

    present_rest = [f"f_rest_{i}" for i in range(45) if f"f_rest_{i}" in arr]
    if len(present_rest) == 45:
        shN_cm = np.column_stack([arr[c] for c in present_rest]).reshape(num_vertices, 3, 15)
        shN = np.transpose(shN_cm, (0, 2, 1)).astype(np.float32)
    elif len(present_rest) in (9, 24):
        deg_coeffs = len(present_rest) // 3
        shN_cm = np.zeros((num_vertices, 3, 15), dtype=np.float32)
        sub_cm = np.column_stack([arr[c] for c in present_rest]).reshape(num_vertices, 3, deg_coeffs)
        shN_cm[:, :, :deg_coeffs] = sub_cm
        shN = np.transpose(shN_cm, (0, 2, 1)).astype(np.float32)
    else:
        shN = np.zeros((num_vertices, 15, 3), dtype=np.float32)

    if "opacity" in arr:
        opacities = arr["opacity"].astype(np.float32).reshape(-1)
    else:
        opacities = np.full((num_vertices,), float(np.log(0.85 / 0.15)), dtype=np.float32)

    if all(c in arr for c in ("scale_0", "scale_1", "scale_2")):
        scales = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32)
    else:
        from scipy.spatial import cKDTree

        tree = cKDTree(means)
        dists, _ = tree.query(means, k=min(4, max(num_vertices, 1)))
        mean_d = np.clip(np.mean(dists[:, 1:], axis=1) if dists.ndim == 2 and dists.shape[1] > 1 else np.full((num_vertices,), 0.01), 1e-4, 0.25)
        scales = np.log(mean_d)[:, None].repeat(3, axis=1).astype(np.float32)

    if all(c in arr for c in ("rot_0", "rot_1", "rot_2", "rot_3")):
        quats = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float32)
    else:
        quats = np.zeros((num_vertices, 4), dtype=np.float32)
        quats[:, 0] = 1.0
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
