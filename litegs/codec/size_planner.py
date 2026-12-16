"""0-1 Integer Linear Programming (ILP) bit-width & pruning planner for target size budgets."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass
class BitAllocationPlan:
    """Selected compression configuration produced by the 0-1 ILP solver."""

    target_mb: float
    estimated_mb: float
    prune_keep_ratio: float
    octree_depth: int
    sh0_bits: int
    scale_bits: int
    euler_bits: int
    opacity_bits: int
    shN_keep_ratio: float
    shN_codebook_k: int
    solve_time_ms: float
    estimated_distortion: float


# Candidate discrete choices per attribute channel (quality-floored to avoid coarse-grid collapse)
XYZ_DEPTH_CHOICES = [12, 13, 14]
SH0_BITS_CHOICES = [7, 8, 9]
SCALE_BITS_CHOICES = [6, 7, 8]
EULER_BITS_CHOICES = [6, 7, 8]
OPA_BITS_CHOICES = [6, 7, 8]
SHN_CHOICES = [
    (0.15, 256),
    (0.25, 512),
    (0.45, 1024),
    (0.75, 2048),
]

TAU_CANDIDATES = [0.08, 0.12, 0.16, 0.22, 0.30, 0.40, 0.52, 0.65, 0.80, 0.92]


def _estimate_channel_bytes(n_keep: int, block_size: int = 128) -> dict[str, list[float]]:
    """Estimate post-LZMA disk bytes for every discrete option across all 6 channels."""
    n_blk = max((n_keep + block_size - 1) // block_size, 1)

    # 1. Geometry: quantized Morton delta stream (LZMA compresses small positive deltas ~0.48-0.68x)
    xyz_bytes = [
        n_keep * (3 * d / 8.0) * (0.28 + 0.015 * (d - 10)) + 256.0
        for d in XYZ_DEPTH_CHOICES
    ]

    # 2. RAHT block-quantized attributes (header f16 mins/scales + packed bit-stream * calibrated LZMA factor)
    def _raht_attr_bytes(c: int, bits_list: list[int], base_lzma: float) -> list[float]:
        meta = n_blk * c * 4.0 * 0.80 + 1024.0
        return [
            meta + n_keep * c * (b / 8.0) * min(0.95, base_lzma + 0.055 * max(b - 5, 0))
            for b in bits_list
        ]

    sh0_bytes = _raht_attr_bytes(3, SH0_BITS_CHOICES, 0.56)
    scale_bytes = _raht_attr_bytes(3, SCALE_BITS_CHOICES, 0.58)
    euler_bytes = _raht_attr_bytes(3, EULER_BITS_CHOICES, 0.64)
    opa_bytes = _raht_attr_bytes(1, OPA_BITS_CHOICES, 0.58)

    # 3. High-order SH VQ (1-bit mask + f16 codebook + log2(K) index stream)
    shN_bytes: list[float] = []
    for ratio, k in SHN_CHOICES:
        if k == 0 or ratio <= 0.0:
            shN_bytes.append(16.0)
        else:
            idx_bits = int(np.ceil(np.log2(k)))
            m_keep = n_keep * ratio
            mask_b = (n_keep / 8.0) * 0.60
            cb_b = k * 45 * 2.0 * 0.85
            idx_b = m_keep * (idx_bits / 8.0) * 0.88
            shN_bytes.append(mask_b + cb_b + idx_b + 128.0)

    return {
        "xyz": xyz_bytes,
        "sh0": sh0_bytes,
        "scale": scale_bytes,
        "euler": euler_bytes,
        "opa": opa_bytes,
        "shN": shN_bytes,
    }


def _estimate_channel_distortions() -> dict[str, list[float]]:
    """Calibrated relative perceptual distortion sensitivity for each discrete channel option."""
    xyz_dist = [0.32 * 3.2 * (2.0 ** (-1.35 * (d - 12))) for d in XYZ_DEPTH_CHOICES]
    sh0_dist = [0.32 * 2.6 * (2.0 ** (-1.15 * (b - 7))) for b in SH0_BITS_CHOICES]
    scale_dist = [0.32 * 1.8 * (2.0 ** (-1.10 * (b - 6))) for b in SCALE_BITS_CHOICES]
    euler_dist = [0.32 * 0.75 * (2.0 ** (-1.05 * (b - 6))) for b in EULER_BITS_CHOICES]
    opa_dist = [0.32 * 0.95 * (2.0 ** (-1.10 * (b - 6))) for b in OPA_BITS_CHOICES]
    shN_dist = [0.32 * v for v in [0.30, 0.16, 0.08, 0.03]]
    return {
        "xyz": xyz_dist,
        "sh0": sh0_dist,
        "scale": scale_dist,
        "euler": euler_dist,
        "opa": opa_dist,
        "shN": shN_dist,
    }


def plan_compression_for_budget(
    total_gaussians: int,
    target_mb: float,
    importance_scores: np.ndarray | None = None,
) -> BitAllocationPlan:
    """Solve a 0-1 Integer Linear Program (SizeGS-inspired) to allocate bits under target_mb."""
    t0 = time.perf_counter()
    target_bytes = max(float(target_mb) * 1024.0 * 1024.0, 64.0 * 1024.0)
    header_overhead = 512.0
    dist_map = _estimate_channel_distortions()

    if importance_scores is not None and len(importance_scores) == total_gaussians:
        sorted_imp = np.sort(importance_scores)[::-1]
        total_imp = float(sorted_imp.sum()) + 1e-8
    else:
        sorted_imp = None
        total_imp = 1.0

    best_plan: BitAllocationPlan | None = None
    best_obj = float("inf")

    channels = ["xyz", "sh0", "scale", "euler", "opa", "shN"]
    counts = [
        len(XYZ_DEPTH_CHOICES),
        len(SH0_BITS_CHOICES),
        len(SCALE_BITS_CHOICES),
        len(EULER_BITS_CHOICES),
        len(OPA_BITS_CHOICES),
        len(SHN_CHOICES),
    ]
    num_vars = sum(counts)

    # Exactly one option chosen per channel (6 equality constraints) + 1 budget inequality
    A = np.zeros((len(channels) + 1, num_vars), dtype=np.float64)
    offset = 0
    for r, cnt in enumerate(counts):
        A[r, offset : offset + cnt] = 1.0
        offset += cnt

    for tau in TAU_CANDIDATES:
        n_keep = max(int(round(total_gaussians * tau)), 100)
        byte_map = _estimate_channel_bytes(n_keep)

        c_vec = np.concatenate([np.array(dist_map[ch], dtype=np.float64) for ch in channels])
        b_vec = np.concatenate([np.array(byte_map[ch], dtype=np.float64) for ch in channels])
        A[-1, :] = b_vec

        lb = np.array([1.0] * len(channels) + [0.0], dtype=np.float64)
        ub = np.array([1.0] * len(channels) + [target_bytes - header_overhead], dtype=np.float64)
        constraints = LinearConstraint(A, lb, ub)

        res = milp(
            c=c_vec,
            integrality=np.ones(num_vars, dtype=int),
            bounds=Bounds(0, 1),
            constraints=constraints,
        )
        if not res.success:
            continue

        x = np.rint(res.x).astype(int)
        chosen = []
        off = 0
        for cnt in counts:
            seg = x[off : off + cnt]
            chosen.append(int(np.argmax(seg)))
            off += cnt

        if sorted_imp is not None:
            pruned_frac = 1.0 - float(sorted_imp[:n_keep].sum() / total_imp)
            prune_loss = 7.5 * pruned_frac + 2.4 * ((1.0 - tau) ** 1.4)
        else:
            prune_loss = 3.2 * ((1.0 - tau) ** 1.4)

        quant_loss = float(np.dot(c_vec, x))
        total_obj = prune_loss + quant_loss
        est_bytes = float(np.dot(b_vec, x) + header_overhead)

        if total_obj < best_obj:
            best_obj = total_obj
            shN_r, shN_k = SHN_CHOICES[chosen[5]]
            best_plan = BitAllocationPlan(
                target_mb=float(target_mb),
                estimated_mb=round(est_bytes / (1024.0 * 1024.0), 4),
                prune_keep_ratio=float(tau),
                octree_depth=XYZ_DEPTH_CHOICES[chosen[0]],
                sh0_bits=SH0_BITS_CHOICES[chosen[1]],
                scale_bits=SCALE_BITS_CHOICES[chosen[2]],
                euler_bits=EULER_BITS_CHOICES[chosen[3]],
                opacity_bits=OPA_BITS_CHOICES[chosen[4]],
                shN_keep_ratio=float(shN_r),
                shN_codebook_k=int(shN_k),
                solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                estimated_distortion=round(total_obj, 5),
            )

    if best_plan is None:
        # Ultra-tight budget fallback
        n_keep = max(int(round(total_gaussians * TAU_CANDIDATES[0])), 100)
        est_b = sum(v[0] for v in _estimate_channel_bytes(n_keep).values()) + header_overhead
        best_plan = BitAllocationPlan(
            target_mb=float(target_mb),
            estimated_mb=round(est_b / (1024.0 * 1024.0), 4),
            prune_keep_ratio=TAU_CANDIDATES[0],
            octree_depth=XYZ_DEPTH_CHOICES[0],
            sh0_bits=SH0_BITS_CHOICES[0],
            scale_bits=SCALE_BITS_CHOICES[0],
            euler_bits=EULER_BITS_CHOICES[0],
            opacity_bits=OPA_BITS_CHOICES[0],
            shN_keep_ratio=0.0,
            shN_codebook_k=0,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            estimated_distortion=9.99,
        )
    else:
        best_plan.solve_time_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return best_plan
