"""Geometric & attribute transforms: Morton octree coding, Quaternion<->Euler, and orthogonal RAHT."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _part1by2(n: np.ndarray) -> np.ndarray:
    """Spread bits of a uint64 array so x -> bit 0, 3, 6, ... (up to 21-bit inputs)."""
    x = n.astype(np.uint64) & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def _compact1by2(x: np.ndarray) -> np.ndarray:
    """Inverse of _part1by2: extract every 3rd bit from a uint64 Morton code."""
    x = x.astype(np.uint64) & np.uint64(0x1249249249249249)
    x = (x ^ (x >> np.uint64(2))) & np.uint64(0x10C30C30C30C30C3)
    x = (x ^ (x >> np.uint64(4))) & np.uint64(0x100F00F00F00F00F)
    x = (x ^ (x >> np.uint64(8))) & np.uint64(0x1F0000FF0000FF)
    x = (x ^ (x >> np.uint64(16))) & np.uint64(0x1F00000000FFFF)
    x = (x ^ (x >> np.uint64(32))) & np.uint64(0x1FFFFF)
    return x


def encode_morton_3d(coords_int: np.ndarray) -> np.ndarray:
    """Encode (N, 3) integer grid coordinates (0 <= c < 2^21) into 64-bit Morton codes."""
    x = _part1by2(coords_int[:, 0])
    y = _part1by2(coords_int[:, 1])
    z = _part1by2(coords_int[:, 2])
    return x | (y << np.uint64(1)) | (z << np.uint64(2))


def decode_morton_3d(codes: np.ndarray) -> np.ndarray:
    """Decode 64-bit Morton codes back into (N, 3) uint32 grid coordinates."""
    x = _compact1by2(codes).astype(np.uint32)
    y = _compact1by2(codes >> np.uint64(1)).astype(np.uint32)
    z = _compact1by2(codes >> np.uint64(2)).astype(np.uint32)
    return np.column_stack([x, y, z])


def quantize_xyz_morton(
    xyz: np.ndarray,
    depth: int = 13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize 3D positions to an octree grid of depth D, sort by Morton code, and return sort order.

    Returns (order, morton_sorted, xyz_min, xyz_scale, xyz_recon_sorted).
    """
    if not (4 <= depth <= 20):
        raise ValueError(f"Octree depth must be in [4, 20], got {depth}")
    max_grid = float((1 << depth) - 1)
    xyz_min = xyz.min(axis=0).astype(np.float32)
    xyz_span = np.maximum((xyz.max(axis=0) - xyz_min).astype(np.float32), 1e-6)
    norm = np.clip((xyz - xyz_min[None, :]) / xyz_span[None, :], 0.0, 1.0)
    q_int = np.rint(norm * max_grid).astype(np.uint64)
    morton = encode_morton_3d(q_int)
    order = np.argsort(morton, kind="mergesort")
    morton_sorted = morton[order]
    q_recon = decode_morton_3d(morton_sorted).astype(np.float32)
    xyz_recon = (q_recon / max_grid) * xyz_span[None, :] + xyz_min[None, :]
    return order, morton_sorted, xyz_min, xyz_span, xyz_recon.astype(np.float32)


def canonicalize_quaternions(quats: np.ndarray) -> np.ndarray:
    """Normalize quaternions (w, x, y, z) and enforce upper hemisphere w >= 0."""
    q = quats.astype(np.float64, copy=True)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    flip = q[:, 0] < 0.0
    q[flip] = -q[flip]
    return q.astype(np.float32)


def quats_to_euler_zyx(quats: np.ndarray, canonicalize: bool = True) -> np.ndarray:
    """Convert unit quaternions (w, x, y, z) to ZYX Euler angles (yaw, pitch, roll) in radians."""
    q = canonicalize_quaternions(quats) if canonicalize else quats / np.maximum(
        np.linalg.norm(quats, axis=1, keepdims=True), 1e-12
    )
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Roll (x-axis)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    # Yaw (z-axis)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.column_stack([yaw, pitch, roll]).astype(np.float32)


def euler_zyx_to_quats(euler: np.ndarray) -> np.ndarray:
    """Convert ZYX Euler angles (yaw, pitch, roll) back to canonical unit quaternions (w, x, y, z)."""
    yaw = euler[:, 0].astype(np.float64) * 0.5
    pitch = euler[:, 1].astype(np.float64) * 0.5
    roll = euler[:, 2].astype(np.float64) * 0.5

    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    q = np.column_stack([w, x, y, z])
    return canonicalize_quaternions(q)


def quats_to_rotmats(quats: np.ndarray) -> np.ndarray:
    """Convert (N, 4) quaternions (w, x, y, z) to (N, 3, 3) rotation matrices."""
    q = quats.astype(np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


@dataclass
class _RahtLevelRecord:
    n_active: int
    left_idx: np.ndarray
    single_idx: np.ndarray
    a: np.ndarray
    b: np.ndarray
    ac_count: int
    dc_start: int
    next_order: np.ndarray


def _build_raht_schedule(morton_sorted: np.ndarray, num_bits: int) -> list[_RahtLevelRecord]:
    """Build exact deterministic RAHT pairing schedule from sorted Morton codes."""
    n = len(morton_sorted)
    codes = morton_sorted.astype(np.uint64, copy=True)
    weights = np.ones((n,), dtype=np.float64)
    records: list[_RahtLevelRecord] = []

    for bit in range(num_bits):
        m = len(codes)
        if m <= 1:
            break
        parents = codes >> np.uint64(bit + 1)
        idx = np.arange(m, dtype=np.int64)
        is_new = np.empty((m,), dtype=bool)
        is_new[0] = True
        is_new[1:] = parents[1:] != parents[:-1]
        run_starts = np.maximum.accumulate(np.where(is_new, idx, 0))
        pos_in_run = idx - run_starts

        can_pair_left = (pos_in_run[:-1] % 2 == 0) & (parents[:-1] == parents[1:])
        left_idx = np.flatnonzero(can_pair_left)
        if len(left_idx) == 0:
            continue

        right_idx = left_idx + 1
        is_paired = np.zeros((m,), dtype=bool)
        is_paired[left_idx] = True
        is_paired[right_idx] = True
        single_idx = np.flatnonzero(~is_paired)

        w_l = weights[left_idx]
        w_r = weights[right_idx]
        w_sum = w_l + w_r
        a = np.sqrt(w_l / w_sum)
        b = np.sqrt(w_r / w_sum)

        # Next level active nodes are singletons + paired DC nodes, sorted to preserve Morton order
        next_codes = np.concatenate([codes[single_idx], codes[left_idx]])
        next_weights = np.concatenate([weights[single_idx], w_sum])
        next_order = np.argsort(next_codes, kind="mergesort")

        records.append(
            _RahtLevelRecord(
                n_active=m,
                left_idx=left_idx,
                single_idx=single_idx,
                a=a,
                b=b,
                ac_count=len(left_idx),
                dc_start=len(single_idx),
                next_order=next_order,
            )
        )
        codes = next_codes[next_order]
        weights = next_weights[next_order]

    return records


def raht_transform(values: np.ndarray, morton_sorted: np.ndarray, num_bits: int) -> np.ndarray:
    """Apply orthogonal Region Adaptive Hierarchical Transform (RAHT) along Morton octree.

    Args:
        values: (N, C) float array sorted in morton_sorted order.
        morton_sorted: (N,) uint64 sorted Morton codes.
        num_bits: Total Morton bit levels (3 * octree_depth).

    Returns:
        coeffs: (N, C) float32 array containing root DC coefficient(s) followed by AC coefficients,
                strictly energy-preserving: sum(coeffs**2) == sum(values**2).
    """
    vals = np.asarray(values, dtype=np.float64)
    squeeze_1d = vals.ndim == 1
    if squeeze_1d:
        vals = vals[:, None]

    n, c = vals.shape
    if n <= 1:
        return vals.astype(np.float32).reshape(-1) if squeeze_1d else vals.astype(np.float32)

    schedule = _build_raht_schedule(morton_sorted, num_bits)
    cur = vals.copy()
    ac_chunks: list[np.ndarray] = []

    for rec in schedule:
        l_idx = rec.left_idx
        r_idx = l_idx + 1
        a = rec.a[:, None]
        b = rec.b[:, None]

        f_l = cur[l_idx]
        f_r = cur[r_idx]
        dc = a * f_l + b * f_r
        ac = -b * f_l + a * f_r
        ac_chunks.append(ac)

        singles = cur[rec.single_idx]
        combined = np.vstack([singles, dc])
        cur = combined[rec.next_order]

    # Pack [root DC(s), level-top AC ..., level-0 AC] so low-frequency energy sits at the front
    out = np.vstack([cur] + ac_chunks[::-1]).astype(np.float32)
    return out.reshape(-1) if squeeze_1d else out


def iraht_transform(coeffs: np.ndarray, morton_sorted: np.ndarray, num_bits: int) -> np.ndarray:
    """Exact inverse of raht_transform given the identical Morton codes and bit depth."""
    arr = np.asarray(coeffs, dtype=np.float64)
    squeeze_1d = arr.ndim == 1
    if squeeze_1d:
        arr = arr[:, None]

    n, c = arr.shape
    if n <= 1:
        return arr.astype(np.float32).reshape(-1) if squeeze_1d else arr.astype(np.float32)

    schedule = _build_raht_schedule(morton_sorted, num_bits)
    total_ac = sum(rec.ac_count for rec in schedule)
    root_len = n - total_ac

    cur = arr[:root_len].copy()
    offset = root_len
    ac_slices: list[np.ndarray] = []
    # Forward packed ac_chunks[::-1], so forward's last level is first after root
    for rec in reversed(schedule):
        ac_slices.append(arr[offset : offset + rec.ac_count])
        offset += rec.ac_count

    for rec, ac in zip(reversed(schedule), ac_slices):
        inv_order = np.empty_like(rec.next_order)
        inv_order[rec.next_order] = np.arange(len(rec.next_order))
        unshuffled = cur[inv_order]

        singles = unshuffled[: rec.dc_start]
        dc = unshuffled[rec.dc_start :]

        a = rec.a[:, None]
        b = rec.b[:, None]
        f_l = a * dc - b * ac
        f_r = b * dc + a * ac

        rebuilt = np.empty((rec.n_active, c), dtype=np.float64)
        rebuilt[rec.single_idx] = singles
        rebuilt[rec.left_idx] = f_l
        rebuilt[rec.left_idx + 1] = f_r
        cur = rebuilt

    out = cur.astype(np.float32)
    return out.reshape(-1) if squeeze_1d else out
