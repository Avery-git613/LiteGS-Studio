"""Embedded 3-layer prefix-decodable progressive bitstream codec (MSGP v2) for instant 3DGS streaming."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import lzma
from pathlib import Path
import struct
import time
import numpy as np

from litegs.codec.bitstream import (
    CodecConfig,
    _deserialize_blocks,
    _deserialize_shN,
    _pack_morton_deltas,
    _serialize_blocks,
    _serialize_shN,
    _unpack_morton_deltas,
)
from litegs.codec.importance import ImportanceResult
from litegs.codec.quantizer import dequantize_attribute_blocks, dequantize_shN_vq, quantize_attribute_blocks, quantize_shN_vq
from litegs.codec.transforms import (
    canonicalize_quaternions,
    decode_morton_3d,
    euler_zyx_to_quats,
    iraht_transform,
    quantize_xyz_morton,
    quats_to_euler_zyx,
    raht_transform,
)
from litegs.ply_io import GaussianModel


PROG_MAGIC = b"MSGP\x02"


def _encode_chunk_blob(
    sub_model: GaussianModel,
    cfg: CodecConfig,
    sal_sub: np.ndarray | None,
    shN_payload_bytes: bytes = b"",
) -> tuple[bytes, dict]:
    """Encode a disjoint subset of Gaussians into one self-contained LZMA chunk."""
    n = sub_model.num_gaussians
    order, morton_sorted, xyz_min, xyz_span, _ = quantize_xyz_morton(sub_model.means, depth=cfg.octree_depth)
    sh0_s = sub_model.sh0[order].reshape(n, 3)
    scales_s = sub_model.scales[order]
    quats_s = sub_model.quats[order]
    opa_s = sub_model.opacities[order]
    sal_s = sal_sub[order] if sal_sub is not None and len(sal_sub) == n else None

    if cfg.use_euler:
        rot_attr = quats_to_euler_zyx(quats_s, canonicalize=cfg.use_hemisphere_canon)
    else:
        rot_attr = canonicalize_quaternions(quats_s) if cfg.use_hemisphere_canon else quats_s.astype(np.float32)

    num_bits = 3 * cfg.octree_depth
    if cfg.use_raht:
        sh0_t = raht_transform(sh0_s, morton_sorted, num_bits)
        scales_t = raht_transform(scales_s, morton_sorted, num_bits)
        rot_t = raht_transform(rot_attr, morton_sorted, num_bits)
        opa_t = raht_transform(opa_s, morton_sorted, num_bits)[:, None]
    else:
        sh0_t, scales_t, rot_t, opa_t = sh0_s, scales_s, rot_attr, opa_s[:, None]

    sh0_p, _ = quantize_attribute_blocks(sh0_t, cfg.sh0_bits, cfg.block_size, cfg.dc_protect, sal_s, cfg.use_edge_mixed_quant)
    scales_p, _ = quantize_attribute_blocks(scales_t, cfg.scale_bits, cfg.block_size, cfg.dc_protect, sal_s, cfg.use_edge_mixed_quant)
    rot_p, _ = quantize_attribute_blocks(rot_t, cfg.euler_bits, cfg.block_size, cfg.dc_protect, sal_s, cfg.use_edge_mixed_quant)
    opa_p, _ = quantize_attribute_blocks(opa_t, cfg.opacity_bits, cfg.block_size, cfg.dc_protect, sal_s, cfg.use_edge_mixed_quant)

    raw_buf = io.BytesIO()
    parts = [
        _pack_morton_deltas(morton_sorted),
        _serialize_blocks(sh0_p),
        _serialize_blocks(scales_p),
        _serialize_blocks(rot_p),
        _serialize_blocks(opa_p),
        shN_payload_bytes,
    ]
    for pt in parts:
        raw_buf.write(struct.pack("<I", len(pt)))
        raw_buf.write(pt)
    compressed = lzma.compress(raw_buf.getvalue(), preset=6)
    cmeta = {
        "n": int(n),
        "xyz_min": xyz_min.astype(float).tolist(),
        "xyz_span": xyz_span.astype(float).tolist(),
        "order": order.astype(np.int64),
    }
    return compressed, cmeta


def _decode_chunk_blob(blob: bytes, cmeta: dict, depth: int, use_raht: bool, use_euler: bool) -> tuple[GaussianModel, np.ndarray]:
    raw = lzma.decompress(blob)
    bio = io.BytesIO(raw)
    parts = []
    for _ in range(6):
        (sz,) = struct.unpack("<I", bio.read(4))
        parts.append(bio.read(sz))

    n = int(cmeta["n"])
    num_bits = 3 * depth
    xyz_min = np.array(cmeta["xyz_min"], dtype=np.float32)
    xyz_span = np.array(cmeta["xyz_span"], dtype=np.float32)
    morton_sorted = _unpack_morton_deltas(parts[0], n)
    q_coords = decode_morton_3d(morton_sorted).astype(np.float32)
    max_grid = float((1 << depth) - 1)
    means = ((q_coords / max_grid) * xyz_span[None, :] + xyz_min[None, :]).astype(np.float32)

    sh0_q = dequantize_attribute_blocks(_deserialize_blocks(parts[1]))
    scales_q = dequantize_attribute_blocks(_deserialize_blocks(parts[2]))
    rot_q = dequantize_attribute_blocks(_deserialize_blocks(parts[3]))
    opa_q = dequantize_attribute_blocks(_deserialize_blocks(parts[4]), squeeze_1d=True)

    if use_raht:
        sh0_rec = iraht_transform(sh0_q, morton_sorted, num_bits).reshape(n, 1, 3)
        scales_rec = iraht_transform(scales_q, morton_sorted, num_bits).reshape(n, 3)
        rot_rec = iraht_transform(rot_q, morton_sorted, num_bits)
        opa_rec = iraht_transform(opa_q, morton_sorted, num_bits).reshape(n)
    else:
        sh0_rec = sh0_q.reshape(n, 1, 3)
        scales_rec = scales_q.reshape(n, 3)
        rot_rec = rot_q
        opa_rec = opa_q.reshape(n)

    quats_rec = euler_zyx_to_quats(rot_rec) if use_euler else canonicalize_quaternions(rot_rec)
    shN_zero = np.zeros((n, 15, 3), dtype=np.float32)
    mdl = GaussianModel(
        means=means,
        scales=scales_rec.astype(np.float32),
        quats=quats_rec.astype(np.float32),
        opacities=opa_rec.astype(np.float32),
        sh0=sh0_rec.astype(np.float32),
        shN=shN_zero,
    )
    return mdl, parts[5]


def encode_progressive_to_file(
    model: GaussianModel,
    config: CodecConfig,
    out_path: str | Path,
    importance: ImportanceResult | None = None,
    roi_mask_kept: np.ndarray | None = None,
    layer_fracs: tuple[float, float, float] = (0.15, 0.50, 1.00),
    device: str = "cuda",
) -> dict:
    """Encode a GaussianModel into a 3-layer prefix-decodable progressive .msgp file."""
    t0 = time.perf_counter()
    n = model.num_gaussians
    if n < 12:
        raise ValueError(f"Need at least 12 Gaussians for progressive encoding, got {n}")

    if importance is not None and len(importance.score_ours) == n:
        prio = importance.score_ours.astype(np.float64).copy()
        sal = importance.eta_salience.astype(np.float32).copy()
    else:
        opa = 1.0 / (1.0 + np.exp(-np.clip(model.opacities, -12.0, 12.0)))
        vol = np.prod(np.exp(np.clip(model.scales, -12.0, 4.0)), axis=1)
        prio = (opa * np.cbrt(vol)).astype(np.float64)
        sal = np.full((n,), 0.5, dtype=np.float32)

    if roi_mask_kept is not None and len(roi_mask_kept) == n and np.any(roi_mask_kept):
        roi_b = np.asarray(roi_mask_kept, dtype=bool)
        prio[roi_b] += float(np.max(prio)) * 100.0 + 1.0
        sal[roi_b] = 2.0

    desc_order = np.argsort(-prio, kind="mergesort")
    n0 = max(min(int(round(n * layer_fracs[0])), n - 2), 4)
    n01 = max(min(int(round(n * layer_fracs[1])), n - 1), n0 + 1)
    idx_chunks = [desc_order[:n0], desc_order[n0:n01], desc_order[n01:]]

    # Layer configs: L0 lighter bits for instant TTFF (~0.10-0.18 MB), L1 standard, L2 carries global shN VQ
    cfg_l0 = CodecConfig(**asdict(config))
    cfg_l0.sh0_bits = max(6, config.sh0_bits - 1)
    cfg_l0.scale_bits = max(5, config.scale_bits - 1)
    cfg_l0.euler_bits = max(5, config.euler_bits - 1)
    cfg_l0.opacity_bits = max(5, config.opacity_bits - 1)

    chunks_bytes: list[bytes] = []
    chunks_meta: list[dict] = []
    ordered_cat: list[np.ndarray] = []

    for l_idx, (idx_sub, c_cfg) in enumerate(zip(idx_chunks, [cfg_l0, config, config])):
        sub_m = model.subset(idx_sub)
        sal_sub = sal[idx_sub]
        shN_bytes = b""
        if l_idx < 2:
            c_blob, c_meta = _encode_chunk_blob(sub_m, c_cfg, sal_sub, shN_payload_bytes=b"")
            ordered_cat.append(idx_sub[c_meta.pop("order")])
        else:
            # First encode L2 geometry to get its Morton order, then encode global shN aligned with exact decoded concat order!
            c_blob_tmp, c_meta_tmp = _encode_chunk_blob(sub_m, c_cfg, sal_sub, shN_payload_bytes=b"")
            l2_ord = idx_sub[c_meta_tmp["order"]]
            ordered_cat.append(l2_ord)
            full_cat_idx = np.concatenate(ordered_cat)
            if config.use_shN_vq and config.shN_codebook_k > 0 and config.shN_keep_ratio > 0:
                shN_p, _ = quantize_shN_vq(
                    model.shN[full_cat_idx],
                    prio[full_cat_idx].astype(np.float32),
                    keep_ratio=config.shN_keep_ratio,
                    codebook_k=config.shN_codebook_k,
                    seed=config.seed,
                    device=device,
                )
            else:
                shN_p, _ = quantize_shN_vq(model.shN[full_cat_idx], prio[full_cat_idx].astype(np.float32), keep_ratio=0.0, codebook_k=0)
            shN_bytes = _serialize_shN(shN_p)
            c_blob, c_meta = _encode_chunk_blob(sub_m, c_cfg, sal_sub, shN_payload_bytes=shN_bytes)
            c_meta.pop("order")
        chunks_bytes.append(c_blob)
        chunks_meta.append(c_meta)

    header_stub = {
        "version": 2,
        "n": int(n),
        "octree_depth": int(config.octree_depth),
        "use_euler": bool(config.use_euler),
        "use_raht": bool(config.use_raht),
        "layer_counts": [int(n0), int(n01), int(n)],
        "layer_byte_ends": [0, 0, 0],
        "chunks_meta": chunks_meta,
        "config": asdict(config),
    }
    # Compute fixed-length header JSON by patching padded 10-digit offsets? Simply build twice so offsets are exact!
    body = b"".join(chunks_bytes)
    dummy_len = len(json.dumps(header_stub, separators=(",", ":")).encode("utf-8"))
    for _ in range(3):
        prefix_sz = len(PROG_MAGIC) + 4 + dummy_len
        e0 = prefix_sz + len(chunks_bytes[0])
        e1 = e0 + len(chunks_bytes[1])
        e2 = e1 + len(chunks_bytes[2])
        header_stub["layer_byte_ends"] = [int(e0), int(e1), int(e2)]
        hdr_bytes = json.dumps(header_stub, separators=(",", ":")).encode("utf-8")
        if len(hdr_bytes) == dummy_len:
            break
        dummy_len = len(hdr_bytes)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(PROG_MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(body)

    total_bytes = int(out_p.stat().st_size)
    layer_bytes = [len(c) for c in chunks_bytes]
    ends = header_stub["layer_byte_ends"]
    return {
        "file_path": str(out_p),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "layer_bytes": layer_bytes,
        "cumulative_bytes": ends,
        "cumulative_mb": [round(e / (1024.0 * 1024.0), 4) for e in ends],
        "layer_counts": header_stub["layer_counts"],
        "encode_time_s": round(time.perf_counter() - t0, 3),
    }


def decode_progressive_bytes(raw_prefix: bytes, max_layer: int | None = None) -> tuple[GaussianModel, dict]:
    """Decode as many complete progressive layers (L0, L1, L2) as exist inside raw_prefix bytes."""
    t0 = time.perf_counter()
    if len(raw_prefix) < len(PROG_MAGIC) + 4 or raw_prefix[: len(PROG_MAGIC)] != PROG_MAGIC:
        raise ValueError("Invalid or incomplete MSGP progressive header.")
    (hdr_len,) = struct.unpack("<I", raw_prefix[len(PROG_MAGIC) : len(PROG_MAGIC) + 4])
    hdr_end = len(PROG_MAGIC) + 4 + hdr_len
    if len(raw_prefix) < hdr_end:
        raise ValueError("Truncated progressive header.")
    hdr = json.loads(raw_prefix[len(PROG_MAGIC) + 4 : hdr_end].decode("utf-8"))

    ends = hdr["layer_byte_ends"]
    avail = len(raw_prefix)
    max_avail = -1
    for li, end_pos in enumerate(ends):
        if avail >= end_pos:
            max_avail = li
    if max_avail < 0:
        raise ValueError(f"Prefix ({avail} B) does not contain complete base layer L0 ({ends[0]} B).")
    target_l = min(max_avail, 2 if max_layer is None else int(max_layer))

    depth = int(hdr["octree_depth"])
    use_raht = bool(hdr["use_raht"])
    use_euler = bool(hdr["use_euler"])
    chunks_meta = hdr["chunks_meta"]

    models: list[GaussianModel] = []
    shN_tail = b""
    start_pos = hdr_end
    for li in range(target_l + 1):
        end_pos = int(ends[li])
        mdl_l, shN_part = _decode_chunk_blob(raw_prefix[start_pos:end_pos], chunks_meta[li], depth, use_raht, use_euler)
        models.append(mdl_l)
        if shN_part:
            shN_tail = shN_part
        start_pos = end_pos

    if len(models) == 1:
        full_m = models[0]
    else:
        full_m = GaussianModel(
            means=np.concatenate([m.means for m in models], axis=0),
            scales=np.concatenate([m.scales for m in models], axis=0),
            quats=np.concatenate([m.quats for m in models], axis=0),
            opacities=np.concatenate([m.opacities for m in models], axis=0),
            sh0=np.concatenate([m.sh0 for m in models], axis=0),
            shN=np.concatenate([m.shN for m in models], axis=0),
        )

    if target_l == 2 and shN_tail:
        shN_rec = dequantize_shN_vq(_deserialize_shN(shN_tail))
        if shN_rec.shape[0] == full_m.num_gaussians:
            full_m.shN = shN_rec.astype(np.float32)

    dt_s = time.perf_counter() - t0
    meta = {
        "version": 2,
        "decoded_layer": int(target_l),
        "available_bytes": int(avail),
        "used_bytes": int(ends[target_l]),
        "num_gaussians": full_m.num_gaussians,
        "layer_byte_ends": ends,
        "layer_counts": hdr["layer_counts"],
        "decode_time_s": round(dt_s, 4),
        "decode_time_ms": round(dt_s * 1000.0, 2),
    }
    return full_m, meta


def decode_progressive_file(in_path: str | Path, max_layer: int = 2) -> tuple[GaussianModel, dict]:
    """Read a .msgp progressive file from disk and decode up to layer max_layer (0, 1, or 2)."""
    p = Path(in_path)
    raw = p.read_bytes()
    return decode_progressive_bytes(raw, max_layer=max_layer)
