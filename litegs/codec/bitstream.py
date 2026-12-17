"""Real binary .mesongs bitstream encoder, independent disk decoder, and high-level compress API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json
import lzma
from pathlib import Path
import struct
import time
import numpy as np
import torch

from litegs.codec.finetune import fast_post_finetune
from litegs.codec.importance import ImportanceResult, compute_importance_scores
from litegs.codec.quantizer import (
    QuantizedBlocksPayload,
    ShNVectorQuantPayload,
    dequantize_attribute_blocks,
    dequantize_shN_vq,
    quantize_attribute_blocks,
    quantize_shN_vq,
)
from litegs.codec.size_planner import plan_compression_for_budget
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


MAGIC = b"MSGS\x01"


@dataclass
class CodecConfig:
    """Configuration controlling pruning, transforms, quantization, and optional fine-tuning."""

    mode_name: str = "ours_full"
    prune_keep_ratio: float = 0.35
    octree_depth: int = 12
    sh0_bits: int = 7
    scale_bits: int = 6
    euler_bits: int = 6
    opacity_bits: int = 6
    shN_keep_ratio: float = 0.35
    shN_codebook_k: int = 512
    use_importance_prune: bool = True
    use_edge_protection: bool = True
    use_euler: bool = True
    use_hemisphere_canon: bool = True
    use_raht: bool = True
    use_edge_mixed_quant: bool = True
    use_shN_vq: bool = True
    finetune_steps: int = 0
    block_size: int = 128
    dc_protect: int = 128
    seed: int = 42


def _serialize_blocks(p: QuantizedBlocksPayload) -> bytes:
    buf = io.BytesIO()
    buf.write(
        struct.pack(
            "<IIII??BBBIII",
            p.n,
            p.c,
            p.block_size,
            p.dc_protect,
            p.base_bits > 0,
            p.edge_mixed,
            p.tier_bits[0],
            p.tier_bits[1],
            p.tier_bits[2],
            p.tier_counts[0],
            p.tier_counts[1],
            p.tier_counts[2],
        )
    )
    chunks = [
        p.dc_head_f16,
        p.tiers_packed,
        p.mins_f16,
        p.scales_f16,
        p.tier_payloads[0],
        p.tier_payloads[1],
        p.tier_payloads[2],
    ]
    for ch in chunks:
        buf.write(struct.pack("<I", len(ch)))
        buf.write(ch)
    return buf.getvalue()


def _deserialize_blocks(data: bytes) -> QuantizedBlocksPayload:
    buf = io.BytesIO(data)
    header_sz = struct.calcsize("<IIII??BBBIII")
    (
        n,
        c,
        block_size,
        dc_protect,
        _flag,
        edge_mixed,
        tb0,
        tb1,
        tb2,
        tc0,
        tc1,
        tc2,
    ) = struct.unpack("<IIII??BBBIII", buf.read(header_sz))
    chunks = []
    for _ in range(7):
        (sz,) = struct.unpack("<I", buf.read(4))
        chunks.append(buf.read(sz))
    return QuantizedBlocksPayload(
        n=n,
        c=c,
        block_size=block_size,
        dc_protect=dc_protect,
        base_bits=tb1,
        edge_mixed=edge_mixed,
        dc_head_f16=chunks[0],
        tiers_packed=chunks[1],
        tier_bits=(tb0, tb1, tb2),
        mins_f16=chunks[2],
        scales_f16=chunks[3],
        tier_payloads=(chunks[4], chunks[5], chunks[6]),
        tier_counts=(tc0, tc1, tc2),
    )


def _serialize_shN(p: ShNVectorQuantPayload) -> bytes:
    buf = io.BytesIO()
    buf.write(struct.pack("<IfII", p.n, p.keep_ratio, p.codebook_k, p.index_bits))
    for ch in [p.mask_packed, p.codebook_f16, p.indices_packed]:
        buf.write(struct.pack("<I", len(ch)))
        buf.write(ch)
    return buf.getvalue()


def _deserialize_shN(data: bytes) -> ShNVectorQuantPayload:
    buf = io.BytesIO(data)
    hsz = struct.calcsize("<IfII")
    n, keep_ratio, codebook_k, index_bits = struct.unpack("<IfII", buf.read(hsz))
    chunks = []
    for _ in range(3):
        (sz,) = struct.unpack("<I", buf.read(4))
        chunks.append(buf.read(sz))
    return ShNVectorQuantPayload(
        n=n,
        keep_ratio=keep_ratio,
        codebook_k=codebook_k,
        index_bits=index_bits,
        mask_packed=chunks[0],
        codebook_f16=chunks[1],
        indices_packed=chunks[2],
    )


def _pack_morton_deltas(morton_sorted: np.ndarray) -> bytes:
    """Delta-encode sorted uint64 Morton codes into compact variable-length uleb128 bytes."""
    if len(morton_sorted) == 0:
        return b""
    first = int(morton_sorted[0])
    deltas = np.diff(morton_sorted)
    out = bytearray(struct.pack("<Q", first))
    for d in deltas.tolist():
        val = int(d)
        while val >= 0x80:
            out.append((val & 0x7F) | 0x80)
            val >>= 7
        out.append(val)
    return bytes(out)


def _unpack_morton_deltas(data: bytes, n: int) -> np.ndarray:
    """Decode uleb128 delta stream back to sorted uint64 Morton codes."""
    if n == 0:
        return np.zeros((0,), dtype=np.uint64)
    (first,) = struct.unpack("<Q", data[:8])
    out = np.empty((n,), dtype=np.uint64)
    out[0] = np.uint64(first)
    pos = 8
    cur = first
    idx = 1
    while idx < n:
        shift = 0
        val = 0
        while True:
            b = data[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
        cur += val
        out[idx] = np.uint64(cur)
        idx += 1
    return out


def encode_to_file(
    model: GaussianModel,
    config: CodecConfig,
    out_path: str | Path,
    importance: ImportanceResult | None = None,
    device: str = "cuda",
) -> dict:
    """Encode a (already pruned or full) GaussianModel into a standalone .mesongs binary file."""
    t0 = time.perf_counter()
    n = model.num_gaussians

    # 1. Octree Morton quantization & spatial reordering
    order, morton_sorted, xyz_min, xyz_span, _ = quantize_xyz_morton(model.means, depth=config.octree_depth)
    sh0_s = model.sh0[order].reshape(n, 3)
    scales_s = model.scales[order]
    quats_s = model.quats[order]
    opa_s = model.opacities[order]
    shN_s = model.shN[order]
    sal_s = importance.eta_salience[order] if (importance is not None and len(importance.eta_salience) == n) else None

    if importance is not None and len(importance.score_ours) == n:
        imp_s = importance.score_ours[order] if config.use_edge_protection else importance.score_vanilla[order]
    else:
        imp_s = np.ones((n,), dtype=np.float32)

    # 2. Rotation attribute transform (Hemisphere Canonicalization + Euler angles)
    if config.use_euler:
        rot_attr = quats_to_euler_zyx(quats_s, canonicalize=config.use_hemisphere_canon)
    else:
        rot_attr = canonicalize_quaternions(quats_s) if config.use_hemisphere_canon else quats_s.astype(np.float32)

    # 3. Orthogonal RAHT along Morton hierarchy
    num_bits = 3 * config.octree_depth
    if config.use_raht:
        sh0_t = raht_transform(sh0_s, morton_sorted, num_bits)
        scales_t = raht_transform(scales_s, morton_sorted, num_bits)
        rot_t = raht_transform(rot_attr, morton_sorted, num_bits)
        opa_t = raht_transform(opa_s, morton_sorted, num_bits)[:, None]
    else:
        sh0_t = sh0_s
        scales_t = scales_s
        rot_t = rot_attr
        opa_t = opa_s[:, None]

    # 4. Block / Edge-mixed scalar quantization + real bit-packing
    sh0_p, _ = quantize_attribute_blocks(
        sh0_t, config.sh0_bits, config.block_size, config.dc_protect, sal_s, config.use_edge_mixed_quant
    )
    scales_p, _ = quantize_attribute_blocks(
        scales_t, config.scale_bits, config.block_size, config.dc_protect, sal_s, config.use_edge_mixed_quant
    )
    rot_p, _ = quantize_attribute_blocks(
        rot_t, config.euler_bits, config.block_size, config.dc_protect, sal_s, config.use_edge_mixed_quant
    )
    opa_p, _ = quantize_attribute_blocks(
        opa_t, config.opacity_bits, config.block_size, config.dc_protect, sal_s, config.use_edge_mixed_quant
    )

    # 5. High-order SH Vector Quantization
    if config.use_shN_vq and config.shN_codebook_k > 0 and config.shN_keep_ratio > 0:
        shN_p, _ = quantize_shN_vq(
            shN_s,
            imp_s,
            keep_ratio=config.shN_keep_ratio,
            codebook_k=config.shN_codebook_k,
            seed=config.seed,
            device=device,
        )
    else:
        shN_p, _ = quantize_shN_vq(shN_s, imp_s, keep_ratio=0.0, codebook_k=0)

    # 6. Serialize each channel and compress via LZMA
    xyz_raw = _pack_morton_deltas(morton_sorted)
    channels_raw = {
        "xyz": xyz_raw,
        "sh0": _serialize_blocks(sh0_p),
        "scales": _serialize_blocks(scales_p),
        "rot": _serialize_blocks(rot_p),
        "opacity": _serialize_blocks(opa_p),
        "shN": _serialize_shN(shN_p),
    }
    channels_lzma = {k: lzma.compress(v, preset=6) for k, v in channels_raw.items()}

    meta = {
        "version": 1,
        "n": int(n),
        "octree_depth": int(config.octree_depth),
        "use_euler": bool(config.use_euler),
        "use_raht": bool(config.use_raht),
        "xyz_min": xyz_min.astype(float).tolist(),
        "xyz_span": xyz_span.astype(float).tolist(),
        "config": asdict(config),
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        for name in ["xyz", "sh0", "scales", "rot", "opacity", "shN"]:
            blob = channels_lzma[name]
            f.write(struct.pack("<I", len(blob)))
            f.write(blob)

    total_bytes = int(out_p.stat().st_size)
    channel_bytes = {k: len(v) for k, v in channels_lzma.items()}
    channel_bytes["header_meta"] = len(MAGIC) + 4 + len(meta_bytes) + 6 * 4
    return {
        "file_path": str(out_p),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "encode_time_s": round(time.perf_counter() - t0, 3),
        "channel_bytes": channel_bytes,
    }


def decode_from_file(in_path: str | Path) -> tuple[GaussianModel, dict]:
    """Decode an independent .mesongs (v1) or progressive .msgp (v2) binary file from disk."""
    p = Path(in_path)
    with p.open("rb") as f:
        head = f.read(5)
    if head == b"MSGP\x02":
        from litegs.codec.progressive import decode_progressive_file

        return decode_progressive_file(p, max_layer=2)

    t0 = time.perf_counter()
    with p.open("rb") as f:
        magic = f.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError(f"Invalid .mesongs magic header in {p}")
        (meta_len,) = struct.unpack("<I", f.read(4))
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        blobs = {}
        for name in ["xyz", "sh0", "scales", "rot", "opacity", "shN"]:
            (blen,) = struct.unpack("<I", f.read(4))
            blobs[name] = lzma.decompress(f.read(blen))

    n = int(meta["n"])
    depth = int(meta["octree_depth"])
    num_bits = 3 * depth
    xyz_min = np.array(meta["xyz_min"], dtype=np.float32)
    xyz_span = np.array(meta["xyz_span"], dtype=np.float32)

    morton_sorted = _unpack_morton_deltas(blobs["xyz"], n)
    q_coords = decode_morton_3d(morton_sorted).astype(np.float32)
    max_grid = float((1 << depth) - 1)
    means = ((q_coords / max_grid) * xyz_span[None, :] + xyz_min[None, :]).astype(np.float32)

    sh0_q = dequantize_attribute_blocks(_deserialize_blocks(blobs["sh0"]))
    scales_q = dequantize_attribute_blocks(_deserialize_blocks(blobs["scales"]))
    rot_q = dequantize_attribute_blocks(_deserialize_blocks(blobs["rot"]))
    opa_q = dequantize_attribute_blocks(_deserialize_blocks(blobs["opacity"]), squeeze_1d=True)

    if meta["use_raht"]:
        sh0_rec = iraht_transform(sh0_q, morton_sorted, num_bits).reshape(n, 1, 3)
        scales_rec = iraht_transform(scales_q, morton_sorted, num_bits).reshape(n, 3)
        rot_rec = iraht_transform(rot_q, morton_sorted, num_bits)
        opa_rec = iraht_transform(opa_q, morton_sorted, num_bits).reshape(n)
    else:
        sh0_rec = sh0_q.reshape(n, 1, 3)
        scales_rec = scales_q.reshape(n, 3)
        rot_rec = rot_q
        opa_rec = opa_q.reshape(n)

    if meta["use_euler"]:
        quats_rec = euler_zyx_to_quats(rot_rec)
    else:
        quats_rec = canonicalize_quaternions(rot_rec)

    shN_rec = dequantize_shN_vq(_deserialize_shN(blobs["shN"]))

    model = GaussianModel(
        means=means,
        scales=scales_rec.astype(np.float32),
        quats=quats_rec.astype(np.float32),
        opacities=opa_rec.astype(np.float32),
        sh0=sh0_rec.astype(np.float32),
        shN=shN_rec.astype(np.float32),
    )
    meta["decode_time_s"] = round(time.perf_counter() - t0, 3)
    return model, meta


def compress_model(
    model: GaussianModel,
    out_path: str | Path,
    config: CodecConfig | None = None,
    target_mb: float | None = None,
    train_views: list[dict] | None = None,
    K: torch.Tensor | None = None,
    width: int | None = None,
    height: int | None = None,
    importance: ImportanceResult | None = None,
    roi_mask: np.ndarray | None = None,
    device: str = "cuda",
) -> dict:
    """End-to-end compression pipeline: importance pruning, ROI lock, ILP planning, encoding, finetune, verification."""
    cfg = CodecConfig() if config is None else CodecConfig(**asdict(config))
    n_orig = model.num_gaussians

    if importance is None:
        importance = compute_importance_scores(
            model, views=train_views, K=K, width=width, height=height, device=device
        )

    has_roi = bool(roi_mask is not None and len(roi_mask) == n_orig and np.any(roi_mask))
    roi_bool = np.asarray(roi_mask, dtype=bool) if has_roi else np.zeros((n_orig,), dtype=bool)

    plan_dict = None
    if target_mb is not None:
        scores_for_plan = importance.score_ours if cfg.use_edge_protection else importance.score_vanilla
        plan = plan_compression_for_budget(n_orig, target_mb=target_mb, importance_scores=scores_for_plan)
        cfg.prune_keep_ratio = plan.prune_keep_ratio
        cfg.octree_depth = plan.octree_depth
        cfg.sh0_bits = plan.sh0_bits
        cfg.scale_bits = plan.scale_bits
        cfg.euler_bits = plan.euler_bits
        cfg.opacity_bits = plan.opacity_bits
        cfg.shN_keep_ratio = plan.shN_keep_ratio
        cfg.shN_codebook_k = plan.shN_codebook_k
        plan_dict = asdict(plan)

    # 1. Select kept Gaussians (forcing ROI-locked Gaussians to stay whenever budget permits)
    k_keep = max(min(int(round(n_orig * cfg.prune_keep_ratio)), n_orig), 10)
    if k_keep == n_orig:
        keep_idx = np.arange(n_orig, dtype=np.int64)
    elif has_roi:
        scores = (importance.score_ours if cfg.use_edge_protection else importance.score_vanilla).copy()
        roi_idx = np.where(roi_bool)[0]
        if len(roi_idx) >= k_keep:
            sub_s = scores[roi_idx]
            pick = np.argpartition(sub_s, len(roi_idx) - k_keep)[len(roi_idx) - k_keep :]
            keep_idx = np.sort(roi_idx[pick]).astype(np.int64)
        else:
            rem_k = k_keep - len(roi_idx)
            non_roi_idx = np.where(~roi_bool)[0]
            if rem_k > 0 and len(non_roi_idx) > 0:
                sub_s = scores[non_roi_idx]
                rem_eff = min(rem_k, len(non_roi_idx))
                pick = np.argpartition(sub_s, len(non_roi_idx) - rem_eff)[len(non_roi_idx) - rem_eff :]
                keep_idx = np.sort(np.concatenate([roi_idx, non_roi_idx[pick]])).astype(np.int64)
            else:
                keep_idx = np.sort(roi_idx).astype(np.int64)
    elif cfg.use_importance_prune:
        scores = importance.score_ours if cfg.use_edge_protection else importance.score_vanilla
        keep_idx = np.argpartition(scores, n_orig - k_keep)[n_orig - k_keep :]
        keep_idx.sort()
    else:
        # Naive baseline: uniform random pruning
        rng = np.random.default_rng(cfg.seed)
        keep_idx = np.sort(rng.choice(n_orig, size=k_keep, replace=False))

    pruned_model = model.subset(keep_idx)
    roi_in_kept = roi_bool[keep_idx].copy()
    eta_kept = importance.eta_salience[keep_idx].copy()
    s_van_kept = importance.score_vanilla[keep_idx].copy()
    s_ours_kept = importance.score_ours[keep_idx].copy()
    if has_roi and np.any(roi_in_kept):
        eta_kept[roi_in_kept] = 2.0
        s_max = float(np.max(s_ours_kept)) if len(s_ours_kept) > 0 else 1.0
        s_ours_kept[roi_in_kept] = s_max * 100.0 + 1.0

    pruned_imp = ImportanceResult(
        w_view=importance.w_view[keep_idx],
        w_edge=importance.w_edge[keep_idx],
        curvature=importance.curvature[keep_idx],
        vol_norm=importance.vol_norm[keep_idx],
        eta_salience=eta_kept,
        score_vanilla=s_van_kept,
        score_ours=s_ours_kept,
    )

    # 2. Encode to disk; if target_mb was given and overshoot > 2%, tighten cleanly in RD order
    enc_info = encode_to_file(pruned_model, cfg, out_path, importance=pruned_imp, device=device)
    if target_mb is not None:
        budget_bytes = target_mb * 1024.0 * 1024.0
        for _ in range(8):
            if enc_info["total_bytes"] <= budget_bytes * 1.02:
                break
            if cfg.octree_depth > 12:
                cfg.octree_depth = 12
            elif cfg.sh0_bits > 7 or cfg.scale_bits > 6 or cfg.euler_bits > 6 or cfg.opacity_bits > 6:
                cfg.sh0_bits = max(7, cfg.sh0_bits - 1)
                cfg.scale_bits = max(6, cfg.scale_bits - 1)
                cfg.euler_bits = max(6, cfg.euler_bits - 1)
                cfg.opacity_bits = max(6, cfg.opacity_bits - 1)
            elif cfg.shN_keep_ratio > 0.25:
                cfg.shN_keep_ratio = 0.25
                cfg.shN_codebook_k = min(cfg.shN_codebook_k, 512)
            elif budget_bytes < 0.35 * 1024.0 * 1024.0 and cfg.shN_keep_ratio > 0.0:
                cfg.shN_keep_ratio = 0.0
                cfg.shN_codebook_k = 0
            elif budget_bytes < 0.35 * 1024.0 * 1024.0 and (cfg.sh0_bits > 5 or cfg.scale_bits > 5):
                cfg.sh0_bits = max(5, cfg.sh0_bits - 1)
                cfg.scale_bits = max(5, cfg.scale_bits - 1)
                cfg.euler_bits = max(5, cfg.euler_bits - 1)
                cfg.opacity_bits = max(5, cfg.opacity_bits - 1)
            else:
                ratio_adj = (budget_bytes / enc_info["total_bytes"]) * 0.95
                k_sub = min(pruned_model.num_gaussians, max(int(pruned_model.num_gaussians * ratio_adj), 100))
                scores_sub = pruned_imp.score_ours if cfg.use_edge_protection else pruned_imp.score_vanilla
                if has_roi and np.any(roi_in_kept):
                    scores_sub = scores_sub.copy()
                    scores_sub[roi_in_kept] = float(np.max(scores_sub)) * 100.0 + 1.0
                sub_idx = np.sort(
                    np.argpartition(scores_sub, pruned_model.num_gaussians - k_sub)[pruned_model.num_gaussians - k_sub :]
                )
                keep_idx = keep_idx[sub_idx]
                pruned_model = pruned_model.subset(sub_idx)
                roi_in_kept = roi_in_kept[sub_idx]
                pruned_imp = ImportanceResult(
                    w_view=pruned_imp.w_view[sub_idx],
                    w_edge=pruned_imp.w_edge[sub_idx],
                    curvature=pruned_imp.curvature[sub_idx],
                    vol_norm=pruned_imp.vol_norm[sub_idx],
                    eta_salience=pruned_imp.eta_salience[sub_idx],
                    score_vanilla=pruned_imp.score_vanilla[sub_idx],
                    score_ours=pruned_imp.score_ours[sub_idx],
                )
            enc_info = encode_to_file(pruned_model, cfg, out_path, importance=pruned_imp, device=device)

    decoded_model, dec_meta = decode_from_file(out_path)

    # 3. Quantization-aware fast post-finetuning over frozen quantized geometry & VQ shN
    ft_time = 0.0
    ft_model = None
    if cfg.finetune_steps > 0 and train_views is not None and K is not None and width is not None and height is not None:
        ft_model, ft_time = fast_post_finetune(
            decoded_model,
            train_views,
            K,
            width,
            height,
            num_steps=cfg.finetune_steps,
            freeze_geom_shN=True,
            seed=cfg.seed,
            device=device,
        )
        # Re-align importance to Morton-sorted decoded_model order and re-encode updated sh0 + opacities
        order_m, _, _, _, _ = quantize_xyz_morton(pruned_model.means, depth=cfg.octree_depth)
        keep_idx = keep_idx[order_m]
        roi_in_kept = roi_in_kept[order_m]
        sorted_imp = ImportanceResult(**{k: v[order_m] for k, v in vars(pruned_imp).items()})
        pruned_imp = sorted_imp
        enc_info = encode_to_file(ft_model, cfg, out_path, importance=sorted_imp, device=device)
        decoded_model, dec_meta = decode_from_file(out_path)
    # Decoding returns Morton order. Align *all* per-point metadata with that order,
    # including when there was no fine-tuning or a second encode changed ties.
    source = ft_model if ft_model is not None else pruned_model
    order_final = quantize_xyz_morton(source.means, depth=cfg.octree_depth)[0]
    keep_idx = keep_idx[order_final]
    roi_in_kept = roi_in_kept[order_final]
    pruned_imp = ImportanceResult(**{k: v[order_final] for k, v in vars(pruned_imp).items()})
    return {
        "orig_gaussians": n_orig,
        "kept_gaussians": pruned_model.num_gaussians,
        "keep_ratio_actual": round(pruned_model.num_gaussians / max(n_orig, 1), 4),
        "roi_kept_gaussians": int(roi_in_kept.sum()),
        "finetune_time_s": ft_time,
        "plan": plan_dict,
        "config": asdict(cfg),
        "encode": enc_info,
        "decode_time_s": dec_meta["decode_time_s"],
        "decoded_model": decoded_model,
        "keep_mask_orig_indices": keep_idx,
        "roi_mask_kept": roi_in_kept,
        "pruned_importance": pruned_imp,
    }
