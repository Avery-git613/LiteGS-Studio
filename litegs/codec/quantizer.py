"""Bit-packing, block/edge-mixed-precision scalar quantization, and GPU SH vector quantization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


def pack_nbits(values: np.ndarray, nbits: int) -> bytes:
    """Pack unsigned integers in [0, 2^nbits - 1] tightly into bytes using little-endian bit order."""
    if not (1 <= nbits <= 16):
        raise ValueError(f"nbits must be in [1, 16], got {nbits}")
    arr = np.asarray(values, dtype=np.uint16).reshape(-1)
    if arr.size == 0:
        return b""
    bit_shifts = np.arange(nbits, dtype=np.uint16)[None, :]
    bits = ((arr[:, None] >> bit_shifts) & np.uint16(1)).astype(np.uint8).reshape(-1)
    return np.packbits(bits, bitorder="little").tobytes()


def unpack_nbits(buf: bytes, nbits: int, count: int) -> np.ndarray:
    """Unpack `count` unsigned integers of `nbits` bits each from packed bytes."""
    if not (1 <= nbits <= 16):
        raise ValueError(f"nbits must be in [1, 16], got {nbits}")
    if count == 0:
        return np.zeros((0,), dtype=np.uint16)
    raw = np.frombuffer(buf, dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")[: count * nbits].reshape(count, nbits)
    weights = (np.uint16(1) << np.arange(nbits, dtype=np.uint16))[None, :]
    return (bits.astype(np.uint16) * weights).sum(axis=1, dtype=np.uint16)


@dataclass
class QuantizedBlocksPayload:
    n: int
    c: int
    block_size: int
    dc_protect: int
    base_bits: int
    edge_mixed: bool
    dc_head_f16: bytes
    tiers_packed: bytes
    tier_bits: tuple[int, int, int]
    mins_f16: bytes
    scales_f16: bytes
    tier_payloads: tuple[bytes, bytes, bytes]
    tier_counts: tuple[int, int, int]


def quantize_attribute_blocks(
    arr: np.ndarray,
    base_bits: int,
    block_size: int = 128,
    dc_protect: int = 128,
    salience: np.ndarray | None = None,
    edge_mixed: bool = False,
) -> tuple[QuantizedBlocksPayload, np.ndarray]:
    """Quantize a (N, C) float array (e.g. RAHT coefficients) with block scaling and optional edge boost.

    Returns (payload, dequantized_reconstruction).
    """
    vals = np.asarray(arr, dtype=np.float32)
    squeeze_1d = vals.ndim == 1
    if squeeze_1d:
        vals = vals[:, None]
    n, c = vals.shape
    dc_n = min(dc_protect, n)

    dc_head = vals[:dc_n].astype(np.float16)
    dc_recon = dc_head.astype(np.float32)

    tail = vals[dc_n:]
    m = len(tail)
    if m == 0:
        payload = QuantizedBlocksPayload(
            n=n,
            c=c,
            block_size=block_size,
            dc_protect=dc_n,
            base_bits=base_bits,
            edge_mixed=False,
            dc_head_f16=dc_head.tobytes(),
            tiers_packed=b"",
            tier_bits=(base_bits, base_bits, base_bits),
            mins_f16=b"",
            scales_f16=b"",
            tier_payloads=(b"", b"", b""),
            tier_counts=(0, 0, 0),
        )
        return payload, dc_recon.reshape(-1) if squeeze_1d else dc_recon

    num_blocks = (m + block_size - 1) // block_size
    has_super_roi = bool(edge_mixed and salience is not None and np.any(salience[dc_n:] > 1.05))
    b_low = base_bits
    b_mid = base_bits
    b_high = min(base_bits + (4 if has_super_roi else 2), 12)
    tier_bits = (b_low, b_mid, b_high)

    if edge_mixed and salience is not None and num_blocks >= 4:
        sal_tail = salience[dc_n:]
        blk_sal = np.array(
            [float(sal_tail[b * block_size : (b + 1) * block_size].mean()) for b in range(num_blocks)],
            dtype=np.float32,
        )
        blk_max = np.array(
            [float(sal_tail[b * block_size : (b + 1) * block_size].max()) for b in range(num_blocks)],
            dtype=np.float32,
        )
        q_low = float(np.quantile(blk_sal, 0.40))
        q_high = float(np.quantile(blk_sal, 0.80))
        tiers = np.ones((num_blocks,), dtype=np.uint8)
        tiers[blk_sal <= q_low] = 0
        tiers[blk_sal >= q_high] = 2
        if has_super_roi:
            tiers[blk_max > 1.05] = 2
    else:
        tiers = np.ones((num_blocks,), dtype=np.uint8)

    mins = np.empty((num_blocks, c), dtype=np.float16)
    scales = np.empty((num_blocks, c), dtype=np.float16)
    recon_tail = np.empty_like(tail, dtype=np.float32)
    tier_ints: list[list[np.ndarray]] = [[], [], []]

    for b in range(num_blocks):
        s = b * block_size
        e = min((b + 1) * block_size, m)
        blk = tail[s:e]
        t_id = int(tiers[b])
        nb = tier_bits[t_id]
        levels = float((1 << nb) - 1)

        b_min = blk.min(axis=0).astype(np.float16)
        b_max = blk.max(axis=0).astype(np.float16)
        b_min_f = b_min.astype(np.float32)
        b_span = np.maximum(b_max.astype(np.float32) - b_min_f, 1e-7)
        b_scale = (b_span / levels).astype(np.float16)
        b_scale_f = np.maximum(b_scale.astype(np.float32), 1e-8)

        mins[b] = b_min
        scales[b] = b_scale

        q = np.clip(np.rint((blk - b_min_f[None, :]) / b_scale_f[None, :]), 0.0, levels).astype(np.uint16)
        tier_ints[t_id].append(q.reshape(-1))
        recon_tail[s:e] = q.astype(np.float32) * b_scale_f[None, :] + b_min_f[None, :]

    tier_payloads_list: list[bytes] = []
    tier_counts_list: list[int] = []
    for t_id in range(3):
        if tier_ints[t_id]:
            flat = np.concatenate(tier_ints[t_id])
            tier_counts_list.append(int(flat.size))
            tier_payloads_list.append(pack_nbits(flat, tier_bits[t_id]))
        else:
            tier_counts_list.append(0)
            tier_payloads_list.append(b"")

    tiers_packed = pack_nbits(tiers, 2) if edge_mixed else b""
    payload = QuantizedBlocksPayload(
        n=n,
        c=c,
        block_size=block_size,
        dc_protect=dc_n,
        base_bits=base_bits,
        edge_mixed=edge_mixed,
        dc_head_f16=dc_head.tobytes(),
        tiers_packed=tiers_packed,
        tier_bits=tier_bits,
        mins_f16=mins.tobytes(),
        scales_f16=scales.tobytes(),
        tier_payloads=(tier_payloads_list[0], tier_payloads_list[1], tier_payloads_list[2]),
        tier_counts=(tier_counts_list[0], tier_counts_list[1], tier_counts_list[2]),
    )
    recon = np.vstack([dc_recon, recon_tail]).astype(np.float32)
    return payload, recon.reshape(-1) if squeeze_1d else recon


def dequantize_attribute_blocks(payload: QuantizedBlocksPayload, squeeze_1d: bool = False) -> np.ndarray:
    """Reconstruct (N, C) float32 array from a QuantizedBlocksPayload."""
    n, c = payload.n, payload.c
    dc_n = payload.dc_protect
    dc_head = np.frombuffer(payload.dc_head_f16, dtype=np.float16).reshape(dc_n, c).astype(np.float32)
    m = n - dc_n
    if m == 0:
        return dc_head.reshape(-1) if squeeze_1d else dc_head

    num_blocks = (m + payload.block_size - 1) // payload.block_size
    if payload.edge_mixed and payload.tiers_packed:
        tiers = unpack_nbits(payload.tiers_packed, 2, num_blocks).astype(np.uint8)
    else:
        tiers = np.ones((num_blocks,), dtype=np.uint8)

    mins = np.frombuffer(payload.mins_f16, dtype=np.float16).reshape(num_blocks, c).astype(np.float32)
    scales = np.frombuffer(payload.scales_f16, dtype=np.float16).reshape(num_blocks, c).astype(np.float32)

    tier_arrays = [
        unpack_nbits(payload.tier_payloads[t], payload.tier_bits[t], payload.tier_counts[t])
        for t in range(3)
    ]
    offsets = [0, 0, 0]
    recon_tail = np.empty((m, c), dtype=np.float32)

    for b in range(num_blocks):
        s = b * payload.block_size
        e = min((b + 1) * payload.block_size, m)
        cnt = (e - s) * c
        t_id = int(tiers[b])
        off = offsets[t_id]
        q = tier_arrays[t_id][off : off + cnt].reshape(e - s, c).astype(np.float32)
        offsets[t_id] = off + cnt
        recon_tail[s:e] = q * scales[b : b + 1] + mins[b : b + 1]

    out = np.vstack([dc_head, recon_tail]).astype(np.float32)
    return out.reshape(-1) if squeeze_1d else out


@dataclass
class ShNVectorQuantPayload:
    n: int
    keep_ratio: float
    codebook_k: int
    index_bits: int
    mask_packed: bytes
    codebook_f16: bytes
    indices_packed: bytes


def quantize_shN_vq(
    shN: np.ndarray,
    importance_scores: np.ndarray,
    keep_ratio: float = 0.35,
    codebook_k: int = 512,
    num_iters: int = 16,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[ShNVectorQuantPayload, np.ndarray]:
    """Vector-quantize top-importance high-order SH coefficients (N, 15, 3) using GPU K-Means."""
    n = int(shN.shape[0])
    if keep_ratio <= 0.0 or codebook_k <= 0 or n == 0:
        payload = ShNVectorQuantPayload(
            n=n,
            keep_ratio=0.0,
            codebook_k=0,
            index_bits=0,
            mask_packed=b"",
            codebook_f16=b"",
            indices_packed=b"",
        )
        return payload, np.zeros((n, 15, 3), dtype=np.float32)

    sh_flat = shN.reshape(n, 45).astype(np.float32)
    if keep_ratio >= 0.999:
        mask = np.ones((n,), dtype=bool)
    else:
        k_keep = max(1, int(round(n * keep_ratio)))
        thresh = np.partition(importance_scores, n - k_keep)[n - k_keep]
        mask = importance_scores >= thresh

    kept_vecs = sh_flat[mask]
    m = len(kept_vecs)
    k_eff = min(codebook_k, max(m, 1))
    index_bits = max(1, int(np.ceil(np.log2(max(k_eff, 2)))))

    use_cuda = (device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(m, size=k_eff, replace=False)
    centers = torch.tensor(kept_vecs[init_idx], dtype=torch.float32, device=dev)
    data = torch.tensor(kept_vecs, dtype=torch.float32, device=dev)

    batch_size = min(m, 32768)
    for _ in range(num_iters):
        if m > batch_size:
            b_idx = torch.randint(0, m, (batch_size,), device=dev)
            batch = data[b_idx]
        else:
            batch = data
        dists = torch.cdist(batch, centers, p=2)
        assign = torch.argmin(dists, dim=1)

        new_centers = torch.zeros_like(centers)
        counts = torch.zeros((k_eff,), dtype=torch.float32, device=dev)
        new_centers.index_add_(0, assign, batch)
        counts.index_add_(0, assign, torch.ones((batch.shape[0],), dtype=torch.float32, device=dev))
        valid = counts > 0
        centers[valid] = new_centers[valid] / counts[valid, None]

    # Final assignment for all kept vectors in chunks
    all_assign = []
    chunk = 32768
    for s in range(0, m, chunk):
        d = torch.cdist(data[s : s + chunk], centers, p=2)
        all_assign.append(torch.argmin(d, dim=1))
    indices_np = torch.cat(all_assign, dim=0).cpu().numpy().astype(np.uint16)

    codebook_f16 = centers.cpu().numpy().astype(np.float16)
    recon_kept = codebook_f16[indices_np].astype(np.float32)

    recon_full = np.zeros((n, 45), dtype=np.float32)
    recon_full[mask] = recon_kept

    payload = ShNVectorQuantPayload(
        n=n,
        keep_ratio=float(keep_ratio),
        codebook_k=int(k_eff),
        index_bits=int(index_bits),
        mask_packed=pack_nbits(mask.astype(np.uint8), 1),
        codebook_f16=codebook_f16.tobytes(),
        indices_packed=pack_nbits(indices_np, index_bits),
    )
    return payload, recon_full.reshape(n, 15, 3)


def dequantize_shN_vq(payload: ShNVectorQuantPayload) -> np.ndarray:
    """Reconstruct (N, 15, 3) float32 high-order SH from vector-quantized payload."""
    n = payload.n
    if payload.codebook_k == 0 or n == 0 or not payload.mask_packed:
        return np.zeros((n, 15, 3), dtype=np.float32)

    mask = unpack_nbits(payload.mask_packed, 1, n).astype(bool)
    m = int(mask.sum())
    codebook = np.frombuffer(payload.codebook_f16, dtype=np.float16).reshape(payload.codebook_k, 45).astype(np.float32)
    indices = unpack_nbits(payload.indices_packed, payload.index_bits, m)
    out = np.zeros((n, 45), dtype=np.float32)
    out[mask] = codebook[indices]
    return out.reshape(n, 15, 3)
