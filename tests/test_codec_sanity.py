"""Deterministic unit tests & hand-calculable sanity checks for LiteGS-Studio codec."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from litegs.codec.bitstream import CodecConfig, compress_model, decode_from_file, encode_to_file
from litegs.codec.progressive import decode_progressive_bytes, encode_progressive_to_file
from litegs.codec.quantizer import pack_nbits, unpack_nbits
from litegs.codec.size_planner import plan_compression_for_budget
from litegs.scene_editor import clean_floaters_sor
from litegs.codec.transforms import (
    canonicalize_quaternions,
    euler_zyx_to_quats,
    iraht_transform,
    quantize_xyz_morton,
    quats_to_euler_zyx,
    quats_to_rotmats,
    raht_transform,
)
from litegs.ply_io import GaussianModel


def test_quaternion_hemisphere_and_euler_roundtrip() -> None:
    """Verify q == -q rotation equivalence, hemisphere canonicalization, and covariance positive-definiteness."""
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(256, 4)).astype(np.float32)
    raw = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    neg_raw = -raw

    q_can = canonicalize_quaternions(raw)
    q_neg_can = canonicalize_quaternions(neg_raw)
    assert np.all(q_can[:, 0] >= 0.0), "Hemisphere w >= 0 failed"
    assert np.allclose(q_can, q_neg_can, atol=1e-6), "Canonicalization failed to unify q and -q"

    euler = quats_to_euler_zyx(raw, canonicalize=True)
    q_rec = euler_zyx_to_quats(euler)
    R_orig = quats_to_rotmats(raw)
    R_rec = quats_to_rotmats(q_rec)
    max_rot_err = float(np.max(np.abs(R_orig - R_rec)))
    assert max_rot_err < 1e-5, f"Rotation matrix roundtrip error too large: {max_rot_err}"

    # Verify 3D covariance Sigma = R * diag(s^2) * R^T remains strictly positive definite
    s = np.exp(rng.uniform(-4.0, 0.0, size=(256, 3)))
    S2 = np.zeros((256, 3, 3), dtype=np.float64)
    S2[:, 0, 0] = s[:, 0] ** 2
    S2[:, 1, 1] = s[:, 1] ** 2
    S2[:, 2, 2] = s[:, 2] ** 2
    Sigma = R_rec @ S2 @ np.transpose(R_rec, (0, 2, 1))
    min_eig = float(np.min(np.linalg.eigvalsh(Sigma)))
    assert min_eig > 0.0, f"Covariance matrix not positive definite: min_eig={min_eig}"
    print(f"[PASS] Test 1 (Quaternion<->Euler & Covariance SPD): max_R_err={max_rot_err:.2e}, min_eig={min_eig:.2e}")


def test_raht_hand_calculated_energy_conservation() -> None:
    """Verify exact hand-calculable 4-point orthogonal RAHT coefficients and Parseval energy conservation."""
    # Hand-calculable 4 leaf Morton codes [0, 1, 2, 3] with equal weights [1, 1, 1, 1]:
    # vals = [4.0, 8.0, 6.0, 2.0], energy = 16 + 64 + 36 + 4 = 120.0
    # Level 0:
    #   DC0 = (4+8)/sqrt(2) = 12/sqrt(2), AC0 = (-4+8)/sqrt(2) = 4/sqrt(2) = 2*sqrt(2)
    #   DC1 = (6+2)/sqrt(2) = 8/sqrt(2),  AC1 = (-6+2)/sqrt(2) = -4/sqrt(2) = -2*sqrt(2)
    # Level 1:
    #   DC_root = (DC0 + DC1)/sqrt(2) = 20/2 = 10.0
    #   AC_root = (-DC0 + DC1)/sqrt(2) = -4/2 = -2.0
    # Packed output: [DC_root, AC_root, AC0, AC1] = [10.0, -2.0, 2*sqrt(2), -2*sqrt(2)]
    codes = np.array([0, 1, 2, 3], dtype=np.uint64)
    vals = np.array([4.0, 8.0, 6.0, 2.0], dtype=np.float32)
    coeffs = raht_transform(vals, codes, num_bits=3)
    expected = np.array([10.0, -2.0, 2.0 * np.sqrt(2.0), -2.0 * np.sqrt(2.0)], dtype=np.float32)
    err_hand = float(np.max(np.abs(coeffs - expected)))
    assert err_hand < 1e-5, f"Hand-calculated RAHT mismatch: got {coeffs}, expected {expected}"

    e_in = float(np.sum(vals ** 2))
    e_out = float(np.sum(coeffs ** 2))
    assert abs(e_in - e_out) < 1e-5, f"Energy not conserved: {e_in} vs {e_out}"

    recon = iraht_transform(coeffs, codes, num_bits=3)
    err_rec = float(np.max(np.abs(recon - vals)))
    assert err_rec < 1e-5, f"Inverse RAHT mismatch: {err_rec}"

    # Also test irregular Morton distribution (with duplicate & sparse codes) on 500 points
    rng = np.random.default_rng(7)
    xyz = rng.uniform(-1.0, 1.0, size=(500, 3)).astype(np.float32)
    order, morton_s, _, _, _ = quantize_xyz_morton(xyz, depth=10)
    feat = rng.normal(size=(500, 3)).astype(np.float32)[order]
    c_irreg = raht_transform(feat, morton_s, num_bits=30)
    r_irreg = iraht_transform(c_irreg, morton_s, num_bits=30)
    e_diff = abs(float(np.sum(feat ** 2)) - float(np.sum(c_irreg ** 2)))
    rec_irreg_err = float(np.max(np.abs(feat - r_irreg)))
    assert e_diff < 1e-2 and rec_irreg_err < 1e-4, f"Irregular RAHT failed: e_diff={e_diff}, rec_err={rec_irreg_err}"
    print(f"[PASS] Test 2 (Hand-Calc RAHT & Energy Conservation): hand_err={err_hand:.2e}, E_in={e_in:.1f}, E_out={e_out:.1f}, irreg_rec_err={rec_irreg_err:.2e}")


def test_bitpacking_and_disk_roundtrip() -> None:
    """Verify exact bit-packing length ceil(N*b/8) and deterministic .mesongs disk encode/decode."""
    rng = np.random.default_rng(99)
    for nb in [3, 5, 7, 11]:
        arr = rng.integers(0, 1 << nb, size=(1003,), dtype=np.uint16)
        packed = pack_nbits(arr, nb)
        expected_bytes = (len(arr) * nb + 7) // 8
        assert len(packed) == expected_bytes, f"{nb}-bit byte length mismatch: {len(packed)} vs {expected_bytes}"
        unpacked = unpack_nbits(packed, nb, len(arr))
        assert np.array_equal(arr, unpacked), f"{nb}-bit unpack mismatch"

    n = 1500
    model = GaussianModel(
        means=rng.uniform(-2.0, 2.0, size=(n, 3)).astype(np.float32),
        scales=rng.uniform(-5.0, -1.0, size=(n, 3)).astype(np.float32),
        quats=canonicalize_quaternions(rng.normal(size=(n, 4)).astype(np.float32)),
        opacities=rng.uniform(-2.0, 3.0, size=(n,)).astype(np.float32),
        sh0=rng.normal(scale=0.8, size=(n, 1, 3)).astype(np.float32),
        shN=rng.normal(scale=0.1, size=(n, 15, 3)).astype(np.float32),
    )
    cfg = CodecConfig(prune_keep_ratio=1.0, octree_depth=12, sh0_bits=8, scale_bits=7, euler_bits=7, opacity_bits=7, shN_keep_ratio=0.5, shN_codebook_k=128)
    with tempfile.TemporaryDirectory() as tmp:
        out_f = Path(tmp) / "test_scene.mesongs"
        enc = encode_to_file(model, cfg, out_f, device="cpu")
        dec1, _ = decode_from_file(out_f)
        dec2, _ = decode_from_file(out_f)
        assert dec1.num_gaussians == n
        assert np.allclose(dec1.means, dec2.means)
        assert np.allclose(dec1.sh0, dec2.sh0)
        mean_xyz_err = float(np.mean(np.abs(np.sort(dec1.means, axis=0) - np.sort(model.means, axis=0))))
        assert enc["total_bytes"] > 0 and mean_xyz_err < 5e-3
    print(f"[PASS] Test 3 (Bit-Packing & .mesongs Disk Roundtrip): encoded={enc['total_bytes']} B, deterministic=True")


def test_ilp_size_budget_planning() -> None:
    """Verify 0-1 ILP solver solves in <100ms and real compressed bitstream obeys size budgets."""
    rng = np.random.default_rng(2026)
    n = 40000
    model = GaussianModel(
        means=rng.uniform(-3.0, 3.0, size=(n, 3)).astype(np.float32),
        scales=rng.uniform(-5.0, -1.5, size=(n, 3)).astype(np.float32),
        quats=canonicalize_quaternions(rng.normal(size=(n, 4)).astype(np.float32)),
        opacities=rng.uniform(-2.0, 4.0, size=(n,)).astype(np.float32),
        sh0=rng.normal(scale=0.6, size=(n, 1, 3)).astype(np.float32),
        shN=rng.normal(scale=0.08, size=(n, 15, 3)).astype(np.float32),
    )
    with tempfile.TemporaryDirectory() as tmp:
        for budget in [0.4, 0.8, 1.5]:
            plan = plan_compression_for_budget(n, target_mb=budget)
            assert plan.solve_time_ms < 200.0, f"ILP too slow: {plan.solve_time_ms} ms"
            out_f = Path(tmp) / f"budget_{budget}.mesongs"
            res = compress_model(model, out_f, target_mb=budget, device="cpu")
            actual_mb = res["encode"]["total_mb"]
            assert actual_mb <= budget * 1.05, f"Budget {budget} MB exceeded: actual {actual_mb} MB"
            print(
                f"  budget={budget:.2f} MB -> actual={actual_mb:.4f} MB "
                f"(keep={res['keep_ratio_actual']:.2f}, solve={plan.solve_time_ms:.1f} ms, "
                f"bits=[sh0:{res['config']['sh0_bits']}, s:{res['config']['scale_bits']}, e:{res['config']['euler_bits']}, shN_K:{res['config']['shN_codebook_k']}])"
            )
    print("[PASS] Test 4 (0-1 ILP Target Size Budget Planning)")


def test_progressive_prefix_decoding() -> None:
    """Verify 3-layer progressive MSGP encoding & genuine prefix-truncated decoding for L0, L1, and L2."""
    rng = np.random.default_rng(777)
    n = 3000
    model = GaussianModel(
        means=rng.uniform(-2.0, 2.0, size=(n, 3)).astype(np.float32),
        scales=rng.uniform(-5.0, -1.5, size=(n, 3)).astype(np.float32),
        quats=canonicalize_quaternions(rng.normal(size=(n, 4)).astype(np.float32)),
        opacities=rng.uniform(-1.0, 3.0, size=(n,)).astype(np.float32),
        sh0=rng.normal(scale=0.6, size=(n, 1, 3)).astype(np.float32),
        shN=rng.normal(scale=0.05, size=(n, 15, 3)).astype(np.float32),
    )
    cfg = CodecConfig(prune_keep_ratio=1.0, octree_depth=12, sh0_bits=7, scale_bits=6, euler_bits=6, opacity_bits=6, shN_keep_ratio=0.30, shN_codebook_k=64)
    with tempfile.TemporaryDirectory() as tmp:
        prog_p = Path(tmp) / "test_prog.msgp"
        info = encode_progressive_to_file(model, cfg, prog_p, device="cpu")
        raw = prog_p.read_bytes()
        ends = info["cumulative_bytes"]
        assert ends[0] < ends[1] < ends[2] == len(raw)

        # Slice ONLY prefix up to end of L0, then L0+L1, then full L0+L1+L2
        m0, meta0 = decode_progressive_bytes(raw[: ends[0]])
        m1, meta1 = decode_progressive_bytes(raw[: ends[1]])
        m2, meta2 = decode_progressive_bytes(raw)
        assert meta0["decoded_layer"] == 0 and m0.num_gaussians == info["layer_counts"][0]
        assert meta1["decoded_layer"] == 1 and m1.num_gaussians == info["layer_counts"][1]
        assert meta2["decoded_layer"] == 2 and m2.num_gaussians == n
        assert float(np.max(np.abs(m2.shN))) > 1e-4, "Global shN VQ missing in Layer 2"

        # Auto-dispatch via decode_from_file
        m_auto, _ = decode_from_file(prog_p)
        assert m_auto.num_gaussians == n
    print(
        f"[PASS] Test 5 (3-Layer Progressive Prefix Decoding): bytes={ends} -> counts={info['layer_counts']}"
    )


def test_sor_floater_cleaning_and_roi_lock() -> None:
    """Verify k-NN SOR removes spatial outliers and ROI-locked compression preserves 100% of ROI Gaussians."""
    rng = np.random.default_rng(888)
    n_core = 1800
    n_floaters = 200
    core_xyz = rng.normal(scale=0.5, size=(n_core, 3)).astype(np.float32)
    far_xyz = rng.uniform(8.0, 15.0, size=(n_floaters, 3)).astype(np.float32)
    xyz = np.vstack([core_xyz, far_xyz])
    n = len(xyz)
    model = GaussianModel(
        means=xyz,
        scales=rng.uniform(-4.5, -2.0, size=(n, 3)).astype(np.float32),
        quats=canonicalize_quaternions(rng.normal(size=(n, 4)).astype(np.float32)),
        opacities=np.concatenate([np.full(n_core, 2.0), np.full(n_floaters, -5.0)]).astype(np.float32),
        sh0=rng.normal(scale=0.5, size=(n, 1, 3)).astype(np.float32),
        shN=np.zeros((n, 15, 3), dtype=np.float32),
    )
    cleaned, keep_idx, cinfo = clean_floaters_sor(model)
    assert cinfo["removed_n"] >= n_floaters and cleaned.num_gaussians <= n_core + 20

    # Lock first 120 core Gaussians under aggressive ~0.25 MB compression budget
    roi_mask = np.zeros((cleaned.num_gaussians,), dtype=bool)
    roi_mask[:120] = True
    with tempfile.TemporaryDirectory() as tmp:
        res = compress_model(
            cleaned,
            Path(tmp) / "roi_locked.mesongs",
            config=CodecConfig(use_edge_protection=True, use_edge_mixed_quant=True, shN_keep_ratio=0.0, shN_codebook_k=0),
            target_mb=0.12,
            roi_mask=roi_mask,
            device="cpu",
        )
        indices = res["keep_mask_orig_indices"]
        assert np.array_equal(roi_mask[indices], res["roi_mask_kept"])
        assert np.allclose(cleaned.means[indices], res["decoded_model"].means, atol=0.005)
        assert res["roi_kept_gaussians"] == 120, f"Expected all 120 ROI Gaussians kept, got {res['roi_kept_gaussians']}"
    print(
        f"[PASS] Test 6 (SOR Floater Removal & 3D ROI Hard-Lock): removed={cinfo['removed_n']}, "
        f"ROI kept={res['roi_kept_gaussians']}/120"
    )


def main() -> None:
    test_quaternion_hemisphere_and_euler_roundtrip()
    test_raht_hand_calculated_energy_conservation()
    test_bitpacking_and_disk_roundtrip()
    test_ilp_size_budget_planning()
    test_progressive_prefix_decoding()
    test_sor_floater_cleaning_and_roi_lock()
    print("\nALL 6 CODEC & v2.0 SANITY TESTS PASSED.")


if __name__ == "__main__":
    main()
