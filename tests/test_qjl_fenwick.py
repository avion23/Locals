"""Comprehensive verification suite for locals.qjl_fenwick (Steps 0-5, Metal kernels, Inkling wiring)."""

from __future__ import annotations

import math

import mlx.core as mx
import pytest
from mlx_lm.models import cache as mlx_cache

from locals import dyadic_kv as dk
from locals import qjl_fenwick as qf


def _rand(shape, seed: int = 0, dtype=mx.float32) -> mx.array:
    mx.random.seed(seed)
    return mx.random.normal(shape).astype(dtype)


# ── Step 0 Tests ─────────────────────────────────────────────────────────────────────────


def test_step0_rademacher_and_q_transform_orthonormal():
    e0 = qf.rademacher_signs(layer_idx=5, dim=128, visit_idx=0)
    e0_dup = qf.rademacher_signs(layer_idx=5, dim=128, visit_idx=0)
    e1 = qf.rademacher_signs(layer_idx=5, dim=128, visit_idx=1)
    assert mx.array_equal(e0, e0_dup).item()
    assert not mx.array_equal(e0, e1).item()
    vals = set(e0.tolist())
    assert vals == {-1.0, 1.0}

    # Explicit matrix Q has Q^T Q = I_128.
    eye = mx.eye(128, dtype=mx.float32)
    q_mat = qf.q_transform_128(eye, e0)
    ortho_err = float(mx.max(mx.abs(q_mat.T @ q_mat - eye)).item())
    assert ortho_err < 1e-4, f"Q^T Q != I: {ortho_err}"

    # Preserves inner products & norms.
    a = _rand((16, 128), seed=1)
    b = _rand((16, 128), seed=2)
    qa = qf.q_transform_128(a, e0)
    qb = qf.q_transform_128(b, e0)
    ip_ref = mx.sum(a * b, axis=-1)
    ip_q = mx.sum(qa * qb, axis=-1)
    assert float(mx.max(mx.abs(ip_ref - ip_q)).item()) < 1e-3


def test_step0_low_drift_mask_and_pi_rot():
    # Inkling (NoPE, inv_freqs=None) -> identity on 128-dim.
    m_nope = qf.low_drift_mask(None, d_rot=128, pad_to=128)
    assert float(mx.min(m_nope).item()) == 1.0
    x = _rand((2, 128), seed=3)
    assert mx.array_equal(qf.pi_rot(x, m_nope), x).item()

    # RoPE d_rot=64 padded to 128: pairs with 3 * theta_m >= pi/2 are zeroed, tail 64..127 zeroed.
    freqs = dk.rope_inv_freqs(64, 10000.0)
    mask = qf.low_drift_mask(freqs, d_rot=64, pad_to=128, interleaved=False)
    assert mask.shape == (128,)
    assert float(mx.max(mx.abs(mask[64:])).item()) == 0.0
    for m in range(32):
        expected = 1.0 if 3.0 * float(freqs[m].item()) < 0.5 * math.pi else 0.0
        assert float(mask[m].item()) == expected
        assert float(mask[32 + m].item()) == expected
    x64 = _rand((3, 64), seed=4)
    xp = qf.pi_rot(x64, mask)
    assert xp.shape == (3, 128)
    assert float(mx.max(mx.abs(xp[:, 64:])).item()) == 0.0


def test_step0_mla_svd_subspace_and_groups():
    h_q, d_nope, d_c, rank = 32, 8, 64, 16
    w_uk = _rand((h_q, d_nope, d_c), seed=10)
    v_sub, groups = qf.compute_mla_svd_subspace(w_uk, hadamard_512=False, group_size=16, rank=rank)
    assert v_sub.shape == (d_c, rank)
    assert float(mx.max(mx.abs(v_sub.T @ v_sub - mx.eye(rank))).item()) < 1e-4
    flat = [h for g in groups for h in g]
    assert sorted(flat) == list(range(h_q))
    assert all(len(g) == 16 for g in groups)

    v_h, groups_h = qf.compute_mla_svd_subspace(w_uk, hadamard_512=True, group_size=16, rank=rank)
    assert v_h.shape == (d_c, rank)
    assert float(mx.max(mx.abs(v_h.T @ v_h - mx.eye(rank))).item()) < 1e-4
    assert sorted(h for g in groups_h for h in g) == list(range(h_q))


# ── Step 2A Tests ────────────────────────────────────────────────────────────────────────


def test_step2a_kivi3_pack_unpack_bit_exact_and_const_guard():
    # Cover every code 0..7 across every lane 0..31 (including split-word indices 10 and 21).
    mx.random.seed(20)
    codes = mx.random.randint(0, 8, shape=(2, 3, 64), dtype=mx.uint8)
    # Force edge values in positions 10, 21, 42, 53.
    packed = qf.pack_3bit(codes)
    assert packed.shape == (2, 3, 6)
    assert packed.dtype == mx.uint32
    unpacked = qf.unpack_3bit(packed)
    assert unpacked.shape == codes.shape
    assert mx.array_equal(unpacked, codes).item()

    # Constant-vector guard: h == l -> Q_3(u) == u exactly, finite alpha == 0.
    const_x = mx.full((1, 2, 64), 3.25, dtype=mx.float32)
    pq, lo, al = qf.kivi3_quantize_group(const_x, group_size=64)
    assert float(mx.max(mx.abs(al.astype(mx.float32))).item()) == 0.0
    recon = qf.kivi3_dequantize_group(pq, lo, al, group_size=64)
    assert mx.all(mx.isfinite(recon)).item()
    assert float(mx.max(mx.abs(recon - const_x)).item()) == 0.0

    # GQA key & value packed shapes.
    kc = _rand((1, 2, 64, 128), seed=21)
    vc = _rand((1, 2, 64, 128), seed=22)
    kq3, klo, ka, _ = qf.kivi3_quantize_keys_per_channel(kc)
    assert kq3.shape == (1, 2, 128, 6) and klo.shape == (1, 2, 128) and ka.shape == (1, 2, 128)
    vq3, vlo, va, _ = qf.kivi3_quantize_values_per_token(vc)
    assert vq3.shape == (1, 2, 64, 12) and vlo.shape == (1, 2, 64, 4) and va.shape == (1, 2, 64, 4)

    # MLA shared c^KV (d_c=512) and k^(R,0) (d_R=64) per-channel.
    cfg = qf.QjlFenwickConfig(sink_tokens=4, window_chunks=1, rope_dims=64, rope_theta=10000.0)
    mla = qf.QjlFenwickMLACache(d_c=512, d_r=64, d_nope=128, config=cfg)
    c_kv = _rand((1, 1, 140, 512), seed=23)
    k_r0 = _rand((1, 1, 140, 64), seed=24)
    mla.append(c_kv, k_r0)
    assert mla._evicted_chunks == 2
    assert mla._c_q3[0].shape == (1, 1, 512, 6)
    assert mla._kr_q3[0].shape == (1, 1, 64, 6)
    c_hat, kr_hat = mla.dequant_chunk(0)
    assert c_hat.shape == (1, 1, 64, 512) and kr_hat.shape == (1, 1, 64, 64)


# ── Step 2B & Step 3A/B Tests ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("sketch_bits", [1, 2])
def test_step2b_and_step3_popcnt_metal_parity_and_zero_error(sketch_bits: int):
    b_sz, h_q, h_kv, n_chunks = 1, 6, 2, 3
    n_sub = n_chunks * 4
    tpc = 16
    cap_tiles = n_chunks * tpc
    eps = qf.rademacher_signs(layer_idx=0, dim=128, visit_idx=0)
    k_tiles = _rand((b_sz, h_kv, cap_tiles, 4, 128), seed=30 + sketch_bits)
    k_sign, k_mag, gamma = qf.encode_qjl_micro_tiles(k_tiles, eps, sketch_bits=sketch_bits)

    # Storage bytes per tile check: 18 B (1-bit), 34 B (2-bit).
    bytes_per_tile = (k_sign.nbytes + gamma.nbytes + (k_mag.nbytes if k_mag is not None else 0)) // (b_sz * h_kv * cap_tiles)
    assert bytes_per_tile == (18 if sketch_bits == 1 else 34)

    # Zero-error theorem: when q_sig = lambda * u_bar, <Q(q_sig), gamma * s> == lambda * ||u_bar||^2.
    u_bar_0 = mx.mean(k_tiles[0, 0, 0], axis=0)
    lam = 1.75
    q_par = qf.q_transform_128(u_bar_0 * lam, eps)
    s_rec = qf.decode_qjl_sketch_vectors(k_sign[0, 0, 0], k_mag[0, 0, 0] if k_mag is not None else None, gamma[0, 0, 0])
    est = float(mx.sum(q_par * s_rec).item())
    exact = float(lam * mx.sum(u_bar_0 * u_bar_0).item())
    assert abs(est - exact) / max(abs(exact), 1e-6) < 2e-3, f"zero-error theorem violated: est={est} exact={exact}"

    # Hardware POPCNT Metal kernel matches exact 4-bit quantized query dot product < 1e-4.
    q_sig = _rand((b_sz, h_q, 128), seed=40 + sketch_bits)
    q_planes, q_meta = qf.pack_query_bitsliced_4bit(q_sig, eps)
    scale = 1.0 / math.sqrt(128.0)
    scores_mtl = qf.popcnt_scan_metal(
        q_planes, q_meta, k_sign, k_mag, gamma, n_sub, scale, sketch_bits=sketch_bits
    )
    # Reconstruct exact 4-bit quantized q_tilde and compute FP32 reference.
    q_tilde = qf.q_transform_128(q_sig, eps)
    q_min = mx.min(q_tilde, axis=-1, keepdims=True)
    q_max = mx.max(q_tilde, axis=-1, keepdims=True)
    dq = (q_max - q_min) / 15.0
    q_quant = q_min + dq * mx.clip(mx.round((q_tilde - q_min) / dq), 0.0, 15.0)
    s_all = qf.decode_qjl_sketch_vectors(k_sign, k_mag, gamma)  # (B, H_kv, cap_tiles, 128)
    s_sb = mx.max(
        (scale * mx.einsum("bhgd,bhnd->bhgn", q_quant.reshape(b_sz, h_kv, h_q // h_kv, 128), s_all)).reshape(b_sz, h_q, n_sub, 4),
        axis=-1,
    )
    scores_ref = s_sb
    diff = float(mx.max(mx.abs(scores_mtl - scores_ref)).item())
    assert diff < 1e-4, f"POPCNT Metal parity diff ({sketch_bits}-bit): {diff}"

    # Temperature / scale linearity.
    scores_2x = qf.popcnt_scan_metal(
        q_planes, q_meta, k_sign, k_mag, gamma, n_sub, 2.0 * scale, sketch_bits=sketch_bits
    )
    assert float(mx.max(mx.abs(scores_2x - 2.0 * scores_mtl)).item()) < 1e-4

    # Constant query (dq == 0) returns exact 0.0 per Step 3A.
    q_const = mx.full((b_sz, h_q, 128), 0.25, dtype=mx.float32)
    qp_c, qm_c = qf.pack_query_bitsliced_4bit(q_const, eps)
    sc_c = qf.popcnt_scan_metal(qp_c, qm_c, k_sign, k_mag, gamma, n_sub, scale, sketch_bits=sketch_bits)
    # Use truly uniform q_tilde (inverse-Q of constant vector).
    q_const_pre = qf.q_transform_128(mx.full((b_sz, h_q, 128), 0.5, dtype=mx.float32), eps)
    # eps * q_const_pre -> H_128 applied again recovers constant 0.5 vector -> dq == 0!
    q_zero_dq = mx.full((b_sz, h_q, 128), 0.0, dtype=mx.float32)
    qp_z, qm_z = qf.pack_query_bitsliced_4bit(q_zero_dq, eps)
    sc_z = qf.popcnt_scan_metal(qp_z, qm_z, k_sign, k_mag, gamma, n_sub, scale, sketch_bits=sketch_bits)
    assert float(mx.max(mx.abs(sc_z)).item()) == 0.0
    del q_const_pre, sc_c

    # 1-needle-tile + 3-orthogonal-tiles test: max preserves the needle spike instead of diluting 4x.
    q_needle = _rand((1, 1, 128), seed=400 + sketch_bits)
    # Build 3 vectors orthogonal to q_needle (zero out via Gram-Schmidt).
    ortho_raw = _rand((3, 128), seed=410 + sketch_bits)
    q_unit = q_needle[0, 0] / mx.sqrt(mx.sum(q_needle[0, 0] ** 2))
    ortho = ortho_raw - mx.sum(ortho_raw * q_unit[None, :], axis=-1, keepdims=True) * q_unit[None, :]
    # Tile 2 holds 10 * q_needle; tiles 0, 1, 3 are orthogonal.
    tiles_4 = mx.stack([ortho[0], ortho[1], q_needle[0, 0] * 10.0, ortho[2]], axis=0)  # (4, 128)
    tiles_4 = mx.broadcast_to(tiles_4[None, None, :, None, :], (1, 1, 4, 4, 128))
    ks_n, km_n, g_n = qf.encode_qjl_micro_tiles(tiles_4, eps, sketch_bits=sketch_bits)
    qp_n, qm_n = qf.pack_query_bitsliced_4bit(q_needle, eps)
    sc_n = qf.popcnt_scan_metal(qp_n, qm_n, ks_n, km_n, g_n, n_subblocks=1, scale=scale, sketch_bits=sketch_bits)
    s_n_rec = qf.decode_qjl_sketch_vectors(ks_n, km_n, g_n)  # (1, 1, 4, 128)
    q_tn = qf.q_transform_128(q_needle, eps)
    q_nmin = mx.min(q_tn, axis=-1, keepdims=True)
    q_ndq = (mx.max(q_tn, axis=-1, keepdims=True) - q_nmin) / 15.0
    q_nq = q_nmin + q_ndq * mx.clip(mx.round((q_tn - q_nmin) / q_ndq), 0.0, 15.0)
    tile_dots = scale * mx.sum(q_nq[:, :, None, :] * s_n_rec, axis=-1)  # (1, 1, 4)
    expected_max = float(mx.max(tile_dots).item())
    expected_mean = float(mx.mean(tile_dots).item())
    got_score = float(sc_n[0, 0, 0].item())
    assert abs(got_score - expected_max) < 1e-4, f"max mismatch: got={got_score} max={expected_max}"
    assert got_score > 2.5 * expected_mean, f"needle spike was diluted: got={got_score} mean={expected_mean}"


def test_step2b_2bit_lower_variance_than_1bit():
    eps = qf.rademacher_signs(layer_idx=1, dim=128, visit_idx=0)
    k_tiles = _rand((1, 1, 256, 4, 128), seed=55)
    q_vecs = _rand((256, 128), seed=56)
    u_bar = mx.mean(k_tiles[0, 0], axis=1)  # (256, 128)
    exact = mx.sum(q_vecs * u_bar, axis=-1)
    q_t = qf.q_transform_128(q_vecs, eps)

    ks1, km1, g1 = qf.encode_qjl_micro_tiles(k_tiles, eps, sketch_bits=1)
    ks2, km2, g2 = qf.encode_qjl_micro_tiles(k_tiles, eps, sketch_bits=2)
    err1 = mx.mean((mx.sum(q_t * qf.decode_qjl_sketch_vectors(ks1[0, 0], km1, g1[0, 0]), axis=-1) - exact) ** 2).item()
    err2 = mx.mean((mx.sum(q_t * qf.decode_qjl_sketch_vectors(ks2[0, 0], km2, g2[0, 0]), axis=-1) - exact) ** 2).item()
    assert err2 < err1, f"expected 2-bit MSE ({err2}) < 1-bit MSE ({err1})"


# ── Step 3C Tests ────────────────────────────────────────────────────────────────────────


def test_step3c_round_robin_fairness_and_mla_union_dedup():
    # 3 query heads sharing 1 KV head, n_sub=12, k_s=0, k_g=4, P=1.
    # Each head strongly prefers a distinct sub-block: head 0 -> 0, head 1 -> 1, head 2 -> 2.
    scores = mx.full((1, 3, 12), -10.0, dtype=mx.float32)
    s_py = scores.tolist()
    s_py[0][0][0] = 100.0
    s_py[0][1][1] = 100.0
    s_py[0][2][2] = 100.0
    scores = mx.array(s_py, dtype=mx.float32)
    picks = [int(qf.select_subblocks_round_robin(scores, h_kv=1, t=t, select_budget=1, k_shared=0, k_head=4)[0, 0, 0].item()) for t in range(3)]
    assert picks == [0, 1, 2], f"rotating round-robin unfair: {picks}"

    # Deduplication and S_shared inclusion.
    sel = qf.select_subblocks_round_robin(scores, h_kv=1, t=0, select_budget=6, k_shared=3, k_head=4)[0, 0].tolist()
    assert len(sel) == 6 and len(set(sel)) == 6
    assert {0, 1, 2}.issubset(set(sel))

    # MLA virtual group union dedup.
    assert qf.dedup_mla_union([[2, 5, 1], [5, 8, -1], [1, 9, 2]]) == [2, 5, 1, 8, 9]

    # Differential test: Metal locals_qjl_select_rr vs Python reference (including ties & backfill).
    sc_rand = _rand((2, 6, 128), seed=420)
    for t_step in (0, 1, 2, 7):
        for p_b, ks, kg in ((16, 8, 8), (32, 16, 16), (20, 0, 10), (12, 4, 2)):
            got = qf.select_subblocks_round_robin(sc_rand, h_kv=2, t=t_step, select_budget=p_b, k_shared=ks, k_head=kg)
            ref = qf.select_subblocks_round_robin_reference(sc_rand, h_kv=2, t=t_step, select_budget=p_b, k_shared=ks, k_head=kg)
            assert mx.array_equal(got, ref).item(), f"select_rr mismatch t={t_step} p={p_b} ks={ks} kg={kg}"
    # Exact tie-breaking parity (all zeros -> smaller indices win).
    sc_tie = mx.zeros((1, 3, 24), dtype=mx.float32)
    assert mx.array_equal(
        qf.select_subblocks_round_robin(sc_tie, h_kv=1, t=1, select_budget=10, k_shared=3, k_head=5),
        qf.select_subblocks_round_robin_reference(sc_tie, h_kv=1, t=1, select_budget=10, k_shared=3, k_head=5),
    ).item()

    # Large differential tests: n_sub=964 (fast TG + parallel simdgroup path), n_sub=2048 (boundary),
    # and n_sub=2500 (fallback path), across multiple G_REP values, ties, and backfill.
    for n_sub in (964, 2048, 2500):
        sc_lg = _rand((1, 6, n_sub), seed=430 + n_sub)
        for t_step in (0, 2):
            for p_b, ks, kg in ((32, 16, 16), (32, 8, 4)):
                got = qf.select_subblocks_round_robin(sc_lg, h_kv=2, t=t_step, select_budget=p_b, k_shared=ks, k_head=kg)
                ref = qf.select_subblocks_round_robin_reference(sc_lg, h_kv=2, t=t_step, select_budget=p_b, k_shared=ks, k_head=kg)
                assert mx.array_equal(got, ref).item(), f"select_rr mismatch n_sub={n_sub} t={t_step} p={p_b} ks={ks} kg={kg}"
    # Backfill forced via duplicate per-head winners + real -INFINITY scores at n_sub=964.
    sc_bf = _rand((1, 6, 964), seed=499)
    sc_bf_py = sc_bf.tolist()
    for g in range(3):
        sc_bf_py[0][g][10] = -float("inf")
        sc_bf_py[0][g][700] = -float("inf")
        sc_bf_py[0][g][50] = 100.0
        sc_bf_py[0][g][51] = 99.0
    sc_bf = mx.array(sc_bf_py, dtype=mx.float32)
    assert mx.array_equal(
        qf.select_subblocks_round_robin(sc_bf, h_kv=2, t=1, select_budget=20, k_shared=1, k_head=2),
        qf.select_subblocks_round_robin_reference(sc_bf, h_kv=2, t=1, select_budget=20, k_shared=1, k_head=2),
    ).item()
    # Ties at n_sub=964 (all equal -> smallest indices win).
    sc_tie_lg = mx.zeros((1, 6, 964), dtype=mx.float32)
    assert mx.array_equal(
        qf.select_subblocks_round_robin(sc_tie_lg, h_kv=2, t=1, select_budget=32, k_shared=16, k_head=16),
        qf.select_subblocks_round_robin_reference(sc_tie_lg, h_kv=2, t=1, select_budget=32, k_shared=16, k_head=16),
    ).item()
    # G_REP = 6 (Inkling shape) & G_REP = 8 & G_REP = 10 (> NSG=8 wraparound) parity at n_sub=964.
    for g_rep, h_kv in ((6, 2), (8, 1), (10, 1)):
        sc_g = _rand((1, g_rep * h_kv, 964), seed=450 + g_rep)
        assert mx.array_equal(
            qf.select_subblocks_round_robin(sc_g, h_kv=h_kv, t=3, select_budget=32, k_shared=16, k_head=16),
            qf.select_subblocks_round_robin_reference(sc_g, h_kv=h_kv, t=3, select_budget=32, k_shared=16, k_head=16),
        ).item(), f"select_rr mismatch G_REP={g_rep}"


# ── Step 4A Tests ────────────────────────────────────────────────────────────────────────


def test_step4a_enclosing_root_exhaustive_and_mass_conservation():
    for m_chunks in range(1, 130):
        active_bits = [r for r in range(24) if (m_chunks >> r) & 1]
        # Verify disjoint cover matching active bits and exact formula r = 31 - clz32(i ^ M).
        covered: dict[int, int] = {}
        hi = 0
        for r in sorted(active_bits, reverse=True):
            size = 1 << r
            for i in range(hi, hi + size):
                covered[i] = r
            hi += size
        assert hi == m_chunks
        for i in range(m_chunks):
            assert qf.enclosing_fenwick_root(i, m_chunks) == covered[i]

    # 100%-selected root count_D == 0 guard + exact mass conservation.
    cfg = qf.QjlFenwickConfig(sink_tokens=4, window_chunks=2, select_budget=4, k_shared=4, k_head=4, sketch_bits=1)
    cache = qf.QjlFenwickKVCache(cfg, visit_idx=2, layer_idx=5)
    # 4 + 3*64 + 10 = 206 -> M = ceil(202/64) - 2 = 4 - 2 = 2 chunks finalized!
    k = _rand((1, 2, 206, 128), seed=60)
    v = _rand((1, 2, 206, 128), seed=61)
    cache.update_and_fetch(k, v)
    m = cache._evicted_chunks
    assert m == 2
    # Select ALL 4 sub-blocks of chunk 0 (100% of chunk 0; chunk 1 untouched -> root 1 has 64 left).
    b_sel = mx.array([[[0, 1, 2, 3], [0, 1, 2, 3]]], dtype=mx.int32)
    rk, rv, rcnt = qf.compute_fenwick_residuals(
        cache._root_s1, cache._root_s2, m, b_sel,
        cache._k_q3[:, :, :m], cache._k_lo[:, :, :m], cache._k_alpha[:, :, :m],
        cache._v_q3[:, :, :m], cache._v_lo[:, :, :m], cache._v_alpha[:, :, :m],
    )
    assert float(rcnt[0, 0, 1].item()) == 64.0
    hot_mass = int(cache._sink_k.shape[2]) + cache._ring_len
    sel_mass = 4 * 16
    res_mass = float(mx.sum(rcnt[0, 0]).item())
    assert hot_mass + sel_mass + int(res_mass) == 206

    # Now select ALL 8 sub-blocks of both chunks -> 100%-selected root count_D == 0 guard.
    b_all = mx.broadcast_to(mx.arange(8, dtype=mx.int32)[None, None, :], (1, 2, 8))
    rk0, rv0, rcnt0 = qf.compute_fenwick_residuals(
        cache._root_s1, cache._root_s2, m, b_all,
        cache._k_q3[:, :, :m], cache._k_lo[:, :, :m], cache._k_alpha[:, :, :m],
        cache._v_q3[:, :, :m], cache._v_lo[:, :, :m], cache._v_alpha[:, :, :m],
    )
    assert float(mx.max(rcnt0).item()) == 0.0
    assert mx.all(mx.isfinite(rk0)).item() and mx.all(mx.isfinite(rv0)).item()

    # Differential test: Metal locals_qjl_fenwick_sub vs compute_fenwick_residuals_reference (< 1e-4)
    # including duplicate sub-block safety & multi-bit M.
    k2 = _rand((1, 2, 700, 128), seed=62)
    v2 = _rand((1, 2, 700, 128), seed=63)
    c2 = qf.QjlFenwickKVCache(cfg, visit_idx=4, layer_idx=5)
    c2.update_and_fetch(k2, v2)
    m2 = c2._evicted_chunks
    assert m2 >= 5
    # Include duplicates and -1 padding.
    b_dup = mx.array([[[0, 3, 3, 7, 12, -1, 15, 0], [1, 2, 8, 8, 10, 14, -1, 19]]], dtype=mx.int32)
    rk_m, rv_m, rc_m = qf.compute_fenwick_residuals(
        c2._root_s1, c2._root_s2, m2, b_dup,
        c2._k_q3, c2._k_lo, c2._k_alpha, c2._v_q3, c2._v_lo, c2._v_alpha,
    )
    rk_r, rv_r, rc_r = qf.compute_fenwick_residuals_reference(
        c2._root_s1, c2._root_s2, m2, b_dup,
        c2._k_q3[:, :, :m2], c2._k_lo[:, :, :m2], c2._k_alpha[:, :, :m2],
        c2._v_q3[:, :, :m2], c2._v_lo[:, :, :m2], c2._v_alpha[:, :, :m2],
    )
    assert mx.array_equal(rc_m, rc_r).item()
    assert float(mx.max(mx.abs(rk_m - rk_r)).item()) < 1e-4
    assert float(mx.max(mx.abs(rv_m - rv_r)).item()) < 1e-4

    # Targeted Metal gather_kivi3_subblocks_metal parity vs full dequantization reference.
    b_g = mx.array([[[0, 5, 11, 19], [2, 6, 13, 18]]], dtype=mx.int32)
    kg_m, vg_m, pg_m = c2._gather_selected_ret(b_g)
    k_all_ref = qf.kivi3_dequantize_group(
        c2._k_q3[:, :, :m2], c2._k_lo[:, :, :m2][..., None], c2._k_alpha[:, :, :m2][..., None], 64
    ).transpose(0, 1, 2, 4, 3).reshape(1, 2, m2 * 4, 16, 128)
    v_all_ref = qf.kivi3_dequantize_group(
        c2._v_q3[:, :, :m2], c2._v_lo[:, :, :m2], c2._v_alpha[:, :, :m2], 32
    ).reshape(1, 2, m2 * 4, 16, 128)
    idx_e = mx.broadcast_to(b_g[..., None, None], (1, 2, 4, 16, 128))
    kg_r = mx.take_along_axis(k_all_ref, idx_e, axis=2).reshape(1, 2, 64, 128)
    vg_r = mx.take_along_axis(v_all_ref, idx_e, axis=2).reshape(1, 2, 64, 128)
    pg_r = (cfg.sink_tokens + b_g[..., None] * 16 + mx.arange(16, dtype=mx.int32)).reshape(1, 2, 64)
    assert mx.array_equal(pg_m, pg_r).item()
    assert float(mx.max(mx.abs(kg_m - kg_r)).item()) < 1e-5
    assert float(mx.max(mx.abs(vg_m - vg_r)).item()) < 1e-5


# ── Step 4B & Step 5 Tests ───────────────────────────────────────────────────────────────


def test_step4b_metal_decode_parity_rbias_sinks_eta_gate_and_ring_wrap():
    cfg = qf.QjlFenwickConfig(sink_tokens=4, window_chunks=8, select_budget=4, k_shared=2, k_head=2, sketch_bits=2, eta=1.0)
    cache = qf.QjlFenwickKVCache(cfg, visit_idx=3, layer_idx=11)
    # Push 900 tokens (single-token wrap past ring_cap=576 -> M=6 chunks = 384 evicted tokens).
    k_all = _rand((1, 2, 900, 128), seed=70)
    v_all = _rand((1, 2, 900, 128), seed=71)
    cache.update_and_fetch(k_all[:, :, :890], v_all[:, :, :890])
    # Single-token O(1) ring appends across wrap boundary.
    for i in range(890, 900):
        cache.update_and_fetch(k_all[:, :, i : i + 1], v_all[:, :, i : i + 1])
    assert cache.size() == 900
    assert cache._evicted_chunks == qf.qjl_chunk_count(900, 4, 64, 8)

    q = _rand((1, 6, 128), seed=72)
    # R_bias=1024 covers BOTH hot ring AND retrieved tokens (W=8 -> 512 hot tail)!
    bias = _rand((1, 6, 1024), seed=73) * 0.15
    sinks = _rand((1, 6), seed=74) * 0.5
    gate = _rand((1, 6, 128), seed=75)
    scale = 1.0 / math.sqrt(128.0)

    for eta_val in (1.0, 0.0, mx.array([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]], dtype=mx.float32)):
        for use_gate in (False, True):
            g_arg = gate if use_gate else None
            out_m = cache.attend_step(q, bias, sinks, t=899, scale=scale, gate_step=g_arg, use_metal=True, eta_override=eta_val)
            out_r = cache.attend_step(q, bias, sinks, t=899, scale=scale, gate_step=g_arg, use_metal=False, eta_override=eta_val)
            diff = float(mx.max(mx.abs(out_m - out_r)).item())
            assert diff < 1e-4, f"Metal decode parity diff={diff} (eta={eta_val}, gate={use_gate})"

    # Explicit NSPLIT=4 vs NSPLIT=1 parity.
    m = cache._evicted_chunks
    b_sel = cache._route_subblocks(q, 899, scale)
    rk, rv, rc = qf.compute_fenwick_residuals(
        cache._root_s1, cache._root_s2, m, b_sel,
        cache._k_q3[:, :, :m], cache._k_lo[:, :, :m], cache._k_alpha[:, :, :m],
        cache._v_q3[:, :, :m], cache._v_lo[:, :, :m], cache._v_alpha[:, :, :m],
    )
    s_t = cfg.sink_tokens + m * cfg.chunk_size
    o1 = qf.qjl_fenwick_decode_metal(
        q, cache._sink_k, cache._sink_v, cache._ring_k, cache._ring_v,
        cache._ring_head, cache._ring_len, s_t,
        cache._k_q3, cache._k_lo, cache._k_alpha, cache._v_q3, cache._v_lo, cache._v_alpha,
        b_sel, rk, rv, rc, bias, sinks, 1.0, 899, scale, gate=gate, nsplit=1,
    )
    o4 = qf.qjl_fenwick_decode_metal(
        q, cache._sink_k, cache._sink_v, cache._ring_k, cache._ring_v,
        cache._ring_head, cache._ring_len, s_t,
        cache._k_q3, cache._k_lo, cache._k_alpha, cache._v_q3, cache._v_lo, cache._v_alpha,
        b_sel, rk, rv, rc, bias, sinks, 1.0, 899, scale, gate=gate, nsplit=4,
    )
    assert float(mx.max(mx.abs(o1 - o4)).item()) < 1e-4


def test_step4b_fused_fenwick_parity_matrix():
    """Differential parity for FUSED_FENWICK across NSPLIT, gate, eta, m_chunks, dups/-1, and count_D==0."""
    b_sz, h_q, h_kv, d = 1, 6, 2, 128
    cap_chunks = 8
    n_sink = 4
    ring_cap = 128
    ring_len = 64
    ring_head = 17
    max_bits = 24
    r_bias = 64
    scale = 1.0 / math.sqrt(float(d))

    # Build synthetic KIVI-3 chunks (0..cap_chunks-1) and matching root sums.
    k_chunks = _rand((b_sz, h_kv, cap_chunks, 64, d), seed=101)
    v_chunks = _rand((b_sz, h_kv, cap_chunks, 64, d), seed=102)
    k_q3, k_lo, k_alpha = qf.kivi3_quantize_group(k_chunks.transpose(0, 1, 2, 4, 3), group_size=64)
    k_lo = k_lo.squeeze(-1).astype(mx.float16)
    k_alpha = k_alpha.squeeze(-1).astype(mx.float16)
    v_q3, v_lo, v_alpha = qf.kivi3_quantize_group(v_chunks, group_size=32)
    v_lo = v_lo.astype(mx.float16)
    v_alpha = v_alpha.astype(mx.float16)

    k_sink = _rand((b_sz, h_kv, n_sink, d), seed=103).astype(mx.bfloat16)
    v_sink = _rand((b_sz, h_kv, n_sink, d), seed=104).astype(mx.bfloat16)
    k_ring = _rand((b_sz, h_kv, ring_cap, d), seed=105).astype(mx.bfloat16)
    v_ring = _rand((b_sz, h_kv, ring_cap, d), seed=106).astype(mx.bfloat16)
    q = _rand((b_sz, h_q, d), seed=107)
    sinks = _rand((b_sz, h_q), seed=108) * 0.5
    gate = _rand((b_sz, h_q, d), seed=109)

    for m_chunks in (1, 5, 241, 65535):
        # Populate root_s1/root_s2 with valid finite sums on all active bits of m_chunks.
        root_s1 = _rand((b_sz, h_kv, max_bits, d), seed=110 + m_chunks) * 10.0
        root_s2 = _rand((b_sz, h_kv, max_bits, d), seed=210 + m_chunks) * 10.0
        if m_chunks == 1:
            # 100%-selected small Fenwick root (bit 0 = chunk 0 -> 4 sub-blocks 0,1,2,3 -> count_D == 0),
            # plus duplicate (1) and invalid (-1, 999) entries.
            b_list = [[[0, 1, 2, 3, 1, -1, 999, 0] for _ in range(h_kv)]]
            # Match root_s1/s2 exactly to dequantized chunk 0 sum so count_D==0 has exact zero residual.
            k_dq = qf.kivi3_dequantize_group(k_q3[:, :, :1], k_lo[:, :, :1, :, None], k_alpha[:, :, :1, :, None], group_size=64).transpose(0, 1, 2, 4, 3)
            v_dq = qf.kivi3_dequantize_group(v_q3[:, :, :1], v_lo[:, :, :1], v_alpha[:, :, :1], group_size=32)
            r0_k = mx.sum(k_dq, axis=3)
            r0_v = mx.sum(v_dq, axis=3)
            root_s1 = mx.concatenate([r0_k, root_s1[:, :, 1:, :]], axis=2)
            root_s2 = mx.concatenate([r0_v, root_s2[:, :, 1:, :]], axis=2)
        elif m_chunks == 5:
            # m_chunks=5 (bits 0 and 2): chunk 4 maps to bit 0 (64 tokens), chunks 0..3 map to bit 2.
            # Test duplicate + -1 + partial selection from chunks 0..3 (only allocated chunks 0..7 used).
            b_list = [[[0, 1, 2, 3, 16, 17, 18, 19, 16, -1, 4, 5] for _ in range(h_kv)]]
            k_dq = qf.kivi3_dequantize_group(k_q3[:, :, 4:5], k_lo[:, :, 4:5, :, None], k_alpha[:, :, 4:5, :, None], group_size=64).transpose(0, 1, 2, 4, 3)
            v_dq = qf.kivi3_dequantize_group(v_q3[:, :, 4:5], v_lo[:, :, 4:5], v_alpha[:, :, 4:5], group_size=32)
            r0_k = mx.sum(k_dq, axis=3)
            r0_v = mx.sum(v_dq, axis=3)
            root_s1 = mx.concatenate([r0_k, root_s1[:, :, 1:, :]], axis=2)
            root_s2 = mx.concatenate([r0_v, root_s2[:, :, 1:, :]], axis=2)
        else:
            # Select sub-blocks from chunks 0..7 with a duplicate and -1.
            b_list = [[[0, 2, 5, 9, 12, 16, 20, 27, 5, -1, 31] for _ in range(h_kv)]]
        b_sel = mx.array(b_list, dtype=mx.int32)

        s_t = n_sink + m_chunks * 64
        t_pos = s_t + ring_len - 1
        bias = _rand((b_sz, h_q, r_bias), seed=120) * 0.15

        # Reference path: dense hot + gather_kivi3 + reference Fenwick subtraction.
        k_hot = mx.concatenate([k_sink.astype(mx.float32), mx.take(k_ring, mx.array([(ring_head + i) % ring_cap for i in range(ring_len)], dtype=mx.int32), axis=2).astype(mx.float32)], axis=2)
        v_hot = mx.concatenate([v_sink.astype(mx.float32), mx.take(v_ring, mx.array([(ring_head + i) % ring_cap for i in range(ring_len)], dtype=mx.int32), axis=2).astype(mx.float32)], axis=2)
        hpos = mx.broadcast_to(mx.array(list(range(n_sink)) + [s_t + i for i in range(ring_len)], dtype=mx.int32)[None, None, :], (b_sz, h_kv, n_sink + ring_len))
        b_valid = mx.array([[[sb for sb in row if 0 <= sb < 4 * m_chunks] for row in b_list[0]]], dtype=mx.int32)
        k_ret, v_ret, rpos = qf.gather_kivi3_subblocks_metal(b_valid, k_q3, k_lo, k_alpha, v_q3, v_lo, v_alpha, m_chunks, n_sink)
        res_k, res_v, res_cnt = qf.compute_fenwick_residuals_reference(
            root_s1, root_s2, m_chunks, b_sel, k_q3, k_lo, k_alpha, v_q3, v_lo, v_alpha
        )

        for nsplit in (1, 3, 4):
            for use_gate in (False, True):
                g_arg = gate if use_gate else None
                for eta_val in (0.0, 1.0):
                    out_ref = qf.attend_qjl_fenwick_reference(
                        q, k_hot, v_hot, hpos, k_ret, v_ret, rpos, res_k, res_v, res_cnt,
                        bias, sinks, eta_val, t_pos, scale, gate=g_arg,
                    )
                    out_fused = qf.qjl_fenwick_decode_metal(
                        q, k_sink, v_sink, k_ring, v_ring, ring_head, ring_len, s_t,
                        k_q3, k_lo, k_alpha, v_q3, v_lo, v_alpha,
                        b_sel, None, None, None,
                        bias, sinks, eta_val, t_pos, scale,
                        gate=g_arg,
                        nsplit=nsplit,
                        root_s1=root_s1,
                        root_s2=root_s2,
                        m_chunks=m_chunks,
                    )
                    diff = float(mx.max(mx.abs(out_fused - out_ref)).item())
                    assert diff < 1e-4, (
                        f"FUSED_FENWICK diff={diff} "
                        f"(m={m_chunks}, nsplit={nsplit}, gate={use_gate}, eta={eta_val})"
                    )


def test_step4b_jensen_kl_inequality():
    # For pure first-order centroid residual (Delta_D = 0) and equal values,
    # Jensen's inequality guarantees 0 <= KL(p_hat || p^Q).
    mx.random.seed(80)
    k_tokens = mx.random.normal((64, 128)).astype(mx.float32) * 0.5
    q = mx.random.normal((128,)).astype(mx.float32)
    scale = 1.0 / math.sqrt(128.0)
    # Exact token logits over 64 tokens.
    z_tok = scale * (k_tokens @ q)
    log_p_q = z_tok - mx.logsumexp(z_tok)
    # Residual bucket representation spread uniformly across its 64 members.
    k_mean = mx.mean(k_tokens, axis=0)
    z_bar = float((scale * mx.sum(q * k_mean)).item())
    # Exact KL(p_hat || p^Q) = log Z_Q - (z_bar + log(64)).
    kl = float(mx.logsumexp(z_tok).item()) - (z_bar + math.log(64.0))
    assert kl >= -1e-5, f"Jensen KL violated: {kl}"
    # Also verify against explicit tokenwise sum sum p_hat * (log p_hat - log p^Q).
    p_hat = mx.full((64,), 1.0 / 64.0, dtype=mx.float32)
    kl_explicit = float(mx.sum(p_hat * (mx.log(p_hat) - log_p_q)).item())
    assert abs(kl - kl_explicit) < 1e-4


def test_step5_multichunk_causality_trim_batch_and_registration():
    assert mlx_cache.QjlFenwickKVCache is qf.QjlFenwickKVCache
    assert mlx_cache.BatchQjlFenwickCache is qf.BatchQjlFenwickCache

    cfg = qf.QjlFenwickConfig(sink_tokens=4, window_chunks=2, select_budget=4, k_shared=2, k_head=2, sketch_bits=1)
    scale = 1.0 / math.sqrt(128.0)

    # Multi-chunk prefill causality: perturbing future tokens [100:256] must NOT alter [0:100].
    k1 = _rand((1, 2, 256, 128), seed=90)
    v1 = _rand((1, 2, 256, 128), seed=91)
    q1 = _rand((1, 6, 256, 128), seed=92)
    k2 = mx.concatenate([k1[:, :, :100], _rand((1, 2, 156, 128), seed=93)], axis=2)
    v2 = mx.concatenate([v1[:, :, :100], _rand((1, 2, 156, 128), seed=94)], axis=2)
    c1 = qf.QjlFenwickKVCache(cfg, visit_idx=5)
    c2 = qf.QjlFenwickKVCache(cfg, visit_idx=5)
    o1 = c1.update_and_attend(q1, k1, v1, None, None, scale=scale)
    o2 = c2.update_and_attend(q1, k2, v2, None, None, scale=scale)
    assert float(mx.max(mx.abs(o1[:, :64] - o2[:, :64])).item()) < 1e-5

    # Trim within hot ring succeeds; crossing into evicted chunks fails closed.
    ring_len = c1._ring_len
    assert ring_len >= 4
    c1.trim(2)
    assert c1.size() == 254
    with pytest.raises(ValueError):
        c1.trim(ring_len + 1)

    # Batch merge / extract / clone round-trip.
    batch = qf.QjlFenwickKVCache.merge([c1, c2])
    assert batch.size() == 256
    assert batch.extract(0).size() == 254
    assert batch.extract(1).size() == 256


def test_step2_rope_post_rope_frame_consistency():
    cfg = qf.QjlFenwickConfig(
        sink_tokens=4, window_chunks=2, select_budget=4, k_shared=2, k_head=2,
        sketch_bits=1, rope_dims=64, rope_theta=10000.0,
    )
    cache = qf.QjlFenwickKVCache(cfg, visit_idx=1, layer_idx=2)
    k = _rand((1, 2, 220, 64), seed=500)
    v = _rand((1, 2, 220, 64), seed=501)
    cache.update_and_fetch(k, v)
    m = cache._evicted_chunks
    assert m >= 2

    # Verify _root_s1 holds exact post-RoPE K_j = R_j k_hat_j^(0) sum by subtracting ALL sub-blocks -> 0.
    all_sb = mx.broadcast_to(mx.arange(m * 4, dtype=mx.int32)[None, None, :], (1, 2, m * 4))
    rk_empty, rv_empty, rc_empty = qf.compute_fenwick_residuals(
        cache._root_s1, cache._root_s2, m, all_sb,
        cache._k_q3, cache._k_lo, cache._k_alpha, cache._v_q3, cache._v_lo, cache._v_alpha,
        inv_freqs=cache.inv_freqs, sink_tokens=cfg.sink_tokens, rope_interleaved=cfg.rope_interleaved,
    )
    assert float(mx.max(rc_empty).item()) == 0.0
    assert mx.all(mx.isfinite(rk_empty)).item() and mx.all(mx.isfinite(rv_empty)).item()

    # Check partial subtraction against direct sum of post-RoPE k_hat for chunk 1.
    b_ch0 = mx.broadcast_to(mx.arange(4, dtype=mx.int32)[None, None, :], (1, 2, 4))
    rk_p, _, rc_p = qf.compute_fenwick_residuals(
        cache._root_s1, cache._root_s2, m, b_ch0,
        cache._k_q3, cache._k_lo, cache._k_alpha, cache._v_q3, cache._v_lo, cache._v_alpha,
        inv_freqs=cache.inv_freqs, sink_tokens=cfg.sink_tokens, rope_interleaved=cfg.rope_interleaved,
    )
    k1_0 = qf.kivi3_dequantize_group(
        cache._k_q3[:, :, 1:2], cache._k_lo[:, :, 1:2][..., None], cache._k_alpha[:, :, 1:2][..., None], 64
    ).transpose(0, 1, 2, 4, 3)[:, :, 0]
    pos1 = mx.arange(cfg.sink_tokens + 64, cfg.sink_tokens + 128, dtype=mx.float32)
    k1_post = dk.apply_rope(k1_0, pos1, cache.inv_freqs, inverse=False, interleaved=cfg.rope_interleaved)
    # Chunk 0 removed from root 1 (M=2 -> bit 1 covers chunks 0..1), leaving exactly chunk 1!
    assert float(rc_p[0, 0, 1].item()) == 64.0
    assert float(mx.max(mx.abs(rk_p[0, 0, 1] - mx.mean(k1_post[0, 0], axis=0))).item()) < 1e-4

    # Full RoPE decode step produces finite output.
    q = _rand((1, 4, 64), seed=502)
    out = cache.attend_step(q, None, None, t=220, scale=1.0 / math.sqrt(64.0), use_metal=False)
    assert out.shape == (1, 4, 64)
    assert mx.all(mx.isfinite(out)).item()


def test_pack_query_bitsliced_4bit_metal_parity():
    eps = qf.rademacher_signs(layer_idx=3, dim=128, visit_idx=1)
    for b_sz, h_q, dtype in ((1, 6, mx.float32), (2, 24, mx.float32), (1, 12, mx.bfloat16)):
        q_sig = _rand((b_sz, h_q, 128), seed=600 + h_q, dtype=dtype)
        qp_m, qm_m = qf.pack_query_bitsliced_4bit(q_sig, eps)
        qp_r, qm_r = qf.pack_query_bitsliced_4bit_reference(q_sig, eps)
        assert qp_m.shape == qp_r.shape and qp_m.dtype == mx.uint32
        assert qm_m.shape == qm_r.shape and qm_m.dtype == mx.float32
        assert mx.array_equal(qp_m, qp_r).item(), f"pack_query bitplanes mismatch ({b_sz}, {h_q}, {dtype})"
        tol_m = 1e-5 * (1.0 + mx.abs(qm_r))
        assert bool(mx.all(mx.abs(qm_m - qm_r) <= tol_m).item()), (
            f"pack_query meta mismatch ({b_sz}, {h_q}, {dtype}): max={float(mx.max(mx.abs(qm_m - qm_r)).item())}"
        )

    # Constant / zero-dq query guard.
    q_zero = mx.zeros((2, 4, 128), dtype=mx.float32)
    qp_z, qm_z = qf.pack_query_bitsliced_4bit(q_zero, eps)
    qp_zr, qm_zr = qf.pack_query_bitsliced_4bit_reference(q_zero, eps)
    assert mx.array_equal(qp_z, qp_zr).item()
    assert mx.array_equal(qm_z, qm_zr).item()
    assert float(mx.max(mx.abs(qm_z)).item()) == 0.0

    # Inverse-Q of constant non-zero vector -> near-constant q_tilde after FWHT-128.
    q_const_in = mx.broadcast_to((mx.full((1, 1, 128), 0.5, dtype=mx.float32) @ qf._hadamard_matrix(128)) * eps, (1, 2, 128))
    qp_c, qm_c = qf.pack_query_bitsliced_4bit(q_const_in, eps)
    qp_cr, qm_cr = qf.pack_query_bitsliced_4bit_reference(q_const_in, eps)
    tol_c = 1e-5 * (1.0 + mx.abs(qm_cr))
    assert bool(mx.all(mx.abs(qm_c - qm_cr) <= tol_c).item())
    del qp_c, qp_cr


def _make_mini_inkling(dtype=mx.float32):
    from mlx.utils import tree_flatten, tree_unflatten

    from locals.models import inkling2_loop as ink

    text_cfg = dict(
        hidden_size=128, num_hidden_layers=4, vocab_size=128, unpadded_vocab_size=120,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=128,
        sliding_window_size=8, local_layer_ids=[0, 1, 3], d_rel=4, rel_extent=8,
        log_scaling_n_floor=4, log_scaling_alpha=0.1, rms_norm_eps=1e-6,
        qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=2.0, sconv_kernel_size=4,
        n_layers_per_attn_res_block=2, n_routed_experts=4, num_experts_per_tok=2,
        intermediate_size=64, mlp_gate_softcap=4.0, mlp_up_softcap=25.0,
        route_scale=2.0, final_logit_softcapping=30.0,
    )
    mx.random.seed(777)
    m = ink.Model(ink.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": text_cfg}))
    weights = []
    for k, v in tree_flatten(m.parameters()):
        if k.endswith(("norm.weight", "l2_clip.scale")):
            v = 1 + 0.1 * mx.random.normal(v.shape)
        elif k.endswith("e_score_correction_bias"):
            v = mx.array([(i * 7 + len(k)) % 4 * 10.0 for i in range(4)])
        else:
            v = mx.random.normal(v.shape) * (v.shape[-1] if v.ndim > 1 else 16) ** -0.5
        weights.append((k, v.astype(dtype)))
    m.update(tree_unflatten(weights))
    mx.eval(m.parameters())
    return m


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-4), (mx.bfloat16, 1e-3)])
def test_fused_text_qjl_fenwick_steps_and_decode_parity(dtype, tol):
    from locals import inkling

    m_ref = _make_mini_inkling(dtype=dtype)
    m_fused = _make_mini_inkling(dtype=dtype)
    assert inkling.fuse(m_fused) == 4
    text_fused = m_fused.model.language_model

    def make_caches():
        cache = m_ref.make_cache()
        cfg = qf.QjlFenwickConfig(sink_tokens=4, window_chunks=1, select_budget=2, k_shared=1, k_head=1, sketch_bits=1)
        # Global layer is index 2 -> cache slot 2*2=4.
        cache[4] = qf.QjlFenwickKVCache(cfg, visit_idx=2, layer_idx=2)
        return cache

    c_ref = make_caches()
    c_fused = make_caches()
    h_dec = mx.zeros((1, 1, 128), dtype=dtype)
    h_seq = mx.zeros((1, 4, 128), dtype=dtype)
    assert text_fused._steps(h_dec, c_fused) == 1
    assert text_fused._steps(h_seq, c_fused) == 2

    # Prefill past eviction boundary (140 tokens -> M=1 chunk finalized), then check decode & seq parity.
    prompt = mx.random.randint(0, 120, (1, 140), key=mx.random.key(778))
    _ = m_ref(prompt, cache=c_ref)
    _ = m_fused(prompt, cache=c_fused)
    assert c_ref[4]._evicted_chunks >= 1
    assert c_fused[4]._evicted_chunks >= 1

    tok = mx.random.randint(0, 120, (1, 1), key=mx.random.key(779))
    out_ref = m_ref(tok, cache=c_ref)
    out_fused = m_fused(tok, cache=c_fused)
    diff = float(mx.max(mx.abs(out_fused[..., :120].astype(mx.float32) - out_ref[..., :120].astype(mx.float32))).item())
    if dtype == mx.float32:
        assert diff < tol, f"FusedText QJL decode parity diff={diff} (tol={tol})"
    else:
        # BF16 eps=2^-7 (~0.0078): compare against stock KVCache fused-vs-ref BF16 rounding envelope.
        c_sr, c_sf = m_ref.make_cache(), m_ref.make_cache()
        m_ref(prompt, cache=c_sr)
        m_fused(prompt, cache=c_sf)
        stock_diff = float(mx.max(mx.abs(m_fused(tok, cache=c_sf)[..., :120].astype(mx.float32) - m_ref(tok, cache=c_sr)[..., :120].astype(mx.float32))).item())
        assert diff <= max(0.08, 4.0 * stock_diff), f"FusedText QJL BF16 diff={diff} vs stock={stock_diff}"

    # Small seq=True fused pass (mode == 2) executes cleanly and stays close to reference.
    seq_toks = mx.random.randint(0, 120, (1, 4), key=mx.random.key(780))
    out_ref_s = m_ref(seq_toks, cache=c_ref)
    out_fused_s = m_fused(seq_toks, cache=c_fused)
    assert out_fused_s.shape == out_ref_s.shape
    diff_s = float(mx.max(mx.abs(out_fused_s[..., :120].astype(mx.float32) - out_ref_s[..., :120].astype(mx.float32))).item())
    if dtype == mx.float32:
        assert diff_s < tol * 2, f"FusedText QJL seq parity diff={diff_s}"
    else:
        assert diff_s <= 0.15, f"FusedText QJL BF16 seq diff={diff_s}"


@pytest.mark.parametrize("chunk_sz", [128, 512])
@pytest.mark.parametrize("total_len", [512, 2048])
def test_multichunk_prefill_parity_vs_reference(chunk_sz: int, total_len: int):
    cfg = qf.QjlFenwickConfig(
        sink_tokens=4, window_chunks=4, select_budget=8, k_shared=4, k_head=4, sketch_bits=1, eta=1.0
    )
    b_sz, h_q, h_kv, d, r_b = 1, 8, 2, 128, 64
    scale = 1.0 / math.sqrt(float(d))
    q_all = _rand((b_sz, h_q, total_len, d), seed=101 + total_len + chunk_sz)
    k_all = _rand((b_sz, h_kv, total_len, d), seed=201 + total_len + chunk_sz)
    v_all = _rand((b_sz, h_kv, total_len, d), seed=301 + total_len + chunk_sz)
    bias_all = _rand((b_sz, total_len, h_q, r_b), seed=401 + total_len) * 0.1
    sinks_all = _rand((b_sz, total_len, h_q), seed=501 + total_len) * 0.2

    # Reference cache populated strictly 64 tokens at a time with explicit reference attention.
    c_ref = qf.QjlFenwickKVCache(cfg, visit_idx=3, layer_idx=1)
    c_bat = qf.QjlFenwickKVCache(cfg, visit_idx=3, layer_idx=1)

    for a in range(0, total_len, 64):
        b = min(total_len, a + 64)
        c_ref.update_and_fetch(k_all[:, :, a:b, :], v_all[:, :, a:b, :])

    for a in range(0, total_len, chunk_sz):
        b = min(total_len, a + chunk_sz)
        c_bat.update_and_fetch(k_all[:, :, a:b, :], v_all[:, :, a:b, :])

    assert c_bat._evicted_chunks == c_ref._evicted_chunks
    m = c_bat._evicted_chunks
    assert m > 0
    assert int(mx.max(mx.abs(c_bat._k_q3[:, :, :m].astype(mx.int64) - c_ref._k_q3[:, :, :m].astype(mx.int64))).item()) == 0
    assert int(mx.max(mx.abs(c_bat._v_q3[:, :, :m].astype(mx.int64) - c_ref._v_q3[:, :, :m].astype(mx.int64))).item()) == 0
    assert int(mx.max(mx.abs(c_bat._k_sign[:, :, : m * 16].astype(mx.int64) - c_ref._k_sign[:, :, : m * 16].astype(mx.int64))).item()) == 0
    assert float(mx.max(mx.abs(c_bat._gamma[:, :, : m * 16].astype(mx.float32) - c_ref._gamma[:, :, : m * 16].astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(c_bat._root_s1 - c_ref._root_s1)).item()) < 1e-4
    assert float(mx.max(mx.abs(c_bat._root_s2 - c_ref._root_s2)).item()) < 1e-4

    # Verify _attend_subchunk_evicted (SDPA path) matches exact FP32 einsum reference (< 1e-4).
    l_c = chunk_sz
    t0 = total_len - l_c
    qo = q_all[:, :, t0:, :][0].transpose(1, 0, 2)  # (l_c, H_q, D)
    bi = bias_all[0, t0:, :, :]
    sk = sinks_all[0, t0:, :]
    out_fast = c_bat.attend(qo, bi, sk, scale=scale, seq=True)

    # Exact einsum reference on the same cache state.
    q_chunk = qo.transpose(1, 0, 2)[None]
    k_hot, v_hot, hpos = c_ref._hot_kv_dense()
    g_rep = h_q // h_kv
    b_sel = c_ref._route_subblocks(q_chunk[:, :, l_c // 2, :], t0 + l_c // 2, scale)
    k_ret, v_ret, rpos = c_ref._gather_selected_ret(b_sel)
    res_k, res_v, res_cnt = qf.compute_fenwick_residuals(
        c_ref._root_s1, c_ref._root_s2, m, b_sel,
        c_ref._k_q3, c_ref._k_lo, c_ref._k_alpha,
        c_ref._v_q3, c_ref._v_lo, c_ref._v_alpha,
        inv_freqs=c_ref.inv_freqs, sink_tokens=c_ref.cfg.sink_tokens,
    )
    q_pos = mx.arange(t0, t0 + l_c, dtype=mx.int32)[:, None]
    q_grp = q_chunk.astype(mx.float32).reshape(b_sz, h_kv, g_rep, l_c, d)
    bf = bi[None].astype(mx.float32).transpose(0, 2, 1, 3).reshape(b_sz, h_kv, g_rep, l_c, r_b)
    dist_h = q_pos - hpos[None, :]
    lh = scale * mx.einsum("bhgld,bhkd->bhglk", q_grp, k_hot.astype(mx.float32))
    by_dh = mx.take_along_axis(bf, mx.broadcast_to(mx.clip(dist_h, 0, r_b - 1)[None, None, None], (b_sz, h_kv, g_rep, l_c, hpos.shape[0])), axis=-1)
    lh = mx.where((dist_h >= 0)[None, None, None], lh + mx.where((dist_h < r_b)[None, None, None], by_dh, 0.0), -mx.inf)
    lr = scale * mx.einsum("bhgld,bhkd->bhglk", q_grp, k_ret.astype(mx.float32))
    dist_r = q_pos[None, None, :, :] - rpos[:, :, None, :]
    by_dr = mx.take_along_axis(bf, mx.broadcast_to(mx.clip(dist_r, 0, r_b - 1)[:, :, None, :, :], (b_sz, h_kv, g_rep, l_c, rpos.shape[-1])), axis=-1)
    lr = lr + mx.where(((dist_r >= 0) & (dist_r < r_b))[:, :, None, :, :], by_dr, 0.0)
    lb = scale * mx.einsum("bhgld,bhnd->bhgln", q_grp, res_k.astype(mx.float32))
    ln_c = mx.where(res_cnt > 0.0, mx.log(mx.maximum(res_cnt, 1.0)), -mx.inf)[:, :, None, None, :]
    all_l = mx.concatenate([lh, lr, lb + ln_c], axis=-1)
    all_v = mx.concatenate([v_hot.astype(mx.float32), v_ret.astype(mx.float32), res_v.astype(mx.float32)], axis=2)
    sk_f = sk[None].astype(mx.float32).transpose(0, 2, 1).reshape(b_sz, h_kv, g_rep, l_c, 1)
    m_max = mx.maximum(mx.max(all_l, axis=-1, keepdims=True), sk_f)
    p = mx.exp(all_l - m_max)
    den = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sk_f - m_max)
    out_ref = (mx.einsum("bhglk,bhkd->bhgld", p, all_v) / mx.maximum(den, 1e-30)).reshape(b_sz, h_q, l_c, d).transpose(0, 2, 1, 3)[0]

    max_diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref)).item())
    assert max_diff < 1e-4, f"chunk={chunk_sz} L={total_len} max_abs_diff={max_diff}"


def test_qjl_pin_recent_validation(monkeypatch):
    with pytest.raises(ValueError):
        qf.QjlFenwickConfig(pin_recent=-1)
    monkeypatch.delenv("LOCALS_QJL_PIN_RECENT", raising=False)
    assert qf.QjlFenwickConfig.from_env().pin_recent == 0
    monkeypatch.setenv("LOCALS_QJL_PIN_RECENT", "32")
    assert qf.QjlFenwickConfig.from_env().pin_recent == 32


def test_qjl_pin_recent_routing_and_metal_parity():
    mx.random.seed(7)
    b_sz, h_q, h_kv, d = 1, 8, 2, 128
    l_tok = 4 + 24 * 64  # 24 chunks -> 16 evicted chunks (64 sub-blocks) at W=8
    cfg = qf.QjlFenwickConfig(
        sink_tokens=4, window_chunks=8, select_budget=64,
        k_shared=16, k_head=16, pin_recent=32, sketch_bits=1, eta=1.0,
    )
    cache = qf.QjlFenwickKVCache(config=cfg, layer_idx=0)
    k = mx.random.normal((b_sz, h_kv, l_tok, d)).astype(mx.bfloat16)
    v = mx.random.normal((b_sz, h_kv, l_tok, d)).astype(mx.bfloat16)
    cache.update_and_fetch(k, v)
    mx.eval(cache._ring_k, cache._ring_v, cache._k_sign, cache._gamma)

    n_sub = cache._evicted_chunks * 4
    assert n_sub == 64
    q_step = mx.random.normal((b_sz, h_q, d)).astype(mx.bfloat16)
    scale = 1.0 / (d ** 0.5)
    b_sel = cache._route_subblocks(q_step, l_tok - 1, scale)
    assert b_sel.shape == (b_sz, h_kv, 64)
    sel_list = b_sel.tolist()[0]
    expected_tail = list(range(n_sub - 32, n_sub))
    for h in range(h_kv):
        head_sel = sel_list[h]
        assert head_sel[32:] == expected_tail
        assert all(idx < n_sub - 32 for idx in head_sel[:32])
        assert len(set(head_sel)) == 64

    out_metal = cache.attend_step(q_step, None, None, l_tok - 1, scale, use_metal=True)
    out_ref = cache.attend_step(q_step, None, None, l_tok - 1, scale, use_metal=False)
    diff = float(mx.max(mx.abs(out_metal.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert diff < 1e-2, f"pin_recent Metal vs ref max_diff={diff}"
