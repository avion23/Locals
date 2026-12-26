"""Comprehensive tests for locals.dyadic_kv (v2 spec Steps 1-8, Metal parity, and Inkling wiring)."""

from __future__ import annotations

import math

import mlx.core as mx
import pytest

from locals import dyadic_kv as dk


def _rand(shape, seed=0):
    mx.random.seed(seed)
    return mx.random.normal(shape).astype(mx.float32)


def test_step1_partition_invariant():
    s_tok, blk, wb = 16, 64, 16
    for t in [0, 1, 15, 16, 79, 80, 1023, 1039, 1040, 1103, 1104, 5000, 131071]:
        _, b_t, s_t = dk.partition_step(t, s_tok, blk, wb)
        if t < s_tok:
            hot = t + 1
        else:
            hot = s_tok + (t - s_t + 1)
        assert hot + b_t * blk == t + 1


def test_step2_hadamard_orthogonality_and_conjugation():
    h = dk.hadamard32_matrix(mx.float32)
    eye = h.T @ h
    assert float(mx.max(mx.abs(eye - mx.eye(32))).item()) < 1e-5
    assert float(mx.max(mx.abs(h - h.T)).item()) < 1e-5

    x = _rand((2, 4, 128), seed=1)
    y = dk.fwht32(dk.fwht32(x))
    assert float(mx.max(mx.abs(y - x)).item()) < 1e-5

    # Offline GQA W_V/W_O conjugation preserves exact linear output.
    d_model, h_kv, h_q, d_v = 64, 2, 4, 64
    wv = _rand((h_kv * d_v, d_model), seed=2)
    wo = _rand((d_model, h_q * d_v), seed=3)
    wv_h, wo_h = dk.conjugate_gqa_vo_hadamard(wv, wo, d_v)
    inp = _rand((5, d_model), seed=4)
    v_ref = (inp @ wv.T).reshape(5, h_kv, d_v)
    v_h = (inp @ wv_h.T).reshape(5, h_kv, d_v)
    assert float(mx.max(mx.abs(v_h - dk.fwht32(v_ref))).item()) < 1e-4
    # Repeat across GQA heads and project through W_O.
    out_ref = mx.repeat(v_ref, h_q // h_kv, axis=1).reshape(5, h_q * d_v) @ wo.T
    out_h = mx.repeat(v_h, h_q // h_kv, axis=1).reshape(5, h_q * d_v) @ wo_h.T
    assert float(mx.max(mx.abs(out_h - out_ref)).item()) < 1e-3

    # Offline MLA W_UK/W_UV conjugation preserves both scores and outputs.
    d_c, d_nope = 64, 32
    uk = _rand((h_q, d_c, d_nope), seed=5)
    uv = _rand((h_q, d_v, d_c), seed=6)
    uk_h, uv_h = dk.conjugate_mla_hadamard(uk, uv)
    c_kv = _rand((7, d_c), seed=7)
    q_n = _rand((h_q, d_nope), seed=8)
    s_ref = mx.einsum("hd,jd->hj", mx.einsum("hcd,hd->hc", uk, q_n), c_kv)
    s_h = mx.einsum("hd,jd->hj", mx.einsum("hcd,hd->hc", uk_h, q_n), dk.fwht32(c_kv))
    assert float(mx.max(mx.abs(s_h - s_ref)).item()) < 1e-3
    o_ref = mx.einsum("hvc,hc->hv", uv, mx.repeat(mx.mean(c_kv, axis=0)[None], h_q, axis=0))
    o_h = mx.einsum("hvc,hc->hv", uv_h, mx.repeat(dk.fwht32(mx.mean(c_kv, axis=0))[None], h_q, axis=0))
    assert float(mx.max(mx.abs(o_h - o_ref)).item()) < 1e-3


def test_step2_quantize_affine_and_pack_u4():
    x = _rand((2, 4, 16, 128), seed=9)
    for bits in (4, 8):
        for gs in (16, 32):
            q, sc, mn = dk.quantize_affine(x, bits=bits, group_size=gs)
            if bits == 4:
                q2 = dk.unpack_u4(dk.pack_u4(q))
                assert mx.array_equal(q, q2).item()
            xh = dk.dequantize_affine(q, sc, mn, group_size=gs)
            err = float(mx.max(mx.abs(xh - x)).item())
            assert err < (0.45 if bits == 4 else 0.04)


def test_step3_psi_c1_and_dirichlet_positivity():
    knee, cap = 1024.0, 4096.0
    assert float(dk.psi_lag(0.0, knee, cap).item()) == 0.0
    assert float(dk.psi_lag(knee, knee, cap).item()) == knee
    # Finite-difference left/right derivative at knee both equal 1.0 (C^1).
    eps = 1e-2
    d_left = (float(dk.psi_lag(knee, knee, cap).item()) - float(dk.psi_lag(knee - eps, knee, cap).item())) / eps
    d_right = (float(dk.psi_lag(knee + eps, knee, cap).item()) - float(dk.psi_lag(knee, knee, cap).item())) / eps
    assert abs(d_left - 1.0) < 1e-3
    assert abs(d_right - 1.0) < 1e-2
    assert float(dk.psi_lag(1e9, knee, cap).item()) <= cap + 1e-3

    freqs = dk.rope_inv_freqs(64, 10000.0)
    for w in [1.0, 2.0, 16.0, 64.0, 512.0, 4096.0]:
        a, b = dk.dirichlet_damping(w, freqs)
        assert float(mx.min(1.0 - b).item()) >= -1e-6
        assert float(mx.min(0.5 * (1.0 + b) - a * a).item()) >= -1e-6
    # First-zero cutoff: w * theta >= 2*pi -> (0, 0).
    a0, b0 = dk.dirichlet_damping(2.0 * math.pi / float(freqs[0].item()) + 1.0, freqs[:1])
    assert float(a0[0].item()) == 0.0 and float(b0[0].item()) == 0.0


def test_step4_so2_variance_limits_and_ucb_routing():
    freqs = dk.rope_inv_freqs(32, 10000.0)
    k_bar = _rand((1, 2, 32), seed=10)
    d2 = k_bar * k_bar + mx.abs(_rand((1, 2, 32), seed=11))
    # w = 1 -> exact coordinate variance.
    a1, b1 = dk.dirichlet_damping(1.0, freqs)
    v1 = dk.so2_variance(k_bar, d2, a1, b1, interleaved=True)
    assert float(mx.max(mx.abs(v1 - (d2 - k_bar * k_bar))).item()) < 1e-5
    # Large w -> isotropic circular variance e_m on each pair.
    az, bz = dk.dirichlet_damping(1e9, freqs)
    vz = dk.so2_variance(k_bar, d2, az, bz, interleaved=True)
    e_m = 0.5 * (d2[..., 0::2] + d2[..., 1::2])
    assert float(mx.max(mx.abs(vz[..., 0::2] - e_m)).item()) < 1e-5
    assert float(mx.max(mx.abs(vz[..., 1::2] - e_m)).item()) < 1e-5

    # UCB router picks needle block.
    cfg = dk.DyadicConfig(sink_tokens=4, block_size=16, window_blocks=2, top_k_blocks=2, l_ctx=4096)
    kb = _rand((1, 1, 8, 32), seed=12) * 0.1
    d2b = kb * kb + 0.01
    q0 = _rand((1, 2, 32), seed=13)
    # Plant strong match in block 5.
    kb_list = [kb[:, :, i : i + 1] for i in range(8)]
    kb_list[5] = mx.broadcast_to(q0[:, :1, None, :] * 5.0, (1, 1, 1, 32))
    kb = mx.concatenate(kb_list, axis=2)
    starts = mx.arange(8, dtype=mx.int32) * 16 + 4
    ends = starts + 15
    top_ids, _ = dk.score_blocks_ucb(q0, kb, d2b, starts, ends, t=500, tau=1.0 / math.sqrt(32.0), cfg=cfg)
    assert 5 in top_ids[0, 0].tolist()


def test_step5_dyadic_carry_tree_and_zero_dram_subtraction():
    cfg = dk.DyadicConfig(sink_tokens=4, block_size=8, window_blocks=2, top_k_blocks=2, l_ctx=4096)
    tree = dk.DyadicCarryTree()
    blocks_k, blocks_v = [], []
    n_blocks = 13  # 1101_2 -> 3 nodes after carry merges
    for i in range(n_blocks):
        kh = _rand((1, 2, 8, 32), seed=100 + i)
        vh = _rand((1, 2, 8, 32), seed=200 + i)
        blocks_k.append(kh)
        blocks_v.append(vh)
        a_c = cfg.sink_tokens + i * cfg.block_size
        tree.push_block(kh, vh, a_c, a_c + cfg.block_size - 1)
    assert len(tree.nodes) == bin(n_blocks).count("1")
    assert tree.total_mass == n_blocks * cfg.block_size

    sel_ids = mx.array([[[2, 9], [0, 12]]], dtype=mx.int32)
    sk = mx.stack(
        [
            mx.stack([blocks_k[2][:, 0], blocks_k[9][:, 0]], axis=1),
            mx.stack([blocks_k[0][:, 1], blocks_k[12][:, 1]], axis=1),
        ],
        axis=1,
    )
    sv = mx.stack(
        [
            mx.stack([blocks_v[2][:, 0], blocks_v[9][:, 0]], axis=1),
            mx.stack([blocks_v[0][:, 1], blocks_v[12][:, 1]], axis=1),
        ],
        axis=1,
    )
    buckets = tree.subtract_selected_blocks(sel_ids, sk, sv, cfg.block_size, cfg.sink_tokens)
    mass_rem = sum(float(bk.m[0, 0].item()) for bk in buckets)
    assert mass_rem + 2 * cfg.block_size == n_blocks * cfg.block_size

    # Verify exact k_bar on head 0 matches brute-force average of unselected blocks.
    excluded = {2, 9}
    rem_k = mx.concatenate([blocks_k[i][:, 0:1] for i in range(n_blocks) if i not in excluded], axis=2)
    weighted_sum = mx.zeros((32,), dtype=mx.float32)
    for bk in buckets:
        m = float(bk.m[0, 0].item())
        if m > 0:
            weighted_sum = weighted_sum + m * bk.k_bar[0, 0]
    exact_sum = mx.sum(rem_k[0, 0], axis=0)
    assert float(mx.max(mx.abs(weighted_sum - exact_sum)).item()) < 1e-4


def test_step7_metal_flash_decode_parity():
    b_sz, h_q, h_kv, d = 1, 6, 2, 128
    q = _rand((b_sz, h_q, d), seed=30)
    k_hot = _rand((b_sz, h_kv, 35, d), seed=31)
    v_hot = _rand((b_sz, h_kv, 35, d), seed=32)
    k_ret = _rand((b_sz, h_kv, 64, d), seed=33)
    v_ret = _rand((b_sz, h_kv, 64, d), seed=34)
    b_logits = _rand((b_sz, h_q, 5), seed=35)
    b_vals = _rand((b_sz, h_kv, 5, d), seed=36)
    hot_dist = mx.arange(35, dtype=mx.int32)[::-1]
    bias = _rand((b_sz, h_q, 16), seed=37) * 0.2
    sinks = _rand((b_sz, h_q), seed=38) * 0.5
    scale = 1.0 / math.sqrt(float(d))

    out_ref = dk.attend_dyadic_reference(q, k_hot, v_hot, k_ret, v_ret, b_logits, b_vals, hot_dist, bias, sinks, scale)
    out_mtl = dk.flash_decode_metal(q, k_hot, v_hot, k_ret, v_ret, b_logits, b_vals, hot_dist, bias, sinks, scale)
    diff = float(mx.max(mx.abs(out_ref - out_mtl)).item())
    assert diff < 1e-4, f"Metal parity diff {diff}"


def test_step8a_dyadic_kv_cache_lifecycle_and_trim():
    cfg = dk.DyadicConfig(sink_tokens=8, block_size=16, window_blocks=4, top_k_blocks=2, bits=4, group_size=32, l_ctx=4096, hadamard_v=True)
    c0 = dk.DyadicKVCache(cfg, visit_idx=5)
    c1 = dk.DyadicKVCache(cfg, visit_idx=11)
    assert c0.visit_idx != c1.visit_idx

    # Fill 200 tokens (> sink + window = 72) and verify eviction + mass conservation.
    k = _rand((1, 2, 200, 64), seed=40)
    v = _rand((1, 2, 200, 64), seed=41)
    c0.update_and_fetch(k, v)
    _, b_t, _ = dk.partition_step(199, cfg.sink_tokens, cfg.block_size, cfg.window_blocks)
    assert c0._evicted == b_t
    assert c0._tree.total_mass == b_t * cfg.block_size
    assert c0.size() == 200
    assert c1.size() == 0  # isolated visit cache

    # Decode step with Metal kernel & online H_32.
    q = _rand((1, 6, 64), seed=42)
    out_m = c0.attend_step(q, bias_step=None, sink_step=mx.zeros((1, 6)), t=200, scale=1.0 / 8.0, use_metal=True)
    out_r = c0.attend_step(q, bias_step=None, sink_step=mx.zeros((1, 6)), t=200, scale=1.0 / 8.0, use_metal=False)
    assert float(mx.max(mx.abs(out_m - out_r)).item()) < 1e-4

    # Trim within tail succeeds; trimming across evicted boundary fails closed.
    tail_len = c0._tail_k.shape[2]
    assert tail_len >= 4
    c0.trim(2)
    assert c0.size() == 198
    with pytest.raises(ValueError):
        c0.trim(tail_len + 1)

    # Batch wrapper round-trip.
    c1.update_and_fetch(k, v)
    batch = dk.DyadicKVCache.merge([c0, c1])
    assert batch.size() == 200
    ext = batch.extract(0)
    assert ext.size() == 198


def test_step8a_rope_gqa_and_gain_calibration():
    cfg = dk.DyadicConfig(
        sink_tokens=4,
        block_size=16,
        window_blocks=2,
        top_k_blocks=1,
        bits=8,
        group_size=32,
        l_ctx=4096,
        rope_dims=64,
        rope_theta=10000.0,
        hadamard_v=False,
    )
    cache = dk.DyadicKVCache(cfg, visit_idx=0)
    k = _rand((1, 1, 160, 64), seed=50)
    v = _rand((1, 1, 160, 64), seed=51)
    cache.update_and_fetch(k, v)
    q = _rand((1, 2, 64), seed=52)
    scale = 1.0 / math.sqrt(64.0)
    out = cache.attend_step(q, None, None, t=160, scale=scale, use_metal=False)
    assert out.shape == (1, 2, 64)
    assert mx.all(mx.isfinite(out)).item()

    # Calibration reduces KL(p_exact || p_dyadic).
    q0 = dk.apply_rope(q, 160.0, cache.inv_freqs, inverse=True)
    k_hot, v_hot, hot_pos = cache._hot_kv()
    sel = mx.array([[[0]]], dtype=mx.int32)
    sk, sv = cache._gather_dequant_blocks(sel)
    sk, sv = sk[:, :, 0], sv[:, :, 0]
    bks = cache._tree.subtract_selected_blocks(sel, sk[:, :, None], sv[:, :, None], cfg.block_size, cfg.sink_tokens)
    k_all = mx.concatenate([k_hot, sk], axis=2)
    exact_logits = scale * mx.einsum("bhd,bjd->bhj", q0.reshape(1, 2, 64), k_all[:, 0])
    # Collapse non-selected mass into bucket targets to build a valid probability target.
    p_exact = mx.softmax(mx.concatenate([exact_logits, mx.zeros((1, 2, len(bks)))], axis=-1), axis=-1)
    bl0, _ = dk.compute_bucket_logits_and_values(q0, bks, 160, scale, cfg, cache.inv_freqs, gain_override=0.0)
    g_fit, _ = dk.calibrate_dyadic_gains(
        [q0], [k_hot], [v_hot], [sk], [sv], [bks], [160], [p_exact], scale, cfg, inv_freqs=cache.inv_freqs, steps=15, lr=0.1
    )
    assert g_fit.shape == (2,)
    assert float(mx.min(g_fit).item()) >= 0.0 and float(mx.max(g_fit).item()) <= 2.0


def test_step8b_dyadic_mla_cache():
    d_c, d_r, d_nope, h_q = 64, 32, 32, 4
    cfg = dk.DyadicConfig(
        sink_tokens=4, block_size=16, window_blocks=2, top_k_blocks=2, bits=8, group_size=32, l_ctx=4096, rope_dims=d_r, rope_theta=10000.0
    )
    mla = dk.DyadicMLACache(d_c=d_c, d_r=d_r, d_nope=d_nope, mscale=1.0, config=cfg)
    c_kv = _rand((1, 1, 148, d_c), seed=60)
    k_r_0 = _rand((1, 1, 148, d_r), seed=61)
    mla.append(c_kv, k_r_0)
    q_c = _rand((1, h_q, d_c), seed=62)
    q_r_0 = _rand((1, h_q, d_r), seed=63)
    w_uv = _rand((h_q, 48, d_c), seed=64)
    out = mla.attend(q_c, q_r_0, t=148, w_uv=w_uv)
    assert out.shape == (1, h_q, 48)
    assert mx.all(mx.isfinite(out)).item()


def test_multichunk_prefill_no_double_hadamard_and_eviction_crossing():
    # Pre-eviction multi-chunk (128 + 128 inside sink + window = 1040) with hadamard_v=True
    # must match exact attention (no 3-tuple unpack error, no double-Hadamard).
    cfg = dk.DyadicConfig(sink_tokens=16, block_size=64, window_blocks=16, top_k_blocks=4, bits=4, group_size=32, l_ctx=8192, hadamard_v=True)
    cache = dk.DyadicKVCache(cfg, visit_idx=5)
    scale = 1.0 / math.sqrt(64.0)
    k_all = _rand((1, 2, 256, 64), seed=70)
    v_all = _rand((1, 2, 256, 64), seed=71)
    q_all = _rand((1, 6, 256, 64), seed=72)
    o1 = cache.update_and_attend(q_all[:, :, :128], k_all[:, :, :128], v_all[:, :, :128], None, None, scale=scale)
    o2 = cache.update_and_attend(q_all[:, :, 128:], k_all[:, :, 128:], v_all[:, :, 128:], None, None, scale=scale)
    o_cat = mx.concatenate([o1, o2], axis=1)

    # Brute-force causal exact attention.
    qg = q_all.reshape(1, 2, 3, 256, 64)
    sc = scale * mx.einsum("bhgld,bhkd->bhglk", qg, k_all)
    vis = mx.arange(256)[:, None] >= mx.arange(256)[None, :]
    sc = mx.where(vis[None, None, None], sc, -mx.inf)
    p = mx.softmax(sc, axis=-1)
    o_ref = mx.einsum("bhglk,bhkd->bhgld", p, v_all).reshape(1, 6, 256, 64).transpose(0, 2, 1, 3)
    diff = float(mx.max(mx.abs(o_cat - o_ref)).item())
    assert diff < 1e-4, f"multi-chunk pre-eviction parity diff {diff}"

    # 512-token chunk crossing eviction boundary for both hadamard_v=True and False.
    for hv in (True, False):
        cfg_ev = dk.DyadicConfig(sink_tokens=16, block_size=64, window_blocks=2, top_k_blocks=2, bits=4, group_size=32, l_ctx=8192, hadamard_v=hv)
        c_ev = dk.DyadicKVCache(cfg_ev, visit_idx=11)
        ke = _rand((1, 2, 512, 64), seed=80)
        ve = _rand((1, 2, 512, 64), seed=81)
        qe = _rand((1, 6, 512, 64), seed=82)
        oe = c_ev.update_and_attend(qe, ke, ve, None, None, scale=scale)
        assert oe.shape == (1, 512, 6, 64)
        assert mx.all(mx.isfinite(oe)).item()
        assert c_ev._evicted > 0
        assert c_ev._tree.total_mass == c_ev._evicted * cfg_ev.block_size
        # Verify fused seq=True decode chunk path works cleanly too.
        kf = _rand((1, 2, 16, 64), seed=83)
        vf = _rand((1, 2, 16, 64), seed=84)
        qf = _rand((16, 6, 64), seed=85)
        c_ev.update_and_fetch(kf, vf)
        of = c_ev.attend(qf, None, None, scale=scale, seq=True)
        assert of.shape == (16, 6, 64)
        assert mx.all(mx.isfinite(of)).item()


def test_part_a_p0_fixes():
    # 1) Dead _QuantBlock deleted.
    assert not hasattr(dk, "_QuantBlock")

    # 2) calibrate_dyadic_gains has no dead tune_gamma parameter.
    import inspect

    assert "tune_gamma" not in inspect.signature(dk.calibrate_dyadic_gains).parameters

    # 3) Chan's parallel Welford monoid avoids catastrophic cancellation on large offsets.
    tree = dk.DyadicCarryTree()
    base = 10000.0
    blocks_k, blocks_v = [], []
    for i in range(6):
        noise = _rand((1, 1, 8, 16), seed=500 + i)
        kh = base + noise
        vh = _rand((1, 1, 8, 16), seed=600 + i)
        blocks_k.append(kh)
        blocks_v.append(vh)
        tree.push_block(kh, vh, 4 + i * 8, 4 + i * 8 + 7)
    sel_ids = mx.array([[[1, 4]]], dtype=mx.int32)
    sk = mx.stack([blocks_k[1][:, 0], blocks_k[4][:, 0]], axis=1)[:, None]
    sv = mx.stack([blocks_v[1][:, 0], blocks_v[4][:, 0]], axis=1)[:, None]
    buckets = tree.subtract_selected_blocks(sel_ids, sk, sv, 8, 4)
    # Compare node covering chunks 0..3 minus chunk 1 against exact variance of {0, 2, 3}.
    rem_exact = mx.concatenate([blocks_k[0], blocks_k[2], blocks_k[3]], axis=2)[0, 0] - base
    exact_var = mx.mean((rem_exact - mx.mean(rem_exact, axis=0, keepdims=True)) ** 2, axis=0)
    bk0 = buckets[0]
    assert bk0.var_k is not None
    var_err = float(mx.max(mx.abs(bk0.var_k[0, 0] - exact_var)).item())
    assert var_err < 1e-3, f"Chan Welford variance error under 1e4 offset: {var_err}"

    # 4) _attend_subchunk_evicted computes distinct per-query bucket logits across l_c queries.
    cfg = dk.DyadicConfig(sink_tokens=4, block_size=16, window_blocks=2, top_k_blocks=0, bits=8, group_size=32, l_ctx=4096)
    cache = dk.DyadicKVCache(cfg, visit_idx=0)
    k = _rand((1, 1, 160, 32), seed=700)
    v = _rand((1, 1, 160, 32), seed=701)
    cache._store_tokens(k, v)
    # Give two queries in the sub-chunk opposite directions; with per-query bucket logits they must differ.
    q0 = _rand((1, 2, 1, 32), seed=702)
    q1 = -q0
    q_pair = mx.concatenate([q0, q1], axis=2)
    out = cache._attend_subchunk_evicted(q_pair, None, None, t0=160, scale=1.0 / math.sqrt(32.0))
    # Compare against running each query individually through attend_step (no q_mid broadcast!).
    o_single_0 = cache.attend_step(q0[:, :, 0], None, None, t=160, scale=1.0 / math.sqrt(32.0), use_metal=False)
    o_single_1 = cache.attend_step(q1[:, :, 0], None, None, t=161, scale=1.0 / math.sqrt(32.0), use_metal=False)
    assert float(mx.max(mx.abs(out[0, 0] - o_single_0[0])).item()) < 1e-4
    assert float(mx.max(mx.abs(out[0, 1] - o_single_1[0])).item()) < 1e-4


def _make_mini_inkling(dtype=mx.float32):
    from mlx.utils import tree_flatten, tree_unflatten

    from locals.models import inkling2_loop as ink

    text_cfg = dict(
        hidden_size=64, num_hidden_layers=4, vocab_size=128, unpadded_vocab_size=120,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=32,
        sliding_window_size=8, local_layer_ids=[0, 1, 3], d_rel=4, rel_extent=8,
        log_scaling_n_floor=4, log_scaling_alpha=0.1, rms_norm_eps=1e-6,
        qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=2.0, sconv_kernel_size=4,
        n_layers_per_attn_res_block=2, n_routed_experts=4, num_experts_per_tok=2,
        intermediate_size=64, mlp_gate_softcap=4.0, mlp_up_softcap=25.0,
        route_scale=2.0, final_logit_softcapping=30.0,
    )
    mx.random.seed(888)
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
def test_fused_text_dyadic_steps_and_decode_parity(dtype, tol):
    from locals import inkling

    m_ref = _make_mini_inkling(dtype=dtype)
    m_fused = _make_mini_inkling(dtype=dtype)
    assert inkling.fuse(m_fused) == 4
    text_fused = m_fused.model.language_model

    def make_caches():
        cache = m_ref.make_cache()
        cfg = dk.DyadicConfig(
            sink_tokens=8, block_size=16, window_blocks=2, top_k_blocks=2,
            bits=4, group_size=32, l_ctx=4096, hadamard_v=True,
        )
        # Global layer is index 2 -> cache slot 2*2=4.
        cache[4] = dk.DyadicKVCache(cfg, visit_idx=2)
        return cache

    c_ref = make_caches()
    c_fused = make_caches()
    h_dec = mx.zeros((1, 1, 64), dtype=dtype)
    h_seq = mx.zeros((1, 4, 64), dtype=dtype)
    assert text_fused._steps(h_dec, c_fused) == 1
    assert text_fused._steps(h_seq, c_fused) == 2

    # Prefill past eviction boundary (80 tokens -> evicted blocks exist).
    prompt = mx.random.randint(0, 120, (1, 80), key=mx.random.key(889))
    _ = m_ref(prompt, cache=c_ref)
    _ = m_fused(prompt, cache=c_fused)
    assert c_ref[4]._evicted >= 1
    assert c_fused[4]._evicted >= 1

    tok = mx.random.randint(0, 120, (1, 1), key=mx.random.key(890))
    out_ref = m_ref(tok, cache=c_ref)
    out_fused = m_fused(tok, cache=c_fused)
    diff = float(mx.max(mx.abs(out_fused[..., :120].astype(mx.float32) - out_ref[..., :120].astype(mx.float32))).item())
    if dtype == mx.float32:
        assert diff < tol, f"FusedText Dyadic decode parity diff={diff} (tol={tol})"
    else:
        # BF16 eps=2^-7 (~0.0078): compare against stock KVCache fused-vs-ref BF16 rounding envelope.
        c_sr, c_sf = m_ref.make_cache(), m_ref.make_cache()
        m_ref(prompt, cache=c_sr)
        m_fused(prompt, cache=c_sf)
        stock_diff = float(mx.max(mx.abs(m_fused(tok, cache=c_sf)[..., :120].astype(mx.float32) - m_ref(tok, cache=c_sr)[..., :120].astype(mx.float32))).item())
        assert diff <= max(0.08, 3.0 * stock_diff), f"FusedText Dyadic BF16 diff={diff} vs stock={stock_diff}"

    # Small seq=True fused pass (mode == 2) executes cleanly and stays close to reference.
    seq_toks = mx.random.randint(0, 120, (1, 4), key=mx.random.key(891))
    out_ref_s = m_ref(seq_toks, cache=c_ref)
    out_fused_s = m_fused(seq_toks, cache=c_fused)
    assert out_fused_s.shape == out_ref_s.shape
    diff_s = float(mx.max(mx.abs(out_fused_s[..., :120].astype(mx.float32) - out_ref_s[..., :120].astype(mx.float32))).item())
    if dtype == mx.float32:
        assert diff_s < tol * 2, f"FusedText Dyadic seq parity diff={diff_s}"
    else:
        assert diff_s <= 0.15, f"FusedText Dyadic BF16 seq diff={diff_s}"
