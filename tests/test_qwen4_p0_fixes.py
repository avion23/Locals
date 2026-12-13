"""Adversarial regression tests for P0 Qwen4 kernel, MoE, GDN, rewind, and NgramTable fixes."""

from __future__ import annotations

import json
import math
import struct
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache
from mlx_lm.models.gated_delta import gated_delta_update
from mlx_lm.models.switch_layers import SwitchGLU

from locals import fuse, gdn_kernel, moe, moe_kernel, qwen4_fast
from locals.models import qwen4_moe as q


def _q4_small_args(**overrides) -> q.TextArgs:
    base = dict(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=32,
        num_experts_per_tok=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_lowrank=64,
        ple_embed_dim=64,
        heads_per_ngram=8,
        indexer_n_heads=2,
        indexer_head_dim=64,
        indexer_budget=32,
        indexer_compress_ratio=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
    )
    base.update(overrides)
    return q.TextArgs(**base)


def _cpu_route_runs(inds_np: np.ndarray):
    flat = inds_np.reshape(-1)
    order = sorted(range(flat.size), key=lambda i: (int(flat[i]), i))
    sorted_e = [int(flat[i]) for i in order]
    run_p, run_end = [], []
    for j, e in enumerate(sorted_e):
        if j == 0 or e != sorted_e[j - 1]:
            run_p.append(j)
            if len(run_p) > 1:
                run_end.append(j)
    if run_p:
        run_end.append(len(sorted_e))
    return order, run_p, run_end, len(run_p)


# ---------------------------------------------------------------------------
# 1. _ROUTE: race-free sorted_e, NaN / all--inf sanitization, consistent R=1 7-tuple
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("R,E,K", [(1, 256, 8), (5, 256, 8), (16, 64, 8), (8, 32, 4)])
def test_route_race_free_runs_and_consistent_tuple(R: int, E: int, K: int):
    rng = np.random.default_rng(100 + R * 17 + E)
    logits = mx.array(rng.normal(0.0, 2.0, (R, E + 1)).astype(np.float32))
    out = qwen4_fast.route(logits, K, shared=False, want_runs=True)
    assert isinstance(out, tuple) and len(out) == 7
    inds, weights, order, gate, run_p, run_end, n_uniq = out
    mx.eval(inds, weights, order, gate, run_p, run_end, n_uniq)

    inds_np = np.array(inds)
    nu = int(n_uniq[0].item())
    ref_order, ref_rp, ref_re, ref_nu = _cpu_route_runs(inds_np)
    assert nu == ref_nu
    assert np.array(order).tolist() == ref_order
    assert np.array(run_p[:nu]).tolist() == ref_rp
    assert np.array(run_end[:nu]).tolist() == ref_re
    assert np.allclose(np.sum(np.array(weights), axis=-1), 1.0, atol=1e-5)

    if R == 1:
        # Also verify want_runs=True with shared=True returns 7-tuple.
        out_sh = qwen4_fast.route(logits, K, shared=True, want_runs=True)
        assert isinstance(out_sh, tuple) and len(out_sh) == 7
        mx.eval(*out_sh)
        assert int(out_sh[6][0].item()) == K + 1


@pytest.mark.parametrize("R", [1, 6])
def test_route_sanitizes_nan_and_inf_rows(R: int):
    E, K = 64, 8
    arr = np.full((R, E + 1), -np.inf, dtype=np.float32)
    arr[:, E] = 0.25  # finite shared gate
    if R > 1:
        arr[1, :] = np.nan
        arr[1, E] = 0.5
        arr[2, :] = -np.inf
        arr[2, 5] = np.nan
        arr[2, 10] = 3.0
        arr[2, 20] = 1.0
        arr[3, 0] = np.inf
        arr[3, 1] = np.inf
        arr[3, 2] = 0.0
    else:
        arr[0, :] = np.nan
        arr[0, E] = -0.3

    inds, weights, order, gate, run_p, run_end, n_uniq = qwen4_fast.route(mx.array(arr), K, want_runs=True)
    mx.eval(inds, weights, order, gate, run_p, run_end, n_uniq)
    inds_np = np.array(inds)
    w_np = np.array(weights)
    assert np.all(np.isfinite(w_np))
    assert np.all(np.isfinite(np.array(gate)))
    for r in range(R):
        row_e = inds_np[r].tolist()
        assert len(set(row_e)) == K, f"duplicate experts on row {r}: {row_e}"
        assert all(0 <= e < E for e in row_e)
        assert abs(float(w_np[r].sum()) - 1.0) < 1e-5
    if R > 1:
        assert 10 in inds_np[2].tolist() and 20 in inds_np[2].tolist()
        assert set(inds_np[3][:2].tolist()) == {0, 1}
        assert abs(float(w_np[3, 0]) - 0.5) < 1e-5 and abs(float(w_np[3, 1]) - 0.5) < 1e-5


# ---------------------------------------------------------------------------
# 2. MoE compact parameterized (2/3/4/5/6/8-bit), non-uniform simd_sum, alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("up_bits,dn_bits", [(2, 2), (3, 3), (3, 4), (4, 3), (4, 4), (5, 5), (6, 6), (8, 8)])
@pytest.mark.parametrize("D", [64, 256])
def test_moe_compact_mixed_bits_and_small_ng_bit_exact(up_bits: int, dn_bits: int, D: int):
    I, E, K, R = 128, 32, 4, 6
    mx.random.seed(up_bits * 31 + dn_bits * 7 + D)
    sw = SwitchGLU(D, I, E)
    sw.set_dtype(mx.bfloat16)
    nn.quantize(
        sw,
        class_predicate=lambda p, l: hasattr(l, "to_quantized")
        and ({"group_size": 64, "bits": dn_bits, "mode": "affine"} if "down_proj" in p
             else {"group_size": 64, "bits": up_bits, "mode": "affine"}),
    )
    sw.gate_up_proj = moe._concat_switch([sw.gate_proj, sw.up_proj])
    del sw.gate_proj, sw.up_proj
    mx.eval(sw.parameters())

    x = mx.random.normal((R, D), key=mx.random.key(9)).astype(mx.bfloat16)
    logits = mx.random.normal((R, E + 1), key=mx.random.key(11)).astype(mx.float32)
    inds, weights, order, _, run_p, run_end, n_uniq = qwen4_fast.route(logits, K, want_runs=True)

    ys_ref = moe.experts_down(
        moe.experts_up(x, inds, sw.gate_up_proj, order),
        inds, weights, sw.down_proj, order=order, raw=True,
    )
    ys_cmp = moe.experts_compact(x, inds, order, run_p, run_end, n_uniq, sw.gate_up_proj, sw.down_proj)
    mx.eval(ys_ref, ys_cmp)
    assert float(mx.max(mx.abs(ys_ref.astype(mx.float32) - ys_cmp.astype(mx.float32)))) == 0.0


def test_moe_bf16_odd_2byte_aligned_view_and_mixed_fused_into():
    D, I, E, K, R = 64, 64, 32, 4, 5
    mx.random.seed(42)
    block = q.Qwen3NextSparseMoeBlock(_q4_small_args(hidden_size=D, moe_intermediate_size=I, shared_expert_intermediate_size=I, num_experts=E, num_experts_per_tok=K))
    block.set_dtype(mx.bfloat16)
    nn.quantize(
        block,
        class_predicate=lambda p, l: hasattr(l, "to_quantized")
        and ({"group_size": 64, "bits": 3, "mode": "affine"} if ("gate_proj" in p or "up_proj" in p)
             else ({"group_size": 64, "bits": 4, "mode": "affine"} if "down_proj" in p
                   else {"group_size": 64, "bits": 8, "mode": "affine"})),
    )
    mx.eval(block.parameters())

    # Odd-element bf16 slice (2-byte aligned, NOT 4-byte aligned) tests load8_<bfloat16_t> packed_ushort4.
    buf = mx.random.normal((R, D + 2), key=mx.random.key(3)).astype(mx.bfloat16)
    x = buf[:, 1 : 1 + D]
    streams = mx.random.normal((R, 4 * D), key=mx.random.key(4)).astype(mx.bfloat16)
    inj = mx.random.normal((R, 4), key=mx.random.key(5)).astype(mx.float32)

    ref_y = block(x)
    ref_out = q.GatedResidual.inject(streams, ref_y, 2 * mx.sigmoid(inj / 4.0))
    mx.eval(ref_out)

    assert qwen4_fast.fuse_moe(block)
    got_out = block.into(x, streams, inj, 4)
    mx.eval(got_out)
    assert got_out is not None
    diff = float(mx.max(mx.abs(got_out.astype(mx.float32) - ref_out.astype(mx.float32))))
    assert diff < 0.1 * (1.0 + float(mx.max(mx.abs(ref_out.astype(mx.float32)))))


def test_moe_kernel_vectorized_load8_and_neg_inf_silu():
    D, I, E, K, R = 128, 128, 8, 2, 4
    for mode, gs in (("affine", 64), ("mxfp4", 32)):
        mx.random.seed(7)
        sw = SwitchGLU(D, I, E)
        sw.set_dtype(mx.bfloat16)
        nn.quantize(sw, group_size=gs, bits=4, mode=mode, class_predicate=lambda p, l: hasattr(l, "to_quantized"))
        mx.eval(sw.parameters())
        buf = mx.random.normal((R, D + 2), key=mx.random.key(19)).astype(mx.bfloat16)
        x = buf[:, 1 : 1 + D]
        inds = mx.array([[0, 1], [2, 3], [0, 4], [5, 6]], dtype=mx.uint32)
        mats = tuple((l["weight"], l["scales"], l.get("biases")) for l in (sw.gate_proj, sw.up_proj, sw.down_proj))
        want = sw(x[:, None, :], inds[:, None, :]).reshape(R, K, D).astype(mx.float32)
        got = moe_kernel.switch_glu(x, inds, *mats, mode, gs).astype(mx.float32)
        mx.eval(want, got)
        assert float(mx.max(mx.abs(got - want))) <= 0.02 * (1.0 + float(mx.max(mx.abs(want))))


# ---------------------------------------------------------------------------
# 3. _SELECT_TOPK: IEEE-754 bitwise total-order flip & TAKE == 0 guard
# ---------------------------------------------------------------------------


def test_select_topk_adversarial_ieee754_and_boundaries():
    k_sel = qwen4_fast._kernel("select_topk", ["scores", "meta", "sizes"], ["gid"], qwen4_fast._SELECT_TOPK)

    def run_bits(u32_list, take, fin=None):
        G = len(u32_list)
        fin = G if fin is None else fin
        s = mx.array(np.array(u32_list, dtype=np.uint32)).view(mx.float32).reshape(1, G)
        meta = mx.array([[fin, 0, max(fin * 4 - 1, 0), 0]], dtype=mx.int32)
        sizes = mx.array([G * 4, G * 4, G], dtype=mx.int32)
        gid = k_sel(
            inputs=[s, meta, sizes],
            template=[("TAKE", take)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, take)],
            output_dtypes=[mx.uint32],
        )[0]
        mx.eval(gid)
        return gid[0].tolist()

    def ref_bits(u32_list, take, fin=None):
        fin = len(u32_list) if fin is None else fin

        def key(u):
            if (u & 0x7FFFFFFF) > 0x7F800000:
                return 0
            if u == 0x80000000:
                u = 0
            return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)

        return sorted(sorted(range(fin), key=lambda i: (-key(u32_list[i]), i))[:take])

    # 1. Negative finite floats
    neg = np.array([-10.0, -1.0, -2.0, -5.0], dtype=np.float32).view(np.uint32).tolist()
    assert run_bits(neg, 2) == [1, 2]

    # 2. Subnormals (+ and -) vs -0.0, +0.0
    sub = [0x00000000, 0x00000001, 0x80000000, 0x00000002, 0x007FFFFF, 0x80000001, 0x807FFFFF]
    for tk in range(1, len(sub)):
        assert run_bits(sub, tk) == ref_bits(sub, tk), tk

    # 3. Bucket overflow (>2048 elements sharing top-11-bit prefix) on negative floats & ties
    rng = np.random.RandomState(7)
    neg_ov = (np.uint32(0xBF800000) + rng.randint(0, 1 << 20, size=3500, dtype=np.uint32)).tolist()
    assert run_bits(neg_ov, 512) == ref_bits(neg_ov, 512)

    # 4. Extremes: +inf, FLT_MAX, -inf, +/-qNaN, sNaN, +/-0.0
    ext = [0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800000, 0xFF7FFFFF, 0x80000000, 0x00000000, 0x7F7FFFFF, 0x7F800000]
    for tk in range(1, len(ext) + 1):
        assert run_bits(ext, tk) == ref_bits(ext, tk), tk

    # 5. Boundary k=0 with complete > 0 (must not read uninitialized thr / OOB hist)
    assert run_bits(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).view(np.uint32).tolist(), 0) == []


# ---------------------------------------------------------------------------
# 4. _HEADS, _GVALS, _GROUPKEY: float64 (cyc_hi, cyc_lo) TwoProd mod-1 RoPE
# ---------------------------------------------------------------------------


def _cyc_hi_lo(dims: int, theta: float) -> mx.array:
    exps = np.arange(0, dims, 2, dtype=np.float64) / dims
    cyc = (1.0 / (float(theta) ** exps)) / (2.0 * math.pi)
    cyc_hi = cyc.astype(np.float32)
    cyc_lo = (cyc - cyc_hi.astype(np.float64)).astype(np.float32)
    return mx.array(np.stack([cyc_hi, cyc_lo], axis=0))


@pytest.mark.parametrize("theta", [1e7, 1e6])
@pytest.mark.parametrize("pos", [131072, 1048576])
def test_heads_and_gvals_rope_long_context_precision(theta: float, pos: int):
    dims, half = 64, 32
    inv_f64 = 1.0 / (np.float64(theta) ** (np.arange(0, dims, 2, dtype=np.float64) / dims))
    inv_cyc = _cyc_hi_lo(dims, theta)
    mx.eval(inv_cyc)

    # _HEADS
    x_in = mx.zeros((1, 1024), dtype=mx.float32)
    x_in[0, :half] = 1.0
    w1 = mx.ones((256,), dtype=mx.float32)
    prm = mx.array([0.0], dtype=mx.float32)
    k_heads = qwen4_fast._kernel(
        "heads", ["qkv", "ik", "qw", "kw", "iw", "inv", "pos", "prm"], ["queries", "keys", "tail", "iq"], qwen4_fast._HEADS
    )
    q_out, _, _, _ = k_heads(
        inputs=[x_in, x_in, w1, w1, w1[:128], inv_cyc, mx.array([pos], mx.int32), prm],
        template=[("T", mx.float32), ("H", 1), ("HK", 1), ("DH", 256), ("QKVW", 1024),
                  ("ROT", dims), ("IK", 128), ("IW", 0), ("IH", 0), ("IK_IN_QKV", False)],
        grid=(64, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, 256), (1, 1, 256), (1,), (1,)],
        output_dtypes=[mx.float32] * 4,
    )
    mx.eval(q_out)
    norm_scale = math.sqrt(256.0 / half)
    c_got = np.array(q_out[0, 0, :half]) / norm_scale
    s_got = np.array(q_out[0, 0, half:dims]) / norm_scale
    ang_got = np.arctan2(s_got.astype(np.float64), c_got.astype(np.float64))
    ang_true = (np.float64(pos) * inv_f64) % (2.0 * math.pi)
    ang_true = np.where(ang_true > math.pi, ang_true - 2.0 * math.pi, ang_true)
    rad_err = float(np.max(np.abs((ang_got - ang_true + math.pi) % (2.0 * math.pi) - math.pi)))
    assert rad_err < 1e-6, f"_HEADS theta={theta} pos={pos}: rad_err={rad_err}"

    # _GVALS (at group end: at = pos + 3 -> pos_g = pos)
    raw = mx.zeros((1, 4, 128), dtype=mx.float32)
    raw[0, :, :half] = 1.0
    k_gvals = qwen4_fast._kernel(
        "gvals", ["raw", "hist", "ikw", "inv", "prm", "first_a", "meta"], ["out"], qwen4_fast._GVALS
    )
    g_out = k_gvals(
        inputs=[raw, raw, w1[:128], inv_cyc, prm, mx.array([pos], dtype=mx.int32), mx.array([0, 1], dtype=mx.int32)],
        template=[("T", mx.float32), ("IK", 128), ("ROT", dims), ("R", 4), ("L", 4), ("HAS_HIST", False)],
        grid=(32, 1, 4),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, 4, 128)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(g_out)
    g_scale = math.sqrt(128.0 / half)
    gc = np.array(g_out[0, 0, 3, :half]) / g_scale
    gs = np.array(g_out[0, 0, 3, half:dims]) / g_scale
    g_ang = np.arctan2(gs.astype(np.float64), gc.astype(np.float64))
    g_err = float(np.max(np.abs((g_ang - ang_true + math.pi) % (2.0 * math.pi) - math.pi)))
    assert g_err < 1e-6, f"_GVALS theta={theta} pos={pos}: rad_err={g_err}"


# ---------------------------------------------------------------------------
# 5 & 6. _SPARSE_PASS1 bank-free TG layout, _right_padding typo, MTP sparse boundary
# ---------------------------------------------------------------------------


def test_sparse_pass1_and_right_padding_and_mtp_sparse_boundary():
    args = _q4_small_args(
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=32,
        indexer_compress_ratio=4,
    )
    mx.random.seed(21)
    attn = q.Attention(args)
    attn.set_dtype(mx.bfloat16)
    nn.quantize(attn, group_size=64, bits=4, class_predicate=lambda p, l: hasattr(l, "to_quantized"))
    mx.eval(attn.parameters())
    assert qwen4_fast.fuse_attention(attn)

    # A. Verify _SPARSE_PASS1 (GH=4, SPLIT=1 and SPLIT>1) matches reference Attention.
    B, T_pre, L = 1, 40, 2
    c_ref, s_ref = KVCache(), KVCache()
    c_fst, s_fst = KVCache(), KVCache()
    xp = mx.random.normal((B, T_pre, args.hidden_size), key=mx.random.key(22)).astype(mx.bfloat16)
    y_pref_ref = q.Attention.__call__(attn, xp, c_ref, s_ref)
    y_pref_fst = attn(xp, c_fst, s_fst)
    mx.eval(y_pref_ref, y_pref_fst)

    xd = mx.random.normal((B, L, args.hidden_size), key=mx.random.key(23)).astype(mx.bfloat16)
    y_ref = q.Attention.__call__(attn, xd, c_ref, s_ref)
    y_fst = attn(xd, c_fst, s_fst)
    mx.eval(y_ref, y_fst)
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_fst.astype(mx.float32)))) < 0.08

    # B. Verify _right_padding typo fix: FusedAttention delegates and _fast_store does not mutate in-place.
    c0, c1 = KVCache(), KVCache()
    s0, s1 = KVCache(), KVCache()
    x0 = mx.random.normal((1, 5, args.hidden_size), key=mx.random.key(24)).astype(mx.bfloat16)
    x1 = mx.random.normal((1, 3, args.hidden_size), key=mx.random.key(25)).astype(mx.bfloat16)
    mx.eval(attn(x0, c0, s0), attn(x1, c1, s1))
    bc = BatchKVCache.merge([c0, c1])
    bs = BatchKVCache.merge([s0, s1])
    bc.prepare(lengths=[2, 1], right_padding=[0, 1])
    bs.prepare(lengths=[2, 1], right_padding=[0, 1])
    assert getattr(bc, "_right_padding", None) is not None and getattr(bs, "_right_padding", None) is not None

    xb = mx.random.normal((2, 2, args.hidden_size), key=mx.random.key(26)).astype(mx.bfloat16)
    y_bat = attn(xb, bc, bs)
    bc.finalize()
    bs.finalize()
    mx.eval(y_bat, bc.keys, bs.keys, bs.values)
    # Compare against unbatched reference with matching prefix lengths.
    y0_ref = q.Attention.__call__(attn, xb[0:1], c0, s0)
    y1_ref = q.Attention.__call__(attn, xb[1:2, :1], c1, s1)
    mx.eval(y0_ref, y1_ref)
    assert float(mx.max(mx.abs(y_bat[0].astype(mx.float32) - y0_ref[0].astype(mx.float32)))) < 0.05
    assert float(mx.max(mx.abs(y_bat[1, :1].astype(mx.float32) - y1_ref[0].astype(mx.float32)))) < 0.05

    # C. MTP sparse-boundary off-by-one: budget=32, ratio=4 -> take=8, boundary at pos=35 ((35+1)//4=9 > 8).
    # Start at pos=34 ((34+1)//4=8 <= 8) with _scratch=True and _scratch_until=36 (count=2).
    # Step 0 (pos=34) must NOT skip raw indexer storage; step 1 (pos=35) must read accurate group [32..35].
    c_mtp, s_mtp = KVCache(), KVCache()
    c_exp, s_exp = KVCache(), KVCache()
    xp34 = mx.random.normal((1, 34, args.hidden_size), key=mx.random.key(27)).astype(mx.bfloat16)
    mx.eval(attn(xp34, c_mtp, s_mtp), attn(xp34, c_exp, s_exp))

    step0 = mx.random.normal((1, 1, args.hidden_size), key=mx.random.key(28)).astype(mx.bfloat16)
    step1 = mx.random.normal((1, 1, args.hidden_size), key=mx.random.key(29)).astype(mx.bfloat16)

    s_mtp._scratch = True
    s_mtp._scratch_until = 36
    y0_scr = attn(step0, c_mtp, s_mtp)
    mx.eval(y0_scr)
    assert int(s_mtp.offset) == 35, "step 0 before sparse threshold dropped raw indexer key!"
    c_mtp._readonly_step = True
    y1_scr = attn(step1, c_mtp, s_mtp)
    c_mtp._readonly_step = False
    s_mtp._scratch = False
    s_mtp._scratch_until = None

    y0_exp = q.Attention.__call__(attn, step0, c_exp, s_exp)
    y1_exp = q.Attention.__call__(attn, step1, c_exp, s_exp)
    mx.eval(y1_scr, y0_exp, y1_exp)
    assert float(mx.max(mx.abs(y1_scr.astype(mx.float32) - y1_exp.astype(mx.float32)))) < 0.08


# ---------------------------------------------------------------------------
# 7. gdn_kernel: guards, DT_F32 dt_bias, negative softplus tail, SiLU -inf
# ---------------------------------------------------------------------------


def test_gdn_kernel_guards_dt_f32_softplus_and_silu_inf():
    Hk, Hv, Dk, Dv, KC = 2, 4, 128, 128, 4
    C = 2 * Hk * Dk + Hv * Dv
    P = C + Hv * Dv + 2 * Hv
    conv_w = mx.ones((C, KC), dtype=mx.bfloat16) * 0.1
    A_log = mx.zeros((Hv,), dtype=mx.float32)
    dt_bias_f32 = mx.array([0.125, -0.375, 0.25, -0.5], dtype=mx.float32)
    norm_w = mx.ones((Dv,), dtype=mx.float32)
    conv_st = mx.zeros((1, KC - 1, C), dtype=mx.bfloat16)
    st_f32 = mx.zeros((1, Hv, Dv, Dk), dtype=mx.float32)

    # 1. Guards
    with pytest.raises((ValueError, AssertionError)):
        gdn_kernel.gdn_decode(mx.zeros((1, 1, P), mx.bfloat16), conv_st, conv_w, A_log, dt_bias_f32,
                              st_f32.astype(mx.bfloat16), norm_w, Hk, Hv, Dk, Dv)
    with pytest.raises((ValueError, AssertionError)):
        gdn_kernel.gdn_decode(mx.zeros((1, 0, P), mx.bfloat16), conv_st, conv_w, A_log, dt_bias_f32,
                              st_f32, norm_w, Hk, Hv, Dk, Dv)
    with pytest.raises((ValueError, AssertionError)):
        gdn_kernel.gdn_decode(mx.zeros((1, gdn_kernel.MAX_S + 1, P), mx.bfloat16), conv_st, conv_w, A_log, dt_bias_f32,
                              st_f32, norm_w, Hk, Hv, Dk, Dv)
    with pytest.raises((ValueError, AssertionError)):
        gdn_kernel.gdn_decode(mx.zeros((1, 1, P), mx.bfloat16), conv_st, conv_w, A_log, dt_bias_f32,
                              st_f32, norm_w, Hk, Hv, Dk, Dv, states=True)

    # 2. fp32 dt_bias + bf16 proj parity vs mlx_lm gated_delta_update
    mx.random.seed(51)
    proj = mx.random.normal((1, 1, P), key=mx.random.key(52)).astype(mx.bfloat16)
    conv_st = mx.random.normal((1, KC - 1, C), key=mx.random.key(53)).astype(mx.bfloat16)
    st0 = mx.random.normal((1, Hv, Dv, Dk), key=mx.random.key(54)).astype(mx.float32) * 0.1
    dt_f32 = mx.array([0.123456, -0.654321, 1.11111, -2.22222], dtype=mx.float32)
    y_ker, _, s_ker = gdn_kernel.gdn_decode(proj, conv_st, conv_w, A_log, dt_f32, st0, norm_w, Hk, Hv, Dk, Dv)

    qkv = proj[..., :C]
    z = proj[..., C : C + Hv * Dv].reshape(1, 1, Hv, Dv)
    b = proj[..., C + Hv * Dv : C + Hv * Dv + Hv]
    a = proj[..., C + Hv * Dv + Hv :]
    conv_in = mx.concatenate([conv_st, qkv], axis=1).astype(mx.float32)
    conv_out = mx.sum(conv_in * conv_w.T[None, :, :].astype(mx.float32), axis=1, keepdims=True).astype(mx.bfloat16)
    conv_out = nn.silu(conv_out)
    qr, kr, vr = [t.reshape(1, 1, h, d) for t, h, d in zip(mx.split(conv_out, [Hk * Dk, 2 * Hk * Dk], -1), [Hk, Hk, Hv], [Dk, Dk, Dv])]
    inv_s = Dk ** -0.5
    eps = 1e-6 * inv_s ** 2
    qr = (inv_s ** 2) * mx.fast.rms_norm(qr, None, eps)
    kr = inv_s * mx.fast.rms_norm(kr, None, eps)
    out_ref, s_ref = gated_delta_update(qr, kr, vr, a, b, A_log, dt_f32, st0, None, use_kernel=False)
    y_ref = mx.fast.rms_norm(out_ref.astype(mx.float32), norm_w, 1e-6).astype(mx.bfloat16) * nn.silu(z)
    y_ref = y_ref.reshape(1, 1, Hv * Dv)
    mx.eval(y_ker, s_ker, y_ref, s_ref)
    assert float(mx.max(mx.abs(s_ker - s_ref))) < 2e-3
    # Verify fp32 dt_bias precision (DT_F32) matches compute_g within 1e-6 (does not truncate to bf16):
    from mlx_lm.models.gated_delta import compute_g

    proj_g = mx.zeros((1, 1, P), dtype=mx.bfloat16)
    proj_g[0, 0, C + Hv * Dv + Hv :] = mx.array([0.0, 0.5, -1.0, 2.0], dtype=mx.bfloat16)
    st_one = mx.ones((1, Hv, Dv, Dk), dtype=mx.float32)
    _, _, s_g = gdn_kernel.gdn_decode(
        proj_g, mx.zeros((1, KC - 1, C), dtype=mx.bfloat16), conv_w, A_log, dt_f32, st_one, norm_w, Hk, Hv, Dk, Dv
    )
    g_ref = compute_g(A_log, proj_g[..., C + Hv * Dv + Hv :], dt_f32)
    g_bf_ref = compute_g(A_log, proj_g[..., C + Hv * Dv + Hv :], dt_f32.astype(mx.bfloat16))
    mx.eval(s_g, g_ref, g_bf_ref)
    assert float(mx.max(mx.abs(s_g[:, :, 0, 0] - g_ref[0, 0]))) < 1e-6
    assert float(mx.max(mx.abs(s_g[:, :, 0, 0] - g_bf_ref[0, 0]))) > 1e-4

    # 3. Negative softplus tail: x = -20.0, A_log = 20.0 -> g = exp(-exp(20)*exp(-20)) = exp(-1), not 1.0!
    proj_tail = mx.zeros((1, 1, P), dtype=mx.float32)
    proj_tail[0, 0, C + Hv * Dv + Hv :] = -20.0
    st_eye = mx.ones((1, Hv, Dv, Dk), dtype=mx.float32)
    _, _, s_tail = gdn_kernel.gdn_decode(
        proj_tail, mx.zeros((1, KC - 1, C), dtype=mx.float32), conv_w.astype(mx.float32),
        mx.full((Hv,), 20.0, dtype=mx.float32), mx.zeros((Hv,), dtype=mx.float32), st_eye, norm_w, Hk, Hv, Dk, Dv,
    )
    mx.eval(s_tail)
    assert abs(float(s_tail[0, 0, 0, 0]) - math.exp(-1.0)) < 1e-4

    # 4. sp == 0.0 with exp(A_log) == +inf and SiLU -inf (fp16): finite, no NaN.
    proj_inf = mx.full((1, 1, P), -65504.0, dtype=mx.float16)
    proj_inf[0, 0, C : C + Hv * Dv] = mx.array(-np.inf, dtype=mx.float16)
    y_inf, _, s_inf = gdn_kernel.gdn_decode(
        proj_inf, mx.full((1, KC - 1, C), -65504.0, dtype=mx.float16), conv_w.astype(mx.float16),
        mx.full((Hv,), 100.0, dtype=mx.float32), mx.zeros((Hv,), dtype=mx.float32), st_eye, norm_w, Hk, Hv, Dk, Dv,
        sigmoid_gate=False,
    )
    mx.eval(y_inf, s_inf)
    assert not bool(mx.any(mx.isnan(y_inf))) and not bool(mx.any(mx.isnan(s_inf)))


# ---------------------------------------------------------------------------
# 8. Rewind validation, fuse.py S>16 stale-state clearing, NgramTable.prefetch
# ---------------------------------------------------------------------------


def test_rewind_bounds_and_fuse_stale_states_cleared():
    args = _q4_small_args()
    mx.random.seed(61)
    m = q.TextModel(args)
    m.set_dtype(mx.bfloat16)
    for layer in m.layers:
        if "ple" in layer:
            layer.ple.consts = (
                np.array([13, 37, 73], dtype=np.int64),
                np.zeros((16,), dtype=np.int64),
                np.full((16,), 64, dtype=np.int64),
            )
            class _Tbl:
                def rows(self, ids):
                    return np.zeros((*ids.shape, 4), dtype=np.float32)
            layer.ple.table = _Tbl()
    nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, l: hasattr(l, "to_quantized") and "gate" not in p)
    mx.eval(m.parameters())
    qwen4_fast.fuse(m)

    cache = m.make_cache()
    mx.eval(m.model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache))
    m.want_states(cache, True)

    # S = 3 pass
    mx.eval(m.model(mx.array([[5, 6, 7]], dtype=mx.int32), cache))
    gdn_cache = cache[0]
    assert getattr(gdn_cache, "token_states", None) is not None

    # drop == S and drop > S and drop < 0 must raise ValueError without mutating cache offsets
    off_before = [getattr(c, "offset", None) for c in cache]
    for bad_drop in (-1, 3, 4):
        with pytest.raises(ValueError):
            m.rewind(cache, bad_drop)
        assert [getattr(c, "offset", None) for c in cache] == off_before

    # S > 16 pass in fuse.FusedGatedDeltaNet._mix must clear stale token_states / token_conv
    gdn_layer = m.layers[0].linear_attn
    assert isinstance(gdn_layer, fuse.FusedGatedDeltaNet)
    x18 = mx.random.normal((1, 18, args.hidden_size), key=mx.random.key(62)).astype(mx.bfloat16)
    mx.eval(gdn_layer(x18, None, gdn_cache))
    assert getattr(gdn_cache, "token_states", None) is None
    assert getattr(gdn_cache, "token_conv", None) is None


def test_ngram_table_prefetch_thread_safety(tmp_path):
    rows, dim = 256, 8
    rng = np.random.default_rng(77)
    data = rng.integers(-120, 120, size=(rows, dim), dtype=np.int8)
    scales = rng.uniform(0.01, 1.0, size=(rows,)).astype(np.float16)
    (tmp_path / "ngram.i8").write_bytes(data.tobytes())
    (tmp_path / "ngram.f16").write_bytes(scales.tobytes())

    t_sync = q.NgramTable(tmp_path, {"file": "ngram.i8", "scales": "ngram.f16", "rows": rows, "dim": dim})
    t_conc = q.NgramTable(tmp_path, {"file": "ngram.i8", "scales": "ngram.f16", "rows": rows, "dim": dim})
    try:
        batches = [rng.integers(0, rows, size=(8, 16), dtype=np.int64) for _ in range(12)]
        expected = [t_sync.rows(b) for b in batches]

        futs = [t_conc.prefetch(b) for b in batches]
        with ThreadPoolExecutor(max_workers=4) as ex:
            row_futs = [ex.submit(t_conc.rows, b) for b in batches]
            got_pref = [f.result() for f in futs]
            got_rows = [f.result() for f in row_futs]

        for exp, gp, gr in zip(expected, got_pref, got_rows):
            assert np.array_equal(gp, exp)
            assert np.array_equal(gr, exp)
    finally:
        t_sync.close()
        t_conc.close()
