"""Regression tests for Inkling P0/Phase-3 kernel fixes (small synthetic MLX/Metal tensors)."""

import math
import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.switch_layers import SwitchLinear

from locals import inkling, inkling_experts as once
from locals.models import inkling2_loop as ink


pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")


def test_nvfp4_xmm_causality_and_deterministic_slots():
    """Aligned NVFP4 xmm never switches scalar-vs-MMA on slot_n[s]==1 and slots_par is deterministic."""
    mx.random.seed(101)
    E, IN, OUT, K = 128, 128, 128, 8
    lin = SwitchLinear(IN, OUT, E, bias=False)
    lin.weight = (mx.random.normal((E, OUT, IN)) * 0.1).astype(mx.bfloat16)
    q = lin.to_quantized(group_size=16, bits=4, mode="nvfp4")
    q.global_scale = mx.ones((E,), dtype=mx.float32) * 2688.0

    x0 = mx.random.normal((1, IN)).astype(mx.bfloat16)
    d1 = mx.random.normal((1, IN)).astype(mx.bfloat16)
    d2 = mx.random.normal((1, IN)).astype(mx.bfloat16)
    d3 = mx.random.normal((1, IN)).astype(mx.bfloat16)
    x_2 = mx.concatenate([x0, d1], axis=0)
    x_4 = mx.concatenate([x0, d1, d2, d3], axis=0)

    inds_shared = mx.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 20, 21, 22, 23, 24, 25]], dtype=mx.uint32)
    inds_disjoint = mx.array([[0, 1, 2, 3, 4, 5, 6, 7], [50, 51, 52, 53, 54, 55, 56, 57]], dtype=mx.uint32)
    inds_4 = mx.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 3, 4, 5, 6, 7],
            [50, 51, 52, 53, 54, 55, 56, 57],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=mx.uint32,
    )

    # Deterministic slot assignment across repeated runs
    t1 = once.slots(inds_4, E, 8)
    t2 = once.slots(inds_4, E, 8)
    mx.eval(*t1, *t2)
    assert bool(mx.array_equal(t1[0], t2[0])) and bool(mx.array_equal(t1[1], t2[1])) and bool(mx.array_equal(t1[2], t2[2]))

    for caps in (None, (4.0, 25.0)):
        y_a = once.xmm(q, x_2, once.slots(inds_shared, E, 2), inds_shared.size, K, False, caps)[:K]
        y_b = once.xmm(q, x_2, once.slots(inds_disjoint, E, 2), inds_disjoint.size, K, False, caps)[:K]
        y_c = once.xmm(q, x_4, once.slots(inds_4, E, 8), inds_4.size, K, False, caps)[:K]
        mx.eval(y_a, y_b, y_c)
        assert bool(mx.array_equal(y_a, y_b))
        assert bool(mx.array_equal(y_a, y_c))


def test_mxfp8_e8m0_scale_validation_and_high_exponent_no_clamp():
    """MXFP8 validates E8M0 scales at load time and never clamps valid exponents > 130."""
    mx.random.seed(102)
    E, IN, OUT, M, K = 4, 128, 128, 3, 2
    lin = SwitchLinear(IN, OUT, E, bias=False)
    lin.weight = (mx.random.normal((E, OUT, IN)) * 100.0).astype(mx.bfloat16)
    q = lin.to_quantized(group_size=32, bits=8, mode="mxfp8")
    q.scales = mx.full(q.scales.shape, 132, dtype=mx.uint8)
    x = (mx.random.normal((M, IN)) * 0.1).astype(mx.bfloat16)
    inds = mx.array([[0, 1], [0, 2], [0, 3]], dtype=mx.uint32)
    mx.eval(q.parameters(), x, inds)

    got = once.xmm(q, x, once.slots(inds, E, 8), inds.size, K, False)
    ref = q(x.reshape(M, 1, 1, IN), inds).reshape(M * K, OUT)
    mx.eval(got, ref)
    rel_err = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max()) / float(mx.abs(ref.astype(mx.float32)).max())
    assert rel_err < 2e-2

    # Wide dynamic range above 130 falls back safely to FP32 scalar path without overflow
    mixed_sc = mx.concatenate(
        [mx.full((*q.scales.shape[:-1], 1), 100, dtype=mx.uint8), mx.full((*q.scales.shape[:-1], q.scales.shape[-1] - 1), 145, dtype=mx.uint8)],
        axis=-1,
    )
    q.scales = mixed_sc
    exp_off, mma_safe = once.validate_mxfp8_scales(q)
    assert exp_off == 15 and not mma_safe
    got_fb = once.xmm(q, x, once.slots(inds, E, 8), inds.size, K, False)
    ref_fb = q(x.reshape(M, 1, 1, IN), inds).reshape(M * K, OUT)
    mx.eval(got_fb, ref_fb)
    rel_fb = float(mx.abs(got_fb.astype(mx.float32) - ref_fb.astype(mx.float32)).max()) / float(mx.abs(ref_fb.astype(mx.float32)).max())
    assert rel_fb < 2e-2

    # E8M0 NaN (255) rejected both by validate_mxfp8_scales and Model.sanitize
    q.scales = mx.full(q.scales.shape, 255, dtype=mx.uint8)
    with pytest.raises(ValueError, match="255"):
        once.validate_mxfp8_scales(q)
    with pytest.raises(ValueError, match="255"):
        once.validate_mxfp8_scale_array(mx.array([127, 255], dtype=mx.uint8))


def test_kv_prep_sliding_tau_none_and_attend_neginf_and_noncontig():
    """kv_prep with tau=None and M>=2 avoids OOB; attend avoids -inf key poisoning and non-contiguous drift."""
    mx.random.seed(103)
    M, D, HQ, HKV, HD, DR, R = 4, 64, 4, 2, 16, 4, 8
    q_in = mx.random.normal((M, HQ * HD)).astype(mx.bfloat16)
    r_in = mx.random.normal((M, HQ * DR)).astype(mx.bfloat16)
    k_in = mx.random.normal((M, HKV * HD)).astype(mx.bfloat16)
    v_in = mx.random.normal((M, HKV * HD)).astype(mx.bfloat16)
    x = mx.random.normal((M, D)).astype(mx.bfloat16)
    qo, bias, ko, vo, sinks, _, _ = inkling.kv_prep(
        q_in, r_in, k_in, v_in, (0, 0, 0, 0), x, x, x,
        mx.random.normal((HQ, D)).astype(mx.bfloat16), None, None,
        mx.zeros((1, 3, HKV * HD), mx.float32), mx.zeros((1, 3, HKV * HD), mx.float32),
        mx.zeros((HKV * HD, 4), mx.float32), mx.zeros((HKV * HD, 4), mx.float32),
        mx.ones((HQ, HD), mx.bfloat16), mx.ones((HQ, DR), mx.bfloat16),
        mx.zeros((DR, R), mx.bfloat16), None,
        heads=HQ, kv_heads=HKV, hd=HD, qk_threshold=34.0, rel_threshold=34.0, eps=1e-6, seq=True, kv_seq_layout=True,
    )
    mx.eval(qo, bias, ko, vo, sinks)
    assert all(not bool(mx.any(mx.isnan(t)).item()) for t in (qo, bias, ko, vo, sinks))

    # attend_splitk with -inf key in the same simdgroup as key 4 (v=1000)
    for S in (8, 128):
        q = mx.zeros((1, 2, 16), mx.float32)
        k = mx.zeros((1, 1, S, 16), mx.float32)
        v = mx.ones((1, 1, S, 16), mx.float32)
        v = mx.concatenate([v[:, :, :4, :], mx.full((1, 1, 1, 16), 1000.0, mx.float32), v[:, :, 5:, :]], axis=2)
        bias_a = mx.zeros((1, 2, S), mx.float32)
        bias_a = mx.concatenate([mx.full((1, 2, 1), -mx.inf, mx.float32), bias_a[:, :, 1:]], axis=2)
        sinks_a = mx.zeros((1, 2), mx.float32)
        gate_a = mx.zeros((1, 32), mx.float32)
        out = inkling.attend(q, k, v, bias_a, sinks_a, gate_a, 0, mx.array([S], mx.int32), 0.25, seq=False)
        mx.eval(out)
        # Key at dist=0 (place=S-1) has bias=-inf so it is excluded; S-1 valid keys + 1 sink: (1000 + S - 2) / S * 0.5
        want_val = ((1000.0 + (S - 2)) / float(S)) * 0.5
        assert abs(float(out[0, 0]) - want_val) < 1e-3

    # Non-contiguous sliced gate & transposed q in attend
    gate_full = mx.random.normal((1, 64)).astype(mx.float32)
    gate_sl = gate_full[:, :32]
    q_nc = mx.random.normal((2, 1, 16)).astype(mx.float32).transpose(1, 0, 2)
    k_c = mx.random.normal((1, 1, 16, 16)).astype(mx.float32)
    v_c = mx.random.normal((1, 1, 16, 16)).astype(mx.float32)
    b_c = mx.random.normal((1, 2, 16)).astype(mx.float32)
    s_c = mx.random.normal((1, 2)).astype(mx.float32)
    o_nc = inkling.attend(q_nc, k_c, v_c, b_c, s_c, gate_sl, 0, mx.array([16], mx.int32), 0.25)
    o_c = inkling.attend(mx.contiguous(q_nc), k_c, v_c, b_c, s_c, mx.contiguous(gate_sl), 0, mx.array([16], mx.int32), 0.25)
    mx.eval(o_nc, o_c)
    assert float(mx.abs(o_nc - o_c).max()) < 1e-6


def test_route_pick_neginf_ties_and_nan_bias_priority():
    """_ROUTE_PICK_SRC never picks duplicate experts on -inf ties and never lets NaN beat finite biases."""
    x = mx.zeros((1, 32), mx.float32)
    w = mx.zeros((8, 32), mx.float32)
    b_inf = mx.array([0.0, 0.0, -mx.inf, -mx.inf, -mx.inf, -mx.inf, -mx.inf, -mx.inf], mx.float32)
    inds, _ = inkling.route(x, w, b_inf, 4, 1.0)
    mx.eval(inds)
    assert inds[0].tolist() == [0, 1, 2, 3]

    b_nan = mx.array([0.0, float("nan"), -1e35, -1e35, -mx.inf, -mx.inf, -mx.inf, -mx.inf], mx.float32)
    inds_nan, _ = inkling.route(x, w, b_nan, 3, 1.0)
    mx.eval(inds_nan)
    assert inds_nan[0].tolist() == [0, 2, 3]

    inds0, w0 = inkling.route(mx.zeros((0, 32), mx.float32), w, b_inf, 4, 1.0)
    mx.eval(inds0, w0)
    assert inds0.shape == (0, 4) and w0.shape == (0, 4)


def test_attend_seq_mma_guards_and_attend_past_nonfinite_sinks():
    """attend_seq_mma validates M<=8, B==1, fp16/bf16 dtype, normalizes negative idx; attend_past isolates -inf sinks."""
    H, HKV, HD, S, R = 4, 2, 128, 16, 16
    q9 = mx.zeros((9, H, HD), mx.bfloat16)
    k1 = mx.zeros((1, HKV, S, HD), mx.bfloat16)
    v1 = mx.zeros((1, HKV, S, HD), mx.bfloat16)
    b9 = mx.zeros((9, H, R), mx.bfloat16)
    s9 = mx.zeros((9, H), mx.bfloat16)
    g9 = mx.zeros((9, H * HD), mx.bfloat16)
    with pytest.raises(AssertionError):
        inkling.attend_seq_mma(q9, k1, v1, b9, s9, g9, 0, mx.array([S], mx.int32), HD**-0.5)

    q2 = mx.zeros((2, H, HD), mx.bfloat16)
    k2 = mx.zeros((2, HKV, S, HD), mx.bfloat16)
    with pytest.raises(AssertionError):
        inkling.attend_seq_mma(q2, k2, k2, b9[:2], s9[:2], g9[:2], 0, mx.array([S], mx.int32), HD**-0.5)

    with pytest.raises(AssertionError):
        inkling.attend_seq_mma(q2.astype(mx.float32), k1.astype(mx.float32), v1.astype(mx.float32), b9[:2].astype(mx.float32),
                               s9[:2].astype(mx.float32), g9[:2].astype(mx.float32), 0, mx.array([S], mx.int32), HD**-0.5)

    # Negative idx normalizes to idx % S
    mx.random.seed(105)
    qr = (mx.random.normal((2, H, HD)) * 0.1).astype(mx.bfloat16)
    kr = (mx.random.normal((1, HKV, S, HD)) * 0.1).astype(mx.bfloat16)
    vr = (mx.random.normal((1, HKV, S, HD)) * 0.1).astype(mx.bfloat16)
    br = (mx.random.normal((2, H, R)) * 0.1).astype(mx.bfloat16)
    sr = (mx.random.normal((2, H)) * 0.1).astype(mx.bfloat16)
    gr = (mx.random.normal((2, H * HD)) * 0.1).astype(mx.bfloat16)
    o_neg = inkling.attend_seq_mma(qr, kr, vr, br, sr, gr, -3, mx.array([S], mx.int32), HD**-0.5)
    o_pos = inkling.attend_seq_mma(qr, kr, vr, br, sr, gr, S - 3, mx.array([S], mx.int32), HD**-0.5)
    mx.eval(o_neg, o_pos)
    assert bool(mx.array_equal(o_neg, o_pos))

    # attend_past non-finite sinks[0] = -inf does not NaN row 1
    qp = mx.zeros((1, 2, 2, 16), mx.bfloat16)
    kp = mx.zeros((1, 1, 8, 16), mx.bfloat16)
    vp = mx.ones((1, 1, 8, 16), mx.bfloat16)
    bp = mx.zeros((2, 2, 8), mx.bfloat16)
    sp = mx.array([[-mx.inf, -mx.inf], [0.0, 0.0]], mx.bfloat16)
    op = inkling.attend_past(qp, kp, vp, bp, sp, 0.25)
    mx.eval(op)
    assert not bool(mx.any(mx.isnan(op)).item())


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-4), (mx.float16, 1e-2), (mx.bfloat16, 1e-2)])
def test_attend_tiled_parity_and_kill_switch(dtype, tol, monkeypatch):
    """attend_tiled matches reference SDPA across dtypes, M>8..prefill, window/ring wrap, ragged padding, and kill-switch."""
    for M, S, win, idx, count, H, HKV, HD, R in [
        (9, 64, 0, 0, 64, 8, 4, 64, 16),
        (22, 300, 128, 37, 250, 12, 4, 128, 64),
        (64, 512, 0, 0, 512, 6, 2, 64, 64),
    ]:
        mx.random.seed(200 + M + win)
        q = (mx.random.normal((1, H, M, HD)) * 0.2).astype(dtype)
        k = (mx.random.normal((1, HKV, S, HD)) * 0.2).astype(dtype)
        v = (mx.random.normal((1, HKV, S, HD)) * 0.2).astype(dtype)
        bias = (mx.random.normal((1, M, H, R)) * 0.1).astype(dtype)
        sinks = (mx.random.normal((1, M, H)) * 0.5).astype(dtype)
        got = inkling.attend_tiled(q, k, v, bias, sinks, scale=HD**-0.5, window_size=win, q0=count - M, k0=count - S, idx=idx, q_bhld=True)
        order = [(idx + i) % S for i in range(S)]
        want = ink.attend(
            q.astype(mx.float32), k[:, :, order].astype(mx.float32), v[:, :, order].astype(mx.float32),
            bias.astype(mx.float32), sinks.astype(mx.float32), scale=HD**-0.5, window=win,
            q_pos=mx.arange(count - M, count), k_pos=mx.arange(S) - (S - count),
        )
        mx.eval(got, want)
        assert float(mx.abs(got.astype(mx.float32) - want).max()) < tol

    # Kill-switch disables attend_flash
    monkeypatch.setenv("LOCALS_INKLING_ATTEND_TILED", "0")
    assert inkling.attend_flash(q, k, v, bias, sinks, scale=HD**-0.5, window=0, q0=0, k0=0) is None


def test_fused_prefill_uses_attend_flash_without_dense_fallback(monkeypatch):
    """Fused Attention._attend prefill M=64 runs attend_flash (no ink.attend dense fallback) and matches reference."""
    cfg = ink.TextArgs(
        hidden_size=64, num_hidden_layers=2, vocab_size=64, unpadded_vocab_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=32,
        sliding_window_size=48, local_layer_ids=[0], d_rel=4, rel_extent=16,
        log_scaling_n_floor=32, log_scaling_alpha=0.1, rms_norm_eps=1e-6,
        qk_l2_clip_threshold=34.0, rel_l2_clip_threshold=34.0, sconv_kernel_size=4,
        n_layers_per_attn_res_block=2, n_routed_experts=4, num_experts_per_tok=2,
        intermediate_size=32, mlp_gate_softcap=4.0, mlp_up_softcap=25.0,
        route_scale=1.0, final_logit_softcapping=30.0, loop_config=None,
    )
    args = ink.ModelArgs(model_type="inkling2_loop", text_config=vars(cfg))
    mx.random.seed(303)
    ref = ink.Model(args)
    fus = ink.Model(args)
    ref.set_dtype(mx.bfloat16)
    fus.update(ref.parameters())
    mx.eval(ref.parameters(), fus.parameters())
    assert inkling.fuse(fus) == 2

    dense_calls = []
    real_attend = ink.attend
    monkeypatch.setattr(ink, "attend", lambda *a, **kw: dense_calls.append(1) or real_attend(*a, **kw))

    toks = mx.random.randint(0, 64, (1, 64), key=mx.random.key(7))
    c_ref, c_fus = ref.make_cache(), fus.make_cache()
    out_fus = fus(toks, cache=c_fus)
    mx.eval(out_fus)
    assert len(dense_calls) == 0

    out_ref = ref(toks, cache=c_ref)
    mx.eval(out_ref)
    assert float(mx.abs(out_fus.astype(mx.float32) - out_ref.astype(mx.float32)).max()) < 2e-2
