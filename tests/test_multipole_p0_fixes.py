"""Regression tests for MultipoleKVCache and Inkling DSpark P0 fixes."""

import math
import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache, BatchKVCache, BatchRotatingKVCache, KVCache, RotatingKVCache

from locals import hybrid_batch, inkling, inkling_draft
from locals.models import inkling2_loop as ink, qwen4_moe
from locals.multipole_kv import (
    MultipoleKVCache,
    all_multipole_bias,
    compact_multipole_kv,
    extract_multipole_row,
    has_multipole_bias,
    multipole_deltas,
    multipole_mask,
    trim_multipole,
)


def _qwen4_args():
    return qwen4_moe.TextArgs(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_lowrank=8,
        ple_embed_dim=64,
        vocab_size=100,
        eos_token_id=99,
        indexer_head_dim=32,
        indexer_budget=16,
    )


def test_batch_multipole_bias_all_and_mask_with_left_padding():
    """has_multipole_bias, all_multipole_bias, and multipole_mask handle B>=2 heterogeneous batches and left_padding."""
    mc0 = MultipoleKVCache()
    k0 = (mx.random.normal((1, 2, 40, 16), key=mx.random.key(1)) * 0.2).astype(mx.float32)
    mc0.update_and_fetch(k0, k0)
    assert compact_multipole_kv(mc0, scale=0.25, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1)
    d0 = mc0._mp.delta
    p0 = mc0.offset

    mc1 = MultipoleKVCache()
    k1 = (mx.random.normal((1, 2, 10, 16), key=mx.random.key(2)) * 0.2).astype(mx.float32)
    mc1.update_and_fetch(k1, k1)

    bc = mc0.merge([mc0, mc1])
    assert bc._mp is None
    assert has_multipole_bias(bc) is True
    assert all_multipole_bias(bc, 2) is False
    assert multipole_deltas(bc, 2) == [d0, 0]
    assert bc.left_padding.tolist() == [0, p0 - 10]

    mask = multipole_mask(bc, bc._idx, 4, mx.float32)
    mx.eval(mask, mc0._mp.bias)
    assert mask.shape == (2, 4, 1, bc._idx)
    # Row 0: [0:4]=0, [4:4+cells]=repeated bias_0, [4+cells:]=0
    cells0 = mc0._mp.cells
    want_b0 = mx.repeat(mc0._mp.bias, 2, axis=1)
    assert mx.allclose(mask[0, :, 0, :4], mx.zeros((4, 4)), atol=1e-6)
    assert mx.allclose(mask[0, :, 0, 4 : 4 + cells0], want_b0[0], atol=1e-6)
    assert mx.allclose(mask[0, :, 0, 4 + cells0 :], mx.zeros((4, bc._idx - 4 - cells0)), atol=1e-6)
    # Row 1: uncompacted, left-padded at [0 : p0-10] with -inf and [p0-10:] with 0
    pad1 = p0 - 10
    assert bool(mx.all(mask[1, :, 0, :pad1] == -mx.inf).item())
    assert mx.allclose(mask[1, :, 0, pad1:], mx.zeros((4, bc._idx - pad1)), atol=1e-6)

    # All-compacted B=2 batch
    mc2 = MultipoleKVCache()
    mc2.update_and_fetch(k0, k0)
    assert compact_multipole_kv(mc2, scale=0.25, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1)
    bc_all = mc0.merge([mc0, mc2])
    assert all_multipole_bias(bc_all, 2) is True


def test_qwen4_batch_merge_compacted_plus_uncompacted_no_oob():
    """Merged B=2 compacted+uncompacted Qwen4 Attention matches solo row forward with zero OOB."""
    args = _qwen4_args()
    attn = qwen4_moe.Attention(args)
    attn.set_dtype(mx.float32)
    mx.eval(attn.parameters())

    # Row 0 compacted past budget=16; Row 1 short uncompacted (10 tokens)
    mc0, st0 = qwen4_moe.MultipoleMtpCache(), KVCache()
    k0 = (mx.random.normal((1, 2, 40, 64), key=mx.random.key(11)) * 0.1).astype(mx.float32)
    mc0.update_and_fetch(k0, k0)
    assert compact_multipole_kv(mc0, scale=0.125, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1)
    # Simulate wiped extra indexer cache on compacted row
    st0.keys = st0.values = None

    mc1, st1 = qwen4_moe.MultipoleMtpCache(), KVCache()
    k1 = (mx.random.normal((1, 2, 10, 64), key=mx.random.key(12)) * 0.1).astype(mx.float32)
    mc1.update_and_fetch(k1, k1)
    g1 = mx.zeros((1, 1, 10, 32), dtype=mx.float32)
    st1.update_and_fetch(g1, g1)

    x0 = mx.random.normal((1, 1, 64), key=mx.random.key(13)).astype(mx.float32)
    x1 = mx.random.normal((1, 1, 64), key=mx.random.key(14)).astype(mx.float32)

    y0_solo = attn(x0, mc0, st0)
    y1_solo = attn(x1, mc1, st1)

    # Rebuild fresh copies for batch merge
    mc0_b, st0_b = qwen4_moe.MultipoleMtpCache(), KVCache()
    mc0_b.update_and_fetch(k0, k0)
    compact_multipole_kv(mc0_b, scale=0.125, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1)
    mc1_b, st1_b = qwen4_moe.MultipoleMtpCache(), KVCache()
    mc1_b.update_and_fetch(k1, k1)
    st1_b.update_and_fetch(g1, g1)

    bc = mc0_b.merge([mc0_b, mc1_b])
    be = st0_b.merge([st0_b, st1_b])
    yb = attn(mx.concatenate([x0, x1], axis=0), bc, be)
    mx.eval(y0_solo, y1_solo, yb)
    assert float(mx.abs(yb[0:1] - y0_solo).max()) < 1e-4
    assert float(mx.abs(yb[1:2] - y1_solo).max()) < 1e-4


def test_extract_multipole_row_none_keys_and_filter():
    """extract_multipole_row handles keys=None safely and MultipoleKVCache.filter does not call missing super().filter."""
    mc = MultipoleKVCache(pinned_prefix=4)
    k = mx.zeros((1, 2, 40, 8), dtype=mx.float32)
    mc.update_and_fetch(k, k)
    assert compact_multipole_kv(mc, scale=0.25, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1)
    mc.filter(mx.array([0]))
    assert mc._mp.delta > 0 and mc.keys.shape[0] == 1

    # BatchKVCache with keys=None (e.g. wiped extra indexer cache)
    empty_b = BatchKVCache([0, 0])
    ex = extract_multipole_row(empty_b, 0)
    assert isinstance(ex, KVCache) and ex.keys is None

    empty_b.filter(mx.array([0]))
    mc.filter(mx.array([]))
    assert mc.keys is None and mc.offset == 0


def test_trim_multipole_fail_closed_and_want_states_disables_compaction():
    """trim_multipole fails closed past tail on single-stream and BatchKVCache; want_states disables compaction."""
    mc = MultipoleKVCache()
    k = mx.random.normal((1, 2, 40, 8), key=mx.random.key(21))
    mc.update_and_fetch(k, k)
    assert compact_multipole_kv(mc, scale=0.25, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1)
    prot = mc._mp.sink + mc._mp.cells
    tail = mc.offset - prot
    delta = mc._mp.delta
    prev_log = mc.logical_offset

    # Single-stream fail-closed
    with pytest.raises(ValueError, match="tail"):
        trim_multipole(mc, tail + 1)
    assert mc.logical_offset == prev_log  # unchanged

    # BatchKVCache-wrapped fail-closed
    bc = hybrid_batch._wrap_one(mc)
    with pytest.raises(ValueError, match="tail"):
        trim_multipole(bc, tail + 1)
    assert bc._idx == mc.offset

    # Exact tail trim preserves phys + delta == prev_log - drop
    assert trim_multipole(bc, 3) == 3
    assert bc._idx + delta == prev_log - 3

    # Compaction disabled when want_states=True
    mc2 = MultipoleKVCache()
    mc2.want_states = True
    mc2.update_and_fetch(k, k)
    assert compact_multipole_kv(mc2, scale=0.25, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1) is False
    assert mc2._mp.delta == 0


def test_multipole_default_bias_pure_ln_n_orthogonal_invariance():
    """Default Multipole cluster bias is pure ln(N_G) without query-orthogonal var_term hijacking."""
    mc = MultipoleKVCache()
    # Cell tokens vary strongly in dims 0..3; query only reads dims 4..7 (orthogonal to cell variation)
    cell_k = mx.concatenate(
        [mx.random.normal((1, 1, 16, 4), key=mx.random.key(31)) * 10.0, mx.zeros((1, 1, 16, 4))],
        axis=-1,
    )
    needle_k = mx.array([[[[0, 0, 0, 0, 2.0, 2.0, 2.0, 2.0]]] * 8], dtype=mx.float32).reshape(1, 1, 8, 8)
    k_all = mx.concatenate([mx.zeros((1, 1, 4, 8)), cell_k, needle_k], axis=2)
    v_all = mx.concatenate([mx.zeros((1, 1, 20, 8)), mx.ones((1, 1, 8, 8))], axis=2)
    mc.update_and_fetch(k_all, v_all)
    assert compact_multipole_kv(mc, scale=8**-0.5, chunk=4, sink=4, tail=8, radix=2, level_cap=2, min_batch_chunks=1)
    mx.eval(mc._mp.bias)
    # Level 1 (pool of 8 -> ln(8)) + Level 0 (pool of 4 -> ln(4))
    want_b = [math.log(8.0), math.log(4.0), math.log(4.0)]
    assert mx.allclose(mc._mp.bias[0, 0], mx.array(want_b, dtype=mx.float32), atol=1e-5)

    # Exact orthogonal invariance check vs uncompacted attention
    q = mx.array([[[[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]]]], dtype=mx.float32)
    out_exact = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=8**-0.5)
    mask = multipole_mask(mc, mc.offset, 1, mx.float32)
    out_mp = mx.fast.scaled_dot_product_attention(q, mc.keys, mc.values, scale=8**-0.5, mask=mask)
    mx.eval(out_exact, out_mp)
    assert float(mx.abs(out_mp - out_exact).max()) < 1e-5


def test_draft_layer_vs_attention_parity_and_batch_rotating_window():
    """DraftLayer.__call__ matches DraftAttention.__call__, and local BatchRotatingKVCache stays capped at W."""
    cfg = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "sliding_window_size": 16,
        "local_layer_ids": [0],
        "target_layer_ids": [0],
        "num_hidden_layers": 2,
        "block_size": 8,
        "markov_rank": 16,
    }
    mx.random.seed(404)
    lyr_g = inkling_draft.DraftLayer(cfg, 1)
    lyr_g.set_dtype(mx.float32)
    mx.eval(lyr_g.parameters())

    # Build compacted MultipoleKVCache
    mc = MultipoleKVCache()
    ctx = mx.random.normal((1, 40, 32), dtype=mx.float32)
    lyr_g.self_attn.absorb(ctx[:, :28], mc)
    compact_multipole_kv(mc, scale=16**-0.5, chunk=4, sink=4, tail=8, radix=2, min_batch_chunks=1)

    x_blk = mx.random.normal((1, 8, 32), dtype=mx.float32)
    # Unpacked path (DraftAttention.__call__)
    out_unpacked, res_unpacked = lyr_g(x_blk, None, mc)
    # Packed path (DraftLayer.__call__)
    lyr_g.pack(quant_bits=0)
    out_packed, res_packed = lyr_g(x_blk, None, mc)
    mx.eval(out_unpacked, out_packed, res_unpacked, res_packed)
    assert float(mx.abs(out_packed - out_unpacked).max()) < 1e-5
    assert float(mx.abs(res_packed - res_unpacked).max()) < 1e-5

    # Local BatchRotatingKVCache restricts history to exact window W=16
    lyr_l = inkling_draft.DraftLayer(cfg, 0)
    lyr_l.set_dtype(mx.float32)
    mx.eval(lyr_l.parameters())
    bc_rot = BatchRotatingKVCache(max_size=16, left_padding=[0])
    lyr_l.self_attn.absorb(ctx[:, :16], bc_rot)
    assert bc_rot.keys.shape[2] == 16
    lyr_l.self_attn.absorb(ctx[:, 16:26], bc_rot)
    assert bc_rot.keys.shape[2] == 16

    # Even if BatchRotatingKVCache temporarily holds > W keys (during want_states=True), _stored caps to W
    bc_rot.want_states = True
    lyr_l.self_attn.absorb(ctx[:, 26:32], bc_rot)
    assert bc_rot.keys.shape[2] > 16
    k_s, v_s = inkling_draft._stored(bc_rot, window=16)
    assert k_s.shape[2] == 16 and v_s.shape[2] == 16

    # Packed vs unpacked match on local BatchRotatingKVCache with left_padding
    bc_pad = BatchRotatingKVCache(max_size=16, left_padding=[4, 0])
    bc_pad.update_and_fetch(mx.random.normal((2, 2, 12, 16)), mx.random.normal((2, 2, 12, 16)))
    xb2 = mx.random.normal((2, 8, 32), dtype=mx.float32)
    ou2, _ = lyr_l(xb2, None, bc_pad)
    lyr_l.pack(quant_bits=0)
    op2, _ = lyr_l(xb2, None, bc_pad)
    mx.eval(ou2, op2)
    assert float(mx.abs(op2 - ou2).max()) < 1e-5
