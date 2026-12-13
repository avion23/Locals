"""Zero-CoW two-segment SplitKVCache / SplitIndexerCache / SharedBatchSplitKVCache tests for Qwen4 & Inkling."""

from __future__ import annotations

import mlx.core as mx
import pytest


def test_qwen4_fused_attention_2seg_matches_plain_without_concat(monkeypatch):
    """FusedAttention executes _SCORE_2SEG + _SPARSE_PASS1_2SEG across B=1 and B=2 ragged split caches
    without calling to_concat() or modifying frozen prefix buffers."""
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache

    from locals import qwen4_fast
    from locals.models import qwen4_moe as q
    from locals.split_kv import SharedBatchSplitKVCache, SplitIndexerCache, SplitKVCache

    mx.random.seed(17)
    args = q.TextArgs(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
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
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
    )
    attn = q.Attention(args)
    nn.quantize(attn, group_size=64, bits=8, mode="affine")
    attn.set_dtype(mx.bfloat16)
    mx.eval(attn.parameters())
    assert qwen4_fast.fuse_attention(attn)

    # Test both P divisible by r=4 (28) and P non-divisible by r=4 (26) to exercise raw_tail seam.
    for P in (28, 26):
        c_ref, s_ref = q.KVCache(), q.KVCache()
        x_pfx = mx.random.normal((1, P, 64), key=mx.random.key(P)).astype(mx.bfloat16)
        _ = attn(x_pfx, c_ref, s_ref)
        mx.eval(c_ref.keys, c_ref.values, s_ref.keys, s_ref.values)

        c_sp = SplitKVCache.from_kv_cache(c_ref, prefix_len=P)
        s_sp = SplitIndexerCache.from_kv_cache(s_ref, prefix_len=P, ratio=4)

        pk_id, pv_id = id(c_sp.prefix.keys), id(c_sp.prefix.values)
        pg_id = id(s_sp.prefix.values)

        def _forbid(*a, **kw):
            raise AssertionError("to_concat() must not be called on 2-seg FusedAttention fast path")

        monkeypatch.setattr(SplitKVCache, "to_concat", _forbid)
        monkeypatch.setattr(SplitIndexerCache, "to_concat", _forbid)
        monkeypatch.setattr(SharedBatchSplitKVCache, "to_concat", _forbid)

        # Verify L=1 step (across prefix->tail seam) and L=3 span (completing a group across seam).
        x1 = mx.random.normal((1, 1, 64), key=mx.random.key(P + 1)).astype(mx.bfloat16)
        x3 = mx.random.normal((1, 3, 64), key=mx.random.key(P + 2)).astype(mx.bfloat16)
        y1_ref = attn(x1, c_ref, s_ref)
        y3_ref = attn(x3, c_ref, s_ref)
        y1_sp = attn(x1, c_sp, s_sp)
        y3_sp = attn(x3, c_sp, s_sp)
        mx.eval(y1_ref, y3_ref, y1_sp, y3_sp)

        assert id(c_sp.prefix.keys) == pk_id and id(c_sp.prefix.values) == pv_id and id(s_sp.prefix.values) == pg_id
        assert float(mx.max(mx.abs(y1_sp.astype(mx.float32) - y1_ref.astype(mx.float32))).item()) < 0.03
        assert float(mx.max(mx.abs(y3_sp.astype(mx.float32) - y3_ref.astype(mx.float32))).item()) < 0.03

        # Now merge two diverging suffixes from the same FrozenPrefix into SharedBatchSplitKVCache (ragged B=2).
        c_r0, s_r0 = q.KVCache(), q.KVCache()
        c_r1, s_r1 = q.KVCache(), q.KVCache()
        _ = attn(x_pfx, c_r0, s_r0)
        _ = attn(x_pfx, c_r1, s_r1)
        xb0 = mx.random.normal((1, 2, 64), key=mx.random.key(P + 10)).astype(mx.bfloat16)
        xb1 = mx.random.normal((1, 5, 64), key=mx.random.key(P + 11)).astype(mx.bfloat16)
        _ = attn(xb0, c_r0, s_r0)
        _ = attn(xb1, c_r1, s_r1)
        mx.eval(c_r0.keys, s_r0.keys, c_r1.keys, s_r1.keys)

        c_b0 = SplitKVCache(prefix=c_sp.prefix)
        s_b0 = SplitIndexerCache(prefix=s_sp.prefix)
        c_b1 = SplitKVCache(prefix=c_sp.prefix)
        s_b1 = SplitIndexerCache(prefix=s_sp.prefix)
        _ = attn(xb0, c_b0, s_b0)
        _ = attn(xb1, c_b1, s_b1)
        bc_ref = BatchKVCache.merge([c_r0, c_r1])
        bs_ref = BatchKVCache.merge([s_r0, s_r1])
        bc_sp = SplitKVCache.merge([c_b0, c_b1])
        bs_sp = SplitIndexerCache.merge([s_b0, s_b1])
        assert isinstance(bc_sp, SharedBatchSplitKVCache) and isinstance(bs_sp, SharedBatchSplitKVCache)

        x_step = mx.random.normal((2, 1, 64), key=mx.random.key(P + 20)).astype(mx.bfloat16)
        yb_ref = attn(x_step, bc_ref, bs_ref)
        yb_sp = attn(x_step, bc_sp, bs_sp)
        mx.eval(yb_ref, yb_sp)
        assert float(mx.max(mx.abs(yb_sp.astype(mx.float32) - yb_ref.astype(mx.float32))).item()) < 0.03
        monkeypatch.undo()


def test_inkling_attend_2seg_and_tiled_split_match_single_buffer():
    """Inkling attend_2seg (seq=True & batched ragged seq=False) and attend_tiled(..., SPLIT_KV=True)
    match single-buffer attend/attend_tiled without concatenating the prefix."""
    from locals import inkling

    mx.random.seed(23)
    HQ, HKV, HD, R = 4, 2, 128, 8
    P, T_tail = 70, 6
    pk = mx.random.normal((1, HKV, P, HD), key=mx.random.key(1)).astype(mx.float16)
    pv = mx.random.normal((1, HKV, P, HD), key=mx.random.key(2)).astype(mx.float16)
    tk = mx.random.normal((1, HKV, T_tail, HD), key=mx.random.key(3)).astype(mx.float16)
    tv = mx.random.normal((1, HKV, T_tail, HD), key=mx.random.key(4)).astype(mx.float16)
    fk = mx.concatenate([pk, tk], axis=2)
    fv = mx.concatenate([pv, tv], axis=2)

    # 1. Single-stream seq=True M=4 via attend_2seg and attend_tiled
    M = 4
    q = mx.random.normal((M, HQ, HD), key=mx.random.key(5)).astype(mx.float16)
    bias = mx.random.normal((M, HQ, R), key=mx.random.key(6)).astype(mx.float16)
    sinks = mx.random.normal((M, HQ), key=mx.random.key(7)).astype(mx.float16)
    gate = mx.random.normal((M, HQ * HD), key=mx.random.key(8)).astype(mx.float16)
    S = P + T_tail
    counts = mx.array([S], dtype=mx.int32)
    pads0 = mx.array([0], dtype=mx.int32)

    out_ref = inkling.attend(q, fk, fv, bias, sinks, gate, 0, counts, 0.125, gate_at=0, window_size=0, seq=True)
    out_2s = inkling.attend_2seg(q, pk, pv, tk, tv, bias, sinks, gate, pads0, T_tail, counts, 0.125, gate_at=0, seq=True)
    out_t_ref = inkling.attend_tiled(q[None], fk, fv, bias[None], sinks[None], scale=0.125, window_size=0, q0=S - M, k0=0, idx=0, gate=gate[None], q_bhld=False).reshape(M, -1)
    out_t_2s = inkling.attend_tiled(
        q[None], tk, tv, bias[None], sinks[None], scale=0.125, window_size=0, q0=S - M, k0=0, idx=0, gate=gate[None],
        q_bhld=False, pkeys=pk, pvalues=pv, tail_len=T_tail, tail_pad=0,
    ).reshape(M, -1)
    mx.eval(out_ref, out_2s, out_t_ref, out_t_2s)
    assert float(mx.max(mx.abs(out_2s.astype(mx.float32) - out_ref.astype(mx.float32))).item()) < 5e-3
    assert float(mx.max(mx.abs(out_t_2s.astype(mx.float32) - out_t_ref.astype(mx.float32))).item()) < 5e-3

    # 2. Batched B=2 ragged decode (seq=False): row 0 has left_padding=2 (4 tail tokens), row 1 has left_padding=0 (6 tail tokens).
    tk_b = mx.concatenate([mx.zeros((1, HKV, 2, HD), dtype=mx.float16), tk[:, :, 2:, :]], axis=2)
    tv_b = mx.concatenate([mx.zeros((1, HKV, 2, HD), dtype=mx.float16), tv[:, :, 2:, :]], axis=2)
    tk_batch = mx.concatenate([tk_b, tk], axis=0)
    tv_batch = mx.concatenate([tv_b, tv], axis=0)
    # Full reference batch (right-justified ragged: [2 zeros, P prefix, 4 tail] vs [P prefix, 6 tail])
    fk_b0 = mx.concatenate([mx.zeros((1, HKV, 2, HD), dtype=mx.float16), pk, tk[:, :, 2:, :]], axis=2)
    fv_b0 = mx.concatenate([mx.zeros((1, HKV, 2, HD), dtype=mx.float16), pv, tv[:, :, 2:, :]], axis=2)
    fk_batch = mx.concatenate([fk_b0, fk], axis=0)
    fv_batch = mx.concatenate([fv_b0, fv], axis=0)

    qb = mx.random.normal((2, HQ, HD), key=mx.random.key(9)).astype(mx.float16)
    bias_b = mx.random.normal((2, HQ, R), key=mx.random.key(10)).astype(mx.float16)
    sinks_b = mx.random.normal((2, HQ), key=mx.random.key(11)).astype(mx.float16)
    gate_b = mx.random.normal((2, HQ * HD), key=mx.random.key(12)).astype(mx.float16)
    counts_b = mx.array([P + 4, P + 6], dtype=mx.int32)
    pads_b = mx.array([2, 0], dtype=mx.int32)

    out_b_ref = inkling.attend(qb, fk_batch, fv_batch, bias_b, sinks_b, gate_b, 0, counts_b, 0.125, gate_at=0, window_size=0, seq=False)
    out_b_2s = inkling.attend_2seg(qb, pk, pv, tk_batch, tv_batch, bias_b, sinks_b, gate_b, pads_b, T_tail, counts_b, 0.125, gate_at=0, seq=False)
    mx.eval(out_b_ref, out_b_2s)
    assert float(mx.max(mx.abs(out_b_2s.astype(mx.float32) - out_b_ref.astype(mx.float32))).item()) < 5e-3
