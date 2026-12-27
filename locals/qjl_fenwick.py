"""QJL-Fenwick Sparse KV-Cache Attention with Hardware POPCNT Routing & KIVI-3 In-Register Decode.

Implements Steps 0-5 of the QJL-Fenwick specification:
- Step 0: deterministic per-(visit, layer) Rademacher signs, exact orthonormal 128-dim FWHT-Rademacher
  transform Q(u) = (1/sqrt(128)) FWHT_128(eps * u), low-drift RoPE mask Pi_rot, and MLA SVD subspace V_64.
- Step 1: exact partition H_set = [0, S) U [S + M*C, n) with pre-allocated O(1) circular ring buffer
  for hot tail tokens (zero mx.concatenate on single-token decode).
- Step 2A: compact KIVI asymmetric 3-bit packing (32 values -> 3 uint32 words, zero wasted bits) with
  per-channel keys and per-token group-32 values (GQA) or shared c^KV / k^(R,0) (MLA).
- Step 2B: SoA 18-byte (1-bit) / 34-byte (2-bit Lloyd-Max) QJL micro-tile sketches (a = 4 tokens/tile).
- Step 2C: contiguous GPU FP32 Fenwick carry-stack (MAX_BITS = 24 roots, zero Python decode loops).
- Step 3: 4-bit bit-sliced query packing, native hardware popcount(uint) Metal router
  (`locals_qjl_popcnt_scan`), shared Top-k_s + per-head Top-k_g + rotating round-robin selection,
  and MLA virtual-group union deduplication.
- Step 4: O(1) Fenwick root lookup r = 31 - clz32(i ^ M), exact subtraction with count_D > 0 guard
  and Delta_D = 0, and fused GQA-shared Split-K Metal attention (`locals_qjl_fenwick_decode`) reading
  BF16 ring rows and KIVI-3 retrieved rows once per KV head with in-register unpacking, arithmetic
  R_bias distance, Fenwick residual streaming, Inkling sinks, fast::exp, and fused sigmoid(gate).
- Step 5: QjlFenwickKVCache, BatchQjlFenwickCache, QjlFenwickMLACache.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import mlx.core as mx
from mlx_lm.models import cache as _mlx_cache
from mlx_lm.models.cache import _BaseCache

from .dyadic_kv import apply_rope, rope_inv_freqs

_MAX_FENWICK_BITS = 24
_SLAB_GROW_CHUNKS = 32
_SKETCH_DIM = 128
_INV_SQRT_128 = 1.0 / math.sqrt(128.0)
_TWO_BIT_TAU_CONST = 0.9816  # Gaussian optimal 4-level Lloyd-Max threshold factor
_DEFAULT_NSPLIT = 4


# ── Config ───────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class QjlFenwickConfig:
    """Configuration for QJL-Fenwick sparse KV cache."""

    chunk_size: int = 64  # C
    subblock_size: int = 16  # B
    tile_size: int = 4  # a (tokens per micro-tile; C // a == 16 tiles/chunk)
    sink_tokens: int = 4  # S
    window_chunks: int = 8  # W (default 16 on Inkling so rel_extent=1024 stays hot)
    select_budget: int = 32  # P (max selected sub-blocks per KV head)
    k_shared: int = 16  # k_s
    k_head: int = 16  # k_g
    pin_recent: int = 0  # pinned most-recent evicted sub-blocks inside select_budget
    sketch_bits: int = 1  # 1 (18 B/tile) or 2 (34 B/tile)
    eta: float = 1.0  # Fenwick residual inclusion weight (0.0 or 1.0)
    rope_dims: int = 0
    rope_theta: float = 0.0
    rope_interleaved: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size != 64:
            raise ValueError(f"chunk_size must be 64 (got {self.chunk_size})")
        if self.subblock_size != 16:
            raise ValueError(f"subblock_size must be 16 (got {self.subblock_size})")
        if self.tile_size != 4:
            raise ValueError(f"tile_size must be 4 (got {self.tile_size})")
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0 (got {self.sink_tokens})")
        if self.window_chunks < 1:
            raise ValueError(f"window_chunks must be >= 1 (got {self.window_chunks})")
        if self.select_budget < 0:
            raise ValueError(f"select_budget must be >= 0 (got {self.select_budget})")
        if self.k_shared < 0 or self.k_head < 0:
            raise ValueError("k_shared and k_head must be >= 0")
        if self.pin_recent < 0:
            raise ValueError(f"pin_recent must be >= 0 (got {self.pin_recent})")
        if self.sketch_bits not in (1, 2):
            raise ValueError(f"sketch_bits must be 1 or 2 (got {self.sketch_bits})")
        if self.eta not in (0.0, 1.0):
            raise ValueError(f"eta must be 0.0 or 1.0 (got {self.eta})")
        if self.rope_dims < 0 or self.rope_dims % 2 != 0:
            raise ValueError(f"rope_dims must be non-negative and even (got {self.rope_dims})")

    @property
    def subblocks_per_chunk(self) -> int:
        return self.chunk_size // self.subblock_size  # 4

    @property
    def tiles_per_subblock(self) -> int:
        return self.subblock_size // self.tile_size  # 4

    @property
    def tiles_per_chunk(self) -> int:
        return self.chunk_size // self.tile_size  # 16

    @property
    def ring_capacity(self) -> int:
        return self.window_chunks * self.chunk_size + self.chunk_size

    @classmethod
    def from_env(cls, *, window_chunks: int = 16, sink_tokens: int = 4) -> "QjlFenwickConfig":
        env = os.environ
        return cls(
            sink_tokens=int(env.get("LOCALS_QJL_SINK", str(sink_tokens))),
            window_chunks=int(env.get("LOCALS_QJL_W", str(window_chunks))),
            select_budget=int(env.get("LOCALS_QJL_P", "32")),
            k_shared=int(env.get("LOCALS_QJL_KS", "16")),
            k_head=int(env.get("LOCALS_QJL_KG", "16")),
            pin_recent=int(env.get("LOCALS_QJL_PIN_RECENT", "0")),
            sketch_bits=int(env.get("LOCALS_QJL_SKETCH_BITS", "1")),
            eta=float(env.get("LOCALS_QJL_ETA", "1.0")),
        )


# ── Step 0: Offline Init (Rademacher, FWHT-128, Pi_rot, MLA SVD) ─────────────────────────

_H_CACHE: dict[int, mx.array] = {}
_RADEMACHER_CACHE: dict[Tuple[int, int, int], mx.array] = {}


def _hadamard_matrix(n: int, dtype=mx.float32) -> mx.array:
    """Normalized orthogonal Walsh-Hadamard matrix of power-of-two size ``n`` (H^T H = I, H = H^T)."""
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of two >= 2 (got {n})")
    base = _H_CACHE.get(n)
    if base is None:
        h = mx.array([[1.0]], dtype=mx.float32)
        while h.shape[0] < n:
            top = mx.concatenate([h, h], axis=1)
            bot = mx.concatenate([h, -h], axis=1)
            h = mx.concatenate([top, bot], axis=0)
        base = h * (1.0 / math.sqrt(float(n)))
        mx.eval(base)
        _H_CACHE[n] = base
    return base if dtype == mx.float32 else base.astype(dtype)


def rademacher_signs(layer_idx: int, dim: int = 128, visit_idx: int = 0) -> mx.array:
    """Deterministic Rademacher sign vector ``eps in {-1, +1}^dim`` seeded by ``(visit_idx, layer_idx)``."""
    key = (int(visit_idx), int(layer_idx), int(dim))
    cached = _RADEMACHER_CACHE.get(key)
    if cached is not None:
        return cached
    vals: List[float] = []
    ctr = 0
    while len(vals) < dim:
        digest = hashlib.sha256(f"qjl-fenwick-v1:{visit_idx}:{layer_idx}:{dim}:{ctr}".encode("utf-8")).digest()
        for byte in digest:
            for bit in range(8):
                if len(vals) == dim:
                    break
                vals.append(1.0 if ((byte >> bit) & 1) else -1.0)
        ctr += 1
    arr = mx.array(vals, dtype=mx.float32)
    mx.eval(arr)
    _RADEMACHER_CACHE[key] = arr
    return arr


def q_transform_128(u: mx.array, eps: mx.array) -> mx.array:
    """Exact orthonormal ``Q(u) = (1/sqrt(128)) * FWHT_128(eps * u)`` (``Q^T Q = I_128``)."""
    if u.shape[-1] != _SKETCH_DIM:
        raise ValueError(f"q_transform_128 requires last dim == 128 (got {u.shape[-1]})")
    if eps.shape != (_SKETCH_DIM,):
        raise ValueError(f"eps must have shape (128,) (got {eps.shape})")
    h128 = _hadamard_matrix(_SKETCH_DIM, mx.float32)
    scaled = u.astype(mx.float32) * eps.astype(mx.float32)
    return scaled @ h128


def low_drift_mask(
    inv_freqs: Optional[mx.array],
    d_rot: int,
    pad_to: int = 128,
    *,
    interleaved: bool = False,
) -> mx.array:
    """Low-drift RoPE projection mask ``J_sig = {m : 3 * theta_m < pi / 2}`` zero-padded to ``pad_to``."""
    if d_rot > pad_to:
        raise ValueError(f"d_rot ({d_rot}) must be <= pad_to ({pad_to})")
    if inv_freqs is None:
        if d_rot == pad_to:
            return mx.ones((pad_to,), dtype=mx.float32)
        return mx.concatenate([mx.ones((d_rot,), dtype=mx.float32), mx.zeros((pad_to - d_rot,), dtype=mx.float32)], axis=0)
    if d_rot % 2 != 0 or int(inv_freqs.shape[0]) * 2 != d_rot:
        raise ValueError(f"inv_freqs length {inv_freqs.shape[0]} incompatible with d_rot={d_rot}")
    keep = (3.0 * inv_freqs.astype(mx.float32) < (0.5 * math.pi)).astype(mx.float32)
    mask_rot = mx.repeat(keep, 2, axis=0) if interleaved else mx.concatenate([keep, keep], axis=0)
    if d_rot == pad_to:
        return mask_rot
    return mx.concatenate([mask_rot, mx.zeros((pad_to - d_rot,), dtype=mx.float32)], axis=0)


def pi_rot(x: mx.array, mask: mx.array) -> mx.array:
    """Apply ``Pi_rot``: zero pairs outside ``J_sig`` and zero-pad last dim to ``mask.shape[0]``."""
    d_in = x.shape[-1]
    d_out = mask.shape[0]
    if d_in > d_out:
        raise ValueError(f"input dim {d_in} exceeds mask dim {d_out}")
    if d_in == d_out:
        return x.astype(mx.float32) * mask.astype(mx.float32)
    pad_w = [(0, 0)] * (x.ndim - 1) + [(0, d_out - d_in)]
    padded = mx.pad(x.astype(mx.float32), pad_w)
    return padded * mask.astype(mx.float32)


def compute_mla_svd_subspace(
    w_uk_stack: mx.array,
    *,
    hadamard_512: bool = False,
    group_size: int = 16,
    rank: int = 64,
) -> Tuple[mx.array, List[List[int]]]:
    """Compute top-``rank`` right singular vectors ``V_64`` and cosine-grouped virtual head groups ``G_v``.

    Args:
        w_uk_stack: ``(H_q, d_nope, d_c)`` or ``(rows, d_c)``.
        hadamard_512: if True, apply orthonormal Walsh-Hadamard ``H_{d_c}`` to form ``V_tilde_64 = H V_64``.
        group_size: target virtual group size ``|G_v|`` (default 16).
        rank: singular subspace rank (default 64).
    Returns:
        ``(v_sub, groups)`` with ``v_sub`` shape ``(d_c, rank)`` FP32 orthonormal columns and
        ``groups`` partitioning ``0..H_q-1`` into lists of size ``<= group_size``.
    """
    if w_uk_stack.ndim == 3:
        h_q, d_nope, d_c = w_uk_stack.shape
        mat = w_uk_stack.astype(mx.float32).reshape(h_q * d_nope, d_c)
    elif w_uk_stack.ndim == 2:
        h_q = 0
        d_c = w_uk_stack.shape[1]
        mat = w_uk_stack.astype(mx.float32)
    else:
        raise ValueError(f"w_uk_stack must be 2D or 3D (got {w_uk_stack.shape})")
    if rank > min(mat.shape):
        raise ValueError(f"rank {rank} exceeds matrix min dim {min(mat.shape)}")
    _, _, vt = mx.linalg.svd(mat, stream=mx.cpu)
    v_sub = vt[:rank].T.astype(mx.float32)  # (d_c, rank)
    if hadamard_512:
        h_dc = _hadamard_matrix(d_c, mx.float32)
        v_sub = h_dc @ v_sub
    mx.eval(v_sub)

    if h_q == 0:
        return v_sub, []
    # Project each head's W_{UK,g} onto the SVD subspace and greedily partition by cosine similarity.
    proj = (w_uk_stack.astype(mx.float32) @ (v_sub if not hadamard_512 else (_hadamard_matrix(d_c, mx.float32) @ v_sub))).reshape(h_q, -1)
    norms = mx.maximum(mx.sqrt(mx.sum(proj * proj, axis=-1, keepdims=True)), 1e-12)
    unit = proj / norms
    sim = (unit @ unit.T).tolist()
    remaining = list(range(h_q))
    groups: List[List[int]] = []
    while remaining:
        seed = remaining.pop(0)
        if not remaining or group_size <= 1:
            groups.append([seed])
            continue
        take = min(group_size - 1, len(remaining))
        ordered = sorted(remaining, key=lambda idx: sim[seed][idx], reverse=True)
        picked = ordered[:take]
        picked_set = set(picked)
        remaining = [idx for idx in remaining if idx not in picked_set]
        groups.append([seed] + picked)
    return v_sub, groups


# ── Step 1: Partition & Indexing ─────────────────────────────────────────────────────────


def qjl_chunk_count(n: int, sink_tokens: int = 4, chunk_size: int = 64, window_chunks: int = 8) -> int:
    """Return finalized chunk count ``M = max(0, ceil((n - S) / C) - W)``."""
    if n <= sink_tokens:
        return 0
    return max(0, math.ceil((n - sink_tokens) / chunk_size) - window_chunks)


def enclosing_fenwick_root(chunk_idx: int, m_chunks: int) -> int:
    """Return unique enclosing active Fenwick root bit ``r = 31 - clz32(uint32(i ^ M))``."""
    if chunk_idx < 0 or chunk_idx >= m_chunks:
        raise ValueError(f"chunk_idx {chunk_idx} out of range [0, {m_chunks})")
    x = (int(chunk_idx) ^ int(m_chunks)) & 0xFFFFFFFF
    return x.bit_length() - 1


# ── Step 2A: Compact KIVI Asymmetric 3-Bit Pack / Unpack ─────────────────────────────────


def _pack_32x3bit(codes: mx.array) -> mx.array:
    """Pack ``(..., 32)`` integer codes in ``[0, 7]`` into ``(..., 3)`` ``uint32`` words (96 bits exact)."""
    if codes.shape[-1] != 32:
        raise ValueError(f"_pack_32x3bit requires last dim == 32 (got {codes.shape[-1]})")
    c = codes.astype(mx.uint32) & mx.array(7, dtype=mx.uint32)
    s0 = mx.array([0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30], dtype=mx.uint32)
    s1 = mx.array([1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31], dtype=mx.uint32)
    s2 = mx.array([2, 5, 8, 11, 14, 17, 20, 23, 26, 29], dtype=mx.uint32)
    w0 = mx.sum(c[..., 0:11] << s0, axis=-1).astype(mx.uint32)
    w1 = (c[..., 10] >> mx.array(2, dtype=mx.uint32)) | mx.sum(c[..., 11:22] << s1, axis=-1).astype(mx.uint32)
    w2 = (c[..., 21] >> mx.array(1, dtype=mx.uint32)) | mx.sum(c[..., 22:32] << s2, axis=-1).astype(mx.uint32)
    return mx.stack([w0, w1, w2], axis=-1)


def _unpack_32x3bit(words: mx.array) -> mx.array:
    """Unpack ``(..., 3)`` ``uint32`` words back into ``(..., 32)`` ``uint8`` codes in ``[0, 7]``."""
    if words.shape[-1] != 3:
        raise ValueError(f"_unpack_32x3bit requires last dim == 3 (got {words.shape[-1]})")
    u7 = mx.array(7, dtype=mx.uint32)
    w0 = words[..., 0:1]
    w1 = words[..., 1:2]
    w2 = words[..., 2:3]
    p0 = (w0 >> mx.array([0, 3, 6, 9, 12, 15, 18, 21, 24, 27], dtype=mx.uint32)) & u7
    c10 = ((w0 >> mx.array(30, dtype=mx.uint32)) | (w1 << mx.array(2, dtype=mx.uint32))) & u7
    p1 = (w1 >> mx.array([1, 4, 7, 10, 13, 16, 19, 22, 25, 28], dtype=mx.uint32)) & u7
    c21 = ((w1 >> mx.array(31, dtype=mx.uint32)) | (w2 << mx.array(1, dtype=mx.uint32))) & u7
    p2 = (w2 >> mx.array([2, 5, 8, 11, 14, 17, 20, 23, 26, 29], dtype=mx.uint32)) & u7
    return mx.concatenate([p0, c10, p1, c21, p2], axis=-1).astype(mx.uint8)


def pack_3bit(codes: mx.array) -> mx.array:
    """Pack ``(..., K*32)`` codes in ``[0, 7]`` into ``(..., K*3)`` ``uint32`` words."""
    d = codes.shape[-1]
    if d % 32 != 0:
        raise ValueError(f"pack_3bit requires last dim divisible by 32 (got {d})")
    n_blk = d // 32
    grouped = codes.reshape(*codes.shape[:-1], n_blk, 32)
    return _pack_32x3bit(grouped).reshape(*codes.shape[:-1], n_blk * 3)


def unpack_3bit(words: mx.array) -> mx.array:
    """Unpack ``(..., K*3)`` ``uint32`` words into ``(..., K*32)`` ``uint8`` codes in ``[0, 7]``."""
    w = words.shape[-1]
    if w % 3 != 0:
        raise ValueError(f"unpack_3bit requires last dim divisible by 3 (got {w})")
    n_blk = w // 3
    grouped = words.reshape(*words.shape[:-1], n_blk, 3)
    return _unpack_32x3bit(grouped).reshape(*words.shape[:-1], n_blk * 32)


def _kivi3_quantize_group_with_hat(x: mx.array, group_size: int) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Quantize along last dim and return ``(packed_u32, lo_fp16, alpha_fp16, x_hat_fp32)`` without unpack."""
    d = x.shape[-1]
    if d % group_size != 0 or group_size % 32 != 0:
        raise ValueError(f"dim {d} and group_size {group_size} must be compatible multiples of 32")
    n_grp = d // group_size
    xf = x.astype(mx.float32).reshape(*x.shape[:-1], n_grp, group_size)
    lo = mx.min(xf, axis=-1, keepdims=True)
    hi = mx.max(xf, axis=-1, keepdims=True)
    const = hi == lo
    alpha = mx.where(const, 0.0, (hi - lo) / 7.0)
    safe_alpha = mx.where(const, 1.0, alpha)
    codes_f = mx.where(const, 0.0, mx.clip(mx.floor((xf - lo) / safe_alpha + 0.5), 0.0, 7.0))
    codes = codes_f.astype(mx.uint8)
    packed = pack_3bit(codes.reshape(*x.shape[:-1], d))
    lo_f16 = lo.squeeze(-1).astype(mx.float16)
    alpha_f16 = alpha.squeeze(-1).astype(mx.float16)
    x_hat = (lo_f16.astype(mx.float32)[..., None] + alpha_f16.astype(mx.float32)[..., None] * codes_f).reshape(*x.shape[:-1], d)
    return packed, lo_f16, alpha_f16, x_hat


def kivi3_quantize_group(x: mx.array, group_size: int) -> Tuple[mx.array, mx.array, mx.array]:
    """Asymmetric 3-bit KIVI quantization along last dim with ``h == l`` constant-vector guard.

    Returns ``(packed_u32, lo_fp16, alpha_fp16)``.
    """
    packed, lo_f16, alpha_f16, _ = _kivi3_quantize_group_with_hat(x, group_size)
    return packed, lo_f16, alpha_f16


def kivi3_dequantize_group(packed: mx.array, lo: mx.array, alpha: mx.array, group_size: int) -> mx.array:
    """Inverse of ``kivi3_quantize_group`` returning FP32 tensor."""
    codes = unpack_3bit(packed).astype(mx.float32)
    d = codes.shape[-1]
    n_grp = d // group_size
    cf = codes.reshape(*codes.shape[:-1], n_grp, group_size)
    lf = lo.astype(mx.float32)[..., None]
    af = alpha.astype(mx.float32)[..., None]
    return (lf + af * cf).reshape(*codes.shape[:-1], d)


def kivi3_quantize_keys_per_channel(k_chunk: mx.array) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Quantize a 64-token key chunk ``(B, H_kv, 64, D)`` per-channel across the 64 tokens.

    Returns ``(k_q3, k_lo, k_alpha, k_hat)``:
      - ``k_q3``: ``(B, H_kv, D, 6)`` uint32
      - ``k_lo, k_alpha``: ``(B, H_kv, D)`` float16
      - ``k_hat``: ``(B, H_kv, 64, D)`` float32
    """
    if k_chunk.shape[2] != 64:
        raise ValueError(f"expected chunk len 64 (got {k_chunk.shape[2]})")
    kt = k_chunk.transpose(0, 1, 3, 2)  # (B, H_kv, D, 64)
    k_q3, k_lo, k_alpha, k_hat_t = _kivi3_quantize_group_with_hat(kt, group_size=64)
    return k_q3, k_lo.squeeze(-1), k_alpha.squeeze(-1), k_hat_t.transpose(0, 1, 3, 2)


def kivi3_quantize_keys_per_channel_batch(k_chunks: mx.array) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Batched per-channel KIVI-3 key quantize for ``(B, H_kv, N_c, 64, D)`` without unpack."""
    if k_chunks.shape[3] != 64:
        raise ValueError(f"expected chunk len 64 (got {k_chunks.shape[3]})")
    kt = k_chunks.transpose(0, 1, 2, 4, 3)  # (B, H_kv, N_c, D, 64)
    k_q3, k_lo, k_alpha, k_hat_t = _kivi3_quantize_group_with_hat(kt, group_size=64)
    return k_q3, k_lo.squeeze(-1), k_alpha.squeeze(-1), k_hat_t.transpose(0, 1, 2, 4, 3)


def kivi3_quantize_values_per_token(v_chunk: mx.array) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Quantize a 64-token value chunk ``(B, H_kv, 64, D)`` per-token with group size 32.

    Returns ``(v_q3, v_lo, v_alpha, v_hat)``:
      - ``v_q3``: ``(B, H_kv, 64, D/32 * 3)`` uint32
      - ``v_lo, v_alpha``: ``(B, H_kv, 64, D/32)`` float16
      - ``v_hat``: ``(B, H_kv, 64, D)`` float32
    """
    return _kivi3_quantize_group_with_hat(v_chunk, group_size=32)


def kivi3_quantize_values_per_token_batch(v_chunks: mx.array) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Batched per-token group-32 KIVI-3 value quantize for ``(B, H_kv, N_c, 64, D)`` without unpack."""
    return _kivi3_quantize_group_with_hat(v_chunks, group_size=32)


# ── Step 2B: 18-Byte (1-bit) / 34-Byte (2-bit) QJL Micro-Tile Sketch ─────────────────────


def _pack_128_bits_u32x4(bits: mx.array) -> mx.array:
    """Pack ``(..., 128)`` boolean/0-1 array into ``(..., 4)`` ``uint32`` words (LSB first)."""
    if bits.shape[-1] != _SKETCH_DIM:
        raise ValueError(f"expected last dim 128 (got {bits.shape[-1]})")
    b = bits.astype(mx.uint32).reshape(*bits.shape[:-1], 4, 32)
    shifts = mx.arange(32, dtype=mx.uint32)
    return mx.sum(b << shifts, axis=-1).astype(mx.uint32)


def _unpack_128_bits_u32x4(words: mx.array) -> mx.array:
    """Unpack ``(..., 4)`` ``uint32`` words into ``(..., 128)`` float32 ``{0, 1}``."""
    shifts = mx.arange(32, dtype=mx.uint32)
    bits = (words[..., None] >> shifts) & mx.array(1, dtype=mx.uint32)
    return bits.reshape(*words.shape[:-1], _SKETCH_DIM).astype(mx.float32)


def encode_qjl_micro_tiles(
    k_tiles: mx.array,
    eps: mx.array,
    mask: Optional[mx.array] = None,
    *,
    sketch_bits: int = 1,
) -> Tuple[mx.array, Optional[mx.array], mx.array]:
    """Encode micro-tile mean keys ``k_tiles`` ``(..., a, D)`` into 1-bit (18 B) or 2-bit (34 B) QJL sketches.

    Returns ``(k_sign_u32x4, k_mag_u32x4_or_None, gamma_fp16)``.
    """
    if sketch_bits not in (1, 2):
        raise ValueError(f"sketch_bits must be 1 or 2 (got {sketch_bits})")
    u_bar = mx.mean(k_tiles.astype(mx.float32), axis=-2)  # (..., D)
    u_sig = pi_rot(u_bar, mask) if mask is not None else u_bar
    w = q_transform_128(u_sig, eps)  # (..., 128)
    l2_sq = mx.sum(w * w, axis=-1)
    abs_w = mx.abs(w)
    sign_b = (w >= 0.0).astype(mx.uint32)
    k_sign = _pack_128_bits_u32x4(sign_b)
    if sketch_bits == 1:
        denom = mx.sum(abs_w, axis=-1)
        gamma = mx.where(denom > 0.0, l2_sq / mx.maximum(denom, 1e-30), 0.0).astype(mx.float16)
        return k_sign, None, gamma
    tau_2 = _TWO_BIT_TAU_CONST * mx.sqrt(mx.maximum(l2_sq * (1.0 / float(_SKETCH_DIM)), 0.0))
    mag_b = (abs_w > tau_2[..., None]).astype(mx.uint32)
    k_mag = _pack_128_bits_u32x4(mag_b)
    mult = 1.0 + 2.0 * mag_b.astype(mx.float32)
    denom = mx.sum(abs_w * mult, axis=-1)
    gamma = mx.where(denom > 0.0, l2_sq / mx.maximum(denom, 1e-30), 0.0).astype(mx.float16)
    return k_sign, k_mag, gamma


def decode_qjl_sketch_vectors(
    k_sign: mx.array,
    k_mag: Optional[mx.array],
    gamma: mx.array,
) -> mx.array:
    """Reconstruct ``gamma * s`` in ``R^128`` for exact unit tests / verification."""
    s = 2.0 * _unpack_128_bits_u32x4(k_sign) - 1.0
    if k_mag is not None:
        m = _unpack_128_bits_u32x4(k_mag)
        s = s * (1.0 + 2.0 * m)
    return s * gamma.astype(mx.float32)[..., None]


# ── Step 3A/3B: 4-Bit Bit-Sliced Query Packing & Hardware POPCNT Metal Router ───────────


def pack_query_bitsliced_4bit_reference(q_sig: mx.array, eps: mx.array) -> Tuple[mx.array, mx.array]:
    """Reference Python/MLX implementation of 4-bit bit-sliced query packing (for differential tests)."""
    q_tilde = q_transform_128(q_sig, eps)  # (B, H_q, 128)
    q_min = mx.min(q_tilde, axis=-1, keepdims=True)
    q_max = mx.max(q_tilde, axis=-1, keepdims=True)
    const = q_max == q_min
    dq = mx.where(const, 0.0, (q_max - q_min) / 15.0)
    safe_dq = mx.where(const, 1.0, dq)
    q_int = mx.where(const, 0.0, mx.clip(mx.round((q_tilde - q_min) / safe_dq), 0.0, 15.0)).astype(mx.uint32)
    u1 = mx.array(1, dtype=mx.uint32)
    planes = [_pack_128_bits_u32x4((q_int >> mx.array(p, dtype=mx.uint32)) & u1) for p in range(4)]
    q_planes = mx.stack(planes, axis=-2)  # (B, H_q, 4, 4)
    neg_dq_sum = -dq.squeeze(-1) * mx.sum(q_int.astype(mx.float32), axis=-1)
    q_meta = mx.stack([q_min.squeeze(-1), dq.squeeze(-1), neg_dq_sum], axis=-1).astype(mx.float32)
    return q_planes, q_meta


_PACK_QUERY_SRC = """
    // One simdgroup (32 lanes) per (b, h_q). Each lane loads 4 contiguous floats, applies eps,
    // runs exact 7-stage in-register FWHT-128 butterfly (2 local + 5 simd_shuffle_xor), computes
    // warp min/max, quantizes to 4-bit rint, packs 4 bitplanes via simd_shuffle_xor, and sums.
    const uint hq = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;

    const size_t q_base = (size_t(b) * H_Q + hq) * 128 + lane * 4;
    const uint e0 = lane * 4;
    float x0 = float(q_sig[q_base + 0]) * eps[e0 + 0];
    float x1 = float(q_sig[q_base + 1]) * eps[e0 + 1];
    float x2 = float(q_sig[q_base + 2]) * eps[e0 + 2];
    float x3 = float(q_sig[q_base + 3]) * eps[e0 + 3];

    // Local butterfly stages (stride 1, stride 2).
    const float a0 = x0 + x1;
    const float a1 = x0 - x1;
    const float a2 = x2 + x3;
    const float a3 = x2 - x3;
    x0 = a0 + a2;
    x2 = a0 - a2;
    x1 = a1 + a3;
    x3 = a1 - a3;

    // Cross-lane butterfly stages (stride 4, 8, 16, 32, 64 -> off = 1, 2, 4, 8, 16).
    for (uint off = 1u; off <= 16u; off <<= 1) {
        const bool high = (lane & off) != 0u;
        const float o0 = simd_shuffle_xor(x0, off);
        const float o1 = simd_shuffle_xor(x1, off);
        const float o2 = simd_shuffle_xor(x2, off);
        const float o3 = simd_shuffle_xor(x3, off);
        x0 = high ? (o0 - x0) : (x0 + o0);
        x1 = high ? (o1 - x1) : (x1 + o1);
        x2 = high ? (o2 - x2) : (x2 + o2);
        x3 = high ? (o3 - x3) : (x3 + o3);
    }

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    x0 *= INV_SQRT_128;
    x1 *= INV_SQRT_128;
    x2 *= INV_SQRT_128;
    x3 *= INV_SQRT_128;

    const float q_min = simd_min(min(min(x0, x1), min(x2, x3)));
    const float q_max = simd_max(max(max(x0, x1), max(x2, x3)));
    const bool is_const = (q_max == q_min);
    const float dq = is_const ? 0.0f : (q_max - q_min) / 15.0f;

    uint q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
    if (!is_const) {
        q0 = uint(clamp(rint((x0 - q_min) / dq), 0.0f, 15.0f));
        q1 = uint(clamp(rint((x1 - q_min) / dq), 0.0f, 15.0f));
        q2 = uint(clamp(rint((x2 - q_min) / dq), 0.0f, 15.0f));
        q3 = uint(clamp(rint((x3 - q_min) / dq), 0.0f, 15.0f));
    }

    const size_t p_base = (size_t(b) * H_Q + hq) * 16;
    const uint lane_sh = (lane & 7u) * 4u;
    const uint word_idx = lane >> 3;
    const bool is_writer = (lane & 7u) == 0u;
    for (uint p = 0u; p < 4u; ++p) {
        const uint nib = ((q0 >> p) & 1u)
                       | (((q1 >> p) & 1u) << 1)
                       | (((q2 >> p) & 1u) << 2)
                       | (((q3 >> p) & 1u) << 3);
        uint packed = nib << lane_sh;
        packed |= simd_shuffle_xor(packed, 1u);
        packed |= simd_shuffle_xor(packed, 2u);
        packed |= simd_shuffle_xor(packed, 4u);
        if (is_writer) {
            q_planes[p_base + size_t(p) * 4u + word_idx] = packed;
        }
    }

    const uint total_sum = simd_sum(q0 + q1 + q2 + q3);
    if (lane == 0u) {
        const size_t m_base = (size_t(b) * H_Q + hq) * 3;
        q_meta[m_base + 0] = q_min;
        q_meta[m_base + 1] = dq;
        q_meta[m_base + 2] = -dq * float(total_sum);
    }
"""

_PACK_QUERY_KERNEL = None


def _get_pack_query_kernel():
    global _PACK_QUERY_KERNEL
    if _PACK_QUERY_KERNEL is None:
        _PACK_QUERY_KERNEL = mx.fast.metal_kernel(
            name="locals_qjl_pack_query",
            source=_PACK_QUERY_SRC,
            input_names=["q_sig", "eps"],
            output_names=["q_planes", "q_meta"],
        )
    return _PACK_QUERY_KERNEL


def pack_query_bitsliced_4bit(q_sig: mx.array, eps: mx.array) -> Tuple[mx.array, mx.array]:
    """Fused Metal kernel packing ``q_sig`` ``(B, H_q, 128)`` into 4-bit bit-sliced planes for hardware ``popcount``.

    Returns:
      - ``q_planes``: ``(B, H_q, 4, 4)`` ``uint32`` (4 bitplanes x 4 words = 128 dims).
      - ``q_meta``: ``(B, H_q, 3)`` ``float32`` containing ``[q_min, dq, -dq * sum(q_int)]``.
    """
    b_sz, h_q, d = q_sig.shape
    if d != _SKETCH_DIM:
        raise ValueError(f"pack_query_bitsliced_4bit requires last dim == 128 (got {d})")
    if eps.shape != (_SKETCH_DIM,):
        raise ValueError(f"eps must have shape (128,) (got {eps.shape})")
    q_planes, q_meta = _get_pack_query_kernel()(
        inputs=[mx.contiguous(q_sig), mx.contiguous(eps.astype(mx.float32))],
        template=[("H_Q", h_q), ("T", q_sig.dtype)],
        grid=(h_q * 32, b_sz, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_sz, h_q, 4, 4), (b_sz, h_q, 3)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return q_planes, q_meta


_POPCNT_SCAN_SRC = """
    // One thread per (subblock_b, head_hq, batch_row).
    // Uses native hardware popcount(uint) over uint4 loads across 4 micro-tiles per sub-block,
    // taking max_{u=0..3} to preserve single-tile needle spikes (Step 3B).
    const uint sb = thread_position_in_grid.x;
    const uint hq = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const int n_sb = meta[0];
    const int cap_tiles = meta[1];
    if (int(sb) >= n_sb) return;
    const uint h_kv = hq / G_REP;

    const size_t qm_base = (size_t(b) * H_Q + hq) * 3;
    const float q_min = q_meta[qm_base + 0];
    const float dq = q_meta[qm_base + 1];
    const float neg_dq_sum = q_meta[qm_base + 2];
    if (dq == 0.0f) {
        out[(size_t(b) * H_Q + hq) * size_t(n_sb) + sb] = 0.0f;
        return;
    }

    const size_t q_base = (size_t(b) * H_Q + hq) * 16;
    const uint4 bp0 = *((const device uint4*)(q_planes + q_base + 0));
    const uint4 bp1 = *((const device uint4*)(q_planes + q_base + 4));
    const uint4 bp2 = *((const device uint4*)(q_planes + q_base + 8));
    const uint4 bp3 = *((const device uint4*)(q_planes + q_base + 12));

    const size_t t_row = (size_t(b) * H_KV + h_kv) * size_t(cap_tiles);
    const size_t t0 = size_t(sb) * 4;
    float best = -INFINITY;
    for (uint u = 0; u < 4; ++u) {
        const size_t ti = t_row + t0 + u;
        const uint4 ks = *((const device uint4*)(k_sign + ti * 4));
        const uint c_ks = popcount(ks.x) + popcount(ks.y) + popcount(ks.z) + popcount(ks.w);
        const uint p0 = popcount(bp0.x & ks.x) + popcount(bp0.y & ks.y) + popcount(bp0.z & ks.z) + popcount(bp0.w & ks.w);
        const uint p1 = popcount(bp1.x & ks.x) + popcount(bp1.y & ks.y) + popcount(bp1.z & ks.z) + popcount(bp1.w & ks.w);
        const uint p2 = popcount(bp2.x & ks.x) + popcount(bp2.y & ks.y) + popcount(bp2.z & ks.z) + popcount(bp2.w & ks.w);
        const uint p3 = popcount(bp3.x & ks.x) + popcount(bp3.y & ks.y) + popcount(bp3.z & ks.z) + popcount(bp3.w & ks.w);
        float dot_q = q_min * (2.0f * float(c_ks) - 128.0f)
                    + 2.0f * dq * float(p0 + (p1 << 1) + (p2 << 2) + (p3 << 3))
                    + neg_dq_sum;
        if constexpr (SKETCH_BITS == 2) {
            const uint4 km = *((const device uint4*)(k_mag + ti * 4));
            const uint4 ksm = ks & km;
            const uint c_km = popcount(km.x) + popcount(km.y) + popcount(km.z) + popcount(km.w);
            const uint c_ksm = popcount(ksm.x) + popcount(ksm.y) + popcount(ksm.z) + popcount(ksm.w);
            const uint m0 = popcount(bp0.x & km.x) + popcount(bp0.y & km.y) + popcount(bp0.z & km.z) + popcount(bp0.w & km.w);
            const uint m1 = popcount(bp1.x & km.x) + popcount(bp1.y & km.y) + popcount(bp1.z & km.z) + popcount(bp1.w & km.w);
            const uint m2 = popcount(bp2.x & km.x) + popcount(bp2.y & km.y) + popcount(bp2.z & km.z) + popcount(bp2.w & km.w);
            const uint m3 = popcount(bp3.x & km.x) + popcount(bp3.y & km.y) + popcount(bp3.z & km.z) + popcount(bp3.w & km.w);
            const uint sm0 = popcount(bp0.x & ksm.x) + popcount(bp0.y & ksm.y) + popcount(bp0.z & ksm.z) + popcount(bp0.w & ksm.w);
            const uint sm1 = popcount(bp1.x & ksm.x) + popcount(bp1.y & ksm.y) + popcount(bp1.z & ksm.z) + popcount(bp1.w & ksm.w);
            const uint sm2 = popcount(bp2.x & ksm.x) + popcount(bp2.y & ksm.y) + popcount(bp2.z & ksm.z) + popcount(bp2.w & ksm.w);
            const uint sm3 = popcount(bp3.x & ksm.x) + popcount(bp3.y & ksm.y) + popcount(bp3.z & ksm.z) + popcount(bp3.w & ksm.w);
            const float sum_m = float(m0 + (m1 << 1) + (m2 << 2) + (m3 << 3));
            const float sum_sm = float(sm0 + (sm1 << 1) + (sm2 << 2) + (sm3 << 3));
            dot_q += q_min * (4.0f * float(c_ksm) - 2.0f * float(c_km))
                   + dq * (4.0f * sum_sm - 2.0f * sum_m);
        }
        best = max(best, float(gamma[ti]) * dot_q);
    }
    out[(size_t(b) * H_Q + hq) * size_t(n_sb) + sb] = best * scale[0];
"""

_POPCNT_KERNEL = None


def _get_popcnt_kernel():
    global _POPCNT_KERNEL
    if _POPCNT_KERNEL is None:
        _POPCNT_KERNEL = mx.fast.metal_kernel(
            name="locals_qjl_popcnt_scan",
            source=_POPCNT_SCAN_SRC,
            input_names=["q_planes", "q_meta", "k_sign", "k_mag", "gamma", "scale", "meta"],
            output_names=["out"],
        )
    return _POPCNT_KERNEL


def popcnt_scan_metal(
    q_planes: mx.array,
    q_meta: mx.array,
    k_sign: mx.array,
    k_mag: Optional[mx.array],
    gamma: mx.array,
    n_subblocks: int,
    scale: float,
    *,
    sketch_bits: int = 1,
) -> mx.array:
    """Run ``locals_qjl_popcnt_scan`` returning sub-block scores ``(B, H_q, n_subblocks)`` FP32."""
    b_sz, h_q = q_planes.shape[0], q_planes.shape[1]
    h_kv, cap_tiles = k_sign.shape[1], k_sign.shape[2]
    g_rep = h_q // h_kv
    if n_subblocks <= 0:
        return mx.zeros((b_sz, h_q, 0), dtype=mx.float32)
    km = mx.contiguous(k_mag) if (sketch_bits == 2 and k_mag is not None) else mx.zeros((1,), dtype=mx.uint32)
    meta = mx.array([int(n_subblocks), int(cap_tiles)], dtype=mx.int32)
    sc = mx.array([float(scale)], dtype=mx.float32)
    tg_x = min(64, max(32, n_subblocks))
    grid_x = ((n_subblocks + tg_x - 1) // tg_x) * tg_x
    (out,) = _get_popcnt_kernel()(
        inputs=[
            mx.contiguous(q_planes.astype(mx.uint32)),
            mx.contiguous(q_meta.astype(mx.float32)),
            mx.contiguous(k_sign.astype(mx.uint32)),
            km,
            mx.contiguous(gamma.astype(mx.float16)),
            sc,
            meta,
        ],
        template=[("H_Q", h_q), ("H_KV", h_kv), ("G_REP", g_rep), ("SKETCH_BITS", sketch_bits)],
        grid=(grid_x, h_q, b_sz),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(b_sz, h_q, n_subblocks)],
        output_dtypes=[mx.float32],
    )
    return out


# ── Step 3C: Shared + Rotating Round-Robin Selection (GPU Metal + Reference) ─────────────

_SELECT_RR_SRC = """
    // One threadgroup (NSG * 32 threads) per (b, h_kv). Zero host syncs.
    // Selects S_shared (Top_{k_s} of max_{g in G} s_{g, *}), per-head N_g (Top_{k_g} excluding S_shared),
    // and merges via rotating round-robin order_RR^t = ((t + h) mod G) with backfill up to p_eff.
    // When USE_FAST (n_sub <= 2048):
    //   - Phase 1 & 4 cache max_g scores[g, i] in TG memory (8 KB) with O(1) bitmask tracking (tg_used[64]).
    //   - Phase 2 runs all G_REP heads in parallel across simdgroups using only register bitmasks
    //     (mask_lo/mask_hi) and warp simd_shuffle_xor — ZERO threadgroup barriers inside the kg_eff loop.
    constexpr uint TG = NSG * 32;
    constexpr uint FAST_CAP = USE_FAST ? 2048u : 1u;
    constexpr uint USED_WORDS = USE_FAST ? 64u : 1u;
    const uint h_kv = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int n_sub = meta[0];
    const int p_eff = meta[1];
    const int ks_eff = meta[2];
    const int kg_eff = meta[3];
    const int t_step = meta[4];

    const size_t base_b = (size_t(b) * H_Q + size_t(h_kv) * G_REP) * size_t(n_sub);
    const size_t out_base = (size_t(b) * H_KV + h_kv) * size_t(p_eff);

    threadgroup float tg_val[NSG];
    threadgroup int tg_idx[NSG];
    threadgroup int tg_chosen[P_MAX];
    threadgroup int tg_ph[G_REP][KG_MAX];
    threadgroup int tg_ph_len[G_REP];
    threadgroup int tg_n_chosen;
    threadgroup int tg_best_idx;
    threadgroup float tg_shared[FAST_CAP];
    threadgroup uint tg_used[USED_WORDS];

    if constexpr (USE_FAST) {
        // Coalesced build of shared_sc[i] = max_g scores[g, i] and clear exact bitmask.
        for (int i = int(tid); i < n_sub; i += int(TG)) {
            float sv = scores[base_b + size_t(i)];
            for (uint g = 1; g < G_REP; ++g) {
                sv = max(sv, scores[base_b + size_t(g) * size_t(n_sub) + size_t(i)]);
            }
            tg_shared[i] = sv;
        }
        for (uint w = tid; w < USED_WORDS; w += TG) tg_used[w] = 0u;
        if (tid == 0) tg_n_chosen = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1) Shared Top_{k_s} from TG cache with O(1) bitmask skip.
        for (int pick = 0; pick < ks_eff; ++pick) {
            float lv = -INFINITY;
            int li = -1;
            for (int i = int(tid); i < n_sub; i += int(TG)) {
                if ((tg_used[uint(i) >> 5] & (1u << (uint(i) & 31u))) != 0u) continue;
                const float sv = tg_shared[i];
                if (li < 0 || sv > lv || (sv == lv && i < li)) {
                    lv = sv;
                    li = i;
                }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(lv, off);
                const int oi = simd_shuffle_xor(li, off);
                if (oi >= 0 && (li < 0 || ov > lv || (ov == lv && oi < li))) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0) {
                tg_val[sg] = lv;
                tg_idx[sg] = li;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float bv = -INFINITY;
                int bi = -1;
                for (uint u = 0; u < NSG; ++u) {
                    const float uv = tg_val[u];
                    const int ui = tg_idx[u];
                    if (ui >= 0 && (bi < 0 || uv > bv || (uv == bv && ui < bi))) {
                        bv = uv;
                        bi = ui;
                    }
                }
                tg_chosen[pick] = bi;
                if (bi >= 0) tg_used[uint(bi) >> 5] |= (1u << (uint(bi) & 31u));
                tg_n_chosen = pick + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2) Per-head Top_{k_g} in parallel across simdgroups — ZERO TG barriers inside kg_eff loop.
        const int n_iters = (n_sub + 31) >> 5;
        for (uint g = sg; g < G_REP; g += NSG) {
            const size_t g_base = base_b + size_t(g) * size_t(n_sub);
            uint mask_lo = 0xFFFFFFFFu;
            uint mask_hi = 0xFFFFFFFFu;
            for (int k = 0; k < n_iters; ++k) {
                const int idx = (k << 5) + int(lane);
                if (idx < n_sub && ((tg_used[k] >> lane) & 1u) == 0u) {
                    if (k < 32) mask_lo &= ~(1u << uint(k));
                    else mask_hi &= ~(1u << uint(k - 32));
                }
            }
            int ph_len = 0;
            for (int rank = 0; rank < kg_eff; ++rank) {
                float lv = -INFINITY;
                int li = -1;
                uint active_lo = ~mask_lo;
                while (active_lo != 0u) {
                    const uint k = ctz(active_lo);
                    active_lo &= (active_lo - 1u);
                    const int idx = int(k << 5) + int(lane);
                    const float sv = scores[g_base + size_t(idx)];
                    if (li < 0 || sv > lv || (sv == lv && idx < li)) {
                        lv = sv;
                        li = idx;
                    }
                }
                uint active_hi = ~mask_hi;
                while (active_hi != 0u) {
                    const uint k = ctz(active_hi) + 32u;
                    active_hi &= (active_hi - 1u);
                    const int idx = int(k << 5) + int(lane);
                    const float sv = scores[g_base + size_t(idx)];
                    if (li < 0 || sv > lv || (sv == lv && idx < li)) {
                        lv = sv;
                        li = idx;
                    }
                }
                for (uint off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_xor(lv, off);
                    const int oi = simd_shuffle_xor(li, off);
                    if (oi >= 0 && (li < 0 || ov > lv || (ov == lv && oi < li))) {
                        lv = ov;
                        li = oi;
                    }
                }
                if (li < 0) break;
                if (lane == 0) tg_ph[g][rank] = li;
                ph_len = rank + 1;
                if ((uint(li) & 31u) == lane) {
                    const uint bk = uint(li) >> 5;
                    if (bk < 32u) mask_lo |= (1u << bk);
                    else mask_hi |= (1u << (bk - 32u));
                }
            }
            if (lane == 0) tg_ph_len[g] = ph_len;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Rotating round-robin merge in thread 0 using O(1) tg_used bitmask.
        if (tid == 0) {
            int n_ch = tg_n_chosen;
            for (int rank = 0; rank < kg_eff && n_ch < p_eff; ++rank) {
                for (uint h = 0; h < G_REP && n_ch < p_eff; ++h) {
                    const uint g = uint((t_step + int(h)) % int(G_REP));
                    if (rank < tg_ph_len[g]) {
                        const int cand = tg_ph[g][rank];
                        const uint wd = uint(cand) >> 5;
                        const uint bt = 1u << (uint(cand) & 31u);
                        if ((tg_used[wd] & bt) == 0u) {
                            tg_used[wd] |= bt;
                            tg_chosen[n_ch++] = cand;
                        }
                    }
                }
            }
            tg_n_chosen = n_ch;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Backfill from TG cache with O(1) bitmask skip.
        while (tg_n_chosen < p_eff) {
            const int n_ch = tg_n_chosen;
            float lv = -INFINITY;
            int li = -1;
            for (int i = int(tid); i < n_sub; i += int(TG)) {
                if ((tg_used[uint(i) >> 5] & (1u << (uint(i) & 31u))) != 0u) continue;
                const float sv = tg_shared[i];
                if (li < 0 || sv > lv || (sv == lv && i < li)) {
                    lv = sv;
                    li = i;
                }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(lv, off);
                const int oi = simd_shuffle_xor(li, off);
                if (oi >= 0 && (li < 0 || ov > lv || (ov == lv && oi < li))) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0) {
                tg_val[sg] = lv;
                tg_idx[sg] = li;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float bv = -INFINITY;
                int bi = -1;
                for (uint u = 0; u < NSG; ++u) {
                    const float uv = tg_val[u];
                    const int ui = tg_idx[u];
                    if (ui >= 0 && (bi < 0 || uv > bv || (uv == bv && ui < bi))) {
                        bv = uv;
                        bi = ui;
                    }
                }
                if (bi >= 0) {
                    tg_chosen[n_ch] = bi;
                    tg_used[uint(bi) >> 5] |= (1u << (uint(bi) & 31u));
                }
                tg_n_chosen = n_ch + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // Exact fallback for n_sub > 2048 (e.g. >32K context).
        if (tid == 0) tg_n_chosen = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int pick = 0; pick < ks_eff; ++pick) {
            float lv = -INFINITY;
            int li = -1;
            for (int i = int(tid); i < n_sub; i += int(TG)) {
                bool used = false;
                for (int c = 0; c < pick; ++c) {
                    if (tg_chosen[c] == i) { used = true; break; }
                }
                if (used) continue;
                float sv = scores[base_b + size_t(i)];
                for (uint g = 1; g < G_REP; ++g) {
                    sv = max(sv, scores[base_b + size_t(g) * size_t(n_sub) + size_t(i)]);
                }
                if (li < 0 || sv > lv || (sv == lv && i < li)) {
                    lv = sv;
                    li = i;
                }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(lv, off);
                const int oi = simd_shuffle_xor(li, off);
                if (oi >= 0 && (li < 0 || ov > lv || (ov == lv && oi < li))) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0) {
                tg_val[sg] = lv;
                tg_idx[sg] = li;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float bv = -INFINITY;
                int bi = -1;
                for (uint u = 0; u < NSG; ++u) {
                    const float uv = tg_val[u];
                    const int ui = tg_idx[u];
                    if (ui >= 0 && (bi < 0 || uv > bv || (uv == bv && ui < bi))) {
                        bv = uv;
                        bi = ui;
                    }
                }
                tg_chosen[pick] = bi;
                tg_n_chosen = pick + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint g = 0; g < G_REP; ++g) {
            const size_t g_base = base_b + size_t(g) * size_t(n_sub);
            if (tid == 0) tg_ph_len[g] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int rank = 0; rank < kg_eff; ++rank) {
                float lv = -INFINITY;
                int li = -1;
                for (int i = int(tid); i < n_sub; i += int(TG)) {
                    bool used = false;
                    for (int c = 0; c < ks_eff; ++c) {
                        if (tg_chosen[c] == i) { used = true; break; }
                    }
                    if (!used) {
                        for (int r0 = 0; r0 < rank; ++r0) {
                            if (tg_ph[g][r0] == i) { used = true; break; }
                        }
                    }
                    if (used) continue;
                    const float sv = scores[g_base + size_t(i)];
                    if (li < 0 || sv > lv || (sv == lv && i < li)) {
                        lv = sv;
                        li = i;
                    }
                }
                for (uint off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_xor(lv, off);
                    const int oi = simd_shuffle_xor(li, off);
                    if (oi >= 0 && (li < 0 || ov > lv || (ov == lv && oi < li))) {
                        lv = ov;
                        li = oi;
                    }
                }
                if (lane == 0) {
                    tg_val[sg] = lv;
                    tg_idx[sg] = li;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float bv = -INFINITY;
                    int bi = -1;
                    for (uint u = 0; u < NSG; ++u) {
                        const float uv = tg_val[u];
                        const int ui = tg_idx[u];
                        if (ui >= 0 && (bi < 0 || uv > bv || (uv == bv && ui < bi))) {
                            bv = uv;
                            bi = ui;
                        }
                    }
                    tg_best_idx = bi;
                    if (bi >= 0) {
                        tg_ph[g][rank] = bi;
                        tg_ph_len[g] = rank + 1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tg_best_idx < 0) break;
            }
        }

        if (tid == 0) {
            int n_ch = tg_n_chosen;
            for (int rank = 0; rank < kg_eff && n_ch < p_eff; ++rank) {
                for (uint h = 0; h < G_REP && n_ch < p_eff; ++h) {
                    const uint g = uint((t_step + int(h)) % int(G_REP));
                    if (rank < tg_ph_len[g]) {
                        const int cand = tg_ph[g][rank];
                        bool seen = false;
                        for (int c = 0; c < n_ch; ++c) {
                            if (tg_chosen[c] == cand) { seen = true; break; }
                        }
                        if (!seen) tg_chosen[n_ch++] = cand;
                    }
                }
            }
            tg_n_chosen = n_ch;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        while (tg_n_chosen < p_eff) {
            const int n_ch = tg_n_chosen;
            float lv = -INFINITY;
            int li = -1;
            for (int i = int(tid); i < n_sub; i += int(TG)) {
                bool used = false;
                for (int c = 0; c < n_ch; ++c) {
                    if (tg_chosen[c] == i) { used = true; break; }
                }
                if (used) continue;
                float sv = scores[base_b + size_t(i)];
                for (uint g = 1; g < G_REP; ++g) {
                    sv = max(sv, scores[base_b + size_t(g) * size_t(n_sub) + size_t(i)]);
                }
                if (li < 0 || sv > lv || (sv == lv && i < li)) {
                    lv = sv;
                    li = i;
                }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(lv, off);
                const int oi = simd_shuffle_xor(li, off);
                if (oi >= 0 && (li < 0 || ov > lv || (ov == lv && oi < li))) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0) {
                tg_val[sg] = lv;
                tg_idx[sg] = li;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float bv = -INFINITY;
                int bi = -1;
                for (uint u = 0; u < NSG; ++u) {
                    const float uv = tg_val[u];
                    const int ui = tg_idx[u];
                    if (ui >= 0 && (bi < 0 || uv > bv || (uv == bv && ui < bi))) {
                        bv = uv;
                        bi = ui;
                    }
                }
                if (bi >= 0) tg_chosen[n_ch] = bi;
                tg_n_chosen = n_ch + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int c = int(tid); c < p_eff; c += int(TG)) {
        b_sel[out_base + size_t(c)] = tg_chosen[c];
    }
"""

_SELECT_RR_KERNEL = None


def _get_select_rr_kernel():
    global _SELECT_RR_KERNEL
    if _SELECT_RR_KERNEL is None:
        _SELECT_RR_KERNEL = mx.fast.metal_kernel(
            name="locals_qjl_select_rr",
            source=_SELECT_RR_SRC,
            input_names=["scores", "meta"],
            output_names=["b_sel"],
        )
    return _SELECT_RR_KERNEL


def select_subblocks_round_robin(
    scores: mx.array,
    h_kv: int,
    t: int,
    select_budget: int,
    k_shared: int,
    k_head: int,
) -> mx.array:
    """100% GPU Metal shared ``Top_{k_s}`` + per-head ``Top_{k_g}`` + rotating round-robin selection."""
    b_sz, h_q, n_sub = scores.shape
    g_rep = h_q // h_kv
    p_eff = min(int(select_budget), n_sub)
    if p_eff <= 0:
        return mx.zeros((b_sz, h_kv, 0), dtype=mx.int32)
    if p_eff == n_sub:
        return mx.broadcast_to(mx.arange(n_sub, dtype=mx.int32)[None, None, :], (b_sz, h_kv, n_sub))
    ks_eff = min(int(k_shared), p_eff, n_sub)
    kg_eff = min(int(k_head), n_sub)
    p_max = max(64, p_eff)
    kg_max = max(64, kg_eff)
    use_fast = n_sub <= 2048
    nsg = min(8, max(4, g_rep)) if use_fast else 4
    tg = nsg * 32
    meta = mx.array([int(n_sub), int(p_eff), int(ks_eff), int(kg_eff), int(t)], dtype=mx.int32)
    (b_sel,) = _get_select_rr_kernel()(
        inputs=[mx.contiguous(scores.astype(mx.float32)), meta],
        template=[
            ("H_Q", h_q), ("H_KV", h_kv), ("G_REP", g_rep),
            ("P_MAX", p_max), ("KG_MAX", kg_max),
            ("NSG", nsg), ("USE_FAST", use_fast),
        ],
        grid=(h_kv * tg, b_sz, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b_sz, h_kv, p_eff)],
        output_dtypes=[mx.int32],
    )
    return b_sel


def select_subblocks_round_robin_reference(
    scores: mx.array,
    h_kv: int,
    t: int,
    select_budget: int,
    k_shared: int,
    k_head: int,
) -> mx.array:
    """Reference CPU implementation of Step 3C shared + rotating round-robin (for differential testing)."""
    b_sz, h_q, n_sub = scores.shape
    g_rep = h_q // h_kv
    p_eff = min(int(select_budget), n_sub)
    if p_eff <= 0:
        return mx.zeros((b_sz, h_kv, 0), dtype=mx.int32)
    if p_eff == n_sub:
        return mx.broadcast_to(mx.arange(n_sub, dtype=mx.int32)[None, None, :], (b_sz, h_kv, n_sub))

    sc_py = scores.astype(mx.float32).reshape(b_sz, h_kv, g_rep, n_sub).tolist()
    ks_eff = min(int(k_shared), p_eff, n_sub)
    kg_eff = min(int(k_head), n_sub)
    order_rr = [(t + h) % g_rep for h in range(g_rep)]

    out_rows: List[List[List[int]]] = []
    for bi in range(b_sz):
        kv_rows: List[List[int]] = []
        for h in range(h_kv):
            grp = sc_py[bi][h]
            if ks_eff > 0:
                shared_sc = [max(grp[g][idx] for g in range(g_rep)) for idx in range(n_sub)]
                shared_ranked = sorted(range(n_sub), key=lambda idx: shared_sc[idx], reverse=True)
                chosen = shared_ranked[:ks_eff]
            else:
                chosen = []
            seen = set(chosen)
            per_head: List[List[int]] = []
            for g in range(g_rep):
                cands = [idx for idx in range(n_sub) if idx not in seen]
                cands.sort(key=lambda idx: grp[g][idx], reverse=True)
                per_head.append(cands[:kg_eff])
            rank = 0
            while len(chosen) < p_eff and rank < kg_eff:
                progressed = False
                for g in order_rr:
                    lst = per_head[g]
                    if rank < len(lst):
                        cand = lst[rank]
                        if cand not in seen:
                            seen.add(cand)
                            chosen.append(cand)
                            progressed = True
                            if len(chosen) == p_eff:
                                break
                if not progressed and rank + 1 >= kg_eff:
                    break
                rank += 1
            if len(chosen) < p_eff:
                shared_sc = [max(grp[g][idx] for g in range(g_rep)) for idx in range(n_sub)]
                for idx in sorted(range(n_sub), key=lambda i: shared_sc[i], reverse=True):
                    if idx not in seen:
                        seen.add(idx)
                        chosen.append(idx)
                        if len(chosen) == p_eff:
                            break
            kv_rows.append(chosen)
        out_rows.append(kv_rows)
    return mx.array(out_rows, dtype=mx.int32)


def dedup_mla_union(group_selections: Sequence[Sequence[int]]) -> List[int]:
    """Deduplicate selected sub-block indices across MLA virtual groups ``Union_v B_sel^(v)``."""
    seen = set()
    out: List[int] = []
    for sel in group_selections:
        for idx in sel:
            if idx >= 0 and idx not in seen:
                seen.add(idx)
                out.append(int(idx))
    return out


# ── Step 4A: O(1) Fenwick Subtraction (GPU Metal + Reference) & Gather Unpack ────────────

_FENWICK_SUB_SRC = """
    // One threadgroup (D threads) per (b, h_kv). Zero host syncs, zero DRAM materialization.
    // Thread d unpacks ONLY the 16 KIVI-3 keys & 16 values of each selected sub-block sb directly
    // in registers, maps ci = sb >> 2 -> r = 31 - clz(ci ^ M), and writes res_k / res_v / res_cnt.
    constexpr uint V_WORDS = (D / 32) * 3;
    constexpr uint V_GROUPS = D / 32;
    const uint h_kv = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const uint d = thread_position_in_threadgroup.x;
    if (d >= D) return;

    const int m_chunks = meta[0];
    const int p_sel = meta[1];
    const int cap_chunks = meta[2];

    const size_t bh = size_t(b) * H_KV + h_kv;
    const size_t root_base = bh * MAX_BITS * D + d;
    const size_t cnt_base = bh * MAX_BITS;
    const size_t sel_base = bh * size_t(max(p_sel, 1));
    const size_t kq_base = bh * size_t(max(cap_chunks, 1)) * D;
    const size_t kp_base = bh * size_t(max(cap_chunks, 1)) * D;
    const size_t vq_base = bh * size_t(max(cap_chunks, 1)) * 64;
    const size_t vp_base = bh * size_t(max(cap_chunks, 1)) * 64;

    float sub_k[MAX_BITS];
    float sub_v[MAX_BITS];
    threadgroup float tg_sub_c[MAX_BITS];
    for (uint r = 0; r < MAX_BITS; ++r) {
        sub_k[r] = 0.0f;
        sub_v[r] = 0.0f;
        if (d == 0) tg_sub_c[r] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vg = d >> 5;
    const uint v_bit = (d & 31u) * 3u;
    const uint v_wi = v_bit >> 5;
    const uint v_sh = v_bit & 31u;

    for (int s_i = 0; s_i < p_sel; ++s_i) {
        const int sb = b_sel[sel_base + size_t(s_i)];
        if (sb < 0 || sb >= 4 * m_chunks) continue;
        bool dup = false;
        for (int j_p = 0; j_p < s_i; ++j_p) {
            if (b_sel[sel_base + size_t(j_p)] == sb) { dup = true; break; }
        }
        if (dup) continue;
        const uint ch = uint(sb) >> 2;
        const uint r = 31u - clz(ch ^ uint(m_chunks));
        const int j0 = (sb & 3) * 16;

        // Per-channel key params constant across all 16 tokens in sub-block.
        const size_t k_po = kp_base + size_t(ch) * D + d;
        const float k_l = float(k_lo[k_po]);
        const float k_a = float(k_alpha[k_po]);
        const size_t k_wbase = (kq_base + size_t(ch) * D + d) * 6;
        uint k_code_sum = 0u;
        float v_sum = 0.0f;
        for (int jj = 0; jj < 16; ++jj) {
            const uint j = uint(j0 + jj);
            const uint k_wgrp = j >> 5;
            const uint k_bit = (j & 31u) * 3u;
            const uint k_wi = k_bit >> 5;
            const uint k_sh = k_bit & 31u;
            const size_t k_wo = k_wbase + size_t(k_wgrp * 3u + k_wi);
            uint kc = k_q3[k_wo] >> k_sh;
            if (k_sh > 29u) kc |= k_q3[k_wo + 1] << (32u - k_sh);
            k_code_sum += (kc & 7u);

            const size_t v_tok = vq_base + size_t(ch) * 64 + size_t(j);
            const size_t v_wo = v_tok * V_WORDS + size_t(vg * 3u + v_wi);
            uint vc = v_q3[v_wo] >> v_sh;
            if (v_sh > 29u) vc |= v_q3[v_wo + 1] << (32u - v_sh);
            const size_t v_po = (vp_base + size_t(ch) * 64 + size_t(j)) * V_GROUPS + vg;
            v_sum += float(v_lo[v_po]) + float(v_alpha[v_po]) * float(vc & 7u);
        }
        sub_k[r] += 16.0f * k_l + k_a * float(k_code_sum);
        sub_v[r] += v_sum;
        if (d == 0) tg_sub_c[r] += 16.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0; r < MAX_BITS; ++r) {
        const float base_c = ((m_chunks >> r) & 1) ? float(64u << r) : 0.0f;
        const float rem_c = max(base_c - tg_sub_c[r], 0.0f);
        const size_t off = root_base + size_t(r) * D;
        if (rem_c > 0.0f) {
            const float inv = 1.0f / rem_c;
            res_k[off] = (root_s1[off] - sub_k[r]) * inv;
            res_v[off] = (root_s2[off] - sub_v[r]) * inv;
        } else {
            res_k[off] = 0.0f;
            res_v[off] = 0.0f;
        }
        if (d == 0) res_cnt[cnt_base + r] = rem_c;
    }
"""

_GATHER_KIVI3_SRC = """
    // Targeted KIVI-3 gather-unpack kernel: reads ONLY the P_sel * 16 selected tokens (O(P_sel), not O(M)).
    constexpr uint V_WORDS = (D / 32) * 3;
    constexpr uint V_GROUPS = D / 32;
    const uint tok_slot = threadgroup_position_in_grid.x;
    const uint h_kv = threadgroup_position_in_grid.y;
    const uint b = threadgroup_position_in_grid.z;
    const uint d = thread_position_in_threadgroup.x;
    if (d >= D) return;

    const int p_sel = meta[0];
    const int cap_chunks = meta[1];
    const int n_sink = meta[2];
    const int m_chunks = meta[3];

    const uint s_i = tok_slot >> 4;
    const uint j_in_sb = tok_slot & 15u;
    const size_t bh = size_t(b) * H_KV + h_kv;
    const int sb = b_sel[bh * size_t(p_sel) + s_i];
    const size_t out_row = (bh * size_t(p_sel) * 16 + size_t(tok_slot)) * D + d;
    if (sb < 0 || sb >= 4 * m_chunks) {
        k_ret[out_row] = 0.0f;
        v_ret[out_row] = 0.0f;
        if (d == 0) ret_pos[bh * size_t(p_sel) * 16 + size_t(tok_slot)] = -1;
        return;
    }

    const uint ch = uint(sb) >> 2;
    const uint j = uint((sb & 3) * 16) + j_in_sb;
    // Key KIVI-3 unpack.
    const uint k_wgrp = j >> 5;
    const uint k_bit = (j & 31u) * 3u;
    const uint k_wi = k_bit >> 5;
    const uint k_sh = k_bit & 31u;
    const size_t k_idx = bh * size_t(cap_chunks) * D + size_t(ch) * D + d;
    const size_t k_wo = k_idx * 6 + size_t(k_wgrp * 3u + k_wi);
    uint kc = k_q3[k_wo] >> k_sh;
    if (k_sh > 29u) kc |= k_q3[k_wo + 1] << (32u - k_sh);
    k_ret[out_row] = float(k_lo[k_idx]) + float(k_alpha[k_idx]) * float(kc & 7u);

    // Value KIVI-3 unpack.
    const uint vg = d >> 5;
    const uint v_bit = (d & 31u) * 3u;
    const uint v_wi = v_bit >> 5;
    const uint v_sh = v_bit & 31u;
    const size_t v_tok = bh * size_t(cap_chunks) * 64 + size_t(ch) * 64 + size_t(j);
    const size_t v_wo = v_tok * V_WORDS + size_t(vg * 3u + v_wi);
    uint vc = v_q3[v_wo] >> v_sh;
    if (v_sh > 29u) vc |= v_q3[v_wo + 1] << (32u - v_sh);
    const size_t v_po = v_tok * V_GROUPS + vg;
    v_ret[out_row] = float(v_lo[v_po]) + float(v_alpha[v_po]) * float(vc & 7u);

    if (d == 0) ret_pos[bh * size_t(p_sel) * 16 + size_t(tok_slot)] = n_sink + sb * 16 + int(j_in_sb);
"""

_FENWICK_SUB_KERNEL = None
_GATHER_KIVI3_KERNEL = None


def _get_fenwick_sub_kernel():
    global _FENWICK_SUB_KERNEL
    if _FENWICK_SUB_KERNEL is None:
        _FENWICK_SUB_KERNEL = mx.fast.metal_kernel(
            name="locals_qjl_fenwick_sub",
            source=_FENWICK_SUB_SRC,
            input_names=["root_s1", "root_s2", "b_sel", "k_q3", "k_lo", "k_alpha", "v_q3", "v_lo", "v_alpha", "meta"],
            output_names=["res_k", "res_v", "res_cnt"],
        )
    return _FENWICK_SUB_KERNEL


def _get_gather_kivi3_kernel():
    global _GATHER_KIVI3_KERNEL
    if _GATHER_KIVI3_KERNEL is None:
        _GATHER_KIVI3_KERNEL = mx.fast.metal_kernel(
            name="locals_qjl_gather_kivi3",
            source=_GATHER_KIVI3_SRC,
            input_names=["b_sel", "k_q3", "k_lo", "k_alpha", "v_q3", "v_lo", "v_alpha", "meta"],
            output_names=["k_ret", "v_ret", "ret_pos"],
        )
    return _GATHER_KIVI3_KERNEL


def gather_kivi3_subblocks_metal(
    b_sel: mx.array,
    k_q3: mx.array,
    k_lo: mx.array,
    k_alpha: mx.array,
    v_q3: mx.array,
    v_lo: mx.array,
    v_alpha: mx.array,
    m_chunks: int,
    sink_tokens: int,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Targeted Metal gather-unpack returning ``(k_ret, v_ret, ret_pos)`` for ONLY selected sub-blocks."""
    b_sz, h_kv, p_sel = b_sel.shape
    cap_chunks = int(k_q3.shape[2])
    d = int(k_q3.shape[3])
    if p_sel == 0 or m_chunks == 0:
        return (
            mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32),
            mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32),
            mx.zeros((b_sz, h_kv, 0), dtype=mx.int32),
        )
    meta = mx.array([int(p_sel), int(cap_chunks), int(sink_tokens), int(m_chunks)], dtype=mx.int32)
    k_ret, v_ret, ret_pos = _get_gather_kivi3_kernel()(
        inputs=[
            mx.contiguous(b_sel.astype(mx.int32)),
            mx.contiguous(k_q3),
            mx.contiguous(k_lo.astype(mx.float16)),
            mx.contiguous(k_alpha.astype(mx.float16)),
            mx.contiguous(v_q3),
            mx.contiguous(v_lo.astype(mx.float16)),
            mx.contiguous(v_alpha.astype(mx.float16)),
            meta,
        ],
        template=[("H_KV", h_kv), ("D", d)],
        grid=(p_sel * 16 * d, h_kv, b_sz),
        threadgroup=(d, 1, 1),
        output_shapes=[(b_sz, h_kv, p_sel * 16, d), (b_sz, h_kv, p_sel * 16, d), (b_sz, h_kv, p_sel * 16)],
        output_dtypes=[mx.float32, mx.float32, mx.int32],
    )
    return k_ret, v_ret, ret_pos


def compute_fenwick_residuals(
    root_s1: mx.array,
    root_s2: mx.array,
    m_chunks: int,
    b_sel: mx.array,
    k_q3: mx.array,
    k_lo: mx.array,
    k_alpha: mx.array,
    v_q3: mx.array,
    v_lo: mx.array,
    v_alpha: mx.array,
    *,
    inv_freqs: Optional[mx.array] = None,
    sink_tokens: int = 0,
    rope_interleaved: bool = False,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Subtract selected sub-blocks from their unique enclosing Fenwick roots ``r = 31 - clz32(i ^ M)``.

    Uses the 100% GPU Metal kernel ``locals_qjl_fenwick_sub`` on NoPE paths (zero host syncs,
    zero DRAM materialization). Falls back to post-RoPE-aware reference when ``inv_freqs`` is set.
    """
    if inv_freqs is not None:
        return compute_fenwick_residuals_reference(
            root_s1, root_s2, m_chunks, b_sel, k_q3, k_lo, k_alpha, v_q3, v_lo, v_alpha,
            inv_freqs=inv_freqs, sink_tokens=sink_tokens, rope_interleaved=rope_interleaved,
        )
    b_sz, h_kv, max_bits, d = root_s1.shape
    p_sel = int(b_sel.shape[-1])
    if m_chunks == 0 or p_sel == 0:
        cnt_base = [float(64 << r) if ((m_chunks >> r) & 1) else 0.0 for r in range(max_bits)]
        cnt = mx.broadcast_to(mx.array(cnt_base, dtype=mx.float32)[None, None, :], (b_sz, h_kv, max_bits))
        inv = mx.where(cnt > 0.0, 1.0 / mx.maximum(cnt, 1.0), 0.0)[..., None]
        return root_s1 * inv, root_s2 * inv, cnt
    cap_chunks = int(k_q3.shape[2])
    meta = mx.array([int(m_chunks), int(p_sel), int(cap_chunks)], dtype=mx.int32)
    res_k, res_v, res_cnt = _get_fenwick_sub_kernel()(
        inputs=[
            mx.contiguous(root_s1.astype(mx.float32)),
            mx.contiguous(root_s2.astype(mx.float32)),
            mx.contiguous(b_sel.astype(mx.int32)),
            mx.contiguous(k_q3),
            mx.contiguous(k_lo.astype(mx.float16)),
            mx.contiguous(k_alpha.astype(mx.float16)),
            mx.contiguous(v_q3),
            mx.contiguous(v_lo.astype(mx.float16)),
            mx.contiguous(v_alpha.astype(mx.float16)),
            meta,
        ],
        template=[("H_KV", h_kv), ("D", d), ("MAX_BITS", max_bits)],
        grid=(h_kv * d, b_sz, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[(b_sz, h_kv, max_bits, d), (b_sz, h_kv, max_bits, d), (b_sz, h_kv, max_bits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return res_k, res_v, res_cnt


def compute_fenwick_residuals_reference(
    root_s1: mx.array,
    root_s2: mx.array,
    m_chunks: int,
    b_sel: mx.array,
    k_q3: mx.array,
    k_lo: mx.array,
    k_alpha: mx.array,
    v_q3: mx.array,
    v_lo: mx.array,
    v_alpha: mx.array,
    *,
    inv_freqs: Optional[mx.array] = None,
    sink_tokens: int = 0,
    rope_interleaved: bool = False,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Reference CPU/MLX Step 4A subtraction (supports post-RoPE keys when ``inv_freqs`` is set)."""
    b_sz, h_kv, max_bits, d = root_s1.shape
    d_v = root_s2.shape[-1]
    cnt_base = [float(64 << r) if ((m_chunks >> r) & 1) else 0.0 for r in range(max_bits)]
    cnt = mx.broadcast_to(mx.array(cnt_base, dtype=mx.float32)[None, None, :], (b_sz, h_kv, max_bits))
    if m_chunks == 0 or b_sel.shape[-1] == 0:
        inv = mx.where(cnt > 0.0, 1.0 / mx.maximum(cnt, 1.0), 0.0)[..., None]
        return root_s1 * inv, root_s2 * inv, cnt

    p_sel = b_sel.shape[-1]
    b_py = b_sel.tolist()
    cnt_sub_py = [[[0.0] * max_bits for _ in range(h_kv)] for _ in range(b_sz)]
    sub_roots = [[[(-1) for _ in range(p_sel)] for _ in range(h_kv)] for _ in range(b_sz)]
    unique_chunks_set = set()
    for bi in range(b_sz):
        for h in range(h_kv):
            seen_b = set()
            for s_i in range(p_sel):
                sb = int(b_py[bi][h][s_i])
                if sb < 0 or sb >= 4 * m_chunks or sb in seen_b:
                    continue
                seen_b.add(sb)
                ci = sb >> 2
                r = enclosing_fenwick_root(ci, m_chunks)
                sub_roots[bi][h][s_i] = r
                cnt_sub_py[bi][h][r] += 16.0
                unique_chunks_set.add(ci)

    if not unique_chunks_set:
        inv = mx.where(cnt > 0.0, 1.0 / mx.maximum(cnt, 1.0), 0.0)[..., None]
        return root_s1 * inv, root_s2 * inv, cnt

    u_chunks = sorted(unique_chunks_set)
    c_map = {ci: idx for idx, ci in enumerate(u_chunks)}
    c_idx_mx = mx.array(u_chunks, dtype=mx.int32)
    kq_u = mx.take(k_q3, c_idx_mx, axis=2)
    kl_u = mx.take(k_lo, c_idx_mx, axis=2)
    ka_u = mx.take(k_alpha, c_idx_mx, axis=2)
    k_u = kivi3_dequantize_group(kq_u, kl_u[..., None], ka_u[..., None], group_size=64).transpose(0, 1, 2, 4, 3)
    if inv_freqs is not None:
        pos_u = (c_idx_mx[:, None] * 64 + sink_tokens + mx.arange(64, dtype=mx.int32)[None, :]).astype(mx.float32)
        k_u = apply_rope(k_u, pos_u[None, None, :, :], inv_freqs, inverse=False, interleaved=rope_interleaved)
    k_u_sb = mx.sum(k_u.reshape(b_sz, h_kv, len(u_chunks), 4, 16, d), axis=4)

    vq_u = mx.take(v_q3, c_idx_mx, axis=2)
    vl_u = mx.take(v_lo, c_idx_mx, axis=2)
    va_u = mx.take(v_alpha, c_idx_mx, axis=2)
    v_u = kivi3_dequantize_group(vq_u, vl_u, va_u, group_size=32)
    v_u_sb = mx.sum(v_u.reshape(b_sz, h_kv, len(u_chunks), 4, 16, d_v), axis=4)

    w_py = [[[[0.0] * p_sel for _ in range(max_bits)] for _ in range(h_kv)] for _ in range(b_sz)]
    sel_uc = [[[0] * p_sel for _ in range(h_kv)] for _ in range(b_sz)]
    sel_so = [[[0] * p_sel for _ in range(h_kv)] for _ in range(b_sz)]
    for bi in range(b_sz):
        for h in range(h_kv):
            for s_i in range(p_sel):
                r = sub_roots[bi][h][s_i]
                if r >= 0:
                    sb = int(b_py[bi][h][s_i])
                    w_py[bi][h][r][s_i] = 1.0
                    sel_uc[bi][h][s_i] = c_map[sb >> 2]
                    sel_so[bi][h][s_i] = sb & 3
    flat_idx = mx.array(sel_uc, dtype=mx.int32) * 4 + mx.array(sel_so, dtype=mx.int32)
    k_flat = k_u_sb.reshape(b_sz, h_kv, len(u_chunks) * 4, d)
    v_flat = v_u_sb.reshape(b_sz, h_kv, len(u_chunks) * 4, d_v)
    k_picked = mx.take_along_axis(k_flat, mx.broadcast_to(flat_idx[..., None], (b_sz, h_kv, p_sel, d)), axis=2)
    v_picked = mx.take_along_axis(v_flat, mx.broadcast_to(flat_idx[..., None], (b_sz, h_kv, p_sel, d_v)), axis=2)
    w_mat = mx.array(w_py, dtype=mx.float32)
    s1_sub_rows = w_mat @ k_picked
    s2_sub_rows = w_mat @ v_picked

    res_cnt = mx.maximum(cnt - mx.array(cnt_sub_py, dtype=mx.float32), 0.0)
    active = res_cnt > 0.0
    inv = mx.where(active, 1.0 / mx.maximum(res_cnt, 1.0), 0.0)[..., None]
    res_k = mx.where(active[..., None], (root_s1 - s1_sub_rows) * inv, 0.0)
    res_v = mx.where(active[..., None], (root_s2 - s2_sub_rows) * inv, 0.0)
    return res_k, res_v, res_cnt


# ── Step 4B: Fused GQA-Shared Split-K Metal Attention (In-Register KIVI-3 Unpack) ─────────

_QJL_DECODE_PASS1_SRC = """
    // Fused GQA-shared Split-K attention kernel:
    // Threadgroup: (h_kv * NSPLIT + sp, b). Reads each sink/ring BF16 row and each KIVI-3 retrieved row
    // ONCE for all G = H_q / H_kv query heads, unpacking 3-bit KIVI directly in registers.
    constexpr uint NSG = 4;
    constexpr uint G = H_Q / H_KV;
    constexpr uint VPT = (D + 31) / 32;
    constexpr uint V_WORDS = (D / 32) * 3;
    constexpr uint V_GROUPS = D / 32;

    const uint block_id = threadgroup_position_in_grid.x;
    const uint h_kv = block_id / NSPLIT;
    const uint sp = block_id % NSPLIT;
    const uint b = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int n_sink = meta[0];
    const int ring_head = meta[1];
    const int ring_len = meta[2];
    const int ring_cap = meta[3];
    const int s_t = meta[4];
    const int n_sel = meta[5];
    const int n_ret = n_sel * 16;
    const int n_buck = meta[6];
    const int R_bias = meta[7];
    const int t_pos = meta[8];
    const int cap_chunks = meta[9];
    const int m_chunks = meta[10];
    const float scale = prm[0];

    float qv[G][VPT];
    float oc[G][VPT];
    float mc[G];
    float lc[G];
    float eta_g[G];
    for (uint g = 0; g < G; ++g) {
        const size_t hq = size_t(h_kv) * G + g;
        eta_g[g] = eta[size_t(b) * H_Q + hq];
        mc[g] = -INFINITY;
        lc[g] = 0.0f;
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            qv[g][i] = d < D ? float(q[(size_t(b) * H_Q + hq) * D + d]) * scale : 0.0f;
            oc[g][i] = 0.0f;
        }
    }

    const int n_hot = n_sink + ring_len;
    const size_t kv_sink_base = (size_t(b) * H_KV + h_kv) * size_t(max(n_sink, 1));
    const size_t kv_ring_base = (size_t(b) * H_KV + h_kv) * size_t(max(ring_cap, 1));
    const size_t kq_base = (size_t(b) * H_KV + h_kv) * size_t(max(cap_chunks, 1)) * D;
    const size_t kp_base = (size_t(b) * H_KV + h_kv) * size_t(max(cap_chunks, 1)) * D;
    const size_t vq_base = (size_t(b) * H_KV + h_kv) * size_t(max(cap_chunks, 1)) * 64;
    const size_t vp_base = (size_t(b) * H_KV + h_kv) * size_t(max(cap_chunks, 1)) * 64;
    const size_t sel_base = (size_t(b) * H_KV + h_kv) * size_t(max(n_sel, 1));

    if constexpr (FUSED_FENWICK) {
        // Split layout: NSPLIT==1 runs hot+ret+residual on sp==0; NSPLIT>1 runs ALL ret+residual on sp==0
        // and splits n_hot evenly across sp=1..NSPLIT-1.
        if (NSPLIT == 1 || sp > 0) {
            int h_beg = 0;
            int h_end = n_hot;
            if constexpr (NSPLIT > 1) {
                const int hot_splits = int(NSPLIT) - 1;
                const int hot_chunk = (n_hot + hot_splits - 1) / hot_splits;
                h_beg = (int(sp) - 1) * hot_chunk;
                h_end = min(n_hot, h_beg + hot_chunk);
            }
            for (int idx = h_beg + int(sg); idx < h_end; idx += int(NSG)) {
                float kk[VPT];
                float vv[VPT];
                int tok_pos = -1;
                if (idx < n_sink) {
                    const size_t r = (kv_sink_base + size_t(idx)) * D;
                    tok_pos = idx;
                    for (uint i = 0; i < VPT; ++i) {
                        const uint d = lane + i * 32;
                        kk[i] = d < D ? float(k_sink[r + d]) : 0.0f;
                        vv[i] = d < D ? float(v_sink[r + d]) : 0.0f;
                    }
                } else {
                    const int ri = idx - n_sink;
                    const int slot = (ring_head + ri) % ring_cap;
                    const size_t r = (kv_ring_base + size_t(slot)) * D;
                    tok_pos = s_t + ri;
                    for (uint i = 0; i < VPT; ++i) {
                        const uint d = lane + i * 32;
                        kk[i] = d < D ? float(k_ring[r + d]) : 0.0f;
                        vv[i] = d < D ? float(v_ring[r + d]) : 0.0f;
                    }
                }
                const int dist = t_pos - tok_pos;
                for (uint g = 0; g < G; ++g) {
                    float dot = 0.0f;
                    for (uint i = 0; i < VPT; ++i) dot += qv[g][i] * kk[i];
                    float s = simd_sum(dot);
                    if (R_bias > 0 && dist >= 0 && dist < R_bias) {
                        const size_t hq = size_t(h_kv) * G + g;
                        s += float(bias[(size_t(b) * H_Q + hq) * size_t(R_bias) + size_t(dist)]);
                    }
                    if (s > mc[g]) {
                        const float corr = mc[g] == -INFINITY ? 0.0f : fast::exp(mc[g] - s);
                        lc[g] = fma(lc[g], corr, 1.0f);
                        for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(oc[g][i], corr, vv[i]);
                        mc[g] = s;
                    } else {
                        const float p = fast::exp(s - mc[g]);
                        lc[g] += p;
                        for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(vv[i], p, oc[g][i]);
                    }
                }
            }
        }

        constexpr uint MAX_SLOTS = 16;
        threadgroup float tg_sub_k[MAX_SLOTS][D];
        threadgroup float tg_sub_v[MAX_SLOTS][D];
        threadgroup float tg_sub_c[MAX_SLOTS];
        threadgroup float tg_sb_buf[NSG][D];
        threadgroup int tg_sb_slot[NSG];
        threadgroup float tg_sb_cnt[NSG];
        threadgroup int tg_bit_to_slot[32];
        threadgroup int tg_slot_to_bit[MAX_SLOTS];
        threadgroup uint tg_n_slots;

        if (sp == 0) {
            const uint tid = sg * 32u + lane;
            if (tid == 0) {
                uint ns_cnt = 0u;
                for (uint r = 0u; r < 32u; ++r) {
                    if (((uint(m_chunks) >> r) & 1u) != 0u && ns_cnt < MAX_SLOTS) {
                        tg_bit_to_slot[r] = int(ns_cnt);
                        tg_slot_to_bit[ns_cnt] = int(r);
                        tg_sub_c[ns_cnt] = 0.0f;
                        ns_cnt++;
                    } else {
                        tg_bit_to_slot[r] = -1;
                    }
                }
                tg_n_slots = ns_cnt;
            }
            for (uint idx = tid; idx < MAX_SLOTS * D; idx += NSG * 32u) {
                const uint sl = idx / D;
                const uint dd = idx % D;
                tg_sub_k[sl][dd] = 0.0f;
                tg_sub_v[sl][dd] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int waves = (n_sel + int(NSG) - 1) / int(NSG);
            for (int w = 0; w < waves; ++w) {
                const int s_i = w * int(NSG) + int(sg);
                int sb = -1;
                bool valid = (s_i < n_sel);
                bool dup = false;
                if (valid) {
                    sb = b_sel[sel_base + size_t(s_i)];
                    valid = (sb >= 0 && sb < 4 * m_chunks);
                }
                if (valid) {
                    for (int j_p = 0; j_p < s_i; ++j_p) {
                        if (b_sel[sel_base + size_t(j_p)] == sb) {
                            dup = true;
                            break;
                        }
                    }
                }

                float k_l[VPT];
                float k_a[VPT];
                uint k_code_sum[VPT];
                float sb_v[VPT];
                int sub_slot = -1;
                for (uint i = 0; i < VPT; ++i) {
                    k_l[i] = 0.0f;
                    k_a[i] = 0.0f;
                    k_code_sum[i] = 0u;
                    sb_v[i] = 0.0f;
                }

                if (valid) {
                    const uint ch = uint(sb) >> 2;
                    const uint j0 = uint((sb & 3) * 16);
                    const size_t k_wrow = kq_base + size_t(ch) * D;
                    const size_t k_prow = kp_base + size_t(ch) * D;
                    for (uint i = 0; i < VPT; ++i) {
                        const uint d = lane + i * 32u;
                        if (d < D) {
                            const size_t po = k_prow + d;
                            k_l[i] = float(k_lo[po]);
                            k_a[i] = float(k_alpha[po]);
                        }
                    }
                    if (!dup) {
                        const uint r = 31u - clz(ch ^ uint(m_chunks));
                        sub_slot = tg_bit_to_slot[r];
                    }

                    for (uint jj = 0; jj < 16u; ++jj) {
                        const uint j = j0 + jj;
                        const int tok_pos = n_sink + sb * 16 + int(jj);
                        const uint k_wgrp = j >> 5;
                        const uint k_bit = (j & 31u) * 3u;
                        const uint k_wi = k_bit >> 5;
                        const uint k_sh = k_bit & 31u;
                        float kk[VPT];
                        float vv[VPT];
                        const size_t v_tok_idx = vq_base + size_t(ch) * 64 + size_t(j);
                        const size_t v_ptok_idx = vp_base + size_t(ch) * 64 + size_t(j);
                        for (uint i = 0; i < VPT; ++i) {
                            const uint d = lane + i * 32u;
                            if (d < D) {
                                const size_t k_wo = (k_wrow + d) * 6 + size_t(k_wgrp * 3u + k_wi);
                                uint kc = k_q3[k_wo] >> k_sh;
                                if (k_sh > 29u) kc |= k_q3[k_wo + 1] << (32u - k_sh);
                                kc &= 7u;
                                k_code_sum[i] += kc;
                                kk[i] = k_l[i] + k_a[i] * float(kc);

                                const uint vg = d >> 5;
                                const uint v_bit = (d & 31u) * 3u;
                                const uint v_wi = v_bit >> 5;
                                const uint v_sh = v_bit & 31u;
                                const size_t v_wo = v_tok_idx * V_WORDS + size_t(vg * 3u + v_wi);
                                uint vc = v_q3[v_wo] >> v_sh;
                                if (v_sh > 29u) vc |= v_q3[v_wo + 1] << (32u - v_sh);
                                vc &= 7u;
                                const size_t v_po = v_ptok_idx * V_GROUPS + vg;
                                vv[i] = float(v_lo[v_po]) + float(v_alpha[v_po]) * float(vc);
                                sb_v[i] += vv[i];
                            } else {
                                kk[i] = 0.0f;
                                vv[i] = 0.0f;
                            }
                        }
                        const int dist = t_pos - tok_pos;
                        for (uint g = 0; g < G; ++g) {
                            float dot = 0.0f;
                            for (uint i = 0; i < VPT; ++i) dot += qv[g][i] * kk[i];
                            float s = simd_sum(dot);
                            if (R_bias > 0 && dist >= 0 && dist < R_bias) {
                                const size_t hq = size_t(h_kv) * G + g;
                                s += float(bias[(size_t(b) * H_Q + hq) * size_t(R_bias) + size_t(dist)]);
                            }
                            if (s > mc[g]) {
                                const float corr = mc[g] == -INFINITY ? 0.0f : fast::exp(mc[g] - s);
                                lc[g] = fma(lc[g], corr, 1.0f);
                                for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(oc[g][i], corr, vv[i]);
                                mc[g] = s;
                            } else {
                                const float p = fast::exp(s - mc[g]);
                                lc[g] += p;
                                for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(vv[i], p, oc[g][i]);
                            }
                        }
                    }
                }

                // Cooperative fold of this wave's unique sub-block sums into tg_sub_k/v/c (zero atomics).
                const bool sub_active = (valid && !dup && sub_slot >= 0);
                for (uint i = 0; i < VPT; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < D) {
                        tg_sb_buf[sg][d] = sub_active ? (16.0f * k_l[i] + k_a[i] * float(k_code_sum[i])) : 0.0f;
                    }
                }
                if (lane == 0) {
                    tg_sb_slot[sg] = sub_active ? sub_slot : -1;
                    tg_sb_cnt[sg] = sub_active ? 16.0f : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint u = 0; u < NSG; ++u) {
                    const int sl = tg_sb_slot[u];
                    if (sl >= 0) {
                        for (uint dd = tid; dd < D; dd += NSG * 32u) {
                            tg_sub_k[sl][dd] += tg_sb_buf[u][dd];
                        }
                    }
                }
                if (tid == 0) {
                    for (uint u = 0; u < NSG; ++u) {
                        const int sl = tg_sb_slot[u];
                        if (sl >= 0) tg_sub_c[sl] += tg_sb_cnt[u];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = 0; i < VPT; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < D) {
                        tg_sb_buf[sg][d] = sub_active ? sb_v[i] : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint u = 0; u < NSG; ++u) {
                    const int sl = tg_sb_slot[u];
                    if (sl >= 0) {
                        for (uint dd = tid; dd < D; dd += NSG * 32u) {
                            tg_sub_v[sl][dd] += tg_sb_buf[u][dd];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Stream active Fenwick residual buckets directly from root - tg_sub (zero DRAM round-trip).
            const size_t root_base = (size_t(b) * H_KV + h_kv) * size_t(MAX_BITS) * D;
            const uint n_slots = tg_n_slots;
            for (uint sl = sg; sl < n_slots; sl += NSG) {
                const uint r = uint(tg_slot_to_bit[sl]);
                if (r >= MAX_BITS) continue;
                const float c_d = max(float(64u << r) - tg_sub_c[sl], 0.0f);
                if (c_d <= 0.0f) continue;
                const float inv_c = 1.0f / c_d;
                const float ln_c = metal::log(c_d);
                const size_t rv_off = root_base + size_t(r) * D;
                float kk[VPT];
                float vv[VPT];
                for (uint i = 0; i < VPT; ++i) {
                    const uint d = lane + i * 32u;
                    kk[i] = d < D ? (root_s1[rv_off + d] - tg_sub_k[sl][d]) * inv_c : 0.0f;
                    vv[i] = d < D ? (root_s2[rv_off + d] - tg_sub_v[sl][d]) * inv_c : 0.0f;
                }
                for (uint g = 0; g < G; ++g) {
                    if (eta_g[g] <= 0.0f) continue;
                    float dot = 0.0f;
                    for (uint i = 0; i < VPT; ++i) dot += qv[g][i] * kk[i];
                    const float s = simd_sum(dot) + ln_c;
                    if (s > mc[g]) {
                        const float corr = mc[g] == -INFINITY ? 0.0f : fast::exp(mc[g] - s);
                        lc[g] = fma(lc[g], corr, 1.0f);
                        for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(oc[g][i], corr, vv[i]);
                        mc[g] = s;
                    } else {
                        const float p = fast::exp(s - mc[g]);
                        lc[g] += p;
                        for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(vv[i], p, oc[g][i]);
                    }
                }
            }
        }
    } else {
        const int total = n_hot + n_ret;
        const int chunk = (total + NSPLIT - 1) / NSPLIT;
        const int k_beg = int(sp) * chunk;
        const int k_end = min(total, k_beg + chunk);

        for (int idx = k_beg + int(sg); idx < k_end; idx += int(NSG)) {
            float kk[VPT];
            float vv[VPT];
            int tok_pos = -1;
            if (idx < n_hot) {
                if (idx < n_sink) {
                    const size_t r = (kv_sink_base + size_t(idx)) * D;
                    tok_pos = idx;
                    for (uint i = 0; i < VPT; ++i) {
                        const uint d = lane + i * 32;
                        kk[i] = d < D ? float(k_sink[r + d]) : 0.0f;
                        vv[i] = d < D ? float(v_sink[r + d]) : 0.0f;
                    }
                } else {
                    const int ri = idx - n_sink;
                    const int slot = (ring_head + ri) % ring_cap;
                    const size_t r = (kv_ring_base + size_t(slot)) * D;
                    tok_pos = s_t + ri;
                    for (uint i = 0; i < VPT; ++i) {
                        const uint d = lane + i * 32;
                        kk[i] = d < D ? float(k_ring[r + d]) : 0.0f;
                        vv[i] = d < D ? float(v_ring[r + d]) : 0.0f;
                    }
                }
            } else {
                const int r_off = idx - n_hot;
                const int s_i = r_off >> 4;
                const int j_in_sb = r_off & 15;
                const int sb = b_sel[sel_base + size_t(s_i)];
                if (sb < 0) continue;
                const int ch = sb >> 2;
                const int j = (sb & 3) * 16 + j_in_sb;
                tok_pos = n_sink + sb * 16 + j_in_sb;
                // Key KIVI-3 in-register unpack (per-channel across 64 tokens).
                const uint k_wgrp = uint(j) >> 5;
                const uint k_bit = (uint(j) & 31u) * 3u;
                const uint k_wi = k_bit >> 5;
                const uint k_sh = k_bit & 31u;
                const size_t k_wrow = kq_base + size_t(ch) * D;
                const size_t k_prow = kp_base + size_t(ch) * D;
                for (uint i = 0; i < VPT; ++i) {
                    const uint d = lane + i * 32;
                    if (d < D) {
                        const size_t wo = (k_wrow + d) * 6 + size_t(k_wgrp * 3u + k_wi);
                        uint code = k_q3[wo] >> k_sh;
                        if (k_sh > 29u) code |= k_q3[wo + 1] << (32u - k_sh);
                        code &= 7u;
                        const size_t po = k_prow + d;
                        kk[i] = float(k_lo[po]) + float(k_alpha[po]) * float(code);
                    } else {
                        kk[i] = 0.0f;
                    }
                }
                // Value KIVI-3 in-register unpack (per-token group size 32).
                const size_t v_tok_idx = vq_base + size_t(ch) * 64 + size_t(j);
                const size_t v_ptok_idx = vp_base + size_t(ch) * 64 + size_t(j);
                for (uint i = 0; i < VPT; ++i) {
                    const uint d = lane + i * 32;
                    if (d < D) {
                        const uint vg = d >> 5;
                        const uint v_bit = (d & 31u) * 3u;
                        const uint v_wi = v_bit >> 5;
                        const uint v_sh = v_bit & 31u;
                        const size_t wo = v_tok_idx * V_WORDS + size_t(vg * 3u + v_wi);
                        uint code = v_q3[wo] >> v_sh;
                        if (v_sh > 29u) code |= v_q3[wo + 1] << (32u - v_sh);
                        code &= 7u;
                        const size_t po = v_ptok_idx * V_GROUPS + vg;
                        vv[i] = float(v_lo[po]) + float(v_alpha[po]) * float(code);
                    } else {
                        vv[i] = 0.0f;
                    }
                }
            }

            const int dist = t_pos - tok_pos;
            for (uint g = 0; g < G; ++g) {
                float dot = 0.0f;
                for (uint i = 0; i < VPT; ++i) dot += qv[g][i] * kk[i];
                float s = simd_sum(dot);
                if (R_bias > 0 && dist >= 0 && dist < R_bias) {
                    const size_t hq = size_t(h_kv) * G + g;
                    s += float(bias[(size_t(b) * H_Q + hq) * size_t(R_bias) + size_t(dist)]);
                }
                if (s > mc[g]) {
                    const float corr = mc[g] == -INFINITY ? 0.0f : fast::exp(mc[g] - s);
                    lc[g] = fma(lc[g], corr, 1.0f);
                    for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(oc[g][i], corr, vv[i]);
                    mc[g] = s;
                } else {
                    const float p = fast::exp(s - mc[g]);
                    lc[g] += p;
                    for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(vv[i], p, oc[g][i]);
                }
            }
        }

        // Stream Fenwick residual buckets on split 0 only (<= 24 buckets, Delta_D = 0).
        if (sp == 0 && n_buck > 0) {
            const size_t rb_base = (size_t(b) * H_KV + h_kv) * size_t(n_buck);
            for (int r_i = int(sg); r_i < n_buck; r_i += int(NSG)) {
                const float c_d = res_cnt[rb_base + size_t(r_i)];
                if (c_d <= 0.0f) continue;
                const float ln_c = metal::log(c_d);
                const size_t rv_off = (rb_base + size_t(r_i)) * D;
                float kk[VPT];
                float vv[VPT];
                for (uint i = 0; i < VPT; ++i) {
                    const uint d = lane + i * 32;
                    kk[i] = d < D ? res_k[rv_off + d] : 0.0f;
                    vv[i] = d < D ? res_v[rv_off + d] : 0.0f;
                }
                for (uint g = 0; g < G; ++g) {
                    if (eta_g[g] <= 0.0f) continue;
                    float dot = 0.0f;
                    for (uint i = 0; i < VPT; ++i) dot += qv[g][i] * kk[i];
                    const float s = simd_sum(dot) + ln_c;
                    if (s > mc[g]) {
                        const float corr = mc[g] == -INFINITY ? 0.0f : fast::exp(mc[g] - s);
                        lc[g] = fma(lc[g], corr, 1.0f);
                        for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(oc[g][i], corr, vv[i]);
                        mc[g] = s;
                    } else {
                        const float p = fast::exp(s - mc[g]);
                        lc[g] += p;
                        for (uint i = 0; i < VPT; ++i) oc[g][i] = fma(vv[i], p, oc[g][i]);
                    }
                }
            }
        }
    }

    threadgroup float t_m[G][NSG];
    threadgroup float t_l[G][NSG];
    threadgroup float t_o[G][NSG][D];
    for (uint g = 0; g < G; ++g) {
        if (lane == 0) {
            t_m[g][sg] = mc[g];
            t_l[g][sg] = lc[g];
        }
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) t_o[g][sg][d] = oc[g][i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = sg; g < G; g += NSG) {
        const size_t hq = size_t(h_kv) * G + g;
        float M = -INFINITY;
        for (uint u = 0; u < NSG; ++u) {
            if (t_l[g][u] > 0.0f && metal::isfinite(t_m[g][u])) M = max(M, t_m[g][u]);
        }
        float Lsum = 0.0f;
        float O[VPT];
        for (uint i = 0; i < VPT; ++i) O[i] = 0.0f;
        if (metal::isfinite(M)) {
            for (uint u = 0; u < NSG; ++u) {
                if (t_l[g][u] > 0.0f && metal::isfinite(t_m[g][u])) {
                    const float w = fast::exp(t_m[g][u] - M);
                    Lsum += t_l[g][u] * w;
                    for (uint i = 0; i < VPT; ++i) {
                        const uint d = lane + i * 32;
                        if (d < D) O[i] += t_o[g][u][d] * w;
                    }
                }
            }
        }
"""

_QJL_DECODE_PASS1_S1_TAIL = """
        const float sink = sinks[size_t(b) * H_Q + hq];
        const bool has_sink = metal::isfinite(sink);
        const float M2 = has_sink ? max(M, sink) : M;
        float L2 = 0.0f;
        float corr = 0.0f;
        if (metal::isfinite(M2)) {
            corr = (Lsum > 0.0f && metal::isfinite(M)) ? fast::exp(M - M2) : 0.0f;
            L2 = Lsum * corr + (has_sink ? fast::exp(sink - M2) : 0.0f);
        }
        const float inv_l = L2 > 0.0f ? (1.0f / L2) : 0.0f;
        const size_t ob = (size_t(b) * H_Q + hq) * D;
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) {
                float val = O[i] * corr * inv_l;
                if constexpr (HAS_GATE) {
                    val *= (1.0f / (1.0f + fast::exp(-float(gate[ob + d]))));
                }
                out[ob + d] = val;
            }
        }
    }
"""

_QJL_DECODE_PASS1_SN_TAIL = """
        const size_t p_idx = (size_t(b) * H_Q + hq) * NSPLIT + sp;
        if (lane == 0) {
            pm[p_idx] = M;
            pl[p_idx] = Lsum;
        }
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) po[p_idx * D + d] = O[i];
        }
    }
"""

_QJL_DECODE_PASS2_SRC = """
    constexpr uint VPT = (D + 31) / 32;
    const uint hq = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const size_t base = (size_t(b) * H_Q + hq) * NSPLIT;
    const float sink = sinks[size_t(b) * H_Q + hq];
    const bool has_sink = metal::isfinite(sink);

    float M = has_sink ? sink : -INFINITY;
    for (uint sp = 0; sp < NSPLIT; ++sp) {
        if (pl[base + sp] > 0.0f && metal::isfinite(pm[base + sp])) M = max(M, pm[base + sp]);
    }
    float Lsum = (has_sink && metal::isfinite(M)) ? fast::exp(sink - M) : 0.0f;
    float O[VPT];
    for (uint i = 0; i < VPT; ++i) O[i] = 0.0f;
    if (metal::isfinite(M)) {
        for (uint sp = 0; sp < NSPLIT; ++sp) {
            if (pl[base + sp] > 0.0f && metal::isfinite(pm[base + sp])) {
                const float w = fast::exp(pm[base + sp] - M);
                Lsum += pl[base + sp] * w;
                const size_t po_off = (base + sp) * D;
                for (uint i = 0; i < VPT; ++i) {
                    const uint d = lane + i * 32;
                    if (d < D) O[i] += po[po_off + d] * w;
                }
            }
        }
    }
    const float inv_l = Lsum > 0.0f ? (1.0f / Lsum) : 0.0f;
    const size_t ob = (size_t(b) * H_Q + hq) * D;
    for (uint i = 0; i < VPT; ++i) {
        const uint d = lane + i * 32;
        if (d < D) {
            float val = O[i] * inv_l;
            if constexpr (HAS_GATE) {
                val *= (1.0f / (1.0f + fast::exp(-float(gate[ob + d]))));
            }
            out[ob + d] = val;
        }
    }
"""

_QJL_P1_S1 = _QJL_P1_SN = _QJL_P2 = None


def _get_qjl_decode_kernels():
    global _QJL_P1_S1, _QJL_P1_SN, _QJL_P2
    if _QJL_P1_S1 is None:
        in_names = [
            "q", "k_sink", "v_sink", "k_ring", "v_ring",
            "k_q3", "k_lo", "k_alpha", "v_q3", "v_lo", "v_alpha",
            "b_sel", "res_k", "res_v", "res_cnt",
            "root_s1", "root_s2",
            "bias", "sinks", "eta", "gate", "meta", "prm",
        ]
        _QJL_P1_S1 = mx.fast.metal_kernel(
            name="locals_qjl_fenwick_decode",
            source=_QJL_DECODE_PASS1_SRC + _QJL_DECODE_PASS1_S1_TAIL,
            input_names=in_names,
            output_names=["out"],
        )
        _QJL_P1_SN = mx.fast.metal_kernel(
            name="locals_qjl_fenwick_decode_p1",
            source=_QJL_DECODE_PASS1_SRC + _QJL_DECODE_PASS1_SN_TAIL,
            input_names=in_names,
            output_names=["pm", "pl", "po"],
        )
        _QJL_P2 = mx.fast.metal_kernel(
            name="locals_qjl_fenwick_decode_p2",
            source=_QJL_DECODE_PASS2_SRC,
            input_names=["pm", "pl", "po", "sinks", "gate"],
            output_names=["out"],
        )
    return _QJL_P1_S1, _QJL_P1_SN, _QJL_P2


def qjl_fenwick_decode_metal(
    q: mx.array,
    k_sink: Optional[mx.array],
    v_sink: Optional[mx.array],
    k_ring: Optional[mx.array],
    v_ring: Optional[mx.array],
    ring_head: int,
    ring_len: int,
    s_t: int,
    k_q3: Optional[mx.array],
    k_lo: Optional[mx.array],
    k_alpha: Optional[mx.array],
    v_q3: Optional[mx.array],
    v_lo: Optional[mx.array],
    v_alpha: Optional[mx.array],
    b_sel: Optional[mx.array],
    res_k: Optional[mx.array],
    res_v: Optional[mx.array],
    res_cnt: Optional[mx.array],
    bias: Optional[mx.array],
    sinks: Optional[mx.array],
    eta: float | mx.array,
    t_pos: int,
    scale: float,
    *,
    gate: Optional[mx.array] = None,
    nsplit: int = _DEFAULT_NSPLIT,
    root_s1: Optional[mx.array] = None,
    root_s2: Optional[mx.array] = None,
    m_chunks: int = 0,
) -> mx.array:
    """Launch fused GQA-shared Split-K ``locals_qjl_fenwick_decode`` returning ``(B, H_q, D)`` FP32."""
    b_sz, h_q, d = q.shape
    src_kv = k_sink if (k_sink is not None and k_sink.shape[2] > 0) else k_ring
    h_kv = src_kv.shape[1]
    n_sink = 0 if k_sink is None else int(k_sink.shape[2])
    ring_cap = 0 if k_ring is None else int(k_ring.shape[2])
    n_sel = 0 if b_sel is None else int(b_sel.shape[-1])
    n_buck = 0 if res_cnt is None else int(res_cnt.shape[-1])
    cap_chunks = 0 if k_q3 is None else int(k_q3.shape[2])
    r_bias = 0 if bias is None else int(bias.shape[-1])
    has_gate = gate is not None

    dummy_bf16 = mx.zeros((1,), dtype=mx.bfloat16)
    dummy_f32 = mx.zeros((1,), dtype=mx.float32)
    dummy_f16 = mx.zeros((1,), dtype=mx.float16)
    dummy_u32 = mx.zeros((1,), dtype=mx.uint32)
    dummy_i32 = mx.zeros((1,), dtype=mx.int32)

    ks_in = mx.contiguous(k_sink.astype(mx.bfloat16)) if n_sink > 0 else dummy_bf16
    vs_in = mx.contiguous(v_sink.astype(mx.bfloat16)) if n_sink > 0 else dummy_bf16
    kr_in = mx.contiguous(k_ring.astype(mx.bfloat16)) if ring_cap > 0 else dummy_bf16
    vr_in = mx.contiguous(v_ring.astype(mx.bfloat16)) if ring_cap > 0 else dummy_bf16
    kq_in = mx.contiguous(k_q3) if cap_chunks > 0 else dummy_u32
    kl_in = mx.contiguous(k_lo.astype(mx.float16)) if cap_chunks > 0 else dummy_f16
    ka_in = mx.contiguous(k_alpha.astype(mx.float16)) if cap_chunks > 0 else dummy_f16
    vq_in = mx.contiguous(v_q3) if cap_chunks > 0 else dummy_u32
    vl_in = mx.contiguous(v_lo.astype(mx.float16)) if cap_chunks > 0 else dummy_f16
    va_in = mx.contiguous(v_alpha.astype(mx.float16)) if cap_chunks > 0 else dummy_f16
    bs_in = mx.contiguous(b_sel.astype(mx.int32)) if n_sel > 0 else dummy_i32
    rk_in = mx.contiguous(res_k.astype(mx.float32)) if n_buck > 0 else dummy_f32
    rv_in = mx.contiguous(res_v.astype(mx.float32)) if n_buck > 0 else dummy_f32
    rc_in = mx.contiguous(res_cnt.astype(mx.float32)) if n_buck > 0 else dummy_f32
    bi_in = mx.contiguous(bias.astype(mx.float32)) if r_bias > 0 else dummy_f32
    sk_in = mx.contiguous(sinks.astype(mx.float32)) if sinks is not None else mx.full((b_sz, h_q), -mx.inf, dtype=mx.float32)
    eta_in = (
        mx.contiguous(eta.astype(mx.float32).reshape(b_sz, h_q))
        if isinstance(eta, mx.array)
        else mx.full((b_sz, h_q), float(eta), dtype=mx.float32)
    )
    gt_in = mx.contiguous(gate.astype(mx.float32).reshape(b_sz, h_q, d)) if has_gate else dummy_f32
    fused_fenwick = (
        root_s1 is not None
        and root_s2 is not None
        and int(m_chunks) > 0
        and int(m_chunks).bit_count() <= 16
        and n_sel > 0
        and (h_q // h_kv) <= 4
        and d <= 128
        and d % 32 == 0
    )
    max_bits = int(root_s1.shape[2]) if fused_fenwick else 1
    r1_in = mx.contiguous(root_s1.astype(mx.float32)) if fused_fenwick else dummy_f32
    r2_in = mx.contiguous(root_s2.astype(mx.float32)) if fused_fenwick else dummy_f32
    meta = mx.array(
        [n_sink, ring_head, ring_len, ring_cap, s_t, n_sel, n_buck, r_bias, t_pos, cap_chunks, int(m_chunks)],
        dtype=mx.int32,
    )
    prm = mx.array([float(scale)], dtype=mx.float32)

    ns = max(1, int(nsplit))
    if (n_sink + ring_len + n_sel * 16) < 256:
        ns = 1
    p1_s1, p1_sn, p2 = _get_qjl_decode_kernels()
    inputs = [
        mx.contiguous(q.astype(mx.float32)),
        ks_in, vs_in, kr_in, vr_in,
        kq_in, kl_in, ka_in, vq_in, vl_in, va_in,
        bs_in, rk_in, rv_in, rc_in,
        r1_in, r2_in,
        bi_in, sk_in, eta_in, gt_in, meta, prm,
    ]
    tmpl = [
        ("H_Q", h_q),
        ("H_KV", h_kv),
        ("D", d),
        ("NSPLIT", ns),
        ("HAS_GATE", has_gate),
        ("FUSED_FENWICK", fused_fenwick),
        ("MAX_BITS", max_bits),
    ]
    if ns == 1:
        (out,) = p1_s1(
            inputs=inputs,
            template=tmpl,
            grid=(h_kv * 128, b_sz, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b_sz, h_q, d)],
            output_dtypes=[mx.float32],
        )
        return out
    pm, pl, po = p1_sn(
        inputs=inputs,
        template=tmpl,
        grid=(h_kv * ns * 128, b_sz, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, h_q, ns), (b_sz, h_q, ns), (b_sz, h_q, ns, d)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = p2(
        inputs=[pm, pl, po, sk_in, gt_in],
        template=[("H_Q", h_q), ("D", d), ("NSPLIT", ns), ("HAS_GATE", has_gate)],
        grid=(h_q * 32, b_sz, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_sz, h_q, d)],
        output_dtypes=[mx.float32],
    )
    return out


def attend_qjl_fenwick_reference(
    q: mx.array,
    k_hot: mx.array,
    v_hot: mx.array,
    hot_pos: mx.array,
    k_ret: mx.array,
    v_ret: mx.array,
    ret_pos: mx.array,
    res_k: Optional[mx.array],
    res_v: Optional[mx.array],
    res_cnt: Optional[mx.array],
    bias: Optional[mx.array],
    sinks: Optional[mx.array],
    eta: float | mx.array,
    t_pos: int,
    scale: float,
    *,
    gate: Optional[mx.array] = None,
) -> mx.array:
    """Exact FP32 reference for QJL-Fenwick decode (including R_bias on hot + retrieved tokens, sinks, eta, gate)."""
    b_sz, h_q, d = q.shape
    h_kv = k_hot.shape[1] if k_hot.shape[2] > 0 else k_ret.shape[1]
    g_rep = h_q // h_kv
    q_grp = q.astype(mx.float32).reshape(b_sz, h_kv, g_rep, d)
    r_bias = 0 if bias is None else int(bias.shape[-1])
    l_parts: List[mx.array] = []
    v_parts: List[mx.array] = []

    def _add_bias(logits: mx.array, pos_arr: mx.array) -> mx.array:
        if r_bias <= 0:
            return logits
        dist = int(t_pos) - pos_arr.astype(mx.int32)
        bf = bias.astype(mx.float32).reshape(b_sz, h_kv, g_rep, r_bias)
        clipped = mx.clip(dist, 0, r_bias - 1)
        if dist.ndim == 1:
            by_d = mx.take(bf, clipped, axis=-1)
            mask = (dist >= 0) & (dist < r_bias)
            return logits + mx.where(mask[None, None, None, :], by_d, 0.0)
        # Per-(b, h_kv) positions: (B, H_kv, N_ret)
        idx = mx.broadcast_to(clipped[:, :, None, :], (b_sz, h_kv, g_rep, dist.shape[-1]))
        by_d = mx.take_along_axis(bf, idx, axis=-1)
        mask = (dist >= 0) & (dist < r_bias)
        return logits + mx.where(mask[:, :, None, :], by_d, 0.0)

    if k_hot.shape[2] > 0:
        lh = scale * mx.einsum("bhgd,bhjd->bhgj", q_grp, k_hot.astype(mx.float32))
        l_parts.append(_add_bias(lh, hot_pos))
        v_parts.append(v_hot.astype(mx.float32))
    if k_ret.shape[2] > 0:
        lr = scale * mx.einsum("bhgd,bhjd->bhgj", q_grp, k_ret.astype(mx.float32))
        l_parts.append(_add_bias(lr, ret_pos))
        v_parts.append(v_ret.astype(mx.float32))
    if res_cnt is not None and res_cnt.shape[-1] > 0 and res_k is not None and res_v is not None:
        eta_grp = (
            eta.astype(mx.float32).reshape(b_sz, h_kv, g_rep, 1)
            if isinstance(eta, mx.array)
            else mx.full((b_sz, h_kv, g_rep, 1), float(eta), dtype=mx.float32)
        )
        lb = scale * mx.einsum("bhgd,bhnd->bhgn", q_grp, res_k.astype(mx.float32))
        ln_c = mx.where(res_cnt > 0.0, mx.log(mx.maximum(res_cnt, 1.0)), -mx.inf)[:, :, None, :]
        lb = mx.where(eta_grp > 0.0, lb + ln_c, -mx.inf)
        l_parts.append(lb)
        v_parts.append(res_v.astype(mx.float32))

    all_l = mx.concatenate(l_parts, axis=-1)
    all_v = mx.concatenate(v_parts, axis=2)
    if sinks is not None:
        sk = sinks.astype(mx.float32).reshape(b_sz, h_kv, g_rep, 1)
        m = mx.maximum(mx.max(all_l, axis=-1, keepdims=True), sk)
        p = mx.exp(all_l - m)
        den = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sk - m)
    else:
        m = mx.max(all_l, axis=-1, keepdims=True)
        p = mx.exp(all_l - m)
        den = mx.sum(p, axis=-1, keepdims=True)
    out = (mx.einsum("bhgj,bhjd->bhgd", p, all_v) / mx.maximum(den, 1e-30)).reshape(b_sz, h_q, d)
    if gate is not None:
        out = out * mx.sigmoid(gate.astype(mx.float32).reshape(b_sz, h_q, d))
    return out


# ── Step 5: QjlFenwickKVCache, BatchQjlFenwickCache, QjlFenwickMLACache ──────────────────


class QjlFenwickKVCache(_BaseCache):
    """Single-stream QJL-Fenwick sparse KV cache with circular hot ring buffer and KIVI-3 slabs."""

    _is_dyadic = True
    _is_qjl = True

    def __init__(self, config: Optional[QjlFenwickConfig] = None, visit_idx: int = 0, layer_idx: int = 0) -> None:
        self.cfg: QjlFenwickConfig = config or QjlFenwickConfig()
        self.visit_idx: int = int(visit_idx)
        self.layer_idx: int = int(layer_idx)
        self.eps: mx.array = rademacher_signs(layer_idx, _SKETCH_DIM, visit_idx=visit_idx)
        self.inv_freqs: Optional[mx.array] = rope_inv_freqs(self.cfg.rope_dims, self.cfg.rope_theta)
        self.rot_mask: Optional[mx.array] = (
            low_drift_mask(self.inv_freqs, self.cfg.rope_dims, _SKETCH_DIM, interleaved=self.cfg.rope_interleaved)
            if self.inv_freqs is not None
            else None
        )
        self.offset: int = 0
        self._evicted_chunks: int = 0  # M
        self._cap_chunks: int = 0
        self._sink_k: Optional[mx.array] = None
        self._sink_v: Optional[mx.array] = None
        # Pre-allocated circular ring buffer for hot tail [S + M*C, n).
        self._ring_k: Optional[mx.array] = None
        self._ring_v: Optional[mx.array] = None
        self._ring_head: int = 0
        self._ring_len: int = 0
        # KIVI-3 contiguous slabs.
        self._k_q3: Optional[mx.array] = None  # (B, H_kv, cap_chunks, D, 6) uint32
        self._k_lo: Optional[mx.array] = None  # (B, H_kv, cap_chunks, D) fp16
        self._k_alpha: Optional[mx.array] = None
        self._v_q3: Optional[mx.array] = None  # (B, H_kv, cap_chunks, 64, D/32 * 3) uint32
        self._v_lo: Optional[mx.array] = None  # (B, H_kv, cap_chunks, 64, D/32) fp16
        self._v_alpha: Optional[mx.array] = None
        # QJL micro-tile SoA slabs (18 B/tile for 1-bit, 34 B/tile for 2-bit).
        self._k_sign: Optional[mx.array] = None  # (B, H_kv, cap_tiles, 4) uint32
        self._k_mag: Optional[mx.array] = None  # (B, H_kv, cap_tiles, 4) uint32 or None
        self._gamma: Optional[mx.array] = None  # (B, H_kv, cap_tiles) fp16
        # Contiguous GPU FP32 Fenwick carry-stack.
        self._root_s1: Optional[mx.array] = None  # (B, H_kv, MAX_BITS, D) fp32
        self._root_s2: Optional[mx.array] = None  # (B, H_kv, MAX_BITS, D) fp32

    def _ensure_ring(self, b_sz: int, h_kv: int, d: int, dtype) -> None:
        if self._ring_k is not None:
            return
        cap = self.cfg.ring_capacity
        self._ring_k = mx.zeros((b_sz, h_kv, cap, d), dtype=dtype)
        self._ring_v = mx.zeros((b_sz, h_kv, cap, d), dtype=dtype)
        self._ring_head = 0
        self._ring_len = 0

    def _ensure_slab_cap(self, need_chunks: int, b_sz: int, h_kv: int, d: int) -> None:
        if need_chunks <= self._cap_chunks and self._k_q3 is not None:
            return
        new_cap = max(_SLAB_GROW_CHUNKS, ((need_chunks + _SLAB_GROW_CHUNKS - 1) // _SLAB_GROW_CHUNKS) * _SLAB_GROW_CHUNKS)
        add_c = new_cap - self._cap_chunks
        tpc = self.cfg.tiles_per_chunk
        add_t = add_c * tpc
        v_words = (d // 32) * 3
        v_grp = d // 32
        if self._k_q3 is None:
            self._k_q3 = mx.zeros((b_sz, h_kv, new_cap, d, 6), dtype=mx.uint32)
            self._k_lo = mx.zeros((b_sz, h_kv, new_cap, d), dtype=mx.float16)
            self._k_alpha = mx.zeros((b_sz, h_kv, new_cap, d), dtype=mx.float16)
            self._v_q3 = mx.zeros((b_sz, h_kv, new_cap, 64, v_words), dtype=mx.uint32)
            self._v_lo = mx.zeros((b_sz, h_kv, new_cap, 64, v_grp), dtype=mx.float16)
            self._v_alpha = mx.zeros((b_sz, h_kv, new_cap, 64, v_grp), dtype=mx.float16)
            self._k_sign = mx.zeros((b_sz, h_kv, new_cap * tpc, 4), dtype=mx.uint32)
            self._k_mag = mx.zeros((b_sz, h_kv, new_cap * tpc, 4), dtype=mx.uint32) if self.cfg.sketch_bits == 2 else None
            self._gamma = mx.zeros((b_sz, h_kv, new_cap * tpc), dtype=mx.float16)
            self._root_s1 = mx.zeros((b_sz, h_kv, _MAX_FENWICK_BITS, d), dtype=mx.float32)
            self._root_s2 = mx.zeros((b_sz, h_kv, _MAX_FENWICK_BITS, d), dtype=mx.float32)
        else:
            self._k_q3 = mx.concatenate([self._k_q3, mx.zeros((b_sz, h_kv, add_c, d, 6), dtype=mx.uint32)], axis=2)
            self._k_lo = mx.concatenate([self._k_lo, mx.zeros((b_sz, h_kv, add_c, d), dtype=mx.float16)], axis=2)
            self._k_alpha = mx.concatenate([self._k_alpha, mx.zeros((b_sz, h_kv, add_c, d), dtype=mx.float16)], axis=2)
            self._v_q3 = mx.concatenate([self._v_q3, mx.zeros((b_sz, h_kv, add_c, 64, v_words), dtype=mx.uint32)], axis=2)
            self._v_lo = mx.concatenate([self._v_lo, mx.zeros((b_sz, h_kv, add_c, 64, v_grp), dtype=mx.float16)], axis=2)
            self._v_alpha = mx.concatenate([self._v_alpha, mx.zeros((b_sz, h_kv, add_c, 64, v_grp), dtype=mx.float16)], axis=2)
            self._k_sign = mx.concatenate([self._k_sign, mx.zeros((b_sz, h_kv, add_t, 4), dtype=mx.uint32)], axis=2)
            if self.cfg.sketch_bits == 2:
                self._k_mag = mx.concatenate([self._k_mag, mx.zeros((b_sz, h_kv, add_t, 4), dtype=mx.uint32)], axis=2)
            self._gamma = mx.concatenate([self._gamma, mx.zeros((b_sz, h_kv, add_t), dtype=mx.float16)], axis=2)
        self._cap_chunks = new_cap

    def _read_ring_prefix(self, count: int) -> Tuple[mx.array, mx.array]:
        cap = self.cfg.ring_capacity
        h = self._ring_head
        if h + count <= cap:
            return self._ring_k[:, :, h : h + count, :], self._ring_v[:, :, h : h + count, :]
        first = cap - h
        rest = count - first
        kp = mx.concatenate([self._ring_k[:, :, h:cap, :], self._ring_k[:, :, 0:rest, :]], axis=2)
        vp = mx.concatenate([self._ring_v[:, :, h:cap, :], self._ring_v[:, :, 0:rest, :]], axis=2)
        return kp, vp

    def _push_ring_inplace(self, k_new: mx.array, v_new: mx.array) -> None:
        """Append ``k_new/v_new`` into circular ring buffer in-place (O(1) single-token, zero concat)."""
        cap = self.cfg.ring_capacity
        l_in = int(k_new.shape[2])
        if l_in == 0:
            return
        w = (self._ring_head + self._ring_len) % cap
        if w + l_in <= cap:
            self._ring_k[:, :, w : w + l_in, :] = k_new.astype(self._ring_k.dtype)
            self._ring_v[:, :, w : w + l_in, :] = v_new.astype(self._ring_v.dtype)
        else:
            first = cap - w
            self._ring_k[:, :, w:cap, :] = k_new[:, :, :first, :].astype(self._ring_k.dtype)
            self._ring_v[:, :, w:cap, :] = v_new[:, :, :first, :].astype(self._ring_v.dtype)
            self._ring_k[:, :, 0 : l_in - first, :] = k_new[:, :, first:, :].astype(self._ring_k.dtype)
            self._ring_v[:, :, 0 : l_in - first, :] = v_new[:, :, first:, :].astype(self._ring_v.dtype)
        self._ring_len += l_in

    def _finalize_chunks(self, k_ch_all: mx.array, v_ch_all: mx.array) -> None:
        """Finalize ``n_c`` contiguous 64-token chunks into KIVI-3, QJL, and Fenwick slabs in one batched pass."""
        c_sz = self.cfg.chunk_size
        if k_ch_all.ndim == 4:
            b_sz, h_kv, total_l, d = k_ch_all.shape
            if total_l % c_sz != 0:
                raise ValueError(f"expected length multiple of {c_sz} (got {total_l})")
            n_c = total_l // c_sz
            k_c = k_ch_all.reshape(b_sz, h_kv, n_c, c_sz, d)
            v_c = v_ch_all.reshape(b_sz, h_kv, n_c, c_sz, d)
        else:
            b_sz, h_kv, n_c, _, d = k_ch_all.shape
            k_c = k_ch_all
            v_c = v_ch_all
        if n_c == 0:
            return
        ci = self._evicted_chunks
        self._ensure_slab_cap(ci + n_c, b_sz, h_kv, d)
        k_q3, k_lo, k_alpha, k_hat_0 = kivi3_quantize_keys_per_channel_batch(k_c)
        v_q3, v_lo, v_alpha, v_hat = kivi3_quantize_values_per_token_batch(v_c)
        self._k_q3[:, :, ci : ci + n_c] = k_q3
        self._k_lo[:, :, ci : ci + n_c] = k_lo
        self._k_alpha[:, :, ci : ci + n_c] = k_alpha
        self._v_q3[:, :, ci : ci + n_c] = v_q3
        self._v_lo[:, :, ci : ci + n_c] = v_lo
        self._v_alpha[:, :, ci : ci + n_c] = v_alpha

        # Step 2B/2C use post-RoPE K_j = R_j k_hat_j^(0) when RoPE is active (no-op on NoPE Inkling).
        if self.inv_freqs is not None:
            start = self.cfg.sink_tokens + ci * c_sz
            pos = mx.arange(start, start + n_c * c_sz, dtype=mx.float32)
            k_flat = k_hat_0.reshape(b_sz, h_kv, n_c * c_sz, d)
            k_eff = apply_rope(k_flat, pos, self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved).reshape(b_sz, h_kv, n_c, c_sz, d)
        else:
            k_eff = k_hat_0

        # Step 2B: Batched QJL micro-tiles (n_c * 16 tiles, 4 tokens each).
        tpc = self.cfg.tiles_per_chunk
        n_t = n_c * tpc
        k_tiles = k_eff.reshape(b_sz, h_kv, n_t, self.cfg.tile_size, d)
        ks, km, gam = encode_qjl_micro_tiles(k_tiles, self.eps, self.rot_mask, sketch_bits=self.cfg.sketch_bits)
        t0 = ci * tpc
        self._k_sign[:, :, t0 : t0 + n_t] = ks
        if self.cfg.sketch_bits == 2 and km is not None:
            self._k_mag[:, :, t0 : t0 + n_t] = km
        self._gamma[:, :, t0 : t0 + n_t] = gam

        # Step 2C: Binary-carry Fenwick push buffered per touched bit (one write per modified bit).
        s1_all = mx.sum(k_eff, axis=3)  # (B, H_kv, n_c, D)
        s2_all = mx.sum(v_hat, axis=3)  # (B, H_kv, n_c, D)
        pending_s1: dict[int, mx.array] = {}
        pending_s2: dict[int, mx.array] = {}
        zero_root = mx.zeros((b_sz, h_kv, d), dtype=mx.float32)
        for j in range(n_c):
            s1_acc = s1_all[:, :, j, :]
            s2_acc = s2_all[:, :, j, :]
            carry = 0
            m_cur = ci + j
            while ((m_cur >> carry) & 1) == 1:
                r1 = pending_s1.get(carry)
                if r1 is None:
                    r1 = self._root_s1[:, :, carry, :]
                    r2 = self._root_s2[:, :, carry, :]
                else:
                    r2 = pending_s2[carry]
                s1_acc = s1_acc + r1
                s2_acc = s2_acc + r2
                pending_s1[carry] = zero_root
                pending_s2[carry] = zero_root
                carry += 1
            pending_s1[carry] = s1_acc
            pending_s2[carry] = s2_acc
        for bit, val in pending_s1.items():
            self._root_s1[:, :, bit, :] = val
            self._root_s2[:, :, bit, :] = pending_s2[bit]
        self._evicted_chunks = ci + n_c

    def _finalize_chunk(self, k_ch: mx.array, v_ch: mx.array) -> None:
        """Finalize one 64-token chunk into KIVI-3 slab, QJL micro-tile slab, and Fenwick carry-stack."""
        self._finalize_chunks(k_ch[:, :, None, :, :], v_ch[:, :, None, :, :])

    def _store_tokens(self, k: mx.array, v: mx.array) -> None:
        b_sz, h_kv, l_in, d = k.shape
        if l_in == 0:
            return
        start = self.offset
        if self.inv_freqs is not None:
            pos = mx.arange(start, start + l_in, dtype=mx.float32)
            k_store = apply_rope(k, pos, self.inv_freqs, inverse=True, interleaved=self.cfg.rope_interleaved)
        else:
            k_store = k
        k_bf16 = k_store.astype(mx.bfloat16)
        v_bf16 = v.astype(mx.bfloat16)

        s_tok = self.cfg.sink_tokens
        if start < s_tok:
            take = min(s_tok - start, l_in)
            sk = k_bf16[:, :, :take, :]
            sv = v_bf16[:, :, :take, :]
            self._sink_k = sk if self._sink_k is None else mx.concatenate([self._sink_k, sk], axis=2)
            self._sink_v = sv if self._sink_v is None else mx.concatenate([self._sink_v, sv], axis=2)
            rem_k = k_bf16[:, :, take:, :]
            rem_v = v_bf16[:, :, take:, :]
        else:
            rem_k, rem_v = k_bf16, v_bf16

        self.offset = start + l_in
        if rem_k.shape[2] == 0:
            return

        self._ensure_ring(b_sz, h_kv, d, mx.bfloat16)
        c_sz = self.cfg.chunk_size
        pos_rem = 0
        rem_len = int(rem_k.shape[2])
        while pos_rem < rem_len:
            space = self.cfg.ring_capacity - self._ring_len
            if space == 0:
                need = rem_len - pos_rem
                n_evict = min(self._ring_len // c_sz, max(1, (need + c_sz - 1) // c_sz))
                ev_len = n_evict * c_sz
                k_chs, v_chs = self._read_ring_prefix(ev_len)
                self._ring_head = (self._ring_head + ev_len) % self.cfg.ring_capacity
                self._ring_len -= ev_len
                self._finalize_chunks(k_chs, v_chs)
                space = ev_len
            take = min(space, rem_len - pos_rem)
            self._push_ring_inplace(rem_k[:, :, pos_rem : pos_rem + take, :], rem_v[:, :, pos_rem : pos_rem + take, :])
            pos_rem += take

        target_m = qjl_chunk_count(self.offset, s_tok, c_sz, self.cfg.window_chunks)
        n_evict = min(target_m - self._evicted_chunks, self._ring_len // c_sz)
        if n_evict > 0:
            ev_len = n_evict * c_sz
            k_chs, v_chs = self._read_ring_prefix(ev_len)
            self._ring_head = (self._ring_head + ev_len) % self.cfg.ring_capacity
            self._ring_len -= ev_len
            self._finalize_chunks(k_chs, v_chs)

    def _hot_kv_dense(self) -> Tuple[mx.array, mx.array, mx.array]:
        """Contiguous hot keys, values, and logical positions (used when M == 0 or reference path)."""
        kp, vp, pp = [], [], []
        if self._sink_k is not None and self._sink_k.shape[2] > 0:
            kp.append(self._sink_k)
            vp.append(self._sink_v)
            pp.append(mx.arange(0, int(self._sink_k.shape[2]), dtype=mx.int32))
        if self._ring_len > 0:
            rk, rv = self._read_ring_prefix(self._ring_len)
            s_t = self.cfg.sink_tokens + self._evicted_chunks * self.cfg.chunk_size
            kp.append(rk)
            vp.append(rv)
            pp.append(mx.arange(s_t, s_t + self._ring_len, dtype=mx.int32))
        return mx.concatenate(kp, axis=2), mx.concatenate(vp, axis=2), mx.concatenate(pp, axis=0)

    def _gather_selected_ret(self, b_sel: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        """Targeted O(P_sel) Metal gather-unpack for ONLY the selected sub-blocks."""
        b_sz, h_kv, p_sel = b_sel.shape
        d = self._root_s1.shape[-1]
        if p_sel == 0 or self._evicted_chunks == 0:
            return (
                mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32),
                mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32),
                mx.zeros((b_sz, h_kv, 0), dtype=mx.int32),
            )
        return gather_kivi3_subblocks_metal(
            b_sel, self._k_q3, self._k_lo, self._k_alpha,
            self._v_q3, self._v_lo, self._v_alpha,
            self._evicted_chunks, self.cfg.sink_tokens,
        )

    def _route_subblocks(self, q_post_rope: mx.array, t: int, scale: float) -> mx.array:
        m = self._evicted_chunks
        n_sub = m * 4
        b_sz, h_q, _ = q_post_rope.shape
        h_kv = self._k_sign.shape[1]
        if n_sub == 0:
            return mx.zeros((b_sz, h_kv, 0), dtype=mx.int32)
        q_sig = pi_rot(q_post_rope, self.rot_mask) if self.rot_mask is not None else q_post_rope
        q_planes, q_meta = pack_query_bitsliced_4bit(q_sig, self.eps)
        scores = popcnt_scan_metal(
            q_planes, q_meta, self._k_sign, self._k_mag, self._gamma, n_sub, scale, sketch_bits=self.cfg.sketch_bits
        )
        r_pin = self.cfg.pin_recent
        if r_pin <= 0:
            return select_subblocks_round_robin(
                scores, h_kv, t, self.cfg.select_budget, self.cfg.k_shared, self.cfg.k_head
            )
        p_tot = self.cfg.select_budget
        r_eff = min(r_pin, p_tot, n_sub)
        if r_eff <= 0:
            return select_subblocks_round_robin(
                scores, h_kv, t, p_tot, self.cfg.k_shared, self.cfg.k_head
            )
        n_old = n_sub - r_eff
        p_old = p_tot - r_eff
        pin_idx = mx.broadcast_to(
            mx.arange(n_old, n_sub, dtype=mx.int32)[None, None, :], (b_sz, h_kv, r_eff)
        )
        if p_old <= 0 or n_old <= 0:
            return pin_idx
        ks_old = min(self.cfg.k_shared, p_old)
        kg_old = min(self.cfg.k_head, n_old)
        old_sel = select_subblocks_round_robin(scores[:, :, :n_old], h_kv, t, p_old, ks_old, kg_old)
        return mx.concatenate([old_sel, pin_idx], axis=-1)

    def attend_step(
        self,
        q_step: mx.array,
        bias_step: Optional[mx.array],
        sink_step: Optional[mx.array],
        t: int,
        scale: float,
        *,
        gate_step: Optional[mx.array] = None,
        use_metal: bool = True,
        eta_override: Optional[float | mx.array] = None,
    ) -> mx.array:
        """Attend one decode query ``q_step`` ``(B, H_q, D)`` at logical position ``t``."""
        b_sz, h_q, d = q_step.shape
        eta_val = self.cfg.eta if eta_override is None else eta_override
        s_t = self.cfg.sink_tokens + self._evicted_chunks * self.cfg.chunk_size

        if self._evicted_chunks == 0:
            if use_metal and self.inv_freqs is None and d % 32 == 0:
                out = qjl_fenwick_decode_metal(
                    q_step, self._sink_k, self._sink_v, self._ring_k, self._ring_v,
                    self._ring_head, self._ring_len, s_t,
                    None, None, None, None, None, None, None, None, None, None,
                    bias_step, sink_step, eta_val, t, scale, gate=gate_step,
                )
                return out.astype(q_step.dtype)
            k_hot, v_hot, hpos = self._hot_kv_dense()
            if self.inv_freqs is not None:
                k_hot = apply_rope(k_hot, hpos.astype(mx.float32), self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
            empty_kv = mx.zeros((b_sz, k_hot.shape[1], 0, d), dtype=mx.float32)
            empty_p = mx.zeros((b_sz, k_hot.shape[1], 0), dtype=mx.int32)
            return attend_qjl_fenwick_reference(
                q_step, k_hot, v_hot, hpos, empty_kv, empty_kv, empty_p, None, None, None,
                bias_step, sink_step, eta_val, t, scale, gate=gate_step,
            ).astype(q_step.dtype)

        m = self._evicted_chunks
        # Route and dot in post-RoPE frame (Step 2B/2C store post-RoPE K_j = R_j k_hat_j^(0)).
        b_sel = self._route_subblocks(q_step, t, scale)
        n_sel = int(b_sel.shape[-1])
        h_kv = int(self._k_q3.shape[1])
        if (
            use_metal
            and self.inv_freqs is None
            and d % 32 == 0
            and d <= 128
            and (h_q // h_kv) <= 4
            and m > 0
            and m.bit_count() <= 16
            and n_sel > 0
        ):
            out = qjl_fenwick_decode_metal(
                q_step, self._sink_k, self._sink_v, self._ring_k, self._ring_v,
                self._ring_head, self._ring_len, s_t,
                self._k_q3, self._k_lo, self._k_alpha, self._v_q3, self._v_lo, self._v_alpha,
                b_sel, None, None, None,
                bias_step, sink_step, eta_val, t, scale,
                gate=gate_step,
                root_s1=self._root_s1,
                root_s2=self._root_s2,
                m_chunks=m,
            )
            return out.astype(q_step.dtype)
        res_k, res_v, res_cnt = compute_fenwick_residuals(
            self._root_s1, self._root_s2, m, b_sel,
            self._k_q3, self._k_lo, self._k_alpha,
            self._v_q3, self._v_lo, self._v_alpha,
            inv_freqs=self.inv_freqs,
            sink_tokens=self.cfg.sink_tokens,
            rope_interleaved=self.cfg.rope_interleaved,
        )
        if use_metal and self.inv_freqs is None and d % 32 == 0:
            out = qjl_fenwick_decode_metal(
                q_step, self._sink_k, self._sink_v, self._ring_k, self._ring_v,
                self._ring_head, self._ring_len, s_t,
                self._k_q3, self._k_lo, self._k_alpha, self._v_q3, self._v_lo, self._v_alpha,
                b_sel, res_k, res_v, res_cnt,
                bias_step, sink_step, eta_val, t, scale, gate=gate_step,
            )
            return out.astype(q_step.dtype)
        k_hot, v_hot, hpos = self._hot_kv_dense()
        k_ret, v_ret, rpos = self._gather_selected_ret(b_sel)
        if self.inv_freqs is not None:
            k_hot = apply_rope(k_hot, hpos.astype(mx.float32), self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
            if k_ret.shape[2] > 0:
                k_ret = apply_rope(k_ret, rpos.astype(mx.float32), self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
        return attend_qjl_fenwick_reference(
            q_step, k_hot, v_hot, hpos, k_ret, v_ret, rpos, res_k, res_v, res_cnt,
            bias_step, sink_step, eta_val, t, scale, gate=gate_step,
        ).astype(q_step.dtype)

    def _attend_subchunk_evicted(
        self,
        q_chunk: mx.array,
        bias_chunk: Optional[mx.array],
        sinks_chunk: Optional[mx.array],
        t0: int,
        scale: float,
    ) -> mx.array:
        """Causal sub-chunk attention for prefill / fused seq passes past eviction boundary."""
        b_sz, h_q, l_c, d = q_chunk.shape
        k_hot, v_hot, hpos = self._hot_kv_dense()
        h_kv = k_hot.shape[1]
        g_rep = h_q // h_kv
        if self.inv_freqs is not None:
            k_hot = apply_rope(k_hot, hpos.astype(mx.float32), self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
        t_mid = t0 + l_c // 2
        q_mid = q_chunk[:, :, l_c // 2, :]

        if self._evicted_chunks > 0:
            m = self._evicted_chunks
            b_sel = self._route_subblocks(q_mid, t_mid, scale)
            k_ret, v_ret, rpos = self._gather_selected_ret(b_sel)
            if self.inv_freqs is not None and k_ret.shape[2] > 0:
                k_ret = apply_rope(k_ret, rpos.astype(mx.float32), self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
            res_k, res_v, res_cnt = compute_fenwick_residuals(
                self._root_s1, self._root_s2, m, b_sel,
                self._k_q3, self._k_lo, self._k_alpha,
                self._v_q3, self._v_lo, self._v_alpha,
                inv_freqs=self.inv_freqs,
                sink_tokens=self.cfg.sink_tokens,
                rope_interleaved=self.cfg.rope_interleaved,
            )
        else:
            k_ret = mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32)
            v_ret = k_ret
            rpos = mx.zeros((b_sz, h_kv, 0), dtype=mx.int32)
            res_k = res_v = res_cnt = None

        q_pos = mx.arange(t0, t0 + l_c, dtype=mx.int32)[:, None]
        q_f32 = q_chunk.astype(mx.float32)
        dist_h = q_pos - hpos[None, :]
        vis_h = dist_h >= 0
        bf = (
            bias_chunk.astype(mx.float32).transpose(0, 2, 1, 3).reshape(b_sz, h_kv, g_rep, l_c, int(bias_chunk.shape[-1]))
            if bias_chunk is not None
            else None
        )
        r_b = int(bias_chunk.shape[-1]) if bias_chunk is not None else 0

        if bf is not None:
            idx_h = mx.broadcast_to(mx.clip(dist_h, 0, r_b - 1)[None, None, None], (b_sz, h_kv, g_rep, l_c, hpos.shape[0]))
            m_h = mx.where((dist_h < r_b)[None, None, None], mx.take_along_axis(bf, idx_h, axis=-1), 0.0)
            m_h = mx.where(vis_h[None, None, None], m_h, -mx.inf)
        else:
            m_h = mx.broadcast_to(mx.where(vis_h, 0.0, -mx.inf)[None, None, None].astype(mx.float32), (b_sz, h_kv, g_rep, l_c, hpos.shape[0]))

        k_parts = [k_hot.astype(mx.float32)]
        v_parts = [v_hot.astype(mx.float32)]
        m_parts = [m_h]

        if k_ret.shape[2] > 0:
            k_parts.append(k_ret.astype(mx.float32))
            v_parts.append(v_ret.astype(mx.float32))
            if bf is not None:
                dist_r = q_pos[None, None, :, :] - rpos[:, :, None, :]  # (B, H_kv, l_c, n_ret)
                idx_r = mx.broadcast_to(mx.clip(dist_r, 0, r_b - 1)[:, :, None, :, :], (b_sz, h_kv, g_rep, l_c, rpos.shape[-1]))
                m_r = mx.where(((dist_r >= 0) & (dist_r < r_b))[:, :, None, :, :], mx.take_along_axis(bf, idx_r, axis=-1), 0.0)
            else:
                m_r = mx.zeros((b_sz, h_kv, g_rep, l_c, int(k_ret.shape[2])), dtype=mx.float32)
            m_parts.append(m_r)

        if res_cnt is not None and res_k is not None and res_v is not None and self.cfg.eta > 0.0:
            k_parts.append(res_k.astype(mx.float32))
            v_parts.append(res_v.astype(mx.float32))
            ln_c = mx.where(res_cnt > 0.0, mx.log(mx.maximum(res_cnt, 1.0)), -mx.inf)[:, :, None, None, :]
            m_parts.append(mx.broadcast_to(ln_c, (b_sz, h_kv, g_rep, l_c, int(res_cnt.shape[-1]))))

        if sinks_chunk is not None:
            k_parts.append(mx.zeros((b_sz, h_kv, 1, d), dtype=mx.float32))
            v_parts.append(mx.zeros((b_sz, h_kv, 1, d), dtype=mx.float32))
            sk = sinks_chunk.astype(mx.float32).transpose(0, 2, 1).reshape(b_sz, h_kv, g_rep, l_c, 1)
            m_parts.append(sk)

        all_k = mx.concatenate(k_parts, axis=2) if len(k_parts) > 1 else k_parts[0]
        all_v = mx.concatenate(v_parts, axis=2) if len(v_parts) > 1 else v_parts[0]
        all_m = (mx.concatenate(m_parts, axis=-1) if len(m_parts) > 1 else m_parts[0]).reshape(b_sz, h_q, l_c, -1)
        out = mx.fast.scaled_dot_product_attention(q_f32, all_k, all_v, scale=scale, mask=all_m)
        return out.transpose(0, 2, 1, 3).astype(q_chunk.dtype)

    def update_and_attend(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        bias: Optional[mx.array],
        sinks: Optional[mx.array],
        *,
        scale: float,
    ) -> mx.array:
        b_sz, h_q, l_in, d = q.shape
        t0 = self.offset
        if l_in == 1:
            self._store_tokens(k, v)
            bi = bias[:, 0] if bias is not None else None
            sk = sinks[:, 0] if sinks is not None else None
            return self.attend_step(q[:, :, 0, :], bi, sk, t0, scale)[:, None, :, :]
        sub = self.cfg.chunk_size
        outs: List[mx.array] = []
        for a in range(0, l_in, sub):
            b = min(l_in, a + sub)
            self._store_tokens(k[:, :, a:b, :], v[:, :, a:b, :])
            bi = bias[:, a:b] if bias is not None else None
            sk = sinks[:, a:b] if sinks is not None else None
            outs.append(self._attend_subchunk_evicted(q[:, :, a:b, :], bi, sk, t0 + a, scale))
        return mx.concatenate(outs, axis=1)

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        self._store_tokens(keys, values)
        return self

    def attend(
        self,
        qo: mx.array,
        bias: Optional[mx.array],
        sinks: Optional[mx.array],
        *,
        scale: float,
        seq: bool = False,
        gate: Optional[mx.array] = None,
    ) -> mx.array:
        if seq:
            m_len = int(qo.shape[0])
            t_start = self.offset - m_len
            q_chunk = qo.transpose(1, 0, 2)[None]
            bi = bias[None] if bias is not None else None
            sk = sinks[None] if sinks is not None else None
            out = self._attend_subchunk_evicted(q_chunk, bi, sk, t_start, scale)[0]
            if gate is not None:
                out = (out.reshape(m_len, -1).astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(gate.dtype)
            return out
        out = self.attend_step(qo, bias, sinks, self.offset - 1, scale, gate_step=gate)
        return out.reshape(qo.shape[0], -1).astype(gate.dtype) if gate is not None else out

    def is_trimmable(self) -> bool:
        return self._evicted_chunks == 0

    def trim(self, n: int) -> int:
        """Fail-closed trim of ``n`` hot tail tokens (never crosses into evicted chunks)."""
        n = int(n)
        if n < 0:
            raise ValueError(f"trim requires n >= 0 (got {n})")
        if n == 0:
            return 0
        if self._evicted_chunks > 0:
            if n > self._ring_len:
                raise ValueError(f"QjlFenwickKVCache.trim({n}) exceeds hot ring length ({self._ring_len})")
            self._ring_len -= n
            self.offset -= n
            return n
        if n > self.offset:
            raise ValueError(f"QjlFenwickKVCache.trim({n}) exceeds offset ({self.offset})")
        if n <= self._ring_len:
            self._ring_len -= n
        else:
            rem = n - self._ring_len
            self._ring_len = 0
            sink_len = 0 if self._sink_k is None else int(self._sink_k.shape[2])
            new_s = sink_len - rem
            self._sink_k = self._sink_k[:, :, :new_s, :] if new_s > 0 else None
            self._sink_v = self._sink_v[:, :, :new_s, :] if new_s > 0 else None
        self.offset -= n
        return n

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        total = 0
        for a in (self._sink_k, self._sink_v, self._ring_k, self._ring_v, self._root_s1, self._root_s2):
            if a is not None:
                total += a.nbytes
        if self._evicted_chunks > 0 and self._k_q3 is not None:
            m = self._evicted_chunks
            t = m * self.cfg.tiles_per_chunk
            for a in (self._k_q3[:, :, :m], self._k_lo[:, :, :m], self._k_alpha[:, :, :m],
                      self._v_q3[:, :, :m], self._v_lo[:, :, :m], self._v_alpha[:, :, :m],
                      self._k_sign[:, :, :t], self._gamma[:, :, :t]):
                total += a.nbytes
            if self._k_mag is not None:
                total += self._k_mag[:, :, :t].nbytes
        return total

    @property
    def state(self):
        return (
            self.cfg, self.visit_idx, self.layer_idx, self.offset,
            self._evicted_chunks, self._cap_chunks,
            self._sink_k, self._sink_v,
            self._ring_k, self._ring_v, self._ring_head, self._ring_len,
            self._k_q3, self._k_lo, self._k_alpha,
            self._v_q3, self._v_lo, self._v_alpha,
            self._k_sign, self._k_mag, self._gamma,
            self._root_s1, self._root_s2,
        )

    @state.setter
    def state(self, v) -> None:
        (
            self.cfg, self.visit_idx, self.layer_idx, self.offset,
            self._evicted_chunks, self._cap_chunks,
            self._sink_k, self._sink_v,
            self._ring_k, self._ring_v, self._ring_head, self._ring_len,
            self._k_q3, self._k_lo, self._k_alpha,
            self._v_q3, self._v_lo, self._v_alpha,
            self._k_sign, self._k_mag, self._gamma,
            self._root_s1, self._root_s2,
        ) = v
        self.eps = rademacher_signs(self.layer_idx, _SKETCH_DIM, visit_idx=self.visit_idx)
        self.inv_freqs = rope_inv_freqs(self.cfg.rope_dims, self.cfg.rope_theta)
        self.rot_mask = (
            low_drift_mask(self.inv_freqs, self.cfg.rope_dims, _SKETCH_DIM, interleaved=self.cfg.rope_interleaved)
            if self.inv_freqs is not None
            else None
        )

    @classmethod
    def from_state(cls, state) -> "QjlFenwickKVCache":
        obj = cls(state[0], state[1], state[2])
        obj.state = state
        return obj

    def clone(self) -> "QjlFenwickKVCache":
        out = QjlFenwickKVCache(self.cfg, self.visit_idx, self.layer_idx)
        out.state = self.state
        return out

    @classmethod
    def merge(cls, caches: List["QjlFenwickKVCache"]) -> "BatchQjlFenwickCache":
        return BatchQjlFenwickCache([c.clone() for c in caches])


class BatchQjlFenwickCache(_BaseCache):
    """Per-row delegation wrapper enabling ``QjlFenwickKVCache`` inside ``HybridBatchEngine``."""

    _is_dyadic = True
    _is_qjl = True

    def __init__(self, rows: List[QjlFenwickKVCache]) -> None:
        self.rows: List[QjlFenwickKVCache] = list(rows)
        self.left_padding = mx.zeros((len(self.rows),), dtype=mx.int32)
        self.offset = mx.array([r.offset for r in self.rows], dtype=mx.int32)

    def _sync_offset(self) -> None:
        self.offset = mx.array([r.offset for r in self.rows], dtype=mx.int32)

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        for i, r in enumerate(self.rows):
            r.update_and_fetch(keys[i : i + 1], values[i : i + 1])
        self._sync_offset()
        return self

    def attend(
        self,
        qo: mx.array,
        bias: Optional[mx.array],
        sinks: Optional[mx.array],
        *,
        scale: float,
        seq: bool = False,
        gate: Optional[mx.array] = None,
    ) -> mx.array:
        if seq:
            return self.rows[0].attend(qo, bias, sinks, scale=scale, seq=True, gate=gate)
        outs = []
        for i, r in enumerate(self.rows):
            bi = bias[i : i + 1] if bias is not None else None
            sk = sinks[i : i + 1] if sinks is not None else None
            gt = gate[i : i + 1] if gate is not None else None
            outs.append(r.attend(qo[i : i + 1], bi, sk, scale=scale, seq=False, gate=gt))
        return mx.concatenate(outs, axis=0)

    def update_and_attend(self, q, k, v, bias, sinks, *, scale: float) -> mx.array:
        outs = []
        for i, r in enumerate(self.rows):
            bi = bias[i : i + 1] if bias is not None else None
            sk = sinks[i : i + 1] if sinks is not None else None
            outs.append(r.update_and_attend(q[i : i + 1], k[i : i + 1], v[i : i + 1], bi, sk, scale=scale))
        self._sync_offset()
        return mx.concatenate(outs, axis=0)

    def is_trimmable(self) -> bool:
        return all(r.is_trimmable() for r in self.rows)

    def trim(self, n: int) -> int:
        for r in self.rows:
            r.trim(n)
        self._sync_offset()
        return int(n)

    def filter(self, batch_indices) -> None:
        idxs = batch_indices.tolist() if hasattr(batch_indices, "tolist") else list(batch_indices)
        self.rows = [self.rows[i] for i in idxs]
        self.left_padding = mx.zeros((len(self.rows),), dtype=mx.int32)
        self._sync_offset()

    def extend(self, other: "BatchQjlFenwickCache") -> None:
        self.rows.extend(r.clone() for r in other.rows)
        self.left_padding = mx.zeros((len(self.rows),), dtype=mx.int32)
        self._sync_offset()

    def extract(self, idx: int) -> QjlFenwickKVCache:
        return self.rows[idx].clone()

    def size(self) -> int:
        return max((r.offset for r in self.rows), default=0)

    def empty(self) -> bool:
        return all(r.empty() for r in self.rows)

    @property
    def nbytes(self) -> int:
        return sum(r.nbytes for r in self.rows)


_mlx_cache.QjlFenwickKVCache = QjlFenwickKVCache
_mlx_cache.BatchQjlFenwickCache = BatchQjlFenwickCache


class QjlFenwickMLACache:
    """Absorbed-MLA QJL-Fenwick cache: shared KIVI-3 ``c_hat^KV`` (d_c) & ``k_hat^(R,0)`` (d_R)."""

    def __init__(
        self,
        d_c: int,
        d_r: int,
        d_nope: int,
        *,
        mscale: float = 1.0,
        config: Optional[QjlFenwickConfig] = None,
        layer_idx: int = 0,
    ) -> None:
        self.d_c = int(d_c)
        self.d_r = int(d_r)
        self.d_nope = int(d_nope)
        self.tau = float(mscale) / math.sqrt(float(d_nope + d_r))
        self.cfg = config or QjlFenwickConfig(rope_dims=d_r)
        self.layer_idx = int(layer_idx)
        self.inv_freqs = rope_inv_freqs(d_r, self.cfg.rope_theta)
        self.eps = rademacher_signs(layer_idx, _SKETCH_DIM)
        self.offset = 0
        self._evicted_chunks = 0
        self._sink_c: Optional[mx.array] = None
        self._sink_kr: Optional[mx.array] = None
        self._tail_c: Optional[mx.array] = None
        self._tail_kr: Optional[mx.array] = None
        self._c_q3: List[mx.array] = []
        self._c_lo: List[mx.array] = []
        self._c_alpha: List[mx.array] = []
        self._kr_q3: List[mx.array] = []
        self._kr_lo: List[mx.array] = []
        self._kr_alpha: List[mx.array] = []

    def append(self, c_kv: mx.array, k_r_0: mx.array) -> None:
        l_in = int(c_kv.shape[2])
        if l_in == 0:
            return
        s_tok = self.cfg.sink_tokens
        if self.offset < s_tok:
            take = min(s_tok - self.offset, l_in)
            sc, skr = c_kv[:, :, :take, :], k_r_0[:, :, :take, :]
            self._sink_c = sc if self._sink_c is None else mx.concatenate([self._sink_c, sc], axis=2)
            self._sink_kr = skr if self._sink_kr is None else mx.concatenate([self._sink_kr, skr], axis=2)
            rc, rkr = c_kv[:, :, take:, :], k_r_0[:, :, take:, :]
        else:
            rc, rkr = c_kv, k_r_0
        if rc.shape[2] > 0:
            self._tail_c = rc if self._tail_c is None else mx.concatenate([self._tail_c, rc], axis=2)
            self._tail_kr = rkr if self._tail_kr is None else mx.concatenate([self._tail_kr, rkr], axis=2)
        self.offset += l_in
        target_m = qjl_chunk_count(self.offset, s_tok, self.cfg.chunk_size, self.cfg.window_chunks)
        c_sz = self.cfg.chunk_size
        while self._evicted_chunks < target_m and self._tail_c is not None and self._tail_c.shape[2] >= c_sz:
            cb, krb = self._tail_c[:, :, :c_sz, :], self._tail_kr[:, :, :c_sz, :]
            self._tail_c = self._tail_c[:, :, c_sz:, :] if self._tail_c.shape[2] > c_sz else None
            self._tail_kr = self._tail_kr[:, :, c_sz:, :] if self._tail_kr.shape[2] > c_sz else None
            cq, cl, ca, _ = kivi3_quantize_keys_per_channel(cb)
            krq, krl, kra, _ = kivi3_quantize_keys_per_channel(krb)
            self._c_q3.append(cq)
            self._c_lo.append(cl)
            self._c_alpha.append(ca)
            self._kr_q3.append(krq)
            self._kr_lo.append(krl)
            self._kr_alpha.append(kra)
            self._evicted_chunks += 1

    def dequant_chunk(self, ci: int) -> Tuple[mx.array, mx.array]:
        """Dequantize shared ``c_hat^KV`` and post-RoPE ``K_j^R = R_j k_hat_j^(R,0)`` for chunk ``ci``."""
        c_hat = kivi3_dequantize_group(self._c_q3[ci], self._c_lo[ci][..., None], self._c_alpha[ci][..., None], 64).transpose(0, 1, 3, 2)
        kr_0 = kivi3_dequantize_group(self._kr_q3[ci], self._kr_lo[ci][..., None], self._kr_alpha[ci][..., None], 64).transpose(0, 1, 3, 2)
        if self.inv_freqs is not None:
            start = self.cfg.sink_tokens + ci * self.cfg.chunk_size
            pos = mx.arange(start, start + self.cfg.chunk_size, dtype=mx.float32)
            kr_hat = apply_rope(kr_0, pos, self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
        else:
            kr_hat = kr_0
        return c_hat, kr_hat
