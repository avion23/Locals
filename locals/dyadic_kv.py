"""Dyadic-compensated sparse RoPE (GQA) & Absorbed-MLA KV-cache attention (v2).

Implements Steps 1-8 of the verified v2 specification:
- Step 1: exact partition H_t U C_t with conservation invariant |H_t| + b_t * B == t + 1.
- Step 2: orthogonal H_32 Walsh-Hadamard gauge (offline conjugation helpers for commuting spaces,
  plus online self-inverse fwht32 for models like Inkling-2-Mini where v_sconv / sigmoid(gate) /
  quantized projections block offline folding), pre-RoPE key frame, and affine Q_4 / Q_8 quantization.
- Step 3: C^1 relative-lag compression psi(Delta) and continuous Dirichlet damping (alpha_m, beta_m).
- Step 4: SO(2)-invariant per-coordinate variance and scale-equivariant sub-Gaussian UCB block router.
- Step 5: exact integer-position / FP32-moment dyadic carry-stack and zero-DRAM subtraction M_t (-) B_t.
- Step 6: smooth Pade-saturated 2nd-order cumulant compensation Delta_(b,g).
- Step 7: FP32 single-pass online LSE attention (reference + fused Metal FlashDecoding kernel).
- Step 8A: per-visit DyadicKVCache / BatchDyadicKVCache + KL gain calibration for looped GQA models.
- Step 8B: DyadicMLACache reference for absorbed MLA (H_kv = 1, shared c_j^KV latent + k_j^(R,0)).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.models import cache as _mlx_cache
from mlx_lm.models.cache import _BaseCache

_EPS_SCALE = 1e-8
_TWO_PI = 2.0 * math.pi


def _is_power_of_two(n: int) -> bool:
    return n >= 2 and (n & (n - 1)) == 0


@dataclass(frozen=True)
class DyadicConfig:
    """Configuration for Dyadic-Compensated Sparse RoPE / Absorbed-MLA KV cache."""

    sink_tokens: int = 16
    block_size: int = 64
    window_blocks: int = 16
    top_k_blocks: int = 16
    bits: int = 4
    group_size: int = 32
    l_ctx: int = 147456
    l_knee: Optional[int] = None
    l_cap: Optional[float] = None
    gamma: Optional[float] = None
    gain: float = 1.0
    delta_max: float = 3.0
    hadamard_v: bool = False
    rope_dims: int = 0
    rope_theta: float = 0.0
    rope_interleaved: bool = False

    def __post_init__(self) -> None:
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0 (got {self.sink_tokens})")
        if not _is_power_of_two(self.block_size):
            raise ValueError(f"block_size must be a power of two >= 2 (got {self.block_size})")
        if self.window_blocks < 1:
            raise ValueError(f"window_blocks must be >= 1 (got {self.window_blocks})")
        if self.top_k_blocks < 0:
            raise ValueError(f"top_k_blocks must be >= 0 (got {self.top_k_blocks})")
        if self.bits not in (4, 8):
            raise ValueError(f"bits must be 4 or 8 (got {self.bits})")
        if self.group_size not in (16, 32):
            raise ValueError(f"group_size must be 16 or 32 (got {self.group_size})")
        if self.l_ctx < 2:
            raise ValueError(f"l_ctx must be >= 2 (got {self.l_ctx})")
        if self.rope_dims < 0 or self.rope_dims % 2 != 0:
            raise ValueError(f"rope_dims must be non-negative and even (got {self.rope_dims})")
        if self.gain < 0.0:
            raise ValueError(f"gain must be >= 0 (got {self.gain})")
        if self.delta_max <= 0.0:
            raise ValueError(f"delta_max must be > 0 (got {self.delta_max})")
        knee = max(self.window_blocks * self.block_size, int(0.75 * self.l_ctx)) if self.l_knee is None else self.l_knee
        cap = float(self.l_ctx - 1) if self.l_cap is None else float(self.l_cap)
        if not (cap > float(knee)):
            raise ValueError(f"l_cap ({cap}) must be strictly greater than l_knee ({knee})")
        gam = math.sqrt(2.0 * math.log(float(self.block_size))) if self.gamma is None else float(self.gamma)
        object.__setattr__(self, "l_knee", int(knee))
        object.__setattr__(self, "l_cap", float(cap))
        object.__setattr__(self, "gamma", float(gam))

    @classmethod
    def from_env(cls, *, l_ctx: int = 147456, window_blocks: int = 16, hadamard_v: bool = True) -> "DyadicConfig":
        """Build a config from LOCALS_DYADIC_* environment variables."""
        env = os.environ
        return cls(
            sink_tokens=int(env.get("LOCALS_DYADIC_SINK", "16")),
            block_size=int(env.get("LOCALS_DYADIC_BLOCK", "64")),
            window_blocks=int(env.get("LOCALS_DYADIC_WINDOW_BLOCKS", str(window_blocks))),
            top_k_blocks=int(env.get("LOCALS_DYADIC_TOPK", "16")),
            bits=int(env.get("LOCALS_DYADIC_BITS", "4")),
            group_size=int(env.get("LOCALS_DYADIC_GROUP", "32")),
            l_ctx=int(l_ctx),
            gain=float(env.get("LOCALS_DYADIC_GAIN", "1.0")),
            delta_max=float(env.get("LOCALS_DYADIC_DELTA_MAX", "3.0")),
            hadamard_v=env.get("LOCALS_DYADIC_HADAMARD", "1" if hadamard_v else "0") != "0",
        )


# ── Step 1: exact partition ──────────────────────────────────────────────────────────────


def partition_step(t: int, sink_tokens: int, block_size: int, window_blocks: int) -> Tuple[int, int, int]:
    """Return ``(N_t, b_t, s_t)`` for decode step ``t >= 0``.

    Invariant: ``|H_t| + b_t * B == t + 1`` where ``H_t = [0, S) U [s_t, t]``.
    """
    if t < 0:
        raise ValueError(f"t must be >= 0 (got {t})")
    if t < sink_tokens:
        return 0, 0, sink_tokens
    n_t = (t - sink_tokens) // block_size + 1
    b_t = max(0, n_t - window_blocks)
    s_t = sink_tokens + b_t * block_size
    return n_t, b_t, s_t


# ── Step 2: Hadamard gauge, RoPE, and affine Q_nu quantization ───────────────────────────

_H32_CACHE: Optional[mx.array] = None


def hadamard32_matrix(dtype=mx.float32) -> mx.array:
    """Normalized orthogonal 32x32 Walsh-Hadamard matrix (H^T H = I, H = H^T)."""
    global _H32_CACHE
    if _H32_CACHE is None:
        h = mx.array([[1.0]], dtype=mx.float32)
        for _ in range(5):
            top = mx.concatenate([h, h], axis=1)
            bot = mx.concatenate([h, -h], axis=1)
            h = mx.concatenate([top, bot], axis=0)
        _H32_CACHE = h * (1.0 / math.sqrt(32.0))
        mx.eval(_H32_CACHE)
    return _H32_CACHE if dtype == mx.float32 else _H32_CACHE.astype(dtype)


def fwht32(x: mx.array) -> mx.array:
    """Orthogonal block-diagonal H_32 transform along the last dimension (self-inverse)."""
    d = x.shape[-1]
    if d % 32 != 0:
        raise ValueError(f"fwht32 requires last dim divisible by 32 (got {d})")
    h32 = hadamard32_matrix(mx.float32)
    y = x.astype(mx.float32).reshape(*x.shape[:-1], d // 32, 32)
    out = y @ h32
    return out.reshape(x.shape).astype(x.dtype)


def conjugate_gqa_vo_hadamard(w_v: mx.array, w_o: mx.array, head_dim: int) -> Tuple[mx.array, mx.array]:
    """Offline zero-FLOP Hadamard gauge for RoPE-free commuting GQA weights.

    ``w_v``: (..., H_kv * d_v, d_model); ``w_o``: (d_model, H_q * d_v).
    Computes W_(V,h) <- H W_(V,h) and W_(O,g) <- W_(O,g) H^T with H = I_(d_v/32) (x) H_32.
    """
    if head_dim % 32 != 0:
        raise ValueError(f"head_dim must be divisible by 32 (got {head_dim})")
    h32 = hadamard32_matrix(mx.float32)
    n_blocks = head_dim // 32
    v_out, v_in = w_v.shape
    if v_out % head_dim != 0:
        raise ValueError(f"w_v out dim ({v_out}) must be divisible by head_dim ({head_dim})")
    o_out, o_in = w_o.shape
    if o_in % head_dim != 0:
        raise ValueError(f"w_o in dim ({o_in}) must be divisible by head_dim ({head_dim})")
    wv_f = w_v.astype(mx.float32).reshape(v_out // head_dim, n_blocks, 32, v_in)
    wv_h = mx.einsum("ij,hnjk->hnik", h32, wv_f).reshape(w_v.shape).astype(w_v.dtype)
    wo_f = w_o.astype(mx.float32).reshape(o_out, o_in // head_dim, n_blocks, 32)
    wo_h = (wo_f @ h32.T).reshape(w_o.shape).astype(w_o.dtype)
    return wv_h, wo_h


def conjugate_mla_hadamard(w_uk: mx.array, w_uv: mx.array) -> Tuple[mx.array, mx.array]:
    """Offline zero-FLOP Hadamard gauge for absorbed MLA weights.

    ``w_uk``: (d_c, d_nope) or (H_q, d_c, d_nope); ``w_uv``: (d_v, d_c) or (H_q, d_v, d_c).
    Computes W_UK <- H W_UK and W_UV <- W_UV H^T with H = I_(d_c/32) (x) H_32.
    """
    d_c = w_uk.shape[-2]
    if d_c % 32 != 0 or w_uv.shape[-1] != d_c:
        raise ValueError(f"incompatible MLA latent dims: w_uk={w_uk.shape}, w_uv={w_uv.shape}")
    h32 = hadamard32_matrix(mx.float32)
    n_blocks = d_c // 32
    uk_f = w_uk.astype(mx.float32).reshape(*w_uk.shape[:-2], n_blocks, 32, w_uk.shape[-1])
    uk_h = mx.einsum("ij,...njk->...nik", h32, uk_f).reshape(w_uk.shape).astype(w_uk.dtype)
    uv_f = w_uv.astype(mx.float32).reshape(*w_uv.shape[:-1], n_blocks, 32)
    uv_h = (uv_f @ h32.T).reshape(w_uv.shape).astype(w_uv.dtype)
    return uk_h, uv_h


def rope_inv_freqs(rope_dims: int, theta: float) -> Optional[mx.array]:
    """Standard RoPE inverse frequencies theta_m = theta^(-2m / d) for m in [0, d/2)."""
    if rope_dims <= 0 or theta <= 0.0:
        return None
    half = rope_dims // 2
    idx = mx.arange(half, dtype=mx.float32)
    return theta ** (-2.0 * idx / float(rope_dims))


def apply_rope(
    x: mx.array,
    positions: mx.array | float | int,
    inv_freqs: Optional[mx.array],
    *,
    inverse: bool = False,
    interleaved: bool = False,
    rope_offset: int = 0,
) -> mx.array:
    """Apply 2D block-diagonal RoPE R(pos) (or R(-pos) when inverse=True) on ``rope_dims`` channels."""
    if inv_freqs is None:
        return x
    d_r = int(inv_freqs.shape[0]) * 2
    d_total = x.shape[-1]
    if rope_offset < 0 or rope_offset + d_r > d_total:
        raise ValueError(f"rope slice [{rope_offset}:{rope_offset + d_r}] out of bounds for dim {d_total}")
    xf = x.astype(mx.float32)
    pos = positions if isinstance(positions, mx.array) else mx.array(float(positions), dtype=mx.float32)
    pos = pos.astype(mx.float32)
    ang = (-pos if inverse else pos)[..., None] * inv_freqs
    cos_a = mx.cos(ang)
    sin_a = mx.sin(ang)

    tail = xf[..., rope_offset : rope_offset + d_r]
    if interleaved:
        x0 = tail[..., 0::2]
        x1 = tail[..., 1::2]
        y0 = x0 * cos_a - x1 * sin_a
        y1 = x0 * sin_a + x1 * cos_a
        rot = mx.stack([y0, y1], axis=-1).reshape(tail.shape)
    else:
        half = d_r // 2
        x0 = tail[..., :half]
        x1 = tail[..., half:]
        y0 = x0 * cos_a - x1 * sin_a
        y1 = x0 * sin_a + x1 * cos_a
        rot = mx.concatenate([y0, y1], axis=-1)

    if rope_offset == 0 and d_r == d_total:
        return rot.astype(x.dtype)
    parts = []
    if rope_offset > 0:
        parts.append(xf[..., :rope_offset])
    parts.append(rot)
    if rope_offset + d_r < d_total:
        parts.append(xf[..., rope_offset + d_r :])
    return mx.concatenate(parts, axis=-1).astype(x.dtype)


def quantize_affine(x: mx.array, bits: int = 4, group_size: int = 32) -> Tuple[mx.array, mx.array, mx.array]:
    """Groupwise affine quantization matching Step 2b: delta_x = max(x_max - x_min, 1e-8) / (2^nu - 1)."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8 (got {bits})")
    d = x.shape[-1]
    if d % group_size != 0:
        raise ValueError(f"last dim {d} not divisible by group_size {group_size}")
    qmax = float((1 << bits) - 1)
    xf = x.astype(mx.float32).reshape(*x.shape[:-1], d // group_size, group_size)
    xmin = mx.min(xf, axis=-1, keepdims=True)
    xmax = mx.max(xf, axis=-1, keepdims=True)
    scale = mx.maximum(xmax - xmin, _EPS_SCALE) / qmax
    q = mx.clip(mx.round((xf - xmin) / scale), 0.0, qmax).astype(mx.uint8)
    return q.reshape(x.shape), scale.squeeze(-1).astype(mx.float16), xmin.squeeze(-1).astype(mx.float16)


def dequantize_affine(
    q: mx.array,
    scales: mx.array,
    xmins: mx.array,
    group_size: int = 32,
    dtype=mx.float32,
) -> mx.array:
    """Inverse of ``quantize_affine``."""
    d = q.shape[-1]
    qf = q.astype(mx.float32).reshape(*q.shape[:-1], d // group_size, group_size)
    sc = scales.astype(mx.float32)[..., None]
    mn = xmins.astype(mx.float32)[..., None]
    return (qf * sc + mn).reshape(q.shape).astype(dtype)


def pack_u4(q: mx.array) -> mx.array:
    """Pack uint8 values in [0, 15] two per byte (low nibble first)."""
    d = q.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"pack_u4 requires even last dim (got {d})")
    lo = q[..., 0::2] & 0x0F
    hi = (q[..., 1::2] & 0x0F) << 4
    return (lo | hi).astype(mx.uint8)


def unpack_u4(packed: mx.array) -> mx.array:
    """Unpack two uint4 nibbles per byte (low nibble first) to uint8."""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    return mx.stack([lo, hi], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).astype(mx.uint8)


def quant_dequant_affine(x: mx.array, bits: int = 4, group_size: int = 32) -> mx.array:
    """Quantize and immediately dequantize (returns effective stored vector x_hat)."""
    q, sc, mn = quantize_affine(x, bits=bits, group_size=group_size)
    return dequantize_affine(q, sc, mn, group_size=group_size, dtype=x.dtype)


# ── Step 3: C^1 lag compression psi(Delta) & Dirichlet damping ───────────────────────────


def psi_lag(delta: mx.array | float, l_knee: float, l_cap: float) -> mx.array:
    """C^1 smooth relative-lag compression psi(Delta) bounded strictly below l_cap + eps."""
    span = float(l_cap) - float(l_knee)
    if span <= 0.0:
        raise ValueError(f"l_cap ({l_cap}) must exceed l_knee ({l_knee})")
    d = delta if isinstance(delta, mx.array) else mx.array(float(delta), dtype=mx.float32)
    d = d.astype(mx.float32)
    excess = mx.maximum(d - float(l_knee), 0.0)
    compressed = float(l_knee) + span * mx.tanh(excess / span)
    return mx.where(d <= float(l_knee), d, compressed)


def phase_width(t: float, a: mx.array | float, z: mx.array | float, l_knee: float, l_cap: float) -> mx.array:
    """Compressed RoPE phase width w_tilde_t(a, z) = max(1, psi(t - a) - psi(t - z) + 1)."""
    a_arr = a if isinstance(a, mx.array) else mx.array(float(a), dtype=mx.float32)
    z_arr = z if isinstance(z, mx.array) else mx.array(float(z), dtype=mx.float32)
    w = psi_lag(float(t) - a_arr, l_knee, l_cap) - psi_lag(float(t) - z_arr, l_knee, l_cap) + 1.0
    return mx.maximum(w, 1.0)


def dirichlet_damping(w: mx.array | float, inv_freqs: Optional[mx.array]) -> Tuple[Optional[mx.array], Optional[mx.array]]:
    """Continuous Dirichlet expectations (alpha_m(w), beta_m(w)) meeting at (0, 0) at w * theta_m = 2*pi."""
    if inv_freqs is None:
        return None, None
    th = inv_freqs.astype(mx.float32)
    wa = (w if isinstance(w, mx.array) else mx.array(float(w), dtype=mx.float32)).astype(mx.float32)[..., None]
    wt = wa * th
    safe_sin_half = mx.where(th == 0.0, 1.0, mx.sin(0.5 * th))
    safe_sin_full = mx.where(mx.abs(mx.sin(th)) < 1e-12, 1.0, mx.sin(th))
    raw_alpha = mx.sin(0.5 * wt) / mx.maximum(wa * safe_sin_half, 1e-30)
    raw_beta = mx.sin(wt) / mx.maximum(wa * safe_sin_full, 1e-30)
    # Near theta -> 0, use continuous limit 1 - ((w^2 - 1)/24) theta^2.
    alpha_small = 1.0 - (wa * wa - 1.0) * (th * th) / 24.0
    beta_small = 1.0 - (wa * wa - 1.0) * (th * th) / 6.0
    use_small = (th < 1e-4)
    alpha_mid = mx.where(use_small, alpha_small, raw_alpha)
    beta_mid = mx.where(use_small, beta_small, raw_beta)
    one = (wa <= 1.0) | (th == 0.0)
    zero = wt >= _TWO_PI
    alpha = mx.where(one, 1.0, mx.where(zero, 0.0, alpha_mid))
    beta = mx.where(one, 1.0, mx.where(zero, 0.0, beta_mid))
    return alpha, beta


def apply_dirichlet_d(k_bar: mx.array, alpha: Optional[mx.array], *, rope_offset: int = 0, interleaved: bool = False) -> mx.array:
    """Apply diagonal damping D(w) to ``k_bar`` on RoPE coordinates (no-op on NoPE dims)."""
    if alpha is None:
        return k_bar
    d_r = int(alpha.shape[-1]) * 2
    kf = k_bar.astype(mx.float32)
    if interleaved:
        a_full = mx.repeat(alpha, 2, axis=-1)
    else:
        a_full = mx.concatenate([alpha, alpha], axis=-1)
    tail = kf[..., rope_offset : rope_offset + d_r] * a_full
    if rope_offset == 0 and d_r == kf.shape[-1]:
        return tail.astype(k_bar.dtype)
    parts = []
    if rope_offset > 0:
        parts.append(kf[..., :rope_offset])
    parts.append(tail)
    if rope_offset + d_r < kf.shape[-1]:
        parts.append(kf[..., rope_offset + d_r :])
    return mx.concatenate(parts, axis=-1).astype(k_bar.dtype)


# ── Step 4: SO(2)-invariant variance & UCB router ────────────────────────────────────────


def so2_variance(
    k_bar: mx.array,
    d2: mx.array,
    alpha: Optional[mx.array] = None,
    beta: Optional[mx.array] = None,
    *,
    rope_offset: int = 0,
    interleaved: bool = False,
) -> mx.array:
    """SO(2)-invariant per-coordinate variance Var_vec(k_bar, d_2, w) >= 0."""
    kf = k_bar.astype(mx.float32)
    df = d2.astype(mx.float32)
    if alpha is None or beta is None:
        return mx.maximum(df - kf * kf, 0.0)
    d_r = int(alpha.shape[-1]) * 2
    k_r = kf[..., rope_offset : rope_offset + d_r]
    d_r2 = df[..., rope_offset : rope_offset + d_r]
    if interleaved:
        d_a, d_b = d_r2[..., 0::2], d_r2[..., 1::2]
        k_a, k_b = k_r[..., 0::2], k_r[..., 1::2]
        e_m = 0.5 * (d_a + d_b)
        s_a = mx.maximum((1.0 - beta) * e_m + beta * d_a - (alpha * alpha) * (k_a * k_a), 0.0)
        s_b = mx.maximum((1.0 - beta) * e_m + beta * d_b - (alpha * alpha) * (k_b * k_b), 0.0)
        var_r = mx.stack([s_a, s_b], axis=-1).reshape(k_r.shape)
    else:
        half = d_r // 2
        d_a, d_b = d_r2[..., :half], d_r2[..., half:]
        k_a, k_b = k_r[..., :half], k_r[..., half:]
        e_m = 0.5 * (d_a + d_b)
        s_a = mx.maximum((1.0 - beta) * e_m + beta * d_a - (alpha * alpha) * (k_a * k_a), 0.0)
        s_b = mx.maximum((1.0 - beta) * e_m + beta * d_b - (alpha * alpha) * (k_b * k_b), 0.0)
        var_r = mx.concatenate([s_a, s_b], axis=-1)

    if rope_offset == 0 and d_r == kf.shape[-1]:
        return var_r
    parts = []
    if rope_offset > 0:
        kn = kf[..., :rope_offset]
        dn = df[..., :rope_offset]
        parts.append(mx.maximum(dn - kn * kn, 0.0))
    parts.append(var_r)
    if rope_offset + d_r < kf.shape[-1]:
        kp = kf[..., rope_offset + d_r :]
        dp = df[..., rope_offset + d_r :]
        parts.append(mx.maximum(dp - kp * kp, 0.0))
    return mx.concatenate(parts, axis=-1)


def score_blocks_ucb(
    q0: mx.array,
    k_bar_blocks: mx.array,
    d2_blocks: mx.array,
    block_starts: mx.array,
    block_ends: mx.array,
    t: int,
    tau: float,
    cfg: DyadicConfig,
    inv_freqs: Optional[mx.array] = None,
    *,
    rope_offset: int = 0,
) -> Tuple[mx.array, mx.array]:
    """Scale-equivariant sub-Gaussian UCB block router.

    Args:
        q0: unrotated queries ``(B, H_q, D)``.
        k_bar_blocks: block mean keys ``(B, H_kv, n_blocks, D)``.
        d2_blocks: block second moments ``(B, H_kv, n_blocks, D)``.
        block_starts / block_ends: ``(n_blocks,)`` inclusive start / inclusive end token indices.
    Returns:
        ``(top_idx, scores)`` with ``top_idx`` shape ``(B, H_kv, k_eff)`` int32,
        ``scores`` shape ``(B, H_kv, n_blocks)`` float32.
    """
    b_sz, h_q, d = q0.shape
    h_kv = k_bar_blocks.shape[1]
    n_blocks = k_bar_blocks.shape[2]
    g_rep = h_q // h_kv
    k_eff = min(cfg.top_k_blocks, n_blocks)
    if k_eff == 0 or n_blocks == 0:
        return mx.zeros((b_sz, h_kv, 0), dtype=mx.int32), mx.zeros((b_sz, h_kv, 0), dtype=mx.float32)

    q_grp = q0.astype(mx.float32).reshape(b_sz, h_kv, g_rep, d)
    kb = k_bar_blocks.astype(mx.float32)
    d2 = d2_blocks.astype(mx.float32)
    c_mid = 0.5 * (block_starts.astype(mx.float32) + block_ends.astype(mx.float32))
    delta = psi_lag(float(t) - c_mid, cfg.l_knee, cfg.l_cap)
    w = phase_width(float(t), block_starts, block_ends, cfg.l_knee, cfg.l_cap)

    if inv_freqs is not None:
        alpha, beta = dirichlet_damping(w, inv_freqs)
        k_eff_b = apply_dirichlet_d(kb, alpha[None, None, :, :], rope_offset=rope_offset, interleaved=cfg.rope_interleaved)
        sig2 = so2_variance(kb, d2, alpha[None, None, :, :], beta[None, None, :, :], rope_offset=rope_offset, interleaved=cfg.rope_interleaved)
        # Rotate queries per block lag: (B, H_kv, g_rep, n_blocks, D)
        q_rot = apply_rope(
            q_grp[:, :, :, None, :],
            delta[None, None, None, :],
            inv_freqs,
            inverse=False,
            interleaved=cfg.rope_interleaved,
            rope_offset=rope_offset,
        )
        z_bar = tau * mx.sum(q_rot * k_eff_b[:, :, None, :, :], axis=-1)
        var = (tau * tau) * mx.sum((q_rot * q_rot) * sig2[:, :, None, :, :], axis=-1)
    else:
        sig2 = mx.maximum(d2 - kb * kb, 0.0)
        z_bar = tau * mx.einsum("bhgd,bhcd->bhgc", q_grp, kb)
        var = (tau * tau) * mx.einsum("bhgd,bhcd->bhgc", q_grp * q_grp, sig2)

    ucb = z_bar + float(cfg.gamma) * mx.sqrt(mx.maximum(var, 0.0))
    scores = mx.max(ucb, axis=2)  # (B, H_kv, n_blocks)
    if k_eff == n_blocks:
        idx = mx.broadcast_to(mx.arange(n_blocks, dtype=mx.int32)[None, None, :], (b_sz, h_kv, n_blocks))
        return idx, scores
    top = mx.argpartition(-scores, kth=k_eff - 1, axis=-1)[..., :k_eff].astype(mx.int32)
    return top, scores


# ── Step 5: Exact integer-position / FP32-moment dyadic carry-tree ──────────────────────


@dataclass
class DyadicNode:
    """One dyadic tree node with exact Python-int counts/positions and Chan Welford FP32 moments."""

    level: int
    m: int
    s_p: int
    a: int
    z: int
    mean_k: mx.array  # (B, H_kv, D) float32
    s_v: mx.array  # (B, H_kv, D_v) float32
    m2_k: mx.array  # (B, H_kv, D) float32 (sum of squared deviations around mean_k)

    def clone(self) -> "DyadicNode":
        return DyadicNode(self.level, self.m, self.s_p, self.a, self.z, self.mean_k, self.s_v, self.m2_k)


@dataclass
class ResidualBucket:
    """Active residual bucket after subtracting selected blocks B_(t,h) from M_(t,h)."""

    m: mx.array  # (B, H_kv) float32
    p_bar: mx.array  # (B, H_kv) float32
    a: int
    z: int
    k_bar: mx.array  # (B, H_kv, D) float32
    v_bar: mx.array  # (B, H_kv, D_v) float32
    d2: mx.array  # (B, H_kv, D) float32
    var_k: Optional[mx.array] = None  # (B, H_kv, D) float32 cancellation-free variance from Chan M2


class DyadicCarryTree:
    """Binary-carry stack of evicted block moments using Chan's parallel Welford monoid."""

    def __init__(self) -> None:
        self.nodes: List[DyadicNode] = []

    def clone(self) -> "DyadicCarryTree":
        t = DyadicCarryTree()
        t.nodes = [n.clone() for n in self.nodes]
        return t

    @property
    def total_mass(self) -> int:
        return sum(n.m for n in self.nodes)

    @property
    def nbytes(self) -> int:
        return sum(n.mean_k.nbytes + n.s_v.nbytes + n.m2_k.nbytes for n in self.nodes)

    def push_block(self, k_hat_block: mx.array, v_hat_block: mx.array, a_c: int, z_c: int) -> None:
        """Push evicted block ``[a_c, z_c]`` (shape ``(B, H_kv, blk, D)``) and Chan carry-merge."""
        blk = int(k_hat_block.shape[2])
        if z_c - a_c + 1 != blk:
            raise ValueError(f"block range [{a_c}, {z_c}] does not match len {blk}")
        kf = k_hat_block.astype(mx.float32)
        vf = v_hat_block.astype(mx.float32)
        s_p = blk * (a_c + z_c) // 2
        mean_k = mx.mean(kf, axis=2)
        diff = kf - mean_k[:, :, None, :]
        m2_k = mx.sum(diff * diff, axis=2)
        node = DyadicNode(
            level=0,
            m=blk,
            s_p=s_p,
            a=a_c,
            z=z_c,
            mean_k=mean_k,
            s_v=mx.sum(vf, axis=2),
            m2_k=m2_k,
        )
        self.nodes.append(node)
        while len(self.nodes) >= 2 and self.nodes[-1].level == self.nodes[-2].level:
            r = self.nodes.pop()
            l = self.nodes.pop()
            m_tot = l.m + r.m
            inv_m = 1.0 / float(m_tot)
            delta = r.mean_k - l.mean_k
            mean_new = l.mean_k + delta * (float(r.m) * inv_m)
            m2_new = l.m2_k + r.m2_k + (delta * delta) * (float(l.m) * float(r.m) * inv_m)
            self.nodes.append(
                DyadicNode(
                    level=l.level + 1,
                    m=m_tot,
                    s_p=l.s_p + r.s_p,
                    a=min(l.a, r.a),
                    z=max(l.z, r.z),
                    mean_k=mean_new,
                    s_v=l.s_v + r.s_v,
                    m2_k=m2_new,
                )
            )

    def subtract_selected_blocks(
        self,
        selected_ids: mx.array,
        selected_k_hat: mx.array,
        selected_v_hat: mx.array,
        block_size: int,
        sink_tokens: int,
    ) -> List[ResidualBucket]:
        """Zero-DRAM Chan-Welford subtraction ``M_(t,h) (-) B_(t,h)``.

        Args:
            selected_ids: ``(B, H_kv, k_eff)`` int32 block indices in ``[0, b_t)``.
            selected_k_hat / selected_v_hat: ``(B, H_kv, k_eff, block_size, D)`` dequantized blocks.
        """
        if not self.nodes:
            return []
        b_sz, h_kv, k_eff = selected_ids.shape
        if k_eff == 0:
            out: List[ResidualBucket] = []
            for nd in self.nodes:
                inv = 1.0 / float(nd.m)
                var_k = mx.maximum(nd.m2_k * inv, 0.0)
                out.append(
                    ResidualBucket(
                        m=mx.full((b_sz, h_kv), float(nd.m), dtype=mx.float32),
                        p_bar=mx.full((b_sz, h_kv), float(nd.s_p) * inv, dtype=mx.float32),
                        a=nd.a,
                        z=nd.z,
                        k_bar=nd.mean_k,
                        v_bar=nd.s_v * inv,
                        d2=var_k + nd.mean_k * nd.mean_k,
                        var_k=var_k,
                    )
                )
            return out

        kf = selected_k_hat.astype(mx.float32)
        vf = selected_v_hat.astype(mx.float32)
        blk_mean = mx.mean(kf, axis=3)  # (B, H_kv, k_eff, D)
        blk_diff = kf - blk_mean[:, :, :, None, :]
        blk_m2 = mx.sum(blk_diff * blk_diff, axis=3)  # (B, H_kv, k_eff, D)
        blk_sv = mx.sum(vf, axis=3)  # (B, H_kv, k_eff, D_v)
        a_c = sink_tokens + selected_ids * block_size
        z_c = a_c + (block_size - 1)
        blk_sp = (block_size * (a_c + z_c) // 2).astype(mx.float32)
        f_blk = float(block_size)

        out = []
        for nd in self.nodes:
            in_node = ((a_c >= nd.a) & (z_c <= nd.z)).astype(mx.float32)  # (B, H_kv, k_eff)
            n_sub_blk = mx.sum(in_node, axis=-1)
            sub_cnt = n_sub_blk * f_blk
            m_rem = float(nd.m) - sub_cnt
            sub_sp = mx.sum(in_node * blk_sp, axis=-1)
            sub_sv = mx.sum(in_node[..., None] * blk_sv, axis=2)

            # Exact parallel Chan merge of the selected blocks inside node nd.
            has_sub = n_sub_blk > 0.0
            inv_n_sub = mx.where(has_sub, 1.0 / mx.maximum(n_sub_blk, 1.0), 0.0)
            mu_sub = mx.sum(in_node[..., None] * blk_mean, axis=2) * inv_n_sub[..., None]
            diff_sub = blk_mean - mu_sub[:, :, None, :]
            m2_sub = mx.sum(in_node[..., None] * (blk_m2 + f_blk * (diff_sub * diff_sub)), axis=2)

            # Exact Chan group subtraction from node nd.
            active = m_rem > 0.0
            safe_inv = mx.where(active, 1.0 / mx.maximum(m_rem, 1.0), 0.0)
            inv_d = safe_inv[..., None]
            delta = mu_sub - nd.mean_k
            scale_sub = (sub_cnt * safe_inv)[..., None]
            k_bar = mx.where(active[..., None], nd.mean_k - delta * scale_sub, 0.0)
            m2_rem = mx.where(
                active[..., None],
                mx.maximum(nd.m2_k - m2_sub - (delta * delta) * (float(nd.m) * scale_sub), 0.0),
                0.0,
            )
            var_k = m2_rem * inv_d
            out.append(
                ResidualBucket(
                    m=mx.maximum(m_rem, 0.0),
                    p_bar=(float(nd.s_p) - sub_sp) * safe_inv,
                    a=nd.a,
                    z=nd.z,
                    k_bar=k_bar,
                    v_bar=(nd.s_v - sub_sv) * inv_d,
                    d2=var_k + k_bar * k_bar,
                    var_k=var_k,
                )
            )
        return out


# ── Step 6: Pade-saturated 2nd-order cumulant ────────────────────────────────────────────


def pade_delta(v_bg: mx.array, gain: mx.array | float, delta_max: float) -> mx.array:
    """C^inf Pade-saturated 2nd-order cumulant boost: raw / (1 + raw / Delta_max)."""
    raw = 0.5 * gain * mx.maximum(v_bg.astype(mx.float32), 0.0)
    return raw / (1.0 + raw / float(delta_max))


def compute_bucket_logits_and_values(
    q0: mx.array,
    buckets: Sequence[ResidualBucket],
    t: int,
    tau: float,
    cfg: DyadicConfig,
    inv_freqs: Optional[mx.array] = None,
    *,
    rope_offset: int = 0,
    gain_override: Optional[mx.array | float] = None,
) -> Tuple[mx.array, mx.array]:
    """Compute Step 6 residual bucket logits ``(B, H_q, N_b)`` and values ``(B, H_kv, N_b, D_v)``."""
    b_sz, h_q, d = q0.shape
    if not buckets:
        return mx.zeros((b_sz, h_q, 0), dtype=mx.float32), mx.zeros((b_sz, 1, 0, d), dtype=mx.float32)
    h_kv = buckets[0].k_bar.shape[1]
    d_v = buckets[0].v_bar.shape[-1]
    g_rep = h_q // h_kv
    q_grp = q0.astype(mx.float32).reshape(b_sz, h_kv, g_rep, d)
    gain_val = float(cfg.gain) if gain_override is None else gain_override
    if isinstance(gain_val, mx.array):
        gain_grp = gain_val.astype(mx.float32).reshape(1, h_kv, g_rep)
    else:
        gain_grp = float(gain_val)

    logit_list: List[mx.array] = []
    val_list: List[mx.array] = []
    for bk in buckets:
        w = phase_width(float(t), bk.a, bk.z, cfg.l_knee, cfg.l_cap)
        delta = psi_lag(float(t) - bk.p_bar, cfg.l_knee, cfg.l_cap)  # (B, H_kv)
        if inv_freqs is not None:
            alpha, beta = dirichlet_damping(w, inv_freqs)
            k_eff = apply_dirichlet_d(bk.k_bar, alpha, rope_offset=rope_offset, interleaved=cfg.rope_interleaved)
            sig2 = so2_variance(bk.k_bar, bk.d2, alpha, beta, rope_offset=rope_offset, interleaved=cfg.rope_interleaved)
            q_rot = apply_rope(
                q_grp,
                delta[:, :, None],
                inv_freqs,
                inverse=False,
                interleaved=cfg.rope_interleaved,
                rope_offset=rope_offset,
            )
        else:
            k_eff = bk.k_bar
            sig2 = bk.var_k if bk.var_k is not None else mx.maximum(bk.d2 - bk.k_bar * bk.k_bar, 0.0)
            q_rot = q_grp
        dot = tau * mx.sum(q_rot * k_eff[:, :, None, :], axis=-1)  # (B, H_kv, g_rep)
        var = (tau * tau) * mx.sum((q_rot * q_rot) * sig2[:, :, None, :], axis=-1)
        dlt = pade_delta(var, gain_grp, cfg.delta_max)
        log_m = mx.where(bk.m > 0.0, mx.log(mx.maximum(bk.m, 1.0)), -mx.inf)
        logit = dot + dlt + log_m[:, :, None]
        logit_list.append(logit.reshape(b_sz, h_q))
        val_list.append(bk.v_bar)
    logits = mx.stack(logit_list, axis=-1)  # (B, H_q, N_b)
    vals = mx.stack(val_list, axis=2)  # (B, H_kv, N_b, D_v)
    return logits, vals


# ── Step 7: Fused single-pass Metal FlashDecoding kernel & exact reference ───────────────

_DYADIC_DECODE_SRC = """
    // One threadgroup per (query_head, batch_row). Streams hot keys/values, retrieved Q_nu
    // blocks, and precomputed Step-6 residual buckets through one FP32 online LSE accumulator.
    constexpr uint NSG = 4;
    constexpr uint VPT = (D + 31) / 32;
    const uint hq = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint h_kv = hq / G_REP;

    const int n_hot = meta[0];
    const int n_ret = meta[1];
    const int n_buck = meta[2];
    const int R_bias = meta[3];
    const float tau = prm[0];
    const float sink = sinks[size_t(b) * H_Q + hq];

    float qv[VPT], acc[VPT];
    for (uint i = 0; i < VPT; ++i) {
        const uint d = lane + i * 32;
        qv[i] = d < D ? float(q[((size_t(b) * H_Q + hq) * D) + d]) : 0.0f;
        acc[i] = 0.0f;
    }
    float mx_run = -INFINITY, l_run = 0.0f;

    // 1) Hot exact tokens (bias applied by distance if < R_bias).
    const size_t hot_base = (size_t(b) * H_KV + h_kv) * size_t(n_hot);
    for (int j = int(sg); j < n_hot; j += int(NSG)) {
        const size_t r = (hot_base + size_t(j)) * D;
        float dot = 0.0f;
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) dot += qv[i] * float(k_hot[r + d]);
        }
        float s = simd_sum(dot) * tau;
        if (R_bias > 0) {
            const int dist = hot_dist[j];
            if (dist >= 0 && dist < R_bias) s += float(bias[(size_t(b) * H_Q + hq) * size_t(R_bias) + size_t(dist)]);
        }
        const float nm = max(mx_run, s);
        const float corr = mx_run == -INFINITY ? 0.0f : metal::precise::exp(mx_run - nm);
        const float p = metal::precise::exp(s - nm);
        l_run = l_run * corr + p;
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * corr + p * float(v_hot[r + d]);
        }
        mx_run = nm;
    }

    // 2) Retrieved evicted tokens (unpacked from quantized store prior to dispatch or inline).
    const size_t ret_base = (size_t(b) * H_KV + h_kv) * size_t(n_ret);
    for (int j = int(sg); j < n_ret; j += int(NSG)) {
        const size_t r = (ret_base + size_t(j)) * D;
        float dot = 0.0f;
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) dot += qv[i] * float(k_ret[r + d]);
        }
        const float s = simd_sum(dot) * tau;
        const float nm = max(mx_run, s);
        const float corr = mx_run == -INFINITY ? 0.0f : metal::precise::exp(mx_run - nm);
        const float p = metal::precise::exp(s - nm);
        l_run = l_run * corr + p;
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * corr + p * float(v_ret[r + d]);
        }
        mx_run = nm;
    }

    // 3) Residual dyadic buckets (logits already include Delta_(b,g) + ln(m')).
    const size_t bl_base = (size_t(b) * H_Q + hq) * size_t(n_buck);
    const size_t bv_base = (size_t(b) * H_KV + h_kv) * size_t(n_buck);
    for (int j = int(sg); j < n_buck; j += int(NSG)) {
        const float s = b_logits[bl_base + size_t(j)];
        if (!metal::isfinite(s)) continue;
        const size_t r = (bv_base + size_t(j)) * D;
        const float nm = max(mx_run, s);
        const float corr = mx_run == -INFINITY ? 0.0f : metal::precise::exp(mx_run - nm);
        const float p = metal::precise::exp(s - nm);
        l_run = l_run * corr + p;
        for (uint i = 0; i < VPT; ++i) {
            const uint d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * corr + p * b_vals[r + d];
        }
        mx_run = nm;
    }

    threadgroup float t_m[NSG], t_l[NSG], t_o[NSG][D];
    if (lane == 0) { t_m[sg] = mx_run; t_l[sg] = l_run; }
    for (uint i = 0; i < VPT; ++i) {
        const uint d = lane + i * 32;
        if (d < D) t_o[sg][d] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;

    const bool has_sink = metal::isfinite(sink);
    float M = has_sink ? sink : -INFINITY;
    for (uint u = 0; u < NSG; ++u) if (t_l[u] > 0.0f && metal::isfinite(t_m[u])) M = max(M, t_m[u]);
    const bool m_fin = metal::isfinite(M);
    float Lsum = (has_sink && m_fin) ? metal::precise::exp(sink - M) : 0.0f;
    float O[VPT];
    for (uint i = 0; i < VPT; ++i) O[i] = 0.0f;
    for (uint u = 0; u < NSG; ++u) {
        const float w = (t_l[u] > 0.0f && m_fin && metal::isfinite(t_m[u])) ? metal::precise::exp(t_m[u] - M) : 0.0f;
        if (w > 0.0f) {
            Lsum += t_l[u] * w;
            for (uint i = 0; i < VPT; ++i) {
                const uint d = lane + i * 32;
                if (d < D) O[i] += t_o[u][d] * w;
            }
        }
    }
    const float inv_l = Lsum > 0.0f ? (1.0f / Lsum) : 0.0f;
    for (uint i = 0; i < VPT; ++i) {
        const uint d = lane + i * 32;
        if (d < D) out[(size_t(b) * H_Q + hq) * D + d] = O[i] * inv_l;
    }
"""

_DYADIC_KERNEL = None


def _get_dyadic_kernel():
    global _DYADIC_KERNEL
    if _DYADIC_KERNEL is None:
        _DYADIC_KERNEL = mx.fast.metal_kernel(
            name="locals_dyadic_flash_decode",
            source=_DYADIC_DECODE_SRC,
            input_names=["q", "k_hot", "v_hot", "k_ret", "v_ret", "b_logits", "b_vals", "hot_dist", "bias", "sinks", "meta", "prm"],
            output_names=["out"],
        )
    return _DYADIC_KERNEL


def flash_decode_metal(
    q: mx.array,
    k_hot: mx.array,
    v_hot: mx.array,
    k_ret: mx.array,
    v_ret: mx.array,
    b_logits: mx.array,
    b_vals: mx.array,
    hot_dist: Optional[mx.array],
    bias: Optional[mx.array],
    sinks: Optional[mx.array],
    scale: float,
) -> mx.array:
    """Single-step fused Metal FlashDecoding over hot + retrieved + residual dyadic buckets.

    Shapes: ``q`` (B, H_q, D), ``k_hot/v_hot`` (B, H_kv, n_hot, D),
    ``k_ret/v_ret`` (B, H_kv, n_ret, D), ``b_logits`` (B, H_q, n_buck), ``b_vals`` (B, H_kv, n_buck, D).
    """
    b_sz, h_q, d = q.shape
    h_kv = k_hot.shape[1]
    n_hot = k_hot.shape[2]
    n_ret = k_ret.shape[2]
    n_buck = b_logits.shape[2]
    g_rep = h_q // h_kv
    r_bias = 0 if (bias is None or hot_dist is None) else int(bias.shape[-1])
    dummy_f = mx.zeros((1,), dtype=mx.float32)
    dummy_i = mx.zeros((1,), dtype=mx.int32)
    hd_arr = mx.contiguous(hot_dist.astype(mx.int32)) if (r_bias > 0 and hot_dist is not None) else dummy_i
    bi_arr = mx.contiguous(bias.astype(mx.float32)) if (r_bias > 0 and bias is not None) else dummy_f
    sk_arr = mx.contiguous(sinks.astype(mx.float32)) if sinks is not None else mx.full((b_sz, h_q), -mx.inf, dtype=mx.float32)
    kr = mx.contiguous(k_ret.astype(mx.float32)) if n_ret > 0 else mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32)
    vr = mx.contiguous(v_ret.astype(mx.float32)) if n_ret > 0 else mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32)
    bl = mx.contiguous(b_logits.astype(mx.float32)) if n_buck > 0 else mx.zeros((b_sz, h_q, 0), dtype=mx.float32)
    bv = mx.contiguous(b_vals.astype(mx.float32)) if n_buck > 0 else mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32)
    meta = mx.array([n_hot, n_ret, n_buck, r_bias], dtype=mx.int32)
    prm = mx.array([float(scale)], dtype=mx.float32)
    kern = _get_dyadic_kernel()
    (out,) = kern(
        inputs=[
            mx.contiguous(q.astype(mx.float32)),
            mx.contiguous(k_hot.astype(mx.float32)),
            mx.contiguous(v_hot.astype(mx.float32)),
            kr,
            vr,
            bl,
            bv,
            hd_arr,
            bi_arr,
            sk_arr,
            meta,
            prm,
        ],
        template=[("H_Q", h_q), ("H_KV", h_kv), ("G_REP", g_rep), ("D", d)],
        grid=(h_q * 128, b_sz, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, h_q, d)],
        output_dtypes=[mx.float32],
    )
    return out


def attend_dyadic_reference(
    q: mx.array,
    k_hot: mx.array,
    v_hot: mx.array,
    k_ret: mx.array,
    v_ret: mx.array,
    b_logits: mx.array,
    b_vals: mx.array,
    hot_dist: Optional[mx.array],
    bias: Optional[mx.array],
    sinks: Optional[mx.array],
    scale: float,
    *,
    hadamard_v: bool = False,
) -> mx.array:
    """Exact FP32 online-equivalent reference attention over hot + retrieved + residual buckets."""
    b_sz, h_q, d = q.shape
    h_kv = k_hot.shape[1]
    d_v = v_hot.shape[-1]
    g_rep = h_q // h_kv
    q_grp = q.astype(mx.float32).reshape(b_sz, h_kv, g_rep, d)

    logit_parts: List[mx.array] = []
    val_parts: List[mx.array] = []
    if k_hot.shape[2] > 0:
        lk = scale * mx.einsum("bhgd,bhjd->bhgj", q_grp, k_hot.astype(mx.float32))
        if bias is not None and hot_dist is not None:
            r_b = int(bias.shape[-1])
            bf = bias.astype(mx.float32).reshape(b_sz, h_kv, g_rep, r_b)
            clipped = mx.clip(hot_dist.astype(mx.int32), 0, r_b - 1)
            by_d = mx.take(bf, clipped, axis=-1)
            mask = (hot_dist >= 0) & (hot_dist < r_b)
            lk = lk + mx.where(mask[None, None, None, :], by_d, 0.0)
        logit_parts.append(lk)
        val_parts.append(v_hot.astype(mx.float32))
    if k_ret.shape[2] > 0:
        lr = scale * mx.einsum("bhgd,bhjd->bhgj", q_grp, k_ret.astype(mx.float32))
        logit_parts.append(lr)
        val_parts.append(v_ret.astype(mx.float32))
    if b_logits.shape[2] > 0:
        logit_parts.append(b_logits.astype(mx.float32).reshape(b_sz, h_kv, g_rep, -1))
        val_parts.append(b_vals.astype(mx.float32))

    if not logit_parts:
        return mx.zeros((b_sz, h_q, d_v), dtype=q.dtype)
    all_logits = mx.concatenate(logit_parts, axis=-1)  # (B, H_kv, g_rep, N)
    all_vals = mx.concatenate(val_parts, axis=2)  # (B, H_kv, N, D_v)

    if sinks is not None:
        sk = sinks.astype(mx.float32).reshape(b_sz, h_kv, g_rep, 1)
        m = mx.maximum(mx.max(all_logits, axis=-1, keepdims=True), sk)
        p = mx.exp(all_logits - m)
        denom = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sk - m)
    else:
        m = mx.max(all_logits, axis=-1, keepdims=True)
        p = mx.exp(all_logits - m)
        denom = mx.sum(p, axis=-1, keepdims=True)
    out = mx.einsum("bhgj,bhjd->bhgd", p, all_vals) / mx.maximum(denom, 1e-30)
    out = out.reshape(b_sz, h_q, d_v)
    if hadamard_v:
        out = fwht32(out)
    return out.astype(q.dtype)


# ── Step 8A: Per-visit DyadicKVCache & BatchDyadicKVCache ────────────────────────────────


_SLAB_GROW_BLOCKS = 32


class DyadicKVCache(_BaseCache):
    """Single-stream dyadic-compensated sparse KV cache indexed per ``(visit_idx, kv_head)``.

    Evicted blocks live in contiguous pre-allocated slab arrays grown in multiples of 32 blocks so
    block gathering in ``attend_step`` runs 100% on GPU via ``mx.take_along_axis`` (zero ``.tolist()``
    syncs and zero Python loops over batch/head/top-k).
    """

    _is_dyadic = True

    def __init__(self, config: Optional[DyadicConfig] = None, visit_idx: int = 0) -> None:
        self.cfg: DyadicConfig = config or DyadicConfig()
        self.visit_idx: int = int(visit_idx)
        self.inv_freqs: Optional[mx.array] = rope_inv_freqs(self.cfg.rope_dims, self.cfg.rope_theta)
        self.offset: int = 0
        self.gain: Optional[mx.array] = None
        self._sink_k: Optional[mx.array] = None
        self._sink_v: Optional[mx.array] = None
        self._tail_k: Optional[mx.array] = None
        self._tail_v: Optional[mx.array] = None
        self._tree: DyadicCarryTree = DyadicCarryTree()
        self._evicted: int = 0
        self._slab_cap: int = 0
        self._k_q_slab: Optional[mx.array] = None
        self._k_s_slab: Optional[mx.array] = None
        self._k_m_slab: Optional[mx.array] = None
        self._v_q_slab: Optional[mx.array] = None
        self._v_s_slab: Optional[mx.array] = None
        self._v_m_slab: Optional[mx.array] = None
        self._k_bar_slab: Optional[mx.array] = None
        self._d2_slab: Optional[mx.array] = None

    def _ensure_slab_cap(self, need: int, b_sz: int, h_kv: int, d: int) -> None:
        if need <= self._slab_cap and self._k_q_slab is not None:
            return
        new_cap = max(_SLAB_GROW_BLOCKS, ((need + _SLAB_GROW_BLOCKS - 1) // _SLAB_GROW_BLOCKS) * _SLAB_GROW_BLOCKS)
        blk = self.cfg.block_size
        d_pack = d // 2 if self.cfg.bits == 4 else d
        n_grp = d // self.cfg.group_size
        add = new_cap - self._slab_cap
        if self._k_q_slab is None:
            self._k_q_slab = mx.zeros((b_sz, h_kv, new_cap, blk, d_pack), dtype=mx.uint8)
            self._k_s_slab = mx.zeros((b_sz, h_kv, new_cap, blk, n_grp), dtype=mx.float16)
            self._k_m_slab = mx.zeros((b_sz, h_kv, new_cap, blk, n_grp), dtype=mx.float16)
            self._v_q_slab = mx.zeros((b_sz, h_kv, new_cap, blk, d_pack), dtype=mx.uint8)
            self._v_s_slab = mx.zeros((b_sz, h_kv, new_cap, blk, n_grp), dtype=mx.float16)
            self._v_m_slab = mx.zeros((b_sz, h_kv, new_cap, blk, n_grp), dtype=mx.float16)
            self._k_bar_slab = mx.zeros((b_sz, h_kv, new_cap, d), dtype=mx.float32)
            self._d2_slab = mx.zeros((b_sz, h_kv, new_cap, d), dtype=mx.float32)
        else:
            self._k_q_slab = mx.concatenate([self._k_q_slab, mx.zeros((b_sz, h_kv, add, blk, d_pack), dtype=mx.uint8)], axis=2)
            self._k_s_slab = mx.concatenate([self._k_s_slab, mx.zeros((b_sz, h_kv, add, blk, n_grp), dtype=mx.float16)], axis=2)
            self._k_m_slab = mx.concatenate([self._k_m_slab, mx.zeros((b_sz, h_kv, add, blk, n_grp), dtype=mx.float16)], axis=2)
            self._v_q_slab = mx.concatenate([self._v_q_slab, mx.zeros((b_sz, h_kv, add, blk, d_pack), dtype=mx.uint8)], axis=2)
            self._v_s_slab = mx.concatenate([self._v_s_slab, mx.zeros((b_sz, h_kv, add, blk, n_grp), dtype=mx.float16)], axis=2)
            self._v_m_slab = mx.concatenate([self._v_m_slab, mx.zeros((b_sz, h_kv, add, blk, n_grp), dtype=mx.float16)], axis=2)
            self._k_bar_slab = mx.concatenate([self._k_bar_slab, mx.zeros((b_sz, h_kv, add, d), dtype=mx.float32)], axis=2)
            self._d2_slab = mx.concatenate([self._d2_slab, mx.zeros((b_sz, h_kv, add, d), dtype=mx.float32)], axis=2)
        self._slab_cap = new_cap

    def _gather_dequant_blocks(self, top_ids: mx.array) -> Tuple[mx.array, mx.array]:
        """Gather & dequantize selected blocks 100% on GPU. Returns (B, H_kv, k_eff, blk, D)."""
        n = self._evicted
        idx_q = top_ids[:, :, :, None, None]
        idx_q = mx.broadcast_to(idx_q, (*top_ids.shape, self.cfg.block_size, self._k_q_slab.shape[-1]))
        idx_p = mx.broadcast_to(top_ids[:, :, :, None, None], (*top_ids.shape, self.cfg.block_size, self._k_s_slab.shape[-1]))
        kq = mx.take_along_axis(self._k_q_slab[:, :, :n], idx_q, axis=2)
        ks = mx.take_along_axis(self._k_s_slab[:, :, :n], idx_p, axis=2)
        km = mx.take_along_axis(self._k_m_slab[:, :, :n], idx_p, axis=2)
        vq = mx.take_along_axis(self._v_q_slab[:, :, :n], idx_q, axis=2)
        vs = mx.take_along_axis(self._v_s_slab[:, :, :n], idx_p, axis=2)
        vm = mx.take_along_axis(self._v_m_slab[:, :, :n], idx_p, axis=2)
        if self.cfg.bits == 4:
            kq = unpack_u4(kq)
            vq = unpack_u4(vq)
        kh = dequantize_affine(kq, ks, km, group_size=self.cfg.group_size, dtype=mx.float32)
        vh = dequantize_affine(vq, vs, vm, group_size=self.cfg.group_size, dtype=mx.float32)
        return kh, vh

    def _store_tokens(self, k: mx.array, v: mx.array) -> None:
        """Append incoming ``(B, H_kv, L, D)`` in pre-RoPE k / optional Hadamard v frame, then evict full blocks."""
        b_sz, h_kv, l_in, d = k.shape
        if l_in == 0:
            return
        start = self.offset
        if self.inv_freqs is not None:
            pos = mx.arange(start, start + l_in, dtype=mx.float32)
            k_store = apply_rope(k, pos, self.inv_freqs, inverse=True, interleaved=self.cfg.rope_interleaved)
        else:
            k_store = k
        v_store = fwht32(v) if self.cfg.hadamard_v else v

        s_tok = self.cfg.sink_tokens
        pos_end = start + l_in
        if start < s_tok:
            take = min(s_tok - start, l_in)
            sk = k_store[:, :, :take, :]
            sv = v_store[:, :, :take, :]
            self._sink_k = sk if self._sink_k is None else mx.concatenate([self._sink_k, sk], axis=2)
            self._sink_v = sv if self._sink_v is None else mx.concatenate([self._sink_v, sv], axis=2)
            rem_k = k_store[:, :, take:, :]
            rem_v = v_store[:, :, take:, :]
        else:
            rem_k, rem_v = k_store, v_store

        if rem_k.shape[2] > 0:
            self._tail_k = rem_k if self._tail_k is None else mx.concatenate([self._tail_k, rem_k], axis=2)
            self._tail_v = rem_v if self._tail_v is None else mx.concatenate([self._tail_v, rem_v], axis=2)

        self.offset = pos_end
        t_last = self.offset - 1
        _, b_t, _ = partition_step(t_last, s_tok, self.cfg.block_size, self.cfg.window_blocks)
        blk = self.cfg.block_size
        n_new = b_t - self._evicted
        if n_new > 0 and self._tail_k is not None:
            avail_blks = self._tail_k.shape[2] // blk
            n_new = min(n_new, avail_blks)
        if n_new > 0:
            self._ensure_slab_cap(self._evicted + n_new, b_sz, h_kv, d)
            ev_len = n_new * blk
            ev_k = self._tail_k[:, :, :ev_len, :].reshape(b_sz, h_kv, n_new, blk, d)
            ev_v = self._tail_v[:, :, :ev_len, :].reshape(b_sz, h_kv, n_new, blk, d)
            self._tail_k = self._tail_k[:, :, ev_len:, :] if self._tail_k.shape[2] > ev_len else None
            self._tail_v = self._tail_v[:, :, ev_len:, :] if self._tail_v.shape[2] > ev_len else None
            kq, ks, km = quantize_affine(ev_k, bits=self.cfg.bits, group_size=self.cfg.group_size)
            vq, vs, vm = quantize_affine(ev_v, bits=self.cfg.bits, group_size=self.cfg.group_size)
            kh = dequantize_affine(kq, ks, km, group_size=self.cfg.group_size, dtype=mx.float32)
            vh = dequantize_affine(vq, vs, vm, group_size=self.cfg.group_size, dtype=mx.float32)
            kq_pack = pack_u4(kq) if self.cfg.bits == 4 else kq
            vq_pack = pack_u4(vq) if self.cfg.bits == 4 else vq
            k_bar = mx.mean(kh, axis=3)
            d2 = mx.mean(kh * kh, axis=3)
            lo, hi = self._evicted, self._evicted + n_new
            self._k_q_slab[:, :, lo:hi] = kq_pack
            self._k_s_slab[:, :, lo:hi] = ks
            self._k_m_slab[:, :, lo:hi] = km
            self._v_q_slab[:, :, lo:hi] = vq_pack
            self._v_s_slab[:, :, lo:hi] = vs
            self._v_m_slab[:, :, lo:hi] = vm
            self._k_bar_slab[:, :, lo:hi] = k_bar
            self._d2_slab[:, :, lo:hi] = d2
            for j in range(n_new):
                a_c = s_tok + (self._evicted + j) * blk
                self._tree.push_block(kh[:, :, j], vh[:, :, j], a_c, a_c + blk - 1)
            self._evicted = hi

    def _get_sketches(self) -> Tuple[mx.array, mx.array]:
        n = self._evicted
        return self._k_bar_slab[:, :, :n], self._d2_slab[:, :, :n]

    def _hot_kv(self) -> Tuple[mx.array, mx.array, List[int]]:
        """Return contiguous hot (k_hot, v_hot, hot_positions)."""
        parts_k: List[mx.array] = []
        parts_v: List[mx.array] = []
        pos_list: List[int] = []
        if self._sink_k is not None and self._sink_k.shape[2] > 0:
            parts_k.append(self._sink_k)
            parts_v.append(self._sink_v)
            pos_list.extend(range(0, int(self._sink_k.shape[2])))
        s_t = self.cfg.sink_tokens + self._evicted * self.cfg.block_size
        if self._tail_k is not None and self._tail_k.shape[2] > 0:
            parts_k.append(self._tail_k)
            parts_v.append(self._tail_v)
            pos_list.extend(range(s_t, s_t + int(self._tail_k.shape[2])))
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2), pos_list

    def attend_step(
        self,
        q_step: mx.array,
        bias_step: Optional[mx.array],
        sink_step: Optional[mx.array],
        t: int,
        scale: float,
        *,
        use_metal: bool = True,
    ) -> mx.array:
        """Attend one decode query ``q_step`` (B, H_q, D) at logical position ``t``."""
        b_sz, h_q, d = q_step.shape
        h_kv = self._sink_k.shape[1] if self._sink_k is not None else self._tail_k.shape[1]
        q0 = apply_rope(q_step, float(t), self.inv_freqs, inverse=True, interleaved=self.cfg.rope_interleaved)
        k_hot, v_hot, hot_pos = self._hot_kv()
        if self.inv_freqs is not None:
            hp = mx.array(hot_pos, dtype=mx.float32)
            dl_hot = psi_lag(float(t) - hp, self.cfg.l_knee, self.cfg.l_cap)
            k_hot_eff = apply_rope(k_hot, -dl_hot, self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
        else:
            k_hot_eff = k_hot
        hot_dist = mx.array([t - p for p in hot_pos], dtype=mx.int32) if bias_step is not None else None

        if self._evicted == 0:
            empty_kv = mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32)
            empty_l = mx.zeros((b_sz, h_q, 0), dtype=mx.float32)
            return attend_dyadic_reference(
                q0,
                k_hot_eff,
                v_hot,
                empty_kv,
                empty_kv,
                empty_l,
                empty_kv,
                hot_dist,
                bias_step,
                sink_step,
                scale,
                hadamard_v=self.cfg.hadamard_v,
            )

        k_bar_cat, d2_cat = self._get_sketches()
        n_blk = self._evicted
        blk = self.cfg.block_size
        starts = self.cfg.sink_tokens + mx.arange(n_blk, dtype=mx.int32) * blk
        ends = starts + (blk - 1)
        top_ids, _ = score_blocks_ucb(q0, k_bar_cat, d2_cat, starts, ends, t, scale, self.cfg, self.inv_freqs)
        k_eff = int(top_ids.shape[-1])
        sel_k_hat, sel_v_hat = self._gather_dequant_blocks(top_ids)
        k_ret = sel_k_hat.reshape(b_sz, h_kv, k_eff * blk, d)
        v_ret = sel_v_hat.reshape(b_sz, h_kv, k_eff * blk, d)
        if self.inv_freqs is not None and k_eff > 0:
            a_sel = self.cfg.sink_tokens + top_ids * blk  # (B, H_kv, k_eff)
            rp = (a_sel[..., None] + mx.arange(blk, dtype=mx.int32)).reshape(b_sz, h_kv, k_eff * blk).astype(mx.float32)
            dl_ret = psi_lag(float(t) - rp, self.cfg.l_knee, self.cfg.l_cap)
            k_ret = apply_rope(k_ret, -dl_ret, self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)

        buckets = self._tree.subtract_selected_blocks(top_ids, sel_k_hat, sel_v_hat, blk, self.cfg.sink_tokens)
        b_logits, b_vals = compute_bucket_logits_and_values(
            q0, buckets, t, scale, self.cfg, self.inv_freqs, gain_override=self.gain
        )
        if use_metal and self.inv_freqs is None and d % 32 == 0 and d <= 256:
            out = flash_decode_metal(q0, k_hot_eff, v_hot, k_ret, v_ret, b_logits, b_vals, hot_dist, bias_step, sink_step, scale)
            if self.cfg.hadamard_v:
                out = fwht32(out)
            return out.astype(q_step.dtype)
        return attend_dyadic_reference(
            q0, k_hot_eff, v_hot, k_ret, v_ret, b_logits, b_vals, hot_dist, bias_step, sink_step, scale, hadamard_v=self.cfg.hadamard_v
        )

    def _attend_subchunk_evicted(
        self,
        q_chunk: mx.array,
        bias_chunk: Optional[mx.array],
        sinks_chunk: Optional[mx.array],
        t0: int,
        scale: float,
    ) -> mx.array:
        """Vectorized causal attention for a sub-chunk ``(B, H_q, Lc, D)`` when evicted blocks exist.

        Uses the sub-chunk's midpoint query to route one shared top-k block set and residual bucket set
        over the pre-eviction history, then attends causally over hot tokens + retrieved + buckets in one pass.
        """
        b_sz, h_q, l_c, d = q_chunk.shape
        h_kv = self._sink_k.shape[1] if self._sink_k is not None else self._tail_k.shape[1]
        g_rep = h_q // h_kv
        k_hot, v_hot, hot_pos = self._hot_kv()
        t_mid = t0 + l_c // 2
        q_mid = q_chunk[:, :, l_c // 2, :]
        q_mid_0 = apply_rope(q_mid, float(t_mid), self.inv_freqs, inverse=True, interleaved=self.cfg.rope_interleaved)

        if self._evicted > 0:
            k_bar_cat, d2_cat = self._get_sketches()
            n_blk = self._evicted
            blk = self.cfg.block_size
            starts = self.cfg.sink_tokens + mx.arange(n_blk, dtype=mx.int32) * blk
            ends = starts + (blk - 1)
            top_ids, _ = score_blocks_ucb(q_mid_0, k_bar_cat, d2_cat, starts, ends, t_mid, scale, self.cfg, self.inv_freqs)
            k_eff = int(top_ids.shape[-1])
            sel_k_hat, sel_v_hat = self._gather_dequant_blocks(top_ids)
            k_ret = sel_k_hat.reshape(b_sz, h_kv, k_eff * blk, d)
            v_ret = sel_v_hat.reshape(b_sz, h_kv, k_eff * blk, d)
            buckets = self._tree.subtract_selected_blocks(top_ids, sel_k_hat, sel_v_hat, blk, self.cfg.sink_tokens)
            if self.inv_freqs is not None and k_eff > 0:
                a_sel = self.cfg.sink_tokens + top_ids * blk
                rp = (a_sel[..., None] + mx.arange(blk, dtype=mx.int32)).reshape(b_sz, h_kv, k_eff * blk).astype(mx.float32)
                dl_r = psi_lag(float(t_mid) - rp, self.cfg.l_knee, self.cfg.l_cap)
                k_ret_eff = apply_rope(k_ret, -dl_r, self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
            else:
                k_ret_eff = k_ret
        else:
            k_ret_eff = mx.zeros((b_sz, h_kv, 0, d), dtype=mx.float32)
            v_ret = k_ret_eff
            buckets = []

        if self.inv_freqs is not None:
            k_hot_eff = apply_rope(k_hot, mx.array(hot_pos, dtype=mx.float32), self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
        else:
            k_hot_eff = k_hot

        q_pos = mx.arange(t0, t0 + l_c, dtype=mx.int32)[:, None]
        hp_arr = mx.array(hot_pos, dtype=mx.int32)[None, :]
        dist = q_pos - hp_arr
        vis_hot = dist >= 0
        q_grp = q_chunk.astype(mx.float32).reshape(b_sz, h_kv, g_rep, l_c, d)
        l_hot = scale * mx.einsum("bhgld,bhkd->bhglk", q_grp, k_hot_eff.astype(mx.float32))
        if bias_chunk is not None:
            r_b = int(bias_chunk.shape[-1])
            bf = bias_chunk.astype(mx.float32).transpose(0, 2, 1, 3).reshape(b_sz, h_kv, g_rep, l_c, r_b)
            by_d = mx.take_along_axis(bf, mx.broadcast_to(mx.clip(dist, 0, r_b - 1)[None, None, None], (b_sz, h_kv, g_rep, l_c, len(hot_pos))), axis=-1)
            l_hot = l_hot + mx.where((dist < r_b)[None, None, None], by_d, 0.0)
        l_hot = mx.where(vis_hot[None, None, None], l_hot, -mx.inf)

        l_parts = [l_hot]
        v_parts = [v_hot.astype(mx.float32)]
        q_ret_grp = (
            apply_rope(q_chunk, float(t_mid), self.inv_freqs, inverse=True, interleaved=self.cfg.rope_interleaved)
            .astype(mx.float32)
            .reshape(b_sz, h_kv, g_rep, l_c, d)
            if self.inv_freqs is not None
            else q_grp
        )
        if k_ret_eff.shape[2] > 0:
            l_parts.append(scale * mx.einsum("bhgld,bhkd->bhglk", q_ret_grp, k_ret_eff.astype(mx.float32)))
            v_parts.append(v_ret.astype(mx.float32))
        if buckets:
            gain_val = float(self.cfg.gain) if self.gain is None else self.gain
            gain_grp = (
                gain_val.astype(mx.float32).reshape(1, h_kv, g_rep, 1, 1)
                if isinstance(gain_val, mx.array)
                else float(gain_val)
            )
            k_eff_list: List[mx.array] = []
            sig2_list: List[mx.array] = []
            val_list: List[mx.array] = []
            logm_list: List[mx.array] = []
            dot_list: List[mx.array] = []
            var_list: List[mx.array] = []
            for bk in buckets:
                log_m = mx.where(bk.m > 0.0, mx.log(mx.maximum(bk.m, 1.0)), -mx.inf)
                logm_list.append(log_m)
                val_list.append(bk.v_bar)
                if self.inv_freqs is not None:
                    w_b = phase_width(float(t_mid), bk.a, bk.z, self.cfg.l_knee, self.cfg.l_cap)
                    delta_b = psi_lag(float(t_mid) - bk.p_bar, self.cfg.l_knee, self.cfg.l_cap)
                    alpha_b, beta_b = dirichlet_damping(w_b, self.inv_freqs)
                    ke_b = apply_dirichlet_d(bk.k_bar, alpha_b, interleaved=self.cfg.rope_interleaved)
                    sg_b = so2_variance(bk.k_bar, bk.d2, alpha_b, beta_b, interleaved=self.cfg.rope_interleaved)
                    q_rot = apply_rope(
                        q_ret_grp,
                        delta_b[:, :, None, None],
                        self.inv_freqs,
                        inverse=False,
                        interleaved=self.cfg.rope_interleaved,
                    )
                    dot_list.append(scale * mx.sum(q_rot * ke_b[:, :, None, None, :], axis=-1))
                    var_list.append((scale * scale) * mx.sum((q_rot * q_rot) * sg_b[:, :, None, None, :], axis=-1))
                else:
                    k_eff_list.append(bk.k_bar)
                    sig2_list.append(bk.var_k if bk.var_k is not None else mx.maximum(bk.d2 - bk.k_bar * bk.k_bar, 0.0))
            logm_all = mx.stack(logm_list, axis=-1)[:, :, None, None, :]  # (B, H_kv, 1, 1, N_b)
            b_vals = mx.stack(val_list, axis=2)  # (B, H_kv, N_b, D_v)
            if self.inv_freqs is not None:
                dot_all = mx.stack(dot_list, axis=-1)
                var_all = mx.stack(var_list, axis=-1)
            else:
                k_eff_all = mx.stack(k_eff_list, axis=2)  # (B, H_kv, N_b, D)
                sig2_all = mx.stack(sig2_list, axis=2)  # (B, H_kv, N_b, D)
                # One batched matmul each across all l_c queries in the sub-chunk.
                dot_all = scale * mx.einsum("bhgld,bhnd->bhgln", q_ret_grp, k_eff_all)
                var_all = (scale * scale) * mx.einsum("bhgld,bhnd->bhgln", q_ret_grp * q_ret_grp, sig2_all)
            dlt_all = pade_delta(var_all, gain_grp, self.cfg.delta_max)
            l_parts.append(dot_all + dlt_all + logm_all)
            v_parts.append(b_vals.astype(mx.float32))

        all_l = mx.concatenate(l_parts, axis=-1)
        all_v = mx.concatenate(v_parts, axis=2)
        if sinks_chunk is not None:
            sk = sinks_chunk.astype(mx.float32).transpose(0, 2, 1).reshape(b_sz, h_kv, g_rep, l_c, 1)
            m = mx.maximum(mx.max(all_l, axis=-1, keepdims=True), sk)
            p = mx.exp(all_l - m)
            den = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sk - m)
        else:
            m = mx.max(all_l, axis=-1, keepdims=True)
            p = mx.exp(all_l - m)
            den = mx.sum(p, axis=-1, keepdims=True)
        out = mx.einsum("bhglk,bhkd->bhgld", p, all_v) / mx.maximum(den, 1e-30)
        out = out.reshape(b_sz, h_q, l_c, d).transpose(0, 2, 1, 3)
        if self.cfg.hadamard_v:
            out = fwht32(out)
        return out.astype(q_chunk.dtype)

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
        """Append ``(k, v)`` (B, H_kv, L, D) and attend ``q`` (B, H_q, L, D) -> (B, L, H_q, D)."""
        b_sz, h_q, l_in, d = q.shape
        t0 = self.offset
        if l_in == 1:
            self._store_tokens(k, v)
            bi = bias[:, 0] if bias is not None else None
            sk = sinks[:, 0] if sinks is not None else None
            out = self.attend_step(q[:, :, 0, :], bi, sk, t0, scale)
            return out[:, None, :, :]
        # Multi-token prefill within exact sink + window: store FIRST (applies pre-RoPE k / optional H_32 v once),
        # then attend over the exact stored hot KV without re-applying H_32.
        if self._evicted == 0 and (t0 + l_in) <= self.cfg.sink_tokens + self.cfg.window_blocks * self.cfg.block_size:
            self._store_tokens(k, v)
            full_k, full_v, k_pos_list = self._hot_kv()
            if self.inv_freqs is not None:
                full_k = apply_rope(full_k, mx.array(k_pos_list, dtype=mx.float32), self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
            s_len = full_k.shape[2]
            h_kv = full_k.shape[1]
            g_rep = h_q // h_kv
            q_pos = mx.arange(t0, t0 + l_in, dtype=mx.int32)[:, None]
            k_pos = mx.arange(0, s_len, dtype=mx.int32)[None, :]
            dist = q_pos - k_pos
            vis = dist >= 0
            q_grp = q.astype(mx.float32).reshape(b_sz, h_kv, g_rep, l_in, d)
            scores = scale * mx.einsum("bhgld,bhkd->bhglk", q_grp, full_k.astype(mx.float32))
            if bias is not None:
                r_b = int(bias.shape[-1])
                bf = bias.astype(mx.float32).transpose(0, 2, 1, 3).reshape(b_sz, h_kv, g_rep, l_in, r_b)
                by_d = mx.take_along_axis(bf, mx.broadcast_to(mx.clip(dist, 0, r_b - 1)[None, None, None], (b_sz, h_kv, g_rep, l_in, s_len)), axis=-1)
                scores = scores + mx.where((dist < r_b)[None, None, None], by_d, 0.0)
            scores = mx.where(vis[None, None, None], scores, -mx.inf)
            if sinks is not None:
                sk = sinks.astype(mx.float32).transpose(0, 2, 1).reshape(b_sz, h_kv, g_rep, l_in, 1)
                m = mx.maximum(mx.max(scores, axis=-1, keepdims=True), sk)
                p = mx.exp(scores - m)
                den = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sk - m)
            else:
                m = mx.max(scores, axis=-1, keepdims=True)
                p = mx.exp(scores - m)
                den = mx.sum(p, axis=-1, keepdims=True)
            out = mx.einsum("bhglk,bhkd->bhgld", p, full_v.astype(mx.float32)) / mx.maximum(den, 1e-30)
            out = out.reshape(b_sz, h_q, l_in, d).transpose(0, 2, 1, 3)
            if self.cfg.hadamard_v:
                out = fwht32(out)
            return out.astype(q.dtype)
        # Vectorized sub-chunked prefill past eviction boundary (64-token sub-chunks share one routed block set).
        sub = self.cfg.block_size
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
    ) -> mx.array:
        """Attend fused ``FusedText`` queries after ``update_and_fetch``.

        When ``seq=True``: ``qo`` is ``(M, H_q, D)`` (one text's M new tokens, positions ``offset - M .. offset - 1``).
        When ``seq=False``: ``qo`` is ``(B, H_q, D)`` (one token per row at ``offset - 1``).
        """
        if seq:
            m_len = int(qo.shape[0])
            t_start = self.offset - m_len
            q_chunk = qo.transpose(1, 0, 2)[None]  # (1, H_q, M, D)
            bi = bias[None] if bias is not None else None
            sk = sinks[None] if sinks is not None else None
            out = self._attend_subchunk_evicted(q_chunk, bi, sk, t_start, scale)  # (1, M, H_q, D)
            return out[0]
        return self.attend_step(qo, bias, sinks, self.offset - 1, scale)

    def is_trimmable(self) -> bool:
        return self._evicted == 0

    def trim(self, n: int) -> int:
        """Fail-closed trim of ``n`` hot tail tokens (never crosses into evicted blocks)."""
        n = int(n)
        if n < 0:
            raise ValueError(f"trim requires n >= 0 (got {n})")
        if n == 0:
            return 0
        tail_len = 0 if self._tail_k is None else int(self._tail_k.shape[2])
        if self._evicted > 0:
            if n > tail_len:
                raise ValueError(f"DyadicKVCache.trim({n}) exceeds un-evicted tail ({tail_len})")
            new_t = tail_len - n
            self._tail_k = self._tail_k[:, :, :new_t, :] if new_t > 0 else None
            self._tail_v = self._tail_v[:, :, :new_t, :] if new_t > 0 else None
            self.offset -= n
            return n
        if n > self.offset:
            raise ValueError(f"DyadicKVCache.trim({n}) exceeds offset ({self.offset})")
        if n <= tail_len:
            new_t = tail_len - n
            self._tail_k = self._tail_k[:, :, :new_t, :] if new_t > 0 else None
            self._tail_v = self._tail_v[:, :, :new_t, :] if new_t > 0 else None
        else:
            rem = n - tail_len
            self._tail_k = self._tail_v = None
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
        total = self._tree.nbytes
        for a in (self._sink_k, self._sink_v, self._tail_k, self._tail_v):
            if a is not None:
                total += a.nbytes
        if self._evicted > 0 and self._k_q_slab is not None:
            n = self._evicted
            for s in (self._k_q_slab, self._k_s_slab, self._k_m_slab, self._v_q_slab, self._v_s_slab, self._v_m_slab, self._k_bar_slab, self._d2_slab):
                total += s[:, :, :n].nbytes
        return total

    @property
    def state(self):
        t_tuples = [(n.level, n.m, n.s_p, n.a, n.z, n.mean_k, n.s_v, n.m2_k) for n in self._tree.nodes]
        slabs = (
            self._slab_cap,
            self._k_q_slab,
            self._k_s_slab,
            self._k_m_slab,
            self._v_q_slab,
            self._v_s_slab,
            self._v_m_slab,
            self._k_bar_slab,
            self._d2_slab,
        )
        return (self.cfg, self.visit_idx, self.offset, self._evicted, self._sink_k, self._sink_v, self._tail_k, self._tail_v, slabs, t_tuples, self.gain)

    @state.setter
    def state(self, v) -> None:
        cfg, v_idx, off, ev, sk, sv, tk, tv, slabs, t_tuples, gain = v
        self.cfg = cfg
        self.visit_idx = int(v_idx)
        self.inv_freqs = rope_inv_freqs(cfg.rope_dims, cfg.rope_theta)
        self.offset = int(off)
        self._evicted = int(ev)
        self._sink_k, self._sink_v, self._tail_k, self._tail_v = sk, sv, tk, tv
        (
            self._slab_cap,
            self._k_q_slab,
            self._k_s_slab,
            self._k_m_slab,
            self._v_q_slab,
            self._v_s_slab,
            self._v_m_slab,
            self._k_bar_slab,
            self._d2_slab,
        ) = slabs
        self._tree = DyadicCarryTree()
        self._tree.nodes = [DyadicNode(*tt) for tt in t_tuples]
        self.gain = gain

    @classmethod
    def from_state(cls, state) -> "DyadicKVCache":
        obj = cls(state[0], state[1])
        obj.state = state
        return obj

    def clone(self) -> "DyadicKVCache":
        out = DyadicKVCache(self.cfg, self.visit_idx)
        out.state = self.state
        return out

    @classmethod
    def merge(cls, caches: List["DyadicKVCache"]) -> "BatchDyadicKVCache":
        return BatchDyadicKVCache([c.clone() for c in caches])


_mlx_cache.DyadicKVCache = DyadicKVCache


class BatchDyadicKVCache(_BaseCache):
    """Per-row delegation wrapper enabling ``DyadicKVCache`` inside ``HybridBatchEngine``."""

    _is_dyadic = True

    def __init__(self, rows: List[DyadicKVCache]) -> None:
        self.rows: List[DyadicKVCache] = list(rows)
        self.left_padding = mx.zeros((len(self.rows),), dtype=mx.int32)
        self.offset = mx.array([r.offset for r in self.rows], dtype=mx.int32)

    def _sync_offset(self) -> None:
        self.offset = mx.array([r.offset for r in self.rows], dtype=mx.int32)

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        for i, r in enumerate(self.rows):
            r.update_and_fetch(keys[i : i + 1], values[i : i + 1])
        self._sync_offset()
        return self

    def attend(self, qo: mx.array, bias: Optional[mx.array], sinks: Optional[mx.array], *, scale: float, seq: bool = False) -> mx.array:
        if seq:
            return self.rows[0].attend(qo, bias, sinks, scale=scale, seq=True)
        outs = []
        for i, r in enumerate(self.rows):
            bi = bias[i : i + 1] if bias is not None else None
            sk = sinks[i : i + 1] if sinks is not None else None
            outs.append(r.attend(qo[i : i + 1], bi, sk, scale=scale, seq=False))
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

    def extend(self, other: "BatchDyadicKVCache") -> None:
        self.rows.extend(r.clone() for r in other.rows)
        self.left_padding = mx.zeros((len(self.rows),), dtype=mx.int32)
        self._sync_offset()

    def extract(self, idx: int) -> DyadicKVCache:
        return self.rows[idx].clone()

    def size(self) -> int:
        return max((r.offset for r in self.rows), default=0)

    def empty(self) -> bool:
        return all(r.empty() for r in self.rows)

    @property
    def nbytes(self) -> int:
        return sum(r.nbytes for r in self.rows)


def calibrate_dyadic_gains(
    q_list: Sequence[mx.array],
    k_hot_list: Sequence[mx.array],
    v_hot_list: Sequence[mx.array],
    k_ret_list: Sequence[mx.array],
    v_ret_list: Sequence[mx.array],
    buckets_list: Sequence[Sequence[ResidualBucket]],
    t_list: Sequence[int],
    p_exact_list: Sequence[mx.array],
    scale: float,
    cfg: DyadicConfig,
    *,
    inv_freqs: Optional[mx.array] = None,
    steps: int = 100,
    lr: float = 0.05,
) -> Tuple[mx.array, float]:
    """Step 8A calibration: fit per-head ``g in [0, 2]`` minimizing KL(p_exact || p_dyadic).

    Router exploration ``gamma`` is discrete/non-differentiable wrt fixed-bucket KL and is returned unchanged.
    """
    h_q = int(q_list[0].shape[1])
    params = {"raw_g": mx.zeros((h_q,), dtype=mx.float32)}

    def loss_fn(p):
        g = 2.0 * mx.sigmoid(p["raw_g"])
        total = mx.array(0.0, dtype=mx.float32)
        for q, kh, vh, kr, vr, bks, t, p_ex in zip(
            q_list, k_hot_list, v_hot_list, k_ret_list, v_ret_list, buckets_list, t_list, p_exact_list
        ):
            bl, _ = compute_bucket_logits_and_values(q, bks, t, scale, cfg, inv_freqs, gain_override=g)
            b_sz, _, d = q.shape
            h_kv = kh.shape[1]
            g_rep = h_q // h_kv
            qg = q.astype(mx.float32).reshape(b_sz, h_kv, g_rep, d)
            l_parts = []
            if kh.shape[2] > 0:
                l_parts.append(scale * mx.einsum("bhgd,bhjd->bhgj", qg, kh.astype(mx.float32)))
            if kr.shape[2] > 0:
                l_parts.append(scale * mx.einsum("bhgd,bhjd->bhgj", qg, kr.astype(mx.float32)))
            if bl.shape[2] > 0:
                l_parts.append(bl.reshape(b_sz, h_kv, g_rep, -1))
            logits = mx.concatenate(l_parts, axis=-1).reshape(b_sz, h_q, -1)
            log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            pex = p_ex.astype(mx.float32)
            kl = mx.sum(pex * (mx.log(mx.maximum(pex, 1e-12)) - log_p), axis=-1)
            total = total + mx.mean(kl)
        return total / float(max(1, len(q_list)))

    opt = optim.Adam(learning_rate=lr)
    vag = mx.value_and_grad(loss_fn)
    for _ in range(steps):
        _, grads = vag(params)
        params = opt.apply_gradients(grads, params)
        mx.eval(params, opt.state)
    g_out = 2.0 * mx.sigmoid(params["raw_g"])
    mx.eval(g_out)
    return g_out, float(cfg.gamma)


# ── Step 8B: Absorbed-MLA Dyadic Cache reference ─────────────────────────────────────────


@dataclass
class _MLABlock:
    a: int
    z: int
    c_q: mx.array  # (B, 1, blk, d_c or d_c/2) uint8
    c_s: mx.array
    c_m: mx.array
    k_r_q: mx.array  # (B, 1, blk, d_R or d_R/2) uint8
    k_r_s: mx.array
    k_r_m: mx.array
    c_bar: mx.array  # (B, 1, d_c) fp32
    d_c2: mx.array  # (B, 1, d_c) fp32
    k_r_bar: mx.array  # (B, 1, d_R) fp32
    d_r2: mx.array  # (B, 1, d_R) fp32
    bits: int
    group_size: int

    def dequant(self) -> Tuple[mx.array, mx.array]:
        cq = unpack_u4(self.c_q) if self.bits == 4 else self.c_q
        krq = unpack_u4(self.k_r_q) if self.bits == 4 else self.k_r_q
        ch = dequantize_affine(cq, self.c_s, self.c_m, group_size=self.group_size, dtype=mx.float32)
        krh = dequantize_affine(krq, self.k_r_s, self.k_r_m, group_size=self.group_size, dtype=mx.float32)
        return ch, krh


@dataclass
class _MLANode:
    level: int
    m: int
    s_p: int
    a: int
    z: int
    s_c: mx.array  # (B, 1, d_c) fp32
    s_kr: mx.array  # (B, 1, d_R) fp32
    s_c2: mx.array  # (B, 1, d_c) fp32
    s_kr2: mx.array  # (B, 1, d_R) fp32


class DyadicMLACache:
    """Reference implementation of Step 8B Absorbed-MLA dyadic cache (H_kv = 1, shared c_j^KV + k_j^(R,0))."""

    def __init__(self, d_c: int, d_r: int, d_nope: int, mscale: float = 1.0, config: Optional[DyadicConfig] = None) -> None:
        self.d_c = int(d_c)
        self.d_r = int(d_r)
        self.d_nope = int(d_nope)
        self.tau = float(mscale) / math.sqrt(float(d_nope + d_r))
        self.cfg = config or DyadicConfig(rope_dims=d_r)
        self.inv_freqs = rope_inv_freqs(d_r, self.cfg.rope_theta)
        self.offset = 0
        self._evicted = 0
        self._sink_c: Optional[mx.array] = None
        self._sink_kr: Optional[mx.array] = None
        self._tail_c: Optional[mx.array] = None
        self._tail_kr: Optional[mx.array] = None
        self._blocks: List[_MLABlock] = []
        self._nodes: List[_MLANode] = []

    def _push_node(self, ch: mx.array, krh: mx.array, a_c: int, z_c: int) -> None:
        blk = int(ch.shape[2])
        node = _MLANode(
            level=0,
            m=blk,
            s_p=blk * (a_c + z_c) // 2,
            a=a_c,
            z=z_c,
            s_c=mx.sum(ch, axis=2),
            s_kr=mx.sum(krh, axis=2),
            s_c2=mx.sum(ch * ch, axis=2),
            s_kr2=mx.sum(krh * krh, axis=2),
        )
        self._nodes.append(node)
        while len(self._nodes) >= 2 and self._nodes[-1].level == self._nodes[-2].level:
            r = self._nodes.pop()
            l = self._nodes.pop()
            self._nodes.append(
                _MLANode(
                    l.level + 1,
                    l.m + r.m,
                    l.s_p + r.s_p,
                    min(l.a, r.a),
                    max(l.z, r.z),
                    l.s_c + r.s_c,
                    l.s_kr + r.s_kr,
                    l.s_c2 + r.s_c2,
                    l.s_kr2 + r.s_kr2,
                )
            )

    def append(self, c_kv: mx.array, k_r_0: mx.array) -> None:
        """Append ``c_kv`` (B, 1, L, d_c) in Hadamard basis and pre-RoPE ``k_r_0`` (B, 1, L, d_R)."""
        l_in = int(c_kv.shape[2])
        if l_in == 0:
            return
        start = self.offset
        s_tok = self.cfg.sink_tokens
        if start < s_tok:
            take = min(s_tok - start, l_in)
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
        _, b_t, _ = partition_step(self.offset - 1, s_tok, self.cfg.block_size, self.cfg.window_blocks)
        blk = self.cfg.block_size
        while self._evicted < b_t and self._tail_c is not None and self._tail_c.shape[2] >= blk:
            cb, krb = self._tail_c[:, :, :blk, :], self._tail_kr[:, :, :blk, :]
            self._tail_c = self._tail_c[:, :, blk:, :] if self._tail_c.shape[2] > blk else None
            self._tail_kr = self._tail_kr[:, :, blk:, :] if self._tail_kr.shape[2] > blk else None
            a_c = s_tok + self._evicted * blk
            z_c = a_c + blk - 1
            cq, cs, cm = quantize_affine(cb, self.cfg.bits, self.cfg.group_size)
            krq, krs, krm = quantize_affine(krb, self.cfg.bits, self.cfg.group_size)
            ch = dequantize_affine(cq, cs, cm, self.cfg.group_size, mx.float32)
            krh = dequantize_affine(krq, krs, krm, self.cfg.group_size, mx.float32)
            self._blocks.append(
                _MLABlock(
                    a_c,
                    z_c,
                    pack_u4(cq) if self.cfg.bits == 4 else cq,
                    cs,
                    cm,
                    pack_u4(krq) if self.cfg.bits == 4 else krq,
                    krs,
                    krm,
                    mx.mean(ch, axis=2),
                    mx.mean(ch * ch, axis=2),
                    mx.mean(krh, axis=2),
                    mx.mean(krh * krh, axis=2),
                    self.cfg.bits,
                    self.cfg.group_size,
                )
            )
            self._push_node(ch, krh, a_c, z_c)
            self._evicted += 1

    def attend(
        self,
        q_c: mx.array,
        q_r_0: mx.array,
        t: int,
        w_uv: Optional[mx.array] = None,
        external_block_scores: Optional[mx.array] = None,
    ) -> mx.array:
        """Absorbed-MLA Step 8B decode step.

        ``q_c``: (B, H_q, d_c), ``q_r_0``: (B, H_q, d_R), ``w_uv``: optional (H_q, d_v, d_c).
        Returns latent output (B, H_q, d_c) or projected (B, H_q, d_v) when ``w_uv`` is provided.
        """
        b_sz, h_q, _ = q_c.shape
        qcf = q_c.astype(mx.float32)
        qr0 = q_r_0.astype(mx.float32)

        # Hot tokens.
        hc_parts, hkr_parts, hpos = [], [], []
        if self._sink_c is not None and self._sink_c.shape[2] > 0:
            hc_parts.append(self._sink_c.astype(mx.float32))
            hkr_parts.append(self._sink_kr.astype(mx.float32))
            hpos.extend(range(0, int(self._sink_c.shape[2])))
        s_t = self.cfg.sink_tokens + self._evicted * self.cfg.block_size
        if self._tail_c is not None and self._tail_c.shape[2] > 0:
            hc_parts.append(self._tail_c.astype(mx.float32))
            hkr_parts.append(self._tail_kr.astype(mx.float32))
            hpos.extend(range(s_t, s_t + int(self._tail_c.shape[2])))
        c_hot = mx.concatenate(hc_parts, axis=2)
        kr_hot = mx.concatenate(hkr_parts, axis=2)
        if self.inv_freqs is not None:
            hp = mx.array(hpos, dtype=mx.float32)
            dl_h = psi_lag(float(t) - hp, self.cfg.l_knee, self.cfg.l_cap)
            kr_hot = apply_rope(kr_hot, -dl_h, self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)

        l_parts = [self.tau * (mx.einsum("bhd,bjd->bhj", qcf, c_hot[:, 0]) + mx.einsum("bhd,bjd->bhj", qr0, kr_hot[:, 0]))]
        v_parts = [c_hot[:, 0]]  # (B, n_hot, d_c)

        if self._blocks:
            n_blk = len(self._blocks)
            k_eff = min(self.cfg.top_k_blocks, n_blk)
            if external_block_scores is not None:
                scores = external_block_scores.astype(mx.float32)
            else:
                cb_cat = mx.stack([b.c_bar[:, 0] for b in self._blocks], axis=1)  # (B, n_blk, d_c)
                dc2_cat = mx.stack([b.d_c2[:, 0] for b in self._blocks], axis=1)
                krb_cat = mx.stack([b.k_r_bar[:, 0] for b in self._blocks], axis=1)
                dr2_cat = mx.stack([b.d_r2[:, 0] for b in self._blocks], axis=1)
                a_arr = mx.array([b.a for b in self._blocks], dtype=mx.float32)
                z_arr = mx.array([b.z for b in self._blocks], dtype=mx.float32)
                delta = psi_lag(float(t) - 0.5 * (a_arr + z_arr), self.cfg.l_knee, self.cfg.l_cap)
                w = phase_width(float(t), a_arr, z_arr, self.cfg.l_knee, self.cfg.l_cap)
                alpha, beta = dirichlet_damping(w, self.inv_freqs)
                if alpha is not None:
                    kr_eff = apply_dirichlet_d(krb_cat, alpha[None, :, :], interleaved=self.cfg.rope_interleaved)
                    sig_r2 = so2_variance(krb_cat, dr2_cat, alpha[None, :, :], beta[None, :, :], interleaved=self.cfg.rope_interleaved)
                    q_rot = apply_rope(qr0[:, :, None, :], delta[None, None, :], self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
                    z_r = mx.sum(q_rot * kr_eff[:, None, :, :], axis=-1)
                    v_r = mx.sum((q_rot * q_rot) * sig_r2[:, None, :, :], axis=-1)
                else:
                    sig_r2 = mx.maximum(dr2_cat - krb_cat * krb_cat, 0.0)
                    z_r = mx.einsum("bhd,bcd->bhc", qr0, krb_cat)
                    v_r = mx.einsum("bhd,bcd->bhc", qr0 * qr0, sig_r2)
                sig_c2 = mx.maximum(dc2_cat - cb_cat * cb_cat, 0.0)
                z_c = mx.einsum("bhd,bcd->bhc", qcf, cb_cat)
                v_c = mx.einsum("bhd,bcd->bhc", qcf * qcf, sig_c2)
                z_bar = self.tau * (z_c + z_r)
                var = (self.tau * self.tau) * (v_c + v_r)
                scores = mx.max(z_bar + float(self.cfg.gamma) * mx.sqrt(mx.maximum(var, 0.0)), axis=1)  # (B, n_blk)
            if k_eff == n_blk:
                sel_ids = mx.broadcast_to(mx.arange(n_blk, dtype=mx.int32)[None, :], (b_sz, n_blk))
            else:
                sel_ids = mx.argpartition(-scores, kth=k_eff - 1, axis=-1)[..., :k_eff].astype(mx.int32)
            ids_py = sel_ids.tolist()
            # Retrieve selected blocks & compute leaf sums for zero-DRAM subtraction.
            rc_all, rkr_all, pos_all = [], [], []
            blk_sc, blk_skr, blk_sc2, blk_skr2, blk_a, blk_z = [], [], [], [], [], []
            for bi in range(b_sz):
                c_l, kr_l, p_l = [], [], []
                sc_l, skr_l, sc2_l, skr2_l, a_l, z_l = [], [], [], [], [], []
                for idx in ids_py[bi]:
                    bo = self._blocks[idx]
                    ch, krh = bo.dequant()
                    ch_b, krh_b = ch[bi : bi + 1, 0], krh[bi : bi + 1, 0]
                    c_l.append(ch_b)
                    kr_l.append(krh_b)
                    p_l.extend(range(bo.a, bo.z + 1))
                    sc_l.append(mx.sum(ch_b, axis=1))
                    skr_l.append(mx.sum(krh_b, axis=1))
                    sc2_l.append(mx.sum(ch_b * ch_b, axis=1))
                    skr2_l.append(mx.sum(krh_b * krh_b, axis=1))
                    a_l.append(bo.a)
                    z_l.append(bo.z)
                rc_all.append(mx.concatenate(c_l, axis=1))
                rkr_all.append(mx.concatenate(kr_l, axis=1))
                pos_all.append(p_l)
                blk_sc.append(mx.stack(sc_l, axis=1))
                blk_skr.append(mx.stack(skr_l, axis=1))
                blk_sc2.append(mx.stack(sc2_l, axis=1))
                blk_skr2.append(mx.stack(skr2_l, axis=1))
                blk_a.append(a_l)
                blk_z.append(z_l)
            c_ret = mx.concatenate(rc_all, axis=0)
            kr_ret = mx.concatenate(rkr_all, axis=0)
            if self.inv_freqs is not None and kr_ret.shape[1] > 0:
                rp = mx.array(pos_all, dtype=mx.float32)
                dl_r = psi_lag(float(t) - rp, self.cfg.l_knee, self.cfg.l_cap)
                kr_ret = apply_rope(kr_ret, -dl_r, self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
            l_parts.append(self.tau * (mx.einsum("bhd,bjd->bhj", qcf, c_ret) + mx.einsum("bhd,bjd->bhj", qr0, kr_ret)))
            v_parts.append(c_ret)

            # Residual MLA dyadic buckets (shared node, no separate S^v).
            sc_t = mx.concatenate(blk_sc, axis=0)
            skr_t = mx.concatenate(blk_skr, axis=0)
            sc2_t = mx.concatenate(blk_sc2, axis=0)
            skr2_t = mx.concatenate(blk_skr2, axis=0)
            a_t = mx.array(blk_a, dtype=mx.int32)
            z_t = mx.array(blk_z, dtype=mx.int32)
            sp_t = (self.cfg.block_size * (a_t + z_t) // 2).astype(mx.float32)
            bl_list, bv_list = [], []
            for nd in self._nodes:
                in_nd = ((a_t >= nd.a) & (z_t <= nd.z)).astype(mx.float32)
                m_rem = float(nd.m) - mx.sum(in_nd, axis=-1) * float(self.cfg.block_size)
                active = m_rem > 0.0
                inv = mx.where(active, 1.0 / mx.maximum(m_rem, 1.0), 0.0)
                c_bar = (nd.s_c[:, 0] - mx.sum(in_nd[..., None] * sc_t, axis=1)) * inv[..., None]
                kr_bar = (nd.s_kr[:, 0] - mx.sum(in_nd[..., None] * skr_t, axis=1)) * inv[..., None]
                d_c2 = mx.maximum((nd.s_c2[:, 0] - mx.sum(in_nd[..., None] * sc2_t, axis=1)) * inv[..., None], 0.0)
                d_r2 = mx.maximum((nd.s_kr2[:, 0] - mx.sum(in_nd[..., None] * skr2_t, axis=1)) * inv[..., None], 0.0)
                p_bar = (float(nd.s_p) - mx.sum(in_nd * sp_t, axis=-1)) * inv
                w = phase_width(float(t), nd.a, nd.z, self.cfg.l_knee, self.cfg.l_cap)
                delta = psi_lag(float(t) - p_bar, self.cfg.l_knee, self.cfg.l_cap)
                alpha, beta = dirichlet_damping(w, self.inv_freqs)
                if alpha is not None:
                    kr_eff = apply_dirichlet_d(kr_bar, alpha, interleaved=self.cfg.rope_interleaved)
                    sig_r2 = so2_variance(kr_bar, d_r2, alpha, beta, interleaved=self.cfg.rope_interleaved)
                    q_rot = apply_rope(qr0, delta[:, None], self.inv_freqs, inverse=False, interleaved=self.cfg.rope_interleaved)
                else:
                    kr_eff = kr_bar
                    sig_r2 = mx.maximum(d_r2 - kr_bar * kr_bar, 0.0)
                    q_rot = qr0
                sig_c2 = mx.maximum(d_c2 - c_bar * c_bar, 0.0)
                dot = self.tau * (mx.sum(qcf * c_bar[:, None, :], axis=-1) + mx.sum(q_rot * kr_eff[:, None, :], axis=-1))
                var = (self.tau * self.tau) * (
                    mx.sum((qcf * qcf) * sig_c2[:, None, :], axis=-1) + mx.sum((q_rot * q_rot) * sig_r2[:, None, :], axis=-1)
                )
                dlt = pade_delta(var, self.cfg.gain, self.cfg.delta_max)
                log_m = mx.where(active, mx.log(mx.maximum(m_rem, 1.0)), -mx.inf)
                bl_list.append(dot + dlt + log_m[:, None])
                bv_list.append(c_bar)
            if bl_list:
                l_parts.append(mx.stack(bl_list, axis=-1))
                v_parts.append(mx.stack(bv_list, axis=1))

        logits = mx.concatenate(l_parts, axis=-1)  # (B, H_q, N_all)
        vals = mx.concatenate(v_parts, axis=1)  # (B, N_all, d_c)
        m = mx.max(logits, axis=-1, keepdims=True)
        p = mx.exp(logits - m)
        o_lat = mx.einsum("bhj,bjd->bhd", p, vals) / mx.maximum(mx.sum(p, axis=-1, keepdims=True), 1e-30)
        if w_uv is not None:
            return mx.einsum("hvd,bhd->bhv", w_uv.astype(mx.float32), o_lat).astype(q_c.dtype)
        return o_lat.astype(q_c.dtype)
