"""Causal 1D multipole tree (exponential histogram) KV cache for speculative draft layers.

First-principles design:
1. Geometry (1D Barnes-Hut / DGIM Exponential Histogram): Along causal time t in [0, T), enforcing a bounded
   temporal opening angle dt / (T - t) <= theta partitions history into exact boundary sinks [0 : sink), an O(log T)
   cascade of multi-resolution cells of mass N_l = chunk * radix**l ordered chronologically from coarsest/oldest
   (Level L-1) to finest/newest (Level 0), and an exact near-field tail [phys - tail : phys) so speculative draft
   rejections rewind via O(1) pointer trim without touching compacted cells.
2. Softmax Cumulant Expansion: For a cell G pooling N_G keys {k_i} with scale s = D**(-1/2), a 2nd-order cumulant
   generating function expansion around centroid mu_G = mean(k_i) under an SO(2)-equivariant RMSNorm query prior
   E[q_d^2] = w_bar_d^2 yields one static scalar log-mass bias per cell and KV head:
       b_G = ln(N_G) + (s^2 / 2) * sum_d w_bar_d^2 * Var_{i in G}(k_{i,d})
   requiring zero custom attention kernels (passed as an additive SDPA bias).
3. Exact Tree Coarsening (Huygens-Steiner Parallel-Axis Theorem): Merging R equal-mass child cells (mu_c, v_c, b_c)
   into a parent cell (mu_P, v_P, b_P) preserves exact 2nd-cumulant variance over all underlying tokens at any depth:
       b_P = ln(R) + mean_c(b_c) + (s^2 / 2) * sum_d w_bar_d^2 * mean_c((mu_{c,d} - mu_{P,d})^2)
   Slot conservation holds identically at every step: phys + delta == T_logical, where
   delta == sum_l level_counts[l] * (chunk * radix**l - 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import mlx.core as mx
from mlx_lm.models import cache as _mlx_cache
from mlx_lm.models.cache import KVCache


@dataclass(frozen=True, slots=True)
class MultipoleState:
    """Immutable state value for a multi-level causal multipole KV cache (safe across shallow copies and rewinds).

    Physical layout along sequence axis 2 of ``cache.keys`` / ``cache.values``:
        [0 : sink]                exact 1:1 boundary sink tokens (bias = 0)
        [sink : sink + cells]     levels L-1 .. 0 in chronological order (bias = self.bias)
        [sink + cells : phys]     exact 1:1 recent tail tokens (bias = 0, trimmable in O(1))
    """

    delta: int = 0
    sink: int = 16
    chunk: int = 16
    radix: int = 4
    bias: mx.array | None = None  # (B, HK, cells) float32
    level_counts: tuple[int, ...] = ()  # (n_0, n_1, ..., n_{L-1}), Level l pools chunk * radix**l tokens

    @property
    def cells(self) -> int:
        return sum(self.level_counts)

    def conserved_delta(self) -> int:
        return sum(n * (self.chunk * (self.radix**lvl) - 1) for lvl, n in enumerate(self.level_counts))


def prepare_q_var_weights(q_norm_weight: mx.array, rope_dims: int | None = None) -> mx.array:
    """SO(2)-equivariant per-coordinate query energy prior E[q_d^2] from RMSNorm weight under NeoX half-split RoPE."""
    w2 = mx.square(q_norm_weight.astype(mx.float32))
    d = int(w2.shape[-1])
    r = d if rope_dims is None else min(max(0, int(rope_dims)), d)
    half = r // 2
    if half > 0:
        # NeoX RoPE rotates (m, m + half) in 2D planes; phase-averaged query energy is (w_m^2 + w_{m+half}^2) / 2.
        plane = 0.5 * (w2[:half] + w2[half : 2 * half])
        parts = [plane, plane]
        if 2 * half < d:
            parts.append(w2[2 * half :])
        w2 = mx.concatenate(parts, axis=0)
    return mx.contiguous(w2)


class MultipoleKVCache(KVCache):
    """Single-stream KVCache carrying immutable multipole tree state across BatchKVCache merges and disk snapshots."""

    def __init__(self, pinned_prefix: int = 0):
        super().__init__()
        self._mp = MultipoleState()
        self.pinned_prefix: int = pinned_prefix

    @property
    def logical_offset(self) -> int:
        return int(self.offset) + self._mp.delta

    @property
    def nbytes(self) -> int:
        base = super().nbytes
        return base + (0 if self._mp.bias is None else self._mp.bias.nbytes)

    @property
    def state(self):
        mp = self._mp
        lvls = ",".join(str(n) for n in mp.level_counts)
        return (self.keys, self.values, self.offset, mp.delta, mp.sink, mp.chunk, mp.radix, mp.bias, lvls, self.pinned_prefix)

    @state.setter
    def state(self, v):
        if len(v) == 3:
            self.keys, self.values, self.offset = v
            self._mp = MultipoleState()
            self.pinned_prefix = 0
            return
        keys, values, offset, delta, sink, chunk, radix, bias, lvls, pinned = v
        self.keys, self.values, self.offset = keys, values, int(offset)
        counts = tuple(int(x) for x in lvls.split(",") if x) if lvls else ()
        self._mp = MultipoleState(
            delta=int(delta),
            sink=int(sink),
            chunk=int(chunk),
            radix=int(radix),
            bias=bias,
            level_counts=counts,
        )
        self.pinned_prefix = int(pinned)

    def merge(self, caches):
        b = super().merge(caches)
        if len(caches) == 1:
            mp = getattr(caches[0], "_mp", None)
            if mp is not None:
                b._mp = mp
            pp = getattr(caches[0], "pinned_prefix", 0)
            if pp:
                b.pinned_prefix = pp
        return b

    def filter(self, batch_indices: mx.array):
        super().filter(batch_indices)
        if self._mp.bias is not None:
            self._mp = replace(self._mp, bias=self._mp.bias[batch_indices])


# Register with mlx_lm.models.cache so save_prompt_cache / load_prompt_cache round-trip .safetensors snapshots.
_mlx_cache.MultipoleKVCache = MultipoleKVCache


def multipole_delta(cache) -> int:
    mp = getattr(cache, "_mp", None)
    return 0 if mp is None else mp.delta


def multipole_bias(cache) -> mx.array | None:
    mp = getattr(cache, "_mp", None)
    return None if mp is None else mp.bias


def has_multipole_bias(cache) -> bool:
    return multipole_bias(cache) is not None


def multipole_mask(cache, total_len: int, num_q_heads: int, dtype) -> mx.array | None:
    """Additive SDPA log-mass bias (B, H, 1, total_len) for a compacted cache, or None when uncompacted."""
    mp = getattr(cache, "_mp", None)
    if mp is None or mp.bias is None:
        return None
    B, HK, cells = mp.bias.shape
    sink = min(mp.sink, total_len)
    take = min(cells, max(0, total_len - sink))
    cached = getattr(cache, "_mp_mask_buf", None)
    if (
        cached is not None
        and cached[0] is mp.bias
        and cached[1] == num_q_heads
        and cached[2] == dtype
        and cached[3] == sink
        and cached[4] == take
        and total_len <= cached[5].shape[3]
    ):
        return cached[5][..., :total_len]
    tail_cap = max(0, total_len - sink - take) + 256
    bias_t = mp.bias[:, :, :take].astype(dtype)
    if num_q_heads != HK:
        bias_t = mx.repeat(bias_t, num_q_heads // HK, axis=1)
    parts = []
    if sink > 0:
        parts.append(mx.zeros((B, num_q_heads, 1, sink), dtype=dtype))
    if take > 0:
        parts.append(bias_t[:, :, None, :])
    if tail_cap > 0:
        parts.append(mx.zeros((B, num_q_heads, 1, tail_cap), dtype=dtype))
    buf = mx.concatenate(parts, axis=3)
    cache._mp_mask_buf = (mp.bias, num_q_heads, dtype, sink, take, buf)
    return buf[..., :total_len]


def _pool_group(
    k: mx.array,
    v: mx.array,
    b: mx.array | None,
    group: int,
    c2: float,
    qw_w,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pool ``group`` adjacent equal-mass cells (or raw tokens when ``b is None``) via parallel-axis variance."""
    B, HK, N, DH = k.shape
    g = N // group
    kf = k.astype(mx.float32).reshape(B, HK, g, group, DH)
    vf = v.astype(mx.float32).reshape(B, HK, g, group, v.shape[3])
    km = mx.mean(kf, axis=3)
    vm = mx.mean(vf, axis=3)
    # Shift-invariant centered variance in f32 avoids E[k^2] - E[k]^2 cancellation on bf16/fp16 keys.
    between_var = mx.mean(mx.square(kf - km[:, :, :, None, :]), axis=3)
    var_term = c2 * mx.sum(between_var * qw_w, axis=-1)
    log_g = math.log(float(group))
    base_b = log_g if b is None else (log_g + mx.mean(b.reshape(B, HK, g, group), axis=-1))
    return km.astype(k.dtype), vm.astype(v.dtype), base_b + var_term


def compact_multipole_kv(
    cache,
    *,
    scale: float,
    qw_sq=1.0,
    chunk: int = 16,
    sink: int = 16,
    tail: int = 256,
    radix: int = 4,
    level_cap: int = 256,
    min_batch_chunks: int = 4,
) -> bool:
    """Compact middle tokens of an unpadded B=1 KVCache or BatchKVCache into an O(log T) multipole cascade."""
    mp: MultipoleState | None = getattr(cache, "_mp", None)
    if mp is None or chunk <= 1 or radix <= 1 or cache.keys is None or cache.keys.shape[0] != 1:
        return False
    phys = int(cache._idx) if hasattr(cache, "_idx") else int(cache.offset)
    if mp.bias is None:
        pinned = min(max(0, int(getattr(cache, "pinned_prefix", 0))), 512)
        eff_sink, eff_chunk, eff_radix = max(sink, pinned), chunk, radix
    else:
        eff_sink, eff_chunk, eff_radix = mp.sink, mp.chunk, mp.radix
    cells = mp.cells
    uncomp = phys - eff_sink - cells
    if phys <= eff_sink or uncomp < tail + max(eff_chunk * min_batch_chunks, eff_chunk):
        return False
    pad = getattr(cache, "left_padding", None)
    if pad is not None and pad.tolist()[0] != 0:
        return False
    nc = (uncomp - tail) // eff_chunk
    if nc <= 0:
        return False

    evict = nc * eff_chunk
    lo, hi = eff_sink + cells, eff_sink + cells + evict
    k_old, v_old = cache.keys[:, :, :phys, :], cache.values[:, :, :phys, :]
    c2 = 0.5 * (scale * scale)
    qw_w = qw_sq[None, None, None, :] if isinstance(qw_sq, mx.array) else qw_sq

    k_new, v_new, b_new = _pool_group(k_old[:, :, lo:hi, :], v_old[:, :, lo:hi, :], None, eff_chunk, c2, qw_w)

    # Unpack existing levels right-to-left: physical memory stores [Level L-1 (oldest) .. Level 0 (newest)].
    lvl_k, lvl_v, lvl_b = [], [], []
    if cells > 0 and mp.bias is not None:
        pos, b_pos = lo, cells
        for cnt in mp.level_counts:
            lvl_k.append(k_old[:, :, pos - cnt : pos, :])
            lvl_v.append(v_old[:, :, pos - cnt : pos, :])
            lvl_b.append(mp.bias[:, :, b_pos - cnt : b_pos])
            pos -= cnt
            b_pos -= cnt

    if lvl_k:
        lvl_k[0] = mx.concatenate([lvl_k[0], k_new], axis=2) if lvl_k[0].shape[2] else k_new
        lvl_v[0] = mx.concatenate([lvl_v[0], v_new], axis=2) if lvl_v[0].shape[2] else v_new
        lvl_b[0] = mx.concatenate([lvl_b[0], b_new], axis=2) if lvl_b[0].shape[2] else b_new
    else:
        lvl_k, lvl_v, lvl_b = [k_new], [v_new], [b_new]

    # Hysteretic exponential-histogram cascade: merging down to level_cap // 2 yields O(1) amortized work/token.
    if level_cap >= eff_radix:
        keep_floor = level_cap // 2
        lvl = 0
        while lvl < len(lvl_k):
            cur_n = lvl_k[lvl].shape[2]
            if cur_n <= level_cap:
                lvl += 1
                continue
            m = (cur_n - keep_floor) // eff_radix
            if m <= 0:
                lvl += 1
                continue
            cut = m * eff_radix
            pk, pv, pb = _pool_group(
                lvl_k[lvl][:, :, :cut, :],
                lvl_v[lvl][:, :, :cut, :],
                lvl_b[lvl][:, :, :cut],
                eff_radix,
                c2,
                qw_w,
            )
            lvl_k[lvl] = lvl_k[lvl][:, :, cut:, :]
            lvl_v[lvl] = lvl_v[lvl][:, :, cut:, :]
            lvl_b[lvl] = lvl_b[lvl][:, :, cut:]
            if lvl + 1 < len(lvl_k):
                lvl_k[lvl + 1] = mx.concatenate([lvl_k[lvl + 1], pk], axis=2) if lvl_k[lvl + 1].shape[2] else pk
                lvl_v[lvl + 1] = mx.concatenate([lvl_v[lvl + 1], pv], axis=2) if lvl_v[lvl + 1].shape[2] else pv
                lvl_b[lvl + 1] = mx.concatenate([lvl_b[lvl + 1], pb], axis=2) if lvl_b[lvl + 1].shape[2] else pb
            else:
                lvl_k.append(pk)
                lvl_v.append(pv)
                lvl_b.append(pb)
            lvl += 1

    nonempty_k = [a for a in reversed(lvl_k) if a.shape[2] > 0]
    nonempty_v = [a for a in reversed(lvl_v) if a.shape[2] > 0]
    nonempty_b = [a for a in reversed(lvl_b) if a.shape[2] > 0]

    k_next = mx.concatenate([k_old[:, :, :eff_sink, :], *nonempty_k, k_old[:, :, hi:phys, :]], axis=2)
    v_next = mx.concatenate([v_old[:, :, :eff_sink, :], *nonempty_v, v_old[:, :, hi:phys, :]], axis=2)
    b_all = mx.concatenate(nonempty_b, axis=2)
    new_phys = int(k_next.shape[2])
    saved = phys - new_phys

    cache.keys, cache.values = mx.contiguous(k_next), mx.contiguous(v_next)
    if hasattr(cache, "_idx"):
        cache._idx = new_phys
        cache.offset = cache.offset - saved
    else:
        cache.offset = new_phys

    cache._mp = MultipoleState(
        delta=mp.delta + saved,
        sink=eff_sink,
        chunk=eff_chunk,
        radix=eff_radix,
        bias=mx.contiguous(b_all),
        level_counts=tuple(int(a.shape[2]) for a in lvl_k),
    )
    return True
