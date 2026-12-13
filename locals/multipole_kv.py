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


def _batch_rows(cache, rows: int | None = None) -> int:
    if rows is not None:
        return int(rows)
    off = getattr(cache, "offset", None)
    if isinstance(off, mx.array) and off.ndim >= 1:
        return int(off.shape[0])
    if hasattr(cache, "_tail_len"):
        return 1
    keys = getattr(cache, "keys", None)
    if keys is not None and keys.ndim >= 1:
        return int(keys.shape[0])
    return 1


def multipole_row_states(cache, rows: int | None = None) -> tuple[MultipoleState | None, ...]:
    row_states = getattr(cache, "_mp_rows", None)
    mp = getattr(cache, "_mp", None)
    if mp is None and row_states is None:
        b = int(rows) if rows is not None else _batch_rows(cache, None)
        return (None,) * b
    b = _batch_rows(cache, rows)
    if row_states is not None and len(row_states) == b:
        return row_states
    return (mp,) if b == 1 else (None,) * b


def multipole_row_pins(cache, rows: int | None = None) -> tuple[int, ...]:
    b = _batch_rows(cache, rows)
    row_pins = getattr(cache, "_mp_pins", None)
    if row_pins is not None and len(row_pins) == b:
        return row_pins
    pp = int(getattr(cache, "pinned_prefix", 0) or 0)
    return (pp,) if b == 1 else (0,) * b


def set_batch_multipole(cache, states, pins=None, cls=None) -> None:
    states = tuple(states)
    pins = tuple(int(p) for p in pins) if pins is not None else (0,) * len(states)
    cache._mp_rows = states
    cache._mp_pins = pins
    if cls is not None:
        cache._mp_cls = cls
    if len(states) == 1 and states[0] is not None:
        cache._mp = states[0]
        cache.pinned_prefix = pins[0]
    else:
        cache._mp = None
        cache.pinned_prefix = 0
    if hasattr(cache, "_mp_mask_buf"):
        cache._mp_mask_buf = None


def multipole_deltas(cache, rows: int) -> list[int]:
    if getattr(cache, "_mp", None) is None and getattr(cache, "_mp_rows", None) is None:
        return [0] * int(rows)
    return [0 if m is None else m.delta for m in multipole_row_states(cache, rows)]


def extract_multipole_row(cache, idx: int):
    states = multipole_row_states(cache)
    pins = multipole_row_pins(cache)
    if getattr(cache, "keys", None) is None:
        if idx < len(states) and states[idx] is not None:
            cls = getattr(cache, "_mp_cls", MultipoleKVCache)
            out = cls(pins[idx] if idx < len(pins) else 0)
            out._mp = states[idx]
            return out
        return KVCache()
    k = cache.extract(idx)
    if idx < len(states) and states[idx] is not None:
        cls = getattr(cache, "_mp_cls", MultipoleKVCache)
        out = cls(pins[idx])
        out.keys, out.values, out.offset = k.keys, k.values, k.offset
        out._mp = states[idx]
        return out
    return k


def extend_batch_multipole(dst, src_states, src_pins, src_cls, dst_states, dst_pins, dst_cls) -> None:
    all_states = tuple(dst_states) + tuple(src_states)
    all_pins = tuple(dst_pins) + tuple(src_pins)
    cls = dst_cls or src_cls
    if any(s is not None for s in all_states) or cls is not None:
        set_batch_multipole(dst, all_states, all_pins, cls)


def filter_batch_multipole(cache, indices) -> None:
    row_states = getattr(cache, "_mp_rows", None)
    mp = getattr(cache, "_mp", None)
    if row_states is None and mp is None:
        return
    idx_list = indices.tolist() if hasattr(indices, "tolist") else list(indices)
    states = row_states if row_states is not None else (mp,)
    row_pins = getattr(cache, "_mp_pins", None)
    pins = row_pins if row_pins is not None else (int(getattr(cache, "pinned_prefix", 0) or 0),)
    set_batch_multipole(
        cache,
        [states[i] if i < len(states) else None for i in idx_list],
        [pins[i] if i < len(pins) else 0 for i in idx_list],
        getattr(cache, "_mp_cls", MultipoleKVCache),
    )


def place_batch_multipole(dst, dst_idx: int, src, src_idx: int) -> None:
    if (
        getattr(dst, "_mp_rows", None) is None
        and getattr(dst, "_mp", None) is None
        and getattr(src, "_mp_rows", None) is None
        and getattr(src, "_mp", None) is None
    ):
        return
    d_states = list(multipole_row_states(dst))
    d_pins = list(multipole_row_pins(dst))
    s_states = multipole_row_states(src)
    s_pins = multipole_row_pins(src)
    d_states[dst_idx] = s_states[src_idx] if src_idx < len(s_states) else None
    d_pins[dst_idx] = s_pins[src_idx] if src_idx < len(s_pins) else 0
    cls = getattr(dst, "_mp_cls", None) or getattr(src, "_mp_cls", MultipoleKVCache)
    set_batch_multipole(dst, d_states, d_pins, cls)


class MultipoleKVCache(KVCache):
    """Single-stream KVCache carrying immutable multipole tree state across BatchKVCache merges and disk snapshots."""

    def __init__(self, pinned_prefix: int = 0):
        super().__init__()
        self._mp = MultipoleState()
        self.pinned_prefix: int = pinned_prefix

    def is_trimmable(self) -> bool:
        return self._mp.delta == 0

    def trim(self, n: int) -> int:
        tail = self.offset - (self._mp.sink + self._mp.cells) if self._mp.delta > 0 else self.offset
        n = max(0, min(int(n), max(0, tail)))
        self.offset -= n
        return n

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
        set_batch_multipole(
            b,
            tuple(getattr(c, "_mp", None) for c in caches),
            tuple(getattr(c, "pinned_prefix", 0) for c in caches),
            type(self),
        )
        return b

    def filter(self, batch_indices: mx.array):
        idx_list = batch_indices.tolist() if hasattr(batch_indices, "tolist") else list(batch_indices)
        if not idx_list:
            self.keys = self.values = None
            self.offset = 0
            self._mp = MultipoleState()
            return
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        if self._mp.bias is not None:
            self._mp = replace(self._mp, bias=self._mp.bias[batch_indices])


# Register with mlx_lm.models.cache so save_prompt_cache / load_prompt_cache round-trip .safetensors snapshots.
_mlx_cache.MultipoleKVCache = MultipoleKVCache


def multipole_delta(cache) -> int:
    mp = getattr(cache, "_mp", None)
    if mp is not None:
        return mp.delta
    states = multipole_row_states(cache)
    return 0 if (len(states) != 1 or states[0] is None) else states[0].delta


def multipole_bias(cache) -> mx.array | None:
    mp = getattr(cache, "_mp", None)
    if mp is not None:
        return mp.bias
    states = multipole_row_states(cache)
    return None if (len(states) != 1 or states[0] is None) else states[0].bias


def has_multipole_bias(cache) -> bool:
    if getattr(cache, "_mp", None) is None and getattr(cache, "_mp_rows", None) is None:
        return False
    return any(m is not None and m.bias is not None for m in multipole_row_states(cache))


def all_multipole_bias(cache, rows: int | None = None) -> bool:
    if getattr(cache, "_mp", None) is None and getattr(cache, "_mp_rows", None) is None:
        return False
    states = multipole_row_states(cache, rows)
    return bool(states) and all(m is not None and m.bias is not None for m in states)


def trim_multipole(cache, n: int) -> int:
    """Fail-closed trim of ``n`` uncompacted tail tokens across single-stream or batched multipole caches.

    Never silently under-trims (like ``MultipoleKVCache.trim`` clamping) and never slices into
    compacted tree cells (like ``BatchKVCache.trim``). Raises ``ValueError`` if ``n`` exceeds any row's tail.
    """
    n = int(n)
    if n < 0:
        raise ValueError(f"trim_multipole requires n >= 0 (got {n})")
    if n == 0:
        return 0
    if hasattr(cache, "_idx"):
        phys = int(cache._idx)
        b = _batch_rows(cache)
        states = multipole_row_states(cache, b)
        pad = getattr(cache, "left_padding", None)
        pads = [max(0, int(p)) for p in pad.tolist()] if pad is not None else [0] * b
        for i in range(b):
            m_i = states[i]
            prot = (m_i.sink + m_i.cells) if (m_i is not None and m_i.delta > 0) else 0
            avail = phys - pads[i] - prot
            if n > avail:
                raise ValueError(
                    f"trim_multipole({n}) exceeds available tail ({avail}) on batch row {i} "
                    f"(phys={phys}, pad={pads[i]}, protected={prot})"
                )
        trimmed = cache.trim(n)
        if trimmed != n:
            raise RuntimeError(f"BatchKVCache.trim({n}) returned {trimmed}")
        return n
    mp = getattr(cache, "_mp", None)
    phys = int(cache.offset)
    prot = (mp.sink + mp.cells) if (mp is not None and mp.delta > 0) else 0
    avail = phys - prot
    if n > avail:
        raise ValueError(
            f"trim_multipole({n}) exceeds available tail ({avail}) (phys={phys}, protected={prot})"
        )
    trimmed = cache.trim(n)
    if trimmed != n:
        raise RuntimeError(f"KVCache.trim({n}) returned {trimmed}")
    return n


def multipole_mask(cache, total_len: int, num_q_heads: int, dtype) -> mx.array | None:
    """Additive SDPA log-mass bias (B, H, 1, total_len) for a compacted or mixed batch cache, or None when uncompacted."""
    if getattr(cache, "_mp", None) is None and getattr(cache, "_mp_rows", None) is None:
        return None
    states = multipole_row_states(cache)
    if not any(m is not None and m.bias is not None for m in states):
        return None
    B = len(states)
    pad = getattr(cache, "left_padding", None)
    pad0 = max(0, int(pad.tolist()[0])) if (pad is not None and B == 1) else 0
    if B == 1 and pad0 == 0:
        mp = states[0]
        _, HK, cells = mp.bias.shape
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
            parts.append(mx.zeros((1, num_q_heads, 1, sink), dtype=dtype))
        if take > 0:
            parts.append(bias_t[:, :, None, :])
        if tail_cap > 0:
            parts.append(mx.zeros((1, num_q_heads, 1, tail_cap), dtype=dtype))
        buf = mx.concatenate(parts, axis=3)
        cache._mp_mask_buf = (mp.bias, num_q_heads, dtype, sink, take, buf)
        return buf[..., :total_len]

    pads = [max(0, int(p)) for p in pad.tolist()] if pad is not None else [0] * B
    hk = next(int(m.bias.shape[1]) for m in states if m is not None and m.bias is not None)
    rows = []
    for b in range(B):
        p_b = min(pads[b], total_len)
        rem = total_len - p_b
        m_b = states[b]
        parts = []
        if p_b > 0:
            parts.append(mx.full((1, num_q_heads, 1, p_b), -mx.inf, dtype=dtype))
        if rem > 0:
            if m_b is None or m_b.bias is None:
                parts.append(mx.zeros((1, num_q_heads, 1, rem), dtype=dtype))
            else:
                cells_b = int(m_b.bias.shape[2])
                sink_b = min(m_b.sink, rem)
                take_b = min(cells_b, max(0, rem - sink_b))
                tail_b = max(0, rem - sink_b - take_b)
                bias_b = m_b.bias[:1, :, :take_b].astype(dtype)
                if num_q_heads != hk:
                    bias_b = mx.repeat(bias_b, num_q_heads // hk, axis=1)
                if sink_b > 0:
                    parts.append(mx.zeros((1, num_q_heads, 1, sink_b), dtype=dtype))
                if take_b > 0:
                    parts.append(bias_b[:, :, None, :])
                if tail_b > 0:
                    parts.append(mx.zeros((1, num_q_heads, 1, tail_b), dtype=dtype))
        rows.append(mx.concatenate(parts, axis=3) if len(parts) > 1 else parts[0])
    return mx.concatenate(rows, axis=0) if len(rows) > 1 else rows[0]


def _pool_group(
    k: mx.array,
    v: mx.array,
    b: mx.array | None,
    group: int,
    c2: float,
    qw_w,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pool ``group`` adjacent equal-mass cells (or raw tokens when ``b is None``) with pure ``ln(N_G)`` or optional variance bias."""
    B, HK, N, DH = k.shape
    g = N // group
    kf = k.astype(mx.float32).reshape(B, HK, g, group, DH)
    vf = v.astype(mx.float32).reshape(B, HK, g, group, v.shape[3])
    km = mx.mean(kf, axis=3)
    vm = mx.mean(vf, axis=3)
    log_g = math.log(float(group))
    base_b = mx.full((B, HK, g), log_g, dtype=mx.float32) if b is None else (log_g + mx.mean(b.reshape(B, HK, g, group), axis=-1))
    if qw_w is None:
        return km.astype(k.dtype), vm.astype(v.dtype), base_b
    # Shift-invariant centered variance in f32 avoids E[k^2] - E[k]^2 cancellation on bf16/fp16 keys.
    between_var = mx.mean(mx.square(kf - km[:, :, :, None, :]), axis=3)
    var_term = c2 * mx.sum(between_var * qw_w, axis=-1)
    return km.astype(k.dtype), vm.astype(v.dtype), base_b + var_term


def compact_multipole_kv(
    cache,
    *,
    scale: float,
    qw_sq=None,
    chunk: int = 16,
    sink: int = 16,
    tail: int = 256,
    radix: int = 4,
    level_cap: int = 256,
    min_batch_chunks: int = 4,
) -> bool:
    """Compact middle tokens of an unpadded B=1 KVCache or BatchKVCache into an O(log T) multipole cascade."""
    if getattr(cache, "want_states", False):
        return False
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
    if qw_sq is None or (not isinstance(qw_sq, mx.array) and float(qw_sq) == 0.0):
        qw_w = None
    else:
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
    if hasattr(cache, "_idx"):
        cache._mp_rows = (cache._mp,)
        cache._mp_pins = (int(getattr(cache, "pinned_prefix", 0) or 0),)
    if hasattr(cache, "_mp_mask_buf"):
        cache._mp_mask_buf = None
    return True
