"""Zero-CoW shared-prefix + private-suffix KV cache primitives.

Modeled on ``ddalcu/mlx-serve`` PR #1692:
  - ``FrozenPrefix``: immutable, reference-counted KV (or compacted Qwen4 indexer) prefix [0..P).
  - ``SplitKVCache``: single-stream ``KVCache`` backed by ``FrozenPrefix`` + small mutable private tail.
  - ``SplitIndexerCache``: ``SplitKVCache`` storing 1-in-4 pooled ``gvals`` + <=3 ``raw_tail`` (-87.5% RAM).
  - ``SharedBatchSplitKVCache``: batched ``BatchKVCache`` sharing one ``FrozenPrefix`` across ``B`` rows
    with a packed ``(B, HK, T_priv, DH)`` private tail slab (zero prefix replication).

All classes preserve full ``KVCache`` / ``BatchKVCache`` compatibility (lazy ``to_concat()`` fallback
for non-2-segment kernels and ``save_prompt_cache`` / ``load_prompt_cache`` registration).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import mlx.core as mx
from mlx_lm.models import cache as _mlx_cache
from mlx_lm.models.cache import BatchKVCache, KVCache, create_causal_mask, dynamic_roll

MIN_SPLIT_PREFIX_NON_NAX = 12288
MIN_SPLIT_PREFIX_SHARED = 2048


def split_kv_enabled() -> bool:
    return os.environ.get("LOCALS_SPLIT_KV", "1") != "0"


def split_threshold(concurrency: int = 1) -> int:
    if concurrency >= 2:
        env = os.environ.get("LOCALS_SPLIT_MIN_SHARED")
        return max(1, int(env)) if env else MIN_SPLIT_PREFIX_SHARED
    env = os.environ.get("LOCALS_SPLIT_MIN_SINGLE")
    return max(1, int(env)) if env else MIN_SPLIT_PREFIX_NON_NAX


def _sync_host_pads(c: Any) -> None:
    pad = getattr(c, "left_padding", None)
    if pad is not None:
        c._host_pads = (pad, [int(p) for p in pad.tolist()])


@dataclass(frozen=True)
class FrozenPrefix:
    """Immutable shared prefix [0..length). Never mutated after creation."""

    keys: Optional[mx.array]
    values: Optional[mx.array]
    length: int
    raw_tail: Optional[mx.array] = None
    ratio: int = 4
    is_indexer: bool = False

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.keys, self.values, self.raw_tail) if isinstance(a, mx.array))

    def __deepcopy__(self, memo: Dict[int, Any]) -> "FrozenPrefix":
        memo[id(self)] = self
        return self


def _expand_indexer_prefix(prefix: FrozenPrefix) -> Tuple[mx.array, mx.array]:
    """Reconstruct contiguous (1, 1, P, D) (keys, values) from a compacted indexer prefix for legacy consumers."""
    P = prefix.length
    r = prefix.ratio
    gvals = prefix.values
    D = gvals.shape[3]
    dtype = gvals.dtype
    G_p = gvals.shape[2]

    if G_p > 0:
        # Place each pooled group vector at offset (r - 1) within its r-wide block.
        padded = mx.pad(gvals[:, :, :, None, :], [(0, 0), (0, 0), (0, 0), (r - 1, 0), (0, 0)])
        vals_full = padded.reshape(1, 1, G_p * r, D)
    else:
        vals_full = mx.zeros((1, 1, 0, D), dtype=dtype)
    rem = P - G_p * r
    if rem > 0:
        vals_full = mx.concatenate([vals_full, mx.zeros((1, 1, rem, D), dtype=dtype)], axis=2)

    keys_head = mx.zeros((1, 1, G_p * r, D), dtype=dtype)
    if prefix.raw_tail is not None and prefix.raw_tail.shape[2] > 0:
        keys_full = mx.concatenate([keys_head, prefix.raw_tail], axis=2)
    else:
        keys_full = keys_head
    return keys_full, vals_full


class SplitKVCache(KVCache):
    """Single-stream KV cache backed by an immutable ``FrozenPrefix`` plus a small mutable private suffix."""

    step = 256

    def __init__(
        self,
        prefix: Optional[FrozenPrefix] = None,
        tail_k: Optional[mx.array] = None,
        tail_v: Optional[mx.array] = None,
        tail_len: int = 0,
    ) -> None:
        self._init_done = False
        super().__init__()
        self.prefix: Optional[FrozenPrefix] = prefix
        self._tail_k: Optional[mx.array] = tail_k
        self._tail_v: Optional[mx.array] = tail_v
        self._tail_len: int = int(tail_len)
        self.offset: int = (prefix.length if prefix is not None else 0) + self._tail_len
        self._init_done = True

    @property
    def prefix_len(self) -> int:
        return self.prefix.length if self.prefix is not None else 0

    @property
    def prefix_keys(self) -> Optional[mx.array]:
        return None if self.prefix is None else self.prefix.keys

    @property
    def prefix_values(self) -> Optional[mx.array]:
        return None if self.prefix is None else self.prefix.values

    @property
    def tail_keys(self) -> Optional[mx.array]:
        if self._tail_k is None or self._tail_len == 0:
            return None
        return self._tail_k[..., : self._tail_len, :]

    @property
    def tail_values(self) -> Optional[mx.array]:
        if self._tail_v is None or self._tail_len == 0:
            return None
        return self._tail_v[..., : self._tail_len, :]

    @property
    def keys(self) -> Optional[mx.array]:
        if not getattr(self, "_init_done", False):
            return None
        return self.to_concat()[0]

    @keys.setter
    def keys(self, val: Optional[mx.array]) -> None:
        if not getattr(self, "_init_done", False):
            return
        if val is None:
            self.prefix = None
            self._tail_k = None
            self._tail_len = 0
            self.offset = 0
            return
        # Replacing full keys resets into tail storage without mutating any shared FrozenPrefix.
        self.prefix = None
        self._tail_k = val
        self._tail_len = min(self.offset, val.shape[2])

    @property
    def values(self) -> Optional[mx.array]:
        if not getattr(self, "_init_done", False):
            return None
        return self.to_concat()[1]

    @values.setter
    def values(self, val: Optional[mx.array]) -> None:
        if not getattr(self, "_init_done", False):
            return
        if val is None:
            self._tail_v = None
            return
        self._tail_v = val

    @property
    def prefix_nbytes(self) -> int:
        return 0 if self.prefix is None else self.prefix.nbytes

    @property
    def tail_nbytes(self) -> int:
        n = 0
        if self._tail_k is not None:
            n += self._tail_k.nbytes
        if self._tail_v is not None:
            n += self._tail_v.nbytes
        return n

    @property
    def nbytes(self) -> int:
        return self.prefix_nbytes + self.tail_nbytes

    def to_concat(self) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        tk = self.tail_keys
        tv = self.tail_values
        if self.prefix is None:
            return tk, tv
        pk, pv = self.prefix.keys, self.prefix.values
        if tk is None:
            return pk, pv
        return mx.concatenate([pk, tk], axis=2), mx.concatenate([pv, tv], axis=2)

    def keys_and_values(self) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        return self.to_concat()

    def to_kv_cache(self) -> KVCache:
        kv = KVCache()
        k, v = self.to_concat()
        if k is not None:
            kv.keys = mx.contiguous(k)
            kv.values = mx.contiguous(v)
            kv.offset = self.offset
        return kv

    def reserve(self, upto: int) -> None:
        need_tail = max(0, int(upto) - self.prefix_len)
        if need_tail == 0:
            return
        step = self.step
        need = -(-need_tail // step) * step
        if self._tail_k is None:
            if self.prefix is None or self.prefix.keys is None:
                return
            B, HK, _, Dk = self.prefix.keys.shape
            Dv = self.prefix.values.shape[3]
            self._tail_k = mx.zeros((B, HK, need, Dk), dtype=self.prefix.keys.dtype)
            self._tail_v = mx.zeros((B, HK, need, Dv), dtype=self.prefix.values.dtype)
            mx.eval(self._tail_k, self._tail_v)
            return
        have = self._tail_k.shape[2]
        if have >= need:
            return
        k, v = self._tail_k, self._tail_v
        self._tail_k = mx.concatenate([k, mx.zeros(k.shape[:2] + (need - have, k.shape[3]), k.dtype)], axis=2)
        self._tail_v = mx.concatenate([v, mx.zeros(v.shape[:2] + (need - have, v.shape[3]), v.dtype)], axis=2)
        mx.eval(self._tail_k, self._tail_v)

    def update_tail(self, keys: mx.array, values: mx.array) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        """Append ``(keys, values)`` into the private suffix slab without touching or concatenating ``prefix``."""
        prev = self._tail_len
        seq_len = keys.shape[2]
        if self._tail_k is None or (prev + seq_len) > self._tail_k.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + seq_len - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            grow = self._tail_k is not None and self._tail_k.shape[2] >= 4096
            if self._tail_k is not None:
                if prev % self.step != 0:
                    self._tail_k = self._tail_k[..., :prev, :]
                    self._tail_v = self._tail_v[..., :prev, :]
                self._tail_k = mx.concatenate([self._tail_k, new_k], axis=2)
                self._tail_v = mx.concatenate([self._tail_v, new_v], axis=2)
            else:
                self._tail_k, self._tail_v = new_k, new_v
            if grow:
                mx.eval(self._tail_k, self._tail_v)

        self._tail_len += seq_len
        self.offset = self.prefix_len + self._tail_len
        self._tail_k[..., prev : self._tail_len, :] = keys
        self._tail_v[..., prev : self._tail_len, :] = values
        return self.tail_keys, self.tail_values

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        self.update_tail(keys, values)
        return self.keys_and_values()

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.prefix is None and self._tail_len == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = max(0, min(int(n), self.offset))
        if n == 0:
            return 0
        if n <= self._tail_len:
            self._tail_len -= n
            self.offset -= n
            return n
        rem = n - self._tail_len
        self._tail_k = self._tail_v = None
        self._tail_len = 0
        if self.prefix is not None:
            new_p = max(0, self.prefix.length - rem)
            if new_p == 0:
                self.prefix = None
            else:
                self.prefix = FrozenPrefix(
                    keys=None if self.prefix.keys is None else self.prefix.keys[..., :new_p, :],
                    values=None if self.prefix.values is None else self.prefix.values[..., :new_p, :],
                    length=new_p,
                    raw_tail=self.prefix.raw_tail,
                    ratio=self.prefix.ratio,
                    is_indexer=self.prefix.is_indexer,
                )
        self.offset -= n
        return n

    def slice_prefix(self, n: int) -> "SplitKVCache":
        """Zero-CoW slice covering [0..n)."""
        n = max(0, min(int(n), self.offset))
        p = self.prefix_len
        if n >= p:
            t_n = n - p
            tk = mx.contiguous(self._tail_k[..., :t_n, :]) if (t_n > 0 and self._tail_k is not None) else None
            tv = mx.contiguous(self._tail_v[..., :t_n, :]) if (t_n > 0 and self._tail_v is not None) else None
            return SplitKVCache(prefix=self.prefix, tail_k=tk, tail_v=tv, tail_len=t_n)
        if n == 0 or self.prefix is None:
            return SplitKVCache()
        narrowed = FrozenPrefix(
            keys=None if self.prefix.keys is None else self.prefix.keys[..., :n, :],
            values=None if self.prefix.values is None else self.prefix.values[..., :n, :],
            length=n,
        )
        return SplitKVCache(prefix=narrowed)

    def shallow_clone(self) -> "SplitKVCache":
        """Clone wrapper sharing ``prefix`` and evaluated tail array refs (CoW-safe for SPSC writer)."""
        return SplitKVCache(
            prefix=self.prefix,
            tail_k=self.tail_keys,
            tail_v=self.tail_values,
            tail_len=self._tail_len,
        )

    def __deepcopy__(self, memo: Dict[int, Any]) -> "SplitKVCache":
        tk = mx.contiguous(self._tail_k[..., : self._tail_len, :]) if (self._tail_len > 0 and self._tail_k is not None) else None
        tv = mx.contiguous(self._tail_v[..., : self._tail_len, :]) if (self._tail_len > 0 and self._tail_v is not None) else None
        out = SplitKVCache(prefix=self.prefix, tail_k=tk, tail_v=tv, tail_len=self._tail_len)
        memo[id(self)] = out
        return out

    @property
    def state(self):
        pk = None if self.prefix is None else self.prefix.keys
        pv = None if self.prefix is None else self.prefix.values
        P = 0 if self.prefix is None else self.prefix.length
        return (pk, pv, P, self.tail_keys, self.tail_values, self._tail_len, self.offset)

    @state.setter
    def state(self, v) -> None:
        if len(v) == 3:
            k, val, off = v
            self.prefix = None
            self._tail_k, self._tail_v = k, val
            self._tail_len = int(off)
            self.offset = int(off)
            return
        pk, pv, P, tk, tv, tlen, _off = v
        P = int(P or 0)
        self.prefix = FrozenPrefix(keys=pk, values=pv, length=P) if P > 0 else None
        self._tail_k = tk
        self._tail_v = tv
        self._tail_len = int(tlen or 0)
        self.offset = P + self._tail_len

    @classmethod
    def from_state(cls, state) -> "SplitKVCache":
        c = cls()
        c.state = state
        return c

    @classmethod
    def from_kv_cache(cls, kv: KVCache, prefix_len: Optional[int] = None) -> "SplitKVCache":
        """Promote a standard ``KVCache`` (or ``SplitKVCache``) into a ``SplitKVCache`` with immutable ``FrozenPrefix``."""
        if isinstance(kv, cls) and not isinstance(kv, SplitIndexerCache):
            if kv.prefix is not None and (prefix_len is None or prefix_len == kv.prefix.length) and kv._tail_len == 0:
                return kv
            k, v = kv.to_concat()
            off = kv.offset
        else:
            k, v, off = kv.keys, kv.values, int(kv.offset)
        if k is None or off <= 0:
            return cls()
        P = off if prefix_len is None else max(0, min(int(prefix_len), off))
        if P == 0:
            tk = mx.contiguous(k[..., :off, :])
            tv = mx.contiguous(v[..., :off, :])
            return cls(prefix=None, tail_k=tk, tail_v=tv, tail_len=off)
        pk = k if (k.shape[2] == P) else mx.contiguous(k[..., :P, :])
        pv = v if (v.shape[2] == P) else mx.contiguous(v[..., :P, :])
        mx.eval(pk, pv)
        prefix = FrozenPrefix(keys=pk, values=pv, length=P)
        tlen = off - P
        if tlen > 0:
            tk = mx.contiguous(k[..., P:off, :])
            tv = mx.contiguous(v[..., P:off, :])
            mx.eval(tk, tv)
            return cls(prefix=prefix, tail_k=tk, tail_v=tv, tail_len=tlen)
        return cls(prefix=prefix)

    @classmethod
    def merge(cls, caches: List[Any]) -> BatchKVCache:
        if (
            caches
            and all(isinstance(c, SplitKVCache) and type(c) is type(caches[0]) for c in caches)
            and caches[0].prefix is not None
            and all(c.prefix is caches[0].prefix for c in caches)
        ):
            return SharedBatchSplitKVCache.from_splits(caches)
        plain = [c.to_kv_cache() if isinstance(c, SplitKVCache) else c for c in caches]
        return BatchKVCache.merge(plain)


class SplitIndexerCache(SplitKVCache):
    """Qwen4 indexer split cache storing pooled 1-in-4 ``gvals`` + <=3 ``raw_tail`` on the frozen prefix."""

    def __init__(
        self,
        prefix: Optional[FrozenPrefix] = None,
        tail_k: Optional[mx.array] = None,
        tail_v: Optional[mx.array] = None,
        tail_len: int = 0,
    ) -> None:
        super().__init__(prefix=prefix, tail_k=tail_k, tail_v=tail_v, tail_len=tail_len)

    @property
    def prefix_gvals(self) -> Optional[mx.array]:
        return None if self.prefix is None else self.prefix.values

    @property
    def prefix_raw_tail(self) -> Optional[mx.array]:
        return None if self.prefix is None else self.prefix.raw_tail

    def to_concat(self) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        tk = self.tail_keys
        tv = self.tail_values
        if self.prefix is None:
            return tk, tv
        pk, pv = _expand_indexer_prefix(self.prefix)
        if tk is None:
            return pk, pv
        return mx.concatenate([pk, tk], axis=2), mx.concatenate([pv, tv], axis=2)

    def to_kv_cache(self) -> KVCache:
        kv = KVCache()
        k, v = self.to_concat()
        if k is not None:
            kv.keys = mx.contiguous(k)
            kv.values = mx.contiguous(v)
            kv.offset = self.offset
        return kv

    def reserve(self, upto: int) -> None:
        need_tail = max(0, int(upto) - self.prefix_len)
        if need_tail == 0:
            return
        step = self.step
        need = -(-need_tail // step) * step
        if self._tail_k is None:
            if self.prefix is None or self.prefix.values is None:
                return
            D = self.prefix.values.shape[3]
            dt = self.prefix.values.dtype
            self._tail_k = mx.zeros((1, 1, need, D), dtype=dt)
            self._tail_v = mx.zeros((1, 1, need, D), dtype=dt)
            mx.eval(self._tail_k, self._tail_v)
            return
        super().reserve(upto)

    def trim(self, n: int) -> int:
        n = max(0, min(int(n), self.offset))
        if n == 0:
            return 0
        if n <= self._tail_len:
            self._tail_len -= n
            self.offset -= n
            return n
        # Crossing back into compacted indexer prefix: reconstruct raw_tail from prefix if needed or shrink G_p.
        rem = n - self._tail_len
        self._tail_k = self._tail_v = None
        self._tail_len = 0
        if self.prefix is not None:
            new_p = max(0, self.prefix.length - rem)
            if new_p == 0:
                self.prefix = None
            else:
                r = self.prefix.ratio
                g_p = new_p // r
                gv = self.prefix.values[..., :g_p, :]
                new_rem = new_p - g_p * r
                old_g = self.prefix.values.shape[2]
                if new_p >= old_g * r and self.prefix.raw_tail is not None:
                    rt = self.prefix.raw_tail[..., :new_rem, :]
                elif new_rem > 0:
                    rt = mx.zeros((1, 1, new_rem, gv.shape[3]), dtype=gv.dtype)
                else:
                    rt = mx.zeros((1, 1, 0, gv.shape[3]), dtype=gv.dtype)
                self.prefix = FrozenPrefix(
                    keys=None,
                    values=gv,
                    length=new_p,
                    raw_tail=rt,
                    ratio=r,
                    is_indexer=True,
                )
        self.offset -= n
        return n

    def slice_prefix(self, n: int) -> "SplitIndexerCache":
        n = max(0, min(int(n), self.offset))
        p = self.prefix_len
        if n >= p:
            t_n = n - p
            tk = mx.contiguous(self._tail_k[..., :t_n, :]) if (t_n > 0 and self._tail_k is not None) else None
            tv = mx.contiguous(self._tail_v[..., :t_n, :]) if (t_n > 0 and self._tail_v is not None) else None
            return SplitIndexerCache(prefix=self.prefix, tail_k=tk, tail_v=tv, tail_len=t_n)
        c = self.__deepcopy__({})
        c.trim(self.offset - n)
        return c

    def shallow_clone(self) -> "SplitIndexerCache":
        return SplitIndexerCache(
            prefix=self.prefix,
            tail_k=self.tail_keys,
            tail_v=self.tail_values,
            tail_len=self._tail_len,
        )

    def __deepcopy__(self, memo: Dict[int, Any]) -> "SplitIndexerCache":
        tk = mx.contiguous(self._tail_k[..., : self._tail_len, :]) if (self._tail_len > 0 and self._tail_k is not None) else None
        tv = mx.contiguous(self._tail_v[..., : self._tail_len, :]) if (self._tail_len > 0 and self._tail_v is not None) else None
        out = SplitIndexerCache(prefix=self.prefix, tail_k=tk, tail_v=tv, tail_len=self._tail_len)
        memo[id(self)] = out
        return out

    @property
    def state(self):
        gv = None if self.prefix is None else self.prefix.values
        rt = None if self.prefix is None else self.prefix.raw_tail
        P = 0 if self.prefix is None else self.prefix.length
        r = 4 if self.prefix is None else self.prefix.ratio
        return (gv, rt, P, r, self.tail_keys, self.tail_values, self._tail_len, self.offset)

    @state.setter
    def state(self, v) -> None:
        gv, rt, P, r, tk, tv, tlen, _off = v
        P = int(P or 0)
        self.prefix = (
            FrozenPrefix(keys=None, values=gv, length=P, raw_tail=rt, ratio=int(r or 4), is_indexer=True)
            if P > 0
            else None
        )
        self._tail_k = tk
        self._tail_v = tv
        self._tail_len = int(tlen or 0)
        self.offset = P + self._tail_len

    @classmethod
    def from_state(cls, state) -> "SplitIndexerCache":
        c = cls()
        c.state = state
        return c

    @classmethod
    def from_kv_cache(
        cls,
        kv: KVCache,
        prefix_len: Optional[int] = None,
        ratio: int = 4,
    ) -> "SplitIndexerCache":
        if isinstance(kv, cls):
            if kv.prefix is not None and (prefix_len is None or prefix_len == kv.prefix.length) and kv._tail_len == 0:
                return kv
            k, v = kv.to_concat()
            off = kv.offset
        else:
            k, v, off = kv.keys, kv.values, int(kv.offset)
        if k is None or v is None or off <= 0:
            return cls()
        P = off if prefix_len is None else max(0, min(int(prefix_len), off))
        if P == 0:
            tk = mx.contiguous(k[..., :off, :])
            tv = mx.contiguous(v[..., :off, :])
            return cls(prefix=None, tail_k=tk, tail_v=tv, tail_len=off)
        g_p = P // ratio
        gvals = (
            mx.contiguous(v[..., ratio - 1 : g_p * ratio : ratio, :])
            if g_p > 0
            else mx.zeros((1, 1, 0, v.shape[3]), dtype=v.dtype)
        )
        rem = P - g_p * ratio
        raw_tail = (
            mx.contiguous(k[..., g_p * ratio : P, :])
            if rem > 0
            else mx.zeros((1, 1, 0, k.shape[3]), dtype=k.dtype)
        )
        mx.eval(gvals, raw_tail)
        prefix = FrozenPrefix(keys=None, values=gvals, length=P, raw_tail=raw_tail, ratio=ratio, is_indexer=True)
        tlen = off - P
        if tlen > 0:
            tk = mx.contiguous(k[..., P:off, :])
            tv = mx.contiguous(v[..., P:off, :])
            mx.eval(tk, tv)
            return cls(prefix=prefix, tail_k=tk, tail_v=tv, tail_len=tlen)
        return cls(prefix=prefix)


class SharedBatchSplitKVCache(BatchKVCache):
    """Batched KV cache sharing one immutable ``FrozenPrefix`` across ``B`` rows with a packed private tail slab."""

    step = 256

    def __init__(
        self,
        prefix: FrozenPrefix,
        left_padding: List[int],
        tail_k: Optional[mx.array] = None,
        tail_v: Optional[mx.array] = None,
        tail_idx: int = 0,
    ) -> None:
        self._init_done = False
        super().__init__(left_padding)
        self.prefix: FrozenPrefix = prefix
        self._tail_k: Optional[mx.array] = tail_k
        self._tail_v: Optional[mx.array] = tail_v
        self._tail_idx: int = int(tail_idx)
        P = prefix.length
        self._idx = P + self._tail_idx
        self.offset = mx.array([P + self._tail_idx - p for p in left_padding])
        _sync_host_pads(self)
        self._init_done = True

    @property
    def prefix_len(self) -> int:
        return self.prefix.length

    @property
    def prefix_keys(self) -> Optional[mx.array]:
        return self.prefix.keys

    @property
    def prefix_values(self) -> Optional[mx.array]:
        return self.prefix.values

    @property
    def tail_keys(self) -> Optional[mx.array]:
        if self._tail_k is None or self._tail_idx == 0:
            return None
        return self._tail_k[..., : self._tail_idx, :]

    @property
    def tail_values(self) -> Optional[mx.array]:
        if self._tail_v is None or self._tail_idx == 0:
            return None
        return self._tail_v[..., : self._tail_idx, :]

    @property
    def prefix_nbytes(self) -> int:
        return self.prefix.nbytes

    @property
    def tail_nbytes(self) -> int:
        n = 0
        if self._tail_k is not None:
            n += self._tail_k.nbytes
        if self._tail_v is not None:
            n += self._tail_v.nbytes
        return n

    @property
    def nbytes(self) -> int:
        return self.prefix.nbytes + self.tail_nbytes

    @property
    def keys(self) -> Optional[mx.array]:
        if not getattr(self, "_init_done", False):
            return None
        return self.to_concat()[0]

    @keys.setter
    def keys(self, val: Optional[mx.array]) -> None:
        if not getattr(self, "_init_done", False):
            return
        if val is None:
            self._tail_k = None
            self._tail_idx = 0
            self._idx = self.prefix.length
            return
        # Called only if external BatchKVCache code rolls/slices full keys; keep in tail if converted.
        P = self.prefix.length
        if val.shape[2] >= P:
            self._tail_k = val[..., P:, :]

    @property
    def values(self) -> Optional[mx.array]:
        if not getattr(self, "_init_done", False):
            return None
        return self.to_concat()[1]

    @values.setter
    def values(self, val: Optional[mx.array]) -> None:
        if not getattr(self, "_init_done", False):
            return
        if val is None:
            self._tail_v = None
            return
        P = self.prefix.length
        if val.shape[2] >= P:
            self._tail_v = val[..., P:, :]

    def _prefix_kv(self) -> Tuple[mx.array, mx.array]:
        if self.prefix.is_indexer:
            return _expand_indexer_prefix(self.prefix)
        return self.prefix.keys, self.prefix.values

    def to_concat(self) -> Tuple[mx.array, mx.array]:
        pk, pv = self._prefix_kv()
        B = int(self.left_padding.shape[0])
        P = self.prefix.length
        _, HK, _, Dk = pk.shape
        Dv = pv.shape[3]
        pk_b = mx.broadcast_to(pk, (B, HK, P, Dk))
        pv_b = mx.broadcast_to(pv, (B, HK, P, Dv))
        if self._tail_k is None or self._tail_idx == 0:
            return pk_b, pv_b

        hp = getattr(self, "_host_pads", None)
        pads = hp[1] if (hp is not None and hp[0] is self.left_padding) else [int(p) for p in self.left_padding.tolist()]
        tk = self._tail_k[..., : self._tail_idx, :]
        tv = self._tail_v[..., : self._tail_idx, :]
        if not any(pads):
            return mx.concatenate([pk_b, tk], axis=2), mx.concatenate([pv_b, tv], axis=2)

        # Ragged rows: right-justify [prefix, valid_tail] so all left_padding[b] sits at [0..left_padding[b]).
        T_total = P + self._tail_idx
        out_k = mx.zeros((B, HK, T_total, Dk), dtype=pk.dtype)
        out_v = mx.zeros((B, HK, T_total, Dv), dtype=pv.dtype)
        for b, p in enumerate(pads):
            valid_t = self._tail_idx - p
            if p + P <= T_total:
                out_k[b : b + 1, :, p : p + P, :] = pk
                out_v[b : b + 1, :, p : p + P, :] = pv
            if valid_t > 0:
                out_k[b : b + 1, :, p + P : T_total, :] = tk[b : b + 1, :, p : self._tail_idx, :]
                out_v[b : b + 1, :, p + P : T_total, :] = tv[b : b + 1, :, p : self._tail_idx, :]
        return out_k, out_v

    def keys_and_values(self) -> Tuple[mx.array, mx.array]:
        return self.to_concat()

    def to_batch_kv_cache(self) -> BatchKVCache:
        k, v = self.to_concat()
        hp = getattr(self, "_host_pads", None)
        pads = list(hp[1]) if (hp is not None and hp[0] is self.left_padding) else [int(p) for p in self.left_padding.tolist()]
        b = BatchKVCache(pads)
        b.keys = mx.contiguous(k)
        b.values = mx.contiguous(v)
        b.offset = mx.array(self.offset)
        b._idx = int(self._idx)
        _sync_host_pads(b)
        return b

    def reserve(self, upto: int) -> None:
        need_tail = max(0, int(upto) - self.prefix.length)
        if need_tail == 0:
            return
        step = self.step
        need = -(-need_tail // step) * step
        B = int(self.left_padding.shape[0])
        if self._tail_k is None:
            pk, pv = self._prefix_kv()
            _, HK, _, Dk = pk.shape
            Dv = pv.shape[3]
            self._tail_k = mx.zeros((B, HK, need, Dk), dtype=pk.dtype)
            self._tail_v = mx.zeros((B, HK, need, Dv), dtype=pv.dtype)
            mx.eval(self._tail_k, self._tail_v)
            return
        have = self._tail_k.shape[2]
        if have >= need:
            return
        k, v = self._tail_k, self._tail_v
        self._tail_k = mx.concatenate([k, mx.zeros(k.shape[:2] + (need - have, k.shape[3]), k.dtype)], axis=2)
        self._tail_v = mx.concatenate([v, mx.zeros(v.shape[:2] + (need - have, v.shape[3]), v.dtype)], axis=2)
        mx.eval(self._tail_k, self._tail_v)

    def update_tail(self, keys: mx.array, values: mx.array) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        """Append ``(keys, values)`` into the private tail slab without touching or concatenating ``prefix``."""
        prev = self._tail_idx
        seq_len = keys.shape[2]
        if self._tail_k is None or (prev + seq_len) > self._tail_k.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + seq_len - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            grow = self._tail_k is not None and self._tail_k.shape[2] >= 4096
            if self._tail_k is not None:
                if prev % self.step != 0:
                    self._tail_k = self._tail_k[..., :prev, :]
                    self._tail_v = self._tail_v[..., :prev, :]
                self._tail_k = mx.concatenate([self._tail_k, new_k], axis=2)
                self._tail_v = mx.concatenate([self._tail_v, new_v], axis=2)
            else:
                self._tail_k, self._tail_v = new_k, new_v
            if grow:
                mx.eval(self._tail_k, self._tail_v)

        self.offset = self.offset + seq_len
        self._tail_idx += seq_len
        self._idx = self.prefix.length + self._tail_idx
        self._tail_k[..., prev : self._tail_idx, :] = keys
        self._tail_v[..., prev : self._tail_idx, :] = values
        return self.tail_keys, self.tail_values

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        self.update_tail(keys, values)
        return self.keys_and_values()

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None) -> None:
        if left_padding is not None:
            if self._tail_k is not None:
                raise ValueError("Left padding can only be added to an empty SharedBatchSplitKVCache")
            lp = mx.array(left_padding)
            self.left_padding = self.left_padding + lp
            self.offset = self.offset - lp
            _sync_host_pads(self)
        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self) -> None:
        if self._right_padding is not None:
            padding = self._right_padding
            if self._tail_k is not None:
                self._tail_k = dynamic_roll(self._tail_k, padding[:, None], axis=2)
                self._tail_v = dynamic_roll(self._tail_v, padding[:, None], axis=2)
            self.offset = self.offset - padding
            self.left_padding = self.left_padding + padding
            self._right_padding = None
            _sync_host_pads(self)

    def trim(self, n: int) -> int:
        n = max(0, min(int(n), self._tail_idx))
        self._tail_idx -= n
        self._idx = self.prefix.length + self._tail_idx
        self.offset = self.offset - n
        return n

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        return create_causal_mask(N, offset=self._idx, left_padding=self.left_padding, **kwargs)

    def filter(self, batch_indices: mx.array) -> None:
        if self._tail_k is not None:
            self._tail_k = self._tail_k[batch_indices]
            self._tail_v = self._tail_v[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]
        min_left_pad = min(self.left_padding.tolist())
        if min_left_pad > 0:
            if self._tail_k is not None:
                self._tail_k = self._tail_k[..., min_left_pad:, :]
                self._tail_v = self._tail_v[..., min_left_pad:, :]
            self._tail_idx = max(0, self._tail_idx - min_left_pad)
            self._idx = self.prefix.length + self._tail_idx
            self.left_padding = self.left_padding - min_left_pad
        _sync_host_pads(self)

    def compact(self) -> None:
        if self._tail_k is not None:
            hp = getattr(self, "_host_pads", None)
            pads = hp[1] if (hp is not None and hp[0] is self.left_padding) else self.left_padding.tolist()
            m = min(pads)
            if m >= self.step and m <= self._tail_idx:
                self._tail_k = self._tail_k[..., m:, :]
                self._tail_v = self._tail_v[..., m:, :]
                self._tail_idx -= m
                self._idx = self.prefix.length + self._tail_idx
                self.left_padding = self.left_padding - m
                _sync_host_pads(self)

    def extend(self, other: "BatchKVCache") -> None:
        if not (isinstance(other, SharedBatchSplitKVCache) and other.prefix is self.prefix):
            raise TypeError("SharedBatchSplitKVCache.extend requires matching FrozenPrefix")
        if self._tail_k is None and other._tail_k is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            _sync_host_pads(self)
            return

        max_idx = max(self._tail_idx, other._tail_idx)
        pk, pv = self._prefix_kv()
        _, H, _, D = pk.shape
        M = pv.shape[3]
        dtype = pk.dtype
        L1 = 0 if self._tail_k is None else self._tail_k.shape[2]
        L2 = 0 if other._tail_k is None else other._tail_k.shape[2]
        max_size = max(L1, L2, max_idx)

        def pad_tail(c: "SharedBatchSplitKVCache"):
            k, v = c._tail_k, c._tail_v
            if k is None:
                Bc = int(c.offset.shape[0])
                k = mx.zeros((Bc, H, 0, D), dtype=dtype)
                v = mx.zeros((Bc, H, 0, M), dtype=dtype)
            left = max_idx - c._tail_idx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                p = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, p)
                v = mx.pad(v, p)
            lp = c.left_padding + left
            return k, v, c.offset, lp

        self._tail_k, self._tail_v, self.offset, self.left_padding = map(
            mx.concatenate, zip(*(pad_tail(self), pad_tail(other)))
        )
        self._tail_idx = max_idx
        self._idx = self.prefix.length + self._tail_idx
        _sync_host_pads(self)

    def extract(self, idx: int) -> SplitKVCache:
        hp = getattr(self, "_host_pads", None)
        pad = hp[1][idx] if (hp is not None and hp[0] is self.left_padding) else int(self.left_padding[idx].item())
        valid_tail = max(0, self._tail_idx - pad)
        cls = SplitIndexerCache if self.prefix.is_indexer else SplitKVCache
        if valid_tail == 0 or self._tail_k is None:
            return cls(prefix=self.prefix)
        tk = mx.contiguous(self._tail_k[idx : idx + 1, :, pad : self._tail_idx, :])
        tv = mx.contiguous(self._tail_v[idx : idx + 1, :, pad : self._tail_idx, :])
        return cls(prefix=self.prefix, tail_k=tk, tail_v=tv, tail_len=valid_tail)

    def size(self) -> int:
        return self._idx

    def empty(self) -> bool:
        return False

    @property
    def state(self):
        return (
            self.prefix.keys,
            self.prefix.values,
            self.prefix.raw_tail,
            self.tail_keys,
            self.tail_values,
            self.offset,
            self.left_padding,
            self._idx,
            self._tail_idx,
        )

    @state.setter
    def state(self, v) -> None:
        _, _, _, tk, tv, off, lp, idx, tidx = v
        self._tail_k, self._tail_v = tk, tv
        self.offset = off
        self.left_padding = lp
        self._idx = int(idx)
        self._tail_idx = int(tidx)
        _sync_host_pads(self)

    @classmethod
    def from_single(cls, cache: SplitKVCache) -> "SharedBatchSplitKVCache":
        assert cache.prefix is not None
        return cls(
            prefix=cache.prefix,
            left_padding=[0],
            tail_k=cache._tail_k,
            tail_v=cache._tail_v,
            tail_idx=cache._tail_len,
        )

    @classmethod
    def from_splits(cls, caches: List[SplitKVCache]) -> "SharedBatchSplitKVCache":
        p0 = caches[0].prefix
        assert p0 is not None
        lengths = [c._tail_len for c in caches]
        max_len = max(lengths)
        if max_len == 0:
            return cls(prefix=p0, left_padding=[0] * len(caches))
        padding = [max_len - l for l in lengths]
        B = len(caches)
        if p0.is_indexer:
            pk, pv = _expand_indexer_prefix(p0)
        else:
            pk, pv = p0.keys, p0.values
        _, H, _, Dk = pk.shape
        Dv = pv.shape[3]
        dt = pk.dtype
        tk = mx.zeros((B, H, max_len, Dk), dtype=dt)
        tv = mx.zeros((B, H, max_len, Dv), dtype=dt)
        for i, (pad, c) in enumerate(zip(padding, caches)):
            if c._tail_len == 0 or c._tail_k is None:
                continue
            tk[i : i + 1, :, pad : pad + c._tail_len, :] = c._tail_k[..., : c._tail_len, :]
            tv[i : i + 1, :, pad : pad + c._tail_len, :] = c._tail_v[..., : c._tail_len, :]
        return cls(prefix=p0, left_padding=padding, tail_k=tk, tail_v=tv, tail_idx=max_len)


def indexer_layer_indices(lm: Any) -> Set[int]:
    """Return cache indices corresponding to Qwen4 indexer caches (empty set for other models)."""
    if lm is None:
        return set()
    body = getattr(lm, "model", lm)
    fam = type(body).__module__.rsplit(".", 1)[-1]
    if fam not in ("qwen4_moe", "qwen4_fast"):
        return set()
    extras_fn = getattr(body, "extras", None)
    layers = getattr(body, "layers", None)
    if not callable(extras_fn) or layers is None:
        return set()
    out: Set[int] = set()
    at = 0
    for layer, two in zip(layers, extras_fn()):
        if two and not getattr(layer, "is_linear", False):
            out.add(at + 1)
        at += 2 if two else 1
    mtp = getattr(lm, "mtp", None)
    if mtp is not None and getattr(mtp, "cache_entries", 0) >= 2:
        out.add(at + 1)
    return out


def promote_prompt_cache(
    cache: List[Any],
    lm: Any = None,
    *,
    concurrency: int = 1,
    min_len: Optional[int] = None,
    prefix_len: Optional[int] = None,
) -> List[Any]:
    """Promote qualifying plain ``KVCache`` layers to ``SplitKVCache`` / ``SplitIndexerCache`` in-place."""
    if not split_kv_enabled():
        return cache
    thresh = split_threshold(concurrency) if min_len is None else int(min_len)
    idx_set = indexer_layer_indices(lm)
    out: List[Any] = []
    for i, c in enumerate(cache):
        if getattr(c, "_mp", None) is not None or getattr(c, "bits", None) is not None:
            out.append(c)
            continue
        if isinstance(c, SplitKVCache):
            if c.prefix is None and c.offset >= thresh:
                p_len = c.offset if prefix_len is None else min(prefix_len, c.offset)
                cls = SplitIndexerCache if (isinstance(c, SplitIndexerCache) or i in idx_set) else SplitKVCache
                out.append(cls.from_kv_cache(c, prefix_len=p_len))
            else:
                out.append(c)
            continue
        if type(c) is KVCache and c.keys is not None and c.offset >= thresh:
            p_len = c.offset if prefix_len is None else min(prefix_len, c.offset)
            is_ix = i in idx_set and c.keys.shape[1] == 1
            cls = SplitIndexerCache if is_ix else SplitKVCache
            out.append(cls.from_kv_cache(c, prefix_len=p_len))
            continue
        out.append(c)
    return out


def deduplicated_cache_nbytes(entries: Iterable[List[Any]]) -> int:
    """Total RAM bytes across multiple cached prompt entries, billing each ``FrozenPrefix`` once."""
    seen_prefixes: Set[int] = set()
    total = 0
    for cache in entries:
        for c in cache:
            if isinstance(c, SplitKVCache):
                if c.prefix is not None:
                    pid = id(c.prefix)
                    if pid not in seen_prefixes:
                        seen_prefixes.add(pid)
                        total += c.prefix_nbytes
                total += c.tail_nbytes
            else:
                total += getattr(c, "nbytes", 0)
    return total


# Register with mlx_lm.models.cache so save_prompt_cache / load_prompt_cache round-trip split caches.
_mlx_cache.SplitKVCache = SplitKVCache
_mlx_cache.SplitIndexerCache = SplitIndexerCache
