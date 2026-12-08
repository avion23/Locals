"""Per-32-element int8 + bf16-scale recurrent prompt-cache codec (ported from Splash state_codec.h).

Compresses large float32 recurrent state tensors inside ArraysCache (e.g. Qwen4 / Qwen3.5 Gated DeltaNet
(1, 32, 128, 128) float32 states: 60.0 MiB -> 15.94 MiB across 30 layers, 3.765x smaller) when stored in
the in-memory LRUPromptCache (ChainCache) or on-disk PromptDiskCache (.safetensors), and restores float32
on cache fetch. Each 32-float block stores 32 signed int8 codes + 1 bf16 scale (34 bytes total):
  - Zero blocks map exactly to scale = 0, codes = 0 -> 0.0f.
  - Any block containing Inf or NaN stores a NaN bf16 scale (0x7fc0) via integer-magnitude comparison
    (safe under Metal fast-math), so non-finite blocks restore as NaN rather than spurious finite numbers.
Set LOCALS_STATE_CODEC_INT8=0 to disable.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

BLOCK = 32
PACKED_BYTES = 34  # 32 int8 codes + 2 bytes (1 bfloat16 scale)
MIN_ELEMENTS = 1024
META_KEY = "locals_state_codec"
META_PREFIX = "int8_g32_v1:"

_ENCODE_SRC = """
    // Two neighboring threads (pair = tid & ~1, half = tid & 1) cooperate on one 32-float block (16 floats each).
    const uint tid = thread_position_in_grid.x;
    const uint blk = tid >> 1;
    const uint half_id = tid & 1u;
    if (blk >= uint(n_blocks)) return;
    const device float* src = inp + size_t(blk) * 32u + half_id * 16u;
    uint amax = 0u;
    float vals[16];
    for (uint i = 0; i < 16u; i += 4u) {
        const float4 f = *reinterpret_cast<const device packed_float4*>(src + i);
        vals[i + 0] = f.x; vals[i + 1] = f.y; vals[i + 2] = f.z; vals[i + 3] = f.w;
        amax = max(amax, as_type<uint>(f.x) & 0x7fffffffu);
        amax = max(amax, as_type<uint>(f.y) & 0x7fffffffu);
        amax = max(amax, as_type<uint>(f.z) & 0x7fffffffu);
        amax = max(amax, as_type<uint>(f.w) & 0x7fffffffu);
    }
    amax = max(amax, simd_shuffle_xor(amax, 1));
    const bool fin = amax < 0x7f800000u;
    const bfloat16_t sc_bf = fin ? bfloat16_t(as_type<float>(amax) * (1.0f / 127.0f)) : bfloat16_t(0.0f);
    const ushort sc_bits = fin ? as_type<ushort>(sc_bf) : ushort(0x7fc0u);
    const float sc = float(sc_bf);
    device uchar* dst = out + size_t(blk) * 34u;
    device char* codes = reinterpret_cast<device char*>(dst) + half_id * 16u;
    for (uint i = 0; i < 16u; ++i) {
        const float v = vals[i];
        codes[i] = (fin && sc > 0.0f) ? char(clamp(metal::precise::rint(metal::precise::divide(v, sc)), -127.0f, 127.0f)) : char(0);
    }
    if (half_id == 0u) {
        dst[32] = uchar(sc_bits & 0xffu);
        dst[33] = uchar(sc_bits >> 8);
    }
"""

_DECODE_SRC = """
    const uint tid = thread_position_in_grid.x;
    const uint blk = tid >> 1;
    const uint half_id = tid & 1u;
    if (blk >= uint(n_blocks)) return;
    const device uchar* src = inp + size_t(blk) * 34u;
    const ushort bits = ushort(src[32]) | (ushort(src[33]) << 8);
    const bool non_finite = (bits & 0x7f80u) == 0x7f80u;
    const float sc = non_finite ? 0.0f : float(as_type<bfloat16_t>(bits));
    const device char* codes = reinterpret_cast<const device char*>(src) + half_id * 16u;
    device float* dst = out + size_t(blk) * 32u + half_id * 16u;
    if (non_finite) {
        device packed_uint4* udst = reinterpret_cast<device packed_uint4*>(dst);
        for (uint i = 0; i < 4u; ++i) udst[i] = uint4(0x7fc00000u);
    } else {
        for (uint i = 0; i < 16u; i += 4u) {
            *reinterpret_cast<device packed_float4*>(dst + i) = float4(
                float(codes[i + 0]) * sc, float(codes[i + 1]) * sc,
                float(codes[i + 2]) * sc, float(codes[i + 3]) * sc);
        }
    }
"""

_KERNELS: Dict[str, Any] = {}


def enabled() -> bool:
    return os.environ.get("LOCALS_STATE_CODEC_INT8", "1") != "0"


def qualifies(arr: Any) -> bool:
    return (
        isinstance(arr, mx.array)
        and arr.dtype == mx.float32
        and arr.ndim >= 2
        and arr.size >= MIN_ELEMENTS
        and arr.shape[-1] % BLOCK == 0
    )


def encode_array(arr: mx.array) -> mx.array:
    """Quantize float32 (..., D) (D % 32 == 0) into uint8 (..., D // 32, 34)."""
    assert arr.dtype == mx.float32 and arr.shape[-1] % BLOCK == 0
    x = mx.contiguous(arr)
    n_blocks = x.size // BLOCK
    out_shape = (*x.shape[:-1], x.shape[-1] // BLOCK, PACKED_BYTES)
    if mx.metal.is_available():
        k = _KERNELS.get("enc")
        if k is None:
            k = _KERNELS["enc"] = mx.fast.metal_kernel(
                name="locals_state_codec_encode",
                input_names=["inp", "n_blocks"],
                output_names=["out"],
                source=_ENCODE_SRC,
            )
        threads = n_blocks * 2
        tg = 256
        grid = ((threads + tg - 1) // tg) * tg
        return k(
            inputs=[x, mx.array(n_blocks, dtype=mx.int32)],
            grid=(grid, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.uint8],
        )[0]
    blocks = x.reshape(-1, BLOCK)
    amax = mx.max(mx.abs(blocks), axis=-1)
    finite = mx.isfinite(amax)
    sc_bf = mx.where(finite, (amax * (1.0 / 127.0)).astype(mx.bfloat16), mx.array(float("nan"), dtype=mx.bfloat16))
    sc = sc_bf.astype(mx.float32)[:, None]
    codes = mx.where(sc > 0.0, mx.clip(mx.round(blocks / mx.where(sc > 0.0, sc, 1.0)), -127.0, 127.0), 0.0).astype(mx.int8)
    sc_bytes = sc_bf.view(mx.uint8).reshape(-1, 2)
    return mx.concatenate([codes.view(mx.uint8), sc_bytes], axis=-1).reshape(out_shape)


def decode_array(packed: mx.array) -> mx.array:
    """Restore float32 (..., D) from uint8 (..., D // 32, 34)."""
    assert packed.dtype == mx.uint8 and packed.ndim >= 2 and packed.shape[-1] == PACKED_BYTES
    x = mx.contiguous(packed)
    n_blocks = x.size // PACKED_BYTES
    out_shape = (*x.shape[:-2], x.shape[-2] * BLOCK)
    if mx.metal.is_available():
        k = _KERNELS.get("dec")
        if k is None:
            k = _KERNELS["dec"] = mx.fast.metal_kernel(
                name="locals_state_codec_decode",
                input_names=["inp", "n_blocks"],
                output_names=["out"],
                source=_DECODE_SRC,
            )
        threads = n_blocks * 2
        tg = 256
        grid = ((threads + tg - 1) // tg) * tg
        return k(
            inputs=[x, mx.array(n_blocks, dtype=mx.int32)],
            grid=(grid, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
        )[0]
    flat = x.reshape(-1, PACKED_BYTES)
    codes = flat[:, :32].view(mx.int8).astype(mx.float32)
    sc = mx.contiguous(flat[:, 32:]).view(mx.bfloat16).astype(mx.float32)
    return (codes * sc).reshape(out_shape)


def encode_prompt_cache(cache: List[Any]) -> Tuple[List[Any], Optional[str]]:
    """Return a shallow-copied prompt cache with qualifying ArraysCache float32 states compressed (never mutates input)."""
    if not enabled():
        return cache, None
    out: List[Any] = []
    tags: List[str] = []
    arrays_to_eval: List[mx.array] = []
    for li, c in enumerate(cache):
        if not isinstance(c, ArraysCache):
            out.append(c)
            continue
        already = getattr(c, "_int8_g32_slots", None)
        if already:
            for si in sorted(already):
                tags.append(f"{li}.{si}")
            out.append(c)
            continue
        slots = []
        new_list = list(c.cache)
        for si, arr in enumerate(new_list):
            if qualifies(arr):
                enc = encode_array(arr)
                new_list[si] = enc
                arrays_to_eval.append(enc)
                slots.append(si)
                tags.append(f"{li}.{si}")
        if not slots:
            out.append(c)
            continue
        nc = ArraysCache(len(new_list))
        nc.cache = new_list
        nc.left_padding = c.left_padding
        nc.lengths = c.lengths
        nc._int8_g32_slots = frozenset(slots)
        out.append(nc)
    if arrays_to_eval:
        mx.eval(*arrays_to_eval)
    spec = (META_PREFIX + ",".join(tags)) if tags else None
    return out, spec


def tag_loaded_prompt_cache(cache: List[Any], metadata: Optional[Dict[str, str]]) -> List[Any]:
    """Attach _int8_g32_slots tags from .safetensors metadata without decompressing yet (fast restore into LRU)."""
    if not metadata:
        return cache
    raw = metadata.get(META_KEY, "")
    if not raw.startswith(META_PREFIX):
        return cache
    body = raw[len(META_PREFIX):]
    if not body:
        return cache
    by_layer: Dict[int, List[int]] = {}
    for item in body.split(","):
        li_s, si_s = item.split(".")
        by_layer.setdefault(int(li_s), []).append(int(si_s))
    for li, slots in by_layer.items():
        if 0 <= li < len(cache) and isinstance(cache[li], ArraysCache):
            valid = [si for si in slots if 0 <= si < len(cache[li].cache)
                     and isinstance(cache[li].cache[si], mx.array)
                     and cache[li].cache[si].dtype == mx.uint8
                     and cache[li].cache[si].shape[-1] == PACKED_BYTES]
            if valid:
                cache[li]._int8_g32_slots = frozenset(valid)
    return cache


def decode_prompt_cache(cache: Optional[List[Any]], metadata: Optional[Dict[str, str]] = None) -> Optional[List[Any]]:
    """Decompress any int8-coded ArraysCache entries in ``cache`` in-place back to float32."""
    if cache is None:
        return None
    if metadata:
        tag_loaded_prompt_cache(cache, metadata)
    decoded: List[mx.array] = []
    for c in cache:
        if not isinstance(c, ArraysCache):
            continue
        slots = getattr(c, "_int8_g32_slots", None)
        if not slots:
            continue
        for si in slots:
            arr = c.cache[si]
            if isinstance(arr, mx.array) and arr.dtype == mx.uint8 and arr.shape[-1] == PACKED_BYTES:
                dec = decode_array(arr)
                c.cache[si] = dec
                decoded.append(dec)
        c._int8_g32_slots = None
    if decoded:
        mx.eval(*decoded)
    return cache
