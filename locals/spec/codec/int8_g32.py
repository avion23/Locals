"""Metal & byte-identical CPU per-32-element int8 + bf16-scale recurrent prompt-cache codec."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from .format import BLOCK, META_PREFIX, PACKED_BYTES, is_packed_state, parse_codec_metadata, qualifies

_ENCODE_SRC = """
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
        codes[i] = (fin && sc > 0.0f)
            ? char(clamp(metal::precise::rint(metal::precise::divide(v, sc)), -127.0f, 127.0f))
            : char(0);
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


def encode_array_cpu(arr: mx.array) -> mx.array:
    """Pure MLX/CPU encoder matching the Metal kernel bit-for-bit (including 0x7fc0 NaN sentinel)."""
    if arr.dtype != mx.float32 or arr.ndim < 1 or arr.shape[-1] % BLOCK != 0:
        raise ValueError(f"encode_array requires float32 with ndim >= 1 and last dim % 32 == 0, got {arr.dtype} {arr.shape}")
    out_shape = (*arr.shape[:-1], arr.shape[-1] // BLOCK, PACKED_BYTES)
    if arr.size == 0:
        return mx.zeros(out_shape, dtype=mx.uint8)
    blocks = mx.contiguous(arr).reshape(-1, BLOCK)
    ubits = blocks.view(mx.uint32) & mx.array(0x7FFFFFFF, dtype=mx.uint32)
    amax_u = mx.max(ubits, axis=-1)
    fin = amax_u < mx.array(0x7F800000, dtype=mx.uint32)
    amax_f = mx.where(fin, amax_u, mx.array(0, dtype=mx.uint32)).view(mx.float32)
    sc_bf = (amax_f * (1.0 / 127.0)).astype(mx.bfloat16)
    sc_u16 = mx.where(fin, sc_bf.view(mx.uint16), mx.array(0x7FC0, dtype=mx.uint16))
    sc_f = sc_bf.astype(mx.float32)[:, None]
    active = fin[:, None] & (sc_f > 0.0)
    denom = mx.where(active, sc_f, 1.0)
    codes = mx.where(active, mx.clip(mx.round(blocks / denom), -127.0, 127.0), 0.0).astype(mx.int8)
    sc_bytes = sc_u16.view(mx.uint8).reshape(-1, 2)
    return mx.concatenate([codes.view(mx.uint8), sc_bytes], axis=-1).reshape(out_shape)


def decode_array_cpu(packed: mx.array) -> mx.array:
    """Pure MLX/CPU decoder matching the Metal kernel bit-for-bit."""
    if packed.dtype != mx.uint8 or packed.ndim < 2 or packed.shape[-1] != PACKED_BYTES:
        raise ValueError(f"decode_array requires uint8[..., 34], got {packed.dtype} {packed.shape}")
    out_shape = (*packed.shape[:-2], packed.shape[-2] * BLOCK)
    if packed.size == 0:
        return mx.zeros(out_shape, dtype=mx.float32)
    flat = mx.contiguous(packed).reshape(-1, PACKED_BYTES)
    codes = flat[:, :32].view(mx.int8).astype(mx.float32)
    bits = mx.contiguous(flat[:, 32:]).view(mx.uint16).reshape(-1)
    non_fin = (bits & mx.array(0x7F80, dtype=mx.uint16)) == mx.array(0x7F80, dtype=mx.uint16)
    safe_bits = mx.where(non_fin, mx.array(0, dtype=mx.uint16), bits)
    sc = safe_bits.view(mx.bfloat16).astype(mx.float32)[:, None]
    fin_vals = (codes * sc).view(mx.uint32)
    nan_u32 = mx.array(0x7FC00000, dtype=mx.uint32)
    out_u32 = mx.where(non_fin[:, None], nan_u32, fin_vals)
    return out_u32.view(mx.float32).reshape(out_shape)


def encode_array(arr: mx.array, *, use_metal: bool = True) -> mx.array:
    """Quantize float32 ``(..., D)`` (``D % 32 == 0``) into uint8 ``(..., D // 32, 34)``."""
    if arr.dtype != mx.float32 or arr.ndim < 1 or arr.shape[-1] % BLOCK != 0:
        raise ValueError(f"encode_array requires float32 with ndim >= 1 and last dim % 32 == 0, got {arr.dtype} {arr.shape}")
    out_shape = (*arr.shape[:-1], arr.shape[-1] // BLOCK, PACKED_BYTES)
    if arr.size == 0:
        return mx.zeros(out_shape, dtype=mx.uint8)
    if use_metal and mx.metal.is_available():
        x = mx.contiguous(arr)
        n_blocks = x.size // BLOCK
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
    return encode_array_cpu(arr)


def decode_array(packed: mx.array, *, use_metal: bool = True) -> mx.array:
    """Restore float32 ``(..., D)`` from uint8 ``(..., D // 32, 34)``."""
    if packed.dtype != mx.uint8 or packed.ndim < 2 or packed.shape[-1] != PACKED_BYTES:
        raise ValueError(f"decode_array requires uint8[..., 34], got {packed.dtype} {packed.shape}")
    out_shape = (*packed.shape[:-2], packed.shape[-2] * BLOCK)
    if packed.size == 0:
        return mx.zeros(out_shape, dtype=mx.float32)
    if use_metal and mx.metal.is_available():
        x = mx.contiguous(packed)
        n_blocks = x.size // PACKED_BYTES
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
    return decode_array_cpu(packed)


def encode_prompt_cache(
    cache: List[Any],
    *,
    enabled: bool = False,
    sync: bool = True,
) -> Tuple[List[Any], Optional[str]]:
    """Return a shallow-copied prompt cache with qualifying 4D recurrent float32 states compressed."""
    if not enabled:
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
                if not (0 <= si < len(c.cache) and is_packed_state(c.cache[si])):
                    raise ValueError(f"corrupt _int8_g32_slots tag on layer {li} slot {si}")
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
    if arrays_to_eval and sync:
        mx.eval(*arrays_to_eval)
    spec = (META_PREFIX + ",".join(tags)) if tags else None
    return out, spec


def tag_loaded_prompt_cache(
    cache: List[Any],
    metadata: Optional[Mapping[str, str]],
) -> List[Any]:
    """Validate and attach ``_int8_g32_slots`` tags from ``.safetensors`` metadata (fails closed on mismatch)."""
    by_layer = parse_codec_metadata(cache, metadata)
    for li, slots in by_layer.items():
        cache[li]._int8_g32_slots = slots
    return cache


def decode_prompt_cache(
    cache: Optional[List[Any]],
    metadata: Optional[Mapping[str, str]] = None,
    *,
    sync: bool = False,
) -> Optional[List[Any]]:
    """Decompress any int8-coded ArraysCache entries in ``cache`` in-place back to float32."""
    if cache is None:
        return None
    if metadata is not None:
        tag_loaded_prompt_cache(cache, metadata)
    decoded: List[mx.array] = []
    for li, c in enumerate(cache):
        if not isinstance(c, ArraysCache):
            continue
        slots = getattr(c, "_int8_g32_slots", None)
        if slots:
            for si in sorted(slots):
                if not (0 <= si < len(c.cache) and is_packed_state(c.cache[si])):
                    raise ValueError(f"tagged layer {li} slot {si} does not hold a packed uint8[..., 34] tensor")
                dec = decode_array(c.cache[si])
                c.cache[si] = dec
                decoded.append(dec)
            c._int8_g32_slots = None
        for si, arr in enumerate(c.cache):
            if is_packed_state(arr):
                raise ValueError(f"untagged packed uint8 state survived decode in layer {li} slot {si}")
    if decoded:
        if sync:
            mx.eval(*decoded)
        else:
            mx.async_eval(*decoded)
    return cache
