"""Wire format invariants and fail-closed metadata reconciliation for recurrent state codec.

Pure core module: zero env/clock reads.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

BLOCK = 32
PACKED_BYTES = 34  # 32 signed int8 codes + 1 little-endian bf16 scale
MIN_ELEMENTS = 1024
MIN_NDIM = 4  # 4D associative recurrent matrices (B, H, K, V); excludes 2D hidden & 3D short conv windows
META_KEY = "locals_state_codec"
META_PREFIX = "int8_g32_v1:"


def qualifies(arr: Any) -> bool:
    """Only 4D+ float32 recurrent associative state tensors qualify (leaves conv windows & 2D streams exact)."""
    return (
        isinstance(arr, mx.array)
        and arr.dtype == mx.float32
        and arr.ndim >= MIN_NDIM
        and arr.size >= MIN_ELEMENTS
        and arr.shape[-1] % BLOCK == 0
    )


def is_packed_state(arr: Any) -> bool:
    return (
        isinstance(arr, mx.array)
        and arr.dtype == mx.uint8
        and arr.ndim >= 3
        and arr.size > 0
        and arr.shape[-1] == PACKED_BYTES
    )


def parse_codec_metadata(
    cache: List[Any],
    metadata: Optional[Mapping[str, str]],
) -> Dict[int, frozenset]:
    """Reconcile ``.safetensors`` metadata against ``cache``; fail closed (``ValueError``) on any mismatch."""
    raw = (metadata or {}).get(META_KEY, "")
    if not raw:
        for li, c in enumerate(cache):
            if isinstance(c, ArraysCache):
                for si, arr in enumerate(c.cache):
                    if is_packed_state(arr):
                        raise ValueError(f"untagged packed uint8 state in layer {li} slot {si}")
        return {}

    if not raw.startswith(META_PREFIX):
        raise ValueError(f"unsupported state codec metadata version: {raw!r}")

    body = raw[len(META_PREFIX) :]
    if not body:
        raise ValueError("empty state codec slot list in metadata")

    by_layer: Dict[int, List[int]] = {}
    for item in body.split(","):
        parts = item.split(".")
        if len(parts) != 2:
            raise ValueError(f"malformed state codec slot descriptor: {item!r}")
        li, si = int(parts[0]), int(parts[1])
        if not (0 <= li < len(cache)) or not isinstance(cache[li], ArraysCache):
            raise ValueError(f"state codec layer {li} is missing or not ArraysCache")
        slots = cache[li].cache
        if not (0 <= si < len(slots)) or not is_packed_state(slots[si]):
            raise ValueError(f"state codec layer {li} slot {si} is not a packed uint8[..., 34] tensor")
        by_layer.setdefault(li, []).append(si)

    return {li: frozenset(sis) for li, sis in by_layer.items()}
