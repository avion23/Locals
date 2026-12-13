"""Shell boundary facade over ``locals.spec.codec`` (env-gated ``LOCALS_STATE_CODEC_INT8``)."""

from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

from .spec.codec import (
    BLOCK,
    META_KEY,
    META_PREFIX,
    MIN_ELEMENTS,
    MIN_NDIM,
    PACKED_BYTES,
    decode_array,
    decode_array_cpu,
    decode_prompt_cache,
    encode_array,
    encode_array_cpu,
    encode_prompt_cache as _encode_prompt_cache,
    is_packed_state,
    parse_codec_metadata,
    qualifies,
    tag_loaded_prompt_cache,
)


def enabled() -> bool:
    return os.environ.get("LOCALS_STATE_CODEC_INT8", "0") != "0"


def encode_prompt_cache(
    cache: List[Any],
    *,
    compress_states: Optional[bool] = None,
    sync: bool = True,
) -> Tuple[List[Any], Optional[str]]:
    use_codec = enabled() if compress_states is None else bool(compress_states)
    return _encode_prompt_cache(cache, enabled=use_codec, sync=sync)


__all__ = [
    "BLOCK",
    "META_KEY",
    "META_PREFIX",
    "MIN_ELEMENTS",
    "MIN_NDIM",
    "PACKED_BYTES",
    "decode_array",
    "decode_array_cpu",
    "decode_prompt_cache",
    "enabled",
    "encode_array",
    "encode_array_cpu",
    "encode_prompt_cache",
    "is_packed_state",
    "parse_codec_metadata",
    "qualifies",
    "tag_loaded_prompt_cache",
]
