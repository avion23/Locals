"""Per-32-element int8 + bf16-scale recurrent prompt-cache codec."""

from .format import (
    BLOCK,
    META_KEY,
    META_PREFIX,
    MIN_ELEMENTS,
    MIN_NDIM,
    PACKED_BYTES,
    is_packed_state,
    parse_codec_metadata,
    qualifies,
)
from .int8_g32 import (
    decode_array,
    decode_array_cpu,
    decode_prompt_cache,
    encode_array,
    encode_array_cpu,
    encode_prompt_cache,
    tag_loaded_prompt_cache,
)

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
    "encode_array",
    "encode_array_cpu",
    "encode_prompt_cache",
    "is_packed_state",
    "parse_codec_metadata",
    "qualifies",
    "tag_loaded_prompt_cache",
]
