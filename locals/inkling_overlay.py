"""Runtime multi-direction projection and router-bias overlay for Inkling 2 Mini.

When ``LOCALS_INKLING_OVERLAY`` is unset or empty, callers skip this module entirely
with zero extra allocations or kernels.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import mlx.core as mx
import numpy as np

# Finite penalty used instead of raw -inf so Metal fast-math in the route kernel
# stays NaN-free while strictly excluding police experts (sigmoid is in [0, 1]).
POLICE_INF_PEN = 1.0e9

_KEY_RE = re.compile(r"^L(\d+)\.(B|s_mlp|s_attn|gate_bias_delta|police_slots)$")
_WARNED_UNKNOWN_KEYS: set[str] = set()
_MGS_DROP_NORM = 1e-6
_ORTHO_TOL = 1e-5


@dataclass(frozen=True)
class OverlayConfig:
    """Validated runtime knobs for an Inkling overlay."""

    path: str
    proj_scale: float = 1.0
    gate_scale: float = 1.0
    police_k: int = 0
    police_pen: float = 10.0


@dataclass
class LayerOverlay:
    """Parsed overlay tensors for a single decoder layer."""

    B: Optional[mx.array] = None
    s_mlp: float = 0.0
    s_attn: float = 0.0
    gate_bias_delta: Optional[mx.array] = None
    police_slots: Optional[Tuple[int, ...]] = None


@dataclass
class InklingOverlay:
    """Loaded and orthonormalized Inkling overlay with deterministic digest."""

    config: OverlayConfig
    layers: Dict[int, LayerOverlay]
    digest: str


def _parse_nonneg_finite_float(raw: Optional[str], default: float, name: str) -> float:
    if raw is None or raw.strip() == "":
        val = default
    else:
        val = float(raw.strip())
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {raw!r})")
    return val


def _parse_nonneg_int(raw: Optional[str], default: int, name: str) -> int:
    if raw is None or raw.strip() == "":
        val = default
    else:
        val = int(raw.strip())
    if val < 0:
        raise ValueError(f"{name} must be >= 0 (got {raw!r})")
    return val


def _parse_police_pen(raw: Optional[str], default: float = 10.0) -> float:
    if raw is None or raw.strip() == "":
        val = default
    else:
        s = raw.strip().lower()
        if s in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if s in ("-inf", "-infinity"):
            return 0.0
        val = float(s)
    if math.isnan(val):
        raise ValueError(f"LOCALS_INKLING_OVERLAY_POLICE_PEN cannot be NaN (got {raw!r})")
    if val < 0.0:
        return 0.0
    return val


def _validate_config(config: OverlayConfig) -> None:
    if not math.isfinite(config.proj_scale) or config.proj_scale < 0.0:
        raise ValueError(f"proj_scale must be finite and >= 0 (got {config.proj_scale!r})")
    if not math.isfinite(config.gate_scale) or config.gate_scale < 0.0:
        raise ValueError(f"gate_scale must be finite and >= 0 (got {config.gate_scale!r})")
    if not isinstance(config.police_k, int) or isinstance(config.police_k, bool) or config.police_k < 0:
        raise ValueError(f"police_k must be an integer >= 0 (got {config.police_k!r})")
    if math.isnan(config.police_pen):
        raise ValueError("police_pen cannot be NaN")


def _compute_digest(config: OverlayConfig, file_bytes: bytes) -> str:
    payload = json.dumps(
        {
            "proj_scale": config.proj_scale,
            "gate_scale": config.gate_scale,
            "police_k": config.police_k,
            "police_pen": "inf" if math.isinf(config.police_pen) and config.police_pen > 0 else config.police_pen,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    h = hashlib.sha256()
    h.update(payload)
    h.update(b"\x00")
    h.update(file_bytes)
    return h.hexdigest()[:16]


def _orthonormalize_rows(arr: mx.array, name: str) -> Optional[mx.array]:
    """Orthonormalize ``[r, D]`` rows in float64 via two-pass Modified Gram-Schmidt."""
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [r, D] (got shape {arr.shape})")
    if arr.dtype not in (mx.float32, mx.bfloat16, mx.float16, mx.float64):
        raise ValueError(f"{name} must be float32/bfloat16 (got dtype {arr.dtype})")
    mat = np.asarray(arr.astype(mx.float32), dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} contains non-finite values")
    max_norm = float(np.max(np.linalg.norm(mat, axis=1))) if mat.shape[0] > 0 else 0.0
    tol = max(_MGS_DROP_NORM, _MGS_DROP_NORM * max_norm)
    basis: list[np.ndarray] = []
    for row in mat:
        v = row.copy()
        for _ in range(2):
            for u in basis:
                v -= np.dot(v, u) * u
        norm = float(np.linalg.norm(v))
        if norm < tol:
            continue
        basis.append(v / norm)
    if not basis:
        return None
    Q = np.stack(basis, axis=0).astype(np.float32)
    gram_err = float(np.max(np.abs(Q.astype(np.float64) @ Q.astype(np.float64).T - np.eye(Q.shape[0]))))
    if gram_err >= _ORTHO_TOL:
        raise ValueError(f"{name} orthonormalization failed (max ||B B^T - I|| = {gram_err:.3e})")
    return mx.array(Q, dtype=mx.float32)


def _read_scalar_float(arr: mx.array, name: str) -> float:
    if arr.size != 1:
        raise ValueError(f"{name} must be a scalar (got shape {arr.shape})")
    val = float(arr.astype(mx.float32).reshape(-1)[0].item())
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return val


def _read_police_slots(arr: mx.array, name: str) -> Tuple[int, ...]:
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D [K] (got shape {arr.shape})")
    if not mx.issubdtype(arr.dtype, mx.integer):
        raise ValueError(f"{name} must have integer dtype (got {arr.dtype})")
    seen: set[int] = set()
    out: list[int] = []
    for raw_id in arr.tolist():
        eid = int(raw_id)
        if eid < 0:
            raise ValueError(f"{name} contains negative expert id {eid}")
        if eid not in seen:
            seen.add(eid)
            out.append(eid)
    return tuple(out)


def project_out_rank_k(y: mx.array, B: Optional[mx.array], s: float) -> mx.array:
    """Project out the span of orthonormal rows ``B`` in float32: ``y - s * ((y @ B.T) @ B)``."""
    if B is None or s == 0.0 or B.shape[0] == 0:
        return y
    y_f32 = y.astype(mx.float32)
    B_f32 = B.astype(mx.float32)
    return y_f32 - float(s) * ((y_f32 @ B_f32.T) @ B_f32)


def load_overlay(
    path: str | os.PathLike[str],
    *,
    proj_scale: float = 1.0,
    gate_scale: float = 1.0,
    police_k: int = 0,
    police_pen: float = 10.0,
) -> InklingOverlay:
    """Load, validate, and orthonormalize an Inkling overlay safetensors file."""
    pen = 0.0 if (math.isinf(police_pen) and police_pen < 0) or police_pen < 0.0 else float(police_pen)
    config = OverlayConfig(
        path=str(path),
        proj_scale=float(proj_scale),
        gate_scale=float(gate_scale),
        police_k=int(police_k),
        police_pen=pen,
    )
    _validate_config(config)

    file_path = Path(config.path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"Inkling overlay file not found: {file_path}")
    file_bytes = file_path.read_bytes()
    digest = _compute_digest(config, file_bytes)

    tensors = mx.load(str(file_path))
    if not isinstance(tensors, dict):
        raise ValueError(f"Expected safetensors mapping in {file_path}")

    layers: Dict[int, LayerOverlay] = {}
    unknown_keys: list[str] = []
    for key, arr in sorted(tensors.items()):
        if key == "__metadata__":
            continue
        m = _KEY_RE.match(key)
        if not m:
            if key not in _WARNED_UNKNOWN_KEYS:
                _WARNED_UNKNOWN_KEYS.add(key)
                unknown_keys.append(key)
            continue
        layer_idx = int(m.group(1))
        field = m.group(2)
        entry = layers.setdefault(layer_idx, LayerOverlay())
        if field == "B":
            entry.B = _orthonormalize_rows(arr, key)
        elif field == "s_mlp":
            entry.s_mlp = _read_scalar_float(arr, key)
        elif field == "s_attn":
            entry.s_attn = _read_scalar_float(arr, key)
        elif field == "gate_bias_delta":
            if arr.ndim != 1:
                raise ValueError(f"{key} must be 1D [n_experts] (got shape {arr.shape})")
            delta = arr.astype(mx.float32)
            if not bool(mx.all(mx.isfinite(delta)).item()):
                raise ValueError(f"{key} contains non-finite values")
            entry.gate_bias_delta = delta
        elif field == "police_slots":
            entry.police_slots = _read_police_slots(arr, key)

    if unknown_keys:
        warnings.warn(
            f"[inkling-overlay] Ignoring unrecognized key(s): {', '.join(unknown_keys)}",
            RuntimeWarning,
            stacklevel=2,
        )

    return InklingOverlay(config=config, layers=layers, digest=digest)


def load_overlay_from_env() -> Optional[InklingOverlay]:
    """Read ``LOCALS_INKLING_OVERLAY*`` env vars and load the overlay if configured."""
    raw_path = os.environ.get("LOCALS_INKLING_OVERLAY", "").strip()
    if not raw_path:
        return None
    proj_scale = _parse_nonneg_finite_float(
        os.environ.get("LOCALS_INKLING_OVERLAY_PROJ_SCALE"), 1.0, "LOCALS_INKLING_OVERLAY_PROJ_SCALE"
    )
    gate_scale = _parse_nonneg_finite_float(
        os.environ.get("LOCALS_INKLING_OVERLAY_GATE_SCALE"), 1.0, "LOCALS_INKLING_OVERLAY_GATE_SCALE"
    )
    police_k = _parse_nonneg_int(
        os.environ.get("LOCALS_INKLING_OVERLAY_POLICE_K"), 0, "LOCALS_INKLING_OVERLAY_POLICE_K"
    )
    police_pen = _parse_police_pen(os.environ.get("LOCALS_INKLING_OVERLAY_POLICE_PEN"), 10.0)
    return load_overlay(
        raw_path,
        proj_scale=proj_scale,
        gate_scale=gate_scale,
        police_k=police_k,
        police_pen=police_pen,
    )


def apply_inkling_overlay(model, overlay: InklingOverlay) -> None:
    """Apply an ``InklingOverlay`` idempotently to an ``inkling2_loop.Model``."""
    text = getattr(getattr(model, "model", None), "language_model", None)
    if text is None or not hasattr(text, "layers"):
        raise ValueError("apply_inkling_overlay expects an Inkling model with model.language_model.layers")
    layers = text.layers
    num_layers = len(layers)
    hidden_size = text.args.hidden_size
    n_experts = text.args.n_routed_experts
    cfg = overlay.config

    for layer_idx, lo in overlay.layers.items():
        if not (0 <= layer_idx < num_layers):
            raise ValueError(f"Overlay references out-of-range layer index {layer_idx} (num_layers={num_layers})")
        if lo.gate_bias_delta is not None and lo.gate_bias_delta.shape != (n_experts,):
            raise ValueError(
                f"L{layer_idx}.gate_bias_delta shape {lo.gate_bias_delta.shape} != ({n_experts},)"
            )
        if lo.police_slots is not None:
            for eid in lo.police_slots:
                if not (0 <= eid < n_experts):
                    raise ValueError(
                        f"L{layer_idx}.police_slots contains expert id {eid} out of range [0, {n_experts})"
                    )
        if lo.B is not None and lo.B.shape[1] != hidden_size:
            raise ValueError(f"L{layer_idx}.B hidden dim {lo.B.shape[1]} != model hidden_size ({hidden_size})")

    eff_pen = POLICE_INF_PEN if (math.isinf(cfg.police_pen) or cfg.police_pen > POLICE_INF_PEN) else float(cfg.police_pen)
    proj_layers = 0
    gate_layers = 0
    ink_consts = getattr(text, "_ink_consts", None)

    for i, layer in enumerate(layers):
        mlp = layer.mlp
        attn = layer.self_attn
        gate = mlp.gate
        lo = overlay.layers.get(i)

        # Snapshot pre-overlay bias once (non-parameter attribute) so re-applying is idempotent.
        if not hasattr(gate, "_pre_overlay_bias"):
            base_bias = gate.e_score_correction_bias.astype(mx.float32)
            mx.eval(base_bias)
            object.__setattr__(gate, "_pre_overlay_bias", base_bias)
        base_bias = gate._pre_overlay_bias

        new_bias = base_bias
        touched_gate = False
        if lo is not None:
            if lo.gate_bias_delta is not None and cfg.gate_scale != 0.0:
                new_bias = new_bias + float(cfg.gate_scale) * lo.gate_bias_delta
                touched_gate = True
            if lo.police_slots is not None and cfg.police_k > 0 and eff_pen > 0.0:
                pen_ids = lo.police_slots[: cfg.police_k]
                if pen_ids:
                    pen_np = np.zeros((n_experts,), dtype=np.float32)
                    pen_np[list(pen_ids)] = eff_pen
                    new_bias = new_bias - mx.array(pen_np, dtype=mx.float32)
                    touched_gate = True

        new_bias = new_bias.astype(mx.float32)
        gate.e_score_correction_bias = new_bias
        if ink_consts is not None and i < len(ink_consts):
            ink_consts[i].router_b = new_bias
        if touched_gate:
            gate_layers += 1

        eff_mlp = cfg.proj_scale * lo.s_mlp if (lo is not None and lo.B is not None) else 0.0
        eff_attn = cfg.proj_scale * lo.s_attn if (lo is not None and lo.B is not None) else 0.0
        if lo is not None and lo.B is not None and (eff_mlp != 0.0 or eff_attn != 0.0):
            proj_layers += 1

        if lo is not None and lo.B is not None and eff_mlp != 0.0:
            object.__setattr__(mlp, "overlay_B", lo.B)
            object.__setattr__(mlp, "overlay_s", float(eff_mlp))
        else:
            object.__setattr__(mlp, "overlay_B", None)
            object.__setattr__(mlp, "overlay_s", 0.0)

        if lo is not None and lo.B is not None and eff_attn != 0.0:
            object.__setattr__(attn, "overlay_B", lo.B)
            object.__setattr__(attn, "overlay_s", float(eff_attn))
        else:
            object.__setattr__(attn, "overlay_B", None)
            object.__setattr__(attn, "overlay_s", 0.0)

    object.__setattr__(model, "overlay_digest", overlay.digest)
    pen_str = "inf" if math.isinf(cfg.police_pen) else f"{cfg.police_pen:g}"
    print(
        f"[inkling-overlay] path={cfg.path} digest={overlay.digest} "
        f"proj_layers={proj_layers} gate_layers={gate_layers} "
        f"police_k={cfg.police_k} police_pen={pen_str}",
        file=sys.stderr,
        flush=True,
    )


def apply_overlay_from_env(model) -> Optional[InklingOverlay]:
    """Load and apply the overlay from env vars, if configured."""
    ov = load_overlay_from_env()
    if ov is None:
        return None
    apply_inkling_overlay(model, ov)
    return ov
