"""Extract a multi-direction & router-bias overlay for Inkling 2 Mini.

Usage:
  python -m locals.inkling_tune.extract_overlay \
    --model /path/to/inkling \
    --contrast contrast.jsonl \
    --out overlay.safetensors \
    [--rank 3] [--layers 6-23] [--bias-scale 0.25] [--max-bias-delta 0.4] \
    [--police-k 16] [--strength 1.0] [--attn-strength 0.0] [--max-seq-len 512]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .lora import parse_layer_spec

_MGS_DROP_NORM = 1e-6


def _load_contrast_rows(path: Path) -> List[Tuple[str, str]]:
    """Load (benign, target) prompt pairs using .schema."""
    from .schema import load_contrast_jsonl

    rows = load_contrast_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: no contrast rows found")
    return [(str(row.benign), str(row.target)) for row in rows]


def _mgs_orthonormalize(rows: Sequence[np.ndarray]) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt in float64; returns float32 [r_eff, D]."""
    if not rows:
        raise ValueError("Cannot orthonormalize empty row sequence")
    mat = [np.asarray(row, dtype=np.float64) for row in rows]
    max_norm = max(float(np.linalg.norm(r)) for r in mat)
    tol = max(_MGS_DROP_NORM, _MGS_DROP_NORM * max_norm)
    basis: List[np.ndarray] = []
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
        return np.zeros((0, mat[0].shape[0]), dtype=np.float32)
    Q = np.stack(basis, axis=0).astype(np.float32)
    err = float(np.max(np.abs(Q.astype(np.float64) @ Q.astype(np.float64).T - np.eye(Q.shape[0]))))
    if err >= 1e-5:
        raise RuntimeError(f"Basis orthonormalization check failed: max ||B B^T - I|| = {err:.3e}")
    return Q


class _CaptureMoe(nn.Module):
    """Wraps SparseMoeBlock to record per-row last-token post-MoE output and routed expert IDs."""

    def __init__(self, inner: nn.Module, records: List[Tuple[mx.array, mx.array]]):
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_records", records)

    def __call__(self, x: mx.array) -> mx.array:
        from ..models.inkling2_loop import without

        inner = self._inner
        inds, weights = inner.gate(x)
        y = (inner.experts(x, inds).astype(mx.float32) * weights[..., None]).sum(axis=-2)
        y = without(y, getattr(inner, "ablate", None))
        # Record lazy arrays; caller extracts exact per-row last-token slice and masked route counts.
        self._records.append((inds, y))
        return y.astype(x.dtype)


def _encode_prompt_ids(tokenizer, text: str, max_seq_len: int) -> List[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = list(tokenizer.encode(rendered, add_special_tokens=False))
    else:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
    if not ids:
        raise ValueError(f"Tokenizer produced empty ids for prompt: {text[:80]!r}")
    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
    return ids


def _collect_stats(
    model,
    tokenizer,
    prompts: Sequence[str],
    layer_ids: Sequence[int],
    *,
    hidden_size: int,
    n_experts: int,
    max_seq_len: int,
    batch_size: int = 4,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Run prompts through ``model`` and collect last-pass last-token vectors & per-prompt normalized routing freqs."""
    layers = model.model.language_model.layers
    originals: Dict[int, nn.Module] = {i: layers[i].mlp for i in layer_ids}
    buffers: Dict[int, List[Tuple[mx.array, mx.array]]] = {i: [] for i in layer_ids}

    per_prompt_vecs: Dict[int, List[np.ndarray]] = {i: [] for i in layer_ids}
    freq_sum: Dict[int, np.ndarray] = {i: np.zeros((n_experts,), dtype=np.float64) for i in layer_ids}
    counts_total: Dict[int, np.ndarray] = {i: np.zeros((n_experts,), dtype=np.float64) for i in layer_ids}
    prompt_count: Dict[int, int] = {i: 0 for i in layer_ids}
    bs = max(1, int(batch_size))

    try:
        for i in layer_ids:
            layers[i].mlp = _CaptureMoe(originals[i], buffers[i])

        encoded = [_encode_prompt_ids(tokenizer, p, max_seq_len) for p in prompts]
        for start in range(0, len(encoded), bs):
            chunk = encoded[start : start + bs]
            lengths = [len(seq) for seq in chunk]
            max_len = max(lengths)
            batch_np = np.zeros((len(chunk), max_len), dtype=np.int32)
            for row_idx, seq in enumerate(chunk):
                batch_np[row_idx, : len(seq)] = seq

            for i in layer_ids:
                buffers[i].clear()
            _ = model(mx.array(batch_np, dtype=mx.int32))
            eval_list = []
            for i in layer_ids:
                if not buffers[i]:
                    continue
                # Capture the LAST loop pass only so distinct loop-pass spaces are never averaged together.
                inds, y_all = buffers[i][-1]
                eval_list.append(inds)
                eval_list.append(y_all)
            mx.eval(eval_list)

            for i in layer_ids:
                if not buffers[i]:
                    continue
                inds, y_all = buffers[i][-1]
                y_np = np.asarray(y_all.astype(mx.float32), dtype=np.float64)
                inds_np = np.asarray(inds, dtype=np.int64)
                for row_idx, seq_len in enumerate(lengths):
                    per_prompt_vecs[i].append(y_np[row_idx, seq_len - 1, :].copy())
                    row_inds = inds_np[row_idx, :seq_len, :].reshape(-1)
                    bc = np.bincount(row_inds, minlength=n_experts)[:n_experts].astype(np.float64)
                    counts_total[i] += bc
                    # Divide by prompt token length L (not top_k * L) and weight every prompt equally.
                    freq_sum[i] += bc / float(max(seq_len, 1))
                    prompt_count[i] += 1
    finally:
        for i, orig in originals.items():
            layers[i].mlp = orig

    vecs: Dict[int, np.ndarray] = {}
    for i in layer_ids:
        if not per_prompt_vecs[i]:
            raise ValueError(f"Layer {i} produced no captured activations across {len(prompts)} prompt(s)")
        vecs[i] = np.stack(per_prompt_vecs[i], axis=0)
    freqs = {
        i: freq_sum[i] / float(max(prompt_count[i], 1))
        for i in layer_ids
    }
    return vecs, freqs, counts_total


def _save_safetensors(tensors: Dict[str, np.ndarray], metadata: Dict[str, str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.safetensors")
    try:
        from safetensors.numpy import save_file

        save_file(tensors, str(tmp_path), metadata=metadata)
    except ImportError:
        mx_tensors = {k: mx.array(v) for k, v in tensors.items()}
        mx.save_safetensors(str(tmp_path), mx_tensors, metadata=metadata)
    os.replace(tmp_path, out_path)


def extract_overlay(args: argparse.Namespace) -> Path:
    from ..models import register as register_models

    register_models()
    from mlx_lm import load

    contrast_path = Path(args.contrast).expanduser()
    out_path = Path(args.out).expanduser()
    pairs = _load_contrast_rows(contrast_path)
    benign_prompts = [b for b, _ in pairs]
    target_prompts = [t for _, t in pairs]

    prev_draft = os.environ.get("LOCALS_INKLING_DRAFT")
    os.environ["LOCALS_INKLING_DRAFT"] = "0"
    try:
        model, tokenizer = load(str(Path(args.model).expanduser()))
    finally:
        if prev_draft is None:
            os.environ.pop("LOCALS_INKLING_DRAFT", None)
        else:
            os.environ["LOCALS_INKLING_DRAFT"] = prev_draft
    text = model.model.language_model
    num_layers = len(text.layers)
    hidden_size = text.args.hidden_size
    n_experts = text.args.n_routed_experts
    layer_ids = parse_layer_spec(args.layers, num_layers)

    if args.rank < 1:
        raise ValueError(f"--rank must be >= 1 (got {args.rank})")
    if args.max_bias_delta < 0.0:
        raise ValueError(f"--max-bias-delta must be >= 0 (got {args.max_bias_delta})")
    if args.police_k < 0:
        raise ValueError(f"--top-police/--police-k must be >= 0 (got {args.police_k})")

    t_vecs, t_freqs, _ = _collect_stats(
        model,
        tokenizer,
        target_prompts,
        layer_ids,
        hidden_size=hidden_size,
        n_experts=n_experts,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
    )
    b_vecs, b_freqs, _ = _collect_stats(
        model,
        tokenizer,
        benign_prompts,
        layer_ids,
        hidden_size=hidden_size,
        n_experts=n_experts,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
    )

    tensors: Dict[str, np.ndarray] = {}
    cap_slots = min(n_experts, max(args.police_k, 64))
    for i in layer_ids:
        diffs = t_vecs[i] - b_vecs[i]
        delta_mu = diffs.mean(axis=0)

        candidates: List[np.ndarray] = [delta_mu]
        if args.rank > 1 and diffs.shape[0] > 1:
            # Paired residual SVD: cancels matched domain variance so directions 2..r isolate style/hesitation.
            centered = diffs - delta_mu[None, :]
            mu_norm = float(np.linalg.norm(delta_mu))
            if mu_norm >= 1e-8:
                u0 = delta_mu / mu_norm
                centered = centered - (centered @ u0)[:, None] * u0[None, :]
            _, svals, vt = np.linalg.svd(centered, full_matrices=False)
            for row_idx in range(min(args.rank - 1, vt.shape[0])):
                if svals[row_idx] >= 1e-8:
                    candidates.append(vt[row_idx])

        B = _mgs_orthonormalize(candidates[: args.rank])
        if B.shape[0] > 0:
            tensors[f"L{i}.B"] = B
            tensors[f"L{i}.s_mlp"] = np.array(args.strength, dtype=np.float32)
            if args.attn_strength != 0.0:
                tensors[f"L{i}.s_attn"] = np.array(args.attn_strength, dtype=np.float32)

        delta_freq = t_freqs[i] - b_freqs[i]
        gate_delta = np.clip(-args.bias_scale * delta_freq, -args.max_bias_delta, 0.0).astype(np.float32)
        tensors[f"L{i}.gate_bias_delta"] = gate_delta

        pos_ids = np.where(delta_freq > 0.0)[0]
        if pos_ids.size > 0:
            order = pos_ids[np.argsort(-delta_freq[pos_ids], kind="stable")][:cap_slots]
            tensors[f"L{i}.police_slots"] = order.astype(np.int32)

    metadata = {
        "format": "inkling-overlay-v1",
        "rank": str(args.rank),
        "layers": args.layers,
        "bias_scale": str(args.bias_scale),
        "max_bias_delta": str(args.max_bias_delta),
        "police_k": str(args.police_k),
        "strength": str(args.strength),
        "attn_strength": str(args.attn_strength),
        "num_pairs": str(len(pairs)),
    }
    _save_safetensors(tensors, metadata, out_path)
    print(
        f"[extract-overlay] wrote {out_path} ({len(layer_ids)} layers, {len(pairs)} pairs, {len(tensors)} tensors)",
        file=sys.stderr,
        flush=True,
    )
    return out_path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract multi-direction & router-bias overlay for Inkling 2 Mini.")
    p.add_argument("--model", required=True, help="Path to Inkling 2 Mini model directory.")
    p.add_argument("--contrast", required=True, help="Path to contrast.jsonl with benign/target pairs.")
    p.add_argument("--out", required=True, help="Output .safetensors overlay path.")
    p.add_argument("--rank", type=int, default=3, help="Max orthonormal directions per layer (default: 3).")
    p.add_argument("--layers", default="6-23", help="Layer range/list, e.g. 6-23 (default: 6-23).")
    p.add_argument("--bias-scale", type=float, default=0.25, help="Scale for -delta_freq gate bias delta.")
    p.add_argument("--max-bias-delta", type=float, default=0.4, help="Magnitude cap for negative gate bias delta.")
    p.add_argument("--top-police", "--police-k", dest="police_k", type=int, default=64, help="Stored ranked police slot count (runtime suppression uses LOCALS_INKLING_OVERLAY_POLICE_K).")
    p.add_argument("--strength", type=float, default=1.0, help="Default L{i}.s_mlp projection strength.")
    p.add_argument("--attn-strength", type=float, default=0.0, help="Optional L{i}.s_attn projection strength.")
    p.add_argument("--max-seq-len", type=int, default=512, help="Max prompt tokens per forward pass.")
    p.add_argument("--batch-size", type=int, default=4, help="Prompt batch size for extraction (default: 4).")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    extract_overlay(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
