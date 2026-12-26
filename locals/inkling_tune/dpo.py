"""Memory-safe DPO / IPO / SimPO LoRA trainer for Inkling 2 Loop.

    python -m locals.inkling_tune.dpo --model ~/models/locals-nvfp4-uncens-fp2 \
        --data data/dpo.jsonl --out runs/dpo-run --loss-type dpo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from ..models import inkling2_loop as ink
from .dataset import render_dpo_tokens
from .lora import (
    LoraConfig,
    _read_adapter_meta,
    apply_lora,
    chunked_sequence_logprobs,
    load_adapter,
    load_inkling_for_training,
    lora_config_from_meta,
    save_adapter,
    verify_lora_config_match,
)
from .schema import dedupe_records, load_dpo_jsonl, split_train_val
from .sft import lr_schedule

DpoPair = tuple[list[int], list[int], list[int], list[int]]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softplus(x: float) -> float:
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def compute_pair_loss_and_grads(
    pi_w: float,
    pi_l: float,
    len_w: int,
    len_l: int,
    *,
    ref_w: float = 0.0,
    ref_l: float = 0.0,
    loss_type: str = "dpo",
    beta: float = 0.1,
    nll_weight: float = 0.1,
    simpo_gamma: float = 0.5,
) -> dict[str, float]:
    """Exact FP32 scalar loss and analytic derivatives (dL/d pi_w, dL/d pi_l) for DPO/IPO/SimPO."""
    nw = float(max(1, len_w))
    nl = float(max(1, len_l))
    nll_loss = -pi_w / nw
    nll_dw = -nll_weight / nw

    if loss_type == "dpo":
        margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
        pref_loss = _softplus(-margin)
        coeff = beta * _stable_sigmoid(-margin)
        dw = -coeff + nll_dw
        dl = coeff
        reward_acc = 1.0 if margin > 0.0 else 0.0
    elif loss_type == "ipo":
        diff = (pi_w - ref_w) / nw - (pi_l - ref_l) / nl
        target = 1.0 / (2.0 * beta)
        margin = diff
        err = diff - target
        pref_loss = err * err
        dw = (2.0 * err) / nw + nll_dw
        dl = -(2.0 * err) / nl
        reward_acc = 1.0 if diff > 0.0 else 0.0
    elif loss_type == "simpo":
        gap = pi_w / nw - pi_l / nl
        margin = beta * (gap - simpo_gamma)
        pref_loss = _softplus(-margin)
        coeff = beta * _stable_sigmoid(-margin)
        dw = -coeff / nw + nll_dw
        dl = coeff / nl
        reward_acc = 1.0 if gap > 0.0 else 0.0
    else:
        raise ValueError(f"unsupported loss_type: {loss_type!r}")

    total_loss = pref_loss + nll_weight * nll_loss
    return {
        "loss": total_loss,
        "dpo_loss": pref_loss,
        "nll_loss": nll_loss,
        "margin": margin,
        "reward_acc": reward_acc,
        "dw": dw,
        "dl": dl,
    }


def _ref_meta_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.stem}_meta.json")


_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def _compute_model_dir_fingerprints(
    model_path: Path,
) -> tuple[Optional[str], list[dict[str, Any]], dict[str, Optional[str]]]:
    idx_path = model_path / "model.safetensors.index.json"
    index_sha = _sha256_file(idx_path) if idx_path.is_file() else None
    shards: list[dict[str, Any]] = []
    for p in sorted(model_path.glob("model*.safetensors")):
        if p.name == "model-draft.safetensors" or not p.is_file():
            continue
        st = p.stat()
        shards.append({"name": p.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    tok_shas: dict[str, Optional[str]] = {}
    for fname in _TOKENIZER_FILES:
        fp = model_path / fname
        tok_shas[fname] = _sha256_file(fp) if fp.is_file() else None
    return index_sha, shards, tok_shas


def compute_ref_cache_key(
    model_config: dict[str, Any],
    init_adapter_sha256: Optional[str],
    dataset_sha256: str,
    max_seq_len: int,
    chat_template_sha256: str,
    *,
    index_sha256: Optional[str] = None,
    shard_fingerprint: Optional[list[dict[str, Any]]] = None,
    tokenizer_sha256s: Optional[dict[str, Optional[str]]] = None,
) -> str:
    """Compute canonical SHA-256 key binding a reference logprob cache to its exact inputs."""
    payload: dict[str, Any] = {
        "model_config": model_config,
        "index_sha256": index_sha256,
        "shard_fingerprint": shard_fingerprint,
        "tokenizer_sha256s": tokenizer_sha256s,
        "init_adapter_sha256": init_adapter_sha256,
        "dataset_sha256": dataset_sha256,
        "max_seq_len": int(max_seq_len),
        "chat_template_sha256": chat_template_sha256,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(raw)


def _eval_pair_logprobs(
    model: ink.Model,
    pairs: Sequence[DpoPair],
    *,
    grad_checkpoint: bool = False,
    vocab_chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    if not pairs:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    ref_w = np.empty((len(pairs),), dtype=np.float32)
    ref_l = np.empty((len(pairs),), dtype=np.float32)
    for i, (w_ids, w_mask, l_ids, l_mask) in enumerate(pairs):
        lw, _ = chunked_sequence_logprobs(
            model,
            mx.array([w_ids], dtype=mx.int32),
            mx.array([w_mask], dtype=mx.float32),
            grad_checkpoint=grad_checkpoint,
            chunk_tokens=vocab_chunk,
        )
        mx.eval(lw)
        vw = float(lw)
        if not math.isfinite(vw):
            raise ValueError(f"non-finite reference chosen logprob at pair {i}: {vw}")
        ll, _ = chunked_sequence_logprobs(
            model,
            mx.array([l_ids], dtype=mx.int32),
            mx.array([l_mask], dtype=mx.float32),
            grad_checkpoint=grad_checkpoint,
            chunk_tokens=vocab_chunk,
        )
        mx.eval(ll)
        vl = float(ll)
        if not math.isfinite(vl):
            raise ValueError(f"non-finite reference rejected logprob at pair {i}: {vl}")
        ref_w[i] = vw
        ref_l[i] = vl
    return ref_w, ref_l


def compute_ref_cache(
    model: ink.Model,
    train_pairs: Sequence[DpoPair],
    cache_path: str | Path,
    *,
    cache_key: str,
    val_pairs: Sequence[DpoPair] = (),
    grad_checkpoint: bool = False,
    vocab_chunk: int = 256,
    extra_meta: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute reference chosen/rejected logprobs and write cache + meta atomically."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    was_training = getattr(model, "training", True)
    model.eval()
    try:
        ref_w, ref_l = _eval_pair_logprobs(
            model, train_pairs, grad_checkpoint=grad_checkpoint, vocab_chunk=vocab_chunk
        )
        val_ref_w, val_ref_l = _eval_pair_logprobs(
            model, val_pairs, grad_checkpoint=grad_checkpoint, vocab_chunk=vocab_chunk
        )
    finally:
        if was_training:
            model.train()

    tmp_npz = path.with_name(f"{path.stem}.tmp.npz")
    np.savez(
        str(tmp_npz),
        ref_chosen=ref_w,
        ref_rejected=ref_l,
        val_ref_chosen=val_ref_w,
        val_ref_rejected=val_ref_l,
    )
    os.replace(tmp_npz, path)

    meta: dict[str, Any] = {
        "cache_key": cache_key,
        "num_train_pairs": int(len(train_pairs)),
        "num_val_pairs": int(len(val_pairs)),
        "npz_sha256": _sha256_file(path),
        "extra": extra_meta or {},
    }
    meta_path = _ref_meta_path(path)
    meta_tmp = meta_path.with_name(f"{meta_path.name}.tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return ref_w, ref_l, val_ref_w, val_ref_l, meta


def load_ref_cache(
    cache_path: str | Path,
    expected_cache_key: str,
    *,
    expected_train_pairs: Optional[int] = None,
    expected_val_pairs: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load and fail-closed verify a reference logprob cache against expected_cache_key."""
    path = Path(cache_path)
    meta_path = _ref_meta_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing reference cache: {path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing reference cache metadata: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_key = meta.get("cache_key")
    if actual_key != expected_cache_key:
        raise ValueError(
            f"Reference cache hash mismatch for {path} "
            f"(expected {expected_cache_key}, got {actual_key})"
        )
    expected_sha = meta.get("npz_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise ValueError(f"Reference cache metadata missing npz_sha256: {meta_path}")
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Reference cache corrupted for {path} "
            f"(expected sha256 {expected_sha}, got {actual_sha})"
        )

    with np.load(str(path)) as data:
        ref_w = np.asarray(data["ref_chosen"], dtype=np.float32)
        ref_l = np.asarray(data["ref_rejected"], dtype=np.float32)
        val_ref_w = (
            np.asarray(data["val_ref_chosen"], dtype=np.float32)
            if "val_ref_chosen" in data
            else np.zeros((0,), dtype=np.float32)
        )
        val_ref_l = (
            np.asarray(data["val_ref_rejected"], dtype=np.float32)
            if "val_ref_rejected" in data
            else np.zeros((0,), dtype=np.float32)
        )

    if ref_w.shape != ref_l.shape or val_ref_w.shape != val_ref_l.shape:
        raise ValueError(f"Reference cache shape mismatch in {path}")
    for name, arr in (
        ("ref_chosen", ref_w),
        ("ref_rejected", ref_l),
        ("val_ref_chosen", val_ref_w),
        ("val_ref_rejected", val_ref_l),
    ):
        if arr.size and not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Reference cache contains non-finite values in {name}: {path}")
    if expected_train_pairs is not None and ref_w.shape[0] != expected_train_pairs:
        raise ValueError(
            f"Reference cache train pair count mismatch (expected {expected_train_pairs}, got {ref_w.shape[0]})"
        )
    if expected_val_pairs is not None and val_ref_w.shape[0] != expected_val_pairs:
        raise ValueError(
            f"Reference cache val pair count mismatch (expected {expected_val_pairs}, got {val_ref_w.shape[0]})"
        )
    return ref_w, ref_l, val_ref_w, val_ref_l, meta


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _cast_tree_fp32(tree: Any) -> Any:
    return tree_map(lambda x: x.astype(mx.float32) if isinstance(x, mx.array) else x, tree)


_DPO_DROP_REASONS = frozenset(
    {
        "assistant tokens truncated to 0",
        "chosen and rejected truncated to identical sequences",
    }
)


def _render_dpo_batch(tokenizer: Any, records: Sequence[Any], max_seq_len: int) -> tuple[list[DpoPair], int]:
    kept: list[DpoPair] = []
    dropped = 0
    for rec in records:
        try:
            kept.append(render_dpo_tokens(tokenizer, rec, max_seq_len))
        except ValueError as exc:
            if str(exc) in _DPO_DROP_REASONS:
                dropped += 1
                continue
            raise
    return kept, dropped


def _parse_targets(targets_str: str, train_experts: bool) -> tuple[str, ...]:
    parts = [p.strip() for p in targets_str.split(",") if p.strip()]
    if train_experts and "experts" not in parts:
        parts.append("experts")
    return tuple(parts)


def eval_dpo(
    model: ink.Model,
    val_pairs: Sequence[DpoPair],
    *,
    val_ref_w: Optional[np.ndarray] = None,
    val_ref_l: Optional[np.ndarray] = None,
    loss_type: str = "dpo",
    beta: float = 0.1,
    nll_weight: float = 0.1,
    simpo_gamma: float = 0.5,
    grad_checkpoint: bool = False,
    vocab_chunk: int = 256,
) -> dict[str, float]:
    """Evaluate DPO/IPO/SimPO loss, margin, and reward accuracy on held-out pairs."""
    if not val_pairs:
        return {"val_loss": math.nan, "val_reward_acc": math.nan, "val_margin": math.nan}
    was_training = getattr(model, "training", True)
    model.eval()
    totals = {"loss": 0.0, "dpo_loss": 0.0, "nll_loss": 0.0, "margin": 0.0, "reward_acc": 0.0}
    count = 0
    try:
        for i, (w_ids, w_mask, l_ids, l_mask) in enumerate(val_pairs):
            len_w = int(sum(w_mask[1:]))
            len_l = int(sum(l_mask[1:]))
            if len_w <= 0 or len_l <= 0 or len(w_ids) < 2 or len(l_ids) < 2:
                continue
            pi_w_mx, _ = chunked_sequence_logprobs(
                model,
                mx.array([w_ids], dtype=mx.int32),
                mx.array([w_mask], dtype=mx.float32),
                grad_checkpoint=grad_checkpoint,
                chunk_tokens=vocab_chunk,
            )
            mx.eval(pi_w_mx)
            pi_w = float(pi_w_mx)
            pi_l_mx, _ = chunked_sequence_logprobs(
                model,
                mx.array([l_ids], dtype=mx.int32),
                mx.array([l_mask], dtype=mx.float32),
                grad_checkpoint=grad_checkpoint,
                chunk_tokens=vocab_chunk,
            )
            mx.eval(pi_l_mx)
            pi_l = float(pi_l_mx)
            if not (math.isfinite(pi_w) and math.isfinite(pi_l)):
                return {"val_loss": math.nan, "val_reward_acc": math.nan, "val_margin": math.nan}
            rw = float(val_ref_w[i]) if val_ref_w is not None and i < len(val_ref_w) else 0.0
            rl = float(val_ref_l[i]) if val_ref_l is not None and i < len(val_ref_l) else 0.0
            stats = compute_pair_loss_and_grads(
                pi_w,
                pi_l,
                len_w,
                len_l,
                ref_w=rw,
                ref_l=rl,
                loss_type=loss_type,
                beta=beta,
                nll_weight=nll_weight,
                simpo_gamma=simpo_gamma,
            )
            for k in totals:
                totals[k] += stats[k]
            count += 1
    finally:
        if was_training:
            model.train()
    if count <= 0:
        return {"val_loss": math.nan, "val_reward_acc": math.nan, "val_margin": math.nan}
    return {
        "val_loss": totals["loss"] / count,
        "val_dpo_loss": totals["dpo_loss"] / count,
        "val_nll_loss": totals["nll_loss"] / count,
        "val_margin": totals["margin"] / count,
        "val_reward_acc": totals["reward_acc"] / count,
    }


def train_dpo(
    model: ink.Model,
    tokenizer: Any,
    train_pairs: Sequence[DpoPair],
    val_pairs: Sequence[DpoPair],
    *,
    out_dir: str | Path,
    lora_cfg: Optional[LoraConfig] = None,
    apply_adapters: bool = True,
    loss_type: str = "dpo",
    beta: float = 0.1,
    nll_weight: float = 0.1,
    simpo_gamma: float = 0.5,
    ref_chosen: Optional[np.ndarray] = None,
    ref_rejected: Optional[np.ndarray] = None,
    val_ref_chosen: Optional[np.ndarray] = None,
    val_ref_rejected: Optional[np.ndarray] = None,
    epochs: int = 1,
    max_steps: int = 0,
    grad_accum: int = 8,
    lr: float = 5e-6,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    save_every: int = 100,
    eval_every: int = 100,
    vocab_chunk: int = 256,
) -> dict[str, Any]:
    """Run memory-safe 1x-sequence DPO/IPO/SimPO training using exact chain-rule gradients."""
    del tokenizer
    if not train_pairs:
        raise ValueError("train_pairs must not be empty")
    if loss_type not in {"dpo", "ipo", "simpo"}:
        raise ValueError(f"unsupported loss_type: {loss_type!r}")
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    if epochs <= 0 or grad_accum <= 0 or lr <= 0.0:
        raise ValueError("epochs, grad_accum, and lr must be positive")
    if loss_type in {"dpo", "ipo"}:
        if ref_chosen is None or ref_rejected is None:
            raise ValueError(f"loss_type={loss_type!r} requires ref_chosen and ref_rejected arrays")
        if len(ref_chosen) != len(train_pairs) or len(ref_rejected) != len(train_pairs):
            raise ValueError("ref_chosen/ref_rejected length must match train_pairs")

    cfg = lora_cfg or LoraConfig(vocab_chunk_tokens=vocab_chunk)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    adapter_stats: dict[str, int] = {}
    if apply_adapters:
        adapter_stats = apply_lora(model, cfg)

    mx.random.seed(seed)
    rng = random.Random(seed)
    schedule: list[int] = []
    for _ in range(epochs):
        idxs = list(range(len(train_pairs)))
        rng.shuffle(idxs)
        schedule.extend(idxs)

    total_steps = max(1, max_steps if max_steps > 0 else math.ceil(len(schedule) / grad_accum))
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    def logp_sum_fn(m: ink.Model, inp: mx.array, msk: mx.array) -> mx.array:
        logp_sum, _ = chunked_sequence_logprobs(
            m,
            inp,
            msk,
            grad_checkpoint=cfg.grad_checkpoint,
            chunk_tokens=vocab_chunk,
        )
        return logp_sum

    value_and_grad_fn = nn.value_and_grad(model, logp_sum_fn)
    model.train()

    step = 0
    cursor = 0
    skipped_steps = 0
    best_val_loss = math.inf
    last_eval: dict[str, float] = {}
    last_eval_step = -1
    last_loss = math.nan
    t_start = time.time()

    def save_ckpt(tag: str, extra: dict[str, Any]) -> None:
        save_adapter(out / tag, model, cfg, extra_meta=extra)

    while step < total_steps and cursor < len(schedule):
        batch_idxs = schedule[cursor : cursor + grad_accum]
        cursor += len(batch_idxs)
        if not batch_idxs:
            break

        cur_lr = lr_schedule(step, total_steps, lr, min_lr_ratio=min_lr_ratio, warmup_ratio=warmup_ratio)
        acc_grads: Any = None
        sums = {
            "loss": 0.0,
            "dpo_loss": 0.0,
            "nll_loss": 0.0,
            "margin": 0.0,
            "reward_acc": 0.0,
            "chosen_logp": 0.0,
            "rejected_logp": 0.0,
        }
        pair_count = 0
        bad_micro = False

        for idx in batch_idxs:
            w_ids, w_mask, l_ids, l_mask = train_pairs[idx]
            len_w = int(sum(w_mask[1:]))
            len_l = int(sum(l_mask[1:]))
            if len_w <= 0 or len_l <= 0 or len(w_ids) < 2 or len(l_ids) < 2:
                continue

            # Chosen pass first: materialize scalar + FP32 grads so graph is freed before rejected pass.
            pi_w_mx, g_w = value_and_grad_fn(
                model,
                mx.array([w_ids], dtype=mx.int32),
                mx.array([w_mask], dtype=mx.float32),
            )
            g_w_fp32 = _cast_tree_fp32(g_w)
            mx.eval(pi_w_mx, g_w_fp32)
            pi_w_val = float(pi_w_mx)
            del g_w

            # Rejected pass second: peak activation memory stays 1x sequence.
            pi_l_mx, g_l = value_and_grad_fn(
                model,
                mx.array([l_ids], dtype=mx.int32),
                mx.array([l_mask], dtype=mx.float32),
            )
            g_l_fp32 = _cast_tree_fp32(g_l)
            mx.eval(pi_l_mx, g_l_fp32)
            pi_l_val = float(pi_l_mx)
            del g_l

            if not (math.isfinite(pi_w_val) and math.isfinite(pi_l_val)):
                bad_micro = True
                del g_w_fp32, g_l_fp32
                continue

            rw = float(ref_chosen[idx]) if ref_chosen is not None else 0.0
            rl = float(ref_rejected[idx]) if ref_rejected is not None else 0.0
            stats = compute_pair_loss_and_grads(
                pi_w_val,
                pi_l_val,
                len_w,
                len_l,
                ref_w=rw,
                ref_l=rl,
                loss_type=loss_type,
                beta=beta,
                nll_weight=nll_weight,
                simpo_gamma=simpo_gamma,
            )
            if not (math.isfinite(stats["loss"]) and math.isfinite(stats["dw"]) and math.isfinite(stats["dl"])):
                bad_micro = True
                del g_w_fp32, g_l_fp32
                continue

            dw = stats["dw"]
            dl = stats["dl"]
            pair_g = tree_map(lambda a, b: a * dw + b * dl, g_w_fp32, g_l_fp32)
            mx.eval(pair_g)
            del g_w_fp32, g_l_fp32

            if acc_grads is None:
                acc_grads = pair_g
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, pair_g)
                mx.eval(acc_grads)
            del pair_g

            sums["loss"] += stats["loss"]
            sums["dpo_loss"] += stats["dpo_loss"]
            sums["nll_loss"] += stats["nll_loss"]
            sums["margin"] += stats["margin"]
            sums["reward_acc"] += stats["reward_acc"]
            sums["chosen_logp"] += pi_w_val
            sums["rejected_logp"] += pi_l_val
            pair_count += 1

        if bad_micro or acc_grads is None or pair_count <= 0:
            skipped_steps += 1
            print(
                f"dpo: warning: skipping step {step + 1} (bad_micro={bad_micro}, pair_count={pair_count})",
                file=sys.stderr,
            )
            acc_grads = None
            mx.clear_cache()
            step += 1
            continue

        inv_n = 1.0 / float(pair_count)
        scaled_grads = tree_map(lambda g: g * inv_n, acc_grads)
        if max_grad_norm > 0.0:
            clipped_grads, grad_norm_mx = optim.clip_grad_norm(scaled_grads, max_grad_norm)
        else:
            clipped_grads = scaled_grads
            _, grad_norm_mx = optim.clip_grad_norm(scaled_grads, math.inf)
        mx.eval(grad_norm_mx, clipped_grads)
        grad_norm_val = float(grad_norm_mx)

        if not math.isfinite(grad_norm_val):
            skipped_steps += 1
            print(
                f"dpo: warning: skipping step {step + 1} (non-finite grad_norm={grad_norm_val})",
                file=sys.stderr,
            )
            acc_grads = None
            del scaled_grads, clipped_grads
            mx.clear_cache()
            step += 1
            continue

        optimizer.learning_rate = cur_lr
        optimizer.update(model, clipped_grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        del acc_grads, scaled_grads, clipped_grads
        mx.clear_cache()

        step += 1
        last_loss = sums["loss"] / pair_count
        peak_gb = mx.get_peak_memory() / (1024**3)
        row: dict[str, Any] = {
            "step": step,
            "lr": cur_lr,
            "loss_type": loss_type,
            "loss": last_loss,
            "dpo_loss": sums["dpo_loss"] / pair_count,
            "nll_loss": sums["nll_loss"] / pair_count,
            "margin": sums["margin"] / pair_count,
            "reward_acc": sums["reward_acc"] / pair_count,
            "chosen_logp": sums["chosen_logp"] / pair_count,
            "rejected_logp": sums["rejected_logp"] / pair_count,
            "pairs": pair_count,
            "grad_norm": grad_norm_val,
            "peak_gb": peak_gb,
            "elapsed_s": time.time() - t_start,
        }

        should_eval = bool(val_pairs) and eval_every > 0 and (step % eval_every == 0 or step == total_steps)
        if should_eval:
            ev = eval_dpo(
                model,
                val_pairs,
                val_ref_w=val_ref_chosen,
                val_ref_l=val_ref_rejected,
                loss_type=loss_type,
                beta=beta,
                nll_weight=nll_weight,
                simpo_gamma=simpo_gamma,
                grad_checkpoint=False,
                vocab_chunk=vocab_chunk,
            )
            last_eval = ev
            last_eval_step = step
            row.update(ev)
            if math.isfinite(ev["val_loss"]) and ev["val_loss"] < best_val_loss:
                best_val_loss = ev["val_loss"]
                save_ckpt("best", {"step": step, "loss_type": loss_type, "best_val_loss": best_val_loss})

        _append_jsonl(metrics_path, row)

        if save_every > 0 and step % save_every == 0:
            extra = {
                "step": step,
                "loss_type": loss_type,
                "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
            }
            save_ckpt(f"step-{step}", extra)
            save_ckpt("latest", extra)

    if val_pairs and last_eval_step != step:
        ev = eval_dpo(
            model,
            val_pairs,
            val_ref_w=val_ref_chosen,
            val_ref_l=val_ref_rejected,
            loss_type=loss_type,
            beta=beta,
            nll_weight=nll_weight,
            simpo_gamma=simpo_gamma,
            grad_checkpoint=False,
            vocab_chunk=vocab_chunk,
        )
        last_eval = ev
        last_eval_step = step
        if math.isfinite(ev["val_loss"]) and ev["val_loss"] < best_val_loss:
            best_val_loss = ev["val_loss"]
            save_ckpt("best", {"step": step, "loss_type": loss_type, "best_val_loss": best_val_loss})
        _append_jsonl(metrics_path, {"step": step, "event": "final_eval", **ev})

    final_extra = {
        "step": step,
        "loss_type": loss_type,
        "skipped_steps": skipped_steps,
        "last_loss": last_loss if math.isfinite(last_loss) else None,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
    }
    save_ckpt("final", final_extra)
    save_ckpt("latest", final_extra)
    if not (out / "best" / "adapter_config.json").is_file():
        save_ckpt("best", final_extra)

    return {
        "steps": step,
        "skipped_steps": skipped_steps,
        "loss_type": loss_type,
        "last_loss": last_loss,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "last_eval": last_eval,
        "adapter_stats": adapter_stats,
        "out_dir": str(out),
    }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m locals.inkling_tune.dpo",
        description="Memory-safe DPO/IPO/SimPO LoRA trainer for Inkling 2 Loop.",
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-data")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", help="Optional LoRA adapter directory to initialize from.")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-weight", type=float, default=0.1)
    ap.add_argument("--simpo-gamma", type=float, default=0.5)
    ap.add_argument("--loss-type", default="dpo", choices=("dpo", "ipo", "simpo"))
    ap.add_argument("--ref-cache", help="Reference logprob cache .npz (default: <out>/ref_cache.npz).")
    ap.add_argument("--recompute-ref", action="store_true")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--targets", default="attn,message_gate,router")
    ap.add_argument("--train-experts", action="store_true")
    ap.add_argument("--expert-rank", type=int, default=8)
    ap.add_argument("--expert-alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--vocab-chunk", type=int, default=256)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    model_path = Path(args.model).expanduser()
    data_path = Path(args.data).expanduser()
    val_data_path = Path(args.val_data).expanduser() if args.val_data else None
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, model_config = load_inkling_for_training(model_path)

    train_records = dedupe_records(load_dpo_jsonl(data_path))
    if val_data_path is not None:
        val_records = dedupe_records(load_dpo_jsonl(val_data_path))
    else:
        train_records, val_records = split_train_val(train_records, val_ratio=args.val_ratio, seed=args.seed)

    train_pairs, train_dropped = _render_dpo_batch(tokenizer, train_records, args.max_seq_len)
    val_pairs, val_dropped = _render_dpo_batch(tokenizer, val_records, args.max_seq_len)
    if train_dropped or val_dropped:
        print(f"dpo: dropped by truncation: train={train_dropped}, val={val_dropped}", file=sys.stderr)

    lora_cfg = LoraConfig(
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        layers=args.layers,
        targets=_parse_targets(args.targets, args.train_experts),
        expert_rank=args.expert_rank,
        expert_alpha=args.expert_alpha,
        grad_checkpoint=not args.no_grad_checkpoint,
        vocab_chunk_tokens=args.vocab_chunk,
    )
    apply_lora(model, lora_cfg)

    init_adapter_sha: Optional[str] = None
    if args.init_adapter:
        init_dir = Path(args.init_adapter).expanduser()
        init_meta_raw, _weights_path = _read_adapter_meta(init_dir)
        saved_cfg = lora_config_from_meta(init_meta_raw, init_dir)
        verify_lora_config_match(saved_cfg, lora_cfg, f"init-adapter {init_dir}")
        init_meta = load_adapter(init_dir, model)
        init_adapter_sha = str(init_meta["adapters_sha256"])

    ref_chosen: Optional[np.ndarray] = None
    ref_rejected: Optional[np.ndarray] = None
    val_ref_chosen: Optional[np.ndarray] = None
    val_ref_rejected: Optional[np.ndarray] = None

    if args.loss_type in {"dpo", "ipo"}:
        ds_hash = hashlib.sha256()
        ds_hash.update(_sha256_file(data_path).encode("utf-8"))
        if val_data_path is not None:
            ds_hash.update(b":val:")
            ds_hash.update(_sha256_file(val_data_path).encode("utf-8"))
        else:
            ds_hash.update(f":ratio:{args.val_ratio}:seed:{args.seed}".encode("utf-8"))
        tmpl_path = model_path / "chat_template.jinja"
        if tmpl_path.is_file():
            tmpl_sha = _sha256_file(tmpl_path)
        else:
            tmpl_text = getattr(tokenizer, "chat_template", "") or ""
            tmpl_sha = _sha256_bytes(str(tmpl_text).encode("utf-8"))
        index_sha, shard_fp, tok_shas = _compute_model_dir_fingerprints(model_path)
        cache_key = compute_ref_cache_key(
            model_config,
            init_adapter_sha,
            ds_hash.hexdigest(),
            args.max_seq_len,
            tmpl_sha,
            index_sha256=index_sha,
            shard_fingerprint=shard_fp,
            tokenizer_sha256s=tok_shas,
        )
        cache_path = Path(args.ref_cache).expanduser() if args.ref_cache else out_dir / "ref_cache.npz"
        if cache_path.exists() and not args.recompute_ref:
            ref_chosen, ref_rejected, val_ref_chosen, val_ref_rejected, _meta = load_ref_cache(
                cache_path,
                cache_key,
                expected_train_pairs=len(train_pairs),
                expected_val_pairs=len(val_pairs),
            )
            print(f"dpo: loaded verified ref cache from {cache_path}", file=sys.stderr)
        else:
            ref_chosen, ref_rejected, val_ref_chosen, val_ref_rejected, _meta = compute_ref_cache(
                model,
                train_pairs,
                cache_path,
                cache_key=cache_key,
                val_pairs=val_pairs,
                grad_checkpoint=False,
                vocab_chunk=args.vocab_chunk,
                extra_meta={"loss_type": args.loss_type, "max_seq_len": args.max_seq_len},
            )
            print(f"dpo: wrote ref cache to {cache_path}", file=sys.stderr)

    summary = train_dpo(
        model,
        tokenizer,
        train_pairs,
        val_pairs,
        out_dir=out_dir,
        lora_cfg=lora_cfg,
        apply_adapters=False,
        loss_type=args.loss_type,
        beta=args.beta,
        nll_weight=args.nll_weight,
        simpo_gamma=args.simpo_gamma,
        ref_chosen=ref_chosen,
        ref_rejected=ref_rejected,
        val_ref_chosen=val_ref_chosen,
        val_ref_rejected=val_ref_rejected,
        epochs=args.epochs,
        max_steps=args.max_steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        save_every=args.save_every,
        eval_every=args.eval_every,
        vocab_chunk=args.vocab_chunk,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
