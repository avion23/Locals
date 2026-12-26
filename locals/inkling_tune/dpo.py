"""Memory-safe DPO / DPO-Norm / IPO / SimPO LoRA trainer for Inkling 2 Loop.

    python -m locals.inkling_tune.dpo --model ~/models/locals-nvfp4-uncens-fp2 \
        --data data/dpo.jsonl --out runs/dpo-run --loss-type dpo
"""

from __future__ import annotations

import argparse
import collections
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
from .dataset import DROP_REASONS, render_dpo_tokens
from .lora import (
    ACT_BUCKETS,
    LEN_BUCKETS,
    LoraConfig,
    _read_adapter_meta,
    append_jsonl,
    apply_lora,
    cast_tree_fp32,
    chunked_sequence_logprobs,
    load_adapter,
    load_inkling_for_training,
    load_optimizer_state,
    lora_config_from_meta,
    pad_sequence_batch,
    pick_bucket,
    resolve_checkpoint_every,
    save_adapter,
    sha256_file,
    verify_lora_config_match,
)
from .schema import dedupe_records, load_dpo_jsonl, split_train_val
from .sft import _read_best_metric, _resolve_lora_config, _resolve_resume_dir, lr_schedule

DpoPair = tuple[list[int], list[int], list[int], list[int]]
_MAX_COMPILED_SHAPES = 8
_VALID_LOSS_TYPES = ("dpo", "dpo_norm", "ipo", "simpo")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    """Exact FP32 scalar loss and analytic derivatives (dL/d pi_w, dL/d pi_l) for DPO/DPO-Norm/IPO/SimPO."""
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
    elif loss_type == "dpo_norm":
        # Length-normalized DPO: margin and NLL anchor share [nats/token] units.
        gap = (pi_w - ref_w) / nw - (pi_l - ref_l) / nl
        margin = beta * gap
        pref_loss = _softplus(-margin)
        coeff = beta * _stable_sigmoid(-margin)
        dw = -coeff / nw + nll_dw
        dl = coeff / nl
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
    index_sha = sha256_file(idx_path) if idx_path.is_file() else None
    shards: list[dict[str, Any]] = []
    for p in sorted(model_path.glob("model*.safetensors")):
        if p.name == "model-draft.safetensors" or not p.is_file():
            continue
        st = p.stat()
        shards.append({"name": p.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    tok_shas: dict[str, Optional[str]] = {}
    for fname in _TOKENIZER_FILES:
        fp = model_path / fname
        tok_shas[fname] = sha256_file(fp) if fp.is_file() else None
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


def _eval_one_seq(
    model: ink.Model,
    ids: list[int],
    mask: list[int],
    *,
    grad_checkpoint: bool,
    vocab_chunk: int,
) -> float:
    inp, msk, act_idx, act_msk, n_active = pad_sequence_batch([(ids, mask)])
    if n_active <= 0:
        return 0.0
    lp, _ = chunked_sequence_logprobs(
        model,
        inp,
        msk,
        grad_checkpoint=grad_checkpoint,
        chunk_tokens=vocab_chunk,
        active_idx=act_idx,
        active_mask=act_msk,
    )
    mx.eval(lp)
    return float(lp)


def _eval_pair_logprobs(
    model: ink.Model,
    pairs: Sequence[DpoPair],
    *,
    grad_checkpoint: bool = False,
    vocab_chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    if not pairs:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    ref_w = np.empty((len(pairs),), dtype=np.float32)
    ref_l = np.empty((len(pairs),), dtype=np.float32)
    for i, (w_ids, w_mask, l_ids, l_mask) in enumerate(pairs):
        vw = _eval_one_seq(model, w_ids, w_mask, grad_checkpoint=grad_checkpoint, vocab_chunk=vocab_chunk)
        if not math.isfinite(vw):
            raise ValueError(f"non-finite reference chosen logprob at pair {i}: {vw}")
        vl = _eval_one_seq(model, l_ids, l_mask, grad_checkpoint=grad_checkpoint, vocab_chunk=vocab_chunk)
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
    vocab_chunk: int = 512,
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
        "npz_sha256": sha256_file(path),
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
    actual_sha = sha256_file(path)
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


def _render_dpo_batch(tokenizer: Any, records: Sequence[Any], max_seq_len: int) -> tuple[list[DpoPair], int]:
    kept: list[DpoPair] = []
    dropped = 0
    for rec in records:
        try:
            kept.append(render_dpo_tokens(tokenizer, rec, max_seq_len))
        except ValueError as exc:
            if str(exc) in DROP_REASONS:
                dropped += 1
                continue
            raise
    return kept, dropped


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
    vocab_chunk: int = 512,
) -> dict[str, float]:
    """Evaluate DPO/DPO-Norm/IPO/SimPO loss, margin, and reward accuracy on held-out pairs."""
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
            pi_w = _eval_one_seq(model, w_ids, w_mask, grad_checkpoint=grad_checkpoint, vocab_chunk=vocab_chunk)
            pi_l = _eval_one_seq(model, l_ids, l_mask, grad_checkpoint=grad_checkpoint, vocab_chunk=vocab_chunk)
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
    vocab_chunk: int = 512,
    checkpoint_every: str | int = "auto",
    compile_step: bool = True,
    start_step: int = 0,
    best_val_loss: float = math.inf,
    resume_dir: Optional[str | Path] = None,
    run_fingerprint: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run memory-safe 1x-sequence DPO/DPO-Norm/IPO/SimPO training using exact chain-rule gradients."""
    del tokenizer
    if not train_pairs:
        raise ValueError("train_pairs must not be empty")
    if loss_type not in _VALID_LOSS_TYPES:
        raise ValueError(f"unsupported loss_type: {loss_type!r}")
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    if epochs <= 0 or grad_accum <= 0 or lr <= 0.0:
        raise ValueError("epochs, grad_accum, and lr must be positive")
    if loss_type in {"dpo", "dpo_norm", "ipo"}:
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
    if start_step >= total_steps:
        print(
            f"dpo: start_step={start_step} >= total_steps={total_steps}; nothing to do (preserving existing checkpoints)",
            file=sys.stderr,
        )
        return {
            "steps": start_step,
            "skipped_steps": 0,
            "loss_type": loss_type,
            "last_loss": math.nan,
            "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
            "last_eval": {},
            "adapter_stats": adapter_stats,
            "out_dir": str(out),
            "resumed_complete": True,
        }

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay, bias_correction=True)
    if resume_dir is not None:
        rdir = Path(resume_dir)
        rmeta, _ = _read_adapter_meta(rdir)
        opt_sha = (rmeta.get("extra") or {}).get("optimizer_sha256")
        if not load_optimizer_state(rdir, optimizer, model, expected_sha256=opt_sha):
            print(
                f"dpo: warning: {rdir / 'optimizer.safetensors'} not found; resuming with fresh optimizer moments",
                file=sys.stderr,
            )

    compiled_cache: collections.OrderedDict[tuple[int, int, int], Any] = collections.OrderedDict()
    raw_vg_cache: dict[int, Any] = {}

    def get_vg(len_b: int, act_b: int, ckpt_every: int):
        if ckpt_every not in raw_vg_cache:
            def logp_sum_fn(
                m: ink.Model,
                inp: mx.array,
                msk: mx.array,
                act_idx: mx.array,
                act_msk: mx.array,
                _ce: int = ckpt_every,
            ) -> mx.array:
                logp_sum, _ = chunked_sequence_logprobs(
                    m,
                    inp,
                    msk,
                    grad_checkpoint=(_ce > 0),
                    checkpoint_every=_ce,
                    chunk_tokens=vocab_chunk,
                    active_idx=act_idx,
                    active_mask=act_msk,
                )
                return logp_sum

            raw_vg_cache[ckpt_every] = nn.value_and_grad(model, logp_sum_fn)

        if not compile_step or cfg.dropout > 0.0:
            vg = raw_vg_cache[ckpt_every]
            return lambda inp, msk, ai, am: vg(model, inp, msk, ai, am)

        key = (len_b, act_b, ckpt_every)
        cached = compiled_cache.get(key)
        if cached is not None:
            compiled_cache.move_to_end(key)
            return cached
        vg = raw_vg_cache[ckpt_every]
        fn = mx.compile(
            lambda inp, msk, ai, am, _vg=vg: _vg(model, inp, msk, ai, am),
            inputs=model.state,
            outputs=model.state,
        )
        compiled_cache[key] = fn
        if len(compiled_cache) > _MAX_COMPILED_SHAPES:
            compiled_cache.popitem(last=False)
        return fn

    model.train()

    step = start_step
    cursor = min(len(schedule), start_step * grad_accum)
    skipped_steps = 0
    last_eval: dict[str, float] = {}
    last_eval_step = -1
    last_loss = math.nan
    t_start = time.time()

    def save_ckpt(tag: str, extra: dict[str, Any], *, save_opt: bool = False) -> None:
        payload: dict[str, Any] = {"grad_accum": int(grad_accum), "loss_type": loss_type, **extra}
        if run_fingerprint is not None:
            payload["run_fingerprint"] = run_fingerprint
        save_adapter(out / tag, model, cfg, extra_meta=payload, optimizer=(optimizer if save_opt else None))

    def eval_seq_vg(ids: list[int], mask: list[int]) -> tuple[float, Any]:
        use_buckets = compile_step and cfg.dropout == 0.0
        raw_len = len(ids)
        raw_act = int(sum(mask[1:]))
        len_b = pick_bucket(raw_len, LEN_BUCKETS) if use_buckets else raw_len
        act_b = pick_bucket(raw_act, ACT_BUCKETS) if use_buckets else max(1, raw_act)
        ckpt_every = resolve_checkpoint_every(checkpoint_every, len_b, default_on=cfg.grad_checkpoint)
        inp, msk, act_idx, act_msk, _ = pad_sequence_batch([(ids, mask)], len_bucket=len_b, act_bucket=act_b)
        lp_mx, g = get_vg(len_b, act_b, ckpt_every)(inp, msk, act_idx, act_msk)
        g_fp32 = cast_tree_fp32(g)
        mx.eval(lp_mx, g_fp32)
        del g
        return float(lp_mx), g_fp32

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

            pi_w_val, g_w_fp32 = eval_seq_vg(w_ids, w_mask)
            if not math.isfinite(pi_w_val):
                bad_micro = True
                del g_w_fp32
                break
            pi_l_val, g_l_fp32 = eval_seq_vg(l_ids, l_mask)
            if not math.isfinite(pi_l_val):
                bad_micro = True
                del g_w_fp32, g_l_fp32
                break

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
                break

            dw = stats["dw"]
            dl = stats["dl"]
            if acc_grads is None:
                acc_grads = tree_map(lambda a, b: a * dw + b * dl, g_w_fp32, g_l_fp32)
            else:
                acc_grads = tree_map(lambda acc, a, b: acc + a * dw + b * dl, acc_grads, g_w_fp32, g_l_fp32)
            mx.eval(acc_grads)
            del g_w_fp32, g_l_fp32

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
            mx.clear_cache()
            last_eval = ev
            last_eval_step = step
            row.update(ev)
            if math.isfinite(ev["val_loss"]) and ev["val_loss"] < best_val_loss:
                best_val_loss = ev["val_loss"]
                save_ckpt("best", {"step": step, "best_val_loss": best_val_loss})

        append_jsonl(metrics_path, row)

        if save_every > 0 and step % save_every == 0:
            extra = {"step": step, "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None}
            save_ckpt(f"step-{step}", extra, save_opt=True)
            save_ckpt("latest", extra, save_opt=True)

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
        mx.clear_cache()
        last_eval = ev
        last_eval_step = step
        if math.isfinite(ev["val_loss"]) and ev["val_loss"] < best_val_loss:
            best_val_loss = ev["val_loss"]
            save_ckpt("best", {"step": step, "best_val_loss": best_val_loss})
        append_jsonl(metrics_path, {"step": step, "event": "final_eval", **ev})

    final_extra = {
        "step": step,
        "skipped_steps": skipped_steps,
        "last_loss": last_loss if math.isfinite(last_loss) else None,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
    }
    save_ckpt("final", final_extra, save_opt=True)
    save_ckpt("latest", final_extra, save_opt=True)
    if not (out / "best" / "adapter_config.json").is_file():
        save_ckpt("best", final_extra)
    mx.clear_cache()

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
        description="Memory-safe DPO/DPO-Norm/IPO/SimPO LoRA trainer for Inkling 2 Loop.",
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
    ap.add_argument("--loss-type", default="dpo", choices=_VALID_LOSS_TYPES)
    ap.add_argument("--ref-cache", help="Reference logprob cache .npz (default: <out>/ref_cache.npz).")
    ap.add_argument("--recompute-ref", action="store_true")
    ap.add_argument("--rank", type=int, default=None, help="LoRA rank (default: 16, or inherited).")
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: 32.0, or inherited).")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--layers", default=None, help="Layer spec (default: all, or inherited).")
    ap.add_argument("--targets", default=None, help="Comma-separated targets from attn,message_gate,router,experts.")
    ap.add_argument("--expert-rank", type=int, default=None, help="Expert LoRA rank (default: 8).")
    ap.add_argument("--expert-alpha", type=float, default=None, help="Expert LoRA alpha (default: 16.0).")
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
    ap.add_argument("--checkpoint-every", default="auto", help="Gradient checkpoint interval: 'auto', 0 (off), 1, 2, 6...")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--no-compile", action="store_true", help="Disable bucketed mx.compile graph caching.")
    ap.add_argument("--vocab-chunk", type=int, default=512)
    ap.add_argument("--resume", action="store_true")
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
        print(f"dpo: dropped overlong/identical: train={train_dropped}, val={val_dropped}", file=sys.stderr)

    start_step = 0
    best_val_loss = math.inf
    resume_dir: Optional[Path] = None
    resume_meta: Optional[dict[str, Any]] = None
    init_meta_raw: Optional[dict[str, Any]] = None
    base_cfg: Optional[LoraConfig] = None
    context = "dpo"

    if args.resume:
        resume_dir = _resolve_resume_dir(out_dir)
        if resume_dir is None:
            print(f"dpo: warning: --resume requested but no checkpoint found in {out_dir}; starting from step 0", file=sys.stderr)
        else:
            resume_meta, _ = _read_adapter_meta(resume_dir)
            base_cfg = lora_config_from_meta(resume_meta, resume_dir)
            context = f"resume from {resume_dir}"

    if args.init_adapter:
        init_dir = Path(args.init_adapter).expanduser()
        init_meta_raw, _ = _read_adapter_meta(init_dir)
        init_cfg = lora_config_from_meta(init_meta_raw, init_dir)
        if base_cfg is None:
            base_cfg = init_cfg
            context = f"init-adapter {init_dir}"
        else:
            verify_lora_config_match(init_cfg, base_cfg, f"init-adapter {init_dir} vs {resume_dir}")

    lora_cfg = _resolve_lora_config(args, base_cfg, context)
    apply_lora(model, lora_cfg)

    init_adapter_sha: Optional[str] = None
    if args.init_adapter and init_meta_raw is not None:
        init_adapter_sha = str(init_meta_raw["adapters_sha256"])

    # Compute/load ref cache against the INITIAL policy (base or --init-adapter) before loading resume weights.
    ref_chosen: Optional[np.ndarray] = None
    ref_rejected: Optional[np.ndarray] = None
    val_ref_chosen: Optional[np.ndarray] = None
    val_ref_rejected: Optional[np.ndarray] = None

    if args.loss_type in {"dpo", "dpo_norm", "ipo"}:
        ds_hash = hashlib.sha256()
        ds_hash.update(sha256_file(data_path).encode("utf-8"))
        if val_data_path is not None:
            ds_hash.update(b":val:")
            ds_hash.update(sha256_file(val_data_path).encode("utf-8"))
        else:
            ds_hash.update(f":ratio:{args.val_ratio}:seed:{args.seed}".encode("utf-8"))
        tmpl_path = model_path / "chat_template.jinja"
        if tmpl_path.is_file():
            tmpl_sha = sha256_file(tmpl_path)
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
            if args.init_adapter:
                load_adapter(Path(args.init_adapter).expanduser(), model)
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

    run_fp: dict[str, Any] = {
        "data_sha256": sha256_file(data_path),
        "val_data_sha256": sha256_file(val_data_path) if val_data_path is not None else None,
        "val_ratio": None if val_data_path is not None else float(args.val_ratio),
        "max_seq_len": int(args.max_seq_len),
        "seed": int(args.seed),
        "loss_type": str(args.loss_type),
        "init_adapter_sha256": init_adapter_sha,
    }

    if resume_dir is not None and resume_meta is not None:
        extra = resume_meta.get("extra") or {}
        saved_ga = extra.get("grad_accum")
        if saved_ga is not None and int(saved_ga) != int(args.grad_accum):
            raise ValueError(
                f"resume from {resume_dir}: grad_accum mismatch (saved={saved_ga} vs requested={args.grad_accum})"
            )
        saved_loss = extra.get("loss_type")
        if saved_loss is not None and str(saved_loss) != str(args.loss_type):
            raise ValueError(
                f"resume from {resume_dir}: loss_type mismatch (saved={saved_loss!r} vs requested={args.loss_type!r})"
            )
        saved_fp = extra.get("run_fingerprint")
        if isinstance(saved_fp, dict) and saved_fp != run_fp:
            raise ValueError(
                f"resume from {resume_dir}: run_fingerprint mismatch "
                f"(saved={saved_fp} vs requested={run_fp}); use a new --out directory"
            )
        load_adapter(resume_dir, model)
        start_step = int(extra.get("step") or 0)
        if extra.get("best_val_loss") is not None:
            best_val_loss = float(extra["best_val_loss"])
        best_val_loss = _read_best_metric(out_dir, "best_val_loss", best_val_loss, higher_is_better=False)
        print(f"dpo: resumed from {resume_dir} at step {start_step}", file=sys.stderr)
    elif args.init_adapter:
        load_adapter(Path(args.init_adapter).expanduser(), model)

    ckpt_spec: str | int = 0 if args.no_grad_checkpoint else args.checkpoint_every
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
        checkpoint_every=ckpt_spec,
        compile_step=not args.no_compile,
        start_step=start_step,
        best_val_loss=best_val_loss,
        resume_dir=resume_dir,
        run_fingerprint=run_fp,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
