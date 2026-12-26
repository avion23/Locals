"""Token-weighted LoRA SFT trainer for Inkling 2 Loop.

    python -m locals.inkling_tune.sft --model ~/models/locals-nvfp4-uncens-fp2 \
        --data data/sft.jsonl --out runs/sft-run
"""

from __future__ import annotations

import argparse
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
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from ..models import inkling2_loop as ink
from .dataset import render_sft_batch
from .lora import (
    LoraConfig,
    _fsync_file,
    _read_adapter_meta,
    apply_lora,
    chunked_sequence_logprobs,
    load_adapter,
    load_inkling_for_training,
    lora_config_from_meta,
    save_adapter,
    verify_lora_config_match,
)
from .schema import dedupe_records, load_sft_jsonl, split_train_val

Example = tuple[list[int], list[int]]


def lr_schedule(
    step: int,
    total_steps: int,
    lr: float,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.05,
) -> float:
    """Cosine learning-rate decay with linear warmup (0-indexed step)."""
    if total_steps <= 1:
        return float(lr)
    step = max(0, min(step, total_steps - 1))
    min_lr = lr * min_lr_ratio
    warmup_steps = int(round(total_steps * warmup_ratio))
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))
    if warmup_steps > 0 and step < warmup_steps:
        return float(lr * (step + 1) / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + (lr - min_lr) * cosine)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _cast_tree_fp32(tree: Any) -> Any:
    return tree_map(lambda x: x.astype(mx.float32) if isinstance(x, mx.array) else x, tree)


def eval_sft(
    model: ink.Model,
    examples: Sequence[Example],
    *,
    grad_checkpoint: bool = False,
    vocab_chunk: int = 256,
) -> dict[str, float]:
    """Compute exact token-weighted validation NLL and perplexity with dropout disabled."""
    if not examples:
        return {"val_nll": math.nan, "val_ppl": math.nan, "val_tokens": 0.0}
    was_training = getattr(model, "training", True)
    model.eval()
    total_logp = 0.0
    total_tok = 0
    try:
        for ids, mask in examples:
            n_tok = int(sum(mask[1:]))
            if n_tok <= 0 or len(ids) < 2:
                continue
            inp = mx.array([ids], dtype=mx.int32)
            msk = mx.array([mask], dtype=mx.float32)
            logp_sum, _ = chunked_sequence_logprobs(
                model,
                inp,
                msk,
                grad_checkpoint=grad_checkpoint,
                chunk_tokens=vocab_chunk,
            )
            mx.eval(logp_sum)
            val = float(logp_sum)
            if not math.isfinite(val):
                return {"val_nll": math.nan, "val_ppl": math.nan, "val_tokens": float(total_tok)}
            total_logp += val
            total_tok += n_tok
    finally:
        if was_training:
            model.train()
    if total_tok <= 0:
        return {"val_nll": math.nan, "val_ppl": math.nan, "val_tokens": 0.0}
    nll = -total_logp / float(total_tok)
    ppl = math.exp(min(nll, 50.0))
    return {"val_nll": nll, "val_ppl": ppl, "val_tokens": float(total_tok)}


def _resolve_resume_dir(out_dir: Path) -> Optional[Path]:
    for name in ("latest", "final"):
        cand = out_dir / name
        if (cand / "adapter_config.json").is_file() and (cand / "adapters.safetensors").is_file():
            return cand
    return None


def _parse_targets(targets_str: str, train_experts: bool) -> tuple[str, ...]:
    parts = [p.strip() for p in targets_str.split(",") if p.strip()]
    if train_experts and "experts" not in parts:
        parts.append("experts")
    return tuple(parts)


def _save_optimizer_state(dest: Path, optimizer: optim.AdamW) -> None:
    items = tree_flatten(optimizer.state)
    if not items:
        return
    tensors = {k: v for k, v in items if isinstance(v, mx.array)}
    if not tensors:
        return
    opt_path = dest / "optimizer.safetensors"
    opt_tmp = dest / "optimizer.tmp.safetensors"
    mx.save_safetensors(str(opt_tmp), tensors)
    _fsync_file(opt_tmp)
    os.replace(opt_tmp, opt_path)


def _load_optimizer_state(resume_dir: Path, optimizer: optim.AdamW, model: ink.Model) -> bool:
    opt_path = resume_dir / "optimizer.safetensors"
    if not opt_path.is_file():
        print(
            f"sft: warning: {opt_path} not found; resuming with fresh optimizer moments",
            file=sys.stderr,
        )
        return False
    loaded = mx.load(str(opt_path))
    if not isinstance(loaded, dict) or not loaded:
        raise ValueError(f"{opt_path}: expected non-empty optimizer tensor dict")
    optimizer.init(model.trainable_parameters())
    expected_keys = {k for k, v in tree_flatten(optimizer.state) if isinstance(v, mx.array)}
    actual_keys = set(loaded.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"{opt_path}: optimizer state key mismatch "
            f"(missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)}))"
        )
    optimizer.state = tree_unflatten(list(loaded.items()))
    mx.eval(optimizer.state)
    return True


def train_sft(
    model: ink.Model,
    tokenizer: Any,
    train_examples: Sequence[Example],
    val_examples: Sequence[Example],
    *,
    out_dir: str | Path,
    lora_cfg: Optional[LoraConfig] = None,
    apply_adapters: bool = True,
    epochs: int = 2,
    max_steps: int = 0,
    grad_accum: int = 8,
    lr: float = 2e-5,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    save_every: int = 100,
    eval_every: int = 100,
    vocab_chunk: int = 256,
    start_step: int = 0,
    best_val_nll: float = math.inf,
    resume_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Run token-weighted LoRA SFT on pre-tokenized (input_ids, assistant_mask) examples."""
    del tokenizer  # Kept in signature for caller symmetry.
    if not train_examples:
        raise ValueError("train_examples must not be empty")
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if grad_accum <= 0:
        raise ValueError(f"grad_accum must be positive, got {grad_accum}")
    if lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr}")

    cfg = lora_cfg or LoraConfig(vocab_chunk_tokens=vocab_chunk)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    adapter_stats: dict[str, int] = {}
    if apply_adapters:
        adapter_stats = apply_lora(model, cfg)

    mx.random.seed(seed)
    rng = random.Random(seed)
    schedule_examples: list[Example] = []
    for _epoch in range(epochs):
        epoch_items = list(train_examples)
        rng.shuffle(epoch_items)
        schedule_examples.extend(epoch_items)

    planned_steps = max_steps if max_steps > 0 else math.ceil(len(schedule_examples) / grad_accum)
    total_steps = max(1, planned_steps)

    if start_step >= total_steps:
        print(
            f"sft: start_step={start_step} >= total_steps={total_steps}; nothing to do (preserving existing checkpoints)",
            file=sys.stderr,
        )
        return {
            "steps": start_step,
            "skipped_steps": 0,
            "last_train_nll": math.nan,
            "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None,
            "last_eval": {},
            "adapter_stats": adapter_stats,
            "out_dir": str(out),
            "resumed_complete": True,
        }

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)
    if resume_dir is not None:
        _load_optimizer_state(Path(resume_dir), optimizer, model)

    def nll_sum_fn(m: ink.Model, inp: mx.array, msk: mx.array) -> mx.array:
        logp_sum, _ = chunked_sequence_logprobs(
            m,
            inp,
            msk,
            grad_checkpoint=cfg.grad_checkpoint,
            chunk_tokens=vocab_chunk,
        )
        return -logp_sum

    value_and_grad_fn = nn.value_and_grad(model, nll_sum_fn)
    model.train()

    step = start_step
    skipped_steps = 0
    last_train_loss = math.nan
    last_eval: dict[str, float] = {}
    last_eval_step = -1
    t_start = time.time()

    def save_ckpt(tag: str, extra: dict[str, Any], *, save_opt: bool = False) -> None:
        payload = {"grad_accum": int(grad_accum), **extra}
        save_adapter(out / tag, model, cfg, extra_meta=payload)
        if save_opt:
            _save_optimizer_state(out / tag, optimizer)

    # Support resuming cleanly by offsetting past already-completed examples if start_step > 0.
    offset = min(len(schedule_examples), start_step * grad_accum)
    cursor = offset

    while step < total_steps and cursor < len(schedule_examples):
        batch = schedule_examples[cursor : cursor + grad_accum]
        cursor += len(batch)
        if not batch:
            break

        cur_lr = lr_schedule(step, total_steps, lr, min_lr_ratio=min_lr_ratio, warmup_ratio=warmup_ratio)
        acc_grads: Any = None
        step_nll_sum = 0.0
        step_tok_count = 0
        bad_micro = False

        for ids, mask in batch:
            n_tok = int(sum(mask[1:]))
            if n_tok <= 0 or len(ids) < 2:
                continue
            inp = mx.array([ids], dtype=mx.int32)
            msk = mx.array([mask], dtype=mx.float32)
            loss_mx, grads = value_and_grad_fn(model, inp, msk)
            grads_fp32 = _cast_tree_fp32(grads)
            mx.eval(loss_mx, grads_fp32)
            loss_val = float(loss_mx)
            if not math.isfinite(loss_val):
                bad_micro = True
                del grads, grads_fp32
                continue
            if acc_grads is None:
                acc_grads = grads_fp32
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads_fp32)
                mx.eval(acc_grads)
            step_nll_sum += loss_val
            step_tok_count += n_tok
            del grads, grads_fp32

        if bad_micro or acc_grads is None or step_tok_count <= 0:
            skipped_steps += 1
            print(
                f"sft: warning: skipping step {step + 1} (bad_micro={bad_micro}, tok_count={step_tok_count})",
                file=sys.stderr,
            )
            acc_grads = None
            mx.clear_cache()
            step += 1
            continue

        # Exact token-weighted conservation: divide accumulated FP32 grads ONCE by total token count.
        inv_tok = 1.0 / float(step_tok_count)
        scaled_grads = tree_map(lambda g: g * inv_tok, acc_grads)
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
                f"sft: warning: skipping step {step + 1} (non-finite grad_norm={grad_norm_val})",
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
        train_nll = step_nll_sum / float(step_tok_count)
        last_train_loss = train_nll
        peak_gb = mx.get_peak_memory() / (1024**3)
        row: dict[str, Any] = {
            "step": step,
            "lr": cur_lr,
            "train_nll": train_nll,
            "train_ppl": math.exp(min(train_nll, 50.0)),
            "tokens": step_tok_count,
            "grad_norm": grad_norm_val,
            "peak_gb": peak_gb,
            "elapsed_s": time.time() - t_start,
        }

        should_eval = bool(val_examples) and eval_every > 0 and (step % eval_every == 0 or step == total_steps)
        if should_eval:
            ev = eval_sft(model, val_examples, grad_checkpoint=False, vocab_chunk=vocab_chunk)
            last_eval = ev
            last_eval_step = step
            row.update(ev)
            val_nll = ev["val_nll"]
            if math.isfinite(val_nll) and val_nll < best_val_nll:
                best_val_nll = val_nll
                save_ckpt("best", {"step": step, "best_val_nll": best_val_nll, "val_nll": val_nll})

        _append_jsonl(metrics_path, row)

        if save_every > 0 and step % save_every == 0:
            extra = {"step": step, "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None}
            save_ckpt(f"step-{step}", extra, save_opt=True)
            save_ckpt("latest", extra, save_opt=True)

    # Always run final validation if we haven't evaluated on the final step.
    if val_examples and last_eval_step != step:
        ev = eval_sft(model, val_examples, grad_checkpoint=False, vocab_chunk=vocab_chunk)
        last_eval = ev
        last_eval_step = step
        val_nll = ev["val_nll"]
        if math.isfinite(val_nll) and val_nll < best_val_nll:
            best_val_nll = val_nll
            save_ckpt("best", {"step": step, "best_val_nll": best_val_nll, "val_nll": val_nll})
        _append_jsonl(metrics_path, {"step": step, "event": "final_eval", **ev})

    final_extra = {
        "step": step,
        "skipped_steps": skipped_steps,
        "train_nll": last_train_loss if math.isfinite(last_train_loss) else None,
        "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None,
    }
    save_ckpt("final", final_extra, save_opt=True)
    save_ckpt("latest", final_extra, save_opt=True)
    if not (out / "best" / "adapter_config.json").is_file():
        save_ckpt("best", final_extra)

    return {
        "steps": step,
        "skipped_steps": skipped_steps,
        "last_train_nll": last_train_loss,
        "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None,
        "last_eval": last_eval,
        "adapter_stats": adapter_stats,
        "out_dir": str(out),
    }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m locals.inkling_tune.sft",
        description="Token-weighted LoRA SFT trainer for Inkling 2 Loop.",
    )
    ap.add_argument("--model", required=True, help="Base Inkling 2 Loop model directory.")
    ap.add_argument("--data", required=True, help="Training SFT JSONL file.")
    ap.add_argument("--val-data", help="Optional held-out validation SFT JSONL file.")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Group-split val ratio when --val-data is omitted.")
    ap.add_argument("--out", required=True, help="Output directory for checkpoints and metrics.jsonl.")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--targets", default="attn,message_gate,router")
    ap.add_argument("--train-experts", action="store_true")
    ap.add_argument("--expert-rank", type=int, default=8)
    ap.add_argument("--expert-alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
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
    ap.add_argument("--resume", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.out).expanduser()
    model, tokenizer, _config = load_inkling_for_training(Path(args.model).expanduser())

    train_records = dedupe_records(load_sft_jsonl(Path(args.data).expanduser()))
    if args.val_data:
        val_records = dedupe_records(load_sft_jsonl(Path(args.val_data).expanduser()))
    else:
        train_records, val_records = split_train_val(train_records, val_ratio=args.val_ratio, seed=args.seed)

    train_examples, train_dropped = render_sft_batch(tokenizer, train_records, args.max_seq_len)
    val_examples, val_dropped = render_sft_batch(tokenizer, val_records, args.max_seq_len)
    if train_dropped or val_dropped:
        print(
            f"sft: dropped by truncation: train={train_dropped}, val={val_dropped}",
            file=sys.stderr,
        )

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

    start_step = 0
    best_val_nll = math.inf
    resume_dir: Optional[Path] = None
    if args.resume:
        resume_dir = _resolve_resume_dir(out_dir)
        if resume_dir is not None:
            meta, _weights_path = _read_adapter_meta(resume_dir)
            saved_cfg = lora_config_from_meta(meta, resume_dir)
            verify_lora_config_match(saved_cfg, lora_cfg, f"resume from {resume_dir}")
            extra = meta.get("extra") or {}
            saved_ga = extra.get("grad_accum")
            if saved_ga is not None and int(saved_ga) != int(args.grad_accum):
                raise ValueError(
                    f"resume from {resume_dir}: grad_accum mismatch (saved={saved_ga} vs requested={args.grad_accum})"
                )
            load_adapter(resume_dir, model)
            start_step = int(extra.get("step") or 0)
            if extra.get("best_val_nll") is not None:
                best_val_nll = float(extra["best_val_nll"])
            print(f"sft: resumed from {resume_dir} at step {start_step}", file=sys.stderr)

    summary = train_sft(
        model,
        tokenizer,
        train_examples,
        val_examples,
        out_dir=out_dir,
        lora_cfg=lora_cfg,
        apply_adapters=False,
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
        start_step=start_step,
        best_val_nll=best_val_nll,
        resume_dir=resume_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
