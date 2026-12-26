"""Token-weighted LoRA SFT trainer for Inkling 2 Loop.

    python -m locals.inkling_tune.sft --model ~/models/locals-nvfp4-uncens-fp2 \
        --data data/sft.jsonl --out runs/sft-run
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from ..models import inkling2_loop as ink
from .dataset import render_sft_batch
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
from .schema import dedupe_records, load_sft_jsonl, split_train_val

Example = tuple[list[int], list[int]]
_MAX_COMPILED_SHAPES = 8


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


def _resolve_resume_dir(out_dir: Path) -> Optional[Path]:
    for name in ("latest", "final"):
        cand = out_dir / name
        if (cand / "adapter_config.json").is_file() and (cand / "adapters.safetensors").is_file():
            return cand
    return None


def _read_best_metric(out_dir: Path, key: str, fallback: float, *, higher_is_better: bool = False) -> float:
    best = fallback
    best_cfg = out_dir / "best" / "adapter_config.json"
    if best_cfg.is_file():
        try:
            meta = json.loads(best_cfg.read_text(encoding="utf-8"))
            val = (meta.get("extra") or {}).get(key)
            if val is not None:
                f = float(val)
                if math.isfinite(f):
                    if not math.isfinite(best):
                        best = f
                    else:
                        best = max(best, f) if higher_is_better else min(best, f)
        except Exception:
            pass
    return best


def _resolve_lora_config(
    args: argparse.Namespace,
    base_cfg: Optional[LoraConfig],
    context: str,
) -> LoraConfig:
    """Resolve CLI LoRA args, inheriting omitted geometry fields from base_cfg when present."""
    defaults = LoraConfig()
    if base_cfg is not None:
        rank = args.rank if args.rank is not None else base_cfg.rank
        alpha = args.alpha if args.alpha is not None else base_cfg.alpha
        layers = args.layers if args.layers is not None else base_cfg.layers
        targets = (
            tuple(p.strip() for p in args.targets.split(",") if p.strip())
            if args.targets is not None
            else base_cfg.targets
        )
        expert_rank = args.expert_rank if args.expert_rank is not None else base_cfg.expert_rank
        expert_alpha = args.expert_alpha if args.expert_alpha is not None else base_cfg.expert_alpha
        cfg = LoraConfig(
            rank=rank,
            alpha=alpha,
            dropout=args.dropout,
            layers=layers,
            targets=targets,
            expert_rank=expert_rank,
            expert_alpha=expert_alpha,
            grad_checkpoint=not args.no_grad_checkpoint,
            vocab_chunk_tokens=args.vocab_chunk,
        )
        verify_lora_config_match(base_cfg, cfg, context)
        return cfg

    targets = (
        tuple(p.strip() for p in args.targets.split(",") if p.strip())
        if args.targets is not None
        else defaults.targets
    )
    return LoraConfig(
        rank=args.rank if args.rank is not None else defaults.rank,
        alpha=args.alpha if args.alpha is not None else defaults.alpha,
        dropout=args.dropout,
        layers=args.layers if args.layers is not None else defaults.layers,
        targets=targets,
        expert_rank=args.expert_rank if args.expert_rank is not None else defaults.expert_rank,
        expert_alpha=args.expert_alpha if args.expert_alpha is not None else defaults.expert_alpha,
        grad_checkpoint=not args.no_grad_checkpoint,
        vocab_chunk_tokens=args.vocab_chunk,
    )


def eval_sft(
    model: ink.Model,
    examples: Sequence[Example],
    *,
    grad_checkpoint: bool = False,
    vocab_chunk: int = 512,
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
            inp, msk, act_idx, act_mask, n_active = pad_sequence_batch([(ids, mask)])
            if n_active <= 0:
                continue
            logp_sum, _ = chunked_sequence_logprobs(
                model,
                inp,
                msk,
                grad_checkpoint=grad_checkpoint,
                chunk_tokens=vocab_chunk,
                active_idx=act_idx,
                active_mask=act_mask,
            )
            mx.eval(logp_sum)
            val = float(logp_sum)
            if not math.isfinite(val):
                return {"val_nll": math.nan, "val_ppl": math.nan, "val_tokens": float(total_tok)}
            total_logp += val
            total_tok += n_active
    finally:
        if was_training:
            model.train()
    if total_tok <= 0:
        return {"val_nll": math.nan, "val_ppl": math.nan, "val_tokens": 0.0}
    nll = -total_logp / float(total_tok)
    ppl = math.exp(min(nll, 50.0))
    return {"val_nll": nll, "val_ppl": ppl, "val_tokens": float(total_tok)}


def _group_micro_batches(batch: Sequence[Example], max_batch_tokens: int) -> list[list[Example]]:
    """Group examples into B>=1 micro-batches bounded by max_batch_tokens (0 disables batching)."""
    if max_batch_tokens <= 0 or len(batch) <= 1:
        return [[ex] for ex in batch]
    ordered = sorted(batch, key=lambda ex: len(ex[0]))
    groups: list[list[Example]] = []
    cur: list[Example] = []
    cur_max = 0
    for ex in ordered:
        n = len(ex[0])
        new_max = max(cur_max, n)
        if cur and new_max * (len(cur) + 1) > max_batch_tokens:
            groups.append(cur)
            cur = [ex]
            cur_max = n
        else:
            cur.append(ex)
            cur_max = new_max
    if cur:
        groups.append(cur)
    return groups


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
    vocab_chunk: int = 512,
    checkpoint_every: str | int = "auto",
    compile_step: bool = True,
    max_batch_tokens: int = 0,
    start_step: int = 0,
    best_val_nll: float = math.inf,
    resume_dir: Optional[str | Path] = None,
    run_fingerprint: Optional[dict[str, Any]] = None,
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

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay, bias_correction=True)
    if resume_dir is not None:
        rdir = Path(resume_dir)
        rmeta, _ = _read_adapter_meta(rdir)
        opt_sha = (rmeta.get("extra") or {}).get("optimizer_sha256")
        if not load_optimizer_state(rdir, optimizer, model, expected_sha256=opt_sha):
            print(
                f"sft: warning: {rdir / 'optimizer.safetensors'} not found; resuming with fresh optimizer moments",
                file=sys.stderr,
            )

    # Bounded LRU cache of compiled value_and_grad graphs keyed on (B, L_bucket, A_bucket, ckpt_every).
    compiled_cache: collections.OrderedDict[tuple[int, int, int, int], Any] = collections.OrderedDict()
    raw_vg_cache: dict[int, Any] = {}

    def get_vg(batch_size: int, len_b: int, act_b: int, ckpt_every: int):
        if ckpt_every not in raw_vg_cache:
            def nll_sum_fn(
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
                return -logp_sum

            raw_vg_cache[ckpt_every] = nn.value_and_grad(model, nll_sum_fn)

        if not compile_step or cfg.dropout > 0.0:
            vg = raw_vg_cache[ckpt_every]
            return lambda inp, msk, ai, am: vg(model, inp, msk, ai, am)

        key = (batch_size, len_b, act_b, ckpt_every)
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
    skipped_steps = 0
    last_train_loss = math.nan
    last_eval: dict[str, float] = {}
    last_eval_step = -1
    init_val_nll: float = math.nan
    t_start = time.time()

    def save_ckpt(tag: str, extra: dict[str, Any], *, save_opt: bool = False) -> None:
        payload: dict[str, Any] = {"grad_accum": int(grad_accum), **extra}
        if run_fingerprint is not None:
            payload["run_fingerprint"] = run_fingerprint
        save_adapter(out / tag, model, cfg, extra_meta=payload, optimizer=(optimizer if save_opt else None))

    # Measure step-0 validation baseline so verify_run.py can confirm training improved over base.
    if start_step == 0 and val_examples:
        init_ev = eval_sft(model, val_examples, grad_checkpoint=False, vocab_chunk=vocab_chunk)
        mx.clear_cache()
        if math.isfinite(init_ev["val_nll"]):
            init_val_nll = float(init_ev["val_nll"])
        append_jsonl(metrics_path, {"step": 0, "event": "init_eval", **init_ev})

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

        valid_batch = [(ids, mask) for ids, mask in batch if len(ids) >= 2 and int(sum(mask[1:])) > 0]
        micro_groups = _group_micro_batches(valid_batch, max_batch_tokens)

        for micro in micro_groups:
            raw_max_len = max(len(ids) for ids, _ in micro)
            raw_active = sum(int(sum(mask[1:])) for _, mask in micro)
            use_buckets = compile_step and cfg.dropout == 0.0
            len_b = pick_bucket(raw_max_len, LEN_BUCKETS) if use_buckets else raw_max_len
            act_b = pick_bucket(raw_active, ACT_BUCKETS) if use_buckets else max(1, raw_active)
            ckpt_every = resolve_checkpoint_every(checkpoint_every, len(micro) * len_b, default_on=cfg.grad_checkpoint)

            inp, msk, act_idx, act_msk, n_tok = pad_sequence_batch(micro, len_bucket=len_b, act_bucket=act_b)
            if n_tok <= 0:
                continue
            step_fn = get_vg(len(micro), len_b, act_b, ckpt_every)
            loss_mx, grads = step_fn(inp, msk, act_idx, act_msk)
            grads_fp32 = cast_tree_fp32(grads)
            if acc_grads is None:
                acc_grads = grads_fp32
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads_fp32)
            # Single sync per micro-step: materializes both scalar loss and updated accumulator.
            mx.eval(loss_mx, acc_grads)
            loss_val = float(loss_mx)
            del grads, grads_fp32
            if not math.isfinite(loss_val):
                bad_micro = True
                break
            step_nll_sum += loss_val
            step_tok_count += n_tok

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
            mx.clear_cache()
            last_eval = ev
            last_eval_step = step
            row.update(ev)
            val_nll = ev["val_nll"]
            if math.isfinite(val_nll) and val_nll < best_val_nll:
                best_val_nll = val_nll
                save_ckpt("best", {"step": step, "best_val_nll": best_val_nll, "val_nll": val_nll})

        append_jsonl(metrics_path, row)

        if save_every > 0 and step % save_every == 0:
            extra = {"step": step, "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None}
            save_ckpt(f"step-{step}", extra, save_opt=True)
            save_ckpt("latest", extra, save_opt=True)

    if val_examples and last_eval_step != step:
        ev = eval_sft(model, val_examples, grad_checkpoint=False, vocab_chunk=vocab_chunk)
        mx.clear_cache()
        last_eval = ev
        last_eval_step = step
        val_nll = ev["val_nll"]
        if math.isfinite(val_nll) and val_nll < best_val_nll:
            best_val_nll = val_nll
            save_ckpt("best", {"step": step, "best_val_nll": best_val_nll, "val_nll": val_nll})
        append_jsonl(metrics_path, {"step": step, "event": "final_eval", **ev})

    final_extra = {
        "step": step,
        "skipped_steps": skipped_steps,
        "train_nll": last_train_loss if math.isfinite(last_train_loss) else None,
        "init_val_nll": init_val_nll if math.isfinite(init_val_nll) else None,
        "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None,
    }
    save_ckpt("final", final_extra, save_opt=True)
    save_ckpt("latest", final_extra, save_opt=True)
    if not (out / "best" / "adapter_config.json").is_file():
        save_ckpt("best", final_extra)
    mx.clear_cache()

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
    ap.add_argument("--rank", type=int, default=None, help="LoRA rank (default: 16, or inherited on --resume).")
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: 32.0, or inherited on --resume).")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--layers", default=None, help="Layer spec (default: all, or inherited on --resume).")
    ap.add_argument("--targets", default=None, help="Comma-separated targets from attn,message_gate,router,experts.")
    ap.add_argument("--expert-rank", type=int, default=None, help="Expert LoRA rank (default: 8).")
    ap.add_argument("--expert-alpha", type=float, default=None, help="Expert LoRA alpha (default: 16.0).")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-batch-tokens", type=int, default=0, help="Pack short micro-batches up to N padded tokens (0 disables).")
    ap.add_argument("--lr", type=float, default=2e-5)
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
            f"sft: dropped overlong/empty: train={train_dropped}, val={val_dropped}",
            file=sys.stderr,
        )

    start_step = 0
    best_val_nll = math.inf
    resume_dir: Optional[Path] = None
    saved_cfg: Optional[LoraConfig] = None
    resume_meta: Optional[dict[str, Any]] = None
    if args.resume:
        resume_dir = _resolve_resume_dir(out_dir)
        if resume_dir is None:
            print(f"sft: warning: --resume requested but no checkpoint found in {out_dir}; starting from step 0", file=sys.stderr)
        else:
            resume_meta, _ = _read_adapter_meta(resume_dir)
            saved_cfg = lora_config_from_meta(resume_meta, resume_dir)

    lora_cfg = _resolve_lora_config(args, saved_cfg, f"resume from {resume_dir}" if resume_dir else "sft")
    apply_lora(model, lora_cfg)

    run_fp: dict[str, Any] = {
        "data_sha256": sha256_file(Path(args.data).expanduser()),
        "val_data_sha256": sha256_file(Path(args.val_data).expanduser()) if args.val_data else None,
        "val_ratio": None if args.val_data else float(args.val_ratio),
        "max_seq_len": int(args.max_seq_len),
        "seed": int(args.seed),
    }

    if resume_dir is not None and resume_meta is not None:
        extra = resume_meta.get("extra") or {}
        saved_ga = extra.get("grad_accum")
        if saved_ga is not None and int(saved_ga) != int(args.grad_accum):
            raise ValueError(
                f"resume from {resume_dir}: grad_accum mismatch (saved={saved_ga} vs requested={args.grad_accum})"
            )
        saved_fp = extra.get("run_fingerprint")
        if isinstance(saved_fp, dict) and saved_fp != run_fp:
            raise ValueError(
                f"resume from {resume_dir}: run_fingerprint mismatch "
                f"(saved={saved_fp} vs requested={run_fp}); use a new --out directory"
            )
        load_adapter(resume_dir, model)
        start_step = int(extra.get("step") or 0)
        if extra.get("best_val_nll") is not None:
            best_val_nll = float(extra["best_val_nll"])
        best_val_nll = _read_best_metric(out_dir, "best_val_nll", best_val_nll, higher_is_better=False)
        print(f"sft: resumed from {resume_dir} at step {start_step}", file=sys.stderr)

    ckpt_spec: str | int = 0 if args.no_grad_checkpoint else args.checkpoint_every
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
        checkpoint_every=ckpt_spec,
        compile_step=not args.no_compile,
        max_batch_tokens=args.max_batch_tokens,
        start_step=start_step,
        best_val_nll=best_val_nll,
        resume_dir=resume_dir,
        run_fingerprint=run_fp,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
