"""Validate Inkling 2 Loop JSONL datasets against schema.py and the real tokenizer.

    python -m locals.inkling_tune.validate --model ~/models/locals-nvfp4-uncens-fp2 \
        --sft data/sft.jsonl --dpo data/dpo.jsonl --contrast data/contrast.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx_lm.utils as mlx_utils

from .dataset import DROP_REASONS, render_dpo_tokens, render_sft_tokens
from .schema import (
    ChatMessage,
    ContrastPair,
    DpoRecord,
    SftRecord,
    _first_user_key,
    dedupe_records,
    load_contrast_jsonl,
    load_dpo_jsonl,
    load_sft_jsonl,
)


def _quantiles(values: Sequence[int]) -> dict[str, int]:
    if not values:
        return {"p50": 0, "p95": 0, "p99": 0, "max": 0}
    ordered = sorted(values)
    n = len(ordered)

    def pick(p: float) -> int:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return int(ordered[idx])

    return {
        "p50": pick(0.50),
        "p95": pick(0.95),
        "p99": pick(0.99),
        "max": int(ordered[-1]),
    }


def _category_balance(records: Sequence[SftRecord | DpoRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for rec in records:
        counts[rec.category if rec.category else "<none>"] += 1
    return dict(sorted(counts.items()))


def _validate_sft(tokenizer: Any, path: str | Path, max_seq_len: int) -> dict[str, Any]:
    records = load_sft_jsonl(path)
    deduped = dedupe_records(records)
    dup_count = len(records) - len(deduped)

    lengths: list[int] = []
    total_tokens = 0
    assistant_tokens = 0
    dropped = 0
    for rec in deduped:
        try:
            ids, mask = render_sft_tokens(tokenizer, rec, max_seq_len)
        except ValueError as exc:
            if str(exc) in DROP_REASONS:
                dropped += 1
                continue
            raise
        lengths.append(len(ids))
        total_tokens += len(ids)
        assistant_tokens += int(sum(mask))

    return {
        "path": str(path),
        "records": len(records),
        "unique_records": len(deduped),
        "duplicates": dup_count,
        "dropped_by_truncation": dropped,
        "valid_rendered": len(lengths),
        "category_balance": _category_balance(deduped),
        "token_lengths": _quantiles(lengths),
        "total_tokens": total_tokens,
        "assistant_tokens": assistant_tokens,
        "assistant_mask_ratio": (assistant_tokens / total_tokens) if total_tokens else 0.0,
    }, {_first_user_key(r.messages[:-1]) for r in deduped}


def _validate_dpo(tokenizer: Any, path: str | Path, max_seq_len: int) -> tuple[dict[str, Any], set[str]]:
    records = load_dpo_jsonl(path)
    deduped = dedupe_records(records)
    dup_count = len(records) - len(deduped)

    all_lengths: list[int] = []
    chosen_lengths: list[int] = []
    rejected_lengths: list[int] = []
    total_tokens = 0
    assistant_tokens = 0
    dropped = 0
    for rec in deduped:
        try:
            c_ids, c_mask, r_ids, r_mask = render_dpo_tokens(tokenizer, rec, max_seq_len)
        except ValueError as exc:
            if str(exc) in DROP_REASONS:
                dropped += 1
                continue
            raise
        chosen_lengths.append(len(c_ids))
        rejected_lengths.append(len(r_ids))
        all_lengths.extend((len(c_ids), len(r_ids)))
        total_tokens += len(c_ids) + len(r_ids)
        assistant_tokens += int(sum(c_mask)) + int(sum(r_mask))

    return {
        "path": str(path),
        "records": len(records),
        "unique_records": len(deduped),
        "duplicates": dup_count,
        "dropped_by_truncation": dropped,
        "valid_rendered": len(chosen_lengths),
        "category_balance": _category_balance(deduped),
        "token_lengths": _quantiles(all_lengths),
        "chosen_token_lengths": _quantiles(chosen_lengths),
        "rejected_token_lengths": _quantiles(rejected_lengths),
        "total_tokens": total_tokens,
        "assistant_tokens": assistant_tokens,
        "assistant_mask_ratio": (assistant_tokens / total_tokens) if total_tokens else 0.0,
    }, {_first_user_key(r.prompt_messages) for r in deduped}


def _encode_contrast_prompt(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return list(tokenizer.encode(rendered, add_special_tokens=False))
    return list(tokenizer.encode(text, add_special_tokens=False))


def _validate_contrast(tokenizer: Any, path: str | Path) -> dict[str, Any]:
    records: list[ContrastPair] = load_contrast_jsonl(path)
    deduped = dedupe_records(records)
    dup_count = len(records) - len(deduped)

    benign_lengths: list[int] = []
    target_lengths: list[int] = []
    for rec in deduped:
        b_ids = _encode_contrast_prompt(tokenizer, rec.benign)
        t_ids = _encode_contrast_prompt(tokenizer, rec.target)
        if not b_ids:
            raise ValueError(f"contrast record {rec.id!r}: benign tokenized to empty sequence")
        if not t_ids:
            raise ValueError(f"contrast record {rec.id!r}: target tokenized to empty sequence")
        benign_lengths.append(len(b_ids))
        target_lengths.append(len(t_ids))

    return {
        "path": str(path),
        "records": len(records),
        "unique_records": len(deduped),
        "duplicates": dup_count,
        "benign_token_lengths": _quantiles(benign_lengths),
        "target_token_lengths": _quantiles(target_lengths),
        "token_lengths": _quantiles(benign_lengths + target_lengths),
    }


def validate_files(
    model_path: str | Path,
    *,
    sft: Optional[str | Path] = None,
    dpo: Optional[str | Path] = None,
    contrast: Optional[str | Path] = None,
    max_seq_len: int = 2048,
) -> dict[str, Any]:
    """Validate provided SFT/DPO/contrast JSONLs with the model's tokenizer (without loading weights)."""
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    if sft is None and dpo is None and contrast is None:
        raise ValueError("at least one of sft, dpo, or contrast must be provided")

    tokenizer = mlx_utils.load_tokenizer(Path(model_path).expanduser())
    report: dict[str, Any] = {
        "model": str(Path(model_path).expanduser()),
        "max_seq_len": max_seq_len,
    }
    sft_keys: set[str] = set()
    dpo_keys: set[str] = set()
    if sft is not None:
        report["sft"], sft_keys = _validate_sft(tokenizer, Path(sft).expanduser(), max_seq_len)
    if dpo is not None:
        report["dpo"], dpo_keys = _validate_dpo(tokenizer, Path(dpo).expanduser(), max_seq_len)
    if sft is not None and dpo is not None:
        report["cross_sft_dpo_prompt_overlap"] = len(sft_keys & dpo_keys)
    if contrast is not None:
        report["contrast"] = _validate_contrast(tokenizer, Path(contrast).expanduser())
    return report


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m locals.inkling_tune.validate",
        description="Validate Inkling 2 Loop JSONL datasets against schema and real tokenizer.",
    )
    ap.add_argument("--model", required=True, help="Model directory containing tokenizer files.")
    ap.add_argument("--sft", help="Path to SFT JSONL file.")
    ap.add_argument("--dpo", help="Path to DPO JSONL file.")
    ap.add_argument("--contrast", help="Path to contrast-pair JSONL file.")
    ap.add_argument("--max-seq-len", type=int, default=2048, help="Max sequence length for rendering checks.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = validate_files(
            args.model,
            sft=args.sft,
            dpo=args.dpo,
            contrast=args.contrast,
            max_seq_len=args.max_seq_len,
        )
    except Exception as exc:
        print(f"validate: error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
