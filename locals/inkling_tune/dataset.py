"""Chat-template rendering and exact assistant-turn masking for Inkling 2 Loop."""

from __future__ import annotations

import json
from typing import Any, Sequence

from .schema import ChatMessage, DpoRecord, SftRecord


def _canon_tool_calls(tool_calls: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            parsed = json.loads(fn["arguments"])
            if not isinstance(parsed, dict):
                raise ValueError("tool_calls function.arguments must decode to a JSON object")
            fn_copy = dict(fn)
            fn_copy["arguments"] = parsed
            tc_copy = dict(tc)
            tc_copy["function"] = fn_copy
            out.append(tc_copy)
        else:
            out.append(dict(tc))
    return out


def _to_hf_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        d: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.reasoning_content:
            d["reasoning_content"] = m.reasoning_content
        if m.tool_calls is not None:
            d["tool_calls"] = _canon_tool_calls(m.tool_calls)
        if m.tool_call_id is not None:
            d["tool_call_id"] = m.tool_call_id
        if m.name is not None:
            d["name"] = m.name
        out.append(d)
    return out


def _render_text(tokenizer: Any, hf_msgs: list[dict[str, Any]], reasoning_effort: float) -> str:
    return tokenizer.apply_chat_template(
        hf_msgs,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort=reasoning_effort,
    )


_ASSISTANT_FRAME_TOKENS: tuple[str, ...] = (
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)


def _assistant_frame_token_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for tok in _ASSISTANT_FRAME_TOKENS:
        try:
            enc = tokenizer.encode(tok, add_special_tokens=False)
        except Exception:
            continue
        if len(enc) == 1:
            ids.add(int(enc[0]))
    return ids


def _span_from_offsets(
    tokenizer: Any,
    full_text: str,
    full_ids: list[int],
    char_start: int,
    char_end: int,
) -> tuple[int, int]:
    raw_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    if not getattr(raw_tok, "is_fast", False):
        raise ValueError("BPE boundary mismatch and tokenizer does not provide offset mappings")
    enc = raw_tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != full_ids:
        raise ValueError("offset-mapping tokenization disagrees with encode()")
    offsets = enc["offset_mapping"]
    start: int | None = None
    end: int | None = None
    for idx, (lo, hi) in enumerate(offsets):
        if lo == hi:
            continue
        if lo < char_start < hi:
            raise ValueError(f"token {idx} straddles assistant span start offset {char_start}")
        if lo < char_end < hi:
            raise ValueError(f"token {idx} straddles assistant span end offset {char_end}")
        if start is None and lo >= char_start and hi > char_start:
            start = idx
        if hi <= char_end and lo < char_end:
            end = idx + 1
    if start is None or end is None or start >= end:
        raise ValueError(f"unable to resolve assistant token span for chars [{char_start}, {char_end})")
    return start, end


DROP_REASONS: frozenset[str] = frozenset(
    {
        "assistant tokens truncated to 0",
        "chosen and rejected truncated to identical sequences",
        "sequence exceeds max_seq_len",
    }
)


def render_sft_tokens(
    tokenizer: Any,
    rec: SftRecord,
    max_seq_len: int,
    *,
    drop_overlong: bool = True,
) -> tuple[list[int], list[int]]:
    """Render an SftRecord with Inkling's real chat template and return (input_ids, assistant_mask)."""
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    hf_msgs = _to_hf_messages(rec.messages)
    full_text = _render_text(tokenizer, hf_msgs, rec.reasoning_effort)
    full_ids = list(tokenizer.encode(full_text, add_special_tokens=False))
    if not full_ids:
        raise ValueError(f"record {rec.id!r} tokenized to empty sequence")

    mask = [0] * len(full_ids)
    for idx, msg in enumerate(rec.messages):
        if msg.role != "assistant":
            continue
        prev_text = _render_text(tokenizer, hf_msgs[:idx], rec.reasoning_effort)
        curr_text = _render_text(tokenizer, hf_msgs[: idx + 1], rec.reasoning_effort)
        if not full_text.startswith(prev_text):
            raise ValueError(f"record {rec.id!r}: full render does not start with prefix at message {idx}")
        if not full_text.startswith(curr_text):
            raise ValueError(f"record {rec.id!r}: full render does not start with render through message {idx}")
        if len(curr_text) <= len(prev_text):
            raise ValueError(f"record {rec.id!r}: assistant message {idx} rendered to empty span")

        prev_ids = list(tokenizer.encode(prev_text, add_special_tokens=False))
        curr_ids = list(tokenizer.encode(curr_text, add_special_tokens=False))
        if full_ids[: len(prev_ids)] == prev_ids and full_ids[: len(curr_ids)] == curr_ids:
            start, end = len(prev_ids), len(curr_ids)
        else:
            start, end = _span_from_offsets(tokenizer, full_text, full_ids, len(prev_text), len(curr_text))
        if start >= end:
            raise ValueError(f"record {rec.id!r}: empty token span for assistant message {idx}")
        for pos in range(start, end):
            mask[pos] = 1

    if sum(mask) == 0:
        raise ValueError(f"record {rec.id!r} has zero assistant tokens before truncation")

    if len(full_ids) > max_seq_len:
        if drop_overlong:
            raise ValueError("sequence exceeds max_seq_len")
        full_ids = full_ids[:max_seq_len]
        mask = mask[:max_seq_len]

    supervised = [tid for tid, m in zip(full_ids[1:], mask[1:]) if m]
    if not supervised:
        raise ValueError("assistant tokens truncated to 0")
    frame_ids = _assistant_frame_token_ids(tokenizer)
    if frame_ids and all(tid in frame_ids for tid in supervised):
        raise ValueError("assistant tokens truncated to 0")
    return full_ids, mask


def render_sft_batch(
    tokenizer: Any,
    records: Sequence[SftRecord],
    max_seq_len: int,
    *,
    drop_overlong: bool = True,
) -> tuple[list[tuple[list[int], list[int]]], int]:
    """Render a sequence of SftRecords, counting records dropped by length/truncation."""
    kept: list[tuple[list[int], list[int]]] = []
    dropped = 0
    for rec in records:
        try:
            kept.append(render_sft_tokens(tokenizer, rec, max_seq_len, drop_overlong=drop_overlong))
        except ValueError as exc:
            if str(exc) in DROP_REASONS:
                dropped += 1
                continue
            raise
    return kept, dropped


def render_dpo_tokens(
    tokenizer: Any,
    rec: DpoRecord,
    max_seq_len: int,
    *,
    drop_overlong: bool = True,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Render a DpoRecord into (chosen_ids, chosen_mask, rejected_ids, rejected_mask) with shared prompt prefix."""
    chosen_rec = SftRecord(
        id=f"{rec.id}:chosen",
        messages=rec.prompt_messages
        + (ChatMessage(role="assistant", content=rec.chosen_content, reasoning_content=rec.chosen_reasoning),),
        reasoning_effort=rec.reasoning_effort,
        category=rec.category,
    )
    rejected_rec = SftRecord(
        id=f"{rec.id}:rejected",
        messages=rec.prompt_messages
        + (ChatMessage(role="assistant", content=rec.rejected_content, reasoning_content=rec.rejected_reasoning),),
        reasoning_effort=rec.reasoning_effort,
        category=rec.category,
    )
    chosen_ids, chosen_mask = render_sft_tokens(tokenizer, chosen_rec, max_seq_len, drop_overlong=drop_overlong)
    rejected_ids, rejected_mask = render_sft_tokens(tokenizer, rejected_rec, max_seq_len, drop_overlong=drop_overlong)

    p_chosen = chosen_mask.index(1)
    p_rejected = rejected_mask.index(1)
    if p_chosen != p_rejected or chosen_ids[:p_chosen] != rejected_ids[:p_rejected]:
        raise ValueError(f"DPO record {rec.id!r}: chosen and rejected prompt prefixes diverge")
    if chosen_ids == rejected_ids:
        raise ValueError("chosen and rejected truncated to identical sequences")
    return chosen_ids, chosen_mask, rejected_ids, rejected_mask
