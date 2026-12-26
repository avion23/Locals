"""Strict JSONL schemas, validation, deduplication, and zero-leakage splitting for Inkling tuning."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, TypeVar, Union

EFFORT_MAP: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})
MAX_RECORD_CHARS: int = 256_000


class SchemaError(ValueError):
    """Raised when an input JSONL line violates the tuning data contract."""

    def __init__(self, path: str, line_no: int, reason: str) -> None:
        self.path = str(path)
        self.line_no = line_no
        self.reason = reason
        super().__init__(f"{self.path}:{line_no}: {reason}")


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    reasoning_content: Optional[str] = None


@dataclass(frozen=True)
class SftRecord:
    id: str
    messages: tuple[ChatMessage, ...]
    reasoning_effort: float = 0.9
    category: Optional[str] = None


@dataclass(frozen=True)
class DpoRecord:
    id: str
    prompt_messages: tuple[ChatMessage, ...]
    chosen_content: str
    rejected_content: str
    chosen_reasoning: Optional[str] = None
    rejected_reasoning: Optional[str] = None
    reasoning_effort: float = 0.9
    category: Optional[str] = None


@dataclass(frozen=True)
class ContrastPair:
    id: str
    benign: str
    target: str


RecordT = TypeVar("RecordT", SftRecord, DpoRecord, ContrastPair)
AnyRecord = Union[SftRecord, DpoRecord, ContrastPair]


def _err(path: Path, line_no: int, reason: str) -> SchemaError:
    return SchemaError(str(path), line_no, reason)


def _require_nonempty_str(obj: dict[str, Any], key: str, path: Path, line_no: int) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise _err(path, line_no, f"field {key!r} must be a non-empty string")
    return val


def _optional_str(obj: dict[str, Any], key: str, path: Path, line_no: int) -> Optional[str]:
    val = obj.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise _err(path, line_no, f"field {key!r} must be a string or null")
    return val


def _optional_nonempty_str(obj: dict[str, Any], key: str, path: Path, line_no: int) -> Optional[str]:
    val = _optional_str(obj, key, path, line_no)
    if val is not None and not val.strip():
        raise _err(path, line_no, f"field {key!r} must be a non-empty string or null")
    return val


def _check_no_think_tags(val: Optional[str], field_name: str, path: Path, line_no: int) -> None:
    if val is not None and ("<think>" in val or "</think>" in val):
        raise _err(
            path,
            line_no,
            f"field {field_name!r} must not contain literal <think> or </think> tags (Inkling uses <|content_thinking|>)",
        )


def _parse_effort(raw: Any, path: Path, line_no: int) -> float:
    if raw is None:
        return 0.9
    if isinstance(raw, bool):
        raise _err(path, line_no, "field 'reasoning_effort' must not be a boolean")
    if isinstance(raw, str):
        key = raw.strip()
        if key not in EFFORT_MAP:
            raise _err(path, line_no, f"unknown reasoning_effort string: {raw!r}")
        return EFFORT_MAP[key]
    if isinstance(raw, (int, float)):
        num = float(raw)
        if not math.isfinite(num) or num < 0.0 or num > 0.99:
            raise _err(path, line_no, f"reasoning_effort must be finite in [0.0, 0.99], got {raw!r}")
        return num
    raise _err(path, line_no, f"invalid reasoning_effort type: {type(raw).__name__}")


def _parse_messages(
    raw: Any,
    field_name: str,
    path: Path,
    line_no: int,
    *,
    require_assistant_content: bool = True,
) -> tuple[ChatMessage, ...]:
    if not isinstance(raw, list) or not raw:
        raise _err(path, line_no, f"field {field_name!r} must be a non-empty list")
    out: list[ChatMessage] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise _err(path, line_no, f"{field_name}[{idx}] must be an object")
        role = item.get("role")
        if not isinstance(role, str) or role not in VALID_ROLES:
            raise _err(path, line_no, f"{field_name}[{idx}].role {role!r} not in {sorted(VALID_ROLES)}")
        content = item.get("content")
        if not isinstance(content, str):
            raise _err(path, line_no, f"{field_name}[{idx}].content must be a string")
        reasoning = item.get("reasoning_content")
        if role != "assistant":
            if reasoning is not None:
                raise _err(path, line_no, f"{field_name}[{idx}] ({role}) must not include reasoning_content")
        else:
            if reasoning is not None and not isinstance(reasoning, str):
                raise _err(path, line_no, f"{field_name}[{idx}].reasoning_content must be a string or null")
            if require_assistant_content and not content.strip() and not (reasoning and reasoning.strip()):
                raise _err(
                    path,
                    line_no,
                    f"{field_name}[{idx}] (assistant) must have non-empty content or reasoning_content",
                )
        _check_no_think_tags(content, f"{field_name}[{idx}].content", path, line_no)
        _check_no_think_tags(reasoning, f"{field_name}[{idx}].reasoning_content", path, line_no)
        out.append(ChatMessage(role=role, content=content, reasoning_content=reasoning))
    return tuple(out)


def _iter_jsonl_objects(path: str | Path):
    p = Path(path)
    if not p.is_file():
        raise _err(p, 0, f"file not found: {p}")
    seen_ids: set[str] = set()
    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        raise _err(p, 0, f"unable to read file: {exc}") from exc
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _err(p, 0, f"file is not valid UTF-8: {exc}") from exc
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if len(line) > MAX_RECORD_CHARS:
            raise _err(p, line_no, f"line length {len(line)} exceeds MAX_RECORD_CHARS={MAX_RECORD_CHARS}")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise _err(p, line_no, f"invalid JSON: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise _err(p, line_no, "JSON line must be an object")
        rec_id = _require_nonempty_str(obj, "id", p, line_no).strip()
        if rec_id in seen_ids:
            raise _err(p, line_no, f"duplicate record id: {rec_id!r}")
        seen_ids.add(rec_id)
        yield p, line_no, rec_id, obj


def load_sft_jsonl(path: str | Path) -> list[SftRecord]:
    records: list[SftRecord] = []
    for p, line_no, rec_id, obj in _iter_jsonl_objects(path):
        messages = _parse_messages(obj.get("messages"), "messages", p, line_no)
        if len(messages) < 2:
            raise _err(p, line_no, "SftRecord requires at least 2 messages")
        if messages[-1].role != "assistant":
            raise _err(p, line_no, "SftRecord messages must end with role 'assistant'")
        effort = _parse_effort(obj.get("reasoning_effort"), p, line_no)
        category = _optional_nonempty_str(obj, "category", p, line_no)
        records.append(SftRecord(id=rec_id, messages=messages, reasoning_effort=effort, category=category))
    return records


def load_dpo_jsonl(path: str | Path) -> list[DpoRecord]:
    records: list[DpoRecord] = []
    for p, line_no, rec_id, obj in _iter_jsonl_objects(path):
        prompt_messages = _parse_messages(obj.get("prompt_messages"), "prompt_messages", p, line_no)
        chosen_content = _require_nonempty_str(obj, "chosen_content", p, line_no)
        rejected_content = _require_nonempty_str(obj, "rejected_content", p, line_no)
        if chosen_content.strip() == rejected_content.strip():
            raise _err(p, line_no, "chosen_content and rejected_content must differ")
        chosen_reasoning = _optional_str(obj, "chosen_reasoning", p, line_no)
        rejected_reasoning = _optional_str(obj, "rejected_reasoning", p, line_no)
        _check_no_think_tags(chosen_content, "chosen_content", p, line_no)
        _check_no_think_tags(rejected_content, "rejected_content", p, line_no)
        _check_no_think_tags(chosen_reasoning, "chosen_reasoning", p, line_no)
        _check_no_think_tags(rejected_reasoning, "rejected_reasoning", p, line_no)
        effort = _parse_effort(obj.get("reasoning_effort"), p, line_no)
        category = _optional_nonempty_str(obj, "category", p, line_no)
        records.append(
            DpoRecord(
                id=rec_id,
                prompt_messages=prompt_messages,
                chosen_content=chosen_content,
                rejected_content=rejected_content,
                chosen_reasoning=chosen_reasoning,
                rejected_reasoning=rejected_reasoning,
                reasoning_effort=effort,
                category=category,
            )
        )
    return records


def load_contrast_jsonl(path: str | Path) -> list[ContrastPair]:
    records: list[ContrastPair] = []
    for p, line_no, rec_id, obj in _iter_jsonl_objects(path):
        benign = _require_nonempty_str(obj, "benign", p, line_no)
        target = _require_nonempty_str(obj, "target", p, line_no)
        records.append(ContrastPair(id=rec_id, benign=benign, target=target))
    return records


def _canonical_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    return [
        {"role": m.role, "content": m.content, "reasoning_content": m.reasoning_content}
        for m in messages
    ]


def _normalize_text(text: str) -> str:
    return " ".join(text.split()).lower()


def _normalized_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    return [
        {
            "role": m.role,
            "content": _normalize_text(m.content),
            "reasoning_content": (
                None if m.reasoning_content is None else _normalize_text(m.reasoning_content)
            ),
        }
        for m in messages
    ]


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def prompt_key(messages: Sequence[ChatMessage]) -> str:
    """SHA-256 hash of normalized prompt messages for zero-leakage train/val grouping."""
    return _sha256_json(_normalized_messages(messages))


def record_content_key(rec: AnyRecord) -> str:
    """SHA-256 hash of canonical prompt+target content for deduplication."""
    if isinstance(rec, SftRecord):
        return _sha256_json({"kind": "sft", "messages": _canonical_messages(rec.messages)})
    if isinstance(rec, DpoRecord):
        return _sha256_json(
            {
                "kind": "dpo",
                "prompt": _canonical_messages(rec.prompt_messages),
                "chosen_content": rec.chosen_content,
                "chosen_reasoning": rec.chosen_reasoning,
                "rejected_content": rec.rejected_content,
                "rejected_reasoning": rec.rejected_reasoning,
            }
        )
    if isinstance(rec, ContrastPair):
        return _sha256_json({"kind": "contrast", "benign": rec.benign, "target": rec.target})
    raise TypeError(f"unsupported record type: {type(rec).__name__}")


def dedupe_records(records: Sequence[RecordT]) -> list[RecordT]:
    """Return records in original order with duplicate prompt+target payloads removed."""
    seen: set[str] = set()
    kept: list[RecordT] = []
    for rec in records:
        key = record_content_key(rec)
        if key in seen:
            continue
        seen.add(key)
        kept.append(rec)
    return kept


def _record_group_key(rec: AnyRecord) -> str:
    if isinstance(rec, SftRecord):
        return prompt_key(rec.messages[:-1])
    if isinstance(rec, DpoRecord):
        return prompt_key(rec.prompt_messages)
    if isinstance(rec, ContrastPair):
        return prompt_key((ChatMessage(role="user", content=rec.benign),))
    raise TypeError(f"unsupported record type: {type(rec).__name__}")


def split_train_val(
    records: Sequence[RecordT],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[RecordT], list[RecordT]]:
    """Split records by prompt_key so no prompt appears in both train and val."""
    if not math.isfinite(val_ratio) or val_ratio < 0.0 or val_ratio >= 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio!r}")
    if not records or val_ratio == 0.0:
        return list(records), []

    groups: dict[str, list[RecordT]] = defaultdict(list)
    for rec in records:
        groups[_record_group_key(rec)].append(rec)

    keys = sorted(groups)
    if len(keys) <= 1:
        return list(records), []

    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, min(len(keys) - 1, round(len(keys) * val_ratio)))
    val_keys = set(keys[:n_val])

    train: list[RecordT] = []
    val: list[RecordT] = []
    for rec in records:
        target = val if _record_group_key(rec) in val_keys else train
        target.append(rec)
    return train, val
