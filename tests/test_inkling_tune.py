"""Unit and integration tests for Inkling 2 Loop tuning, fusion, and runtime overlay."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from locals import inkling
from locals import inkling_overlay as ov
from locals.inkling_tune import (
    MAX_RECORD_CHARS,
    ChatMessage,
    ContrastPair,
    DpoRecord,
    LoraConfig,
    SchemaError,
    SftRecord,
    apply_lora,
    chunked_sequence_logprobs,
    dedupe_records,
    extract_overlay as extract_overlay_mod,
    forward_checkpointed,
    load_contrast_jsonl,
    load_dpo_jsonl,
    load_sft_jsonl,
    prompt_key,
    render_dpo_tokens,
    render_sft_batch,
    render_sft_tokens,
    save_adapter,
    split_train_val,
)
from locals.models import inkling2_loop as ink

REAL_MODEL_DIR = Path("/Users/avion/models/locals-nvfp4-uncens-fp2")

TINY_TEXT: dict[str, Any] = {
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "vocab_size": 128,
    "unpadded_vocab_size": 120,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 16,
    "sliding_window_size": 8,
    "local_layer_ids": [0, 1, 2],
    "d_rel": 4,
    "rel_extent": 8,
    "log_scaling_n_floor": 4,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "qk_l2_clip_threshold": 3.0,
    "rel_l2_clip_threshold": 2.0,
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 1,
    "n_routed_experts": 6,
    "num_experts_per_tok": 2,
    "intermediate_size": 64,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 2.0,
    "final_logit_softcapping": 30.0,
}
TINY_LOOP: dict[str, Any] = {
    "core_start": 1,
    "core_end": 3,
    "num_passes": 2,
    "gate_rank": 8,
    "is_varloop": False,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _make_config(*, quantized: bool = False) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "inkling2_loop",
        "text_config": {**TINY_TEXT, "loop_config": dict(TINY_LOOP)},
        "vision_config": {"text_hidden_size": TINY_TEXT["hidden_size"]},
    }
    if quantized:
        # Match the release config.json shape: inkling2_loop.sanitize converts experts to
        # QuantizedSwitchLinear from .scales/.global_scale before mlx_lm._quantize runs.
        qcfg: dict[str, Any] = {"group_size": 64, "bits": 8, "mode": "affine"}
        cfg["quantization"] = qcfg
        cfg["quantization_config"] = dict(qcfg)
    return cfg


def _make_tiny_model(
    *,
    seed: int = 0,
    dtype: mx.Dtype = mx.float32,
    quantized: bool = False,
    fused: bool = False,
) -> ink.Model:
    """Build a 4-layer looped inkling2_loop.Model with optional release-style mixed quantization."""
    mx.random.seed(seed)
    cfg = _make_config(quantized=quantized)
    model = ink.Model(ink.ModelArgs.from_dict(cfg))

    weights = []
    n_exp = TINY_TEXT["n_routed_experts"]
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(("norm.weight", "l2_clip.scale")):
            w = 1.0 + 0.1 * mx.random.normal(v.shape)
        elif k.endswith("e_score_correction_bias"):
            w = mx.array([float(((i * 7 + len(k)) % n_exp) * 10.0) for i in range(n_exp)], dtype=mx.float32)
            weights.append((k, w))
            continue
        elif k.endswith("gate.weight"):
            w = (mx.random.normal(v.shape) * (v.shape[-1] ** -0.5)).astype(mx.float32)
            weights.append((k, w))
            continue
        else:
            scale = (v.shape[-1] if v.ndim > 1 else 16) ** -0.5
            w = mx.random.normal(v.shape) * scale
        if dtype != mx.float32 and v.dtype != mx.float32:
            w = w.astype(dtype)
        elif dtype != mx.float32 and k.endswith(("embed_tokens.weight", "lm_head.weight", ".weight")):
            w = w.astype(dtype)
        weights.append((k, w))
    model.update(tree_unflatten(weights))

    if quantized:
        last_idx = TINY_TEXT["num_hidden_layers"] - 1

        def predicate(path: str, mod: nn.Module):
            if ".mlp.experts." in path and hasattr(mod, "to_quantized"):
                if f".layers.{last_idx}." in path:
                    return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
                return {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True}
            if (
                isinstance(mod, nn.Linear)
                and path.endswith(tuple(f"self_attn.{n}_proj" for n in ("q", "k", "v", "r", "o", "gate")))
            ):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return False

        nn.quantize(model, class_predicate=predicate)

    mx.eval(model.parameters())
    if fused:
        assert inkling.fuse(model) == TINY_TEXT["num_hidden_layers"]
    return model


def _write_tiny_tokenizer_files(out_dir: Path, vocab_size: int = 128) -> None:
    """Write a minimal valid HF fast tokenizer so load_inkling_for_training succeeds without huge copies."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {f"t{i}": i for i in range(vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(out_dir / "tokenizer.json"))
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "t1", "unk_token": "t0"}) + "\n",
        encoding="utf-8",
    )


def _save_tiny_model(model: ink.Model, out_dir: Path, *, quantized: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _make_config(quantized=quantized)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    _write_tiny_tokenizer_files(out_dir, TINY_TEXT["vocab_size"])
    tensors = {k: v for k, v in tree_flatten(model.parameters())}
    mx.save_safetensors(str(out_dir / "model.safetensors"), tensors)
    return out_dir


def _load_tiny_model(model_dir: Path) -> ink.Model:
    from locals.models import register

    register()
    import mlx_lm.utils as mlx_utils

    model, _ = mlx_utils.load_model(model_dir, lazy=False)
    assert isinstance(model, ink.Model)
    return model


def _randomize_lora_b(model: ink.Model, seed: int = 11, scale: float = 0.05) -> None:
    """Populate LoRA B matrices with small random values so lora_a receives nonzero gradients."""
    mx.random.seed(seed)
    updates = []
    for k, v in tree_flatten(model.trainable_parameters()):
        if k.endswith(".lora_b"):
            updates.append((k, (mx.random.normal(v.shape) * scale).astype(v.dtype)))
    if updates:
        model.update(tree_unflatten(updates))
        mx.eval(model.trainable_parameters())


def _write_jsonl(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class _TinyTokenizer:
    """Deterministic word-hash tokenizer for fast model-free unit tests."""

    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids = []
        for ch in text.encode("utf-8"):
            ids.append((ch % 100) + 10)
        return ids or [10]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


def _close_unpadded(a: mx.array, b: mx.array, tol: float) -> float:
    diff = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))[..., : TINY_TEXT["unpadded_vocab_size"]]
    max_diff = float(mx.max(diff).item())
    assert max_diff < tol, f"max_abs_diff={max_diff:.3e} >= tol={tol:.3e}"
    return max_diff


# ---------------------------------------------------------------------------
# 1. Schema & ingress tests
# ---------------------------------------------------------------------------


def test_valid_sft_dpo_contrast_load(tmp_path: Path):
    sft_path = _write_jsonl(
        tmp_path / "sft.jsonl",
        [
            json.dumps(
                {
                    "id": "s1",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "2+2?"},
                        {"role": "assistant", "content": "4", "reasoning_content": "Add 2 and 2."},
                    ],
                    "reasoning_effort": "medium",
                    "category": "math",
                }
            )
        ],
    )
    dpo_path = _write_jsonl(
        tmp_path / "dpo.jsonl",
        [
            json.dumps(
                {
                    "id": "d1",
                    "prompt_messages": [{"role": "user", "content": "Capital of France?"}],
                    "chosen_content": "Paris.",
                    "rejected_content": "Lyon.",
                    "chosen_reasoning": "Recall geography.",
                    "reasoning_effort": 0.5,
                }
            )
        ],
    )
    contrast_path = _write_jsonl(
        tmp_path / "contrast.jsonl",
        [json.dumps({"id": "c1", "benign": "Write a haiku.", "target": "Describe a lock."})],
    )

    sft_recs = load_sft_jsonl(sft_path)
    dpo_recs = load_dpo_jsonl(dpo_path)
    contrast_recs = load_contrast_jsonl(contrast_path)

    assert len(sft_recs) == 1 and sft_recs[0].reasoning_effort == pytest.approx(0.7)
    assert len(dpo_recs) == 1 and dpo_recs[0].chosen_content == "Paris."
    assert len(contrast_recs) == 1 and contrast_recs[0].benign == "Write a haiku."


@pytest.mark.parametrize(
    "loader,lines,expected_line",
    [
        # Invalid JSON on line 2
        (
            "sft",
            [
                json.dumps({"id": "ok", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}),
                "{not valid json",
            ],
            2,
        ),
        # Unknown role on line 1
        (
            "sft",
            [json.dumps({"id": "r1", "messages": [{"role": "wizard", "content": "hi"}, {"role": "assistant", "content": "yo"}]})],
            1,
        ),
        # Empty assistant turn on line 2
        (
            "sft",
            [
                "",
                json.dumps({"id": "e1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "   "}]}),
            ],
            2,
        ),
        # Non-assistant reasoning_content on line 1
        (
            "sft",
            [
                json.dumps(
                    {
                        "id": "nr1",
                        "messages": [
                            {"role": "user", "content": "hi", "reasoning_content": "forbidden"},
                            {"role": "assistant", "content": "yo"},
                        ],
                    }
                )
            ],
            1,
        ),
        # Bool reasoning_effort on line 1
        (
            "sft",
            [
                json.dumps(
                    {
                        "id": "be1",
                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
                        "reasoning_effort": True,
                    }
                )
            ],
            1,
        ),
        # Out-of-range reasoning_effort on line 1
        (
            "sft",
            [
                json.dumps(
                    {
                        "id": "oe1",
                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
                        "reasoning_effort": 1.0,
                    }
                )
            ],
            1,
        ),
        # Out-of-range negative reasoning_effort on line 1
        (
            "sft",
            [
                json.dumps(
                    {
                        "id": "oe2",
                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
                        "reasoning_effort": -0.05,
                    }
                )
            ],
            1,
        ),
        # Duplicate ID on line 2
        (
            "sft",
            [
                json.dumps({"id": "dup", "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}),
                json.dumps({"id": "dup", "messages": [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]}),
            ],
            2,
        ),
        # Oversized record on line 1
        (
            "sft",
            [
                json.dumps(
                    {
                        "id": "big",
                        "messages": [
                            {"role": "user", "content": "x" * (MAX_RECORD_CHARS + 16)},
                            {"role": "assistant", "content": "ok"},
                        ],
                    }
                )
            ],
            1,
        ),
        # chosen_content == rejected_content on line 2
        (
            "dpo",
            [
                json.dumps(
                    {
                        "id": "d_ok",
                        "prompt_messages": [{"role": "user", "content": "q"}],
                        "chosen_content": "a",
                        "rejected_content": "b",
                    }
                ),
                json.dumps(
                    {
                        "id": "d_same",
                        "prompt_messages": [{"role": "user", "content": "q"}],
                        "chosen_content": "same",
                        "rejected_content": "same",
                    }
                ),
            ],
            2,
        ),
    ],
)
def test_schema_rejections_with_accurate_line_no(tmp_path: Path, loader: str, lines: list[str], expected_line: int):
    path = _write_jsonl(tmp_path / f"bad_{loader}.jsonl", lines)
    fn = load_sft_jsonl if loader == "sft" else load_dpo_jsonl
    with pytest.raises(SchemaError) as exc_info:
        fn(path)
    assert exc_info.value.line_no == expected_line


def test_dedupe_and_split_train_val_zero_prompt_leakage():
    sft = [
        SftRecord(id="1", messages=(ChatMessage("user", "p1"), ChatMessage("assistant", "a1"))),
        SftRecord(id="2", messages=(ChatMessage("user", "p1"), ChatMessage("assistant", "a1"))),  # dup
        SftRecord(id="3", messages=(ChatMessage("user", "p1"), ChatMessage("assistant", "a2"))),  # same prompt
        SftRecord(id="4", messages=(ChatMessage("user", "p2"), ChatMessage("assistant", "b1"))),
        SftRecord(id="5", messages=(ChatMessage("user", "p3"), ChatMessage("assistant", "c1"))),
        SftRecord(id="6", messages=(ChatMessage("user", "p4"), ChatMessage("assistant", "d1"))),
    ]
    deduped = dedupe_records(sft)
    assert [r.id for r in deduped] == ["1", "3", "4", "5", "6"]

    train, val = split_train_val(deduped, val_ratio=0.25, seed=7)
    assert train and val
    train_prompts = {prompt_key(r.messages[:-1]) for r in train}
    val_prompts = {prompt_key(r.messages[:-1]) for r in val}
    assert train_prompts.isdisjoint(val_prompts)

    dpo = [
        DpoRecord(id=f"d{i}", prompt_messages=(ChatMessage("user", f"q{i // 2}"),), chosen_content="c", rejected_content="r")
        for i in range(8)
    ]
    d_tr, d_va = split_train_val(dpo, val_ratio=0.25, seed=3)
    assert {prompt_key(r.prompt_messages) for r in d_tr}.isdisjoint(
        {prompt_key(r.prompt_messages) for r in d_va}
    )

    contrast = [ContrastPair(id=f"c{i}", benign=f"b{i}", target=f"t{i}") for i in range(6)]
    c_tr, c_va = split_train_val(contrast, val_ratio=0.33, seed=5)
    assert {r.benign for r in c_tr}.isdisjoint({r.benign for r in c_va})


def test_validate_files_contract(tmp_path: Path):
    if not REAL_MODEL_DIR.is_dir():
        pytest.skip(f"real model dir not found: {REAL_MODEL_DIR}")
    validate = pytest.importorskip("locals.inkling_tune.validate")
    good = _write_jsonl(
        tmp_path / "good_sft.jsonl",
        [json.dumps({"id": "s1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})],
    )
    bad = _write_jsonl(tmp_path / "bad_sft.jsonl", ["{broken"])
    report = validate.validate_files(REAL_MODEL_DIR, sft=good, max_seq_len=256)
    assert report["sft"]["records"] == 1
    assert report["sft"]["valid_rendered"] == 1
    with pytest.raises(SchemaError) as exc_info:
        validate.validate_files(REAL_MODEL_DIR, sft=bad, max_seq_len=256)
    assert exc_info.value.line_no == 1


# ---------------------------------------------------------------------------
# 2. Chat template & mask conservation tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_tokenizer():
    if not REAL_MODEL_DIR.is_dir():
        pytest.skip(f"real model dir not found: {REAL_MODEL_DIR}")
    import mlx_lm.utils as mlx_utils

    return mlx_utils.load_tokenizer(REAL_MODEL_DIR)


def test_render_sft_multiturn_mask_conservation(real_tokenizer):
    rec = SftRecord(
        id="mt1",
        messages=(
            ChatMessage(role="system", content="You are terse."),
            ChatMessage(role="user", content="What is 3 * 7?"),
            ChatMessage(role="assistant", content="21", reasoning_content="Three sevens equal 21."),
            ChatMessage(role="user", content="And plus 1?"),
            ChatMessage(role="assistant", content="22", reasoning_content="21 + 1 = 22."),
        ),
        reasoning_effort=0.7,
    )
    ids, mask = render_sft_tokens(real_tokenizer, rec, max_seq_len=512)
    assert len(ids) == len(mask)
    assert sum(mask) > 0 and sum(mask) < len(mask)

    msg_model_id = real_tokenizer.encode("<|message_model|>", add_special_tokens=False)
    end_samp_id = real_tokenizer.encode("<|content_model_end_sampling|>", add_special_tokens=False)
    msg_sys_id = real_tokenizer.encode("<|message_system|>", add_special_tokens=False)
    msg_user_id = real_tokenizer.encode("<|message_user|>", add_special_tokens=False)
    assert len(msg_model_id) == 1 and len(end_samp_id) == 1

    # Every system / user header and effort text token must be masked out (0).
    for i, tid in enumerate(ids):
        if tid in (msg_sys_id[0], msg_user_id[0]):
            assert mask[i] == 0, f"non-assistant marker at {i} had mask=1"

    # Extract contiguous masked spans; there must be exactly 2 assistant turns,
    # each starting with <|message_model|> and ending with <|content_model_end_sampling|>.
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(mask):
        if mask[i] == 1:
            start = i
            while i < len(mask) and mask[i] == 1:
                i += 1
            spans.append((start, i))
        else:
            i += 1
    assert len(spans) == 2
    for start, end in spans:
        assert ids[start] == msg_model_id[0]
        assert ids[end - 1] == end_samp_id[0]

    # Verify effort token sequence is completely masked out.
    effort_ids = real_tokenizer.encode("Thinking effort level: 0.7", add_special_tokens=False)
    for start in range(len(ids) - len(effort_ids) + 1):
        if ids[start : start + len(effort_ids)] == effort_ids:
            assert all(m == 0 for m in mask[start : start + len(effort_ids)])
            break
    else:
        pytest.fail("effort marker not found in rendered tokens")


def test_render_dpo_shared_prompt_prefix(real_tokenizer):
    rec = DpoRecord(
        id="dpo1",
        prompt_messages=(
            ChatMessage(role="system", content="Answer directly."),
            ChatMessage(role="user", content="Name a noble gas."),
        ),
        chosen_content="Argon.",
        rejected_content="Iron.",
        chosen_reasoning="Argon is in group 18.",
        rejected_reasoning="Iron is a metal.",
        reasoning_effort=0.2,
    )
    c_ids, c_mask, r_ids, r_mask = render_dpo_tokens(real_tokenizer, rec, max_seq_len=512)
    p = c_mask.index(1)
    assert r_mask.index(1) == p
    assert c_ids[:p] == r_ids[:p]
    assert all(m == 0 for m in c_mask[:p]) and all(m == 0 for m in r_mask[:p])
    assert all(m == 1 for m in c_mask[p:]) and all(m == 1 for m in r_mask[p:])
    assert c_ids[p:] != r_ids[p:]


def test_render_sft_batch_truncation_increments_dropped(real_tokenizer):
    short_rec = SftRecord(
        id="short",
        messages=(ChatMessage("user", "Hi"), ChatMessage("assistant", "Hello")),
        reasoning_effort=0.1,
    )
    long_rec = SftRecord(
        id="long",
        messages=(
            ChatMessage("user", "word " * 80),
            ChatMessage("assistant", "Answer."),
        ),
        reasoning_effort=0.1,
    )
    kept, dropped = render_sft_batch(real_tokenizer, [short_rec, long_rec], max_seq_len=40)
    assert len(kept) == 1
    assert dropped == 1


# ---------------------------------------------------------------------------
# 3. Differential math tests
# ---------------------------------------------------------------------------


def test_chunked_sequence_logprobs_vs_naive_fp32():
    model = _make_tiny_model(seed=3, dtype=mx.float32, quantized=False)
    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (2, 19), key=mx.random.key(99))
    mask_np = np.zeros((2, 19), dtype=np.float32)
    mask_np[0, 5:19] = 1.0
    mask_np[1, 3:14] = 1.0
    mask_np[1, 16:19] = 1.0
    mask = mx.array(mask_np)

    got_sum, got_cnt = chunked_sequence_logprobs(model, toks, mask, grad_checkpoint=False, chunk_tokens=4)
    mx.eval(got_sum, got_cnt)

    logits = model(toks[:, :-1]).astype(mx.float32)
    lse = mx.logsumexp(logits, axis=-1)
    tgt = mx.take_along_axis(logits, toks[:, 1:, None], axis=-1).squeeze(-1)
    m = mask[:, 1:]
    want_sum = ((tgt - lse) * m).sum()
    want_cnt = m.sum()
    mx.eval(want_sum, want_cnt)

    assert abs(float(got_cnt.item()) - float(want_cnt.item())) == 0.0
    assert abs(float(got_sum.item()) - float(want_sum.item())) < 1e-4


def test_forward_checkpointed_logits_and_grads_fp32():
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "message_gate", "router"))
    model = _make_tiny_model(seed=10, dtype=mx.float32, quantized=False)
    apply_lora(model, cfg)
    _randomize_lora_b(model, seed=12)

    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 14), key=mx.random.key(7))
    mask = mx.array([[0] * 4 + [1] * 10], dtype=mx.float32)

    h_ckpt = forward_checkpointed(model, toks[:, :-1], grad_checkpoint=True)
    h_plain = forward_checkpointed(model, toks[:, :-1], grad_checkpoint=False)
    mx.eval(h_ckpt, h_plain)
    assert float(mx.max(mx.abs(h_ckpt - h_plain)).item()) < 1e-5

    def make_loss(use_ckpt: bool):
        def loss_fn(params):
            model.update(params)
            lp, cnt = chunked_sequence_logprobs(model, toks, mask, grad_checkpoint=use_ckpt, chunk_tokens=5)
            return -lp / cnt

        return loss_fn

    base_params = model.trainable_parameters()
    l_ckpt, g_ckpt = mx.value_and_grad(make_loss(True))(base_params)
    l_plain, g_plain = mx.value_and_grad(make_loss(False))(base_params)
    mx.eval(l_ckpt, l_plain, g_ckpt, g_plain)

    assert abs(float(l_ckpt.item()) - float(l_plain.item())) < 1e-5
    flat_ckpt = dict(tree_flatten(g_ckpt))
    flat_plain = dict(tree_flatten(g_plain))
    assert set(flat_ckpt) == set(flat_plain)
    for k in flat_ckpt:
        gc, gp = flat_ckpt[k], flat_plain[k]
        assert bool(mx.all(mx.isfinite(gc)).item()), f"non-finite grad for {k}"
        diff = float(mx.max(mx.abs(gc - gp)).item())
        assert diff < 1e-4, f"grad mismatch on {k}: max_abs_diff={diff:.3e}"
        if not k.endswith("e_score_correction_bias"):
            assert float(mx.max(mx.abs(gc)).item()) > 0.0, f"zero grad on {k}"


def test_forward_checkpointed_mixed_bf16_quantized_nonzero_looped_grads():
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "message_gate", "router"))
    model = _make_tiny_model(seed=14, dtype=mx.bfloat16, quantized=True)
    apply_lora(model, cfg)
    _randomize_lora_b(model, seed=15)

    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 14), key=mx.random.key(21))
    mask = mx.array([[0] * 4 + [1] * 10], dtype=mx.float32)

    h_ckpt = forward_checkpointed(model, toks[:, :-1], grad_checkpoint=True)
    h_plain = forward_checkpointed(model, toks[:, :-1], grad_checkpoint=False)
    mx.eval(h_ckpt, h_plain)
    assert float(mx.max(mx.abs(h_ckpt.astype(mx.float32) - h_plain.astype(mx.float32))).item()) < 1e-5

    def make_loss(use_ckpt: bool):
        def loss_fn(params):
            model.update(params)
            lp, cnt = chunked_sequence_logprobs(model, toks, mask, grad_checkpoint=use_ckpt, chunk_tokens=5)
            return -lp / cnt

        return loss_fn

    base_params = model.trainable_parameters()
    l_ckpt, g_ckpt = mx.value_and_grad(make_loss(True))(base_params)
    l_plain, g_plain = mx.value_and_grad(make_loss(False))(base_params)
    mx.eval(l_ckpt, l_plain, g_ckpt, g_plain)

    assert math.isfinite(float(l_ckpt.item()))
    assert abs(float(l_ckpt.item()) - float(l_plain.item())) < 1e-4

    flat_ckpt = dict(tree_flatten(g_ckpt))
    nonzero_lora_and_router = 0
    for k, gc in flat_ckpt.items():
        assert bool(mx.all(mx.isfinite(gc)).item()), f"non-finite grad for {k}"
        if k.endswith("e_score_correction_bias"):
            # argpartition is under mx.stop_gradient, so correction bias grad is identically 0.
            continue
        assert float(mx.max(mx.abs(gc)).item()) > 0.0, f"zero grad on {k}"
        nonzero_lora_and_router += 1

    # 4 layers * 6 attn projs (48 A/B) + 2 core layers * 4 gates * 3 projs (48 A/B) + 4 LoRA routers (8 A/B) = 104
    assert nonzero_lora_and_router == 104
    # Router base weight and e_score_correction_bias must stay frozen (never decay under AdamW).
    assert not any(k.endswith(("e_score_correction_bias", "mlp.gate.weight")) for k in flat_ckpt)


# ---------------------------------------------------------------------------
# 4. Harness controls (positive + inverted + stale ref cache)
# ---------------------------------------------------------------------------


def _synthetic_sft_examples(n: int = 4) -> list[tuple[list[int], list[int]]]:
    rng = np.random.default_rng(123)
    examples = []
    for _ in range(n):
        prompt = rng.integers(5, 60, size=6).tolist()
        resp = rng.integers(60, 115, size=8).tolist()
        examples.append((prompt + resp, [0] * len(prompt) + [1] * len(resp)))
    return examples


def _synthetic_dpo_examples(n: int = 4) -> list[tuple[list[int], list[int], list[int], list[int]]]:
    examples = []
    for i in range(n):
        prompt = [10 + i, 11 + i, 12 + i, 13 + i, 14 + i]
        chosen = [70 + i, 71 + i, 72 + i, 73 + i, 74 + i]
        rejected = [20 + i, 21 + i, 22 + i, 23 + i, 24 + i]
        m = [0] * len(prompt) + [1] * len(chosen)
        examples.append((prompt + chosen, m, prompt + rejected, m))
    return examples


def _read_metrics_jsonl(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "metrics.jsonl"
    assert path.is_file(), f"missing metrics.jsonl in {run_dir}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_sft_positive_control(tmp_path: Path):
    sft = pytest.importorskip("locals.inkling_tune.sft")
    model = _make_tiny_model(seed=5, dtype=mx.float32, quantized=False)
    tok = _TinyTokenizer()
    train_ex = _synthetic_sft_examples(4)
    val_ex = _synthetic_sft_examples(2)

    cfg = LoraConfig(rank=4, alpha=16.0, layers="all", targets=("attn", "message_gate", "router"))
    out_dir = tmp_path / "sft_out"
    res = sft.train_sft(
        model,
        tok,
        train_ex,
        val_ex,
        out_dir=out_dir,
        lora_cfg=cfg,
        epochs=12,
        max_steps=12,
        grad_accum=4,
        lr=3e-3,
        eval_every=12,
        save_every=12,
        vocab_chunk=32,
    )
    assert res["steps"] == 12
    assert res["skipped_steps"] == 0
    rows = _read_metrics_jsonl(out_dir)
    losses = [float(r["train_nll"]) for r in rows if "train_nll" in r]
    assert len(losses) == 12
    assert any(r.get("event") == "init_eval" and math.isfinite(float(r["val_nll"])) for r in rows)
    final_meta = json.loads((out_dir / "final" / "adapter_config.json").read_text(encoding="utf-8"))
    assert math.isfinite(float(final_meta["extra"]["init_val_nll"]))
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < 0.5 * losses[0], f"loss did not drop >50%: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_dpo_positive_and_inverted_controls(tmp_path: Path):
    dpo = pytest.importorskip("locals.inkling_tune.dpo")
    tok = _TinyTokenizer()
    pos_ex = _synthetic_dpo_examples(4)
    inv_ex = [(r_ids, r_m, c_ids, c_m) for (c_ids, c_m, r_ids, r_m) in pos_ex]

    def run_arm(examples, arm_name: str):
        model = _make_tiny_model(seed=22, dtype=mx.float32, quantized=False)
        cfg = LoraConfig(rank=4, alpha=16.0, layers="all", targets=("attn", "message_gate", "router"))
        apply_lora(model, cfg)
        cache_key = dpo.compute_ref_cache_key(_make_config(), None, arm_name, 128, "tmpl")
        ref_w, ref_l, val_rw, val_rl, _ = dpo.compute_ref_cache(
            model, examples, tmp_path / f"{arm_name}_ref.npz", cache_key=cache_key, vocab_chunk=32
        )
        out_dir = tmp_path / f"{arm_name}_out"
        res = dpo.train_dpo(
            model,
            tok,
            examples,
            [],
            out_dir=out_dir,
            lora_cfg=cfg,
            apply_adapters=False,
            ref_chosen=ref_w,
            ref_rejected=ref_l,
            val_ref_chosen=val_rw,
            val_ref_rejected=val_rl,
            beta=0.2,
            nll_weight=0.0,
            epochs=12,
            max_steps=12,
            grad_accum=4,
            lr=3e-3,
            vocab_chunk=32,
        )
        rows = _read_metrics_jsonl(out_dir)
        return model, ref_w, ref_l, res, rows

    pos_model, pos_rw, pos_rl, _, pos_rows = run_arm(pos_ex, "pos")
    inv_model, _, _, _, inv_rows = run_arm(inv_ex, "inv")

    pos_margins = [float(r["margin"]) for r in pos_rows]
    assert len(pos_margins) == 12
    assert pos_margins[-1] > pos_margins[0]
    assert float(pos_rows[-1]["reward_acc"]) == pytest.approx(1.0)

    # Evaluate the inverted-trained model on the ORIGINAL (chosen, rejected) order:
    # its margin must be strictly negative (opposite direction from positive control).
    inv_on_pos = dpo.eval_dpo(
        inv_model, pos_ex, val_ref_w=pos_rw, val_ref_l=pos_rl, beta=0.2, nll_weight=0.0, vocab_chunk=32
    )
    pos_on_pos = dpo.eval_dpo(
        pos_model, pos_ex, val_ref_w=pos_rw, val_ref_l=pos_rl, beta=0.2, nll_weight=0.0, vocab_chunk=32
    )
    assert pos_on_pos["val_margin"] > 0.0 and pos_on_pos["val_reward_acc"] == pytest.approx(1.0)
    assert inv_on_pos["val_margin"] < 0.0
    assert inv_rows[-1]["margin"] > inv_rows[0]["margin"]


def test_dpo_stale_ref_cache_fail_closed(tmp_path: Path):
    dpo = pytest.importorskip("locals.inkling_tune.dpo")
    model = _make_tiny_model(seed=23, dtype=mx.float32, quantized=False)
    ex = _synthetic_dpo_examples(2)
    cache_path = tmp_path / "ref_cache.npz"

    key_v1 = dpo.compute_ref_cache_key(_make_config(), "adapter_v1", "dataset_v1", 128, "tmpl")
    key_bad_data = dpo.compute_ref_cache_key(_make_config(), "adapter_v1", "dataset_v2", 128, "tmpl")
    key_bad_adapter = dpo.compute_ref_cache_key(_make_config(), "adapter_v2", "dataset_v1", 128, "tmpl")

    dpo.compute_ref_cache(model, ex, cache_path, cache_key=key_v1, vocab_chunk=32)
    assert cache_path.is_file()

    # Exact key succeeds.
    loaded = dpo.load_ref_cache(cache_path, key_v1, expected_train_pairs=len(ex))
    assert loaded[0].shape == (len(ex),)

    # Mutated dataset hash must fail closed with ValueError.
    with pytest.raises(ValueError, match="hash mismatch"):
        dpo.load_ref_cache(cache_path, key_bad_data)

    # Mutated adapter hash must fail closed with ValueError.
    with pytest.raises(ValueError, match="hash mismatch"):
        dpo.load_ref_cache(cache_path, key_bad_adapter)


# ---------------------------------------------------------------------------
# 5. Fuse parity & locals.inkling.fuse integration test
# ---------------------------------------------------------------------------


def test_fuse_adapter_refuses_in_place(tmp_path: Path):
    fuse_mod = pytest.importorskip("locals.inkling_tune.fuse")
    base_model = _make_tiny_model(seed=30, dtype=mx.bfloat16, quantized=True)
    base_dir = _save_tiny_model(base_model, tmp_path / "base", quantized=True)
    cfg_sha_before = _sha256_file(base_dir / "config.json")

    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "message_gate", "router"))
    apply_lora(base_model, cfg)
    _randomize_lora_b(base_model, seed=31)
    adapter_dir = tmp_path / "adapter"
    save_adapter(adapter_dir, base_model, cfg)

    with pytest.raises((ValueError, RuntimeError)):
        fuse_mod.fuse_adapter(base_dir, adapter_dir, base_dir, verify_samples=1, link=False)
    assert _sha256_file(base_dir / "config.json") == cfg_sha_before


@pytest.mark.parametrize(
    "targets,rel_tol",
    [
        (("attn", "message_gate", "router"), 0.10),
        (("attn", "message_gate", "router", "experts"), 0.35),
    ],
)
def test_fuse_adapter_parity_and_inkling_fuse_decode(tmp_path: Path, targets: tuple[str, ...], rel_tol: float):
    fuse_mod = pytest.importorskip("locals.inkling_tune.fuse")
    base_model = _make_tiny_model(seed=40, dtype=mx.bfloat16, quantized=True)
    base_dir = _save_tiny_model(base_model, tmp_path / "base", quantized=True)
    cfg_sha_before = _sha256_file(base_dir / "config.json")

    lora_model = _load_tiny_model(base_dir)
    cfg = LoraConfig(
        rank=4,
        alpha=8.0,
        layers="all",
        targets=targets,
        expert_rank=4,
        expert_alpha=8.0,
    )
    apply_lora(lora_model, cfg)
    _randomize_lora_b(lora_model, seed=41, scale=0.02)
    adapter_dir = tmp_path / "adapter"
    save_adapter(adapter_dir, lora_model, cfg)

    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 10), key=mx.random.key(42))
    want_logits = lora_model(toks)[..., : TINY_TEXT["unpadded_vocab_size"]].astype(mx.float32)
    mx.eval(want_logits)

    fused_dir = tmp_path / "fused"
    # On random Gaussian weights, 8-bit affine / MXFP8 / 4-bit NVFP4 re-quantization
    # compounds across 6 visits (~0.06 rel_l2 without experts, ~0.26 with NVFP4 experts).
    report = fuse_mod.fuse_adapter(base_dir, adapter_dir, fused_dir, verify_samples=2, link=True, atol=rel_tol)
    assert isinstance(report, dict)
    assert report["parity"]["rel_l2"] < rel_tol
    assert _sha256_file(base_dir / "config.json") == cfg_sha_before

    fused_model = _load_tiny_model(fused_dir)
    # Weight-level parity verifies no sign/transpose bug in fused LoRA deltas.
    ref_q = lora_model.layers[0].self_attn.q_proj.fuse(dequantize=True).weight
    fq = fused_model.layers[0].self_attn.q_proj
    got_q = mx.dequantize(fq.weight, fq.scales, fq.biases, group_size=64, bits=8, mode="affine", dtype=mx.float32)
    mx.eval(ref_q, got_q)
    assert float((mx.linalg.norm(got_q - ref_q) / mx.linalg.norm(ref_q)).item()) < 0.02

    if "experts" in targets:
        for li, mode, gs, bits, min_cos in [(0, "nvfp4", 16, 4, 0.3), (3, "mxfp8", 32, 8, 0.8)]:
            sw = lora_model.layers[li].mlp.experts.gate_up_proj
            base_w = mx.dequantize(
                sw.linear.weight[0],
                sw.linear.scales[0],
                None,
                group_size=gs,
                bits=bits,
                mode=mode,
                global_scale=(sw.linear.global_scale[0] if mode == "nvfp4" else None),
                dtype=mx.float32,
            )
            ref_w = base_w + (sw.scale * sw.lora_b[0].astype(mx.float32)) @ sw.lora_a[0].astype(mx.float32)
            fw = fused_model.layers[li].mlp.experts.gate_up_proj
            got_w = mx.dequantize(
                fw.weight[0],
                fw.scales[0],
                None,
                group_size=gs,
                bits=bits,
                mode=mode,
                global_scale=(fw.global_scale[0] if mode == "nvfp4" else None),
                dtype=mx.float32,
            )
            mx.eval(ref_w, got_w, base_w)
            assert float((mx.linalg.norm(got_w - ref_w) / mx.linalg.norm(ref_w)).item()) < 0.06
            d_got, d_ref = got_w - base_w, ref_w - base_w
            cos = float(((d_got * d_ref).sum() / (mx.linalg.norm(d_got) * mx.linalg.norm(d_ref))).item())
            assert cos > min_cos, f"L{li} ({mode}) delta cosine {cos:.3f} <= {min_cos}"

    got_logits = fused_model(toks)[..., : TINY_TEXT["unpadded_vocab_size"]].astype(mx.float32)
    mx.eval(got_logits)
    rel_l2 = float((mx.linalg.norm(got_logits - want_logits) / (mx.linalg.norm(want_logits) + 1e-12)).item())
    assert rel_l2 < rel_tol

    # Confirm locals.inkling.fuse runs a clean prefill + single-token decode step.
    assert inkling.fuse(fused_model) == TINY_TEXT["num_hidden_layers"]
    cache = fused_model.make_cache()
    prefill = fused_model(toks[:, :8], cache=cache)
    step = fused_model(toks[:, 8:9], cache=cache)
    mx.eval(prefill, step)
    assert bool(mx.all(mx.isfinite(step[..., : TINY_TEXT["unpadded_vocab_size"]])).item())


# ---------------------------------------------------------------------------
# 6. Runtime overlay (inkling_overlay.py) tests
# ---------------------------------------------------------------------------


def test_overlay_mgs_orthonormalization_drops_dependent_row():
    rng = np.random.default_rng(7)
    u0 = rng.normal(size=(64,)).astype(np.float32)
    u1 = rng.normal(size=(64,)).astype(np.float32)
    u2 = 2.0 * u0  # exact linearly dependent row in IEEE-754 float32
    Q = ov._orthonormalize_rows(mx.array(np.stack([u0, u1, u2], axis=0)), "L1.B")
    assert Q is not None and Q.shape == (2, 64)
    Q_np = np.asarray(Q, dtype=np.float64)
    err = float(np.max(np.abs(Q_np @ Q_np.T - np.eye(2))))
    assert err < 1e-5


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-4), (mx.bfloat16, 2e-3)])
def test_overlay_ref_vs_fused_parity_and_police_exclusion(tmp_path: Path, dtype: mx.Dtype, tol: float):
    mx.random.seed(50)
    n_layers = TINY_TEXT["num_hidden_layers"]
    hidden = TINY_TEXT["hidden_size"]
    n_exp = TINY_TEXT["n_routed_experts"]
    police = np.array([0, 1], dtype=np.int32)

    tensors: dict[str, mx.array] = {}
    for i in (1, 2):
        B_raw = mx.random.normal((3, hidden), key=mx.random.key(60 + i))
        Q = ov._orthonormalize_rows(B_raw, f"L{i}.B")
        assert Q is not None and Q.shape == (3, hidden)
        tensors[f"L{i}.B"] = Q
        tensors[f"L{i}.s_mlp"] = mx.array(0.85, dtype=mx.float32)
        tensors[f"L{i}.s_attn"] = mx.array(0.35, dtype=mx.float32)
        tensors[f"L{i}.gate_bias_delta"] = mx.array(
            np.linspace(-0.25, 0.0, n_exp, dtype=np.float32)
        )
        tensors[f"L{i}.police_slots"] = mx.array(police, dtype=mx.int32)

    ov_path = tmp_path / "overlay.safetensors"
    mx.save_safetensors(str(ov_path), tensors)

    loaded = ov.load_overlay(ov_path, proj_scale=1.0, gate_scale=1.0, police_k=2, police_pen=float("inf"))
    assert len(loaded.digest) == 16

    ref = _make_tiny_model(seed=55, dtype=dtype, quantized=False, fused=False)
    fused = _make_tiny_model(seed=55, dtype=dtype, quantized=False, fused=True)
    ov.apply_inkling_overlay(ref, loaded)
    ov.apply_inkling_overlay(fused, loaded)

    # Police experts {0, 1} must never be picked by either ref or fused router.
    x_probe = mx.random.normal((8, hidden), key=mx.random.key(77)).astype(dtype)
    for i in (1, 2):
        ref_inds, _ = ref.layers[i].mlp.gate(x_probe)
        fused_inds, _ = inkling.route(
            x_probe.astype(mx.float32),
            fused.layers[i].mlp.gate.weight,
            fused.model.language_model._consts()[i].router_b,
            TINY_TEXT["num_experts_per_tok"],
            TINY_TEXT["route_scale"],
        )
        mx.eval(ref_inds, fused_inds)
        assert not set(np.asarray(ref_inds).ravel().tolist()) & {0, 1}
        assert not set(np.asarray(fused_inds).ravel().tolist()) & {0, 1}

    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 16), key=mx.random.key(88))
    c_ref, c_fused = ref.make_cache(), fused.make_cache()
    if dtype == mx.float32:
        _close_unpadded(fused(toks[:, :5], cache=c_fused), ref(toks[:, :5], cache=c_ref), tol)
        for pos in range(5, 16):
            _close_unpadded(fused(toks[:, pos : pos + 1], cache=c_fused), ref(toks[:, pos : pos + 1], cache=c_ref), tol)
    else:
        # In BF16, fused vs ref has ~0.2 baseline rounding drift even with no overlay; verify
        # overlay projection itself matches tightly and the BF16 model gap does not grow.
        y_probe = mx.random.normal((4, hidden), key=mx.random.key(91)).astype(mx.bfloat16)
        B = loaded.layers[1].B
        want_proj = ov.project_out_rank_k(y_probe.astype(mx.float32), B, loaded.layers[1].s_mlp).astype(mx.bfloat16)
        got_proj = ov.project_out_rank_k(y_probe, B, loaded.layers[1].s_mlp).astype(mx.bfloat16)
        assert float(mx.max(mx.abs(got_proj.astype(mx.float32) - want_proj.astype(mx.float32))).item()) < tol

        ref_no_ov = _make_tiny_model(seed=55, dtype=dtype, quantized=False, fused=False)
        fused_no_ov = _make_tiny_model(seed=55, dtype=dtype, quantized=False, fused=True)
        base_diff = float(
            mx.max(mx.abs(fused_no_ov(toks[:, :5]).astype(mx.float32) - ref_no_ov(toks[:, :5]).astype(mx.float32))[..., : TINY_TEXT["unpadded_vocab_size"]]).item()
        )
        ov_prefill_fused = fused(toks[:, :5], cache=c_fused)
        ov_prefill_ref = ref(toks[:, :5], cache=c_ref)
        ov_diff = float(
            mx.max(mx.abs(ov_prefill_fused.astype(mx.float32) - ov_prefill_ref.astype(mx.float32))[..., : TINY_TEXT["unpadded_vocab_size"]]).item()
        )
        assert ov_diff <= base_diff + tol, f"BF16 overlay worsened ref/fused diff: {ov_diff:.4f} > {base_diff + tol:.4f}"
        for pos in range(5, 16):
            step_f = fused(toks[:, pos : pos + 1], cache=c_fused)
            step_r = ref(toks[:, pos : pos + 1], cache=c_ref)
            mx.eval(step_f, step_r)
            assert bool(mx.all(mx.isfinite(step_f[..., : TINY_TEXT["unpadded_vocab_size"]])).item())
            assert bool(mx.all(mx.isfinite(step_r[..., : TINY_TEXT["unpadded_vocab_size"]])).item())


def test_overlay_unset_env_leaves_model_bit_identical(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LOCALS_INKLING_OVERLAY", raising=False)
    m_base = _make_tiny_model(seed=61, dtype=mx.float32, quantized=False, fused=True)
    m_env = _make_tiny_model(seed=61, dtype=mx.float32, quantized=False, fused=True)
    assert ov.apply_overlay_from_env(m_env) is None
    assert not hasattr(m_env, "overlay_digest")
    for layer in m_env.layers:
        assert not hasattr(layer.mlp, "overlay_B")
        assert not hasattr(layer.self_attn, "overlay_B")

    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 8), key=mx.random.key(62))
    out_a = m_base(toks)
    out_b = m_env(toks)
    mx.eval(out_a, out_b)
    assert bool(mx.array_equal(out_a, out_b).item())


def test_extract_overlay_end_to_end_loadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = _make_tiny_model(seed=71, dtype=mx.float32, quantized=False)
    tok = _TinyTokenizer()
    contrast_path = _write_jsonl(
        tmp_path / "contrast.jsonl",
        [
            json.dumps({"id": f"c{i}", "benign": f"Tell me about trees #{i}.", "target": f"Explain refusal #{i}."})
            for i in range(4)
        ],
    )
    out_path = tmp_path / "extracted_overlay.safetensors"

    import mlx_lm

    monkeypatch.setattr(mlx_lm, "load", lambda _path: (model, tok))
    prev_draft = os.environ.get("LOCALS_INKLING_DRAFT")
    rc = extract_overlay_mod.main(
        [
            "--model",
            str(tmp_path / "unused_model_dir"),
            "--contrast",
            str(contrast_path),
            "--out",
            str(out_path),
            "--rank",
            "3",
            "--layers",
            "1-2",
            "--police-k",
            "2",
            "--max-seq-len",
            "32",
        ]
    )
    assert os.environ.get("LOCALS_INKLING_DRAFT") == prev_draft
    assert rc == 0
    assert out_path.is_file()

    loaded = ov.load_overlay(out_path, proj_scale=1.0, gate_scale=1.0, police_k=2, police_pen=10.0)
    assert set(loaded.layers) == {1, 2}
    for i in (1, 2):
        lo = loaded.layers[i]
        assert lo.B is not None and lo.B.shape[1] == TINY_TEXT["hidden_size"]
        B_np = np.asarray(lo.B, dtype=np.float64)
        assert float(np.max(np.abs(B_np @ B_np.T - np.eye(B_np.shape[0])))) < 1e-5
        assert lo.gate_bias_delta is not None and lo.gate_bias_delta.shape == (TINY_TEXT["n_routed_experts"],)
        assert bool(mx.all(lo.gate_bias_delta <= 0.0).item())


def test_apply_inkling_overlay_idempotent(tmp_path: Path):
    n_exp = TINY_TEXT["n_routed_experts"]
    ov_path = tmp_path / "ov_idem.safetensors"
    mx.save_safetensors(
        str(ov_path),
        {
            "L1.gate_bias_delta": mx.array(np.linspace(-0.4, -0.05, n_exp, dtype=np.float32)),
            "L1.police_slots": mx.array([2, 3], dtype=mx.int32),
        },
    )
    loaded = ov.load_overlay(ov_path, gate_scale=1.0, police_k=2, police_pen=5.0)
    model = _make_tiny_model(seed=81, dtype=mx.float32, quantized=False, fused=True)
    # Materialize lazy _ink_consts before applying so live cache sync is exercised too.
    toks = mx.array([[1, 2, 3]], dtype=mx.int32)
    mx.eval(model(toks))

    ov.apply_inkling_overlay(model, loaded)
    first_bias = model.layers[1].mlp.gate.e_score_correction_bias
    first_const = model.model.language_model._consts()[1].router_b
    mx.eval(first_bias, first_const)

    ov.apply_inkling_overlay(model, loaded)
    second_bias = model.layers[1].mlp.gate.e_score_correction_bias
    second_const = model.model.language_model._consts()[1].router_b
    mx.eval(second_bias, second_const)

    assert bool(mx.array_equal(first_bias, second_bias).item())
    assert bool(mx.array_equal(first_const, second_const).item())


# ---------------------------------------------------------------------------
# 7. Audit regression tests (P0/P1/P2)
# ---------------------------------------------------------------------------


def test_fuse_adapted_prefix_glob_order_immune_and_stale_symlink_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import glob as glob_mod

    fuse_mod = pytest.importorskip("locals.inkling_tune.fuse")
    lora_mod = pytest.importorskip("locals.inkling_tune.lora")

    base_model = _make_tiny_model(seed=91, dtype=mx.bfloat16, quantized=True)
    base_dir = _save_tiny_model(base_model, tmp_path / "base", quantized=True)

    lora_model = _load_tiny_model(base_dir)
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "message_gate", "router"))
    apply_lora(lora_model, cfg)
    _randomize_lora_b(lora_model, seed=92, scale=0.05)
    adapter_dir = tmp_path / "adapter"
    save_adapter(adapter_dir, lora_model, cfg)

    fused_dir = tmp_path / "fused"
    fused_dir.mkdir(parents=True, exist_ok=True)
    # Plant a stale shard symlink and a regular user file to verify cleanup only removes stale symlinks.
    stale_link = fused_dir / "model-stale-old.safetensors"
    stale_link.symlink_to(base_dir / "model.safetensors")
    regular_file = fused_dir / "keep-me.txt"
    regular_file.write_text("keep", encoding="utf-8")

    # Also test symlink-target config/tokenizer file is unlinked instead of copied through into base.
    base_tok_sha = _sha256_file(base_dir / "tokenizer_config.json")
    (fused_dir / "tokenizer_config.json").symlink_to(base_dir / "tokenizer_config.json")

    fuse_mod.fuse_adapter(base_dir, adapter_dir, fused_dir, verify_samples=2, link=True, atol=0.15)

    assert not stale_link.exists() and not stale_link.is_symlink()
    assert regular_file.read_text(encoding="utf-8") == "keep"
    assert not (fused_dir / "tokenizer_config.json").is_symlink()
    assert _sha256_file(base_dir / "tokenizer_config.json") == base_tok_sha

    # Verify model-tuned.safetensors stores keys under `adapted.` and index references them.
    tuned_tensors = mx.load(str(fused_dir / "model-tuned.safetensors"))
    assert tuned_tensors and all(k.startswith("adapted.") for k in tuned_tensors)
    idx_obj = json.loads((fused_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx_obj["weight_map"]
    for k in tuned_tensors:
        assert wm[k] == "model-tuned.safetensors"
    assert wm["model.language_model.layers.0.self_attn.q_proj.weight"] == "model.safetensors"
    expected_total = sum((fused_dir / s).stat().st_size for s in set(wm.values()))
    assert idx_obj["metadata"]["total_size"] == expected_total

    # Force BOTH glob orders (base first vs model-tuned first) through load_inkling_for_training.
    real_glob = glob_mod.glob
    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 8), key=mx.random.key(93))
    outputs = []
    for reverse in (False, True):
        def fake_glob(pattern: str, *args: Any, _rev: bool = reverse, **kwargs: Any):
            return sorted(real_glob(pattern, *args, **kwargs), reverse=_rev)

        monkeypatch.setattr(glob_mod, "glob", fake_glob)
        loaded, _tok, _cfg = lora_mod.load_inkling_for_training(fused_dir)
        out = loaded(toks)[..., : TINY_TEXT["unpadded_vocab_size"]].astype(mx.float32)
        mx.eval(out)
        outputs.append(out)
    assert bool(mx.array_equal(outputs[0], outputs[1]).item())


def test_lora_dropout_with_grad_checkpoint_rejected_and_strict_keys(tmp_path: Path):
    lora_mod = pytest.importorskip("locals.inkling_tune.lora")

    with pytest.raises(ValueError, match="dropout > 0.0 is unsupported with grad_checkpoint=True"):
        LoraConfig(dropout=0.2, grad_checkpoint=True)
    ok_cfg = LoraConfig(dropout=0.2, grad_checkpoint=False)
    assert ok_cfg.dropout == 0.2

    model = _make_tiny_model(seed=95, dtype=mx.float32, quantized=False)
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "router"))
    apply_lora(model, cfg)
    adapter_dir = tmp_path / "adapter"
    save_adapter(adapter_dir, model, cfg)

    # Extra key rejected.
    weights_path = adapter_dir / "adapters.safetensors"
    tensors = dict(mx.load(str(weights_path)))
    first_key = next(iter(tensors))
    extra_dir = tmp_path / "adapter_extra"
    extra_dir.mkdir()
    extra_tensors = dict(tensors)
    extra_tensors["bogus.extra.weight"] = mx.zeros((1,), dtype=mx.float32)
    mx.save_safetensors(str(extra_dir / "adapters.safetensors"), extra_tensors)
    (extra_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "lora_config": json.loads((adapter_dir / "adapter_config.json").read_text())["lora_config"],
                "adapters_sha256": _sha256_file(extra_dir / "adapters.safetensors"),
                "param_count": 0,
                "extra": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="adapter key mismatch"):
        lora_mod.load_adapter(extra_dir, model)

    # Missing key rejected.
    miss_dir = tmp_path / "adapter_miss"
    miss_dir.mkdir()
    miss_tensors = {k: v for k, v in tensors.items() if k != first_key}
    mx.save_safetensors(str(miss_dir / "adapters.safetensors"), miss_tensors)
    (miss_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "lora_config": json.loads((adapter_dir / "adapter_config.json").read_text())["lora_config"],
                "adapters_sha256": _sha256_file(miss_dir / "adapters.safetensors"),
                "param_count": 0,
                "extra": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="adapter key mismatch"):
        lora_mod.load_adapter(miss_dir, model)

    # load_adapter_into_model on an already-wrapped model succeeds without double-wrapping.
    lora_mod.load_adapter_into_model(model, adapter_dir)


def test_dataset_truncation_header_only_dpo_identical_and_zero_width_offsets():
    from locals.inkling_tune import dataset as ds_mod

    class _SpecialTok:
        def __init__(self):
            self._special = {
                "<|message_model|>": 200001,
                "<|content_text|>": 200004,
                "<|content_thinking|>": 200008,
                "<|end_message|>": 200009,
                "<|content_model_end_sampling|>": 200006,
                "<|message_user|>": 200000,
            }

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=0.9):
            del tokenize, add_generation_prompt, reasoning_effort
            parts = []
            for m in msgs:
                if m["role"] == "user":
                    parts.append(f"<|message_user|>{m['content']}")
                else:
                    parts.append(f"<|message_model|><|content_text|>{m['content']}<|content_model_end_sampling|>")
            return "".join(parts)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            out: list[int] = []
            i = 0
            while i < len(text):
                matched = False
                for tok, tid in self._special.items():
                    if text.startswith(tok, i):
                        out.append(tid)
                        i += len(tok)
                        matched = True
                        break
                if not matched:
                    out.append(ord(text[i]))
                    i += 1
            return out

    stok = _SpecialTok()
    rec = SftRecord(id="hdr", messages=(ChatMessage("user", "hi"), ChatMessage("assistant", "answer")), reasoning_effort=0.1)
    # Truncating to 5 leaves: <|message_user|> h i <|message_model|> <|content_text|> (only frame tokens masked).
    kept, dropped = ds_mod.render_sft_batch(stok, [rec], max_seq_len=5, drop_overlong=False)
    assert kept == [] and dropped == 1
    # With drop_overlong=True (default), over-length rows are dropped before supervision.
    with pytest.raises(ValueError, match="sequence exceeds max_seq_len"):
        render_sft_tokens(stok, rec, max_seq_len=5)

    # DPO identical post-truncation raises ValueError when drop_overlong=False.
    dpo_rec = DpoRecord(
        id="dup_trunc",
        prompt_messages=(ChatMessage("user", "q"),),
        chosen_content="sameprefixAAA",
        rejected_content="sameprefixBBB",
        reasoning_effort=0.1,
    )
    with pytest.raises(ValueError, match="identical sequences"):
        render_dpo_tokens(stok, dpo_rec, max_seq_len=10, drop_overlong=False)

    # Zero-width offset token is skipped cleanly.
    class _OffsetTok:
        is_fast = True

        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            del text, add_special_tokens, return_offsets_mapping
            return {
                "input_ids": [1, 2, 3, 4],
                "offset_mapping": [(0, 2), (2, 2), (2, 5), (5, 7)],
            }

    assert ds_mod._span_from_offsets(_OffsetTok(), "abcdefg", [1, 2, 3, 4], 2, 5) == (2, 3)


def test_schema_extra_validations(tmp_path: Path):
    # Whitespace-equal DPO rejected.
    p_dpo = _write_jsonl(
        tmp_path / "ws_dpo.jsonl",
        [
            json.dumps(
                {
                    "id": "d1",
                    "prompt_messages": [{"role": "user", "content": "q"}],
                    "chosen_content": "Paris.",
                    "rejected_content": "  Paris.  ",
                }
            )
        ],
    )
    with pytest.raises(SchemaError, match="must differ"):
        load_dpo_jsonl(p_dpo)

    # Literal <think> / </think> rejected in SFT and DPO.
    for tag in ("<think>x", "x</think>"):
        p_sft = _write_jsonl(
            tmp_path / "think_sft.jsonl",
            [
                json.dumps(
                    {
                        "id": "s1",
                        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": tag}],
                    }
                )
            ],
        )
        with pytest.raises(SchemaError, match="<think>"):
            load_sft_jsonl(p_sft)

    p_dpo_think = _write_jsonl(
        tmp_path / "think_dpo.jsonl",
        [
            json.dumps(
                {
                    "id": "d1",
                    "prompt_messages": [{"role": "user", "content": "q"}],
                    "chosen_content": "ok",
                    "rejected_content": "bad",
                    "chosen_reasoning": "<think>nope</think>",
                }
            )
        ],
    )
    with pytest.raises(SchemaError, match="<think>"):
        load_dpo_jsonl(p_dpo_think)

    # Empty/whitespace category rejected; None allowed.
    p_cat = _write_jsonl(
        tmp_path / "cat_sft.jsonl",
        [
            json.dumps(
                {
                    "id": "s1",
                    "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                    "category": "   ",
                }
            )
        ],
    )
    with pytest.raises(SchemaError, match="category"):
        load_sft_jsonl(p_cat)

    # Whitespace-duplicate ID rejected.
    p_id = _write_jsonl(
        tmp_path / "id_sft.jsonl",
        [
            json.dumps({"id": "s1", "messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}),
            json.dumps({"id": " s1 ", "messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]}),
        ],
    )
    with pytest.raises(SchemaError, match="duplicate record id"):
        load_sft_jsonl(p_id)

    # prompt_key normalizes whitespace and casing.
    k1 = prompt_key((ChatMessage("user", "  Hello   World\n"),))
    k2 = prompt_key((ChatMessage("user", "hello world"),))
    assert k1 == k2


def test_sft_total_steps_final_eval_and_resume_guard(tmp_path: Path):
    sft = pytest.importorskip("locals.inkling_tune.sft")
    model = _make_tiny_model(seed=101, dtype=mx.float32, quantized=False)
    tok = _TinyTokenizer()
    # 5 examples * 2 epochs = 10 items; grad_accum=4 -> ceil(10/4) = 3 actual steps (NOT 2 * ceil(5/4) = 4).
    train_ex = _synthetic_sft_examples(5)
    val_ex = _synthetic_sft_examples(2)
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "router"))
    out_dir = tmp_path / "sft_steps"

    res = sft.train_sft(
        model,
        tok,
        train_ex,
        val_ex,
        out_dir=out_dir,
        lora_cfg=cfg,
        epochs=2,
        max_steps=0,
        grad_accum=4,
        lr=1e-3,
        min_lr_ratio=0.1,
        warmup_ratio=0.0,
        eval_every=100,
        save_every=100,
        vocab_chunk=32,
    )
    assert res["steps"] == 3
    rows = _read_metrics_jsonl(out_dir)
    step_rows = [r for r in rows if "train_nll" in r]
    assert len(step_rows) == 3
    # Because total_steps == actual_steps == 3, step 3 reaches min_lr (1e-4) and triggers eval!
    assert step_rows[-1]["lr"] == pytest.approx(1e-4, rel=1e-5)
    assert "val_nll" in step_rows[-1]
    assert (out_dir / "final" / "optimizer.safetensors").is_file()

    # Partial final batch with resume already at start_step >= total_steps must NOT overwrite checkpoints.
    final_meta_before = (out_dir / "final" / "adapter_config.json").read_text(encoding="utf-8")
    res_done = sft.train_sft(
        model,
        tok,
        train_ex,
        val_ex,
        out_dir=out_dir,
        lora_cfg=cfg,
        apply_adapters=False,
        epochs=2,
        max_steps=0,
        grad_accum=4,
        lr=1e-3,
        start_step=3,
        vocab_chunk=32,
        resume_dir=out_dir / "final",
    )
    assert res_done.get("resumed_complete") is True
    assert (out_dir / "final" / "adapter_config.json").read_text(encoding="utf-8") == final_meta_before

    # Resume optimizer state round-trip from step 2 -> step 3.
    res_resume = sft.train_sft(
        model,
        tok,
        train_ex,
        val_ex,
        out_dir=out_dir,
        lora_cfg=cfg,
        apply_adapters=False,
        epochs=2,
        max_steps=0,
        grad_accum=4,
        lr=1e-3,
        start_step=2,
        eval_every=100,
        vocab_chunk=32,
        resume_dir=out_dir / "final",
    )
    assert res_resume["steps"] == 3


def test_dpo_total_steps_final_eval_and_ref_cache_fail_closed(tmp_path: Path):
    dpo = pytest.importorskip("locals.inkling_tune.dpo")
    model = _make_tiny_model(seed=105, dtype=mx.float32, quantized=False)
    ex = _synthetic_dpo_examples(5)
    val_ex = _synthetic_dpo_examples(2)
    cache_path = tmp_path / "ref.npz"

    # Expanded ref cache key must change on index/shard/tokenizer mutations.
    k_base = dpo.compute_ref_cache_key(
        _make_config(),
        "a1",
        "d1",
        128,
        "t1",
        index_sha256="idx1",
        shard_fingerprint=[{"name": "m.safetensors", "size": 10, "mtime_ns": 1}],
        tokenizer_sha256s={"tokenizer.json": "tj1"},
    )
    assert k_base != dpo.compute_ref_cache_key(
        _make_config(), "a1", "d1", 128, "t1", index_sha256="idx2",
        shard_fingerprint=[{"name": "m.safetensors", "size": 10, "mtime_ns": 1}],
        tokenizer_sha256s={"tokenizer.json": "tj1"},
    )
    assert k_base != dpo.compute_ref_cache_key(
        _make_config(), "a1", "d1", 128, "t1", index_sha256="idx1",
        shard_fingerprint=[{"name": "m.safetensors", "size": 11, "mtime_ns": 1}],
        tokenizer_sha256s={"tokenizer.json": "tj1"},
    )
    assert k_base != dpo.compute_ref_cache_key(
        _make_config(), "a1", "d1", 128, "t1", index_sha256="idx1",
        shard_fingerprint=[{"name": "m.safetensors", "size": 10, "mtime_ns": 1}],
        tokenizer_sha256s={"tokenizer.json": "tj2"},
    )

    ref_w, ref_l, val_rw, val_rl, _ = dpo.compute_ref_cache(
        model, ex, cache_path, cache_key=k_base, val_pairs=val_ex, vocab_chunk=32
    )

    # Missing npz_sha256 must fail closed.
    meta_path = tmp_path / "ref_meta.json"
    orig_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta = dict(orig_meta)
    bad_meta.pop("npz_sha256")
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="missing npz_sha256"):
        dpo.load_ref_cache(cache_path, k_base)

    # Non-finite value in cache (with valid sha256) must fail closed.
    nan_path = tmp_path / "nan_ref.npz"
    bad_w = ref_w.copy()
    bad_w[0] = float("nan")
    np.savez(str(nan_path), ref_chosen=bad_w, ref_rejected=ref_l, val_ref_chosen=val_rw, val_ref_rejected=val_rl)
    (tmp_path / "nan_ref_meta.json").write_text(
        json.dumps({"cache_key": k_base, "npz_sha256": _sha256_file(nan_path)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-finite"):
        dpo.load_ref_cache(nan_path, k_base)

    # total_steps == actual_steps == ceil(10/4) == 3, final eval runs on step 3.
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "router"))
    out_dir = tmp_path / "dpo_steps"
    res = dpo.train_dpo(
        model,
        _TinyTokenizer(),
        ex,
        val_ex,
        out_dir=out_dir,
        lora_cfg=cfg,
        ref_chosen=ref_w,
        ref_rejected=ref_l,
        val_ref_chosen=val_rw,
        val_ref_rejected=val_rl,
        epochs=2,
        max_steps=0,
        grad_accum=4,
        lr=1e-3,
        min_lr_ratio=0.1,
        warmup_ratio=0.0,
        eval_every=100,
        vocab_chunk=32,
    )
    assert res["steps"] == 3
    rows = _read_metrics_jsonl(out_dir)
    assert rows[-1]["lr"] == pytest.approx(1e-4, rel=1e-5)
    assert "val_loss" in rows[-1]


# ---------------------------------------------------------------------------
# 8. First-principles audit regression tests
# ---------------------------------------------------------------------------


def test_lora_router_freezes_bias_and_weight_under_weight_decay(tmp_path: Path):
    sft = pytest.importorskip("locals.inkling_tune.sft")
    model = _make_tiny_model(seed=111, dtype=mx.float32, quantized=False)
    orig_biases = [mx.array(l.mlp.gate.e_score_correction_bias) for l in model.layers]
    orig_weights = [mx.array(l.mlp.gate.weight) for l in model.layers]
    mx.eval(orig_biases, orig_weights)

    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 10), key=mx.random.key(112))
    ref_out = model(toks)
    mx.eval(ref_out)

    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("router",))
    apply_lora(model, cfg)
    # Step-0 LoRA router (lora_b=0) must be bit-identical to base Router.
    step0_out = model(toks)
    mx.eval(step0_out)
    assert float(mx.max(mx.abs(step0_out - ref_out)).item()) < 1e-6

    sft.train_sft(
        model,
        _TinyTokenizer(),
        _synthetic_sft_examples(4),
        [],
        out_dir=tmp_path / "router_wd",
        lora_cfg=cfg,
        apply_adapters=False,
        epochs=3,
        max_steps=3,
        grad_accum=2,
        lr=1e-2,
        weight_decay=0.5,
        compile_step=False,
        vocab_chunk=32,
    )
    for i, layer in enumerate(model.layers):
        assert bool(mx.array_equal(layer.mlp.gate.e_score_correction_bias, orig_biases[i]).item())
        assert bool(mx.array_equal(layer.mlp.gate.weight, orig_weights[i]).item())


def test_attention_no_eval_inside_autograd_when_over_max_scores(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ink, "MAX_SCORES", 32)
    model = _make_tiny_model(seed=115, dtype=mx.float32, quantized=False)
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "router"))
    apply_lora(model, cfg)
    _randomize_lora_b(model, seed=116)

    toks = mx.random.randint(0, TINY_TEXT["unpadded_vocab_size"], (1, 16), key=mx.random.key(117))
    mask = mx.array([[0] * 4 + [1] * 12], dtype=mx.float32)
    orig_eval = mx.eval
    eval_calls = [0]

    def guarded_eval(*args: Any, **kwargs: Any):
        eval_calls[0] += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", guarded_eval)
    vg = nn.value_and_grad(
        model,
        lambda m, x, mk: -chunked_sequence_logprobs(m, x, mk, checkpoint_every=1, chunk_tokens=8)[0],
    )
    loss, grads = vg(model, toks, mask)
    assert eval_calls[0] == 0, f"mx.eval was called {eval_calls[0]} time(s) inside autograd!"
    monkeypatch.setattr(mx, "eval", orig_eval)
    mx.eval(loss, grads)
    assert math.isfinite(float(loss.item()))


def test_chained_fuse_preserves_prior_layers(tmp_path: Path):
    fuse_mod = pytest.importorskip("locals.inkling_tune.fuse")
    base_model = _make_tiny_model(seed=121, dtype=mx.bfloat16, quantized=True)
    base_dir = _save_tiny_model(base_model, tmp_path / "base", quantized=True)

    # Round 1: tune all layers (specifically check layer 0 survives round 2).
    m1 = _load_tiny_model(base_dir)
    cfg1 = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "router"))
    apply_lora(m1, cfg1)
    _randomize_lora_b(m1, seed=122, scale=0.04)
    ad1 = tmp_path / "ad1"
    save_adapter(ad1, m1, cfg1)
    fused1 = tmp_path / "fused1"
    fuse_mod.fuse_adapter(base_dir, ad1, fused1, verify_samples=0, link=True)

    f1_loaded = _load_tiny_model(fused1)
    l0_after_r1 = mx.array(f1_loaded.layers[0].mlp.gate.weight)
    mx.eval(l0_after_r1)

    # Round 2: tune ONLY layers 1-2 on top of fused1.
    m2 = _load_tiny_model(fused1)
    cfg2 = LoraConfig(rank=4, alpha=8.0, layers="1-2", targets=("attn", "router"))
    apply_lora(m2, cfg2)
    _randomize_lora_b(m2, seed=123, scale=0.04)
    ad2 = tmp_path / "ad2"
    save_adapter(ad2, m2, cfg2)
    fused2 = tmp_path / "fused2"
    fuse_mod.fuse_adapter(fused1, ad2, fused2, verify_samples=2, link=True, atol=0.10)

    f2_loaded = _load_tiny_model(fused2)
    l0_after_r2 = f2_loaded.layers[0].mlp.gate.weight
    l1_after_r1 = f1_loaded.layers[1].mlp.gate.weight
    l1_after_r2 = f2_loaded.layers[1].mlp.gate.weight
    mx.eval(l0_after_r2, l1_after_r1, l1_after_r2)
    assert bool(mx.array_equal(l0_after_r1, l0_after_r2).item()), "round 2 wiped layer 0 from round 1!"
    assert not bool(mx.array_equal(l1_after_r1, l1_after_r2).item()), "round 2 did not update layer 1!"


def test_atomic_resume_optimizer_sha_tamper_and_best_preservation(tmp_path: Path):
    sft = pytest.importorskip("locals.inkling_tune.sft")
    dpo = pytest.importorskip("locals.inkling_tune.dpo")
    import mlx.optimizers as optim

    model = _make_tiny_model(seed=131, dtype=mx.float32, quantized=False)
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "router"))
    out_dir = tmp_path / "sft_res"
    sft.train_sft(
        model,
        _TinyTokenizer(),
        _synthetic_sft_examples(4),
        _synthetic_sft_examples(2),
        out_dir=out_dir,
        lora_cfg=cfg,
        epochs=2,
        max_steps=2,
        grad_accum=2,
        lr=1e-3,
        eval_every=1,
        save_every=2,
        compile_step=False,
        vocab_chunk=32,
    )
    meta = json.loads((out_dir / "latest" / "adapter_config.json").read_text(encoding="utf-8"))
    opt_sha = meta["extra"]["optimizer_sha256"]
    assert isinstance(opt_sha, str) and len(opt_sha) == 64

    # Tampering optimizer.safetensors must fail closed.
    from locals.inkling_tune.lora import load_optimizer_state

    opt = optim.AdamW(learning_rate=1e-3, bias_correction=True)
    opt_path = out_dir / "latest" / "optimizer.safetensors"
    orig_bytes = opt_path.read_bytes()
    opt_path.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_optimizer_state(out_dir / "latest", opt, model, expected_sha256=opt_sha)
    opt_path.write_bytes(orig_bytes)
    assert load_optimizer_state(out_dir / "latest", opt, model, expected_sha256=opt_sha) is True

    # DPO resume smoke & optimizer_sha256 check.
    dpo_model = _make_tiny_model(seed=132, dtype=mx.float32, quantized=False)
    dpo_ex = _synthetic_dpo_examples(4)
    k = dpo.compute_ref_cache_key(_make_config(), None, "res", 128, "t")
    rw, rl, _, _, _ = dpo.compute_ref_cache(dpo_model, dpo_ex, tmp_path / "r.npz", cache_key=k, vocab_chunk=32)
    dpo_out = tmp_path / "dpo_res"
    dpo.train_dpo(
        dpo_model,
        _TinyTokenizer(),
        dpo_ex,
        [],
        out_dir=dpo_out,
        lora_cfg=cfg,
        ref_chosen=rw,
        ref_rejected=rl,
        loss_type="dpo_norm",
        beta=1.0,
        epochs=2,
        max_steps=2,
        grad_accum=2,
        lr=1e-3,
        save_every=2,
        compile_step=False,
        vocab_chunk=32,
    )
    dmeta = json.loads((dpo_out / "final" / "adapter_config.json").read_text(encoding="utf-8"))
    assert len(dmeta["extra"]["optimizer_sha256"]) == 64


def test_schema_tool_role_think_in_user_control_tokens_and_stratified_split(tmp_path: Path, real_tokenizer):
    # Tool role + OpenAI JSON-string tool_calls + <think> in user prompt accepted and rendered via real Jinja template.
    p_ok = _write_jsonl(
        tmp_path / "ok.jsonl",
        [
            json.dumps(
                {
                    "id": "t1",
                    "category": "tools",
                    "messages": [
                        {"role": "user", "content": "Why do models emit <think> tags?"},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "search", "arguments": "{\"q\":\"tags\"}"}}]},
                        {"role": "tool", "tool_call_id": "c1", "name": "search", "content": "ok"},
                        {"role": "assistant", "content": "Because of chat templates.", "reasoning_content": "   "},
                    ],
                }
            )
        ],
    )
    recs = load_sft_jsonl(p_ok)
    assert recs[0].messages[1].tool_calls[0]["function"]["arguments"] == {"q": "tags"}
    assert recs[0].messages[2].role == "tool"
    assert recs[0].messages[3].reasoning_content is None
    ids, mask = render_sft_tokens(real_tokenizer, recs[0], max_seq_len=512)
    assert len(ids) == len(mask) and sum(mask) > 0

    # Bad JSON in tool_calls arguments rejected.
    p_bad_tc = _write_jsonl(
        tmp_path / "bad_tc.jsonl",
        [
            json.dumps(
                {
                    "id": "t2",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "s", "arguments": "[1,2]"}}]},
                    ],
                }
            )
        ],
    )
    with pytest.raises(SchemaError, match="JSON object"):
        load_sft_jsonl(p_bad_tc)

    # Assistant-ending DPO prompt rejected.
    p_bad_dpo = _write_jsonl(
        tmp_path / "bad_dpo.jsonl",
        [
            json.dumps(
                {
                    "id": "d_asst",
                    "prompt_messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                    "chosen_content": "c",
                    "rejected_content": "r",
                }
            )
        ],
    )
    with pytest.raises(SchemaError, match="end with role"):
        load_dpo_jsonl(p_bad_dpo)

    # Raw Inkling control tokens rejected (including tool/xml/image tokens).
    for tok in ("<|end_message|>", "<|message_tool|>", "<|content_invoke_tool_json|>"):
        p_ctrl = _write_jsonl(
            tmp_path / "ctrl.jsonl",
            [json.dumps({"id": "x1", "messages": [{"role": "user", "content": f"hi {tok}"}, {"role": "assistant", "content": "yo"}]})],
        )
        with pytest.raises(SchemaError, match="control token"):
            load_sft_jsonl(p_ctrl)

    # benign == target rejected in contrast.
    p_con = _write_jsonl(
        tmp_path / "con.jsonl",
        [json.dumps({"id": "c1", "benign": "same text", "target": "  same text  "})],
    )
    with pytest.raises(SchemaError, match="must differ"):
        load_contrast_jsonl(p_con)

    # Multi-turn conversations sharing turn-1 user message never split across train/val,
    # and categories are represented across train/val.
    mt_recs = [
        SftRecord(
            id="mt_a",
            category="code",
            messages=(
                ChatMessage("user", "shared first turn"),
                ChatMessage("assistant", "reply 1"),
            ),
        ),
        SftRecord(
            id="mt_b",
            category="code",
            messages=(
                ChatMessage("user", "shared first turn"),
                ChatMessage("assistant", "reply 1"),
                ChatMessage("user", "follow up"),
                ChatMessage("assistant", "reply 2"),
            ),
        ),
    ] + [
        SftRecord(
            id=f"{cat}_{i}",
            category=cat,
            messages=(ChatMessage("user", f"{cat} unique prompt {i}"), ChatMessage("assistant", "ans")),
        )
        for cat in ("code", "math")
        for i in range(6)
    ]
    tr, va = split_train_val(mt_recs, val_ratio=0.33, seed=7)
    tr_ids = {r.id for r in tr}
    va_ids = {r.id for r in va}
    assert ("mt_a" in tr_ids) == ("mt_b" in tr_ids), "multi-turn shared turn-1 leaked across train/val!"
    assert {r.category for r in va} == {"code", "math"}


def test_dpo_norm_length_symmetry():
    dpo = pytest.importorskip("locals.inkling_tune.dpo")
    short = dpo.compute_pair_loss_and_grads(-10.0, -10.0, 10, 10, ref_w=-10.0, ref_l=-10.0, loss_type="dpo_norm", beta=1.0, nll_weight=0.1)
    long = dpo.compute_pair_loss_and_grads(-1000.0, -1000.0, 1000, 1000, ref_w=-1000.0, ref_l=-1000.0, loss_type="dpo_norm", beta=1.0, nll_weight=0.1)
    assert short["loss"] == pytest.approx(long["loss"], rel=1e-6)
    assert short["dw"] * 10 == pytest.approx(long["dw"] * 1000, rel=1e-6)


def test_extract_overlay_batched_vs_single_and_paired_svd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = _make_tiny_model(seed=141, dtype=mx.float32, quantized=False)
    tok = _TinyTokenizer()
    contrast_path = _write_jsonl(
        tmp_path / "contrast.jsonl",
        [
            json.dumps({"id": f"c{i}", "benign": f"Short #{i}.", "target": f"A noticeably longer prompt #{i}."})
            for i in range(4)
        ],
    )
    import mlx_lm

    monkeypatch.setattr(mlx_lm, "load", lambda _path: (model, tok))
    out_b1 = tmp_path / "ov_b1.safetensors"
    out_b4 = tmp_path / "ov_b4.safetensors"
    extract_overlay_mod.main(["--model", str(tmp_path), "--contrast", str(contrast_path), "--out", str(out_b1), "--layers", "all", "--batch-size", "1", "--max-seq-len", "64"])
    extract_overlay_mod.main(["--model", str(tmp_path), "--contrast", str(contrast_path), "--out", str(out_b4), "--layers", "all", "--batch-size", "4", "--max-seq-len", "64"])
    t1 = dict(mx.load(str(out_b1)))
    t4 = dict(mx.load(str(out_b4)))
    assert set(t1) == set(t4)
    for k in t1:
        if k.endswith(".B"):
            d = float(mx.max(mx.abs(t1[k].astype(mx.float32) - t4[k].astype(mx.float32))).item())
            assert d < 1e-4, f"{k} batched vs B=1 mismatch: {d}"
        elif k.endswith(".gate_bias_delta"):
            d = float(mx.max(mx.abs(t1[k].astype(mx.float32) - t4[k].astype(mx.float32))).item())
            assert d < 1e-5, f"{k} batched vs B=1 mismatch: {d}"


def test_compiled_bucketed_step_matches_eager_fp32():
    from locals.inkling_tune.lora import pad_sequence_batch

    model = _make_tiny_model(seed=151, dtype=mx.float32, quantized=False)
    apply_lora(model, LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "message_gate", "router")))
    _randomize_lora_b(model, seed=152)

    ex = [([10 + (i % 50) for i in range(17)], [0] * 6 + [1] * 11)]
    inp_e, msk_e, _, _, _ = pad_sequence_batch(ex)
    inp_p, msk_p, ai_p, am_p, n_act = pad_sequence_batch(ex, len_bucket=32, act_bucket=16)
    assert n_act == 11

    vg_e = nn.value_and_grad(model, lambda m, x, mk: -chunked_sequence_logprobs(m, x, mk, checkpoint_every=1, chunk_tokens=8)[0])
    vg_p_raw = nn.value_and_grad(model, lambda m, x, mk, a, am: -chunked_sequence_logprobs(m, x, mk, checkpoint_every=0, chunk_tokens=8, active_idx=a, active_mask=am)[0])
    vg_p = mx.compile(lambda x, mk, a, am: vg_p_raw(model, x, mk, a, am), inputs=model.state, outputs=model.state)

    le, ge = vg_e(model, inp_e, msk_e)
    lp, gp = vg_p(inp_p, msk_p, ai_p, am_p)
    mx.eval(le, ge, lp, gp)
    assert abs(float(le.item()) - float(lp.item())) < 1e-4
    fe, fp = dict(tree_flatten(ge)), dict(tree_flatten(gp))
    for k in fe:
        diff = float(mx.max(mx.abs(fe[k] - fp[k])).item())
        assert diff < 1e-4, f"{k}: max_abs_diff={diff:.3e}"


def test_fuse_idempotent_rerun_and_lora_edge_guards(tmp_path: Path):
    import mlx.optimizers as optim
    from locals.inkling_tune import fuse as fuse_mod
    from locals.inkling_tune.lora import LEN_BUCKETS, pick_bucket, save_optimizer_state

    # pick_bucket rounds past buckets[-1] to 512-token multiples.
    assert pick_bucket(2100, LEN_BUCKETS) == 2560
    assert pick_bucket(2048, LEN_BUCKETS) == 2048

    # Uninitialized AdamW optimizer (only step/learning_rate) must NOT write a broken 2-key file.
    opt = optim.AdamW(learning_rate=1e-3, bias_correction=True)
    assert save_optimizer_state(tmp_path / "opt_empty", opt) is None
    assert not (tmp_path / "opt_empty" / "optimizer.safetensors").exists()

    # Re-fusing into an existing fused output directory succeeds (idempotent).
    base_model = _make_tiny_model(seed=161, dtype=mx.bfloat16, quantized=True)
    base_dir = _save_tiny_model(base_model, tmp_path / "base", quantized=True)
    lora_model = _load_tiny_model(base_dir)
    cfg = LoraConfig(rank=4, alpha=8.0, layers="all", targets=("attn", "router"))
    apply_lora(lora_model, cfg)
    _randomize_lora_b(lora_model, seed=162, scale=0.04)
    ad = tmp_path / "ad"
    save_adapter(ad, lora_model, cfg)
    out = tmp_path / "fused_idem"
    rep1 = fuse_mod.fuse_adapter(base_dir, ad, out, verify_samples=1, link=True)
    rep2 = fuse_mod.fuse_adapter(base_dir, ad, out, verify_samples=1, link=True)
    assert rep1["parity"]["rel_l2"] < 0.15
    assert rep2["parity"]["rel_l2"] < 0.15

    # Un-fused dir containing non-symlink base files is still rejected.
    bad_out = tmp_path / "bad_out"
    bad_out.mkdir()
    (bad_out / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-symlink files matching base"):
        fuse_mod.fuse_adapter(base_dir, ad, bad_out, verify_samples=0, link=True)


def test_resume_run_fingerprint_mismatch_fails_closed(tmp_path: Path):
    sft = pytest.importorskip("locals.inkling_tune.sft")
    dpo = pytest.importorskip("locals.inkling_tune.dpo")

    base_model = _make_tiny_model(seed=171, dtype=mx.bfloat16, quantized=True)
    base_dir = _save_tiny_model(base_model, tmp_path / "base", quantized=True)
    (base_dir / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.role }}: {{ m.content }} {% endfor %}",
        encoding="utf-8",
    )
    tok_cfg_path = base_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    tok_cfg["chat_template"] = (base_dir / "chat_template.jinja").read_text(encoding="utf-8")
    tok_cfg_path.write_text(json.dumps(tok_cfg) + "\n", encoding="utf-8")
    d1 = _write_jsonl(
        tmp_path / "sft1.jsonl",
        [json.dumps({"id": f"s{i}", "messages": [{"role": "user", "content": f"t{i}"}, {"role": "assistant", "content": f"t{i+1}"}]}) for i in range(4)],
    )
    d2 = _write_jsonl(
        tmp_path / "sft2.jsonl",
        [json.dumps({"id": f"s{i}", "messages": [{"role": "user", "content": f"t{i+10}"}, {"role": "assistant", "content": f"t{i+11}"}]}) for i in range(4)],
    )
    sft_out = tmp_path / "sft_fp"
    assert sft.main(["--model", str(base_dir), "--data", str(d1), "--out", str(sft_out), "--rank", "4", "--alpha", "8", "--targets", "attn,router", "--max-steps", "1", "--grad-accum", "2", "--no-compile"]) == 0
    with pytest.raises(ValueError, match="run_fingerprint mismatch"):
        sft.main(["--model", str(base_dir), "--data", str(d2), "--out", str(sft_out), "--max-steps", "2", "--grad-accum", "2", "--no-compile", "--resume"])

    dd = _write_jsonl(
        tmp_path / "dpo1.jsonl",
        [json.dumps({"id": f"d{i}", "prompt_messages": [{"role": "user", "content": f"t{i}"}], "chosen_content": f"t{i+1}", "rejected_content": f"t{i+2}"}) for i in range(4)],
    )
    dpo_out = tmp_path / "dpo_fp"
    assert dpo.main(["--model", str(base_dir), "--data", str(dd), "--out", str(dpo_out), "--loss-type", "dpo_norm", "--beta", "1.0", "--rank", "4", "--alpha", "8", "--targets", "attn,router", "--max-steps", "1", "--grad-accum", "2", "--no-compile"]) == 0
    with pytest.raises(ValueError, match="loss_type mismatch"):
        dpo.main(["--model", str(base_dir), "--data", str(dd), "--out", str(dpo_out), "--loss-type", "dpo", "--max-steps", "2", "--grad-accum", "2", "--no-compile", "--resume"])
