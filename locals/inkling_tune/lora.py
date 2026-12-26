"""LoRA attachment, checkpointed forward, chunked logprobs, and atomic adapter I/O for Inkling 2 Loop."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx_lm.utils as mlx_utils
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

from ..models import register as register_models
from ..models import inkling2_loop as ink

VALID_TARGETS: frozenset[str] = frozenset({"attn", "message_gate", "router", "experts"})
_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "r_proj")
_MSG_GATE_NAMES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
_MSG_GATE_PROJS = ("down_proj", "forget_gate_proj", "message_gate_proj")
_EXPERT_PROJS = ("gate_up_proj", "down_proj")


@dataclass
class LoraConfig:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    layers: str = "all"
    targets: tuple[str, ...] = ("attn", "message_gate", "router")
    expert_rank: int = 8
    expert_alpha: float = 16.0
    grad_checkpoint: bool = True
    vocab_chunk_tokens: int = 256

    def __post_init__(self) -> None:
        self.targets = tuple(self.targets)
        if not self.targets:
            raise ValueError("LoraConfig.targets must not be empty")
        unknown = set(self.targets) - VALID_TARGETS
        if unknown:
            raise ValueError(f"unknown LoRA target(s): {sorted(unknown)}; expected subset of {sorted(VALID_TARGETS)}")
        if self.rank <= 0 or self.alpha <= 0.0:
            raise ValueError("rank and alpha must be positive")
        if "experts" in self.targets and (self.expert_rank <= 0 or self.expert_alpha <= 0.0):
            raise ValueError("expert_rank and expert_alpha must be positive when targeting experts")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.dropout > 0.0 and self.grad_checkpoint:
            raise ValueError(
                "dropout > 0.0 is unsupported with grad_checkpoint=True "
                "(MLX mx.checkpoint does not save RNG state); set --dropout 0 or --no-grad-checkpoint"
            )
        if self.vocab_chunk_tokens <= 0:
            raise ValueError(f"vocab_chunk_tokens must be positive, got {self.vocab_chunk_tokens}")


def parse_layer_spec(spec: str, num_layers: int) -> list[int]:
    """Parse 'all', '6-23', or '0,2,5-8' into a sorted unique list of layer indices."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    text = spec.strip().lower()
    if text == "all":
        return list(range(num_layers))
    if not text:
        raise ValueError("layer spec must not be empty")
    indices: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"empty segment in layer spec: {spec!r}")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"invalid range {token!r} in layer spec: {spec!r}")
            lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            if lo > hi or lo < 0 or hi >= num_layers:
                raise ValueError(f"range {token!r} out of bounds for {num_layers} layers")
            indices.update(range(lo, hi + 1))
        else:
            if not token.isdigit():
                raise ValueError(f"invalid index {token!r} in layer spec: {spec!r}")
            idx = int(token)
            if idx < 0 or idx >= num_layers:
                raise ValueError(f"layer index {idx} out of bounds for {num_layers} layers")
            indices.add(idx)
    return sorted(indices)


def load_inkling_for_training(model_path: str | Path) -> tuple[ink.Model, Any, dict[str, Any]]:
    """Load an Inkling 2 Loop checkpoint without fused inference patches or the MTP drafter."""
    register_models()
    path = Path(model_path)
    prev_draft = os.environ.get("LOCALS_INKLING_DRAFT")
    os.environ["LOCALS_INKLING_DRAFT"] = "0"
    try:
        model, config = mlx_utils.load_model(path, lazy=False)
        tokenizer = mlx_utils.load_tokenizer(path)
    finally:
        if prev_draft is None:
            os.environ.pop("LOCALS_INKLING_DRAFT", None)
        else:
            os.environ["LOCALS_INKLING_DRAFT"] = prev_draft

    if not isinstance(model, ink.Model):
        raise TypeError(f"expected inkling2_loop.Model from {path}, got {type(model).__module__}.{type(model).__name__}")
    if "mtp" in model:
        raise RuntimeError(f"MTP drafter was unexpectedly loaded for {path}")
    return model, tokenizer, config


class _MessageGateLoRALinear(LoRALinear):
    """LoRALinear exposing ``.weight`` so Inkling's MessageGate.down_proj dtype lookup works unmodified."""

    @property
    def weight(self) -> mx.array:
        return self.linear.weight

    @classmethod
    def from_base(cls, linear: Any, r: int = 8, dropout: float = 0.0, scale: float = 20.0) -> "_MessageGateLoRALinear":
        base = LoRALinear.from_base(linear, r=r, dropout=dropout, scale=scale)
        base.__class__ = cls
        return base


def _wrap_linear(parent: Any, attr: str, cfg: LoraConfig, *, expose_weight: bool = False) -> bool:
    mod = getattr(parent, attr)
    if isinstance(mod, LoRALinear):
        return False
    cls = _MessageGateLoRALinear if expose_weight else LoRALinear
    wrapped = cls.from_base(mod, r=cfg.rank, dropout=cfg.dropout, scale=cfg.alpha / cfg.rank)
    setattr(parent, attr, wrapped)
    return True


def _wrap_switch_linear(parent: Any, attr: str, cfg: LoraConfig) -> bool:
    mod = getattr(parent, attr)
    if isinstance(mod, LoRASwitchLinear):
        return False
    wrapped = LoRASwitchLinear.from_base(
        mod,
        r=cfg.expert_rank,
        dropout=cfg.dropout,
        scale=cfg.expert_alpha / cfg.expert_rank,
    )
    setattr(parent, attr, wrapped)
    return True


def apply_lora(model: ink.Model, cfg: LoraConfig) -> dict[str, int]:
    """Freeze base weights and attach requested LoRA / router adapters in place."""
    if not isinstance(model, ink.Model):
        raise TypeError(f"expected inkling2_loop.Model, got {type(model).__name__}")
    model.freeze()
    targets = set(cfg.targets)
    layer_indices = parse_layer_spec(cfg.layers, len(model.layers))
    lora_scale_modules = 0
    router_modules = 0
    expert_lora_modules = 0

    for layer_idx in layer_indices:
        layer = model.layers[layer_idx]
        if "attn" in targets:
            for proj in _ATTN_PROJS:
                if _wrap_linear(layer.self_attn, proj, cfg):
                    lora_scale_modules += 1
        if "message_gate" in targets:
            for gate_name in _MSG_GATE_NAMES:
                gate = getattr(layer, gate_name, None)
                if gate is None:
                    continue
                for proj in _MSG_GATE_PROJS:
                    if _wrap_linear(gate, proj, cfg, expose_weight=(proj == "down_proj")):
                        lora_scale_modules += 1
        if "router" in targets:
            router = layer.mlp.gate
            if router.weight.dtype != mx.float32 or router.e_score_correction_bias.dtype != mx.float32:
                raise ValueError(
                    f"layer {layer_idx} router must stay float32 "
                    f"(weight={router.weight.dtype}, bias={router.e_score_correction_bias.dtype})"
                )
            router.unfreeze(keys=["weight", "e_score_correction_bias"])
            router_modules += 1
        if "experts" in targets:
            for proj in _EXPERT_PROJS:
                if _wrap_switch_linear(layer.mlp.experts, proj, cfg):
                    expert_lora_modules += 1

    trainable_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    total_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    if trainable_params <= 0:
        raise ValueError(f"apply_lora produced 0 trainable parameters (layers={cfg.layers!r}, targets={cfg.targets!r})")
    return {
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "lora_modules": lora_scale_modules,
        "router_modules": router_modules,
        "expert_lora_modules": expert_lora_modules,
    }


def _call_layer(
    layer: ink.DecoderLayer,
    h: mx.array,
    blocks: Optional[mx.array],
    messages: Optional[mx.array],
    grad_checkpoint: bool,
) -> tuple[mx.array, mx.array]:
    if not grad_checkpoint or blocks is None:
        return layer(h, blocks, None, None, None, messages)
    # mx.checkpoint only differentiates explicit arguments, so pass trainable params in (like mlx_lm.tuner.trainer.grad_checkpoint).
    params = layer.trainable_parameters()
    if messages is None:
        def fn(p: dict[str, Any], x: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
            if p:
                layer.update(p)
            return layer(x, b, None, None, None, None)
        return mx.checkpoint(fn)(params, h, blocks)

    def fn_msg(p: dict[str, Any], x: mx.array, b: mx.array, m: mx.array) -> tuple[mx.array, mx.array]:
        if p:
            layer.update(p)
        return layer(x, b, None, None, None, m)
    return mx.checkpoint(fn_msg)(params, h, blocks, messages)


def forward_checkpointed(
    model: ink.Model,
    input_ids: mx.array,
    grad_checkpoint: bool = True,
) -> mx.array:
    """Run Inkling TextModel forward returning final normalized hidden states [B, L, D] before lm_head."""
    text = model.model.language_model
    h = text.embed(input_ids)
    dtype = h.dtype
    core = text.args.loop_core

    def run_layers(
        layers: list[ink.DecoderLayer],
        cur_h: mx.array,
        cur_blocks: Optional[mx.array],
        bank: Optional[tuple[mx.array, mx.array]] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        for i, layer in enumerate(layers):
            messages = None if bank is None else ink.depth_attention(*bank, text.message_input.query[i])
            cur_h, cur_blocks = _call_layer(layer, cur_h, cur_blocks, messages, grad_checkpoint)
        return cur_h, cur_blocks

    # BF16 start_h fan-out across loop passes rounds per checkpoint boundary (~1 BF16 ULP).
    start_h, start_blocks = run_layers(text.layers[: core.start], h, None)
    h, blocks = start_h, start_blocks
    for loop_pass in range(text.args.loop_passes if len(core) else 0):
        bank = None
        if loop_pass > 0:
            first = (0 if start_blocks is None else start_blocks.shape[0]) + 1
            bank = (blocks[first:], ink.rms(h.astype(mx.float32)))
            h, blocks = start_h, start_blocks
        h, blocks = run_layers(text.layers[core.start : core.stop], h, blocks, bank)
    h, blocks = run_layers(text.layers[core.stop :], h, blocks)
    h = text.final_input(blocks, ink.rms(h.astype(mx.float32)))[..., 0, :]
    return text.norm(h).astype(dtype)


def chunked_sequence_logprobs(
    model: ink.Model,
    input_ids: mx.array,
    loss_mask: mx.array,
    grad_checkpoint: bool = True,
    chunk_tokens: int = 256,
) -> tuple[mx.array, mx.array]:
    """Compute (masked_logprob_sum, masked_token_count) with chunked FP32 lm_head + softcap."""
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    if input_ids.ndim != 2 or loss_mask.shape != input_ids.shape:
        raise ValueError(f"expected matching 2D input_ids and loss_mask, got {input_ids.shape} vs {loss_mask.shape}")
    if input_ids.shape[1] < 2:
        raise ValueError(f"sequence length must be >= 2 for next-token logprobs, got {input_ids.shape[1]}")

    h = forward_checkpointed(model, input_ids[:, :-1], grad_checkpoint=grad_checkpoint)
    targets = input_ids[:, 1:]
    mask = loss_mask[:, 1:].astype(mx.float32)
    seq_len = h.shape[1]

    logp_sum = mx.array(0.0, dtype=mx.float32)
    tok_count = mx.array(0.0, dtype=mx.float32)
    for start in range(0, seq_len, chunk_tokens):
        end = min(start + chunk_tokens, seq_len)
        logits = ink.post_logits(model.args, model.lm_head(h[:, start:end]))
        lse = mx.logsumexp(logits, axis=-1)
        tgt_logits = mx.take_along_axis(logits, targets[:, start:end, None], axis=-1).squeeze(-1)
        m = mask[:, start:end]
        logp_sum = logp_sum + ((tgt_logits - lse) * m).sum()
        tok_count = tok_count + m.sum()
    return logp_sum, tok_count


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_file(path: Path) -> None:
    with path.open("rb") as f:
        os.fsync(f.fileno())


def save_adapter(
    out_dir: str | Path,
    model: ink.Model,
    cfg: LoraConfig,
    extra_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Atomically write trainable adapter weights and SHA-256 verified adapter_config.json."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    items = tree_flatten(model.trainable_parameters())
    if not items:
        raise ValueError("model has no trainable parameters to save")
    tensors = {k: v for k, v in items}
    param_count = int(sum(v.size for v in tensors.values()))

    weights_path = dest / "adapters.safetensors"
    weights_tmp = dest / "adapters.tmp.safetensors"
    mx.save_safetensors(str(weights_tmp), tensors)
    _fsync_file(weights_tmp)
    os.replace(weights_tmp, weights_path)

    sha = _sha256_file(weights_path)
    meta: dict[str, Any] = {
        "lora_config": asdict(cfg),
        "adapters_sha256": sha,
        "param_count": param_count,
        "extra": extra_meta or {},
    }
    cfg_path = dest / "adapter_config.json"
    cfg_tmp = dest / "adapter_config.json.tmp"
    with cfg_tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(cfg_tmp, cfg_path)
    return meta


def lora_config_from_meta(meta: dict[str, Any], adapter_dir: str | Path) -> LoraConfig:
    raw_cfg = meta.get("lora_config")
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"{adapter_dir}: missing lora_config in adapter_config.json")
    return LoraConfig(
        rank=raw_cfg["rank"],
        alpha=raw_cfg["alpha"],
        dropout=raw_cfg["dropout"],
        layers=raw_cfg["layers"],
        targets=tuple(raw_cfg["targets"]),
        expert_rank=raw_cfg["expert_rank"],
        expert_alpha=raw_cfg["expert_alpha"],
        grad_checkpoint=raw_cfg["grad_checkpoint"],
        vocab_chunk_tokens=raw_cfg["vocab_chunk_tokens"],
    )


def verify_lora_config_match(saved: LoraConfig, requested: LoraConfig, context: str) -> None:
    """Refuse incompatible LoRA structure/scaling settings when loading an existing adapter."""
    mismatches: list[str] = []
    for field in ("rank", "alpha", "layers", "targets", "expert_rank", "expert_alpha"):
        sv = getattr(saved, field)
        rv = getattr(requested, field)
        if field == "targets":
            sv, rv = tuple(sorted(sv)), tuple(sorted(rv))
        if sv != rv:
            mismatches.append(f"{field}: saved={sv!r} vs requested={rv!r}")
    if mismatches:
        raise ValueError(f"{context}: lora_config mismatch ({', '.join(mismatches)})")


def _validate_adapter_keys(model: ink.Model, weights: dict[str, mx.array], weights_path: Path) -> None:
    expected_keys = {k for k, _ in tree_flatten(model.trainable_parameters())}
    actual_keys = set(weights.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValueError(
            f"{weights_path}: adapter key mismatch "
            f"(missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)}))"
        )


def _read_adapter_meta(adapter_dir: Path) -> tuple[dict[str, Any], Path]:
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapters.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing adapter config: {cfg_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing adapter weights: {weights_path}")
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    expected_sha = meta.get("adapters_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise ValueError(f"{cfg_path}: missing adapters_sha256")
    actual_sha = _sha256_file(weights_path)
    if actual_sha != expected_sha:
        raise ValueError(f"{weights_path}: SHA-256 mismatch (expected {expected_sha}, got {actual_sha})")
    return meta, weights_path


def load_adapter(adapter_dir: str | Path, model: ink.Model) -> dict[str, Any]:
    """Verify SHA-256 and exact key set, then load saved adapter tensors into a LoRA-wrapped model."""
    meta, weights_path = _read_adapter_meta(Path(adapter_dir))
    weights = mx.load(str(weights_path))
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{weights_path}: expected non-empty tensor dict")
    _validate_adapter_keys(model, weights, weights_path)
    model.load_weights(list(weights.items()), strict=False)
    return meta


def load_adapter_into_model(model: ink.Model, adapter_dir: str | Path) -> dict[str, Any]:
    """Apply the adapter's LoraConfig (if not yet applied) and load its SHA-256 verified weights."""
    meta, weights_path = _read_adapter_meta(Path(adapter_dir))
    cfg = lora_config_from_meta(meta, adapter_dir)
    has_lora = any(isinstance(m, (LoRALinear, LoRASwitchLinear)) for _, m in model.named_modules())
    if not has_lora:
        apply_lora(model, cfg)
    weights = mx.load(str(weights_path))
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{weights_path}: expected non-empty tensor dict")
    _validate_adapter_keys(model, weights, weights_path)
    model.load_weights(list(weights.items()), strict=False)
    return meta
