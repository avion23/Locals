"""LoRA attachment, checkpointed forward, chunked logprobs, and atomic adapter I/O for Inkling 2 Loop."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.utils as mlx_utils
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

from ..models import register as register_models
from ..models import inkling2_loop as ink

VALID_TARGETS: frozenset[str] = frozenset({"attn", "message_gate", "router", "experts"})
_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "r_proj")
_MSG_GATE_NAMES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
_MSG_GATE_PROJS = ("down_proj", "forget_gate_proj", "message_gate_proj")
_EXPERT_PROJS = ("gate_up_proj", "down_proj")

LEN_BUCKETS: tuple[int, ...] = (64, 128, 256, 384, 512, 768, 1024, 1536, 2048)
ACT_BUCKETS: tuple[int, ...] = (32, 64, 128, 256, 512, 1024, 1536, 2048)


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
    vocab_chunk_tokens: int = 512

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


class _FastLoRALinear(LoRALinear):
    """LoRALinear keeping FP32 master weights while running low-rank matmuls in activation dtype."""

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)
        x_d = self.dropout(x)
        la = self.lora_a.astype(x_d.dtype) if self.lora_a.dtype != x_d.dtype else self.lora_a
        lb = self.lora_b.astype(x_d.dtype) if self.lora_b.dtype != x_d.dtype else self.lora_b
        z = (x_d @ la) @ lb
        return y + (self.scale * z).astype(y.dtype)

    @classmethod
    def from_base(cls, linear: Any, r: int = 8, dropout: float = 0.0, scale: float = 20.0) -> "_FastLoRALinear":
        base = LoRALinear.from_base(linear, r=r, dropout=dropout, scale=scale)
        base.__class__ = cls
        return base


class _MessageGateLoRALinear(_FastLoRALinear):
    """LoRALinear exposing ``.weight`` so Inkling's MessageGate.down_proj dtype lookup works unmodified."""

    @property
    def weight(self) -> mx.array:
        return self.linear.weight

    @classmethod
    def from_base(cls, linear: Any, r: int = 8, dropout: float = 0.0, scale: float = 20.0) -> "_MessageGateLoRALinear":
        base = LoRALinear.from_base(linear, r=r, dropout=dropout, scale=scale)
        base.__class__ = cls
        return base


class _LoRARouter(nn.Module):
    """FP32 LoRA adapter on Inkling's MoE router; keeps weight and e_score_correction_bias frozen."""

    def __init__(self, router: ink.Router, r: int, scale: float) -> None:
        super().__init__()
        out_dims, in_dims = router.weight.shape
        self.top_k = router.top_k
        self.route_scale = router.route_scale
        self.scale = float(scale)
        self.weight = router.weight.astype(mx.float32)
        self.e_score_correction_bias = router.e_score_correction_bias.astype(mx.float32)
        init_scale = 1.0 / math.sqrt(in_dims)
        self.lora_a = mx.random.uniform(low=-init_scale, high=init_scale, shape=(in_dims, r)).astype(mx.float32)
        self.lora_b = mx.zeros(shape=(r, out_dims), dtype=mx.float32)
        self.freeze(keys=["weight", "e_score_correction_bias"])

    def __call__(self, x: mx.array):
        x_f32 = x.astype(mx.float32)
        logits = x_f32 @ self.weight.T + self.scale * ((x_f32 @ self.lora_a) @ self.lora_b)
        scores = mx.sigmoid(logits)
        k = self.top_k
        inds = mx.stop_gradient(
            mx.argpartition(-(scores + self.e_score_correction_bias), kth=k - 1, axis=-1)[..., :k]
        )
        weights = mx.take_along_axis(scores, inds, axis=-1)
        return inds, weights / (weights.sum(axis=-1, keepdims=True) + ink.ROUTER_EPS) * self.route_scale


def _wrap_linear(parent: Any, attr: str, cfg: LoraConfig, *, expose_weight: bool = False) -> bool:
    mod = getattr(parent, attr)
    if isinstance(mod, LoRALinear):
        return False
    cls = _MessageGateLoRALinear if expose_weight else _FastLoRALinear
    wrapped = cls.from_base(mod, r=cfg.rank, dropout=cfg.dropout, scale=cfg.alpha / cfg.rank)
    setattr(parent, attr, wrapped)
    return True


def _wrap_router(parent: Any, attr: str, cfg: LoraConfig) -> bool:
    mod = getattr(parent, attr)
    if isinstance(mod, _LoRARouter):
        return False
    if mod.weight.dtype != mx.float32 or mod.e_score_correction_bias.dtype != mx.float32:
        raise ValueError(
            f"router must stay float32 (weight={mod.weight.dtype}, bias={mod.e_score_correction_bias.dtype})"
        )
    wrapped = _LoRARouter(mod, r=cfg.rank, scale=cfg.alpha / cfg.rank)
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
            if _wrap_router(layer.mlp, "gate", cfg):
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


def pick_bucket(length: int, buckets: Sequence[int]) -> int:
    for b in buckets:
        if length <= b:
            return b
    # Round past buckets[-1] to 512-token multiples to bound mx.compile shape churn.
    return ((int(length) + 511) // 512) * 512


def resolve_checkpoint_every(spec: str | int, total_tokens: int, default_on: bool = True) -> int:
    if isinstance(spec, int) and not isinstance(spec, bool):
        if spec < 0:
            raise ValueError(f"checkpoint_every must be >= 0, got {spec}")
        return spec
    text = str(spec).strip().lower()
    if text == "auto":
        if not default_on:
            return 0
        if total_tokens <= 512:
            return 0
        if total_tokens <= 1024:
            return 2
        return 1
    val = int(text)
    if val < 0:
        raise ValueError(f"checkpoint_every must be >= 0 or 'auto', got {spec!r}")
    return val


def pad_sequence_batch(
    examples: Sequence[tuple[list[int], list[int]]],
    *,
    len_bucket: Optional[int] = None,
    act_bucket: Optional[int] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, int]:
    """Right-pad a batch of (input_ids, loss_mask) examples and pack supervised positions."""
    batch_size = len(examples)
    if batch_size <= 0:
        raise ValueError("examples must not be empty")
    raw_max_len = max(len(ids) for ids, _ in examples)
    pad_len = len_bucket if len_bucket is not None else raw_max_len
    if pad_len < raw_max_len:
        raise ValueError(f"len_bucket={pad_len} < max example length={raw_max_len}")

    ids_np = np.zeros((batch_size, pad_len), dtype=np.int32)
    mask_np = np.zeros((batch_size, pad_len), dtype=np.float32)
    active_positions: list[int] = []
    shift_len = pad_len - 1
    for row, (ids, mask) in enumerate(examples):
        n = len(ids)
        ids_np[row, :n] = ids
        mask_np[row, :n] = mask
        base = row * shift_len
        for pos in range(1, n):
            if mask[pos]:
                active_positions.append(base + (pos - 1))

    n_active = len(active_positions)
    pad_act = act_bucket if act_bucket is not None else max(1, n_active)
    if pad_act < n_active:
        raise ValueError(f"act_bucket={pad_act} < active token count={n_active}")

    act_idx_np = np.zeros((pad_act,), dtype=np.int32)
    act_mask_np = np.zeros((pad_act,), dtype=np.float32)
    if n_active > 0:
        act_idx_np[:n_active] = active_positions
        act_mask_np[:n_active] = 1.0
    return (
        mx.array(ids_np, dtype=mx.int32),
        mx.array(mask_np, dtype=mx.float32),
        mx.array(act_idx_np, dtype=mx.int32),
        mx.array(act_mask_np, dtype=mx.float32),
        n_active,
    )


def _call_layer(
    layer: ink.DecoderLayer,
    h: mx.array,
    blocks: Optional[mx.array],
    messages: Optional[mx.array],
    grad_checkpoint: bool,
) -> tuple[mx.array, mx.array]:
    if not grad_checkpoint:
        return layer(h, blocks, None, None, None, messages)
    # mx.checkpoint only differentiates explicit arguments, so pass trainable params in (like mlx_lm.tuner.trainer.grad_checkpoint).
    params = layer.trainable_parameters()
    if blocks is None:
        if messages is None:
            def fn_nb(p: dict[str, Any], x: mx.array) -> tuple[mx.array, mx.array]:
                if p:
                    layer.update(p)
                return layer(x, None, None, None, None, None)
            return mx.checkpoint(fn_nb)(params, h)

        def fn_nb_msg(p: dict[str, Any], x: mx.array, m: mx.array) -> tuple[mx.array, mx.array]:
            if p:
                layer.update(p)
            return layer(x, None, None, None, None, m)
        return mx.checkpoint(fn_nb_msg)(params, h, messages)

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
    checkpoint_every: Optional[int] = None,
) -> mx.array:
    """Run Inkling TextModel forward returning final normalized hidden states [B, L, D] before lm_head."""
    ckpt_every = checkpoint_every if checkpoint_every is not None else (1 if grad_checkpoint else 0)
    text = model.model.language_model
    h = text.embed(input_ids)
    dtype = h.dtype
    core = text.args.loop_core
    visit = [0]

    def run_layers(
        layers: list[ink.DecoderLayer],
        cur_h: mx.array,
        cur_blocks: Optional[mx.array],
        bank: Optional[tuple[mx.array, mx.array]] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        for i, layer in enumerate(layers):
            messages = None if bank is None else ink.depth_attention(*bank, text.message_input.query[i])
            do_ckpt = ckpt_every > 0 and (visit[0] % ckpt_every == 0)
            visit[0] += 1
            cur_h, cur_blocks = _call_layer(layer, cur_h, cur_blocks, messages, do_ckpt)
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


def _softcap_logits_unpadded(args: ink.ModelArgs, raw_logits: mx.array) -> mx.array:
    cap = args.text.final_logit_softcapping
    unpadded = args.text.unpadded_vocab_size
    logits = raw_logits[..., :unpadded].astype(mx.float32)
    return mx.tanh(logits / cap) * cap


def chunked_sequence_logprobs(
    model: ink.Model,
    input_ids: mx.array,
    loss_mask: mx.array,
    grad_checkpoint: bool = True,
    chunk_tokens: int = 512,
    *,
    checkpoint_every: Optional[int] = None,
    active_idx: Optional[mx.array] = None,
    active_mask: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """Compute (masked_logprob_sum, masked_token_count) with chunked FP32 lm_head + softcap."""
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    if input_ids.ndim != 2 or loss_mask.shape != input_ids.shape:
        raise ValueError(f"expected matching 2D input_ids and loss_mask, got {input_ids.shape} vs {loss_mask.shape}")
    if input_ids.shape[1] < 2:
        raise ValueError(f"sequence length must be >= 2 for next-token logprobs, got {input_ids.shape[1]}")

    h = forward_checkpointed(
        model,
        input_ids[:, :-1],
        grad_checkpoint=grad_checkpoint,
        checkpoint_every=checkpoint_every,
    )
    targets = input_ids[:, 1:]

    if active_idx is not None:
        h_act = h.reshape(-1, h.shape[-1])[active_idx]
        t_act = targets.reshape(-1)[active_idx]
        m_act = active_mask.astype(mx.float32) if active_mask is not None else mx.ones((t_act.shape[0],), dtype=mx.float32)
        n_act = h_act.shape[0]
        logp_sum = mx.array(0.0, dtype=mx.float32)
        tok_count = mx.array(0.0, dtype=mx.float32)
        for start in range(0, n_act, chunk_tokens):
            end = min(start + chunk_tokens, n_act)
            logits = _softcap_logits_unpadded(model.args, model.lm_head(h_act[start:end]))
            lse = mx.logsumexp(logits, axis=-1)
            tgt_logits = mx.take_along_axis(logits, t_act[start:end, None], axis=-1).squeeze(-1)
            m = m_act[start:end]
            logp_sum = logp_sum + ((tgt_logits - lse) * m).sum()
            tok_count = tok_count + m.sum()
        return logp_sum, tok_count

    mask = loss_mask[:, 1:].astype(mx.float32)
    seq_len = h.shape[1]

    logp_sum = mx.array(0.0, dtype=mx.float32)
    tok_count = mx.array(0.0, dtype=mx.float32)
    for start in range(0, seq_len, chunk_tokens):
        end = min(start + chunk_tokens, seq_len)
        logits = _softcap_logits_unpadded(model.args, model.lm_head(h[:, start:end]))
        lse = mx.logsumexp(logits, axis=-1)
        tgt_logits = mx.take_along_axis(logits, targets[:, start:end, None], axis=-1).squeeze(-1)
        m = mask[:, start:end]
        logp_sum = logp_sum + ((tgt_logits - lse) * m).sum()
        tok_count = tok_count + m.sum()
    return logp_sum, tok_count


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    return sha256_file(path)


def fsync_file(path: Path) -> None:
    with path.open("rb") as f:
        os.fsync(f.fileno())


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def cast_tree_fp32(tree: Any) -> Any:
    return tree_map(
        lambda x: (x.astype(mx.float32) if isinstance(x, mx.array) and x.dtype != mx.float32 else x),
        tree,
    )


def save_optimizer_state(dest: Path, optimizer: Any) -> Optional[str]:
    """Atomically write optimizer.safetensors and return its SHA-256 (or None if uninitialized)."""
    dest.mkdir(parents=True, exist_ok=True)
    items = tree_flatten(optimizer.state)
    tensors = {k: v for k, v in items if isinstance(v, mx.array)}
    if not tensors or set(tensors) <= {"step", "learning_rate"}:
        return None
    opt_path = dest / "optimizer.safetensors"
    opt_tmp = dest / "optimizer.tmp.safetensors"
    mx.save_safetensors(str(opt_tmp), tensors)
    fsync_file(opt_tmp)
    os.replace(opt_tmp, opt_path)
    return sha256_file(opt_path)


def load_optimizer_state(
    resume_dir: Path,
    optimizer: Any,
    model: ink.Model,
    *,
    expected_sha256: Optional[str] = None,
) -> bool:
    opt_path = resume_dir / "optimizer.safetensors"
    if not opt_path.is_file():
        if expected_sha256:
            raise FileNotFoundError(f"missing optimizer state expected by adapter_config.json: {opt_path}")
        return False
    if expected_sha256:
        actual_sha = sha256_file(opt_path)
        if actual_sha != expected_sha256:
            raise ValueError(
                f"{opt_path}: optimizer SHA-256 mismatch (expected {expected_sha256}, got {actual_sha})"
            )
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


def save_adapter(
    out_dir: str | Path,
    model: ink.Model,
    cfg: LoraConfig,
    extra_meta: Optional[dict[str, Any]] = None,
    *,
    optimizer: Any = None,
) -> dict[str, Any]:
    """Atomically write optional optimizer state, adapter weights, and SHA-256 verified adapter_config.json."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    items = tree_flatten(model.trainable_parameters())
    if not items:
        raise ValueError("model has no trainable parameters to save")
    tensors = {k: v for k, v in items}
    param_count = int(sum(v.size for v in tensors.values()))

    merged_extra: dict[str, Any] = dict(extra_meta or {})
    if optimizer is not None:
        opt_sha = save_optimizer_state(dest, optimizer)
        if opt_sha is not None:
            merged_extra["optimizer_sha256"] = opt_sha

    weights_path = dest / "adapters.safetensors"
    weights_tmp = dest / "adapters.tmp.safetensors"
    mx.save_safetensors(str(weights_tmp), tensors)
    fsync_file(weights_tmp)
    os.replace(weights_tmp, weights_path)

    sha = sha256_file(weights_path)
    meta: dict[str, Any] = {
        "lora_config": asdict(cfg),
        "adapters_sha256": sha,
        "param_count": param_count,
        "extra": merged_extra,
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
    has_lora = any(isinstance(m, (LoRALinear, LoRASwitchLinear, _LoRARouter)) for _, m in model.named_modules())
    if not has_lora:
        apply_lora(model, cfg)
    weights = mx.load(str(weights_path))
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{weights_path}: expected non-empty tensor dict")
    _validate_adapter_keys(model, weights, weights_path)
    model.load_weights(list(weights.items()), strict=False)
    return meta
