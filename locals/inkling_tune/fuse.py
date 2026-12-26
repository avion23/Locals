"""Fuse a trained Inkling 2 Loop LoRA adapter into a standalone model directory.

    python -m locals.inkling_tune.fuse --base ~/models/locals-nvfp4-uncens-fp2 \
        --adapter runs/sft-run/best --out ~/models/locals-nvfp4-tuned
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from ..convert_inkling import nvfp4
from .lora import _read_adapter_meta, load_adapter_into_model, load_inkling_for_training

_META_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "README.md",
)
_DRAFT_FILE = "model-draft.safetensors"
_ADAPTED_PREFIX = "adapted."
_TUNED_SHARD = "model-tuned.safetensors"
_TUNED_SHARD_TMP = "model-tuned.tmp.safetensors"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_existing_fused_dir(out: Path) -> bool:
    if (out / _TUNED_SHARD).is_file():
        return True
    cfg_path = out / "config.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            return isinstance(data, dict) and "tuned_adapter" in data
        except Exception:
            return False
    return False


def _check_out_dir_safe(base: Path, out: Path) -> None:
    if out.resolve() == base.resolve():
        raise ValueError(f"{out} is the base build: give --out a separate directory")
    if out.exists():
        is_fused = _is_existing_fused_dir(out)
        allowed_overwrite = (set(_META_COPY_FILES) | {_TUNED_SHARD}) if is_fused else set()
        own = []
        for f in base.iterdir():
            if f.name in ("config.json", "model.safetensors.index.json") or f.name.startswith("."):
                continue
            dst = out / f.name
            if not dst.exists() or dst.is_symlink():
                continue
            if os.path.samefile(f, dst):
                own.append(f.name)
            elif f.name not in allowed_overwrite:
                own.append(f.name)
        if own:
            raise ValueError(
                f"{out} contains non-symlink files matching base ({', '.join(sorted(own)[:5])}): "
                "give --out a new directory"
            )


def _load_weight_map(base: Path) -> dict[str, str]:
    idx_path = base / "model.safetensors.index.json"
    if idx_path.is_file():
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = data.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError(f"{idx_path}: missing or empty weight_map")
        return {str(k): str(v) for k, v in wm.items()}
    shards = sorted(
        f.name
        for f in base.glob("model*.safetensors")
        if f.name != _DRAFT_FILE and f.is_file()
    )
    if not shards:
        raise FileNotFoundError(f"no model safetensors shards found in {base}")
    wm: dict[str, str] = {}
    for name in shards:
        tensors = mx.load(str(base / name))
        for k in tensors:
            wm[k] = name
    return wm


def _quant_params(config: dict[str, Any], prefix: str, w: mx.array, sc: mx.array) -> tuple[int, int]:
    qcfg = config.get("quantization") or config.get("quantization_config") or {}
    override = qcfg.get(prefix)
    if isinstance(override, dict) and "group_size" in override and "bits" in override:
        return int(override["group_size"]), int(override["bits"])
    group_size = int(qcfg.get("group_size", 64))
    bits = 32 * w.shape[1] // (sc.shape[1] * group_size)
    return group_size, bits


def _group_adapter_tensors(
    tensors: dict[str, mx.array],
) -> tuple[dict[str, tuple[mx.array, mx.array]], dict[str, mx.array]]:
    lora_a: dict[str, mx.array] = {}
    lora_b: dict[str, mx.array] = {}
    direct: dict[str, mx.array] = {}
    for key, val in tensors.items():
        if key.endswith(".lora_a"):
            lora_a[key[: -len(".lora_a")]] = val
        elif key.endswith(".lora_b"):
            lora_b[key[: -len(".lora_b")]] = val
        else:
            direct[key] = val
    only_a = set(lora_a) - set(lora_b)
    only_b = set(lora_b) - set(lora_a)
    if only_a or only_b:
        raise ValueError(f"unpaired LoRA tensors: missing_b={sorted(only_a)}, missing_a={sorted(only_b)}")
    pairs = {prefix: (lora_a[prefix], lora_b[prefix]) for prefix in sorted(lora_a)}
    return pairs, direct


def _link_or_copy(src: Path, dst: Path, *, link: bool) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if link:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def _verify_parity(
    base: Path,
    adapter_dir: Path,
    out: Path,
    *,
    verify_samples: int,
    max_rel_l2: float,
) -> dict[str, Any]:
    """Compare unfused (base + adapter) vs fused logits sequentially to cap peak RAM at ~1x model."""
    unfused, _tok, cfg = load_inkling_for_training(base)
    load_adapter_into_model(unfused, adapter_dir)
    unfused.eval()

    text_cfg = cfg.get("text_config", cfg)
    vocab_limit = int(text_cfg.get("unpadded_vocab_size") or text_cfg["vocab_size"])
    sample_hi = max(2, min(1024, vocab_limit))
    rng = np.random.default_rng(0)

    seqs: list[mx.array] = []
    refs: list[mx.array] = []
    for _ in range(verify_samples):
        seq = rng.integers(1, sample_hi, size=(1, 16), dtype=np.int32)
        ids = mx.array(seq, dtype=mx.int32)
        ref = unfused(ids)[..., :vocab_limit].astype(mx.float32)
        mx.eval(ref)
        seqs.append(ids)
        refs.append(ref)

    del unfused
    mx.clear_cache()

    fused, _tok2, _cfg2 = load_inkling_for_training(out)
    fused.eval()

    max_abs = 0.0
    mean_abs_vals: list[float] = []
    rel_l2_vals: list[float] = []
    for ids, ref in zip(seqs, refs):
        got = fused(ids)[..., :vocab_limit].astype(mx.float32)
        mx.eval(got)
        diff = got - ref
        cur_max = float(mx.abs(diff).max())
        cur_mean = float(mx.abs(diff).mean())
        cur_rel = float(mx.sqrt((diff * diff).sum()) / (mx.sqrt((ref * ref).sum()) + 1e-12))
        max_abs = max(max_abs, cur_max)
        mean_abs_vals.append(cur_mean)
        rel_l2_vals.append(cur_rel)

    del fused, refs, seqs
    mx.clear_cache()

    mean_abs = float(np.mean(mean_abs_vals))
    rel_l2 = float(np.max(rel_l2_vals))
    if not math.isfinite(rel_l2) or rel_l2 >= max_rel_l2:
        raise RuntimeError(
            f"fused parity check failed: max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, "
            f"rel_l2={rel_l2:.6g} >= max_rel_l2={max_rel_l2}"
        )
    return {"max_abs": max_abs, "mean_abs": mean_abs, "rel_l2": rel_l2, "samples": verify_samples}


def fuse_adapter(
    base_dir: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    verify_samples: int = 2,
    link: bool = True,
    atol: Optional[float] = None,
) -> dict[str, Any]:
    """Fuse a SHA-256-verified LoRA/router adapter into a new model directory."""
    base = Path(base_dir).expanduser()
    adapter = Path(adapter_dir).expanduser()
    out = Path(out_dir).expanduser()

    _check_out_dir_safe(base, out)
    base_cfg_path = base / "config.json"
    if not base_cfg_path.is_file():
        raise FileNotFoundError(f"missing base config: {base_cfg_path}")
    base_cfg_sha = _sha256_file(base_cfg_path)
    base_config = json.loads(base_cfg_path.read_text(encoding="utf-8"))

    meta, weights_path = _read_adapter_meta(adapter)
    lora_cfg = meta["lora_config"]
    qcfg = base_config.get("quantization") or base_config.get("quantization_config") or {}
    linear_mode = str(qcfg.get("mode", "affine"))
    targets = set(lora_cfg.get("targets") or ())
    lora_scale = float(lora_cfg["alpha"]) / float(lora_cfg["rank"])
    expert_rank = float(lora_cfg.get("expert_rank", 0))
    expert_scale = (
        float(lora_cfg["expert_alpha"]) / expert_rank
        if ("experts" in targets or expert_rank > 0.0)
        else 0.0
    )

    adapter_tensors = mx.load(str(weights_path))
    if not isinstance(adapter_tensors, dict) or not adapter_tensors:
        raise ValueError(f"{weights_path}: expected non-empty tensor dict")
    lora_pairs, direct_tensors = _group_adapter_tensors(adapter_tensors)

    weight_map = _load_weight_map(base)
    shard_cache: dict[str, dict[str, mx.array]] = {}

    def get_base_tensor(key: str) -> mx.array:
        adapted_key = f"{_ADAPTED_PREFIX}{key}"
        lookup_key = adapted_key if adapted_key in weight_map else key
        shard_name = weight_map.get(lookup_key)
        if shard_name is None:
            raise KeyError(f"base weight key not found in index: {key}")
        if shard_name not in shard_cache:
            shard_cache[shard_name] = mx.load(str(base / shard_name))
        return shard_cache[shard_name][lookup_key]

    tuned: dict[str, mx.array] = {}

    # Preserve pre-existing adapted.* tensors when chaining fuse onto an already-fused checkpoint.
    prior_adapted_keys = [k for k in weight_map if k.startswith(_ADAPTED_PREFIX)]

    for prefix, (la, lb) in lora_pairs.items():
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.scales"
        b_key = f"{prefix}.biases"
        gs_key = f"{prefix}.global_scale"
        if w_key not in weight_map:
            raise KeyError(f"adapted module base weight missing: {w_key}")

        base_w = get_base_tensor(w_key)
        if la.ndim == 2 and lb.ndim == 2:
            # Match mlx_lm.tuner.lora.LoRALinear.fuse(): delta = (scale * lora_b.T) @ lora_a.T
            delta = (lora_scale * lb.astype(mx.float32).T) @ la.astype(mx.float32).T
            if s_key in weight_map and b_key in weight_map and gs_key not in weight_map:
                sc = get_base_tensor(s_key)
                bi = get_base_tensor(b_key)
                group_size, bits = _quant_params(base_config, prefix, base_w, sc)
                w_fp32 = mx.dequantize(base_w, sc, bi, group_size=group_size, bits=bits, mode=linear_mode, dtype=mx.float32)
                w_new = w_fp32 + delta
                wq, sq, bq = mx.quantize(w_new, group_size=group_size, bits=bits, mode=linear_mode)
                sq = sq.astype(sc.dtype)
                bq = bq.astype(bi.dtype)
                mx.eval(wq, sq, bq)
                tuned[w_key] = wq
                tuned[s_key] = sq
                tuned[b_key] = bq
            elif s_key not in weight_map:
                w_new = (base_w.astype(mx.float32) + delta).astype(base_w.dtype)
                mx.eval(w_new)
                tuned[w_key] = w_new
            else:
                raise ValueError(f"unsupported quantized linear format for {prefix}")
        elif la.ndim == 3 and lb.ndim == 3:
            if "experts" not in targets and expert_rank <= 0.0:
                raise ValueError(f"found 3D expert LoRA tensors for {prefix} without expert_rank > 0")
            # Match mlx_lm.tuner.lora.LoRASwitchLinear.fuse(): delta[e] = (scale * lora_b[e]) @ lora_a[e]
            if s_key not in weight_map:
                w_new = base_w.astype(mx.float32) + (expert_scale * lb.astype(mx.float32)) @ la.astype(mx.float32)
                w_new = w_new.astype(base_w.dtype)
                mx.eval(w_new)
                tuned[w_key] = w_new
            else:
                sc = get_base_tensor(s_key)
                num_experts = base_w.shape[0]
                if gs_key in weight_map:
                    gs = get_base_tensor(gs_key)
                    ws, ss, gss = [], [], []
                    for e in range(num_experts):
                        lb_e = lb[e].astype(mx.float32)
                        if float(mx.abs(lb_e).max()) == 0.0:
                            ws.append(base_w[e])
                            ss.append(sc[e])
                            gss.append(gs[e])
                            continue
                        w_e = mx.dequantize(
                            base_w[e],
                            sc[e],
                            None,
                            group_size=16,
                            bits=4,
                            mode="nvfp4",
                            global_scale=gs[e],
                            dtype=mx.float32,
                        )
                        delta_e = (expert_scale * lb_e) @ la[e].astype(mx.float32)
                        w_new_e = w_e + delta_e
                        if float(mx.abs(w_new_e).max()) == 0.0:
                            q_e = mx.zeros_like(base_w[e])
                            s_e = mx.zeros_like(sc[e])
                            g_e = mx.array(0.0, dtype=gs.dtype)
                        else:
                            q_e, s_e, g_e, _rel = nvfp4(w_new_e)
                        mx.eval(q_e, s_e, g_e)
                        ws.append(q_e)
                        ss.append(s_e)
                        gss.append(g_e.astype(gs.dtype))
                    w_out, s_out, g_out = mx.stack(ws), mx.stack(ss), mx.stack(gss).astype(gs.dtype)
                    mx.eval(w_out, s_out, g_out)
                    tuned[w_key] = w_out
                    tuned[s_key] = s_out
                    tuned[gs_key] = g_out
                elif sc.dtype == mx.uint8:
                    ws, ss = [], []
                    for e in range(num_experts):
                        lb_e = lb[e].astype(mx.float32)
                        if float(mx.abs(lb_e).max()) == 0.0:
                            ws.append(base_w[e])
                            ss.append(sc[e])
                            continue
                        w_e = mx.dequantize(
                            base_w[e],
                            sc[e],
                            None,
                            group_size=32,
                            bits=8,
                            mode="mxfp8",
                            dtype=mx.float32,
                        )
                        delta_e = (expert_scale * lb_e) @ la[e].astype(mx.float32)
                        q_e, s_e = mx.quantize(w_e + delta_e, group_size=32, bits=8, mode="mxfp8")
                        s_e = s_e.astype(sc.dtype)
                        mx.eval(q_e, s_e)
                        ws.append(q_e)
                        ss.append(s_e)
                    w_out, s_out = mx.stack(ws), mx.stack(ss)
                    mx.eval(w_out, s_out)
                    tuned[w_key] = w_out
                    tuned[s_key] = s_out
                else:
                    raise ValueError(f"unsupported quantized expert format for {prefix} (scales dtype={sc.dtype})")
        else:
            raise ValueError(f"unexpected LoRA tensor ranks for {prefix}: a={la.shape}, b={lb.shape}")

    for key, val in direct_tensors.items():
        if key not in weight_map:
            raise KeyError(f"direct adapter tensor not found in base model: {key}")
        base_w = get_base_tensor(key)
        if tuple(val.shape) != tuple(base_w.shape):
            raise ValueError(f"shape mismatch for {key}: adapter={val.shape} vs base={base_w.shape}")
        casted = val.astype(base_w.dtype)
        mx.eval(casted)
        tuned[key] = casted

    out.mkdir(parents=True, exist_ok=True)

    # Store tuned tensors under `adapted.` so inkling2_loop.Model.sanitize applies them after all
    # shards load, regardless of mlx_lm.utils.load_model's arbitrary glob.glob order.
    adapted_tuned: dict[str, mx.array] = {}
    for adapted_key in prior_adapted_keys:
        raw_key = adapted_key[len(_ADAPTED_PREFIX) :]
        if raw_key not in tuned:
            adapted_tuned[adapted_key] = get_base_tensor(raw_key)
    for k, v in tuned.items():
        adapted_tuned[f"{_ADAPTED_PREFIX}{k}"] = v
    tuned_path = out / _TUNED_SHARD
    tuned_tmp = out / _TUNED_SHARD_TMP
    mx.save_safetensors(str(tuned_tmp), adapted_tuned, metadata={"format": "mlx"})
    os.replace(tuned_tmp, tuned_path)

    # Keep all untouched base shard links/copies and add `adapted.<key>` entries pointing to model-tuned.safetensors.
    new_weight_map = {k: v for k, v in weight_map.items() if not k.startswith(_ADAPTED_PREFIX)}
    for k in adapted_tuned:
        new_weight_map[k] = _TUNED_SHARD
    untouched_shards = sorted(set(new_weight_map.values()) - {_TUNED_SHARD})
    draft_src = base / _DRAFT_FILE
    keep_symlinks = set(untouched_shards) | ({_DRAFT_FILE} if draft_src.exists() else set())
    for entry in out.iterdir():
        if entry.is_symlink() and entry.name.endswith(".safetensors") and entry.name not in keep_symlinks:
            entry.unlink()
    for shard_name in untouched_shards:
        _link_or_copy(base / shard_name, out / shard_name, link=link)

    # Rewrite index atomically.
    used_shards = sorted(set(new_weight_map.values()))
    total_size = sum((out / s).stat().st_size for s in used_shards)
    index_obj = {
        "metadata": {"total_size": int(total_size)},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    index_path = out / "model.safetensors.index.json"
    index_tmp = out / "model.safetensors.index.json.tmp"
    index_tmp.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    os.replace(index_tmp, index_path)

    # Copy metadata files (unlinking any existing symlink/file first) and link draft shard.
    for fname in _META_COPY_FILES:
        src_f = base / fname
        if src_f.is_file():
            _link_or_copy(src_f, out / fname, link=False)
    if draft_src.exists():
        _link_or_copy(draft_src, out / _DRAFT_FILE, link=link)

    modified_count = len(adapted_tuned)
    # Write config.json LAST so a directory with config.json is complete.
    new_config = dict(base_config)
    new_config["tuned_adapter"] = {
        "base": str(base),
        "adapter_dir": str(adapter),
        "adapters_sha256": meta["adapters_sha256"],
        "lora_config": lora_cfg,
        "modified_tensor_count": modified_count,
    }
    cfg_path = out / "config.json"
    cfg_tmp = out / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(new_config, indent=2) + "\n", encoding="utf-8")
    os.replace(cfg_tmp, cfg_path)

    # Fail closed if base config changed.
    actual_base_sha = _sha256_file(base_cfg_path)
    if actual_base_sha != base_cfg_sha:
        raise RuntimeError(f"base config.json was modified unexpectedly ({base_cfg_sha} != {actual_base_sha})")

    # Free all shard/tuned buffers before loading models for parity check.
    shard_cache.clear()
    tuned.clear()
    adapted_tuned.clear()
    mx.clear_cache()

    eff_tol = (0.35 if "experts" in targets else 0.15) if atol is None else float(atol)
    parity: Optional[dict[str, Any]] = None
    if verify_samples > 0:
        parity = _verify_parity(base, adapter, out, verify_samples=verify_samples, max_rel_l2=eff_tol)

    return {
        "base": str(base),
        "adapter": str(adapter),
        "out": str(out),
        "modified_tensors": modified_count,
        "tuned_shard_bytes": tuned_path.stat().st_size,
        "total_size": int(total_size),
        "base_config_sha256": actual_base_sha,
        "parity": parity,
    }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m locals.inkling_tune.fuse",
        description="Fuse a LoRA/router adapter into a standalone Inkling 2 Loop checkpoint.",
    )
    ap.add_argument("--model", "--base", dest="base", required=True, help="Base Inkling 2 Loop model directory.")
    ap.add_argument("--adapter", required=True, help="Adapter directory (adapter_config.json + adapters.safetensors).")
    ap.add_argument("--out", required=True, help="Output directory for fused checkpoint.")
    ap.add_argument("--verify-samples", type=int, default=2, help="Number of random logit parity checks (0 to skip).")
    ap.add_argument("--no-link", action="store_true", help="Copy untouched shards instead of symlinking.")
    ap.add_argument(
        "--max-rel-l2",
        "--atol",
        dest="atol",
        type=float,
        default=None,
        help="Max allowed relative L2 logit error (default: 0.15, or 0.35 when experts are targeted).",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = fuse_adapter(
            args.base,
            args.adapter,
            args.out,
            verify_samples=args.verify_samples,
            link=not args.no_link,
            atol=args.atol,
        )
    except Exception as exc:
        print(f"fuse: error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
