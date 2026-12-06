"""Model architectures the installed mlx-lm does not have yet.

mlx-lm finds a model's code by importing ``mlx_lm.models.<model_type>``.
``register()`` puts each module here in that place, unless mlx-lm ships its
own: then mlx-lm's stays, so the stock engine (``mlx/<model>``) is still stock
mlx-lm. Locals's fast paths (``fuse.py``) patch either one.

Flint's 4-bit build as Recursive exports it (RecursiveSI/flint-int4, its
weights as bytes: ``defaults.streamed``) loads ``flint_streamed`` instead,
which reads the experts from the weight files as tokens need them (a 16 GB
Mac runs it): ``register()`` also has mlx-lm's ``load_model`` take that
module for such a folder.

LFM3's config.json points transformers' AutoConfig at Liquid's own Python
code, which transformers 5.19 does not have: loading the tokenizer asked in a
terminal whether to run it, and went on without after 15 s. ``register()``
gives transformers a plain config class for such a name instead, so it neither
asks nor runs that code (the tokenizer needs nothing from it).
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

_MODULES = ("flint",  # Recursive's Flint (mlx-lm has it from ml-explore/mlx-lm#1998, unreleased)
            "lfm3",  # Liquid's LFM3 (no mlx-lm release has it yet)
            "inkling2_loop",  # Thinking Machines' Inkling 2 Mini (ml-explore/mlx-lm#2086, a draft)
            "qwen4_moe")  # Alibaba's Qwen4-35B-A3B (no mlx-lm release has it yet)
_CONFIGS = ("lfm3",  # model types whose config.json names remote code for AutoConfig
            "inkling2_loop",  # (transformers 5.19 does not know the type, and says so on every load)
            "qwen4_moe")


LOADING: list = []  # the folders mlx-lm's load_model is loading now (innermost last)


def register() -> None:
    for name in _MODULES:
        target = "mlx_lm.models." + name
        if target in sys.modules:
            continue
        try:
            found = importlib.util.find_spec(target) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            sys.modules[target] = importlib.import_module("." + name, __name__)
    _register_streamed()
    _register_configs()


def _register_configs() -> None:
    try:
        from transformers import AutoConfig, PretrainedConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    except ImportError:
        return
    for name in _CONFIGS:
        if name not in CONFIG_MAPPING:
            AutoConfig.register(name, type(name.capitalize() + "Config", (PretrainedConfig,),
                                           {"model_type": name, "__module__": __name__}))


def _register_streamed() -> None:
    """mlx-lm's ``load_model``, with flint_streamed's classes for a folder whose experts stay in its files; its
    sanitize() needs the folder, which mlx-lm does not pass. Any other folder loads as mlx-lm loads it."""
    import mlx_lm.utils as mlx_utils

    if getattr(mlx_utils.load_model, "_locals", False):
        return
    stock = mlx_utils.load_model

    def load_model(model_path, *args, **kwargs):
        from ..defaults import streamed

        if len(args) >= 4 or "get_model_classes" in kwargs or not streamed(Path(model_path)):
            LOADING.append(Path(model_path))  # (Qwen4's sanitize() maps its n-gram table from the folder)
            try:
                return stock(model_path, *args, **kwargs)
            finally:
                LOADING.pop()
        from . import flint_streamed

        kwargs["get_model_classes"] = lambda config: (flint_streamed.Model, flint_streamed.ModelArgs)
        flint_streamed.MODEL_PATHS.append(Path(model_path))
        try:
            return stock(model_path, *args, **kwargs)
        finally:
            flint_streamed.MODEL_PATHS.pop()

    load_model._locals = True
    mlx_utils.load_model = load_model

    if not getattr(mlx_utils.load_tokenizer, "_locals", False):
        stock_tok = mlx_utils.load_tokenizer

        def load_tokenizer(model_path, tokenizer_config_extra=None, eos_token_ids=None):
            folder = Path(model_path)
            if folder.is_dir() and not (folder / "tokenizer.json").exists() and (folder / "tiktoken.model").exists():
                tcfg_path = folder / "tokenizer_config.json"
                if tcfg_path.exists():
                    import json

                    tcfg = json.loads(tcfg_path.read_text())
                    if tcfg.get("tokenizer_class") == "Qwen4Tokenizer":
                        return _load_qwen4_tokenizer(folder, tcfg, eos_token_ids)
            return stock_tok(model_path, tokenizer_config_extra, eos_token_ids=eos_token_ids)

        load_tokenizer._locals = True
        mlx_utils.load_tokenizer = load_tokenizer


def _load_qwen4_tokenizer(folder: Path, tcfg: dict, eos_token_ids=None):
    """Build a fast Qwen4 tokenizer from ``tiktoken.model`` and ``encoding_qwen4.py`` without requiring
    ``tiktoken``, ``xgrammar``, or ``trust_remote_code``."""
    import base64
    import re
    from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers, processors
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import TikTokenConverter
    from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper

    class _Conv(TikTokenConverter):
        @staticmethod
        def load_tiktoken_bpe(url: str) -> dict[bytes, int]:
            return {base64.b64decode(t): int(r) for l in Path(url).read_text().splitlines() if l for t, r in [l.split()]}

    pat = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    conv = _Conv(vocab_file=str(folder / "tiktoken.model"), pattern=pat, add_prefix_space=False)
    vocab_scores, merges = conv.extract_vocab_merges_from_model(str(folder / "tiktoken.model"))

    def _make_tok():
        t = Tokenizer(BPE(vocab_scores, merges, fuse_unk=False))
        if hasattr(t.model, "ignore_merges"):
            t.model.ignore_merges = True
        t.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pre_tokenizers.Regex(pat) if hasattr(pre_tokenizers, "Regex") else __import__("tokenizers").Regex(pat), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        t.decoder = decoders.ByteLevel()
        t.post_processor = processors.ByteLevel(trim_offsets=False)
        return t

    plain_tok = _make_tok()
    bpe_tok = _make_tok()
    added = {int(k): v for k, v in (tcfg.get("added_tokens_decoder") or {}).items()}
    ordered = [added[i] for i in sorted(added)]
    if ordered:
        bpe_tok.add_special_tokens([
            AddedToken(v["content"], lstrip=bool(v.get("lstrip", False)), rstrip=bool(v.get("rstrip", False)),
                       single_word=bool(v.get("single_word", False)), normalized=bool(v.get("normalized", False)),
                       special=bool(v.get("special", True)))
            for v in ordered
        ])
    special_map = {v["content"]: i for i, v in added.items()}
    special_re = re.compile("(" + "|".join(re.escape(k) for k in sorted(special_map, key=len, reverse=True)) + ")") if special_map else None

    hf = PreTrainedTokenizerFast(
        tokenizer_object=bpe_tok,
        eos_token=tcfg.get("eos_token", "<|im_end|>"),
        pad_token=tcfg.get("pad_token", "<|endoftext|>"),
        bos_token=tcfg.get("bos_token"),
    )

    def tokenize_segment(text: str, *, allow_special: bool = False):
        if not allow_special or special_re is None:
            return plain_tok.encode(text, add_special_tokens=False).ids
        out = []
        for part in special_re.split(text):
            if not part:
                continue
            if part in special_map:
                out.append(special_map[part])
            else:
                out.extend(plain_tok.encode(part, add_special_tokens=False).ids)
        return out

    enc_path = folder / "encoding_qwen4.py"
    if enc_path.exists():
        spec = importlib.util.spec_from_file_location("encoding_qwen4", enc_path)
        enc_mod = importlib.util.module_from_spec(spec)
        sys.modules["encoding_qwen4"] = enc_mod
        spec.loader.exec_module(enc_mod)
        hf.tokenize_segment = tokenize_segment
        hf.chat_template = (
            "<|im_start|><tool_call></tool_call><think></think>"
            "enable_thinking preserve_thinking reasoning_effort not in ('xhigh', 'high', 'low', 'off')"
        )

        def apply_chat_template(conversation, tools=None, add_generation_prompt=True, tokenize=False,
                                enable_thinking=None, reasoning_effort=None, preserve_thinking=True, **kw):
            enc = enc_mod.Qwen4ChatEncoder(hf)
            segs = enc.encode(list(conversation), tools=tools, add_generation_prompt=add_generation_prompt,
                              enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                              preserve_thinking=preserve_thinking)
            if not tokenize:
                return "".join(s.text for s in segs)
            ids = []
            for s in segs:
                if s.text:
                    ids.extend(tokenize_segment(s.text, allow_special=s.allow_special))
            return ids

        hf.apply_chat_template = apply_chat_template

    return TokenizerWrapper(hf, BPEStreamingDetokenizer, eos_token_ids=eos_token_ids)
